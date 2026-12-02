#!/usr/bin/env python3
"""Zero-dependency HTTP server for CellGemma 8GB WebGPU Perturbation Lab.

Serves:
  /         -> <repo>/web/
  /models/  -> <repo>/models/

Supports:
  - application/wasm MIME type for .wasm files
  - HTTP Range requests (206 Partial Content) for large model shards
  - CORS headers for local development
  - Concurrent requests via ThreadingTCPServer
"""

import argparse
import http.server
import mimetypes
import os
import re
import socketserver
import sys
from pathlib import Path
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"
MODELS_DIR = REPO_ROOT / "models"

EXTRA_MIME_TYPES = {
    ".wasm": "application/wasm",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".wgsl": "text/wgsl; charset=utf-8",
    ".bin": "application/octet-stream",
    ".q4": "application/octet-stream",
    ".safetensors": "application/octet-stream",
}

RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


class CellGemmaHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        # Keep logs concise and readable
        sys.stderr.write(f"[serve] {self.address_string()} - {format % args}\n")

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Range, Content-Type")
        self.send_header(
            "Access-Control-Expose-Headers",
            "Content-Length, Content-Range, Accept-Ranges",
        )

    def _resolve_path(self) -> Path | None:
        raw_path = self.path.split("?", 1)[0].split("#", 1)[0]
        rel = unquote(raw_path).lstrip("/")

        if rel == "models" or rel.startswith("models/"):
            sub = rel[len("models/") :] if rel.startswith("models/") else ""
            base = MODELS_DIR.resolve()
        else:
            sub = rel
            base = WEB_DIR.resolve()

        target = (base / sub).resolve()
        try:
            target.relative_to(base)
        except ValueError:
            return None

        if target.is_dir():
            index = target / "index.html"
            if index.is_file():
                return index
            return target
        return target

    def _guess_mime(self, path: Path) -> str:
        ext = path.suffix.lower()
        if ext in EXTRA_MIME_TYPES:
            return EXTRA_MIME_TYPES[ext]
        guessed, _ = mimetypes.guess_type(str(path))
        return guessed or "application/octet-stream"

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self) -> None:
        self._handle_get(send_body=False)

    def do_GET(self) -> None:
        self._handle_get(send_body=True)

    def _handle_get(self, send_body: bool) -> None:
        target = self._resolve_path()
        if target is None:
            self._send_error_json(403, "Forbidden")
            return

        if target.is_dir():
            # Directory listing for /models/ convenience
            entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
            body = ("\n".join(entries) + "\n").encode("utf-8")
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if send_body:
                self.wfile.write(body)
            return

        if not target.is_file():
            self._send_error_json(404, f"Not found: {self.path}")
            return

        file_size = target.stat().st_size
        mime = self._guess_mime(target)
        range_header = self.headers.get("Range")

        start = 0
        end = file_size - 1
        is_partial = False

        if range_header:
            match = RANGE_RE.match(range_header.strip())
            if not match:
                self.send_response(416)
                self._send_cors_headers()
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            s_str, e_str = match.groups()
            if s_str == "" and e_str == "":
                self.send_response(416)
                self._send_cors_headers()
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            if s_str == "":
                # Suffix byte range: last N bytes
                suffix_len = int(e_str)
                start = max(0, file_size - suffix_len)
                end = file_size - 1
            else:
                start = int(s_str)
                end = int(e_str) if e_str != "" else file_size - 1

            if start >= file_size or end < start:
                self.send_response(416)
                self._send_cors_headers()
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            end = min(end, file_size - 1)
            is_partial = True

        content_length = (end - start + 1) if file_size > 0 else 0

        self.send_response(206 if is_partial else 200)
        self._send_cors_headers()
        self.send_header("Content-Type", mime)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        if is_partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Content-Length", str(content_length))
        self.end_headers()

        if not send_body or content_length == 0:
            return

        chunk_size = 1024 * 1024  # 1 MiB
        with target.open("rb") as f:
            f.seek(start)
            remaining = content_length
            while remaining > 0:
                to_read = min(chunk_size, remaining)
                data = f.read(to_read)
                if not data:
                    break
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    break
                remaining -= len(data)

    def _send_error_json(self, code: int, message: str) -> None:
        body = f'{{"error":"{message}"}}\n'.encode("utf-8")
        self.send_response(code)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class ThreadingServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve CellGemma WebGPU Lab")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Port (default: 8080)")
    args = parser.parse_args()

    if not WEB_DIR.is_dir():
        print(f"Warning: web directory not found at {WEB_DIR}", file=sys.stderr)
    if not MODELS_DIR.is_dir():
        print(f"Warning: models directory not found at {MODELS_DIR}", file=sys.stderr)

    server = ThreadingServer((args.host, args.port), CellGemmaHandler)
    print(f"CellGemma WebGPU Lab server listening on http://{args.host}:{args.port}/")
    print(f"  /        -> {WEB_DIR}")
    print(f"  /models/ -> {MODELS_DIR}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()
