#!/usr/bin/env python3
"""Resumable HuggingFace downloader for google/cellgemma-e4b (stdlib only)."""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

REPO_ID = "google/cellgemma-e4b"
BASE_URL = f"https://huggingface.co/{REPO_ID}/resolve/main"
API_URL = f"https://huggingface.co/api/models/{REPO_ID}?blobs=true"

DATASETS = [
    "dong",
    "emeraldbay",
    "hepg2",
    "jurkat",
    "k562",
    "l1000",
    "norman",
    "parse",
    "rpe1",
    "sciplex",
    "tahoe",
    "tisch",
    "vcc",
]

METADATA_FILES = [
    "README.md",
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "controls_sample.json",
    "kg_sentences.json",
]
for ds in DATASETS:
    METADATA_FILES.extend([
        f"decoders/{ds}/config.json",
        f"decoders/{ds}/mean_delta_global.json",
        f"decoders/{ds}/model.safetensors",
    ])

WEIGHT_FILES = [
    "model-00001-of-00003.safetensors",
    "model-00002-of-00003.safetensors",
    "model-00003-of-00003.safetensors",
]


def fetch_expected_sizes() -> dict[str, int]:
    req = urllib.request.Request(API_URL, headers={"User-Agent": "cellgemma-downloader/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {s["rfilename"]: s["size"] for s in data.get("siblings", []) if "size" in s}
    except Exception as e:
        print(f"Warning: could not fetch API sizes ({e}); continuing without expected sizes.", file=sys.stderr)
        return {}


def download_file(rel_path: str, out_dir: str, expected_size: int | None = None) -> None:
    dest = os.path.join(out_dir, rel_path)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = f"{BASE_URL}/{rel_path}"

    existing = os.path.getsize(dest) if os.path.exists(dest) else 0
    if expected_size is not None and existing == expected_size:
        print(f"[skip] {rel_path} ({existing:,} bytes)")
        return
    if expected_size is not None and existing > expected_size:
        print(f"[reset] {rel_path} local size {existing} > expected {expected_size}, restarting")
        existing = 0

    headers = {"User-Agent": "cellgemma-downloader/1.0"}
    mode = "wb"
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"
        print(f"[resume] {rel_path} from {existing:,} bytes...")
    else:
        print(f"[get] {rel_path}...")

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            status = getattr(resp, "status", 200)
            if existing > 0 and status == 200:
                # Server ignored Range; overwrite from start
                mode = "wb"
                existing = 0
            total = expected_size
            if total is None:
                cl = resp.headers.get("Content-Length")
                if cl is not None:
                    total = existing + int(cl)

            chunk_size = 4 * 1024 * 1024
            written = existing
            last_pct = -1
            with open(dest, mode) as f:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    written += len(chunk)
                    if total and total > 10 * 1024 * 1024:
                        pct = int(written * 100 / total)
                        if pct >= last_pct + 5 or written == total:
                            last_pct = pct
                            print(f"  {rel_path}: {pct}% ({written / (1024**2):.1f} / {total / (1024**2):.1f} MiB)", flush=True)
    except urllib.error.HTTPError as e:
        if e.code == 416 and expected_size is not None and existing == expected_size:
            print(f"[skip] {rel_path} (416 Range Satisfied, {existing:,} bytes)")
            return
        raise

    final_size = os.path.getsize(dest)
    if expected_size is not None and final_size != expected_size:
        raise RuntimeError(f"Size mismatch for {rel_path}: got {final_size}, expected {expected_size}")
    print(f"[ok] {rel_path} ({final_size:,} bytes)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download google/cellgemma-e4b files")
    parser.add_argument(
        "--out-dir",
        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "cellgemma-e4b-raw"),
        help="Destination directory",
    )
    parser.add_argument(
        "--mode",
        choices=["metadata", "weights", "all"],
        default="all",
        help="What to download",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    sizes = fetch_expected_sizes()

    files: list[str] = []
    if args.mode in ("metadata", "all"):
        files.extend(METADATA_FILES)
    if args.mode in ("weights", "all"):
        files.extend(WEIGHT_FILES)

    for rel in files:
        download_file(rel, args.out_dir, sizes.get(rel))

    print("All requested downloads complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
