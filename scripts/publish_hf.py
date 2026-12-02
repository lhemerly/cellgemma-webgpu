#!/usr/bin/env python3
"""Publish models/cellgemma-e4b-q4/ to HuggingFace Hub using Python 3 stdlib only."""

import argparse
import base64
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

HF_API = "https://huggingface.co"
LFS_PREVIEW_THRESHOLD = 10 * 1024 * 1024  # 10 MiB


def load_token(required: bool = True) -> str | None:
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    token_path = Path.home() / ".cache" / "huggingface" / "token"
    if token_path.is_file():
        token = token_path.read_text(encoding="utf-8").strip()
        if token:
            return token
    if required:
        raise RuntimeError(
            "HuggingFace token not found. Set HF_TOKEN or create ~/.cache/huggingface/token."
        )
    return None


def api_request(
    url: str,
    method: str = "GET",
    token: str | None = None,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 120,
) -> tuple[int, bytes]:
    req_headers = {"User-Agent": "cellgemma-publish-hf/1.0"}
    if token:
        req_headers["Authorization"] = f"Bearer {token}"
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} on {method} {url}: {body}") from e


def collect_files(model_dir: Path) -> list[dict]:
    if not model_dir.is_dir():
        raise RuntimeError(f"Model directory does not exist: {model_dir}")
    files = []
    for path in sorted(model_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(model_dir).as_posix()
        size = path.stat().st_size
        files.append({"path": path, "rel": rel, "size": size})
    return files


def sha256_and_sample(path: Path) -> tuple[str, str]:
    h = hashlib.sha256()
    sample = b""
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            if not sample:
                sample = chunk[:512]
            h.update(chunk)
    return h.hexdigest(), base64.b64encode(sample).decode("ascii")


def ensure_repo(repo_id: str, token: str, private: bool = False) -> None:
    _, whoami_raw = api_request(f"{HF_API}/api/whoami-v2", token=token)
    whoami = json.loads(whoami_raw.decode("utf-8"))
    username = whoami.get("name")

    if "/" in repo_id:
        owner, name = repo_id.split("/", 1)
    else:
        owner, name = username, repo_id

    payload: dict[str, object] = {"type": "model", "name": name, "private": private}
    if owner and owner != username:
        payload["organization"] = owner

    try:
        api_request(
            f"{HF_API}/api/repos/create",
            method="POST",
            token=token,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        print(f"[repo] Created https://huggingface.co/{repo_id}")
    except RuntimeError as e:
        if "HTTP 409" in str(e):
            print(f"[repo] Exists  https://huggingface.co/{repo_id}")
        else:
            raise


def preupload(repo_id: str, token: str, file_entries: list[dict]) -> dict[str, str]:
    modes: dict[str, str] = {}
    batch_size = 50
    for i in range(0, len(file_entries), batch_size):
        batch = file_entries[i : i + batch_size]
        req_body = {
            "files": [
                {"path": f["rel"], "size": f["size"], "sample": f["sample"]}
                for f in batch
            ]
        }
        _, resp_raw = api_request(
            f"{HF_API}/api/models/{repo_id}/preupload/main",
            method="POST",
            token=token,
            data=json.dumps(req_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        resp = json.loads(resp_raw.decode("utf-8"))
        for item in resp.get("files", []):
            modes[item["path"]] = item.get("uploadMode", "regular")
    return modes


def upload_lfs_objects(repo_id: str, token: str, lfs_files: list[dict]) -> None:
    if not lfs_files:
        return
    batch_payload = {
        "operation": "upload",
        "transfers": ["basic", "multipart"],
        "hash_algo": "sha256",
        "objects": [{"oid": f["sha256"], "size": f["size"]} for f in lfs_files],
    }
    _, resp_raw = api_request(
        f"{HF_API}/{repo_id}.git/info/lfs/objects/batch",
        method="POST",
        token=token,
        data=json.dumps(batch_payload).encode("utf-8"),
        headers={
            "Accept": "application/vnd.git-lfs+json",
            "Content-Type": "application/vnd.git-lfs+json",
        },
    )
    resp = json.loads(resp_raw.decode("utf-8"))
    by_oid = {f["sha256"]: f for f in lfs_files}

    for idx, obj in enumerate(resp.get("objects", []), 1):
        oid = obj["oid"]
        finfo = by_oid[oid]
        if "error" in obj:
            raise RuntimeError(f"LFS batch error for {finfo['rel']}: {obj['error']}")
        actions = obj.get("actions", {})
        upload_act = actions.get("upload")
        if not upload_act:
            print(f"[lfs {idx}/{len(lfs_files)}] {finfo['rel']} (already uploaded)")
            continue

        href = upload_act["href"]
        headers = upload_act.get("header", {})
        chunk_size = headers.get("chunk_size")

        if chunk_size:
            # Multipart upload
            cs = int(chunk_size)
            part_num = 1
            parts = []
            with open(finfo["path"], "rb") as fh:
                while True:
                    chunk = fh.read(cs)
                    if not chunk:
                        break
                    part_href = headers.get(str(part_num)) or href
                    req = urllib.request.Request(
                        part_href,
                        data=chunk,
                        headers={"Content-Length": str(len(chunk))},
                        method="PUT",
                    )
                    with urllib.request.urlopen(req, timeout=300) as r:
                        etag = r.headers.get("ETag", "").strip('"')
                    parts.append({"partNumber": part_num, "etag": etag})
                    part_num += 1
            verify_act = actions.get("verify")
            if verify_act:
                api_request(
                    verify_act["href"],
                    method="POST",
                    data=json.dumps({"oid": oid, "size": finfo["size"], "parts": parts}).encode("utf-8"),
                    headers=verify_act.get("header", {"Content-Type": "application/json"}),
                )
        else:
            # Single PUT upload
            data = finfo["path"].read_bytes()
            put_headers = dict(headers)
            put_headers["Content-Length"] = str(len(data))
            req = urllib.request.Request(href, data=data, headers=put_headers, method="PUT")
            with urllib.request.urlopen(req, timeout=600) as _:
                pass
            verify_act = actions.get("verify")
            if verify_act:
                api_request(
                    verify_act["href"],
                    method="POST",
                    data=json.dumps({"oid": oid, "size": finfo["size"]}).encode("utf-8"),
                    headers=verify_act.get("header", {"Content-Type": "application/json"}),
                )
        print(
            f"[lfs {idx}/{len(lfs_files)}] Uploaded {finfo['rel']} ({finfo['size'] / (1024**2):.2f} MiB)"
        )


def commit_files(repo_id: str, token: str, file_entries: list[dict], modes: dict[str, str]) -> None:
    lines = [
        json.dumps(
            {
                "key": "header",
                "value": {
                    "summary": "Upload CellGemma E4B Q4_0 WebGPU weights and assets",
                    "description": "36 <=128 MiB Q4_0 shards, manifest, tokenizer, controls, kg_sentences, and 13 ExpressionDecoders.",
                },
            }
        )
    ]
    for f in file_entries:
        mode = modes.get(f["rel"], "regular")
        if mode == "lfs":
            lines.append(
                json.dumps(
                    {
                        "key": "lfsFile",
                        "value": {
                            "path": f["rel"],
                            "algo": "sha256",
                            "oid": f["sha256"],
                            "size": f["size"],
                        },
                    }
                )
            )
        else:
            b64 = base64.b64encode(f["path"].read_bytes()).decode("ascii")
            lines.append(
                json.dumps(
                    {
                        "key": "file",
                        "value": {
                            "content": b64,
                            "path": f["rel"],
                            "encoding": "base64",
                        },
                    }
                )
            )
    ndjson = ("\n".join(lines) + "\n").encode("utf-8")
    _, resp_raw = api_request(
        f"{HF_API}/api/models/{repo_id}/commit/main",
        method="POST",
        token=token,
        data=ndjson,
        headers={"Content-Type": "application/x-ndjson"},
        timeout=300,
    )
    resp = json.loads(resp_raw.decode("utf-8"))
    print(f"[commit] {resp.get('commitUrl', f'https://huggingface.co/{repo_id}')}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish quantized CellGemma Q4_0 model to HuggingFace Hub")
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target HuggingFace model repo ID, e.g. <user>/cellgemma-e4b-q4-webgpu",
    )
    parser.add_argument(
        "--model-dir",
        default=str(Path(__file__).resolve().parent.parent / "models" / "cellgemma-e4b-q4"),
        help="Path to quantized model directory",
    )
    parser.add_argument("--private", action="store_true", help="Create repo as private")
    parser.add_argument("--dry-run", action="store_true", help="Inspect files and print plan without uploading")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    files = collect_files(model_dir)
    total_bytes = sum(f["size"] for f in files)
    lfs_est = sum(1 for f in files if f["size"] >= LFS_PREVIEW_THRESHOLD)

    if args.dry_run:
        token = load_token(required=False)
        print(f"[dry-run] Target repo: https://huggingface.co/{args.repo_id}")
        print(f"[dry-run] Token present: {'yes' if token else 'no (will be required for live upload)'}")
        print(f"[dry-run] Model dir: {model_dir}")
        print(f"[dry-run] Total files: {len(files)} (~{lfs_est} LFS >= 10 MiB, {len(files) - lfs_est} regular)")
        print(f"[dry-run] Total size: {total_bytes:,} bytes ({total_bytes / (1024**3):.3f} GiB)")
        for f in files[:10]:
            print(f"  - {f['rel']} ({f['size']:,} bytes)")
        if len(files) > 10:
            print(f"  ... ({len(files) - 10} more files)")
        return 0

    token = load_token(required=True)
    assert token is not None
    ensure_repo(args.repo_id, token, private=args.private)

    print(f"Hashing {len(files)} files ({total_bytes / (1024**3):.3f} GiB)...")
    for f in files:
        sha, sample = sha256_and_sample(f["path"])
        f["sha256"] = sha
        f["sample"] = sample

    modes = preupload(args.repo_id, token, files)
    lfs_files = [f for f in files if modes.get(f["rel"]) == "lfs"]
    print(f"Preupload complete: {len(lfs_files)} LFS files, {len(files) - len(lfs_files)} regular files.")
    upload_lfs_objects(args.repo_id, token, lfs_files)
    commit_files(args.repo_id, token, files, modes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
