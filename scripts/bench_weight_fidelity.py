"""Compare represented tensor values, not model predictions. Requires NumPy."""
import argparse
import json
import struct
from pathlib import Path
import numpy as np


def load_json(path):
    return json.loads(path.read_bytes())


def read_at(path, offset, size):
    with path.open("rb") as f:
        f.seek(offset)
        out = f.read(size)
    if len(out) != size:
        raise ValueError(f"short read: {path}")
    return out


def floats_from_bf16(raw):
    return (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")


def decode(raw, dtype):
    if dtype == "BF16":
        return floats_from_bf16(raw)
    block_size = {"Q4_0": 18, "Q8_0": 34}[dtype]
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, block_size)
    scale = blocks[:, :2].copy().view("<f2").astype(np.float32)
    if dtype == "Q8_0":
        values = blocks[:, 2:].view(np.int8).astype(np.float32)
    else:
        packed = blocks[:, 2:]
        values = np.stack((packed & 15, packed >> 4), axis=-1).reshape(-1, 32).astype(np.float32) - 8
    return (values * scale).ravel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    root = args.models
    raw = root / "cellgemma-e4b-raw"
    idx = load_json(raw / "model.safetensors.index.json")["weight_map"]
    encoded = {}
    for precision in ("q4", "q8", "bf16"):
        directory = root / f"cellgemma-e4b-{precision}"
        encoded[precision] = (directory, {t["name"]:t for t in load_json(directory/"manifest.json")["tensors"]})
    n = 0
    ss = {p: 0.0 for p in encoded}
    maxerr = {p: 0.0 for p in encoded}
    reference_ss = 0.0
    for layer in (0, 21, 41):
        for kind in ("self_attn.q_proj", "mlp.down_proj"):
            name = f"model.layers.{layer}.{kind}.weight"
            sf = raw / idx[name]
            start = 8 + struct.unpack("<Q", read_at(sf, 0, 8))[0]
            meta = json.loads(read_at(sf, 8, start - 8))[name]
            assert meta["dtype"] == "BF16"
            rows, cols = meta["shape"]
            for row in np.linspace(0, rows - 1, 8, dtype=np.int64):
                reference = floats_from_bf16(read_at(sf, start + meta["data_offsets"][0] + row * cols * 2, cols * 2))
                n += cols
                reference_ss += float(np.sum(reference.astype(np.float64) ** 2))
                for p, (directory, tensors) in encoded.items():
                    t = tensors[name]
                    assert t["shape"] == [rows, cols]
                    width = t["bytes"] // rows
                    block_raw = read_at(directory / t["shard"], t["offset"] + row * width, width)
                    error = decode(block_raw, t["dtype"]).astype(np.float64) - reference
                    ss[p] += float(np.sum(error ** 2))
                    maxerr[p] = max(maxerr[p], float(np.max(np.abs(error))))
    assert ss["bf16"] == 0
    print(json.dumps({"sampled_weights": n, "relative_rmse": {p:(e/reference_ss)**0.5 for p,e in ss.items()},
                      "max_abs_error":maxerr}, indent=2))


if __name__ == "__main__":
    main()
