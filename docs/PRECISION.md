# Choose a checkpoint

The same Rust/WebGPU engine runs three weight formats. Q4 is the smallest download. Q8 retains more of the original weights' precision. BF16 keeps the original matrix values and repackages them into buffers WebGPU can bind. The site uses the checkpoint you select.

| Choice | Weights only | Memory placement |
| --- | ---: | --- |
| Q4 | 4.05 GiB, 36 shards | CPU offload or all-GPU |
| Q8 | 7.65 GiB, 84 shards | CPU offload or all-GPU; use CPU offload on 8 GiB GPUs |
| BF16 | 14.40 GiB, 162 shards | All-GPU; a 24 GiB GPU gives headroom for the browser and driver |

The downloads include about 0.14 GiB of tokenizer and reference assets beyond the weights. Browser-reported engine allocations do not include all driver or system memory. Inference itself runs on the selected device.

## Use the public Q4 release

Open the [browser demo](https://lhemerly.github.io/cellgemma-webgpu/) and select **Download and load model**. If the in-browser download is slow, you can download the same checkpoint separately with the Hugging Face CLI, without a write token:

```bash
hf download lhemerly/cellgemma-e4b-q4-webgpu --local-dir ./cellgemma-q4
```

In the demo, choose **Pick Local Model Folder** and select `cellgemma-q4`. The files stay on your device.

## Prepare local weights

From the repository root, fetch the original checkpoint once, then package whichever options you want:

```bash
python3 scripts/download_model.py
cargo run --release --manifest-path crates/cellgemma-quant/Cargo.toml -- --precision q8
cargo run --release --manifest-path crates/cellgemma-quant/Cargo.toml -- --precision bf16
```

Use `--precision q4` to prepare Q4, or pass `--out-dir PATH` for a different output location. The packer refuses to overwrite an existing manifest. In the local browser app, select the desired weights and click **Load from URL**. The hosted demo can also use **Pick Local Model Folder**; a model URL must point to a packaged `manifest.json` on a server that permits cross-origin downloads. A Transformers Safetensors index is not a browser manifest; repackage the original BF16 assets first.

For native inference, point `--model-dir` at the desired packaged directory and use `--ple-mode cpu` for low-memory Q4 and Q8. BF16 uses `--ple-mode gpu`.

## Buffer layout

All formats use row-major matrices and 256-byte tensor offsets in files no larger than 128 MiB. Q4 remains backward-compatible with [its existing layout](Q4_FORMAT.md). Q8 uses a 34-byte block for 32 values: a little-endian binary16 scale followed by 32 signed int8 weights. The scale is the block's maximum absolute value divided by 127 before rounding to binary16. The packer rounds with that stored scale and clamps to −127…127. BF16 stores the original little-endian BF16 matrix values without quantization; the original scalar and vector values are widened exactly to F32. The tied embeddings are split on row boundaries, as are the BF16 per-layer embedding tables. The manifest records their offsets and the loader verifies contiguous rows.

## RX 6600 XT measurements

Median of three alternating native RADV/Vulkan runs, each with CPU offload, 64 prefill tokens, 16 decode tokens, the same checkpoint-derived fixture and greedy settings. These are short engine tests, not model quality scores.

| Native, 8 GiB RX 6600 XT | Engine GPU allocation | Prefill | Decode |
| --- | ---: | ---: | ---: |
| Q4 | 2.74 GiB | 18.70 tok/s | 25.13 tok/s |
| Q8 | 4.92 GiB | 16.48 tok/s | 17.55 tok/s |

Median of three in-browser runs per mode with the same 86-token smoke prompt, 16 decode tokens, greedy sampling and CPU offload. Both used the same Chromium build on Linux with the WebGPU Vulkan backend enabled. The first run was included.

| Browser, 8 GiB RX 6600 XT | Engine GPU allocation | Prefill | Decode |
| --- | ---: | ---: | ---: |
| Q4 | 2.74 GiB | 21.09 tok/s | 19.74 tok/s |
| Q8 | 4.92 GiB | 20.56 tok/s | 14.83 tok/s |

Reproduce with the `cellgemma-cli` flags `--ple-mode cpu --prompt-limit 64 --max-tokens 16 --temperature 0 --seed 42`, using each `--model-dir` in turn. Reproduce browser measurements with `node scripts/bench_browser.cjs` (Playwright, a WebGPU-capable Chromium browser, and the local server on port 18760; see the script for environment options).

On a sample of 307,200 original weights spanning six real matrices, Q4's relative RMSE against the original BF16 was 10.02%; Q8's was 0.55%; repackaged BF16 matched exactly. Reproduce with `python3 scripts/bench_weight_fidelity.py` and NumPy. This measures **weight reconstruction**, not agreement on predicted gene rankings. The Chromium UI loaded and ran a two-layer BF16 engineering fixture on this GPU. The full BF16 checkpoint was packaged and verified, but full-model BF16 inference was not benchmarked on the RX 6600 XT.
