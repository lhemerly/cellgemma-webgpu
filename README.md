# CellGemma WebGPU

A Rust and WGSL inference engine for **CellGemma E4B**. Run it in the browser with WebAssembly and WebGPU, or from the native CLI. The browser demo runs inference on your device.

## Research preview

An independent browser port of [Google DeepMind's CellGemma E4B](https://huggingface.co/google/cellgemma-e4b). This is for research and education, not diagnosis, treatment selection, or patient care. Predictions concern gene expression, not treatment efficacy or safety. Quantized scientific fidelity and browser hardware compatibility have not been established across devices. The Vulkan measurements below are not browser benchmarks. Built-in illustrative profiles are not measured controls.

Public model files (about 4.2 GiB including ancillary assets): [Hugging Face](https://huggingface.co/lhemerly/cellgemma-e4b-q4-webgpu). Download into `models/cellgemma-e4b-q4/` to use the local server, or point the browser loader at the repository’s `manifest.json`.

External agents can use the [portable run format and local MCP adapter](docs/AGENT.md).

## Inference engine architecture

- **Runtime:** The browser app and native CLI share a Rust core for tokenization, prompt formatting, sampling, and parsing model output. The browser calls it through WebAssembly bindings.
- **GPU execution:** The `wgpu` backend uses WGSL kernels for matrix operations, attention, and normalization, and reuses key/value caches across the layers that share them.
- **Memory placement:** Model weights load in shards. Per-layer embeddings can stay on the GPU or be offloaded to host RAM to reduce GPU memory use.
- **Output:** The engine returns ranked gene-expression changes. Where a matching reference and decoder are available, a dataset-specific expression decoder reconstructs continuous estimates.

The engine supports Q4, Q8, and the original BF16 weights. See [checkpoint choices, setup, and benchmarks](docs/PRECISION.md), or the separate [model spec](docs/MODEL_SPEC.md).

### Repository Layout

| Path | Description |
| --- | --- |
| `crates/cellgemma-core` | Q4 manifest/shard parser, tokenizer, prompt builder, DEG parser, `ExpressionDecoder`, sampler |
| `crates/cellgemma-wgpu` | `wgpu` + WGSL compute kernels (Q4_0 matvec/matmul, FlashAttention-style attention, KV cache, RoPE, RMSNorm, PLE) |
| `crates/cellgemma-cli` | Native Vulkan/Metal/DX12 CLI runner |
| `crates/cellgemma-wasm` | `wasm-bindgen` WebGPU bindings compiled to `web/pkg/` |
| `crates/cellgemma-quant` | Standalone offline BF16 Safetensors → `cellgemma-q4-v1` quantizer & verifier |
| `web/` | Zero-build ES module Perturbation Lab UI, SMILES 2D SVG renderer, charts, and prebuilt `web/pkg/` |
| `scripts/` | Stdlib-only Python utilities: `download_model.py`, `serve.py`, `publish_hf.py` |
| `docs/` | [MODEL_SPEC.md](docs/MODEL_SPEC.md), [Q4_FORMAT.md](docs/Q4_FORMAT.md), [WASM_API.md](docs/WASM_API.md) |

## Benchmarks (AMD Radeon RX 6600 XT, 8 GB VRAM, RADV Vulkan)

| Mode | Total VRAM Used | 64-tok Prefill / Decode | 4128-tok `tahoe` (Panobinostat) |
| --- | --- | --- | --- |
| **GPU PLE** (`--ple-mode gpu`) | **4.33 GiB** (`4429.63 MB`) | `17.37` / `24.70 tok/s` | `18.41 tok/s` prefill, `7.75 tok/s` decode |
| **CPU PLE** (`--ple-mode cpu`) | **2.74 GiB** (`2801.72 MB`) | `—` / `26.16 tok/s` | — |

## Quickstart

### 1. Download & Quantize Model Weights

Download `google/cellgemma-e4b` and quantize to `models/cellgemma-e4b-q4/` (`<= 128 MiB` Q4_0 shards):

```bash
python3 scripts/download_model.py
cargo run --release --manifest-path crates/cellgemma-quant/Cargo.toml -- \
  --raw-dir models/cellgemma-e4b-raw \
  --out-dir models/cellgemma-e4b-q4
```

### 2. WebGPU Perturbation Lab

Serve `web/` (including prebuilt `web/pkg/`) and `models/` with HTTP Range (`206`), CORS, and `application/wasm` MIME support:

```bash
python3 scripts/serve.py --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080/` in a WebGPU-enabled browser (Chrome/Edge 113+ or Chromium with WebGPU enabled) and load `models/cellgemma-e4b-q4/` by URL or local folder picker.

### 3. Native CLI

```bash
cargo run --release -p cellgemma-cli -- \
  --model-dir models/cellgemma-e4b-q4 \
  --dataset tahoe \
  --cell-idx 0 \
  --drug Panobinostat \
  --smiles "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1" \
  --conc "0.5 uM" \
  --ple-mode gpu
```

Pass `--ple-mode cpu` to offload Per-Layer Embeddings to host RAM (`2.74 GiB` VRAM).

### 4. Wasm Build

`web/pkg/` is prebuilt and tracked in the repository. To rebuild the Wasm bindings from source:

```bash
wasm-pack build crates/cellgemma-wasm --target web --out-dir ../../web/pkg
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
