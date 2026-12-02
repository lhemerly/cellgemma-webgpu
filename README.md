# CellGemma WebGPU (`cellgemma-e4b-q4`)

Pure-Rust + WGSL WebGPU & Vulkan inference engine and interactive SMILES Perturbation Lab for **CellGemma E4B** (`google/cellgemma-e4b`), quantized to **Q4_0** (`4.052 GiB` across 36 WebGPU-safe `<= 128 MiB` shards) to run inside an **8 GB VRAM** budget.

## Research preview

An independent browser port of [Google DeepMind's CellGemma E4B](https://huggingface.co/google/cellgemma-e4b). This is for research and education, not diagnosis, treatment selection, or patient care. Predictions concern gene expression, not treatment efficacy or safety. Quantized scientific fidelity and browser hardware compatibility have not been established across devices. The Vulkan measurements below are not browser benchmarks. Built-in illustrative profiles are not measured controls.

Public model files (about 4.2 GiB including ancillary assets): [Hugging Face](https://huggingface.co/lhemerly/cellgemma-e4b-q4-webgpu). Download into `models/cellgemma-e4b-q4/` to use the local server, or point the browser loader at the repository’s `manifest.json`.

## Architecture

- **Base Model**: `Gemma4ForCausalLM` (`gemma4_text`), `vocab_size = 282240` (Gemma 4 vocabulary + ~20K HGNC gene symbols), `hidden_size = 2560`, `intermediate_size = 10240` (`gelu_pytorch_tanh`), `42` transformer layers:
  - `35` sliding-window attention layers (`window = 512`, `head_dim = 256`) + `7` full-attention layers (`05, 11, 17, 23, 29, 35, 41`, `head_dim = 512`).
  - `8` query heads / `2` KV heads (4:1 GQA), `18` KV-shared layers (`24..41` reusing KV from layers `22` & `23`).
  - **Per-Layer Embeddings (PLE)** (`hidden_size_per_layer_input = 256`, `1.590 GiB` Q4_0), supporting **GPU** placement or **CPU** offloading (`--ple-mode cpu`) to trade ~`1.59 GiB` of VRAM for minimal host-to-GPU per-token transfer.
  - Default + proportional RoPE, `final_logit_softcapping = 30.0`, tied word embeddings.
- **Quantization (`cellgemma-q4-v1`)**: Symmetric 4-bit `Q4_0` (block size 32, `f16` scale + 16 packed nibbles = 18 bytes/block) with 256-byte tensor alignment and `<= 128 MiB` binary shards (`36` shards, `709` tensors, `4,350,358,804` bytes / `4.052 GiB`).
- **Stage 2 `ExpressionDecoder`**: Residual `+GENE`/`-GENE` DEG token generation decoded into continuous log-fold changes (LFCs) across 13 single-cell perturbation datasets (`dong`, `emeraldbay`, `hepg2`, `jurkat`, `k562`, `l1000`, `norman`, `parse`, `rpe1`, `sciplex`, `tahoe`, `tisch`, `vcc`).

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

### 5. Publish Quantized Model to HuggingFace Hub

`scripts/publish_hf.py` uses Python 3 stdlib only (no `pip` dependencies) and reads `HF_TOKEN` or `~/.cache/huggingface/token`:

```bash
# Dry run to inspect files and upload plan
python3 scripts/publish_hf.py --repo-id <user>/cellgemma-e4b-q4-webgpu --dry-run

# Upload to HuggingFace Hub
export HF_TOKEN=hf_...
python3 scripts/publish_hf.py --repo-id <user>/cellgemma-e4b-q4-webgpu
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
