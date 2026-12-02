# CellGemma Q4_0 Binary Shard Format (`cellgemma-q4-v1`)

This specification defines the quantized weight layout, sharding rules, and `manifest.json` schema produced by `crates/cellgemma-quant` and consumed by `crates/cellgemma-wgpu` (both native Vulkan and browser WebGPU/Wasm).

## 1. Design Constraints

1. **WebGPU Buffer Limit**: Every binary shard file (`.bin`) **MUST be `<= 128 MiB` (`134,217,728` bytes)** so every shard fits comfortably within standard WebGPU `maxStorageBufferBindingSize` / `maxBufferSize` limits (typically 128 MiB–256 MiB).
2. **Endianness**: All multi-byte integers and floating-point values (`u16`, `u32`, `u64`, `f16`, `f32`) are **little-endian**.
3. **Tensor Alignment**: Every tensor's `offset` within a shard **MUST be a multiple of 256 bytes** (`0`-padded between tensors) to satisfy WebGPU `minStorageBufferOffsetAlignment` and Vulkan storage buffer offset alignment on all devices.

---

## 2. Data Types (`dtype`)

### `Q4_0` (Symmetric 4-bit, Block Size 32)
Used for all 2D weight matrices (`embed_tokens`, `per_layer_embeddings`, attention projections, MLP projections, PLE projections).

- **Block size**: `QK4_0 = 32` elements along the innermost (column / `in_features`) dimension.
- **Matrix layout**: Row-major `[rows, cols]`, where `cols` MUST be a multiple of `32`. Each row consists of `cols / 32` contiguous blocks.
- **Bytes per block**: **18 bytes** (`2` bytes `f16` scale + `16` bytes packed 4-bit nibbles):

```
Byte 0..2   : d   (IEEE 754 binary16 / f16, little-endian) — block scale
Byte 2..18  : qs  ([u8; 16]) — 32 packed 4-bit unsigned nibbles (0..15)
```

- **Quantization (encoding 32 `f32` values `x[0..32]`)**:
  - `amax = max_{i=0..31} |x[i]|`
  - `d = amax / 7.0` (stored as `f16`; if `amax == 0.0`, `d = 0.0`)
  - `inv_d = (d != 0.0) ? (1.0 / f32(d)) : 0.0`
  - For `i = 0..31`:
    `q[i] = clamp(round(x[i] * inv_d) + 8, 0, 15)`
  - **Sequential nibble packing** for `j = 0..15`:
    `qs[j] = (q[2*j] & 0x0F) | ((q[2*j + 1] & 0x0F) << 4)`
- **Dequantization**:
  - For `j = 0..15`:
    - `x[2*j]     = f32(i32(qs[j] & 0x0F) - 8) * f32(d)`
    - `x[2*j + 1] = f32(i32(qs[j] >> 4)   - 8) * f32(d)`
- **Total tensor byte size**: `rows * (cols / 32) * 18` bytes.
- **WGSL note**: Because `18` is not a multiple of `4`, odd-indexed blocks start at 2-byte aligned offsets. WGSL shaders read `array<u32>` storage buffers via unaligned 16-bit/32-bit shift helpers and `unpack2x16float` (no `enable f16;` extension required).

### `F32` (IEEE 754 binary32)
Used for all 1D normalization weights (`rms_norm`, `q_norm`, `k_norm`, `post_attention_layernorm`, etc.), `layer_scalar`, and any small 1D/scalar parameters.
- **Bytes per element**: `4` bytes, little-endian, row-major.

### `F16` (IEEE 754 binary16)
Optional 16-bit float format (2 bytes per element, little-endian, row-major).

---

## 3. Tensor Naming & Large-Tensor Splitting

All non-split tensors keep their exact HuggingFace `model.safetensors.index.json` names (e.g. `model.layers.0.self_attn.q_proj.weight`, `model.layers.0.layer_scalar`, `model.norm.weight`).

Two tensors exceed 128 MiB in `Q4_0` and **MUST be split**:

1. **`model.embed_tokens.weight`** (`[282240, 2560]`, ~387.6 MiB in `Q4_0`):
   Split along dimension 0 (vocabulary rows) into **4 row-shards** of `70,560` rows each (~96.9 MiB / ~101.6 MB each):
   - `model.embed_tokens.weight.part0`: `shape: [70560, 2560]`, `row_offset: 0`, `total_shape: [282240, 2560]`
   - `model.embed_tokens.weight.part1`: `shape: [70560, 2560]`, `row_offset: 70560`, `total_shape: [282240, 2560]`
   - `model.embed_tokens.weight.part2`: `shape: [70560, 2560]`, `row_offset: 141120`, `total_shape: [282240, 2560]`
   - `model.embed_tokens.weight.part3`: `shape: [70560, 2560]`, `row_offset: 211680`, `total_shape: [282240, 2560]`
   *(Note: `lm_head` is tied to `embed_tokens` in Gemma 4.)*

2. **`model.embed_tokens_per_layer.weight`** (`[282240, 10752]` = `[282240, 42 * 256]`, ~1.51 GiB in `Q4_0`):
   Split along the layer axis into **42 per-layer tensors** (~38.76 MiB / ~40.6 MB each):
   - `model.layers.{L}.per_layer_embeddings.weight` for `L = 0..41`, `shape: [282240, 256]`, `dtype: "Q4_0"`.
   - Slice `L` corresponds to columns `[L * 256 .. (L + 1) * 256]` of `model.embed_tokens_per_layer.weight`.

All remaining tensors are `< 80 MiB` each and are packed greedily into `shard-000.bin`, `shard-001.bin`, ... such that each shard file is `<= 134,217,728` bytes.

---

## 4. `manifest.json` Schema

Located at `models/cellgemma-e4b-q4/manifest.json`:

```json
{
  "format": "cellgemma-q4-v1",
  "model_id": "google/cellgemma-e4b",
  "block_size": 32,
  "alignment": 256,
  "max_shard_bytes": 134217728,
  "total_bytes": 4380000000,
  "config": {
    "vocab_size": 282240,
    "hidden_size": 2560,
    "intermediate_size": 10240,
    "num_hidden_layers": 42,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "global_head_dim": 512,
    "hidden_size_per_layer_input": 256,
    "num_kv_shared_layers": 18,
    "sliding_window": 512,
    "rms_norm_eps": 1e-6,
    "final_logit_softcapping": 30.0,
    "tie_word_embeddings": true
  },
  "shards": [
    {
      "file": "shard-000.bin",
      "bytes": 101606400,
      "sha256": "<optional-hex-sha256>"
    }
  ],
  "tensors": [
    {
      "name": "model.embed_tokens.weight.part0",
      "dtype": "Q4_0",
      "shape": [70560, 2560],
      "shard": "shard-000.bin",
      "offset": 0,
      "bytes": 101606400,
      "row_offset": 0,
      "total_shape": [282240, 2560]
    },
    {
      "name": "model.layers.0.self_attn.q_proj.weight",
      "dtype": "Q4_0",
      "shape": [2048, 2560],
      "shard": "shard-005.bin",
      "offset": 0,
      "bytes": 2949120
    }
  ],
  "assets": {
    "tokenizer": "tokenizer.json",
    "controls_sample": "controls_sample.json",
    "kg_sentences": "kg_sentences.json",
    "decoders_dir": "decoders",
    "datasets": [
      "dong", "emeraldbay", "hepg2", "jurkat", "k562", "l1000",
      "norman", "parse", "rpe1", "sciplex", "tahoe", "tisch", "vcc"
    ]
  }
}
```

### Required Assets in `models/cellgemma-e4b-q4/`
- `manifest.json`
- `shard-*.bin` (all `<= 134,217,728` bytes)
- `config.json` (original HF config)
- `tokenizer.json`
- `controls_sample.json`
- `kg_sentences.json`
- `decoders/<dataset>/` for all 13 datasets
