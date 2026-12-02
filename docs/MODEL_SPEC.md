# CellGemma (`google/cellgemma-e4b`) Model Specification

This document specifies the exact architecture, tensor names/shapes/dtypes, layer-by-layer mathematical operations, prompt template, and Stage 2 `ExpressionDecoder` math for `google/cellgemma-e4b` (based on `Gemma4ForCausalLM`, `model_type: "gemma4_text"`).

---

## 1. Architecture Summary

| Parameter | Value | Notes |
| --- | --- | --- |
| `architectures` | `Gemma4ForCausalLM` | Text-only (`image_token_id: null`, `audio_token_id: null`) |
| `model_type` | `gemma4_text` | |
| `vocab_size` | `282240` | Base Gemma 4 `262144` + ~20K HGNC gene symbols |
| `vocab_size_per_layer_input` | `282240` | |
| `hidden_size` | `2560` | |
| `intermediate_size` | `10240` | `use_double_wide_mlp: false` |
| `hidden_activation` | `gelu_pytorch_tanh` | `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))` |
| `hidden_size_per_layer_input` | `256` | Per-Layer Embeddings (PLE) dim per layer |
| `num_hidden_layers` | `42` | Layers `0..41` |
| `num_attention_heads` | `8` | Query heads |
| `num_key_value_heads` | `2` | KV heads (4:1 GQA) |
| `head_dim` (sliding) | `256` | 35 `sliding_attention` layers |
| `head_dim` (full / global) | `512` | 7 `full_attention` layers: `05, 11, 17, 23, 29, 35, 41` |
| `sliding_window` | `512` | Applied on `sliding_attention` layers only |
| `num_kv_shared_layers` | `18` | Layers `24..41` reuse KV from layers `22` & `23` |
| `attention_bias` | `false` | No biases on Q/K/V/O or MLP or PLE projections |
| `attention_k_eq_v` | `false` | `v_proj` IS present on all non-KV-shared layers (`0..23`) |
| `rms_norm_eps` | `1e-6` | |
| `final_logit_softcapping` | `30.0` | `30.0 * tanh(logits / 30.0)` |
| `tie_word_embeddings` | `true` | `lm_head.weight == model.embed_tokens.weight` |
| `max_position_embeddings` | `131072` | Evaluated at `16384` context |
| `bos_token_id` | `2` | `<bos>` |
| `eos_token_id` | `1` (plus `<turn\|>`) | `<eos>` = 1; also stop on `<turn\|>` |
| `pad_token_id` | `0` | `<pad>` |
| `dtype` (source) | `bfloat16` | 665 tensors, 15,461,062,740 bytes |

---

## 2. Exact Tensor Names, Shapes, and Source Dtypes

All weights in `google/cellgemma-e4b` are stored in `bfloat16` (`BF16`).

### Global Tensors
| Tensor Name | Shape | Source Dtype | Notes |
| --- | --- | --- | --- |
| `model.embed_tokens.weight` | `[282240, 2560]` | `BF16` | Tied with `lm_head.weight` |
| `model.embed_tokens_per_layer.weight` | `[282240, 10752]` | `BF16` | Packed `[282240, 42 * 256]` |
| `model.per_layer_model_projection.weight` | `[10752, 2560]` | `BF16` | Projects `hidden_size -> 42 * 256` |
| `model.per_layer_projection_norm.weight` | `[256]` | `BF16` | RMSNorm over `256` |
| `model.norm.weight` | `[2560]` | `BF16` | Final RMSNorm |

### Per-Layer Tensors (`L = 0..41`)
- **Common to all 42 layers** (14 tensors each):
  - `model.layers.{L}.input_layernorm.weight`: `[2560]`
  - `model.layers.{L}.post_attention_layernorm.weight`: `[2560]`
  - `model.layers.{L}.pre_feedforward_layernorm.weight`: `[2560]`
  - `model.layers.{L}.post_feedforward_layernorm.weight`: `[2560]`
  - `model.layers.{L}.post_per_layer_input_norm.weight`: `[2560]`
  - `model.layers.{L}.layer_scalar`: `[1]` (scalar multiplier applied at end of layer)
  - `model.layers.{L}.self_attn.q_proj.weight`: `[8 * head_dim, 2560]` (`[2048, 2560]` sliding, `[4096, 2560]` full)
  - `model.layers.{L}.self_attn.q_norm.weight`: `[head_dim]` (`[256]` sliding, `[512]` full)
  - `model.layers.{L}.self_attn.o_proj.weight`: `[2560, 8 * head_dim]` (`[2560, 2048]` sliding, `[2560, 4096]` full)
  - `model.layers.{L}.mlp.gate_proj.weight`: `[10240, 2560]`
  - `model.layers.{L}.mlp.up_proj.weight`: `[10240, 2560]`
  - `model.layers.{L}.mlp.down_proj.weight`: `[2560, 10240]`
  - `model.layers.{L}.per_layer_input_gate.weight`: `[256, 2560]`
  - `model.layers.{L}.per_layer_projection.weight`: `[2560, 256]`

- **Additional tensors on non-KV-shared layers (`L = 0..23` only, 3 tensors each)**:
  - `model.layers.{L}.self_attn.k_proj.weight`: `[2 * head_dim, 2560]` (`[512, 2560]` sliding, `[1024, 2560]` full)
  - `model.layers.{L}.self_attn.v_proj.weight`: `[2 * head_dim, 2560]` (`[512, 2560]` sliding, `[1024, 2560]` full)
  - `model.layers.{L}.self_attn.k_norm.weight`: `[head_dim]` (`[256]` sliding, `[512]` full)
  - *(Note: `v_norm` has `with_scale=False`, so it has **no** weight tensor.)*

- **KV-shared layers (`L = 24..41`)**: Do **not** have `k_proj`, `v_proj`, or `k_norm`.

---

## 3. Exact Gemma 4 Layer Math (`gemma4_text`)

### 3.1 RMSNorm (NO `+1` weight offset!)
Unlike Gemma 1/2/3, `Gemma4RMSNorm` uses direct multiplication by `weight` (initialized to `1.0`, **not** `1.0 + weight`):
```text
_norm(x) = x * pow(mean(x^2, dim=-1, keepdim=True) + 1e-6, -0.5)   # computed in f32
RMSNorm(x, weight) = _norm(x_f32) * weight_f32                     # if with_scale=True
RMSNorm_no_scale(x) = _norm(x_f32)                                 # if with_scale=False (v_norm)
```

### 3.2 Token Embeddings & Per-Layer Embeddings (PLE)
1. **Main token embedding**:
   ```text
   inputs_embeds = embed_tokens[input_ids] * sqrt(2560)   # 2560^0.5 = 50.59644256269407
   ```
2. **PLE token-identity lookup** (per token `t`, per layer `L = 0..41`):
   ```text
   ple_tok[t, L, :] = embed_tokens_per_layer[t, L*256 : (L+1)*256] * sqrt(256)   # 256^0.5 = 16.0
   ```
   *(In `cellgemma-q4-v1`, `embed_tokens_per_layer` is split into 42 per-layer tensors `model.layers.{L}.per_layer_embeddings.weight` of shape `[282240, 256]`.)*
3. **PLE context projection & combination**:
   ```text
   ple_proj = per_layer_model_projection(inputs_embeds) * (2560^-0.5)   # [seq, 42 * 256]
   ple_proj = reshape(ple_proj, [seq, 42, 256])
   ple_proj = RMSNorm(ple_proj, per_layer_projection_norm.weight)       # norm over 256
   per_layer_inputs = (ple_proj + ple_tok) * (2^-0.5)                   # 0.7071067811865476
   ```

### 3.3 Attention & KV-Sharing Mapping
- **Layer types**:
  - `full_attention` (`head_dim = 512`): layers `5, 11, 17, 23, 29, 35, 41`.
  - `sliding_attention` (`head_dim = 256`, `sliding_window = 512`): all other layers.
- **KV-Sharing (`num_kv_shared_layers = 18`, `first_kv_shared_layer_idx = 42 - 18 = 24`)**:
  - **Producer (`store`) layers**:
    - Layer **`22`** (`sliding_attention`) stores its post-norm, post-RoPE `key_states` and post-v_norm `value_states` as `shared_kv["sliding_attention"]`.
    - Layer **`23`** (`full_attention`) stores its post-norm, post-RoPE `key_states` and post-v_norm `value_states` as `shared_kv["full_attention"]`.
  - **Consumer (`reuse`) layers (`24..41`)**:
    - `sliding_attention` layers (`24..28, 30..34, 36..40`) reuse `shared_kv["sliding_attention"]` (from layer `22`).
    - `full_attention` layers (`29, 35, 41`) reuse `shared_kv["full_attention"]` (from layer `23`).
    - Consumer layers do **not** write to the KV cache.
- **Attention scaling**:
  - **`scaling = 1.0`** (NOT `1 / sqrt(head_dim)`! QK-norm replaces `1/sqrt(d)` scaling).
- **Q / K / V projections & norms**:
  ```text
  q = q_proj(h).view(seq, 8, head_dim)
  q = RMSNorm(q, q_norm.weight)
  q = apply_rope(q, cos, sin)

  if is_kv_shared_layer:
      k, v = shared_kv[layer_type]
  else:
      k = k_proj(h).view(seq, 2, head_dim)
      v = v_proj(h).view(seq, 2, head_dim)     # attention_k_eq_v is false
      k = RMSNorm(k, k_norm.weight)
      k = apply_rope(k, cos, sin)
      v = RMSNorm_no_scale(v)                  # with_scale=False!
      # Update KV cache for this layer
      if is_store_layer (22 or 23):
          shared_kv[layer_type] = (k, v)
  ```
- **GQA**: `8` query heads, `2` KV heads (`num_key_value_groups = 4`).
- **Causal mask & sliding window**:
  - `sliding_attention`: causal AND `q_pos - k_pos < 512` (window of 512 tokens).
  - `full_attention`: causal over full sequence.
- **Output projection**: `attn_out = o_proj(attn_output.reshape(seq, 8 * head_dim))`.

### 3.4 RoPE (`default` and `proportional`)
- **Split-half rotation** (`apply_rotary_pos_emb`):
  ```text
  rotate_half(x) = cat([-x[..., head_dim/2 :], x[..., : head_dim/2]], dim=-1)
  emb = cat([freqs, freqs], dim=-1)   # freqs = pos[:, None] * inv_freq[None, :]
  out = (x * cos(emb)) + (rotate_half(x) * sin(emb))
  ```
- **`sliding_attention` (`rope_type: "default"`)**:
  - `head_dim = 256`, `rope_theta = 10000.0`
  - `inv_freq[i] = 1.0 / (10000.0 ** (2 * i / 256))` for `i = 0..127`
- **`full_attention` (`rope_type: "proportional"`)**:
  - `head_dim = 512`, `rope_theta = 1000000.0`, `partial_rotary_factor = 0.25`
  - `rope_angles = int(0.25 * 512 / 2) = 64`
  - For `i = 0..63`: `inv_freq[i] = 1.0 / (1000000.0 ** (2 * i / 512))` *(denominator is `head_dim = 512`)*
  - For `i = 64..255`: `inv_freq[i] = 0.0` *(NoPE on remaining 192 pairs; `cos = 1.0, sin = 0.0`)*

### 3.5 Decoder Layer Residual & MLP & PLE Gate
For layer `L = 0..41` with `per_layer_input = per_layer_inputs[:, L, :]` (`[seq, 256]`):
```text
# 1. Attention block
residual = hidden
h = RMSNorm(hidden, input_layernorm.weight)
h = self_attn(h, ...)
h = RMSNorm(h, post_attention_layernorm.weight)
hidden = residual + h

# 2. MLP (GeGLU with gelu_pytorch_tanh)
residual = hidden
h = RMSNorm(hidden, pre_feedforward_layernorm.weight)
h = down_proj(gelu_pytorch_tanh(gate_proj(h)) * up_proj(h))
h = RMSNorm(h, post_feedforward_layernorm.weight)
hidden = residual + h

# 3. PLE injection
residual = hidden
h = per_layer_input_gate(hidden)          # [seq, 256]
h = gelu_pytorch_tanh(h)
h = h * per_layer_input                   # elementwise [seq, 256]
h = per_layer_projection(h)               # [seq, 2560]
h = RMSNorm(h, post_per_layer_input_norm.weight)
hidden = residual + h

# 4. Layer scalar
hidden = hidden * layer_scalar            # scalar [1]
```

### 3.6 Final Norm, LM Head, and Logit Softcapping
```text
hidden = RMSNorm(hidden, model.norm.weight)
logits = hidden @ embed_tokens.weight.T   # tied lm_head, [seq, 282240]
logits = 30.0 * tanh(logits / 30.0)       # final_logit_softcapping = 30.0
```

---

## 4. Exact CellGemma Prompt Template & Sampling

### 4.1 Non-Conversational Turn Wrapper
Tokenize with `add_special_tokens=False` (so `<bos>` is not duplicated):
```text
<bos><|turn>user
{prompt}<turn|>
<|turn>model
```
Stop on `eos_token_id = 1` (`<eos>`) OR `<turn|>`.
Default sampling: `do_sample = true`, `temperature = 0.7`, `max_new_tokens = 8192`.

### 4.2 Prompt Body (`{prompt}`)
```text
{PREAMBLE}

{perturbation_text}

Source: {source_top_1000_genes}

Mean Global prediction: {baseline_top_1000_genes}
Target: 
```
Where `PREAMBLE` is exact:
```text
Examine how the single-cell sample, captured in 'Source:', responds transcriptionally to the perturbation under the stated experimental conditions. You are given the dataset-wide average prediction in 'Mean Global prediction:' and you need to predict the residual from that mean to the true final expression.
```
- **Perturbation formats**:
  - **Small molecule**:
    ```text
    Drug name: {name}
    Drug SMILES: {smiles}
    Concentration: {conc} {unit}
    ```
  - **CRISPR**: `Gene knockdown: {kg_sentences[GENE].strip()}`
  - **Cytokine**: `{GENE} {kg_sentences[GENE].strip()}`
  - **Clinical**: plain-text treatment name
  - **Combinatorial**: concatenate perturbation blocks sequentially (separated by `\n` or `\n\n`).
- **`Source:`**: top 1,000 uppercase HGNC genes with `ctrl_expr > 0`, sorted descending by `ctrl_expr`, space-separated.
- **`Mean Global prediction:`**: `baseline = max(0.0, ctrl_expr + mean_delta_global)`, top 1,000 genes with `baseline > 0`, sorted descending, space-separated.

---

## 5. Stage 2 `ExpressionDecoder` Math (`decoders/<dataset>/`)

13 datasets: `dong`, `emeraldbay`, `hepg2`, `jurkat`, `k562`, `l1000`, `norman`, `parse`, `rpe1`, `sciplex`, `tahoe`, `tisch`, `vcc`.

### 5.1 Parsing Stage 1 Output
Split generated text by whitespace:
- `up = [t[1:].upper() for t in tokens if t.startswith("+") and t[1:].upper() in gene_to_idx]`
- `down = [t[1:].upper() for t in tokens if t.startswith("-") and t[1:].upper() in gene_to_idx]`
Order is preserved (`rank = 0, 1, ...`).

### 5.2 Feature Vector (`input_dim = 12`, plus `ctrl = baseline[idx]` -> `13` inputs)
For each gene in `up` (`is_up = 1.0`) and `down` (`is_up = 0.0`) at index `rank` (`0..len-1`):
```text
features = [is_up, float(rank), float(len(up)), float(len(down)), 0, 0, 0, 0, 0, 0, 0, 1]
x_in = concat(features, [baseline[idx]])   # shape [13]
```

### 5.3 MLP Forward (`hidden_dims = [32, 32, 32]`, `max_exp_arg = 88.0`, `eps = 1e-6`)
1. `BatchNorm1d(13)` in eval mode:
   ```text
   y = ((x_in - running_mean) / sqrt(running_var + 1e-5)) * weight + bias
   ```
2. `3x (Linear -> ReLU)` -> `Linear(32, 1)` producing scalar `x`.
3. Clamped ELU-like baseline-preserving activation:
   ```text
   ctrl = baseline[idx]
   ctrl_safe = ctrl - (eps if x >= 0 else -eps)
   exp_term = min(x / ctrl_safe, 88.0)
   neg_delta = ctrl_safe * (exp(exp_term) - 1.0)
   delta = (x if x > 0 else neg_delta) + eps
   ```
4. Reconstruction:
   ```text
   predicted_expr[idx] = baseline[idx] + delta   # for non-DEGs, residual_vec[idx] = 0.0
   predicted_lfc = predicted_expr - ctrl_expr
   ```
