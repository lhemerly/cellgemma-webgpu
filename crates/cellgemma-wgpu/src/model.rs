use crate::context::GpuContext;
use crate::pipelines::{
    ElemParams, EmbedParams, FlashAttnParams, KvUpdateParams, MatmulParams, Pipelines,
    RmsNormParams, RopeParams, UniformArena,
};
use crate::{Result, WgpuError};
use cellgemma_core::config::{Gemma4Config, LayerType};
use cellgemma_core::manifest::{Dtype, Q4Manifest};
use half::f16;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};
use wgpu::util::DeviceExt;

pub const MAX_PREFILL_CHUNK: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PleMode {
    Gpu,
    Cpu,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VramStats {
    #[serde(rename = "weightsBytes")]
    pub weights_bytes: u64,
    #[serde(rename = "pleBytes")]
    pub ple_bytes: u64,
    #[serde(rename = "kvCacheBytes")]
    pub kv_cache_bytes: u64,
    #[serde(rename = "scratchBytes")]
    pub scratch_bytes: u64,
    #[serde(rename = "totalAllocatedBytes")]
    pub total_allocated_bytes: u64,
    #[serde(rename = "budgetBytes")]
    pub budget_bytes: u64,
    #[serde(rename = "pleMode")]
    pub ple_mode: PleMode,
}

struct EmbedPart {
    buffer: wgpu::Buffer,
    row_offset: usize,
    num_rows: usize,
}

// In a browser keep the large packed tables outside the Wasm32 linear heap.
#[cfg(not(target_arch = "wasm32"))]
type CpuPleTable = Vec<u8>;
#[cfg(target_arch = "wasm32")]
type CpuPleTable = js_sys::Uint8Array;

#[cfg(not(target_arch = "wasm32"))]
fn store_cpu_ple(bytes: &[u8]) -> CpuPleTable { bytes.to_vec() }

#[cfg(target_arch = "wasm32")]
fn store_cpu_ple(bytes: &[u8]) -> CpuPleTable {
    let table = js_sys::Uint8Array::new_with_length(bytes.len() as u32);
    table.copy_from(bytes);
    table
}

enum PleTableStorage {
    Gpu(Vec<Vec<EmbedPart>>),
    Cpu(Vec<CpuPleTable>),
}

struct LayerWeights {
    input_layernorm: wgpu::Buffer,
    post_attention_layernorm: wgpu::Buffer,
    pre_feedforward_layernorm: wgpu::Buffer,
    post_feedforward_layernorm: wgpu::Buffer,
    post_per_layer_input_norm: wgpu::Buffer,
    layer_scalar: f32,

    q_proj: wgpu::Buffer,
    q_norm: wgpu::Buffer,
    o_proj: wgpu::Buffer,

    k_proj: Option<wgpu::Buffer>,
    v_proj: Option<wgpu::Buffer>,
    k_norm: Option<wgpu::Buffer>,

    gate_proj: wgpu::Buffer,
    up_proj: wgpu::Buffer,
    down_proj: wgpu::Buffer,

    per_layer_input_gate: wgpu::Buffer,
    per_layer_projection: wgpu::Buffer,
}

struct KvCacheLayer {
    k_buf: wgpu::Buffer,
    v_buf: wgpu::Buffer,
    capacity: usize,
    sliding_window: usize,
}

struct ScratchBuffers {
    token_ids: wgpu::Buffer,
    hidden: wgpu::Buffer,
    norm_buf: wgpu::Buffer,
    q_buf: wgpu::Buffer,
    k_buf: wgpu::Buffer,
    v_buf: wgpu::Buffer,
    attn_out: wgpu::Buffer,
    proj_out: wgpu::Buffer,
    mlp_gate: wgpu::Buffer,
    mlp_up: wgpu::Buffer,
    ple_proj: wgpu::Buffer,
    ple_tmp: wgpu::Buffer,
    ple_tok: wgpu::Buffer,
    ple_layer: wgpu::Buffer,
    logits: wgpu::Buffer,
    logits_readback: wgpu::Buffer,
    dummy_f32: wgpu::Buffer,
    total_bytes: u64,
}

fn create_storage_buf(device: &wgpu::Device, label: &str, bytes: &[u8]) -> (wgpu::Buffer, u64) {
    let aligned_len = ((bytes.len() + 3) / 4) * 4;
    let buf = if aligned_len == bytes.len() {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        })
    } else {
        let mut padded = Vec::with_capacity(aligned_len);
        padded.extend_from_slice(bytes);
        padded.resize(aligned_len, 0);
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: &padded,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        })
    };
    (buf, aligned_len as u64)
}

fn create_rw_buf(device: &wgpu::Device, label: &str, size_bytes: u64) -> (wgpu::Buffer, u64) {
    let aligned = ((size_bytes + 3) / 4) * 4;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: aligned,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    (buf, aligned)
}

pub struct Gemma4WeightsBuilder {
    ctx: Arc<GpuContext>,
    manifest: Q4Manifest,
    ple_mode: PleMode,
    gpu_buffers: HashMap<String, wgpu::Buffer>,
    cpu_ple: HashMap<usize, CpuPleTable>,
    layer_scalars: HashMap<usize, f32>,
    weights_bytes: u64,
    ple_bytes: u64,
}

impl Gemma4WeightsBuilder {
    pub fn new(ctx: Arc<GpuContext>, manifest: Q4Manifest, ple_mode: PleMode) -> Self {
        Self {
            ctx,
            manifest,
            ple_mode,
            gpu_buffers: HashMap::new(),
            cpu_ple: HashMap::new(),
            layer_scalars: HashMap::new(),
            weights_bytes: 0,
            ple_bytes: 0,
        }
    }

    pub fn ingest_shard(&mut self, shard_file: &str, shard_bytes: &[u8]) -> Result<()> {
        let dtype = self.checked_dtype()?;
        for t in self.manifest.tensors.iter().filter(|t| t.shard == shard_file) {
            let start = usize::try_from(t.offset).map_err(|_| WgpuError::Checkpoint(t.name.clone()))?;
            let end = start.checked_add(usize::try_from(t.bytes).map_err(|_| WgpuError::Checkpoint(t.name.clone()))?)
                .ok_or_else(|| WgpuError::Checkpoint(t.name.clone()))?;
            let slice = shard_bytes.get(start..end).ok_or_else(|| WgpuError::Checkpoint(format!(
                "tensor {} is out of bounds in shard {}", t.name, shard_file
            )))?;
            if t.shape.len() == 2 {
                let [rows, cols] = [t.shape[0], t.shape[1]];
                let expected = rows.checked_mul(cols / 32).and_then(|n| n.checked_mul(matrix_block_bytes(dtype)));
                if t.dtype != dtype || rows == 0 || cols == 0 || cols % 32 != 0 || expected != Some(slice.len()) {
                    return Err(WgpuError::Checkpoint(format!("matrix {} does not match its format and shape", t.name)));
                }
            } else if t.dtype != Dtype::F32 &&
                !(t.dtype == Dtype::F16 && parse_layer_scalar_name(&t.name).is_some()) {
                return Err(WgpuError::Checkpoint(format!("invalid scalar/vector type for {}", t.name)));
            }
            if t.bytes.next_multiple_of(4) > u64::from(self.ctx.device.limits().max_storage_buffer_binding_size) {
                return Err(WgpuError::Checkpoint(format!("{} exceeds this device's buffer binding limit", t.name)));
            }
            if let Some(layer_idx) = parse_ple_layer_name(&t.name) {
                match self.ple_mode {
                    PleMode::Gpu => {
                        let (buf, sz) = create_storage_buf(&self.ctx.device, &t.name, slice);
                        self.ple_bytes += sz;
                        self.gpu_buffers.insert(t.name.clone(), buf);
                    }
                    PleMode::Cpu => {
                        if t.shape.as_slice() != [self.manifest.config.vocab_size, self.manifest.config.hidden_size_per_layer_input] {
                            return Err(WgpuError::Checkpoint(format!("invalid CPU PLE table {}", t.name)));
                        }
                        self.cpu_ple.insert(layer_idx, store_cpu_ple(slice));
                    }
                }
                continue;
            }

            if let Some(layer_idx) = parse_layer_scalar_name(&t.name) {
                let val = match t.dtype {
                    Dtype::F32 if slice.len() >= 4 => {
                        f32::from_le_bytes(slice[0..4].try_into().unwrap())
                    }
                    Dtype::F16 if slice.len() >= 2 => {
                        f16::from_le_bytes(slice[0..2].try_into().unwrap()).to_f32()
                    }
                    _ => 1.0,
                };
                self.layer_scalars.insert(layer_idx, val);
                continue;
            }

            let (buf, sz) = create_storage_buf(&self.ctx.device, &t.name, slice);
            self.weights_bytes += sz;
            self.gpu_buffers.insert(t.name.clone(), buf);
        }
        Ok(())
    }

    fn checked_dtype(&self) -> Result<Dtype> {
        let dtype = self.manifest.matrix_dtype().ok_or_else(|| WgpuError::Checkpoint(
            format!("unsupported format {}", self.manifest.format)))?;
        if dtype == Dtype::BF16 && matches!(self.ple_mode, PleMode::Cpu) {
            return Err(WgpuError::Checkpoint("original BF16 requires GPU placement (use a GPU with sufficient memory)".into()));
        }
        Ok(dtype)
    }

    pub fn vram_so_far(&self) -> VramStats {
        VramStats {
            weights_bytes: self.weights_bytes,
            ple_bytes: self.ple_bytes,
            kv_cache_bytes: 0,
            scratch_bytes: 0,
            total_allocated_bytes: self.weights_bytes + self.ple_bytes,
            budget_bytes: self.ctx.summary.estimated_vram_bytes,
            ple_mode: self.ple_mode,
        }
    }

    pub fn build(mut self, max_full_kv_len: usize) -> Result<Gemma4GpuModel> {
        let cfg = self.manifest.config.clone();
        let device = &self.ctx.device;

        let dtype = self.checked_dtype()?;
        let embed_parts = take_table_parts(
            &self.manifest, &mut self.gpu_buffers, "model.embed_tokens.weight",
            cfg.vocab_size, cfg.hidden_size,
        )?;

        let take_buf = |map: &mut HashMap<String, wgpu::Buffer>, name: &str| -> Result<wgpu::Buffer> {
            map.remove(name)
                .ok_or_else(|| WgpuError::MissingTensor(name.to_string()))
        };

        let per_layer_model_projection =
            take_buf(&mut self.gpu_buffers, "model.per_layer_model_projection.weight")?;
        let per_layer_projection_norm =
            take_buf(&mut self.gpu_buffers, "model.per_layer_projection_norm.weight")?;
        let final_norm = take_buf(&mut self.gpu_buffers, "model.norm.weight")?;

        let ple_tables = match self.ple_mode {
            PleMode::Gpu => {
                let mut bufs = Vec::with_capacity(cfg.num_hidden_layers);
                for l in 0..cfg.num_hidden_layers {
                    let name = format!("model.layers.{l}.per_layer_embeddings.weight");
                    bufs.push(take_table_parts(&self.manifest, &mut self.gpu_buffers, &name, cfg.vocab_size, cfg.hidden_size_per_layer_input)?);
                }
                PleTableStorage::Gpu(bufs)
            }
            PleMode::Cpu => {
                let mut vecs = Vec::with_capacity(cfg.num_hidden_layers);
                for l in 0..cfg.num_hidden_layers {
                    let v = self.cpu_ple.remove(&l).ok_or_else(|| {
                        WgpuError::MissingTensor(format!("model.layers.{l}.per_layer_embeddings.weight"))
                    })?;
                    vecs.push(v);
                }
                PleTableStorage::Cpu(vecs)
            }
        };

        let first_shared = cfg.num_unique_kv_layers();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let pfx = format!("model.layers.{l}");
            let is_kv_producer = l < first_shared;
            layers.push(LayerWeights {
                input_layernorm: take_buf(&mut self.gpu_buffers, &format!("{pfx}.input_layernorm.weight"))?,
                post_attention_layernorm: take_buf(
                    &mut self.gpu_buffers,
                    &format!("{pfx}.post_attention_layernorm.weight"),
                )?,
                pre_feedforward_layernorm: take_buf(
                    &mut self.gpu_buffers,
                    &format!("{pfx}.pre_feedforward_layernorm.weight"),
                )?,
                post_feedforward_layernorm: take_buf(
                    &mut self.gpu_buffers,
                    &format!("{pfx}.post_feedforward_layernorm.weight"),
                )?,
                post_per_layer_input_norm: take_buf(
                    &mut self.gpu_buffers,
                    &format!("{pfx}.post_per_layer_input_norm.weight"),
                )?,
                layer_scalar: self.layer_scalars.get(&l).copied().unwrap_or(1.0),
                q_proj: take_buf(&mut self.gpu_buffers, &format!("{pfx}.self_attn.q_proj.weight"))?,
                q_norm: take_buf(&mut self.gpu_buffers, &format!("{pfx}.self_attn.q_norm.weight"))?,
                o_proj: take_buf(&mut self.gpu_buffers, &format!("{pfx}.self_attn.o_proj.weight"))?,
                k_proj: if is_kv_producer {
                    Some(take_buf(&mut self.gpu_buffers, &format!("{pfx}.self_attn.k_proj.weight"))?)
                } else {
                    None
                },
                v_proj: if is_kv_producer {
                    Some(take_buf(&mut self.gpu_buffers, &format!("{pfx}.self_attn.v_proj.weight"))?)
                } else {
                    None
                },
                k_norm: if is_kv_producer {
                    Some(take_buf(&mut self.gpu_buffers, &format!("{pfx}.self_attn.k_norm.weight"))?)
                } else {
                    None
                },
                gate_proj: take_buf(&mut self.gpu_buffers, &format!("{pfx}.mlp.gate_proj.weight"))?,
                up_proj: take_buf(&mut self.gpu_buffers, &format!("{pfx}.mlp.up_proj.weight"))?,
                down_proj: take_buf(&mut self.gpu_buffers, &format!("{pfx}.mlp.down_proj.weight"))?,
                per_layer_input_gate: take_buf(
                    &mut self.gpu_buffers,
                    &format!("{pfx}.per_layer_input_gate.weight"),
                )?,
                per_layer_projection: take_buf(
                    &mut self.gpu_buffers,
                    &format!("{pfx}.per_layer_projection.weight"),
                )?,
            });
        }

        // Allocate KV cache for the 24 unique KV producer layers (f16 packed into u32)
        let mut kv_caches = Vec::with_capacity(first_shared);
        let mut kv_cache_bytes = 0u64;
        for l in 0..first_shared {
            let lt = cfg.layer_type(l);
            let head_dim = cfg.layer_head_dim(l);
            let (capacity, sliding_window) = match lt {
                LayerType::SlidingAttention => (cfg.sliding_window, cfg.sliding_window),
                LayerType::FullAttention => (max_full_kv_len, 0),
            };
            // f16 packed in u32 => 2 bytes per element
            let bytes = (capacity * cfg.num_key_value_heads * head_dim * 2) as u64;
            let (k_buf, kb) = create_rw_buf(device, &format!("kv_k_{l}"), bytes);
            let (v_buf, vb) = create_rw_buf(device, &format!("kv_v_{l}"), bytes);
            kv_cache_bytes += kb + vb;
            kv_caches.push(KvCacheLayer {
                k_buf,
                v_buf,
                capacity,
                sliding_window,
            });
        }

        // Allocate scratch buffers for MAX_PREFILL_CHUNK tokens
        let c = MAX_PREFILL_CHUNK as u64;
        let h = cfg.hidden_size as u64;
        let inter = cfg.intermediate_size as u64;
        let max_q_dim = (cfg.num_attention_heads * cfg.global_head_dim) as u64;
        let max_kv_dim = (cfg.num_key_value_heads * cfg.global_head_dim) as u64;
        let ple_total = (cfg.num_hidden_layers * cfg.hidden_size_per_layer_input) as u64;

        let mut scratch_bytes = 0u64;
        let mut alloc = |label: &str, sz: u64| -> wgpu::Buffer {
            let (b, s) = create_rw_buf(device, label, sz);
            scratch_bytes += s;
            b
        };

        let token_ids = alloc("scratch_token_ids", c * 4);
        let hidden = alloc("scratch_hidden", c * h * 4);
        let norm_buf = alloc("scratch_norm", c * h * 4);
        let q_buf = alloc("scratch_q", c * max_q_dim * 4);
        let k_buf = alloc("scratch_k", c * max_kv_dim * 4);
        let v_buf = alloc("scratch_v", c * max_kv_dim * 4);
        let attn_out = alloc("scratch_attn_out", c * max_q_dim * 4);
        let proj_out = alloc("scratch_proj_out", c * h * 4);
        let mlp_gate = alloc("scratch_mlp_gate", c * inter * 4);
        let mlp_up = alloc("scratch_mlp_up", c * inter * 4);
        let ple_proj = alloc("scratch_ple_proj", c * ple_total * 4);
        let ple_tmp = alloc("scratch_ple_tmp", c * ple_total * 4);
        let ple_tok = alloc("scratch_ple_tok", c * ple_total * 4);
        let ple_layer = alloc("scratch_ple_layer", c * cfg.hidden_size_per_layer_input as u64 * 4);
        let logits = alloc("scratch_logits", cfg.vocab_size as u64 * 4);

        let readback_sz = cfg.vocab_size as u64 * 4;
        let logits_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("logits_readback"),
            size: readback_sz,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        scratch_bytes += readback_sz;

        let (dummy_f32, dummy_sz) = create_storage_buf(device, "dummy_f32", &[0u8; 16]);
        scratch_bytes += dummy_sz;

        let arena = UniformArena::new(device, 2048);
        scratch_bytes += 2048 * 256;

        let pipelines = Pipelines::for_weights(device, dtype);

        Ok(Gemma4GpuModel {
            ctx: self.ctx,
            cfg,
            dtype,
            pipelines,
            embed_parts,
            per_layer_model_projection,
            per_layer_projection_norm,
            final_norm,
            ple_tables,
            layers,
            kv_caches,
            arena,
            scratch: ScratchBuffers {
                token_ids,
                hidden,
                norm_buf,
                q_buf,
                k_buf,
                v_buf,
                attn_out,
                proj_out,
                mlp_gate,
                mlp_up,
                ple_proj,
                ple_tmp,
                ple_tok,
                ple_layer,
                logits,
                logits_readback,
                dummy_f32,
                total_bytes: scratch_bytes,
            },
            weights_bytes: self.weights_bytes,
            ple_bytes: self.ple_bytes,
            kv_cache_bytes,
        })
    }
}

pub struct Gemma4GpuModel {
    pub ctx: Arc<GpuContext>,
    pub cfg: Gemma4Config,
    dtype: Dtype,
    pipelines: Pipelines,
    embed_parts: Vec<EmbedPart>,
    per_layer_model_projection: wgpu::Buffer,
    per_layer_projection_norm: wgpu::Buffer,
    final_norm: wgpu::Buffer,
    ple_tables: PleTableStorage,
    layers: Vec<LayerWeights>,
    kv_caches: Vec<KvCacheLayer>,
    arena: UniformArena,
    scratch: ScratchBuffers,
    weights_bytes: u64,
    ple_bytes: u64,
    kv_cache_bytes: u64,
}

impl Gemma4GpuModel {
    pub fn vram_stats(&self) -> VramStats {
        let ple_mode = match self.ple_tables {
            PleTableStorage::Gpu(_) => PleMode::Gpu,
            PleTableStorage::Cpu(_) => PleMode::Cpu,
        };
        VramStats {
            weights_bytes: self.weights_bytes,
            ple_bytes: self.ple_bytes,
            kv_cache_bytes: self.kv_cache_bytes,
            scratch_bytes: self.scratch.total_bytes,
            total_allocated_bytes: self.weights_bytes
                + self.ple_bytes
                + self.kv_cache_bytes
                + self.scratch.total_bytes,
            budget_bytes: self.ctx.summary.estimated_vram_bytes,
            ple_mode,
        }
    }

    pub fn reset_kv_cache(&self) {
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("reset_kv"),
            });
        for kv in &self.kv_caches {
            encoder.clear_buffer(&kv.k_buf, 0, None);
            encoder.clear_buffer(&kv.v_buf, 0, None);
        }
        self.ctx.queue.submit(Some(encoder.finish()));
    }

    /// Runs a chunk of tokens (1 <= tokens.len() <= MAX_PREFILL_CHUNK) starting at `pos_offset`.
    /// If `compute_logits` is true, computes and returns logits for the LAST token in `tokens`.
    pub async fn forward_chunk(
        &mut self,
        tokens: &[u32],
        pos_offset: usize,
        compute_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let seq_len = tokens.len();
        assert!(seq_len >= 1 && seq_len <= MAX_PREFILL_CHUNK);

        self.ctx
            .queue
            .write_buffer(&self.scratch.token_ids, 0, bytemuck::cast_slice(tokens));

        // If PLE is CPU-resident, dequantize only the requested token rows on CPU and upload [seq_len, 42, 256]
        if let PleTableStorage::Cpu(ref cpu_tables) = self.ple_tables {
            let ple_dim = self.cfg.hidden_size_per_layer_input;
            let num_layers = self.cfg.num_hidden_layers;
            let mut ple_host = vec![0.0f32; seq_len * num_layers * ple_dim];
            let scale = (ple_dim as f32).sqrt();
            let row_bytes = ple_dim / 32 * matrix_block_bytes(self.dtype);
            #[cfg(target_arch = "wasm32")]
            let mut js_row = vec![0u8; row_bytes];
            for (t_idx, &tok) in tokens.iter().enumerate() {
                let row = tok as usize;
                for (l_idx, table) in cpu_tables.iter().enumerate() {
                    let row_off = row * row_bytes;
                    let dst_off = (t_idx * num_layers + l_idx) * ple_dim;
                    #[cfg(not(target_arch = "wasm32"))]
                    let row_data = &table[row_off..row_off + row_bytes];
                    #[cfg(target_arch = "wasm32")]
                    let row_data = {
                        table.subarray(row_off as u32, (row_off + row_bytes) as u32).copy_to(&mut js_row);
                        &js_row
                    };
                    dequant_row_scaled(
                        self.dtype,
                        row_data,
                        &mut ple_host[dst_off..dst_off + ple_dim],
                        scale,
                    );
                }
            }
            self.ctx
                .queue
                .write_buffer(&self.scratch.ple_tok, 0, bytemuck::cast_slice(&ple_host));
        }

        self.arena.clear();
        let mut pe = PassEncoder {
            device: &self.ctx.device,
            pipelines: &self.pipelines,
            arena: &mut self.arena,
            rms_norm_eps: self.cfg.rms_norm_eps,
        };
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("forward_chunk"),
            });
        let mut pass = encoder.begin_compute_pass(&Default::default());

        let hidden_size = self.cfg.hidden_size as u32;
        let ple_dim = self.cfg.hidden_size_per_layer_input as u32;
        let num_layers = self.cfg.num_hidden_layers as u32;
        let ple_total = num_layers * ple_dim;
        let m_u32 = seq_len as u32;

        // 1. Token embeddings: embed_tokens[token_ids] * sqrt(2560)
        {
            let scale = (self.cfg.hidden_size as f32).sqrt();
            for part in &self.embed_parts {
                let off = pe.arena.push(&EmbedParams {
                    seq_len: m_u32,
                    dim: hidden_size,
                    row_offset: part.row_offset as u32,
                    num_rows: part.num_rows as u32,
                    scale,
                    out_stride: hidden_size,
                    out_offset: 0,
                    _pad2: 0,
                });
                let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.pipelines.bgl_embed,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &pe.arena.buffer,
                                offset: 0,
                                size: std::num::NonZeroU64::new(std::mem::size_of::<EmbedParams>() as u64),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.scratch.token_ids.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: part.buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.scratch.hidden.as_entire_binding(),
                        },
                    ],
                });
                pass.set_pipeline(&self.pipelines.embed_q4);
                pass.set_bind_group(0, &bg, &[off]);
                pass.dispatch_workgroups(hidden_size / 32, m_u32, 1);
            }
        }

        // 2. PLE token lookup (if GPU mode) + PLE projection + combination
        if let PleTableStorage::Gpu(ref gpu_tables) = self.ple_tables {
            let scale = (self.cfg.hidden_size_per_layer_input as f32).sqrt();
            for (l_idx, parts) in gpu_tables.iter().enumerate() {
                for part in parts {
                let off = pe.arena.push(&EmbedParams {
                    seq_len: m_u32,
                    dim: ple_dim,
                    row_offset: part.row_offset as u32,
                    num_rows: part.num_rows as u32,
                    scale,
                    out_stride: ple_total,
                    out_offset: (l_idx as u32) * ple_dim,
                    _pad2: 0,
                });
                let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.pipelines.bgl_embed,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &pe.arena.buffer,
                                offset: 0,
                                size: std::num::NonZeroU64::new(std::mem::size_of::<EmbedParams>() as u64),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.scratch.token_ids.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: part.buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.scratch.ple_tok.as_entire_binding(),
                        },
                    ],
                });
                pass.set_pipeline(&self.pipelines.embed_q4);
                pass.set_bind_group(0, &bg, &[off]);
                pass.dispatch_workgroups(ple_dim / 32, m_u32, 1);
                }
            }
        }

        // ple_proj = per_layer_model_projection(hidden) * (2560^-0.5)
        pe.encode_matmul(
            &mut pass,
            m_u32,
            ple_total,
            hidden_size,
            0,
            &self.scratch.hidden,
            &self.per_layer_model_projection,
            &self.scratch.ple_tmp,
        );
        pe.encode_elem(
            &mut pass,
            &self.pipelines.scale_inplace,
            m_u32 * ple_total,
            (self.cfg.hidden_size as f32).powf(-0.5),
            0,
            0,
            &self.scratch.ple_tmp,
            &self.scratch.dummy_f32,
        );
        pe.encode_rmsnorm(
            &mut pass,
            m_u32 * num_layers,
            ple_dim,
            true,
            &self.scratch.ple_tmp,
            &self.per_layer_projection_norm,
            &self.scratch.ple_proj,
        );
        pe.encode_elem(
            &mut pass,
            &self.pipelines.add_then_scale_inplace,
            m_u32 * ple_total,
            std::f32::consts::FRAC_1_SQRT_2,
            0,
            0,
            &self.scratch.ple_proj,
            &self.scratch.ple_tok,
        );

        // 3. 42 Transformer Layers
        let first_shared = self.cfg.num_unique_kv_layers();
        for l_idx in 0..self.cfg.num_hidden_layers {
            let layer = &self.layers[l_idx];
            let lt = self.cfg.layer_type(l_idx);
            let head_dim = self.cfg.layer_head_dim(l_idx) as u32;
            let q_dim = (self.cfg.num_attention_heads as u32) * head_dim;
            let kv_dim = (self.cfg.num_key_value_heads as u32) * head_dim;
            let kv_src = self.cfg.kv_source_layer(l_idx);
            let kv = &self.kv_caches[kv_src];

            // 3a. Attention block
            pe.encode_rmsnorm(
                &mut pass,
                m_u32,
                hidden_size,
                true,
                &self.scratch.hidden,
                &layer.input_layernorm,
                &self.scratch.norm_buf,
            );
            pe.encode_matmul(
                &mut pass,
                m_u32,
                q_dim,
                hidden_size,
                0,
                &self.scratch.norm_buf,
                &layer.q_proj,
                &self.scratch.attn_out,
            );
            pe.encode_rmsnorm(
                &mut pass,
                m_u32 * (self.cfg.num_attention_heads as u32),
                head_dim,
                true,
                &self.scratch.attn_out,
                &layer.q_norm,
                &self.scratch.q_buf,
            );
            let (rope_theta, rotary_dim) = match lt {
                LayerType::SlidingAttention => (self.cfg.sliding_rope_theta, head_dim),
                LayerType::FullAttention => (
                    self.cfg.full_rope_theta,
                    ((head_dim as f32) * self.cfg.full_partial_rotary_factor) as u32,
                ),
            };
            pe.encode_rope(
                &mut pass,
                m_u32,
                self.cfg.num_attention_heads as u32,
                head_dim,
                rotary_dim,
                pos_offset as u32,
                rope_theta,
                &self.scratch.q_buf,
            );

            if l_idx < first_shared {
                let k_proj = layer.k_proj.as_ref().unwrap();
                let v_proj = layer.v_proj.as_ref().unwrap();
                let k_norm = layer.k_norm.as_ref().unwrap();

                pe.encode_matmul(
                    &mut pass,
                    m_u32,
                    kv_dim,
                    hidden_size,
                    0,
                    &self.scratch.norm_buf,
                    k_proj,
                    &self.scratch.attn_out,
                );
                pe.encode_rmsnorm(
                    &mut pass,
                    m_u32 * (self.cfg.num_key_value_heads as u32),
                    head_dim,
                    true,
                    &self.scratch.attn_out,
                    k_norm,
                    &self.scratch.k_buf,
                );
                pe.encode_rope(
                    &mut pass,
                    m_u32,
                    self.cfg.num_key_value_heads as u32,
                    head_dim,
                    rotary_dim,
                    pos_offset as u32,
                    rope_theta,
                    &self.scratch.k_buf,
                );
                pe.encode_matmul(
                    &mut pass,
                    m_u32,
                    kv_dim,
                    hidden_size,
                    0,
                    &self.scratch.norm_buf,
                    v_proj,
                    &self.scratch.attn_out,
                );
                pe.encode_rmsnorm(
                    &mut pass,
                    m_u32 * (self.cfg.num_key_value_heads as u32),
                    head_dim,
                    false,
                    &self.scratch.attn_out,
                    &self.scratch.dummy_f32,
                    &self.scratch.v_buf,
                );
                pe.encode_kv_update(
                    &mut pass,
                    m_u32,
                    self.cfg.num_key_value_heads as u32,
                    head_dim,
                    pos_offset as u32,
                    kv.capacity as u32,
                    &self.scratch.k_buf,
                    &self.scratch.v_buf,
                    &kv.k_buf,
                    &kv.v_buf,
                );
            }

            pe.encode_flash_attention(
                &mut pass,
                m_u32,
                pos_offset as u32,
                self.cfg.num_attention_heads as u32,
                self.cfg.num_key_value_heads as u32,
                head_dim,
                kv.capacity as u32,
                kv.sliding_window as u32,
                &self.scratch.q_buf,
                &kv.k_buf,
                &kv.v_buf,
                &self.scratch.attn_out,
            );
            pe.encode_matmul(
                &mut pass,
                m_u32,
                hidden_size,
                q_dim,
                0,
                &self.scratch.attn_out,
                &layer.o_proj,
                &self.scratch.norm_buf,
            );
            pe.encode_rmsnorm(
                &mut pass,
                m_u32,
                hidden_size,
                true,
                &self.scratch.norm_buf,
                &layer.post_attention_layernorm,
                &self.scratch.proj_out,
            );
            pe.encode_elem(
                &mut pass,
                &self.pipelines.add_scaled_inplace,
                m_u32 * hidden_size,
                1.0,
                0,
                0,
                &self.scratch.hidden,
                &self.scratch.proj_out,
            );

            // 3b. MLP block (GeGLU)
            let inter = self.cfg.intermediate_size as u32;
            pe.encode_rmsnorm(
                &mut pass,
                m_u32,
                hidden_size,
                true,
                &self.scratch.hidden,
                &layer.pre_feedforward_layernorm,
                &self.scratch.norm_buf,
            );
            pe.encode_matmul(
                &mut pass,
                m_u32,
                inter,
                hidden_size,
                0,
                &self.scratch.norm_buf,
                &layer.gate_proj,
                &self.scratch.mlp_gate,
            );
            pe.encode_matmul(
                &mut pass,
                m_u32,
                inter,
                hidden_size,
                0,
                &self.scratch.norm_buf,
                &layer.up_proj,
                &self.scratch.mlp_up,
            );
            pe.encode_elem(
                &mut pass,
                &self.pipelines.geglu_inplace,
                m_u32 * inter,
                0.0,
                0,
                0,
                &self.scratch.mlp_gate,
                &self.scratch.mlp_up,
            );
            pe.encode_matmul(
                &mut pass,
                m_u32,
                hidden_size,
                inter,
                0,
                &self.scratch.mlp_gate,
                &layer.down_proj,
                &self.scratch.norm_buf,
            );
            pe.encode_rmsnorm(
                &mut pass,
                m_u32,
                hidden_size,
                true,
                &self.scratch.norm_buf,
                &layer.post_feedforward_layernorm,
                &self.scratch.proj_out,
            );
            pe.encode_elem(
                &mut pass,
                &self.pipelines.add_scaled_inplace,
                m_u32 * hidden_size,
                1.0,
                0,
                0,
                &self.scratch.hidden,
                &self.scratch.proj_out,
            );

            // 3c. PLE injection
            pe.encode_matmul(
                &mut pass,
                m_u32,
                ple_dim,
                hidden_size,
                0,
                &self.scratch.hidden,
                &layer.per_layer_input_gate,
                &self.scratch.mlp_gate, // reuse mlp_gate as [M, 256] buffer
            );
            pe.encode_elem(
                &mut pass,
                &self.pipelines.gather_ple_layer,
                m_u32 * ple_dim,
                0.0,
                ple_total,
                (l_idx as u32) * ple_dim,
                &self.scratch.ple_layer,
                &self.scratch.ple_proj,
            );
            pe.encode_elem(
                &mut pass,
                &self.pipelines.geglu_inplace,
                m_u32 * ple_dim,
                0.0,
                0,
                0,
                &self.scratch.mlp_gate,
                &self.scratch.ple_layer,
            );
            pe.encode_matmul(
                &mut pass,
                m_u32,
                hidden_size,
                ple_dim,
                0,
                &self.scratch.mlp_gate,
                &layer.per_layer_projection,
                &self.scratch.norm_buf,
            );
            pe.encode_rmsnorm(
                &mut pass,
                m_u32,
                hidden_size,
                true,
                &self.scratch.norm_buf,
                &layer.post_per_layer_input_norm,
                &self.scratch.proj_out,
            );
            pe.encode_elem(
                &mut pass,
                &self.pipelines.add_scaled_inplace,
                m_u32 * hidden_size,
                1.0,
                0,
                0,
                &self.scratch.hidden,
                &self.scratch.proj_out,
            );

            // 3d. Layer scalar
            if (layer.layer_scalar - 1.0).abs() > 1e-7 {
                pe.encode_elem(
                    &mut pass,
                    &self.pipelines.scale_inplace,
                    m_u32 * hidden_size,
                    layer.layer_scalar,
                    0,
                    0,
                    &self.scratch.hidden,
                    &self.scratch.dummy_f32,
                );
            }
        }

        drop(pass);

        // 4. Final norm + tied LM head + softcap (only for the last token if compute_logits)
        if compute_logits {
            let last_tok_byte_off = ((seq_len - 1) * self.cfg.hidden_size * 4) as u64;
            if seq_len > 1 {
                encoder.copy_buffer_to_buffer(
                    &self.scratch.hidden,
                    last_tok_byte_off,
                    &self.scratch.proj_out,
                    0,
                    (self.cfg.hidden_size * 4) as u64,
                );
            }
            let mut pass = encoder.begin_compute_pass(&Default::default());
            if seq_len > 1 {
                pe.encode_rmsnorm(
                    &mut pass,
                    1,
                    hidden_size,
                    true,
                    &self.scratch.proj_out,
                    &self.final_norm,
                    &self.scratch.norm_buf,
                );
            } else {
                pe.encode_rmsnorm(
                    &mut pass,
                    1,
                    hidden_size,
                    true,
                    &self.scratch.hidden,
                    &self.final_norm,
                    &self.scratch.norm_buf,
                );
            }

            for part in &self.embed_parts {
                pe.encode_matmul(
                    &mut pass,
                    1,
                    part.num_rows as u32,
                    hidden_size,
                    part.row_offset as u32,
                    &self.scratch.norm_buf,
                    &part.buffer,
                    &self.scratch.logits,
                );
            }
            pe.encode_elem(
                &mut pass,
                &self.pipelines.softcap_inplace,
                self.cfg.vocab_size as u32,
                self.cfg.final_logit_softcapping,
                0,
                0,
                &self.scratch.logits,
                &self.scratch.dummy_f32,
            );
            drop(pass);
            encoder.copy_buffer_to_buffer(
                &self.scratch.logits,
                0,
                &self.scratch.logits_readback,
                0,
                (self.cfg.vocab_size * 4) as u64,
            );
        }

        self.arena.upload(&self.ctx.queue);
        self.ctx.queue.submit(Some(encoder.finish()));

        if compute_logits {
            let logits = self.read_logits_async().await?;
            Ok(Some(logits))
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            self.ctx.device.poll(wgpu::Maintain::Wait);
            Ok(None)
        }
    }

    async fn read_logits_async(&self) -> Result<Vec<f32>> {
        let slice = self.scratch.logits_readback.slice(..);
        let state = Arc::new(Mutex::new((None, None::<Waker>)));
        let state_cb = state.clone();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let mut guard = state_cb.lock().unwrap();
            guard.0 = Some(res);
            if let Some(w) = guard.1.take() {
                w.wake();
            }
        });

        #[cfg(not(target_arch = "wasm32"))]
        self.ctx.device.poll(wgpu::Maintain::Wait);

        MapFuture { state }.await.map_err(|e| WgpuError::Readback(format!("{e:?}")))?;

        let data = slice.get_mapped_range();
        let floats: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        self.scratch.logits_readback.unmap();
        Ok(floats)
    }
}

struct PassEncoder<'a> {
    device: &'a wgpu::Device,
    pipelines: &'a Pipelines,
    arena: &'a mut UniformArena,
    rms_norm_eps: f32,
}

impl<'a> PassEncoder<'a> {
    #[allow(clippy::too_many_arguments)]
    fn encode_matmul(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        m: u32,
        n: u32,
        k: u32,
        out_row_offset: u32,
        x_buf: &wgpu::Buffer,
        w_buf: &wgpu::Buffer,
        y_buf: &wgpu::Buffer,
    ) {
        let off = self.arena.push(&MatmulParams {
            m,
            n,
            k,
            out_row_offset,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipelines.bgl_matmul,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.arena.buffer,
                        offset: 0,
                        size: std::num::NonZeroU64::new(std::mem::size_of::<MatmulParams>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: w_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: y_buf.as_entire_binding(),
                },
            ],
        });
        if m == 1 {
            pass.set_pipeline(&self.pipelines.gemv_q4);
            pass.set_bind_group(0, &bg, &[off]);
            let wg_x = n.min(65535);
            let wg_y = (n + 65534) / 65535;
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        } else {
            pass.set_pipeline(&self.pipelines.gemm_q4);
            pass.set_bind_group(0, &bg, &[off]);
            let wg_x = n.min(65535);
            let wg_y = (n + 65534) / 65535;
            let wg_z = (m + 7) / 8;
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rmsnorm(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        num_rows: u32,
        dim: u32,
        with_scale: bool,
        x_buf: &wgpu::Buffer,
        w_buf: &wgpu::Buffer,
        out_buf: &wgpu::Buffer,
    ) {
        let off = self.arena.push(&RmsNormParams {
            num_rows,
            dim,
            eps: self.rms_norm_eps,
            with_scale: u32::from(with_scale),
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipelines.bgl_rmsnorm,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.arena.buffer,
                        offset: 0,
                        size: std::num::NonZeroU64::new(std::mem::size_of::<RmsNormParams>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: w_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });
        pass.set_pipeline(&self.pipelines.rmsnorm);
        pass.set_bind_group(0, &bg, &[off]);
        let wg_x = num_rows.min(65535);
        let wg_y = (num_rows + 65534) / 65535;
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rope(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        seq_len: u32,
        num_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        pos_offset: u32,
        rope_theta: f32,
        data_buf: &wgpu::Buffer,
    ) {
        let off = self.arena.push(&RopeParams {
            seq_len,
            num_heads,
            head_dim,
            rotary_dim,
            pos_offset,
            rope_theta,
            _pad0: 0,
            _pad1: 0,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipelines.bgl_rope,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.arena.buffer,
                        offset: 0,
                        size: std::num::NonZeroU64::new(std::mem::size_of::<RopeParams>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: data_buf.as_entire_binding(),
                },
            ],
        });
        pass.set_pipeline(&self.pipelines.apply_rope);
        pass.set_bind_group(0, &bg, &[off]);
        let half_rot = rotary_dim / 2;
        pass.dispatch_workgroups((half_rot + 63) / 64, seq_len * num_heads, 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_kv_update(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        seq_len: u32,
        num_kv_heads: u32,
        head_dim: u32,
        pos_offset: u32,
        kv_capacity: u32,
        k_in: &wgpu::Buffer,
        v_in: &wgpu::Buffer,
        k_cache: &wgpu::Buffer,
        v_cache: &wgpu::Buffer,
    ) {
        let off = self.arena.push(&KvUpdateParams {
            seq_len,
            num_kv_heads,
            head_dim,
            pos_offset,
            kv_capacity,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipelines.bgl_kv_update,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.arena.buffer,
                        offset: 0,
                        size: std::num::NonZeroU64::new(std::mem::size_of::<KvUpdateParams>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: k_in.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: v_in.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: k_cache.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: v_cache.as_entire_binding(),
                },
            ],
        });
        pass.set_pipeline(&self.pipelines.kv_update);
        pass.set_bind_group(0, &bg, &[off]);
        pass.dispatch_workgroups(((head_dim / 2) + 63) / 64, seq_len * num_kv_heads, 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_flash_attention(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        q_len: u32,
        pos_offset: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        kv_capacity: u32,
        sliding_window: u32,
        q_buf: &wgpu::Buffer,
        k_cache: &wgpu::Buffer,
        v_cache: &wgpu::Buffer,
        out_buf: &wgpu::Buffer,
    ) {
        let off = self.arena.push(&FlashAttnParams {
            q_len,
            pos_offset,
            num_q_heads,
            num_kv_heads,
            head_dim,
            kv_capacity,
            sliding_window,
            _pad0: 0,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipelines.bgl_flash_attn,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.arena.buffer,
                        offset: 0,
                        size: std::num::NonZeroU64::new(std::mem::size_of::<FlashAttnParams>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: q_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: k_cache.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: v_cache.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });
        pass.set_pipeline(&self.pipelines.flash_attention);
        pass.set_bind_group(0, &bg, &[off]);
        pass.dispatch_workgroups(q_len, num_q_heads, 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_elem(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        pipeline: &wgpu::ComputePipeline,
        len: u32,
        scalar: f32,
        stride: u32,
        offset: u32,
        a_buf: &wgpu::Buffer,
        b_buf: &wgpu::Buffer,
    ) {
        let off = self.arena.push(&ElemParams {
            len,
            scalar,
            stride,
            offset,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipelines.bgl_elem,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.arena.buffer,
                        offset: 0,
                        size: std::num::NonZeroU64::new(std::mem::size_of::<ElemParams>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: b_buf.as_entire_binding(),
                },
            ],
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bg, &[off]);
        let groups = (len + 63) / 64;
        let wg_x = groups.min(65535);
        let wg_y = (groups + 65534) / 65535;
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }
}

struct MapFuture {
    state: Arc<Mutex<(Option<std::result::Result<(), wgpu::BufferAsyncError>>, Option<Waker>)>>,
}

impl Future for MapFuture {
    type Output = std::result::Result<(), wgpu::BufferAsyncError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut guard = self.state.lock().unwrap();
        if let Some(res) = guard.0.take() {
            Poll::Ready(res)
        } else {
            guard.1 = Some(cx.waker().clone());
            Poll::Pending
        }
    }
}

fn parse_ple_layer_name(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("model.layers.")?;
    let idx_str = rest.strip_suffix(".per_layer_embeddings.weight")?;
    idx_str.parse().ok()
}

fn parse_layer_scalar_name(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("model.layers.")?;
    let idx_str = rest.strip_suffix(".layer_scalar")?;
    idx_str.parse().ok()
}

fn matrix_block_bytes(dtype: Dtype) -> usize {
    match dtype {
        Dtype::Q4_0 => 18,
        Dtype::Q8_0 => 34,
        Dtype::BF16 => 64,
        _ => unreachable!("not a matrix format"),
    }
}

fn take_table_parts(
    manifest: &Q4Manifest, buffers: &mut HashMap<String, wgpu::Buffer>, name: &str, rows: usize, cols: usize,
) -> Result<Vec<EmbedPart>> {
    let prefix = format!("{name}.part");
    let mut infos: Vec<_> = manifest.tensors.iter().filter(|t| t.name == name || t.name.starts_with(&prefix)).collect();
    infos.sort_by_key(|t| t.row_offset.unwrap_or(0));
    let mut parts = Vec::with_capacity(infos.len());
    let mut offset = 0usize;
    for info in infos {
        if info.shape.len() != 2 || info.shape[1] != cols || info.row_offset.unwrap_or(0) != offset
            || info.shape[0] > rows - offset {
            return Err(WgpuError::Checkpoint(format!("invalid table partition {}", info.name)));
        }
        let buffer = buffers.remove(&info.name).ok_or_else(|| WgpuError::MissingTensor(info.name.clone()))?;
        parts.push(EmbedPart { buffer, row_offset: offset, num_rows: info.shape[0] });
        offset += info.shape[0];
    }
    if offset != rows || parts.is_empty() {
        return Err(WgpuError::Checkpoint(format!("incomplete table {name}")));
    }
    Ok(parts)
}

fn dequant_row_scaled(dtype: Dtype, src: &[u8], dst: &mut [f32], scale: f32) {
    let block_bytes = matrix_block_bytes(dtype);
    for (blk, out_blk) in src.chunks_exact(block_bytes).zip(dst.chunks_exact_mut(32)) {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32() * scale;
        if dtype == Dtype::Q8_0 {
            for (out, &q) in out_blk.iter_mut().zip(&blk[2..]) {
                *out = f32::from(q as i8) * d;
            }
            continue;
        }
        for j in 0..16 {
            let byte = blk[2 + j];
            let q0 = ((byte & 0x0F) as i32) - 8;
            let q1 = ((byte >> 4) as i32) - 8;
            out_blk[2 * j] = (q0 as f32) * d;
            out_blk[2 * j + 1] = (q1 as f32) * d;
        }
    }
}
