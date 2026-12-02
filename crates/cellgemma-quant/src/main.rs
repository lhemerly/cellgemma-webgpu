use half::{bf16, f16};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const QK4_0: usize = 32;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Precision { Q4, Q8, Bf16 }

impl Precision {
    fn block_bytes(self) -> usize {
        match self { Self::Q4 => 18, Self::Q8 => 34, Self::Bf16 => 64 }
    }
    fn dtype(self) -> &'static str {
        match self { Self::Q4 => "Q4_0", Self::Q8 => "Q8_0", Self::Bf16 => "BF16" }
    }
    fn format(self) -> &'static str {
        match self { Self::Q4 => "cellgemma-q4-v1", Self::Q8 => "cellgemma-q8-v1", Self::Bf16 => "cellgemma-bf16-v1" }
    }
    fn parse(value: &str) -> Option<Self> {
        match value { "q4" => Some(Self::Q4), "q8" => Some(Self::Q8), "bf16" => Some(Self::Bf16), _ => None }
    }
}
const ALIGNMENT: usize = 256;
const MAX_SHARD_BYTES: usize = 134_217_728; // 128 MiB

const DATASETS: &[&str] = &[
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
];

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct SafetensorMeta {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Debug, Serialize, Deserialize)]
struct Manifest {
    format: String,
    model_id: String,
    block_size: usize,
    alignment: usize,
    max_shard_bytes: usize,
    total_bytes: u64,
    config: ManifestConfig,
    shards: Vec<ShardInfo>,
    tensors: Vec<TensorInfo>,
    assets: AssetsInfo,
}

#[derive(Debug, Serialize, Deserialize)]
struct ManifestConfig {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    global_head_dim: usize,
    hidden_size_per_layer_input: usize,
    num_kv_shared_layers: usize,
    sliding_window: usize,
    rms_norm_eps: f64,
    final_logit_softcapping: f64,
    tie_word_embeddings: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct ShardInfo {
    file: String,
    bytes: usize,
    sha256: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct TensorInfo {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    shard: String,
    offset: usize,
    bytes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    row_offset: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    total_shape: Option<Vec<usize>>,
}

#[derive(Debug, Serialize, Deserialize)]
struct AssetsInfo {
    tokenizer: String,
    controls_sample: String,
    kg_sentences: String,
    decoders_dir: String,
    datasets: Vec<String>,
}

struct SafetensorsReader {
    path: PathBuf,
    data_offset: u64,
    tensors: HashMap<String, SafetensorMeta>,
}

impl SafetensorsReader {
    fn open(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)
            .map_err(|e| format!("read header len {}: {e}", path.display()))?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let mut header_buf = vec![0u8; header_len];
        f.read_exact(&mut header_buf)
            .map_err(|e| format!("read header {}: {e}", path.display()))?;
        let raw_map: HashMap<String, serde_json::Value> = serde_json::from_slice(&header_buf)
            .map_err(|e| format!("parse header {}: {e}", path.display()))?;
        let mut tensors = HashMap::new();
        for (k, v) in raw_map {
            if k == "__metadata__" {
                continue;
            }
            let meta: SafetensorMeta =
                serde_json::from_value(v).map_err(|e| format!("tensor meta {k}: {e}"))?;
            tensors.insert(k, meta);
        }
        Ok(Self {
            path: path.to_path_buf(),
            data_offset: 8 + header_len as u64,
            tensors,
        })
    }

    fn read_tensor_bytes(&self, name: &str) -> Result<(SafetensorMeta, Vec<u8>), String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor {name} not found in {}", self.path.display()))?;
        let len = meta.data_offsets[1] - meta.data_offsets[0];
        let mut f = File::open(&self.path).map_err(|e| format!("open {}: {e}", self.path.display()))?;
        f.seek(SeekFrom::Start(self.data_offset + meta.data_offsets[0] as u64))
            .map_err(|e| format!("seek {name}: {e}"))?;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf).map_err(|e| format!("read {name}: {e}"))?;
        Ok((
            SafetensorMeta {
                dtype: meta.dtype.clone(),
                shape: meta.shape.clone(),
                data_offsets: meta.data_offsets,
            },
            buf,
        ))
    }
}

struct ShardWriter {
    out_dir: PathBuf,
    shards: Vec<ShardInfo>,
    current_idx: usize,
    current_file: Option<BufWriter<File>>,
    current_bytes: usize,
    current_hasher: Sha256,
}

impl ShardWriter {
    fn new(out_dir: &Path) -> Self {
        Self {
            out_dir: out_dir.to_path_buf(),
            shards: Vec::new(),
            current_idx: 0,
            current_file: None,
            current_bytes: 0,
            current_hasher: Sha256::new(),
        }
    }

    fn open_next_shard(&mut self) -> Result<(), String> {
        self.finish_current_shard()?;
        let name = format!("shard-{:03}.bin", self.current_idx);
        let path = self.out_dir.join(&name);
        let file = File::create(&path).map_err(|e| format!("create {}: {e}", path.display()))?;
        self.current_file = Some(BufWriter::with_capacity(4 * 1024 * 1024, file));
        self.current_bytes = 0;
        self.current_hasher = Sha256::new();
        Ok(())
    }

    fn finish_current_shard(&mut self) -> Result<(), String> {
        if let Some(mut w) = self.current_file.take() {
            w.flush().map_err(|e| format!("flush shard: {e}"))?;
            let name = format!("shard-{:03}.bin", self.current_idx);
            let hash = format!("{:x}", self.current_hasher.clone().finalize());
            assert!(
                self.current_bytes <= MAX_SHARD_BYTES,
                "Shard {} exceeded {} bytes: {}",
                name,
                MAX_SHARD_BYTES,
                self.current_bytes
            );
            self.shards.push(ShardInfo {
                file: name,
                bytes: self.current_bytes,
                sha256: hash,
            });
            self.current_idx += 1;
            self.current_bytes = 0;
        }
        Ok(())
    }

    fn write_tensor(&mut self, data: &[u8]) -> Result<(String, usize), String> {
        if data.len() > MAX_SHARD_BYTES {
            return Err(format!(
                "Single tensor ({} bytes) exceeds MAX_SHARD_BYTES ({})",
                data.len(),
                MAX_SHARD_BYTES
            ));
        }
        if self.current_file.is_none() {
            self.open_next_shard()?;
        }
        let aligned = (self.current_bytes + ALIGNMENT - 1) & !(ALIGNMENT - 1);
        if aligned + data.len() > MAX_SHARD_BYTES {
            self.open_next_shard()?;
        }
        let offset = (self.current_bytes + ALIGNMENT - 1) & !(ALIGNMENT - 1);
        let pad = offset - self.current_bytes;
        let writer = self.current_file.as_mut().unwrap();
        if pad > 0 {
            let zeros = vec![0u8; pad];
            writer.write_all(&zeros).map_err(|e| format!("write pad: {e}"))?;
            self.current_hasher.update(&zeros);
            self.current_bytes += pad;
        }
        writer.write_all(data).map_err(|e| format!("write data: {e}"))?;
        self.current_hasher.update(data);
        self.current_bytes += data.len();
        let shard_name = format!("shard-{:03}.bin", self.current_idx);
        Ok((shard_name, offset))
    }
}

#[inline]
fn decode_elem_f32(raw: &[u8], idx: usize, dtype: &str) -> Result<f32, String> {
    let val = match dtype {
        "BF16" => {
            let b = [raw[2 * idx], raw[2 * idx + 1]];
            bf16::from_le_bytes(b).to_f32()
        }
        "F16" => {
            let b = [raw[2 * idx], raw[2 * idx + 1]];
            f16::from_le_bytes(b).to_f32()
        }
        "F32" => {
            let b = [raw[4 * idx], raw[4 * idx + 1], raw[4 * idx + 2], raw[4 * idx + 3]];
            f32::from_le_bytes(b)
        }
        other => return Err(format!("Unsupported dtype: {other}")),
    };
    if !val.is_finite() {
        return Err(format!("Non-finite value {val} at index {idx}"));
    }
    Ok(val)
}

fn pack_rows(raw: &[u8], dtype: &str, rows: usize, cols: usize, precision: Precision) -> Result<Vec<u8>, String> {
    if cols % QK4_0 != 0 {
        return Err(format!("cols {cols} is not divisible by {QK4_0}"));
    }
    let blocks_per_row = cols / QK4_0;
    let block_bytes = precision.block_bytes();
    let row_out_bytes = blocks_per_row * block_bytes;
    let elem_bytes = match dtype {
        "BF16" | "F16" => 2,
        "F32" => 4,
        other => return Err(format!("Unsupported dtype {other}")),
    };
    let expected_raw = rows * cols * elem_bytes;
    if raw.len() != expected_raw {
        return Err(format!(
            "Raw buffer size mismatch: got {}, expected {} ({rows}x{cols} {dtype})",
            raw.len(),
            expected_raw
        ));
    }

    if precision == Precision::Bf16 {
        if dtype != "BF16" { return Err(format!("Lossless BF16 packing requires BF16 input, got {dtype}")); }
        return Ok(raw.to_vec());
    }
    let qmax = if precision == Precision::Q8 { 127.0 } else { 7.0 };
    let mut out = vec![0u8; rows * row_out_bytes];
    out.par_chunks_mut(row_out_bytes)
        .enumerate()
        .try_for_each(|(r, out_row)| -> Result<(), String> {
            let row_elem_base = r * cols;
            for b in 0..blocks_per_row {
                let mut vals = [0.0f32; QK4_0];
                let mut amax = 0.0f32;
                let base = row_elem_base + b * QK4_0;
                for i in 0..QK4_0 {
                    let v = decode_elem_f32(raw, base + i, dtype)?;
                    vals[i] = v;
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
                let d_f16 = if amax == 0.0 {
                    f16::ZERO
                } else {
                    f16::from_f32(amax / qmax)
                };
                let d_f32 = d_f16.to_f32();
                if !d_f32.is_finite() {
                    return Err(format!("Non-finite weight scale at row {r} block {b}"));
                }
                let inv_d = if d_f32 != 0.0 { 1.0 / d_f32 } else { 0.0 };

                let blk = &mut out_row[b * block_bytes..(b + 1) * block_bytes];
                blk[0..2].copy_from_slice(&d_f16.to_le_bytes());
                if precision == Precision::Q8 {
                    for (byte, &v) in blk[2..].iter_mut().zip(&vals) {
                        *byte = ((v * inv_d).round() as i32).clamp(-127, 127) as i8 as u8;
                    }
                    continue;
                }
                for j in 0..16 {
                    let q0 = ((vals[2 * j] * inv_d).round() as i32 + 8).clamp(0, 15) as u8;
                    let q1 = ((vals[2 * j + 1] * inv_d).round() as i32 + 8).clamp(0, 15) as u8;
                    blk[2 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                }
            }
            Ok(())
        })?;
    Ok(out)
}

fn convert_to_f32_bytes(raw: &[u8], dtype: &str, count: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(count * 4);
    for i in 0..count {
        let v = decode_elem_f32(raw, i, dtype)?;
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

fn copy_assets(raw_dir: &Path, out_dir: &Path) -> Result<(), String> {
    for fname in ["config.json", "tokenizer.json", "controls_sample.json", "kg_sentences.json"] {
        let src = raw_dir.join(fname);
        let dst = out_dir.join(fname);
        fs::copy(&src, &dst)
            .map_err(|e| format!("copy {} -> {}: {e}", src.display(), dst.display()))?;
        println!("Copied asset {}", fname);
    }
    for ds in DATASETS {
        let ds_out = out_dir.join("decoders").join(ds);
        fs::create_dir_all(&ds_out).map_err(|e| format!("mkdir {}: {e}", ds_out.display()))?;
        for f in ["config.json", "mean_delta_global.json", "model.safetensors"] {
            let src = raw_dir.join("decoders").join(ds).join(f);
            let dst = ds_out.join(f);
            fs::copy(&src, &dst)
                .map_err(|e| format!("copy {} -> {}: {e}", src.display(), dst.display()))?;
        }
    }
    println!("Copied all 13 decoders/");
    Ok(())
}

fn verify_quantized_output(out_dir: &Path) -> Result<(), String> {
    let manifest_path = out_dir.join("manifest.json");
    let manifest_bytes = fs::read(&manifest_path)
        .map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
    let manifest: Manifest = serde_json::from_slice(&manifest_bytes)
        .map_err(|e| format!("parse manifest.json: {e}"))?;

    let precision = [Precision::Q4, Precision::Q8, Precision::Bf16]
        .into_iter().find(|p| p.format() == manifest.format)
        .ok_or_else(|| format!("Unexpected format: {}", manifest.format))?;

    let mut shard_sizes = HashMap::new();
    for s in &manifest.shards {
        let p = out_dir.join(&s.file);
        let meta = fs::metadata(&p).map_err(|e| format!("stat {}: {e}", p.display()))?;
        let actual = meta.len() as usize;
        if actual == 0 || actual > MAX_SHARD_BYTES || actual != s.bytes {
            return Err(format!(
                "Invalid shard {}: actual={}, manifest={}, max={}",
                s.file, actual, s.bytes, MAX_SHARD_BYTES
            ));
        }
        shard_sizes.insert(s.file.clone(), actual);
    }

    for t in &manifest.tensors {
        let shard_sz = shard_sizes
            .get(&t.shard)
            .ok_or_else(|| format!("Tensor {} references missing shard {}", t.name, t.shard))?;
        if t.offset % ALIGNMENT != 0 || t.offset + t.bytes > *shard_sz {
            return Err(format!(
                "Tensor {} out of bounds or unaligned in {}: offset={}, bytes={}, shard_sz={}",
                t.name, t.shard, t.offset, t.bytes, shard_sz
            ));
        }
        let mut f = File::open(out_dir.join(&t.shard)).map_err(|e| format!("open {}: {e}", t.shard))?;
        f.seek(SeekFrom::Start(t.offset as u64)).map_err(|e| format!("seek: {e}"))?;
        let mut buf = vec![0u8; t.bytes];
        f.read_exact(&mut buf).map_err(|e| format!("read {}: {e}", t.name))?;

        if t.dtype == precision.dtype() {
            if t.shape.len() != 2 || t.shape[1] % 32 != 0 { return Err(format!("Invalid matrix shape: {}", t.name)); }
            let rows = t.shape[0];
            let cols = t.shape[1];
            let expected = rows * (cols / QK4_0) * precision.block_bytes();
            if t.bytes != expected {
                return Err(format!("{} size mismatch: {} != {}", t.name, t.bytes, expected));
            }
            if precision == Precision::Bf16 {
                if buf.chunks_exact(2).any(|b| !bf16::from_le_bytes([b[0], b[1]]).is_finite()) {
                    return Err(format!("Non-finite BF16 weight in {}", t.name));
                }
            } else if buf.chunks_exact(precision.block_bytes()).any(|b| !f16::from_le_bytes([b[0], b[1]]).is_finite()) {
                return Err(format!("Non-finite weight scale in {}", t.name));
            }
        } else if t.dtype == "F32" {
            for ch in buf.chunks_exact(4) {
                let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                if !v.is_finite() {
                    return Err(format!("Non-finite F32 value in {}", t.name));
                }
            }
        } else {
            return Err(format!("Unexpected dtype {} for {}", t.dtype, t.name));
        }
    }

    println!(
        "Verification PASSED: {} shards (all <= 128 MiB), {} tensors, total_bytes={} ({:.2} GiB), all finite/non-empty.",
        manifest.shards.len(),
        manifest.tensors.len(),
        manifest.total_bytes,
        manifest.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    Ok(())
}

fn run_quantize(raw_dir: &Path, out_dir: &Path, precision: Precision) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;

    let index_path = raw_dir.join("model.safetensors.index.json");
    let index: SafetensorsIndex = serde_json::from_slice(
        &fs::read(&index_path).map_err(|e| format!("read {}: {e}", index_path.display()))?,
    )
    .map_err(|e| format!("parse index: {e}"))?;

    let mut readers: HashMap<String, SafetensorsReader> = HashMap::new();
    for shard_name in index.weight_map.values() {
        if !readers.contains_key(shard_name) {
            let p = raw_dir.join(shard_name);
            readers.insert(shard_name.clone(), SafetensorsReader::open(&p)?);
        }
    }

    let mut writer = ShardWriter::new(out_dir);
    let mut tensors_out: Vec<TensorInfo> = Vec::new();

    // 1. Split the tied embedding matrix on whole rows within storage limits.
    {
        let name = "model.embed_tokens.weight";
        let shard_file = &index.weight_map[name];
        let (meta, raw) = readers[shard_file].read_tensor_bytes(name)?;
        assert_eq!(meta.shape, vec![282240, 2560]);
        let elem_bytes = 2; // BF16
        let cols = 2560;
        let num_parts = match precision { Precision::Q4 => 4, Precision::Q8 => 8, Precision::Bf16 => 12 };
        let part_rows = 282240 / num_parts;
        let part_raw_bytes = part_rows * cols * elem_bytes;
        for part in 0..num_parts {
            let row_offset = part * part_rows;
            let slice = &raw[part * part_raw_bytes..(part + 1) * part_raw_bytes];
            let qdata = pack_rows(slice, &meta.dtype, part_rows, cols, precision)?;
            let qlen = qdata.len();
            let (shard, offset) = writer.write_tensor(&qdata)?;
            let part_name = format!("{name}.part{part}");
            println!("Quantized {part_name} -> {shard} @ {offset} ({qlen} bytes)");
            tensors_out.push(TensorInfo {
                name: part_name,
                dtype: precision.dtype().to_string(),
                shape: vec![part_rows, cols],
                shard,
                offset,
                bytes: qlen,
                row_offset: Some(row_offset),
                total_shape: Some(vec![282240, 2560]),
            });
        }
    }

    // 2. Split model.embed_tokens_per_layer.weight [282240, 10752] into 42 per-layer [282240, 256]
    {
        let name = "model.embed_tokens_per_layer.weight";
        let shard_file = &index.weight_map[name];
        let reader = &readers[shard_file];
        let meta = reader.tensors.get(name).ok_or("missing embed_tokens_per_layer")?;
        assert_eq!(meta.shape, vec![282240, 10752]);
        let vocab = 282240usize;
        let num_layers = 42usize;
        let ple_dim = 256usize;
        let total_cols = num_layers * ple_dim;
        let blocks_per_layer_row = ple_dim / QK4_0;
        let layer_q_bytes = vocab * blocks_per_layer_row * precision.block_bytes();
        let mut layer_q_bufs: Vec<Vec<u8>> = (0..num_layers).map(|_| vec![0u8; layer_q_bytes]).collect();

        // Stream in row chunks to keep memory low
        let chunk_rows = 4096usize;
        let mut f = File::open(&reader.path).map_err(|e| format!("open ple: {e}"))?;
        let base_off = reader.data_offset + meta.data_offsets[0] as u64;
        let row_raw_bytes = total_cols * 2;
        for r_start in (0..vocab).step_by(chunk_rows) {
            let r_count = (vocab - r_start).min(chunk_rows);
            f.seek(SeekFrom::Start(base_off + (r_start * row_raw_bytes) as u64))
                .map_err(|e| format!("seek ple: {e}"))?;
            let mut chunk_raw = vec![0u8; r_count * row_raw_bytes];
            f.read_exact(&mut chunk_raw).map_err(|e| format!("read ple: {e}"))?;

            layer_q_bufs.par_iter_mut().enumerate().try_for_each(|(l, out_buf)| -> Result<(), String> {
                let row_out_bytes = blocks_per_layer_row * precision.block_bytes();
                for dr in 0..r_count {
                    let r = r_start + dr;
                    let src_row_off = dr * row_raw_bytes + l * ple_dim * 2;
                    let src_slice = &chunk_raw[src_row_off..src_row_off + ple_dim * 2];
                    let q_row = pack_rows(src_slice, &meta.dtype, 1, ple_dim, precision)?;
                    let dst_off = r * row_out_bytes;
                    out_buf[dst_off..dst_off + row_out_bytes].copy_from_slice(&q_row);
                }
                Ok(())
            })?;
        }

        for (l, qdata) in layer_q_bufs.into_iter().enumerate() {
            let base = format!("model.layers.{l}.per_layer_embeddings.weight");
            let parts = if qdata.len() > MAX_SHARD_BYTES { 2 } else { 1 };
            let rows = vocab / parts;
            let row_bytes = blocks_per_layer_row * precision.block_bytes();
            for part in 0..parts {
                let qlen = rows * row_bytes;
                let start = part * qlen;
                let (shard, offset) = writer.write_tensor(&qdata[start..start + qlen])?;
                let name = if parts == 1 { base.clone() } else { format!("{base}.part{part}") };
                println!("Packed {name} -> {shard} @ {offset} ({qlen} bytes)");
                tensors_out.push(TensorInfo {
                    name, dtype: precision.dtype().to_string(), shape: vec![rows, ple_dim],
                    shard, offset, bytes: qlen,
                    row_offset: (parts > 1).then_some(part * rows),
                    total_shape: (parts > 1).then_some(vec![vocab, ple_dim]),
                });
            }
        }
    }

    // 3. All remaining tensors in sorted order
    let mut remaining: Vec<String> = index
        .weight_map
        .keys()
        .filter(|k| {
            *k != "model.embed_tokens.weight" && *k != "model.embed_tokens_per_layer.weight"
        })
        .cloned()
        .collect();
    remaining.sort();

    for name in remaining {
        let shard_file = &index.weight_map[&name];
        let (meta, raw) = readers[shard_file].read_tensor_bytes(&name)?;
        if meta.shape.len() == 2 {
            let rows = meta.shape[0];
            let cols = meta.shape[1];
            let qdata = pack_rows(&raw, &meta.dtype, rows, cols, precision)?;
            let qlen = qdata.len();
            let (shard, offset) = writer.write_tensor(&qdata)?;
            tensors_out.push(TensorInfo {
                name,
                dtype: precision.dtype().to_string(),
                shape: meta.shape,
                shard,
                offset,
                bytes: qlen,
                row_offset: None,
                total_shape: None,
            });
        } else {
            let count: usize = meta.shape.iter().product();
            let f32_bytes = convert_to_f32_bytes(&raw, &meta.dtype, count)?;
            let flen = f32_bytes.len();
            let (shard, offset) = writer.write_tensor(&f32_bytes)?;
            tensors_out.push(TensorInfo {
                name,
                dtype: "F32".to_string(),
                shape: meta.shape,
                shard,
                offset,
                bytes: flen,
                row_offset: None,
                total_shape: None,
            });
        }
    }

    writer.finish_current_shard()?;
    let total_bytes: u64 = writer.shards.iter().map(|s| s.bytes as u64).sum();

    let manifest = Manifest {
        format: precision.format().to_string(),
        model_id: "google/cellgemma-e4b".to_string(),
        block_size: QK4_0,
        alignment: ALIGNMENT,
        max_shard_bytes: MAX_SHARD_BYTES,
        total_bytes,
        config: ManifestConfig {
            vocab_size: 282240,
            hidden_size: 2560,
            intermediate_size: 10240,
            num_hidden_layers: 42,
            num_attention_heads: 8,
            num_key_value_heads: 2,
            head_dim: 256,
            global_head_dim: 512,
            hidden_size_per_layer_input: 256,
            num_kv_shared_layers: 18,
            sliding_window: 512,
            rms_norm_eps: 1e-6,
            final_logit_softcapping: 30.0,
            tie_word_embeddings: true,
        },
        shards: writer.shards,
        tensors: tensors_out,
        assets: AssetsInfo {
            tokenizer: "tokenizer.json".to_string(),
            controls_sample: "controls_sample.json".to_string(),
            kg_sentences: "kg_sentences.json".to_string(),
            decoders_dir: "decoders".to_string(),
            datasets: DATASETS.iter().map(|s| s.to_string()).collect(),
        },
    };

    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("serialize manifest: {e}"))?;
    fs::write(out_dir.join("manifest.json"), manifest_json)
        .map_err(|e| format!("write manifest.json: {e}"))?;

    copy_assets(raw_dir, out_dir)?;
    verify_quantized_output(out_dir)?;
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut raw_dir = PathBuf::from("models/cellgemma-e4b-raw");
    let mut out_dir = None;
    let mut precision = Precision::Q4;
    let mut verify_only = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--raw-dir" => {
                i += 1;
                raw_dir = PathBuf::from(&args[i]);
            }
            "--out-dir" => {
                i += 1;
                out_dir = args.get(i).map(PathBuf::from);
                if out_dir.is_none() { eprintln!("--out-dir requires a path"); std::process::exit(2); }
            }
            "--precision" => {
                i += 1;
                precision = args.get(i).and_then(|x| Precision::parse(x)).unwrap_or_else(|| {
                    eprintln!("--precision must be q4, q8 or bf16"); std::process::exit(2)
                });
            }
            "--verify-only" => {
                verify_only = true;
            }
            other => {
                eprintln!("Unknown arg: {other}");
                std::process::exit(1);
            }
        }
        i += 1;
    }

    let out_dir = out_dir.unwrap_or_else(|| PathBuf::from(format!("models/cellgemma-e4b-{}", match precision {
        Precision::Q4 => "q4", Precision::Q8 => "q8", Precision::Bf16 => "bf16",
    })));
    if !verify_only && out_dir.join("manifest.json").exists() {
        eprintln!("Refusing to overwrite a packaged model; choose an empty output directory.");
        std::process::exit(2);
    }
    let res = if verify_only {
        verify_quantized_output(&out_dir)
    } else {
        run_quantize(&raw_dir, &out_dir, precision)
    };
    if let Err(e) = res {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q4_0_roundtrip_and_layout() {
        let vals: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.1).collect();
        let mut raw = Vec::with_capacity(64);
        for &v in &vals {
            raw.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        let q = pack_rows(&raw, "BF16", 1, 32, Precision::Q4).unwrap();
        assert_eq!(q.len(), 18);

        let d = f16::from_le_bytes([q[0], q[1]]).to_f32();
        assert!(d.is_finite() && d > 0.0);
        for j in 0..16 {
            let byte = q[2 + j];
            let q0 = (byte & 0x0F) as i32 - 8;
            let q1 = (byte >> 4) as i32 - 8;
            let r0 = (q0 as f32) * d;
            let r1 = (q1 as f32) * d;
            assert!((r0 - vals[2 * j]).abs() < 0.25, "mismatch at {}: {} vs {}", 2 * j, r0, vals[2 * j]);
            assert!((r1 - vals[2 * j + 1]).abs() < 0.25, "mismatch at {}: {} vs {}", 2 * j + 1, r1, vals[2 * j + 1]);
        }
    }

    #[test]
    fn test_q8_0_signed_layout_and_bf16_losslessness() {
        let mut raw = Vec::new();
        for i in -16..16 {
            raw.extend_from_slice(&bf16::from_f32(i as f32).to_le_bytes());
        }
        let packed = pack_rows(&raw, "BF16", 1, 32, Precision::Q8).unwrap();
        assert_eq!(packed.len(), 34);
        assert_eq!(packed[2] as i8, -127);
        let scale = f16::from_le_bytes([packed[0], packed[1]]).to_f32();
        for (i, &byte) in packed[2..].iter().enumerate() {
            assert!(((byte as i8 as f32) * scale - (i as f32 - 16.0)).abs() < 0.07);
        }
        assert_eq!(pack_rows(&raw, "BF16", 1, 32, Precision::Bf16).unwrap(), raw);
    }

    #[test]
    fn test_q4_0_rejects_nan() {
        let mut raw = vec![0u8; 64];
        let nan_bytes = bf16::NAN.to_le_bytes();
        raw[0] = nan_bytes[0];
        raw[1] = nan_bytes[1];
        assert!(pack_rows(&raw, "BF16", 1, 32, Precision::Q4).is_err());
    }
}
