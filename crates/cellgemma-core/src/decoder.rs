use crate::{CellGemmaError, Result};
use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Deserialize)]
pub struct DecoderConfig {
    pub input_dim: usize,
    pub hidden_dims: Vec<usize>,
    #[serde(default = "default_max_exp_arg")]
    pub max_exp_arg: f32,
}

fn default_max_exp_arg() -> f32 {
    88.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecodedGene {
    pub gene: String,
    pub sign: String,
    pub rank: usize,
    #[serde(rename = "baselineExpr")]
    pub baseline_expr: f32,
    #[serde(rename = "predictedExpr")]
    pub predicted_expr: f32,
    #[serde(rename = "predictedLfc")]
    pub predicted_lfc: f32,
}

struct LinearLayer {
    in_features: usize,
    out_features: usize,
    weight: Vec<f32>, // [out_features, in_features]
    bias: Vec<f32>,   // [out_features]
}

impl LinearLayer {
    fn forward(&self, input: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.out_features);
        for o in 0..self.out_features {
            let row = &self.weight[o * self.in_features..(o + 1) * self.in_features];
            let mut sum = self.bias[o];
            for (w, x) in row.iter().zip(input.iter()) {
                sum += w * x;
            }
            out.push(sum);
        }
        out
    }
}

pub struct ExpressionDecoder {
    pub dataset: String,
    pub input_dim: usize,
    pub max_exp_arg: f32,
    bn_weight: Vec<f32>,
    bn_bias: Vec<f32>,
    bn_mean: Vec<f32>,
    bn_var: Vec<f32>,
    layers: Vec<LinearLayer>,
    pub mean_delta_global: HashMap<String, f32>,
}

#[derive(Deserialize)]
struct SafetensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

fn parse_safetensors_f32(bytes: &[u8]) -> Result<HashMap<String, (Vec<usize>, Vec<f32>)>> {
    if bytes.len() < 8 {
        return Err(CellGemmaError::Decoder("Safetensors file too short".into()));
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    if 8 + header_len > bytes.len() {
        return Err(CellGemmaError::Decoder("Invalid safetensors header length".into()));
    }
    let header_json = std::str::from_utf8(&bytes[8..8 + header_len])
        .map_err(|e| CellGemmaError::Decoder(format!("Invalid safetensors UTF-8: {e}")))?;
    let raw_map: HashMap<String, serde_json::Value> = serde_json::from_str(header_json)?;
    let data_base = 8 + header_len;

    let mut out = HashMap::new();
    for (name, val) in raw_map {
        if name == "__metadata__" || name.ends_with("num_batches_tracked") {
            continue;
        }
        let entry: SafetensorEntry = serde_json::from_value(val)?;
        let [start, end] = entry.data_offsets;
        if data_base + end > bytes.len() || start > end {
            return Err(CellGemmaError::Decoder(format!("Invalid offsets for {name}")));
        }
        let slice = &bytes[data_base + start..data_base + end];
        let floats: Vec<f32> = match entry.dtype.as_str() {
            "F32" => slice
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            "BF16" => slice
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes(c.try_into().unwrap()).to_f32())
                .collect(),
            "F16" => slice
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes(c.try_into().unwrap()).to_f32())
                .collect(),
            other => {
                return Err(CellGemmaError::Decoder(format!(
                    "Unsupported safetensors dtype {other} for {name}"
                )))
            }
        };
        out.insert(name, (entry.shape, floats));
    }
    Ok(out)
}

impl ExpressionDecoder {
    pub fn from_bytes(
        dataset: impl Into<String>,
        config_json: &[u8],
        safetensors_bytes: &[u8],
        mean_delta_json: &[u8],
    ) -> Result<Self> {
        let cfg: DecoderConfig = serde_json::from_slice(config_json)?;
        let tensors = parse_safetensors_f32(safetensors_bytes)?;
        let raw_deltas: HashMap<String, f32> = serde_json::from_slice(mean_delta_json)?;
        let mean_delta_global = raw_deltas
            .into_iter()
            .map(|(k, v)| (k.to_uppercase(), v))
            .collect();

        let get_vec = |names: &[&str]| -> Result<Vec<f32>> {
            for &n in names {
                if let Some((_, v)) = tensors.get(n) {
                    return Ok(v.clone());
                }
            }
            Err(CellGemmaError::Decoder(format!(
                "Missing tensor {:?}",
                names
            )))
        };

        let bn_weight = get_vec(&["bn0.weight", "mlp.0.weight"])?;
        let bn_bias = get_vec(&["bn0.bias", "mlp.0.bias"])?;
        let bn_mean = get_vec(&["bn0.running_mean", "mlp.0.running_mean"])?;
        let bn_var = get_vec(&["bn0.running_var", "mlp.0.running_var"])?;

        let mut layers = Vec::new();
        let mut in_dim = cfg.input_dim + 1;
        // mlp.1, mlp.3, mlp.5, mlp.7 (for 3 hidden dims)
        let num_linears = cfg.hidden_dims.len() + 1;
        for i in 0..num_linears {
            let idx = 1 + i * 2;
            let w_name = format!("mlp.{idx}.weight");
            let b_name = format!("mlp.{idx}.bias");
            let (shape, weight) = tensors
                .get(&w_name)
                .ok_or_else(|| CellGemmaError::Decoder(format!("Missing {w_name}")))?;
            let (_, bias) = tensors
                .get(&b_name)
                .ok_or_else(|| CellGemmaError::Decoder(format!("Missing {b_name}")))?;
            if shape.len() != 2 || shape[1] != in_dim {
                return Err(CellGemmaError::Decoder(format!(
                    "Unexpected shape {:?} for {w_name} (expected [*, {in_dim}])",
                    shape
                )));
            }
            let out_dim = shape[0];
            layers.push(LinearLayer {
                in_features: in_dim,
                out_features: out_dim,
                weight: weight.clone(),
                bias: bias.clone(),
            });
            in_dim = out_dim;
        }

        Ok(Self {
            dataset: dataset.into(),
            input_dim: cfg.input_dim,
            max_exp_arg: cfg.max_exp_arg,
            bn_weight,
            bn_bias,
            bn_mean,
            bn_var,
            layers,
            mean_delta_global,
        })
    }

    pub fn predict_delta(&self, features: &[f32], baseline_val: f32) -> f32 {
        let mut x = Vec::with_capacity(self.input_dim + 1);
        x.extend_from_slice(features);
        x.push(baseline_val);

        // BatchNorm1d inference
        for i in 0..x.len() {
            let norm = (x[i] - self.bn_mean[i]) / (self.bn_var[i] + 1e-5).sqrt();
            x[i] = norm * self.bn_weight[i] + self.bn_bias[i];
        }

        // MLP: (Linear + ReLU) * (N-1) + Linear
        let last_idx = self.layers.len() - 1;
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(&x);
            if i < last_idx {
                for v in x.iter_mut() {
                    if *v < 0.0 {
                        *v = 0.0;
                    }
                }
            }
        }

        let raw_x = x[0];
        let eps = 1e-6f32;
        let ctrl_safe = baseline_val - if raw_x >= 0.0 { eps } else { -eps };
        let exp_term = (raw_x / ctrl_safe).min(self.max_exp_arg);
        let neg_delta = ctrl_safe * (exp_term.exp() - 1.0);
        (if raw_x > 0.0 { raw_x } else { neg_delta }) + eps
    }

    pub fn decode_genes(
        &self,
        up_genes: &[String],
        down_genes: &[String],
        control_expr: &HashMap<String, f32>,
    ) -> Vec<DecodedGene> {
        let len_up = up_genes.len() as f32;
        let len_down = down_genes.len() as f32;
        let mut out = Vec::with_capacity(up_genes.len() + down_genes.len());

        for (is_up, sign, list) in [
            (1.0f32, "+", up_genes),
            (0.0f32, "-", down_genes),
        ] {
            for (rank0, gene) in list.iter().enumerate() {
                let upper = gene.to_uppercase();
                let ctrl = control_expr.get(&upper).copied().unwrap_or(0.0);
                let mean_d = self.mean_delta_global.get(&upper).copied().unwrap_or(0.0);
                let baseline = (ctrl + mean_d).max(0.0);
                let feats = [
                    is_up,
                    rank0 as f32,
                    len_up,
                    len_down,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ];
                let delta = self.predict_delta(&feats, baseline);
                let predicted_expr = baseline + delta;
                let predicted_lfc = predicted_expr - ctrl;
                out.push(DecodedGene {
                    gene: upper,
                    sign: sign.to_string(),
                    rank: rank0 + 1,
                    baseline_expr: ctrl,
                    predicted_expr,
                    predicted_lfc,
                });
            }
        }
        out
    }
}
