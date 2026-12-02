use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    SlidingAttention,
    FullAttention,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gemma4Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub hidden_size_per_layer_input: usize,
    pub num_kv_shared_layers: usize,
    pub sliding_window: usize,
    pub rms_norm_eps: f32,
    pub final_logit_softcapping: f32,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_sliding_rope_theta")]
    pub sliding_rope_theta: f32,
    #[serde(default = "default_full_rope_theta")]
    pub full_rope_theta: f32,
    #[serde(default = "default_partial_rotary_factor")]
    pub full_partial_rotary_factor: f32,
    #[serde(default)]
    pub layer_types: Vec<LayerType>,
}

fn default_true() -> bool {
    true
}
fn default_sliding_rope_theta() -> f32 {
    10_000.0
}
fn default_full_rope_theta() -> f32 {
    1_000_000.0
}
fn default_partial_rotary_factor() -> f32 {
    0.25
}

impl Default for Gemma4Config {
    fn default() -> Self {
        let mut layer_types = Vec::with_capacity(42);
        for i in 0..42 {
            if (i + 1) % 6 == 0 {
                layer_types.push(LayerType::FullAttention);
            } else {
                layer_types.push(LayerType::SlidingAttention);
            }
        }
        Self {
            vocab_size: 282_240,
            hidden_size: 2_560,
            intermediate_size: 10_240,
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
            sliding_rope_theta: 10_000.0,
            full_rope_theta: 1_000_000.0,
            full_partial_rotary_factor: 0.25,
            layer_types,
        }
    }
}

impl Gemma4Config {
    pub fn layer_type(&self, layer_idx: usize) -> LayerType {
        if let Some(&lt) = self.layer_types.get(layer_idx) {
            lt
        } else if (layer_idx + 1) % 6 == 0 {
            LayerType::FullAttention
        } else {
            LayerType::SlidingAttention
        }
    }

    pub fn layer_head_dim(&self, layer_idx: usize) -> usize {
        match self.layer_type(layer_idx) {
            LayerType::SlidingAttention => self.head_dim,
            LayerType::FullAttention => self.global_head_dim,
        }
    }

    pub fn num_unique_kv_layers(&self) -> usize {
        self.num_hidden_layers.saturating_sub(self.num_kv_shared_layers)
    }

    /// Returns the KV-cache layer index for `layer_idx`.
    /// Layers >= num_unique_kv_layers share KV from the last earlier layer of the same LayerType.
    pub fn kv_source_layer(&self, layer_idx: usize) -> usize {
        let first_shared = self.num_unique_kv_layers();
        if layer_idx < first_shared {
            return layer_idx;
        }
        let target_type = self.layer_type(layer_idx);
        (0..first_shared)
            .rev()
            .find(|&j| self.layer_type(j) == target_type)
            .unwrap_or(0)
    }
}
