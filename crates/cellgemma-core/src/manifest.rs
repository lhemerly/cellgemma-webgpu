use crate::config::Gemma4Config;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Dtype {
    #[serde(rename = "Q4_0")]
    Q4_0,
    F32,
    F16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardInfo {
    pub file: String,
    pub bytes: u64,
    #[serde(default)]
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub shard: String,
    pub offset: u64,
    pub bytes: u64,
    #[serde(default)]
    pub row_offset: Option<usize>,
    #[serde(default)]
    pub total_shape: Option<Vec<usize>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetsInfo {
    pub tokenizer: String,
    pub controls_sample: String,
    pub kg_sentences: String,
    pub decoders_dir: String,
    pub datasets: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Q4Manifest {
    pub format: String,
    pub model_id: String,
    pub block_size: usize,
    pub alignment: u64,
    pub max_shard_bytes: u64,
    pub total_bytes: u64,
    pub config: Gemma4Config,
    pub shards: Vec<ShardInfo>,
    pub tensors: Vec<TensorInfo>,
    pub assets: AssetsInfo,
}

impl Q4Manifest {
    pub fn find_tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
}
