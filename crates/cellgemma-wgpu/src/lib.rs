pub mod context;
pub mod model;
pub mod pipelines;

pub use context::{AdapterInfoSummary, GpuContext};
pub use model::{Gemma4GpuModel, Gemma4WeightsBuilder, PleMode, VramStats};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum WgpuError {
    #[error("CellGemma core error: {0}")]
    Core(#[from] cellgemma_core::CellGemmaError),

    #[error("No compatible WebGPU/Vulkan adapter found")]
    NoAdapter,

    #[error("Failed to request GPU device: {0}")]
    RequestDevice(#[from] wgpu::RequestDeviceError),

    #[error("Invalid checkpoint: {0}")]
    Checkpoint(String),

    #[error("Missing tensor in manifest or shards: {0}")]
    MissingTensor(String),

    #[error("GPU buffer readback failed: {0}")]
    Readback(String),
}

pub type Result<T> = std::result::Result<T, WgpuError>;
