pub mod config;
pub mod decoder;
pub mod deg;
pub mod manifest;
pub mod prompt;
pub mod sampler;
pub mod tokenizer;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum CellGemmaError {
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Manifest error: {0}")]
    Manifest(String),

    #[error("Tokenizer error: {0}")]
    Tokenizer(String),

    #[error("Prompt error: {0}")]
    Prompt(String),

    #[error("Decoder error: {0}")]
    Decoder(String),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, CellGemmaError>;
