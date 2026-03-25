use thiserror::Error;

#[derive(Error, Debug)]
pub enum TurboQuantError {
    #[error("Dimension must be positive, got {0}")]
    InvalidDimension(usize),
    #[error("Bit width must be between 1 and 8, got {0}")]
    InvalidBitWidth(u8),
    #[error("Vector must be on unit sphere (norm ≈ 1), got norm = {0}")]
    NotUnitVector(f64),
    #[error("Cannot normalize zero vector (norm = {0})")]
    ZeroVector(f64),
    #[error("Dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },
    #[error("Codebook not initialized for bit width {0}")]
    CodebookNotInitialized(u8),
}

pub type Result<T> = std::result::Result<T, TurboQuantError>;
