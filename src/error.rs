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
    #[error("Internal error: {0}")]
    Internal(String),
}

pub type Result<T> = std::result::Result<T, TurboQuantError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_error_display() {
        let e = TurboQuantError::InvalidDimension(0);
        assert!(e.to_string().contains("0"));

        let e = TurboQuantError::InvalidBitWidth(9);
        assert!(e.to_string().contains("9"));

        let e = TurboQuantError::NotUnitVector(2.5);
        assert!(e.to_string().contains("2.5"));

        let e = TurboQuantError::ZeroVector(0.0);
        assert!(e.to_string().contains("0"));

        let e = TurboQuantError::DimensionMismatch {
            expected: 64,
            got: 128,
        };
        assert!(e.to_string().contains("64"));
        assert!(e.to_string().contains("128"));

        let e = TurboQuantError::CodebookNotInitialized(4);
        assert!(e.to_string().contains("4"));

        let e = TurboQuantError::Internal("test message".into());
        assert!(e.to_string().contains("test message"));
    }
}
