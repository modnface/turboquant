---
name: algorithm-implementation
description: Guide for implementing new quantization algorithms or extending existing ones. Activate when adding a new quantizer, modifying codebook generation, or implementing a paper's algorithm. Also relevant for understanding the mathematical pipeline.
prerequisites: Read PLAN.md for algorithm formulas and design decisions
---

# Algorithm Implementation

<purpose>
Patterns for implementing quantization algorithms in TurboQuant. Covers the standard quantizer interface, mathematical conventions, and integration with existing stages.
</purpose>

<context>
- All quantizers follow: construct with ::new() → quantize() → dequantize()
- Input vectors must be unit-norm (on Sᵈ⁻¹)
- Codebooks are generated via Lloyd-Max on the Beta/Gaussian marginal
- Random rotations use QR decomposition of Gaussian matrices (nalgebra)
- Algorithm details and formulas are in PLAN.md
</context>

<procedure>

1. Read PLAN.md for the mathematical specification
2. Create `src/<algorithm_name>.rs` with the quantizer struct
3. Implement constructor: `pub fn new(dim: usize, bit_width: u8, seed: u64) -> Result<Self>`
4. Validate inputs: dimension > 0, bit_width in 1..=8
5. Implement `pub fn quantize(&self, x: &[f64]) -> Result<QuantizedOutput>`
6. Implement `pub fn dequantize(&self, q: &QuantizedOutput) -> Result<Vec<f64>>`
7. Add output struct with `#[derive(Debug, Clone, Serialize, Deserialize)]`
8. Add compression_ratio() method to output struct
9. Declare module in lib.rs and re-export key types
10. Write tests: roundtrip, error cases, mathematical properties
11. Update examples if the algorithm is user-facing

</procedure>

<patterns>
<do>

- Follow the existing quantizer interface: new() → quantize() → dequantize()
- Accept `seed: u64` for reproducible random initialization
- Store dimension and bit_width in the struct for validation
- Check `x.len() == self.dim` at quantize time
- Check unit-norm: `(norm - 1.0).abs() < 1e-6` with `NotUnitVector` error
- Use `DMatrix<f64>` from nalgebra for matrix operations
- Implement theoretical distortion bounds when available from the paper

</do>
<dont>

- Don't deviate from paper formulas without documenting why
- Don't skip input validation — it prevents confusing downstream errors
- Don't use mutable state in quantize/dequantize — quantizers are immutable after construction
- Don't allocate the projection/rotation matrix per call — store in struct at construction

</dont>
</patterns>

<examples>

Example: Quantizer struct skeleton
```rust
use crate::error::{Result, TurboQuantError};
use serde::{Deserialize, Serialize};

pub struct MyQuantizer {
    dim: usize,
    bit_width: u8,
    // algorithm-specific fields
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MyQuantized {
    pub indices: Vec<u8>,
    pub bit_width: u8,
    pub dim: usize,
}

impl MyQuantizer {
    pub fn new(dim: usize, bit_width: u8, seed: u64) -> Result<Self> {
        if dim == 0 { return Err(TurboQuantError::InvalidDimension(dim)); }
        if bit_width == 0 || bit_width > 8 { return Err(TurboQuantError::InvalidBitWidth(bit_width)); }
        // Initialize algorithm components...
        Ok(Self { dim, bit_width })
    }

    pub fn quantize(&self, x: &[f64]) -> Result<MyQuantized> {
        if x.len() != self.dim {
            return Err(TurboQuantError::DimensionMismatch { expected: self.dim, got: x.len() });
        }
        // Quantization logic...
        todo!()
    }

    pub fn dequantize(&self, q: &MyQuantized) -> Result<Vec<f64>> {
        // Dequantization logic...
        todo!()
    }
}

impl MyQuantized {
    pub fn compression_ratio(&self) -> f64 {
        64.0 / self.bit_width as f64
    }
}
```

</examples>

<references>

- PLAN.md: Full algorithm specifications and formulas
- src/turboquant_mse.rs: Reference implementation (Stage 1)
- src/turboquant_prod.rs: Two-stage composition pattern
- src/polar.rs: Alternative quantizer architecture (hierarchical)
- src/error.rs: Error variants to use

</references>
