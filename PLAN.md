# TurboQuant Implementation Plan

## Overview

TurboQuant is a near-optimal vector quantization algorithm from Google Research,
designed for compressing LLM KV cache vectors with minimal loss in attention
quality. It is based on the insight that random orthogonal rotations convert
structured vectors into approximately i.i.d. Beta-distributed coordinates,
enabling near-optimal scalar quantization.

## Algorithm Summary

### Stage 1: TurboQuantMSE (MSE-Optimal)

**Goal**: Minimize ‖x - x̃‖²

```
Input: x ∈ Sᵈ⁻¹ (unit sphere)

1. Rotate:    y = Π · x       where Π ∈ O(d) is random orthogonal
2. Quantize:  q_j = argmin_k |y_j - c_k|   (Lloyd-Max scalar quantizer)
3. Decode:    ỹ_j = c_{q_j}
4. Rotate:    x̃ = Πᵀ · ỹ
```

**Why it works**: After random rotation, each coordinate of a unit-sphere vector
follows the Beta distribution f(x) ∝ (1-x²)^((d-3)/2). For large d this
converges to N(0, 1/d). The Lloyd-Max quantizer is optimal for this distribution.

**Distortion bound**: Δ_MSE(b) = √3·π/2 · (1/4)^b

### Stage 2: QJL (Quantized Johnson-Lindenstrauss)

**Goal**: 1-bit sketch for inner product estimation

```
Input: x ∈ ℝᵈ

1. Project: z = S · x         where S has i.i.d. N(0,1) entries
2. Sign:    q = sign(z)       ∈ {-1, +1}ᵈ

Estimate ⟨x, y⟩:
   est = γ · √(π/2) / d · ⟨q, S·y⟩    where γ = ‖x‖₂
```

This is an unbiased estimator: E[est] = ⟨x, y⟩ for unit vectors.

### TurboQuantProd: Two-Stage Inner-Product-Optimal

**Goal**: Minimize E[|⟨x, y⟩ - ⟨x̃, y⟩|²]

```
Input: x ∈ Sᵈ⁻¹

Stage 1 (b-1 bits):
  q_mse = TurboQuantMSE(x, b-1)
  x̃_mse = dequantize(q_mse)
  r = x - x̃_mse         (residual)
  γ = ‖r‖₂

Stage 2 (1 bit):
  q_qjl = sign(S · r)   (QJL on residual)

Estimate ⟨x, y⟩:
  = ⟨x̃_mse, y⟩  +  γ · √(π/2) / d · ⟨q_qjl, S·y⟩
```

**Distortion bound**: Δ_IP(b, ‖y‖) = √3·π²·‖y‖² / (d · 4^b)

### PolarQuant: Hierarchical Polar Decomposition

**Goal**: Alternative quantizer for KV cache using recursive polar coordinates

```
Level 1: ∀ pair (x_{2j}, x_{2j+1}):
  r_j   = √(x_{2j}² + x_{2j+1}²)
  θ_j   = atan2(x_{2j+1}, x_{2j})

Level 2: treat {r_j} as new vector and repeat
...
Final: one radius + (d-1) angles
```

## Architecture Diagram

```
turboquant/
├── src/
│   ├── lib.rs               ← Public API and re-exports
│   │
│   ├── error.rs             ← TurboQuantError enum
│   ├── utils.rs             ← norm, normalize, inner_product, beta_pdf
│   │
│   ├── rotation.rs          ← RandomRotation (QR of Gaussian)
│   │   └── RandomRotation { matrix: DMatrix<f64> }
│   │
│   ├── codebook.rs          ← Lloyd-Max codebook for Beta distribution
│   │   └── Codebook { centroids, boundaries, bit_width }
│   │
│   ├── scalar_quant.rs      ← ScalarQuantizer (wraps Codebook)
│   │
│   ├── turboquant_mse.rs    ← Stage 1: MSE-optimal quantizer
│   │   ├── TurboQuantMSE { rotation, quantizer, dim, bit_width }
│   │   └── QuantizedVector { indices, bit_width, dim }
│   │
│   ├── qjl.rs               ← Quantized Johnson-Lindenstrauss (1-bit)
│   │   ├── QJL { projection: DMatrix<f64>, dim }
│   │   └── QJLQuantized { signs, residual_norm, dim }
│   │
│   ├── turboquant_prod.rs   ← Stage 1 + Stage 2: IP-optimal quantizer
│   │   ├── TurboQuantProd { mse_stage, qjl_stage, dim, bit_width }
│   │   └── ProdQuantized { mse_indices, qjl_signs, residual_norm, ... }
│   │
│   ├── polar.rs             ← PolarQuant: hierarchical polar transform
│   │   ├── PolarQuant { preconditioner, codebooks, dim, num_levels }
│   │   └── PolarQuantized { radius_idx, angle_indices, bit_width, ... }
│   │
│   └── main.rs              ← CLI binary entry point
│
└── examples/
    ├── basic_quantize.rs    ← MSE + inner product demo
    └── kv_cache.rs          ← KV cache compression simulation
```

## Implementation Roadmap

### Phase 1: Core Primitives (✓ COMPLETE)
- [x] Error types (`error.rs`)
- [x] Math utilities: norm, normalize, inner_product, beta_pdf (`utils.rs`)
- [x] Random orthogonal rotation via QR decomposition (`rotation.rs`)

### Phase 2: Codebook Generation (✓ COMPLETE)
- [x] Lloyd-Max algorithm on Beta distribution (`codebook.rs`)
- [x] Scalar quantizer wrapping codebook (`scalar_quant.rs`)

### Phase 3: TurboQuantMSE (✓ COMPLETE)
- [x] Full rotate → quantize → dequantize pipeline
- [x] Theoretical distortion bound computation
- [x] MSE measurement utilities

### Phase 4: QJL Transform (✓ COMPLETE)
- [x] Gaussian projection matrix
- [x] 1-bit sign quantization
- [x] Inner product estimation formula

### Phase 5: TurboQuantProd (✓ COMPLETE)
- [x] Two-stage pipeline (MSE + QJL residual)
- [x] Inner product estimation combining both stages
- [x] Theoretical bound computation

### Phase 6: PolarQuant (✓ COMPLETE)
- [x] Recursive polar transform (levels = log₂(d))
- [x] Angle quantization at each level
- [x] Forward and inverse transforms

### Future Work
- [ ] SIMD-accelerated rotation (using `wide` or `packed_simd`)
- [ ] GPU support via WebGPU or CUDA bindings
- [ ] Asymmetric quantization (quantize keys, exact queries)
- [ ] Integration with HuggingFace model loading
- [ ] Benchmark suite vs bitsandbytes, GPTQ

## Key Design Decisions

### Using nalgebra for QR
nalgebra provides a clean Householder QR implementation that produces proper
orthogonal matrices. We fix the sign convention by ensuring diagonal(R) > 0
to get unique QR decompositions (proper rotations, not reflections).

### Lloyd-Max on Beta vs Gaussian
For d > 50, the Beta marginal is indistinguishable from N(0, 1/d) for
quantization purposes. We use the exact Beta PDF for small d and switch
to Gaussian approximation for d > 50, dramatically improving codebook
initialization speed without accuracy loss.

### Two-Stage Bit Allocation
TurboQuantProd allocates (b-1) bits to Stage 1 and 1 bit to Stage 2.
This split is theoretically optimal: the QJL residual correction reduces
the inner product error by a factor proportional to the residual norm,
which is already small after Stage 1.

## References

1. **TurboQuant**: "TurboQuant: A Near-Optimal Vector Quantizer for LLM KV Cache"
   - Google Research, 2024
   - Introduces the rotation + scalar quantization framework

2. **QJL**: "Quantized Johnson-Lindenstrauss Transform"
   - Provides the theoretical foundation for 1-bit inner product estimation

3. **Lloyd-Max**: Lloyd (1982), Max (1960)
   - Optimal scalar quantizer design via iterative centroid/boundary update

4. **PolarQuant**: Hierarchical polar coordinate quantization
   - Exploits the recursive structure of unit-sphere geometry
