# TurboQuant

A Rust implementation of Google's **TurboQuant** algorithm for near-optimal vector quantization, designed for LLM KV cache compression.

## Features

- **TurboQuantMSE** — MSE-optimal quantizer: random rotation + Lloyd-Max scalar quantization
- **TurboQuantProd** — Inner-product-optimal: two-stage (MSE + QJL residual correction)
- **PolarQuant** — Hierarchical polar-coordinate quantizer for KV caches
- **QJL** — Quantized Johnson-Lindenstrauss 1-bit sketch
- Pure Rust, no Python dependencies

## Quick Start

```rust
use turboquant::TurboQuantMSE;
use turboquant::utils::normalize;

fn main() {
    let dim = 128;
    let bit_width = 4;
    let seed = 42;

    // Create quantizer
    let tq = TurboQuantMSE::new(dim, bit_width, seed).unwrap();

    // Quantize a unit vector
    let raw: Vec<f64> = (0..dim).map(|i| i as f64).collect();
    let x = normalize(&raw).unwrap();

    let q = tq.quantize(&x).unwrap();
    let x_approx = tq.dequantize(&q).unwrap();

    println!("Compression ratio: {:.1}x", q.compression_ratio());
    println!("MSE: {:.6}", tq.actual_mse(&x).unwrap());
    println!("Theoretical bound: {:.6}", tq.distortion_bound());
}
```

## API

### TurboQuantMSE

```rust
use turboquant::TurboQuantMSE;

let tq = TurboQuantMSE::new(dim, bit_width, seed)?;

// Quantize: returns QuantizedVector { indices, bit_width, dim }
let q = tq.quantize(&x)?;
println!("Compression: {:.1}x", q.compression_ratio());

// Dequantize: reconstruct approximate vector
let x_approx = tq.dequantize(&q)?;

// Theoretical MSE bound: √3·π/2 / 4^b
let bound = tq.distortion_bound();
```

### TurboQuantProd (Inner-Product Optimal)

```rust
use turboquant::TurboQuantProd;

// Total bit_width ≥ 2 (Stage 1 uses bit_width-1 bits, Stage 2 uses 1 bit)
let tq = TurboQuantProd::new(dim, bit_width, seed)?;

let q = tq.quantize(&x)?;

// Directly estimate inner product without full reconstruction
let est_ip = tq.estimate_inner_product(&q, &query)?;

// Or reconstruct and compute
let x_approx = tq.dequantize(&q)?;
```

### QJL (1-bit Sketch)

```rust
use turboquant::QJL;

let qjl = QJL::new(dim, seed)?;
let q = qjl.quantize(&x)?;  // sign(S·x)

// Estimate ⟨x, y⟩ from q and exact y
let est = qjl.estimate_inner_product(&q, &y)?;
```

### PolarQuant

```rust
use turboquant::PolarQuant;

// dim must be a power of 2
let pq = PolarQuant::new(dim, seed, bit_width)?;
let q = pq.quantize(&x)?;
let x_approx = pq.dequantize(&q)?;
```

## Examples

```bash
# Basic quantization demo (MSE + inner product)
cargo run --example basic_quantize

# KV cache compression scenario
cargo run --example kv_cache
```

## Running Tests

```bash
cargo test
```

## Compression Ratios vs Quality (dim=128, float32 baseline)

| Method | Bits | Ratio | MSE | IP Error |
|--------|------|-------|-----|----------|
| TurboQuantMSE | 2 | 16x | ~9e-4 | — |
| TurboQuantMSE | 4 | 8x | ~7e-5 | — |
| TurboQuantProd | 3 | ~9.8x | — | ~0.034 |
| TurboQuantProd | 4 | ~7.5x | — | ~0.016 |
| PolarQuant | 4 | 8x | ~9e-4 | ~0.021 |
| PolarQuant | 8 | 4x | ~3e-6 | ~0.001 |

## Algorithm

### TurboQuantMSE

1. **Rotate**: `y = Π · x` where `Π` is a random orthogonal matrix (QR of Gaussian)
2. **Scalar quantize**: each `y_j` → nearest Lloyd-Max centroid (optimal for Beta distribution)
3. **Dequantize**: centroid lookup → `x̃ = Πᵀ · ỹ`

The rotation ensures coordinates are approximately i.i.d. Beta(d/2, (d-1)/2), making scalar quantization near-optimal.

### TurboQuantProd

1. Stage 1: MSE quantize with (b-1) bits → `x̃_mse`, residual `r = x - x̃_mse`
2. Stage 2: QJL 1-bit sketch of residual `r`
3. Estimate: `⟨x, y⟩ ≈ ⟨x̃_mse, y⟩ + γ√(π/2)/d · ⟨sign(Sr), Sy⟩`

## Architecture

```
Input vector (unit-norm)
    │
    ▼
┌─────────────────────┐
│  Random Rotation Π   │  Decorrelates coordinates → i.i.d. Beta distribution
└─────────────────────┘
    │
    ├──────────────────────────────┐
    ▼                              ▼
┌──────────────┐          ┌──────────────────────┐
│ Lloyd-Max    │          │ TurboQuantProd        │
│ Scalar Quant │          │ (b-1) bits MSE        │
│ (MSE stage)  │          │ + 1 bit QJL residual  │
└──────────────┘          └──────────────────────┘
```

Key modules:
- `rotation.rs` — Random orthogonal matrix via QR decomposition of Gaussian
- `codebook.rs` — Lloyd-Max optimal codebook for Beta/Gaussian distributions
- `turboquant_mse.rs` — Stage 1: rotation + scalar quantization
- `qjl.rs` — Quantized Johnson-Lindenstrauss 1-bit sketch
- `turboquant_prod.rs` — Two-stage inner-product-optimal quantizer
- `polar.rs` — Hierarchical polar-coordinate quantizer
- `batch.rs` / `bitpack.rs` — Bit-packed batch storage
- `kv_cache.rs` — Single-head and multi-head quantized KV cache

## Project Status

**v0.1.0 — Alpha.** All core algorithms are implemented and tested (98 tests). Suitable for research and experimentation. Not yet recommended for production inference without further benchmarking against your specific workload.

**Known limitations:**
- Memory usage is O(d^2) for rotation and QJL matrices (dense d x d)
- No SIMD or GPU acceleration yet
- PolarQuant requires power-of-2 dimensions
- No async or thread-safe cache (single-threaded only)

## Contributing

```bash
# Setup
git clone https://github.com/abdelstark/turboquant.git
cd turboquant

# Development cycle
cargo test              # Run all tests
cargo clippy -- -D warnings  # Lint (zero warnings required)
cargo fmt               # Format code

# Run examples
cargo run --example basic_quantize
cargo run --example kv_cache
cargo run --release --example benchmark
```

Commit messages follow conventional format: `type(scope): description`
Types: `feat`, `fix`, `refactor`, `test`, `docs`, `perf`, `chore`

## License

MIT — see [LICENSE](LICENSE).

## References

- TurboQuant paper (Google Research, 2024)
- Quantized Johnson-Lindenstrauss Transform
- Lloyd (1982), Max (1960) — optimal scalar quantizer design
