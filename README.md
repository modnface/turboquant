# TurboQuant

Rust implementation of Google's [TurboQuant](https://arxiv.org/abs/2504.19874) algorithm for near-optimal LLM KV cache vector quantization.

3-bit quantization. 6x memory reduction. Zero accuracy loss. No training required.

## What is TurboQuant?

TurboQuant compresses the key-value cache in LLM inference with provably near-optimal distortion. The core insight: a random orthogonal rotation transforms structured vectors into approximately i.i.d. Beta-distributed coordinates, enabling near-optimal scalar quantization on each coordinate independently.

**Two-stage pipeline:**
1. **Stage 1 (b-1 bits):** Random rotation + Lloyd-Max scalar quantization (MSE-optimal)
2. **Stage 2 (1 bit):** [QJL](https://arxiv.org/abs/2406.03482) residual correction — a 1-bit sign sketch that eliminates bias in attention score estimation

This (b-1)+1 bit split is theoretically optimal. At 3 bits total, TurboQuant achieves near-lossless KV cache compression on downstream tasks including [LongBench](https://github.com/THUDM/LongBench), Needle-in-a-Haystack, [ZeroSCROLLS](https://www.zero.scrolls-benchmark.com/), [RULER](https://github.com/hsiehjackson/RULER), and [L-Eval](https://github.com/OpenLMLab/LEval), evaluated on Llama-3.1-8B-Instruct, Gemma, and Mistral models.

See also: [PolarQuant](https://arxiv.org/abs/2502.02617) — a hierarchical polar-coordinate quantizer included in this library.

## Features

- **TurboQuantMSE** — MSE-optimal: random rotation + Lloyd-Max scalar quantization
- **TurboQuantProd** — Inner-product-optimal: two-stage (MSE + QJL residual correction)
- **PolarQuant** — Hierarchical polar-coordinate quantizer
- **QJL** — Quantized Johnson-Lindenstrauss 1-bit sketch
- **Batch quantization** with bit-packed storage
- **Quantized KV cache** — single-head and multi-head
- Pure Rust. No Python. No training.

## Quick Start

```bash
cargo add turboquant
```

```rust
use turboquant::TurboQuantMSE;
use turboquant::utils::normalize;

let dim = 128;
let bit_width = 4;

let tq = TurboQuantMSE::new(dim, bit_width, 42).unwrap();

let raw: Vec<f64> = (0..dim).map(|i| i as f64).collect();
let x = normalize(&raw).unwrap();

let q = tq.quantize(&x).unwrap();
let x_approx = tq.dequantize(&q).unwrap();

println!("{}x compression, MSE={:.6}", q.compression_ratio(), tq.actual_mse(&x).unwrap());
```

## API

### TurboQuantMSE

```rust
let tq = TurboQuantMSE::new(dim, bit_width, seed)?;
let q = tq.quantize(&x)?;            // -> QuantizedVector
let x_approx = tq.dequantize(&q)?;   // -> Vec<f64>
let bound = tq.distortion_bound();    // √3·π/2 / 4^b
```

### TurboQuantProd

```rust
let tq = TurboQuantProd::new(dim, bit_width, seed)?; // bit_width ≥ 2
let q = tq.quantize(&x)?;
let est_ip = tq.estimate_inner_product(&q, &query)?;  // no full reconstruction needed
let x_approx = tq.dequantize(&q)?;
```

### QJL

```rust
let qjl = QJL::new(dim, seed)?;
let q = qjl.quantize(&x)?;                          // sign(S·x), 1 bit per coordinate
let est = qjl.estimate_inner_product(&q, &y)?;       // ⟨x, y⟩ estimate
```

### PolarQuant

```rust
let pq = PolarQuant::new(dim, seed, bit_width)?;     // dim must be power of 2
let q = pq.quantize(&x)?;
let x_approx = pq.dequantize(&q)?;
```

### Quantized KV Cache

```rust
use turboquant::kv_cache::{KVCacheConfig, QuantizedKVCache, QuantStrategy};

let config = KVCacheConfig::new(128)
    .with_key_bits(4)
    .with_value_bits(4)
    .with_key_strategy(QuantStrategy::Prod);

let mut cache = QuantizedKVCache::new(config)?;
cache.append(&keys, &values)?;
let scores = cache.attention_scores(&query)?;
```

## Benchmarks

Run with `cargo run --release --example benchmark`.

All numbers from this implementation on random unit vectors (reproducible, seed=42).

### Distortion vs Bit Width

MSE reconstruction error (lower is better). All values well below theoretical bound.

| dim | 2-bit MSE | 3-bit MSE | 4-bit MSE | Compression |
|-----|-----------|-----------|-----------|-------------|
| 64  | 1.77e-3   | 5.29e-4   | 1.44e-4   | 16x / 10.7x / 8x |
| 128 | 9.11e-4   | 2.65e-4   | 7.08e-5   | 16x / 10.7x / 8x |
| 256 | 4.59e-4   | 1.36e-4   | 3.73e-5   | 16x / 10.7x / 8x |
| 512 | 2.31e-4   | 6.77e-5   | 1.85e-5   | 16x / 10.7x / 8x |

MSE scales as O(1/d) — higher dimensions get better quantization, as predicted by theory.

### Inner Product Estimation Error

TurboQuantProd absolute error (lower is better):

| dim | 3-bit avg |err| | 4-bit avg |err| | 3-bit max |err| | 4-bit max |err| |
|-----|-------------------|-------------------|-------------------|-------------------|
| 64  | 0.0438            | 0.0242            | 0.1373            | 0.0769            |
| 128 | 0.0275            | 0.0166            | 0.1161            | 0.0434            |
| 256 | 0.0214            | 0.0133            | 0.0590            | 0.0326            |

### Recall@k — Approximate Nearest Neighbor Search

Mirrors the [GloVe vector search benchmark](https://nlp.stanford.edu/projects/glove/) from the paper. 500 database vectors, 50 queries, dim=128.

| Method | Bits | R@1 | R@5 | R@10 |
|--------|------|-----|-----|------|
| TurboQuantMSE | 2 | 0.54 | 0.62 | 0.65 |
| TurboQuantMSE | 3 | 0.82 | 0.78 | 0.79 |
| TurboQuantMSE | 4 | 0.88 | 0.86 | 0.90 |
| TurboQuantProd | 3 | 0.46 | 0.56 | 0.61 |
| TurboQuantProd | 4 | 0.70 | 0.77 | 0.78 |
| PolarQuant | 4 | 0.52 | 0.59 | 0.66 |
| PolarQuant | 8 | 0.94 | 0.97 | 0.98 |

### Throughput

dim=128, release build:

| Method | Bits | Vectors/sec |
|--------|------|-------------|
| TurboQuantMSE | 2 | ~190k |
| TurboQuantMSE | 4 | ~144k |
| TurboQuantProd | 3 | ~70k |
| TurboQuantProd | 4 | ~69k |
| PolarQuant | 4 | ~100k |
| PolarQuant | 8 | ~78k |

### KV Cache

| Config | Tokens | Compression | Append Rate | Query Latency |
|--------|--------|-------------|-------------|---------------|
| 1 head, dim=128, 4-bit MSE | 320 | 8.0x | ~60k tok/s | 1.3ms |
| 8 heads, dim=64, 4-bit Prod | 32 | 7.5x | — | 0.9ms |

## Algorithm

### Stage 1: TurboQuantMSE

```
y = Π · x           # random orthogonal rotation
q_j = argmin_k |y_j - c_k|   # Lloyd-Max scalar quantization
x̃ = Πᵀ · ỹ         # inverse rotation
```

The rotation makes coordinates approximately i.i.d. Beta((d-1)/2, (d-1)/2) on [-1, 1].
Lloyd-Max is optimal for this distribution. For d ≥ 50, Beta ≈ N(0, 1/d).

**Distortion bound:** Δ_MSE(b) = √3·π/2 · (1/4)^b

### Stage 2: QJL Residual Correction

```
r = x - x̃_mse       # residual from Stage 1
q = sign(S · r)      # 1-bit sign quantization, S ~ N(0,1)^{d×d}
```

**Combined estimator:**
```
⟨x, y⟩ ≈ ⟨x̃_mse, y⟩ + γ·√(π/2)/d · ⟨q, S·y⟩
```

where γ = ‖r‖₂. This is an unbiased estimator of ⟨x, y⟩.

**Distortion bound:** Δ_IP(b, ‖y‖) = √3·π²·‖y‖² / (d · 4^b)

### PolarQuant

Recursive polar decomposition with log₂(d) levels. Each level converts pairs (x_{2j}, x_{2j+1}) → (r_j, θ_j). Dimension must be power of 2.

## Architecture

```
src/
├── lib.rs              # Public API, re-exports
├── error.rs            # TurboQuantError enum
├── utils.rs            # norm, normalize, inner_product, beta_pdf
├── rotation.rs         # RandomRotation (QR of Gaussian matrix)
├── codebook.rs         # Lloyd-Max codebook for Beta/Gaussian
├── scalar_quant.rs     # ScalarQuantizer wrapping Codebook
├── turboquant_mse.rs   # Stage 1: rotation + scalar quantization
├── qjl.rs              # QJL 1-bit sketch
├── turboquant_prod.rs  # Two-stage IP-optimal quantizer
├── polar.rs            # PolarQuant
├── batch.rs            # Batch quantization, bit-packed storage
├── bitpack.rs          # Bit-packing utilities
└── kv_cache.rs         # Quantized KV cache (single + multi-head)
```

## Examples

```bash
cargo run --example basic_quantize    # MSE + inner product demo
cargo run --example kv_cache          # KV cache compression
cargo run --release --example benchmark  # Full benchmark suite
```

## Development

```bash
cargo test                    # 146 unit + 8 integration + 3 doc tests
cargo clippy -- -D warnings   # lint (zero warnings required)
cargo fmt                     # format
```

## Status

**v0.1.0** — All core algorithms implemented and tested (157 tests). Research and experimentation ready.

**Limitations:**
- O(d²) memory for rotation and QJL matrices
- No SIMD/GPU acceleration
- PolarQuant requires power-of-2 dimensions
- Single-threaded

## License

MIT — see [LICENSE](LICENSE).

## References

1. **TurboQuant** — Zandieh, Mirrokni. [*TurboQuant: A Near-Optimal Vector Quantizer for LLM KV Cache*](https://arxiv.org/abs/2504.19874). ICLR 2026.
2. **QJL** — [*Quantized Johnson-Lindenstrauss Transform*](https://arxiv.org/abs/2406.03482). AISTATS 2026.
3. **PolarQuant** — [*PolarQuant: Polar Coordinate Quantization for KV Caches*](https://arxiv.org/abs/2502.02617).
4. **Lloyd-Max** — Lloyd (1982), Max (1960). Optimal scalar quantizer design.
5. **Google Research Blog** — [*TurboQuant: Redefining AI Efficiency with Extreme Compression*](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/).
