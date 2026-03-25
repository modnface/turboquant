# TurboQuant

TurboQuant is a Rust library for vector quantization on normalized vectors, built around the TurboQuant pipeline for LLM KV-cache research.

It gives you a readable implementation of:

- `TurboQuantMSE` for reconstruction-oriented quantization
- `TurboQuantProd` for inner-product estimation with a QJL residual sketch
- `PolarQuant` for a separate polar-coordinate quantization path
- Packed batch and KV-cache adapters for attention-style workloads

This crate is for research, benchmarking, and prototype integrations. It is not yet a production serving stack.

## Status

As of 2026-03-25, TurboQuant is **alpha**.

- Good fit: algorithm work, benchmark baselines, serialization tests, prototype cache integrations
- Not a good fit yet: large-scale serving paths that need SIMD, GPU kernels, sub-quadratic transforms, or stable long-term serialization guarantees

Breaking changes are still possible before `1.0`.

## Why This Crate Exists

Most papers in this area stop at formulas, figures, or partial code. This repository tries to do the boring part properly:

- Keep the math close to the paper
- Make invariants explicit at the API boundary
- Reject malformed quantized payloads with typed errors
- Ship examples and benchmarks that are easy to rerun

If you want a small Rust codebase that you can actually read end to end, that is the point of this crate.

## Installation

```toml
[dependencies]
turboquant = "0.1.0"
```

Rust `1.87.0+` is required.

## Quick Start

```rust
use turboquant::TurboQuantMSE;
use turboquant::utils::normalize;

let dim = 128;
let tq = TurboQuantMSE::new(dim, 4, 42)?;

let raw: Vec<f64> = (0..dim).map(|i| i as f64).collect();
let x = normalize(&raw)?;

let q = tq.quantize(&x)?;
let x_hat = tq.dequantize(&q)?;

println!(
    "compression={:.1}x mse={:.6}",
    q.compression_ratio(),
    tq.actual_mse(&x)?
);
# let _ = x_hat;
# Ok::<(), turboquant::TurboQuantError>(())
```

## Core APIs

| Type | Purpose | Notes |
|------|---------|-------|
| `TurboQuantMSE` | Quantize for reconstruction quality | Random rotation + scalar codebook |
| `TurboQuantProd` | Quantize for inner-product estimation | MSE stage plus QJL residual sketch |
| `QJL` | Standalone 1-bit sketch | Accepts finite vectors |
| `PolarQuant` | Experimental alternative quantizer | Requires power-of-two dimension |
| `QuantizedKVCache` | Single-head quantized cache | Useful for attention-score experiments |
| `MultiHeadKVCache` | Multi-head cache wrapper | Enforces matching token counts per head |

## Common Workflows

### Reconstruction-Oriented Quantization

```rust
use turboquant::TurboQuantMSE;
use turboquant::utils::normalize;

let dim = 128;
let tq = TurboQuantMSE::new(dim, 4, 42)?;
let x = normalize(&vec![1.0; dim])?;

let q = tq.quantize(&x)?;
let x_hat = tq.dequantize(&q)?;
let bound = tq.distortion_bound();

# let _ = (x_hat, bound);
# Ok::<(), turboquant::TurboQuantError>(())
```

### Inner-Product Estimation

```rust
use turboquant::TurboQuantProd;
use turboquant::utils::normalize;

let dim = 128;
let tq = TurboQuantProd::new(dim, 3, 42)?;
let x = normalize(&vec![1.0; dim])?;
let query = normalize(&vec![0.5; dim])?;

let q = tq.quantize(&x)?;
let score = tq.estimate_inner_product(&q, &query)?;

# let _ = score;
# Ok::<(), turboquant::TurboQuantError>(())
```

### Quantized KV Cache

```rust
use turboquant::kv_cache::{KVCacheConfig, QuantStrategy, QuantizedKVCache};
use turboquant::utils::normalize;

let dim = 64;
let config = KVCacheConfig::new(dim)
    .with_key_bits(4)
    .with_value_bits(4)
    .with_key_strategy(QuantStrategy::Prod)
    .with_max_tokens(128);

let mut cache = QuantizedKVCache::new(config)?;
let keys = vec![normalize(&vec![1.0; dim])?];
let values = vec![normalize(&vec![1.0; dim])?];
let query = normalize(&vec![1.0; dim])?;

cache.append(&keys, &values)?;
let scores = cache.attention_scores(&query)?;

# let _ = scores;
# Ok::<(), turboquant::TurboQuantError>(())
```

## Input Contract

Most of the library assumes **finite, unit-norm vectors**.

- `TurboQuantMSE`, `TurboQuantProd`, and KV-cache keys and values require normalized inputs
- `TurboQuantProd::new` requires `bit_width >= 2`
- `PolarQuant::new` requires a power-of-two dimension
- `QJL` accepts finite vectors and validates sketch lengths before use
- Multi-head cache append operations require every head to receive the same number of new tokens

If you are feeding raw activations into the library, call `turboquant::utils::normalize` first unless you already enforce that invariant upstream.

Malformed payloads are checked before dequantization or score estimation. The crate returns typed errors such as `LengthMismatch`, `InvalidQuantizationIndex`, and `BitWidthMismatch` instead of silently truncating data.

## How It Is Structured

```text
input vector
  -> random rotation
  -> scalar quantization                     (TurboQuantMSE)
  -> residual sketch for dot products       (TurboQuantProd / QJL)
  -> packed storage for batches and caches  (batch, bitpack, kv_cache)
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the module map, invariants, and runbook.

## Benchmarks

Examples:

```bash
cargo run --example basic_quantize
cargo run --example kv_cache
cargo run --release --example benchmark
```

Fast CI-style benchmark output:

```bash
cargo run --release --example benchmark -- --quick --json
```

The benchmark harness reports reconstruction error, inner-product error, recall@k, throughput, KV-cache behavior, and multi-head scenarios on seeded synthetic inputs.

That benchmark output is useful for regression tracking inside this repository. It is not a claim about end-to-end model quality or production serving throughput.

## Limitations

- Random rotations and QJL projections are dense `d x d` matrices, so memory is `O(d^2)`
- The crate is single-threaded
- There is no SIMD path or GPU backend
- `PolarQuant` is less mature than the TurboQuant paths
- The library assumes normalization is handled explicitly; it does not learn or infer scale

## Development

```bash
cargo build
cargo fmt -- --check
cargo clippy -- -D warnings
cargo test
cargo llvm-cov --workspace --summary-only
cargo audit
```

CI runs formatting, clippy, tests, docs, coverage enforcement, dependency audit, and a quick benchmark smoke job on every push and pull request.

## Roadmap

### 1. Performance Baseline

- Keep the benchmark story reproducible
- Remove obvious hot-path allocation waste
- Track regressions with stable benchmark output

### 2. Serving-Focused Integration

- Validate the KV-cache adapters against real model integration code
- Document practical memory and throughput ceilings
- Add faster execution paths where the design still makes sense

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

If you change user-visible behavior, update:

- [CHANGELOG.md](CHANGELOG.md)
- Relevant examples
- [ARCHITECTURE.md](ARCHITECTURE.md) or [README.md](README.md) when contracts or workflows change

## Help

- Issues: <https://github.com/abdelstark/turboquant/issues>
- Architecture notes: [ARCHITECTURE.md](ARCHITECTURE.md)
- Changelog: [CHANGELOG.md](CHANGELOG.md)

## License

MIT. See [LICENSE](LICENSE).

## References

1. Zandieh, Mirrokni. [*TurboQuant: A Near-Optimal Vector Quantizer for LLM KV Cache*](https://arxiv.org/abs/2504.19874)
2. [*Quantized Johnson-Lindenstrauss Transform*](https://arxiv.org/abs/2406.03482)
3. [*PolarQuant: Polar Coordinate Quantization for KV Caches*](https://arxiv.org/abs/2502.02617)
