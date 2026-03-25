# TurboQuant

TurboQuant is a Rust library for experimenting with near-optimal vector quantization for normalized vectors, with a focus on LLM KV-cache compression research.

## Status

As of 2026-03-25, this project is **alpha**. It is suitable for research, benchmarking, and integration prototypes on normalized vectors. It is not yet suitable for production LLM serving paths that require SIMD/GPU acceleration, sub-quadratic memory use, or compatibility guarantees for long-term serialized artifacts.

Breaking changes in the next release: none planned, but pre-1.0 API and serialization details should still be treated as unstable.

## Why This Exists

This crate packages the core TurboQuant building blocks in one place:

- `TurboQuantMSE` for reconstruction-oriented quantization.
- `TurboQuantProd` for inner-product estimation with a QJL residual sketch.
- `PolarQuant` as an alternative hierarchical quantizer.
- Batch and KV-cache helpers for testing realistic attention workflows.

The repository is designed to be readable and reproducible first. The examples and benchmarks are meant to help validate algorithmic behavior, not to claim production serving performance.

## Who This Is For

- Rust developers experimenting with LLM KV-cache compression.
- Researchers who want a standalone implementation of the TurboQuant and QJL ideas.
- Contributors working on quantization accuracy, storage layout, or cache integration.

Deployment context: this repository is primarily a Rust library with example binaries. It is not a network service and does not include a production deployment target.

## Quick Start

```bash
cargo add turboquant
```

```rust
use turboquant::TurboQuantMSE;
use turboquant::utils::normalize;

let dim = 128;
let bit_width = 4;

let tq = TurboQuantMSE::new(dim, bit_width, 42)?;
let raw: Vec<f64> = (0..dim).map(|i| i as f64).collect();
let x = normalize(&raw)?;

let q = tq.quantize(&x)?;
let x_approx = tq.dequantize(&q)?;

println!(
    "compression={:.1}x mse={:.6}",
    q.compression_ratio(),
    tq.actual_mse(&x)?
);
# Ok::<(), turboquant::TurboQuantError>(())
```

## Core Workflows

### MSE-Oriented Quantization

```rust
use turboquant::TurboQuantMSE;
use turboquant::utils::normalize;

let dim = 128;
let tq = TurboQuantMSE::new(dim, 4, 42)?;
let x = normalize(&vec![1.0; dim])?;

let q = tq.quantize(&x)?;
let x_approx = tq.dequantize(&q)?;
let bound = tq.distortion_bound();
# let _ = (x_approx, bound);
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
let estimate = tq.estimate_inner_product(&q, &query)?;
# let _ = estimate;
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

`TurboQuantMSE`, `TurboQuantProd`, and the KV-cache helpers all operate on **unit-norm, finite vectors**. Call `turboquant::utils::normalize` before quantizing unless you already guarantee that invariant upstream.

Additional constraints:

- `TurboQuantProd::new` requires `bit_width >= 2`.
- `PolarQuant::new` requires `dim` to be a power of two.
- `QJL` accepts general finite vectors, not only unit vectors.
- Multi-head cache appends require every head to receive the same number of new tokens.

Malformed quantized payloads are validated before dequantization or score estimation and return typed errors instead of silently truncating or panicking.

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the module map, invariants, error-handling rules, and the library runbook.

At a high level:

```text
normalized input
  -> random rotation + scalar codebook       (TurboQuantMSE)
  -> MSE reconstruction + QJL residual       (TurboQuantProd)
  -> packed batch storage                    (batch, bitpack)
  -> single-head / multi-head KV cache       (kv_cache)
```

## Examples And Benchmarks

```bash
cargo run --example basic_quantize
cargo run --example kv_cache
cargo run --release --example benchmark
```

The benchmark example measures reconstruction error, inner-product error, recall@k, throughput, and KV-cache behavior on seeded random inputs. Treat those results as implementation-specific measurements, not as a general production claim.

## Development

```bash
cargo fmt -- --check
cargo clippy -- -D warnings
cargo test
cargo llvm-cov --workspace --summary-only
cargo audit
cargo run --example basic_quantize
cargo run --release --example benchmark -- --quick --json
```

CI runs formatting, clippy, tests, docs, line-coverage enforcement, dependency audit, and a quick structured benchmark smoke pass on every push and pull request.

## Roadmap

### Milestone 1: Adapter Hardening

Exit criteria:

- All public quantized payloads reject malformed lengths and invalid indices.
- KV-cache append paths remain transactional on failure.
- README, architecture docs, and agent context stay in sync with the code.

### Milestone 2: Performance Baseline

Exit criteria:

- Benchmarks are reproducible and documented for the main quantizers.
- Hot paths are profiled and obvious allocation waste is removed.
- A stable measurement story exists for regression tracking.

### Milestone 3: Serving-Focused Integration

Exit criteria:

- Memory and throughput constraints are documented against realistic workloads.
- SIMD and/or accelerator-backed paths exist for the main quantizers.
- The KV-cache API is validated against real model integration code.

## Known Limitations

- Random rotations and QJL sketches currently use dense `d x d` matrices, so memory is `O(d^2)`.
- The crate is single-threaded.
- There is no SIMD or GPU acceleration.
- `PolarQuant` is included as an experimental alternative and is less mature than the TurboQuant paths.
- The library currently assumes normalized keys and values; it does not learn or infer scaling.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The most important local checks are:

```bash
cargo fmt -- --check
cargo clippy -- -D warnings
cargo test
```

User-visible changes should also update [CHANGELOG.md](CHANGELOG.md).

## Help

- Bug reports and feature requests: <https://github.com/abdelstark/turboquant/issues>
- Architecture and invariants: [ARCHITECTURE.md](ARCHITECTURE.md)
- Changelog: [CHANGELOG.md](CHANGELOG.md)

## License

MIT. See [LICENSE](LICENSE).

## References

1. Zandieh, Mirrokni. [*TurboQuant: A Near-Optimal Vector Quantizer for LLM KV Cache*](https://arxiv.org/abs/2504.19874).
2. [*Quantized Johnson-Lindenstrauss Transform*](https://arxiv.org/abs/2406.03482).
3. [*PolarQuant: Polar Coordinate Quantization for KV Caches*](https://arxiv.org/abs/2502.02617).
