# Architecture

## Project Identity

TurboQuant is a Rust library for experimenting with near-optimal vector quantization of normalized vectors, especially in LLM KV-cache style workloads.

Deployment context: library crate plus example binaries. This repository does not expose a network service or a deployment artifact.

## Status

As of 2026-03-25, the crate is alpha. It is suitable for research and prototype integration work on normalized vectors. It is not yet a production-ready LLM serving component.

## System Map

```text
input vector
  -> validation
  -> rotation or polar transform
  -> scalar codebook lookup
  -> packed representation
  -> batch storage / KV-cache adapter
```

### Module Responsibilities

- `src/error.rs`: typed errors used across the library.
- `src/utils.rs`: norms, normalization, Beta/Gaussian helpers, and input validation helpers.
- `src/rotation.rs`: QR-based random orthogonal rotations.
- `src/codebook.rs`: Lloyd-Max codebooks for coordinate quantization.
- `src/scalar_quant.rs`: scalar quantization over a `Codebook`.
- `src/turboquant_mse.rs`: rotation + scalar quantization for reconstruction.
- `src/qjl.rs`: QJL sign sketch for inner-product estimation.
- `src/turboquant_prod.rs`: MSE stage plus QJL residual correction.
- `src/polar.rs`: recursive polar-coordinate quantization.
- `src/bitpack.rs`: packed byte storage for indices and sign bits.
- `src/batch.rs`: packed batch operations and statistics.
- `src/kv_cache.rs`: single-head and multi-head KV-cache wrappers.

## Critical Invariants

- `TurboQuantMSE`, `TurboQuantProd`, and KV-cache keys/values require finite unit-norm inputs.
- `QJL` inputs and queries must be finite.
- `PolarQuant` requires a power-of-two dimension.
- Quantized payloads must match the quantizer that consumes them:
  - correct dimension
  - correct bit width
  - correct index range
  - correct sign count / level count
- KV-cache append must be transactional. A failed append must not mutate cache state.
- Multi-head append requires the same number of new tokens for every head.

These invariants are enforced in code and should remain true after every change.

## Error-Handling Rules

- Constructors validate dimensions and bit widths immediately.
- Public dequantization and estimation paths validate malformed serialized payloads before use.
- Packing rejects out-of-range indices instead of truncating them.
- Cache append failures return errors without leaving partially appended state behind.
- `Internal` is reserved for impossible states or invariant violations inside the crate.

## Performance Notes

- Random rotations and QJL projections currently allocate dense `d x d` matrices, so memory use is `O(d^2)`.
- The library is single-threaded.
- There is no SIMD or GPU acceleration today.
- Benchmark numbers should be generated from `examples/benchmark.rs`, not copied from memory.

## Verification Runbook

Use these commands before merging changes:

```bash
cargo fmt -- --check
cargo clippy -- -D warnings
cargo test
cargo llvm-cov --workspace --summary-only
cargo audit
```

Optional manual checks:

```bash
cargo run --example basic_quantize
cargo run --example kv_cache
cargo run --release --example benchmark
cargo run --release --example benchmark -- --quick --json
```

## Debugging Guide

- `NotUnitVector`: normalize the input or fix the upstream invariant.
- `LengthMismatch`: the quantized payload or multi-head append inputs do not match the expected shape.
- `InvalidQuantizationIndex`: a packed or deserialized payload contains an index outside the codebook range.
- `InvalidValue`: a non-finite or otherwise invalid numeric input crossed a public boundary.
- Unexpected cache behavior: inspect `CacheStats` or `MultiHeadCacheStats`, then reproduce with a fixed seed.

## Conscious Tradeoffs

- The code prefers explicit validation and typed errors over permissive fallback behavior.
- The implementation prioritizes correctness and inspectability over serving-path performance.
- CI uploads both `lcov.info` and a quick benchmark JSON artifact to make regression tracking concrete.
- `PLAN.md` contains algorithm notes and future ideas; this file is the stable architecture and operations reference.
