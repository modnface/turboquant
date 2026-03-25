# Architecture

## Overview

TurboQuant is a library, not a long-running service. Its “production” surface is the Rust API plus the bundled benchmark/export tooling.

The main data path is:

```text
finite vector
  -> normalize to unit norm
  -> random rotation / scalar codebook quantization      (TurboQuantMSE)
  -> optional residual sketch                            (TurboQuantProd / QJL)
  -> bit-packed batch or KV-cache storage                (batch, kv_cache, bitpack)
  -> score / reconstruct on scalar, SIMD, or WGPU paths (backend, gpu)
```

## Modules

- `turboquant_mse`: stage-1 quantizer for reconstruction quality.
- `turboquant_prod`: stage-2 composition for inner-product quality.
- `qjl`: residual sketch and estimators.
- `batch`: packed batch containers and high-throughput scoring helpers.
- `kv_cache`: stateful cache wrappers for attention-style workloads.
- `backend`: scalar/SIMD math kernels.
- `gpu`: optional Burn/WGPU acceleration for batch operations.
- `trace`: safetensors trace ingestion for benchmark inputs.
- `codebook`, `scalar_quant`, `rotation`, `bitpack`, `utils`: supporting primitives.

## Key Design Decisions

- Finite, unit-norm vectors are a crate-level contract. The quantizer design and published error bounds assume that input space.
- `TurboQuantProd` is intentionally built on top of `TurboQuantMSE` plus QJL so reconstruction and inner-product paths share the same stage-1 representation.
- CPU kernels expose scalar and runtime-dispatched SIMD paths explicitly for benchmarking and reproducibility.
- The WGPU backend is opt-in and experimental. It accelerates the MSE stage fully and uses CPU QJL correction for the `TurboQuantProd` path.
- Real-model benchmarking is handled by exporting pre-RoPE Q/K/V tensors so the Rust side stays model-agnostic.

## Invariants

- Dimensions must match the quantizer or cache configuration.
- Quantizer inputs must be finite. Most public quantizer and cache APIs also require unit-norm vectors.
- Packed batch payloads must have the expected row count, bit width, and packed byte length.
- Trace query positions must be non-negative and within the available token prefix.
- Multi-head cache operations require every head to append the same number of new tokens.

## Failure Model

- Invalid user input should return `TurboQuantError`, not silently coerce.
- Internal invariant failures should be rare and are treated as bugs.
- There is no network or external service dependency in the library itself. The only external I/O surface is trace loading and the optional Python exporter.

## Operational Runbook

For a library release candidate:

1. Run `cargo fmt -- --check`.
2. Run `cargo clippy --all-targets --all-features -- -D warnings`.
3. Run `cargo test --all-features`.
4. Run `cargo check --examples --all-features`.
5. Run `cargo llvm-cov --workspace --all-features --summary-only`.
6. Run `cargo audit`.
7. Run the quick benchmark on CPU, and on WGPU if the feature is enabled.

For a numerical regression:

1. Reproduce with `examples/benchmark.rs` on a minimal workload.
2. Compare scalar vs SIMD vs WGPU outputs.
3. Check whether the failure is in rotation/codebook math, packed batch decoding, or benchmark trace preparation.
4. Add a regression test before changing the implementation.

## Non-Goals

- This repository does not provide an inference server, deployment manifests, health endpoints, or request tracing. Those concerns belong to downstream systems integrating the library.
