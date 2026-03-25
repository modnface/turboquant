# TurboQuant

TurboQuant is a Rust library for research-grade vector quantization of LLM KV-cache style vectors, with CPU SIMD kernels, an experimental WGPU batch backend, and benchmark tooling for synthetic and model-derived traces.

## Status

As of 2026-03-25, this project is **alpha**. It is suitable for local research, benchmark work, and library integration experiments. It is **not yet suitable** as a drop-in production inference backend for a serving system. Known limitations include the experimental WGPU path, model-agnostic pre-RoPE trace handling, and unresolved dependency-risk warnings in optional transitive GPU crates.

## Why It Exists

This crate exists to make TurboQuant-style KV-cache compression practical to evaluate from Rust without rebuilding the surrounding quantization math, packed storage, or benchmark harness for every experiment.

## Who It Is For

- Researchers evaluating KV-cache compression quality and memory tradeoffs.
- Infra engineers prototyping quantized attention storage or retrieval paths.
- Contributors who want a typed, test-covered Rust implementation instead of notebook code.

## Installation

```toml
[dependencies]
turboquant = "0.1.0"
```

Rust `1.87.0+` is required.

Feature flags:

- default: scalar CPU path plus runtime-dispatched SIMD
- `gpu`: experimental Burn/WGPU batch backend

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
| `BatchQuantizedMSE` / `BatchQuantizedProd` | Packed batch storage | Validate layout after deserialization |
| `QuantizedKVCache` | Single-head quantized cache | Useful for attention-score experiments |
| `MultiHeadKVCache` | Multi-head cache wrapper | Enforces matching token counts per head |
| `KvTrace` | Safetensors trace loader | For exported real-model workloads |

## Input Contract

Most of the crate assumes **finite, unit-norm vectors**.

- `TurboQuantMSE`, `TurboQuantProd`, and KV-cache keys and values require normalized inputs.
- `TurboQuantProd::new` requires `bit_width >= 2`.
- `PolarQuant::new` requires a power-of-two dimension.
- `QJL` accepts finite vectors and validates sketch lengths before use.
- Deserialized `BatchQuantizedMSE` and `BatchQuantizedProd` payloads should be treated as untrusted data; use `validate_layout()` before external reuse.
- `KvTrace` rejects negative or out-of-range query positions.

If you are feeding raw activations into the library, call `turboquant::utils::normalize` first unless you already enforce the unit-norm invariant upstream.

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

### Backend-Aware Batch APIs

```rust
use turboquant::{
    batch_attention_scores_mse_with_backend, batch_quantize_mse_with_backend, ExecutionBackend,
    TurboQuantMSE,
};
use turboquant::utils::normalize;

let dim = 128;
let quantizer = TurboQuantMSE::new(dim, 4, 42)?;
let vectors = vec![normalize(&vec![1.0; dim])?, normalize(&vec![0.5; dim])?];
let query = normalize(&vec![0.25; dim])?;

let batch = batch_quantize_mse_with_backend(ExecutionBackend::Simd, &quantizer, &vectors)?;
let scores =
    batch_attention_scores_mse_with_backend(ExecutionBackend::Simd, &quantizer, &batch, &query)?;

# let _ = scores;
# Ok::<(), turboquant::TurboQuantError>(())
```

## How It Works

```text
input vector
  -> random rotation
  -> scalar quantization                     (TurboQuantMSE)
  -> residual sketch for dot products       (TurboQuantProd / QJL)
  -> packed storage for batches and caches  (batch, bitpack, kv_cache)
  -> optional execution backends            (backend, gpu)
```

More detail lives in [ARCHITECTURE.md](ARCHITECTURE.md).

## Benchmarks

The repository includes both kernel-level and end-to-end benchmark paths.

- `cargo bench --bench kernels`
  Measures CPU kernel throughput for dot products, MSE batch quantization, and attention-score estimation with scalar and SIMD backends.
- `cargo run --release --example benchmark -- --quick`
  Runs an end-to-end evaluation with logit RMSE, attention-output RMSE, Recall@{1,5,10}, compression ratio, and throughput on model-shaped synthetic workloads.

Experimental WGPU path:

```bash
cargo run --release --example benchmark --features gpu -- --quick --backend wgpu
```

Real-model trace flow:

```bash
python scripts/export_hf_kv.py \
  --model mistralai/Mistral-7B-Instruct-v0.3 \
  --input prompts.jsonl \
  --output traces/mistral_layer0_head0.safetensors \
  --layer 0 \
  --head 0

cargo run --release --example benchmark -- --trace traces/mistral_layer0_head0.safetensors
```

Notes:

- The Rust benchmark normalizes loaded vectors to match the crate’s current unit-norm contract.
- The Python exporter writes pre-RoPE Q/K/V projections from Hugging Face attention modules.
- The Burn/WGPU path currently accelerates the MSE stage fully and uses a hybrid GPU+CPU path for `TurboQuantProd`.

## Validation Commands

These commands are the current repository quality gates:

```bash
cargo fmt -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-features
cargo check --examples --all-features
cargo llvm-cov --workspace --all-features --summary-only
cargo audit
```

## Limitations Register

- The WGPU backend is experimental and should be treated as a benchmark/prototyping path, not a production serving guarantee.
- The crate is a library. It does not provide service deployment, request tracing, health checks, or monitoring endpoints.
- Real-model evaluation currently depends on exported pre-RoPE traces rather than direct model execution in Rust.
- Optional GPU dependencies pull in transitive crates with unmaintained warnings from `cargo audit`; see the audit output before enabling that stack in a sensitive environment.
- `PolarQuant` remains an experimental alternative quantizer.

## Roadmap

### Milestone 1: API Hardening

Exit criteria: complete public API docs, serialized payload validation on all packed types, and stable all-features CI coverage above threshold.

### Milestone 2: GPU Backend Maturity

Exit criteria: full-feature parity for batch scoring paths, documented performance envelope, and clear support matrix per platform.

### Milestone 3: Broader Model Evaluation

Exit criteria: scripted evaluation workflow across the supported benchmark suites and a documented reproducibility path for published numbers.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, quality gates, and review expectations.

## Help

- Open an issue on the GitHub repository for bugs, regressions, or unclear behavior.
- Read [ARCHITECTURE.md](ARCHITECTURE.md) for module boundaries and invariants.
- Read [AGENTS.md](AGENTS.md) if you are using an autonomous coding agent on this repository.

## Changelog

User-visible changes are tracked in [CHANGELOG.md](CHANGELOG.md).

## License

MIT. See [LICENSE](LICENSE).

## References

1. Zandieh, Mirrokni. [*TurboQuant: A Near-Optimal Vector Quantizer for LLM KV Cache*](https://arxiv.org/abs/2504.19874)
2. [*Quantized Johnson-Lindenstrauss Transform*](https://arxiv.org/abs/2406.03482)
3. [*PolarQuant: Polar Coordinate Quantization for KV Caches*](https://arxiv.org/abs/2502.02617)
