# AGENTS.md

TurboQuant is a Rust library for research-grade vector quantization of normalized vectors, with a focus on LLM KV-cache compression experiments.

## Status

- Alpha as of 2026-03-25
- Suitable for research, benchmarking, and prototype integrations
- Not yet suitable for production serving paths that need SIMD/GPU acceleration, low-memory transforms, or stable serialization compatibility

## Commands

```bash
cargo build
cargo fmt -- --check
cargo clippy -- -D warnings
cargo test
cargo llvm-cov --workspace --summary-only
cargo audit
cargo run --example basic_quantize
cargo run --example kv_cache
cargo run --release --example benchmark
cargo run --release --example benchmark -- --quick --json
```

## Critical Invariants

- `TurboQuantMSE`, `TurboQuantProd`, and KV-cache keys/values require finite unit-norm inputs.
- `QJL` requires finite inputs and validates sign sketch length before use.
- `PolarQuant` requires a power-of-two dimension.
- Packed batches cannot be merged across different bit widths.
- KV-cache append is transactional.
- Multi-head append requires the same number of new tokens for every head.
- Dense rotations and QJL projections are `O(d^2)` in memory.

## Constraints

- Do not edit `Cargo.lock` directly.
- Do not add or upgrade dependencies without explicit approval.
- Do not change mathematical formulas or public API signatures without explicit approval.
- Keep `f64` as the numeric type unless the project owner explicitly decides otherwise.

## Where To Read Next

- [README.md](README.md) for project status, quickstart, roadmap, and limitations
- [ARCHITECTURE.md](ARCHITECTURE.md) for the module map, invariants, and runbook
- [PLAN.md](PLAN.md) for algorithm notes and future ideas
- [CLAUDE.md](CLAUDE.md) for the longer agent-oriented project context
