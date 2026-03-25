<identity>
TurboQuant is a Rust library for research-grade vector quantization of normalized vectors, with a focus on LLM KV-cache compression experiments.
</identity>

<status>

- Stage: alpha as of 2026-03-25
- Suitable for: benchmarking, algorithm research, prototype integrations
- Not yet suitable for: production serving paths that need SIMD/GPU acceleration, low-memory transforms, or stable serialization compatibility

</status>

<stack>

| Layer | Technology | Version |
|-------|------------|---------|
| Language | Rust | 2021 edition |
| Toolchain floor | rustc | 1.87.0 (covered by CI) |
| Linear algebra | nalgebra | 0.34.1 |
| RNG / distributions | rand, rand_distr | 0.8, 0.4 |
| Errors | thiserror | 2 |
| Serialization | serde | 1 |
| Numerics | num-traits | 0.2 |

</stack>

<structure>

```
src/
├── lib.rs             # public API and re-exports
├── error.rs           # TurboQuantError and Result alias
├── utils.rs           # norms, normalization, PDFs, input validation helpers
├── rotation.rs        # random orthogonal rotation
├── codebook.rs        # Lloyd-Max codebooks
├── scalar_quant.rs    # scalar quantizer wrapper
├── turboquant_mse.rs  # reconstruction-oriented quantizer
├── qjl.rs             # 1-bit QJL sketch
├── turboquant_prod.rs # MSE + QJL residual quantizer
├── polar.rs           # hierarchical polar quantizer
├── bitpack.rs         # packed index and sign storage
├── batch.rs           # packed batch helpers and stats
├── kv_cache.rs        # single-head and multi-head quantized KV caches
└── main.rs            # demo binary
examples/              # runnable demos and benchmark harness
tests/                 # integration tests
ARCHITECTURE.md        # architecture map, invariants, runbook
PLAN.md                # algorithm notes and implementation plan
```

</structure>

<commands>

- Build: `cargo build`
- Test: `cargo test`
- Lint: `cargo clippy -- -D warnings`
- Format check: `cargo fmt -- --check`
- Coverage: `cargo llvm-cov --workspace --summary-only`
- Audit: `cargo audit`
- Demo: `cargo run --example basic_quantize`
- KV cache example: `cargo run --example kv_cache`
- Benchmarks: `cargo run --release --example benchmark`
- Quick benchmark JSON: `cargo run --release --example benchmark -- --quick --json`

</commands>

<invariants>

- `TurboQuantMSE`, `TurboQuantProd`, and KV-cache keys/values require finite unit-norm inputs.
- `QJL` accepts finite inputs and validates sketch length before dequantization or score estimation.
- `PolarQuant` requires `dim` to be a power of two.
- Packed batches cannot be merged across different bit widths.
- KV-cache append is transactional: failed appends must not mutate stored state.
- Multi-head append requires every head to receive the same number of new tokens.
- Dense rotations and QJL projections are `O(d^2)` in memory.

</invariants>

<workflow>

1. Read `ARCHITECTURE.md` and `PLAN.md` before changing algorithm-sensitive code.
2. Add or update tests before fixing bugs in quantization, packing, or KV-cache paths.
3. Keep public API signatures stable unless a human explicitly approves a breaking change.
4. Run `cargo fmt -- --check`, `cargo clippy -- -D warnings`, and `cargo test` before finishing.

</workflow>

<constraints>

- Do not edit `Cargo.lock` directly.
- Do not add or upgrade dependencies without explicit approval.
- Do not change mathematical formulas or public API signatures without explicit approval.
- Keep `f64` as the numeric type unless the project owner explicitly decides otherwise.

</constraints>

<gotchas>

- `NotUnitVector` is an expected boundary error; normalize inputs instead of bypassing it.
- Invalid serialized quantized payloads now fail with typed errors such as `LengthMismatch` and `InvalidQuantizationIndex`.
- `QuantizedKVCache::attention_output` treats `temperature <= 0.0` as "auto-scale by 1/sqrt(dim)".
- `PolarQuant` is more experimental than the TurboQuant paths and should be treated accordingly.

</gotchas>

<current_state>

- Core quantizers, bit-packing, batch helpers, and KV-cache adapters are implemented and covered by tests.
- CI runs formatting, clippy, tests, and docs on pushes and pull requests.
- Main remaining gaps are performance work, broader integration validation, and clearer production-serving boundaries.
- CI now also enforces a minimum overall line coverage threshold and runs a quick benchmark smoke job.

</current_state>
