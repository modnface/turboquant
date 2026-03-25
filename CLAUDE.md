<identity>
TurboQuant: Rust implementation of Google's TurboQuant algorithm for near-optimal LLM KV cache vector quantization.
</identity>

<stack>

| Layer       | Technology | Version | Notes                              |
|-------------|------------|---------|------------------------------------|
| Language    | Rust       | 2021 ed | MSRV 1.86 (see Cargo.toml)         |
| Build       | Cargo      | 1.86+   | NEVER use make or custom scripts   |
| Linear alg  | nalgebra   | 0.33    | QR decomposition, matrix ops       |
| RNG         | rand       | 0.8     | + rand_distr 0.4 for distributions |
| Errors      | thiserror  | 2       | Derive macro for error enums       |
| Serialization | serde    | 1       | derive feature enabled             |
| Numerics    | num-traits | 0.2     | Float trait bounds                  |
| Test        | built-in   | —       | #[test] + approx 0.5 (dev)        |

</stack>

<structure>

```
src/
├── lib.rs               # Public API, module declarations, re-exports [agent: modify]
├── main.rs              # CLI binary demo [agent: modify]
├── error.rs             # TurboQuantError enum, Result<T> alias [agent: modify]
├── utils.rs             # norm, normalize, inner_product, beta_pdf, lgamma [agent: modify]
├── rotation.rs          # RandomRotation via QR of Gaussian matrix [agent: modify]
├── codebook.rs          # Lloyd-Max codebook generation for Beta/Gaussian [agent: modify]
├── scalar_quant.rs      # ScalarQuantizer wrapping Codebook [agent: modify]
├── turboquant_mse.rs    # Stage 1: rotation + scalar quantization (MSE-optimal) [agent: modify]
├── qjl.rs               # 1-bit Quantized Johnson-Lindenstrauss sketch [agent: modify]
├── turboquant_prod.rs   # Two-stage IP-optimal (MSE + QJL residual) [agent: modify]
├── polar.rs             # Hierarchical polar-coordinate quantizer [agent: modify]
├── batch.rs             # Batch quantization with bit-packed storage [agent: modify]
├── bitpack.rs           # Bit-packing for quantization indices and signs [agent: modify]
└── kv_cache.rs          # Quantized KV cache (single + multi-head) [agent: modify]
examples/
├── basic_quantize.rs    # MSE + inner product estimation demo [agent: modify]
├── kv_cache.rs          # KV cache compression simulation [agent: modify]
└── benchmark.rs         # Throughput and accuracy benchmarks [agent: modify]
tests/
└── serde_roundtrip.rs   # Serialization roundtrip integration tests [agent: modify]
Cargo.toml               # Package manifest [agent: modify with care]
Cargo.lock               # Dependency lock [agent: READ ONLY — auto-generated]
PLAN.md                  # Architecture & algorithm reference [agent: READ ONLY]
```

</structure>

<commands>

| Task             | Command                              | Notes                           |
|------------------|--------------------------------------|---------------------------------|
| Build (debug)    | `cargo build`                        | Fast compile, no optimizations  |
| Build (release)  | `cargo build --release`              | Optimized, use for benchmarks   |
| Run CLI          | `cargo run`                          | Demos MSE + Prod quantizers     |
| Test (all)       | `cargo test`                         | 146 unit + 8 integration + 3 doc tests |
| Test (module)    | `cargo test codebook`                | Filter by module/test name      |
| Check            | `cargo check`                        | Type-check without codegen      |
| Clippy           | `cargo clippy -- -D warnings`        | Lint — treat warnings as errors |
| Format           | `cargo fmt`                          | Rustfmt formatting              |
| Format (check)   | `cargo fmt -- --check`               | CI-safe format check            |
| Example          | `cargo run --example basic_quantize` | MSE + IP demo                   |
| Example          | `cargo run --example kv_cache`       | KV cache compression demo       |
| Example          | `cargo run --example benchmark`      | Throughput & accuracy benchmarks |
| Doc              | `cargo doc --open`                   | Generate and open docs          |

</commands>

<conventions>
<code_style>

- **Naming**: snake_case for functions/variables, PascalCase for types/structs/enums, SCREAMING_SNAKE for constants
- **Files**: snake_case.rs matching the primary type or concept within
- **Modules**: Declared in lib.rs, one file per algorithm stage
- **Imports**: Group: std → external crates → crate-internal. Use `use crate::` for internal imports.
- **Visibility**: `pub` for API types and methods. Keep internals private. Re-export key types from lib.rs.
- **Generics**: Prefer concrete f64 over generic Float bounds unless generics are clearly needed.
- **Constructors**: `::new()` returning `Result<Self>` with validation.

</code_style>

<patterns>
<do>

- Validate inputs (dimension, bit_width) in constructors, return `TurboQuantError`
- Use `thiserror` derive for all error variants
- Derive `Serialize, Deserialize` on all output/quantized types
- Write `#[cfg(test)] mod tests` at the bottom of each module
- Use `approx::assert_relative_eq!` for floating-point comparisons in tests
- Keep algorithm stages composable — each quantizer is self-contained
- Use nalgebra `DMatrix<f64>` for matrix operations
- Document public APIs with `///` doc comments including mathematical notation

</do>
<dont>

- Don't use `unwrap()` or `expect()` in library code — return `Result<T>` instead
- Don't allocate in hot loops — pre-allocate vectors when possible
- Don't use `f32` — the library uses `f64` throughout for numerical precision
- Don't add external dependencies without justification — keep the dependency tree lean
- Don't modify the mathematical algorithms without referencing the paper — see PLAN.md for formulas

</dont>
</patterns>

<commit_conventions>

Format: `type(scope): description`
Types: feat, fix, refactor, test, docs, perf, chore
Scopes: mse, prod, qjl, polar, codebook, rotation, utils, examples, ci
Example: `feat(polar): add adaptive bit allocation per level`

</commit_conventions>
</conventions>

<workflows>
<new_feature>

1. Read PLAN.md for algorithm context and design decisions
2. Create or modify the relevant module in `src/`
3. Add public types/functions and re-export from `lib.rs` if part of public API
4. Write unit tests in a `#[cfg(test)] mod tests` block
5. Run `cargo test` — all 153+ tests must pass
6. Run `cargo clippy -- -D warnings` — zero warnings
7. Run `cargo fmt` — auto-format
8. If adding a new example, add `[[example]]` entry to Cargo.toml
9. Commit with conventional format

</new_feature>

<bug_fix>

1. Write a failing test that reproduces the bug
2. Fix the code
3. Run `cargo test` — all tests pass including the new one
4. Run `cargo clippy -- -D warnings`
5. Commit: `fix(scope): description`

</bug_fix>

<adding_dependency>

1. Justify why existing dependencies can't solve the problem
2. Add to `[dependencies]` in Cargo.toml with version pinned to major
3. Run `cargo build` to update Cargo.lock
4. Run `cargo test` to verify no regressions

</adding_dependency>
</workflows>

<boundaries>
<forbidden>

DO NOT modify under any circumstances:
- `.env`, `.env.*`, any credential/secret files
- `Cargo.lock` directly (auto-generated by cargo)

</forbidden>

<gated>

Modify ONLY with explicit human approval:
- Cargo.toml `[dependencies]` section (adding/removing/upgrading deps)
- Public API signatures in lib.rs (breaking changes)
- Mathematical algorithm implementations (must reference paper)
- CI/CD pipeline configurations (when added)

</gated>

<safety_checks>

Before ANY destructive operation:
1. State what you're about to do
2. State what could go wrong
3. Wait for confirmation

</safety_checks>
</boundaries>

<troubleshooting>
<known_issues>

| Symptom                                    | Cause                              | Fix                                        |
|--------------------------------------------|------------------------------------|--------------------------------------------|
| `NotUnitVector` error on quantize          | Input vector not normalized        | Call `utils::normalize(&x)` first          |
| `InvalidDimension(0)` on PolarQuant        | Dim must be power of 2             | Pad or select power-of-2 dimension         |
| `InvalidBitWidth` error                    | bit_width outside 1..=8            | Use 2-4 bits (typical for KV cache)        |
| Lloyd-Max codebook slow for small d        | Exact Beta PDF with many iterations| Normal for d < 10; d ≥ 50 uses Gaussian    |
| Large matrix allocation in QJL             | Projection is d×d dense            | Expected; memory = O(d²) for projection    |

</known_issues>

<recovery_patterns>

1. Read the error message — `TurboQuantError` variants are self-describing
2. `cargo clean && cargo build` if build state is corrupted
3. `cargo update` if dependency resolution fails
4. Check `PLAN.md` for algorithm invariants if numerical results seem wrong
5. If stuck, ask for help with the specific error and module name

</recovery_patterns>
</troubleshooting>

<architecture_notes>

**Algorithm pipeline**: Random rotation converts structured vectors → i.i.d. Beta-distributed coordinates → enables near-optimal scalar quantization.

**Key invariant**: All quantizers expect unit-norm input vectors (‖x‖₂ = 1). The `NotUnitVector` error enforces this.

**Bit allocation**: TurboQuantProd uses (b-1) bits for MSE stage + 1 bit for QJL residual. This split is theoretically optimal.

**Codebook generation**: Lloyd-Max uses exact Beta PDF for d < 50, Gaussian approximation for d ≥ 50 (negligible accuracy loss, major speed gain).

**PolarQuant**: Recursive polar decomposition with `log₂(d)` levels. Dimension must be power of 2.

</architecture_notes>

<skills>

Modular skills in `.codex/skills/` (symlinked at `.claude/skills/` and `.agents/skills/`).

Available skills:
- `_index.md`: Skill registry and discovery metadata
- `testing.md`: Testing patterns, assertions, and coverage strategy
- `algorithm-implementation.md`: Guide for implementing new quantization algorithms
- `debugging.md`: Diagnosing numerical issues and common failure modes
- `performance.md`: Optimization patterns for numerical Rust code

</skills>

<memory>
<project_decisions>

- 2026-03-25: Use nalgebra for QR — clean Householder QR, proper orthogonal matrices — rejected: manual Gram-Schmidt (numerically unstable)
- 2026-03-25: Lloyd-Max on Beta for d<50, Gaussian for d≥50 — negligible accuracy loss, major speed gain — rejected: always exact Beta (too slow for large d)
- 2026-03-25: (b-1)+1 bit split for TurboQuantProd — theoretically optimal per paper — rejected: equal split (suboptimal)
- 2026-03-25: f64 throughout — numerical precision critical for quantization bounds — rejected: f32 (insufficient precision for codebook generation)

</project_decisions>

<lessons_learned>

- Random rotation sign convention matters: ensure diagonal(R) > 0 after QR to get proper rotations, not reflections
- Beta distribution PDF for marginal coordinates: f(x) ∝ (1-x²)^((d-3)/2), support [-1, 1]
- Codebook boundary initialization significantly affects Lloyd-Max convergence speed

</lessons_learned>
</memory>
