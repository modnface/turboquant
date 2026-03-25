# Contributing

## Scope

This repository is a Rust library for TurboQuant-style KV-cache compression research. Contributions should prioritize correctness, typed errors, reproducible benchmarks, and honest documentation over feature count.

## Prerequisites

- Rust `1.87.0`
- `cargo fmt`, `clippy`, `llvm-tools-preview`
- Optional for trace export: Python 3 with `torch`, `transformers`, `numpy`, and `safetensors`

## Local Setup

```bash
cargo fmt -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-features
cargo check --examples --all-features
```

For coverage and dependency review:

```bash
cargo llvm-cov --workspace --all-features --summary-only
cargo audit
```

For benchmark smoke tests:

```bash
cargo run --release --example benchmark -- --quick
cargo run --release --example benchmark --features gpu -- --quick --backend wgpu
```

## Contribution Rules

- Keep public APIs explicit about preconditions and failure modes.
- Do not silently clamp, truncate, or reinterpret malformed external input.
- Add or update tests for every bug fix and every new documented behavior.
- If you change measured behavior, update the relevant benchmark path or documentation.
- Keep experimental surfaces labeled as experimental until their guarantees improve materially.

## Code Review Expectations

- Formatting and clippy must be clean.
- All tests must pass with `--all-features`.
- New user-visible behavior must be documented in `README.md` and `CHANGELOG.md`.
- Non-obvious design choices should be explained either in code comments or in `ARCHITECTURE.md`.

## Reporting Issues

Use the GitHub issue tracker. A useful report includes:

- exact command or API call
- input shape / bit width / backend
- expected behavior
- actual behavior
- crate version or commit hash

## Release Hygiene

Before tagging a release candidate:

- update `CHANGELOG.md`
- update the status statement in `README.md`
- rerun lint, tests, coverage, audit, and benchmark smoke commands
