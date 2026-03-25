# Contributing to TurboQuant

## Prerequisites

- Rust 1.87+ with cargo (see `rust-version` in Cargo.toml for MSRV)
- Git

## Development Workflow

1. Fork the repository and create a feature branch
2. Make your changes
3. Ensure all checks pass:
   ```sh
   cargo test
   cargo clippy -- -D warnings
   cargo fmt
   ```
4. Commit using conventional format: `type(scope): description`
   - Types: `feat`, `fix`, `refactor`, `test`, `docs`, `perf`, `chore`
   - Scopes: `mse`, `prod`, `qjl`, `polar`, `codebook`, `rotation`, `utils`, `examples`, `ci`
   - See `CLAUDE.md` for full conventions
5. Open a pull request against `master`

## Important Notes

- **Mathematical algorithms**: Changes to quantization algorithms must reference the
  original paper. See `PLAN.md` for formulas and design decisions.
- **Numerical precision**: The library uses `f64` throughout. Do not introduce `f32`.
- **No unwrap in library code**: Return `Result<T>` with `TurboQuantError` variants.

## Bug Reports

Please file issues at the [issue tracker](https://github.com/abdelstark/turboquant/issues)
with steps to reproduce and relevant error messages.
