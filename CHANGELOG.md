# Changelog

All notable user-visible changes to this project will be documented in this file.

## Unreleased

### Added

- Runtime-dispatched SIMD backend selection for hot CPU kernels.
- Optional experimental Burn/WGPU batch backend for MSE workflows and hybrid `TurboQuantProd` scoring.
- End-to-end benchmark CLI for synthetic and real-model KV traces.
- Safetensors trace loader and Hugging Face exporter for pre-RoPE Q/K/V data.
- Repository contract docs: `AGENTS.md`, `ARCHITECTURE.md`, and `CONTRIBUTING.md`.

### Changed

- CI now runs clippy, tests, docs, and example checks with `--all-features`.
- README now includes an explicit project status statement, limitations register, roadmap, and contribution/help links.

### Fixed

- Batch scoring and dequantization now validate serialized batch layouts before decoding, preventing malformed payloads from causing panics or silent wrong behavior.
- Trace loading now rejects negative and out-of-range query positions instead of coercing them into a different prefix.
- WGPU scoring paths now validate batch dimensions and bit widths with the same contract as CPU paths.
