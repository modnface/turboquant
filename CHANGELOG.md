# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Added checked low-level scalar and codebook APIs that reject non-finite values and invalid indices.
- Added a structured benchmark report generator with `--quick` and `--json` modes for reproducible baseline measurements.
- Added CI jobs for line coverage enforcement, dependency auditing, and benchmark smoke reporting.

### Changed

- Upgraded `nalgebra` to `0.34.1` and raised the crate MSRV and CI floor to Rust `1.87.0`.

### Fixed

- Rejected out-of-range packed quantization indices instead of silently masking them.
- Made KV-cache append operations transactional so failed appends do not leave partial state behind.
- Validated malformed quantized payload lengths, sign counts, and index ranges before dequantization.
- Rejected incompatible batch extensions that mixed different bit widths.
- Enforced matching token counts across heads in multi-head KV-cache append operations.

### Documentation

- Reworked the README into a tighter library front page with cleaner workflow docs, sharper status language, and clearer benchmark guidance.
- Added an architecture and runbook document for contributors and operators.
- Refreshed agent guidance to match the current repository, command set, and CI quality gates.

## [0.1.0] - 2026-03-25

Initial release of TurboQuant — a Rust implementation of Google's TurboQuant algorithm
for near-optimal LLM KV cache vector quantization.

### Added

- **TurboQuantMSE**: MSE-optimal scalar quantization with random rotation preprocessing
- **TurboQuantProd**: Two-stage inner-product-optimal quantizer (MSE + QJL residual)
- **QJL**: 1-bit Quantized Johnson-Lindenstrauss sketch for inner product estimation
- **PolarQuant**: Hierarchical polar-coordinate quantizer with adaptive bit allocation
- **Batch quantization**: Batch MSE and Prod quantization with bit-packed storage
- **Bit-packing**: Compact storage for quantization indices and sign bits
- **Quantized KV cache**: Single-head and multi-head quantized KV cache with sliding window eviction
- **Random rotation**: QR-based random orthogonal rotation for coordinate decorrelation
- **Lloyd-Max codebooks**: Optimal scalar quantization codebooks for Beta and Gaussian distributions
- **Serde serialization**: Full `Serialize`/`Deserialize` support for all quantizer and output types
- **150 tests**: Comprehensive unit, integration, and doc tests covering all modules
