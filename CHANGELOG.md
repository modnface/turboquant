# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
