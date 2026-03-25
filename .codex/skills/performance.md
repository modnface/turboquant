---
name: performance
description: Performance optimization for TurboQuant. Activate when profiling, optimizing hot paths, reducing allocations, or planning SIMD/GPU acceleration. Also relevant for benchmark design.
prerequisites: cargo build --release for benchmarks
---

# Performance

<purpose>
Guide for optimizing TurboQuant's computational performance. Covers profiling, allocation reduction, and future SIMD/GPU paths identified in PLAN.md.
</purpose>

<context>
- Hot paths: rotation (matrix-vector multiply), codebook lookup, QJL projection
- Memory bottleneck: QJL projection matrix is O(d²) dense
- All computation is f64 — precision required for codebook generation
- No SIMD or GPU support yet (listed as future work in PLAN.md)
</context>

<procedure>

1. **Profile first**: `cargo build --release && cargo run --release`
2. **Identify bottleneck**: Matrix multiply (rotation, QJL) or codebook generation?
3. **Optimize allocations**: Pre-allocate output vectors, avoid cloning
4. **Consider algorithmic improvements**: Structured rotations (Hadamard) are O(d log d) vs O(d²)
5. **Benchmark**: Compare before/after with same input, release mode only
6. **Verify correctness**: Run `cargo test` after any optimization

</procedure>

<patterns>
<do>

- Always benchmark in release mode (`--release`)
- Pre-allocate vectors with `Vec::with_capacity(dim)` in hot paths
- Use nalgebra's optimized BLAS-like operations for matrix multiply
- Consider batch quantization APIs for amortizing setup cost
- Profile with `cargo flamegraph` or `perf` for CPU-bound analysis

</do>
<dont>

- Don't optimize before profiling — measure first
- Don't sacrifice numerical correctness for speed
- Don't use `unsafe` without exhaustive justification and testing
- Don't switch to f32 for speed — precision is required for codebook convergence

</dont>
</patterns>

<troubleshooting>

| Symptom | Cause | Fix |
|---------|-------|-----|
| Codebook generation slow | Many Lloyd-Max iterations for small d | Expected; d ≥ 50 uses fast Gaussian path |
| QJL construction slow | O(d²) random matrix generation | Pre-compute and reuse across calls |
| High memory for large d | Dense projection matrices | Consider sparse/structured alternatives |

</troubleshooting>

<references>

- PLAN.md: Future work section (SIMD, GPU, asymmetric quantization)
- src/codebook.rs: Lloyd-Max iteration loop — primary codebook bottleneck
- src/qjl.rs: Projection matrix allocation — primary memory bottleneck
- src/rotation.rs: QR decomposition — O(d³) construction cost

</references>
