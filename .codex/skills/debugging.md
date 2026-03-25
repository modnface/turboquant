---
name: debugging
description: Diagnosing and fixing issues in TurboQuant. Activate when encountering errors, NaN values, incorrect quantization results, numerical instability, or unexpected compression behavior. Also useful when test assertions fail.
prerequisites: none
---

# Debugging

<purpose>
Systematic approach to diagnosing numerical and logical issues in quantization code. Covers common failure modes specific to floating-point linear algebra and quantization.
</purpose>

<context>
- Numerical code is sensitive to precision, ordering, and edge cases
- All quantizers require unit-norm input — this is the #1 source of errors
- Lloyd-Max codebook generation can diverge with bad initialization
- Matrix operations via nalgebra can produce NaN if inputs are degenerate
</context>

<procedure>

1. **Identify**: Read the exact error message or failing assertion
2. **Classify**: Is it a validation error, numerical issue, or logic bug?
   - Validation: `TurboQuantError` variant → check inputs match requirements
   - Numerical: NaN, Inf, wrong magnitude → trace computation chain
   - Logic: wrong output shape or values → compare against PLAN.md formulas
3. **Isolate**: Write a minimal test reproducing the issue
4. **Trace**: For numerical issues, print intermediate values:
   - After rotation: are coordinates in [-1, 1]?
   - After quantization: are indices in [0, 2^b)?
   - After dequantization: is output unit-norm?
5. **Fix**: Apply the minimal fix, verify with test
6. **Verify**: Run full `cargo test` — no regressions

</procedure>

<patterns>
<do>

- Check for NaN early: `assert!(!value.is_nan())` in debug builds
- Verify unit-norm invariant at each stage during debugging
- Compare against known-good values from the paper or examples
- Use `cargo test -- --nocapture` to see println! output in tests
- Use small dimensions (d=4, d=8) for easier manual verification

</do>
<dont>

- Don't ignore precision warnings — they compound through the pipeline
- Don't use `println!` debugging in committed code — use `#[cfg(test)]` blocks
- Don't assume matrix operations preserve norm — verify explicitly

</dont>
</patterns>

<troubleshooting>

| Symptom | Likely Cause | Diagnostic Steps |
|---------|-------------|-----------------|
| NaN in dequantized output | Zero-norm vector or degenerate rotation | Check rotation matrix determinant ≈ 1.0 |
| MSE much worse than bound | Codebook not converged | Increase Lloyd-Max iterations in codebook.rs |
| Inner product estimate way off | QJL projection not initialized correctly | Verify projection matrix dimensions match |
| PolarQuant gives wrong dim | Dimension not power of 2 | Check `dim.is_power_of_two()` |
| `DimensionMismatch` error | Wrong vector passed to wrong quantizer | Print dim fields and input length |
| Codebook centroids all same | Bad initialization range | Check Beta PDF params for given dimension |

</troubleshooting>

<references>

- src/error.rs: All error variants and their meanings
- src/utils.rs: Norm, normalize — where precision issues originate
- src/rotation.rs: QR sign convention fix (diagonal(R) > 0)
- src/codebook.rs: Lloyd-Max convergence logic

</references>
