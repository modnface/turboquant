---
name: testing
description: Testing patterns for TurboQuant. Activate when writing, modifying, or debugging tests. Covers unit test structure, floating-point assertions, statistical property tests, and compression ratio validation.
prerequisites: approx crate (dev-dependency)
---

# Testing

<purpose>
Guide for writing and maintaining tests in the TurboQuant codebase. All modules use Rust's built-in #[test] with the approx crate for floating-point comparisons.
</purpose>

<context>
- 33 unit tests across all modules, 1 doc-test in lib.rs
- Tests run in ~5s: `cargo test`
- Floating-point comparisons use `approx::assert_relative_eq!`
- Tests are co-located in each module: `#[cfg(test)] mod tests { ... }`
- No integration test directory — all tests are unit tests
</context>

<procedure>

1. Add test to the `#[cfg(test)] mod tests` block in the relevant module
2. Import: `use super::*;` and `use approx::assert_relative_eq;`
3. Name: `test_<what_is_being_tested>` — descriptive, snake_case
4. For randomized tests, use a fixed seed for reproducibility
5. Run: `cargo test <test_name>` to run single test, `cargo test` for all
6. Verify: 0 failures, 0 ignored

</procedure>

<patterns>
<do>

- Use fixed RNG seeds (e.g., `42`) for reproducible tests
- Test boundary conditions: dimension=1, bit_width=1, bit_width=8
- Test error cases: invalid dimension, non-unit vectors, dimension mismatch
- Verify mathematical properties: distortion bounds, compression ratios
- Use `assert_relative_eq!(actual, expected, epsilon = 1e-6)` for floats

</do>
<dont>

- Don't use random seeds without documenting them — tests must be deterministic
- Don't compare f64 with `==` — always use approx assertions
- Don't test implementation details — test public API behavior
- Don't write tests that take >1s individually — keep the suite fast

</dont>
</patterns>

<examples>

Example: Testing a quantizer's compression ratio
```rust
#[test]
fn test_compression_ratio() {
    let dim = 128;
    let bits = 4;
    let tq = TurboQuantMSE::new(dim, bits, 42).unwrap();
    let x = normalize(&(0..dim).map(|i| i as f64).collect::<Vec<_>>()).unwrap();
    let q = tq.quantize(&x).unwrap();
    let expected_ratio = 64.0 / bits as f64;  // f64=64bits / b bits
    assert_relative_eq!(q.compression_ratio(), expected_ratio, epsilon = 0.1);
}
```

Example: Testing error handling
```rust
#[test]
fn test_invalid_bit_width() {
    let result = TurboQuantMSE::new(64, 0, 42);
    assert!(result.is_err());
    assert!(matches!(result.unwrap_err(), TurboQuantError::InvalidBitWidth(0)));
}
```

</examples>

<troubleshooting>

| Symptom | Cause | Fix |
|---------|-------|-----|
| Flaky test with different results | Non-deterministic RNG seed | Use a fixed seed in test |
| `assert_relative_eq` fails with tiny epsilon | Accumulated floating-point error | Increase epsilon or use absolute_epsilon |
| Test passes locally, fails in release | Optimization changes float ordering | Use `epsilon = 1e-4` or wider tolerance |

</troubleshooting>

<references>

- src/turboquant_mse.rs:170-211: MSE quantizer tests (good pattern reference)
- src/codebook.rs:190-240: Codebook generation tests
- src/qjl.rs:180-230: QJL sketch tests with statistical bounds

</references>
