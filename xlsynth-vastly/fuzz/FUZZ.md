# xlsynth-vastly Fuzz Targets

## `diff_refsim_4value`

Generates bounded four-state Verilog expressions and environments, evaluates
them with Vastly, and compares accepted expressions against an `iverilog`
reference simulation. External compiler and simulator processes use a bounded
polling watchdog so rejected expressions and oracle timeouts do not stall the
campaign.

Failures expose four-state expression parsing or evaluation drift relative to
`iverilog`, excluding oracle-side rejection and timeout cases.

## `vast_assignments`

Builds Verilog and SystemVerilog assignments with VAST. An independent arbitrary-precision model predicts the output bits before emission. Vastly and Icarus (`iverilog` and `vvp`) check the emitted module against that prediction. This catches incorrect RTL even when both simulators agree. A compile error or mismatch reports the module. Icarus simulates both renderings in SystemVerilog mode (`-g2012`).

Operand widths range from 1 to 257 bits, with extra weight on scalars and widths near 32, 64, 128 and 256 bits. The target combines literals, four-state inputs, bit and part selects, signing and size casts, and concatenations with `>>>`, `+`, `-`, `*`, `/`, `%` and `**`. It varies the enclosing cast and destination type to test when the assignment width propagates into the expression.

### Reproducing CI coverage

The fixed-seed tests run 32 generated assignments and 288 wide arithmetic cases. Each of the six arithmetic operations crosses three operand width pairs (65/129, 129/129, 129/65) with all four signedness combinations and all four combinations of the two high bits. The separate five-second fuzz run explores new inputs on each CI run.

Run both checks from the repository root with `iverilog` and `vvp` on `PATH`. Omit `--features with-bitwuzla-system` if you do not use a system installation of Bitwuzla. The fuzz run also requires nightly Rust and `cargo-fuzz`.

```sh
cargo test --manifest-path xlsynth-vastly/fuzz/Cargo.toml \
  --features with-bitwuzla-system --lib vast_assignments
cargo +nightly fuzz run --fuzz-dir xlsynth-vastly/fuzz --sanitizer none \
  --features with-bitwuzla-system vast_assignments -- -max_total_time=5
```

### Icarus bugs and workarounds

CI runs the regular tests through the shared fuzz workspace runner. It uses `--lib icarus_workarounds -- --ignored` separately for [three checks specific to the pinned Icarus](src/vast_assignments/icarus_workarounds.rs). They simulate handwritten SystemVerilog without the fuzzer's workarounds. Ordinary local runs skip them so developers can use a newer simulator.

**A “Good news!” failure means Icarus returned the correct answer.** If the CI pin produced that result, follow the message to remove the corresponding workaround and its check, update this section and rerun the tests. Keep the other workarounds until their checks also report fixes. After removing the last check, delete the `icarus_workarounds` module and remove its dedicated command from the CI step. Any other failure needs investigation.

The [Icarus build pinned for fuzzing](https://github.com/steveicarus/iverilog/commit/ea26587b5ef485f2ca82a3e4364e58ec3307240f) can silently compute the wrong result on wires even when constant folding gives the expected bits. The generator keeps literal-only expressions unchanged.

- **Unsigned division by one.** On 65-bit wires, dividing `2^64 + 1` by one should preserve the dividend. VVP returns zero ([Icarus #1795, section 2](https://github.com/steveicarus/iverilog/issues/1795)). The target skips only the Icarus comparison for runtime unsigned division by one at width `w > 64` when the dividend exceeds `2^(w-1)`. Vastly still checks the original assignment against the model.
- **Negative integer powers.** With a signed exponent of −1, a 4-bit unsigned base of 15 gives 15 instead of 0 ([#1942](https://github.com/steveicarus/iverilog/issues/1942)), and a 33-bit base of 1 gives 0 instead of 1 ([#1984](https://github.com/steveicarus/iverilog/issues/1984)). Vastly lacks `**`, so only Icarus checks powers. Where the runtime bug would change the result, the generator casts the exponent to unsigned and checks that expression against the model.

[Icarus 13.0](https://github.com/steveicarus/iverilog/releases/tag/v13_0) reproduced all three failures. [Upstream revision `eb2f75a2`](https://github.com/steveicarus/iverilog/commit/eb2f75a2a2dc3ef110a323b0e32b08f162b05eae) passed both power examples and still returned zero for the division. When the CI pin includes [#1973](https://github.com/steveicarus/iverilog/pull/1973) and [#1999](https://github.com/steveicarus/iverilog/pull/1999), retest the power examples and remove the exponent cast. Track the division workaround separately.

## `xls_ir_codegen_semantics`

Generates bounded standard PIR directly with `xlsynth_pir::ir_random`, creates
an initial typed argument tuple with the shared random value generator, and
optionally expands it through autocov. The emitted PIR is loaded into libxls
for interpretation and Verilog/SystemVerilog codegen, then simulated through
Vastly and compared against the libxls result.

Product-pair operations are excluded from this target while its downstream
interpreter/codegen surface is characterized separately. Failures expose
PIR-to-libxls loading incompatibility, codegen semantic drift, or Vastly
simulation disagreement.
