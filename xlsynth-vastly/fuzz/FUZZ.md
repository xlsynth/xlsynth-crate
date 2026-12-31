# xlsynth-vastly Fuzz Targets

`diff_refsim_4value` and `vast_assignments` use the
[differential test tools](../TESTING.md).

## `diff_refsim_4value`

Generates bounded four-state Verilog expressions and environments. Vastly
and a second simulator evaluate the same normalized expression. When the
result bits or inferred widths differ, consult the IEEE SystemVerilog
Language Reference Manual (LRM) to determine the expected behavior.

The target skips samples if the external tools are missing, reject the
input, fail, or time out.

## `vast_assignments`

Builds Verilog and SystemVerilog assignments with VAST. An independent
arbitrary-precision model predicts the output bits before emission. The
target checks each simulator's output against that prediction, catching
incorrect RTL even when both agree. A compile error or mismatch reports
the module. The external simulator runs both renderings in SystemVerilog
mode (`-g2012`).

Operand widths range from 1 to 257 bits, with extra weight on scalars and widths near 32, 64, 128 and 256 bits. The target combines literals, four-state inputs, bit and part selects, signing and size casts, and concatenations with `>>>`, `+`, `-`, `*`, `/`, `%` and `**`. It varies the enclosing cast and destination type to test when the assignment width propagates into the expression. Only the external simulator checks powers against the model because Vastly does not implement `**`.

### Reproducing CI coverage

The fixed-seed tests run 32 generated assignments and 288 wide arithmetic cases. Each of the six arithmetic operations crosses three operand width pairs (65/129, 129/129, 129/65) with all four signedness combinations and all four combinations of the two high bits. Eight additional cases exercise negative powers on input ports. The separate five-second fuzz run explores new inputs on each CI run.

Run both checks from the repository root. Omit `--features with-bitwuzla-system` if you do not use a system installation of Bitwuzla. The fuzz run also requires nightly Rust and `cargo-fuzz`.

```sh
cargo test --manifest-path xlsynth-vastly/fuzz/Cargo.toml \
  --features with-bitwuzla-system --lib vast_assignments
cargo +nightly fuzz run --fuzz-dir xlsynth-vastly/fuzz --sanitizer none \
  --features with-bitwuzla-system vast_assignments -- -max_total_time=5
```

### Icarus wide division workaround

On 65-bit wires, dividing `2^64 + 1` by one should preserve the dividend.
The version pinned in CI returns zero ([issue #1795, section 2](https://github.com/steveicarus/iverilog/issues/1795)).
For runtime unsigned division by one at width `w > 64` with a dividend
above `2^(w-1)`, the target skips only the external simulation. Vastly
still checks the original assignment against the model. Both simulators
handle literal-only expressions, which can be constant-folded.

The [cleanup test](src/vast_assignments/icarus_workarounds.rs) drives handwritten SystemVerilog directly to detect an upstream fix. Ordinary local runs skip it so developers can use newer simulators. CI runs it separately against the pinned tools after the shared fuzz workspace tests.

```sh
cargo test --manifest-path xlsynth-vastly/fuzz/Cargo.toml \
  --features with-bitwuzla-system --lib icarus_workarounds -- --ignored
```

**A “Good news!” failure means the simulator returned the correct quotient.**
If this happens with the version pinned in CI, remove the division
workaround, the cleanup test module and its dedicated CI command. Update
the fuzz documentation and rerun the assignment tests. Any other failure
needs investigation.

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
