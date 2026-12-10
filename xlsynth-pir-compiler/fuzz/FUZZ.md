# PIR Function Compiler vs Evaluator Fuzz Targets

Target name: `fuzz_pir_function_compiler_eval_equiv`

Run:

```bash
cargo fuzz run fuzz_pir_function_compiler_eval_equiv
```

This target generates PIR packages with scalar operations on bits up to 64
bits wide. It also generates one-dimensional arrays so it can map unary
functions over those scalars. Generated packages may call helpers with
`invoke` and `counted_for`. It evaluates the same generated arguments through
`xlsynth_pir::ir_eval` and through `xlsynth-pir-compiler`, then requires
identical returned values. Each compiled graph is exercised with
32 reproducible argument sets rather than decoding arguments directly from the
coverage-guided graph byte stream. These use the
[shared mixed-vector sampler](../../FUZZ.md#shared-concrete-input-sampling):
10% structured vectors, otherwise a fresh uniformly selected number of special
arguments per evaluation, with optional sparse perturbation of special values.

Essential property under test:

- Any generated PIR function within the configured compiler subset has the
  same semantics under generated native code and the PIR evaluator.

Main failure modes surfaced:

- Incorrect Cranelift lowering for supported arithmetic, bitwise, comparison,
  extension, slice, or counted-for operations.
- Incorrect masking of padded native carrier bits.
- Divergence in native argument/result access versus PIR evaluation.

Target name: `fuzz_pir_function_compiler_aggregate_eval_equiv`

Run:

```bash
cargo fuzz run fuzz_pir_function_compiler_aggregate_eval_equiv
```

This target expands the same differential property to native aggregates and
observable function events,
including multidimensional arrays, nested tuples, aggregate construction and
indexing, aggregate equality/inequality, aggregate-valued gate or selection
results, and default-only `sel` nodes. It also exercises tuple-valued
extension results such as `ext_normalize_left` and XLS partial-product
multiply tuples, along with `after_all`, `cover`, `assert`, and `trace`.
Generated packages may map unary functions over aggregate elements and use
aggregate-valued `counted_for` carries.
Generated array operations also exercise `assumed_in_bounds=true` and compare
reported out-of-bounds assumption violations.
Observable event results are compared as unordered multisets because independent
event nodes are not semantically ordered unless their token dependencies require it.
Each compiled graph is exercised with 32 reproducible argument sets from the
[shared mixed-vector sampler](../../FUZZ.md#shared-concrete-input-sampling).

Main additional failure modes surfaced:

- Incorrect native array stride or `#[repr(C)]`-compatible tuple field layout.
- Incorrect scratch materialization or recursive copying of aggregate values.
- Incorrect out-of-bounds semantics for native array slice/update/index nodes.
- Divergent assertion, assumption-violation, trace, or cover callback behavior.

Target name: `fuzz_pir_function_compiler_wide_eval_equiv`

Run:

```bash
cargo fuzz run fuzz_pir_function_compiler_wide_eval_equiv
```

This target compares the PIR evaluator with native compilation for functions
whose bitvector leaves may be as wide as `bits[1024]`, including arrays and
tuples. Width generation is biased toward scalar-sized values while
periodically sampling the full wide range, so it exercises mixed narrow/wide
graphs as well as genuinely large values. It also generates token-based
`after_all`, `cover`, `assert`, and `trace` nodes and compares their observable
runtime results. It also generates `assumed_in_bounds=true` array operations
and compares reported out-of-bounds violations. The target enables every
operation provided by the random PIR function generator, including
`map` over arrays of wide values and `counted_for`.
Each compiled graph is exercised with 32 reproducible argument sets from the
[shared mixed-vector sampler](../../FUZZ.md#shared-concrete-input-sampling).

Main additional failure modes surfaced:

- Incorrect little-endian `u64` limb storage or high-limb masking.
- Incorrect direct limb lowering for wide bitwise, comparison, slice, concat,
  selection, or add-family operations.
- Incorrect runtime-helper semantics for wide multiply, divide, shifts,
  dynamic bit updates, encoding operations, or extension operations.
- Incorrect recursive layout or copying of aggregates containing wide leaves.
- Divergent assertion, assumption-violation, trace, or cover callback behavior involving wide data.

## Clocked block compiler vs evaluator

Run from `xlsynth-pir-compiler`.

```sh
cargo fuzz run --sanitizer none fuzz_pir_block_compiler_eval_equiv
```

The shared random PIR generator builds bounded sequential blocks with optional
synchronous resets, load enables, and helper calls. A compact profile favors
type reuse. The full profile also admits wider values, assertions, traces and
covers. The first eight bytes seed the stimulus, profile and padding for short
graphs. Remaining bytes directly control the graph. Each case compares eight
clocks from identical arbitrary register values. When reset is present, clocks
zero and four assert it with the generated polarity.

The PIR interpreter, typed Cranelift `step` and prepared native `tick` must
agree on pre-edge outputs, committed registers, events and runtime failures.
After a failed edge the instance must preserve its registers and last
successful outputs. This catches lowering errors, stale scratch data and
incorrect state commits across clocks. The same oracle runs on directed
regressions and 128 deterministic seeds in the compiler's integration tests.
