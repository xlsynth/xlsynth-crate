# PIR Compiler Fuzz Targets

## Symbolic translation validation

`fuzz_pir_clif_equiv` uses the random PIR function and block generators to
sample programs. For each program, `xlsynth-prover` encodes the original PIR
function with free parameters. `lower_to_clif` captures the typed function
from the shared JIT/AOT builder after finalization and before Cranelift
optimization. The validator runs the CLIF verifier and symbolically
executes the straight-line body using the same parameters.

The query is whether **any** input can give a nonzero return status or make
**any** output carrier differ from its zero-extended PIR value. A proof
requires a satisfiable domain followed by an unsatisfiable mismatch query.
A satisfying model reports named inputs, initial output bytes, status,
expected and actual fields, PIR and CLIF. For blocks it includes the original
block. Unsupported instructions, including unused potentially trapping ones,
cannot pass. Each program gets a fresh in-process Bitwuzla solver with a
ten-second limit per query and a 512 MB memory limit. An unknown result,
including a timeout, rejects the sample in libFuzzer. Unsupported cases
and failures stop fuzzing so changes to the generated subset are visible.

### Running and replaying

Run from `xlsynth-pir-compiler` with the Bitwuzla library available to the
linker and runtime loader. To build Bitwuzla from source, substitute
`with-bitwuzla-built` for `with-bitwuzla-system`. No solver executable is
required. Use a new directory for saved seeds. Directory replay reads all
files in a flat corpus. Replay prints JSON counts and exits unsuccessfully
on any non-proof or an empty corpus.

```sh
cargo run --manifest-path fuzz/Cargo.toml --features with-bitwuzla-system --example replay_clif -- --seed 0 --count 100 --save-dir /path/to/corpus
cargo run --manifest-path fuzz/Cargo.toml --features with-bitwuzla-system --example replay_clif -- /path/to/corpus
cargo run --manifest-path fuzz/Cargo.toml --features with-bitwuzla-system --example replay_clif -- /path/to/corpus/7.bin
cargo run --manifest-path fuzz/Cargo.toml --features with-bitwuzla-system --example replay_clif -- /path/to/corpus --shift-coverage /path/to/shifts.csv
cargo fuzz run --sanitizer none --features with-bitwuzla-system fuzz_pir_clif_equiv /path/to/corpus -- -runs=200 -max_len=1025
cargo test --manifest-path fuzz/Cargo.toml --features with-bitwuzla-system --lib --example replay_clif -- --nocapture
```

Even seeds select functions, odd seeds select blocks. The raw corpus contains
a selector byte and up to 1024 generator bytes. The selector's low bit picks
the kind. Short inputs get a reproducible PCG64 suffix and longer inputs are
truncated. Seeds and raw cases replay against the same generator revision.
The tests include separate mutations of finalized CLIF, including removing a
shift guard and narrowing a shift count before the bounds check.

### Proof boundary

- Pure operations on `bits[1]` through `bits[64]` include arithmetic,
  comparisons, reductions, shifts with independently sized counts, slices,
  concatenation, extension, one-hot encoding and selection. Generation
  excludes division and remainder because their CLIF instructions can trap,
  even though the lowering guards them. Generation limits multiply
  operands to eight bits. The result is a scalar or a nonempty flat tuple
  of scalars up to 32 bytes.
- For synchronous blocks, both sides start from the function produced by
  `lower_block_transition`. Inputs, reset and current registers are free.
  The result contains sampled outputs and all next registers, including
  reset and load-enable selection. The proof trusts this projection and
  validates the standalone function's pressure-aware lowering. The native
  block JIT uses a different projection and interpreter-order schedule.
  Its lowering, step/tick wrappers and state commit are outside this proof,
  as are event delivery, asynchronous reset, Cranelift optimization and
  machine code.
- The validator requires a little-endian 64-bit host. It expects
  `apple_aarch64` on arm64 macOS and `system_v` elsewhere. Both conventions
  expose four pointers in declaration order and an `i32` status in CLIF.
  The pointers refer to the input pointer table, output, scratch and
  context. The model assumes disjoint, valid, aligned allocations and
  the same scalar carrier layout on both ABIs. Input carriers have zero
  high padding bits.
  Output bytes start arbitrary. Scalar padding bits must end zero. C
  struct alignment gaps and tail padding have no XLS value and are not
  observed. The ABI model derives offsets and access bounds from the PIR
  signature independently of the lowering. It permits ordinary whole-input
  loads and bounded output loads and stores at static offsets. Scratch and
  context accesses, branches, calls and potentially trapping arithmetic are
  unsupported.
- At build time, `cargo metadata --frozen` resolves the compiler's
  `cranelift-codegen` package and its `cranelift-isle` parser. The build
  requires the validator to use those same package IDs and embeds
  `src/inst_specs.isle` from the resolved codegen source directory.
  Compatible dependency updates pick up the new specs automatically.
  Review the local adapters on upgrades and keep the compiler and fuzz
  manifests' Cranelift version requirements compatible.

### Trusted code

- [ISLE to SMT](src/validate/isle_to_smt.rs) parses the embedded specs and
  translates result expressions, including shift masks, to solver terms.
  It checks requirements statically and implements ISLE's `popcnt` primitive.
- [CLIF to SMT](src/validate/clif_to_smt.rs) connects SSA operands and results,
  binds immediates and dispatches memory operations. Four local scalar
  adapters handle `iconst`, `ireduce`, `select` and `bitrev`.
- [ABI](src/validate/abi.rs) maps parameters and return fields to native
  storage. The executor receives symbolic inputs and an arbitrary output
  buffer. It never receives the expected result.
- [Proof query](src/validate.rs) uses the existing PIR encoding. After
  execution it compares the return status and each carrier to its expected
  value. This module issues the only solver assertion, the mismatch.

The proof also relies on the PIR encoder, Cranelift verifier and ISLE
specifications, solver interface and Bitwuzla. Generation and coverage reporting
do not supply assumptions to the proof.

### Reading replay coverage

Replay credits only proved cases. A counted node is in the structural fan-in
of the original return, output ports or register writes, including their
controls. It need not affect the result for every input.
`proved_live_operations` counts operation nodes (excluding parameters and
input ports). `proved_live_widths` lists the bit widths in live node types,
including aggregate leaves. The JSON field `proved_live_operand_widths`
maps each operation to an array of observed signatures, e.g.,
`"shrl": [{"operand_widths": [17, 4], "nodes": 3}]` for three logical
right-shift nodes with a 17-bit value and a 4-bit count. Widths follow PIR
operand order. Nodes with any non-bits operand are omitted from this field.
Counted operations without operands use `[]`.

`--shift-coverage PATH` also writes a CSV with one row per ordered
`(value_width, count_width)` pair from 1 through 64 on each axis. The
`shll`, `shrl` and `shra` columns count proved live nodes, with zero for
unobserved pairs. Use a new file **outside the corpus directory** (existing
files are not overwritten). Neither the CSV nor the JSON counts distinct
programs per signature or measures libFuzzer code coverage. To backfill
width pairs, replay saved inputs or the original seed range using the same
generator behavior. The old operation totals and width set do not record
which widths occurred together. A retained libFuzzer corpus describes only
the inputs replayed, not every input tried during the campaign.

## Native maps

`fuzz_pir_map_compiler_eval_equiv` generates a unary function and a top
function that returns a `map` over its array parameter. The array has
64 through 128 elements. Input and output elements are bitvectors of
1 through 128 bits and can have different widths. The compiler chooses
how to lower each map. Varying the length exercises partial final batches
when the compiler processes several elements at a time.

For each fuzz input, the target draws one reproducible array of uniformly
random bits and compares the entire native result with the PIR evaluator's
result. This can reveal wrong strides, reordered lanes, missing elements
and incorrect masking of padding bits. This concrete comparison requires
no solver and does not count toward symbolic proof coverage.

Run from `xlsynth-pir-compiler`. To replay a saved artifact, append its
path after the target name.

```sh
cargo fuzz run --sanitizer none fuzz_pir_map_compiler_eval_equiv
```

## Concrete compiler vs evaluator targets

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
Generated array operations also exercise `assumed_in_bounds=true`. Out-of-range
reads must still clamp and out-of-range updates must leave the array unchanged.
Observable event results are compared as unordered multisets because independent
event nodes are not semantically ordered unless their token dependencies require it.
Each compiled graph is exercised with 32 reproducible argument sets from the
[shared mixed-vector sampler](../../FUZZ.md#shared-concrete-input-sampling).

Main additional failure modes surfaced:

- Incorrect native array stride or `#[repr(C)]`-compatible tuple field layout.
- Incorrect scratch materialization or recursive copying of aggregate values.
- Incorrect out-of-bounds semantics for native array slice/update/index nodes.
- Divergent assertion, trace, or cover callback behavior.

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
with the ordinary out-of-range semantics. The target enables every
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
- Divergent assertion, trace, or cover callback behavior involving wide data.

## `fuzz_pir_block_compiler_eval_equiv`

Run from `xlsynth-pir-compiler`.

```bash
cargo +nightly fuzz run --sanitizer none fuzz_pir_block_compiler_eval_equiv
```

This target generates synchronous blocks with feedback or pipeline registers,
optional helper calls, load enables, resets, and scalar or aggregate values.
The first eight input bytes seed the initial register values and 32 cycles of
[mixed input vectors](../../FUZZ.md#shared-concrete-input-sampling). The remaining
bytes select the topology and generate the package.

Each package is compiled once. The PIR interpreter, `CompiledBlock::step`, and
a persistent `PreparedBlockInstance::tick` advance independently. The target
compares pre-edge outputs, committed registers, traces, and coverage on every
cycle. It also checks that settling between edges produces the expected
outputs without changing registers. Failed assertions must produce the same
diagnostics and leave the last outputs and register state intact. This catches
incorrect native lowering and register updates even when the affected
register never reaches an output.
