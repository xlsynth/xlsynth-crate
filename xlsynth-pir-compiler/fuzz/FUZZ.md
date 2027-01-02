# PIR Compiler Fuzz Targets

## Symbolic translation validation

`fuzz_pir_clif_equiv` uses the random PIR function and block generators to
sample programs. For each program, `xlsynth-prover` encodes the original PIR
function with free parameters. `lower_to_clif` captures the typed function
from the shared JIT/AOT builder after finalization and before Cranelift
optimization. The validator runs the CLIF verifier and symbolically
executes the straight-line body using the same parameters.

The query is whether **any** input can make **any** output carrier differ
from its zero-extended PIR value. A proof requires a satisfiable domain
followed by an unsatisfiable mismatch query. A satisfying model reports
named inputs, initial output bytes, expected and actual fields, PIR and
CLIF. For blocks it includes the original block. Unsupported instructions,
including unused potentially trapping ones, cannot pass. Each program gets
a fresh in-process Bitwuzla solver with a ten-second limit per query and
a 512 MB memory limit. An unknown result, including a timeout, rejects
the sample in libFuzzer. Unsupported cases and failures stop fuzzing so
changes to the generated subset are visible.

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

- The function and block generator samples widths from 1 to 64.
  Operations include arithmetic,
  comparisons, reductions, shifts with independently sized counts, slices,
  concatenation, extension, one-hot encoding and selection. Generation
  excludes division and remainder because their CLIF instructions can trap,
  even though the lowering guards them. Generation limits multiply
  operands to eight bits. The validator accepts positive-width bitvectors
  and nonempty flat tuples of them. Wide carriers consist of as many
  little-endian 64-bit limbs as the declared width requires.
- For synchronous blocks, both sides start from the function produced by
  `lower_block_transition`. Inputs, reset and current registers are free.
  The result contains sampled outputs and all next registers, including
  reset and load-enable selection. The proof trusts this projection and
  validates the standalone function's pressure-aware lowering. The native
  block JIT uses a different projection.
  Its lowering, step/tick wrappers and state commit are outside this proof,
  as are event delivery, asynchronous reset, Cranelift optimization and
  machine code.
- The validator requires a little-endian 64-bit host. It expects
  `apple_aarch64` on arm64 macOS and `system_v` elsewhere. Both conventions
  expose four pointers in declaration order and return no value in CLIF.
  The pointers refer to the input pointer table, output, scratch and
  context. The model assumes disjoint, valid, aligned allocations and
  the same scalar carrier layout on both ABIs. Input carriers have zero
  high padding bits.
  Output bytes start arbitrary. Scalar padding bits must end zero. C
  struct alignment gaps and tail padding have no XLS value and are not
  observed. The ABI model derives offsets and access bounds from the PIR
  signature independently of the lowering. It permits in-bounds reads of
  whole bytes from input carriers and read-only data, including split loads
  of small tuple literals. Output accesses use bounded static offsets.
  Reads from read-only data symbols use the bytes captured from the compiler.
  The model checks accesses against each symbol's size and rejects stores
  to these addresses. Scratch accesses must fit the allocation reported
  by the compiler. Every scratch byte read must have been written by the
  same function. For loads through a selected address, the model checks
  both alternatives at load time.
  Stores through selected addresses are unsupported. The straight-line
  executor models constant-size `memmove` by reading the full source before
  any write. It rejects other calls, context accesses, branches and
  potentially trapping arithmetic.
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
  It checks requirements statically and implements ISLE's `popcnt`, `clz`
  and `rev` primitives. The `ctz` specification composes `clz` with `rev`.
- [CLIF to SMT](src/validate/clif_to_smt.rs) connects SSA operands and results,
  binds immediates and dispatches memory operations. Local scalar adapters
  handle `iconst`, `ireduce`, `select`, `bitrev`, `umulhi` and `smulhi`.
  The executor treats a 16-byte SIMD copy as a load and store of the
  same 128 bits.
- [ABI](src/validate/abi.rs) maps parameters and return fields to native
  storage. The executor receives symbolic inputs and an arbitrary output
  buffer. It never receives the expected result.
- [Proof query](src/validate.rs) uses the existing PIR encoding. After
  execution it compares each carrier to its expected value. This module
  issues the only solver assertion, the mismatch.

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

### Direct maps

`fuzz_pir_map_clif_equiv` generates a top function that returns a `map`
of its sole array parameter. Lengths range from 64 to 128 elements.
Width profiles start at 1 bit and cap at 16, 128, 256 or 512 bits.
Input and result widths can differ. The [generator](src/map.rs) samples
all 32 operation kinds in the bit-sliced emitter. It draws another body
if the body falls outside the JIT’s batching budget. Selects use
one selector bit and two cases. Multiply operands are at most 8 bits to
keep the proofs tractable. The 16-bit profile also samples unequal
operand widths and truncated or widened products up to 16 bits.

Each seed samples one program. A successful proof covers every legal input
array for that program. [Directed tests](src/map_cases.rs) make every
enabled operation observable in one map and exercise the full 64-limb
buffer limit in another, with a 4,096-bit intermediate. Replaying a
seed after changing generator options can produce a different program.

The [caller check](src/validate/map_caller.rs) requires the complete typed
CLIF to match a template derived from the PIR signature and captured
scratch size. It checks the call target, element count, strides and final
copy. For a scalar loop, Bitwuzla proves that the callee writes the
correct padded value for every input element. Its scratch accesses
must stay outside the caller's argument table and results.
Each iteration therefore preserves the results of earlier iterations.

For a batched map, the compiler must capture the bit-sliced kernel and the
Rust runner's address. The runner supports up to 64 limbs per element
across input and output, each limb 64 bits wide. In the kernel, each bit
of an `i64` belongs to a different element.
The [batch check](src/validate/batch_proof.rs) requires uniform
constants, aligned whole-word transfers and ISLE expressions that act
identically and independently on every bit. Proving lane zero, including
result padding, with the other lanes unconstrained then covers all 64 lanes.

The proof trusts the caller templates, `memmove` and the Rust runner's
packing, kernel invocation and unpacking, including partial final batches.
Grouping separate `invoke` nodes, Cranelift optimization and machine code
are outside its scope.

Use the same Bitwuzla setup as above. With `--maps`, replay reads each
input as an eight-byte little-endian seed, padding short inputs with zeros
and ignoring extra bytes. Only complete proofs contribute to
`proved_scalar_maps`, `proved_batched_maps` and live operations in both
the caller and callee.

Fuzzing and replay require a batched caller on x86-64 and AArch64 when
the compiler exposes the batch runner. Otherwise they accept scalar maps.
Add `--require-batched` to
`--maps` to fail on scalar fallback regardless of compiler or host support.

```sh
cargo run --manifest-path fuzz/Cargo.toml --features with-bitwuzla-system --example replay_clif -- --maps --seed 0 --count 100 --save-dir /path/to/maps
cargo run --manifest-path fuzz/Cargo.toml --features with-bitwuzla-system --example replay_clif -- --maps /path/to/maps
cargo fuzz run --sanitizer none --features with-bitwuzla-system fuzz_pir_map_clif_equiv /path/to/maps -- -max_len=8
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
The fuzzer compares event results as multisets. Directed tests check ordering
required by token and data dependencies.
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
  selection, add-family operations, or products up to 128 bits.
- Incorrect cross-limb shifts, sign fill, or overshift handling when the
  value or shift amount is wider than 64 bits.
- Incorrect direct lowering of dynamic bit updates, encoding, or extensions.
- Incorrect runtime-helper semantics for larger products, partial products,
  division, or remainder.
- Incorrect recursive layout or copying of aggregates containing wide leaves.
- Divergent assertion, trace, or cover callback behavior involving wide data.

## `fuzz_pir_batch_eval_equiv`

Run from `xlsynth-pir-compiler`.

```sh
cargo +nightly fuzz run --sanitizer none fuzz_pir_batch_eval_equiv -- -max_len=8
```

The input block contains two calls per lane, with 64 to 128 lanes. The first
call takes the lane input and saved state. Its result drives the output and
feeds the second call, whose result becomes the next state. The JIT must
find two groups of independent calls. On supported hosts the test checks
that both groups use bit-sliced kernels.

The first two bytes select the lane count and width (2 to 65 bits). The
next six seed the arithmetic, initial state and eight clocks of inputs.
If simplification and argument packing leave the generated function outside
the JIT's batching budget, retry the arithmetic at the same width and lane
count. Fail after 128 attempts so a loss of batching coverage is visible.
The block still calls the original two-argument function.
The interpreter executes the original calls. Both compiled `step` and
persistent `tick` must match its outputs and committed registers every
clock. This exercises the native packing and unpacking that the
[direct map proof](#direct-maps) trusts. A 67-lane block, for example,
must put the last three results back in the correct lanes.

## `fuzz_pir_memo_eval_equiv`

From `xlsynth-pir-compiler`, run

```bash
cargo +nightly fuzz run --sanitizer none fuzz_pir_memo_eval_equiv -- -max_len=8
```

Generate a pure function large enough to memoize and call it both directly
and in a map of 64 to 129 lanes. Every operation is invertible so a stale
result is visible at the output. Check the compiled block against the PIR
interpreter on changes to one scalar or lane. Hold each input vector for
three clocks. Registering the scalar result exercises repeated calls while
the pipeline advances, then whole-block reuse when it stops changing. On
supported hosts, require both sites to use memoization.

## `fuzz_pir_block_compiler_eval_equiv`

Run from `xlsynth-pir-compiler`.

```bash
cargo +nightly fuzz run --sanitizer none fuzz_pir_block_compiler_eval_equiv
```

This target generates synchronous blocks with feedback or pipeline registers,
optional helper calls, load enables, resets, and scalar or aggregate values.
The first eight input bytes seed the initial register values and 32 cycles of
[mixed input vectors](../../FUZZ.md#shared-concrete-input-sampling). The remaining
bytes select the topology and generate the package. The target can also
instantiate the generated block twice with independent inputs, checking
that shared code preserves per-instance diagnostics and register updates.

Each package is compiled once. The PIR interpreter, `CompiledBlock::step`, and
a persistent `BlockContinuation::tick` advance independently. The target
compares pre-edge outputs, committed registers, traces, and coverage on every
cycle. Independent events may occur in any order within or across instances,
but their multiplicity must match. The target also checks that settling
between edges produces the expected outputs without changing registers.
Failed assertions must produce the same diagnostics and preserve the last
published outputs. The target checks that committed registers are unchanged
unless the failed tick may have updated registers in place. When a snapshot
returns `NeedsRestore`, the target restores the continuation from the pre-edge
state held by the `CompiledBlock::step` caller before comparing registers.
Restoring the continuation clears the sampled outputs. Comparing all
registers catches incorrect native lowering and register updates even when
the affected register never reaches an output.
