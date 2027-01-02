## Fuzz Targets Overview

This document lists the fuzz targets in the repository and summarizes what each one exercises at a high level. Each entry describes the essential property under test and the major failure modes it is intended to surface. Per-target early-return rationales are documented inline in the target source above the relevant condition, not here.

### Shared concrete input sampling

Random graph-evaluation tests use the typed or flat-vector adapters in
`xlsynth_pir::random_inputs`. Each evaluation independently draws one complete
vector of N function arguments or block input ports:

- With 10% probability, choose equally among six whole-vector patterns:
  all-zero arguments, all-one arguments, alternating all-one/all-zero arguments,
  alternating all-zero/all-one arguments, all arguments with alternating bits
  ending in zero (`...1010`), or all arguments with alternating bits ending in
  one (`...0101`). The middle two alternate across argument positions; the last
  two alternate within every argument, using the same least-significant-bit
  phase for all inputs and restarting that phase in each aggregate bits leaf.
- Otherwise, choose K uniformly from 0 through N and select K distinct positions
  uniformly. Those arguments use special values; the other N - K use uniform
  random bits. Aggregates count as one argument and special patterns recurse
  through their leaves.
- After constructing the vector, one 50% gate enables perturbation of all
  special-derived arguments, including whole-vector patterns. Each eligible
  bit then flips independently with probability 1/64. Uniform-derived arguments
  are never perturbed. No flip is forced, and there is no flip-count cap.

Special values include zero, numeric one, all ones, signed extrema, one-hot and
one-cold values, alternating bit patterns, and low/high runs of ones. Arbitrary
widths, tokens, and empty aggregate shapes are preserved. Existing seed/entropy
sources make replay deterministic; graph generation remains separate from input
sampling. Block reset protocols can override the sampled reset port afterward.
Initial register-state vectors use the same sampler where arbitrary state is
permitted.

Explicit directed/exhaustive cases and adaptive/autocov inputs remain additional
coverage, not replacements for this policy. Uniform-only statistical workloads
and graph-literal generation keep their existing distributions.

### Running the Rust tests and the fuzz smoke suite

Each `*/fuzz` package has its own Cargo workspace. The Ubuntu 24.04 aux job
runs their Rust tests alongside the Lean, Icarus, and Yosys suites. They share
`target/` so Cargo can reuse compatible builds. Both modes of the fuzz runner
require Python 3.11+.

```shell
python3 scripts/run_all_fuzz_tests.py --rust-tests-only \
  --features with-bitwuzla-system,external-yosys --target-dir target
```

This runs library, integration, and example tests even in packages whose fuzz
targets are all disabled. Cargo skips ignored tests by default. The
`external-yosys` feature lets the codegen preflight tests check startup errors
in the mapping binaries without running a mapping campaign.

The separate Fuzz Smoke Test job uses the runner's default mode. It requires
cargo-fuzz and keeps its instrumented builds in `target/fuzz-ci`.

```shell
python3 scripts/run_all_fuzz_tests.py --target-dir target/fuzz-ci
```

The runner builds fuzz packages sequentially so Cargo can reuse compatible
dependencies across packages. Each package retains its own manifest and
lockfile, and individual `cargo fuzz` commands are unchanged.

`--features` selects common features (default: `with-bitwuzla-system`), forwarded
to each fuzz package that declares them. A package's prebuild and subsequent runs
use identical flags. Fuzz manifests align solver forwarding
where applicable, but different transitive feature sets may still require
separate compiled variants. Unknown features are errors. Targets whose
`required-features` are not enabled are reported as excluded, as are the existing
default-excluded external ABC and Yosys targets.

The optional `--target-dir` changes the shared build output directory. Relative
paths are resolved from the invoking directory. Target names must be unique
across packages; the runner checks this before any builds. Corpora and crash
artifacts stay in each original fuzz package's `corpus/` and `artifacts/`
directories, separate from the build cache.

The smoke job starts with an empty `target/fuzz-ci`. It pins its Rust nightly
and restores the most recent sccache archive available for that
toolchain and runner platform. A fresh checkout can reuse compilations whose
inputs match even when Cargo sees new source timestamps. Successful `main`
runs save the updated compiler cache for subsequent pushes and pull requests.

Fuzz runs use four workers by default. CI retains its `-max_total_time=5` override and
`--sanitizer none`. Without a `--fuzz-bin-args` override, the runner also sets a
60-second per-input watchdog. These smoke runs do not replace longer fuzz
campaigns. Optional external-tool targets still require explicit selection and
their runtime prerequisites.

### xlsynth-pir-compiler/fuzz/fuzz_targets/fuzz_pir_map_clif_equiv.rs

Samples direct `map` programs with 64–128 elements and bit widths from
1 to 512. For each program, a caller template check and a Bitwuzla proof
of the scalar callee or bit-sliced kernel establish that finalized Cranelift
IR agrees with PIR for every legal input array. This can expose incorrect
strides, lane mixing and result padding. The proof trusts the Rust runner, including
partial final batches. Enable `with-bitwuzla-system` or `with-bitwuzla-built`.
See [Direct maps](xlsynth-pir-compiler/fuzz/FUZZ.md#direct-maps) for the
proof boundary and replay with `--maps --require-batched`.

### xlsynth-pir-compiler/fuzz/fuzz_targets/fuzz_pir_clif_equiv.rs

Generates scalar PIR functions and synchronous block transition functions.
In-process Bitwuzla searches for legal inputs or current register values
for which the finalized, pre-optimization Cranelift IR returns a different
result, next state or status. This can expose incorrect shift guards,
width conversions and ABI accesses. See the [proof scope and replay commands](xlsynth-pir-compiler/fuzz/FUZZ.md#symbolic-translation-validation).
Enable `with-bitwuzla-system` or `with-bitwuzla-built` for this target.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_rust_bindings.rs

Drives the generated Rust bindings and the `IrValue` interface of the same
Cranelift block for 32 clocks. The first eight bytes seed the register state
and input values. The next eight control which clocks hold reset or the bus
steady. Checking both the selected request and the entire previous bus on
every tick catches stale outputs, incorrect padding or array strides, and
lost bits around the 64- and 128-bit boundaries.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_rust_bindings -- -max_len=16 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_expr_eval_equiv.rs

Generates typed expressions in the common BX and DSLX syntax, including
arithmetic, shifts, casts, packed slices, conditionals, arrays, and tuples.
It also generates `unroll_for!` folds with constant ranges, optional binder
annotations, loop-local lets, and scalar or array accumulators. Seeds can use
the block inputs or `zero!`, and array folds read and update successive values.
Each expression becomes both a combinational BX block and a DSLX function.
The target evaluates the lowered BX block with PIR and the compiled DSLX
function with the native XLS IR interpreter on four shared argument vectors.
It also evaluates a BX register reset initializer with the first vector bound
to constants.
Unexpected rejection or differing values can expose errors in parsing, type
inference, lowering, or constant folding.

Run the target from `xlsynth-bx`.

```shell
cargo +nightly fuzz run fuzz_bx_dslx_expr_eval_equiv --sanitizer none
```

To replay a finding, pass the saved artifact path immediately after the target
name. The same bytes reproduce the expression and its argument sets.

Directed BX regression tests use the same expression evaluator. They use the
bundled DSLX frontend by default. To compare against a particular XLS
checkout, run the frontend tests with its converter and standard library.

```shell
BX_DSLX_IR_CONVERTER=/path/to/xls/bazel-bin/xls/dslx/ir_convert/ir_converter_main \
DSLX_STDLIB_PATH=/path/to/xls/xls/dslx/stdlib \
cargo test -p xlsynth-bx --test frontend packed_slice
```

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_static_slices.rs

Generates static bit slices with omitted, negative, named, computed and
out-of-range bounds in concrete and parametric functions. Compares BX with
DSLX on source acceptance, folded constants, and the signedness, width and
bits of hardware results on shared inputs. Checks that BX rejects the same
slices without `#[allow(static_slices)]`. Differences can expose incorrect
clipping, empty slices, bound inference, or lowering.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_static_slices -- -max_len=14 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_function_calls.rs

Generates functions with identical definitions in BX and DSLX, including
names that overlap hardware keywords, local bindings, signed and arbitrary-width
arithmetic, and scalar or aggregate results. A BX block invokes the generated
function directly or through nested calls that compute it on different argument
expressions and select between the results. The target compares source
acceptance with native DSLX parsing and typechecking. On four shared vectors
it compares the BX block's PIR evaluation with both the compiled DSLX function
in the XLS IR interpreter and calls to that function in DSLX's own interpreter.
The pinned DSLX API exposes the latter through constexpr metadata. The harness
binds each invocation to a module constant with the exact concrete arguments.
Invalid calls exercise missing, extra, and incompatible arguments. Signed slice
starts stay within the source word for bytecode comparison. In the pinned DSLX
bytecode interpreter, an out-of-range signed slice produces unsigned zero.
For example, `x[i+:s8] + s8:1` with `x = u8:0` and `i = u8:8` fails with
`ubits vs. sbits`, while the hardware IR evaluates to 1.
See the [pinned DSLX interpreter implementation](https://github.com/xlsynth/xlsynth/blob/e50f6ad07a1433af08d0f38b7eca686f631e9413/xls/dslx/bytecode/bytecode_interpreter.cc#L1761-L1792).
The expression hardware
target continues to generate unrestricted slice starts.

Run from `xlsynth-bx` with `cargo +nightly fuzz run fuzz_bx_dslx_function_calls --sanitizer none`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_function_syntax.rs

Varies function declaration order, nested singleton tuple signatures, implicit
argument widths across scalar, array, and tuple parameters, builtin shadowing,
tuple destructuring, branch-local bindings, and the spelling of identifiers
ending in `!` next to an operator. It also varies comment delimiters and
parentheses around conditionals followed by tuple or array indexing.
Generated `zero!<T>()` calls resolve to the builtin, to a local
`fn zero!()` returning a generated nonzero value, or to a value binding that
makes the call invalid. It compares native DSLX source acceptance and
interpreter results with BX. It also checks both hardware IR evaluations for
modules whose DSLX names survive the pinned converter's IR text roundtrip.
The generator projects unsized hex literals through tuples and arrays in
scalar and aggregate call arguments, return expressions, and bindings. It also
checks radix retention through aliases and tuple destructuring. Comparisons,
branches, and array elements place a bound literal before or after the operand
that supplies its signed type. For example, passing `(0xff,).0` to
an `s8` parameter preserves the eight input bits in both native evaluators.
When that callee widens its parameter to `s16`, pinned DSLX bytecode returns
255 and the native hardware IR sign-extends it to −1.
For a dynamic array read or update beyond the end, the target checks the
native DSLX bounds error. It compares both hardware evaluations, where reads
clamp to the final element, and checks that an out-of-bounds update returns
the original array.

The syntax target invokes `$XLSYNTH_TOOLS/dslx_interpreter_main` with
`--evaluator=dslx-interpreter --compare=none --warnings_as_errors=false` and the
bundled DSLX standard library path. It batches in-range assertions in one DSLX
unit test and verifies the native index error separately for each out-of-range
input. Point `XLSYNTH_TOOLS` at the tools from the release pinned by the
checkout. From `xlsynth-bx`, run:

```shell
XLSYNTH_TOOLS=/path/to/pinned/tools cargo +nightly fuzz run fuzz_bx_dslx_function_syntax --sanitizer none
```

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_array_concat.rs

Compares array concatenation in BX blocks, local functions, and module constants with pinned DSLX. Generated operands vary outer lengths, signedness, element widths, nested arrays, tuples, structs, enums, and independently inferred literals. The target checks acceptance, result shape, and element order through BX block IR, compiled DSLX IR, and DSLX constant evaluation. Typed empty operands use DSLX constant evaluation because the pinned converter cannot lower an empty array literal in a function. Rejected programs exercise mismatched element types, distinct nominal declarations with the same layout, incorrect result lengths, and mixed array and bit operands.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_array_concat`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_array_literals.rs

Compares BX and DSLX array literal acceptance and element values, including a trailing ellipsis that repeats a runtime expression. It varies prefix lengths, trailing commas, scalar and aggregate element types, module-constant and parametric dimensions, and the type supplied by a return or annotated let. Both frontends must reject missing seeds, misplaced ellipses, mismatched element types and incorrect sizes. Accepted programs run against DSLX's interpreter and lowered IR, except that empty literals use the interpreter because the pinned converter rejects them.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_array_literals`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_imported_array_literals.rs

Compares BX and pinned DSLX when an imported function takes an array of signed or unsigned bits. The caller repeats a single let-bound literal and passes the array inline, through lets and aliases, or after tuple destructuring. Decimal, binary, hexadecimal, explicitly typed, and independently written elements distinguish valid signed bit patterns from out-of-range integers. The DSLX reference gives the binding its inferred element type before building the array. Accepted calls compare every lane against native IR and DSLX constant evaluation.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_imported_array_literals -- -max_len=14 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_array_ranges.rs

Compares exclusive and inclusive array-valued ranges in BX with pinned DSLX. Endpoints vary from zero to 129 bits and include signed crossings through zero, both extrema and carries across bit 63. Direct returns also exercise contextually typed bounds. Signed ranges exercise explicitly typed hexadecimal bounds, a shared constant, and a call that rejects two unsized bit patterns. Programs return, pass, index and nest the arrays, construct them from constants or constexpr calls, and instantiate the same function with different bounds. The target compares complete results against DSLX constexpr execution and compiled IR. Empty ranges use the pinned bytecode interpreter because the converter cannot emit an empty array literal. Rejected cases exercise descending ranges, runtime bounds, and incompatible endpoint or result types.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_array_ranges -- -max_len=14 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_bits_array_casts.rs

The target compares BX bits-to-array and array-to-bits casts with pinned DSLX. It varies signed, unsigned and Boolean types, zero-width and wide elements, empty arrays, and asymmetric bit patterns to expose reversed elements or slices. It checks module constants and runtime values against DSLX IR and also checks unsigned casts against DSLX constexpr evaluation. Signed cases use compiled DSLX because the pinned bytecode interpreter cannot flatten signed elements and assigns unsigned tags to cast results. Unequal packed widths and casts involving nested arrays, tuples, structs or enums must fail typechecking.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_bits_array_casts`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_builtins.rs

Generates calls to pure DSLX builtins in BX module constants, local functions, and combinational blocks. It compares source acceptance, constant values, and runtime results against pinned DSLX. The target varies signedness, zero-width and wide operands, aggregate shapes, selector masks, and indices near clipping boundaries. It also generates calls with extra arguments and incompatible operand types, and uses unary builtins as named callbacks in both `map` and `map<>` calls. It compares the sum of multiply partial products because the interpreters may split the product differently. It checks `ceillog2` in constants and uses DSLX constexpr execution for decode widths the pinned IR converter cannot lower.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_builtins`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_call_parametrics.rs

Checks that adding a hidden function or block cannot change acceptance or diagnostics for calls through a local, loop binder, port, or callback parameter. It varies value arguments and missing operands in both root and imported BX modules, in zero- or one-trip loops and inactive branches of parametric defaults.

Even in a skipped arm, a local cannot take nonempty parametric arguments or qualify an extern. The target compares direct calls, named map callbacks and callable arguments with and without a shadowed formal. Signature dimensions exercise visibility of earlier inputs. A hidden import must not change how a qualified call parses, even inside an overwritten literal annotation.

Specializing a function or block must replay its default with the same lexical bindings: renaming a callback hidden by a local cannot change a skipped or evaluated call. Local type conversions must resolve identically with omitted or empty arguments, including when an extern has the same qualified name. A map element binds in its own annotation without capturing outer formals, while a wildcard leaves named callbacks and captured type aliases visible. Renaming a struct type formal to a typed builtin must still diagnose a call through that formal, regardless of helper declaration order.

Checks BX call and callback resolution with omitted, empty, and explicit type arguments. It varies the visible declaration, shadowing, import spelling, and loop count. Empty lists must behave like omission, including inside overwritten literal annotations and on forward calls to helpers named like typed intrinsics. For the generated unary signatures, a type argument requires a visible type template even when a loop executes zero times. This is a BX acceptance check rather than a DSLX comparison because skipped loops need not elaborate their bodies in DSLX.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_call_parametrics -- -max_len=4 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_sink_only_wildcard.rs

Replaces named binders with discards in BX functions and blocks. Named controls and unused wildcards must typecheck, but reading `_` as a value, type, callback, or callee must fail to parse, including in unselected branches and overwritten annotations. This catches both accidental wildcard bindings and overly broad rejection of underscore-prefixed identifiers.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_sink_only_wildcard -- -max_len=2 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_type_parameter_shadowing.rs

Renames the type parameter of a BX function or block so that a local either shadows it or has a fresh name. Both versions must accept the same static slices with the expected result width and reject local values used as types in overwritten literals and match patterns. The target also checks nested annotations inside discarded dimensions. This catches a hidden declaration changing how the parser groups a colon or making a non-type usable as a type.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_type_parameter_shadowing -- -max_len=4 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_derive_to_bits.rs

Compares `#[derive(ToBits)]` on BX structs with pinned DSLX. Generated records vary field declaration order, signedness, widths up to 129 bits, tuples, arrays, enums, nested derived structs, empty fields and value parameters. Local functions, blocks, named map callbacks and imported records exercise the method on runtime values. A module constant checks its packed unsigned type and value. The target compares BX block IR with concrete DSLX calls and compiled DSLX IR. Empty array fields use concrete DSLX calls because the pinned converter cannot lower the empty value. Rejected calls check missing derives, conflicting field names, incorrect receiver types, extra arguments and incorrect result widths.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_derive_to_bits -- -max_len=12 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_enums.rs

Generates numeric enums and compares BX with pinned DSLX source checking, concrete evaluation and compiled IR. Varying discriminants, backing types, aliases and module boundaries exposes nominal type, extension and exhaustiveness errors. Cast probes compare hardware results on arbitrary bits and separately check whether DSLX can evaluate each cast as a constant. Ordering probes exercise direct calls, map callbacks and counted-loop helpers. BX and DSLX must diagnose ordering of enum operands. The target also compares the hardware results of explicitly ordering their backing bits.

Calls to one generic DSLX helper with same-named enums from two modules check specialization identity across equal and different backing widths. The native reference compares each module's members directly.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_enums`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_scalar_match.rs

Compares scalar `match` in BX blocks and local functions against pinned DSLX
source checking, native bytecode execution and hardware IR. The generator
varies signedness and widths up to 129 bits, literals, alternatives, wildcards,
whole-subject bindings, and exclusive and inclusive ranges. It generates
exhaustive partitions, coverage gaps, partial overlaps, freely combined patterns and malformed
arms. Match subjects include names, function calls and unsized literals, so
both the subject and the patterns can supply the first concrete bit width.
Signed patterns also vary the spelling of negative literals whose magnitude
uses the full width. Fresh whole-subject names supply scalar and aggregate
results. Rejected cases cover a rest marker on a scalar and bindings in
multi-pattern arms. Result arms mix unsized literals with explicit signed
values and local calls, both directly and inside aggregate results.
For a let-bound high-bit hexadecimal literal inside a result arm, BX infers
the signed width from the match. The DSLX reference declares that width on
the binding so both executions compare the same bit pattern.
For runtime subjects, the target exercises every pattern endpoint and its
immediate neighbors alongside random inputs. Distinct arm results expose priority inversions,
and an array read confined to the zero arm exposes eager evaluation of
unselected arms in bytecode.

From `xlsynth-bx`, run:

```shell
XLSYNTH_TOOLS=/path/to/pinned/tools cargo +nightly fuzz run fuzz_bx_dslx_scalar_match --sanitizer none
```

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_tuple_match.rs

Compares tuple `match` in BX blocks and local functions with pinned DSLX
source checking, concrete execution, and compiled IR. The generator varies
nested tuple shapes, singleton and unit patterns, alternatives, and leaves
with booleans, wildcards, constants, fresh bindings, and signed or unsigned ranges. Generated
coverage partitions, gaps, and overlaps detect exhaustiveness and first-match
priority errors. Concrete inputs cross range endpoints with the Boolean
combinations to exercise overlapping arms. Some arms compute their result
from a bound scalar or tuple, including in the final catch-all pattern. Reusing
names for different fields in successive arms checks that projections are scoped
to the selected arm. A whole-subject binding can return the complete nested tuple.
Rest markers appear before and after projected fields, inside nested patterns
and on unit tuples. The number of skipped fields varies down to zero.
Repeated references to a declared constant check that both fields must match,
including cases where only the first or last field matches. Replacing those
references with a repeated fresh name checks BX's duplicate-binding diagnostic
and pinned DSLX's acceptance of the same tuple pattern. Calls on constant
tuples compare BX and DSLX compile-time results for the same bindings.
Rejected programs exercise redundant patterns, incorrect tuple arity or leaf
signedness, multiple rest markers at one level, bindings in alternatives, and a
binding used outside its arm.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_tuple_match`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_unroll_arrays.rs

Compares BX structural and counted array folds with the same `unroll_for!` in pinned DSLX IR and constexpr execution. Runtime seeds and arrays exercise signed and unsigned elements, nested tuple binders, tuple carries, and order-sensitive arithmetic. The BX `product<X, Y>()` example supplies coordinates for runtime array reads and value-parametric calls. A nested DSLX loop supplies the reference coordinates for empty, singleton, and nonsquare grids. The target detects element reordering, incorrect tuple projections, lost constexpr coordinates, and changes to the seed on empty folds.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_unroll_arrays -- -max_len=13 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_unroll_map.rs

Compares a pure BX `unroll_map!` in a length-parametric function with an ordinary map in pinned DSLX. Four runtime input sets select between arrays of scalars or nested tuples. BX either binds the array elements directly or indexes the array from an inclusive or exclusive range with a compile-time start and length. DSLX maps directly over the selected array in both cases. The body captures a runtime bias and returns a scalar, tuple, or array. Comparing the complete results against both native IR and native constexpr execution detects differences in range bounds, lane order, tuple projections, captured values, and width conversion. Pinned DSLX rejects an ordinary map over an empty array, and its IR value API cannot construct empty arrays. The zero-length case therefore compares the size of a typed BX result with DSLX constexpr evaluation of the corresponding typed empty array.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_unroll_map -- -max_len=12 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_unroll_map_clocked.rs

Compares a BX `unroll_map!` over row-major grid coordinates with an explicit `unroll_for!` over flat indices. Both instantiate a register per coordinate on rectangular grids up to 3 by 3. Each clock edge drives independent lane data, enables, and clears. A host model checks all output lanes across resets, held values, and enabled updates that depend on the previous register value. Comparing the complete arrays after every edge detects reordered outputs, crossed inputs, or shared state between child instances.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_unroll_map_clocked -- -max_len=128 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_unroll_types.rs

Compares the inferred type of an unannotated BX binding to native DSLX
constant metadata for scalar and array folds, including signedness and widths
above 64. Separate rejection cases vary the range, binder annotation and body
result to detect acceptance of runtime bounds, reversed ranges, or incompatible
types.

Run from `xlsynth-bx` with `cargo +nightly fuzz run fuzz_bx_dslx_unroll_types --sanitizer none`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_counted_for.rs

Compares counted `for` expressions in BX blocks and local functions with pinned DSLX. Generated loops vary half-open and inclusive ranges, runtime arrays, tuple binders, accumulator types, captures, nesting, and invalid annotations or iterables. Named and scoped literal arrays exercise how an element annotation determines the signedness of implicit bit patterns. Accepted programs run on the same concrete inputs through BX Block IR and DSLX constant calls. The target also compares native DSLX IR when the range base fits its converter. It detects acceptance differences, incorrect base offsets or carry ordering, and lost captured values.

Run from `xlsynth-bx` with `cargo +nightly fuzz run fuzz_bx_dslx_counted_for --sanitizer none`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_fold.rs

Compares BX `fold` and `rfold` against DSLX counted loops that visit the same array in ascending and descending order. Named functions and inline binary lambdas exercise scalar and tuple elements and accumulators, independent widths and signedness, runtime captures, and order-sensitive arithmetic. Casts, `encode`, `one_hot`, and nested builtin calls vary how the callback determines its accumulator width. Seeds vary between runtime inputs, expressions, explicitly typed zero and inferred `zero!()`. Tuple seeds can pair an inferred zero with a runtime boolean. The callback determines the word type and carries the boolean through unchanged. Each inferred seed has an explicitly typed positive control. BX block IR results are checked against DSLX constant evaluation, including empty and singleton arrays, and against compiled DSLX IR for nonempty inputs. The target detects incorrect callback argument order, traversal direction, accumulator inference, and capture handling.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_fold -- -max_len=14 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_map_lambda.rs

Compares `map` in BX blocks and local functions with pinned DSLX typechecking, concrete calls, and compiled IR. Named callbacks exercise local functions, inferred width-parametric DSLX imports, and BX callback parameters. Both `map(xs, f)` and `map(xs, |x| f(x))` in BX must produce DSLX's named-map result for the same arrays or typed ranges, including aggregate elements and results. Invalid cases vary arity, element widths, shadowing, and non-array inputs. For untyped literal arrays and ranges, the target checks the actual DSLX element width when typechecking permits a wider named parameter.

Anonymous callbacks vary bit widths, signedness, nested maps, helper calls, result shapes, and invalid annotations. Runtime inputs exercise captures of parameters, shadowed lets, outer map elements, and counted-loop indices, carries, and local bindings. Module constants exercise compile-time capture evaluation. The target detects lost or misresolved captures, incorrect types, and element reordering. When callback annotations determine the width of a literal array, range, captured loop index, or loop-local literal in BX, the target compares against explicitly typed DSLX inputs or captures. It separately checks where pinned DSLX accepts the annotation but returns narrower values, including through scalar and tuple-destructured aliases. BX must still reject an unannotated constant callback whose inferred result is narrower than the declared array element. Captured callbacks returning tuple or array literals use result annotations because the pinned typechecker cannot infer their result. Capture-free callbacks with inferred aggregate literals use concrete execution because the converter emits unparsable helper names.

Run from `xlsynth-bx` with `cargo +nightly fuzz run fuzz_bx_dslx_map_lambda --sanitizer none`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_function_parametrics.rs

Compares BX functions specialized on named callbacks with independently generated DSLX programs that call the corresponding helpers directly. Generated calls vary aggregate and scalar signatures, signedness, bit widths, callback identity and order, counted folds, and public DSLX imports with inferred parametrics. The target compares acceptance and evaluates accepted programs on the same inputs through BX block IR, native DSLX IR, and concrete DSLX calls. It detects incorrect signature checks, incorrect specialization reuse, and misresolved callback targets.

Run from `xlsynth-bx` with `cargo +nightly fuzz run fuzz_bx_dslx_function_parametrics --sanitizer none`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_function_type_parametrics.rs

Generates calls to a pure BX zip function over arrays with independently chosen element and result types. Calls supply zero to three leading type arguments before the named callback. Inferred lengths, explicit lengths, named generic identity maps, and callbacks returning records, tuples, arrays, or bits exercise type binding and specialization reuse. The generated callback compares an inferred zero with a typed operand in either order and can return an all-zero value through a result-inferred BX factory. The DSLX reference supplies the concrete types to `zero!`. The target checks acceptance against concrete DSLX signatures and compares BX IR with unrolled DSLX calls in compiled IR and concrete evaluation. It catches misbound nominal types, mismatched lengths, and incorrect callback results or element order.

Additional families compare explicit function type arguments with native DSLX functions under `#![feature(generics)]`. A phantom type changes a function's result through `bit_count<T>()` while its runtime signature stays fixed. Calls over arrays vary the declaration order of type and value parameters, positional prefixes, aliases, and explicit or inferred map callbacks. Repeated specializations cover scalar, tuple, array, and nominal element types. The oracle checks rejection of missing, conflicting, wrong-kind, nonconstant, or excess arguments and compares BX IR, native DSLX IR, and concrete DSLX results for accepted calls. For a BX call that skips a leading type parameter to bind a dimension, the DSLX call supplies the corresponding element type explicitly.

Generated structural type arguments can also name a public DSLX alias imported by both programs.

BX and native DSLX callers also import the same generic functions from a `.x` module. Direct calls and named maps bind a phantom type, infer an element type and array length, and override trailing value and type defaults. The target varies caller-local aliases, scalar, tuple, array and imported record types. An explicit element type supplies context for unsized data literals in direct calls and determines the type of a subsequent value argument in a second helper. The program returns that bound value alongside the runtime data. Two phantom types with different bit counts share a runtime signature, exposing accidental specialization reuse. Invalid prefixes exercise kind, type, length, constantness, name resolution and arity checks.

Defaulted calls compare the inferred widths and values of literals, tuples, arrays, factories, and named maps. A type default can depend on an earlier width and element type. Conflicting data or result types must be rejected when the argument is omitted. In multi-module cases the default names a private library alias and the explicit override names a different type with the same spelling in the caller.

For pure function calls, the target compares omitted type arguments, explicit type arguments, and explicitly typed operands in separate scopes. It varies signed and unsigned let-bound literals, inline and let-bound tuples, and the position of the literal field. A derived value default reports the inferred width, and casts expose signedness. All three spellings must agree within each frontend and produce the same value across BX and DSLX. Both frontends must reject a lone inline numeric literal when it is the only evidence for a type parameter.

Run from `xlsynth-bx` with `cargo +nightly fuzz run fuzz_bx_dslx_function_type_parametrics --sanitizer none`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_function_value_parametrics.rs

Generates direct calls and named maps over value-parametric BX functions and imported DSLX functions. It compares acceptance, BX block IR, native DSLX IR, and concrete DSLX evaluation. Calls vary positional prefixes, inferred widths and signedness, dependent defaults, and scalar or nominal values. Imported scalar functions vary signed and unsigned widths from 1 through 64. The scalar binding, data parameter, and return type can each use a fixed-width keyword or a private alias. Inputs include nested aggregates, inline literals, and let-bound values. For a tuple binding whose fields share a callee dimension, the DSLX reference gives the binding that shape explicitly. Repeated calls with equal runtime signatures exercise specialization reuse, including bindings that differ above bit 63. Rejected cases check conflicting or missing dimensions, nonconstant actuals, and nominal values from the wrong declaration.

Run from `xlsynth-bx` with `cargo +nightly fuzz run fuzz_bx_dslx_function_value_parametrics --sanitizer none`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_block_callbacks.rs

Generates type-generic BX blocks with named callbacks, flattens their combinational child instances, and compares acceptance and computed outputs with ordinary DSLX calls using concrete inputs and compiled DSLX IR. It varies signedness, widths, aggregate shapes, callback identity in each position, and imported generic functions at different widths. It catches incorrect forward inference, stale specialization reuse, and mismatched argument or result shapes.

Run from `xlsynth-bx` with `cargo +nightly fuzz run fuzz_bx_dslx_block_callbacks --sanitizer none`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_block_port_dimensions.rs

Compares BX block port signatures with value-parametric signatures on pinned DSLX functions. Generated bit widths and array lengths compose arithmetic, boolean conditionals, local function calls, and `ceillog2`, including zero-width results at one and width changes just above powers of two. Dimensions can also depend on `bit_count<T>()` of a tuple input. DSLX uses the concrete tuple type BX infers. Scalar, tuple, and nested array ports exercise both input and result checks. Concrete callers supply matching dimensions or change one width or length on either side of the call. Accepted programs compare flattened BX Block IR with DSLX IR and constexpr values. Empty arrays use their outer length as the observable result for comparison with DSLX constexpr evaluation.

Signedness can come from a Boolean block parameter in `xN[S][N]`. Native and imported structs also forward block parameters into their port types, including inside tuples and arrays. Widening the returned payload exposes an incorrect signedness, while changing a phantom Boolean checks that callers reject different struct specializations with identical field layouts.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_block_port_dimensions -- -max_len=14 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_block_value_parametrics.rs

Compares value-parametric BX blocks with native DSLX functions. Generated
unsigned, signed, aliased, and enum bindings include pairs that differ only
above bit 63. Dependent formals exercise a width inferred from an input port,
a default computed at that width, and a value whose type comes from an inferred
type parameter. The DSLX reference spells out the concrete width of an explicitly
supplied dependent value where the pinned typechecker requires it. Tuple and
array bindings use either an alias or a type inferred from the input port.
Inferred aggregates return the entire bound value, including when a BX caller
supplies untyped elements. The generic DSLX reference passes the concrete type
alongside explicit values. It binds untyped aggregate literals to a typed local
because pinned DSLX can narrow inline tuple members or generate duplicate IR
function names for inline signed arrays. Mutations
change the arity, length, or element signedness. Other families
use scalar bindings for structural unrolls and record fields for array lengths.
Calls vary defaults, local and module constants, inline values,
forwarding, and repeated specialization. Invalid samples cover missing, extra,
mistyped, runtime, and wrong nominal arguments as well as mismatched ports.
Accepted programs compare flattened BX Block IR with DSLX IR and constexpr
execution.

Type-parametric calls specialize a raw port from `bit_count<T>()`. BX and DSLX
select the type explicitly or through a default referring to an earlier value
or type. The generated caller changes, repeats, and overrides specializations
with scalar, tuple, array, aliased, and nominal types. A mismatched raw port
checks that the supplied type or declared default constrains the input width.
Generated defaults also distinguish an earlier module alias from a later binder
of the same name and check rejection when the later binder is its only declaration.
A self-referential type default is exercised with and without an explicit argument.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_block_value_parametrics -- -max_len=14 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_clocked_test.rs

Compares a BX `#[test] block` with a DSLX `#[test_proc]` on the same sequence of
inputs. Each proc activation computes one register transition and traces the
result. The BX test drives a struct-valued input, ticks the DUT, and checks
every register against that row of the DSLX trace. BX uses either an inferred
reset port or an explicit `clk, rst` signature enabled by
`#![allow(block_reset_signal)]`, under either polarity. The first
edge resets the DUT. Later rows exercise reset priority, load enables, and
dependencies on other registers' previous values. The target also changes one expected value
and requires BX to report the selected tick, exposing skipped assertions. A
mismatch reports both generated programs.

Run from `xlsynth-bx` with `XLSYNTH_TOOLS=/path/to/pinned/tools cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_clocked_test`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_runtime_assert.rs

Compares the first failing edge of an ordinary BX block's guarded `assert!`
in Cranelift and Vastly with the pinned DSLX interpreter on the same trace. The
DSLX test checks the predicate against its own pre-edge register state and
then applies reset or an enabled write. Each edge has a distinct DSLX
assertion source line. The target
varies the explicit assertion label, comparison, input data, guard, register
load, reset value, and reset polarity. On the first failing edge, the concrete
cross-check must report `bx_inst_0.<label>` and Vastly's separate four-state
trial must report `<label>`. Both must identify the source file, line, and column.
This catches lost or altered labels, skipped or spurious assertions, and
failures sampled on the wrong edge.

Run from `xlsynth-bx` with `XLSYNTH_TOOLS=/path/to/pinned/tools cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_runtime_assert`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_pure_test.rs

Runs identical `#[test] fn` source through the BX test runner and the pinned
DSLX bytecode interpreter. Each suite includes passing checks, a deliberate
assertion failure, and a subsequent test whose outcome varies with the input.
Inputs vary signed and unsigned word widths, helper calls, array and range
folds, tuple destructuring, and branch-local bindings. An ordinary function
also calls helpers with `assert!` and `assert_eq` inside a counted fold.
Inputs vary the first failing iteration, `if` versus `match`, and whether
the caller uses or discards the helper result. The target compares the
outcome of every named test and the source line of its first failing assertion.
This catches skipped tests, assertions executed in an untaken branch, and
runners that stop the suite after its first failure.

Run from `xlsynth-bx` with `XLSYNTH_TOOLS=/path/to/pinned/tools cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_pure_test`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_block_let_patterns.rs

Compares destructuring lets in BX blocks with the same patterns in DSLX functions. Generated programs vary nested tuple shapes, wildcards, rest spans, type annotations, inferred integer fields, lexical shadowing, and direct or child-block initializers. Invalid patterns exercise duplicate binders, extra rest markers, and shape or type mismatches. Accepted programs return selected fields or compare inferred operands, including decimal and radix-prefixed values of different widths and signs inside structural unrolls. The target compares BX block IR with compiled DSLX IR and native DSLX evaluation on shared inputs. The DSLX reference annotates a destructured value when a function argument fixes its type in BX. Comparisons of inferred operands use native array-element inference to retain their common width during DSLX execution.

Run from `xlsynth-bx` with `cargo +nightly fuzz run fuzz_bx_dslx_block_let_patterns --sanitizer none`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_binding_inference.rs

Compares a BX integer literal binding with the same declaration explicitly typed
in BX and DSLX. Programs vary width, signedness, aliases, use order, and whether
the constraint comes from a function argument or a generic block result.
Equality with a second bare literal exercises inference of the smallest
shared type, including when one tuple pattern binds both operands.
Other samples infer the result of a `zero!()` initializer from later calls.
Bitwise inversion and widening expose stale minimum-width values in lowered IR.
Conflicting uses must fail for both widths and signedness.

Run from `xlsynth-bx` with `cargo +nightly fuzz run fuzz_bx_dslx_binding_inference --sanitizer none`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_let_extraction.rs

Compares a BX expression in place and extracted into a fresh, single-use,
unannotated `let`. Scalar calls, bit builtins, projections and shifts have an
independent width witness. For arrays the target independently chooses a
producer (ranges, array literals or conditionals with unsized or typed elements),
up to two transforms (projections, `array_rev`, or `map` with a named or
lambda callback), and a consumer (a signed or unsigned result, indexing,
`array_size`, or a generic shape query). Extraction can occur before, between
or after transforms, through an alias, or inside a nested scope in a bound.
Narrow results and unsized bound arithmetic also exercise rejection. The two
programs must agree on acceptance and, when accepted, on the lowered PIR result.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_let_extraction -- -max_len=6 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_const_assert.rs

Compares compile-time assertions in BX modules, pure functions and block bodies with pinned DSLX. The target varies predicate types, lexical lets, local constexpr helpers, imported constants and BX modules, unused functions, and successive explicit or inferred parametric instantiations. Malformed assertions must fail parsing even in unused templates. Assertions in untaken branches and zero-trip counted loops must still be checked. Structural unrolls check each bound iteration index. Runtime inputs exercise the pinned evaluator's constexpr rules for discarded expressions, destructuring, `if`, `match`, logical operators, and function arguments. A helper that indexes an array before returning `true` exposes skipped bounds checks when a predicate is called directly or through a let. For accepted programs the target compares lowered BX IR with DSLX IR and concrete DSLX calls on the same inputs.

For block assertions the reference is a DSLX function instantiated with the same value parameters and input widths. Cases exercise constants, preceding lets and helpers, scope errors, and assertions that depend on a runtime port, register or wire. A register or wire in a rejected predicate corresponds to a runtime function argument in DSLX. Calling the same generic block with two bindings checks that BX evaluates the assertion for each specialization.

Direct assertions exercise untyped integer literals. Let-bound literal predicates have an explicit `bool` annotation because DSLX v0.62.0 infers `bits[0]` for `let b = 0;` and accepts `const_assert!(b);` on that zero-width value.

For let-bound `ceillog2` predicates the target compares BX IR with concrete DSLX execution. The v0.62.0 IR converter can report a missing invocation name for these otherwise valid calls.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_const_assert -- -max_len=14 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_const_if.rs

Compares `const if` chains in parametric BX functions and blocks with pinned DSLX functions. Calls vary Boolean flags and widths through 129 bits and select between scalars, arrays, and tuples. Comparisons, indices, loop bounds, accumulator seeds, and inferred parametric arguments exercise contextual typing of the selected expression. The target checks acceptance and compares BX block outputs with both DSLX IR and DSLX constexpr results. Cases in skipped arms distinguish unknown names and malformed struct constructors from deferred lookup of members on a visible type.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_const_if -- -max_len=12 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_const_match.rs

Compares expression-form `const match` in BX functions and combinational blocks with pinned DSLX. Repeated specializations select among runtime scalars, arrays, and tuples. Cases vary signed ranges, named alternatives, enum members, constants differing above bit 63, and nested tuple bindings used as values or type widths. Selected arms also exercise signed literals and inferred bit patterns. Negative cases cover missing arms, invalid patterns, runtime inputs read by a destructured or discarded subject-local let, and name, assertion, and type errors in skipped arms.

The target compares lowered BX outputs with DSLX IR and concrete DSLX calls. For tuple binders read as arm values, both frontends check the original source and the DSLX value reference uses an ordinary `match` on the same constant tuple. The pinned DSLX bytecode emitter and IR converter cannot read these binders in a `const match` arm.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_const_match -- -max_len=12 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_structural_const_match.rs

Compares BX structural `const match` with an equivalent `const if` chain in a block let, an indexed fold, and structural maps. Overlapping ranges, alternatives, and tuple-bound indices select a capture register, an inverting register, or a combinational bypass. The target checks the number, names, and targets of the lowered child instances. A register model checks every output lane across two synchronous resets and changing inputs, exposing incorrect arm priority, stale pattern bindings, and shared or miswired state.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_structural_const_match -- -max_len=12 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_annotation_scope.rs

Moves the same conditional width or signedness expression among function and block parameters and results, typed lets, and function-local type aliases. An alias uses the expression directly or through a preceding let. The DSLX reference uses the corresponding function signature for each block. It compares source acceptance with the template unused, specialized once, and specialized repeatedly in different orders. A data parameter shadows a module constant, a branch-local let shadows the data parameter, and skipped arms can refer to unknown or later declarations. For accepted programs it compares the inferred width, signedness, and widened value on shared inputs against compiled DSLX IR and native constexpr evaluation.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_annotation_scope -- -max_len=4 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_local_declarations.rs

Generates function-local constants and type aliases in nested blocks and conditional branches. Cases vary lexical shadowing, dependent constants, alias chains, signed and unsigned widths, aggregate types, and successive value and type parameter bindings. For each accepted case the BX block returns results from both the local function and a concrete function with its declarations hoisted to module scope under fresh names. Compiled DSLX IR and concrete DSLX calls evaluate the local function on the same inputs and supply the expected value for both BX results. Rejection cases check runtime-dependent initializers and dimensions, mismatched annotations, forward references, and references outside a declaration's scope.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_local_declarations -- -max_len=13 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_module_constants.rs

Generates module constants with dependent scalar expressions, nested aggregates, and calls to earlier pure functions. BX blocks and local functions read them in expressions, named match patterns, map callbacks, loop bounds, and slice widths. Constants also set element signedness, bit widths, and array lengths in annotations. Counted traversals use the same length constant as the array they index. The target compares BX and pinned DSLX acceptance, including shadowing, forward references, duplicate definitions, builtin name collisions, and invalid dimension types. It checks every constant's name, declaration order, concrete type, and computed value against DSLX metadata, including signedness and width inside tuples and arrays. It compares block results on shared inputs against both compiled DSLX IR and concrete DSLX calls.

Run from `xlsynth-bx` with `cargo +nightly fuzz run fuzz_bx_dslx_module_constants --sanitizer none`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_imported_constants.rs

Compares BX qualified and member imports of native DSLX constants with pinned DSLX typechecking, constexpr execution, and compiled IR. Two DSLX modules expose same-named constants with distinct values, including signed and unsigned words from zero to 129 bits, arrays, enums, records, and nested tuples. The dependent module computes new constants from the first module's values and pure functions. BX blocks read native constants, import public constants re-exported by a BX library, or call an intermediate BX function. Consumers exercise named match patterns, type dimensions, local shadowing, private nominal types, and rejection of private or missing names. Calls with record constants that have identical fields but distinct value parameters test specialization identity. For aggregates containing empty arrays, the target compares scalar projections against DSLX constexpr execution because the pinned IR converter cannot represent empty array values. The DSLX reference reads same-named constants through qualified imports of both modules.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_imported_constants`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_type_aliases.rs

Compares concrete module type aliases in BX and pinned DSLX. Generated chains refer to booleans, signed and unsigned bits from zero to 129 bits wide, nested arrays and tuples, enums, and structs including specializations with identical fields. The target checks source acceptance, constant values, and runtime outputs in BX block IR, compiled DSLX IR, and concrete DSLX calls. Paired library and consumer modules exercise qualified and directly imported public aliases, re-exported aggregates of private types, and same-named types in different scopes. Rejected programs expose lost nominal identity, invalid alias targets, declaration-order mistakes, and access to private types.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_type_aliases -- -max_len=13 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_imported_alias_layouts.rs

Generates three DSLX modules with alias chains, independent or shared dependencies, and public aliases of private types. BX checks structural graphs in Rust with native fallback disabled. A DSLX function imports the same graph and supplies an independent acceptance decision and type metadata for every BX port. The comparison preserves signedness, bit widths, tuple arity and array dimensions, including unit, singletons, empty arrays and widths above 64. Invalid programs exercise mismatched result types, missing or private aliases, forward references, duplicate or malformed declarations, missing dependencies and import cycles. Errors in unused aliases must reject the entire graph. Separate samples exercise the ordinary fallback when the graph contains a function or a nonliteral dimension.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_imported_alias_layouts -- -max_len=13 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_imported_struct_layouts.rs

Compares BX's Rust-only checker with DSLX on graphs of concrete structs and cross-module aliases. Two modules declare same-named structs with identical fields. A third exposes them through alias chains, private nested structs, arrays, and tuples. The oracle checks whether each consumer typechecks, then compares port types, field names and order, and which occurrences name the same struct declaration. Invalid graphs include ill-typed unused fields, references to private or later types, and attempts to interchange two nominally distinct records.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_imported_struct_layouts -- -max_len=9 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_bit_type_attributes.rs

Compares `MIN`, `MAX`, and `ZERO` on fixed-width bit types and aliases with pinned DSLX. It varies width (including zero, one, and above 64), signedness, local and imported aliases, match patterns, and repeated calls at different parametric types. The oracle checks inferred constant types and values, native execution, and lowered BX and DSLX results. It also checks enum members sharing attribute names and rejection of unknown attributes, shadowed types, non-bit receivers, and unsupported receiver spellings.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_bit_type_attributes -- -max_len=12 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_module_graph.rs

Generates small DSLX module graphs with two distinct, same-shaped structs,
public aliases, private declarations, enum values, and field dimensions computed
in another module. The target compares the Rust outline and the checked BX
layout with native DSLX metadata, including a field passed directly from a
function result to a concrete or generic consumer. It also evaluates projected
fields through both frontends. Passing an alias, passing the other module's
struct, and naming a private declaration test type acceptance independently of
value equality.

Run from `xlsynth-bx` with `cargo +nightly fuzz run fuzz_bx_dslx_module_graph --sanitizer none`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_imported_struct_methods.rs

Two BX modules define `Packet` with identical fields and methods that return complementary values. Direct calls and calls through an imported generic function or block must match a DSLX expression in both import orders. The target varies which type the caller sees first, root and library ownership, aliases across modules, declaration order rules, and signed and unsigned widths from 1 to 96 bits. The private helper `mix` must work inside `Packet.step`. Calling it from the generic client must produce a privacy error naming the defining module.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_imported_struct_methods -- -max_len=11 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_imported_struct_parametrics.rs

Generates imported DSLX structs with two value parameters. For two `u32` parameters, one can be phantom or both can contribute to the same field width. For a `bool` and a `u32`, the Boolean can select field signedness with `xN[S][N]` or distinguish records with identical field types. The generator varies parameter order, Boolean and integer literal spellings, omitted trailing defaults, public aliases, and qualified or directly imported struct names. An imported function infers the returned record’s Boolean and width from a scalar argument. BX and pinned DSLX widen the inferred record’s field with its high bit set at widths from 1 through 129, making lost signedness observable. Both frontends also compare inferred parameter values, check the stamp inherited from a struct update in the two-`u32` cases, and reject passing or assigning an incompatible specialization.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_imported_struct_parametrics -- -max_len=13 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_mixed_struct_parametrics.rs

Compares mixed type and value parameters on native BX structs with the same generic structs in pinned DSLX using `#![feature(generics)]`. It varies declaration order, positional constructor prefixes, type and length inference from array fields, and a phantom value with a dependent default. The phantom can have the bound payload type `T`, with signed and unsigned widths from 1 through 129, an explicit bit pattern or the default `zero!<T>()`. Repeated calls and struct updates return both payload data and inferred parameters, exposing lost bindings when specialized layouts coincide. Rejection cases cover swapped argument kinds, excess arguments, conflicting field types and assignments between incompatible specializations. Accepted programs run on the same inputs through BX Block IR, native DSLX IR and DSLX constant evaluation.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_mixed_struct_parametrics -- -max_len=14 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_struct_let_patterns.rs

Compares BX struct `let` patterns in blocks and functions with the same patterns in DSLX, using both DSLX IR and constant evaluation. Independent named projections and distinct inputs expose equal-width field swaps across reordered declarations, renames, shadowing, discards and rest patterns. Inference cases bind a constructor directly so only the pattern fixes its unsized field's width. Others vary annotations and struct updates on a destructured `const if` selector; the DSLX reference explicitly types the earlier integer whose width BX must infer from the selected arm. Both frontends must reject nested, malformed or non-exhaustive patterns. Each rejection has a valid control.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_struct_let_patterns -- -max_len=14 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_struct_methods.rs

Compares BX method chains and equivalent free functions with native DSLX methods on the same inputs. Generated structs vary field widths, signedness, nested payloads, and local aliases that shadow the receiver type. The target checks rejection of bad arguments and compares the original receiver, updated fields, and `bit_count<Self>()` through BX block IR, DSLX IR, and DSLX constant evaluation. A method on a zero-initialized receiver selects a `const if` arm. Both BX forms must infer its literal width from the result annotation. The DSLX reference supplies the width explicitly because the pinned converter can emit a narrower value.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_struct_methods -- -max_len=16 -len_control=0`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_struct_parametrics.rs

Generates native BX and DSLX struct templates with scalar and array fields. Cases vary explicit and inferred arguments, derived defaults, nested symbolic applications, widths inferred from unsized fields, and `xN[S][N]` signedness with signed or unsigned width parameters. Signed arguments vary decimal, hexadecimal, and binary spellings at the sign bit and beyond the declared width. Phantom parameters distinguish instances with identical fields using enum members or bit patterns that can differ only above bit 63. Nested records forward values between signed, unsigned, and boolean formals and check whether each value fits the destination. Some BX cases use turbofish for the same applications spelled with plain angle brackets in DSLX. Rejected programs exercise incompatible specializations, wrong nominal values, conflicting field types, and extra arguments. The target compares source acceptance and checks projected data and inferred bindings against both compiled DSLX IR and concrete DSLX calls.

For tuple-, array-, and struct-valued parameters, which the pinned DSLX typechecker cannot specialize on structs, the target compares BX results to DSLX functions that take those same constants as ordinary arguments.

Run from `xlsynth-bx` with `cargo +nightly fuzz run fuzz_bx_dslx_struct_parametrics --sanitizer none`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_struct_type_parameters.rs

Compares type-parametric BX block results with concrete DSLX struct definitions and pure functions. A generic BX block returns a named record with an inferred bits, tuple, array, or nominal payload type. Calls reuse and vary payload types, and constructors use implicit context or explicit type arguments. The target checks that a result from a distinct specialization is rejected when assigned to the wrong nominal type. On accepted programs it compares the named field values from flattened BX Block IR with compiled and constexpr DSLX results.

Run from `xlsynth-bx` with `cargo +nightly fuzz run fuzz_bx_dslx_struct_type_parameters --sanitizer none`.

### xlsynth-bx/fuzz/fuzz_targets/fuzz_bx_dslx_struct_updates.rs

Generates struct updates ranging from a base-only copy to replacement of every field. It varies field order, signed and unsigned widths, nested payloads, and inferred, partial, or fully specified value parametrics. Nested struct literals and loop carries exercise width inference from the update constructor, its result type, or a sibling in an array or conditional. For accepted programs it compares the number of `useless_struct_splat` warnings and every field from BX block IR, DSLX IR, and concrete DSLX calls on the same inputs. Rejection cases cover unknown and duplicate fields, incompatible base and field types, and a comma after the final splat. Calls and conditionals that produce a parametric base are bound with a `let` before the update for compatibility with the pinned DSLX typechecker.

Run from `xlsynth-bx` with `cargo +nightly fuzz run --sanitizer none fuzz_bx_dslx_struct_updates -- -max_len=14 -len_control=0` to vary all six program-generation bytes from the start.

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_abc_sequential_mapping.rs

Uses the shared resettable block-IR generator, lowers to G8R with explicit reset
and enable controls, and maps through standalone ABC plus native FF selection
and complete flat netlist assembly. Mapping must legalize the controls; the
reference simulation evaluates the unlegalized source directly. Independently
sampled optional input/output register layers cover unreset pipeline boundaries.
Both register-cleanup settings are checked on every sample. The original and
mapped designs receive independently sampled startup states and shared concrete
input vectors; outputs must agree after reset has propagated through the optional
boundary layers, including later reset reassertions in a 24-cycle run.
The final emitted GV is loaded through the
gate-level evaluator, exercising physical FF polarity/tie-offs, packed ports,
constants, aliases, and reset/enable legalization. An independent connectivity
oracle follows wire aliases (not buffers) and checks that direct input-to-D and
Q-to-output connections survive mapping. Separate directed tests cover
zero-width logical ports, which are preserved natively and omitted from physical GV.
No special optimization motifs are injected into the generic generator.
The configured `abc_mapping::tests::configured_abc_mapping_smoke` unit test
also runs this equivalence oracle with a shorter custom mapping script; the
fuzz target itself uses the default speed script.

This optional target requires `XLSYNTH_ABC_PATH`, comma-separated uncompressed
`XLSYNTH_LIBERTY_FILES` for ABC, and `XLSYNTH_LIBERTY_PROTO` for native FF mapping
and evaluation. The libraries must describe matching cells at one corner.
The proto must select a usable `reference_buffer_cell` and a positive finite
`default_output_load` in declared library capacitance units (set with
`lib2proto --reference-buffer-cell CELL --default-output-load CAPACITANCE`).
Mapping uses that driver and the explicit load on mapped logic outputs; direct
connections bypass ABC. Startup preflight requires a non-inverting FF for a
direct one-register identity and verifies actual combinational mapping;
setup failures and unexpected sample
failures are errors, not successful/skipped samples. Run with
`cargo fuzz run --sanitizer none fuzz_abc_sequential_mapping -- -max_total_time=300`.

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_sequential_cleanup_equiv.rs

Generates bounded synchronous block IR with a reset value on every register
and at least one observable output,
then lowers the reset/enable logic to G8R and runs register cleanup. For each
sample, eight independently randomized source/implementation startups are
simulated for 16 cycles, with reset asserted across the first clock edge and
occasionally reasserted later. An independent block evaluator checks the original
G8R on every cycle; cleaned G8R must match all external outputs after the first
reset edge. Pre-reset implementation outputs are deliberately not compared.
Registers and ports may be packed or aggregate, and state may contain feedback.
The target also checks metadata, interface preservation, reduction accounting,
determinism, and idempotence. It detects changed reset/enable behavior, incorrect
constant or duplicate substitutions, and broken packed-register reconstruction.
Graph generation contains no injected cleanup motifs. The first eight bytes seed
independent evaluation entropy; remaining bytes drive the generic block generator.
The deterministic smoke sweep checks that its samples exercise dead, constant,
and duplicate register removal. An output is reserved before body generation so
exhausting the node/entropy budget cannot make all output comparisons vacuous.

This oracle covers reset-reachable behavior, not arbitrary unreset startup.
Focused unit tests cover mixed-reset data/valid pipelines and corresponding-state
checks for unreset constant and duplicate substitutions. Arbitrary partially
reset feedback graphs remain outside the reset-based fuzz oracle.

### xlsynth-pir/fuzz/fuzz_targets/fuzz_ir_roundtrip.rs

Generates an upstream-standard acyclic random package directly as PIR, including
helper functions, `invoke`, `map`, `counted_for`, `gate`, arbitrary-width multiply,
product-pair, token, and event forms (`after_all`, `assert`, `trace`, and
`cover`), parses and re-emits it through libxls, then reparses with the Rust
parser and checks IR-level structural equivalence across the PIR roundtrip.
Panics if either implementation rejects the emitted IR or if the top function
is missing.

Primarily tests:

- libxls parse/re-emit IR text compatibility with the Rust parser
- Function/package pretty-printer roundtrip soundness
- Structural equivalence stability across roundtrip, including event metadata

### xlsynth-pir/fuzz/fuzz_targets/fuzz_known_bits_soundness.rs

Generates pure typed PIR graphs directly from libFuzzer bytes, including all six
extension operations, aggregates, zero-width bits, and widths through 257.
The first eight bytes independently seed concrete-input generation; the
remaining bytes drive graph construction. Each graph is analyzed once and
evaluated on eight input sets (once for nullary functions). The shared
`generate_mixed_argument_sets_with_rng` helper uses the
[shared mixed-vector policy](#shared-concrete-input-sampling), independently
selecting structured vectors or a fresh subset of special-valued arguments for
each evaluation, with optional sparse perturbation of special values.
Every node and aggregate leaf must satisfy both its known-bit masks and its
minimum/maximum population bounds, including parameters and dead nodes. These
are node-local facts; the target checks their concrete membership without
recognizing graph neighborhoods. It also requires identical facts when the
function is represented as a combinational block. It flags unsound facts,
missing value callbacks, unexpected generation/analysis/interpreter failures,
and function/block disagreements. No XLS oracle or solver is invoked.

Run a bounded campaign from the repository root with:

```bash
cd xlsynth-pir
cargo fuzz run --sanitizer none fuzz_known_bits_soundness -- -max_total_time=60 -timeout=15 -max_len=4096
```

For new concrete-value fuzz targets, prefer this shared mixed-input policy over
uniform-only sampling so wide corner values receive meaningful coverage.

### xlsynth-pir/fuzz/fuzz_targets/fuzz_range_analysis_soundness.rs

Generates pure typed function graphs, including all six extension operations,
aggregates, zero-width bits, and widths through 257, and checks every node's
range against concrete interpretation. The first eight bytes seed the shared
mixed-input sampler independently of graph construction. Eight evaluations
(one for nullary functions) cover parameters and dead nodes as well as the
return value. It also requires identical facts after conversion to a
combinational block. Unexpected generation, analysis, or evaluation failures,
missing callbacks, unsound intervals, and function/block disagreements fail
the sample. This target invokes neither XLS nor a solver.

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_source_location_projection.rs

Generates file tables, source catalogs, and XLS node positions and checks that
source-location projection returns exactly the catalog ranges found by a direct
scan. This catches missing or spurious matches, confusion between file numbers
and paths, off-by-one coordinates, ambiguous starts, and duplicate results.

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_range_analysis_block_soundness.rs

Generates general sequential blocks with registers, optional resets/enables,
aggregate ports, and extension operations. Independent input entropy drives
eight mixed-sampler arbitrary-Q initial states, each followed for two cycles
with new port inputs; Q is not restricted to reset values or reset-reachable
states. The observed cycle interpreter checks every node's value, including
register reads, dead nodes, and unit sinks, against the block's unconditional
intervals. Missing values, unexpected generation/analysis/evaluation errors,
and excluded concrete values are failures. The existing block observer lives
in the g8r fuzz crate, avoiding
a new dependency cycle. No external tool or solver is invoked.
The same observed values also validate known-bit masks and population bounds,
including arbitrary current register values and next-state transitions.

Run either target from its crate directory with
`cargo fuzz run --sanitizer none <target> -- -max_total_time=60 -timeout=15 -max_len=4096`.

### xlsynth-pir/fuzz/fuzz_targets/fuzz_ir_opt_equiv.rs

Builds an XLS IR package from an upstream-standard random sample, including
`gate` and arbitrary-width multiply but excluding product-pair operations
pending prover support, runs IR optimization, and cross-checks equivalence
between original and optimized IR using an external tool and available SMT
backends. Flags disagreements between engines and unexpected failures.

Primarily tests:

- Optimization preserves semantics
- Cross-engine equivalence consistency (external tool vs SMT backends)

### xlsynth-pir-opt/fuzz/fuzz_targets/fuzz_aug_opt_equiv.rs

Generates an upstream-standard random XLS IR function, including `gate` and
arbitrary-width multiply but excluding product-pair operations pending formal
support, runs one PIR-only aug-opt round with the default g8r cost evaluator,
and checks in-process Bitwuzla equivalence between the original and rewritten
IR when at least one rewrite fires. The generator stays generic, without
directed cases for particular rewrites. The target flags unexpected aug-opt
failures or inequivalent rewrites.

Primarily tests:

- PIR aug-opt rewrites preserve semantics when they apply
- End-to-end compatibility of PIR lowering and in-process equivalence checks

### xlsynth-pir-opt/fuzz/fuzz_targets/fuzz_constant_shift_choices.rs

Decodes small typed DAGs directly from fuzz bytes to exercise constant-shift-choice
fusion, including nested selects, priority/default choices, replicated Boolean
masks, literal-prefix concats, shared controls, wide shift amounts, and slices.
Explicitly eligible cases must reach the evaluator; valid near misses and limit
boundaries also exercise rejection. The target uses forced acceptance, real g8r
costing, mixed decisions, and injected evaluator failures, including failures
after an earlier accepted site.

Bitwuzla proves both the completed local incumbent/candidate pairs (including
rejected alternatives and all retained outputs) and complete rewritten functions
equivalent through direct PIR-to-SMT translation. Small effectful cases exhaust
inputs and compare full interpreter results. Structural checks cover local graph
closure, unchanged signatures, and exact rollback. Failures expose incorrect
bit projections, selection semantics, lost shared users/effects, or speculative
changes that survive rejection. Progress counters distinguish completed proofs
from inconclusives and report exercised decision paths.

Run this target from `xlsynth-pir-opt` with XLS and system Bitwuzla available.

```shell
cargo +nightly fuzz run fuzz_constant_shift_choices \
  --features with-bitwuzla-system --sanitizer none -- \
  -max_total_time=3600 -timeout=90 -print_final_stats=1
```

### xlsynth-pir-opt/fuzz/fuzz_targets/fuzz_priority_result_fusion.rs

Generates focused, typed priority encode/index/decode and scalar-predicate graphs
with bounded affine
operation sequences, either priority, predicates, wide constants, direct/expanded
decoders, sharing, and valid rejection controls. It proves the forced semantic
candidate and the real off/on PIR-only or one/three-round sandwich results against
the original with direct Bitwuzla translation; small signatures also exhaust
interpreter inputs. Cost ties/errors must preserve the exact input. Failures expose
wrong wiring, zero-input/wrapping/overshift errors, incomplete overflow guards,
unsafe sharing, speculative changes, and composition regressions. Named counters
and a corpus replay audit require actual proved fusions and checked rejection paths;
solver inconclusives do not count as proofs. See the
[aug-opt fuzz guide](xlsynth-pir-opt/fuzz/FUZZ.md) for seed generation, campaign, and
coverage validation commands.
Scalar families cover reductions and literal equality/unsigned comparisons. The
audit requires proved real-cost acceptance in PIR-only mode for each family and
priority direction, and checks width/wrap/sentinel/sharing controls. The Ubuntu
24.04 job validates the deterministic matrix in the fuzz crate's Rust tests.

The existing target also runs a bounded scalar-bit proof matrix during
initialization, before random mutation, with no additional binary or CI step.
It covers bare count bits, nested reductions/comparisons, independent and dependent
predicate groups, separately observed slices, retained count/amount users, and
unsupported multibit/truncated/variable/arbitrary-encode inputs. Exact forced
rewrite counts prevent a missed match from passing on equivalence alone.
Widths, both priorities, zero sentinels and wrapping/widening arithmetic vary in
the byte grammar; startup requires proved acceptance and rejection coverage.

### xlsynth-pir-opt/fuzz/fuzz_targets/fuzz_low_bit_nonzero.rs

`fuzz_low_bit_nonzero` checks direct and conditional negation, reversed arms,
contiguous decomposed prefixes, and rejection controls for retained numeric
consumers, offset/gapped slices, bitwise NOT, and dead predicates. It proves
both forced eligible rewrites and the ordinary PIR/sandwich output with
Bitwuzla, checks cost-tie/error rollback, and audits accepted rewrites in all
three pipeline modes. Retained arithmetic must reject before gate costing.

### xlsynth-pir-opt/fuzz/fuzz_targets/fuzz_predicate_implication.rs

Checks when a sign-bit predicate makes a nonzero test redundant in an AND,
OR or inverted expression. It exercises nested slices and shared predicates,
and checks that wrong sources, mixed polarities and retained comparison
users prevent unsafe rewrites. Bitwuzla proves the direct rewrite and the
optimizer pipeline equivalent to the original. Inconclusive proofs fail the
campaign.

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_dslx_stitch_pipeline_names.rs

Generates small two-stage DSLX stitch-pipeline samples with parameter names
drawn from wrapper/control names, generated internal-name patterns,
SystemVerilog keywords, and random legal identifiers. Unsafe samples must fail
through the controlled stitch-pipeline name validator; accepted samples are then
compiled and simulated with `xlsynth-vastly` using a single-module form that
mirrors the fixed two-stage wrapper shape, because the `xlsynth-vastly` pipeline
compiler currently operates on a single module. The arithmetic check is
intentionally non-commutative so swapped stage bindings produce a different
observed output.

Primarily tests:

- DSLX-derived names that would collide with wrapper/control/output/internal
  names are rejected before codegen
- SystemVerilog keywords do not leak into emitted stage or wrapper interfaces
- Accepted names preserve the arithmetic behavior of the stitched two-stage
  pipeline under reset/valid simulation

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_mul_by_const_csd_equiv.rs

Builds small `umul(x, literal)` PIR functions up to 12 bits wide (with the
literal on either side), then gatifies with built-in mul-by-const lowering. Each
run exports the gates back to IR and proves source-vs-gate equivalence with the
in-process Bitwuzla prover so the target surfaces any semantic mismatch
introduced by the Canonical Signed Digit (CSD) / Non-Adjacent Form (NAF)
gate-level lowering path.

Primarily tests:

- Built-in gatify mul-by-const lowering preserves semantics
- Canonical Signed Digit (CSD) / Non-Adjacent Form (NAF) decomposition plus
  shift/add/sub array-add accumulation remain equivalent

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_g8r_evaluation.rs

Generates random gatify-supported PIR functions with up to 64 generated nodes
and runs them through the canonical production g8r pipeline with all default
optimization stages enabled. It then
differentially evaluates the source PIR and optimized `GateFn` over 1,024
deterministic input samples using the shared mixed-vector policy. Input generation
is seeded from the generated IR text so coverage-guided entropy is dedicated to exploring program
structure instead of stimulus values.

Primarily tests:

- End-to-end prep, gatify, FRAIG, reassociation, and cut-DB rewrite correctness
- Aggregate input/output flattening stays aligned between PIR and g8r evaluation
- Broad concrete-value equivalence at higher throughput than formal proof

### xlsynth-lean/fuzz/fuzz_targets/fuzz_ir_fn_lean_eval.rs

Generates pure, acyclic PIR packages, exports their selected function directly
to word-level Lean, and compares every typed output with `eval_fn_in_package`
on the original package. Each fuzz input checks one exported function with
32 argument sets. The fuzzer imports the generated module using a name
selected from `Generated.Function`, `BitVec`, `Vector`, and `Nat.Generated` by
hashing the input. This exercises Lean name resolution in different namespaces.

The first eight bytes seed the argument sampler (zero-padded for short inputs).
Additional bytes, up to a total of 3,072, drive graph generation directly so
libFuzzer can mutate and shrink the graph. For inputs of eight bytes or fewer,
the same seed drives `RngEntropy` with a budget of 1 to 32 body nodes.
Packages include nested arrays/tuples, calls, maps,
PIR extensions, zero-width and wide bits. The generator excludes loops,
events, and partial-product multiplies and only
generates proven-safe bounds promises. Unexpected export, elaboration,
execution, or value discrepancies fail the sample. The external Lean
executable is required at startup.

```bash
XLSYNTH_LEAN=/path/to/lean/bin/lean cargo fuzz run \
  --fuzz-dir xlsynth-lean/fuzz --features external-lean --sanitizer none \
  fuzz_ir_fn_lean_eval -- -timeout=45 -max_len=3072
```

### xlsynth-lean/fuzz/fuzz_targets/fuzz_gate_fn_lean_eval.rs

Differentially evaluates bounded, directly generated combinational `GateFn`s
through `PreparedGateSim` and the `xlsynth-lean` export/evaluation path. Each
sample generates up to 256 nodes and permits constants, complemented edges,
sharing, dead logic, and independently sized input/output ports, including
zero-width and greater-than-64-bit vectors. A generic node permutation exercises valid
graphs whose stored IDs are not topologically ordered. The target compares 32
input vectors from the shared mixed-vector sampler and surfaces graph export,
bit ordering, interface, or Lean evaluation mismatches. Failures report the
fuzz bytes, seed, textual native g8r artifact, inputs, and available outputs.

Set `XLSYNTH_LEAN` to the actual executable in a compatible Lean toolchain.
The evaluator initializes once at fuzzer startup. Each graph writes an ASCII
AIGER sidecar, compiles an exported Lean module, and evaluates its full input
batch through a generated wrapper. Missing or unusable Lean setup fails startup;
unexpected export or evaluation errors fail the fuzz sample. The non-default
`external-lean` feature keeps this external-tool target out of the ordinary
smoke suite unless explicitly requested.

```bash
XLSYNTH_LEAN=/path/to/lean cargo fuzz run \
  --fuzz-dir xlsynth-lean/fuzz --features external-lean --sanitizer none \
  fuzz_gate_fn_lean_eval -- -timeout=30 -max_len=2048
```

### xlsynth-lean/fuzz/fuzz_targets/fuzz_dslx_parametric_calls.rs

Generates nested DSLX calls from `g` through `outer<A, B>` to `inner<Z>` and
compares the emitted readable Lean caller with native DSLX constant evaluation.
The focused templates concatenate nibbles or square a parametric value and
subtract a runtime argument. They vary formal-parameter order, body bindings,
one to three ordinary arguments, and value parameters. Every result includes
the inner result, and every program repeats its first call after intervening
calls. Concat cases exercise all six permutations of three
sampled nibbles, including collisions. Arithmetic operands can span the full
16-bit range and use unsigned, wrapping arithmetic. This surfaces incorrect forwarding,
specialization reuse, argument order, and emitted caller wiring.

Set `XLSYNTH_LEAN` to the Lean 4.34.1 executable and use an XLS DSO matching the
checked-source APIs. Generated programs are valid by construction, so checking,
emission, elaboration, and result mismatches all fail the sample. Each sample
elaborates the executable model and checks two runtime input sets. Correspondence
proofs are exercised separately by the native Lean tests.

```sh
cd xlsynth-lean/fuzz
cargo fuzz run --features external-lean --sanitizer none fuzz_dslx_parametric_calls -- -timeout=60 -max_len=11
```

### xlsynth-lean/fuzz/fuzz_targets/fuzz_block_lean_eval.rs

PIR generates sequential blocks with synchronous reset and optional load
enables. Values can include arrays, tuples, and bit vectors from 0 to 129
bits wide.

The shared PIR block generator first counts the nodes feeding resets and load
enables as covered. For each register write and then each output, the high
bit of its wiring word selects between ordinary random sampling and maximizing
the number of additional nodes covered. Ties use the remaining bits. This
policy applies to non-pipeline blocks with up to 1024 node slots before wiring.
It changes which values are observed without consuming extra fuzz bytes or
changing the body. Replay older samples at their original revision for
identical wiring.

- An **even** first byte keeps the block call-free and permits PIR extensions.
- An **odd** first byte allows function calls (`invoke`) at arbitrary positions
  in the block body. The Lean block emitter lowers extensions only in the
  block itself, so both profiles that allow calls disable extensions.

Odd inputs alternate between the full operation set and a compact profile.
The compact profile caps blocks and helpers at 16 nodes each and bit vectors
at 8 bits. It samples six other operations alongside literals and calls.
This leaves more room for caller logic after a call and makes matching types
more common. Neither profile prescribes the output or the next state.

When calls are enabled, PIR uses the same generator as random functions to
create a helper or reuse a function with type-compatible arguments in scope.
Call results enter the pool of available values, so later operations, outputs,
and register writes can use them. Helpers may invoke other helpers. A block
may contain zero, one, or several calls. A call need not affect the observed
trace.

The fuzz bytes determine the block, initial registers, and eight clocks of
inputs. The first and fifth clocks assert reset using the generated polarity.
On every clock the target compares every Lean output and next register against
the independent PIR cycle evaluator, including outputs computed from the state
before reset.

```bash
XLSYNTH_LEAN=/path/to/lean cargo fuzz run \
  --fuzz-dir xlsynth-lean/fuzz --features external-lean --sanitizer none \
  fuzz_block_lean_eval -- -timeout=30 -max_len=2048
```

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_g8r_formal.rs

Generates random gatify-supported PIR functions with up to 64 generated nodes,
runs the same canonical production g8r pipeline, exports the source and
optimized gate forms to standard XLS IR, and
asks the in-process Bitwuzla prover to establish formal equivalence. Each solver
query has a 10-second time limit and a 512-MiB memory limit; resource-limit
inconclusive results are not treated as correctness failures.

Primarily tests:

- Exhaustive source-to-final-g8r equivalence for solver-proven samples
- End-to-end correctness across the complete default g8r optimization pipeline
- Gate-to-IR export remains compatible with formal equivalence checking

Both `fuzz_g8r_evaluation` and `fuzz_g8r_formal` require Bitwuzla because the
canonical production g8r pipeline enables formal array alias analysis. Run the
targets against a system Bitwuzla installation with:

```bash
cargo fuzz run --features=with-bitwuzla-system --sanitizer=none fuzz_g8r_evaluation
cargo fuzz run --features=with-bitwuzla-system --sanitizer=none fuzz_g8r_formal
```

Use `with-bitwuzla-built` instead of `with-bitwuzla-system` to build the solver
from source.

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_sentinel_lowering.rs

Exercises canonical CLZ and both priority sentinel lowerings, with width, offset,
wrap, sharing and builder-fold controls. Explicit Bitwuzla checks compare the
lowered gates to desugared source semantics, including concrete zero inputs.
A deterministic coverage audit requires actual canonical lowerings and completed
proofs for all families; generic fuzz smoke success alone is insufficient. See
the [g8r fuzz guide](xlsynth-g8r/fuzz/FUZZ.md) for reproducible commands and limits.

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_gate_fn_roundtrip.rs

Builds a random `GateFn`, serializes to text, parses it back, and checks structural equivalence of the original vs parsed `GateFn`.

The shared `gate_random::generate_gate_design` engine reserves a separate
fuzzed seed for output wiring. The combinational profile disables registers.
Its first output selects a generated operation when one exists; additional
outputs can select any input or operation. This also gives the gate transform
targets observable generated logic instead of systematically selecting inputs.
Builder optimizations can still simplify selected operations to inputs or constants.
All stored nodes, including dead logic, are serialized; parse failures are sample
failures rather than silently skipped.

Primarily tests:

- GateFn textual serdes roundtrip
- Structural equivalence stability in gate graphs

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_gate_fn_aiger_roundtrip.rs

Builds a random `GateFn`, emits AIGER, reloads AIGER into a flat raw `GateFn`,
then explicitly regroups that flat interface using the original `GateFn`
interface as the schema source. The target checks structural equivalence only
after that explicit-schema regroup step.

Primarily tests:

- Raw AIGER load preserves the flat bitstream interface semantics
- Explicit-schema regroup reconstructs the original grouped `GateFn` interface
- AIGER emission/load stay structurally aligned once the intended interface is
  imposed explicitly

### xlsynth-pir/fuzz/fuzz_targets/fuzz_ir_eval_interp_equiv.rs

Differentially compares our Rust IR function interpreter with the xlsynth C++ interpreter on the same directly generated acyclic PIR package, using the shared mixed-vector sampler plus a bounded autocov corpus of interesting typed inputs.

- Generates an upstream-standard random PIR package, including helper functions, `invoke`, `map`, `counted_for`, `gate`, and arbitrary-width multiply, via `xlsynth_pir::ir_random`, then parses its emitted IR through libxls for the reference interpreter.
- Draws 32 shared mixed input vectors, seeded from the generated IR, then runs autocov to add semantically interesting tuples. Nullary functions are evaluated on their single empty argument vector without autocov.
- Checks the return values from both the event-reporting PIR evaluator and the memoized value-only evaluator against libxls on every sample, including division/modulus edge cases and composite-valued `one_hot_sel` cases.

Primarily tests:

- Autocov-selected boundary-ish inputs expose the same interpreter semantics as direct xlsynth interpretation
- Generated IR text remains parseable and executable across the C++ and PIR interpreters
- Arbitrary generated ops and value shapes behave identically in both interpreters across mixed random and autocov-selected inputs

### xlsynth-pir-compiler/fuzz/fuzz_targets/fuzz_pir_batch_eval_equiv.rs

Compiles two waves of independent calls and runs the generated code against
the original PIR block interpreter. This checks automatic map formation,
argument packing and result order, including partial batches. On hosts that
support bit-slicing, falling back to scalar calls fails the test.
[Run the batch target](xlsynth-pir-compiler/fuzz/FUZZ.md#fuzz_pir_batch_eval_equiv).

### xlsynth-pir-compiler/fuzz/fuzz_targets/fuzz_pir_memo_eval_equiv.rs

Compare memoized scalar calls and bit-sliced maps against the PIR interpreter
across ticks and settles. Exercise a cold zero key, repeated inputs and changes
in individual lanes, including the final partial group.

[Run the memoization target](xlsynth-pir-compiler/fuzz/FUZZ.md#fuzz_pir_memo_eval_equiv).

### xlsynth-pir-compiler/fuzz/fuzz_targets/fuzz_pir_block_compiler_eval_equiv.rs

Runs random PIR blocks through Cranelift and the PIR block interpreter with
the same initial state and sequence of inputs. Comparing outputs and committed
registers on every tick can expose incorrect native lowering, helper calls,
or state updates under reset and load enables.
[Run the Cranelift block target](xlsynth-pir-compiler/fuzz/FUZZ.md#fuzz_pir_block_compiler_eval_equiv).

### xlsynth-codegen/fuzz/fuzz_targets/fuzz_codegen_vastly_sequential_equiv.rs

Generates flat, synchronous blocks, emits SystemVerilog with `xlsynth-codegen`,
and simulates the emitted text with Vastly. PIR and Vastly start with the same
concrete register values and receive the same inputs. The target checks every
emitted output before each edge and every emitted register after it. This
catches differences in feedback, load enables, reset behavior, and output
timing, including updates to registers that never reach an output.
[Run the Vastly differential target](xlsynth-codegen/fuzz/FUZZ.md#fuzz_codegen_vastly_sequential_equiv).

### xlsynth-codegen/fuzz/fuzz_targets/fuzz_codegen_counted_for_array_updates.rs

Compares a bounded `counted_for` that updates an array in PIR with the unrolled
SystemVerilog simulated by Vastly. Checking the entire array exposes incorrect
induction values, out-of-bounds writes and miscopied packed ranges. A fully
constant update path must not generate a loop over the array.
[Run the loop target](xlsynth-codegen/fuzz/FUZZ.md#fuzz_codegen_counted_for_array_updates).

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_ext_nary_add_gatify_equiv.rs

Generates a one-function PIR package whose return value is an `ext_nary_add`
over zero to five operands with source mix (3/10 literals, 1/10 existing
parameters, 6/10 newly introduced parameters), `signed` flags, `negated`
flags, and optional adder architecture. This target restricts all generated
operand, literal, and parameter widths to 1..=8 bits to avoid zero-width
gate-to-IR cases while exercising the g8r lowering path. The input package is
constructed programmatically, then the target gatifies that function, exports
the original package to desugared XLS IR, converts the
resulting `GateFn` back to XLS IR, reparses both packages into PIR, and then
formally proves the two top functions equivalent with an in-process solver
backend (Bitwuzla or Boolector, depending on enabled features).

Primarily tests:

- `ExtNaryAdd` lowering through g8r preserves semantics for random operand
  counts, widths, signedness, negation, and architecture choices
- Export/desugaring of generated `ext_nary_add` packages remains compatible with
  PIR parsing and in-process formal equivalence
- Gate-to-IR conversion of the gatified result stays semantically aligned with
  the exported XLS IR form

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_prep_for_gatify_mask_low.rs

Builds small PIR functions containing either recognized mask-low idioms or
near-miss variants, runs `prep_for_gatify` with only the mask-low rewrite
enabled, and exhaustively evaluates all count values for the bounded generated
count width before and after prep. The target also checks that only recognized
low-mask and high-mask forms are rewritten through `ext_mask_low`: shift-minus
one, add-all-ones, shifted all-ones, complement high-mask forms,
shifted-right all-ones masks, same-count `shll(shrl(all_ones, count), count)`
high masks, and zero-prefixed low masks where prep can prove the count does not
reach the prefixed bits.

Primarily tests:

- The prep-for-gatify mask-low rewrite preserves semantics for generated output
  widths, count widths, and count values
- Matching and near-miss idiom detection stays precise as rewrite guards evolve
- `ext_mask_low` evaluation remains aligned with the shift/sub basis expression
  introduced by the rewrite

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_node_provenance.rs

Builds a random gatify-supported PIR function, including PIR extension
operations, using the shared `xlsynth_pir::ir_random` generator, then gatifies with `fold=false` and
`hash=false`. For each resulting AIG node, the target checks the initial
provenance seeding invariant against the original parsed PIR function: the
builder's dedicated constant-false literal is the only literal node, and its
provenance (if any) must stay sorted, deduplicated, and tied to original PIR
nodes. Every lowered `Input` / `And2` must carry a non-empty, sorted,
deduplicated set of PIR `text_id`s, each of which must correspond to some node
in the original pre-prep PIR function.

Primarily tests:

- Initial PIR-to-g8r lowering seeds non-empty provenance onto every lowered
  `Input` / `And2`
- Seeded provenance ids refer to real original PIR nodes, so prep-for-gatify
  and initial lowering do not silently shift provenance onto fabricated ids

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_node_provenance_with_opts.rs

Builds a random gatify-supported PIR function, including PIR extension
operations, using the shared `xlsynth_pir::ir_random` generator, gatifies with folding and hashing enabled,
then runs one bounded FRAIG iteration and one bounded cut-db rewrite
iteration. For each surviving AIG node, the target checks the provenance
invariant against the original parsed PIR function: every surviving `Input` /
`And2` must carry a non-empty, sorted, deduplicated set of PIR `text_id`s, and
every stored id must correspond to some node in the original pre-prep PIR
function.

Primarily tests:

- PIR-to-g8r provenance survives the optimized default gate pipeline
  (fold/hash, FRAIG, cut-db rewrite)
- Surviving provenance ids remain non-empty, sorted, deduplicated, and tied to
  original PIR nodes rather than fabricated helper ids

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_gate_transform_equiv.rs

Applies a randomly selected equivalence-preserving transform to a random `GateFn` and proves equivalence via IR-based checker; panics if a claimed always-equivalent transform breaks equivalence.

Primarily tests:

- Local graph transforms preserve semantics
- IR-based equivalence checker catches semantic breakages

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_gate_transform_arbitrary.rs

Performs bounded random sequences of transformations over a `GateFn` and
runs Cadical gate-level equivalence proofs on original/current/next pairs;
panics when an always-equivalent transform yields inequivalence.

Primarily tests:

- Transform engine correctness under random application
- Cadical-backed gate formal validation remains stable under transform churn

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_cut_db_rewrite_equiv.rs

Builds a random `GateFn`, runs the cut-db rewrite pass (`rewrite_gatefn_with_cut_db`) using the vendored 4-input cut database, checks area-cost deltas and delay-gating decisions for accepted rewrites against independently DCE-cleaned graph copies, and proves the rewritten graph is SAT-equivalent (Cadical) to the original. Panics on any semantic mismatch or cost-accounting inconsistency.

Primarily tests:

- Cut-db rewrite pass preserves semantics on arbitrary AIGs
- Stability of cut enumeration + replacement instantiation under random graphs
- Area rewrite live-node cost accounting matches cleaned graph deltas
- Depth rewrite critical-path reduction and area rewrite no-regression checks
  match cleaned graph depths

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_dynamic_structural_hash.rs

Builds a random `GateFn`, wraps it in the dynamic structural hash edit state,
then applies a bounded sequence of random `add_and`, fanin/output edge moves,
and delete-node attempts. After every operation, it rebuilds fanouts,
output-use counts, and local strash buckets from scratch and asserts that the
incrementally maintained state is identical.

Primarily tests:

- Dynamic local-strash updates stay coherent across node addition, edge
  rewiring, replacement cascades, and inactive-node/MFFC deletion
- Illegal random edits such as cycle-creating moves or deleting still-used nodes
  leave the edit state unchanged and coherent

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_dynamic_depth.rs

Builds a random `GateFn`, wraps it in the dynamic forward/backward depth edit
state, then applies a bounded sequence of random `add_and`, fanin/output edge
moves, replacement attempts, and delete-node attempts. After every operation,
it rebuilds forward and backward depths from scratch and asserts that the
maintained state is identical.

Primarily tests:

- Dynamic depth bookkeeping stays coherent across node addition, edge rewiring,
  replacement, and inactive-node/MFFC deletion
- Illegal random edits such as cycle-creating moves or deleting still-used nodes
  leave the edit state unchanged and coherent

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_dynamic_depth_cut_replacement.rs

Builds a random `GateFn`, chooses random live AND roots, expands random cuts
toward inputs, builds random replacement AND fragments from the cut leaves using
the dynamic structural hash, and replaces the cut root with the fragment output.
After each cut-style replacement, it updates `DynamicDepthState` only from the
touched cut nodes and replacement nodes, then compares forward and backward
depths against a full recomputation.

Primarily tests:

- Incremental dynamic-depth updates stay coherent for cutdb-like replacements
  that add strashed fragment nodes, rewire root fanouts, and delete dangling
  MFFC nodes
- The dirty-node contract for replacement cuts covers cut leaves, old root
  fanouts, replacement fragment nodes, and reused strash representatives

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_bulk_replace.rs

Exercises bulk replacement algorithms on internal IR/gate structures (see source for specifics) under random inputs, checking invariants and/or equivalence as implemented in the target.

Primarily tests:

- Bulk replace operations and invariants
- Stability of large-scale rewrites

### xlsynth-pir/fuzz/fuzz_targets/fuzz_ir_same_sig_pair.rs

Builds two PIR functions across the full function-level random-generator
surface, including token values and event operations, with
`generate_same_signature_pair` and asserts that both validate and share an
identical signature. Panics if either function fails to validate or if their
types differ.

Primarily tests:

- `generate_same_signature_pair` produces paired samples with matching function signatures
- IR validation succeeds for both generated functions

### xlsynth-pir/fuzz/fuzz_targets/fuzz_ir_rebase_equiv.rs

Generates two upstream-standard PIR functions with the same signature,
including `gate` and arbitrary-width multiply but excluding product-pair
operations pending formal support. Rebuilds desired on top of orig using
`rebase_onto`, then proves semantic equivalence between `desired` and the
rebased result using the external toolchain equivalence checker.

Primarily tests:

- `rebase_onto` preserves semantics and IDs stability constraints across random graphs
- Integration of `rebase_onto` with parser/pretty printer and toolchain equivalence

### xlsynth-pir/fuzz/fuzz_targets/fuzz_ir_outline_equiv.rs

Generates an upstream-standard random function directly as PIR, including
`gate` and arbitrary-width multiply but excluding product-pair operations,
then selects a random connected
subgraph (via BFS from a seed) to outline into a new inner function. Rewrites
the outer function to invoke the inner and proves semantic equivalence between
the original function and the outlined outer using available SMT backends. The
target also explores parameter/return ordering:

- Param ordering mode: Default or deterministically shuffled non-default.
- Return ordering mode: Default or deterministically shuffled non-default.

Non-default orderings are constructed by permuting the default `OutlineOrdering` while preserving validity (same coverage, no duplicates). The PRNG is seeded from a stable hash of the package text, ensuring reproducible behavior for a given sample.

See inline comments in the target source for early-return rationales.

Primarily tests:

- Outlining transformation preserves semantics for random connected regions
- Stability of parser/pretty-printer across transformation boundaries

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_netlist_scanner.rs

Materializes a randomized sequence of token-like payloads, emits a textual netlist fragment for those payloads, scans the text with `TokenScanner`, and checks that the resulting token payloads round-trip (shape and values) for the supported subset. Early-return is used for uninteresting or degenerate samples where whitespace coalescing or intentionally unsupported constructs would otherwise cause spurious mismatches; this target focuses on exercising tokenizer behavior rather than full parser structure.

Primarily tests:

- Tokenization stability for identifiers, keywords, punctuation, comments
- Verilog-style integer literal tokenization (with/without width), including
  cases that appear near structural punctuation so that implicit nets and
  concatenations are tokenized correctly.
- Top-level annotation tokenization with string-valued fields

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_mapped_netlist_proto_roundtrip.rs

Generates small acyclic mapped GV designs with four input bits. It varies
the connectivity, cell types, pin order, literal tieoffs, port declarations,
implicit wires, comments, line endings, and directive layout. After converting
the GV to protobuf and back, Icarus Verilog elaborates both designs with the same
cell models and compares every gate output for all 16 binary inputs using
four-state equality. This catches lost modules, invalid emitted Verilog, and
wiring changes. The target requires `iverilog` and `vvp`.

### xlsynth-g8r/fuzz/fuzz_targets/fuzz_netlist_resize.rs

Uses the shared direct-G8R generator to construct combinational and sequential
graphs, lowers them structurally into a small slew/load-sensitive Liberty
library, randomizes initial cell strengths, and runs bounded resizing. It compares
cycle simulation of the original G8R graph, mapped netlist, and resized netlist
from the same randomized initial state. It also checks deterministic output,
all four boundary timing limits, recomputed area, area limits, unchanged
connectivity, and independent per-phase evaluation budgets.
Round counts, candidate limits, evaluation budgets, and register resizing are
varied, including graph-scaled defaults, explicit zero budgets, disabled phases,
and frozen register cells.
The library also varies optional capacitance, slew and fanout limits, including
clock-pin slew limits and input fanout weights, while retaining unconstrained
samples. This exercises electrical rejection and rollback as limits appear or
disappear across functionally equivalent cell sizes.
The resizer's independent full-STA checks also expose stale incremental timing
or rollback state. The generator uses nonconstant, unfolded expressions to
satisfy the structural mapper's literal-free contract. It generates ordinary
registers without explicit reset/enable controls because resizing consumes
already-legalized mapped netlists.

### xlsynth-vastly/fuzz/fuzz_targets/diff_refsim_4value.rs

Generates four-state expressions and input values, then runs the same
normalized expression in two simulators. Differences in result bits or
inferred widths identify cases to investigate using the SystemVerilog LRM.

Primarily tests:

- Four-state expression evaluation and width inference
- Stability of parser+pretty-printer normalization before differential
  evaluation

### xlsynth-vastly/fuzz/fuzz_targets/vast_assignments.rs

Checks Verilog and SystemVerilog assignments emitted by VAST against an
independent arbitrary-precision model. The model catches sign extension,
sizing and cast errors even if both simulators agree. The target varies
operand types, selects, casts, arithmetic (including signed negative
exponents) and destination widths from 1 to 257 bits. See
[fixed-seed coverage and the wide division workaround](xlsynth-vastly/fuzz/FUZZ.md#vast_assignments).

### xlsynth-vastly/fuzz/fuzz_targets/xls_ir_codegen_semantics.rs

Generates XLS IR functions and checks that code generated from those functions
behaves consistently across native PIR interpretation and `xlsynth-vastly`
simulation paths (including combo and pipelined forms) when supported by the
sample/tooling.

Primarily tests:

- End-to-end semantic equivalence between native PIR interpretation and XLS-generated
  Verilog/SystemVerilog simulation
- Codegen/simulation consistency across combo and pipelined lowering paths
  under random typed inputs
- Pipeline-oracle coverage up to the configured multiplication-dependency-depth
  budget; deeper chains still exercise the combinational oracles without
  invoking resource-pathological upstream scheduling

______________________________________________________________________

Notes:

- Degenerate inputs (e.g., zero-width, empty ops) are typically skipped with a brief comment explaining why they are not informative for the property under test.
- Unexpected failures in normal API operations (e.g., pretty-printed text failing to parse) should be flagged (panic) to surface systemic issues early.

## `fuzz_sequential_legalization_equiv`

Generates generic synchronous stateful block IR with optional enables, optional
resets, feedback, and zero-width values. It lowers to explicit-control
`SequentialGateFn`, round-trips text or binary serialization, legalizes the
controls, and evaluates both forms against the independent block interpreter.
Eight arbitrary common startups and 16 cycles are checked per sample, including
cycle zero; no reset warm-up is assumed, so unreset state is covered. The target
checks external outputs and every register's next state, retained metadata,
serialization fidelity, and legalization idempotence. It catches reset/enable
priority or polarity errors, incorrect holds or simultaneous updates, bit-order
mistakes, state loss, and dropped serialized controls. Unlike register-cleanup
fuzzing, this is exact equivalence, not post-reset equivalence under startup
don't-care semantics. The deterministic smoke test requires enabled, resettable,
and unreset register coverage without injecting directed graph patterns.

Run from `xlsynth-g8r` with:

```shell
cargo fuzz run --sanitizer none fuzz_sequential_legalization_equiv -- -max_total_time=300
```

## Shared direct-G8R generation

All direct graph consumers use the library API
`xlsynth_g8r::gate_random::generate_gate_design` with `RandomGateOptions`.
The previous general `FuzzGraph` builder and bulk-replacement-only
`FuzzGateGraph` builder have been removed. Function/block-IR-derived targets
continue to use the IR generators; they provide complementary lowering coverage.

Profiles control interface counts and packed widths (including zero widths),
the actual AIG-node budget, Boolean construction operations, folding/hashing,
optional registers and control polarities, endpoint sharing, and output
observability. Optional chain, redundant-pair, and fanout distributions are
disabled by default and explicitly enabled only by the bulk-replacement target.
Seeded RNG sweeps (independent of libFuzzer guidance) require emitted and live
coverage of all enabled Boolean operations, varied interface shapes/widths,
feedback and feedforward state, all reset/enable combinations, both polarities,
and shared nonempty data/control endpoints. Data wiring samples both whole-port
reuse and independently selected bits.

Graph entropy is separate from the shared `xlsynth_pir::random_inputs` sampler
used for concrete inputs and startup state.

Text/AIGER round trips, both gate-transform targets, cut rewriting, dynamic
hashing/depth, cut replacement, and bulk substitution use the combinational
profile. Their input schema is now byte-stream graph entropy rather than the
older derived graph-description structs; old corpus bytes remain usable but
do not necessarily reconstruct their previous graph. Edit/substitution
sequences remain target-specific inputs.

## `fuzz_direct_g8r_sequential_equiv`

Directly generates bounded sequential AIGs without an IR lowering step, including
packed state, feedback, optional resets/enables, both control polarities, shared
endpoints, constants, dead logic, and zero-width values. It round-trips both
native formats and compares their metadata and cycle-by-cycle outputs/state,
then compares the legalized design from the same arbitrary initial values.
Each sample uses four startups and twelve cycles, including cycle zero, without
a reset warm-up. It detects lost controls, polarity/priority mistakes, incorrect
holds or feedback, serialization corruption, and non-idempotent legalization.
The smoke test checks that state and both polarities actually occur. The block-IR
legalization target remains separate to provide an independent block oracle.

```shell
cargo fuzz run --sanitizer none fuzz_direct_g8r_sequential_equiv -- -max_total_time=300
```

## `fuzz_blif_roundtrip`

Uses the shared direct-G8R generator for both combinational and sequential
samples, including packed ports/state, feedback, shared endpoints, and optional
reset/enable controls of either polarity. It legalizes controls into effective-D
logic before BLIF emission, parses the emitted file, and repeats the round trip.
Port names/order/widths, register names/order/widths, and the clock must survive.
Across four arbitrary startup states and twelve cycles, outputs and every
register's next state must match the explicit-control source and legalized graph
from cycle zero, with no reset warm-up. The profile excludes zero-width ports
and registers because plain BLIF cannot represent them, but permits empty
interfaces. Unexpected emission or parsing failures fail the sample. This
catches lost aliases, latch/bit ordering errors, polarity mistakes, and lost
control behavior. A seeded smoke sweep checks combinational, registered,
controlled, both-polarity, and packed-interface coverage.

```shell
cargo fuzz run --sanitizer none fuzz_blif_roundtrip -- -max_total_time=300
```

## `fuzz_gate_fn_aiger_binary_roundtrip`

Uses the same generator without registers to round-trip binary AIGER with and
without symbol tables. It checks the binary parser and automatic format
selection, restores packed ports with the original interface schema, and checks
structural equivalence, deterministic emission, repeated round trips, and
simulation on sixteen shared mixed-distribution input vectors per symbol mode. Zero-width ports,
empty interfaces, constants, and dead logic are included. This catches varint
and literal encoding errors, parser disagreement, lost port grouping, and bit
ordering mistakes. A seeded smoke sweep verifies that zero-width/packed ports
and nontrivial logic are exercised. These are valid-graph round trips, not
malformed-byte parser fuzzing.

```shell
cargo fuzz run --sanitizer none fuzz_gate_fn_aiger_binary_roundtrip -- -max_total_time=300
```

### `fuzz_arrival_arithmetic_rows`

Focused Bitwuzla equivalence coverage of the common arrival-aware arithmetic-row
mapper. Generates add-only sums and signed/unsigned or constant products, mixed
negation, delayed inputs, repeated contributions, and shared/sliced/truncated
product boundaries. Asserts deferred-product hits and resolved negative controls
using the actual lowering map. Solver timeouts are inconclusive, not proofs.

### Projected positive-mask preparation

`fuzz_projected_positive_mask` generates valid matching and near-matching PIR,
checks whether preparation rewrites the comparison, and proves original versus
prepared equivalence with Bitwuzla. It covers both AND operand orders, direct and
XOR input expressions, shared comparisons/negations/masks, safely shared final
ANDs, and constant/source/comparison/extension/slice/AND-shape mismatches.
The target's initialization runs a deterministic 632-proof audit once before
random exploration, including in the existing CI fuzz smoke. It covers every
category at widths 3, 4, 8, 16, 32, 64, 65 and 129, plus width-2 matching/sharing
and width-1 nonmatching cases. Proofs quantify all input values, including zero
and signed extrema. This is targeted coverage, not an exhaustive enumeration of
all IR graphs. Run with
`cargo fuzz run --sanitizer none fuzz_projected_positive_mask --features with-bitwuzla-built -- -max_total_time=30`
from `xlsynth-g8r`; use `-runs=0` instead of `-max_total_time=30` to run the audit and existing seed corpus without random exploration.
