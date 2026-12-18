# xlsynth-lean

`xlsynth-lean` exports pure XLS IR functions, combinational `GateFn` graphs and
stateful XLS blocks to executable Lean. The function and gate exporters can
evaluate batches, return typed results to Rust and check user-supplied
equivalence proofs. The block exporter accepts block IR or BX source. With
BX source it also emits a typed interface and correspondence proofs.

The companion Lean library is tested with Lean 4.34.1. Building the Rust crate
does not require Lean to be installed.

## Export a GateFn

```rust
use std::path::Path;
use xlsynth_g8r::aig_serdes::g8r::load_gate_fn_from_path;
use xlsynth_lean::{
    LeanExportOptions, LeanModuleName, export_gate_fn, write_lean_support,
};

let graph = load_gate_fn_from_path(Path::new("design.g8rbin"))?;
let options = LeanExportOptions {
    module_name: LeanModuleName::new("Generated.Design")?,
};
let bundle = export_gate_fn(&graph, &options)?;
write_lean_support(Path::new("lean-output"))?;
let written = bundle.write_to(Path::new("lean-output"))?;
```

`export_gate_fn` is an in-memory operation. `LeanCircuitBundle::write_to` writes
the generated circuit source and an ASCII AIGER (`.aag`) sidecar. The separate
`write_lean_support` operation writes the companion Lean sources and a
`lean-toolchain` version pin into a caller-selected directory.

Module names use dot-separated ASCII identifiers. The first component cannot be
`Init`, `Lean`, `Std`, `Lake`, `XlsynthLean`, or `EvalMain` (case-insensitively),
because those names are reserved for the Lean toolchain and companion support
modules.

The generated module embeds the ASCII AIGER sidecar with `include_str` and
exposes a fixed-width circuit and function:

```lean
import XlsynthLean.Aag

def circuit : XlsynthLean.Aig.Circuit 3 1 :=
  (XlsynthLean.Aag.parse 3 1
    (include_str "Design.aag")).toOption.get (by native_decide)

def eval (inputs : BitVec 3) : BitVec 1 :=
  circuit.eval inputs
```

The native file loader requires a clockless, register-free design for this
combinational API. Use the block IR API below for stateful models.

## Export XLS block IR

```rust
let block = xlsynth_lean::block::select_block(&package, None)?;
let name = xlsynth_lean::LeanModuleName::new("Generated.Counter")?;
let path = xlsynth_lean::block::write_to(&package, block, &name, project_root)?;
```

`write_to` takes a verified `xlsynth_pir::ir::Package` and a block borrowed
from it. If you already have the block, pass it directly. Otherwise, `select_block`
accepts a block name, or selects the package top when given `None`. A package
without a top must contain exactly one block for automatic selection.
This example writes `Generated/Counter.lean` with declarations such as
`Generated.Counter.eval`. Generated blocks and functions each write only
their model file. Build [XlsynthLean/IR.lean](lean/XlsynthLean/IR.lean) once
as part of your Lean project and put its build output on Lean's module search
path. Models and proofs can then use `import XlsynthLean.IR`. A proof can
use any definition from that module, including helpers absent from its model.
For callers that manage their own files, `block::emit(&package, block)`
returns source in the `XlsBlock` namespace with the same import.

The generated clock step preserves old-state outputs, simultaneous register
writes, reset precedence and source assertions. Blocks use the function
emitter's translation of PIR types, literals and local operations, including
one-hot selection over tuples and arrays. Calls to pure functions and fixed-trip-count loops remain explicit. Unsupported operations and asynchronous resets return contextual errors.

When starting from saved IR text, call PIR's `Parser::parse_and_validate_package`
before selecting the block, as in the `export_block` example.

Generated block files use `L.` for Lean library declarations. For example,
`L.Vector (L.BitVec 8) 2` is an array of two eight-bit words. Each file
defines its own short spellings. A proof importing the model can use Lean's
usual library names, and source fields such as `p.Vector` keep their spelling.

The generated `eval` takes arbitrary old registers and current inputs and
returns outputs, next registers, and assertion results. Outputs read old
registers; all register writes commit together. For example, if `a` is written
from `b` and `b` from `a`, an old state `(a = 1, b = 2)` produces next state
`(a = 2, b = 1)`. An output driven by `a` still observes `1` on that edge.
`reset` activates the declared reset input for one ordinary clock edge. It
does not invent initial values for registers without reset values.

Every assertion remains an observable result, including disconnected ones;
assertions never constrain the model's input or old-state domain.

### Import blocks and reuse proofs across designs

Use project export for connected single-clock or combinational blocks, or
to prove a leaf before building either of its parents.

```rust
let reg = xlsynth_lean::block::select_block(&package, Some("Reg"))?;
xlsynth_lean::block::emit_project(&package, reg)?.write_shared(root)?;
// For checked BX, export both physical and source-typed interfaces.
compiled_bx.emit_readable_project(Some("Swap"))?.write_shared(root)?;
```

Each concrete definition has its own module. For example, `XlsRaw.Swap`
imports `XlsRaw.Reg` once, and its state contains separate `left` and
`right` register states. The typed counterparts live under `XlsTyped`.
Use `raw_module` and `typed_module` to get the import names. To map
linked symbols to shared names, use `emit_project_as` or
`emit_readable_project_as`. For example, BX may number two specializations
of a generic block in a different order in each compilation. Map both
symbols for the eight-bit specialization to `Delay8`. Typed projects
also import checked interface types and their codecs. Internal helper calls
use physical types. The five-file leaf interface below also exposes checked
source helpers.

A shared BX struct name includes the declaring module of each named
argument. For example, `XLS.lib.«Wrap<storage::Packet>»` has the same
name when compiled in `storage` and when imported by another design.
Transparent aliases of that packet select the same wrapper. Typed state
uses BX register names even when the IR renames a register to keep a port
name. For example, `encodeState` can map `out` to `out__1`.

Build `XlsynthLean.IR` and the bundle files in their supplied order. Put
handwritten properties in a separate file importing the model they describe.
For example, a proof about `Swap` imports both its model and a register
proof module. No generated file imports handwritten proofs. When adding a
second export, `write_shared` checks existing sources and support files
byte for byte before creating any missing files. Shared assertion comments
include the site and label. Diagnostic messages, which can contain source
paths, remain in the IR and the leaf export. Equivalent but differently
written models can fail this check. Rebuild from the agreed sources with
the pinned Lean toolchain. The writer does not verify compiled artifacts.

Within `Swap`, `Instances.left.input q x` and `Instances.left.output q x`
give the actual wires at the left register. `step_eq`, `output_eq` and
`assertions_eq` in that namespace equate them and the projected state and
checks with the imported child. Each group of up to 16 outputs depends on
the same set of inputs. Groups reuse definitions for shared calculations.
This lets a child output drive another input of the same instance when the
circuit has no combinational cycle. If a whole tuple or a function call
requires an input too early, the exporter computes the needed fields and
shares a helper definition for each restricted result. For example, the
first field of `pair(a, b) = (a, b)` needs only `a`. The block and its
new helpers together may add up to 100,000 IR nodes and copy up to
1,000,000 source positions.

For example, suppose `Reg.holdFor` proves a register holds its initial state
while reset and write enable are inactive. The parent supplies this condition
on the actual input sequence. The shared library handles induction over edges.

```lean
theorem leftHolds (q : State) (xs : Nat → Input) (n : Nat)
    (h : ∀ t < n, Reg.idle (Instances.left.inputs q xs t)) :
    (trace q xs n).left = q.left :=
  (Instances.left.trace_eq q xs n).trans (Reg.holdFor _ _ n h)
```

See the [register and parent proofs](tests/fixtures/hierarchy) and the
[test that compiles them separately](tests/hierarchy.rs). The per-cycle
`trace_output` and `trace_assertions` lemmas also cover cycle zero.
All checks are data, including checks in instances whose outputs go unused.
Project comments and unnamed assertion fields use the zero-based node index
within the block. Trace keys retain the original IR names and text IDs.
Project export rejects opaque and external instances, foreign helper
implementations, inout ports and asynchronous reset. Lean checks the equations
between generated models. The translation from XLS remains trusted.

#### Unfold one block instance

`Swap` has two instances of `Reg`. With both writes enabled and reset inactive,
each register takes the other's old value. To reuse the lemma for the left
write and unfold the right write, start the swap proof with

```lean
rw [Instances.left.step_eq, Instances.right.step_eq]
conv in (Reg.step q.right _) => unfold Reg.step
```

`rw` exposes both calls to `Reg.step` with their wired inputs. `conv in`
selects the call with state `q.right`. The `_` matches any input.
The left call still matches `Reg.writeCell`. The right call is now
`(Reg.eval q.right (Instances.right.input q both)).next`.

See `exchange` and `exchangeUnfoldRight` in
[SwapProof.lean](tests/fixtures/hierarchy/SwapProof.lean) for two proofs of
the same property. If you first use `constructor` to split the goal into
one claim per instance, you can rewrite and unfold within a single branch.

### Compile a BX block

BX declares each register, its reset value, the data inputs and the output
ports. For example, this block exposes its old count on output and increments
it on each clock unless reset is asserted.

```
pub block counter(clk, take: bool) -> u8 {
    reg count: u8 = 0;
    if take { count := count + u8:1; }
    count
}
```

```rust
use xlsynth_lean::block::compile_bx;

let compiled = compile_bx("counter", &source, xlsynth_bx::empty_package("counter"),
                          Default::default(), &Default::default())?;
let bundle = compiled.emit_readable(None)?;
```

The readable interface preserves unsigned bits, Boolean fields, positional
tuples, fixed-size arrays and named BX structs. A struct result exposes its fields
as output ports in BX declaration order. One output becomes the value of `observe q x`;
several outputs become a Lean product in port order. The register and port
types come from checked declarations. The current state argument and the next
state returned by `step` have the same named fields. A proof can read a
register field on either state and pass the result of one step directly to
the next. Inside each function, the generator represents ordinary XLS values
as bitvectors, arrays and tuples.

Public source declarations live under `XLS.<full logical module>`. For
example, importing `left.bus` and `right.bus` gives the proof author distinct
types `XLS.left.bus.Packet` and `XLS.right.bus.Packet`. Readable DSLX functions
use the same rule, including concrete specializations such as
`XLS.left.bus.«choose<5>»`. Compiler-generated loop bodies take physical XLS
values. If a loop body calls a source-declared function, its Lean definition
calls that function by name. The called function contains the IR operations
that compute its result.

Supply the BX module name as the first argument to `compile_bx`. For block
`controller` in `common.bx`, `XLS.common.controller q x` evaluates the block
on state `q` and input `x` and returns the complete `XlsReadable.Evaluation`.
A DSLX module `common.x` can contribute other declarations under the same
namespace, such as `XLS.common.inc`. Readable emission reports an error if the
two modules claim the same declaration. Multiple imports of one DSLX module
within the BX import graph can share its declarations. If a separately
supplied checked DSLX module and the BX imports both include the same DSLX
module, call the separately supplied function via a BX
`extern`, or omit the separate DSLX input and use the BX import.

A DSLX or BX field such as `recOn` retains its proof-facing spelling, so
`p.recOn` reads the
source field. For a struct with such a collision, use positional construction
and pattern matching, for example `(⟨41, true⟩ : XLS.bus.Packet)` for two fields
declared in that order.

For a two-bit DSLX enum with a constructor such as `recOn`, use the source
spelling to construct a value (`XLS.bus.Tag.recOn`) or match it
(`| .recOn => ...`). Lean's `cases t` tactic also works. When naming its
tactic branches explicitly, use `| Constructors.recOn => ...` for enums
whose constructor names overlap Lean-generated declarations.
Lean reserves `_root_` for absolute names, so an enum that needs these
constructor abbreviations cannot also declare a constructor named `_root_`.

An enum with unused bit patterns has one extra constructor. For example,
if a two-bit enum names only 0 and 3, match `| .«xls:unnamed» bits _ => ...`
for both 1 and 2. The second argument proves that the bits differ from
every named encoding. This replaces a separate constructor for each unused
value. Two names for the same encoding refer to the same Lean value.
Both conversions round-trip even when the hardware produces an unnamed value.

A register declared as `Slot[2]` exposes a Lean vector of two `Slot` values in
the state. Inside the block, reads and writes use the physical element type.
Reading index 2 returns the last slot. Writing index 2 leaves both slots
unchanged.

For a BX `use` of a DSLX function, readable emission recovers supported
parameter and result types from the checked DSLX import, including concrete
parametric calls. The BX linker records each function's final IR symbol.
For example, if the destination package already has a function with the
import's IR name, the renamed import still gets its own DSLX parameter names.
Lean uses `_root_` and `XlsCodec` to resolve generated references. The
emitter spells those two parameter names `«xls argument _root_»` and
`«xls argument XlsCodec»` in a public Lean signature.
At a checked call, the caller converts physical arguments to the callee's
declared types and converts its result to the representation the caller uses.
An argument already represented by the same bitvector type passes directly.
Both clock interfaces call the same functions. A proof can read
`packet.valid` from a helper's result even when the helper computed that
bit by selecting a tuple position. Helpers whose source signature cannot be
represented and loop callbacks created during compilation take physical arguments.

For large blocks the generator puts up to 160 graph computations in each
leaf function. Each leaf reads the wires it needs and returns the values
needed later. A balanced binary tree composes the leaves in dependency
order. The physical computations supply the outputs, register updates and
assertions for both forms of the clock step.

`LeanBlockBundle::files` contains these five files in dependency order:

1. `ReadableTypes.lean` - source types and total physical codecs.
1. `Generated.lean` - helper definitions and the clock equations. Checked
   helpers have source-typed parameters and results.
1. `ReadableGenerated.lean` - the typed clock-step interface.
1. `ReadableRepresentation.lean` - state and result conversions.
1. `ReadableCorrespondence.lean` - proofs relating both clock interfaces and their traces.

Callers choose where to write the files and compile them in the listed order
to check the correspondence proofs. The proof establishes that converting the
result of one interface gives the result of the other. Both use the same
physical computations. Comparing execution with XLS checks the translation
itself, and application-specific properties need their own proofs.

To follow a computation, open `Generated.lean` at its public function
definition or search for the IR node ID. To inspect the public state, inputs,
outputs, or `step`, open `ReadableGenerated.lean`. For a standalone export
that uses only saved block IR, use `ir-block-to-lean`.

When migrating a proof that referred to a checked helper through
`XlsBlock.Helpers` or `XlsReadable.Calls`, call its declaration under
`XLS.<module>` with the source argument types. Scripts that build individual
files must now compile `ReadableTypes.lean` before `Generated.lean`.

## Generate a Lean interface for a BX extern

The `bx-extern-to-lean` driver command generates `Interface.lean` from a
checked BX declaration. It needs no implementation. Give it the logical
module name, for example `--module-name tx` for a local `GrantKind` enum.
Use `XLS.tx.GrantKind` in a specification and `XlsCodec.GrantKind.encode`
to see the bits on the pin. Imported BX and DSLX types keep their defining
module. For example, if `lib` declares `type VlId = u9` and
`struct Payload { id: VlId }`, Lean emits `XLS.lib.VlId` as an abbreviation
for `BitVec 9` and uses it for `Payload.id`. When comparing fields, the
linker treats `VlId` and `u9` as the same type. A returned struct supplies
the output fields in declaration order. The clock and reset are separate
from the public data pins.

When several modules declare the same extern, their checked interfaces must
agree. Lean retains the aliases used by every declaration. The alphabetically
first fully qualified declaration determines pin order and type spelling.
For example, with `left::delay` and `right::delay`, a pin can use
`XLS.left.Tag` while a specification uses `XLS.right.Tag`, regardless of
import order.

In the typed extern interface, a checked BX `bool` is a Lean `Bool`.
Use `true` and `false` in place of `1` and `0` for those fields.
Numeric `u1` and `s1` fields remain `BitVec 1`, as do imported DSLX
fields whose checked type records only a one-bit width. All of these
fields use `BitVec 1` on the raw pins.

`Interface.Input` and `Interface.Output` use the source types. A property
on the underlying pins can use `Interface.Raw.Input` and
`Interface.Raw.Output` instead. For example, given a property
`RawSpec.Holds` on raw traces, define the typed property as follows.

```lean
def Spec.Holds (run : (Nat → Interface.Input) → Nat → Interface.Output) : Prop :=
  RawSpec.Holds (Interface.onRaw run)
```

`onRaw` decodes each raw input and encodes the corresponding result.
`Interface.decode_encodeInput`, `Interface.encode_decodeInput` and the
matching output lemmas prove both directions of the conversion.

## Check a BX extern block against a Lean specification

In the [delay example](examples/block_contract), the contract declares
`extern block delay(clk, rst, x: u8, y: u8) -> u8;`. The owner supplies
[Spec.lean](examples/block_contract/spec/Spec.lean) before choosing the
registers or the caller.

```lean
def Spec.Holds (run : (Nat → Interface.Input) → Nat → Interface.Output) : Prop :=
  ∀ xs, (run xs 0).out = 0 ∧ ∀ t, (run xs (t + 1)).out = (xs t).x
```

The first output after reset is zero. Each later output is the previous
`x`, for every input stream. The [implementation](examples/block_contract/delay.ir)
lists the `y` port first, calls a helper to select `x`, and stores one byte.
The [alternative](examples/block_contract/pair.bx) stores a pair of bytes.
Both can use the same specification.

The [driver commands](../xlsynth-driver/README.md#bx-verify-ir-checks-a-child-independently-of-its-callers)
compile the owner's specification with the public interface before adding
the hardware model. `HW.lean` models the selected block and reachable
helpers. `Binding.lean` connects data by pin name. Starting with arbitrary
registers and data, it applies one rising edge with synchronous active-high
reset, ignores that edge's outputs, then holds reset low. Time zero is the
first observation after that edge.

```lean
def Target.Satisfies : Prop :=
  ∀ (q : XlsBlock.State) (resetData : Interface.Input),
    Spec.Holds (Binding.run q resetData)
```

The implementation author supplies [Proof.lean](examples/block_contract/proof/Proof.lean)
with `theorem Proof.satisfies : Target.Satisfies`. The checker replays the
proof against this generated target and rejects unapproved axioms. Review
the specification itself, since the theorem establishes only what it asks.
Run trusted Lean sources, as elaboration and native evaluation can execute
code. The model currently requires a leaf block and rejects assertions
and array operations marked `assumed_in_bounds`.

The proof can be reused when a parent changes. In
[`caller.bx`](examples/block_contract/caller.bx), `delay(y, x)` puts the
parent's `y` on the child's `x` pin. The optional link check establishes
that the selected caller uses the child with the verified interface.
A property about which parent input should be delayed needs a separate
proof about the parent.

## GateFn interface and graph contract

Inputs and outputs are flattened in port-list order, then least-significant bit
first within each port. The bundle retains every port name and width, including
zero-width ports, so Rust evaluation results can be regrouped into the original
`Vec<IrBits>` interface.

The exporter accepts arbitrary node storage order and literal nodes at arbitrary
indices. It requires:

- All references to be in bounds and the complete graph to be acyclic.
- Every input bit to bind a unique, non-negated `AigNode::Input`.
- Every stored input node to be bound by the `GateFn` interface.

Input bindings determine input identity; the name and bit-index metadata on an
input node do not affect evaluation. Invalid graphs return `LeanError` values.

## Evaluate through Lean

Use the actual `bin/lean` executable from a Lean distribution:

```rust
use xlsynth_ir_value::IrBits;
use xlsynth_lean::LeanEvaluator;

let evaluator = LeanEvaluator::new("/path/to/lean/bin/lean")?;
let input_cases = vec![
    vec![IrBits::make_ubits(8, 42)?],
    vec![IrBits::make_ubits(8, 255)?],
];
let output_cases = evaluator.eval_gate_fn_batch(&graph, &input_cases)?;
```

`LeanEvaluator` invokes the selected `lean` executable directly.
`LeanEvaluator::new` materializes and compiles the support modules once in a
temporary directory. Each batch compiles the generated circuit module, then
runs a small wrapper that imports the circuit and the shared evaluation helper.
The evaluator also offers `eval_gate_fn` for a single case and
`eval_circuit_batch` for an already exported bundle.

Input port counts and widths are checked before invoking Lean. The response is
checked for the expected number of cases, bit values, and output widths. Values
use arbitrary-width `IrBits`; they are not limited to 64 bits.

Calls wait for Lean to finish. Process failures return captured Lean diagnostics
without printing from the library.

### Evaluation protocol

The generated Lean entry point passes its imported circuit to the shared
evaluation helper and receives request/response paths. Requests use JSON
containing LSB-first bit strings:

```json
{"cases":["0101","1111"]}
```

Responses use the same bit ordering:

```json
{"outputs":["01","10"]}
```

An empty string represents a zero-width vector. Lean computes and returns these
values; it does not generate a theorem for each test vector.

## Writing Lean proofs

Prove the exact requested obligation. Preserve its assumptions, quantifiers
and the semantics of its definitions. Never use `sorry`, `admit`, invented
axioms or changes that weaken the obligation or bypass verification.

Prefer proofs that introduce no additional assumptions about compiled
computations. Avoid `native_decide`, `decide +native`, `bv_decide` and
equivalent tactics or helpers that introduce native axioms. If no practical
alternative works, explain why and identify the native checks introduced by
the proof separately from those inherited from the target.

For example, compare `#print axioms Target.Equivalent` and
`#print axioms UserProof.equivalent` in a scratch module that imports
`UserProof`. This reveals additional axioms introduced by the proof,
including through imported helpers.

Run the project's authoritative checker against the original obligation
and report its result. For xlsynth equivalence proofs, use `g8r-lean-check`,
`ir-fn-lean-check` or the corresponding library API. Confirm that the
verifier successfully replayed every native check before claiming success.

If the proof or verification is incomplete, state what remains.

## Check an equivalence proof

Prepare a target from two `GateFn` graphs, then run a supplied proof:

```rust
use std::path::{Path, PathBuf};
use xlsynth_lean::{LeanProofSources, prepare_equivalence_target, run_equivalence_proof};

prepare_equivalence_target(&lhs, &rhs)?.write_to(Path::new("prepared"))?;
let sources = LeanProofSources {
    root: PathBuf::from("proof"),
    body: PathBuf::from("proof/Body.lean"),
    modules: vec![PathBuf::from("proof/Helpers/Partition.lean")],
};
let output = run_equivalence_proof(
    Path::new("/path/to/lean/bin/lean"),
    Path::new("prepared"),
    &sources,
    Path::new("work"),
)?;
```

The input and output interfaces must have the same port names and widths in the
same order. Interface mismatches return structured `LeanError` variants before
Lean is invoked. The generated `Target.lean` embeds `Lhs.aag` and `Rhs.aag`
through the shared AAG loader, defines `Generated.Lhs.circuit` and
`Generated.Rhs.circuit`, and defines `Target.Equivalent` for that pair. Its meaning
is equality of the complete output vectors for every shared input vector:

```lean
def Circuit.Equivalent (lhs rhs : Circuit inputCount outputCount) : Prop :=
  ∀ inputs, lhs.denote inputs = rhs.denote inputs
```

The proof file contains a complete Lean term for `Target.Equivalent`, including
`by` when using tactics. For example, if both sides embed identical AAG
contents, the circuits agree by definition.

```lean
by
  intro inputs
  rfl
```

The runner generates `UserProof.lean` with `import Target`, imports for every
supplied helper module, and the declaration
`theorem UserProof.equivalent : Target.Equivalent := (...)`. The body is placed
verbatim inside those parentheses, preserving its whitespace and literals. A
direct term such as `Helpers.Proof.equivalent` is also accepted. The body is a
term fragment rather than a standalone Lean module, so it does not contain
top-level imports or a theorem declaration.

The prepared directory contains the companion support sources, `Lhs.aag`,
`Rhs.aag`, `Target.lean`, and `Check.lean`. It can be retained
as a build artifact or inspected while developing the proof. `Check.lean`
shows the expected root declaration for manual use.

The runner requires an empty work directory. It copies the fixed prepared
artifacts and generates `UserProof.lean` at the work root. Helper modules keep
their paths relative to `LeanProofSources.root`; every supplied file
must be under that root. The generated wrapper imports helpers in the supplied
order, and Lean's `--src-deps` mode determines their compilation order. The
selected installation must include its Lean sources.
Generated module roots and colliding paths are rejected. Before processing
the proof, the driver saves the compiled target and its generated dependencies.
A separate verifier loads those originals alongside the compiled proof modules.
It looks up `UserProof.equivalent` and `Target.Equivalent` by their internal
names so user syntax cannot change the verifier's interpretation of the goal.

The runner invokes Lean directly and does not manage Lake projects. Lean's
default solver lookup finds the bundled CaDiCaL beside the Lean executable.
The caller chooses the proof tactics.

`check_equivalence_proof` remains a convenience API for a single proof body; it
prepares and checks the target in a temporary directory.

A successful `LeanProofOutput` includes the
[audit result](#equivalence-proof-audit), `lean_version` and the captured `stdout` and
`stderr` from successful compilation steps. A `LeanProofFailure` retains the
underlying `LeanError`, the Lean version if its query succeeded, and diagnostics
from completed compilation steps and the failed process.

## Equivalence proof audit

For both gate and IR proofs, the verifier replays proof declarations through
Lean's kernel. The generated wrapper must still name the original
`Target.Equivalent` as its type. A user-supplied IR theorem can spell out
the same goal in any definitionally equal form. The verifier follows dependencies
through helpers and generated definitions. A reachable `sorry` fails the
audit. An unused declaration containing one does not affect it.

The verifier allows `propext`, `Classical.choice` and `Quot.sound`. By
default it also accepts an axiom asserting that a closed Boolean computation
is true. The verifier must independently rerun the computation and get
`true`. This replay trusts Lean's compiler. All other axioms fail.

Only IR offers a stricter mode that rejects native checks. Use
`--reject-native-checks` or
`run_ir_function_equivalence_proof_with_policy` with
`LeanIrAxiomPolicy::RejectNativeChecks`.

On success, `LeanProofOutput.native_checks_replayed` is `Some(n)`, where
`n` counts distinct native axioms across all dependencies. If there are
none, the result is `Some(0)`. Generated gate targets already use
`native_decide` to validate the AAG inputs. Even a proof by reflexivity
inherits those checks. Rerun older gate results that lack an audit.

The verifier trusts the input designs, translation and Lean toolchain.
Elaboration and native code run with the caller's permissions. Use a
separate sandbox for untrusted code and protect the verifier and toolchain.

## Lean semantics and conversion trust

`XlsynthLean.Aag.parse` parses and validates the ASCII AIGER resource before
constructing a stock `Std.Sat.AIG`. `Circuit.eval` evaluates each node once in
topological order. The Lean theorem `Circuit.eval_eq_denote` connects this
evaluator to the stock AIG semantics.

The Rust g8r reader, `GateFn` exporter, and the parser's interpretation of
ASCII AIGER are part of the conversion trust boundary. Differential fuzzing
checks this conversion and evaluation path over generated graphs and inputs;
it is not a formal proof of Rust-to-Lean correspondence.

## Generated ASCII AIGER graph

The `.aag` sidecar uses the canonical combinational subset of ASCII AIGER. It
contains a header, input literals, output literals, and AND records. The
exporter assigns input nodes first, followed by AND nodes in topological order.
Each AND refers to earlier nodes, preserving graph sharing. Source literals map
to AIGER's constant references. The exporter includes all source AND nodes,
including unused nodes.

The Lean parser accepts this emitted subset: consecutive variable numbers,
single-space separators, LF line endings, and no latches, symbols, comments, or
extensions.

The generated Lean module embeds the sidecar and constructs its fixed-width
circuit with `XlsynthLean.Aag.parse`, using `native_decide` to establish that
parsing and validation succeeded. Compile the generated module after each bundle
update so `include_str` reads the current `.aag` contents. Proof modules can
then import the module and use its `circuit` directly. Native g8r files remain
the stored source artifacts.

## Word-level IR functions

The [function benchmarks](examples/ir_scale/README.md) measure the time to
build and run a generated model and the time to check a proof about it.

`export_ir_function(&package, top, &module_name)` exports a PIR package entry
as a `LeanFunction`. Its `write_to` method writes one model file, which imports
the project's `XlsynthLean.IR` module. The generated `eval` accepts arguments
in XLS signature order. `bits[N]` becomes `BitVec N`, arrays become `Vector α n`, and tuples
become right-nested products ending in `Unit`. For example, a two-field
tuple value is `(a, b, ())`. `evalPacked` packs the first argument at the
low end. Within a tuple its last field is least significant, and within an
array its first element is least significant. Every array dimension in the
selected function and its callees must have positive length.

Generated functions call `BitVec.add`, `BitVec.sub`, `BitVec.and`,
`BitVec.or` and `BitVec.xor` directly. This saves Lean work on large
models. After regeneration a proof that rewrites `+` or uses a
`simp only` rule for `-` can stop matching. Add `BitVec.add_eq` and
`BitVec.sub_eq` to the simplification rules to restore the usual
notation. For a repeated rewrite it can be cheaper to give the library
lemma the exact type used by the model.

```lean
private theorem sub_as_add {w : Nat} (x y : BitVec w) :
    BitVec.sub x y = BitVec.add x (-y) := BitVec.sub_eq_add_neg x y
```

Now `simp only [sub_as_add, BitVec.neg_neg]` can simplify subtraction
of a negated word in one pass. A proof that rewrites addition as a
function should match `@BitVec.add w` instead of `HAdd.hAdd`.

After regeneration, an indexed, priority or one-hot select with more than
32 choices can use balanced `Array.append` calls or `List.toArray`, even
in a short function. A rewrite that matches one array literal such as
`#[a, b, ...]` can stop matching. Use `xls_open` to locate the lookup.
If it refers to generated `xls_cases_*` definitions, inspect those to
recover the order and repetitions of the case wires. Where possible,
prove which value the index or mask selects without depending on how
the table was built.

The exporter supports pure arithmetic (including mixed-width signed and
unsigned multiply), bitwise operations, comparisons, shifts, reductions,
slices and updates, extensions, encoding/decoding, ordinary, priority and
one-hot selects, gates, tuples, arrays, `invoke`, and fixed-array `map`.
PIR extension operations use the existing desugaring pass. Loop, token,
event, block, and partial-product (`smulp`, `umulp`) operations are outside
the supported function fragment. Array reads clamp, slices repeat the final
element, and out-of-range writes preserve the array. As in concrete PIR
evaluation, `assumed_in_bounds` leaves these rules unchanged.

Use `LeanEvaluator::eval_ir_function_batch(&function, &argument_lists)` to
compile the generated module using the evaluator's prepared support library. A runner
imports that module and evaluates all argument lists in one request, returning
one typed `IrValue` per case. `LeanEvaluator::eval_ir_functions` accepts a slice of
`LeanFunctionInputs { function, input_cases }` and runs all functions in one
Lean invocation. Each function has its own namespace and may have a different
signature. Results follow function order, then input order.

## Word-level equivalence proofs

`prepare_ir_function_equivalence_target` takes two PIR packages and their optional entrypoint
names. Its bundle contains independently generated `Generated.Lhs.eval` and
`Generated.Rhs.eval` definitions. `Target.Equivalent` quantifies over their
positional XLS arguments and equates the complete return values. Both parameter
and result types must match, including array lengths, tuple nesting and bit widths.
Parameter names may differ. For nullary functions the target is equality of the results.

Proof preparation calls `export_ir_function` for each side. Execution and
proof use the same executable Lean model. For large XLS functions, the
exporter splits the calculation into smaller typed definitions. Each
definition accepts the inputs it needs and returns values used later.
Groups that match exactly can reuse a definition. Groups that differ
only in scalar literals can also share a definition. For example, if
three groups use `(5, 9)`, `(17, 9)` and `(5, 9)`, the first constant
becomes an argument. The second stays fixed at 9. Both uses of the
first pair refer to the same application of the shared definition.
Each numeral enters `BitVec.ofNat` at its original width.

Groups with scalar literals and the same wiring can also take bit
reversal, negation or bitwise complement as an argument. For example,
one group can reverse a word and add 5 while another complements the
word and adds 17. If an operator sequence already repeats, the exporter
keeps those operators in the shared definition. This avoids passing
the same functions at every use.

After regeneration, proofs that name a group or rewrite a specific
literal or operator in its body may need to change. Use `xls_open` to see the
actual values, or `xls_congr` with an equality of the operators that
holds for any value of those operands.

For short functions that would pass many intermediate
values between definitions, the exporter keeps those values local. It can
group the local bindings into several Lean elaboration steps within the
same definition. In a long chain, the exporter can put several consecutive
word operations in one expression when each intermediate has just one use.
For example, an addition followed by subtraction can become
`BitVec.sub y (BitVec.add x y)`. Different groups can also reuse the
same short expression, passing their own two operands to it. `xls_open`
and `sliceCalls` expose those operations at each use. An operation inside
another expression has no local binding of its own. `xls_congr` can rewrite
operators inside the shared expression.

A pure function might compute thousands of words before using any of
them. The exporter can interleave those calculations with their consumers
if doing so keeps the number of live intermediate values within a single
group's usual width. For example, a running sum can consume each word
as soon as it is computed. This avoids passing a large product of saved
words between definitions. Calls and other observable operations keep
their existing order.

A checked proof establishes a property of the generated Lean function.
Applying that result to the original XLS implementation relies on the
Rust exporter connecting the groups correctly. For example, swapping two
wires of the same width could produce a function that typechecks but
computes the wrong answer.

When updating the exporter, regenerate prepared targets and rebuild their
imports together. Existing proofs may need changes, particularly if they
depend on generated names or the order of local `let` bindings. Compatibility
with previously generated targets is not guaranteed.

To inspect one fully applied, named XLS function, import
`XlsynthLean.IRDecompose` and select the application with Lean's `conv`
tactic. If the right side of an equality is `Generated.Rhs.eval x y`, write

```lean
  conv =>
    rhs
    xls_open
```

`xls_open` exposes the function's groups as local `let` bindings, following
each application with its actual arguments. Calls to other XLS functions
remain folded. Lean checks that the exposed expression is definitionally
equal to the selected application. The command may close the goal on its own.

If the next step would substitute all the local values, do that while
opening the function.

```lean
  conv => lhs; xls_open zeta
```

For example, a body `let t := helper x; t + t` becomes
`helper x + helper x`. The call to `helper` stays folded. This also
substitutes explicit lets inside the arguments. Local definitions in
the surrounding proof stay folded.

The order matters for large functions. Running `zeta` after `xls_open`
leaves an intermediate step through the full chain of lets. Lean can
exceed its recursion limit checking that step. `xls_open zeta` lets
Lean check the change directly. Use plain `xls_open` when the names
or the shared intermediate values help with the proof.

When two functions differ by the same rewrite throughout a large graph,
import `XlsynthLean.IRProof` and give `xls_congr` an equality between the
operators themselves. For example, suppose one function uses addition and
the other subtracts the negated second operand.

```lean
private theorem subtract_neg :
    @BitVec.add 32 = (fun x y => BitVec.sub x (-y)) := by
  funext x y
  simp only [BitVec.add_eq, BitVec.sub_eq, BitVec.sub_eq_add_neg, BitVec.neg_neg]

theorem equivalent : Target.Equivalent := by
  intro x y
  xls_congr subtract_neg
```

This proves equality of the entire result, including any returned array.
The tactic treats the left function as a function of the operator and
applies Lean's `congrArg` once. It follows aliases and generated groups
but leaves calls to other XLS functions and the arguments of the stage
alone. The operator must occur exactly as written on the left of the
law. After substitution, the tactic opens the groups and their reducible
pair types on both sides. This lets Lean compare the same wiring even
when the two models give its types different names. The comparison uses
reducible definitions. It can reject a valid equality if, for example,
swapping the operands also changes the order of the inputs to a group.
Use `calc` with named intermediate functions if other rewrites are needed.
Lean checks the proof as usual.

Use `xls_cut` when a proof can proceed from a helper's contract without
opening its implementation.

See [Writing Lean proofs](#writing-lean-proofs) for guidance on choosing tactics.

Supply a Lean module and its theorem name using `LeanIrProofSources`, then call
`run_ir_function_equivalence_proof`. For example, when the left graph computes
a four-bit sum through a callee and the right graph adds its operands in reverse
order, `Adder.lean` can prove the target directly:

```lean
import Target

theorem Adder.equivalent : Target.Equivalent := by
  intro a b
  change a + b = b + a
  exact BitVec.add_comm a b
```

Select `Adder.equivalent` with `--proof-theorem` in the driver or `proof_theorem`
in the Bazel rule. Supply your project's helper modules as additional
sources. The driver generates a wrapper that imports `Adder` and references the
selected theorem by its qualified name. The final verifier uses the original
compiled target to check the theorem, its defining module, and the wrapper's
reference to it. See the [equivalence proof audit](#equivalence-proof-audit)
for allowed assumptions and the IR option to reject native checks.

By default the checker compiles `Generated.Lhs` and then `Generated.Rhs`.
To build both at once, pass `--model-jobs 2` to `ir-fn-lean-check` or call
`run_ir_function_equivalence_proof_with_options` with
`LeanIrProofOptions.model_compilation` set to `LeanIrModelCompilation::Parallel`.
The models must be independent, as they are in the generated bundle. Each
Lean process gets `-j2`. Allow four CPU cores for the two builds and enough
memory to build both models at once. If memory is tight, keep the default. The
checker builds the shared IR module first, waits for both models, and compiles
`Target.lean` only if both succeed. It reports diagnostics for Lhs first
and includes those for Rhs only if Lhs succeeds. The axiom policy applies
in either mode.

An addition proof that imports only `Target` skips both tactic builds.
If the proof or any declared helper imports `XlsynthLean.IRProof`, the
checker builds that module. Importing `XlsynthLean.IRDecompose` builds
both. The checker builds them separately from bundled sources and a copy
of the original compiled IR module. It saves the results for independent
verification before compiling the proof.

Both sources remain in the work directory. A later client importing a
previously unused tactic must compile it and its dependencies first, or
add the import to the proof and rerun the checker. Keep tactic imports
out of the generated models and `Target.lean`. Those modules now compile
before the tactics.

Vector packing combines ranges of elements, with index zero in the low
bits as before. Proofs that relied on reducing `Packed.pack` directly to
a fold may need to import `XlsynthLean.IRProof` and use
`rw [XlsynthLean.IR.pack_vector_eq_foldr]`.

Import `XlsynthLean.IRProof` for selector and shift lemmas and the
`ir_bv_normalize` tactic, which introduces hypotheses and rewrites common
XLS operations. Using `bv_decide` on remaining goals adds native checks
for the solver's certificates.

### Using the tactic library

In an `ir-fn-lean-check` proof, import the library alongside the generated
target. For example, when both exports implement the same passthrough function
with two inputs, the entire proof can be

```lean
import Target
import XlsynthTactics

theorem passthrough_eq : Target.Equivalent := by
  intro unused values
  xls_kernel_rfl
```

One import gives you `xls_kernel_rfl`, `xls_project_bit` and the existing
IR tactics `xls_unfold`, `ir_bv_normalize` and `xls_cut`. In a standalone
Lean project, import `XlsynthTactics.KernelRfl` or
`XlsynthTactics.ProjectBit` individually to skip the IR library.

The installed checker supplies the library offline. List only your own
helpers as proof sources. The checker follows imports and replays the
proof modules against the fixed target. If you previously copied a tactic
into your project, remove the copy. A conflicting copy is an error.

For `g8r-lean-check`, the proof body is a term. Put the import in a helper
listed with `--proof-source`. The generated wrapper imports that helper.

For an ordinary Lean project, add the [Lake package](lean/lakefile.toml) to
your `lakefile.toml`. Replace the revision below with the commit used to
build your driver and use the matching [Lean version](lean/lean-toolchain).

```toml
[[require]]
name = "xlsynth_tactics"
git = { url = "https://github.com/xlsynth/xlsynth-crate.git", subDir = "xlsynth-lean/lean" }
rev = "<commit>"
```

For a local checkout, replace `git` and `rev` with
`path = "../xlsynth-crate/xlsynth-lean/lean"`.
Run `lake update` and `lake build`. The package supplies the tactics.
The `Target` module in the example comes from the exported proof target.

To publish another tactic, add its Lean module under
[`XlsynthTactics/`](lean/XlsynthTactics) and import it from
[`XlsynthTactics.lean`](lean/XlsynthTactics.lean). Cargo packages the
directory automatically.

### Checking a large equality by reduction

Try `xls_kernel_rfl` when `rfl` is slow on two large circuit expressions that
compute the same term by unfolding definitions. It asks the kernel to compare
the two sides directly, then supplies a reflexivity proof. It requires an
equality with no unresolved metavariables. If the kernel finds a mismatch,
the tactic reports it so `first` can try another tactic. The comparison
itself can be expensive.

```lean
import XlsynthTactics.KernelRfl

example (a b : BitVec 8) (h : a = b) : a = b := by
  first | xls_kernel_rfl | exact h
```

The [examples](tests/fixtures/KernelRflExamples.lean) include the passthrough
proof and cases where the tactic leaves the goal for another tactic.

After regenerating a model,
`theorem model_eq : New.eval = Old.eval := rfl` can hit the recursion
limit. Lean can check the equality and still exceed the limit while
registering the theorem for `dsimp`. Try `:= by rfl` first. If the
comparison itself hits the recursion limit, try
`:= by xls_kernel_rfl`.

Both tactic forms skip the registration. If `dsimp only [model_eq]`
stops rewriting a goal like `P New.eval` in a client proof, use
`rw [model_eq]` to get `P Old.eval`.

### Following a single bit through a packed word

Use `xls_project_bit` when the left side of an equality reads one bit at a
known position. It follows that bit through concatenation, slicing, resizing
and bitwise OR. For example, the first bit above a three-bit tag comes from
bit zero of the payload, whatever computed the payload.

```lean
import XlsynthTactics.ProjectBit

example (payload : BitVec 5) (tag : BitVec 3) :
    (payload ++ tag).getLsbD 3 = payload.getLsbD 0 := by
  xls_project_bit
```

Widths, indices and slice offsets on the selected path must reduce to numbers.
The tactic can leave other operations as symbolic source bits. It checks the
proof against the goal immediately. If the result needs a hypothesis or more
simplification, use `first` to try another tactic on failure.

See the [examples](tests/fixtures/ProjectBitExamples.lean) for a whole-word proof and
a fallback that uses a hypothesis.

Generated models and `Target` no longer bring in all of `Std` through
`XlsynthLean.IR`. If a client uses names it used to get this way, add
`import Std` or import the individual modules that define those names.

`IRProof` and `IRDecompose` import only the Lean modules they use.
The `bv_decide` tactic remains available. If your proof uses its elaborator
API, add `import Lean.Elab.Tactic.BVDecide`. For other missing names,
import the module that defines them. For example, add
`import Lean.Elab.Tactic.Conv` for `Lean.Elab.Tactic.Conv.getLhs`.
The checker uses the helpers bundled with the driver. Regenerate the
target with that driver to use the same helpers in your editor.

### Factoring a proof at helper calls

Import `XlsynthLean.IRDecompose` to prove a contract for a helper once and
use it throughout an exported function. In this example the left implementation
calls a conditional tuple swap twice.

```lean
xls_cut (Generated.Lhs.eval p x y) at exchange using exchange_spec as routed expect 2
```

The tactic introduces `routed0` and `routed1` for the two tuple results.
`routed0_spec` specializes the theorem at the first call's actual arguments.
`routed1_spec` describes the second call with `routed0` as its incoming pair.
All uses of a shared result refer to the same variable. A premise in the
original theorem remains a premise in the specialized fact. The caller can
finish the resulting goal with ordinary Lean tactics or apply another
`xls_cut` to a different helper on the same stage or the other side.

The stage must be fully applied. The contract takes the helper's operands in
order and states a proposition about its result, which can be a bit vector,
tuple, or array. The optional `expect` checks the number of reachable direct
calls. Without `as`, result names start with `cut`. To compose multiple levels
of the call graph, prove a stage contract
and use it in its caller. `xls_unfold helper` simplifies using the named
definition. To inspect the helper's groups, select its fully applied call
with `conv` and run `xls_open`.

Lean metaprograms that used `exportedNodes` or the declaration names in
`CallSlice.downstream` can inspect local expressions inside a callback. For example,
`XlsynthLean.IR.sliceCalls stage helper fun s => pure s.calls.size`
counts reachable direct calls to the helper. In the callback, `s.output`
is the stage result, `s.bindings` are its local lets, and each site in `s.calls` pairs a local
result with its typed application. `s.downstream` lists other reachable
bindings that depend on a selected result, including calls to other helpers.
Use these expressions in the callback's local context, or close an expression with
`mkLetFVars s.bindings` before returning it. Calls follow binding order.

For a large stage, use
`XlsynthLean.IR.sliceCalls (expandChains := false) stage helper fun s => pure s.calls.size`
to count direct calls to another XLS function. Like `xls_cut`, this can
leave an entire chain of arithmetic in one binding or in the output.
For example, after a helper call followed by 65 additions, the slice can
contain the call and just one downstream binding.

Use the default expansion to search for a nested operator. For example,
`BitVec.add (BitVec.sub x k) k` has just one binding, headed by addition.
Querying `BitVec.sub` gives no site in `s.calls` for that subtraction.
This callback finds it and skips unused bindings.

```lean
XlsynthLean.IR.sliceCalls stage ``BitVec.sub fun s => do
  let hasSub := fun (e : Lean.Expr) => (e.find? (·.isAppOfArity ``BitVec.sub 3)).isSome
  if hasSub s.output then return true
  for binding in s.reachable do
    if hasSub (← binding.fvarId!.getDecl).value then return true
  return false
```

When migrating a proof that distinguishes independent calls by number, check
which arguments correspond to each numbered hypothesis.
The routing example applies distinct contracts on the two sides of an
equivalence. [Routing proof](tests/fixtures/decomposition/RouteProof.lean)

## Validation

Run the Rust-only tests with

```sh
cargo test -p xlsynth-lean
```

To also run the AIG, XLS IR and block trace evaluation and proof tests, enable `lean-tests`
and set `XLSYNTH_LEAN` to the executable from the [pinned toolchain](lean/lean-toolchain).

```sh
XLSYNTH_LEAN=/path/to/lean/bin/lean \
  cargo test -p xlsynth-lean --features lean-tests
```

With the same `XLSYNTH_LEAN` setting, run the CLI proof tests with
`cargo test -p xlsynth-driver --features lean-tests --test g8r_lean_test`.

The block tests check BX field order across a BX constructor and a separately compiled DSLX selector.

Ubuntu 24.04 CI runs this suite with the official Linux x86-64 Lean release.
When updating `lean/lean-toolchain`, update the [release checksum](../scripts/lean_linux_x64.sha256) to match.

The differential fuzz target generates bounded graphs, permutes their node
storage, and compares Lean output batches with `PreparedGateSim`:

```sh
XLSYNTH_LEAN=/path/to/lean/bin/lean \
  cargo fuzz run --fuzz-dir xlsynth-lean/fuzz \
    --features external-lean --sanitizer none fuzz_gate_fn_lean_eval \
    -- -max_total_time=300
```

For a stateful block, `LeanEvaluator::eval_block_trace` takes an initial register
state and one input vector per clock. Each result contains the outputs observed
on that clock, the register values carried into the next clock, and assertion
results keyed by instance path and source check. Ports and local registers use
declaration order. Descendant registers follow in instance order, recursively.
Each value has its declared XLS type, including
arrays, tuples, and bit vectors of any supported width (even `bits[0]`).

To compare generated block traces against the PIR interpreter, run:

```sh
XLSYNTH_LEAN=/path/to/lean/bin/lean \
  cargo fuzz run --fuzz-dir xlsynth-lean/fuzz \
    --features external-lean --sanitizer none fuzz_block_lean_eval \
    -- -max_total_time=300
```

See the repository's `FUZZ.md` for fuzz target coverage and failure diagnostics.
