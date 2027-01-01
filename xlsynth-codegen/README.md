# `xlsynth-codegen`

`xlsynth-codegen` lowers existing XLS block IR into deterministic, synthesizable
SystemVerilog. The backend preserves the source block's ports, combinational
behavior, register boundaries, reset and load-enable behavior, block hierarchy,
and supported foreign-function instantiations.

## Rust API

Parse a package with `xlsynth-pir`, inline function calls in the selected
block hierarchy, and emit SystemVerilog:

```rust
use xlsynth_codegen::{BlockCodegenOptions, emit_system_verilog, inline_invokes_for_codegen};
use xlsynth_pir::ir_parser::Parser;

let source = r#"package public_example

top block identity(data: bits[8], result: bits[8]) {
  data: bits[8] = input_port(name=data, id=1)
  result: () = output_port(data, name=result, id=2)
}
"#;

let options = BlockCodegenOptions::default();
let package = Parser::new(source).parse_package().unwrap();
let package = inline_invokes_for_codegen(package, options.top.as_deref()).unwrap();
let generated = emit_system_verilog(&package, &options).unwrap();
assert!(generated.system_verilog.contains("module identity("));
assert!(generated.system_verilog.contains("assign result = data;"));
```

The `block2sv` subcommand in `xlsynth-driver` exposes the same backend on the
command line:

```sh
cargo run -p xlsynth-driver -- block2sv /path/to/public_block.ir
cargo run -p xlsynth-driver -- block2sv --layout pipeline /path/to/public_block.ir
```

## Keeping simulation and production RTL aligned

Keep differences between the RTL we test and the RTL we ship to a minimum.
A branch such as `` `ifdef SIMULATION `` can hide a bug by changing the logic
or wiring that a test exercises. Even a simulation-only rename can let a test
pass while `block2sv` rejects the same design. Use the same emitter and
identifier rules for both paths.

Given the same prepared package and options, an assertion-free hierarchy
must produce byte-for-byte identical SystemVerilog in both paths. Keep
instrumentation observational. For example, a private wire can expose an
assertion predicate without changing a module's ports or driving the design.

Keep any differences in input preparation or options narrow and document
why the simulator needs them. For example, `bx-test` keeps array bounds
checks so randomized inputs can exercise indices that production RTL
assumes are in range.

For a simulator that can sample internal signals, pass the result of
`xlsynth_pir::block_inline::extract_modeled_block_hierarchy` to
`prepare_block_for_simulation`. This expands helper calls, substitutes
behavioral models and prepares tuple feedback for packed RTL ports.
If independent fields on opposite sides of a packed port cause an apparent
cycle, PIR can inline the entire hierarchy. This fallback requires child
resets to connect directly to parent inputs and share one reset domain.

Then call `emit_system_verilog_for_simulation`. Its `modules` map uses IR
block names, including when `module_name` overrides the top. Each entry
maps nonzero-width registers to their RTL names and pairs each assertion
node with its private predicate wire in block node order. Use each module's
`instance_names` to build the RTL path to a specific copy, such as
`left.stage.q`. Probes carry raw predicates even with `emit_asserts: false`,
so the simulator can apply reset and unknown-value rules at the sampling edge.

## DSLX type bridges

`xlsynth_codegen::sv_bridge_builder::SvBridgeBuilder` emits SystemVerilog enums,
structs, aliases, and constants through `xlsynth::dslx_bridge`. DSLX evaluation
still uses XLS, but each evaluated value is copied into native PIR storage at
the callback boundary. Literal formatting and aggregate value traversal use
`xlsynth_pir::IrValue` and `IrBits`.

The `dslx2sv-types` driver command uses this builder. Enum naming and packed
struct field ordering policies are exported from the same module.

## Supported block features

- Scalar XLS arithmetic, comparisons, shifts, reductions, selectors, partial
  products, and bit-manipulation operations.
- Packed tuples, arrays, nested aggregates, indexing, updates, and array
  slices with XLS-compatible boundary behavior.
- Synchronous and asynchronous active-high or active-low resets, load enables,
  state feedback, and optional register-generation templates.
- Transitive block hierarchy and existing foreign-function instantiations.
- A declared inout net supports any number of child pin connections and one local
  driver, emitted as `assign pad = oe ? drive : 'z;`. A private net gets one
  module-local wire. Public and child inouts accept whole nets of the same PIR type
  or full-width connections made from bit-vector selects and MSB-first concats.
  A public port carries an optional `sv_type`. If one contiguous public port
  range covers the whole net exactly once, the emitter uses that port or slice
  directly. Otherwise it declares one local wire and connects each public range
  to it with a bidirectional Verilog `tran`. Child connections, local reads, and
  local drivers all use the same wire or port range. The emitted RTL
  preserves four-state resolution across aliases. Synthesis support depends on the tool. See the
  [shared bus](tests/goldens/block2sv/hierarchy/shared_inout.golden.ir),
  [sliced child](tests/goldens/block2sv/hierarchy/sliced_child.golden.ir), and
  [private request/reply](tests/goldens/block2sv/hierarchy/private_request_reply.golden.ir) examples.
- Width-specific automatic SystemVerilog helpers for mixed-width multiplication,
  partial products, and division/modulo, using original-width operands.
- Priority selects lowered to compact `unique casez` helpers with disjoint
  patterns; encoders built from one OR expression per output bit.
- One-hot priority encoders lowered to width- and direction-specialized
  `unique casez` functions, with an explicit all-zero sentinel arm. Repeated
  operations reuse the same helper; zero-width inputs fold to the sentinel.
  The fallback is unknown for unmatched four-state inputs; the lowering
  preserves two-state XLS behavior, not ternary-chain X/Z propagation.
- Leading-zero counts, priority encoders, and left normalization lowered into
  shared `casez` helper functions with explicit priority patterns. Normalization
  selects static slices and concatenations, with an optional leading-zero count.
- Reset-aware assertions, coverage, and fully formatted trace operations.
- Source port ordering, optional SystemVerilog port types, deterministic
  naming, module-name overrides, and configurable expression inlining.

`Layout::None`, the default, emits the source block in dependency order and
supports arbitrary legal register feedback. Ports, temporaries, registers,
and helper-function signals and return types use explicit `logic` declarations.
Helpers retain function-name assignments and `casez` for compatibility with
Yosys's built-in SystemVerilog frontend. Leading/trailing-bit classification,
normalization, and priority selection use `unique casez` with patterns that are
disjoint for two-state inputs and an explicit default arm.
Module signal declarations
precede statements in flat layout; pipeline layout groups declarations before
the statements within each stage, retaining the register sections.
`Layout::Pipeline` reconstructs
feed-forward pipeline stages from the existing registers and adds stage and
register comments without changing their timing. Pipeline layout requires
consistent stage dependencies and rejects register feedback. A selected top
or instantiated child with an inout port or net requires `Layout::None`, including
a block containing only a public pin on its own net or a private net used only by a child pin.
Literals and pure constant-only expressions can be shared across stages without
extra registers. They are emitted before their earliest consumer and are not
required to have the same stage number as every consuming register write.
Inputs, register reads, and instance outputs retain their cycle dependencies.

Expression materialization separates mandatory lowering constraints from
readability heuristics. Arithmetic width boundaries, packed arrays, and operand
roles requiring a named reference are mandatory. In particular, nonzero-width
array-update indices compared against a `genvar` use explicitly sized `logic`
signals so the comparison cannot widen the index's computation. Ports and
register reads already provide such signals; zero-width indices are always zero.
Explicit node names, multiple uses, and `max_inline_depth` provide additional
readability boundaries. `separate_lines` forces assignments throughout; increasing
the inline-depth limit never disables mandatory materialization.
Dynamic slices and slice updates use width-specialized functions with typed
arguments and results, explicit padding/truncation, and out-of-range guards.
Guards are omitted when the index width proves the start is always in range.
Carry results are assigned at their declared widths; static slices and tuple
projections use named sources for direct part-selects. This keeps shrinking casts
out of surrounding expressions where tool-specific width inference could alter
concatenation positions. Extended-adder terms also use named sources when
resizing requires part-selects.

Block construction and SystemVerilog emission both check for combinational
cycles through ordinary instance ports. If a bus appears to feed back through
an instance, the checker traces static wiring to distinguish independent bit
ranges from a loop. This preserves the hierarchy. Consumers that need a
whole-node schedule can explicitly [legalize the wiring](../xlsynth-driver/README.md#block-legalize).

Inout reads and drives end the traversal at the resolved net.
Register-delimited feedback remains valid, and independently timed child
outputs are analyzed separately. Each emitted register must have exactly
one `register_read` and one `register_write`; multiple write nodes are rejected
instead of silently dropping an update.

`instantiation u(block=model, kind=behavioral_extern_block)` emits an instance of
the external SystemVerilog module `model`. Set `module_name=external_rtl` to target a
different module. The package block `model` supplies the named ports and the
dependencies used for cycle checks.
The child clock connects to the parent clock, and reset is connected as an
ordinary named input. Use `Layout::None` for designs that instantiate an external
block. Models reached only through external instances are omitted from the
generated SystemVerilog.

An `opaque_extern_block` uses a required `module_name=` and an inline typed
`ports=` map. It emits named associations in the declared port order. The
emitter checks wrapper wiring and treats the external RTL as a dependency
boundary. Flat layout supports both external block kinds.

Both kinds accept `parameters={WIDTH:"42"}` to emit the named SystemVerilog
override `#(.WIDTH(42))`. The decoded value is a parameter expression. Use
the behavioral model or opaque port interface for the chosen configuration.

Use `input_casts={mode:"pkg::mode_t"}` on either external block kind to emit
`.mode(pkg::mode_t'(signal))` when `mode` is connected to `signal`.

The `block2sv` CLI inlines ordinary calls throughout the selected hierarchy,
including behavioral models. It unrolls `counted_for` loops and expands `map`
operations in emitted modules. By default, the `block2sv` CLI has no cap on
additional IR nodes. Set `--max-rtl-expansion-nodes` to bound expansion across
emitted modules and their nested calls. Vastly runs in `bx-test` and the Rust
preparation APIs default to 16,777,216 additional nodes. Vastly runs include
behavioral models and charge each expanded instance to the budget.
The same flag overrides the `bx-test` limit. Rust callers can pass a node count to
`inline_invokes_for_codegen_with_limit` or `flatten_block_for_codegen_with_limit`.
The inliner separately limits the source positions copied from nested calls.
Inlining preserves register boundaries and copies assertions, coverage, and
traces from helpers. Use an explicit external instantiation for a function
marked `#[ffi_proto]`.

The top module name, its ports (including the clock), and external module
interfaces must be valid SystemVerilog identifiers. Codegen gives internal
modules, child ports and instances legal names when needed. For example,
an instance named `output` becomes `output_`. If a port and an instance
share a name, the port keeps it and the instance gets a suffix such as
`__1`. Omitted zero-width ports leave their names available.

Assertion and coverage labels are fixed names within each module. Codegen
legalizes dotted assertion paths introduced by inlining. Other invalid or
conflicting labels produce an error. Generated signals avoid reserved names,
and disabled assertions reserve no names. Identifiers introduced inside raw
foreign-function or register templates remain the template author's
responsibility.

Dynamic array indexing clamps out-of-bounds indices by default. Set
`assumed_in_bounds=true` on an index node to omit the guard for a proven-safe
access. Guards are also omitted when the index bit width cannot represent an
out-of-bounds value, independently for each indexed dimension. Set
`array_index_bounds_checking` to `false` to request stock-XLS-compatible
unchecked indexing. Array slices retain their defined clamping semantics in
either configuration.

For constant indices, an array update assigns the replacement directly and
copies the unchanged ranges on either side. This also applies to constants
exposed by unrolling `counted_for`. Each indexed dimension adds at most two
range assignments, even for packed subarrays and tuple elements. An out-of-bounds
update leaves the entire array unchanged. Dynamic updates and multi-element
array slices use SystemVerilog generate loops.
Loop variables use short names such as `__i0` and `__i1`, reused across sibling
loops; labels use `gen__<signal>_<dimension>`. Collision suffixes prevent
shadowing module signals.
Ports, intermediates, and registers retain array dimensions as descending packed
ranges: `bits[8][3][2]` becomes `logic [1:0][2:0][7:0]`. Element zero occupies the
least-significant element-sized region, preserving the bit layout of flat
connections. Tuples remain flat packed vectors, including tuple leaves of arrays;
zero-bit values are omitted. Explicit `sv_type` port overrides are preserved,
with shaped internal views for custom-typed array inputs. Nested dynamic reads
use named subarrays between dimensions for simulator portability. Bounds
checking, reset/enable behavior, and pipeline timing are independent of this
representation.

## Validation

`emit_asserts` (default: `true`) controls emission of assert operations already
present in the input block. It does not infer new invariants or disable coverage
and trace statements.

The default invoke tests use Vastly to evaluate the generated RTL.
Semantic tests selected with `iverilog-tests` require iverilog and vvp. Generated RTL
is compiled once per design and simulated against the independent PIR block
interpreter, with exact four-state output comparisons and cycle-by-cycle
register checks. Testbench interfaces come from IR, not an SV parser.
The separate `yosys-tests` suite checks consumption of generated SystemVerilog,
combinational outputs with Yosys `eval`, and focused synthesis equivalence
without Liberty files or a PDK. Random-block fuzzing also checks the
Yosys/ABC → mapped netlist → netlist evaluator path
against PIR expectations. These mapping checks require `XLSYNTH_YOSYS_PATH`
and `XLSYNTH_LIBERTY_FILES`, a comma-separated list of standard-cell Liberty
files. Include flip-flop cells for sequential mapping. The same files supply
cell definitions to Yosys/ABC and our netlist evaluator.

Shared compilation, syntax checks, and finite simulations live in
`xlsynth-test-helpers::iverilog::IcarusToolchain`; the persistent vector/cycle
protocol lives in `xlsynth-test-helpers::rtl_sim`. Both use
`xlsynth::external_tool` for bounded execution and process cleanup.
Yosys execution, batched combinational evaluation, and Liberty-backed mapping live in
`xlsynth-g8r::netlist::yosys`. The codegen adapters retain only IR interfaces,
testbench construction, and semantic comparisons.

The golden corpus and its in-process runner live in this crate. Fixtures use
typed `OPTIONS` metadata and exact `EXPECT-SV` / `EXPECT-ERROR` comments; tests
call `emit_system_verilog` directly. No codegen or driver binary is needed.
See [the fixture format](tests/goldens/block2sv/README.md).

Run the backend/golden tests and the small driver CLI-boundary suite with:

```sh
cargo test -p xlsynth-codegen
cargo test -p xlsynth-driver --test block2sv_cli

# Explicitly select direct RTL simulation and Yosys consumption/proof checks.
cargo test -p xlsynth-codegen --features iverilog-tests,yosys-tests
```

Regenerate native fixture expectations without external EDA tools:

```sh
XLSYNTH_UPDATE_GOLDEN=1 cargo test -p xlsynth-codegen \
  --test block2sv_goldens block2sv_golden_fixtures -- --exact
```

The remaining standalone `.sv` snapshots use the same update variable in
the Icarus suite. To update both kinds and run their semantic checks:

```sh
XLSYNTH_UPDATE_GOLDEN=1 cargo test -p xlsynth-codegen --features iverilog-tests
```

Review the diff after regeneration.

Both features are off by default. Without them, external-tool tests are not
selected; when selected, missing or broken tools fail the tests. Icarus uses
`XLSYNTH_IVERILOG_PATH` / `XLSYNTH_VVP_PATH`, falling back to `PATH`. Yosys tests
use `XLSYNTH_YOSYS_PATH`, falling back to `PATH`; they require recent
SystemVerilog support (CI pins OSS CAD Suite 2026-08-29). Runtime library APIs
remain available without these test-selection features.

CI runs the library-free Yosys smoke/proof tests and builds the mapping fuzz
targets, but does not run technology mapping. For mapping campaigns, supply a
compatible Liberty set such as ASAP7 7.5-track RVT slow-corner NLDM. This is runtime configuration;
it adds no PDK-specific Cargo feature. See the
[Liberty configuration](fuzz/FUZZ.md#liberty-configuration) for setup and a
preflight command. No LEF, GDS, or other physical-design collateral is needed
for these checks.

The standalone coverage-guided test suite in `fuzz/` exercises determinism,
scalar and aggregate semantics, sequential behavior, hierarchy, foreign
instantiations, Yosys/ABC mapping, and bounded
formal equivalence. See [`fuzz/FUZZ.md`](fuzz/FUZZ.md) for required external
tool configuration and individual target descriptions.
