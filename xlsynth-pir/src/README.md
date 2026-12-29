# XLS IR parameter and node reference conventions

This crate treats parameters as ordinary nodes so that algorithms which only
understand `NodeRef` indices can work without a special case.

## Parameter nodes

- Every parsed function begins with a sentinel node at index `0` whose payload
  is `Nil`.
- `NodePayload::Param` identifies parameter nodes. Each node owns its name,
  type, and textual `id=`; there is no separate parameter record or ID type.
- `Fn.params: Vec<NodeRef>` specifies signature order. The parser and builder
  initially place parameters after the sentinel, but consumers must follow the
  references: signature order is independent of node storage order and textual
  IDs. `Fn::param_nodes()` borrows nodes in signature order.
- Parameter nodes have no operands and act as leaves in dependency walks.
  Computation nodes refer to them using ordinary `NodeRef` operands.
- Reordering or compacting a graph must remap `Fn.params` along with operands
  and the return reference. `compact_and_toposort_in_place` does this together.

## Returning parameters without extra work

- Most IR text does **not** include explicit `param(...)` instructions because
  the implicit nodes described above already make parameters addressable.
- When a function wants to return a parameter directly—without adding an
  `identity` node—the IR can emit `ret name: ty = param(name=name, id=...)` as
  its entire body. Parsing reuses the signature's parameter node: the return
  reference and signature reference point to the same node.
- The `returning_parameter_uses_explicit_param_node` test in `ir.rs`
  demonstrates this round-trip with no duplicate parameter allocation.

For more detail, consult the tests referenced above—they are a concise,
executable reference for the invariants described here.

## Function builder

`xlsynth_pir::FnBuilder` constructs `ir::Fn` objects. Create it with a function
name, add all parameters using owned `ir::Type` values, then add operations using
cheap, copyable `BValue` handles.
Literal nodes take `IrValue`s. Every operation returns a `Result`,
checks its operands immediately, and rejects handles from other builders.
Failed operations do not poison the builder or consume node IDs.

Body nodes have deterministic generated names; `set_name` can assign a unique
identifier. `build(return_value)` consumes the builder and verifies the
function. `build_package(return_value, package_name)` additionally wraps it in a
one-function package with that function marked as top. The returned structures
can be interpreted, compiled by Cranelift, rewritten, or serialized directly.
For an existing package, use `build_into_package(return_value, &mut package)`;
it rebases IDs to avoid collisions, rejects duplicate member names, and leaves
the package's top selection unchanged. Parameters retain their signature order
and node indices, but their textual IDs change together with the other nodes.
ID allocation includes every function and block node, including block input and
output ports. Checked rebasing updates the completed function in place, without
cloning its nodes.

`invoke(&callee, &arguments)` accepts an existing function's signature.
`counted_for(init, trip_count, stride, &body, &invariants)` checks the loop body's
induction width, carry type, and invariant types before adding the node. Calls
require package-aware finalization: `build_in_package(return_value, &package)`
returns an insertion-ready function, or `build_into_package` appends it. Callees
must already exist in a valid package and match their supplied signatures;
forward references and recursive calls are rejected. Failed finalization leaves
the package unchanged. Standalone `build` remains appropriate for functions
without calls.

The default `umul` and `smul` operations preserve their equal-width operands'
width. Use `umul_with_width` or `smul_with_width` for an explicit result width.
`clz` and `ctz` return the count
in the input width and lower to ordinary XLS-compatible nodes. Typed empty
arrays are represented by literals.

The function surface includes partial-product multiplies, n-ary bitwise
operations, token ordering with `after_all`, assertions, traces, and coverage
events. The `ext_*` methods explicitly construct PIR extension operations;
`NaryAddTerm`, `NaryAddOptions`, and `NormalizeLeftOptions` provide typed
configuration for the larger extension signatures. Desugar extensions before
passing their IR to upstream XLS tools. Block registers, ports, instantiations,
and proc construction are outside this function builder's scope.

## Block builder

`xlsynth_pir::BlockBuilder` constructs `ir::Block` directly. It shares the
checked arithmetic, aggregate, selection, effect, extension, `invoke`, and
`counted_for` operations of `FnBuilder`. Its `BValue` handles are scoped to the
builder; values cannot be mixed between function and block builders.

```rust
use xlsynth_pir::{BlockBuilder, RegisterWriteOptions, ir::Type};

let mut builder = BlockBuilder::new("accumulator");
builder.clock_port("clk")?;
let input = builder.input_port("data", Type::Bits(32))?;
let state = builder.register("state", Type::Bits(32), None)?;
let current = builder.register_read(state)?;
let next = builder.add(current, input)?;
builder.register_write(state, next, RegisterWriteOptions::default())?;
builder.output_port("result", current)?;
let block = builder.build()?;
```

Inputs and outputs may be interleaved with ordinary operations. Port declaration
order is preserved; output ports return unit-valued sink handles, while clocks
allocate no graph node. `set_name` changes a port's node alias without changing
its external name. `set_port_sv_type` sets or clears its SystemVerilog annotation.
Blocks may have zero outputs, multiple outputs, or aggregate-valued ports.

`register` returns a builder-scoped `BRegister`; `register_read` reuses its one
read node. A finished register needs a clock, a read, and at least one write.
Reset values must match the register type; use `set_reset(input, ResetBehavior)`
to declare the block reset and supply a one-bit reset in `RegisterWriteOptions`.
Multiple writes require load enables and the same reset operand; mutually
exclusive enables remain the caller's responsibility.

`instantiate(name, &child_block)`, `instantiate_extern(name, &function)`, and
`instantiate_extern_block(name, &model, module_name)` return scoped
`BInstantiation` handles. `instantiation_input` connects each named input once,
and `instantiation_output` caches a typed output handle. Foreign-function tuple
components use names such as `arg.0` and `return.0`. Codegen uses the referenced
function's Verilog FFI template.

A behavioral external block uses a model defined earlier in the package.
`instantiation u(block=model, kind=behavioral_extern_block)` emits an instance of
the external SystemVerilog module `model`. Set `module_name=external_rtl` to
target a different module. The model supplies the port names, types, and
behavior used for evaluation. Instances of the same RTL module with the
same override map use the same behavioral model within a package.

Both kinds accept named SystemVerilog parameter overrides. For example,
`parameters={WIDTH:"42"}` emits `.WIDTH(42)`. The PIR strings contain
SystemVerilog expression text. A string override such as `LABEL:"\"fast\""`
emits `.LABEL("fast")`. Choose a behavioral model or inline interface that matches
the elaborated configuration. An omitted map and an empty map
are equivalent. Behavioral consistency is checked by module name and the
exact map of decoded expression text.

The Rust builder accepts overrides through
`instantiate_extern_block_with_parameters` and
`instantiate_opaque_extern_block_with_parameters`.

Both kinds accept `input_casts={mode:"pkg::mode_t"}` to cast a named input
connection in the generated SystemVerilog. The port must be a nonzero-width
data input. Its PIR type is used for connection checking and behavioral
evaluation. Specify a simple or package-qualified typedef name and supply the
compatible typedef with the external RTL. Use
`BlockBuilder::set_instantiation_input_cast` from Rust.

An opaque external instance declares its interface inline. Its RTL module
name and port map are required. Use `ports={}` for a module with zero ports.

```text
instantiation u(
  module_name=vendor_peripheral,
  ports={clk:clock, data:input bits[8], result:output bits[8], pad:inout bits[1]},
  kind=opaque_extern_block
)
```

Use `instantiate_opaque_extern_block(name, module_name, ports)` in the Rust
builder. Bind named inputs, outputs, and inouts just as for an ordinary block.
An optional clock pin connects to the parent clock. Reset uses a named input
binding. Supply the SystemVerilog implementation separately for either external
block kind and use the PIR parser to read these instantiations.

Package finalization uses behavioral models to check combinational dependencies
and treats foreign-function and opaque instances as leaf boundaries. Evaluation,
flattening, and proof preparation report an error when the selected hierarchy
reaches an opaque instance.

`build()` verifies a standalone block. `build_package(package_name)` additionally
marks it as top in a one-block package. Calls and instances that reference package
members require `build_in_package(&package)` or `build_into_package(&mut package)`.
Their supplied signatures must match existing package members. Finalization rebases all node
IDs, including ports, and leaves the existing top selection unchanged. Rejected
operations do not consume IDs or reserve names; failed package insertion leaves
the package unchanged.

## Blocks and shared graphs

`ir::Fn` and `ir::Block` are separate owners of an `ir::NodeGraph`. Functions
add a parameter signature and return reference; blocks add an ordered port
interface, reset descriptor, registers, and instantiations. Shared graph
operations use `NodeGraph` or `PackageMember::graph()` / `graph_mut()`.

Block input and output ports are real nodes. An output port has type `()` and
references its driving value; `Block::port_type` returns the external port type.
Clock declarations live only in the ordered interface. Blocks have no synthetic
return tuple or function parameters. Use `Block::compact_and_toposort()` to
reorder a block while keeping its port and reset references synchronized.

When an algorithm needs a function, use an explicit conversion such as
`block2fn::combinational_block_to_fn`. Its inverse for logic replacement,
`replace_combinational_block_logic`, preserves the template's physical interface.

## Extension ops

PIR extension op syntax, semantics, desugaring, FFI-wrapper metadata and
lowering references are documented in [../docs/extensions.md](../docs/extensions.md).

## Native values and the libxls boundary

`xlsynth_pir::IrValue` and `xlsynth_pir::IrBits` are the native Rust representations
used by PIR literals, parsing, evaluation, rewriting, and the Cranelift value
adapter. `xlsynth-ir-value` defines these values and their structural types.
PIR reexports the value APIs at its crate root and the structural types through
`ir`, so its public signatures use those same types.

`IrBits` retains its exact width and stores canonical, least-significant-first
`u64` limbs, with one limb inline. Unused high bits are always zero. Arithmetic
has XLS bitvector semantics: addition/subtraction wrap at the operand width,
multiplication returns the sum of operand widths, and signed operations use
two's complement. General arithmetic uses Rust's `num-bigint`, not libxls.

`IrValue` represents bits, tokens, tuples, and homogeneous arrays. Aggregate
children use shared immutable storage. The `IrValue::Array(IrArray)` payload
has private fields and read-only accessors, so arrays can only be constructed
through the checked constructors. `IrValue::make_array_typed` retains the
element type of an empty array; bare `[]` cannot be parsed without an element
type. Typed parsing and formatting of bits, tokens, tuples, and nonempty arrays
use XLS syntax.

Use `as_bits()` and `as_elements()` to inspect values without cloning their
storage; `to_bits()`, `get_element()`, and `get_elements()` return owned copies.
Native byte conversion (`to_le_bytes()` / `to_bytes()`) and value formatting
(`to_string_fmt()` / `to_string_fmt_no_prefix()`) are infallible. Parsing,
checked construction, type checks, and bounds checks still return errors.

```rust
use xlsynth_pir::{IrBits, IrValue};

let value = IrValue::parse_typed("(bits[129]:0x1, [bits[8]:2, bits[8]:3])")?;
let bits = IrBits::make_ubits(129, 7)?;
assert_eq!(bits.add(&bits).get_bit_count(), 129);
# Ok::<(), xlsynth_pir::ValueError>(())
```

The Cranelift compiler's `run_ir_values` adapter accepts native `IrValue`s and
packs them into its existing native ABI layout. It checks the value's full type,
including aggregate kind, before execution. Its scalar and packed-buffer entry
points remain available for callers that want to reuse buffers.

The libxls-backed wrappers are named `xlsynth::XlsIrValue` and
`xlsynth::XlsIrBits`. At an upstream interpreter, JIT, DSLX, or other libxls
boundary, use `libxls_bridge::{value_from_libxls, value_to_libxls, bits_from_libxls, bits_to_libxls}`. Inbound value conversion requires an
`ir::Type` and validates its shape and widths. Outbound conversion rejects typed
empty arrays, which the current libxls value constructor cannot represent.
Gate simulation, netlist literals, gate serialization, and Verilog simulation
adapters use native values and bits directly. Range-analysis results are copied
to native storage once, when they leave the XLS analysis API.

`xlsynth-pir` depends on libxls for upstream optimization and other XLS
integration. [`xlsynth-pir-opt`](../../xlsynth-pir-opt/README.md) provides
analyses, rewrites and the augmented optimizer. The driver supplies a gate
cost evaluator from [`xlsynth-g8r`](../../xlsynth-g8r/README.md).
Consumers that need only native values and `.irvals` parsing can depend directly
on `xlsynth-ir-value`.

### Native `.irvals` files

`parse_ir_values` and `parse_ir_values_file` read newline-delimited values into
native `IrValuesFile` records. Files contain either positional typed values or
named records such as `{y: bits[1]:0, x: bits[129]:0x1}`. Both parsing and
formatting use native `IrValue`s; no libxls value allocation is involved.

`IrValuesFile::into_positional_values` binds named records to the supplied
argument order and rejects duplicate, missing, or unknown names. It leaves
positional records unchanged; callers must still validate their types against
the function signature. `NamedIrValueSet::from_positional_tuple` performs the
reverse operation for corpus writers. Names with punctuation can be
JSON-quoted. Mixed record forms and blank lines are rejected by the shared
parser; callers that allow blank lines or comments can filter them first.

The `.irvals` API is defined in `xlsynth-ir-value` and reexported by PIR.
Consumers that invoke XLS convert the parsed native values at the C API boundary
with `libxls_bridge`.
