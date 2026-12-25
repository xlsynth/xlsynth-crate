# Native calling conventions

Each compiled PIR body has one native signature. The compiler plans callees
before their callers so each caller knows which arguments to pass and
where to find each result.

## Argument order

Read the table from top to bottom, omitting optional arguments that the
callee does not need. `ptr` is a native pointer. A pointer-table call always
includes the first four arguments, even when a buffer is unused.

| Slot, in order | Pointer table | Direct |
| --- | --- | --- |
| Inputs | One `ptr` to a table of input addresses | One argument per input, in parameter order |
| Outputs | A table of output addresses for top-level blocks, a single result pointer otherwise | A `ptr` only for separate memory results |
| Scratch | Always a `ptr` | A `ptr` for local temporaries or a callee that takes scratch |
| Execution context | Always a `ptr` | A `ptr` for local events or a callee that takes a context |
| Current state | A `ptr` for ordinary registers | Same |
| Next state | A `ptr` for ordinary registers on tick or commit | Same |
| In-place state | A `ptr` for registers updated in place | Same |
| Event base | An `i32` for a retained block with block events in its subtree | Same |
| **Native return** | None | Zero, one or two scalar values |

For `bits[N]` inputs with `1 <= N <= 64`, direct calls use the smallest
fitting `i8`, `i16`, `i32` or `i64` carrier. A zero-bit input uses an
`i8` zero. Other inputs use addresses, even for small tuples.

For a block, only data ports appear in the input pointer table. The register
layout includes the block's own registers and its retained children.
Each child has the same byte offset in current and next state and an
independent offset in in-place state. Omit a state argument entirely
when its layout is empty. Settle reads both kinds of state and omits
the next-state argument.

A direct function can return one scalar of 1–64 bits. A direct block can
return one or two such fields, including any write-conflict controls.
A block with no result fields needs neither a return value nor a result
pointer. All other direct results use the buffer, including a function's
tuple result. A zero-sized result buffer may use a null pointer.

## Choosing the convention

Public entry points, foreign functions, map and counted-loop bodies, and
bodies with more than 64 data inputs use pointer tables.
An ordinary invoke of a map body uses that same signature. Other internal
invokes, including calls to eligible retained blocks, use direct calls.
A direct caller of a pointer-table callee forwards both scratch and context.

The execution context records assertion and assumption failures.
Ordinary functions have fixed event IDs shared by all
callers. Block events use instance-specific slots. The root's base is a
compile-time constant. For each child that needs a base, the caller passes
`parent_base + child_offset`. A block whose only events come from ordinary
functions needs the context alone for event reporting.

## Examples

These signatures show native argument order. Both direct examples assume
the callee and its descendants need no scratch.

```text
top(inputs: ptr, outputs: ptr, scratch: ptr, context: ptr, current: ptr, next: ptr) -> void
forward(x: i8, context: ptr) -> i8
child(x: i8, context: ptr, in_place: ptr, event_base: i32) -> i8
```

- `top` is a stateful top-level block. It writes each port through
  `outputs[i]` and register updates into `next`.
- [`forward`](../src/call_abi/tests.rs) takes a one-bit input and calls a
  function containing a cover. It forwards the context even though it has
  no event sites of its own.
- `child` has only in-place registers, a local cover and one eight-bit
  output. Two instances share this code and receive different in-place
  state pointers and event bases.

The [CallAbi descriptor](../src/call_abi.rs) records the selected argument
order, native layouts and result placement for both conventions.
`CallAbi::signature` declares the function. The caller uses
`emit_pointer_table_call` or `emit_direct_call` to assemble its arguments.
`EntryBuffers::bind` and `CallAbi::bind_input` read those same locations
at the callee’s entry.

## Logical inputs and outputs

`CallAbi::inputs` and `CallAbi::outputs` each describe one logical value per
entry. Each entry records its role, native layout and location.
`CallAbi::arguments` separately lists the physical parameters in native order.

| Logical role | Location |
| --- | --- |
| `FunctionArgument(i)` or `InputPort(i)` | `InputTableEntry(j)`, `NativeScalar(j)` or `NativePointer(j)` |
| `Register(i)` | Byte offset within current state or in-place state |
| `FunctionResult` | One native return value, an output buffer or an input updated in place |
| `OutputPort(i)` | An output table entry, native return value, packed field or input updated in place |
| `WriteConflictControl(i)` | An output table entry, native return value or packed field |
| `NextRegister(i)` | Byte offset within next state or `InPlace(j)` |

Port numbers use declaration order and register numbers use snapshot order.
A control index refers to the original register-write sample. A native
argument index counts parameters and a native return index counts return
values. `InPlace(j)` names a logical input. For a block with two input
ports, the first register is input 2, so its in-place update pairs
`NextRegister(0)` with `InPlace(2)`. Settle only reads register inputs.

## Block entry points

The first two native arguments are `*const *const u8` for inputs and
`*const *mut u8` for outputs, including on stateless blocks. Each output
port gets one address. Private one-byte write-conflict controls follow the
ports. Tick, settle and commit share these indices even when a phase writes
only some entries. The compiler can compact a retained child's results
independently of the original port numbers.

Each destination must be writable, correctly aligned and disjoint from
the other buffers. Continuations build both output tables once and swap
them with the backing storage when publishing outputs. The ordinary API
uses packed port storage. `NativeBlock` binds the fields of its Rust output
record by name, so field order and padding can differ. The conflict
controls are stored separately from both records.

A function has one logical result even for a tuple. Public function entry
points still take a single `*mut u8` for that result. An internal block
that needs a result buffer uses the packed layout expected by PIR tuple
projections.

## Mutable array arguments

A pure callee can identify one whole-array argument as the storage for
its updated result. The planner checks layout, aliases and final readers
on each schedule. A retained block with a single array output can use the
same convention. The direct ABI uses one writable pointer in that argument
position and omits the separate result pointer. When the caller cannot
transfer ownership it initializes the destination from its borrowed input.

Pointer-table calls keep their explicit destinations. The write
analysis records the eligible input in `Writes::reusable_input`. The
caller can pass that input's address as the output pointer when the
old value is no longer needed.

For a public entry point, `PirFunctionCompiler::in_place_parameter()`
exposes this index. `FunctionContinuation` automatically reuses that
input. With caller-owned storage, `run_native_in_place` uses the same
address for both roles and borrowed calls can supply a separate output
buffer. Partial overlap is never supported.

A block continuation allocates each eligible register once in the in-place
buffer. Generated code uses the base pointer and a constant offset to
address the register. The ordinary buffers contain only register values.
Both layouts preserve the alignment and tail padding of child regions.

For example, a register `(words, read_data)` can use one stable tuple
address. The descriptor pairs the register argument with its next-state
slot and array field 0. The JIT stores the old read result into field 1
before updating an element of field 0. Register snapshots retain the
original type and ordering. A field that moves to another position, a
tuple with overlapping sibling moves, or an updated array observed by
another user can require separate storage.
