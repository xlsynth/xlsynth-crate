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
| Result buffer | Always a `ptr` | A `ptr` only for separate memory results |
| Scratch | Always a `ptr` | A `ptr` for local temporaries or a callee that takes scratch |
| Execution context | Always a `ptr` | A `ptr` for local events or a callee that takes a context |
| Next state | A `ptr` for a stateful block | Same |
| Event base | An `i32` for a retained block with block events in its subtree | Same |
| **Native return** | None | Zero, one or two scalar values |

For `bits[N]` inputs with `1 <= N <= 64`, direct calls use the smallest
fitting `i8`, `i16`, `i32` or `i64` carrier. A zero-bit input uses an
`i8` zero. Other inputs use addresses, even for small tuples.

For a stateful block, the last input is the address of packed current
state. A child uses the same byte offset in the current and next-state
buffers.

A direct function can return one scalar of 1–64 bits. A direct block can
return one or two such fields, including any write-conflict controls.
A block with no result fields needs neither a return value nor a result
pointer. All other direct results use the buffer, including a function's
tuple result. A zero-sized result buffer may use a null pointer.

## Choosing the convention

Public entry points, foreign functions, map and counted-loop bodies, and
bodies with more than 64 inputs (including packed state) use pointer tables.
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
top(inputs: ptr, result: ptr, scratch: ptr, context: ptr, next: ptr) -> void
forward(x: i8, context: ptr) -> i8
child(x: i8, current: ptr, context: ptr, next: ptr, event_base: i32) -> i8
```

- `top` is a stateful top-level block. It writes outputs into
  `result` and register updates into `next`.
- [`forward`](../src/call_abi/tests.rs) takes a one-bit input and calls a
  function containing a cover. It forwards the context even though it has
  no event sites of its own.
- `child` is a retained stateful block with a local cover and one eight-bit
  output. Two instances can share this code while receiving different
  state pointers and event bases.

The [CallAbi descriptor](../src/call_abi.rs) records the selected argument
order, native layouts and result placement for both conventions.
`CallAbi::signature` declares the function. The caller uses
`emit_pointer_table_call` or `emit_direct_call` to assemble its arguments.
`EntryBuffers::bind` and `CallAbi::bind_parameter` read those same locations
at the callee’s entry.

## Mutable array arguments

A pure callee can identify one whole-array argument as the storage for
its updated result. The planner checks layout, aliases and final readers
on each schedule. A retained block with a single array output can use the
same convention. The direct ABI uses one writable pointer in that argument
position and omits the separate result pointer. When the caller cannot
transfer ownership it initializes the destination from its borrowed input.

Public entry points keep the input pointer table and result address.
Only `run_native_in_place` opts into exact aliasing for the identified
parameter. Partial overlap is never supported.

An eligible array register occupies a stable region owned by the
continuation. The corresponding field in both packed state buffers holds
its address. Reads in settle and writes in commit resolve that address
through the same field. Each retained instance has its own region.

For example, a register `(words, read_data)` can use one stable tuple
address. The descriptor pairs the register argument with its next-state
slot and array field 0. The JIT stores the old read result into field 1
before updating an element of field 0. Register snapshots retain the
original type and ordering. A field that moves to another position, a
tuple with overlapping sibling moves, or an updated array observed by
another user can require separate storage.
