# Native calling conventions

Each compiled PIR body has one native signature. The compiler plans callees
before their callers so a caller knows which arguments to pass and whether
it must propagate a status.

## Argument order

Read the table from top to bottom, omitting optional arguments that the
callee does not need. `ptr` is a native pointer. A checked call always
includes the first four arguments, even when a buffer is unused.

| Slot, in order | Checked | Direct |
| --- | --- | --- |
| Inputs | One `ptr` to a table of input addresses | One argument per input, in parameter order |
| Result buffer | Always a `ptr` | A `ptr` only for results returned in memory |
| Scratch | Always a `ptr` | A `ptr` if this body or a descendant needs temporary storage |
| Execution context | Always a `ptr` | A `ptr` if this body or a descendant can report events |
| Next state | A `ptr` for a stateful block | Same |
| Event base | An `i32` for a retained block with block events in its subtree | Same |
| **Native return** | `i32` status (zero on success) | Zero, one or two scalar values, with no status |

For `bits[N]` inputs with `1 <= N <= 64`, direct calls use the smallest
fitting `i8`, `i16`, `i32` or `i64` carrier. A zero-bit input uses an
`i8` zero. Other inputs use addresses, even for small tuples.

For a stateful block, the last input is the address of packed current
state. If the root has a separate indexed RAM buffer, it
comes just before current state. A child uses the same byte offset in
the current and next-state buffers.

A direct function can return one scalar of 1–64 bits. A direct block can
return one or two such fields, including any write-conflict controls.
A block with no result fields needs neither a return value nor a result
pointer. All other direct results use the buffer, including a function's
tuple result. A zero-sized result buffer may use a null pointer.

## Choosing the convention

Public entry points, foreign functions, map and counted-loop bodies, and
bodies with more than 64 inputs (including packed state) use checked calls.
An ordinary invoke of a map body uses that same checked signature. A caller
that must check a callee's status also uses the checked convention. Other
internal invokes, including calls to retained blocks, use direct calls.

Assertion failures go through the execution context, separately from the
checked status. Ordinary functions have fixed event IDs shared by all
callers. Block events use instance-specific slots. The root's base is a
compile-time constant. For each child that needs a base, the caller passes
`parent_base + child_offset`. A block whose only events come from ordinary
functions needs the context alone for event reporting.

## Examples

These signatures show native argument order. Both direct examples assume
the callee and its descendants need no scratch.

```text
checked_top(inputs: ptr, result: ptr, scratch: ptr, context: ptr, next: ptr) -> i32
forward(x: i8, context: ptr) -> i8
child(x: i8, current: ptr, context: ptr, next: ptr, event_base: i32) -> i8
```

- `checked_top` is a stateful top-level block. It writes outputs into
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
`emit_checked_call` or `emit_direct_call` to assemble its arguments.
`EntryBuffers::bind` and `CallAbi::bind_parameter` read those same locations
at the callee’s entry.
