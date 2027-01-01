# Native calling conventions

Each compiled PIR body has one native signature. The compiler plans callees
before their callers so each caller knows which arguments to pass and
where to find each result. Before JIT or AOT lowering, `CallAbi::verify()`
walks the native signature in order and checks that each parameter, result
and register maps back to its logical binding. The check runs once per
compiled body and requires no additional work at call time.

## Argument order

Read the table from top to bottom, omitting optional arguments that the
callee does not need. `ptr` is a native pointer. A pointer-table call always
includes the first four arguments, even when a buffer is unused.

| Slot, in order | Pointer table | Direct |
| --- | --- | --- |
| Inputs | One `ptr` to a table of input addresses | One argument per input, in parameter order |
| Result buffer | Always a `ptr` | A `ptr` for memory results requiring a separate buffer |
| Scratch | Always a `ptr` | A `ptr` for local temporaries or a callee that takes scratch |
| Execution context | Always a `ptr` | A `ptr` for local events or a callee that takes a context |
| Next state | A `ptr` for a stateful block | Same |
| Event base | An `i32` for a retained block with block events in its subtree | Same |
| **Native return** | None | Zero, one or two scalar values |

For `bits[N]` inputs with `1 <= N <= 64`, direct calls use the smallest
fitting `i8`, `i16`, `i32` or `i64` carrier. A zero-bit input uses an
`i8` zero. Other inputs use addresses, even for small tuples.

For a stateful block, the last input is the address of packed current
state. An optional writable in-place register bank immediately precedes
current state in both calling conventions. Each retained instance uses
the same byte offset in the current and next-state buffers and an
independent offset in the in-place bank. An instance with only in-place
registers has zero-sized current and next buffers. The root binds committed
in-place storage for tick or a working copy for settle.

A direct function can return one scalar of 1–64 bits. A direct block can
return one or two such output ports.
A block with no result fields needs neither a return value nor a result
pointer. All other direct results use the buffer, including a function's
tuple result. A zero-sized result buffer may use a null pointer.

## In-place array results

A direct internal function or stateless block can return its single array
result by overwriting an array argument with the same layout. Its ABI uses
one `InPlaceBuffer` for the input and output. The callee schedules a
single-use chain of indexed updates or in-place calls after all reads of the
original array. A final select can leave the original array unchanged.

The caller supplies exclusive initialized storage. It can pass a scratch
array at its last read when no other argument aliases the array. Otherwise,
it copies the input into a separate scratch slot first. Public entries and
pointer-table calls keep separate input and output buffers.

## Choosing the convention

Public entry points, foreign functions, map and counted-loop bodies, and
bodies with more than 64 inputs (including packed state) use pointer tables.
An ordinary invoke of a map body uses that same signature. Other internal
invokes, including calls to eligible retained blocks, use direct calls.
A direct caller of a pointer-table callee forwards both scratch and context.

The execution context records assertion failures, assumption failures and
register write conflicts. A multi-writer register has one event slot per
instance. The slot identifies the register in snapshot order, and the
generated check supplies the two writer node IDs on failure. Conflict
checks require no additional call results.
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

## How the compiler represents a call

The [ABI types](../src/call_abi.rs) describe the same signature in two directions.

- `FunctionCallAbi` maps PIR parameters and a single result to native locations.
- `BlockCallAbi` maps ports in declaration order and registers in elaborated snapshot order. For an ordinary register, the mapping identifies the current bank, the next-state pointer and a common byte offset. An in-place register has one address for both reads and writes.
- `NativeCallAbi` lists each argument and return in native order, including its role, scalar carrier or buffer size and alignment. A packed bank also lists its registers and their byte offsets.

For example, `child` above reads input port 0 by value from argument 0.
It reads a register at an offset from argument 1 and writes its next value
at the same offset from argument 3. Output port 0 uses native return 0.
The inverse mapping identifies argument 2 as the execution context and
argument 4 as the event base.

The [entry and internal builders](../src/call_abi/plan.rs) construct both
directions together. Scratch offsets are relative to the start of a shared
allocation. Each signature describes the prefix allocated through that body
in callee-first order. The entry also accounts for any memoization storage.

[Cranelift lowering](../src/call_abi/lowering.rs) declares the native
signature, assembles calls, and binds parameters and stores using those
locations. JIT and AOT compilation use the same descriptors.

## Compiled objects

`CompiledFunction` and `CompiledBlock` each own a `CompiledCode` and the
entry's typed ABI. The code owns executable memory, read-only literals and
the event metadata shared by every invocation. The ABI owns the native
value layouts used to marshal inputs and results. Scratch requirements come
from its scratch argument, including any memoization space.

Compilation discards the callee plans and PIR graphs after emission. A
compiled block also keeps its port and register descriptions, snapshot
identity and diagnostic sites in `BlockMetadata`. Each continuation borrows
the compiled object and owns independent mutable execution state.
