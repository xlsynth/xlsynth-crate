# Compiled PIR blocks

`block::CompiledBlock::compile(&package, top)` accepts a parsed or built PIR
package. The compiler schedules a PIR operation graph directly for the top
and each retained definition. Instances share the compiled code and keep
independent registers. Output ports, next-state writes and observable
effects are independent scheduling roots. Aggregate results can be built
directly in their first destination. Ordinary register updates use separate
current and next banks. Each compiled block performs eligible indexed writes
in place after sampling its old state. The interpreter keeps its cycle function.

The compiler inlines blocks with up to eight operations, or up to 128 at
a single static call site. This estimate excludes wiring, literals and
tuple packing. When whole calls would introduce a dependency cycle, the
compiler expands the calls in the cyclic components and retries. Register
types and output types do not affect the policy. Blocks containing
assertions, covers or traces follow the same rules. A caller that already
flattened the package, including the BX test runner, uses one block graph.

Before forming maps, the JIT simplifies the entry graph and its callees
and removes dead operations. It rewrites fixed shifts and slices in
potential map bodies so packing fields with shifts and ORs can become a
concat that the bit-sliced backend supports. The compiler groups independent
calls in the entry graph for both functions and blocks.

After forming maps, the JIT unrolls each eligible static counted loop
with at most 65,536 iterations. Each iteration becomes a call with a
literal induction value. Larger loops remain intact for runtime execution.
Effectful loops keep their original execution and event sites. Bodies
already eligible for bit-sliced map kernels retain their PIR so scalar
rewrites cannot undo batch selection.

Functions are optimized in callee-first order. After inlining selected calls,
the JIT repeats constant folding, arithmetic and wiring simplification,
common subexpression elimination, bitwise simplification and dead-code
elimination until the graph stops changing. It then sizes the optimized
body for inlining into its callers. Inlining itself runs once per body.
Foreign functions and eventful callees stay out of line.

Constant logical shifts become slices with zero padding, and arithmetic
right shifts become sign extensions of slices. Slices of concatenations
reuse whole fields and clip only the ends. AND, OR and XOR can combine
concatenations and zero extensions with different field boundaries. The
optimizer sweeps the ranges occupied by data, skipping zero padding.
For values up to 64 bits it splits bitwise operations only when the
contributing fields can be reused without extra slices.

The same wiring pass replaces chains of fixed-position bit-slice updates
with a concat of the surviving fields. Later updates win on overlaps and
gaps retain the original bits. For both new and existing concats it joins
adjacent slices of the same source and matching bitwise operations on
aligned slices. This runs before map formation as well as during local
simplification.

The local simplifier recognizes leading- and trailing-zero counts and
highest-set-bit indices, projects selected tuples and eliminates redundant
select conditions.
It replaces single-use chains of constant-index writes covering a whole
array with an array constructor. Later writes to the same index win.
Partial writes retain the original array. The JIT can merge identical
calls, maps and counted loops or remove unused ones when the callee and
its descendants are known to be free of observable effects.

The JIT then narrows wide additions, subtractions and products. It tracks
which low bits are needed across all results and checks signed or unsigned
bounds where the full result matters. Narrowing must save at least one
64-bit word. Local simplification cleans up the new slices and extensions
before the compiler sizes each body for its callers.

The normal inlining limits are 64 operations for shared functions and 128
for single-use functions, with a separate bound on operand lists. This
policy preserves retained iteration bodies and large leaves eligible for
result caching. A call with a literal argument, including a constant loop
index, can inline up to 512 operations. The inliner applies this limit
independently at each call site.

The same local passes run on standalone functions and block graphs. Block
scheduling retains output, register-write and event roots. CLIF capture
uses the JIT pipeline. AOT compilation keeps its original call graph.

During Cranelift lowering, scalar values have zero bits above their PIR
width. This lets bitwise AND, OR, XOR and concat omit a final mask. A
one-bit selector can serve directly as the condition for a two-way select.
Wide concats assemble each 64-bit word before storing it. Signed and
unsigned products up to 128 bits use native instructions. Larger products
use an allocation-free runtime loop over 64-bit words that stops at the
requested width.

Use `initial_state(RegisterInit::AllZeros)`, seeded `Random`, or `Supplied`
register values to start. Pass the state and one `IrValue` per data input to
`step`. The `inputs()`, `outputs()`, and `registers()` slices describe the
order and exact types. The result contains the outputs sampled before the edge
and the register state for the following edge. Clone a state to fork a run.

A reset pin must be supplied on each clock. An active synchronous reset takes
priority over enables for the registers wired to it. Otherwise a register
holds its old value or takes the value of its single enabled write. Two enabled
writes to the same register fail the clock. The value-based `step` API leaves the supplied
state available for retry on any failure. Traces and covers are collected
by default. Use `step_with_options` or `new_continuation_with_options` to change
optional observations. The PIR interpreter additionally supports node observers.

For repeated clocks, `new_continuation(init)` creates a `BlockContinuation`
that reuses input, register, result, and scratch buffers. Call `tick(&inputs)`
and read selected outputs using `output(index)`. To bind a caller's port order once, use
`bind_inputs(&names)` with `tick_bound` and `bind_output(name)` with
`read_output`. Bindings and snapshots belong to the compiled block that made
them. Output reads return owned values. Wide operations, materializing typed
outputs, and event collection can allocate.

For [generated BX bindings](../xlsynth-bx/README.md#driving-a-bx-block-from-rust),
`NativeBlock` wraps the same continuation. At construction it checks the
top-level port names and order, field offsets, bit widths and array lengths.
Nested IR tuples do not retain member names. Each `tick()` passes pointers to the
fields of `inputs` directly to the JIT, clearing only padding inside ports.
`outputs()?` borrows the sampled output record. Neither operation requires
converting the ports to `IrValue`.

Ordinary registers occupy two aligned buffers with identical layouts.
Each retained stateful child receives one pointer into the current buffer
and one into the next buffer, both at the same fixed byte offset. The JIT
evaluates synchronous resets, enables and holds in the child. The parent
only needs space for the output ports. Even a child with no connected
outputs runs to update its state.

Generated code checks for simultaneously enabled register writes outside
reset. On conflict, it records the register and the first two enabled
writers in the execution context. If several registers conflict on the
same edge, the first in snapshot order is reported. Assertion and
assumption failures take precedence. Masking assertions leaves conflict
checks enabled.

Recognized indexed writes use one mutable register bank. Each retained
instance receives a pointer to its own region of this bank. The compiler
captures borrowed operands and samples outputs before the first store in
each block. An array computed by a separate call and written to a parent
register can still require a whole-array copy. A tick updates the mutable
bank directly.
If the edge fails after executing code with in-place state, the continuation
requires `restore(&snapshot)` before it can run again. A rejected input
never invalidates state. Both `BlockContinuation` and `NativeBlock` support
`snapshot()` and `restore()`.

A select can guard an entire array update or choose between the new row
and the previous row at the same index. Both forms emit a conditional
store. A sequence of such updates preserves write order, even for repeated
indices. The compiler also recognizes arrays rebuilt from individually
enabled rows when each hold reads its original position in the register.
These updates can target nested tuple fields. For bit-slice updates to a
register wider than 64 bits, a narrow write only needs the addressed
words and any spill into the next word. Related writes read pre-edge
operands before modifying the destination in program order.

Internal PIR functions and retained blocks eligible for direct calls take
scalar inputs through 64 bits by value and wider or aggregate inputs by
address. An internal function returns a nonempty scalar through 64 bits
directly. A retained block returns up to two nonempty scalar ports
directly. A block without results needs no result buffer. Other result
shapes use a per-call buffer.
Direct calls pass scratch and execution context pointers when the body
or a descendant needs them.

Public entry points, map and counted-loop bodies, foreign functions, and
callees with more than 64 inputs (including packed state) take an input
pointer table and write their results to a buffer. A function used by both
a map and an ordinary invoke uses this signature for both calls. Its caller
can still take scalar arguments and return a scalar directly.

The native pointer-table ABI now returns void. Regenerate AOT objects and
their Rust bindings together when upgrading from the previous ABI. The
Rust interfaces still validate buffers and report execution events.

See [Native calling conventions](docs/internal_abi.md) for the argument order,
optional buffers, return values and example signatures.

## Event identity and ordering

A retained block receives a 32-bit base index when its subtree contains
block events. Each local event uses a fixed offset from this base. Each
child receives the base plus the offset of its own range. The compiler
resolves instance paths once when building the event table. Two instances
of the same block share code but have separate coverage counters and
qualified assertion labels. Traces keep their message and verbosity.

Ordinary functions use fixed event IDs. Their coverage counts accumulate
across all callers, map elements and loop iterations. A block that only
calls a tracing function needs the execution context alone.

Events in the same tick follow token and data dependencies. Independent
events may be reported in a different order from the flat interpreter.
Each execution still reports every triggered trace and assertion failure,
subject to the caller's collection and masking options.

By default, assertions are checked even on reset edges. Call
`tick_without_assertions(&inputs)` on an edge where the testbench masks
hardware assertions. This also masks assertions in callees. Conflicting writes,
traces and covers are unaffected.

Call `settle(&inputs)` to sample the current registers and drives between
edges, including immediately after a tick. It refreshes the outputs without
updating registers, checking assertions, or reporting traces or covers.
The first settle lazily allocates a working bank for in-place registers.
Every settle starts with a copy of the committed bank. Both settle and
tick use the same native entry point. Call `commit()` to check the latest
settled edge and swap the buffers without recomputing it. Failed commits
preserve committed state. A new tick discards a pending settle.
A failed tick or settle preserves the last successful outputs. Restoring a
snapshot clears them until the next tick or settle.

## Repeated function calls

`CompiledFunction::new_continuation()` allocates a caller's input, result,
scratch and event storage once. Multiple continuations can share a compiled
function. Each starts with zero inputs and keeps its own values between calls.

For a compiled function with two inputs, keep the first input fixed and vary
the second one as follows.

```rust
let mut call = function.new_continuation();
call.set_input(0, &constant)?;
for value in &stimuli {
    call.set_input(1, value)?;
    let events = call.run()?;
    assert!(events.assertion_failures.is_empty());
    let result = call.result()?;
}
```

To avoid typed conversions, use `input_buffer_mut(index)?` and
`result_buffer()?` with the layouts returned by `param_layouts()` and
`result_layout()`. Editing an input invalidates the previous result.
The next run checks the unused high bits of edited native inputs.

`run()` reports failures from the current call only. Use
`new_continuation_with_options(ExecutionOptions::collect_all())` to also
collect traces and cover counts.

## Scratch storage and reuse

Each continuation shares one scratch buffer across calls.
Each compiled body has a distinct region. Invokes and maps within a body
share argument staging space. Call results and other local temporaries can
reuse the same slot when their lifetimes do not overlap. The convenience
method `step` creates a new continuation for each call.

The scheduler uses one priority queue for scratch space and scalar register
pressure. It tries to schedule readers before an array update or a wide
bit-slice update. When updates compete, it prefers to copy the smaller
value. Among other ready operations, it favors those that release more
scratch bytes. It delays a temporary array write used only to
construct an output tuple or array so other fields can be ready first.
It then favors operations that free more scalar temporaries.

Before scheduling, the compiler builds a `FusedGraph` for each body.
Each `FusedOp` keeps the node ID of its result and describes its operands,
including the predicate of a conditional write. The scheduler and in-place
analysis use the operation's storage requirements, borrowed operands and
read timing to decide when storage can be reused. The emitter matches the
operation to generate code. Intermediate results remain scheduled
if another operation still needs them. The original PIR stays unchanged.

The compiler recognizes both a select between an update and its source
and a select between the replacement and a read of the same location.
For arrays and bitvectors wider than 64 bits, it can emit a conditional
store in either case. Both fixed and dynamic indices work. A skipped
store preserves the old value. A separate destination still needs a copy
of the source. Other uses of the old data remain live, and the guard
does not suppress effects in the computation of the replacement.

Blocks preserve PIR effect order. Standalone functions with multiple
potential event producers, including calls, use only the scalar priorities
to preserve their existing event order. A final liveness pass checks
deferred loads and other views against the actual schedule before allowing
an update to overwrite a scratch allocation. For an in-place bit-slice
update, the JIT loads the replacement before writing any words so the
replacement can refer to the original value. The number of words touched
depends on the width of the replacement and its possible spill into the
next word.

If a tick leaves every register unchanged and the block and its callees
have no event sites, the continuation saves the inputs. An identical drive on
the next tick reuses the published outputs. An active pipeline still
advances even if the inputs stay constant. Settling or restoring a snapshot
clears the saved inputs.

A continuation can reuse the last result of an expensive, pure call
when all its input bits match. For a bit-sliced map the comparison covers
one group of up to 64 lanes at a time. The block still advances on every
tick. Calls that can emit an event always run. Entries use at most 1 MiB
per continuation and stay out of snapshots because they depend only on their
arguments.

## Supported operations

Compiled blocks and functions, including AOT functions, ignore
`assumed_in_bounds` during execution. Array reads clamp each out-of-range
index to the last element of that dimension. An array update with any
out-of-range index leaves the entire array unchanged.

Behaviorally modeled external blocks use their models. Opaque external
instances, asynchronous reset, and unsupported clock or inout configurations
produce preparation errors. PIR types or operations outside the Cranelift
backend's supported subset produce compilation errors, including zero-length
native arrays. Zero-width bits and empty tuples are supported.

Run the [two-clock example](examples/clock_block.rs) or the block benchmarks
from the workspace root.

```sh
cargo run -p xlsynth-pir-compiler --example clock_block
cargo bench -p xlsynth-pir-compiler --bench block_performance
```

## Benchmark results

The benchmarks ran on a 64-bit x86 server using Cargo's optimized bench profile
and `ExecutionOptions::collect_all()`. The implementation was based on `ce12c004`.
The fixtures start with zero registers and repeat four prebuilt inputs.
Each execution measurement includes reading one owned output. Preparation starts
with parsed PIR. Compilation starts with the prepared cycle and excludes the
Cargo build. The benchmark checks outputs and register state against the
interpreter outside the timers.

The table reports medians of 15 samples. Brackets give the 25th and 75th
percentiles of the per-clock times. The allocation columns count Rust
allocation requests on the clocking thread, including the owned output read.

| Fixture | Prepare (µs) | JIT (µs) | Typed step (ns) | Prepared tick + output (ns) | Typed allocations | Prepared allocations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8-bit counter | 10.7 | 112 | 781 \[780, 782\] | 185 \[185, 186\] | 11 | 0 |
| 32-bit counter | 10.9 | 125 | 785 \[783, 789\] | 182 \[182, 182\] | 11 | 0 |
| 2-stage pipeline, 4 × 32-bit words | 13.4 | 128 | 1,992 \[1,990, 2,313\] | 619 \[619, 620\] | 27 | 3 |
| 4-stage pipeline, 16 × 64-bit words | 19.8 | 200 | 8,853 \[8,851, 8,855\] | 1,607 \[1,603, 1,613\] | 40 | 3 |
| 65-bit mask, shift, reduce | 22.2 | 401 | 1,780 \[1,779, 1,782\] | 498 \[496, 499\] | 34 | 7 |
| 129-bit mask, shift, reduce | 22.5 | 371 | 1,707 \[1,640, 1,751\] | 610 \[609, 610\] | 34 | 7 |
| 257-bit mask, shift, reduce | 22.3 | 457 | 1,701 \[1,672, 1,851\] | 576 \[573, 580\] | 34 | 7 |

After warm-up, the prepared tick itself recorded zero allocations on these
seven fixtures. Reading an array or tuple output accounts for the 3 or 7
allocations shown above. A separate counter with trace and cover sites
averaged 8.27 allocations per tick with observations enabled and zero with
them disabled. The 129-bit identity and mask/shift/reduction helpers both
recorded zero allocations inside the tick on this stimulus.
