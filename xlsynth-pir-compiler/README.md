# Compiled PIR blocks

`block::CompiledBlock::compile(&package, top)` accepts a parsed or built PIR
package. The compiler schedules a PIR operation graph directly for the top
and each retained definition. Instances share the compiled code and keep
independent registers. Output ports, next-state writes and observable
effects are independent scheduling roots. Aggregate results can be built
directly in their first destination. Each call reads the current registers
and writes its next state. Eligible array registers have one stable address.
Other registers use a separate next-state buffer. The interpreter keeps its cycle function.

The compiler inlines blocks with up to eight operations, or up to 128 at
a single static call site. This estimate excludes wiring, literals and
tuple packing. When whole calls would introduce a dependency cycle, the
compiler expands the calls in the cyclic components and retries. Blocks containing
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
writes to the same register fail the clock. The typed `step` API leaves its input state available for retry
after a failure. Traces and covers are collected
by default. Use `step_with_options` or `new_continuation_with_options` to change
optional observations. The PIR interpreter additionally supports node observers.

## Choosing a simulation schedule

For repeated clocks, use `CompiledBlock::compile` and
`new_tick_continuation(init)`. Each `BlockTickContinuation::tick(&inputs)`
executes the combined graph once, sampling outputs from the pre-edge state
and advancing registers. Read selected outputs using `output(index)`.
If an edge fails after destructive execution has started, restore a valid
snapshot or create another tick continuation before continuing. Input
validation failures occur before mutation and can be retried.

For event-driven simulation, use `CompiledBlock::compile_for_events` and
`new_event_continuation(init)`. Call `settle(&inputs)` after changing any
drive and `commit()` once at the clock edge. Multiple settles can precede
a commit. Only the final drives contribute to writes and events. The
`BlockEventContinuation` also offers an atomic `tick` that publishes the
new outputs only on success. Both `new_continuation` and
`new_continuation_with_options` also return a `BlockEventContinuation`.

Both constructors share one optimized PIR program. Each compiles the
requested native schedule immediately and caches the other on first use.
The PIR split follows optimization. The settle graph contains the output
cone, with event reporting suppressed even in callees. The commit graph
computes next state, write controls and observable events using the saved
drives and old registers. Each phase recomputes any shared dependencies.
A commit requires a fresh successful settle and consumes it even on failure.
Restoring a snapshot, a failed settle or an intervening tick cancels the
pending edge. A snapshot always reflects the committed registers.

Both APIs reuse input, register, result and scratch buffers.
To bind a caller's port order once, use
`bind_inputs(&names)` with `tick_bound` and `bind_output(name)` with
`read_output`. Bindings and snapshots belong to the compiled block that made
them. Output reads return owned values. Wide operations, materializing typed
outputs, and event collection can allocate.

For [generated BX bindings](../xlsynth-bx/README.md#driving-a-bx-block-from-rust),
`NativeBlock` drives the combined tick schedule. It binds inputs in port order
and outputs by name, checking field offsets, bit widths and array lengths once.
Nested IR tuples do not retain member names. Each `tick()` passes tables of
pointers to the input and output fields. The JIT writes directly into the
output record, which can have a different field order from the block ports.
`outputs()?` borrows the published record. Neither operation requires
converting the ports to `IrValue`.

## Register storage and array updates

Each continuation owns two buffers for ordinary registers (current and
next) and one buffer for registers updated in place. The JIT takes the
base address of each buffer it needs. A block with only in-place registers
takes a single state pointer. Its ordinary input table contains only ports.

The compiler schedules old-value reads before writes. It updates selected
array elements in place only when no observation needs the old storage
afterward. An array whose updated value is also an output can fall back
to double buffering. Each retained child receives its own region of each
applicable buffer and evaluates its resets, enables and holds. Even a child
with no connected outputs runs to update its state.

After checking events and write conflicts, a successful tick swaps the
ordinary state buffers. The in-place buffer stays put. Settling reads
committed state without writing it. An event continuation saves the
in-place state for recovery when a commit can fail. Snapshots read
committed registers in preorder across both layouts.

## Repeated function calls

`PirFunctionCompiler::new_continuation()` allocates the native inputs,
result, scratch and event context once. Multiple continuations can share
compiled code. Inputs start at zero and keep their values between calls.
When `in_place_parameter()` returns `Some(i)`, the result replaces input
`i` in the same allocation. Set that input again to restart from the
original value.

For example, given a compiled array update function with arguments
`(index, array, value)` that can update argument 1 in place, each write
sees the preceding writes. This example assumes at least one write.

```rust
assert_eq!(jit.in_place_parameter(), Some(1));
let mut call = jit.new_continuation();
call.set_input(1, &initial_array)?;
for (index, value) in writes {
    call.set_input(0, &index)?;
    call.set_input(2, &value)?;
    let events = call.run()?;
    assert!(events.assertion_failures.is_empty());
}
let updated_array = call.result()?;
```

`run()` reports events from this invocation only. Use
`new_continuation_with_options` to collect covers and traces. To avoid
typed conversions, write native bytes through `input_buffer_mut(i)?` and
borrow the result through `result_buffer()?`. Editing an input invalidates
the previous result. The next run checks unused high bits of edited
native inputs.

For caller-owned storage, pass the writable array address separately
to `run_native_in_place` and pass the remaining inputs in declaration
order. Borrowed calls continue to leave all inputs unchanged.

## Internal calling convention

Internal PIR functions and retained blocks eligible for direct calls take
scalar inputs through 64 bits by value and wider or aggregate inputs by
address. An internal function returns a nonempty scalar through 64 bits
directly. A retained block returns up to two nonempty scalars directly,
including any controls needed to detect conflicting writes. A block without
results needs no result buffer. Eligible arrays reuse one input address.
Other result shapes use a buffer whose storage can be shared by calls
with disjoint lifetimes.
Direct calls pass scratch and execution context pointers when the body
or a descendant needs them.

Public entry points, map and counted-loop bodies, foreign functions, and
callees with more than 64 data inputs take an input
pointer table. Top-level blocks write through an output pointer table.
Other pointer-table calls write to a single result buffer. A function used by both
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
A failed tick or settle preserves the last successful outputs. Restoring a
snapshot clears them until the next tick or settle.

## Scratch storage and reuse

Each native schedule reuses one scratch buffer across calls. Settle and
commit use separate scratch because they can have distinct persistent
memoization entries.
Each compiled body has a private region of that buffer. Pointer-table calls
within a body share a pointer table and space for scalar arguments. Call
results and local temporaries share aligned slots when their lifetimes are
disjoint. Repeated calls share the callee's temporaries. The convenience
method `step` creates a new continuation for each call.

The scheduler prefers to run old-value readers before array updates.
After scheduling, the compiler checks whether a whole scratch array is
dead at the update, including any reads through views or deferred indices.
If so, the update can overwrite its input. Otherwise it gets separate
storage. Memoized keys and results occupy a separate persistent region.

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
