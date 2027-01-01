# Hierarchical simulation

Vastly accepts multiple SystemVerilog definitions in one source and elaborates
the tree reachable from a named top. A top can be a wrapper with all its state
in descendants. The single-module entry points still accept flat designs.

## Binding and execution

1. **Elaborate the selected top.** The parser indexes definitions by name.
   `hierarchy::elaborate_top` walks instances with an explicit stack. Reusing a
   definition in a sibling creates another copy. Re-entering a definition on
   the active path reports the recursive instance. Each scope qualifies its
   declarations, helpers, references and clocked statements while preserving
   helper locals and source spans.
1. **Lower typed connections.** Every named input evaluates an expression in
   the parent scope and assigns it to the child formal. Each output drives a
   declared, writable parent signal. Keeping both ends preserves width,
   signedness and four-state values. Connections must be complete. Output
   slices, open ports and instantiations inside generate blocks are outside
   the supported subset.
1. **Schedule signals.** `plan_combo_eval` orders continuous assignments,
   including the connections, using their reads and writes. A child can
   produce one output before all its inputs are available. For example, two
   instances can each send a registered value to the other's combinational
   input. The register reads are sources for the current settle. An actual
   combinational loop produces a closed path of signal names during planning
   or fixture construction. Dependencies still cover whole signals. Feedback
   through independent slices of one packed signal can appear cyclic. See
   [#1639](https://github.com/xlsynth/xlsynth-crate/pull/1639) for the
   separate bit-range work.
1. **Advance one edge.** All clocked statements and pre-edge observers read
   the same settled inputs and old state. Nonblocking assignments accumulate
   pending bits, including partial writes. The simulator commits them together
   and settles again. This preserves pipeline latency in either declaration
   order. Each child gets its own reset and enable through its input
   connections. A reset has an effect only where the RTL tests it.

The pipeline compiler follows scalar port connections and direct wire aliases
from every rising-edge event to one top input. It rejects gated clocks, alias
loops and different clock roots. A pipeline with no event controls needs a
scalar input named `clk`. For purely combinational designs use
`compile_combo_module_with_top`. The fixture runner also rejects top outputs
that depend combinationally on clock phase.

## State and observation

The path `left.stage.q` identifies register `q` in instance `stage` inside
`left`. A register in the top keeps its local name. The following example
assumes that the selected pipeline contains this register.

```rust
use xlsynth_vastly::{FixtureRunner, compile_pipeline_module_with_top};

fn replay(src: &str) -> xlsynth_vastly::Result<()> {
    let module = compile_pipeline_module_with_top(src, "pipe")?;
    let mut runner = FixtureRunner::from_compiled(module)?;
    let initial = runner.register_state().clone();
    let first = runner.step_cycle(&mut [])?;
    assert_eq!(
        runner.register_value("left.stage.q"),
        Some(&first.outputs["left.stage.q"])
    );

    runner.reset_with_state(initial)?;
    let replayed = runner.step_cycle(&mut [])?;
    assert_eq!(first.pre_outputs, replayed.pre_outputs);
    assert_eq!(first.outputs, replayed.outputs);
    Ok(())
}
```

`initial_state_x()` supplies an editable map with all register names and types.
`reset_with_state` checks the complete map, including width and signedness,
before clearing cycle history. Reapply input drives when replaying a trace.
The two result maps include internal signals before and after the commit.
VCD scopes and toggle counters distinguish instances. Source coverage combines
hits on the same definition. The pipeline harness qualifies child displays
with the emitting instance path.

Helper arguments take their width from the corresponding formal. A call
allocates storage for its arguments, locals and result. Reads of other
signals borrow the module snapshot, even when a caller has a local with the
same name. Use `step_pipeline_state_with_env` for clocked logic that calls
helpers. A standalone `CompiledSeqBlock` has no module function table.

The pipeline compiler retains the original observer blocks so displays
under the same `if` share one evaluation of its guard. The public
`observers` list exposes individual actions for inspection. Construct
`CompiledPipelineModule` with the compiler entry points. The private
observer data prevents constructing the module with a struct literal.
Only continuous assignments and single-expression helper bodies retain
spans for ternary branch coverage. Clocked statements can still contribute
helper call counts and source line hits.

Vastly allows up to 32 active function calls and 128 nested expressions
across their bodies. These limits bound recursive evaluation on the host
stack and are independent of module nesting. The fixture runner
conservatively rejects recursive combinational calls when checking top
outputs for clock dependencies.

## Repeated registered datapaths

The same release build of Vastly simulated two versions of a registered
datapath. The flat RTL puts all lanes in one module. The hierarchical RTL
defines the lane once and instantiates it under a parent. Each lane has a
32-bit accumulator, 24 additions or XORs, independent data and load-enable
inputs, and a common synchronous reset every 17 cycles.

Setup starts with SystemVerilog text in memory and ends when
[`FixtureRunner::from_compiled`](../src/fixture_runner.rs) returns. It includes
parsing without coverage spans, elaboration, lowering, scheduling and fixture
initialization. Throughput measures complete simulated clock cycles.

### Direct register writes

| Lanes | Flat setup (ms) | Hierarchical setup (ms) | Flat cycles/s | Hierarchical cycles/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.215 | 0.268 | 41,279 | 36,786 |
| 8 | 1.142 | 0.804 | 4,770 | 3,994 |
| 32 | 4.284 | 2.566 | 989 | 792 |
| 128 | 17.144 | 10.506 | 207 | 162 |

At 128 lanes, hierarchical RTL took **39% less time to set up** and ran
**22% fewer cycles per second**. At one lane, flat RTL was faster on both
measures.

Vastly parses the lane definition once and elaborates a copy for each
instance. At 128 lanes, parsing, elaboration and lowering took 8.22 ms for
hierarchical RTL and 16.11 ms for flat RTL. Building the evaluation order
and initializing the fixture took 2.28 ms and 0.99 ms, respectively.

Both inputs produce a single evaluation order. The hierarchical design
adds six typed port assignments per lane, bringing the schedule from
1,792 to 2,560 assignments at 128 lanes. Vastly evaluates these connections
before and after every clock edge.

### One clocked helper call per lane

The second version wraps each non-reset write in a 32-bit identity function,
`accum <= pass(en ? xor_51 : accum)`. The flat module defines `pass` once for
all lanes. In the hierarchical design, each lane instance has its own
elaborated function.

| Lanes | Flat setup (ms) | Hierarchical setup (ms) | Flat cycles/s | Hierarchical cycles/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.229 | 0.276 | 32,317 | 29,541 |
| 8 | 1.162 | 0.834 | 3,614 | 3,087 |
| 32 | 4.322 | 2.636 | 772 | 640 |
| 128 | 17.416 | 10.979 | 167 | 136 |

At 128 lanes, the hierarchical design ran 136.1 cycles/s with the helper and
162.1 cycles/s with a direct write. Lowering borrows the module declaration
table. Each call borrows the settled signals and allocates only the
function's own variables. A call no longer copies all lanes' signal values.

The 16% throughput difference measures the whole design. When the module
contains functions, the evaluator also checks types before evaluating
context-dependent arithmetic operands so that sizing cannot repeat a call.
That work affects expressions outside the helper.

### Method

Each of the four variants ran in 11 fresh processes per size. The order
reversed on alternate rounds. Runs used one pinned logical CPU of a Xeon
Platinum 8370C with Rust 1.102.0-nightly (6905905bb). We calculated medians
separately for each phase and for total setup, so the phase medians may
not add up to the median total.

After four warmup cycles, the throughput timer covered
`max(32, 512 / lanes)` cycles, including fixture drives and result disposal.
Outside the timer, a Rust model checked initial X values, pre-edge and
post-edge outputs and every committed register. All four variants produced
identical checksums at each size.

## Follow-up for shared execution

Today `CompiledModule` owns an elaborated assignment graph with qualified
names. Expressions, helper metadata and schedule entries grow with instance
count. Evaluation also builds name-keyed value maps. Sharing parsed modules
alone would leave those costs in place. A shared execution engine would
require changes to both compilation and evaluation. It has no measurements
in the table above.

- Compile each distinct definition to immutable operations with local slot
  numbers, helper bindings, per-output dependencies and next-state reads.
  Store a frame per instance with its parent bindings, current values and
  pending updates. Resolve user-facing paths once for inspection and tracing.
- Schedule pairs of instance and local combinational region across the tree.
  An opaque call per instance would reintroduce false cycles between
  independent outputs. Share local operation lists and coalesce compatible
  port slots where type conversion and observability allow. Keep the global
  pre-edge snapshot and commit boundary.
- Use the Cranelift [block inliner](../../xlsynth-pir-compiler/src/block/block_inlining.rs)
  as a model for counting uses and estimating cost bottom-up. Measure
  inlining small or single-use definitions against retaining large repeated
  definitions. Keep the flat path inexpensive. Rerun the same sweep and
  compare register and four-state traces before choosing a threshold.
