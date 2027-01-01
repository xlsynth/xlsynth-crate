# xlsynth-pir-opt

This crate provides analyses and transformations on the graph, function and
package types defined in [xlsynth-pir](../xlsynth-pir). Use individual passes
or the augmented optimizer, which combines local PIR rewrites with upstream
XLS optimization. The crate defines the cost interfaces so that callers can
supply a model without introducing a dependency from the optimizer to g8r.

## Augmented optimization

The [optimizer guide](docs/aug_opt.md) describes the rewrites and their order.
To use the same gate cost model as `xlsynth-driver`, add `xlsynth-g8r` alongside
`xlsynth-pir-opt` and pass its evaluator to the optimizer.

```rust
use xlsynth_g8r::ir_cost::GateBuilderCostEvaluator;
use xlsynth_pir_opt::{AugOptOptions, run_aug_opt_over_ir_text};

fn optimize(ir_text: &str) -> Result<String, String> {
    run_aug_opt_over_ir_text(
        ir_text,
        Some("main"),
        AugOptOptions {
            enable: true,
            ..AugOptOptions::default()
        },
        &mut GateBuilderCostEvaluator::default(),
    )
}
```

Optimization is disabled by default. When enabled, both entrypoints require
an explicit top function. `AugOptMode::Sandwich` (the default) runs an initial
PIR phase, XLS optimization, then the requested PIR rounds with XLS optimization
after each. `AugOptMode::PirOnly` runs the PIR rounds directly. The default is
one round. Setting `rounds` to zero skips all PIR rewrites and retains the
initial XLS optimization in sandwich mode.

`run_aug_opt_over_ir_text_with_stats` takes the same arguments and returns
`AugOptRunResult` with `output_text`, `total_rewrites` and per-pass
`rewrite_stats`.

For optimization followed by gate mapping, use
`xlsynth_g8r::ir2gates::ir2gates_from_ir_text_with_aug_opt(ir_text, top, aug_options, gate_options)`.
It uses the package's declared top function when `top` is `None`. It optimizes
before array-alias preparation and range analysis and uses the mapper's folding
and hashing settings for cost estimates. `Ir2GatesOptions` holds only mapping
options. Plain `xlsynth_g8r::ir2gates::ir2gates_from_ir_text` maps directly.

### Custom cost models

Both optimizer entrypoints take a final `&mut dyn AugOptCostEvaluator`. The
[traits](src/ir_cost.rs) distinguish two kinds of comparison.

- `RegionCostEvaluator::estimate` costs an `IrRegion` with independent inputs.
  The constant-shift pass compares regions with the same boundary inputs and
  retained outputs. An error aborts the run.
- `AugOptCostEvaluator` extends `RegionCostEvaluator` with
  `estimate_function(&mut self, f: &xlsynth_pir::ir::Fn) -> Result<IrCost, String>`.
  Priority-result fusion and low-bit nonzero simplification compare complete
  functions to account for sharing and loads outside the rewritten expression.
  Sum equality instead passes a small function that holds only the comparison.
  An error keeps the original function.

The [g8r evaluator](../xlsynth-g8r/src/ir_cost.rs) uses reachable AND count
for area and graph logical effort for delay. Custom models choose their own
units. Use consistent units for both alternatives in each comparison.

### Command line

`xlsynth-driver` enables aug-opt with `--aug-opt=true` on `ir2opt`,
`dslx2ir`, `ir2combo` and `ir2pipeline`. For `ir2gates`, `ir2g8r` and
`dslx-g8r-stats`, run `ir2opt --aug-opt=true` first to optimize the input.

To debug the optimizer, run the standalone binary in `xlsynth-g8r`.

```sh
cargo run -p xlsynth-g8r --bin xlsynth-pir-aug-opt -- input.ir --top main --rounds 1
```

Use `-` as the input path to read stdin. Add `--aug-opt-only` for `PirOnly`.
Split-adder recovery and priority-result fusion both default to enabled
within aug-opt. For comparisons, change one setting at a time.

| Library setting | Driver flag for `ir2opt` | Standalone flag |
| --- | --- | --- |
| `rounds` | `--aug-opt-rounds=N` | `--rounds N` |
| `recover_split_adders` | `--aug-opt-recover-split-adders=false` | `--recover-split-adders=false` |
| `fuse_priority_results` | `--aug-opt-fuse-priority-results=false` | `--fuse-priority-results=false` |

## Moving from xlsynth-aug-opt

Replace the `xlsynth-aug-opt` dependency with `xlsynth-pir-opt`. Add
`xlsynth-g8r` when using its cost model or gate mapper. These paths also apply
to older callers of `xlsynth_pir::aug_opt` or `xlsynth_g8r::aug_opt`.
For the `xlsynth-pir-aug-opt` binary, change the package selected by `cargo run`
to `-p xlsynth-g8r`. The binary name and flags are unchanged.

| Previous API in `xlsynth_aug_opt` | Replacement |
| --- | --- |
| `AugOptMode`, `AugOptOptions`, `AugOptRunResult`, `AugOptRewriteStats` | Same names at the `xlsynth_pir_opt` crate root |
| `run_aug_opt_over_ir_text`, `run_aug_opt_over_ir_text_with_stats` | Same names at the `xlsynth_pir_opt` crate root with an explicit evaluator as the final argument |
| `run_aug_opt_over_ir_text_with_evaluator` | `xlsynth_pir_opt::run_aug_opt_over_ir_text_with_stats` with a model implementing both cost traits |
| `ir_cost::ShiftChoiceCostEvaluator` | `xlsynth_pir_opt::ir_cost::RegionCostEvaluator` |
| `constant_shift_choices::ShiftChoiceCostGraph` | `xlsynth_pir_opt::ir_cost::IrRegion` with public fields in place of accessors |
| `ir_cost::IrCost` | `xlsynth_pir_opt::ir_cost::IrCost` |
| `cost::GateBuilderCostEvaluator` | `xlsynth_g8r::ir_cost::GateBuilderCostEvaluator` |
| `constant_shift_choices`, `low_bit_nonzero`, `predicate_implication`, `priority_result_fusion`, `split_adder` | Same module names under `xlsynth_pir_opt::passes` |
| `ir2gates_from_ir_text` | `xlsynth_g8r::ir2gates::ir2gates_from_ir_text_with_aug_opt` with the same arguments |

## Moving from xlsynth-pir

Add `xlsynth-pir-opt` alongside the same version of `xlsynth-pir`. PIR types,
parsing, verification and interpretation retain their existing paths.
The table gives the new prefixes for the moved modules.

| Previous path | New path |
| --- | --- |
| `xlsynth_pir::{known_bits, range_analysis, ir_range_info, ir_annotate_ranges}` | `xlsynth_pir_opt::analysis::{known_bits, range_analysis, ir_range_info, ir_annotate_ranges}` |
| `xlsynth_pir::{ir_bool_cones, ir_fn_cone_extract, ir_fn_mffcs}` | `xlsynth_pir_opt::analysis::{ir_bool_cones, ir_fn_cone_extract, ir_fn_mffcs}` |
| `xlsynth_pir::{ir_match, ir_query, ir_rewrite}` | `xlsynth_pir_opt::{ir_match, ir_query, ir_rewrite}` |
| `xlsynth_pir::{dce, ir_form_maps, ir_fn_rm_asserts, ir_outline, ir_operand_gate, array_alias_rewrite}` | `xlsynth_pir_opt::passes::{dce, ir_form_maps, ir_fn_rm_asserts, ir_outline, ir_operand_gate, array_alias_rewrite}` |
| `xlsynth_pir::block_eval::{simplify_wiring, simplify_graph_wiring}` | `xlsynth_pir_opt::passes::simplify::simplify_graph` (pass the graph, parameters and results) |
| `xlsynth_pir::ir_inline::{package_with_reachable_callees, reachable_functions_in_dependency_order}` | `xlsynth_pir::call_graph::{package_with_reachable_callees, reachable_functions_in_dependency_order}` |
| `xlsynth_pir::{IrInlineBackend, IrInlineOptions, run_ir_inline_over_ir_text}` | `xlsynth_pir_opt::passes::ir_inline::{IrInlineBackend, IrInlineOptions, run_ir_inline_over_ir_text}` |

The backward bit-demand analysis previously private to g8r is available as
`xlsynth_pir_opt::analysis::demanded_bits`. For forward numerical analyses see
[known bits](../docs/ir_known_bits.md) and [interval sets](../docs/ir_range_analysis.md).
