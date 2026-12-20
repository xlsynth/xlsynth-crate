# xlsynth-pir-opt

This crate provides analyses and transformations on the graph, function and
package types defined in [xlsynth-pir](../xlsynth-pir). Callers select the
passes and their order. No particular compiler or solver is required.

## Moving from xlsynth-pir

Add `xlsynth-pir-opt` alongside the same version of `xlsynth-pir`. PIR types,
parsing, verification, interpretation and call-graph traversal retain their
existing paths. The table gives the new prefixes for the moved modules.

| Previous path | New path |
| --- | --- |
| `xlsynth_pir::{known_bits, range_analysis, ir_range_info, ir_annotate_ranges}` | `xlsynth_pir_opt::analysis::{known_bits, range_analysis, ir_range_info, ir_annotate_ranges}` |
| `xlsynth_pir::{ir_bool_cones, ir_fn_cone_extract, ir_fn_mffcs}` | `xlsynth_pir_opt::analysis::{ir_bool_cones, ir_fn_cone_extract, ir_fn_mffcs}` |
| `xlsynth_pir::{ir_match, ir_query, ir_rewrite}` | `xlsynth_pir_opt::{ir_match, ir_query, ir_rewrite}` |
| `xlsynth_pir::{dce, ir_form_maps, ir_fn_rm_asserts, ir_outline, ir_operand_gate, array_alias_rewrite}` | `xlsynth_pir_opt::passes::{dce, ir_form_maps, ir_fn_rm_asserts, ir_outline, ir_operand_gate, array_alias_rewrite}` |
| `xlsynth_pir::block_eval::{simplify_wiring, simplify_graph_wiring}` | `xlsynth_pir_opt::passes::wiring::{simplify_wiring, simplify_graph_wiring}` |
| `xlsynth_pir::{IrInlineBackend, IrInlineOptions, run_ir_inline_over_ir_text}` | `xlsynth_pir_opt::passes::ir_inline::{IrInlineBackend, IrInlineOptions, run_ir_inline_over_ir_text}` |

The backward bit-demand analysis previously private to g8r is available as
`xlsynth_pir_opt::analysis::demanded_bits`. For forward numerical analyses see
[known bits](../docs/ir_known_bits.md) and [interval sets](../docs/ir_range_analysis.md).
