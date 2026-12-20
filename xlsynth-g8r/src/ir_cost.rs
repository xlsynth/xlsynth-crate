// SPDX-License-Identifier: Apache-2.0

//! Gate costs for PIR regions and whole-function alternatives.

use crate::aig::dce::dce;
use crate::aig::gate::{AigNode, GateFn};
use crate::aig::graph_logical_effort::{GraphLogicalEffortOptions, score_graph_logical_effort};
use crate::gate_builder::GateBuilderOptions;
use crate::gatify::ir2gate::{GatifyOptions, IrRegion, gatify_prepared_fn, gatify_region};
use crate::gatify::prep_for_gatify::{PrepForGatifyOptions, prep_for_gatify};
use crate::ir2gate_utils::AdderMapping;
use crate::process_ir_path::CanonicalG8rOptions;
use xlsynth_pir::ir;

use xlsynth_pir_opt::ir_cost::{AugOptCostEvaluator, IrCost, ShiftChoiceCostEvaluator};
use xlsynth_pir_opt::passes::constant_shift_choices::ShiftChoiceCostGraph;

/// Measures reachable AND count and graph logical effort for PIR rewrites.
///
/// The region's boundary is independent of external logic and loads. g8r lowers
/// its explicit node list and removes dead gates before these measurements.
pub struct GateBuilderCostEvaluator {
    options: GateBuilderOptions,
    graph_le_options: GraphLogicalEffortOptions,
}

impl Default for GateBuilderCostEvaluator {
    fn default() -> Self {
        let defaults = CanonicalG8rOptions::default();
        Self {
            options: GateBuilderOptions {
                fold: defaults.fold,
                hash: defaults.hash,
            },
            graph_le_options: GraphLogicalEffortOptions {
                beta1: defaults.graph_logical_effort_beta1,
                beta2: defaults.graph_logical_effort_beta2,
            },
        }
    }
}

impl GateBuilderCostEvaluator {
    /// Uses the caller's gate folding and sharing settings with this model.
    pub fn with_gate_builder_options(mut self, options: GateBuilderOptions) -> Self {
        self.options = options;
        self
    }
}

impl ShiftChoiceCostEvaluator for GateBuilderCostEvaluator {
    fn estimate(&mut self, graph: &ShiftChoiceCostGraph<'_>) -> Result<IrCost, String> {
        let gate_fn = gatify_region(
            IrRegion {
                function: graph.function(),
                nodes: graph.nodes(),
                inputs: graph.inputs(),
                outputs: graph.outputs(),
            },
            self.options,
        )?;
        measure_gate_cost(&gate_fn, &self.graph_le_options)
    }
}

/// Measures a lowered graph with a consistent no-logic delay convention.
fn measure_gate_cost(
    gate_fn: &GateFn,
    graph_le_options: &GraphLogicalEffortOptions,
) -> Result<IrCost, String> {
    let area = gate_fn
        .gates
        .iter()
        .filter(|node| matches!(node, AigNode::And2 { .. }))
        .count();
    let delay = if area == 0 {
        // The analyzer uses -1 when no logic gates remain.
        0.0
    } else {
        score_graph_logical_effort(gate_fn, graph_le_options).delay
    };
    if !delay.is_finite() || delay < 0.0 {
        return Err("gate cost requires finite nonnegative graph logical effort".to_string());
    }
    Ok(IrCost { area, delay })
}

/// Costs whole-function alternatives, retaining external loads and sharing.
///
/// The reference profile uses Brent-Kung mapping without range information,
/// gate DCE, and graph LE with beta1=1/beta2=0. Only private clones are
/// prepared; the optimizer's returned candidate remains ordinary XLS IR.
impl AugOptCostEvaluator for GateBuilderCostEvaluator {
    fn estimate_function(&mut self, f: &ir::Fn) -> Result<IrCost, String> {
        let prepared = prep_for_gatify(f, None, PrepForGatifyOptions::all_opts_enabled());
        let mut options = GatifyOptions::all_opts_enabled();
        options.fold = self.options.fold;
        options.hash = self.options.hash;
        options.adder_mapping = AdderMapping::BrentKung;
        let graph = dce(&gatify_prepared_fn(&prepared, options)?.gate_fn);
        measure_gate_cost(
            &graph,
            &GraphLogicalEffortOptions {
                beta1: 1.0,
                beta2: 0.0,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check_equivalence::check_equivalence_via_toolchain;
    use xlsynth_pir::ir_parser::Parser;
    use xlsynth_pir_opt::passes::priority_result_fusion::rewrite_with_evaluator;

    #[test]
    fn expanded_decoder_requires_all_reachable_overflow_bits() {
        let fixture = include_str!("../tests/fixtures/ir_snippet_qor/priority_historical.ir");
        // This tree tests amount[5] but ignores amount[6]. Changing 32-count
        // to 96-count makes the ignored bit reachable; a true shift would
        // then be zero while this partially guarded tree can produce a bit.
        let source = fixture.replace("literal(value=32, id=67)", "literal(value=96, id=67)");
        assert_ne!(source, fixture);
        let package = Parser::new(&source).parse_and_validate_package().unwrap();
        let mut f = package.get_top_fn().unwrap().clone();
        assert_eq!(
            rewrite_with_evaluator(&mut f, &mut |_| panic!(
                "unreachable overflow bits must reject the candidate before costing"
            )),
            0
        );
    }

    #[test]
    fn direct_decode_is_generic_and_emits_basis_ir() {
        let source = r#"package decoder
top fn main(x: bits[32] id=1, p: bits[1] id=2) -> bits[33] {
  hot: bits[33] = one_hot(x, lsb_prio=false, id=3)
  count: bits[6] = encode(hot, id=4)
  ret out: bits[33] = decode(count, width=33, id=5)
}
"#;
        let package = Parser::new(source).parse_and_validate_package().unwrap();
        let f = package.get_top_fn().unwrap();
        let mut result = f.clone();
        let mut evaluator = GateBuilderCostEvaluator::default();
        assert_eq!(
            rewrite_with_evaluator(&mut result, &mut |f| evaluator.estimate_function(f)),
            1
        );
        assert_ne!(f.to_string(), result.to_string());
        xlsynth::IrPackage::parse_ir(&format!("package result\n\ntop {result}"), None)
            .expect("candidate contains only ordinary XLS IR");
        check_equivalence_via_toolchain(source, &format!("package result\n\ntop {result}"))
            .unwrap();
    }
}
