// SPDX-License-Identifier: Apache-2.0

use crate::gatify::ir2gate;
use crate::gatify::prep_for_gatify::PrepForGatifyOptions;
use xlsynth_pir::ir;
use xlsynth_pir::ir::IrFormat;
use xlsynth_pir::ir_parser;
use xlsynth_pir_opt::analysis::ir_range_info::IrRangeInfo;
use xlsynth_prover::prover::SolverChoice;

/// Whether solver-backed array alias analysis is enabled by default.
pub const DEFAULT_ENABLE_FORMAL_ARRAY_ALIAS_ANALYSIS: bool = true;

pub struct Ir2GatesOptions {
    pub fold: bool,
    pub hash: bool,
    /// Whether gatification records originating PIR node IDs on AIG nodes.
    pub track_pir_node_ids: bool,
    pub check_equivalence: bool,
    pub equivalence_solver: SolverChoice,
    pub enable_rewrite_carry_out: bool,
    pub enable_rewrite_prio_encode: bool,
    pub enable_rewrite_nary_add: bool,
    pub enable_rewrite_mask_low: bool,
    pub enable_rewrite_normalize_left: bool,
    /// Whether to prove and rewrite array reads through update chains before
    /// the lightweight prep-for-gatify rewrites.
    pub enable_formal_array_alias_analysis: bool,
    pub adder_mapping: crate::ir2gate_utils::AdderMapping,
    pub mul_adder_mapping: Option<crate::ir2gate_utils::AdderMapping>,
    pub unsafe_gatify_gate_operation: bool,
}

impl Ir2GatesOptions {
    /// Returns ir2gates options with all prep-for-gatify rewrites enabled.
    pub fn all_opts_enabled() -> Self {
        let prep_defaults = PrepForGatifyOptions::all_opts_enabled();
        Self {
            fold: true,
            hash: true,
            track_pir_node_ids: false,
            check_equivalence: false,
            equivalence_solver: SolverChoice::Bitwuzla,
            enable_rewrite_carry_out: prep_defaults.enable_rewrite_carry_out,
            enable_rewrite_prio_encode: prep_defaults.enable_rewrite_prio_encode,
            enable_rewrite_nary_add: prep_defaults.enable_rewrite_nary_add,
            enable_rewrite_mask_low: prep_defaults.enable_rewrite_mask_low,
            enable_rewrite_normalize_left: prep_defaults.enable_rewrite_normalize_left,
            enable_formal_array_alias_analysis: DEFAULT_ENABLE_FORMAL_ARRAY_ALIAS_ANALYSIS,
            adder_mapping: crate::ir2gate_utils::AdderMapping::default(),
            mul_adder_mapping: None,
            unsafe_gatify_gate_operation: false,
        }
    }

    /// Returns ir2gates options with all prep-for-gatify rewrites disabled.
    pub fn all_opts_disabled() -> Self {
        let prep_defaults = PrepForGatifyOptions::all_opts_disabled();
        Self {
            fold: true,
            hash: true,
            track_pir_node_ids: false,
            check_equivalence: false,
            equivalence_solver: SolverChoice::Bitwuzla,
            enable_rewrite_carry_out: prep_defaults.enable_rewrite_carry_out,
            enable_rewrite_prio_encode: prep_defaults.enable_rewrite_prio_encode,
            enable_rewrite_nary_add: prep_defaults.enable_rewrite_nary_add,
            enable_rewrite_mask_low: prep_defaults.enable_rewrite_mask_low,
            enable_rewrite_normalize_left: prep_defaults.enable_rewrite_normalize_left,
            enable_formal_array_alias_analysis: false,
            adder_mapping: crate::ir2gate_utils::AdderMapping::default(),
            mul_adder_mapping: None,
            unsafe_gatify_gate_operation: false,
        }
    }
}

/// Applies the optional solver-backed portion of prep-for-gatify.
fn apply_formal_array_alias_analysis(
    package: &mut ir::Package,
    top_fn_name: &str,
    enabled: bool,
) -> Result<(), String> {
    if !enabled {
        return Ok(());
    }

    #[cfg(feature = "has-bitwuzla")]
    {
        use xlsynth_prover::array_alias_analysis::prove_and_rewrite_array_reads;
        use xlsynth_prover::solver::bitwuzla::{Bitwuzla, BitwuzlaOptions, BitwuzlaSatSolver};

        let original = package
            .get_fn(top_fn_name)
            .ok_or_else(|| format!("PIR package has no function named '{top_fn_name}'"))?
            .clone();
        let mut solver_options = BitwuzlaOptions::new();
        solver_options
            .disable_produce_models()
            .set_sat_solver(BitwuzlaSatSolver::CaDiCaL)
            .set_nthreads(1);
        let outcome =
            prove_and_rewrite_array_reads::<Bitwuzla>(&solver_options, package, &original)?;
        log::info!(
            "formal array alias analysis: {:?}; rewrite: {:?}",
            outcome.analysis.stats,
            outcome.rewrite.stats
        );
        for member in &mut package.members {
            match member {
                ir::PackageMember::Function(function) if function.name == top_fn_name => {
                    *function = outcome.rewrite.rewritten_fn.clone();
                    return Ok(());
                }
                _ => {
                    // Only the selected top function participates in
                    // gatification.
                }
            }
        }
        Err(format!(
            "PIR package has no function or block named '{top_fn_name}'"
        ))
    }

    #[cfg(not(feature = "has-bitwuzla"))]
    {
        let _ = package;
        let _ = top_fn_name;
        Err(
            "formal array alias analysis requires a build with Bitwuzla enabled; rebuild with a \"with-bitwuzla-*\" feature or disable the optimization with --enable-formal-array-alias-analysis=false"
                .to_string(),
        )
    }
}

impl Default for Ir2GatesOptions {
    fn default() -> Self {
        Self::all_opts_enabled()
    }
}

pub struct Ir2GatesOutput {
    pub pir_package: ir::Package,
    pub top_fn_name: String,
    pub gatify_output: ir2gate::GatifyOutput,
    pub range_info: std::sync::Arc<IrRangeInfo>,
}

impl Ir2GatesOutput {
    pub fn pir_top_fn(&self) -> &ir::Fn {
        self.pir_package
            .get_fn(&self.top_fn_name)
            .expect("top_fn_name should be present in pir_package")
    }
}

/// PIR package plus analysis data needed immediately before gatification.
pub struct PreparedIrForGatify {
    pub pir_package: ir::Package,
    pub top_fn_name: String,
    pub range_info: std::sync::Arc<IrRangeInfo>,
}

impl PreparedIrForGatify {
    pub fn pir_top_fn(&self) -> &ir::Fn {
        self.pir_package
            .get_fn(&self.top_fn_name)
            .expect("top_fn_name should be present in pir_package")
    }
}

/// Parses IR and builds the PIR/range-analysis state needed by
/// `prep_for_gatify`.
pub fn prepare_ir_for_gatify_from_ir_text(
    ir_text: &str,
    top: Option<&str>,
    options: &Ir2GatesOptions,
) -> Result<PreparedIrForGatify, String> {
    // Parse with PIR for lowering.
    let mut parser = ir_parser::Parser::new(ir_text);
    let mut pir_package = parser
        .parse_and_validate_package()
        .map_err(|e| format!("PIR parse/validate failed: {e}"))?;

    let top_fn_name: String = match top {
        Some(name) => name.to_string(),
        None => {
            let pir_top = pir_package
                .get_top_fn()
                .ok_or_else(|| "PIR package has no top function".to_string())?;
            pir_top.name.clone()
        }
    };

    apply_formal_array_alias_analysis(
        &mut pir_package,
        &top_fn_name,
        options.enable_formal_array_alias_analysis,
    )?;

    let pir_fn = pir_package
        .get_fn(&top_fn_name)
        .ok_or_else(|| format!("PIR package has no function named '{top_fn_name}'"))?;

    // Parse with xlsynth for libxls analysis.
    let lowered_ir_text = pir_package
        .emit_ir(IrFormat::XLS_COMPATIBLE)
        .map_err(|e| format!("XLS-compatible IR emission failed: {e}"))?;
    let mut xlsynth_package = xlsynth::IrPackage::parse_ir(&lowered_ir_text, None)
        .map_err(|e| format!("xlsynth parse_ir failed: {e}"))?;
    xlsynth_package
        .set_top_by_name(&top_fn_name)
        .map_err(|e| format!("xlsynth set_top_by_name('{top_fn_name}') failed: {e}"))?;
    let analysis = xlsynth_package
        .create_ir_analysis()
        .map_err(|e| format!("xlsynth create_ir_analysis failed: {e}"))?;

    let range_info = IrRangeInfo::build_from_analysis(&analysis, pir_fn)
        .map_err(|e| format!("building IrRangeInfo failed: {e}"))?;

    Ok(PreparedIrForGatify {
        pir_package,
        top_fn_name,
        range_info,
    })
}

/// Optimizes before formal array-alias analysis, range analysis, and mapping.
///
/// Local profitability uses the same gate folding and sharing options as the
/// subsequent mapping. With aug-opt disabled, this calls g8r directly.
pub fn ir2gates_from_ir_text_with_aug_opt(
    ir_text: &str,
    top: Option<&str>,
    aug_options: xlsynth_pir_opt::AugOptOptions,
    gate_options: Ir2GatesOptions,
) -> Result<Ir2GatesOutput, String> {
    if !aug_options.enable {
        return ir2gates_from_ir_text(ir_text, top, gate_options);
    }
    let top_name = match top {
        Some(name) => name.to_string(),
        None => ir_parser::Parser::new(ir_text)
            .parse_and_validate_package()
            .map_err(|error| format!("PIR parse/validate failed: {error}"))?
            .get_top_fn()
            .ok_or_else(|| "PIR package has no top function".to_string())?
            .name
            .clone(),
    };
    let mut evaluator = crate::ir_cost::GateBuilderCostEvaluator::default()
        .with_gate_builder_options(crate::gate_builder::GateBuilderOptions {
            fold: gate_options.fold,
            hash: gate_options.hash,
        });
    let optimized = xlsynth_pir_opt::run_aug_opt_over_ir_text(
        ir_text,
        Some(&top_name),
        aug_options,
        &mut evaluator,
    )?;
    ir2gates_from_ir_text(&optimized, Some(&top_name), gate_options)
}

pub fn ir2gates_from_ir_text(
    ir_text: &str,
    top: Option<&str>,
    options: Ir2GatesOptions,
) -> Result<Ir2GatesOutput, String> {
    let PreparedIrForGatify {
        pir_package,
        top_fn_name,
        range_info,
    } = prepare_ir_for_gatify_from_ir_text(ir_text, top, &options)?;
    let pir_fn = pir_package
        .get_fn(&top_fn_name)
        .expect("top_fn_name should be present in pir_package");

    let gatify_output = ir2gate::gatify(
        pir_fn,
        ir2gate::GatifyOptions {
            fold: options.fold,
            hash: options.hash,
            track_pir_node_ids: options.track_pir_node_ids,
            check_equivalence: options.check_equivalence,
            equivalence_solver: options.equivalence_solver,
            adder_mapping: options.adder_mapping,
            mul_adder_mapping: options.mul_adder_mapping,
            range_info: Some(range_info.clone()),
            enable_rewrite_carry_out: options.enable_rewrite_carry_out,
            enable_rewrite_prio_encode: options.enable_rewrite_prio_encode,
            enable_rewrite_nary_add: options.enable_rewrite_nary_add,
            enable_rewrite_mask_low: options.enable_rewrite_mask_low,
            enable_rewrite_normalize_left: options.enable_rewrite_normalize_left,
            unsafe_gatify_gate_operation: options.unsafe_gatify_gate_operation,
            ..ir2gate::GatifyOptions::all_opts_disabled()
        },
    )?;

    Ok(Ir2GatesOutput {
        pir_package,
        top_fn_name,
        gatify_output,
        range_info,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "has-bitwuzla")]
    use xlsynth_pir::ir::NodePayload;

    #[test]
    fn formal_array_alias_analysis_defaults_on() {
        assert!(Ir2GatesOptions::default().enable_formal_array_alias_analysis);
        assert!(!Ir2GatesOptions::all_opts_disabled().enable_formal_array_alias_analysis);
    }

    #[test]
    fn pir_node_id_tracking_defaults_off() {
        assert!(!Ir2GatesOptions::default().track_pir_node_ids);
        assert!(!Ir2GatesOptions::all_opts_disabled().track_pir_node_ids);
    }

    #[cfg(not(feature = "has-bitwuzla"))]
    #[test]
    fn missing_bitwuzla_error_explains_how_to_disable_rewrite() {
        let mut parser = ir_parser::Parser::new(
            r#"package sample

top fn main(x: bits[1] id=1) -> bits[1] {
  ret identity.2: bits[1] = identity(x, id=2)
}
"#,
        );
        let mut package = parser.parse_and_validate_package().unwrap();
        let error = apply_formal_array_alias_analysis(&mut package, "main", true).unwrap_err();
        assert_eq!(
            error,
            "formal array alias analysis requires a build with Bitwuzla enabled; rebuild with a \"with-bitwuzla-*\" feature or disable the optimization with --enable-formal-array-alias-analysis=false"
        );
    }

    #[cfg(feature = "has-bitwuzla")]
    #[test]
    fn formal_array_alias_analysis_runs_during_gatify_preparation() {
        let ir_text = r#"package sample

top fn main(a: bits[8][4] id=1, value: bits[8] id=2, read_index: bits[2] id=3) -> bits[8] {
  one: bits[2] = literal(value=1, id=4)
  write_index: bits[2] = xor(read_index, one, id=5)
  updated: bits[8][4] = array_update(a, value, indices=[write_index], id=6)
  ret read: bits[8] = array_index(updated, indices=[read_index], id=7)
}
"#;
        let mut options = Ir2GatesOptions::all_opts_disabled();
        options.enable_formal_array_alias_analysis = true;

        let prepared = prepare_ir_for_gatify_from_ir_text(ir_text, None, &options).unwrap();
        let function = prepared.pir_top_fn();
        let array_param = function
            .nodes
            .iter()
            .position(|node| node.text_id == 1)
            .unwrap();
        let read = function
            .nodes
            .iter()
            .find(|node| node.text_id == 7)
            .unwrap();

        assert!(matches!(
            &read.payload,
            NodePayload::ArrayIndex { array, .. } if array.index == array_param
        ));
    }
}
