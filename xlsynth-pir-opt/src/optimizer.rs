// SPDX-License-Identifier: Apache-2.0

//! A small, local "augmented optimizer" that runs lightweight PIR rewrites in a
//! co-recursive loop with the upstream XLS optimizer (`xlsynth::optimize_ir`).
//!
//! Design goals:
//! - **Preserve extension ops**: libxls does not understand PIR extension ops
//!   directly, so the sandwich path serializes them as synthetic FFI helper
//!   invokes and parses those helpers back into extension ops after each libxls
//!   pass.
//! - **Basis-op rewrites only**: the PIR rewrite pass itself does not introduce
//!   extension ops; existing extension ops are treated opaquely.
//! - **Bounded effort**: intended as a fast front-end; keep rounds small.
//! - **Deterministic**: stable iteration order and stable outputs.
//!
//! See [Aug-opt optimizations] for the rewrites and when they apply.
//!
//! [Aug-opt optimizations]: https://github.com/xlsynth/xlsynth-crate/blob/main/xlsynth-pir-opt/docs/aug_opt.md

use std::collections::HashSet;

use crate::analysis::ir_range_info::IrRangeInfo;
use crate::ir_cost::AugOptCostEvaluator;
use crate::ir_match::{MatchCtx, any, exact, literal_bits, literal_usize_value};
use crate::passes::constant_shift_choices::{
    ConstantShiftChoiceLimits, rewrite_constant_shift_choices_with_evaluator,
};
use crate::passes::split_adder::rewrite_split_adders;
use xlsynth_pir::IrValue;
use xlsynth_pir::ir::{self, Binop, IrFormat, NaryOp, NodePayload, NodeRef, Type, Unop};
use xlsynth_pir::ir_parser;
use xlsynth_pir::ir_rebase_ids::package_max_emitted_node_id;
use xlsynth_pir::ir_utils::{self, push_node};
use xlsynth_pir::ir_verify::verify_package;

/// Chooses PIR rewrites alone or their composition with the upstream optimizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AugOptMode {
    /// The default "opt sandwich":
    /// Initial PIR rewrites -> libxls opt -> (PIR rewrites -> libxls opt)*.
    Sandwich,
    /// Apply PIR rewrites only (no libxls optimization passes).
    PirOnly,
}

/// Controls whether and how many times the augmented optimizer runs.
#[derive(Debug, Clone, Copy)]
pub struct AugOptOptions {
    pub enable: bool,
    pub rounds: usize,
    pub mode: AugOptMode,
    /// Recover full-width additions from their low sum bit and upper carry sum.
    pub recover_split_adders: bool,
    /// Fuse decoded priority results and scalar predicates when the supplied
    /// whole-function cost improves. Enabled by default within aug-opt.
    pub fuse_priority_results: bool,
}

/// Counts applications of each augmented rewrite across the requested rounds.
#[derive(Debug, Clone, Copy, Default)]
pub struct AugOptRewriteStats {
    pub guarded_sel_ne1_nor: usize,
    /// Shift and shift-slice sites expanded from bounded constant choices.
    pub constant_shift_choices: usize,
    /// Split low-bit/upper-carry sums reconstructed as full-width additions.
    pub split_adders_recovered: usize,
    /// Priority encode/index/decode roundtrips replaced by one-hot wiring.
    pub priority_results_fused: usize,
    /// Low-prefix nonzero tests moved before optional negation.
    pub low_bit_nonzero_simplified: usize,
    /// Initially live Boolean roots simplified by contained-range predicates.
    pub predicate_implication_simplified: usize,
    pub lsb_of_shll: usize,
    pub eq_shll_slice_literal: usize,
    pub pow2_msb_compare_with_eq_tiebreak: usize,
    pub eq_priority_sel_to_selector_predicate: usize,
    pub eq_add_zero_to_eq_rhs_sub: usize,
    pub ne_add_all_ones_to_ne_not: usize,
    /// Signed modular increments compared strictly greater than zero.
    pub signed_increment_positive: usize,
    /// Equality tests of sums or differences that no longer propagate a carry.
    pub sum_equalities_without_carry: usize,
    pub ne_shrl_slice_known_one_shift_nonzero: usize,
    pub predicate_hoist_across_select: usize,
    pub umod_distribute_across_select: usize,
    pub selected_opposite_subtracts: usize,
    pub mask_to_sel_for_xls_opt: usize,
}

impl AugOptRewriteStats {
    pub fn total(&self) -> usize {
        self.guarded_sel_ne1_nor
            .saturating_add(self.constant_shift_choices)
            .saturating_add(self.split_adders_recovered)
            .saturating_add(self.priority_results_fused)
            .saturating_add(self.low_bit_nonzero_simplified)
            .saturating_add(self.predicate_implication_simplified)
            .saturating_add(self.lsb_of_shll)
            .saturating_add(self.eq_shll_slice_literal)
            .saturating_add(self.pow2_msb_compare_with_eq_tiebreak)
            .saturating_add(self.eq_priority_sel_to_selector_predicate)
            .saturating_add(self.eq_add_zero_to_eq_rhs_sub)
            .saturating_add(self.ne_add_all_ones_to_ne_not)
            .saturating_add(self.signed_increment_positive)
            .saturating_add(self.sum_equalities_without_carry)
            .saturating_add(self.ne_shrl_slice_known_one_shift_nonzero)
            .saturating_add(self.predicate_hoist_across_select)
            .saturating_add(self.umod_distribute_across_select)
            .saturating_add(self.selected_opposite_subtracts)
            .saturating_add(self.mask_to_sel_for_xls_opt)
    }

    fn saturating_add_assign(&mut self, other: AugOptRewriteStats) {
        self.guarded_sel_ne1_nor = self
            .guarded_sel_ne1_nor
            .saturating_add(other.guarded_sel_ne1_nor);
        self.constant_shift_choices = self
            .constant_shift_choices
            .saturating_add(other.constant_shift_choices);
        self.split_adders_recovered = self
            .split_adders_recovered
            .saturating_add(other.split_adders_recovered);
        self.priority_results_fused = self
            .priority_results_fused
            .saturating_add(other.priority_results_fused);
        self.predicate_implication_simplified = self
            .predicate_implication_simplified
            .saturating_add(other.predicate_implication_simplified);
        self.low_bit_nonzero_simplified = self
            .low_bit_nonzero_simplified
            .saturating_add(other.low_bit_nonzero_simplified);
        self.lsb_of_shll = self.lsb_of_shll.saturating_add(other.lsb_of_shll);
        self.eq_shll_slice_literal = self
            .eq_shll_slice_literal
            .saturating_add(other.eq_shll_slice_literal);
        self.pow2_msb_compare_with_eq_tiebreak = self
            .pow2_msb_compare_with_eq_tiebreak
            .saturating_add(other.pow2_msb_compare_with_eq_tiebreak);
        self.eq_priority_sel_to_selector_predicate = self
            .eq_priority_sel_to_selector_predicate
            .saturating_add(other.eq_priority_sel_to_selector_predicate);
        self.eq_add_zero_to_eq_rhs_sub = self
            .eq_add_zero_to_eq_rhs_sub
            .saturating_add(other.eq_add_zero_to_eq_rhs_sub);
        self.ne_add_all_ones_to_ne_not = self
            .ne_add_all_ones_to_ne_not
            .saturating_add(other.ne_add_all_ones_to_ne_not);
        self.signed_increment_positive = self
            .signed_increment_positive
            .saturating_add(other.signed_increment_positive);
        self.sum_equalities_without_carry = self
            .sum_equalities_without_carry
            .saturating_add(other.sum_equalities_without_carry);
        self.ne_shrl_slice_known_one_shift_nonzero = self
            .ne_shrl_slice_known_one_shift_nonzero
            .saturating_add(other.ne_shrl_slice_known_one_shift_nonzero);
        self.predicate_hoist_across_select = self
            .predicate_hoist_across_select
            .saturating_add(other.predicate_hoist_across_select);
        self.umod_distribute_across_select = self
            .umod_distribute_across_select
            .saturating_add(other.umod_distribute_across_select);
        self.selected_opposite_subtracts = self
            .selected_opposite_subtracts
            .saturating_add(other.selected_opposite_subtracts);
        self.mask_to_sel_for_xls_opt = self
            .mask_to_sel_for_xls_opt
            .saturating_add(other.mask_to_sel_for_xls_opt);
    }
}

/// Contains the optimized IR and aggregate rewrite counts for an optimizer run.
#[derive(Debug, Clone)]
pub struct AugOptRunResult {
    pub output_text: String,
    pub total_rewrites: usize,
    pub rewrite_stats: AugOptRewriteStats,
}

impl AugOptRunResult {
    pub fn rewrote(&self) -> bool {
        self.total_rewrites > 0
    }
}

impl Default for AugOptOptions {
    fn default() -> Self {
        Self {
            enable: false,
            rounds: 1,
            mode: AugOptMode::Sandwich,
            recover_split_adders: true,
            fuse_priority_results: true,
        }
    }
}

/// Runs the configured PIR/XLS pipeline using the caller's cost model.
pub fn run_aug_opt_over_ir_text(
    ir_text: &str,
    top: Option<&str>,
    options: AugOptOptions,
    evaluator: &mut dyn AugOptCostEvaluator,
) -> Result<String, String> {
    run_aug_opt_over_ir_text_with_stats(ir_text, top, options, evaluator)
        .map(|result| result.output_text)
}

/// Runs the same pipeline and reports per-rewrite counts. The evaluator is
/// shared by the initial pre-XLS phase and every requested round. Local
/// shift cost errors propagate. Whole-function cost errors keep the input.
pub fn run_aug_opt_over_ir_text_with_stats(
    ir_text: &str,
    top: Option<&str>,
    options: AugOptOptions,
    evaluator: &mut dyn AugOptCostEvaluator,
) -> Result<AugOptRunResult, String> {
    if !options.enable {
        return Ok(AugOptRunResult {
            output_text: ir_text.to_string(),
            total_rewrites: 0,
            rewrite_stats: AugOptRewriteStats::default(),
        });
    }

    let top_name = top
        .ok_or_else(|| "aug_opt: top is required".to_string())?
        .to_string();
    match options.mode {
        AugOptMode::Sandwich => {
            let initial =
                apply_pre_xls_rewrites_to_ir_text(ir_text, &top_name, options, evaluator)?;
            // Every accepted basis candidate traverses the complete sandwich.
            let mut cur_text = optimize_ir_text_preserving_extension_ops(
                &initial.output_text,
                &top_name,
                "initial",
            )?;

            let mut rewrite_stats = initial.rewrite_stats;
            let mut total_rewrites = initial.total_rewrites;
            for _round in 0..options.rounds {
                let (lowered_text, rewrites_in_round, total_in_round) =
                    apply_pir_rewrites_to_ir_text(&cur_text, &top_name, options, evaluator)?;
                let (sel_text, mask_to_sel_count) =
                    canonicalize_masks_to_sel_for_xls_opt_in_ir_text(&lowered_text, &top_name)?;
                rewrite_stats.saturating_add_assign(rewrites_in_round);
                rewrite_stats.mask_to_sel_for_xls_opt = rewrite_stats
                    .mask_to_sel_for_xls_opt
                    .saturating_add(mask_to_sel_count);
                total_rewrites = total_rewrites
                    .saturating_add(total_in_round)
                    .saturating_add(mask_to_sel_count);
                cur_text = optimize_ir_text_preserving_extension_ops(
                    &sel_text,
                    &top_name,
                    "post-rewrite",
                )?;
            }

            Ok(AugOptRunResult {
                output_text: cur_text,
                total_rewrites,
                rewrite_stats,
            })
        }
        AugOptMode::PirOnly => {
            let mut cur_text = ir_text.to_string();
            let mut rewrite_stats = AugOptRewriteStats::default();
            let mut total_rewrites = 0usize;

            // Even with zero rounds, we still want to validate the requested
            // top and ensure the emitted text marks it as top.
            if options.rounds == 0 {
                let mut pir_parser = ir_parser::Parser::new(&cur_text);
                let mut pir_pkg = pir_parser
                    .parse_and_validate_package()
                    .map_err(|e| format!("aug_opt: PIR parse/validate failed: {e}"))?;
                pir_pkg
                    .get_fn(&top_name)
                    .ok_or_else(|| format!("aug_opt: PIR package missing top fn '{top_name}'"))?;
                pir_pkg.set_top_fn(&top_name).map_err(|e| {
                    format!("aug_opt: internal error: set_top_fn('{top_name}') failed: {e}")
                })?;
                return Ok(AugOptRunResult {
                    output_text: pir_pkg.to_string(),
                    total_rewrites: 0,
                    rewrite_stats: AugOptRewriteStats::default(),
                });
            }

            for _round in 0..options.rounds {
                let (next_text, rewrites_in_round, total_in_round) =
                    apply_pir_rewrites_to_ir_text(&cur_text, &top_name, options, evaluator)?;
                rewrite_stats.saturating_add_assign(rewrites_in_round);
                total_rewrites = total_rewrites.saturating_add(total_in_round);
                cur_text = next_text;
            }
            Ok(AugOptRunResult {
                output_text: cur_text,
                total_rewrites,
                rewrite_stats,
            })
        }
    }
}

/// Applies rewrites that consume structure the initial XLS optimization can
/// erase.
///
/// Schedule passes here only when they can run without range analysis and have
/// demonstrated a benefit from running before XLS. They may also run in
/// ordinary PIR rounds to recognize forms exposed by later optimization.
fn apply_pre_xls_rewrites_to_ir_text(
    ir_text: &str,
    top_name: &str,
    options: AugOptOptions,
    evaluator: &mut dyn AugOptCostEvaluator,
) -> Result<AugOptRunResult, String> {
    let mut result = AugOptRunResult {
        output_text: ir_text.to_string(),
        total_rewrites: 0,
        rewrite_stats: AugOptRewriteStats::default(),
    };
    if options.rounds == 0 || !options.fuse_priority_results {
        return Ok(result);
    }
    let mut package = ir_parser::Parser::new(ir_text)
        .parse_and_validate_package()
        .map_err(|e| format!("aug_opt: PIR parse/validate before initial XLS failed: {e}"))?;
    let mut function = package
        .get_fn(top_name)
        .ok_or_else(|| format!("aug_opt: PIR package missing top fn '{top_name}'"))?
        .clone();

    // Priority-result fusion consumes affine decoders and scalar predicates
    // before XLS narrows arithmetic or distributes predicate masks.
    result.rewrite_stats.priority_results_fused =
        crate::passes::priority_result_fusion::rewrite_with_evaluator(&mut function, &mut |f| {
            evaluator.estimate_function(f)
        });
    result.total_rewrites = result.rewrite_stats.total();
    if result.rewrote() {
        replace_top_and_validate(&mut package, function)?;
        result.output_text = package.to_string();
    }
    Ok(result)
}

fn apply_pir_rewrites_to_ir_text(
    ir_text: &str,
    top_name: &str,
    options: AugOptOptions,
    evaluator: &mut dyn AugOptCostEvaluator,
) -> Result<(String, AugOptRewriteStats, usize), String> {
    // Parse with PIR, apply basis-only rewrites to the top function.
    let mut pir_parser = ir_parser::Parser::new(ir_text);
    let mut pir_pkg = pir_parser
        .parse_and_validate_package()
        .map_err(|e| format!("aug_opt: PIR parse/validate failed: {e}"))?;

    let top_fn = pir_pkg
        .get_fn(top_name)
        .ok_or_else(|| format!("aug_opt: PIR package missing top fn '{top_name}'"))?;

    let wrapped_ir_text = pir_pkg
        .emit_ir(IrFormat::XLS_COMPATIBLE_WITH_FFI)
        .map_err(|e| format!("aug_opt: FFI-wrap extensions for analysis failed: {e}"))?;
    let range_info = IrRangeInfo::from_xls_ir_text(&wrapped_ir_text, top_fn)
        .map_err(|e| format!("aug_opt: {e}"))?;

    let (rewritten_top, rewrites_in_round, total_in_round) =
        apply_basis_rewrites_to_fn(top_fn, Some(range_info.as_ref()), options, evaluator)?;

    replace_top_and_validate(&mut pir_pkg, rewritten_top)?;

    Ok((pir_pkg.to_string(), rewrites_in_round, total_in_round))
}

fn canonicalize_masks_to_sel_for_xls_opt_in_ir_text(
    ir_text: &str,
    top_name: &str,
) -> Result<(String, usize), String> {
    let mut pir_parser = ir_parser::Parser::new(ir_text);
    let mut pir_pkg = pir_parser.parse_and_validate_package().map_err(|e| {
        format!("aug_opt: PIR parse/validate failed before mask-to-sel canonicalization: {e}")
    })?;

    let mut rewritten_top = pir_pkg
        .get_fn(top_name)
        .ok_or_else(|| format!("aug_opt: PIR package missing top fn '{top_name}'"))?
        .clone();

    let rewrite_count = canonicalize_exact_masks_to_sel_for_xls_opt(&mut rewritten_top);
    ir_utils::compact_and_toposort_in_place(&mut rewritten_top).map_err(|e| {
        format!("aug_opt: compact/toposort after mask-to-sel canonicalization failed: {e}")
    })?;

    replace_top_and_validate(&mut pir_pkg, rewritten_top)?;

    Ok((pir_pkg.to_string(), rewrite_count))
}

/// Installs a rewritten top with unique package IDs and validates its callees.
fn replace_top_and_validate(pkg: &mut ir::Package, mut top: ir::Fn) -> Result<(), String> {
    let occupied_ids: HashSet<_> = pkg
        .members
        .iter()
        .filter(|member| !matches!(member, ir::PackageMember::Function(f) if f.name == top.name))
        .flat_map(|member| &member.graph().nodes)
        .filter(|node| !matches!(node.payload, NodePayload::Nil))
        .map(|node| node.text_id)
        .collect();
    let mut max_id = package_max_emitted_node_id(pkg)
        .max(top.nodes.iter().map(|node| node.text_id).max().unwrap_or(0));
    // Function-local rewrites can allocate IDs used by another member. Keep
    // existing IDs stable and move only collisions above both ID ranges.
    for node in &mut top.nodes {
        if !matches!(node.payload, NodePayload::Nil) && occupied_ids.contains(&node.text_id) {
            node.text_id = ir_utils::allocate_node_id(&mut max_id);
        }
    }
    let name = top.name.clone();
    *pkg.get_fn_mut(&name)
        .ok_or_else(|| format!("aug_opt: PIR package missing top fn '{name}'"))? = top;
    pkg.set_top_fn(&name)
        .map_err(|e| format!("aug_opt: set_top_fn('{name}') failed: {e}"))?;
    // Invokes and loop bodies need their original package's signatures.
    verify_package(pkg).map_err(|e| format!("aug_opt: rewritten package failed validation: {e}"))
}

fn optimize_ir_text_preserving_extension_ops(
    ir_text: &str,
    top_name: &str,
    phase: &str,
) -> Result<String, String> {
    let mut pir_parser = ir_parser::Parser::new(ir_text);
    let mut pir_pkg = pir_parser
        .parse_and_validate_package()
        .map_err(|e| format!("aug_opt: PIR parse/validate failed: {e}"))?;
    pir_pkg
        .get_fn(top_name)
        .ok_or_else(|| format!("aug_opt: PIR package missing top fn '{top_name}'"))?;
    pir_pkg
        .set_top_fn(top_name)
        .map_err(|e| format!("aug_opt: internal error: set_top_fn('{top_name}') failed: {e}"))?;

    let wrapped_ir_text = pir_pkg
        .emit_ir(IrFormat::XLS_COMPATIBLE_WITH_FFI)
        .map_err(|e| format!("aug_opt: FFI-wrap extensions before {phase} opt failed: {e}"))?;

    let mut xls_pkg = xlsynth::IrPackage::parse_ir(&wrapped_ir_text, None)
        .map_err(|e| format!("aug_opt: xlsynth parse_ir ({phase}) failed: {e}"))?;
    xls_pkg
        .set_top_by_name(top_name)
        .map_err(|e| format!("aug_opt: set_top_by_name('{top_name}') failed: {e}"))?;
    xls_pkg = xlsynth::optimize_ir(&xls_pkg, top_name)
        .map_err(|e| format!("aug_opt: optimize_ir {phase} failed: {e}"))?;

    let optimized_ir_text = xls_pkg.to_string();
    let mut optimized_pir_parser = ir_parser::Parser::new(&optimized_ir_text);
    let mut optimized_pir_pkg = optimized_pir_parser
        .parse_and_validate_package()
        .map_err(|e| format!("aug_opt: PIR parse/validate after {phase} opt failed: {e}"))?;
    optimized_pir_pkg
        .set_top_fn(top_name)
        .map_err(|e| format!("aug_opt: internal error: set_top_fn('{top_name}') failed: {e}"))?;
    Ok(optimized_pir_pkg.to_string())
}

fn apply_basis_rewrites_to_fn(
    f: &ir::Fn,
    range_info: Option<&IrRangeInfo>,
    options: AugOptOptions,
    evaluator: &mut dyn AugOptCostEvaluator,
) -> Result<(ir::Fn, AugOptRewriteStats, usize), String> {
    let mut cloned = f.clone();
    let mut stats = AugOptRewriteStats::default();
    // Preserve common-source witnesses before arithmetic equality rewriting.
    // This pass changes equivalent payloads without renumbering nodes, so the
    // current round's range facts remain valid.
    stats.predicate_implication_simplified =
        crate::passes::predicate_implication::rewrite(&mut cloned);
    stats.guarded_sel_ne1_nor = rewrite_guarded_sel_ne_literal1_nor(&mut cloned);
    let affine_shift_amount = rewrite_affine_shift_amounts(&mut cloned);
    stats.lsb_of_shll = rewrite_lsb_of_shll_via_shift_is_zero(&mut cloned);
    stats.eq_shll_slice_literal = rewrite_eq_shll_slice_literal_to_shift_terms(&mut cloned);
    stats.pow2_msb_compare_with_eq_tiebreak =
        rewrite_pow2_msb_compare_with_eq_tiebreak(&mut cloned);
    stats.eq_priority_sel_to_selector_predicate =
        rewrite_eq_priority_sel_to_selector_predicate(&mut cloned, range_info);
    stats.eq_add_zero_to_eq_rhs_sub = rewrite_eq_add_zero_to_eq_rhs_sub(&mut cloned);
    stats.ne_add_all_ones_to_ne_not = rewrite_ne_add_all_ones_to_ne_not(&mut cloned);
    stats.signed_increment_positive = rewrite_signed_increment_positive(&mut cloned);
    // Distribute unsigned mod across selectors so each arm can be folded by
    // downstream optimization (e.g. when divisors are constants).
    stats.umod_distribute_across_select = rewrite_umod_distribute_across_select(&mut cloned);
    // Hoist predicate reductions/comparisons across sel/priority_sel first so
    // downstream rewrites can see through the selector.
    stats.predicate_hoist_across_select = rewrite_predicate_hoist_across_select(&mut cloned);
    stats.selected_opposite_subtracts = rewrite_selected_opposite_subtracts(&mut cloned);
    stats.ne_shrl_slice_known_one_shift_nonzero =
        rewrite_ne_shrl_slice_known_one_shift_nonzero(&mut cloned, range_info);
    if options.recover_split_adders {
        stats.split_adders_recovered = rewrite_split_adders(&mut cloned);
    }
    // Recovered additions and the equality normalizations above can expose
    // more sites, so this follows them.
    stats.sum_equalities_without_carry =
        crate::passes::sum_equality::rewrite_with_evaluator(&mut cloned, &mut |function| {
            evaluator.estimate_function(function)
        });
    // Candidate construction compacts the graph; run it after all consumers of
    // the original range facts. The next round rebuilds its analysis.
    stats.constant_shift_choices = rewrite_constant_shift_choices_with_evaluator(
        &mut cloned,
        ConstantShiftChoiceLimits::default(),
        evaluator,
    )?;
    if options.fuse_priority_results {
        stats.priority_results_fused =
            crate::passes::priority_result_fusion::rewrite_with_evaluator(
                &mut cloned,
                &mut |function| evaluator.estimate_function(function),
            );
    }
    stats.low_bit_nonzero_simplified =
        crate::passes::low_bit_nonzero::rewrite_with_evaluator(&mut cloned, &mut |function| {
            evaluator.estimate_function(function)
        });
    let total_rewrites = stats.total().saturating_add(affine_shift_amount);
    // Ensure textual IR is defs-before-uses by reordering body nodes into a
    // topological order (while preserving PIR layout invariants). This makes
    // it safe for rewrites to append new nodes.
    ir_utils::compact_and_toposort_in_place(&mut cloned)
        .expect("aug_opt: compact_and_toposort_in_place failed");
    Ok((cloned, stats, total_rewrites))
}

fn push_ubits_literal(f: &mut ir::Fn, w: usize, v: u64) -> NodeRef {
    let ty = Type::Bits(w);
    let lit = IrValue::make_ubits(w, v).expect("ubits literal construction should succeed");
    push_node(f, ty, NodePayload::Literal(lit))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExactMaskPolarity {
    NonzeroWhenPredicateZero,
    NonzeroWhenPredicateOne,
}

/// Returns whether `root` has `needle` in its transitive operand cone.
fn node_transitively_depends_on(f: &ir::Fn, root: NodeRef, needle: NodeRef) -> bool {
    if root.index >= f.nodes.len() || needle.index >= f.nodes.len() {
        return false;
    }
    if root == needle {
        return true;
    }

    let mut visited = vec![false; f.nodes.len()];
    let mut stack = vec![root];
    while let Some(current) = stack.pop() {
        if current.index >= f.nodes.len() || visited[current.index] {
            continue;
        }
        visited[current.index] = true;

        for operand in ir_utils::operands(&f.get_node(current).payload) {
            if operand == needle {
                return true;
            }
            if operand.index < f.nodes.len() && !visited[operand.index] {
                stack.push(operand);
            }
        }
    }

    false
}

fn not_of_bits1(f: &ir::Fn, nr: NodeRef) -> Option<NodeRef> {
    if f.get_node_ty(nr) != &Type::Bits(1) {
        return None;
    }
    let NodePayload::Unop(Unop::Not, arg) = f.get_node(nr).payload.clone() else {
        return None;
    };
    if f.get_node_ty(arg) == &Type::Bits(1) {
        Some(arg)
    } else {
        None
    }
}

fn exact_mask_predicate_for_xls_opt(
    f: &ir::Fn,
    nr: NodeRef,
    width: usize,
) -> Option<(NodeRef, ExactMaskPolarity)> {
    if width == 0 || f.get_node_ty(nr) != &Type::Bits(width) {
        return None;
    }

    if width == 1 {
        if let Some(predicate) = not_of_bits1(f, nr) {
            return Some((predicate, ExactMaskPolarity::NonzeroWhenPredicateZero));
        }
        return Some((nr, ExactMaskPolarity::NonzeroWhenPredicateOne));
    }

    let NodePayload::SignExt { arg, new_bit_count } = f.get_node(nr).payload.clone() else {
        return None;
    };
    if new_bit_count != width {
        return None;
    }

    if let Some(predicate) = not_of_bits1(f, arg) {
        return Some((predicate, ExactMaskPolarity::NonzeroWhenPredicateZero));
    }
    if f.get_node_ty(arg) == &Type::Bits(1) {
        Some((arg, ExactMaskPolarity::NonzeroWhenPredicateOne))
    } else {
        None
    }
}

fn and_feeds_another_and(f: &ir::Fn, and_ref: NodeRef, original_len: usize) -> bool {
    f.nodes
        .iter()
        .take(original_len)
        .enumerate()
        .any(|(idx, node)| {
            idx != and_ref.index
                && matches!(
                    &node.payload,
                    NodePayload::Nary(NaryOp::And, operands) if operands.contains(&and_ref)
                )
        })
}

/// Canonicalize exact AND mask forms back to `sel` just before XLS opt.
fn canonicalize_exact_masks_to_sel_for_xls_opt(f: &mut ir::Fn) -> usize {
    let original_len = f.nodes.len();
    let mut rewrites = 0usize;

    for node_index in 0..original_len {
        let width = match &f.nodes[node_index].ty {
            Type::Bits(width) => *width,
            _ => continue,
        };
        if width == 0 {
            continue;
        }

        let NodePayload::Nary(NaryOp::And, operands) = f.nodes[node_index].payload.clone() else {
            continue;
        };
        if operands.len() != 2 {
            continue;
        }

        let and_ref = NodeRef { index: node_index };
        if and_feeds_another_and(f, and_ref, original_len) {
            continue;
        }

        let candidates = [(operands[0], operands[1]), (operands[1], operands[0])];
        let mut matched: Option<(NodeRef, NodeRef, ExactMaskPolarity)> = None;
        for (maybe_mask, value) in candidates {
            if f.get_node_ty(value) != &Type::Bits(width) {
                continue;
            }

            let Some((predicate, polarity)) =
                exact_mask_predicate_for_xls_opt(f, maybe_mask, width)
            else {
                continue;
            };
            if !node_transitively_depends_on(f, value, predicate) {
                continue;
            }

            matched = Some((predicate, value, polarity));
            break;
        }

        let Some((predicate, value, polarity)) = matched else {
            continue;
        };

        let zero = push_ubits_literal(f, width, 0);
        let cases = match polarity {
            ExactMaskPolarity::NonzeroWhenPredicateZero => vec![value, zero],
            ExactMaskPolarity::NonzeroWhenPredicateOne => vec![zero, value],
        };
        f.nodes[node_index].payload = NodePayload::Sel {
            selector: predicate,
            cases,
            default: None,
        };
        f.nodes[node_index].ty = Type::Bits(width);
        rewrites += 1;
    }

    rewrites
}

fn is_ubits_literal_1_of_width(f: &ir::Fn, nr: NodeRef, w: usize) -> bool {
    let node = f.get_node(nr);
    if node.ty != Type::Bits(w) {
        return false;
    }
    let NodePayload::Literal(v) = &node.payload else {
        return false;
    };
    v.to_u64().ok() == Some(1)
}

/// Rewrite:
///
/// `bit_slice(shll(x, s), start=0, width=1)`
///   →
/// `and(bit_slice(x, start=0, width=1), eq(s, literal(0)))`
///
/// Intuition: the LSB of a left-shifted value is preserved iff the shift amount
/// is zero; otherwise it is forced to zero.
fn rewrite_lsb_of_shll_via_shift_is_zero(f: &mut ir::Fn) -> usize {
    let mut rewrites = 0usize;

    for slice_index in 0..f.nodes.len() {
        let NodePayload::BitSlice { arg, start, width } = f.nodes[slice_index].payload.clone()
        else {
            continue;
        };
        if start != 0 || width != 1 {
            continue;
        }
        if f.nodes[slice_index].ty != Type::Bits(1) {
            continue;
        }

        let (x, s) = match f.get_node(arg).payload.clone() {
            NodePayload::Binop(Binop::Shll, x, s) => (x, s),
            _ => continue,
        };
        let w_x = f.get_node_ty(x).bit_count();
        if w_x == 0 {
            continue;
        }

        // Build: bit_slice(x, start=0, width=1)
        let slice_x = push_node(
            f,
            Type::Bits(1),
            NodePayload::BitSlice {
                arg: x,
                start: 0,
                width: 1,
            },
        );

        // Build: eq(s, 0) with a literal of the same width as s.
        let w_s = f.get_node_ty(s).bit_count();
        if w_s == 0 {
            continue;
        }
        let lit0 = push_ubits_literal(f, w_s, 0);
        let eq_s0 = push_node(f, Type::Bits(1), NodePayload::Binop(Binop::Eq, s, lit0));

        // Rewrite the bit_slice node in-place.
        f.nodes[slice_index].payload = NodePayload::Nary(NaryOp::And, vec![slice_x, eq_s0]);
        f.nodes[slice_index].ty = Type::Bits(1);

        rewrites += 1;
    }

    rewrites
}

/// Prevent pathological OR-term blowups for wide shll-slice literal compares.
///
/// Characterization sweeps (Feb 2026) across non-zero starts/literals and wider
/// shift amounts showed generalized expansion improving gate QoR for sampled
/// cases; this cap is retained primarily to bound compile-time IR growth.
const EQ_SHLL_SLICE_LITERAL_MAX_SHIFT_CASE_TERMS: usize = 64;

/// Returns a saturating upper bound for the number of distinct values a
/// `bits[width]` shift operand can represent (`2^width`).
///
/// This helper is intentionally host-sized (`usize`) because it is used only
/// for rewrite-cost estimation (how many shift cases we might enumerate), not
/// for IR value semantics. IR values themselves remain width-agnostic
/// elsewhere.
fn host_shift_value_domain_size_upper_bound(width: usize) -> usize {
    u32::try_from(width)
        .ok()
        .and_then(|w| 1usize.checked_shl(w))
        .unwrap_or(usize::MAX)
}

/// Returns whether a host-sized non-negative integer can be represented in
/// `bits[width]`, without panicking on large `width`.
///
/// This is a guard for constructing shift-literal constants from host indices.
/// When `width` exceeds host integer width, every `usize` value trivially fits.
fn host_usize_value_fits_in_bits_width(value: usize, width: usize) -> bool {
    if width == 0 {
        return value == 0;
    }
    u32::try_from(width)
        .ok()
        .and_then(|w| 1usize.checked_shl(w))
        .map(|limit| value < limit)
        // When width exceeds host usize bit-width, any usize value fits.
        .unwrap_or(true)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShiftKind {
    Shll,
    Shrl,
    Shra,
}

fn shift_kind_from_binop(binop: Binop) -> Option<ShiftKind> {
    match binop {
        Binop::Shll => Some(ShiftKind::Shll),
        Binop::Shrl => Some(ShiftKind::Shrl),
        Binop::Shra => Some(ShiftKind::Shra),
        _ => None,
    }
}

fn is_bits_w(f: &ir::Fn, nr: NodeRef, w: usize) -> bool {
    f.get_node_ty(nr) == &Type::Bits(w)
}

fn push_zero_bits_literal(f: &mut ir::Fn, width: usize) -> NodeRef {
    push_ubits_literal(f, width, 0)
}

fn make_concat_or_single(f: &mut ir::Fn, ty: Type, operands: Vec<NodeRef>) -> NodeRef {
    match operands.as_slice() {
        [] => push_zero_bits_literal(f, 0),
        [only] => *only,
        _ => push_node(f, ty, NodePayload::Nary(NaryOp::Concat, operands)),
    }
}

fn make_constant_shra_fill_expr(f: &mut ir::Fn, arg: NodeRef, width: usize) -> NodeRef {
    let arg_width = f.get_node_ty(arg).bit_count();
    if width == 0 {
        return push_zero_bits_literal(f, 0);
    }
    if arg_width == 0 {
        return push_zero_bits_literal(f, width);
    }
    let sign = push_node(
        f,
        Type::Bits(1),
        NodePayload::BitSlice {
            arg,
            start: arg_width - 1,
            width: 1,
        },
    );
    if width == 1 {
        return sign;
    }
    push_node(
        f,
        Type::Bits(width),
        NodePayload::SignExt {
            arg: sign,
            new_bit_count: width,
        },
    )
}

fn make_constant_shift_expr(
    f: &mut ir::Fn,
    kind: ShiftKind,
    arg: NodeRef,
    shift: usize,
) -> NodeRef {
    let arg_width = f.get_node_ty(arg).bit_count();
    if shift == 0 {
        return arg;
    }
    if arg_width == 0 {
        return push_zero_bits_literal(f, 0);
    }

    match kind {
        ShiftKind::Shrl => {
            if shift >= arg_width {
                return push_zero_bits_literal(f, arg_width);
            }
            let shifted_width = arg_width - shift;
            let shifted_slice = push_node(
                f,
                Type::Bits(shifted_width),
                NodePayload::BitSlice {
                    arg,
                    start: shift,
                    width: shifted_width,
                },
            );
            let zero_prefix = push_zero_bits_literal(f, shift);
            make_concat_or_single(f, Type::Bits(arg_width), vec![zero_prefix, shifted_slice])
        }
        ShiftKind::Shll => {
            if shift >= arg_width {
                return push_zero_bits_literal(f, arg_width);
            }
            let shifted_width = arg_width - shift;
            let shifted_slice = push_node(
                f,
                Type::Bits(shifted_width),
                NodePayload::BitSlice {
                    arg,
                    start: 0,
                    width: shifted_width,
                },
            );
            let zero_suffix = push_zero_bits_literal(f, shift);
            make_concat_or_single(f, Type::Bits(arg_width), vec![shifted_slice, zero_suffix])
        }
        ShiftKind::Shra => {
            if shift >= arg_width {
                return make_constant_shra_fill_expr(f, arg, arg_width);
            }
            let shifted_width = arg_width - shift;
            let shifted_slice = push_node(
                f,
                Type::Bits(shifted_width),
                NodePayload::BitSlice {
                    arg,
                    start: shift,
                    width: shifted_width,
                },
            );
            let sign_prefix = make_constant_shra_fill_expr(f, arg, shift);
            make_concat_or_single(f, Type::Bits(arg_width), vec![sign_prefix, shifted_slice])
        }
    }
}

fn make_constant_shift_bit_slice_expr(
    f: &mut ir::Fn,
    kind: ShiftKind,
    arg: NodeRef,
    shift: usize,
    start: usize,
    width: usize,
) -> NodeRef {
    let arg_width = f.get_node_ty(arg).bit_count();
    if width == 0 {
        return push_zero_bits_literal(f, 0);
    }

    match kind {
        ShiftKind::Shrl => {
            let Some(source_start) = start.checked_add(shift) else {
                return push_zero_bits_literal(f, width);
            };
            if source_start >= arg_width {
                return push_zero_bits_literal(f, width);
            }
            let valid_width = std::cmp::min(width, arg_width - source_start);
            if valid_width == width {
                if source_start == 0 && width == arg_width {
                    return arg;
                }
                return push_node(
                    f,
                    Type::Bits(width),
                    NodePayload::BitSlice {
                        arg,
                        start: source_start,
                        width,
                    },
                );
            }

            let payload_bits = push_node(
                f,
                Type::Bits(valid_width),
                NodePayload::BitSlice {
                    arg,
                    start: source_start,
                    width: valid_width,
                },
            );
            let zero_prefix = push_zero_bits_literal(f, width - valid_width);
            make_concat_or_single(f, Type::Bits(width), vec![zero_prefix, payload_bits])
        }
        ShiftKind::Shll => {
            let slice_end = start.saturating_add(width);
            let source_start = start.saturating_sub(shift);
            let source_end = slice_end.saturating_sub(shift).min(arg_width);
            let low_zero_width = shift.saturating_sub(start).min(width);
            if source_end <= source_start {
                return push_zero_bits_literal(f, width);
            }
            let payload_width = source_end - source_start;
            let high_zero_width = width - low_zero_width - payload_width;
            let payload_bits = if source_start == 0 && payload_width == arg_width {
                arg
            } else {
                push_node(
                    f,
                    Type::Bits(payload_width),
                    NodePayload::BitSlice {
                        arg,
                        start: source_start,
                        width: payload_width,
                    },
                )
            };

            let mut parts = Vec::new();
            if high_zero_width != 0 {
                parts.push(push_zero_bits_literal(f, high_zero_width));
            }
            parts.push(payload_bits);
            if low_zero_width != 0 {
                parts.push(push_zero_bits_literal(f, low_zero_width));
            }
            make_concat_or_single(f, Type::Bits(width), parts)
        }
        ShiftKind::Shra => {
            let Some(source_start) = start.checked_add(shift) else {
                return make_constant_shra_fill_expr(f, arg, width);
            };
            if source_start >= arg_width {
                return make_constant_shra_fill_expr(f, arg, width);
            }
            let payload_width = std::cmp::min(width, arg_width - source_start);
            if payload_width == width {
                if source_start == 0 && width == arg_width {
                    return arg;
                }
                return push_node(
                    f,
                    Type::Bits(width),
                    NodePayload::BitSlice {
                        arg,
                        start: source_start,
                        width,
                    },
                );
            }

            let payload_bits = push_node(
                f,
                Type::Bits(payload_width),
                NodePayload::BitSlice {
                    arg,
                    start: source_start,
                    width: payload_width,
                },
            );
            let sign_prefix = make_constant_shra_fill_expr(f, arg, width - payload_width);
            make_concat_or_single(f, Type::Bits(width), vec![sign_prefix, payload_bits])
        }
    }
}

fn one_bit_affine_flag(f: &ir::Fn, nr: NodeRef, amount_width: usize) -> Option<NodeRef> {
    if amount_width == 1 && is_bits_w(f, nr, 1) {
        return Some(nr);
    }
    match f.get_node(nr).payload.clone() {
        NodePayload::ZeroExt { arg, new_bit_count }
            if new_bit_count == amount_width && is_bits_w(f, arg, 1) =>
        {
            Some(arg)
        }
        NodePayload::Nary(NaryOp::Concat, operands) => {
            let (&flag, high_operands) = operands.split_last()?;
            if !is_bits_w(f, flag, 1) {
                return None;
            }
            let total_width: usize = operands
                .iter()
                .map(|op| f.get_node_ty(*op).bit_count())
                .sum();
            if total_width != amount_width {
                return None;
            }
            high_operands
                .iter()
                .all(|op| literal_bits(f, *op).is_some_and(|bits| bits.is_zero()))
                .then_some(flag)
        }
        _ => None,
    }
}

fn increment_mod_bits_width(value: usize, width: usize) -> Option<usize> {
    let Some(incremented) = value.checked_add(1) else {
        return (width == usize::BITS as usize).then_some(0);
    };
    if host_usize_value_fits_in_bits_width(incremented, width) {
        Some(incremented)
    } else {
        Some(0)
    }
}

fn one_bit_affine_shift_amount(f: &ir::Fn, amount: NodeRef) -> Option<(NodeRef, usize, usize)> {
    let Type::Bits(amount_width) = f.get_node_ty(amount) else {
        return None;
    };
    let NodePayload::Binop(Binop::Add, lhs, rhs) = f.get_node(amount).payload.clone() else {
        return None;
    };
    if !is_bits_w(f, lhs, *amount_width) || !is_bits_w(f, rhs, *amount_width) {
        return None;
    }
    for (maybe_flag_ext, maybe_k) in [(lhs, rhs), (rhs, lhs)] {
        let Some(flag) = one_bit_affine_flag(f, maybe_flag_ext, *amount_width) else {
            continue;
        };
        let Some(k) = literal_usize_value(f, maybe_k) else {
            continue;
        };
        let Some(k_when_flag_one) = increment_mod_bits_width(k, *amount_width) else {
            continue;
        };
        return Some((flag, k, k_when_flag_one));
    }
    None
}

/// Rewrite one-bit affine shift amounts into explicit finite choices:
///
/// `shift(x, add(zext(flag), k))`
///   →
/// `sel(flag, cases=[shift(x, k), shift(x, (k + 1) mod 2^amount_w)])`
///
/// This is a basis-op rewrite: it exposes the actual two-valued behavior of the
/// amount expression and lets downstream optimization avoid full dynamic shift
/// cones. "Affine" here means the unsigned natural-number amount is `k +
/// 1*flag` before fixed-width truncation; if `k + 1` wraps in the amount type,
/// the `flag=1` shift amount is `0`.
fn rewrite_affine_shift_amounts(f: &mut ir::Fn) -> usize {
    let mut rewrites = 0usize;
    let original_len = f.nodes.len();

    for node_index in 0..original_len {
        let NodePayload::BitSlice { arg, start, width } = f.nodes[node_index].payload.clone()
        else {
            continue;
        };
        let NodePayload::Binop(binop, shift_arg, amount) = f.get_node(arg).payload.clone() else {
            continue;
        };
        let Some(kind) = shift_kind_from_binop(binop) else {
            continue;
        };
        let Some((flag, k, k_when_flag_one)) = one_bit_affine_shift_amount(f, amount) else {
            continue;
        };
        let case_k = make_constant_shift_bit_slice_expr(f, kind, shift_arg, k, start, width);
        let case_flag_one =
            make_constant_shift_bit_slice_expr(f, kind, shift_arg, k_when_flag_one, start, width);
        f.nodes[node_index].payload = NodePayload::Sel {
            selector: flag,
            cases: vec![case_k, case_flag_one],
            default: None,
        };
        f.nodes[node_index].ty = Type::Bits(width);
        rewrites += 1;
    }

    let users = ir_utils::compute_users(f);
    for node_index in 0..original_len {
        let nr = NodeRef { index: node_index };
        if f.ret_node_ref != Some(nr) && users.get(&nr).is_none_or(|users| users.is_empty()) {
            continue;
        }
        let NodePayload::Binop(binop, arg, amount) = f.nodes[node_index].payload.clone() else {
            continue;
        };
        let Some(kind) = shift_kind_from_binop(binop) else {
            continue;
        };
        let Some((flag, k, k_when_flag_one)) = one_bit_affine_shift_amount(f, amount) else {
            continue;
        };
        let case_k = make_constant_shift_expr(f, kind, arg, k);
        let case_flag_one = make_constant_shift_expr(f, kind, arg, k_when_flag_one);
        let ty = f.nodes[node_index].ty.clone();
        f.nodes[node_index].payload = NodePayload::Sel {
            selector: flag,
            cases: vec![case_k, case_flag_one],
            default: None,
        };
        f.nodes[node_index].ty = ty;
        rewrites += 1;
    }

    rewrites
}

/// Rewrite a constant compare over a left-shifted slice into explicit
/// shift-case terms:
///
/// `eq(bit_slice(shll(x, s), start=S, width=W), C)`
///   →
/// `or_k and(eq(s, k), guards_for_k)`
///
/// where each `k` term captures one exact shift amount that can match `C`:
/// - if `k <= S`, the compared window is `bit_slice(x, start=S-k, width=W)`
/// - if `k > S`, the low `k-S` bits of `C` must be zero, and only the upper
///   `W-(k-S)` bits are compared against `bit_slice(x, start=0,
///   width=W-(k-S))`.
///
/// This makes shifter behavior explicit and often exposes simpler predicate
/// structure for downstream optimization / gatify.
fn rewrite_eq_shll_slice_literal_to_shift_terms(f: &mut ir::Fn) -> usize {
    let mut rewrites = 0usize;

    for eq_index in 0..f.nodes.len() {
        let NodePayload::Binop(Binop::Eq, a, b) = f.nodes[eq_index].payload.clone() else {
            continue;
        };

        let candidates = [(a, b), (b, a)];
        let mut matched: Option<(NodeRef, NodeRef, usize, usize, NodeRef)> = None;
        // (x, s, start, width, lit_nr)

        for (maybe_slice, maybe_lit) in candidates {
            let NodePayload::BitSlice { arg, start, width } =
                f.get_node(maybe_slice).payload.clone()
            else {
                continue;
            };
            if width == 0 {
                continue;
            }
            let NodePayload::Binop(Binop::Shll, x, s) = f.get_node(arg).payload.clone() else {
                continue;
            };
            if !matches!(f.get_node(maybe_lit).payload, NodePayload::Literal(_)) {
                continue;
            }
            if f.get_node_ty(maybe_slice) != &Type::Bits(width)
                || f.get_node_ty(maybe_lit) != &Type::Bits(width)
            {
                continue;
            }
            matched = Some((x, s, start, width, maybe_lit));
            break;
        }

        let Some((x, s, start, width, lit_nr)) = matched else {
            continue;
        };

        let w_x = f.get_node_ty(x).bit_count();
        if w_x < start.saturating_add(width) {
            continue;
        }
        let w_s = f.get_node_ty(s).bit_count();
        if w_s == 0 {
            continue;
        }
        let shift_case_space = start.saturating_add(width);
        let shift_domain_upper = host_shift_value_domain_size_upper_bound(w_s);
        let shift_eq_term_upper = shift_case_space.min(shift_domain_upper);
        let high_shift_tail_upper = if literal_low_bits_are_zero(f, lit_nr, width)
            && host_usize_value_fits_in_bits_width(shift_case_space, w_s)
            && u64::try_from(shift_case_space).is_ok()
        {
            1usize
        } else {
            0usize
        };
        let term_upper_bound = shift_eq_term_upper.saturating_add(high_shift_tail_upper);
        if term_upper_bound > EQ_SHLL_SLICE_LITERAL_MAX_SHIFT_CASE_TERMS {
            log::debug!(
                "aug_opt: skipping eq_shll_slice_literal rewrite at node {} due to estimated term expansion > cap (estimate={} cap={})",
                f.nodes[eq_index].text_id,
                term_upper_bound,
                EQ_SHLL_SLICE_LITERAL_MAX_SHIFT_CASE_TERMS
            );
            continue;
        }

        let mut terms = Vec::new();
        // Only iterate representable shift values for `s`; larger `k` can never
        // satisfy `eq(s, k)` and would only add compile-time work.
        for k in 0..shift_eq_term_upper {
            let Ok(k_u64) = u64::try_from(k) else {
                continue;
            };
            let truncated = k.saturating_sub(start);
            if truncated >= width {
                continue;
            }
            if !literal_low_bits_are_zero(f, lit_nr, truncated) {
                continue;
            }

            let shift_k_lit = push_ubits_literal(f, w_s, k_u64);
            let s_eq_k = push_node(
                f,
                Type::Bits(1),
                NodePayload::Binop(Binop::Eq, s, shift_k_lit),
            );

            let compared_width = width.saturating_sub(truncated);
            let term = if compared_width == 0 {
                // Safe to omit the data-compare arm when no payload bits
                // remain.
                s_eq_k
            } else {
                let x_slice = push_node(
                    f,
                    Type::Bits(compared_width),
                    NodePayload::BitSlice {
                        arg: x,
                        start: start.saturating_sub(k),
                        width: compared_width,
                    },
                );
                let lit_slice = if truncated == 0 {
                    lit_nr
                } else {
                    push_node(
                        f,
                        Type::Bits(compared_width),
                        NodePayload::BitSlice {
                            arg: lit_nr,
                            start: truncated,
                            width: compared_width,
                        },
                    )
                };
                let slice_eq = push_node(
                    f,
                    Type::Bits(1),
                    NodePayload::Binop(Binop::Eq, x_slice, lit_slice),
                );
                push_node(
                    f,
                    Type::Bits(1),
                    NodePayload::Nary(NaryOp::And, vec![s_eq_k, slice_eq]),
                )
            };
            terms.push(term);
        }
        // If the compared literal has zeros for all bits in the sliced window,
        // then any sufficiently large shift (that fully moves the window beyond
        // available payload bits) also satisfies the equality.
        if literal_low_bits_are_zero(f, lit_nr, width) {
            let limit = start.saturating_add(width);
            if host_usize_value_fits_in_bits_width(limit, w_s) {
                let Ok(limit_u64) = u64::try_from(limit) else {
                    continue;
                };
                let shift_limit_lit = push_ubits_literal(f, w_s, limit_u64);
                let s_ge_limit = push_node(
                    f,
                    Type::Bits(1),
                    NodePayload::Binop(Binop::Uge, s, shift_limit_lit),
                );
                terms.push(s_ge_limit);
            }
        }

        if terms.is_empty() {
            continue;
        }

        f.nodes[eq_index].payload = if terms.len() == 1 {
            NodePayload::Unop(Unop::Identity, terms[0])
        } else {
            NodePayload::Nary(NaryOp::Or, terms)
        };
        f.nodes[eq_index].ty = Type::Bits(1);
        rewrites += 1;
    }

    rewrites
}

fn literal_one_hot_index(v: &IrValue) -> Option<usize> {
    let Ok(bits) = v.to_bits() else {
        return None;
    };
    let w = bits.get_bit_count();
    if w == 0 {
        return None;
    }
    let mut found: Option<usize> = None;
    for i in 0..w {
        if bits.get_bit(i).unwrap_or(false) {
            if found.is_some() {
                return None;
            }
            found = Some(i);
        }
    }
    found
}

fn literals_equal_bits(a: &IrValue, b: &IrValue) -> bool {
    match (a.to_bits(), b.to_bits()) {
        (Ok(ab), Ok(bb)) => ab == bb,
        _ => false,
    }
}

fn eq_against_literal(f: &ir::Fn, nr: NodeRef) -> Option<(NodeRef, NodeRef, IrValue)> {
    let NodePayload::Binop(Binop::Eq, a, b) = f.get_node(nr).payload.clone() else {
        return None;
    };
    let candidates = [(a, b), (b, a)];
    for (maybe_x, maybe_lit) in candidates {
        let NodePayload::Literal(lit_v) = f.get_node(maybe_lit).payload.clone() else {
            continue;
        };
        return Some((maybe_x, maybe_lit, lit_v));
    }
    None
}

fn ugt_against_literal_rhs(f: &ir::Fn, nr: NodeRef) -> Option<(NodeRef, NodeRef, IrValue)> {
    let NodePayload::Binop(Binop::Ugt, x, lit_nr) = f.get_node(nr).payload.clone() else {
        return None;
    };
    let NodePayload::Literal(lit_v) = f.get_node(lit_nr).payload.clone() else {
        return None;
    };
    Some((x, lit_nr, lit_v))
}

/// Rewrite a specific power-of-two compare shape:
///
/// `or(ugt(x, 2^(w-1)), and(eq(x, 2^(w-1)), hi))`
///   →
/// `and(msb(x), or(or_reduce(x[0..w-1)), hi))`
///
/// Notes:
/// - We intentionally require the power-of-two to be the MSB of `x` (i.e.
///   `2^(w-1)`) to keep the logic simple and obviously correct.
/// - This targets the common "truncated compare with tie-breaker bit" pattern.
fn rewrite_pow2_msb_compare_with_eq_tiebreak(f: &mut ir::Fn) -> usize {
    let mut rewrites = 0usize;

    for or_index in 0..f.nodes.len() {
        let NodePayload::Nary(NaryOp::Or, operands) = f.nodes[or_index].payload.clone() else {
            continue;
        };
        if operands.len() != 2 || f.nodes[or_index].ty != Type::Bits(1) {
            continue;
        }

        // Try both operand orders: (ugt, and) or (and, ugt).
        let candidates = [(operands[0], operands[1]), (operands[1], operands[0])];
        let mut matched: Option<(NodeRef, NodeRef, NodeRef, IrValue)> = None; // (x, hi, lit_nr, lit_v)

        for (maybe_ugt, maybe_and) in candidates {
            let Some((x_ugt, _lit_ugt_nr, lit_ugt_v)) = ugt_against_literal_rhs(f, maybe_ugt)
            else {
                continue;
            };

            let NodePayload::Nary(NaryOp::And, and_ops) = f.get_node(maybe_and).payload.clone()
            else {
                continue;
            };
            if and_ops.len() != 2 {
                continue;
            }

            // The AND must be (eq(x, lit), hi) in either order.
            let and_candidates = [(and_ops[0], and_ops[1]), (and_ops[1], and_ops[0])];
            for (maybe_eq, maybe_hi) in and_candidates {
                let Some((x_eq, lit_eq_nr, lit_eq_v)) = eq_against_literal(f, maybe_eq) else {
                    continue;
                };
                if x_eq != x_ugt || !literals_equal_bits(&lit_eq_v, &lit_ugt_v) {
                    continue;
                }
                if f.get_node_ty(maybe_hi) != &Type::Bits(1) {
                    continue;
                }

                matched = Some((x_ugt, maybe_hi, lit_eq_nr, lit_eq_v));
                break;
            }
            if matched.is_some() {
                break;
            }
        }

        let Some((x, hi, _lit_nr, lit_v)) = matched else {
            continue;
        };

        let w = f.get_node_ty(x).bit_count();
        if w < 2 || f.get_node_ty(x) != &Type::Bits(w) {
            continue;
        }

        // Require the literal to be exactly the MSB power-of-two: 2^(w-1).
        let Some(one_hot_idx) = literal_one_hot_index(&lit_v) else {
            continue;
        };
        if one_hot_idx != w.saturating_sub(1) || f.get_node_ty(x) != &Type::Bits(w) {
            continue;
        }

        // msb = x[w-1]
        let msb = push_node(
            f,
            Type::Bits(1),
            NodePayload::BitSlice {
                arg: x,
                start: w - 1,
                width: 1,
            },
        );

        // lo = x[0..w-1)
        let lo = push_node(
            f,
            Type::Bits(w - 1),
            NodePayload::BitSlice {
                arg: x,
                start: 0,
                width: w - 1,
            },
        );

        // lo_nz = or_reduce(lo)
        let lo_nz = push_node(f, Type::Bits(1), NodePayload::Unop(Unop::OrReduce, lo));

        // rhs = lo_nz | hi
        let rhs = push_node(
            f,
            Type::Bits(1),
            NodePayload::Nary(NaryOp::Or, vec![lo_nz, hi]),
        );

        // out = msb & rhs
        f.nodes[or_index].payload = NodePayload::Nary(NaryOp::And, vec![msb, rhs]);
        f.nodes[or_index].ty = Type::Bits(1);
        rewrites += 1;
    }

    rewrites
}

/// Rewrite:
///
/// `nor(s, ne(sel(selector=s, cases=[x, y]), literal(1)))`
///   →
/// `and(not(s), eq(x, literal(1)))`
///
/// Preconditions (kept intentionally narrow for the first cut):
/// - `s: bits[1]`
/// - `sel` has exactly 2 cases and no default
/// - comparison is against literal(1) of the same width as the select result
fn rewrite_guarded_sel_ne_literal1_nor(f: &mut ir::Fn) -> usize {
    let mut rewrites = 0usize;

    for nor_index in 0..f.nodes.len() {
        let NodePayload::Nary(NaryOp::Nor, operands) = f.nodes[nor_index].payload.clone() else {
            continue;
        };
        if operands.len() != 2 {
            continue;
        }

        // Try both operand orders: (s, ne(...)) or (ne(...), s).
        let candidates = [(operands[0], operands[1]), (operands[1], operands[0])];
        let mut matched: Option<(NodeRef, NodeRef, NodeRef, NodeRef, NodeRef)> = None;

        for (s, ne_nr) in candidates {
            if *f.get_node_ty(s) != Type::Bits(1) {
                continue;
            }
            let NodePayload::Binop(Binop::Ne, sel_nr, lit_nr) = &f.get_node(ne_nr).payload else {
                continue;
            };
            let NodePayload::Sel {
                selector,
                cases,
                default,
            } = &f.get_node(*sel_nr).payload
            else {
                continue;
            };
            if default.is_some() || cases.len() != 2 {
                continue;
            }
            if *selector != s {
                continue;
            }
            let w = f.get_node_ty(*sel_nr).bit_count();
            if w == 0 || *f.get_node_ty(cases[0]) != Type::Bits(w) {
                continue;
            }
            if !is_ubits_literal_1_of_width(f, *lit_nr, w) {
                continue;
            }

            matched = Some((s, ne_nr, *sel_nr, *lit_nr, cases[0]));
            break;
        }

        let Some((s, _ne_nr, _sel_nr, lit1_nr, x_case0)) = matched else {
            continue;
        };

        // Build: not(s)
        let not_s = push_node(f, Type::Bits(1), NodePayload::Unop(Unop::Not, s));

        // Build: eq(x, literal(1)) using the matched literal node to keep
        // graphs stable.
        let eq_x = push_node(
            f,
            Type::Bits(1),
            NodePayload::Binop(Binop::Eq, x_case0, lit1_nr),
        );

        // Rewrite the original nor node in-place to preserve indices.
        f.nodes[nor_index].payload = NodePayload::Nary(NaryOp::And, vec![not_s, eq_x]);
        f.nodes[nor_index].ty = Type::Bits(1);

        rewrites += 1;
    }

    rewrites
}

fn proves_node_ne_bits_literal(
    range_info: &IrRangeInfo,
    node_text_id: usize,
    lit: &IrValue,
) -> bool {
    let Ok(lit_bits) = lit.to_bits() else {
        return false;
    };
    let Some(info) = range_info.get(node_text_id) else {
        return false;
    };

    if let Some(intervals) = info.intervals.as_ref() {
        let lit_is_possible = intervals
            .iter()
            .any(|it| it.lo.ule(&lit_bits) && lit_bits.ule(&it.hi));
        return !lit_is_possible;
    }

    if let Some(k) = info.known_bits.as_ref() {
        let w = k.bit_count();
        if w != lit_bits.get_bit_count() {
            return false;
        }
        for i in 0..w {
            let is_known = k.mask().get_bit(i).unwrap_or(false);
            if !is_known {
                continue;
            }
            let kb = k.value().get_bit(i).unwrap_or(false);
            let lb = lit_bits.get_bit(i).unwrap_or(false);
            if kb != lb {
                return true;
            }
        }
    }

    false
}

/// Rewrites:
///
/// `eq(priority_sel(sel, cases=[c0..cN-1], default=d), literal(L))`
///   →
/// `or(and(selected_0(sel), eq(c0, L)), ..., and(selected_{N-1}(sel),
/// eq(c{N-1}, L)))`
///
/// When analysis proves `d != L`, the default term can be omitted safely.
fn rewrite_eq_priority_sel_to_selector_predicate(
    f: &mut ir::Fn,
    range_info: Option<&IrRangeInfo>,
) -> usize {
    let Some(range_info) = range_info else {
        return 0;
    };

    let mut rewrites = 0usize;

    for eq_index in 0..f.nodes.len() {
        let NodePayload::Binop(Binop::Eq, a, b) = f.nodes[eq_index].payload.clone() else {
            continue;
        };

        // Try both operand orders: eq(priority_sel(...), literal) or
        // eq(literal, priority_sel(...)).
        let candidates = [(a, b), (b, a)];
        let mut matched: Option<(NodeRef, NodeRef, NodeRef, Vec<NodeRef>, NodeRef, IrValue)> = None;

        for (maybe_ps, maybe_lit) in candidates {
            let NodePayload::PrioritySel {
                selector,
                cases,
                default,
            } = f.get_node(maybe_ps).payload.clone()
            else {
                continue;
            };
            let Some(default_nr) = default else {
                continue;
            };
            let NodePayload::Literal(lit_v) = f.get_node(maybe_lit).payload.clone() else {
                continue;
            };

            matched = Some((maybe_ps, selector, default_nr, cases, maybe_lit, lit_v));
            break;
        }

        let Some((_ps_nr, selector, default_nr, cases, lit_nr, lit_v)) = matched else {
            continue;
        };

        let selector_w = f.get_node_ty(selector).bit_count();
        if selector_w == 0 || selector_w != cases.len() {
            continue;
        }

        // Require analysis to prove the default cannot equal the literal.
        let default_text_id = f.get_node(default_nr).text_id;
        if !proves_node_ne_bits_literal(range_info, default_text_id, &lit_v) {
            continue;
        }

        let mut terms: Vec<NodeRef> = Vec::new();
        for i in 0..cases.len() {
            // selected_i(sel) = bit_i(sel) & !or_reduce(sel[0..i])
            let bit_i: NodeRef =
                if selector_w == 1 && i == 0 && *f.get_node_ty(selector) == Type::Bits(1) {
                    selector
                } else {
                    push_node(
                        f,
                        Type::Bits(1),
                        NodePayload::BitSlice {
                            arg: selector,
                            start: i,
                            width: 1,
                        },
                    )
                };

            let selected_i: NodeRef = if i == 0 {
                bit_i
            } else {
                let lower_bits = push_node(
                    f,
                    Type::Bits(i),
                    NodePayload::BitSlice {
                        arg: selector,
                        start: 0,
                        width: i,
                    },
                );
                let lower_any = push_node(
                    f,
                    Type::Bits(1),
                    NodePayload::Unop(Unop::OrReduce, lower_bits),
                );
                let not_lower_any =
                    push_node(f, Type::Bits(1), NodePayload::Unop(Unop::Not, lower_any));
                push_node(
                    f,
                    Type::Bits(1),
                    NodePayload::Nary(NaryOp::And, vec![bit_i, not_lower_any]),
                )
            };

            let term = if cases[i] == lit_nr {
                selected_i
            } else {
                let eq_case = push_node(
                    f,
                    Type::Bits(1),
                    NodePayload::Binop(Binop::Eq, cases[i], lit_nr),
                );
                push_node(
                    f,
                    Type::Bits(1),
                    NodePayload::Nary(NaryOp::And, vec![selected_i, eq_case]),
                )
            };

            terms.push(term);
        }

        if terms.is_empty() {
            continue;
        }

        f.nodes[eq_index].payload = if terms.len() == 1 {
            NodePayload::Unop(Unop::Identity, terms[0])
        } else {
            NodePayload::Nary(NaryOp::Or, terms)
        };
        f.nodes[eq_index].ty = Type::Bits(1);
        rewrites += 1;
    }

    rewrites
}

/// Replaces signed `(x + 1) > 0` with a sign test excluding positive overflow.
/// Only the comparison changes: other consumers retain the modular sum.
fn rewrite_signed_increment_positive(f: &mut ir::Fn) -> usize {
    let mut rewrites = 0;
    let mut last_id = ir_utils::max_node_text_id(&f.nodes);
    let mut append = |f: &mut ir::Fn, ty, payload| {
        let result = NodeRef {
            index: f.nodes.len(),
        };
        f.nodes.push(ir::Node {
            text_id: ir_utils::allocate_node_id(&mut last_id),
            name: None,
            ty,
            payload,
            pos: None,
        });
        result
    };
    for idx in 0..f.nodes.len() {
        let NodePayload::Binop(Binop::Sgt, sum, zero) = f.nodes[idx].payload else {
            continue;
        };
        if !matches!(&f.get_node(zero).payload, NodePayload::Literal(v) if v.bits_equals_u64_value(0))
        {
            continue;
        }
        let NodePayload::Binop(Binop::Add, lhs, rhs) = f.get_node(sum).payload else {
            continue;
        };
        let Some(one) = [lhs, rhs].into_iter().find(|&operand| {
            matches!(&f.get_node(operand).payload, NodePayload::Literal(v) if v.bits_equals_u64_value(1))
        }) else {
            continue;
        };
        let ctx = MatchCtx::new(f);
        let Some(bindings) = ctx.commutative_binop_pair(sum, Binop::Add, exact(one), any("x"))
        else {
            continue;
        };
        let x = bindings.get_node("x").expect("matched increment operand");
        let width = ctx.bits_width(x).expect("validated add has bits operands");
        if width == 0 {
            continue;
        }
        if width == 1 {
            // Signed bits[1] has only -1 and 0, so no sum can be positive.
            f.nodes[idx].payload = NodePayload::Literal(IrValue::make_ubits(1, 0).unwrap());
        } else {
            let sign = append(
                f,
                Type::Bits(1),
                NodePayload::BitSlice {
                    arg: x,
                    start: width - 1,
                    width: 1,
                },
            );
            let low = append(
                f,
                Type::Bits(width - 1),
                NodePayload::BitSlice {
                    arg: x,
                    start: 0,
                    width: width - 1,
                },
            );
            let all_ones = append(f, Type::Bits(1), NodePayload::Unop(Unop::AndReduce, low));
            // Nonnegative x stays positive after increment except at
            // MAX_SIGNED.
            f.nodes[idx].payload = NodePayload::Nary(NaryOp::Nor, vec![sign, all_ones]);
        }
        rewrites += 1;
    }
    rewrites
}

fn is_bits_literal_zero(v: &IrValue) -> bool {
    let Ok(bits) = v.to_bits() else {
        return false;
    };
    for i in 0..bits.get_bit_count() {
        if bits.get_bit(i).unwrap_or(false) {
            return false;
        }
    }
    true
}

fn literal_low_bits_are_zero(f: &ir::Fn, lit_nr: NodeRef, low_bits: usize) -> bool {
    let NodePayload::Literal(v) = &f.get_node(lit_nr).payload else {
        return false;
    };
    let Ok(bits) = v.to_bits() else {
        return false;
    };
    if low_bits > bits.get_bit_count() {
        return false;
    }
    for i in 0..low_bits {
        if bits.get_bit(i).unwrap_or(false) {
            return false;
        }
    }
    true
}

fn is_param_node(f: &ir::Fn, nr: NodeRef) -> bool {
    matches!(f.get_node(nr).payload, NodePayload::Param)
}

#[derive(Debug, Clone, Copy)]
enum PredicateShape {
    Reduce(Unop),
    CompareConst {
        binop: Binop,
        const_nr: NodeRef,
        const_on_lhs: bool,
        value_width: usize,
    },
}

fn is_reduce_predicate(unop: Unop) -> bool {
    matches!(unop, Unop::OrReduce | Unop::AndReduce | Unop::XorReduce)
}

fn is_compare_predicate(binop: Binop) -> bool {
    matches!(
        binop,
        Binop::Eq
            | Binop::Ne
            | Binop::Uge
            | Binop::Ugt
            | Binop::Ult
            | Binop::Ule
            | Binop::Sgt
            | Binop::Sge
            | Binop::Slt
            | Binop::Sle
    )
}

fn match_predicate_shape(f: &ir::Fn, nr: NodeRef) -> Option<(PredicateShape, NodeRef)> {
    let node = f.get_node(nr);
    if node.ty != Type::Bits(1) {
        return None;
    }
    match node.payload.clone() {
        NodePayload::Unop(unop, arg) if is_reduce_predicate(unop) => {
            if f.get_node_ty(arg).bit_count() == 0 {
                return None;
            }
            Some((PredicateShape::Reduce(unop), arg))
        }
        NodePayload::Binop(binop, a, b) if is_compare_predicate(binop) => {
            let (value_nr, const_nr, const_on_lhs) = match f.get_node(a).payload {
                NodePayload::Literal(_) => (b, a, true),
                _ => match f.get_node(b).payload {
                    NodePayload::Literal(_) => (a, b, false),
                    _ => return None,
                },
            };
            let value_ty = f.get_node_ty(value_nr);
            let const_ty = f.get_node_ty(const_nr);
            let value_w = value_ty.bit_count();
            if value_w == 0 || *const_ty != Type::Bits(value_w) {
                return None;
            }
            Some((
                PredicateShape::CompareConst {
                    binop,
                    const_nr,
                    const_on_lhs,
                    value_width: value_w,
                },
                value_nr,
            ))
        }
        _ => None,
    }
}

fn build_predicate_on_value(f: &mut ir::Fn, shape: PredicateShape, value_nr: NodeRef) -> NodeRef {
    match shape {
        PredicateShape::Reduce(unop) => {
            push_node(f, Type::Bits(1), NodePayload::Unop(unop, value_nr))
        }
        PredicateShape::CompareConst {
            binop,
            const_nr,
            const_on_lhs,
            value_width,
        } => {
            debug_assert_eq!(f.get_node_ty(value_nr), &Type::Bits(value_width));
            if const_on_lhs {
                push_node(
                    f,
                    Type::Bits(1),
                    NodePayload::Binop(binop, const_nr, value_nr),
                )
            } else {
                push_node(
                    f,
                    Type::Bits(1),
                    NodePayload::Binop(binop, value_nr, const_nr),
                )
            }
        }
    }
}

fn count_users(f: &ir::Fn, target: NodeRef) -> usize {
    f.nodes
        .iter()
        .filter(|n| ir_utils::operands(&n.payload).contains(&target))
        .count()
}

#[derive(Clone, Copy)]
enum SelectLikeKind {
    Sel,
    PrioritySel,
}

#[derive(Clone)]
struct SelectLikeNode {
    kind: SelectLikeKind,
    selector: NodeRef,
    cases: Vec<NodeRef>,
    default: Option<NodeRef>,
}

fn as_select_like(f: &ir::Fn, nr: NodeRef) -> Option<SelectLikeNode> {
    match f.get_node(nr).payload.clone() {
        NodePayload::Sel {
            selector,
            cases,
            default,
        } => Some(SelectLikeNode {
            kind: SelectLikeKind::Sel,
            selector,
            cases,
            default,
        }),
        NodePayload::PrioritySel {
            selector,
            cases,
            default,
        } => Some(SelectLikeNode {
            kind: SelectLikeKind::PrioritySel,
            selector,
            cases,
            default,
        }),
        _ => None,
    }
}

fn push_select_like(
    f: &mut ir::Fn,
    result_ty: Type,
    kind: SelectLikeKind,
    selector: NodeRef,
    cases: Vec<NodeRef>,
    default: Option<NodeRef>,
) -> NodeRef {
    let payload = match kind {
        SelectLikeKind::Sel => NodePayload::Sel {
            selector,
            cases,
            default,
        },
        SelectLikeKind::PrioritySel => NodePayload::PrioritySel {
            selector,
            cases,
            default,
        },
    };
    push_node(f, result_ty, payload)
}

// Bound recursive umod distribution so selector-heavy inputs do not cause
// multiplicative IR growth before downstream folding/strength reduction.
const UMOD_DISTRIBUTION_MAX_COMBINATIONS: usize = 32;

fn select_leaf_count_bounded(
    f: &ir::Fn,
    nr: NodeRef,
    memo: &mut [Option<usize>],
    cap: usize,
) -> usize {
    if let Some(v) = memo[nr.index] {
        return v;
    }

    let value = if let Some(sel) = as_select_like(f, nr) {
        let cap_plus_one = cap.saturating_add(1);
        let mut sum = 0usize;
        for c in sel.cases {
            let leaves = select_leaf_count_bounded(f, c, memo, cap);
            sum = sum.saturating_add(leaves).min(cap_plus_one);
        }
        if let Some(d) = sel.default {
            let leaves = select_leaf_count_bounded(f, d, memo, cap);
            sum = sum.saturating_add(leaves).min(cap_plus_one);
        }
        sum
    } else {
        1
    };
    memo[nr.index] = Some(value);
    value
}

fn estimate_umod_distribution_combinations_bounded(
    f: &ir::Fn,
    lhs: NodeRef,
    rhs: NodeRef,
) -> usize {
    let cap = UMOD_DISTRIBUTION_MAX_COMBINATIONS;
    let cap_plus_one = cap.saturating_add(1);
    let mut memo = vec![None; f.nodes.len()];
    let lhs_leaves = select_leaf_count_bounded(f, lhs, &mut memo, cap);
    let rhs_leaves = select_leaf_count_bounded(f, rhs, &mut memo, cap);
    lhs_leaves.saturating_mul(rhs_leaves).min(cap_plus_one)
}

fn build_distributed_umod(f: &mut ir::Fn, lhs: NodeRef, rhs: NodeRef, result_ty: Type) -> NodeRef {
    if let Some(sel_lhs) = as_select_like(f, lhs) {
        let mapped_cases = sel_lhs
            .cases
            .iter()
            .map(|c| build_distributed_umod(f, *c, rhs, result_ty.clone()))
            .collect::<Vec<_>>();
        let mapped_default = sel_lhs
            .default
            .map(|d| build_distributed_umod(f, d, rhs, result_ty.clone()));
        return push_select_like(
            f,
            result_ty,
            sel_lhs.kind,
            sel_lhs.selector,
            mapped_cases,
            mapped_default,
        );
    }
    if let Some(sel_rhs) = as_select_like(f, rhs) {
        let mapped_cases = sel_rhs
            .cases
            .iter()
            .map(|c| build_distributed_umod(f, lhs, *c, result_ty.clone()))
            .collect::<Vec<_>>();
        let mapped_default = sel_rhs
            .default
            .map(|d| build_distributed_umod(f, lhs, d, result_ty.clone()));
        return push_select_like(
            f,
            result_ty,
            sel_rhs.kind,
            sel_rhs.selector,
            mapped_cases,
            mapped_default,
        );
    }
    push_node(f, result_ty, NodePayload::Binop(Binop::Umod, lhs, rhs))
}

/// Distribute unsigned modulo across selectors:
///
/// - `umod(sel(s, cases=[a,b], default=d), y)` -> `sel(s, cases=[umod(a,y),
///   umod(b,y)], default=umod(d,y))`
/// - `umod(x, priority_sel(p, cases=[c0,c1], default=d))` -> `priority_sel(p,
///   cases=[umod(x,c0), umod(x,c1)], default=umod(x,d))`
///
/// If both operands are selection-like nodes, distribution is applied
/// recursively so the resulting IR does not retain `umod` with a selection-like
/// operand.
fn rewrite_umod_distribute_across_select(f: &mut ir::Fn) -> usize {
    let mut rewrites = 0usize;
    for idx in 0..f.nodes.len() {
        let NodePayload::Binop(Binop::Umod, lhs, rhs) = f.nodes[idx].payload.clone() else {
            continue;
        };
        if as_select_like(f, lhs).is_none() && as_select_like(f, rhs).is_none() {
            continue;
        }
        let estimated_combinations = estimate_umod_distribution_combinations_bounded(f, lhs, rhs);
        if estimated_combinations > UMOD_DISTRIBUTION_MAX_COMBINATIONS {
            log::warn!(
                "aug_opt: skipping umod distribution at node {} due to estimated expansion > cap (cap={})",
                idx,
                UMOD_DISTRIBUTION_MAX_COMBINATIONS
            );
            continue;
        }
        let result_ty = f.nodes[idx].ty.clone();
        let replacement = build_distributed_umod(f, lhs, rhs, result_ty.clone());
        f.nodes[idx].payload = NodePayload::Unop(Unop::Identity, replacement);
        f.nodes[idx].ty = result_ty;
        rewrites += 1;
    }
    rewrites
}

/// Hoist predicate reductions/comparisons across selection:
///
/// - `pred(sel(s, cases=[a,b]))` → `sel(s, cases=[pred(a), pred(b)])`
/// - `pred(priority_sel(sel, cases, default))` → `priority_sel(sel,
///   cases=map(pred), default=pred(default))`
///
/// This keeps the result as a selector of predicates, which is generally
/// friendlier to downstream lowering than SOP expansion.
fn rewrite_predicate_hoist_across_select(f: &mut ir::Fn) -> usize {
    let mut rewrites = 0usize;

    for idx in 0..f.nodes.len() {
        let nr = NodeRef { index: idx };
        let Some((shape, value_nr)) = match_predicate_shape(f, nr) else {
            continue;
        };
        // For compare-to-constant predicates, only hoist when the selected
        // value has a single user. This bounds compare replication in
        // membership-like shapes (e.g. OR-of-many EQs on the same
        // selected value).
        if matches!(shape, PredicateShape::CompareConst { .. }) && count_users(f, value_nr) != 1 {
            continue;
        }

        match f.get_node(value_nr).payload.clone() {
            NodePayload::Sel {
                selector,
                cases,
                default,
            } => {
                // Keep this narrow and predictable: 2-way boolean selects only.
                if f.get_node_ty(selector) != &Type::Bits(1) || cases.len() != 2 {
                    continue;
                }
                let case_ty = f.get_node_ty(cases[0]).clone();
                if cases.iter().any(|c| f.get_node_ty(*c) != &case_ty) {
                    continue;
                }
                if let Some(d) = default {
                    if f.get_node_ty(d) != &case_ty {
                        continue;
                    }
                }

                let pred_cases: Vec<NodeRef> = cases
                    .iter()
                    .map(|c| build_predicate_on_value(f, shape, *c))
                    .collect();
                let pred_default = default.map(|d| build_predicate_on_value(f, shape, d));

                f.nodes[idx].payload = NodePayload::Sel {
                    selector,
                    cases: pred_cases,
                    default: pred_default,
                };
                f.nodes[idx].ty = Type::Bits(1);
                rewrites += 1;
            }
            NodePayload::PrioritySel {
                selector,
                cases,
                default,
            } => {
                let Some(default_nr) = default else {
                    continue;
                };
                let case_ty = f.get_node_ty(default_nr).clone();
                if cases.iter().any(|c| f.get_node_ty(*c) != &case_ty) {
                    continue;
                }

                let pred_cases: Vec<NodeRef> = cases
                    .iter()
                    .map(|c| build_predicate_on_value(f, shape, *c))
                    .collect();
                let pred_default = build_predicate_on_value(f, shape, default_nr);

                f.nodes[idx].payload = NodePayload::PrioritySel {
                    selector,
                    cases: pred_cases,
                    default: Some(pred_default),
                };
                f.nodes[idx].ty = Type::Bits(1);
                rewrites += 1;
            }
            _ => {}
        }
    }

    rewrites
}

fn selected_opposite_subtract_width_allowed(width: usize) -> bool {
    width >= 4
}

/// Factor selected opposite subtracts into selected operands:
///
/// `sel(p, cases=[sub(b, a), sub(a, b)])`
///   →
/// `sub(sel(p, cases=[b, a]), sel(p, cases=[a, b]))`
///
/// This is guarded by bit width because the extra selects are not area
/// profitable for one- and two-bit values in current g8r lowerings.
fn rewrite_selected_opposite_subtracts(f: &mut ir::Fn) -> usize {
    let mut rewrites = 0usize;
    let original_len = f.nodes.len();
    let users = ir_utils::compute_users(f);

    for idx in 0..original_len {
        let sel_nr = NodeRef { index: idx };
        let NodePayload::Sel {
            selector,
            cases,
            default: None,
        } = f.nodes[idx].payload.clone()
        else {
            continue;
        };
        if f.get_node_ty(selector) != &Type::Bits(1) || cases.len() != 2 {
            continue;
        }
        let Type::Bits(width) = f.nodes[idx].ty.clone() else {
            continue;
        };
        if !selected_opposite_subtract_width_allowed(width) {
            continue;
        }

        let [sub_ba_nr, sub_ab_nr] = cases.as_slice() else {
            continue;
        };
        if sub_ba_nr == sub_ab_nr {
            continue;
        }
        let NodePayload::Binop(Binop::Sub, b, a) = f.get_node(*sub_ba_nr).payload.clone() else {
            continue;
        };
        let NodePayload::Binop(Binop::Sub, a_again, b_again) =
            f.get_node(*sub_ab_nr).payload.clone()
        else {
            continue;
        };
        if a != a_again || b != b_again {
            continue;
        }
        if f.get_node_ty(a) != &Type::Bits(width) || f.get_node_ty(b) != &Type::Bits(width) {
            continue;
        }
        if users
            .get(&sel_nr)
            .is_none_or(|sel_users| sel_users.is_empty())
            && f.ret_node_ref != Some(sel_nr)
        {
            continue;
        }
        if users
            .get(sub_ba_nr)
            .is_none_or(|sub_users| sub_users.len() != 1 || !sub_users.contains(&sel_nr))
            || users
                .get(sub_ab_nr)
                .is_none_or(|sub_users| sub_users.len() != 1 || !sub_users.contains(&sel_nr))
        {
            continue;
        }

        let result_ty = Type::Bits(width);
        let lhs_sel = push_node(
            f,
            result_ty.clone(),
            NodePayload::Sel {
                selector,
                cases: vec![b, a],
                default: None,
            },
        );
        let rhs_sel = push_node(
            f,
            result_ty.clone(),
            NodePayload::Sel {
                selector,
                cases: vec![a, b],
                default: None,
            },
        );
        f.nodes[idx].payload = NodePayload::Binop(Binop::Sub, lhs_sel, rhs_sel);
        f.nodes[idx].ty = result_ty;
        rewrites += 1;
    }

    rewrites
}

fn known_one_positions(range_info: &IrRangeInfo, text_id: usize) -> Vec<usize> {
    let Some(info) = range_info.get(text_id) else {
        return Vec::new();
    };
    let Some(k) = info.known_bits.as_ref() else {
        return Vec::new();
    };
    let w = k.bit_count();
    let mut out = Vec::new();
    for i in 0..w {
        let is_known = k.mask().get_bit(i).unwrap_or(false);
        if !is_known {
            continue;
        }
        let is_one = k.value().get_bit(i).unwrap_or(false);
        if is_one {
            out.push(i);
        }
    }
    out
}

fn unsigned_bounds_u64(range_info: &IrRangeInfo, text_id: usize) -> Option<(u64, u64)> {
    let info = range_info.get(text_id)?;
    let min_bits = info.unsigned_min.as_ref()?;
    let max_bits = info.unsigned_max.as_ref()?;
    let min_u = min_bits.to_u64().ok()?;
    let max_u = max_bits.to_u64().ok()?;
    Some((min_u, max_u))
}

fn const_fits_in_width(v: u64, width: usize) -> bool {
    if width == 0 {
        return v == 0;
    }
    if width >= 64 {
        return true;
    }
    v < (1u64 << width)
}

/// Given a set of inclusive intervals, returns true iff they cover every point
/// in [lo, hi] (inclusive).
fn intervals_cover_range(mut intervals: Vec<(usize, usize)>, lo: usize, hi: usize) -> bool {
    if lo > hi {
        return true;
    }
    if intervals.is_empty() {
        return false;
    }
    intervals.sort_by_key(|(l, _)| *l);
    let mut cur = lo;
    for (l, h) in intervals {
        if h < cur {
            continue;
        }
        if l > cur {
            return false;
        }
        cur = cur.max(h.saturating_add(1));
        if cur > hi {
            return true;
        }
    }
    cur > hi
}

/// Rewrite (range-info guarded):
///
/// `ne(bit_slice(shrl(x, s), start=0, width=W), 0)`
///   →
/// `or(and(s in [1, hi]), and(eq(s, 0), ne(bit_slice(x, 0, W), 0)))`
///
/// where `hi = min(s_max, x_width-1)` and known-bits proves that every shift
/// amount in [1, hi] must land at least one provably-one bit into the low-W
/// slice.
///
/// This avoids materializing a large dynamic shifter cone when the
/// nonzero-after-shift predicate can be discharged cheaply by known bits and
/// shift bounds.
fn rewrite_ne_shrl_slice_known_one_shift_nonzero(
    f: &mut ir::Fn,
    range_info: Option<&IrRangeInfo>,
) -> usize {
    let Some(range_info) = range_info else {
        return 0;
    };
    let mut rewrites = 0usize;

    for ne_index in 0..f.nodes.len() {
        let NodePayload::Binop(Binop::Ne, a, b) = f.nodes[ne_index].payload.clone() else {
            continue;
        };

        // Match ne(slice, 0) in either operand order.
        let candidates = [(a, b), (b, a)];
        let mut matched: Option<(NodeRef, NodeRef, usize, usize)> = None;
        // (x, s, W, shrl_width)

        for (maybe_slice, maybe_lit0) in candidates {
            let NodePayload::BitSlice { arg, start, width } =
                f.get_node(maybe_slice).payload.clone()
            else {
                continue;
            };
            if start != 0 || width == 0 {
                continue;
            }
            let NodePayload::Binop(Binop::Shrl, x, s) = f.get_node(arg).payload.clone() else {
                continue;
            };
            let NodePayload::Literal(lit_v) = f.get_node(maybe_lit0).payload.clone() else {
                continue;
            };
            if !is_bits_literal_zero(&lit_v) {
                continue;
            }
            let slice_ty = f.get_node_ty(maybe_slice);
            if *slice_ty != Type::Bits(width) || f.get_node_ty(maybe_lit0) != slice_ty {
                continue;
            }
            matched = Some((x, s, width, f.get_node_ty(arg).bit_count()));
            break;
        }

        let Some((x, s, w, shrl_width)) = matched else {
            continue;
        };
        if shrl_width == 0 || shrl_width < w {
            continue;
        }

        let s_width = f.get_node_ty(s).bit_count();
        if s_width == 0 || s_width > 64 {
            continue;
        }

        let x_text_id = f.get_node(x).text_id;
        let s_text_id = f.get_node(s).text_id;
        let Some((s_min, s_max)) = unsigned_bounds_u64(range_info, s_text_id) else {
            continue;
        };

        // We only reason about shifts that could still affect the low-W slice.
        let hi_req = s_max.min((shrl_width.saturating_sub(1)) as u64);
        if hi_req == 0 {
            // Only shift=0 is possible; no win here.
            continue;
        }

        let lo_req = s_min.max(1);
        if lo_req > hi_req {
            continue;
        }

        // Gather known-one bit positions in x that are above the low-W slice.
        let known_ones = known_one_positions(range_info, x_text_id);
        let upper_known_ones: Vec<usize> = known_ones
            .into_iter()
            .filter(|k| *k >= w && *k < shrl_width)
            .collect();
        if upper_known_ones.is_empty() {
            continue;
        }

        // For a known-one bit at position k, the low-W slice is guaranteed
        // nonzero when s is in [k-W+1, k].
        let mut intervals: Vec<(usize, usize)> = Vec::new();
        for k in upper_known_ones {
            let lb = k.saturating_sub(w.saturating_sub(1));
            let ub = k;
            intervals.push((lb, ub));
        }

        let lo_req_usize = usize::try_from(lo_req).ok();
        let hi_req_usize = usize::try_from(hi_req).ok();
        let (Some(lo_req_u), Some(hi_req_u)) = (lo_req_usize, hi_req_usize) else {
            continue;
        };

        // Conservative proof: assume s can take any value in [lo_req, hi_req].
        // Only rewrite if known ones cover the full required interval.
        if !intervals_cover_range(intervals, lo_req_u, hi_req_u) {
            continue;
        }

        // Ensure constants fit the shift amount type.
        if !const_fits_in_width(lo_req, s_width) || !const_fits_in_width(hi_req, s_width) {
            continue;
        }

        let lo_lit = push_ubits_literal(f, s_width, lo_req);
        let hi_lit = push_ubits_literal(f, s_width, hi_req);
        let zero_lit = push_ubits_literal(f, s_width, 0);

        // s in [lo_req, hi_req]
        let s_ge_lo = push_node(f, Type::Bits(1), NodePayload::Binop(Binop::Uge, s, lo_lit));
        let s_le_hi = push_node(f, Type::Bits(1), NodePayload::Binop(Binop::Ule, s, hi_lit));
        let s_in_interval = push_node(
            f,
            Type::Bits(1),
            NodePayload::Nary(NaryOp::And, vec![s_ge_lo, s_le_hi]),
        );

        // s == 0 && ne(bit_slice(x, 0, W), 0)
        let s_eq_zero = push_node(f, Type::Bits(1), NodePayload::Binop(Binop::Eq, s, zero_lit));
        let low_slice = push_node(
            f,
            Type::Bits(w),
            NodePayload::BitSlice {
                arg: x,
                start: 0,
                width: w,
            },
        );
        let low_zero = push_ubits_literal(f, w, 0);
        let low_ne_zero = push_node(
            f,
            Type::Bits(1),
            NodePayload::Binop(Binop::Ne, low_slice, low_zero),
        );
        let s0_and_low_nonzero = push_node(
            f,
            Type::Bits(1),
            NodePayload::Nary(NaryOp::And, vec![s_eq_zero, low_ne_zero]),
        );

        f.nodes[ne_index].payload =
            NodePayload::Nary(NaryOp::Or, vec![s_in_interval, s0_and_low_nonzero]);
        f.nodes[ne_index].ty = Type::Bits(1);
        rewrites += 1;
    }

    rewrites
}

/// Rewrite:
///
/// `eq(add(x, y), literal(0))`
///   →
/// `eq(y, sub(literal(0), x))`
///
/// This is a semantics-preserving normalization in fixed-width modular
/// arithmetic. It can unlock further simplifications when `x` is range-bounded
/// (e.g. a small set of possible constants) and libxls does not solve the
/// modular equation directly.
fn rewrite_eq_add_zero_to_eq_rhs_sub(f: &mut ir::Fn) -> usize {
    let mut rewrites = 0usize;

    for eq_index in 0..f.nodes.len() {
        let NodePayload::Binop(Binop::Eq, a, b) = f.nodes[eq_index].payload.clone() else {
            continue;
        };

        // Try both orders: eq(add(..), 0) or eq(0, add(..)).
        let candidates = [(a, b), (b, a)];
        let mut matched: Option<(NodeRef, NodeRef, NodeRef)> = None; // (x, y, lit0)

        for (maybe_add, maybe_lit0) in candidates {
            let NodePayload::Binop(Binop::Add, x, y) = f.get_node(maybe_add).payload.clone() else {
                continue;
            };
            let NodePayload::Literal(lit_v) = f.get_node(maybe_lit0).payload.clone() else {
                continue;
            };

            let w = f.get_node_ty(maybe_add).bit_count();
            if w == 0 || f.get_node_ty(maybe_lit0) != &Type::Bits(w) {
                continue;
            }
            if !is_bits_literal_zero(&lit_v) {
                continue;
            }

            matched = Some((x, y, maybe_lit0));
            break;
        }

        let Some((x, y, lit0)) = matched else {
            continue;
        };

        // Choose which operand to "solve for" deterministically: prefer a param
        // node when available.
        let (solve_for, other) = match (is_param_node(f, x), is_param_node(f, y)) {
            (true, false) => (x, y),
            (false, true) => (y, x),
            _ => (y, x),
        };

        let w = f.get_node_ty(other).bit_count();
        if w == 0
            || f.get_node_ty(lit0) != &Type::Bits(w)
            || f.get_node_ty(solve_for) != &Type::Bits(w)
        {
            continue;
        }

        let rhs_sub = push_node(
            f,
            Type::Bits(w),
            NodePayload::Binop(Binop::Sub, lit0, other),
        );

        f.nodes[eq_index].payload = NodePayload::Binop(Binop::Eq, solve_for, rhs_sub);
        f.nodes[eq_index].ty = Type::Bits(1);
        rewrites += 1;
    }

    rewrites
}

fn is_bits_literal_all_ones(v: &IrValue) -> bool {
    let Ok(bits) = v.to_bits() else {
        return false;
    };
    for i in 0..bits.get_bit_count() {
        if !bits.get_bit(i).unwrap_or(false) {
            return false;
        }
    }
    true
}

/// Rewrite:
///
/// `ne(add(x, y), all_ones)`
///   →
/// `ne(not(x), y)`
///
/// In fixed-width arithmetic, `x + y == 2^w-1` iff `y == ~x`; negating the
/// equality gives an equivalent and often shallower predicate.
fn rewrite_ne_add_all_ones_to_ne_not(f: &mut ir::Fn) -> usize {
    let mut rewrites = 0usize;

    for ne_index in 0..f.nodes.len() {
        let NodePayload::Binop(Binop::Ne, a, b) = f.nodes[ne_index].payload.clone() else {
            continue;
        };

        // Try both operand orders: ne(add(..), all_ones) or ne(all_ones,
        // add(..)).
        let candidates = [(a, b), (b, a)];
        let mut matched: Option<(NodeRef, NodeRef)> = None; // (x, y)

        for (maybe_add, maybe_all_ones) in candidates {
            let NodePayload::Binop(Binop::Add, x, y) = f.get_node(maybe_add).payload.clone() else {
                continue;
            };
            let NodePayload::Literal(lit_v) = f.get_node(maybe_all_ones).payload.clone() else {
                continue;
            };

            let w = f.get_node_ty(maybe_add).bit_count();
            if w == 0 || f.get_node_ty(maybe_all_ones) != &Type::Bits(w) {
                continue;
            }
            if !is_bits_literal_all_ones(&lit_v) {
                continue;
            }
            if f.get_node_ty(x) != &Type::Bits(w) || f.get_node_ty(y) != &Type::Bits(w) {
                continue;
            }

            matched = Some((x, y));
            break;
        }

        let Some((x, y)) = matched else {
            continue;
        };

        let not_x = push_node(
            f,
            Type::Bits(f.get_node_ty(x).bit_count()),
            NodePayload::Unop(Unop::Not, x),
        );
        f.nodes[ne_index].payload = NodePayload::Binop(Binop::Ne, not_x, y);
        f.nodes[ne_index].ty = Type::Bits(1);
        rewrites += 1;
    }

    rewrites
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::constant_shift_choices::constant_shift_choice_candidate;
    use crate::test_utils::{TiedCosts, quickcheck_ir_text_fn_equivalence_ubits_le64};
    use xlsynth_pir::IrValue;
    use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn_in_package};

    /// A model with no gate backend. Reject local estimates and prefer the
    /// second complete function whenever a pass offers a candidate.
    #[derive(Default)]
    struct TestCosts {
        function_calls: usize,
    }

    impl crate::ir_cost::RegionCostEvaluator for TestCosts {
        fn estimate(
            &mut self,
            _: &crate::ir_cost::IrRegion<'_>,
        ) -> Result<crate::ir_cost::IrCost, String> {
            Err("local cost unavailable".into())
        }
    }

    impl AugOptCostEvaluator for TestCosts {
        fn estimate_function(&mut self, _: &ir::Fn) -> Result<crate::ir_cost::IrCost, String> {
            self.function_calls += 1;
            Ok(crate::ir_cost::IrCost {
                area: self.function_calls % 2,
                delay: 1.0,
            })
        }
    }

    #[test]
    fn injected_function_cost_controls_priority_and_low_bit_rewrites() {
        let ir = r#"package costs
top fn f(x: bits[8] id=1, p: bits[1] id=2) -> (bits[9], bits[1]) {
  hot: bits[9] = one_hot(x, lsb_prio=false, id=3)
  count: bits[4] = encode(hot, id=4)
  decoded: bits[9] = decode(count, width=9, id=5)
  n: bits[8] = neg(x, id=6)
  v: bits[8] = sel(p, cases=[x, n], id=7)
  lo: bits[3] = bit_slice(v, start=0, width=3, id=8)
  nz: bits[1] = or_reduce(lo, id=9)
  ret pair: (bits[9], bits[1]) = tuple(decoded, nz, id=10)
}"#;
        let options = AugOptOptions {
            enable: true,
            mode: AugOptMode::PirOnly,
            ..Default::default()
        };
        let mut costs = TestCosts::default();
        let result =
            run_aug_opt_over_ir_text_with_stats(ir, Some("f"), options, &mut costs).unwrap();
        assert_eq!(costs.function_calls, 4);
        assert_eq!(result.rewrite_stats.priority_results_fused, 1);
        assert_eq!(result.rewrite_stats.low_bit_nonzero_simplified, 1);
        let tied =
            run_aug_opt_over_ir_text_with_stats(ir, Some("f"), options, &mut TiedCosts).unwrap();
        assert_eq!(tied.rewrite_stats.priority_results_fused, 0);
        assert_eq!(tied.rewrite_stats.low_bit_nonzero_simplified, 0);
    }

    #[test]
    fn injected_region_costs_control_constant_shift_choices() {
        for op in ["shll", "shrl"] {
            let ir_text = format!(
                r#"package constant_choices

top fn f(x: bits[4] id=1, en: bits[1] id=2, p: bits[1] id=3, q: bits[1] id=4) -> bits[4] {{
  one_bit: bits[1] = literal(value=1, id=5)
  pair: bits[2] = concat(one_bit, q, id=6)
  one: bits[2] = literal(value=1, id=7)
  chosen: bits[2] = sel(p, cases=[pair, one], id=8)
  mask: bits[2] = sign_ext(en, new_bit_count=2, id=9)
  amount: bits[2] = and(chosen, mask, id=10)
  ret result: bits[4] = {op}(x, amount, id=11)
}}
"#,
            );
            let original = parse_fn_clone(&ir_text, "f");
            assert!(
                constant_shift_choice_candidate(&original, ConstantShiftChoiceLimits::default())
                    .is_some()
            );
            let options = AugOptOptions {
                enable: true,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            };
            let error =
                run_aug_opt_over_ir_text(&ir_text, Some("f"), options, &mut TestCosts::default())
                    .unwrap_err();
            assert_eq!(error, "local cost unavailable");
            for rounds in [1, 3] {
                let result = run_aug_opt_over_ir_text_with_stats(
                    &ir_text,
                    Some("f"),
                    AugOptOptions { rounds, ..options },
                    &mut TiedCosts,
                )
                .unwrap();
                assert_eq!(result.rewrite_stats.constant_shift_choices, 0);
                assert_eq!(result.total_rewrites, 0);
                assert_eq!(
                    parse_fn_clone(&result.output_text, "f").to_string(),
                    original.to_string(),
                );
            }
        }
    }

    fn resolve_identity<'a>(f: &'a ir::Fn, mut nr: NodeRef) -> &'a ir::Node {
        loop {
            let n = f.get_node(nr);
            match n.payload {
                NodePayload::Unop(Unop::Identity, inner) => {
                    nr = inner;
                }
                _ => return n,
            }
        }
    }

    fn exhaustive_ir_text_fn_equivalence_ubits(
        ir_text_0: &str,
        ir_text_1: &str,
        fn_name: &str,
        param_widths: &[usize],
    ) {
        let mut p0 = ir_parser::Parser::new(ir_text_0);
        let pkg0 = p0.parse_and_validate_package().expect("parse/validate lhs");
        let f0 = pkg0.get_fn(fn_name).expect("lhs missing function");

        let mut p1 = ir_parser::Parser::new(ir_text_1);
        let pkg1 = p1.parse_and_validate_package().expect("parse/validate rhs");
        let f1 = pkg1.get_fn(fn_name).expect("rhs missing function");

        let mut total_cases: u128 = 1;
        for &w in param_widths {
            assert!(
                w <= 63,
                "exhaustive helper only supports widths <=63 (got {w})"
            );
            total_cases = total_cases.saturating_mul(1u128 << w);
        }
        assert!(
            total_cases <= 1_000_000,
            "exhaustive helper case count too large: {total_cases}"
        );

        for case_idx in 0..total_cases {
            let mut rem = case_idx;
            let mut args: Vec<IrValue> = Vec::with_capacity(param_widths.len());
            for &w in param_widths {
                let radix: u128 = 1u128 << w;
                let value = rem % radix;
                rem /= radix;
                args.push(IrValue::make_ubits(w, value as u64).expect("ubits arg"));
            }

            let got0 = match eval_fn_in_package(&pkg0, f0, &args) {
                FnEvalResult::Success(s) => s.value.clone(),
                FnEvalResult::Failure(e) => panic!("unexpected eval failure (lhs): {:?}", e),
            };
            let got1 = match eval_fn_in_package(&pkg1, f1, &args) {
                FnEvalResult::Success(s) => s.value.clone(),
                FnEvalResult::Failure(e) => panic!("unexpected eval failure (rhs): {:?}", e),
            };
            assert_eq!(got0, got1, "mismatch on args={args:?}");
        }
    }

    fn selected_opposite_subtracts_ir(width: usize) -> String {
        format!(
            r#"package selected_sub_qor

top fn selected_sub_qor(p: bits[1] id=1, a: bits[{width}] id=2, b: bits[{width}] id=3) -> bits[{width}] {{
  ba: bits[{width}] = sub(b, a, id=4)
  ab: bits[{width}] = sub(a, b, id=5)
  ret out: bits[{width}] = sel(p, cases=[ba, ab], id=6)
}}
"#
        )
    }

    fn run_selected_sub_aug_opt(ir_text: &str) -> AugOptRunResult {
        run_aug_opt_over_ir_text_with_stats(
            ir_text,
            Some("selected_sub_qor"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt")
    }

    fn assert_sel_cases_text_ids(
        f: &ir::Fn,
        nr: NodeRef,
        selector_text_id: usize,
        case_text_ids: [usize; 2],
    ) {
        let node = resolve_identity(f, nr);
        let NodePayload::Sel {
            selector,
            cases,
            default,
        } = &node.payload
        else {
            panic!("expected sel node; got {:?}", node.payload);
        };
        assert_eq!(*default, None);
        assert_eq!(f.get_node(*selector).text_id, selector_text_id);
        assert_eq!(cases.len(), 2);
        assert_eq!(f.get_node(cases[0]).text_id, case_text_ids[0]);
        assert_eq!(f.get_node(cases[1]).text_id, case_text_ids[1]);
    }

    fn parse_fn_clone(ir_text: &str, fn_name: &str) -> ir::Fn {
        let mut p = ir_parser::Parser::new(ir_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        pkg.get_fn(fn_name).expect("top fn").clone()
    }

    fn node_ref_by_name(f: &ir::Fn, name: &str) -> NodeRef {
        f.nodes
            .iter()
            .enumerate()
            .find_map(|(index, node)| {
                if node.name.as_deref() == Some(name) {
                    Some(NodeRef { index })
                } else {
                    None
                }
            })
            .unwrap_or_else(|| panic!("missing node named {name}"))
    }

    #[derive(Debug, Clone, Copy)]
    enum ExpectedSelCase<'a> {
        Node(&'a str),
        ZeroBits(usize),
    }

    fn assert_zero_literal(f: &ir::Fn, nr: NodeRef, width: usize) {
        let node = f.get_node(nr);
        let NodePayload::Literal(value) = &node.payload else {
            panic!("expected zero literal; got {:?}", node.payload);
        };
        let bits = value.to_bits().expect("bits literal");
        assert_eq!(bits.get_bit_count(), width);
        for bit_index in 0..width {
            assert!(
                !bits.get_bit(bit_index).unwrap_or(true),
                "expected literal zero; got {:?}",
                value
            );
        }
    }

    fn assert_expected_sel_case(f: &ir::Fn, actual: NodeRef, expected: ExpectedSelCase) {
        match expected {
            ExpectedSelCase::Node(name) => {
                assert_eq!(actual, node_ref_by_name(f, name));
            }
            ExpectedSelCase::ZeroBits(width) => {
                assert_zero_literal(f, actual, width);
            }
        }
    }

    fn assert_named_sel(
        f: &ir::Fn,
        sel_name: &str,
        selector_name: &str,
        case0: ExpectedSelCase,
        case1: ExpectedSelCase,
    ) {
        let sel_ref = node_ref_by_name(f, sel_name);
        let NodePayload::Sel {
            selector,
            cases,
            default,
        } = &f.get_node(sel_ref).payload
        else {
            panic!(
                "expected node {sel_name} to be sel; got {:?}",
                f.get_node(sel_ref).payload
            );
        };
        assert_eq!(*selector, node_ref_by_name(f, selector_name));
        assert_eq!(*default, None);
        assert_eq!(cases.len(), 2);
        assert_expected_sel_case(f, cases[0], case0);
        assert_expected_sel_case(f, cases[1], case1);
    }

    fn is_not_of(f: &ir::Fn, nr: NodeRef, arg: NodeRef) -> bool {
        matches!(
            f.get_node(nr).payload.clone(),
            NodePayload::Unop(Unop::Not, inner) if inner == arg
        )
    }

    fn is_sign_ext_of(f: &ir::Fn, nr: NodeRef, arg: NodeRef, width: usize) -> bool {
        matches!(
            f.get_node(nr).payload.clone(),
            NodePayload::SignExt {
                arg: sign_ext_arg,
                new_bit_count,
            } if sign_ext_arg == arg && new_bit_count == width
        )
    }

    fn is_sign_ext_not_of(f: &ir::Fn, nr: NodeRef, arg: NodeRef, width: usize) -> bool {
        let NodePayload::SignExt {
            arg: not_ref,
            new_bit_count,
        } = f.get_node(nr).payload.clone()
        else {
            return false;
        };
        new_bit_count == width && is_not_of(f, not_ref, arg)
    }

    fn has_and_of_x_and_sign_ext_not_kill(f: &ir::Fn) -> bool {
        let x = node_ref_by_name(f, "x");
        let kill = node_ref_by_name(f, "kill");
        f.nodes.iter().any(|node| {
            let NodePayload::Nary(NaryOp::And, operands) = &node.payload else {
                return false;
            };
            operands.len() == 2
                && ((operands[0] == x && is_sign_ext_not_of(f, operands[1], kill, 8))
                    || (operands[1] == x && is_sign_ext_not_of(f, operands[0], kill, 8)))
        })
    }

    fn has_add_of_x_and_sign_ext_kill(f: &ir::Fn) -> bool {
        let x = node_ref_by_name(f, "x");
        let kill = node_ref_by_name(f, "kill");
        f.nodes.iter().any(|node| {
            let NodePayload::Binop(Binop::Add, lhs, rhs) = node.payload.clone() else {
                return false;
            };
            (lhs == x && is_sign_ext_of(f, rhs, kill, 8))
                || (rhs == x && is_sign_ext_of(f, lhs, kill, 8))
        })
    }

    #[test]
    fn aug_opt_canonicalizes_exact_wide_not_mask_to_sel_for_xls_opt() {
        let ir_text = r#"package mask_to_sel_not

top fn f(kill: bits[1] id=1, x: bits[8] id=2) -> bits[8] {
  kill8: bits[8] = sign_ext(kill, new_bit_count=8, id=3)
  value: bits[8] = add(x, kill8, id=4)
  nkill: bits[1] = not(kill, id=5)
  mask: bits[8] = sign_ext(nkill, new_bit_count=8, id=6)
  ret out: bits[8] = and(mask, value, id=7)
}
"#;
        let mut f = parse_fn_clone(ir_text, "f");
        assert_eq!(canonicalize_exact_masks_to_sel_for_xls_opt(&mut f), 1);
        assert_named_sel(
            &f,
            "out",
            "kill",
            ExpectedSelCase::Node("value"),
            ExpectedSelCase::ZeroBits(8),
        );
    }

    #[test]
    fn aug_opt_canonicalizes_exact_wide_positive_mask_to_sel_for_xls_opt() {
        let ir_text = r#"package mask_to_sel_positive

top fn f(kill: bits[1] id=1, x: bits[8] id=2) -> bits[8] {
  kill8: bits[8] = sign_ext(kill, new_bit_count=8, id=3)
  value: bits[8] = add(x, kill8, id=4)
  mask: bits[8] = sign_ext(kill, new_bit_count=8, id=5)
  ret out: bits[8] = and(value, mask, id=6)
}
"#;
        let mut f = parse_fn_clone(ir_text, "f");
        assert_eq!(canonicalize_exact_masks_to_sel_for_xls_opt(&mut f), 1);
        assert_named_sel(
            &f,
            "out",
            "kill",
            ExpectedSelCase::ZeroBits(8),
            ExpectedSelCase::Node("value"),
        );
    }

    #[test]
    fn aug_opt_canonicalizes_one_bit_masks_to_sel_for_xls_opt() {
        let not_mask_ir = r#"package mask_to_sel_one_bit_not

top fn f(kill: bits[1] id=1, value1: bits[1] id=2) -> bits[1] {
  value: bits[1] = xor(value1, kill, id=3)
  nkill: bits[1] = not(kill, id=4)
  ret out: bits[1] = and(nkill, value, id=5)
}
"#;
        let mut not_mask_f = parse_fn_clone(not_mask_ir, "f");
        assert_eq!(
            canonicalize_exact_masks_to_sel_for_xls_opt(&mut not_mask_f),
            1
        );
        assert_named_sel(
            &not_mask_f,
            "out",
            "kill",
            ExpectedSelCase::Node("value"),
            ExpectedSelCase::ZeroBits(1),
        );

        let positive_mask_ir = r#"package mask_to_sel_one_bit_positive

top fn f(kill: bits[1] id=1, value1: bits[1] id=2) -> bits[1] {
  value: bits[1] = xor(value1, kill, id=3)
  ret out: bits[1] = and(kill, value, id=4)
}
"#;
        let mut positive_mask_f = parse_fn_clone(positive_mask_ir, "f");
        assert_eq!(
            canonicalize_exact_masks_to_sel_for_xls_opt(&mut positive_mask_f),
            1
        );
        assert_named_sel(
            &positive_mask_f,
            "out",
            "kill",
            ExpectedSelCase::ZeroBits(1),
            ExpectedSelCase::Node("value"),
        );
    }

    #[test]
    fn aug_opt_mask_to_sel_rejects_value_independent_of_predicate() {
        let ir_text = r#"package mask_to_sel_independent_value

top fn f(kill: bits[1] id=1, x: bits[8] id=2, y: bits[8] id=3) -> bits[8] {
  value: bits[8] = add(x, y, id=4)
  nkill: bits[1] = not(kill, id=5)
  mask: bits[8] = sign_ext(nkill, new_bit_count=8, id=6)
  ret out: bits[8] = and(mask, value, id=7)
}
"#;
        let mut f = parse_fn_clone(ir_text, "f");
        assert_eq!(canonicalize_exact_masks_to_sel_for_xls_opt(&mut f), 0);
        assert!(matches!(
            f.get_node(node_ref_by_name(&f, "out")).payload,
            NodePayload::Nary(NaryOp::And, _)
        ));
    }

    #[test]
    fn aug_opt_mask_to_sel_rejects_non_exact_and_shapes() {
        let three_input_ir = r#"package mask_to_sel_three_input_and

top fn f(kill: bits[1] id=1, x: bits[8] id=2, other: bits[8] id=3) -> bits[8] {
  kill8: bits[8] = sign_ext(kill, new_bit_count=8, id=4)
  value: bits[8] = add(x, kill8, id=5)
  nkill: bits[1] = not(kill, id=6)
  mask: bits[8] = sign_ext(nkill, new_bit_count=8, id=7)
  ret out: bits[8] = and(mask, value, other, id=8)
}
"#;
        let mut three_input_f = parse_fn_clone(three_input_ir, "f");
        assert_eq!(
            canonicalize_exact_masks_to_sel_for_xls_opt(&mut three_input_f),
            0
        );

        let nested_ir = r#"package mask_to_sel_nested_and

top fn f(kill: bits[1] id=1, x: bits[8] id=2, other: bits[8] id=3) -> bits[8] {
  kill8: bits[8] = sign_ext(kill, new_bit_count=8, id=4)
  value: bits[8] = add(x, kill8, id=5)
  nkill: bits[1] = not(kill, id=6)
  mask: bits[8] = sign_ext(nkill, new_bit_count=8, id=7)
  partial: bits[8] = and(mask, value, id=8)
  ret out: bits[8] = and(partial, other, id=9)
}
"#;
        let mut nested_f = parse_fn_clone(nested_ir, "f");
        assert_eq!(
            canonicalize_exact_masks_to_sel_for_xls_opt(&mut nested_f),
            0
        );
    }

    #[test]
    fn aug_opt_sandwich_mask_to_sel_before_post_opt_characterization() {
        let ir_text = r#"package composite_aug_and_mask

top fn f(kill: bits[1] id=1, x: bits[8] id=2, y: bits[8] id=3, z: bits[8] id=4) -> bits[9] {
  nkill: bits[1] = not(kill, id=5)
  mask: bits[8] = sign_ext(nkill, new_bit_count=8, id=6)
  kill8: bits[8] = sign_ext(kill, new_bit_count=8, id=7)
  value: bits[8] = add(x, kill8, id=8)
  masked: bits[8] = and(mask, value, id=9)

  selv: bits[8] = sel(kill, cases=[y, z], id=10)
  one8: bits[8] = literal(value=1, id=11)
  ne1: bits[1] = ne(selv, one8, id=12)
  pred: bits[1] = nor(kill, ne1, id=13)

  ret out: bits[9] = concat(masked, pred, id=14)
}
"#;
        let out = run_aug_opt_over_ir_text_with_stats(
            ir_text,
            Some("f"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::Sandwich,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt sandwich");

        assert_eq!(out.rewrite_stats.guarded_sel_ne1_nor, 1);
        assert!(
            out.rewrite_stats.mask_to_sel_for_xls_opt >= 1,
            "expected mask-to-sel rewrite; output:\n{}",
            out.output_text
        );
        assert!(out.rewrote());

        let f = parse_fn_clone(&out.output_text, "f");
        assert!(
            has_and_of_x_and_sign_ext_not_kill(&f),
            "expected final live cone to include and(x, sign_ext(not(kill)));\n{}",
            out.output_text
        );
        assert!(
            !has_add_of_x_and_sign_ext_kill(&f),
            "expected final live cone to remove add(x, sign_ext(kill));\n{}",
            out.output_text
        );

        quickcheck_ir_text_fn_equivalence_ubits_le64(
            ir_text,
            &out.output_text,
            "f",
            &[1, 8, 8, 8],
            /* random_samples= */ 2000,
        );
    }

    #[test]
    fn aug_opt_pir_only_does_not_canonicalize_mask_to_sel_for_xls_opt() {
        let ir_text = r#"package pir_only_mask_to_sel

top fn f(kill: bits[1] id=1, x: bits[8] id=2) -> bits[8] {
  kill8: bits[8] = sign_ext(kill, new_bit_count=8, id=3)
  value: bits[8] = add(x, kill8, id=4)
  nkill: bits[1] = not(kill, id=5)
  mask: bits[8] = sign_ext(nkill, new_bit_count=8, id=6)
  ret out: bits[8] = and(mask, value, id=7)
}
"#;
        let out = run_aug_opt_over_ir_text_with_stats(
            ir_text,
            Some("f"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt pir-only");

        assert_eq!(out.rewrite_stats.mask_to_sel_for_xls_opt, 0);
        let f = parse_fn_clone(&out.output_text, "f");
        assert!(
            f.nodes
                .iter()
                .all(|node| !matches!(node.payload, NodePayload::Sel { .. })),
            "pir-only should not introduce mask-to-sel canonicalization;\n{}",
            out.output_text
        );
        assert!(matches!(
            f.get_node(node_ref_by_name(&f, "out")).payload,
            NodePayload::Nary(NaryOp::And, _)
        ));
    }

    #[test]
    fn aug_opt_selected_opposite_subtracts_width_sweep_exhaustive_equiv() {
        for width in 1..=8usize {
            let ir_text = selected_opposite_subtracts_ir(width);
            let out = run_selected_sub_aug_opt(&ir_text);
            let expected_rewrites = usize::from(width >= 4);
            assert_eq!(
                out.rewrite_stats.selected_opposite_subtracts, expected_rewrites,
                "unexpected rewrite count for width {width}; output:\n{}",
                out.output_text
            );
            exhaustive_ir_text_fn_equivalence_ubits(
                &ir_text,
                &out.output_text,
                "selected_sub_qor",
                &[1, width, width],
            );
        }
    }

    #[test]
    fn aug_opt_rewrites_selected_opposite_subtracts_structure() {
        let ir_text = selected_opposite_subtracts_ir(8);
        let out = run_selected_sub_aug_opt(&ir_text);
        assert_eq!(out.rewrite_stats.selected_opposite_subtracts, 1);

        let mut p = ir_parser::Parser::new(&out.output_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("selected_sub_qor").expect("top fn");
        let ret_nr = f.ret_node_ref.expect("ret node");
        let ret_node = resolve_identity(f, ret_nr);
        let NodePayload::Binop(Binop::Sub, lhs, rhs) = ret_node.payload else {
            panic!(
                "expected ret to be sub(..); got {:?}\noutput:\n{}",
                ret_node.payload, out.output_text
            );
        };
        assert_sel_cases_text_ids(f, lhs, /* selector_text_id= */ 1, [3, 2]);
        assert_sel_cases_text_ids(f, rhs, /* selector_text_id= */ 1, [2, 3]);
    }

    #[test]
    fn aug_opt_selected_opposite_subtracts_negative_shapes() {
        // XLS rejects a useless default on a bits[1] selector with two cases,
        // so build this graph directly to isolate the `default: Some(_)` guard.
        let mut default_f = ir::Fn {
            graph: xlsynth_pir::ir::NodeGraph {
                name: "selected_sub_qor".to_string(),
                nodes: vec![
                    ir::Node {
                        text_id: 0,
                        name: None,
                        ty: Type::nil(),
                        payload: NodePayload::Nil,
                        pos: None,
                    },
                    ir::Node {
                        text_id: 1,
                        name: Some("p".to_string()),
                        ty: Type::Bits(1),
                        payload: NodePayload::Param,
                        pos: None,
                    },
                    ir::Node {
                        text_id: 2,
                        name: Some("a".to_string()),
                        ty: Type::Bits(8),
                        payload: NodePayload::Param,
                        pos: None,
                    },
                    ir::Node {
                        text_id: 3,
                        name: Some("b".to_string()),
                        ty: Type::Bits(8),
                        payload: NodePayload::Param,
                        pos: None,
                    },
                    ir::Node {
                        text_id: 4,
                        name: Some("ba".to_string()),
                        ty: Type::Bits(8),
                        payload: NodePayload::Binop(
                            Binop::Sub,
                            NodeRef { index: 3 },
                            NodeRef { index: 2 },
                        ),
                        pos: None,
                    },
                    ir::Node {
                        text_id: 5,
                        name: Some("ab".to_string()),
                        ty: Type::Bits(8),
                        payload: NodePayload::Binop(
                            Binop::Sub,
                            NodeRef { index: 2 },
                            NodeRef { index: 3 },
                        ),
                        pos: None,
                    },
                    ir::Node {
                        text_id: 6,
                        name: Some("out".to_string()),
                        ty: Type::Bits(8),
                        payload: NodePayload::Sel {
                            selector: NodeRef { index: 1 },
                            cases: vec![NodeRef { index: 4 }, NodeRef { index: 5 }],
                            default: Some(NodeRef { index: 2 }),
                        },
                        pos: None,
                    },
                ],
                outer_attrs: Vec::new(),
                inner_attrs: Vec::new(),
            },
            params: vec![
                NodeRef { index: 1 },
                NodeRef { index: 2 },
                NodeRef { index: 3 },
            ],
            ret_ty: Type::Bits(8),
            ret_node_ref: Some(NodeRef { index: 6 }),
        };
        assert_eq!(rewrite_selected_opposite_subtracts(&mut default_f), 0);
        assert!(matches!(
            default_f.nodes[6].payload,
            NodePayload::Sel {
                default: Some(_),
                ..
            }
        ));

        let default_ir = r#"package selected_sub_qor

top fn selected_sub_qor(p: bits[2] id=1, a: bits[8] id=2, b: bits[8] id=3) -> bits[8] {
  ba: bits[8] = sub(b, a, id=4)
  ab: bits[8] = sub(a, b, id=5)
  ret out: bits[8] = sel(p, cases=[ba, ab], default=a, id=6)
}
"#;
        let wide_selector_ir = r#"package selected_sub_qor

top fn selected_sub_qor(p: bits[2] id=1, a: bits[8] id=2, b: bits[8] id=3) -> bits[8] {
  ba: bits[8] = sub(b, a, id=4)
  ab: bits[8] = sub(a, b, id=5)
  ret out: bits[8] = sel(p, cases=[ba, ab, a, b], id=6)
}
"#;
        let non_opposite_ir = r#"package selected_sub_qor

top fn selected_sub_qor(p: bits[1] id=1, a: bits[8] id=2, b: bits[8] id=3, c: bits[8] id=4) -> bits[8] {
  ba: bits[8] = sub(b, a, id=5)
  ac: bits[8] = sub(a, c, id=6)
  ret out: bits[8] = sel(p, cases=[ba, ac], id=7)
}
"#;
        let multi_user_ir = r#"package selected_sub_qor

top fn selected_sub_qor(p: bits[1] id=1, a: bits[8] id=2, b: bits[8] id=3) -> bits[8] {
  ba: bits[8] = sub(b, a, id=4)
  ab: bits[8] = sub(a, b, id=5)
  selected: bits[8] = sel(p, cases=[ba, ab], id=6)
  ret out: bits[8] = add(selected, ba, id=7)
}
"#;

        for (name, ir_text) in [
            ("default", default_ir),
            ("wide_selector", wide_selector_ir),
            ("non_opposite", non_opposite_ir),
            ("multi_user", multi_user_ir),
        ] {
            let out = run_selected_sub_aug_opt(ir_text);
            assert_eq!(
                out.rewrite_stats.selected_opposite_subtracts, 0,
                "unexpected rewrite for {name}; output:\n{}",
                out.output_text
            );
        }
    }

    #[test]
    fn aug_opt_rewrites_guarded_sel_ne1_nor_and_opt_dces_sel() {
        let ir_text = r#"package bool_cone

top fn cone(leaf_22: bits[1] id=1, leaf_36: bits[8] id=2, leaf_37: bits[8] id=3) -> bits[1] {
  sel.4: bits[8] = sel(leaf_22, cases=[leaf_36, leaf_37], id=4)
  literal.5: bits[8] = literal(value=1, id=5)
  ne.6: bits[1] = ne(sel.4, literal.5, id=6)
  ret nor.7: bits[1] = nor(leaf_22, ne.6, id=7)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("cone"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::Sandwich,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt");

        // After aug-opt + libxls opt, the top function should not contain a
        // Sel.
        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("cone").expect("top fn");
        let has_sel = f
            .nodes
            .iter()
            .any(|n| matches!(n.payload, NodePayload::Sel { .. }));
        assert!(!has_sel, "expected sel to be DCE'd; got:\n{}", out_text);

        quickcheck_ir_text_fn_equivalence_ubits_le64(
            ir_text,
            &out_text,
            "cone",
            &[1, 8, 8],
            /* random_samples= */ 2000,
        );
    }

    #[test]
    fn aug_opt_rewrites_lsb_of_shll_to_shift_is_zero() {
        let ir_text = r#"package shll_lsb

top fn f(x: bits[8] id=1, s: bits[4] id=2) -> bits[1] {
  shll.3: bits[8] = shll(x, s, id=3)
  ret bit_slice.4: bits[1] = bit_slice(shll.3, start=0, width=1, id=4)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("f"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::Sandwich,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt");

        quickcheck_ir_text_fn_equivalence_ubits_le64(
            ir_text,
            &out_text,
            "f",
            &[8, 4],
            /* random_samples= */ 2000,
        );
    }

    #[test]
    fn aug_opt_hoists_or_reduce_across_sel() {
        let ir_text = r#"package sel_reduce

top fn cone(s: bits[1] id=1, a: bits[8] id=2, b: bits[8] id=3) -> bits[1] {
  sel.4: bits[8] = sel(s, cases=[a, b], id=4)
  ret or_reduce.5: bits[1] = or_reduce(sel.4, id=5)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("cone"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt");

        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("cone").expect("top fn");

        let ret_nr = f.ret_node_ref.expect("ret node");
        let ret_node = resolve_identity(f, ret_nr);
        match &ret_node.payload {
            NodePayload::Sel {
                selector, cases, ..
            } => {
                assert_eq!(f.get_node_ty(*selector), &Type::Bits(1));
                assert_eq!(cases.len(), 2, "expected 2-case sel; got:\n{}", out_text);
                for c in cases {
                    let cn = f.get_node(*c);
                    assert!(
                        matches!(cn.payload, NodePayload::Unop(Unop::OrReduce, _)),
                        "expected sel case to be or_reduce(..); got {:?}\noutput:\n{}",
                        cn.payload,
                        out_text
                    );
                }
            }
            other => panic!(
                "expected ret to be sel(or_reduce(..)); got {:?}\noutput:\n{}",
                other, out_text
            ),
        }

        quickcheck_ir_text_fn_equivalence_ubits_le64(
            ir_text,
            &out_text,
            "cone",
            &[1, 8, 8],
            /* random_samples= */ 2000,
        );
    }

    #[test]
    fn aug_opt_hoists_const_compare_across_priority_sel() {
        let ir_text = r#"package prio_cmp

top fn cone(sel: bits[2] id=1, a: bits[6] id=2, b: bits[6] id=3, d: bits[6] id=4) -> bits[1] {
  priority_sel.5: bits[6] = priority_sel(sel, cases=[a, b], default=d, id=5)
  literal.6: bits[6] = literal(value=21, id=6)
  ret eq.7: bits[1] = eq(priority_sel.5, literal.6, id=7)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("cone"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt");

        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("cone").expect("top fn");

        let ret_nr = f.ret_node_ref.expect("ret node");
        let ret_node = resolve_identity(f, ret_nr);
        match &ret_node.payload {
            NodePayload::PrioritySel { cases, default, .. } => {
                assert_eq!(cases.len(), 2);
                let default = default.expect("priority_sel should retain default");
                for c in cases.iter().chain([default].iter()) {
                    let cn = resolve_identity(f, *c);
                    assert!(
                        matches!(cn.payload, NodePayload::Binop(Binop::Eq, _, _)),
                        "expected priority_sel arm to be eq(..); got {:?}\noutput:\n{}",
                        cn.payload,
                        out_text
                    );
                }
            }
            other => panic!(
                "expected ret to be priority_sel(eq(..)); got {:?}\noutput:\n{}",
                other, out_text
            ),
        }

        quickcheck_ir_text_fn_equivalence_ubits_le64(
            ir_text,
            &out_text,
            "cone",
            &[2, 6, 6, 6],
            /* random_samples= */ 2000,
        );
    }

    #[test]
    fn aug_opt_does_not_hoist_compare_when_selected_value_has_multiple_users() {
        let ir_text = r#"package no_hoist_multi_user

top fn cone(s: bits[1] id=1, a: bits[3] id=2, b: bits[3] id=3) -> bits[1] {
  sel.4: bits[3] = sel(s, cases=[a, b], id=4)
  literal.5: bits[3] = literal(value=1, id=5)
  literal.6: bits[3] = literal(value=2, id=6)
  eq.7: bits[1] = eq(sel.4, literal.5, id=7)
  eq.8: bits[1] = eq(sel.4, literal.6, id=8)
  ret or.9: bits[1] = or(eq.7, eq.8, id=9)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("cone"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt");

        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("cone").expect("top fn");

        let mut saw_eq_over_sel = 0usize;
        for node in &f.nodes {
            if let NodePayload::Binop(Binop::Eq, lhs, rhs) = node.payload {
                let lhs_is_sel = matches!(f.get_node(lhs).payload, NodePayload::Sel { .. });
                let rhs_is_sel = matches!(f.get_node(rhs).payload, NodePayload::Sel { .. });
                if lhs_is_sel || rhs_is_sel {
                    saw_eq_over_sel += 1;
                }
            }
        }
        assert!(
            saw_eq_over_sel >= 2,
            "expected compares to remain over selected value when it has multiple users;\noutput:\n{}",
            out_text
        );

        quickcheck_ir_text_fn_equivalence_ubits_le64(
            ir_text,
            &out_text,
            "cone",
            &[1, 3, 3],
            /* random_samples= */ 2000,
        );
    }

    #[test]
    fn aug_opt_aug_opt_only_rewrites_without_liblxls_dce() {
        let ir_text = r#"package bool_cone

top fn cone(leaf_22: bits[1] id=1, leaf_36: bits[8] id=2, leaf_37: bits[8] id=3) -> bits[1] {
  sel.4: bits[8] = sel(leaf_22, cases=[leaf_36, leaf_37], id=4)
  literal.5: bits[8] = literal(value=1, id=5)
  ne.6: bits[1] = ne(sel.4, literal.5, id=6)
  ret nor.7: bits[1] = nor(leaf_22, ne.6, id=7)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("cone"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt aug-opt-only");

        // In aug-opt-only mode, we still expect the Nor rewrite to have
        // fired...
        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("cone").expect("top fn");
        let has_nor = f
            .nodes
            .iter()
            .any(|n| matches!(n.payload, NodePayload::Nary(NaryOp::Nor, _)));
        assert!(!has_nor, "expected nor to be rewritten; got:\n{}", out_text);

        // ...but we do not expect libxls DCE to have removed the Sel.
        let has_sel = f
            .nodes
            .iter()
            .any(|n| matches!(n.payload, NodePayload::Sel { .. }));
        assert!(
            has_sel,
            "expected sel to remain without libxls opt; got:\n{}",
            out_text
        );

        quickcheck_ir_text_fn_equivalence_ubits_le64(
            ir_text,
            &out_text,
            "cone",
            &[1, 8, 8],
            /* random_samples= */ 2000,
        );
    }

    #[test]
    fn aug_opt_aug_opt_only_preserves_requested_top_in_output() {
        let ir_text = r#"package top_swap

top fn a(x: bits[1] id=1) -> bits[1] {
  ret identity.2: bits[1] = identity(x, id=2)
}

fn b(y: bits[1] id=10) -> bits[1] {
  ret identity.11: bits[1] = identity(y, id=11)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("b"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt aug-opt-only");

        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        match &pkg.top {
            Some((name, ir::MemberType::Function)) => assert_eq!(name, "b"),
            other => panic!("expected top fn 'b', got {:?}", other),
        }
    }

    #[test]
    fn aug_opt_sandwich_preserves_existing_extension_ops_via_ffi_wrappers() {
        let ir_text = r#"package has_ext

top fn main(x: bits[4] id=1) -> bits[3] {
  ret leading_zeroes: bits[3] = ext_clz(x, offset=0, new_bit_count=3, id=2)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("main"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::Sandwich,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt should preserve ext ops through FFI wrappers");

        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("main").expect("top fn");
        let ret_nr = f.ret_node_ref.expect("ret node");
        let ret_node = f.get_node(ret_nr);
        assert!(
            matches!(ret_node.payload, NodePayload::ExtClz { .. }),
            "expected ext_clz to survive sandwich mode; output:\n{}",
            out_text
        );

        exhaustive_ir_text_fn_equivalence_ubits(ir_text, &out_text, "main", &[4]);
    }

    #[test]
    fn aug_opt_pir_only_allows_existing_extension_ops() {
        let ir_text = r#"package has_ext

top fn main(x: bits[4] id=1) -> bits[3] {
  ret leading_zeroes: bits[3] = ext_clz(x, offset=0, new_bit_count=3, id=2)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("main"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt pir-only should not reject ext ops");

        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("main").expect("top fn");
        let ret_nr = f.ret_node_ref.expect("ret node");
        let ret_node = f.get_node(ret_nr);
        assert!(
            matches!(ret_node.payload, NodePayload::ExtClz { .. }),
            "expected ext_clz to pass through pir-only mode; output:\n{}",
            out_text
        );
    }

    #[test]
    fn aug_opt_rewrites_eq_priority_sel_to_selector_predicate_when_default_cannot_match() {
        let ir_text = r#"package prio_eq

top fn cone(sel: bits[1] id=1, x: bits[5] id=2) -> bits[1] {
  literal.3: bits[6] = literal(value=0, id=3)
  literal.4: bits[1] = literal(value=1, id=4)
  concat.5: bits[6] = concat(literal.4, x, id=5)
  priority_sel.6: bits[6] = priority_sel(sel, cases=[literal.3], default=concat.5, id=6)
  ret eq.7: bits[1] = eq(priority_sel.6, literal.3, id=7)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("cone"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt");

        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("cone").expect("top fn");

        // In PirOnly mode we do not run libxls optimization after rewriting, so
        // we do not expect dead nodes to be removed. Instead, assert
        // that the return no longer depends on the priority_sel and is
        // rewritten to the selector.
        let ret_nr = f.ret_node_ref.expect("ret node");
        let ret_node = f.get_node(ret_nr);
        assert_eq!(ret_node.ty, Type::Bits(1));
        match &ret_node.payload {
            NodePayload::Unop(Unop::Identity, op) => {
                // Param nodes are at indices 1..=params.len() in signature
                // order.
                assert_eq!(*op, NodeRef { index: 1 });
            }
            other => panic!("unexpected ret payload: {:?}\noutput:\n{}", other, out_text),
        }

        quickcheck_ir_text_fn_equivalence_ubits_le64(
            ir_text,
            &out_text,
            "cone",
            &[1, 5],
            /* random_samples= */ 2000,
        );
    }

    #[test]
    fn aug_opt_rewrites_eq_add_zero_to_eq_rhs_sub_when_addend_is_small_set() {
        let ir_text = r#"package add_eq_zero_smallset

top fn cone(leaf_52: bits[2] id=1, y: bits[5] id=2) -> bits[1] {
  literal.3: bits[3] = literal(value=5, id=3)
  not.4: bits[2] = not(leaf_52, id=4)
  concat.5: bits[5] = concat(literal.3, not.4, id=5)
  add.6: bits[5] = add(concat.5, y, id=6)
  literal.7: bits[5] = literal(value=0, id=7)
  ret eq.8: bits[1] = eq(add.6, literal.7, id=8)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("cone"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt");

        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("cone").expect("top fn");

        let ret_nr = f.ret_node_ref.expect("ret node");
        let ret_node = f.get_node(ret_nr);
        assert_eq!(ret_node.ty, Type::Bits(1));
        let NodePayload::Binop(Binop::Eq, lhs, rhs) = ret_node.payload else {
            panic!(
                "expected ret to be eq(..); got {:?}\noutput:\n{}",
                ret_node.payload, out_text
            );
        };

        // We should solve for the `y` parameter (second param => node index 2).
        assert_eq!(lhs, NodeRef { index: 2 });
        let rhs_node = f.get_node(rhs);
        let NodePayload::Binop(Binop::Sub, sub_lhs, sub_rhs) = rhs_node.payload else {
            panic!(
                "expected rhs to be sub(..); got {:?}\noutput:\n{}",
                rhs_node.payload, out_text
            );
        };

        // Ensure we reused the existing literal-0 node.
        assert_eq!(f.get_node(sub_lhs).text_id, 7);
        // Ensure we subtracted the small-set addend.
        assert_eq!(f.get_node(sub_rhs).text_id, 5);

        quickcheck_ir_text_fn_equivalence_ubits_le64(
            ir_text,
            &out_text,
            "cone",
            &[2, 5],
            /* random_samples= */ 2000,
        );
    }

    #[test]
    fn aug_opt_rewrites_ne_add_all_ones_to_ne_not() {
        let ir_text = r#"package add_ne_all_ones

top fn cone(leaf_303: bits[8] id=1, leaf_304: bits[8] id=2) -> bits[1] {
  literal.3: bits[8] = literal(value=255, id=3)
  add.4: bits[8] = add(leaf_303, leaf_304, id=4)
  ret ne.5: bits[1] = ne(add.4, literal.3, id=5)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("cone"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt");

        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("cone").expect("top fn");

        let ret_nr = f.ret_node_ref.expect("ret node");
        let ret_node = f.get_node(ret_nr);
        assert_eq!(ret_node.ty, Type::Bits(1));

        let NodePayload::Binop(Binop::Ne, lhs, rhs) = ret_node.payload else {
            panic!(
                "expected ret to be ne(..); got {:?}\noutput:\n{}",
                ret_node.payload, out_text
            );
        };
        let lhs_node = f.get_node(lhs);
        match lhs_node.payload {
            NodePayload::Unop(Unop::Not, arg) => {
                assert_eq!(f.get_node(arg).text_id, 1);
            }
            _ => panic!(
                "expected lhs to be not(param); got {:?}\noutput:\n{}",
                lhs_node.payload, out_text
            ),
        }
        assert_eq!(f.get_node(rhs).text_id, 2);

        quickcheck_ir_text_fn_equivalence_ubits_le64(
            ir_text,
            &out_text,
            "cone",
            &[8, 8],
            /* random_samples= */ 2000,
        );
    }

    #[test]
    fn aug_opt_rewrites_eq_shll_slice_literal_to_require_zero_shift() {
        let ir_text = r#"package shll_eq_all_ones

top fn cone(leaf_168: bits[10] id=1, leaf_236: bits[4] id=2) -> bits[1] {
  bit_slice.3: bits[9] = bit_slice(leaf_168, start=0, width=9, id=3)
  shll.4: bits[9] = shll(bit_slice.3, leaf_236, id=4)
  bit_slice.5: bits[7] = bit_slice(shll.4, start=1, width=7, id=5)
  literal.6: bits[7] = literal(value=127, id=6)
  ret eq.7: bits[1] = eq(bit_slice.5, literal.6, id=7)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("cone"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt");

        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("cone").expect("top fn");

        let ret_nr = f.ret_node_ref.expect("ret node");
        let ret_node = f.get_node(ret_nr);
        assert_eq!(ret_node.ty, Type::Bits(1));

        let NodePayload::Nary(NaryOp::Or, terms) = &ret_node.payload else {
            panic!(
                "expected ret to be or(..) after rewrite; got {:?}\noutput:\n{}",
                ret_node.payload, out_text
            );
        };
        assert_eq!(
            terms.len(),
            2,
            "expected 2-term or; got:
{}",
            out_text
        );

        quickcheck_ir_text_fn_equivalence_ubits_le64(
            ir_text,
            &out_text,
            "cone",
            &[10, 4],
            /* random_samples= */ 2000,
        );
    }

    #[test]
    fn aug_opt_rewrites_eq_shll_slice_non_all_ones_literal_to_shift_terms() {
        let ir_text = r#"package shll_eq_literal

top fn cone(x: bits[10] id=1, s: bits[4] id=2) -> bits[1] {
  bit_slice.3: bits[9] = bit_slice(x, start=0, width=9, id=3)
  shll.4: bits[9] = shll(bit_slice.3, s, id=4)
  bit_slice.5: bits[7] = bit_slice(shll.4, start=1, width=7, id=5)
  literal.6: bits[7] = literal(value=62, id=6)
  ret eq.7: bits[1] = eq(bit_slice.5, literal.6, id=7)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("cone"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt");

        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("cone").expect("top fn");

        let ret_nr = f.ret_node_ref.expect("ret node");
        let ret_node = f.get_node(ret_nr);
        assert_eq!(ret_node.ty, Type::Bits(1));
        let NodePayload::Nary(NaryOp::Or, terms) = &ret_node.payload else {
            panic!(
                "expected ret to be or(..) after rewrite; got {:?}\noutput:\n{}",
                ret_node.payload, out_text
            );
        };
        assert!(
            terms.len() >= 2,
            "expected >=2 terms after shift-case expansion; got {}\n{}",
            terms.len(),
            out_text
        );

        quickcheck_ir_text_fn_equivalence_ubits_le64(
            ir_text,
            &out_text,
            "cone",
            &[10, 4],
            /* random_samples= */ 2000,
        );
    }

    #[test]
    fn aug_opt_eq_shll_slice_zero_literal_covers_high_shift_tail() {
        let ir_text = r#"package shll_eq_zero_high_shift_tail

top fn cone(x: bits[9] id=1, s: bits[4] id=2) -> bits[1] {
  shll.3: bits[9] = shll(x, s, id=3)
  bit_slice.4: bits[7] = bit_slice(shll.3, start=1, width=7, id=4)
  literal.5: bits[7] = literal(value=0, id=5)
  ret eq.6: bits[1] = eq(bit_slice.4, literal.5, id=6)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("cone"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt");

        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("cone").expect("top fn");
        let ret_nr = f.ret_node_ref.expect("ret node");
        let ret_node = f.get_node(ret_nr);
        assert_eq!(ret_node.ty, Type::Bits(1));
        assert!(
            matches!(
                ret_node.payload,
                NodePayload::Nary(NaryOp::Or, _) | NodePayload::Unop(Unop::Identity, _)
            ),
            "expected disjunction/identity shift-case rewrite; got {:?}\noutput:\n{}",
            ret_node.payload,
            out_text
        );

        // Proof-style check for the reported regression shape: verify all x,s.
        exhaustive_ir_text_fn_equivalence_ubits(ir_text, &out_text, "cone", &[9, 4]);
    }

    #[test]
    fn aug_opt_eq_shll_slice_literal_small_width_exhaustive_sweep() {
        for x_width in 1..=4usize {
            for s_width in 1..=3usize {
                for start in 0..x_width {
                    for width in 1..=(x_width - start) {
                        let literal_count = 1usize << width;
                        for literal in 0..literal_count {
                            let ir_text = format!(
                                r#"package shll_eq_sweep

top fn cone(x: bits[{x_width}] id=1, s: bits[{s_width}] id=2) -> bits[1] {{
  shll.3: bits[{x_width}] = shll(x, s, id=3)
  bit_slice.4: bits[{width}] = bit_slice(shll.3, start={start}, width={width}, id=4)
  literal.5: bits[{width}] = literal(value={literal}, id=5)
  ret eq.6: bits[1] = eq(bit_slice.4, literal.5, id=6)
}}
"#
                            );

                            let out_text = run_aug_opt_over_ir_text(
                                &ir_text,
                                Some("cone"),
                                AugOptOptions {
                                    enable: true,
                                    rounds: 1,
                                    mode: AugOptMode::PirOnly,
                                    ..Default::default()
                                },
                                &mut TiedCosts,
                            )
                            .expect("aug opt");

                            exhaustive_ir_text_fn_equivalence_ubits(
                                &ir_text,
                                &out_text,
                                "cone",
                                &[x_width, s_width],
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn aug_opt_skips_eq_shll_slice_literal_when_term_estimate_exceeds_cap() {
        let cap = EQ_SHLL_SLICE_LITERAL_MAX_SHIFT_CASE_TERMS;
        let width = cap.saturating_add(1);
        let ir_text = format!(
            r#"package shll_eq_skip_cap

top fn cone(x: bits[{width}] id=1, s: bits[7] id=2) -> bits[1] {{
  shll.3: bits[{width}] = shll(x, s, id=3)
  bit_slice.4: bits[{width}] = bit_slice(shll.3, start=0, width={width}, id=4)
  literal.5: bits[{width}] = literal(value=0, id=5)
  ret eq.6: bits[1] = eq(bit_slice.4, literal.5, id=6)
}}
"#
        );

        let out_text = run_aug_opt_over_ir_text(
            &ir_text,
            Some("cone"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt");

        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("cone").expect("top fn");
        let ret_nr = f.ret_node_ref.expect("ret node");
        let ret_node = f.get_node(ret_nr);
        assert!(
            matches!(ret_node.payload, NodePayload::Binop(Binop::Eq, _, _)),
            "rewrite should bail out above cap; got {:?}\noutput:\n{}",
            ret_node.payload,
            out_text
        );
    }

    #[test]
    fn aug_opt_rewrites_pow2_msb_compare_with_eq_tiebreak() {
        let ir_text = r#"package pow2_cmp

top fn main(a: bits[10] id=1, b: bits[10] id=2) -> bits[1] {
  smul.17: bits[20] = smul(a, b, id=17)
  bit_slice.8: bits[9] = bit_slice(smul.17, start=0, width=9, id=8)
  literal.9: bits[9] = literal(value=256, id=9)
  eq.10: bits[1] = eq(bit_slice.8, literal.9, id=10)
  bit_slice.11: bits[1] = bit_slice(smul.17, start=9, width=1, id=11)
  ugt.12: bits[1] = ugt(bit_slice.8, literal.9, id=12)
  and.13: bits[1] = and(eq.10, bit_slice.11, id=13)
  ret or.14: bits[1] = or(ugt.12, and.13, id=14)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("main"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt");

        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("main").expect("top fn");

        let ret_nr = f.ret_node_ref.expect("ret node");
        let ret_node = f.get_node(ret_nr);
        assert_eq!(ret_node.ty, Type::Bits(1));
        match &ret_node.payload {
            NodePayload::Nary(NaryOp::And, ops) => {
                assert_eq!(ops.len(), 2, "expected 2-input and; got:\n{}", out_text);
            }
            other => panic!(
                "expected ret to be an and(..) after rewrite; got {:?}\noutput:\n{}",
                other, out_text
            ),
        }

        quickcheck_ir_text_fn_equivalence_ubits_le64(
            ir_text,
            &out_text,
            "main",
            &[10, 10],
            /* random_samples= */ 2000,
        );
    }

    #[test]
    fn aug_opt_rewrites_ne_shrl_slice_with_upper_known_ones_and_bounded_shift() {
        // Known-one bits are injected above the low-W slice. When the shift
        // amount is in [1, x_width-1], those known ones must land in-range.
        let ir_text = r#"package shrl_known_one

top fn cone(x: bits[8] id=1, a: bits[7] id=2) -> bits[1] {
  literal.3: bits[2] = literal(value=3, id=3)
  concat.4: bits[10] = concat(literal.3, x, id=4)
  literal.5: bits[7] = literal(value=15, id=5)
  and.6: bits[7] = and(a, literal.5, id=6)
  shrl.7: bits[10] = shrl(concat.4, and.6, id=7)
  bit_slice.8: bits[8] = bit_slice(shrl.7, start=0, width=8, id=8)
  literal.9: bits[8] = literal(value=0, id=9)
  ret ne.10: bits[1] = ne(bit_slice.8, literal.9, id=10)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("cone"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt");

        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("cone").expect("top fn");
        let ret_nr = f.ret_node_ref.expect("ret node");
        let ret_node = f.get_node(ret_nr);
        assert_eq!(ret_node.ty, Type::Bits(1));
        // The return should no longer be a direct ne(bit_slice(shrl(...)), 0).
        assert!(
            !matches!(ret_node.payload, NodePayload::Binop(Binop::Ne, _, _)),
            "expected ret to be predicate-based; got {:?}\noutput:\n{}",
            ret_node.payload,
            out_text
        );

        quickcheck_ir_text_fn_equivalence_ubits_le64(
            ir_text,
            &out_text,
            "cone",
            &[8, 7],
            /* random_samples= */ 2000,
        );
    }

    #[test]
    fn aug_opt_aug_opt_only_rounds_zero_sets_requested_top_in_output() {
        let ir_text = r#"package top_swap_zero_rounds

top fn a(x: bits[1] id=1) -> bits[1] {
  ret identity.2: bits[1] = identity(x, id=2)
}

fn b(y: bits[1] id=10) -> bits[1] {
  ret identity.11: bits[1] = identity(y, id=11)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("b"),
            AugOptOptions {
                enable: true,
                rounds: 0,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt aug-opt-only rounds=0");

        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        match &pkg.top {
            Some((name, ir::MemberType::Function)) => assert_eq!(name, "b"),
            other => panic!("expected top fn 'b', got {:?}", other),
        }
    }

    #[test]
    fn aug_opt_aug_opt_only_rounds_zero_invalid_top_is_error() {
        let ir_text = r#"package top_swap_zero_rounds_invalid_top

top fn a(x: bits[1] id=1) -> bits[1] {
  ret identity.2: bits[1] = identity(x, id=2)
}
"#;

        let err = run_aug_opt_over_ir_text(
            ir_text,
            Some("nope"),
            AugOptOptions {
                enable: true,
                rounds: 0,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect_err("expected invalid top to error");
        assert_eq!(err, "aug_opt: PIR package missing top fn 'nope'");
    }

    fn node_is_selection_like(f: &ir::Fn, nr: NodeRef) -> bool {
        matches!(
            f.get_node(nr).payload,
            NodePayload::Sel { .. } | NodePayload::PrioritySel { .. }
        )
    }

    #[test]
    fn aug_opt_distributes_umod_across_sel_operand() {
        let ir_text = r#"package umod_sel

top fn cone(s: bits[1] id=1, x: bits[8] id=2, a: bits[8] id=3, b: bits[8] id=4) -> bits[8] {
  sel.5: bits[8] = sel(s, cases=[a, b], id=5)
  ret umod.6: bits[8] = umod(x, sel.5, id=6)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("cone"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt");

        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("cone").expect("top fn");

        for n in &f.nodes {
            if let NodePayload::Binop(Binop::Umod, lhs, rhs) = n.payload {
                assert!(
                    !node_is_selection_like(f, lhs),
                    "lhs of umod should not be selection-like after rewrite; output:\n{}",
                    out_text
                );
                assert!(
                    !node_is_selection_like(f, rhs),
                    "rhs of umod should not be selection-like after rewrite; output:\n{}",
                    out_text
                );
            }
        }

        quickcheck_ir_text_fn_equivalence_ubits_le64(
            ir_text,
            &out_text,
            "cone",
            &[1, 8, 8, 8],
            /* random_samples= */ 2000,
        );
    }

    #[test]
    fn aug_opt_distributes_umod_when_both_operands_are_selections() {
        let ir_text = r#"package umod_both_selects

top fn cone(
  s0: bits[1] id=1,
  p: bits[2] id=2,
  a0: bits[8] id=3, a1: bits[8] id=4,
  b0: bits[8] id=5, b1: bits[8] id=6, bd: bits[8] id=7
) -> bits[8] {
  sel.10: bits[8] = sel(s0, cases=[a0, a1], id=10)
  priority_sel.11: bits[8] = priority_sel(p, cases=[b0, b1], default=bd, id=11)
  ret umod.12: bits[8] = umod(sel.10, priority_sel.11, id=12)
}
"#;

        let out_text = run_aug_opt_over_ir_text(
            ir_text,
            Some("cone"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt");

        let mut p = ir_parser::Parser::new(&out_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("cone").expect("top fn");

        for n in &f.nodes {
            if let NodePayload::Binop(Binop::Umod, lhs, rhs) = n.payload {
                assert!(
                    !node_is_selection_like(f, lhs),
                    "lhs of umod should not be selection-like after rewrite; output:\n{}",
                    out_text
                );
                assert!(
                    !node_is_selection_like(f, rhs),
                    "rhs of umod should not be selection-like after rewrite; output:\n{}",
                    out_text
                );
            }
        }

        quickcheck_ir_text_fn_equivalence_ubits_le64(
            ir_text,
            &out_text,
            "cone",
            &[1, 2, 8, 8, 8, 8, 8],
            /* random_samples= */ 2000,
        );
    }

    #[test]
    fn aug_opt_skips_umod_distribution_when_estimated_expansion_exceeds_cap() {
        let ir_text = r#"package umod_skip_large_expansion

top fn cone(
  s0: bits[1] id=1, s1: bits[1] id=2, s2: bits[1] id=3, s3: bits[1] id=4, s4: bits[1] id=5, s5: bits[1] id=6,
  t0: bits[1] id=7, t1: bits[1] id=8, t2: bits[1] id=9, t3: bits[1] id=10, t4: bits[1] id=11, t5: bits[1] id=12,
  a0: bits[8] id=20, a1: bits[8] id=21, a2: bits[8] id=22, a3: bits[8] id=23,
  a4: bits[8] id=24, a5: bits[8] id=25, a6: bits[8] id=26, a7: bits[8] id=27,
  b0: bits[8] id=30, b1: bits[8] id=31, b2: bits[8] id=32, b3: bits[8] id=33,
  b4: bits[8] id=34, b5: bits[8] id=35, b6: bits[8] id=36, b7: bits[8] id=37
) -> bits[8] {
  a01: bits[8] = sel(s0, cases=[a0, a1], id=100)
  a23: bits[8] = sel(s1, cases=[a2, a3], id=101)
  a45: bits[8] = sel(s2, cases=[a4, a5], id=102)
  a67: bits[8] = sel(s3, cases=[a6, a7], id=103)
  a0123: bits[8] = sel(s4, cases=[a01, a23], id=104)
  a4567: bits[8] = sel(s5, cases=[a45, a67], id=105)
  lhs: bits[8] = sel(s0, cases=[a0123, a4567], id=106)

  b01: bits[8] = sel(t0, cases=[b0, b1], id=110)
  b23: bits[8] = sel(t1, cases=[b2, b3], id=111)
  b45: bits[8] = sel(t2, cases=[b4, b5], id=112)
  b67: bits[8] = sel(t3, cases=[b6, b7], id=113)
  b0123: bits[8] = sel(t4, cases=[b01, b23], id=114)
  b4567: bits[8] = sel(t5, cases=[b45, b67], id=115)
  rhs: bits[8] = sel(t0, cases=[b0123, b4567], id=116)

  ret umod.200: bits[8] = umod(lhs, rhs, id=200)
}
"#;

        let out = run_aug_opt_over_ir_text_with_stats(
            ir_text,
            Some("cone"),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut TiedCosts,
        )
        .expect("aug opt");
        assert_eq!(out.rewrite_stats.umod_distribute_across_select, 0);

        let mut p = ir_parser::Parser::new(&out.output_text);
        let pkg = p.parse_and_validate_package().expect("parse/validate");
        let f = pkg.get_fn("cone").expect("top fn");
        let mut found_umod_with_selection_operand = false;
        for n in &f.nodes {
            if let NodePayload::Binop(Binop::Umod, lhs, rhs) = n.payload {
                if node_is_selection_like(f, lhs) || node_is_selection_like(f, rhs) {
                    found_umod_with_selection_operand = true;
                    break;
                }
            }
        }
        assert!(
            found_umod_with_selection_operand,
            "expected capped rewrite to keep at least one umod with selection-like operand; output:\n{}",
            out.output_text
        );
    }
}
