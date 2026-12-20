// SPDX-License-Identifier: Apache-2.0

//! Prove which synchronous resets can be removed together under a block's
//! observation contract. Optionally return a separately verified BX copy.

mod proof;
mod search;

use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::path::Path;

use xlsynth_pir::ir::Package;
use xlsynth_prover::prover::Prover;

use super::ValidityModel;
use crate::ast::Module;
use crate::bx_import::{ImportBindings, ImportTracking};
use crate::editor::check_source_copy;
use crate::parser::reset_edit;
use crate::test_runner::invariant::{lower_for_proof, prepare_block_program};
use crate::{BxWarning, ImportOptions, ResetBehavior};

/// Selection and proof limits for a single BX block.
pub struct ResetAnalysisOptions<'a> {
    pub top: Option<&'a str>,
    pub reset: ResetBehavior,
    pub warnings_as_errors: bool,
    pub max_depth: NonZeroUsize,
    /// Recompile and prove a copy at this location. None means report only.
    pub rewrite: Option<RewriteTarget<'a>>,
}

/// Resolve the edited file as it would be read at its destination. The
/// library only returns text; the caller decides whether to write it.
pub struct RewriteTarget<'a> {
    pub path: &'a Path,
    pub imports: ImportOptions<'a>,
}

/// One jointly proved removal set, not a list of independent rewrites.
#[derive(Debug)]
pub struct ResetReport {
    pub block: String,
    pub warnings: Vec<BxWarning>,
    pub registers: Vec<RegisterReset>,
    /// Induction depth of the final accepted set, or None for an empty set.
    pub proof_depth: Option<usize>,
    /// Only present for a requested rewrite with no inconclusive decisions.
    pub rewritten_source: Option<String>,
}

impl ResetReport {
    /// Reset bits considered in the selected block, excluding child instances.
    pub fn total_bits(&self) -> usize {
        self.registers.iter().map(|r| r.bits).sum()
    }

    /// Reset bits eliminated by applying the proved set as a whole.
    pub fn removable_bits(&self) -> usize {
        self.registers
            .iter()
            .filter(|r| r.decision == ResetDecision::Removable)
            .map(|r| r.bits)
            .sum()
    }
}

/// A register in the selected block, in trial priority order.
#[derive(Debug)]
pub struct RegisterReset {
    /// BX declaration name, even if lowering renamed the physical register.
    pub name: String,
    pub bits: usize,
    pub decision: ResetDecision,
}

/// Why a register was included or retained. A rejected addition was checked
/// together with all previously accepted removals.
#[derive(Debug, PartialEq, Eq)]
pub enum ResetDecision {
    Removable,
    Counterexample,
    Inconclusive { reason: String },
}

/// The original design and proof settings shared by all trials and the
/// final source comparison.
struct Analysis<'a> {
    reference: ValidityModel<'a>,
    max_depth: NonZeroUsize,
    prover: &'a dyn Prover,
}

/// Prove observable equivalence against proposed reset removals. Without a
/// validity declaration all inputs are shared and all outputs must agree.
/// The report is conditional on the specified observation boundary; it does
/// not establish erasure of stored data or validate a downstream consumer.
pub fn analyze_resets(
    source: &str,
    path: &Path,
    package: Package,
    imports: &ImportOptions<'_>,
    options: ResetAnalysisOptions<'_>,
    prover: &dyn Prover,
) -> Result<ResetReport, String> {
    if options.reset.asynchronous {
        return Err("reset analysis requires synchronous reset".into());
    }
    let mut rewrite = options.rewrite.map(|target| RewriteInputs {
        target,
        package: package.clone(),
        bindings: ImportBindings::default(),
        reset: options.reset,
        warnings_as_errors: options.warnings_as_errors,
    });
    let (root, checked) = crate::parse_and_check_source(
        source,
        imports,
        rewrite.is_some(),
        rewrite
            .as_mut()
            .map(|r| ImportTracking::Bindings(&mut r.bindings)),
    )?;
    let prepared = prepare_block_program(
        &root,
        checked,
        path,
        package,
        options.reset,
        options.warnings_as_errors,
        options.top,
    )?;
    let reference = ValidityModel::new(prepared, path)?;
    // Retain the syntax tree during solving only when we need to edit it.
    let source_copy = rewrite.map(|inputs| (inputs, root));
    proof::check_effects(&reference.flat)?;
    let mut analysis = Analysis {
        reference,
        max_depth: options.max_depth,
        prover,
    };
    let selection = analysis.search()?;
    let rewritten_source = if let Some((inputs, root)) = source_copy
        && let Some(names) = selection.rewrite_names()
    {
        Some(inputs.verify(root, &analysis, names)?)
    } else {
        None
    };
    Ok(ResetReport {
        block: analysis.reference.program.name,
        warnings: analysis.reference.warnings,
        registers: selection.registers,
        proof_depth: selection.proof_depth,
        rewritten_source,
    })
}

/// Retain link inputs and track imported files only when a copy was requested.
struct RewriteInputs<'a> {
    target: RewriteTarget<'a>,
    package: Package,
    bindings: ImportBindings,
    reset: ResetBehavior,
    warnings_as_errors: bool,
}

impl RewriteInputs<'_> {
    /// Check the destination's imports, the edited syntax, and finally
    /// the recompiled behavior before releasing any BX text.
    fn verify(
        self,
        root: Module,
        analysis: &Analysis<'_>,
        names: HashSet<&str>,
    ) -> Result<String, String> {
        let reference = &analysis.reference;
        let top = &reference.program.name;
        let (text, expected) = reset_edit::remove_initializers(root, top, names)?;
        let (actual, mut checked) = check_source_copy(
            &text,
            self.target.path,
            &self.target.imports,
            &self.bindings,
        )?;
        reset_edit::verify(expected, actual)?;

        // Imports have already been resolved at the destination. Use one
        // logical filename for both sets of assertion location messages.
        let (rebuilt, _) = lower_for_proof(
            &mut checked,
            reference.path,
            self.package,
            self.reset,
            self.warnings_as_errors,
        )?;
        analysis.verify_rewrite(&rebuilt.package)?;
        Ok(text)
    }
}

#[cfg(test)]
fn reference_model(source: &str) -> Result<ValidityModel<'static>, String> {
    let path = Path::new("design.bx");
    let (root, checked) =
        crate::parse_and_check_source(source, &ImportOptions::default(), false, None)?;
    let program = prepare_block_program(
        &root,
        checked,
        path,
        crate::empty_package("design"),
        ResetBehavior::default(),
        true,
        None,
    )?;
    ValidityModel::new(program, path)
}
