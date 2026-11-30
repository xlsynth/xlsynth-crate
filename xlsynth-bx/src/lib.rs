// SPDX-License-Identifier: Apache-2.0

#![doc = include_str!("../README.md")]

pub mod ast;
mod builtin;
mod bx_import;
pub mod check;
mod cycle_diagnostic;
mod dslx_import;
mod editor;
mod editor_diagnostic;
mod effect_diagnostic;
mod import_link;
mod import_structs;
mod infer_literal;
pub mod invariant_prover;
// Keep the experimental IR checker out of compilation until it is ready.
#[cfg(test)]
mod ir_timing;
#[cfg(test)]
mod ir_timing_tests;
mod layout;
pub mod lower;
pub mod parser;
mod test_runner;
mod typed;
mod warnings;

pub use check::{CheckedModule, check_module, check_module_with_options};
pub use dslx_import::ImportedCall;
pub use editor::{EditorCheck, check_editor_source, editor_file_identity};
pub use editor_diagnostic::{EditorDiagnostic, EditorSeverity};
pub use lower::{SourceTracking, lower_module};
pub use parser::outline::{
    DslxOutline, OutlineDecl, OutlineFunctionParametric, OutlineKind, OutlineShape, OutlineType,
    parse_dslx_outline,
};
pub use parser::parse_module;
pub(crate) use test_runner::invariant::BxInvariantObligation;
pub use test_runner::invariant::{
    BxInvariantCase, BxInvariantProof, BxInvariantSuite, prepare_invariant_proofs,
};
pub use test_runner::{
    BxProofCase, BxProofSuite, BxQuickCheckProof, BxTestOptions, BxTestReport, BxTestResult,
    BxTestRun, FourValuedReport, QuickCheckOptions, QuickCheckReport, prepare_quickcheck_proofs,
    run_tests, run_tests_with_options, run_tests_with_quickcheck,
};
pub use typed::{BoundParametricArgument, BoundParametricValue};
pub use warnings::{BxWarning, BxWarningKind};
pub use xlsynth_pir::ir_builder::ResetBehavior;

use std::path::Path;
use xlsynth_pir::ir::{FileTable, Package};
use xlsynth_pir::source_map::SourceRange;

/// Search paths for BX and DSLX imports and their dependencies.
#[derive(Clone, Debug, Default)]
pub struct ImportOptions<'a> {
    /// The bundled DSLX standard library is used by default.
    pub dslx_stdlib_path: Option<&'a Path>,
    /// Additional module search directories, in lookup order.
    pub additional_search_paths: Vec<&'a Path>,
}

/// Parses and checks BX source, then links its functions and blocks into the
/// supplied IR package. Warnings are treated as errors.
pub fn compile(source: &str, package: Package, reset: ResetBehavior) -> Result<Package, String> {
    compile_with_options(source, package, reset, &ImportOptions::default())
}

/// Parse BX source using imported declarations to distinguish parametric calls
/// from comparisons and derived map callbacks from module functions.
pub fn parse_module_with_options(
    source: &str,
    options: &ImportOptions<'_>,
) -> Result<ast::Module, String> {
    bx_import::parse_source(source, options)
}

/// Check BX source and its imports in one snapshot. The returned module
/// carries warnings alongside its checked declarations. Lowering reports
/// combinational cycles and timing errors deferred by the wire checker.
pub fn check_source_with_options(
    source: &str,
    options: &ImportOptions<'_>,
) -> Result<CheckedModule, String> {
    check_source(source, options, false)
}

fn check_source(
    source: &str,
    options: &ImportOptions<'_>,
    retain_sources: bool,
) -> Result<CheckedModule, String> {
    let (module, imports) = bx_import::read(source, options, retain_sources)?;
    check::check_sources(&module, imports, options).map_err(bx_import::diagnostic)
}

/// Check BX source and its imports, retaining the root path for diagnostics.
pub fn check_source_file_with_options(
    source: &str,
    path: &Path,
    options: &ImportOptions<'_>,
) -> Result<CheckedModule, String> {
    let mut checked = check_source_with_options(source, options)?;
    set_root_path(&mut checked, path);
    Ok(checked)
}

/// A compiled BX file, its warnings, and any requested source ranges.
pub struct CompiledModule {
    pub package: Package,
    pub warnings: Vec<BxWarning>,
    pub source_ranges: Vec<SourceRange>,
}

/// Check and lower a BX file, retaining source information throughout both
/// phases when tracking is enabled. The caller decides how to handle warnings.
pub fn compile_source_file(
    source: &str,
    path: &Path,
    options: &ImportOptions<'_>,
    package: Package,
    reset: ResetBehavior,
    tracking: Option<SourceTracking>,
) -> Result<CompiledModule, String> {
    let mut checked = check_source(source, options, tracking.is_some())?;
    set_root_path(&mut checked, path);
    let (package, source_ranges) = match tracking {
        Some(tracking) => lower::lower_module_with_sources(&checked, package, reset, tracking)?,
        None => (lower_module(&checked, package, reset)?, Vec::new()),
    };
    Ok(CompiledModule {
        package,
        warnings: checked.warnings,
        source_ranges,
    })
}

fn set_root_path(checked: &mut CheckedModule, path: &Path) {
    for source in checked
        .functions
        .iter_mut()
        .map(|f| &mut f.source)
        .chain(checked.blocks.iter_mut().map(|b| &mut b.source))
        .flatten()
    {
        if source.path.is_none() {
            source.path = Some(path.to_owned());
        }
    }
}

/// Compile BX source with the specified module search paths and treat
/// warnings as errors. Use [`check_source_with_options`] and [`lower_module`]
/// to inspect warnings and choose whether to continue.
pub fn compile_with_options(
    source: &str,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
) -> Result<Package, String> {
    let checked = check_source_with_options(source, options)?;
    // Keep link errors actionable even when the source also has warnings.
    let package = lower_module(&checked, package, reset)?;
    if !checked.warnings().is_empty() {
        let diagnostics = checked
            .warnings()
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>();
        return Err(format!(
            "{}\nBX warnings treated as errors",
            diagnostics.join("\n")
        ));
    }
    Ok(package)
}

/// Creates a destination for BX modules whose externs require no linked IR.
pub fn empty_package(name: impl Into<String>) -> Package {
    Package {
        name: name.into(),
        file_table: FileTable::new(),
        members: Vec::new(),
        top: None,
    }
}
