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

pub use bx_import::library_item;
pub use check::{CheckedModule, check_module, check_module_with_options};
pub use dslx_import::ImportedCall;
pub use editor::{EditorCheck, check_editor_source, editor_file_identity};
pub use editor_diagnostic::{EditorDiagnostic, EditorSeverity};
pub use import_structs::{ImportNames, LinkedStructs};
pub use lower::{BlockSymbols, SourceTracking, lower_module};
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

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};
use xlsynth::dslx;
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
pub struct CompiledFile {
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
) -> Result<CompiledFile, String> {
    let mut checked = check_source(source, options, tracking.is_some())?;
    set_root_path(&mut checked, path);
    let (package, source_ranges) = match tracking {
        Some(tracking) => lower::lower_module_with_sources(&checked, package, reset, tracking)?,
        None => (lower_module(&checked, package, reset)?, Vec::new()),
    };
    Ok(CompiledFile {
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

/// One batch of DSLX functions linked into a BX package.
///
/// The synthetic entry module calls the selected DSLX specializations. Its
/// type information retains their declarations even if the files on disk
/// change.
pub struct LinkedImport {
    /// Checked entry module for looking up the selected calls and their
    /// callees.
    pub module: dslx::TypecheckedModule,
    /// Restores the source spellings used as keys in `symbols` from native IR
    /// names.
    pub module_names: ImportNames,
    /// Each original IR function symbol and its actual destination symbol.
    pub symbols: BTreeMap<String, String>,
    /// Bindings for retained functions, in the destination package's symbol
    /// and node ID space. Populated by the loop-binding compilation entry.
    #[cfg(feature = "dslx-loop-bindings")]
    pub loop_bindings: Vec<dslx::LoopBinding>,
}

/// A written DSLX struct reference resolved by the same import graph as BX.
pub struct LinkedStruct {
    /// Checked probe containing the parameter whose type was written in BX.
    pub module: dslx::TypecheckedModule,
    /// Maps modules referenced by the annotation back to their source names.
    pub module_names: ImportNames,
    /// Parameter annotation, including any alias or concrete type arguments.
    pub annotation: dslx::TypeAnnotation,
}

/// The checked source and its linked hardware, with the import graphs that
/// produced its callable IR functions.
pub struct CompiledModule {
    /// Written annotations before type checking erases transparent aliases.
    /// BX library declarations and references use the linker's qualified names.
    pub source: ast::Module,
    /// Checked BX declarations with concrete layouts and diagnostics.
    pub checked: CheckedModule,
    /// Block names assigned by the lowering that produced `package`.
    pub block_symbols: BlockSymbols,
    /// Destination package containing the lowered hardware and its callees.
    pub package: Package,
    /// Checked modules and destination symbols for imports that supplied
    /// functions.
    pub imports: Vec<LinkedImport>,
    /// Original module subjects in the frozen DSLX import graph, including
    /// unused imports.
    pub imported_modules: BTreeSet<String>,
    /// DSLX annotations for the written BX types and their concrete instances.
    pub imported_structs: LinkedStructs,
}

/// Compile BX while retaining the source graph for each linked DSLX import.
///
/// The result preserves written type names for ports and keeps the logical
/// subjects of all imported DSLX modules, even those with no linked calls.
/// Loop bindings require `compile_with_source_and_loop_bindings`.
pub fn compile_with_source(
    source: &str,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
) -> Result<CompiledModule, String> {
    compile_with_imports(source, package, reset, options, |batch| {
        let text = batch.plain_ir()?;
        Ok((
            text,
            LinkedImport {
                module: batch.module,
                module_names: batch.module_names,
                symbols: BTreeMap::new(),
                #[cfg(feature = "dslx-loop-bindings")]
                loop_bindings: Vec::new(),
            },
        ))
    })
}

/// Compile BX with declarations and loop bindings for its DSLX imports.
///
/// Each binding refers to a function and node in the returned package after
/// linking. Use those identifiers to recover a local's checked name and type.
/// Preexisting functions in the supplied package have no import records.
///
/// # Errors
///
/// Returns a diagnostic if checking, conversion, or linking fails, including
/// when a binding's node ID cannot be represented after linking.
#[cfg(feature = "dslx-loop-bindings")]
pub fn compile_with_source_and_loop_bindings(
    source: &str,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
) -> Result<CompiledModule, String> {
    compile_with_imports(source, package, reset, options, |batch| {
        let (text, mut loop_bindings) = batch
            .module
            .convert_to_ir_text_with_loop_bindings()
            .map_err(|e| e.to_string())?;
        for binding in &mut loop_bindings {
            binding.ir_function = batch.module_names.restore_ir_name(&binding.ir_function);
        }
        Ok((
            text,
            LinkedImport {
                module: batch.module,
                module_names: batch.module_names,
                symbols: BTreeMap::new(),
                loop_bindings,
            },
        ))
    })
}

/// Pair each converter's source information with its batch in link order.
///
/// Linking can rename functions and offset node IDs. Apply both changes to
/// the records of retained functions before exposing them to consumers.
fn compile_with_imports(
    source: &str,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
    convert: impl Fn(dslx_import::ImportConversion) -> Result<(String, LinkedImport), String>,
) -> Result<CompiledModule, String> {
    let mut modules = Vec::new();
    let mut sources = import_structs::CapturedSources::default();
    let (source, libraries) = bx_import::read(source, options, false)?;
    let linked_source = libraries
        .libraries
        .as_ref()
        .map(|linked| linked.module.clone());
    let checked = check::check_sources_with_tests(
        &source,
        libraries,
        options,
        None,
        |batch| {
            let (text, import) = convert(batch)?;
            modules.push(import);
            Ok(text)
        },
        Some(&mut sources),
    )
    .map_err(bx_import::diagnostic)?;
    let mut modules = modules.into_iter();
    let mut imports = Vec::new();
    let (package, block_symbols) =
        lower::lower_with_imports(&checked, package, reset, |linked, _node_id_base| {
            let mut import = modules.next().expect("one checked module per linked batch");
            import.symbols = linked
                .into_iter()
                .map(|(old, new)| (old, new.name))
                .collect();
            #[cfg(feature = "dslx-loop-bindings")]
            {
                // The converter also visits unretained functions. Only linked
                // functions have a destination in this package.
                import
                    .loop_bindings
                    .retain(|b| import.symbols.contains_key(&b.ir_function));
                for b in &mut import.loop_bindings {
                    b.ir_function = import.symbols[&b.ir_function].clone();
                    b.ir_node_id = usize::try_from(b.ir_node_id)
                        .ok()
                        .and_then(|id| id.checked_add(_node_id_base))
                        .and_then(|id| i64::try_from(id).ok())
                        .ok_or("imported loop binding node ID exceeds the available ID space")?;
                }
            }
            imports.push(import);
            Ok(())
        })?;
    Ok(CompiledModule {
        source: linked_source.unwrap_or(source),
        checked,
        block_symbols,
        package,
        imports,
        imported_structs: sources.types,
        imported_modules: sources.modules,
    })
}
