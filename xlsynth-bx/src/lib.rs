// SPDX-License-Identifier: Apache-2.0

#![doc = include_str!("../README.md")]

mod analysis;
pub mod ast;
mod builtin;
mod bx_import;
pub mod check;
mod constexpr;
mod cycle_diagnostic;
mod dslx_import;
mod effect_diagnostic;
mod function_eval;
mod import_link;
mod import_structs;
mod infer_literal;
pub mod invariant_prover;
mod ir_timing;
#[cfg(test)]
mod ir_timing_tests;
mod layout;
pub mod lower;
pub mod parser;
mod reference_contexts;
mod rust_bindings;
mod session;
mod source_bindings;
mod source_diagnostic;
mod source_queries;
mod test_runner;
mod typed;
mod warnings;

pub use analysis::{
    BindingAnalysis, CheckedBindingSources, ImportInputs, ImportSpec, ImportedBindingSource,
    ImportedSource, MemberSelection, ResolvedImport, SemanticFacts, SourceAnalysis,
    SourceDefinition, SourceResolver, analyze_source, source_file_identity,
};
pub use bx_import::library_item;
pub use check::{CheckedModule, check_module, check_module_with_options};
pub use dslx_import::ImportedCall;
pub use function_eval::{FunctionEvalMode, FunctionEvaluator};
pub use import_structs::{ImportNames, LinkedTypes, LinkedTypes as LinkedStructs};
pub use lower::{BlockSymbols, SourceTracking, lower_module};
pub use parser::outline::{
    DslxOutline, OutlineDecl, OutlineFunctionParametric, OutlineKind, OutlineShape, OutlineType,
    parse_dslx_outline, parse_dslx_outline_with_locations,
};
pub use parser::{parse_module, parse_module_with_locations};
pub use reference_contexts::{ReferenceContext, ReferenceContexts, ReferenceFile};
pub use rust_bindings::emit_rust_bindings;
pub use session::{CompilationSession, ImportStats};
pub use source_bindings::{
    BindingSource, DeclarationForm, DeclarationRef, NameRef, SourceBinding, SourceBindings,
};
pub use source_diagnostic::{DiagnosticSeverity, SourceDiagnostic};
pub use source_queries::{
    DefinitionTarget, ReferenceMatches, ReferenceScope, SourceFile, SourceProvider, SourceQueries,
};
pub use test_runner::invariant::{
    BlockAssertionSelection, BxInvariantCase, BxInvariantProof, BxInvariantSuite,
    prepare_block_assertion_proof, prepare_invariant_proofs,
    prepare_selected_block_assertion_proof, prepare_selected_invariant_proofs,
    prepare_validity_proof,
};
pub use test_runner::{
    BlockBackend, BxProofCase, BxProofSuite, BxQuickCheckProof, BxTestOptions, BxTestReport,
    BxTestResult, BxTestRun, FourValuedReport, QuickCheckOptions, QuickCheckReport,
    prepare_quickcheck_proofs, run_tests, run_tests_with_options, run_tests_with_quickcheck,
};
pub use typed::{BoundParametricArgument, BoundParametricValue};
pub use warnings::{BxWarning, BxWarningKind};
pub use xlsynth_pir::ir_builder::ResetBehavior;

use import_structs::{CapturedSources, TypeCapture};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};
use xlsynth::dslx;
use xlsynth_pir::ir::{FileTable, Package, PackageMember};
use xlsynth_pir::source_map::SourceRange;

// Keep the published editor names at the crate boundary. New clients can
// analyze sources and resolve imports without an open document.
#[doc(hidden)]
pub use {
    DiagnosticSeverity as EditorSeverity, ImportSpec as EditorUse, ResolvedImport as EditorImport,
    SourceAnalysis as EditorCheck, SourceDiagnostic as EditorDiagnostic,
    SourceResolver as EditorResolver, analyze_source as check_editor_source,
    source_file_identity as editor_file_identity,
};

impl<'a> SourceResolver<'a> {
    /// Compatibility constructor for callers that require an open root.
    #[doc(hidden)]
    pub fn new(root: &Path, open: &'a BTreeMap<PathBuf, String>) -> Option<Self> {
        open.get(root)?;
        Some(Self::from_overlays(open))
    }
}

/// Search paths for BX and DSLX imports and their dependencies.
#[derive(Clone, Debug, Default)]
pub struct ImportOptions<'a> {
    /// The bundled DSLX standard library is used by default.
    pub dslx_stdlib_path: Option<&'a Path>,
    /// Additional module search directories, in lookup order.
    pub additional_search_paths: Vec<&'a Path>,
}

impl<'a> ImportOptions<'a> {
    /// Search the source file's directory last unless it is already configured.
    pub fn with_source_parent(mut self, path: &'a Path) -> Self {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
            && !self.additional_search_paths.contains(&parent)
        {
            self.additional_search_paths.push(parent);
        }
        self
    }
}

/// Parses and checks BX source, then links its functions and blocks into the
/// supplied IR package. Warnings are treated as errors.
pub fn compile(source: &str, package: Package, reset: ResetBehavior) -> Result<Package, String> {
    compile_with_options(source, package, reset, &ImportOptions::default())
}

/// Parse BX source using imported declarations to distinguish parametric calls
/// from comparisons and associated bit conversions from module functions.
pub fn parse_module_with_options(
    source: &str,
    options: &ImportOptions<'_>,
) -> Result<ast::Module, String> {
    bx_import::parse_source(source, options)
}

/// Check BX source and its imports in one snapshot. The returned module
/// carries warnings alongside its checked declarations. Lowering reports
/// combinational cycles and checks pipeline stages on the resulting Block IR.
pub fn check_source_with_options(
    source: &str,
    options: &ImportOptions<'_>,
) -> Result<CheckedModule, String> {
    check_source(source, options, false, None)
}

fn check_source(
    source: &str,
    options: &ImportOptions<'_>,
    retain_sources: bool,
    dependencies: Option<&mut BTreeSet<PathBuf>>,
) -> Result<CheckedModule, String> {
    let (module, mut imports) = bx_import::read(source, options, retain_sources)?;
    if let Some(paths) = dependencies {
        if let Some(libraries) = &imports.libraries {
            paths.extend(libraries.library_modules.values().map(|m| m.path.clone()));
        }
        imports.native.dependencies = Some(paths);
    }
    check::check_sources(&module, imports, options).map_err(bx_import::diagnostic)
}

/// Check BX source without invoking the native DSLX frontend for imports.
/// Returns `Ok(None)` if any reachable DSLX module requires native checking.
/// Errors encountered while reading or checking the supported graph are
/// returned to the caller.
pub fn check_source_with_rust_imports(
    source: &str,
    options: &ImportOptions<'_>,
) -> Result<Option<CheckedModule>, String> {
    let (module, imports) = bx_import::read(source, options, false)?;
    check::check_sources_with_rust_imports(&module, imports, options).map_err(bx_import::diagnostic)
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
    compile_source_file_with_import_paths(source, path, options, package, reset, tracking, None)
}

/// Like [`compile_source_file`], optionally collecting physical BX and DSLX
/// import paths from the same snapshot, independently of IR positions.
pub fn compile_source_file_with_import_paths(
    source: &str,
    path: &Path,
    options: &ImportOptions<'_>,
    package: Package,
    reset: ResetBehavior,
    tracking: Option<SourceTracking>,
    dependencies: Option<&mut BTreeSet<PathBuf>>,
) -> Result<CompiledFile, String> {
    compile_source_module(
        source,
        path,
        None,
        options,
        package,
        reset,
        tracking,
        dependencies,
    )
}

/// Compile a file with an optional logical module name for block declarations.
/// The physical input path is still used for diagnostics and source positions.
#[allow(clippy::too_many_arguments)]
pub fn compile_source_module(
    source: &str,
    path: &Path,
    module_name: Option<&str>,
    options: &ImportOptions<'_>,
    package: Package,
    reset: ResetBehavior,
    tracking: Option<SourceTracking>,
    dependencies: Option<&mut BTreeSet<PathBuf>>,
) -> Result<CompiledFile, String> {
    let mut checked = check_source(source, options, tracking.is_some(), dependencies)?;
    set_root_path(&mut checked, path);
    let root_file = match module_name {
        Some(module) => module_file(module)?,
        None => format!(
            "{}.bx",
            path.file_stem()
                .and_then(|s| s.to_str())
                .ok_or("invalid BX file name")?
        ),
    };
    checked.set_root_file(&package, root_file)?;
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

fn module_file(module: &str) -> Result<String, String> {
    if !module
        .split('.')
        .all(xlsynth_pir::ir_utils::is_valid_identifier_name)
    {
        return Err(format!("invalid BX module name '{module}'"));
    }
    Ok(format!("{}.bx", module.replace('.', "/")))
}

impl CheckedModule {
    /// The root must not redeclare a linked or imported block. Imports can
    /// refer to the same library in both the root and its linked package.
    fn set_root_file(&mut self, package: &Package, file: String) -> Result<(), String> {
        let names: BTreeSet<_> = self
            .blocks
            .iter()
            .map(|block| block.source_name.as_str())
            .filter(|name| library_item(name).is_none())
            .collect();
        let check = |other: &str, name: &str| {
            if other == file && names.contains(name) {
                Err(format!(
                    "conflicting BX block declarations for '{file}:{name}'"
                ))
            } else {
                Ok(())
            }
        };
        for member in &package.members {
            if let PackageMember::Block(block) = member
                && let Some((other, name)) = block.source_block()
            {
                check(other, name)?;
            }
        }
        for block in &self.blocks {
            if let Some((module, name)) = library_item(&block.source_name) {
                check(&module_file(module)?, name)?;
            }
        }
        self.root_file = Some(file);
        Ok(())
    }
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
    compile_checked(checked, package, reset)
}

/// Apply the same linking, verification and warning policy to both entry
/// points.
fn compile_checked(
    checked: CheckedModule,
    package: Package,
    reset: ResetBehavior,
) -> Result<Package, String> {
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
}

/// A written DSLX type reference resolved by the same import graph as BX.
pub struct LinkedType {
    /// Checked probe containing the parameter whose type was written in BX.
    pub module: dslx::TypecheckedModule,
    /// Maps modules referenced by the annotation back to their source names.
    pub module_names: ImportNames,
    /// Parameter annotation, including any alias or concrete type arguments.
    pub annotation: dslx::TypeAnnotation,
}

pub use LinkedType as LinkedStruct;

/// Written and checked BX declarations from one import snapshot.
pub struct CheckedSource {
    /// BX library declarations and references use the linker's qualified names.
    pub source: ast::Module,
    /// Checked declarations with concrete layouts and diagnostics.
    pub checked: CheckedModule,
    /// DSLX annotations for imported types and their checked struct instances.
    pub imported_types: LinkedTypes,
}

impl CheckedSource {
    /// Find the written declaration for an index in
    /// [`CheckedModule::extern_blocks`]. Checking can discard unused externs
    /// and restore short names shared by several BX libraries.
    pub fn written_extern_block(&self, index: usize) -> Option<&ast::ExternBlock> {
        let checked = self.checked.extern_blocks().get(index)?;
        let name = self
            .checked
            .library_extern_blocks
            .get(&index)
            .unwrap_or(&checked.name);
        self.source.extern_blocks.iter().find(|b| &b.name == name)
    }
}

/// Check BX while retaining written types, without lowering blocks or requiring
/// an implementation for each extern. Warnings remain on the checked module.
pub fn check_with_source(
    source: &str,
    options: &ImportOptions<'_>,
) -> Result<CheckedSource, String> {
    let (source, checked, sources) =
        check_linked_source(source, options, TypeCapture::All, |_| {})?;
    Ok(CheckedSource {
        source,
        checked,
        imported_types: sources.types,
    })
}

/// Preserve the qualified BX source before checking resolves its annotations.
fn check_linked_source(
    source: &str,
    options: &ImportOptions<'_>,
    capture: TypeCapture,
    on_import: impl FnMut(dslx::TypecheckedModule),
) -> Result<(ast::Module, CheckedModule, CapturedSources), String> {
    let mut sources = CapturedSources::default();
    let (source, libraries) = bx_import::read(source, options, false)?;
    let linked_source = libraries
        .libraries
        .as_ref()
        .map(|linked| linked.module.clone());
    let checked = check::check_sources_with_roots(
        &source,
        libraries,
        options,
        check::CheckRoots::Module,
        on_import,
        Some((capture, &mut sources)),
    )
    .map_err(bx_import::diagnostic)?;
    Ok((linked_source.unwrap_or(source), checked, sources))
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
    /// Written DSLX annotations, checked struct instances (including those
    /// nested inside transparent aliases), and BX specialization bindings.
    pub imported_structs: LinkedStructs,
}

/// Compile BX while retaining the source graph for each linked DSLX import.
///
/// This entry point checks DSLX imports natively to retain their type
/// annotations. The result preserves written type names for ports and keeps the
/// logical subjects of all imported DSLX modules, even those with no linked
/// calls.
pub fn compile_with_source(
    source: &str,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
) -> Result<CompiledModule, String> {
    compile_module_with_source(source, package, reset, options, None)
}

/// Like [`compile_with_source`], with an optional dotted root module for PIR
/// block identities.
pub fn compile_module_with_source(
    source: &str,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
    module_name: Option<&str>,
) -> Result<CompiledModule, String> {
    let mut modules = Vec::new();
    let (source, mut checked, sources) =
        check_linked_source(source, options, TypeCapture::Structs, |m| modules.push(m))?;
    if let Some(module) = module_name {
        checked.set_root_file(&package, module_file(module)?)?;
    }
    let mut modules = modules.into_iter();
    let mut imports = Vec::new();
    let lowered = lower::lower_with_imports(&checked, package, reset, |linked| {
        let module = modules.next().expect("one checked module per linked batch");
        let symbols: BTreeMap<_, _> = linked
            .into_iter()
            .map(|(old, new)| (old, new.name))
            .collect();
        imports.push(LinkedImport {
            module,
            symbols,
            module_names: sources
                .names
                .clone()
                .expect("linked DSLX batch has a snapshot"),
        });
    })?;
    Ok(CompiledModule {
        source,
        checked,
        block_symbols: lowered.block_symbols,
        package: lowered.package,
        imports,
        imported_structs: sources.types,
        imported_modules: sources.modules,
    })
}
