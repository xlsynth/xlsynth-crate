// SPDX-License-Identifier: Apache-2.0

//! Analyze one BX root and its imports against a snapshot of source
//! overrides and files on disk. Each root owns its own semantic facts.

use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Weak};
use std::time::SystemTime;

use crate::ast::{BodySpans, Located, LocationError, Module, SourceMap, Type, UsePath};
use crate::{BindingSource, ImportOptions, SourceDiagnostic, bx_import, check};

/// Syntax, semantic facts and diagnostics from one call to [`analyze_source`].
#[derive(Debug)]
pub struct SourceAnalysis {
    /// The unqualified root used for checking. Syntax errors retain locations
    /// for the parsed prefix; linking and type errors keep the whole tree.
    pub parsed: Result<Located<Module>, LocationError>,
    /// Imported BX syntax belongs to this root's import search context.
    pub imports: BTreeMap<PathBuf, ImportedSource>,
    /// Binding types and member selections. Empty if checking failed.
    pub facts: SemanticFacts,
    pub diagnostics: Vec<SourceDiagnostic>,
    /// Paths consulted during lookup, including missing import candidates.
    pub dependencies: BTreeSet<PathBuf>,
    /// Observations made while resolving BX and DSLX imports.
    pub import_inputs: ImportInputs,
}

/// A check after releasing its ASTs. The reports can be consumed separately
/// from the sources retained for later queries.
pub struct BindingAnalysis<S = BindingSource> {
    pub sources: CheckedBindingSources<S>,
    pub diagnostics: Vec<SourceDiagnostic>,
    pub dependencies: BTreeSet<PathBuf>,
}

/// Binding inputs, facts and import observations from one checking root.
/// Failed checks still provide the available syntax, but no checked facts.
pub struct CheckedBindingSources<S = BindingSource> {
    /// The caller retains the original root text passed to [`analyze_source`].
    pub root: Option<S>,
    /// Paths use the spellings under which the imports were checked.
    pub imports: BTreeMap<PathBuf, ImportedBindingSource<S>>,
    pub facts: SemanticFacts,
    pub import_inputs: ImportInputs,
}

/// An imported BX revision. Even a lexer failure needs the original text
/// to interpret diagnostic byte ranges, though it has no binding source.
pub struct ImportedBindingSource<S = BindingSource> {
    pub text: String,
    pub source: Option<S>,
}

impl SourceAnalysis {
    /// Syntax queries can follow completed uses even if an unfinished use
    /// or broken library stopped dependency tracking before it reached them.
    pub fn has_untracked_imports(&self) -> bool {
        !self.import_inputs.uses_scanned
            && match &self.parsed {
                Ok(tree) => !tree.value.uses.is_empty(),
                Err(error) => error
                    .locations
                    .as_ref()
                    .is_some_and(|map| !map.uses.is_empty()),
            }
    }

    /// Keep the original source maps and import paths without retaining
    /// module bodies, reparsing, or building any lookup tables.
    pub fn into_binding_sources(self) -> BindingAnalysis {
        self.into_binding_sources_with(std::convert::identity)
    }

    /// Like [`Self::into_binding_sources`], but wrap each available input
    /// as it is extracted, for example in a client's lazy per-file cache.
    pub fn into_binding_sources_with<S>(
        self,
        mut wrap: impl FnMut(BindingSource) -> S,
    ) -> BindingAnalysis<S> {
        // The diagnostics already carry the error. Only a failure without
        // a source map prevents queries on the parsed prefix.
        let mut input = |parsed| BindingSource::from_bx(parsed).ok().map(&mut wrap);
        let root = input(self.parsed);
        let imports = self
            .imports
            .into_iter()
            .map(|(path, imported)| {
                let source = ImportedBindingSource {
                    text: imported.text,
                    source: input(imported.parsed),
                };
                (path, source)
            })
            .collect();
        BindingAnalysis {
            sources: CheckedBindingSources {
                root,
                imports,
                facts: self.facts,
                import_inputs: self.import_inputs,
            },
            diagnostics: self.diagnostics,
            dependencies: self.dependencies,
        }
    }
}

/// Evidence for detecting changes to import resolution without rereading
/// every dependency. Callers track changes to the overlay text itself.
#[derive(Debug, Default)]
pub struct ImportInputs {
    probes: BTreeMap<PathBuf, ImportProbe>,
    uses_scanned: bool,
}

/// A symlink can move a BX lookup between disk and an overlay
/// without changing the file's size or modification time.
#[derive(Debug)]
enum ImportProbe {
    Overlay(PathBuf),
    Disk {
        is_bx: bool,
        stamp: Option<FileStamp>,
    },
}

/// Metadata is a freshness hint, not evidence that token offsets still match.
#[derive(Debug, PartialEq, Eq)]
struct FileStamp {
    len: u64,
    modified: Option<SystemTime>,
}

impl FileStamp {
    fn read(path: &Path) -> Option<Self> {
        let metadata = fs::metadata(path).ok()?;
        Some(Self {
            len: metadata.len(),
            modified: metadata.modified().ok(),
        })
    }
}

impl ImportInputs {
    /// Check for changed files and newly shadowing candidates. Clients
    /// should still verify source text before interpreting token indices.
    pub fn metadata_matches(&self, resolver: &SourceResolver<'_>) -> bool {
        self.probes.iter().all(|(path, probe)| match probe {
            ImportProbe::Overlay(source) => {
                resolver.overlay(path).is_some_and(|f| f.path == source)
            }
            ImportProbe::Disk { is_bx, stamp } => {
                FileStamp::read(path) == *stamp && (!is_bx || resolver.overlay(path).is_none())
            }
        })
    }
}

/// Types of data parameters, `let` bindings and member selections in checked
/// BX bodies. Nominal names are the checker's identities, not display strings.
/// Token queries below require the original parse. [`crate::SourceQueries`]
/// verifies this when navigating between files.
#[derive(Debug, Default)]
pub struct SemanticFacts {
    files: BTreeMap<PathBuf, FileFacts>,
    definitions: BTreeMap<String, SourceDefinition>,
}

/// Declaration and use tokens are both local to the same source map.
#[derive(Debug, Default)]
struct FileFacts {
    /// Identify the parse without keeping its source map alive.
    locations: Weak<SourceMap>,
    locals: BTreeMap<usize, Option<Type>>,
    members: BTreeMap<usize, MemberSelection>,
}

/// The original BX declaration in this source snapshot.
#[derive(Debug, Eq, PartialEq)]
pub struct SourceDefinition {
    pub file: PathBuf,
    pub name_token: usize,
}

/// The declaration selected by a field access or method call and the type
/// of the resulting expression. Specializations can agree on either alone.
#[derive(Debug)]
pub struct MemberSelection {
    /// Absent if the checked uses disagree about the member declaration.
    pub definition: Option<SourceDefinition>,
    /// Absent if the checked uses disagree about the concrete result type.
    pub ty: Option<Type>,
}

impl SemanticFacts {
    /// A file with no checked bodies can still supply a type or member
    /// declaration referenced by another file.
    fn record_parse(&mut self, path: &Path, parsed: &Result<Located<Module>, LocationError>) {
        if let Ok(tree) = parsed {
            self.files.entry(path.to_owned()).or_default().locations =
                Arc::downgrade(&tree.locations);
        }
    }

    /// Equal paths and text do not imply the same import grammar or check.
    pub(crate) fn matches_parse(&self, path: &Path, locations: &Arc<SourceMap>) -> bool {
        // The weak handle prevents address reuse even after the map is dropped.
        self.files
            .get(path)
            .is_some_and(|file| file.locations.as_ptr() == Arc::as_ptr(locations))
    }

    /// Use the root path or a [`SourceAnalysis::imports`] key and the binding's
    /// `name_token` from that file's parse. Unchecked bindings and bindings
    /// whose types differ across specializations or iterations return `None`.
    pub fn binding_type(&self, file: &Path, name_token: usize) -> Option<&Type> {
        self.files.get(file)?.locals.get(&name_token)?.as_ref()
    }

    /// Query a checked BX field or method by its name token after the dot.
    /// Unchecked selectors, tuple indices, builtins such as `to_bits()` and
    /// fields of imported DSLX structs have no BX member information.
    pub fn member_at(&self, file: &Path, selector: usize) -> Option<&MemberSelection> {
        self.files.get(file)?.members.get(&selector)
    }

    /// Resolve a parameter or local binding's checked type to its original
    /// BX declaration, using the binding's name token in this snapshot.
    pub fn binding_type_definition(
        &self,
        file: &Path,
        name_token: usize,
    ) -> Option<&SourceDefinition> {
        self.type_definition(self.binding_type(file, name_token)?)
    }

    /// Look up a checked type from this snapshot. Specializations point to
    /// their template and aliases to the underlying BX declaration. Primitive,
    /// structural and imported DSLX types have no BX definition.
    pub fn type_definition(&self, ty: &Type) -> Option<&SourceDefinition> {
        match ty {
            Type::Named(name) | Type::Enum { name, .. } => self.definitions.get(name),
            _ => None,
        }
    }

    pub(crate) fn insert_definition(&mut self, name: &str, file: &Path, name_token: usize) {
        self.definitions.insert(
            name.to_owned(),
            SourceDefinition {
                file: file.to_owned(),
                name_token,
            },
        );
    }

    pub(crate) fn insert(
        &mut self,
        file: &Path,
        locals: BTreeMap<usize, Option<Type>>,
        members: BTreeMap<usize, MemberSelection>,
    ) {
        let facts = self.files.entry(file.to_owned()).or_default();
        facts.locals = locals;
        facts.members = members;
    }
}

/// A BX dependency as parsed in the importing root's namespace.
#[derive(Debug)]
pub struct ImportedSource {
    pub text: String,
    pub parsed: Result<Located<Module>, LocationError>,
}

/// An in-memory BX source with its import identity and supplied filename.
pub(crate) struct OverlayFile<'a> {
    pub(crate) identity: &'a Path,
    pub(crate) path: &'a Path,
    pub(crate) text: &'a str,
}

/// Import lookup for a fixed set of in-memory BX sources. Each lookup
/// supplies its own root and search paths and consults the current disk.
#[derive(Default)]
pub struct SourceResolver<'a> {
    overlays: BTreeMap<PathBuf, (&'a Path, &'a str)>,
}

/// Standalone lookups are stateless. An analysis also records every
/// candidate, including misses that could shadow the selected dependency.
pub(crate) trait SourceLookup {
    fn probe(&self, path: &Path, is_bx: bool) -> bool;
}

/// Source observations accumulated while parsing and linking a single root.
pub(crate) struct AnalysisFiles<'a> {
    pub(crate) root: &'a Path,
    pub(crate) resolver: SourceResolver<'a>,
    dependencies: RefCell<BTreeSet<PathBuf>>,
    inputs: RefCell<ImportInputs>,
    imported_sources: RefCell<BTreeMap<PathBuf, ImportedSource>>,
    pub(crate) body_spans: RefCell<BTreeMap<String, BodySpans>>,
    diagnostic: OnceCell<SourceDiagnostic>,
}

/// Disk import keys preserve the lookup spelling rather than resolving
/// symlinks.
pub(crate) fn disk_path(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_owned())
}

/// Resolve symlinks in the existing prefix of a possibly virtual source path.
pub fn source_file_identity(path: &Path) -> PathBuf {
    let absolute = disk_path(path);
    for prefix in absolute.ancestors() {
        if let Ok(mut identity) = fs::canonicalize(prefix) {
            for component in absolute
                .strip_prefix(prefix)
                .expect("path ancestor")
                .components()
            {
                match component {
                    Component::ParentDir => {
                        identity.pop();
                    }
                    Component::Normal(part) => identity.push(part),
                    _ => { /* The relative suffix contains no root or drive prefix. */ }
                }
            }
            return identity;
        }
    }
    absolute
}

impl<'a> SourceResolver<'a> {
    /// Index overlays by file identity, independently of any importing root.
    /// Rebuild this index if a symlink changes an overlay's identity.
    /// Use [`SourceResolver::default`] for disk-only lookup.
    pub fn from_overlays(overlays: &'a BTreeMap<PathBuf, String>) -> Self {
        let overlays = overlays
            .iter()
            .map(|(p, text)| (source_file_identity(p), (p.as_path(), text.as_str())))
            .collect();
        Self { overlays }
    }

    /// Resolve an import without linking its body. Use the same root for
    /// every step in a transitive lookup, even when it is not in the overlay.
    pub fn resolve(
        &self,
        import: &ImportSpec,
        root: &Path,
        options: &ImportOptions<'_>,
    ) -> Option<ResolvedImport> {
        bx_import::resolve_import(import, &options.clone().with_source_parent(root), self)
    }

    pub(crate) fn overlay(&self, path: &Path) -> Option<OverlayFile<'_>> {
        let (identity, &(path, text)) = self.overlays.get_key_value(&source_file_identity(path))?;
        Some(OverlayFile {
            identity,
            path,
            text,
        })
    }
}

impl SourceLookup for SourceResolver<'_> {
    fn probe(&self, path: &Path, is_bx: bool) -> bool {
        (is_bx && self.overlay(path).is_some()) || path.exists()
    }
}

impl SourceLookup for AnalysisFiles<'_> {
    /// Record the lookup spelling as well as its physical file identity.
    fn probe(&self, path: &Path, is_bx: bool) -> bool {
        let absolute = disk_path(path);
        let identity = source_file_identity(&absolute);
        let mut dependencies = self.dependencies.borrow_mut();
        dependencies.insert(absolute.clone());
        if is_bx && let Some(&(overlay_path, _)) = self.resolver.overlays.get(&identity) {
            self.inputs
                .borrow_mut()
                .probes
                .insert(absolute, ImportProbe::Overlay(overlay_path.to_owned()));
            dependencies.insert(overlay_path.to_owned());
            dependencies.insert(identity);
            return true;
        }
        dependencies.insert(identity);
        let mut inputs = self.inputs.borrow_mut();
        let probe = inputs
            .probes
            .entry(absolute)
            .or_insert_with_key(|path| ImportProbe::Disk {
                is_bx,
                stamp: FileStamp::read(path),
            });
        !matches!(probe, ImportProbe::Disk { stamp: None, .. })
    }
}

impl AnalysisFiles<'_> {
    /// Later parse or type errors don't invalidate the completed import walk.
    pub(crate) fn mark_uses_scanned(&self) {
        self.inputs.borrow_mut().uses_scanned = true;
    }

    pub(crate) fn record_diagnostic(&self, diagnostic: SourceDiagnostic) {
        // Keep the deepest failure when an import stack unwinds.
        let _ = self.diagnostic.set(diagnostic);
    }

    pub(crate) fn record_error(&self, path: &Path, error: &str) {
        self.diagnostic
            .get_or_init(|| SourceDiagnostic::error(path, bx_import::diagnostic(error.to_owned())));
    }

    pub(crate) fn remember_source(&self, path: &Path, source: ImportedSource) {
        self.imported_sources
            .borrow_mut()
            .insert(path.to_owned(), source);
    }
}

/// A written import whose target depends on the root and source overlays.
pub enum ImportSpec {
    Bx { path: UsePath, offset: usize },
    DslxModule(String),
    DslxUse(Vec<String>),
}

impl ImportSpec {
    /// An import only shadows a builtin at its declaration.
    pub fn visible_at(&self, offset: usize) -> bool {
        match self {
            Self::Bx {
                path,
                offset: start,
            } if offset < *start => {
                let name = path.binding().expect("parsed use");
                name != "map" && !crate::check::is_call_builtin(name)
            }
            _ => true,
        }
    }
}

/// One resolved import target in this source snapshot.
#[derive(Clone)]
pub struct ResolvedImport {
    pub path: PathBuf,
    pub member: Option<String>,
}

/// Parse and check a BX root, retaining its source locations and diagnostics
/// even when checking fails. BX overlays take precedence over disk contents
/// at the same path. The supplied root text takes precedence over both.
/// Import search tries the root's parent after the configured directories.
pub fn analyze_source(
    source: &str,
    path: &Path,
    options: &ImportOptions<'_>,
    overlays: &BTreeMap<PathBuf, String>,
) -> SourceAnalysis {
    let mut resolver = SourceResolver::from_overlays(overlays);
    resolver
        .overlays
        .insert(source_file_identity(path), (path, source));
    let files = AnalysisFiles {
        root: path,
        resolver,
        dependencies: RefCell::default(),
        inputs: RefCell::default(),
        imported_sources: RefCell::default(),
        body_spans: RefCell::default(),
        diagnostic: OnceCell::new(),
    };
    let options = options.clone().with_source_parent(path);
    let diagnostic = |error: String| {
        files
            .diagnostic
            .get()
            .cloned()
            .unwrap_or_else(|| SourceDiagnostic::error(path, bx_import::diagnostic(error)))
    };
    let mut facts = SemanticFacts::default();
    let (parsed, result) = match bx_import::read_for_analysis(source, &options, &files) {
        Ok(root) => {
            let result = root.imports.map_err(diagnostic).and_then(|imports| {
                check::check_for_analysis(
                    &root.parsed.value,
                    imports,
                    &options,
                    path,
                    &files.body_spans.borrow(),
                    &mut facts,
                )
            });
            (Ok(root.parsed), result)
        }
        Err(error) => {
            let problem = diagnostic(error.message.clone());
            (Err(error), Err(problem))
        }
    };
    let diagnostics = match result {
        Err(error) => vec![error],
        Ok(checked) => {
            let imported = files.imported_sources.borrow();
            facts.record_parse(path, &parsed);
            for (path, source) in imported.iter() {
                facts.record_parse(path, &source.parsed);
            }
            checked
                .warnings()
                .iter()
                .map(|warning| {
                    let text = warning.file.as_ref().map_or(source, |p| {
                        imported.get(p).map_or("", |source| source.text.as_str())
                    });
                    SourceDiagnostic::from_warning(warning, path, text)
                })
                .collect()
        }
    };
    SourceAnalysis {
        parsed,
        imports: files.imported_sources.into_inner(),
        facts,
        diagnostics,
        dependencies: files.dependencies.into_inner(),
        import_inputs: files.inputs.into_inner(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DiagnosticSeverity;
    use std::error::Error;
    use tempfile::tempdir;

    #[test]
    fn keeping_facts_does_not_keep_the_parse_alive() {
        let path = Path::new("root.bx");
        let check = analyze_source(
            "fn id(x: u8) -> u8 { x }",
            path,
            &ImportOptions::default(),
            &BTreeMap::new(),
        );
        assert_eq!(check.diagnostics, []);
        let map = &check.parsed.as_ref().unwrap().locations;
        assert!(check.facts.matches_parse(path, map));
        let weak = Arc::downgrade(map);
        drop(check.parsed);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn standalone_lookup_observes_new_disk_candidates() -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        let root = dir.path().join("root.bx");
        let options = ImportOptions::default();
        let resolver = SourceResolver::default();
        let import = ImportSpec::Bx {
            path: crate::parse_module("use pending;")?.uses.remove(0),
            offset: 0,
        };
        assert!(resolver.resolve(&import, &root, &options).is_none());
        let path = dir.path().join("pending.bx");
        fs::write(&path, "pub const N = u8:1;")?;
        assert_eq!(
            resolver.resolve(&import, &root, &options).unwrap().path,
            path
        );
        Ok(())
    }

    #[test]
    fn relative_root_resolves_to_the_analyzed_import_key() -> Result<(), Box<dyn Error>> {
        let root = Path::new("tests/fixtures/root.bx");
        let options = ImportOptions::default();
        let analysis = analyze_source("use exchange::Bus;", root, &options, &BTreeMap::new());
        let import = ImportSpec::Bx {
            path: analysis.parsed?.value.uses.remove(0),
            offset: 0,
        };
        let target = SourceResolver::default()
            .resolve(&import, root, &options)
            .unwrap();
        assert_eq!(target.member.as_deref(), Some("Bus"));
        assert!(
            analysis.imports.contains_key(&target.path),
            "{:?}",
            target.path
        );
        Ok(())
    }

    #[test]
    fn disk_lookup_and_analysis_use_the_same_root_and_search_order() -> Result<(), Box<dyn Error>> {
        let first = tempdir()?;
        let second = tempdir()?;
        for (dir, value) in [(first.path(), 1), (second.path(), 2)] {
            fs::write(dir.join("lib.bx"), format!("pub const N = u8:{value};"))?;
        }

        // Neither root needs a file or an overlay. One resolver can serve
        // both roots, even when they disagree on the target of the same use.
        let resolver = SourceResolver::default();
        let source = "use lib; fn read() -> u8 { lib::N }";
        for (dir, paths, expected) in [
            (first.path(), vec![], first.path()),
            (second.path(), vec![], second.path()),
            (first.path(), vec![second.path()], second.path()),
        ] {
            let root = dir.join("root.bx");
            let options = ImportOptions {
                additional_search_paths: paths,
                ..ImportOptions::default()
            };
            let analysis = analyze_source(source, &root, &options, &BTreeMap::new());
            assert_eq!(analysis.diagnostics, []);
            let import = ImportSpec::Bx {
                path: analysis.parsed?.value.uses.remove(0),
                offset: 0,
            };
            let target = resolver.resolve(&import, &root, &options).unwrap();
            assert_eq!(target.path, expected.join("lib.bx"));
            assert_eq!(analysis.imports.keys().collect::<Vec<_>>(), [&target.path]);
            assert!(analysis.import_inputs.metadata_matches(&resolver));
        }
        Ok(())
    }

    #[test]
    fn open_bx_buffers_override_disk_in_transitive_imports() -> Result<(), Box<dyn Error>> {
        let directory = tempdir()?;
        let root = directory.path().join("root.bx");
        let facade = directory.path().join("facade.bx");
        let leaf = directory.path().join("leaf.bx");
        fs::write(&leaf, "pub fn value() -> u16 { u16:3 }")?;
        let source = "use facade; fn main() -> u8 { facade::get() }";
        let open = BTreeMap::from([
            (
                facade.clone(),
                "use leaf; pub fn get() -> u8 { leaf::value() }".to_owned(),
            ),
            (leaf.clone(), "pub fn value() -> u8 { u8:1 }".to_owned()),
        ]);
        let options = ImportOptions::default();
        let result = analyze_source(source, &root, &options, &open);
        assert_eq!(result.diagnostics, []);
        assert!(result.dependencies.contains(&facade));
        assert!(result.dependencies.contains(&leaf));
        // A higher-priority DSLX file appearing would change resolution.
        assert!(result.dependencies.contains(&leaf.with_extension("x")));
        assert!(!facade.exists());
        assert_eq!(
            fs::read_to_string(&leaf)?,
            "pub fn value() -> u16 { u16:3 }"
        );
        Ok(())
    }

    #[test]
    fn newly_opened_file_fixes_a_missing_import_then_reports_its_own_syntax_error()
    -> Result<(), Box<dyn Error>> {
        let directory = tempdir()?;
        let root = directory.path().join("root.bx");
        let missing = directory.path().join("pending.bx");
        let source = "use pending; fn main() -> u8 { pending::get() }";
        let options = ImportOptions::default();
        let mut open = BTreeMap::new();
        let failed = analyze_source(source, &root, &options, &open);
        assert_eq!(failed.diagnostics.len(), 1);
        assert!(failed.dependencies.contains(&missing));
        assert_eq!(failed.parsed?.value.functions[0].name, "main");
        open.insert(missing.clone(), "pub fn get() -> u8 { u8:0 }".into());
        assert_eq!(
            analyze_source(source, &root, &options, &open).diagnostics,
            []
        );
        let broken = "pub fn get() -> u8 { € }";
        open.insert(missing.clone(), broken.into());
        let failed = analyze_source(source, &root, &options, &open);
        let [diagnostic] = failed.diagnostics.as_slice() else {
            panic!("{failed:?}")
        };
        assert_eq!(diagnostic.file, missing);
        assert_eq!(diagnostic.severity, DiagnosticSeverity::Error);
        let span = diagnostic.span.expect("BX syntax error has a source range");
        assert_eq!(&broken[span.start..span.end], "€");
        let sources = failed.into_binding_sources().sources;
        assert!(
            sources
                .root
                .unwrap()
                .bindings(source)
                .global("main")
                .is_some()
        );
        let import = &sources.imports[&missing];
        assert_eq!(import.text, broken);
        assert!(import.source.is_none());
        Ok(())
    }

    #[test]
    fn imported_use_and_declaration_errors_keep_their_source_file() -> Result<(), Box<dyn Error>> {
        let directory = tempdir()?;
        let root = directory.path().join("root.bx");
        let facade = directory.path().join("facade.bx");
        let lib = directory.path().join("lib.bx");
        fs::write(directory.path().join("external.x"), "pub const N = u32:8;")?;
        let mut open = BTreeMap::from([(facade, "use lib;".to_owned())]);
        for (source, expected) in [
            ("use missing;", "could not resolve DSLX use 'missing'"),
            (
                "pub struct Rec { a: Rec }",
                "recursive struct dependency involving 'Rec'",
            ),
            (
                "extern block foo(clk, x: u8, x: u8) -> u8;",
                "extern block 'foo': duplicate name 'x'",
            ),
            (
                "pub block stage(clk, x: u8) -> u8 @(missing: 1) { x }",
                "block 'stage': unknown output port 'missing' in cycle annotation",
            ),
            (
                "pub fn a(x: u8) -> u8 { a(x) }",
                "recursive function dependency involving 'a'",
            ),
            (
                "#![require_define_before_use]\npub fn sample() -> u8 { next() } fn next() -> u8 { u8:1 }",
                "in 'sample': 'next' is declared later in the module",
            ),
            (
                "use external::N; pub fn sample() -> u8 { u8:N:2 }",
                "in 'sample': 'N' does not name a type in literal annotation",
            ),
            (
                r#"pub block stage(clk, x: bool) -> bool { assert!(x, "x"); x }"#,
                "block 'stage': assertion label 'x' collides with a port",
            ),
        ] {
            open.insert(lib.clone(), source.to_owned());
            let result = analyze_source("use facade;", &root, &ImportOptions::default(), &open);
            let [error] = result.diagnostics.as_slice() else {
                panic!("{source}: {result:?}")
            };
            assert_eq!(error.file, lib, "{source}");
            assert_eq!(error.message, expected, "{source}");
            assert_eq!(error.severity, DiagnosticSeverity::Error);
            let direct = analyze_source(source, &lib, &ImportOptions::default(), &open);
            assert_eq!(result.diagnostics, direct.diagnostics, "{source}");
            if source.contains("assert!") {
                let span = error.span.expect("assertion label collision has a span");
                assert_eq!(&source[span.start..span.end], "assert!");
            }
        }
        Ok(())
    }

    #[test]
    fn native_typecheck_error_points_to_the_bx_file_containing_the_use()
    -> Result<(), Box<dyn Error>> {
        let directory = tempdir()?;
        let root = directory.path().join("root.bx");
        let lib = directory.path().join("lib.bx");
        fs::write(
            directory.path().join("valid.x"),
            "pub fn ok() -> u8 { u8:1 }",
        )?;
        fs::write(
            directory.path().join("broken.x"),
            "pub fn value() -> u8 { u16:0 }",
        )?;
        let open = BTreeMap::from([(lib.clone(), "use valid; use broken;".to_owned())]);
        let result = analyze_source("use lib;", &root, &ImportOptions::default(), &open);
        let [error] = result.diagnostics.as_slice() else {
            panic!("{result:?}")
        };
        assert_eq!(error.file, lib);
        assert!(
            error.message.starts_with("checking use 'broken':"),
            "{error:?}"
        );
        Ok(())
    }

    #[test]
    fn a_scope_returned_directly_by_a_function_keeps_the_output_span() {
        let output = "{ let x:u8 = true; x }";
        let source = format!("fn f() -> u8 {{ {output} }}");
        let result = analyze_source(
            &source,
            Path::new("root.bx"),
            &ImportOptions::default(),
            &BTreeMap::new(),
        );
        let [error] = result.diagnostics.as_slice() else {
            panic!("{result:?}")
        };
        let span = error.span.expect("outer output has a source range");
        assert_eq!(&source[span.start..span.end], output);
    }

    #[test]
    fn specialization_error_uses_the_imported_buffers_body_span() -> Result<(), Box<dyn Error>> {
        let directory = tempdir()?;
        let root = directory.path().join("root.bx");
        let lib = directory.path().join("generic.bx");
        fs::write(&lib, "pub fn id<W:u32>(x:uN[W]) -> uN[W] { x }")?;
        let unsaved = "// unsaved λ\npub fn id<W:u32>(x:uN[W]) -> uN[W] {\n    u32:42\n}";
        let open = BTreeMap::from([(lib.clone(), unsaved.to_owned())]);
        let result = analyze_source(
            "use generic; fn main(x:u8) -> u8 { generic::id(x) }",
            &root,
            &ImportOptions::default(),
            &open,
        );
        let [error] = result.diagnostics.as_slice() else {
            panic!("{result:?}")
        };
        assert_eq!(error.file, lib);
        assert_eq!(error.severity, DiagnosticSeverity::Error);
        let span = error
            .span
            .expect("specialization output has a source range");
        assert_eq!(&unsaved[span.start..span.end], "u32:42");
        Ok(())
    }

    #[test]
    fn dslx_precedes_bx_and_tracks_transitive_disk_imports() -> Result<(), Box<dyn Error>> {
        let directory = tempdir()?;
        let root = directory.path().join("root.bx");
        let facade = directory.path().join("facade.x");
        let width = directory.path().join("width.x");
        fs::write(&width, "pub type Width = u8;")?;
        fs::write(
            &facade,
            "import width; pub fn get() -> width::Width { u8:1 }",
        )?;
        let open = BTreeMap::from([(facade.with_extension("bx"), "malformed unsaved BX".into())]);
        let result = analyze_source(
            "use facade; fn main() -> u8 { facade::get() }",
            &root,
            &ImportOptions::default(),
            &open,
        );
        assert_eq!(result.diagnostics, []);
        assert!(result.dependencies.contains(&facade));
        assert!(result.dependencies.contains(&width));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn unsaved_bx_under_a_symlink_retains_its_open_filename() -> Result<(), Box<dyn Error>> {
        let directory = tempdir()?;
        let real = directory.path().join("modules");
        let alias = directory.path().join("alias");
        fs::create_dir(&real)?;
        std::os::unix::fs::symlink(&real, &alias)?;
        let opened = alias.join("lib.bx");
        let lib_source = "pub block passthrough(clk, x:u8) -> u8 { x }";
        let open = BTreeMap::from([(opened.clone(), lib_source.into())]);
        let result = analyze_source(
            "use lib;",
            &real.join("root.bx"),
            &ImportOptions::default(),
            &open,
        );
        let [warning] = result.diagnostics.as_slice() else {
            panic!("{result:?}")
        };
        assert_eq!(warning.file, opened);
        assert_eq!(warning.severity, DiagnosticSeverity::Warning);
        let span = warning.span.expect("block name span");
        assert_eq!(&lib_source[span.start..span.end], "passthrough");
        assert!(result.dependencies.contains(&opened));
        assert!(result.dependencies.contains(&real.join("lib.bx")));
        Ok(())
    }
}
