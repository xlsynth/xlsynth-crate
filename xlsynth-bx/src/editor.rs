// SPDX-License-Identifier: Apache-2.0

//! Check one BX document against its editor buffers and disk imports.

use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::SystemTime;

use crate::ast::{BodySpans, Located, LocationError, Module, Type, UsePath};
use crate::{EditorDiagnostic, ImportOptions, bx_import, check};

/// Syntax, checked types and diagnostics from a single editor snapshot.
#[derive(Debug)]
pub struct EditorCheck {
    /// The unqualified root used for checking. Syntax errors retain locations
    /// for the parsed prefix; linking and type errors keep the whole tree.
    pub parsed: Result<Located<Module>, LocationError>,
    /// Imported BX syntax belongs to this root's import search context.
    pub imports: BTreeMap<PathBuf, EditorSource>,
    /// Binding types and field selections. Empty if checking failed.
    pub binding_types: EditorBindingTypes,
    pub diagnostics: Vec<EditorDiagnostic>,
    /// Paths to watch, including missing import candidates.
    pub dependencies: BTreeSet<PathBuf>,
    /// Disk observations made while resolving BX and DSLX imports.
    pub disk_inputs: EditorDiskInputs,
}

/// Detect import changes between editor notifications without rereading
/// every dependency. Open buffers are versioned by the client instead.
#[derive(Debug, Default)]
pub struct EditorDiskInputs {
    probes: BTreeMap<PathBuf, ImportProbe>,
}

/// A symlink can move a BX lookup between disk and an unsaved buffer
/// without changing the file's size or modification time.
#[derive(Debug)]
enum ImportProbe {
    Buffer(PathBuf),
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

impl EditorDiskInputs {
    /// Check for changed files and newly shadowing candidates. Clients
    /// should still verify source text before interpreting token indices.
    pub fn metadata_matches(&self, resolver: &EditorResolver<'_>) -> bool {
        self.probes.iter().all(|(path, probe)| match probe {
            ImportProbe::Buffer(buffer) => {
                resolver.0.open_file(path).is_some_and(|f| f.path == buffer)
            }
            ImportProbe::Disk { is_bx, stamp } => {
                FileStamp::read(path) == *stamp && (!is_bx || resolver.0.open_file(path).is_none())
            }
        })
    }
}

/// Types of data parameters, `let` bindings and field selections in checked
/// BX bodies. Nominal names are the checker's identities, not display strings.
#[derive(Debug, Default)]
pub struct EditorBindingTypes {
    files: BTreeMap<PathBuf, FileBindings>,
    definitions: BTreeMap<String, EditorDefinition>,
}

/// Declaration and use tokens are both local to the same source map.
#[derive(Debug)]
struct FileBindings {
    locals: BTreeMap<usize, Option<Type>>,
    fields: BTreeMap<usize, EditorFieldSelection>,
}

/// The original BX declaration in this editor snapshot.
#[derive(Debug, Eq, PartialEq)]
pub struct EditorDefinition {
    pub file: PathBuf,
    pub name_token: usize,
}

/// A checked selector can name the same field on different specializations
/// of a struct even when the types of the selected values differ.
#[derive(Debug)]
pub struct EditorFieldSelection {
    /// Absent if the checked uses disagree about the field declaration.
    pub definition: Option<EditorDefinition>,
    /// Absent if the checked uses disagree about the concrete result type.
    pub ty: Option<Type>,
}

impl EditorBindingTypes {
    /// Use the root path or an `EditorCheck::imports` key and the binding's
    /// `name_token` from that file's parse. Unchecked bindings and bindings
    /// whose types differ across specializations or iterations return `None`.
    pub fn get(&self, file: &Path, name_token: usize) -> Option<&Type> {
        self.files.get(file)?.locals.get(&name_token)?.as_ref()
    }

    /// Query a named field by the token after the dot, not the receiver or
    /// declaration. Unchecked selectors, tuple indices and selections on
    /// imported DSLX structs have no BX field information.
    pub fn field_at(&self, file: &Path, selector: usize) -> Option<&EditorFieldSelection> {
        self.files.get(file)?.fields.get(&selector)
    }

    /// Resolve a parameter or local binding's checked type to its original
    /// BX declaration, using the binding's name token in this snapshot.
    pub fn definition_at(&self, file: &Path, name_token: usize) -> Option<&EditorDefinition> {
        self.definition(self.get(file, name_token)?)
    }

    /// Look up a checked type from this snapshot. Specializations point to
    /// their template and aliases to the underlying BX declaration. Primitive,
    /// structural and imported DSLX types have no BX definition.
    pub fn definition(&self, ty: &Type) -> Option<&EditorDefinition> {
        match ty {
            Type::Named(name) | Type::Enum { name, .. } => self.definitions.get(name),
            _ => None,
        }
    }

    pub(crate) fn insert_definition(&mut self, name: &str, file: &Path, name_token: usize) {
        self.definitions.insert(
            name.to_owned(),
            EditorDefinition {
                file: file.to_owned(),
                name_token,
            },
        );
    }

    pub(crate) fn insert(
        &mut self,
        file: &Path,
        locals: BTreeMap<usize, Option<Type>>,
        fields: BTreeMap<usize, EditorFieldSelection>,
    ) {
        self.files
            .insert(file.to_owned(), FileBindings { locals, fields });
    }
}

/// A BX dependency as parsed in the importing document's namespace.
#[derive(Debug)]
pub struct EditorSource {
    pub text: String,
    pub parsed: Result<Located<Module>, LocationError>,
}

/// One open BX buffer with its import identity and the client's filename.
pub(crate) struct OpenFile<'a> {
    pub(crate) identity: &'a Path,
    pub(crate) path: &'a Path,
    pub(crate) text: &'a str,
}

/// Unsaved BX buffers and import lookup observations for a single check.
pub(crate) struct EditorFiles<'a> {
    pub(crate) root: &'a Path,
    open: BTreeMap<PathBuf, (&'a Path, &'a str)>,
    dependencies: RefCell<BTreeSet<PathBuf>>,
    disk_inputs: RefCell<EditorDiskInputs>,
    imported_sources: RefCell<BTreeMap<PathBuf, EditorSource>>,
    pub(crate) body_spans: RefCell<BTreeMap<String, BodySpans>>,
    diagnostic: OnceCell<EditorDiagnostic>,
}

/// Resolve symlinks in the existing prefix of an unsaved document's path.
pub fn editor_file_identity(path: &Path) -> PathBuf {
    let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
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

impl<'a> EditorFiles<'a> {
    fn new(root: &'a Path, open_bx: &'a BTreeMap<PathBuf, String>) -> Self {
        let open = open_bx
            .iter()
            .map(|(p, text)| (editor_file_identity(p), (p.as_path(), text.as_str())))
            .collect();
        Self {
            root,
            open,
            dependencies: RefCell::new(BTreeSet::new()),
            disk_inputs: RefCell::new(EditorDiskInputs::default()),
            imported_sources: RefCell::new(BTreeMap::new()),
            body_spans: RefCell::new(BTreeMap::new()),
            diagnostic: OnceCell::new(),
        }
    }

    /// Watch the lookup spelling as well as its physical file identity.
    pub(crate) fn probe(&self, path: &Path, is_bx: bool) -> bool {
        let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
        let identity = editor_file_identity(&absolute);
        let mut dependencies = self.dependencies.borrow_mut();
        dependencies.insert(absolute.clone());
        if is_bx && let Some(&(opened_path, _)) = self.open.get(&identity) {
            self.disk_inputs
                .borrow_mut()
                .probes
                .insert(absolute, ImportProbe::Buffer(opened_path.to_owned()));
            dependencies.insert(opened_path.to_owned());
            dependencies.insert(identity);
            return true;
        }
        dependencies.insert(identity);
        let mut inputs = self.disk_inputs.borrow_mut();
        let probe = inputs
            .probes
            .entry(absolute)
            .or_insert_with_key(|path| ImportProbe::Disk {
                is_bx,
                stamp: FileStamp::read(path),
            });
        !matches!(probe, ImportProbe::Disk { stamp: None, .. })
    }

    pub(crate) fn open_file(&self, path: &Path) -> Option<OpenFile<'_>> {
        let (identity, &(path, text)) = self.open.get_key_value(&editor_file_identity(path))?;
        Some(OpenFile {
            identity,
            path,
            text,
        })
    }

    pub(crate) fn record_diagnostic(&self, diagnostic: EditorDiagnostic) {
        // Keep the deepest failure when an import stack unwinds.
        let _ = self.diagnostic.set(diagnostic);
    }

    pub(crate) fn record_error(&self, path: &Path, error: &str) {
        self.diagnostic
            .get_or_init(|| EditorDiagnostic::error(path, bx_import::diagnostic(error.to_owned())));
    }

    pub(crate) fn remember_source(&self, path: &Path, source: EditorSource) {
        self.imported_sources
            .borrow_mut()
            .insert(path.to_owned(), source);
    }
}

/// Search the opened document's directory after configured roots.
fn editor_options<'a>(path: &'a Path, options: &ImportOptions<'a>) -> ImportOptions<'a> {
    let mut options = options.clone();
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
        && !options.additional_search_paths.contains(&parent)
    {
        options.additional_search_paths.push(parent);
    }
    options
}

/// Unresolved imports belong to a file. Their targets depend on the root
/// document and the open buffers at the time of the request.
pub enum EditorUse {
    Bx { path: UsePath, offset: usize },
    DslxModule(String),
    DslxUse(Vec<String>),
}

impl EditorUse {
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

/// One import target in the current editor snapshot.
#[derive(Clone)]
pub struct EditorImport {
    pub path: PathBuf,
    pub member: Option<String>,
}

/// Share open file identities across all root documents in a single search.
pub struct EditorResolver<'a>(EditorFiles<'a>);

impl<'a> EditorResolver<'a> {
    pub fn new(root: &'a Path, open: &'a BTreeMap<PathBuf, String>) -> Option<Self> {
        // A workspace search can start at either of two open aliases.
        // Its selection must not change which buffer other callers import.
        open.get(root)?;
        Some(Self(EditorFiles::new(root, open)))
    }

    /// Use the same root and search order throughout a transitive lookup.
    pub fn resolve(
        &self,
        import: &EditorUse,
        root: &Path,
        options: &ImportOptions<'_>,
    ) -> Option<EditorImport> {
        bx_import::editor_import(import, &editor_options(root, options), &self.0)
    }
}

/// Check a BX buffer with the same import precedence as the BX CLI. Import
/// search includes the document's parent after the configured directories.
/// Open BX files supply the current text even before their first save.
pub fn check_editor_source(
    source: &str,
    path: &Path,
    options: &ImportOptions<'_>,
    open_bx: &BTreeMap<PathBuf, String>,
) -> EditorCheck {
    let mut files = EditorFiles::new(path, open_bx);
    // Only this check owns the supplied root text.
    files
        .open
        .insert(editor_file_identity(path), (path, source));
    let options = editor_options(path, options);
    let diagnostic = |error: String| {
        files
            .diagnostic
            .get()
            .cloned()
            .unwrap_or_else(|| EditorDiagnostic::error(path, bx_import::diagnostic(error)))
    };
    let mut binding_types = EditorBindingTypes::default();
    let (parsed, result) = match bx_import::read_editor(source, &options, &files) {
        Ok(root) => {
            let result = root.imports.map_err(diagnostic).and_then(|imports| {
                check::check_sources_for_editor(
                    &root.parsed.value,
                    imports,
                    &options,
                    path,
                    &files.body_spans.borrow(),
                    &mut binding_types,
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
            checked
                .warnings()
                .iter()
                .map(|warning| {
                    let text = warning.file.as_ref().map_or(source, |p| {
                        imported.get(p).map_or("", |source| source.text.as_str())
                    });
                    EditorDiagnostic::from_warning(warning, path, text)
                })
                .collect()
        }
    };
    EditorCheck {
        parsed,
        imports: files.imported_sources.into_inner(),
        binding_types,
        diagnostics,
        dependencies: files.dependencies.into_inner(),
        disk_inputs: files.disk_inputs.into_inner(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EditorSeverity;
    use std::error::Error;
    use tempfile::tempdir;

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
        let result = check_editor_source(source, &root, &options, &open);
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
        let failed = check_editor_source(source, &root, &options, &open);
        assert_eq!(failed.diagnostics.len(), 1);
        assert!(failed.dependencies.contains(&missing));
        assert_eq!(failed.parsed?.value.functions[0].name, "main");
        open.insert(missing.clone(), "pub fn get() -> u8 { u8:0 }".into());
        assert_eq!(
            check_editor_source(source, &root, &options, &open).diagnostics,
            []
        );
        let broken = "pub fn get() -> u8 { € }";
        open.insert(missing.clone(), broken.into());
        let failed = check_editor_source(source, &root, &options, &open);
        let [diagnostic] = failed.diagnostics.as_slice() else {
            panic!("{failed:?}")
        };
        assert_eq!(diagnostic.file, missing);
        assert_eq!(diagnostic.severity, EditorSeverity::Error);
        let span = diagnostic.span.expect("BX syntax error has a source range");
        assert_eq!(&broken[span.start..span.end], "€");
        assert_eq!(failed.parsed?.value.functions[0].name, "main");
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
            let result =
                check_editor_source("use facade;", &root, &ImportOptions::default(), &open);
            let [error] = result.diagnostics.as_slice() else {
                panic!("{source}: {result:?}")
            };
            assert_eq!(error.file, lib, "{source}");
            assert_eq!(error.message, expected, "{source}");
            assert_eq!(error.severity, EditorSeverity::Error);
            let direct = check_editor_source(source, &lib, &ImportOptions::default(), &open);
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
        let result = check_editor_source("use lib;", &root, &ImportOptions::default(), &open);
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
        let result = check_editor_source(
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
        let result = check_editor_source(
            "use generic; fn main(x:u8) -> u8 { generic::id(x) }",
            &root,
            &ImportOptions::default(),
            &open,
        );
        let [error] = result.diagnostics.as_slice() else {
            panic!("{result:?}")
        };
        assert_eq!(error.file, lib);
        assert_eq!(error.severity, EditorSeverity::Error);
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
        let result = check_editor_source(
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
        let result = check_editor_source(
            "use lib;",
            &real.join("root.bx"),
            &ImportOptions::default(),
            &open,
        );
        let [warning] = result.diagnostics.as_slice() else {
            panic!("{result:?}")
        };
        assert_eq!(warning.file, opened);
        assert_eq!(warning.severity, EditorSeverity::Warning);
        let span = warning.span.expect("block name span");
        assert_eq!(&lib_source[span.start..span.end], "passthrough");
        assert!(result.dependencies.contains(&opened));
        assert!(result.dependencies.contains(&real.join("lib.bx")));
        Ok(())
    }
}
