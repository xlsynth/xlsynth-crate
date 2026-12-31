// SPDX-License-Identifier: Apache-2.0

//! Supply current snapshots to BX and render navigation results for the editor.
//! Disk sources are cached for one request, so a subsequent request sees edits.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use lsp_server::{ErrorCode, Request, Response};
use lsp_types::request::{
    DocumentHighlightRequest, DocumentSymbolRequest, FoldingRangeRequest, GotoDefinition,
    GotoImplementation, GotoTypeDefinition, HoverRequest, References, Request as _,
    SelectionRangeRequest,
};
use lsp_types::{
    DocumentHighlight, DocumentSymbolParams, FoldingRangeParams, Location, Range, ReferenceParams,
    SelectionRangeParams, TextDocumentPositionParams, Url,
};
use serde_json::json;
use walkdir::WalkDir;
use xlsynth_bx::{
    DefinitionTarget, ImportSpec, NameRef, ReferenceContext, ResolvedImport, SourceFile,
    SourceProvider, SourceQueries, SourceResolver,
};

use super::symbols::{Source, hover};
use super::{Workspace, file_path};

type Target = DefinitionTarget<Source>;

/// A module target points to the start of its file.
fn location(target: &Target) -> Option<Location> {
    let file = target.file();
    let uri = Url::from_file_path(&file.path).ok()?;
    let range = target
        .name()
        .map(|name| file.token_range(name.name_token()))
        .unwrap_or_default();
    Some(Location::new(uri, range))
}

/// The open buffers and all imports visited while answering one request.
struct Lookup<'a> {
    workspace: &'a Workspace,
    root: PathBuf,
    resolver: Option<SourceResolver<'a>>,
    imports: BTreeMap<(PathBuf, usize), Option<ResolvedImport>>,
    files: BTreeMap<PathBuf, Arc<Source>>,
    /// Validate disk imports at most once per checked root in this request.
    current: BTreeMap<&'a Path, bool>,
}

impl Workspace {
    /// Supply the parse and text captured by this particular checking root.
    fn reference_source(&self, context: ReferenceContext<'_>) -> Option<Arc<Source>> {
        let checked = self.sources.get(context.root)?;
        let (snapshot, text) = if context.is_import() {
            let imported = checked.imports.get(context.path)?;
            (imported.source.as_ref()?, &imported.text)
        } else {
            (checked.root.as_ref()?, self.texts.get(context.root)?)
        };
        Some(snapshot.source(context.path, text))
    }

    pub(crate) fn navigation(&self, request: Request, cancelled: impl Fn() -> bool) -> Response {
        let mut lookup = Lookup {
            workspace: self,
            root: PathBuf::new(),
            resolver: None,
            imports: BTreeMap::new(),
            files: BTreeMap::new(),
            current: BTreeMap::new(),
        };
        let params = request.params;
        let result = match request.method.as_str() {
            DocumentSymbolRequest::METHOD => serde_json::from_value::<DocumentSymbolParams>(params)
                .map(|p| {
                    lookup
                        .open(&p.text_document.uri)
                        .map(|file| file.document_symbols())
                }),
            FoldingRangeRequest::METHOD => serde_json::from_value::<FoldingRangeParams>(params)
                .map(|p| {
                    let file = lookup.open(&p.text_document.uri)?;
                    Some(json!(file.folding_ranges()))
                }),
            SelectionRangeRequest::METHOD => serde_json::from_value::<SelectionRangeParams>(params)
                .map(|p| {
                    let file = lookup.open(&p.text_document.uri)?;
                    Some(json!(file.selection_ranges(&p.positions)))
                }),
            DocumentHighlightRequest::METHOD => {
                serde_json::from_value(params).map(|p| Some(json!(lookup.highlights(p)?)))
            }
            References::METHOD => serde_json::from_value::<ReferenceParams>(params).map(|p| {
                let (target, _) = lookup.selection(p.text_document_position)?;
                Some(json!(lookup.references(
                    target,
                    p.context.include_declaration,
                    cancelled
                )))
            }),
            GotoDefinition::METHOD => serde_json::from_value(params).map(|p| {
                let (target, _) = lookup.selection(p)?;
                Some(json!(location(&target)?))
            }),
            GotoTypeDefinition::METHOD => serde_json::from_value(params).map(|p| {
                let ty = lookup.type_definition(p)?;
                Some(json!(location(&ty)?))
            }),
            GotoImplementation::METHOD => serde_json::from_value(params).map(|p| {
                let ty = lookup.type_definition(p)?;
                let file = ty.file();
                let uri = Url::from_file_path(&file.path).ok()?;
                let locations: Vec<_> = ty
                    .name()?
                    .implementations()
                    .map(|item| {
                        Location::new(uri.clone(), file.token_range(item.name().name_token()))
                    })
                    .collect();
                Some(json!(locations))
            }),
            HoverRequest::METHOD => serde_json::from_value(params).map(|p| {
                let (target, range) = lookup.selection(p)?;
                let content = hover(target.name()?.declaration()?);
                Some(json!({
                    "contents": {"kind": "markdown", "value": content},
                    "range": range
                }))
            }),
            method => {
                return Response::new_err(
                    request.id,
                    ErrorCode::MethodNotFound as i32,
                    format!("Unsupported method '{method}'"),
                );
            }
        };
        match result {
            Ok(value) => Response::new_ok(request.id, value),
            Err(e) => Response::new_err(request.id, ErrorCode::InvalidParams as i32, e.to_string()),
        }
    }
}

impl SourceProvider for Lookup<'_> {
    type File = Source;

    fn load(&mut self, path: &Path) -> Option<Arc<Source>> {
        self.source(path, None)
    }

    fn resolve_import(
        &mut self,
        file: &Source,
        binding: NameRef<'_>,
        import: &ImportSpec,
    ) -> Option<ResolvedImport> {
        let resolver = self.resolver.as_ref()?;
        // Distinct import leaves may have the same spelling.
        let key = (file.path.clone(), binding.name_token());
        self.imports
            .entry(key)
            .or_insert_with(|| {
                let mut resolved = self.workspace.settings.with_imports(
                    &self.workspace.folders,
                    &self.root,
                    |options| resolver.resolve(import, &self.root, options),
                )?;
                resolved.path = std::path::absolute(&resolved.path).ok()?;
                Some(resolved)
            })
            .clone()
    }

    fn is_current(&mut self, _file: &Arc<Source>) -> bool {
        self.inputs_current()
    }
}

impl Lookup<'_> {
    fn open(&mut self, uri: &Url) -> Option<Arc<Source>> {
        let path = file_path(uri)?;
        self.workspace.texts.get(&path)?;
        self.root.clone_from(&path);
        self.source(&path, None)
    }

    fn occurrence(&mut self, p: TextDocumentPositionParams) -> Option<(Arc<Source>, usize)> {
        let file = self.open(&p.text_document.uri)?;
        let i = file.at(p.position)?;
        self.resolver = Some(SourceResolver::from_overlays(&self.workspace.texts));
        Some((file, i))
    }

    fn selection(&mut self, p: TextDocumentPositionParams) -> Option<(Target, Range)> {
        let (file, i) = self.occurrence(p)?;
        let name = file.bindings().name_for_token(i)?;
        let target = self.queries().definition_at(&file, name)?;
        Some((target, file.token_range(i)))
    }

    /// Resolve the same type for navigation to its declaration or its impls.
    fn type_definition(&mut self, p: TextDocumentPositionParams) -> Option<Target> {
        let (file, i) = self.occurrence(p)?;
        let name = file.bindings().name_for_token(i)?;
        self.queries().type_definition_at(&file, name)
    }

    /// Match references in the requesting buffer and its own checking root
    /// only. Moving the cursor must not launch a workspace search.
    fn highlights(&mut self, p: TextDocumentPositionParams) -> Option<Vec<DocumentHighlight>> {
        let (file, i) = self.occurrence(p)?;
        let name = file.bindings().name_for_token(i)?;
        let names = self.queries().references_in_file(&file, name)?;
        Some(
            names
                .into_iter()
                .map(|name| DocumentHighlight {
                    range: file.token_range(name.name_token()),
                    kind: None,
                })
                .collect(),
        )
    }

    /// Prefer the parse from the requesting root's check. A disk import can
    /// change without a watch notification, so verify its text before reuse.
    fn source(&mut self, path: &Path, reference_target: Option<&Target>) -> Option<Arc<Source>> {
        if let Some(file) = self.files.get(path) {
            return Some(file.clone());
        }
        let text = match self.workspace.texts.get(path) {
            Some(text) => Cow::Borrowed(text.as_str()),
            None => Cow::Owned(fs::read_to_string(path).ok()?),
        };
        if reference_target.is_some_and(|target| !target.may_be_referenced_in(&text)) {
            return None;
        }
        let imported = self
            .workspace
            .sources
            .get(&self.root)
            .and_then(|checked| checked.imports.get(path));
        let file = if let Some(imported) = imported
            && text == imported.text
        {
            imported.source.as_ref()?.source(path, &imported.text)
        } else if let Some(checked) = self.workspace.sources.get(path) {
            checked.root.as_ref()?.source(path, &text)
        } else {
            Arc::new(Source::parse(path.to_owned(), text.into_owned())?)
        };
        // Cache imports, but do not retain every file with a possible reference
        // for the duration of a workspace-wide reference search.
        if reference_target.is_none() {
            self.files.insert(path.to_owned(), file.clone());
        }
        Some(file)
    }

    /// Both binding types and membership in a caller's import graph depend
    /// on the same disk inputs. Validate them once per root per request.
    fn inputs_current(&mut self) -> bool {
        let Some((root, checked)) = self.workspace.sources.get_key_value(&self.root) else {
            return false;
        };
        let Some(resolver) = self.resolver.as_ref() else {
            return false;
        };
        *self
            .current
            .entry(root)
            .or_insert_with(|| checked.import_inputs.metadata_matches(resolver))
    }

    /// Keep the current checking root fixed for the entire traversal.
    fn queries(&mut self) -> SourceQueries<'_, Self> {
        let facts = self
            .workspace
            .sources
            .get(&self.root)
            .map(|checked| &checked.facts);
        SourceQueries::new(self, facts)
    }

    /// Import resolution and parsed sources are specific to a checking root.
    /// Only unchecked files in the same directory share a disk-only cache.
    fn select_root(&mut self, root: &Path) {
        if self.root != root
            && (self.root.parent() != root.parent()
                || self.workspace.sources.contains_key(&self.root)
                || self.workspace.sources.contains_key(root))
        {
            self.imports.clear();
            self.files.clear();
        }
        root.clone_into(&mut self.root);
    }

    /// Search the files and checking roots in scope, reporting each use once.
    fn references(
        &mut self,
        target: Target,
        include: bool,
        cancelled: impl Fn() -> bool,
    ) -> Vec<Location> {
        let caller = self.root.clone();
        let Some(mut contexts) = target.reference_contexts(&caller) else {
            return Vec::new();
        };
        if contexts.needs_callers() {
            // Prefer open buffers to disk paths. As in SourceResolver, the
            // last open spelling in path order wins among unsaved aliases.
            for (root, checked) in self.workspace.sources.iter().rev() {
                if cancelled() {
                    return Vec::new();
                }
                let imports = checked.imports.keys().take_while(|_| !cancelled());
                contexts.add_check(root, imports.map(PathBuf::as_path));
                contexts.add_file(root.clone());
            }
        }
        if contexts.searches_other_files() {
            for folder in &self.workspace.folders {
                let entries = WalkDir::new(folder).into_iter().filter_entry(|entry| {
                    let name = entry.file_name().to_string_lossy();
                    entry.depth() == 0
                        || !name.starts_with('.')
                            && !matches!(name.as_ref(), "target" | "node_modules")
                });
                for entry in entries.flatten() {
                    if cancelled() {
                        return Vec::new();
                    }
                    if entry.file_type().is_file()
                        && entry.path().extension().is_some_and(|e| e == "bx")
                    {
                        contexts.add_file(entry.into_path());
                    }
                }
            }
        }
        let mut locations = Vec::new();
        for search in contexts.files() {
            if cancelled() {
                return Vec::new();
            }
            self.select_root(search.primary.root);
            let path = search.primary.path;
            let file = if search.is_definition {
                Arc::clone(target.file())
            } else if let Some(file) = self.source(path, Some(&target)) {
                file
            } else {
                continue;
            };
            let Ok(uri) = Url::from_file_path(path) else {
                continue;
            };
            let mut matches = target.references_in(&file, include);
            if cancelled() {
                return Vec::new();
            }
            matches.consider(&mut self.queries(), &file);

            for context in search.additional() {
                if matches.is_complete() {
                    break;
                }
                if cancelled() {
                    return Vec::new();
                }
                self.select_root(context.root);
                // A new, higher-priority import can detach an unchanged
                // file from a caller. Its own syntax remains usable.
                if context.is_import() && !self.inputs_current() {
                    continue;
                }
                if let Some(source) = self.workspace.reference_source(context) {
                    matches.consider(&mut self.queries(), &source);
                }
            }
            for name in matches.names() {
                locations.push(Location::new(
                    uri.clone(),
                    file.token_range(name.name_token()),
                ));
            }
        }
        locations
    }
}
