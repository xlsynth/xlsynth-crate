// SPDX-License-Identifier: Apache-2.0

//! Resolve each occurrence to a declaration in the current editor snapshot.
//! Disk sources are cached for one request, so a subsequent request sees edits.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use lsp_server::{ErrorCode, Request, Response};
use lsp_types::request::{
    DocumentSymbolRequest, GotoDefinition, GotoTypeDefinition, HoverRequest, References,
    Request as _,
};
use lsp_types::{
    DocumentSymbolParams, Location, Range, ReferenceParams, TextDocumentPositionParams, Url,
};
use serde_json::json;
use walkdir::WalkDir;
use xlsynth_bx::{
    MemberSelection, ResolvedImport, SourceBinding, SourceDefinition, SourceResolver,
    source_file_identity,
};

use super::index::DeclarationKind;
use super::symbols::Source;
use super::{CheckedSources, Workspace, file_path};

/// A module target has no name token in its own file.
struct Target {
    file: Arc<Source>,
    id: Option<usize>,
}

impl Target {
    fn location(&self) -> Option<Location> {
        let uri = Url::from_file_path(&self.file.path).ok()?;
        let range = self
            .id
            .map_or_else(Range::default, |i| self.file.range(i..i + 1));
        Some(Location::new(uri, range))
    }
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
    /// Reuse token IDs only with a parse of the same text in the other root.
    fn reference_source(&self, root: &Path, path: &Path, current: &str) -> Option<Arc<Source>> {
        let checked = self.sources.get(root)?;
        let (text, syntax) = if root == path {
            (self.texts.get(root)?, &checked.root)
        } else {
            let (text, syntax) = checked.imports.get(path)?;
            (text, syntax)
        };
        if text != current {
            return None;
        }
        syntax.source(path, text)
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
                Some(json!(target.location()?))
            }),
            GotoTypeDefinition::METHOD => serde_json::from_value(params).map(|p| {
                let (file, i) = lookup.occurrence(p)?;
                let ty = lookup.receiver(&file, i, 0).filter(|t| t.id.is_some())?;
                Some(json!(ty.location()?))
            }),
            HoverRequest::METHOD => serde_json::from_value(params).map(|p| {
                let (target, range) = lookup.selection(p)?;
                let content = target.file.hover(target.id?)?;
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

// Bound cyclic aliases and self-referential bindings in partially typed files.
const MAX_LOOKUP_DEPTH: usize = 48;

impl<'a> Lookup<'a> {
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
        Some((self.resolve(&file, i, 0)?, file.range(i..i + 1)))
    }

    /// Prefer the parse from the requesting root's check. A disk import can
    /// change without a watch notification, so verify its text before reuse.
    fn source(&mut self, path: &Path, contains: Option<&str>) -> Option<Arc<Source>> {
        if let Some(file) = self.files.get(path) {
            return Some(file.clone());
        }
        let text = match self.workspace.texts.get(path) {
            Some(text) => Cow::Borrowed(text.as_str()),
            None => Cow::Owned(fs::read_to_string(path).ok()?),
        };
        if contains.is_some_and(|name| !text.contains(name)) {
            return None;
        }
        let imported = self
            .workspace
            .sources
            .get(&self.root)
            .and_then(|checked| checked.imports.get(path));
        let file = if let Some((original, syntax)) = imported
            && text == *original
        {
            syntax.source(path, &text)?
        } else if let Some(checked) = self.workspace.sources.get(path) {
            checked.root.source(path, &text)?
        } else {
            Arc::new(Source::parse(path.to_owned(), text.into_owned())?)
        };
        // Cache imports, but do not retain every file with a matching word
        // for the duration of a workspace-wide reference search.
        if contains.is_none() {
            self.files.insert(path.to_owned(), file.clone());
        }
        Some(file)
    }

    /// Both binding types and membership in a caller's import graph depend
    /// on the same disk inputs. Validate them once per root per request.
    fn current_check(&mut self) -> Option<&'a CheckedSources> {
        let (root, checked) = self.workspace.sources.get_key_value(&self.root)?;
        let resolver = self.resolver.as_ref()?;
        let current = self
            .current
            .entry(root)
            .or_insert_with(|| checked.import_inputs.metadata_matches(resolver));
        current.then_some(checked)
    }

    /// Both tokens must belong to the check that supplied the answer.
    /// In particular, `source` may have fallen back to a newer disk parse.
    fn checked_source(&mut self, file: &Arc<Source>) -> Option<&'a CheckedSources> {
        self.current_check()
            .filter(|checked| checked.contains(file))
    }

    fn checked_target(
        &mut self,
        checked: &CheckedSources,
        definition: &SourceDefinition,
    ) -> Option<Target> {
        let file = self.source(&definition.file, None)?;
        checked.contains(&file).then_some(Target {
            file,
            id: Some(definition.name_token),
        })
    }

    /// Look up the selector itself: a receiver like `xs[0]` has no name.
    /// Avoid validating disk inputs for unrelated identifiers in a search.
    fn checked_member(
        &mut self,
        file: &Arc<Source>,
        i: usize,
    ) -> Option<(&'a CheckedSources, &'a MemberSelection)> {
        let snapshot = self.workspace.sources.get(&self.root)?;
        let member = snapshot.facts.member_at(&file.path, i)?;
        Some((self.checked_source(file)?, member))
    }

    /// A member belongs to a module or a value's type. Query the type at
    /// the use first: a generic member's declaration only gives its template.
    fn receiver(&mut self, file: &Arc<Source>, i: usize, depth: usize) -> Option<Target> {
        if depth >= MAX_LOOKUP_DEPTH {
            return None;
        }
        if let Some((checked, member)) = self.checked_member(file, i)
            && let Some(definition) = checked.facts.type_definition(member.ty.as_ref()?)
            && let Some(ty) = self.checked_target(checked, definition)
        {
            return Some(ty);
        }
        let target = self.resolve(file, i, depth)?;
        let file = &target.file;
        let Some(id) = target.id else {
            return Some(target);
        };
        let kind = file.index.kind(id);
        if matches!(kind, DeclarationKind::Struct | DeclarationKind::Enum) {
            return Some(target);
        }
        if kind == DeclarationKind::Local
            && let Some(checked) = self.checked_source(file)
            && let Some(definition) = checked.facts.binding_type_definition(&file.path, id)
            && let Some(ty) = self.checked_target(checked, definition)
        {
            return Some(ty);
        }
        // Incomplete edits, unchecked files and DSLX declarations can still
        // follow written types and initializer names.
        let resolved = file
            .index
            .names
            .name_for_token(id)
            .and_then(|decl| decl.written_type().or_else(|| decl.initializer_name()))
            .and_then(|name| self.receiver(file, name.name_token(), depth + 1))
            .filter(|t| t.id.is_some());
        if resolved.is_none() && kind == DeclarationKind::TypeAlias {
            Some(target)
        } else {
            resolved
        }
    }

    fn resolve(&mut self, file: &Arc<Source>, i: usize, depth: usize) -> Option<Target> {
        if depth >= MAX_LOOKUP_DEPTH {
            return None;
        }
        // A known conflict must not fall back to a guess.
        if let Some((checked, member)) = self.checked_member(file, i)
            && let Some(target) = self.checked_target(checked, member.definition.as_ref()?)
        {
            return Some(target);
        }
        let occurrence = file.index.names.name_for_token(i)?;
        match occurrence.binding()? {
            SourceBinding::DefinedHere(name) => Some(Target {
                file: file.clone(),
                id: Some(name.name_token()),
            }),
            SourceBinding::Imported { name, import } => {
                let resolver = self.resolver.as_ref()?;
                // Distinct import leaves may have the same spelling.
                let key = (file.path.clone(), name.name_token());
                let import = self
                    .imports
                    .entry(key)
                    .or_insert_with(|| {
                        self.workspace.settings.with_imports(
                            &self.workspace.folders,
                            &self.root,
                            |options| resolver.resolve(import, &self.root, options),
                        )
                    })
                    .clone()?;
                let path = std::path::absolute(&import.path).ok()?;
                let file = self.source(&path, None)?;
                let id = match &import.member {
                    Some(member) => Some(file.index.names.global(member)?.name_token()),
                    None => None,
                };
                Some(Target { file, id })
            }
            SourceBinding::MemberOf { receiver, method } => {
                let name = occurrence.text();
                let owner = self.receiver(file, receiver.name_token(), depth + 1)?;
                let names = &owner.file.index.names;
                let member = match owner.id {
                    None => names.global(name)?,
                    Some(id) => {
                        let ty = names.name_for_token(id)?;
                        if method {
                            ty.declared_method(name)?
                        } else {
                            ty.declared_member(name)?
                        }
                    }
                };
                let id = member.name_token();
                Some(Target {
                    file: owner.file,
                    id: Some(id),
                })
            }
        }
    }

    /// Import resolution and parsed sources are specific to a checking root.
    /// Only unchecked files in the same directory share a disk-only cache.
    fn select_root(&mut self, root: &PathBuf) {
        if self.root != *root
            && (self.root.parent() != root.parent()
                || self.workspace.sources.contains_key(&self.root)
                || self.workspace.sources.contains_key(root))
        {
            self.imports.clear();
            self.files.clear();
        }
        self.root.clone_from(root);
    }

    /// A public alias may expose fields or variants of a private type.
    /// Filter by spelling first, then require the same source and name token.
    fn references(
        &mut self,
        target: Target,
        include: bool,
        cancelled: impl Fn() -> bool,
    ) -> Vec<Location> {
        let Some(id) = target.id else {
            return Vec::new();
        };
        let name = target.file.index.word(id);
        let target_path = source_file_identity(&target.file.path);
        let mut paths = BTreeMap::from([(target_path.clone(), target.file.path.clone())]);
        let symbol = &target.file.index.locations().declarations[&id];
        let kind = target.file.index.kind(id);
        let cross_file =
            symbol.public || matches!(kind, DeclarationKind::Field | DeclarationKind::EnumMember);
        let mut contexts = BTreeMap::<_, Vec<_>>::new();
        // Even a private method can have a receiver whose type is known
        // only in an importing check. Keep those contexts file-local.
        if cross_file || kind == DeclarationKind::Method {
            let mut by_spelling = BTreeMap::<_, Vec<_>>::new();
            for (root, checked) in self.workspace.sources.iter() {
                if cancelled() {
                    return Vec::new();
                }
                by_spelling.entry(root).or_default().push(root);
                for import in checked.imports.keys() {
                    by_spelling.entry(import).or_default().push(root);
                }
            }
            // Resolve each spelling once. The workspace walk may visit a
            // symlink's target, but each check uses its own path for tokens.
            for (path, roots) in by_spelling {
                if cancelled() {
                    return Vec::new();
                }
                let identity = source_file_identity(path);
                if !cross_file && identity != target_path {
                    continue;
                }
                // A second open alias can have different unsaved text.
                // Keep the URI that supplied the declaration's ranges.
                if identity != target_path && self.workspace.sources.contains_key(path) {
                    paths.insert(identity.clone(), path.clone());
                }
                contexts
                    .entry(identity)
                    .or_default()
                    .extend(roots.into_iter().map(|root| (root, path)));
            }
        }
        if cross_file {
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
                        paths
                            .entry(source_file_identity(entry.path()))
                            .or_insert_with(|| entry.into_path());
                    }
                }
            }
        }
        let mut locations = Vec::new();
        let caller = self.root.clone();
        for (identity, path) in paths {
            if cancelled() {
                return Vec::new();
            }
            // Keep the selection in its original context. Every other file
            // has its own import search path, even when it isn't open.
            // Importers add interpretations; they must not replace that one.
            let defining_file = identity == target_path;
            let primary = if defining_file { &caller } else { &path };
            self.select_root(primary);
            let file = if defining_file {
                Arc::clone(&target.file)
            } else if let Some(file) = self.source(&path, Some(name)) {
                file
            } else {
                continue;
            };
            let Ok(uri) = Url::from_file_path(&path) else {
                continue;
            };
            // Identical text has the same original token IDs across parses.
            // Resolve each occurrence until one context finds the target.
            let mut candidates = file
                .index
                .names
                .occurrences(name)
                .map(|occurrence| occurrence.name_token())
                .filter(|&i| include || !defining_file || i != id)
                .map(|i| (i, false))
                .collect::<Vec<_>>();
            let workspace = self.workspace;
            // The checker keeps one spelling of a physical import. The
            // selection can reach it by another spelling in the same root.
            let primary_context = (primary, &file.path);
            let others = contexts
                .remove(&identity)
                .unwrap_or_default()
                .into_iter()
                .filter(|&context| context != primary_context)
                .filter_map(|(root, path)| {
                    Some((root, workspace.reference_source(root, path, file.text())?))
                });
            for (root, source) in std::iter::once((primary, Arc::clone(&file))).chain(others) {
                if cancelled() {
                    return Vec::new();
                }
                self.select_root(root);
                // A new, higher-priority import can detach an unchanged
                // file from a caller. Its own syntax remains usable.
                if (root, &source.path) != primary_context
                    && root != &source.path
                    && self.current_check().is_none()
                {
                    continue;
                }
                for (i, matched) in &mut candidates {
                    if !*matched
                        && let Some(found) = self.resolve(&source, *i, 0)
                        && found.id == Some(id)
                        && (found.file.path == target.file.path
                            || found.file.text() == target.file.text()
                                && source_file_identity(&found.file.path) == target_path)
                    {
                        *matched = true;
                    }
                }
                if candidates.iter().all(|&(_, matched)| matched) {
                    break;
                }
            }
            for (i, matched) in candidates {
                if matched {
                    locations.push(Location::new(uri.clone(), file.range(i..i + 1)));
                }
            }
        }
        locations
    }
}
