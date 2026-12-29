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
use xlsynth_bx::{EditorImport, EditorResolver, editor_file_identity};

use super::index::{DeclarationKind, EditorBinding};
use super::symbols::Source;
use super::{Workspace, file_path};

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
    resolver: Option<EditorResolver<'a>>,
    imports: BTreeMap<(PathBuf, String), Option<EditorImport>>,
    files: BTreeMap<PathBuf, Arc<Source>>,
    /// Validate disk imports at most once per checked root in this request.
    current: BTreeMap<&'a Path, bool>,
}

impl Workspace {
    /// Reuse token IDs only with a parse of the same text in the other root.
    fn reference_source(&self, root: &Path, file: &Source) -> Option<Arc<Source>> {
        let checked = self.sources.get(root)?;
        let (text, syntax) = if root == file.path {
            (self.texts.get(root)?, &checked.root)
        } else {
            let (text, syntax) = checked.imports.get(&file.path)?;
            (text, syntax)
        };
        if *text != file.text {
            return None;
        }
        syntax.source(&file.path, text)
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
                let (target, _) = lookup.selection(p)?;
                Some(json!(lookup.ty(target, 0)?.location()?))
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

impl Lookup<'_> {
    fn open(&mut self, uri: &Url) -> Option<Arc<Source>> {
        let path = file_path(uri)?;
        self.workspace.texts.get(&path)?;
        self.root.clone_from(&path);
        self.source(&path, None)
    }

    fn selection(&mut self, p: TextDocumentPositionParams) -> Option<(Target, Range)> {
        let file = self.open(&p.text_document.uri)?;
        let i = file.at(p.position)?;
        let (root, _) = self.workspace.texts.get_key_value(&file.path)?;
        self.resolver = EditorResolver::new(root, &self.workspace.texts);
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

    /// Both tokens must belong to the check that supplied the binding type.
    /// In particular, `source` may have fallen back to a newer disk parse.
    fn checked_type(&mut self, file: &Arc<Source>, id: usize) -> Option<Target> {
        let (root, checked) = self.workspace.sources.get_key_value(&self.root)?;
        if !checked.contains(file) {
            return None;
        }
        let ty = checked.binding_types.get(&file.path, id)?;
        let definition = checked.binding_types.definition(ty)?;
        if !*self
            .current
            .entry(root)
            .or_insert_with(|| checked.disk_inputs.metadata_matches())
        {
            return None;
        }
        let file = self.source(&definition.file, None)?;
        checked.contains(&file).then_some(Target {
            file,
            id: Some(definition.name_token),
        })
    }

    /// Prefer the checked type of a let. Written types and initializer names
    /// still work for incomplete edits, unchecked files and DSLX declarations.
    fn ty(&mut self, target: Target, depth: usize) -> Option<Target> {
        if depth >= MAX_LOOKUP_DEPTH {
            return None;
        }
        let file = &target.file;
        let id = target.id?;
        let kind = file.index.kind(id);
        if matches!(kind, DeclarationKind::Struct | DeclarationKind::Enum) {
            return Some(target);
        }
        if kind == DeclarationKind::Local
            && let Some(ty) = self.checked_type(file, id)
        {
            return Some(ty);
        }
        let resolved = file
            .type_name(id)
            .and_then(|i| self.resolve(file, i, depth + 1))
            .and_then(|t| self.ty(t, depth + 1));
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
        match file.binding(i)? {
            EditorBinding::DefinedHere(id) => Some(Target {
                file: file.clone(),
                id: Some(id),
            }),
            EditorBinding::Imported { name, import } => {
                let resolver = self.resolver.as_ref()?;
                // Two aliased imports may have identical final path tokens.
                let key = (file.path.clone(), name.to_owned());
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
                    Some(member) => Some(*file.index.globals.get(member)?),
                    None => None,
                };
                Some(Target { file, id })
            }
            EditorBinding::MemberOf { receiver, method } => {
                let name = file.word(i);
                let owner = self.resolve(file, receiver, depth + 1)?;
                let (file, id) = if owner.id.is_none() {
                    let id = *owner.file.index.globals.get(name)?;
                    (owner.file, id)
                } else {
                    let ty = self.ty(owner, depth + 1)?;
                    let id = ty.file.index.member(ty.id?, name, method)?;
                    (ty.file, id)
                };
                Some(Target { file, id: Some(id) })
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
        let name = target.file.word(id);
        let target_path = editor_file_identity(&target.file.path);
        let mut paths = BTreeMap::from([(target_path.clone(), target.file.path.clone())]);
        let mut importers = BTreeMap::<_, Vec<_>>::new();
        let symbol = &target.file.index.locations.declarations[&id];
        if symbol.public
            || matches!(
                target.file.index.kind(id),
                DeclarationKind::Field | DeclarationKind::EnumMember
            )
        {
            for (path, checked) in self.workspace.sources.iter() {
                if cancelled() {
                    return Vec::new();
                }
                paths.insert(editor_file_identity(path), path.clone());
                // Unrelated roots must not displace a disk file's standalone
                // lookup. The selection root already resolved the target, and
                // DSLX declarations aren't listed in the BX import map.
                if path != &self.root
                    && target.file.path.extension().is_some_and(|e| e == "bx")
                    && path != &target.file.path
                    && !checked.imports.contains_key(&target.file.path)
                {
                    continue;
                }
                for import in checked.imports.keys() {
                    if checked.binding_types.has_bindings_in(import) {
                        importers.entry(import).or_default().push(path);
                    }
                }
            }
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
                            .entry(editor_file_identity(entry.path()))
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
            // Read the candidate once. Prefer the selection or an open
            // buffer's own parse; reuse an importing parse for disk files.
            let defining_file = identity == target_path;
            let mut roots = importers.remove(&path).unwrap_or_default();
            if self.workspace.sources.contains_key(&path) {
                roots.push(&path);
            }
            let primary = if defining_file {
                &caller
            } else {
                roots.pop().unwrap_or(&path)
            };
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
                .occurrences(name)
                .filter(|&i| include || !defining_file || i != id)
                .map(|i| (i, false))
                .collect::<Vec<_>>();
            let workspace = self.workspace;
            let others = roots
                .into_iter()
                .filter(|&root| root != primary)
                .filter_map(|root| Some((root, workspace.reference_source(root, &file)?)));
            for (root, source) in std::iter::once((primary, Arc::clone(&file))).chain(others) {
                if cancelled() {
                    return Vec::new();
                }
                self.select_root(root);
                for (i, matched) in &mut candidates {
                    if !*matched
                        && let Some(found) = self.resolve(&source, *i, 0)
                        && found.id == Some(id)
                        && (found.file.path == target.file.path
                            || editor_file_identity(&found.file.path) == target_path)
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
