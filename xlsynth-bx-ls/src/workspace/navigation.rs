// SPDX-License-Identifier: Apache-2.0

//! Resolve each occurrence to a declaration in the current editor snapshot.
//! Disk sources are cached for one request, so a subsequent request sees edits.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use lsp_server::{ErrorCode, Request, Response};
use lsp_types::{
    DocumentSymbolParams, Location, Range, ReferenceParams, SymbolKind, TextDocumentPositionParams,
    Url,
};
use serde_json::{Value, json};
use walkdir::WalkDir;
use xlsynth_bx::editor_index;

use super::symbols::Source;
use super::{Workspace, file_path};

/// A module target has no name token in its own file.
struct Target {
    file: Rc<Source>,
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
    files: BTreeMap<PathBuf, Rc<Source>>,
}

impl Workspace {
    pub(crate) fn navigation(&self, request: Request) -> Response {
        let mut lookup = Lookup {
            workspace: self,
            files: BTreeMap::new(),
        };
        let method = request.method.as_str();
        let result = match method {
            "textDocument/documentSymbol" => {
                serde_json::from_value::<DocumentSymbolParams>(request.params)
                    .map(|p| lookup.open(&p.text_document.uri).map(|file| symbols(&file)))
            }
            "textDocument/references" => serde_json::from_value::<ReferenceParams>(request.params)
                .map(|p| {
                    lookup.query(
                        method,
                        p.text_document_position,
                        p.context.include_declaration,
                    )
                }),
            "textDocument/definition" | "textDocument/typeDefinition" | "textDocument/hover" => {
                serde_json::from_value::<TextDocumentPositionParams>(request.params)
                    .map(|p| lookup.query(method, p, false))
            }
            _ => {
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
    fn open(&mut self, uri: &Url) -> Option<Rc<Source>> {
        let path = file_path(uri)?;
        self.workspace.texts.get(&path)?;
        self.source(&path, None)
    }

    fn source(&mut self, path: &Path, contains: Option<&str>) -> Option<Rc<Source>> {
        if let Some(file) = self.files.get(path) {
            return Some(file.clone());
        }
        let text = match self.workspace.texts.get(path) {
            Some(text) => text.clone(),
            None => fs::read_to_string(path).ok()?,
        };
        if contains.is_some_and(|name| !text.contains(name)) {
            return None;
        }
        let index = self
            .workspace
            .settings
            .with_imports(&self.workspace.folders, path, |options| {
                editor_index(&text, path, options, &self.workspace.texts)
            })
            .ok()?;
        let source = Rc::new(Source::new(path.to_owned(), text, index));
        self.files.insert(path.to_owned(), source.clone());
        Some(source)
    }

    fn query(
        &mut self,
        method: &str,
        p: TextDocumentPositionParams,
        include: bool,
    ) -> Option<Value> {
        let file = self.open(&p.text_document.uri)?;
        let i = file.at(p.position)?;
        let target = self.resolve(&file, i, 0)?;
        match method {
            "textDocument/definition" => Some(json!(target.location()?)),
            "textDocument/typeDefinition" => Some(json!(self.ty(target, 0)?.location()?)),
            "textDocument/references" => Some(json!(self.references(target, include))),
            "textDocument/hover" => {
                let content = target.file.hover(target.id?)?;
                Some(json!({
                    "contents":{"kind":"markdown","value":content},
                    "range":file.range(i..i+1)
                }))
            }
            _ => None,
        }
    }

    /// Follow named types, return types, aliases and simple field projections.
    fn ty(&mut self, target: Target, depth: usize) -> Option<Target> {
        if depth >= MAX_LOOKUP_DEPTH {
            return None;
        }
        let file = &target.file;
        let sym = file.symbols.get(&target.id?)?;
        if matches!(sym.kind, SymbolKind::STRUCT | SymbolKind::ENUM) {
            return Some(target);
        }
        let mut i = sym.ty?;
        while matches!(file.word(i + 1), "::" | ".") {
            i += 2;
        }
        let resolved = self
            .resolve(file, i, depth + 1)
            .and_then(|t| self.ty(t, depth + 1));
        if resolved.is_none() && sym.kind == SymbolKind::CLASS {
            Some(target)
        } else {
            resolved
        }
    }

    fn resolve(&mut self, file: &Rc<Source>, i: usize, depth: usize) -> Option<Target> {
        if depth >= MAX_LOOKUP_DEPTH || i >= file.tokens.len() {
            return None;
        }
        let here = |id| {
            Some(Target {
                file: file.clone(),
                id: Some(id),
            })
        };
        if file.symbols.contains_key(&i) {
            return here(i);
        }
        let name = file.word(i);
        if file.use_leaves.contains(&i) {
            return self.import(file, name);
        }
        let prev = i.checked_sub(1).map(|j| file.word(j)).unwrap_or("");
        if matches!(prev, "." | "::") {
            let mut receiver = i.checked_sub(2)?;
            if file.word(receiver) == ")" {
                receiver = file.pairs.get(&receiver)?.checked_sub(1)?;
            }
            let owner = self.resolve(file, receiver, depth + 1)?;
            if owner.id.is_none() {
                let id = *owner.file.globals.get(name)?;
                return Some(Target {
                    file: owner.file,
                    id: Some(id),
                });
            }
            return self.field(owner, name, depth + 1);
        }
        if file.word(i + 1) == ":" && matches!(prev, "{" | ",") {
            let mut brace = i.checked_sub(1)?;
            while file.word(brace) != "{" {
                brace = file
                    .pairs
                    .get(&brace)
                    .copied()
                    .unwrap_or(brace)
                    .min(brace)
                    .checked_sub(1)?;
            }
            let owner = self.resolve(file, brace.checked_sub(1)?, depth + 1)?;
            return self.field(owner, name, depth + 1);
        }
        if let Some(id) = file.local(i).or_else(|| file.globals.get(name).copied()) {
            return here(id);
        }
        self.import(file, name)
    }

    fn import(&mut self, file: &Source, name: &str) -> Option<Target> {
        let import = file.imports.get(name)?;
        let path = std::path::absolute(&import.path).ok()?;
        let source = self.source(&path, None)?;
        let id = match &import.member {
            Some(member) => Some(*source.globals.get(member)?),
            None => None,
        };
        Some(Target { file: source, id })
    }

    fn field(&mut self, owner: Target, name: &str, depth: usize) -> Option<Target> {
        let ty = self.ty(owner, depth)?;
        let id = ty.file.member(ty.id?, name)?;
        Some(Target {
            file: ty.file,
            id: Some(id),
        })
    }

    /// Only exported declarations can have references in unopened files.
    /// Filter by spelling first, then require the same source and name token.
    fn references(&mut self, target: Target, include: bool) -> Vec<Location> {
        let Some(id) = target.id else {
            return Vec::new();
        };
        let name = target.file.word(id);
        let mut paths = BTreeSet::from([target.file.path.clone()]);
        if target.file.symbols[&id].public {
            paths.extend(self.workspace.texts.keys().cloned());
            for folder in &self.workspace.folders {
                let entries = WalkDir::new(folder).into_iter().filter_entry(|entry| {
                    let name = entry.file_name().to_string_lossy();
                    entry.depth() == 0
                        || !name.starts_with('.')
                            && !matches!(name.as_ref(), "target" | "node_modules")
                });
                for entry in entries.flatten() {
                    if entry.file_type().is_file()
                        && entry.path().extension().is_some_and(|e| e == "bx")
                    {
                        paths.insert(entry.into_path());
                    }
                }
            }
        }
        let mut locations = Vec::new();
        for path in paths {
            let Some(file) = self.source(&path, Some(name)) else {
                continue;
            };
            let Ok(uri) = Url::from_file_path(&path) else {
                continue;
            };
            for i in 0..file.tokens.len() {
                if file.word(i) != name || !include && path == target.file.path && i == id {
                    continue;
                }
                if let Some(found) = self.resolve(&file, i, 0)
                    && found.file.path == target.file.path
                    && found.id == Some(id)
                {
                    locations.push(Location::new(uri.clone(), file.range(i..i + 1)));
                }
            }
        }
        locations
    }
}

/// Declaration ranges include bodies. Selection ranges cover only names.
fn symbols(file: &Source) -> Value {
    let entry = |id: usize| {
        let def = &file.symbols[&id];
        json!({"name":file.word(id),"kind":def.kind,"range":file.range(def.extent.clone()),
             "selectionRange":file.range(id..id+1)})
    };
    let mut symbols = Vec::new();
    for (&id, def) in &file.symbols {
        if def.parent.is_some() || def.kind == SymbolKind::VARIABLE {
            continue;
        }
        let mut symbol = entry(id);
        let children: Vec<_> = file
            .symbols
            .range(def.extent.clone())
            .filter(|(_, child)| child.parent == Some(id))
            .map(|(&i, _)| entry(i))
            .collect();
        if !children.is_empty() {
            symbol["children"] = Value::Array(children);
        }
        symbols.push(symbol);
    }
    Value::Array(symbols)
}
