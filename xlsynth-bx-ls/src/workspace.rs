// SPDX-License-Identifier: Apache-2.0

//! Keep checked BX snapshots and their diagnostics current across buffer and
//! import changes. Reference workers share immutable snapshots, not reports.

mod navigation;
mod symbols;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use lsp_types::{
    Diagnostic, DiagnosticSeverity, DidChangeTextDocumentParams, InitializeParams, Position,
    PublishDiagnosticsParams, Range, TextDocumentItem, Url,
};
use serde::Deserialize;
use xlsynth_bx::{
    CheckedBindingSources, DiagnosticSeverity as BxSeverity, ImportOptions, SourceDiagnostic,
    analyze_source, source_file_identity,
};

/// Search paths supplied by the editor at initialization.
#[derive(Clone, Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct Settings {
    import_paths: Vec<PathBuf>,
    stdlib_path: Option<PathBuf>,
}

impl Settings {
    /// Resolve client settings identically for diagnostics and navigation.
    fn with_imports<T>(
        &self,
        folders: &[PathBuf],
        path: &Path,
        f: impl FnOnce(&ImportOptions<'_>) -> T,
    ) -> T {
        let base = folders
            .iter()
            .filter(|folder| path.starts_with(folder))
            .max_by_key(|folder| folder.components().count())
            .map(PathBuf::as_path)
            .or_else(|| path.parent())
            .unwrap_or(path);
        let paths = self
            .import_paths
            .iter()
            .map(|p| base.join(p))
            .collect::<Vec<_>>();
        let stdlib = self.stdlib_path.as_ref().map(|p| base.join(p));
        f(&ImportOptions {
            additional_search_paths: paths.iter().map(PathBuf::as_path).collect(),
            dslx_stdlib_path: stdlib.as_deref(),
        })
    }
}

/// The editor's URI and version for a buffer, and the diagnostics it
/// contributes.
struct Document {
    uri: Url,
    version: i32,
    dependencies: BTreeSet<PathBuf>,
    /// Syntax-only navigation can see imports that checking didn't reach.
    untracked_imports: bool,
    diagnostics: BTreeMap<PathBuf, Vec<Diagnostic>>,
}

/// Each checking root gets its own lazy navigation caches, even for a
/// library shared with another root.
type CheckedSources = CheckedBindingSources<symbols::SourceSnapshot>;

/// An import edit can change hints in an otherwise unchanged buffer.
#[derive(Default)]
pub(crate) struct Recheck {
    pub diagnostics: Vec<PublishDiagnosticsParams>,
    pub refresh_hints: bool,
}

/// Current editor-owned BX text and the last reports sent to the client.
#[derive(Default)]
pub(crate) struct Workspace {
    settings: Settings,
    folders: Vec<PathBuf>,
    texts: Arc<BTreeMap<PathBuf, String>>,
    sources: Arc<BTreeMap<PathBuf, Arc<CheckedSources>>>,
    documents: BTreeMap<PathBuf, Document>,
    published: BTreeMap<PathBuf, PublishDiagnosticsParams>,
    /// Files whose previous contributions were removed on document close.
    cleared: BTreeSet<PathBuf>,
}

impl Workspace {
    pub(crate) fn new(params: InitializeParams) -> Result<Self, serde_json::Error> {
        let settings = params
            .initialization_options
            .filter(|v| !v.is_null())
            .map(serde_json::from_value)
            .transpose()?
            .unwrap_or_default();
        let mut folders = params
            .workspace_folders
            .unwrap_or_default()
            .into_iter()
            .filter_map(|f| file_path(&f.uri))
            .collect::<Vec<_>>();
        // Editors without workspace-folder support can still supply a root URI.
        #[allow(deprecated)]
        if folders.is_empty()
            && let Some(path) = params.root_uri.as_ref().and_then(file_path)
        {
            folders.push(path);
        }
        Ok(Self {
            settings,
            folders,
            ..Self::default()
        })
    }

    /// Reference searches run off the request thread on the exact buffers
    /// visible when the request arrived. Diagnostics stay on the main thread.
    pub(crate) fn reference_snapshot(&self) -> Self {
        Self {
            settings: self.settings.clone(),
            folders: self.folders.clone(),
            texts: Arc::clone(&self.texts),
            sources: Arc::clone(&self.sources),
            ..Self::default()
        }
    }

    pub(crate) fn folders_changed(
        &mut self,
        event: lsp_types::WorkspaceFoldersChangeEvent,
    ) -> Vec<Url> {
        for removed in event.removed {
            if let Some(path) = file_path(&removed.uri) {
                self.folders.retain(|p| p != &path);
            }
        }
        self.folders
            .extend(event.added.iter().filter_map(|f| file_path(&f.uri)));
        self.documents.values().map(|doc| doc.uri.clone()).collect()
    }

    pub(crate) fn open(&mut self, item: TextDocumentItem) -> Vec<Url> {
        if item.language_id != "bx" {
            return Vec::new();
        }
        let Some(path) = file_path(&item.uri) else {
            return Vec::new();
        };
        Arc::make_mut(&mut self.texts).insert(path.clone(), item.text);
        if let Some(previous) = self.documents.insert(
            path,
            Document {
                uri: item.uri.clone(),
                version: item.version,
                dependencies: BTreeSet::new(),
                untracked_imports: false,
                diagnostics: BTreeMap::new(),
            },
        ) {
            self.cleared.extend(previous.diagnostics.into_keys());
        }
        vec![item.uri]
    }

    pub(crate) fn change(&mut self, params: DidChangeTextDocumentParams) -> Vec<Url> {
        let uri = params.text_document.uri;
        let Some(path) = file_path(&uri) else {
            return Vec::new();
        };
        let Some(doc) = self.documents.get_mut(&path) else {
            return Vec::new();
        };
        let Some(change) = params.content_changes.into_iter().last() else {
            return Vec::new();
        };
        if params.text_document.version <= doc.version || change.range.is_some() {
            return Vec::new();
        }
        doc.version = params.text_document.version;
        Arc::make_mut(&mut self.texts).insert(path, change.text);
        vec![uri]
    }

    pub(crate) fn close(&mut self, uri: &Url) -> Vec<Url> {
        if let Some(path) = file_path(uri) {
            if let Some(doc) = self.documents.remove(&path) {
                self.cleared.extend(doc.diagnostics.into_keys());
                self.cleared.insert(path.clone());
            }
            Arc::make_mut(&mut self.texts).remove(&path);
            Arc::make_mut(&mut self.sources).remove(&path);
        }
        vec![uri.clone()]
    }

    /// Recheck the edited roots and every open root which imported a changed
    /// file.
    pub(crate) fn recheck(&mut self, uris: &[Url], buffer_edit: bool) -> Recheck {
        let mut changed = BTreeSet::new();
        for path in uris.iter().filter_map(file_path) {
            changed.insert(source_file_identity(&path));
            changed.insert(path);
        }
        if changed.is_empty() {
            return Recheck::default();
        }
        let mut affected = std::mem::take(&mut self.cleared);
        let mut rechecked = BTreeSet::new();
        let mut refresh_hints = false;
        for (path, doc) in &mut self.documents {
            let direct = changed.contains(path);
            let import_changed = !doc.dependencies.is_disjoint(&changed);
            // Only an actual buffer edit makes the editor refresh its own
            // hints. A save or watcher batch can name an unchanged caller.
            if !(buffer_edit && direct) {
                refresh_hints |= import_changed
                    || doc.untracked_imports
                    || (direct && !doc.dependencies.is_empty());
            }
            if !direct && !import_changed {
                continue;
            }
            let checked = self.settings.with_imports(&self.folders, path, |options| {
                analyze_source(&self.texts[path], path, options, &self.texts)
            });
            doc.untracked_imports = checked.has_untracked_imports();
            let checked = checked.into_binding_sources_with(symbols::SourceSnapshot::new);
            affected.extend(doc.diagnostics.keys().cloned());
            doc.diagnostics =
                render_diagnostics(checked.diagnostics, &self.texts, &checked.sources);
            doc.dependencies = checked.dependencies;
            // Imported signatures can change the grammar of an unchanged root.
            Arc::make_mut(&mut self.sources).insert(path.clone(), Arc::new(checked.sources));
            affected.extend(doc.diagnostics.keys().cloned());
            affected.insert(path.clone());
            rechecked.insert(path.clone());
        }
        Recheck {
            diagnostics: self.publications(affected, &rechecked),
            refresh_hints,
        }
    }

    /// Publish changes to the affected files, retaining contributions from
    /// other open importers of the same source.
    fn publications(
        &mut self,
        affected: BTreeSet<PathBuf>,
        rechecked: &BTreeSet<PathBuf>,
    ) -> Vec<PublishDiagnosticsParams> {
        let mut updates = Vec::new();
        for path in affected {
            let open = self.documents.get(&path);
            let uri = open
                .map(|doc| doc.uri.clone())
                .or_else(|| self.published.get(&path).map(|report| report.uri.clone()))
                .or_else(|| Url::from_file_path(&path).ok());
            let Some(uri) = uri else {
                continue;
            };
            // Import lookup can fail early on an unknown name. Checking the
            // open document itself can point to the token that caused it.
            let has_local_error =
                open.and_then(|doc| doc.diagnostics.get(&path))
                    .is_some_and(|local| {
                        local
                            .iter()
                            .any(|d| d.severity == Some(DiagnosticSeverity::ERROR))
                    });
            let mut seen = BTreeSet::new();
            let diagnostics = self
                .documents
                .iter()
                .flat_map(|(root, doc)| {
                    let prefer_local = has_local_error && root != &path;
                    doc.diagnostics
                        .get(&path)
                        .into_iter()
                        .flatten()
                        .filter(move |d| {
                            !(prefer_local
                                && d.severity == Some(DiagnosticSeverity::ERROR)
                                && d.range == Range::default())
                        })
                })
                .filter(|d| {
                    seen.insert((d.range.start, d.range.end, d.severity, d.message.as_str()))
                })
                .cloned()
                .collect::<Vec<_>>();
            let report = PublishDiagnosticsParams::new(uri, diagnostics, open.map(|d| d.version));
            if open.is_none() && report.diagnostics.is_empty() {
                if self.published.remove(&path).is_some() {
                    updates.push(report);
                }
            } else if rechecked.contains(&path) || self.published.get(&path) != Some(&report) {
                self.published.insert(path, report.clone());
                updates.push(report);
            }
        }
        updates
    }
}

/// Convert each checked file's byte spans against the text used for this check.
/// Open roots retain these LSP diagnostics across edits to unrelated documents.
fn render_diagnostics(
    diagnostics: Vec<SourceDiagnostic>,
    texts: &BTreeMap<PathBuf, String>,
    sources: &CheckedSources,
) -> BTreeMap<PathBuf, Vec<Diagnostic>> {
    let mut by_file = BTreeMap::<PathBuf, Vec<SourceDiagnostic>>::new();
    for diagnostic in diagnostics {
        by_file
            .entry(diagnostic.file.clone())
            .or_default()
            .push(diagnostic);
    }
    by_file
        .into_iter()
        .map(|(file, diagnostics)| {
            let offsets: BTreeSet<_> = diagnostics
                .iter()
                .filter_map(|d| d.span)
                .flat_map(|span| [span.start, span.end])
                .collect();
            let text = sources
                .imports
                .get(&file)
                .map(|import| import.text.as_str())
                .or_else(|| texts.get(&file).map(String::as_str))
                .unwrap_or_default();
            let mut position = position_reader(text);
            let positions: BTreeMap<_, _> = offsets
                .into_iter()
                .map(|offset| (offset, position(offset)))
                .collect();
            let rendered = diagnostics
                .into_iter()
                .map(|d| {
                    let range = d
                        .span
                        .map(|span| Range::new(positions[&span.start], positions[&span.end]))
                        .unwrap_or_default();
                    Diagnostic {
                        range,
                        severity: Some(match d.severity {
                            BxSeverity::Error => DiagnosticSeverity::ERROR,
                            BxSeverity::Warning => DiagnosticSeverity::WARNING,
                        }),
                        source: Some("bx".into()),
                        message: d.message,
                        ..Diagnostic::default()
                    }
                })
                .collect();
            (file, rendered)
        })
        .collect()
}

/// Keep the editor's spelling so relative imports start at the opened file.
fn file_path(uri: &Url) -> Option<PathBuf> {
    if uri.scheme() == "file" {
        uri.to_file_path().ok()
    } else {
        None
    }
}

/// Convert sorted byte offsets to LSP UTF-16 positions in one pass over the
/// text.
fn position_reader(text: &str) -> impl FnMut(usize) -> Position + '_ {
    let mut characters = text.char_indices().peekable();
    let mut position = Position::default();
    let mut after_cr = false;
    move |offset| {
        while let Some((_, c)) = characters.next_if(|&(i, c)| i + c.len_utf8() <= offset) {
            match c {
                '\n' if after_cr => { /* CRLF already advanced the line. */ }
                '\r' | '\n' => {
                    position.line += 1;
                    position.character = 0;
                }
                _ => position.character += c.len_utf16() as u32,
            }
            after_cr = c == '\r';
        }
        position
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::error::Error;
    use std::fs;

    use lsp_types::{Position, Range, TextDocumentItem, Url};
    use tempfile::tempdir;
    use xlsynth_bx::{ImportOptions, analyze_source};

    use super::symbols::SourceSnapshot;
    use super::{Workspace, file_path, render_diagnostics};

    #[test]
    fn type_errors_do_not_refresh_hints_on_unrelated_edits() -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        let folder = Url::from_directory_path(dir.path()).unwrap();
        fs::write(dir.path().join("lib.bx"), "pub fn id(x: u8) -> u8 { x }")?;
        let mut workspace = Workspace::default();
        let opened = workspace.open(TextDocumentItem::new(
            folder.join("broken.bx")?,
            "bx".into(),
            1,
            "use lib; fn g() -> bool { lib::id(u8:1) }".into(),
        ));
        let result = workspace.recheck(&opened, true);
        assert_eq!(result.diagnostics[0].diagnostics.len(), 1);
        let unrelated = workspace.recheck(&[folder.join("other.bx")?], true);
        assert!(!unrelated.refresh_hints);
        let imported = workspace.recheck(&[folder.join("lib.bx")?], true);
        assert!(imported.refresh_hints);
        Ok(())
    }

    #[test]
    fn imported_diagnostic_ranges_use_the_checked_revision() -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        let root = dir.path().join("root.bx");
        let library = dir.path().join("library.bx");
        let texts = BTreeMap::from([(root.clone(), "use library;".to_owned())]);
        for (text, start, end) in [
            ("pub fn f() -> u8 { // 🧪\r\n    true\n}", 4, 8),
            ("// heading\r\n/* 🧪 */ €", 9, 10),
        ] {
            fs::write(&library, text)?;
            let analysis = analyze_source(&texts[&root], &root, &ImportOptions::default(), &texts);
            // The file can change between analysis and publication, even
            // when lexing failed before there was a parse to navigate.
            fs::write(&library, "")?;
            let checked = analysis.into_binding_sources_with(SourceSnapshot::new);
            let reports = render_diagnostics(checked.diagnostics, &texts, &checked.sources);
            let [error] = reports[&library].as_slice() else {
                panic!("expected one imported diagnostic: {reports:?}");
            };
            assert_eq!(
                error.range,
                Range::new(Position::new(1, start), Position::new(1, end))
            );
        }
        Ok(())
    }

    #[test]
    fn virtual_revisions_do_not_own_disk_buffers() {
        let revision = Url::parse("git:/workspace/lib.bx?ref=HEAD").unwrap();
        assert_eq!(file_path(&revision), None);
    }
}
