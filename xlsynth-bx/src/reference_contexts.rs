// SPDX-License-Identifier: Apache-2.0

//! Associate files in a reference search with the checks that can interpret
//! them. A caller can specialize a generic body without changing which files
//! the client wants to search.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::{DefinitionTarget, ReferenceScope, SourceFile, source_file_identity};

/// A file's path and the root used to resolve its imports.
/// A standalone file is its own root, even without a prior check.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct ReferenceContext<'a> {
    pub path: &'a Path,
    pub root: &'a Path,
}

impl ReferenceContext<'_> {
    /// Reusing a check of an imported file depends on membership in the
    /// root's import graph. A file's own syntax does not.
    pub fn is_import(&self) -> bool {
        self.path != self.root
    }
}

/// The primary revision supplies the ranges for this file's matches.
/// Additional checks can identify uses that its own syntax cannot resolve.
pub struct ReferenceFile<'a> {
    pub primary: ReferenceContext<'a>,
    /// Use the original [`DefinitionTarget::file`] for the defining file.
    pub is_definition: bool,
    checks: Option<&'a BTreeSet<ReferenceContext<'a>>>,
}

impl<'a> ReferenceFile<'a> {
    /// Skip only the exact primary pair. Even the selecting root may have
    /// checked the same file under another spelling.
    pub fn additional(&self) -> impl Iterator<Item = ReferenceContext<'a>> + '_ {
        self.checks
            .into_iter()
            .flatten()
            .copied()
            .filter(|context| *context != self.primary)
    }
}

/// Files to search and checks to consult for one target. Registering a
/// check does not make every library it imports a search candidate.
pub struct ReferenceContexts<'a> {
    scope: ReferenceScope,
    selection_root: &'a Path,
    definition: PathBuf,
    files: BTreeMap<PathBuf, PathBuf>,
    // Resolve each checked spelling once, even when many roots import it.
    identities: BTreeMap<&'a Path, PathBuf>,
    checks: BTreeMap<PathBuf, BTreeSet<ReferenceContext<'a>>>,
}

impl<F: SourceFile> DefinitionTarget<F> {
    /// Start with the defining file in the root that resolved the selection.
    /// A module has no declared name to search for.
    pub fn reference_contexts<'a>(
        &'a self,
        selection_root: &'a Path,
    ) -> Option<ReferenceContexts<'a>> {
        let scope = self.reference_scope()?;
        let path = self.file().path();
        let definition = source_file_identity(path);
        Some(ReferenceContexts {
            scope,
            selection_root,
            files: BTreeMap::from([(definition.clone(), path.to_owned())]),
            identities: BTreeMap::from([(path, definition.clone())]),
            definition,
            checks: BTreeMap::new(),
        })
    }
}

impl<'a> ReferenceContexts<'a> {
    /// Private methods can need a caller's specialization even when all
    /// uses are confined to the defining file.
    pub fn needs_callers(&self) -> bool {
        self.scope != ReferenceScope::FileLocal
    }

    /// Whether to look for uses outside the defining file.
    pub fn searches_other_files(&self) -> bool {
        self.scope == ReferenceScope::CrossFile
    }

    /// Register a check's root and the paths of its imported BX parses.
    /// The caller still decides whether a check is current before using it.
    pub fn add_check(&mut self, root: &'a Path, imports: impl IntoIterator<Item = &'a Path>) {
        if !self.needs_callers() {
            return;
        }
        let cross_file = self.searches_other_files();
        for path in std::iter::once(root).chain(imports) {
            let identity = self
                .identities
                .entry(path)
                .or_insert_with(|| source_file_identity(path));
            if cross_file || *identity == self.definition {
                self.checks
                    .entry(identity.clone())
                    .or_default()
                    .insert(ReferenceContext { path, root });
            }
        }
    }

    /// Supply candidate paths in preference order. Keep the first spelling
    /// of each physical file, including the original selection's spelling.
    pub fn add_file(&mut self, path: PathBuf) {
        if self.searches_other_files() {
            let identity = self
                .identities
                .get(path.as_path())
                .cloned()
                .unwrap_or_else(|| source_file_identity(&path));
            self.files.entry(identity).or_insert(path);
        }
    }

    /// Visit each file once in identity order. Other than the selected
    /// definition, each file starts in its own import search context.
    pub fn files(&self) -> impl Iterator<Item = ReferenceFile<'_>> {
        self.files.iter().map(|(identity, path)| {
            let is_definition = *identity == self.definition;
            let root = if is_definition {
                self.selection_root
            } else {
                path
            };
            ReferenceFile {
                primary: ReferenceContext { path, root },
                is_definition,
                checks: self.checks.get(identity),
            }
        })
    }
}
