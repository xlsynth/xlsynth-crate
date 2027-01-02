// SPDX-License-Identifier: Apache-2.0

//! Classify BX use leaves before handing DSLX imports to the native frontend.

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::ImportOptions;
use crate::ast::UsePath;
use crate::import_structs::DslxSourceLoader;
use crate::parser::{MAX_SYNTAX_DEPTH, is_use_identifier};

/// A BX file selected for a module or a member import.
pub(super) struct BxUse {
    pub subject: String,
    pub path: PathBuf,
    pub member: Option<String>,
}

/// Physical source selected for an import before native DSLX linking.
pub(super) enum ResolvedUse {
    Bx(BxUse),
    Dslx {
        path: PathBuf,
        member: Option<String>,
    },
}

/// File lookup decisions shared by all BX modules in one compilation.
pub(super) struct UseLookup<'a> {
    pub(super) native: DslxSourceLoader<'a>,
    bx_files: BTreeMap<String, Option<PathBuf>>,
}

/// Check a programmatically constructed use path before treating its names as
/// filesystem components or interpolating them into a DSLX import.
pub(crate) fn validate_use_path(path: &UsePath) -> Result<(), String> {
    if path.components.is_empty() {
        return Err("empty DSLX use path".into());
    }
    if path.components.len() > MAX_SYNTAX_DEPTH {
        return Err(format!(
            "DSLX use path exceeds {MAX_SYNTAX_DEPTH} components"
        ));
    }
    let valid = |name: &str| name != "_" && is_use_identifier(name);
    if !path.components.iter().all(|name| valid(name)) {
        return Err(format!("invalid DSLX use path {:?}", path.components));
    }
    if let Some(alias) = &path.alias
        && !valid(alias)
    {
        return Err(format!("invalid use alias '{alias}'"));
    }
    Ok(())
}

impl<'a> UseLookup<'a> {
    pub(super) fn new(options: &'a ImportOptions<'a>) -> Self {
        let stdlib = options
            .dslx_stdlib_path
            .unwrap_or(xlsynth::default_dslx_stdlib_path());
        Self {
            native: DslxSourceLoader::new(stdlib, &options.additional_search_paths),
            bx_files: BTreeMap::new(),
        }
    }

    /// Prefer a full module to a member of its parent, matching DSLX use
    /// semantics. For each subject, an existing DSLX source takes precedence.
    pub(super) fn resolve(&mut self, path: &UsePath) -> Result<Option<ResolvedUse>, String> {
        validate_use_path(path)?;
        let (leaf, parent) = path.components.split_last().expect("validated use path");
        for (components, member) in [(path.components.as_slice(), None), (parent, Some(leaf))] {
            if components.is_empty() {
                continue;
            }
            let subject = components.join(".");
            if let Some(file) = self.native.dslx_file(&subject) {
                return Ok(Some(ResolvedUse::Dslx {
                    path: file.to_owned(),
                    member: member.cloned(),
                }));
            }
            if let Some(path) = self
                .bx_files
                .entry(subject.clone())
                .or_insert_with(|| self.native.bx_file(&subject))
            {
                return Ok(Some(ResolvedUse::Bx(BxUse {
                    subject,
                    path: path.clone(),
                    member: member.cloned(),
                })));
            }
            // An aliased import cannot fall back to a member of the parent.
            if let Some(alias) = &path.alias {
                return Err(format!(
                    "could not resolve module '{}' for alias '{alias}': only modules can be aliased",
                    path.components.join("::")
                ));
            }
        }
        // The native import pass diagnoses a missing source after the checker
        // has validated conflicting declarations in the importing file.
        Ok(None)
    }
}
