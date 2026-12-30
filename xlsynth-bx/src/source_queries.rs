// SPDX-License-Identifier: Apache-2.0

//! Follow names to definitions within one checking root. The caller supplies
//! immutable files and validates snapshots; BX decides which source links or
//! checked facts to follow.

use std::path::Path;
use std::sync::Arc;

use crate::{
    ImportSpec, MemberSelection, NameRef, ResolvedImport, SemanticFacts, SourceBinding,
    SourceBindings, SourceDefinition,
};

/// One immutable parse, with the path used to look up its semantic facts.
pub trait SourceFile {
    fn path(&self) -> &Path;
    fn bindings(&self) -> &SourceBindings;
}

/// Supply source snapshots in the context of a single root. A provider may
/// cache files and import lookups for the duration of a query or search.
pub trait SourceProvider {
    type File: SourceFile;

    /// Load the current snapshot, not necessarily the last checked one.
    fn load(&mut self, path: &Path) -> Option<Arc<Self::File>>;

    /// Resolve an import using the root's search paths, e.g. with
    /// [`crate::SourceResolver::resolve`]. The local binding identifies the
    /// particular import leaf, including an alias if one was written.
    fn resolve_import(
        &mut self,
        file: &Self::File,
        binding: NameRef<'_>,
        import: &ImportSpec,
    ) -> Option<ResolvedImport>;

    /// Does this exact snapshot belong to the supplied check, and are its
    /// inputs still current? Not called for syntax-only queries.
    fn is_current(&mut self, file: &Arc<Self::File>) -> bool;
}

/// A declaration or a whole module. Keep the parse alive with the token
/// so a caller can never interpret it against a different file revision.
pub struct DefinitionTarget<F> {
    file: Arc<F>,
    token: Option<usize>,
}

impl<F: SourceFile> DefinitionTarget<F> {
    pub fn file(&self) -> &Arc<F> {
        &self.file
    }

    /// The declared name, or `None` for an import of a module itself.
    pub fn name(&self) -> Option<NameRef<'_>> {
        self.file.bindings().name_for_token(self.token?)
    }
}

/// Resolve names using the facts of one analysis, or just the parsed
/// sources when checking failed or the files have not been checked.
pub struct SourceQueries<'a, P> {
    provider: &'a mut P,
    facts: Option<&'a SemanticFacts>,
}

// Bound cyclic aliases and self-referential bindings in unfinished sources.
const MAX_LOOKUP_DEPTH: usize = 48;

impl<'a, P: SourceProvider> SourceQueries<'a, P> {
    /// Supply facts from the same check that `provider` validates in
    /// [`SourceProvider::is_current`], or `None` for syntax-only queries.
    pub fn new(provider: &'a mut P, facts: Option<&'a SemanticFacts>) -> Self {
        Self { provider, facts }
    }

    /// Resolve a name from this file's parse to its declaration or module.
    /// Conflicting checked member declarations yield no target, even when
    /// their result types agree.
    pub fn definition_at(
        &mut self,
        file: &Arc<P::File>,
        name: NameRef<'_>,
    ) -> Option<DefinitionTarget<P::File>> {
        if !name.belongs_to(file.bindings()) {
            return None;
        }
        self.resolve(file, name, 0)
    }

    /// Find the type declaration at this use, following aliases when possible.
    /// Conflicting checked member types yield no target, even when the
    /// declaration is unambiguous.
    /// A module may own a member but is not itself a type.
    pub fn type_definition_at(
        &mut self,
        file: &Arc<P::File>,
        name: NameRef<'_>,
    ) -> Option<DefinitionTarget<P::File>> {
        if !name.belongs_to(file.bindings()) {
            return None;
        }
        self.receiver(file, name, 0).filter(|t| t.token.is_some())
    }

    /// Probe the facts first so unrelated names don't trigger disk validation.
    fn checked_member(
        &mut self,
        file: &Arc<P::File>,
        name: NameRef<'_>,
    ) -> Option<&'a MemberSelection> {
        let member = self.facts?.member_at(file.path(), name.name_token())?;
        self.provider.is_current(file).then_some(member)
    }

    /// The destination must belong to the same check as the use site.
    fn checked_target(
        &mut self,
        definition: &SourceDefinition,
    ) -> Option<DefinitionTarget<P::File>> {
        let file = self.provider.load(&definition.file)?;
        self.provider.is_current(&file).then_some(DefinitionTarget {
            file,
            token: Some(definition.name_token),
        })
    }

    /// A checked selection can have a concrete result even if different
    /// specializations selected different declarations. Consult it first.
    fn receiver(
        &mut self,
        file: &Arc<P::File>,
        name: NameRef<'_>,
        depth: usize,
    ) -> Option<DefinitionTarget<P::File>> {
        if depth >= MAX_LOOKUP_DEPTH {
            return None;
        }
        if let Some(member) = self.checked_member(file, name)
            && let Some(definition) = self.facts?.type_definition(member.ty.as_ref()?)
            && let Some(ty) = self.checked_target(definition)
        {
            return Some(ty);
        }
        let target = self.resolve(file, name, depth)?;
        let Some(decl) = target.name() else {
            return Some(target);
        };
        let keyword = decl.declaration_keyword();
        if matches!(keyword, Some("struct" | "enum")) {
            return Some(target);
        }
        if let Some(facts) = self.facts
            && let Some(definition) =
                facts.binding_type_definition(target.file.path(), decl.name_token())
            && self.provider.is_current(&target.file)
            && let Some(ty) = self.checked_target(definition)
        {
            return Some(ty);
        }
        // Written types and simple initializers also work for imported DSLX
        // declarations and partial sources. Preserve an alias to a primitive.
        let resolved = decl
            .written_type()
            .or_else(|| decl.initializer_name())
            .and_then(|name| self.receiver(&target.file, name, depth + 1))
            .filter(|t| t.token.is_some());
        if resolved.is_none() && keyword == Some("type") {
            Some(target)
        } else {
            resolved
        }
    }

    /// A checked conflict is not an invitation to guess from the syntax.
    /// With no current selection, follow the file-local binding instead.
    fn resolve(
        &mut self,
        file: &Arc<P::File>,
        name: NameRef<'_>,
        depth: usize,
    ) -> Option<DefinitionTarget<P::File>> {
        if depth >= MAX_LOOKUP_DEPTH {
            return None;
        }
        if let Some(member) = self.checked_member(file, name)
            && let Some(target) = self.checked_target(member.definition.as_ref()?)
        {
            return Some(target);
        }
        match name.binding()? {
            SourceBinding::DefinedHere(decl) => Some(DefinitionTarget {
                file: Arc::clone(file),
                token: Some(decl.name_token()),
            }),
            SourceBinding::Imported { name, import } => {
                let resolved = self.provider.resolve_import(file, name, import)?;
                let file = self.provider.load(&resolved.path)?;
                let token = match resolved.member {
                    Some(member) => Some(file.bindings().global(&member)?.name_token()),
                    None => None,
                };
                Some(DefinitionTarget { file, token })
            }
            SourceBinding::MemberOf { receiver, method } => {
                let owner = self.receiver(file, receiver, depth + 1)?;
                let member = match owner.name() {
                    None => owner.file.bindings().global(name.text()),
                    Some(ty) if method => ty.declared_method(name.text()),
                    Some(ty) => ty.declared_member(name.text()),
                }?;
                let token = Some(member.name_token());
                Some(DefinitionTarget {
                    file: owner.file,
                    token,
                })
            }
        }
    }
}
