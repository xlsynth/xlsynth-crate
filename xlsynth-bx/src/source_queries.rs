// SPDX-License-Identifier: Apache-2.0

//! Resolve names in one checking root at a time and collect references across
//! roots. The caller supplies immutable files and checks input freshness.
//! BX verifies parse identity before following checked links.

use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use crate::ast::{SourceSpan, Type};
use crate::{
    DeclarationForm, ImportSpec, MemberSelection, NameRef, ResolvedImport, SemanticFacts,
    SourceBinding, SourceBindings, SourceDefinition, source_file_identity,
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

    /// Are the inputs to this check still current? BX verifies that the file
    /// belongs to the check before asking. Not called for syntax-only queries.
    fn is_current(&mut self, file: &Arc<Self::File>) -> bool;
}

/// Where a declaration may be referenced and which checks can identify uses.
/// This is a conservative search bound, not a visibility check.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReferenceScope {
    /// The defining file alone suffices.
    FileLocal,
    /// Uses are confined to the defining file, but an importing check can
    /// supply the receiver type for a call in a generic body.
    FileLocalWithCallers,
    /// Other files may refer to this declaration.
    CrossFile,
}

/// A declaration or a whole module. Keep the parse alive with the token
/// so a caller can never interpret it against a different file revision.
pub struct DefinitionTarget<F> {
    file: Arc<F>,
    token: Option<usize>,
}

/// A written argument in the caller and its parameter in the defining file.
pub struct CallArgument<F> {
    pub span: SourceSpan,
    pub parameter: DefinitionTarget<F>,
}

impl<F: SourceFile> DefinitionTarget<F> {
    pub fn file(&self) -> &Arc<F> {
        &self.file
    }

    /// The declared name, or `None` for an import of a module itself.
    pub fn name(&self) -> Option<NameRef<'_>> {
        self.file.bindings().name_for_token(self.token?)
    }

    /// A declaration's byte range is stable across parses of one revision.
    fn name_span(&self) -> Option<SourceSpan> {
        self.file.bindings().token_spans().get(self.token?).copied()
    }

    /// Bound a search for this declaration. A whole module has no declared
    /// name in the destination file to search for.
    pub fn reference_scope(&self) -> Option<ReferenceScope> {
        let decl = self.name()?.declaration()?;
        if decl.is_public() {
            return Some(ReferenceScope::CrossFile);
        }
        Some(match decl.form() {
            // A public alias can expose fields and variants of a private type.
            DeclarationForm::Field | DeclarationForm::Variant => ReferenceScope::CrossFile,
            DeclarationForm::Method => ReferenceScope::FileLocalWithCallers,
            _ => ReferenceScope::FileLocal,
        })
    }

    /// Cheaply rule out a source before parsing it. Even a reference spelled
    /// `Self` requires an `impl` naming the struct in that same file.
    pub fn may_be_referenced_in(&self, text: &str) -> bool {
        self.name().is_some_and(|name| text.contains(name.text()))
    }

    /// Possible references in source order, including the declaration itself.
    /// Check each with [`SourceQueries::refers_to`] in the applicable roots;
    /// a spelling alone cannot distinguish shadowing or different impls.
    pub fn reference_candidates<'src>(
        &self,
        source: &'src SourceBindings,
    ) -> impl Iterator<Item = NameRef<'src>> {
        self.name().into_iter().flat_map(move |name| {
            let spelling = name.text();
            // An impl can only target a struct declared in its own file.
            // Different roots may have parsed that text independently.
            let include_self = name
                .declaration()
                .is_some_and(|d| d.form() == DeclarationForm::Struct)
                && source.text() == self.file.bindings().text();
            source.matching_names(move |word| word == spelling || include_self && word == "Self")
        })
    }

    /// Start a search in one file. Supply each applicable root's parse to
    /// [`ReferenceMatches::consider`], including the file's own if available.
    pub fn references_in<'src>(
        &'src self,
        file: &'src Arc<F>,
        include_declaration: bool,
    ) -> ReferenceMatches<'src, F> {
        // The declaration may have been selected in another parse. NameRef
        // equality alone would not exclude it from this revision.
        let omitted = self
            .name_span()
            .filter(|_| !include_declaration && same_revision(file.as_ref(), self.file.as_ref()));
        let candidates = self
            .reference_candidates(file.bindings())
            .filter(|name| Some(name.span()) != omitted)
            .map(|name| ReferenceCandidate {
                name,
                matched: false,
            })
            .collect();
        ReferenceMatches {
            target: self,
            file,
            candidates,
        }
    }
}

/// One occurrence in the original parse, matched if any root resolves it.
struct ReferenceCandidate<'src> {
    name: NameRef<'src>,
    matched: bool,
}

/// References to one target in one file revision. Each root resolves its
/// own names; results always refer to the parse supplied to
/// [`DefinitionTarget::references_in`].
pub struct ReferenceMatches<'src, F> {
    target: &'src DefinitionTarget<F>,
    file: &'src Arc<F>,
    candidates: Vec<ReferenceCandidate<'src>>,
}

impl<'src, F: SourceFile> ReferenceMatches<'src, F> {
    /// Add matches from one checking root. Ignore other files and edits:
    /// only the same revision can reuse the original byte ranges.
    pub fn consider<P: SourceProvider<File = F>>(
        &mut self,
        queries: &mut SourceQueries<'_, P>,
        source: &Arc<F>,
    ) {
        if !queries.same_source(source, self.file) {
            return;
        }
        let bindings = source.bindings();
        for candidate in &mut self.candidates {
            if !candidate.matched
                && let Some(name) = corresponding_name(candidate.name, bindings)
                && queries.refers_to(source, name, self.target)
            {
                candidate.matched = true;
            }
        }
    }

    /// If every candidate matched, no further root can add a reference.
    pub fn is_complete(&self) -> bool {
        self.candidates.iter().all(|candidate| candidate.matched)
    }

    /// Matched occurrences exactly once, in source order.
    pub fn names(&self) -> impl Iterator<Item = NameRef<'src>> {
        self.candidates.iter().filter(|c| c.matched).map(|c| c.name)
    }
}

/// Token numbers usually line up, but a DSLX outline splits `>>` where BX
/// sees one token. Only carry a name across at the exact same byte range.
fn corresponding_name<'src>(
    name: NameRef<'_>,
    bindings: &'src SourceBindings,
) -> Option<NameRef<'src>> {
    let span = name.span();
    let token = name.name_token();
    if bindings.token_spans().get(token) == Some(&span) {
        return bindings.name_for_token(token);
    }
    bindings
        .name_at(span.start)
        .filter(|other| other.span() == span)
}

/// Symlink aliases may have independently edited buffers, and unrelated
/// files can have identical contents.
fn same_revision(a: &impl SourceFile, b: &impl SourceFile) -> bool {
    a.bindings().text() == b.bindings().text()
        && (a.path() == b.path()
            || source_file_identity(a.path()) == source_file_identity(b.path()))
}

/// Checked nominal names can contain entire specializations. Rewrite each
/// qualified name once, including names inside tuples and type arguments.
fn type_label(binding: NameRef<'_>, ty: &Type) -> Option<String> {
    const DELIMITERS: [char; 8] = ['(', ')', '[', ']', '<', '>', ',', ' '];
    let spelling = crate::bx_import::diagnostic(ty.to_string()).replace('.', "::");
    let mut label = String::with_capacity(spelling.len());
    for part in spelling.split_inclusive(DELIMITERS) {
        if part.starts_with("0bx_private_") {
            return None;
        }
        let leaf = if let Some((module, name)) = part.rsplit_once("::") {
            label.push_str(binding.type_qualifier(module)?);
            label.push_str("::");
            name
        } else {
            let name = part.trim_end_matches(DELIMITERS);
            if !name.is_empty() && binding.lexical_binding(name).is_some() {
                return None;
            }
            part
        };
        // DSLX dimensions use u32:<decimal>. Other typed values in BX
        // specialization keys can be raw encodings, e.g. s8:255 for -1.
        if leaf.contains(':') && !leaf.starts_with("u32:") {
            return None;
        }
        label.push_str(leaf);
    }
    Some(label)
}

/// Reuse the last comparison of independent parses across repeated uses.
/// Key by both immutable snapshots, not paths that may have newer contents.
struct SourceComparison<F> {
    found: Arc<F>,
    target: Arc<F>,
    same: bool,
}

/// Resolve names using the facts of one analysis, or just the parsed
/// sources when checking failed or the files have not been checked.
pub struct SourceQueries<'a, P: SourceProvider> {
    provider: &'a mut P,
    facts: Option<&'a SemanticFacts>,
    last_comparison: Option<SourceComparison<P::File>>,
}

// Bound cyclic aliases and self-referential bindings in unfinished sources.
const MAX_LOOKUP_DEPTH: usize = 48;

impl<'a, P: SourceProvider> SourceQueries<'a, P> {
    /// Supply one check's facts, or `None` for syntax-only queries. Files
    /// parsed independently of that check can still supply written syntax.
    pub fn new(provider: &'a mut P, facts: Option<&'a SemanticFacts>) -> Self {
        Self {
            provider,
            facts,
            last_comparison: None,
        }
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

    /// Pair value arguments with named parameters using the same target as
    /// [Go to Definition](Self::definition_at). Discards consume a position
    /// but supply no name. An unknown target, missing signature or mismatched
    /// arity yields no answer, rather than a partial match.
    pub fn call_arguments(
        &mut self,
        file: &Arc<P::File>,
        callee: NameRef<'_>,
    ) -> Option<Vec<CallArgument<P::File>>> {
        let args = callee.argument_spans()?;
        let target = self.definition_at(file, callee)?;
        let source = target.file.bindings();
        let params = target.name()?.value_parameters()?;
        if args.len() != params.len() {
            return None;
        }
        Some(
            args.iter()
                .zip(params)
                .filter(|&(_, &id)| source.locations().word(source.text(), id) != "_")
                .map(|(&span, &id)| CallArgument {
                    span,
                    parameter: DefinitionTarget {
                        file: Arc::clone(&target.file),
                        token: Some(id),
                    },
                })
                .collect(),
        )
    }

    /// Inferred types of unannotated `let` names in a range of source tokens.
    /// Return display spellings in declaration order, not linker identities.
    /// Skip parametric definitions: agreement among current specializations
    /// doesn't establish a type for the template.
    pub fn inferred_type_labels<'src>(
        &mut self,
        file: &'src Arc<P::File>,
        tokens: Range<usize>,
    ) -> Vec<(NameRef<'src>, String)> {
        if tokens.is_empty() || !self.can_use_facts(file) {
            return Vec::new();
        }
        let source = file.bindings();
        let locations = source.locations();
        locations
            .declarations
            .range(tokens)
            .filter_map(|(&id, decl)| {
                if decl.initializer.as_ref()?.annotation.is_some() {
                    return None;
                }
                // Even nested locals point to the enclosing item's name.
                // A parametric list starts immediately after that token.
                if let Some(owner) = decl.parent
                    && locations.word(source.text(), owner + 1) == "<"
                {
                    return None;
                }
                let ty = self.facts?.binding_type(file.path(), id)?;
                let binding = source.name_for_token(id)?;
                Some((binding, type_label(binding, ty)?))
            })
            .collect()
    }

    /// Find occurrences of the selected binding in one file and checking
    /// root, including its declaration when present in that file.
    pub fn references_in_file<'src>(
        &mut self,
        file: &'src Arc<P::File>,
        name: NameRef<'_>,
    ) -> Option<Vec<NameRef<'src>>> {
        let source = file.bindings();
        if !name.belongs_to(source) {
            return None;
        }

        // A module has no declaration in the destination file. Its local
        // binding is enough even if the imported file is missing or broken.
        if let Some(SourceBinding::Imported {
            name: local,
            import,
        }) = name.binding()
            && self
                .provider
                .resolve_import(file, local, import)
                .is_none_or(|resolved| resolved.member.is_none())
        {
            return Some(source.import_references(local.name_token()).collect());
        }

        let target = self.resolve(file, name, 0)?;
        // Don't resolve every `x` in unrelated functions for a parameter
        // highlight. Only reuse token bounds from this exact parse.
        let extent = target
            .name()
            .filter(|decl| decl.belongs_to(source))
            .and_then(|decl| decl.declaration()?.local_reference_extent());
        Some(
            target
                .reference_candidates(source)
                .filter(|candidate| {
                    extent
                        .as_ref()
                        .is_none_or(|r| r.contains(&candidate.name_token()))
                })
                .filter(|&candidate| self.refers_to(file, candidate, &target))
                .collect(),
        )
    }

    /// Does this occurrence resolve to the given declaration in this root?
    /// The target may come from a different root's parse of the same source.
    /// A declaration counts as its own reference; a module has no declaration.
    pub fn refers_to(
        &mut self,
        file: &Arc<P::File>,
        occurrence: NameRef<'_>,
        target: &DefinitionTarget<P::File>,
    ) -> bool {
        let Some(span) = target.name_span() else {
            return false;
        };
        let Some(found) = self.definition_at(file, occurrence) else {
            return false;
        };
        found.name_span() == Some(span) && self.same_source(&found.file, &target.file)
    }

    /// Cache the file and text comparison across occurrences in this root.
    fn same_source(&mut self, found: &Arc<P::File>, target: &Arc<P::File>) -> bool {
        if Arc::ptr_eq(found, target) {
            return true;
        }
        if let Some(last) = &self.last_comparison
            && Arc::ptr_eq(&last.found, found)
            && Arc::ptr_eq(&last.target, target)
        {
            return last.same;
        }
        let same = same_revision(found.as_ref(), target.as_ref());
        self.last_comparison = Some(SourceComparison {
            found: Arc::clone(found),
            target: Arc::clone(target),
            same,
        });
        same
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

    /// Check the original parse, not the provider's wrapper around it.
    fn can_use_facts(&mut self, file: &Arc<P::File>) -> bool {
        self.facts
            .is_some_and(|facts| facts.matches_parse(file.path(), file.bindings().locations()))
            && self.provider.is_current(file)
    }

    /// Probe the facts first so unrelated names don't trigger disk validation.
    fn checked_member(
        &mut self,
        file: &Arc<P::File>,
        name: NameRef<'_>,
    ) -> Option<&'a MemberSelection> {
        let member = self.facts?.member_at(file.path(), name.name_token())?;
        self.can_use_facts(file).then_some(member)
    }

    /// The destination must belong to the same check as the use site.
    fn checked_target(
        &mut self,
        definition: &SourceDefinition,
    ) -> Option<DefinitionTarget<P::File>> {
        let file = self.provider.load(&definition.file)?;
        if file.path() != definition.file || !self.can_use_facts(&file) {
            return None;
        }
        Some(DefinitionTarget {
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
        let form = decl.declaration()?.form();
        if matches!(form, DeclarationForm::Struct | DeclarationForm::Enum) {
            return Some(target);
        }
        if let Some(facts) = self.facts
            && let Some(definition) =
                facts.binding_type_definition(target.file.path(), decl.name_token())
            && self.can_use_facts(&target.file)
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
        if resolved.is_none() && form == DeclarationForm::TypeAlias {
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
        match name.lookup(/* resolve_imports= */ true)? {
            SourceBinding::DefinedHere(decl) => Some(DefinitionTarget {
                file: Arc::clone(file),
                token: Some(decl.name_token()),
            }),
            SourceBinding::Imported {
                name: binding,
                import,
            } => {
                let resolved = self.provider.resolve_import(file, binding, import)?;
                let forward =
                    !import.visible_at(name.span().start) && name.argument_spans().is_some();
                if forward
                    && !name
                        .sees_forward_call(resolved.path.extension().is_some_and(|ext| ext == "bx"))
                {
                    return None;
                }
                let file = self.provider.load(&resolved.path)?;
                let token = match resolved.member {
                    Some(member) => Some(file.bindings().global(&member)?.name_token()),
                    None => None,
                };
                // A late import only displaces a builtin if the member is a
                // callable visible here. Only the provider knows its dialect.
                let target = DefinitionTarget { file, token };
                if forward {
                    target.name()?.value_parameters()?;
                }
                Some(target)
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
