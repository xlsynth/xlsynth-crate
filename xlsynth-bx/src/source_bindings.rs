// SPDX-License-Identifier: Apache-2.0

//! Query written declarations and resolve names within one parsed source.
//! Imports and member selections retain the links a caller needs to continue
//! in a particular checking root.

use crate::ast::{
    BindingScope, DeclarationSpans, LeadingComment, Located, LocationError, Module, NameSpans,
    SourceMap, SourceSpan, UsePath,
};
use crate::parser::is_dslx_member_name;
use crate::{
    DslxOutline, ImportSpec, parse_dslx_outline_with_locations, parse_module_with_locations,
};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

/// One written name, tied to the source snapshot that supplied its spelling.
#[derive(Clone, Copy)]
pub struct NameRef<'src> {
    source: &'src SourceBindings,
    token: usize,
}

// The same bytes in a different parse can have a different binding.
impl PartialEq for NameRef<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.token == other.token && self.belongs_to(other.source)
    }
}

impl Eq for NameRef<'_> {}

/// The source construct that introduced a declaration, before lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeclarationForm {
    Struct,
    Enum,
    TypeAlias,
    Constant,
    Function,
    Block,
    Extern,
    Impl,
    Test,
    Quickcheck,
    Invariant,
    Field,
    Variant,
    Method,
    /// A lexical binding, including a parameter or a destructured local.
    Binding,
}

/// One declaration as written, borrowing the same parse as its name.
#[derive(Clone, Copy)]
pub struct DeclarationRef<'src> {
    name: NameRef<'src>,
    spans: &'src DeclarationSpans,
}

impl<'src> DeclarationRef<'src> {
    /// The declared name, or the `impl` keyword for an unnamed impl block.
    pub fn name(self) -> NameRef<'src> {
        self.name
    }

    /// Classify the written declaration, keeping lexical bindings distinct
    /// from members even when both are nested under a struct.
    pub fn form(self) -> DeclarationForm {
        if let Some(owner) = self.name.declaring_type() {
            if self.spans.parent != Some(owner.token) {
                return DeclarationForm::Method;
            }
            return if owner.declaration().and_then(Self::keyword) == Some("enum") {
                DeclarationForm::Variant
            } else {
                DeclarationForm::Field
            };
        }
        match self.keyword() {
            Some("struct") => DeclarationForm::Struct,
            Some("enum") => DeclarationForm::Enum,
            Some("type") => DeclarationForm::TypeAlias,
            Some("const") => DeclarationForm::Constant,
            Some("fn") => DeclarationForm::Function,
            Some("block") => DeclarationForm::Block,
            Some("extern") => DeclarationForm::Extern,
            Some("impl") => DeclarationForm::Impl,
            Some("test") => DeclarationForm::Test,
            Some("quickcheck") => DeclarationForm::Quickcheck,
            Some("invariant") => DeclarationForm::Invariant,
            _ => DeclarationForm::Binding,
        }
    }

    fn keyword(self) -> Option<&'src str> {
        Some(self.name.source.word(self.spans.keyword?))
    }

    pub fn is_public(self) -> bool {
        self.spans.public
    }

    /// Original significant tokens covering the declaration, including its
    /// body.
    pub fn extent(self) -> Range<usize> {
        self.spans.extent.clone()
    }

    /// A local cannot be referenced outside its enclosing declaration.
    /// Its exact scope within that declaration can be disjoint.
    pub(crate) fn local_reference_extent(self) -> Option<Range<usize>> {
        if self.form() != DeclarationForm::Binding {
            return None;
        }
        let parent = self.name.source.name(self.spans.parent?).declaration()?;
        Some(parent.extent())
    }

    /// Borrow the exact header, which may end partway through a `>>` token.
    pub fn signature(self) -> &'src str {
        let span = self.spans.signature;
        &self.name.source.text[span.start..span.end]
    }

    /// Until a callable's signature is complete the parser has recorded only
    /// its name. A call in an unfinished return type is not in the body.
    fn in_callable_body(self, occurrence: NameRef<'_>) -> bool {
        self.spans.signature.end > self.name.span().end
            && occurrence.span().start >= self.spans.signature.end
            && self.spans.extent.contains(&occurrence.token)
    }

    /// Includes ordinary adjacent comments as well as documentation.
    pub fn leading_comment(self) -> Option<&'src LeadingComment> {
        self.spans.leading_comment.as_deref()
    }

    /// The written qualifier of an extern such as `hw` in `hw::load`.
    pub fn qualifier(self) -> Option<NameRef<'src>> {
        let source = self.name.source;
        match source.locations.names.get(&self.name.token)? {
            NameSpans::Qualified { head } => Some(source.name(*head)),
            _ => None,
        }
    }

    /// The type name written after `impl`, not its resolved declaration.
    pub fn impl_target(self) -> Option<NameRef<'src>> {
        if self.keyword() != Some("impl") {
            return None;
        }
        self.name.source.name_for_token(self.spans.annotation?)
    }

    /// Fields, variants or methods in source order. Each impl has its own
    /// children even when multiple impls contribute methods to the same type.
    pub fn children(self) -> impl Iterator<Item = Self> + 'src {
        let source = self.name.source;
        source
            .locations
            .declarations
            .range(self.extent())
            .filter(move |&(token, spans)| {
                spans.parent == Some(self.name.token) && source.member_owners.contains_key(token)
            })
            .map(move |(&token, spans)| Self {
                name: source.name(token),
                spans,
            })
    }
}

/// The portion of a name's resolution that does not depend on a checking root.
pub enum SourceBinding<'src> {
    DefinedHere(NameRef<'src>),
    /// The local name can be an alias, even when querying the original leaf.
    Imported {
        name: NameRef<'src>,
        import: &'src ImportSpec,
    },
    /// A named receiver, constructor or module still needs to be resolved.
    MemberOf {
        receiver: NameRef<'src>,
        method: bool,
    },
}

/// A field and a method may share a spelling. All impls of a struct
/// contribute to the same method namespace.
#[derive(Default)]
struct DeclaredMembers {
    fields_and_variants: BTreeMap<String, usize>,
    methods: BTreeMap<String, usize>,
    /// Written impl keywords, including blocks with no methods.
    impls: Vec<usize>,
}

/// The part of a BX parse needed to build [`SourceBindings`] later. The
/// caller retains the original text; no function or block bodies are kept.
pub struct BindingSource {
    locations: Arc<SourceMap>,
    /// Complete paths carry source locations and comments. On a syntax
    /// error only the completed leaves in the source map are available.
    uses: Option<Vec<UsePath>>,
}

impl BindingSource {
    /// Consume a root or imported BX parse, preserving its identity for
    /// checked queries. A lexer error has no source map to retain.
    pub fn from_bx(parsed: Result<Located<Module>, LocationError>) -> Result<Self, String> {
        match parsed {
            Ok(tree) => Ok(Self {
                locations: tree.locations,
                uses: Some(tree.value.uses),
            }),
            Err(error) => Ok(Self {
                locations: error.locations.ok_or(error.message)?,
                uses: None,
            }),
        }
    }

    /// Build the index without reparsing. Supply the exact text used for
    /// this parse: all byte offsets refer to that revision.
    pub fn bindings(&self, text: impl Into<String>) -> SourceBindings {
        SourceBindings::index_bx(text.into(), &self.locations, self.uses.as_deref())
    }
}

/// Both BX and DSLX can retain a navigable prefix after a syntax error.
fn source_map<T>(parsed: &Result<Located<T>, LocationError>) -> Result<&Arc<SourceMap>, String> {
    match parsed {
        Ok(tree) => Ok(&tree.locations),
        Err(error) => error
            .locations
            .as_ref()
            .ok_or_else(|| error.message.clone()),
    }
}

/// File-local lookup tables shared by all queries on the same syntax.
/// The parser's scope ranges may include disjoint regions for one name.
pub struct SourceBindings {
    text: String,
    locations: Arc<SourceMap>,
    globals: BTreeMap<String, usize>,
    locals: BTreeMap<String, Vec<BindingScope>>,
    /// Unlike lexical bindings, impl scopes for `Self` are disjoint and in
    /// source order, even when the last impl is incomplete.
    impl_scopes: Vec<BindingScope>,
    members: BTreeMap<usize, DeclaredMembers>,
    /// Keyed by declaration, not spelling: even duplicate fields in an
    /// unfinished edit have a declaring type.
    member_owners: BTreeMap<usize, usize>,
    imports: BTreeMap<usize, ImportSpec>,
    /// Full module path to its first explicit BX alias, for type displays.
    module_aliases: BTreeMap<String, usize>,
    /// Every DSLX leaf has its own path; only the last of a given name is
    /// visible.
    visible: BTreeMap<String, usize>,
}

impl SourceBindings {
    /// Parse an unchecked file for syntax queries only. Use a DSLX outline
    /// for `.x` and BX otherwise. Prefer the original [`BindingSource`] when
    /// available: imported signatures can affect the grammar of a BX parse.
    pub fn parse(path: &Path, text: impl Into<String>) -> Result<Self, String> {
        let text = text.into();
        if path.extension().is_some_and(|ext| ext == "x") {
            let parsed = parse_dslx_outline_with_locations(&text);
            Self::from_dslx(text, &parsed)
        } else {
            let parsed = parse_module_with_locations(&text);
            Self::from_bx(text, &parsed)
        }
    }

    /// Index the exact text used for this BX parse, including a parsed prefix
    /// on syntax errors. A lexer error leaves no source map to query.
    pub fn from_bx(
        text: impl Into<String>,
        parsed: &Result<Located<Module>, LocationError>,
    ) -> Result<Self, String> {
        let map = source_map(parsed)?;
        let uses = parsed.as_ref().ok().map(|tree| tree.value.uses.as_slice());
        Ok(Self::index_bx(text.into(), map, uses))
    }

    /// Index imports identically whether the caller kept the full module
    /// or just the input for binding queries.
    fn index_bx(text: String, map: &Arc<SourceMap>, uses: Option<&[UsePath]>) -> Self {
        let mut index = Self::new(text, map);
        if let Some(uses) = uses {
            for path in uses {
                if let Some(site) = path.location.as_ref() {
                    index.add_use(site.name_token, path.clone());
                }
            }
        } else {
            // Completed leaves survive even if the rest of the tree did not.
            for (&id, path) in &map.uses {
                let components = path.iter().map(|&i| index.word(i).to_owned()).collect();
                let alias = (path.last() != Some(&id)).then(|| index.word(id).to_owned());
                let path = UsePath {
                    components,
                    alias,
                    location: Default::default(),
                };
                index.add_use(id, path);
            }
        }
        index
    }

    /// Index the exact text used for a DSLX outline, including partial syntax.
    pub fn from_dslx(
        text: impl Into<String>,
        parsed: &Result<Located<DslxOutline>, LocationError>,
    ) -> Result<Self, String> {
        let map = source_map(parsed)?;
        let mut index = Self::new(text.into(), map);
        for (&id, path) in &map.imports {
            let module = path.clone().map(|i| index.word(i)).collect();
            index.add_import(id, ImportSpec::DslxModule(module));
        }
        for (&id, path) in &map.uses {
            let components = path.iter().map(|&i| index.word(i).to_owned()).collect();
            index.add_import(id, ImportSpec::DslxUse(components));
        }
        Ok(index)
    }

    fn add_use(&mut self, id: usize, path: UsePath) {
        if path.alias.is_some() {
            self.module_aliases
                .entry(path.components.join("::"))
                .or_insert(id);
        }
        let offset = self.locations.tokens[id].start;
        self.add_import(id, ImportSpec::Bx { path, offset });
    }

    fn add_import(&mut self, id: usize, import: ImportSpec) {
        // DSLX records imports and uses separately, not in source order.
        self.visible
            .entry(self.word(id).to_owned())
            .and_modify(|last| *last = (*last).max(id))
            .or_insert(id);
        self.imports.insert(id, import);
    }

    /// Index the same declaration links for a complete module, a DSLX
    /// outline, or the parsed prefix of an unfinished file.
    fn new(text: String, map: &Arc<SourceMap>) -> Self {
        let word = |id| map.word(&text, id);
        let mut globals = BTreeMap::new();
        let mut members = BTreeMap::<usize, DeclaredMembers>::new();
        let mut member_owners = BTreeMap::new();
        let mut locals = BTreeMap::<String, Vec<BindingScope>>::new();
        let mut impl_scopes = Vec::new();
        let mut lexical_bindings = BTreeSet::new();
        for scope in &map.scopes {
            lexical_bindings.insert(scope.name);
            locals
                .entry(word(scope.name).to_owned())
                .or_default()
                .push(scope.clone());
        }
        // Impl targets must be previously declared structs. Even in an
        // invalid edit, a same-named constant cannot own their methods.
        let mut structs = BTreeMap::new();
        for (&id, decl) in &map.declarations {
            // A struct's parameters have the same parent as its fields.
            if lexical_bindings.contains(&id) {
                continue;
            }
            if let Some(parent) = decl.parent {
                let enclosing = &map.declarations[&parent];
                let (owner, namespace) = match enclosing.keyword.map(word) {
                    Some("struct" | "enum") => (
                        parent,
                        &mut members.entry(parent).or_default().fields_and_variants,
                    ),
                    Some("impl") => {
                        let Some(&ty) = enclosing
                            .annotation
                            .and_then(|target| structs.get(word(target)))
                        else {
                            continue;
                        };
                        (ty, &mut members.entry(ty).or_default().methods)
                    }
                    // Other nested declarations do not introduce members.
                    _ => continue,
                };
                member_owners.insert(id, owner);
                namespace.insert(word(id).to_owned(), id);
                continue;
            }
            let Some(keyword) = decl.keyword else {
                continue;
            };
            match word(keyword) {
                "impl" => {
                    if let Some(target) = decl.annotation
                        && let Some(&name) = structs.get(word(target))
                    {
                        members.entry(name).or_default().impls.push(id);
                        impl_scopes.push(BindingScope {
                            name,
                            extent: target + 1..decl.extent.end,
                        });
                    }
                }
                "test" | "invariant" | "quickcheck" => {
                    // Test names do not shadow functions or builtins.
                }
                _ => {
                    if word(keyword) == "struct" {
                        structs.insert(word(id), id);
                    }
                    let name = match map.names.get(&id) {
                        Some(NameSpans::Qualified { head }) => {
                            format!("{}::{}", word(*head), word(id))
                        }
                        _ => word(id).to_owned(),
                    };
                    globals.insert(name, id);
                }
            }
        }
        Self {
            text,
            locations: Arc::clone(map),
            globals,
            locals,
            impl_scopes,
            members,
            member_owners,
            imports: BTreeMap::new(),
            module_aliases: BTreeMap::new(),
            visible: BTreeMap::new(),
        }
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn locations(&self) -> &Arc<SourceMap> {
        &self.locations
    }

    /// Byte ranges of significant tokens in source order, indexed by
    /// [`NameRef::name_token`] and [`DeclarationRef::extent`].
    pub fn token_spans(&self) -> &[SourceSpan] {
        &self.locations.tokens
    }

    /// Module items in source order, including impls, tests, and partial
    /// declarations. Unlike name lookup, iteration preserves duplicates.
    pub fn items(&self) -> impl Iterator<Item = DeclarationRef<'_>> {
        self.locations
            .declarations
            .iter()
            .filter(|(_, spans)| spans.parent.is_none() && spans.keyword.is_some())
            .map(|(&token, spans)| DeclarationRef {
                name: self.name(token),
                spans,
            })
    }

    /// Callee names with complete value argument lists, in source order.
    /// Nested calls have their own entries.
    pub fn calls(&self) -> impl Iterator<Item = NameRef<'_>> {
        self.locations
            .calls
            .keys()
            .filter(|&&id| !self.locations.is_unparsed(id))
            .filter_map(|&id| self.name_for_token(id))
    }

    fn word(&self, i: usize) -> &str {
        self.locations.word(&self.text, i)
    }

    fn name(&self, token: usize) -> NameRef<'_> {
        NameRef {
            source: self,
            token,
        }
    }

    /// The identifier covering a UTF-8 byte offset, excluding comments and
    /// gaps.
    pub fn name_at(&self, offset: usize) -> Option<NameRef<'_>> {
        let tokens = &self.locations.tokens;
        let i = tokens.partition_point(|span| span.end <= offset);
        if tokens.get(i)?.start > offset {
            return None;
        }
        self.name_for_token(i)
    }

    /// Interoperate with a token from this parse's source map without
    /// searching for its byte offset a second time.
    pub fn name_for_token(&self, token: usize) -> Option<NameRef<'_>> {
        self.locations.tokens.get(token)?;
        is_dslx_member_name(self.word(token)).then(|| self.name(token))
    }

    /// All identifier occurrences with this spelling, not just uses of one
    /// binding.
    pub fn occurrences(&self, spelling: &str) -> impl Iterator<Item = NameRef<'_>> {
        self.matching_names(move |word| word == spelling)
    }

    /// Scan once in token order, even when several spellings can match.
    pub(crate) fn matching_names(
        &self,
        matches: impl Fn(&str) -> bool,
    ) -> impl Iterator<Item = NameRef<'_>> {
        (0..self.locations.tokens.len())
            .filter(move |&i| matches(self.word(i)))
            .filter_map(|i| self.name_for_token(i))
    }

    /// Include both `packets` and `bus` in `use packets as bus;`, but not a
    /// separate import with the same final path component.
    pub(crate) fn import_references(&self, token: usize) -> impl Iterator<Item = NameRef<'_>> {
        let local = self.name(token);
        let leaf = self
            .locations
            .uses
            .get(&token)
            .and_then(|path| path.last().copied())
            .or_else(|| self.locations.imports.get(&token)?.clone().next_back())
            .unwrap_or(token);
        let original = self.word(leaf);
        self.matching_names(move |word| word == local.text() || word == original)
            .filter(move |candidate| {
                matches!(
                    candidate.binding(),
                    Some(SourceBinding::Imported { name, .. }) if name == local
                )
            })
    }

    /// Look up a module-level definition, including a qualified extern.
    pub fn global(&self, name: &str) -> Option<NameRef<'_>> {
        self.globals.get(name).map(|&i| self.name(i))
    }
}

impl<'src> NameRef<'src> {
    pub(crate) fn belongs_to(self, source: &SourceBindings) -> bool {
        Arc::ptr_eq(self.source.locations(), source.locations())
    }

    /// The declaration at this name, including locals. Does not resolve uses.
    pub fn declaration(self) -> Option<DeclarationRef<'src>> {
        Some(DeclarationRef {
            name: self,
            spans: self.source.locations.declarations.get(&self.token)?,
        })
    }

    pub fn text(self) -> &'src str {
        self.source.word(self.token)
    }

    pub fn span(self) -> SourceSpan {
        self.source.locations.tokens[self.token]
    }

    /// For use with the source map and semantic facts of this same parse.
    pub fn name_token(self) -> usize {
        self.token
    }

    /// Byte ranges of the written value arguments if this is a complete call.
    pub fn argument_spans(self) -> Option<&'src [SourceSpan]> {
        let map = self.source.locations();
        let args = map.calls.get(&self.token)?;
        (!map.is_unparsed(self.token)).then_some(args)
    }

    /// Formal tokens in argument order, including any `_` slots.
    pub(crate) fn value_parameters(self) -> Option<&'src [usize]> {
        self.source
            .locations
            .value_parameters
            .get(&self.token)
            .map(Vec::as_slice)
    }

    /// The struct or enum declaring this field, variant or method. For a
    /// method, this is the target type rather than the written impl.
    pub fn declaring_type(self) -> Option<Self> {
        Some(
            self.source
                .name(*self.source.member_owners.get(&self.token)?),
        )
    }

    /// Look up a field or enum variant on its declaring type, without
    /// following aliases or inferring the type of a value.
    pub fn declared_member(self, name: &str) -> Option<Self> {
        let members = self.source.members.get(&self.token)?;
        Some(self.source.name(*members.fields_and_variants.get(name)?))
    }

    /// Look up a method across the impls of this struct declaration.
    pub fn declared_method(self, name: &str) -> Option<Self> {
        let members = self.source.members.get(&self.token)?;
        Some(self.source.name(*members.methods.get(name)?))
    }

    /// Written impl blocks for this struct declaration, in source order.
    /// Resolve uses and aliases with
    /// [`crate::SourceQueries::type_definition_at`] first.
    pub fn implementations(self) -> impl Iterator<Item = DeclarationRef<'src>> + 'src {
        self.source
            .members
            .get(&self.token)
            .into_iter()
            .flat_map(|members| &members.impls)
            .filter_map(move |&token| self.source.name(token).declaration())
    }

    /// The nominal name written in a declaration's type or return type.
    /// A destructured binding does not have the type of the whole pattern.
    pub fn written_type(self) -> Option<Self> {
        let decl = self.declaration()?.spans;
        if let Some(init) = &decl.initializer
            && init.pattern != (self.token..self.token + 1)
        {
            return None;
        }
        self.source.name_for_token(decl.annotation?)
    }

    /// The outer name of an unannotated single binding's initializer,
    /// e.g. `copy` in `let q = p.copy();`. This is syntax, not a checked type.
    pub fn initializer_name(self) -> Option<Self> {
        let init = self.declaration()?.spans.initializer.as_ref()?;
        if init.pattern != (self.token..self.token + 1) || init.annotation.is_some() {
            return None;
        }
        self.source.name_for_token(init.value.name?)
    }

    /// Render a checked module path at this binding. Never substitute a
    /// qualifier that now denotes a local or an unrelated import.
    pub(crate) fn type_qualifier<'a>(&'a self, module: &'a str) -> Option<&'a str> {
        let qualifier = self
            .source
            .module_aliases
            .get(module)
            .map_or(module, |&id| self.source.word(id));
        if self.lexical_binding(qualifier).is_some() {
            return None;
        }
        if let Some(id) = self.source.visible.get(qualifier)
            && let ImportSpec::Bx { path, .. } = self.source.imports.get(id)?
            && path.components.iter().ne(module.split("::"))
        {
            return None;
        }
        Some(qualifier)
    }

    /// The nearest lexical declaration of a name at this occurrence.
    pub(crate) fn lexical_binding(self, name: &str) -> Option<Self> {
        if let Some(local) = self.source.locals.get(name).and_then(|bindings| {
            bindings
                .iter()
                .filter(|b| b.extent.contains(&self.token))
                .max_by_key(|b| b.name)
        }) {
            return Some(self.source.name(local.name));
        }
        if name != "Self" {
            return None;
        }
        // A reference search visits every Self in the file. Don't scan
        // every impl again for each occurrence.
        let scopes = &self.source.impl_scopes;
        let next = scopes.partition_point(|scope| scope.extent.end <= self.token);
        let scope = scopes.get(next)?;
        scope
            .extent
            .contains(&self.token)
            .then(|| self.source.name(scope.name))
    }

    /// A later function can shadow a builtin in a block body. In block and
    /// extern signatures and struct fields only an already-linked BX member
    /// can do so. Derive the region from the enclosing declaration, not the
    /// call syntax: `rev(x)` and `rev<>(x)` have identical visibility.
    pub(crate) fn sees_forward_call(self, linked_member: bool) -> bool {
        let declarations = &self.source.locations.declarations;
        let Some((&id, prev)) = declarations.range(..self.token).next_back() else {
            return false;
        };
        // A preceding parameter, local or field points to its owning item.
        let item = self.source.name(prev.parent.unwrap_or(id));
        let Some(decl) = item
            .declaration()
            .filter(|d| d.extent().contains(&self.token))
        else {
            return false;
        };
        match decl.keyword() {
            Some("extern") => linked_member,
            Some("struct") => linked_member && self.span().start >= decl.spans.signature.end,
            Some("block" | "invariant") => linked_member || decl.in_callable_body(self),
            Some("test" | "quickcheck") => {
                self.source.word(decl.extent().start) == "block"
                    && (linked_member || decl.in_callable_body(self))
            }
            _ => false,
        }
    }

    /// Resolve this occurrence as far as the syntax of this file allows.
    /// An unknown or skipped selector must not bind to a same-spelled local.
    pub fn binding(self) -> Option<SourceBinding<'src>> {
        self.lookup(/* resolve_imports= */ false)
    }

    /// A later import is only a candidate for a builtin call. Do not report
    /// it as a reference unless the caller can check the imported declaration.
    pub(crate) fn lookup(self, resolve_imports: bool) -> Option<SourceBinding<'src>> {
        let source = self.source;
        let map = &source.locations;
        let i = self.token;
        if map.declarations.contains_key(&i) {
            return Some(SourceBinding::DefinedHere(self));
        }
        let imported = |token| {
            Some(SourceBinding::Imported {
                name: source.name(token),
                import: source.imports.get(&token)?,
            })
        };
        if let Some(reference) = map.names.get(&i) {
            return match reference {
                NameSpans::Use { leaf: false } => None,
                NameSpans::Use { leaf: true } => {
                    // A leaf's binding token is either itself or its alias.
                    let (&binding, _) = map.uses.range(i..).next()?;
                    imported(binding)
                }
                NameSpans::Selector { receiver, call } => Some(SourceBinding::MemberOf {
                    receiver: source.name_for_token(receiver.name?)?,
                    method: *call,
                }),
                NameSpans::FieldLabel { constructor } => Some(SourceBinding::MemberOf {
                    receiver: source.name(*constructor),
                    method: false,
                }),
                NameSpans::Qualified { head } => {
                    let receiver = source.name(*head);
                    let qualified = format!("{}::{}", receiver.text(), self.text());
                    Some(match source.global(&qualified) {
                        Some(name) if receiver.lexical_binding(receiver.text()).is_none() => {
                            SourceBinding::DefinedHere(name)
                        }
                        _ => SourceBinding::MemberOf {
                            receiver,
                            method: false,
                        },
                    })
                }
            };
        }
        if map.is_unparsed(i) || map.wildcards.contains(&i) {
            return None;
        }
        // In `import pkg.bus as wire`, only bus and wire name the module.
        // No component of the path is a use of a local declaration.
        if let Some((&binding, path)) = map.imports.range(i..).next()
            && (path.contains(&i) || binding == i)
        {
            if i != binding && i + 1 != path.end {
                return None;
            }
            return imported(binding);
        }
        if let Some(local) = self.lexical_binding(self.text()) {
            return Some(SourceBinding::DefinedHere(local));
        }
        let name = self.text();
        let builtin_call =
            map.calls.contains_key(&i) && (name == "map" || crate::check::is_call_builtin(name));
        if let Some(global) = source.global(name) {
            if builtin_call {
                let decl = global.declaration()?;
                if i < decl.extent().end {
                    // Only callables can enter scope before the end of the
                    // declaration, and never inside their own signature.
                    global.value_parameters()?;
                    if !decl.in_callable_body(self) && !self.sees_forward_call(false) {
                        return None;
                    }
                }
            }
            return Some(SourceBinding::DefinedHere(global));
        }
        // A later import can qualify a block call even when a bare call
        // at the same position still refers to a builtin.
        let &token = source.visible.get(name)?;
        let import = source.imports.get(&token)?;
        // DSLX has no forward imports. Only BX can require a provider to
        // decide if a later use shadows this call.
        if builtin_call && i < token && !matches!(import, ImportSpec::Bx { .. }) {
            return None;
        }
        let qualified =
            matches!(map.names.get(&(i + 2)), Some(NameSpans::Qualified { head }) if *head == i);
        if !qualified && !import.visible_at(self.span().start) && !(resolve_imports && builtin_call)
        {
            return None;
        }
        imported(token)
    }
}
