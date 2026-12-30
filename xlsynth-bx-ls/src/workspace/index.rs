// SPDX-License-Identifier: Apache-2.0

//! Resolve names by querying a parsed tree and its source annotations. Only
//! imports and member lookups need the workspace that opened the document.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use xlsynth_bx::ast::{
    Located, LocationError, Module, NameSpans, NodeLocation, SourceMap, UsePath,
};
use xlsynth_bx::parser::is_dslx_member_name;
use xlsynth_bx::{
    DslxOutline, ImportSpec, parse_dslx_outline_with_locations, parse_module_with_locations,
};

/// Navigation and outline roles. Several BX declarations have the same
/// editor role, while one AST function can be free or a method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DeclarationKind {
    Function,
    Method,
    Impl,
    Test,
    Struct,
    Enum,
    TypeAlias,
    Constant,
    Field,
    EnumMember,
    Local,
}

/// A local definition or a link for the caller to follow across modules.
pub(super) enum EditorBinding<'a> {
    DefinedHere(usize),
    Imported {
        name: &'a str,
        import: &'a ImportSpec,
    },
    MemberOf {
        receiver: usize,
        method: bool,
    },
}

/// A lexical definition with one contiguous region of visibility.
struct Local {
    id: usize,
    scope: Range<usize>,
}

/// Lookup tables derived from one immutable tree. Symbol IDs are original
/// name tokens, not indices into a second syntax tree.
pub(super) struct EditorIndex {
    pub locations: Arc<SourceMap>,
    pub globals: BTreeMap<String, usize>,
    kinds: BTreeMap<usize, DeclarationKind>,
    imports: BTreeMap<String, ImportSpec>,
    locals: BTreeMap<String, Vec<Local>>,
    members: BTreeMap<(usize, bool), BTreeMap<String, usize>>,
}

impl EditorIndex {
    /// Parse a source not already checked as an open BX buffer.
    pub fn parse(source: &str, path: &Path) -> Result<Self, String> {
        if path.extension().is_some_and(|e| e == "x") {
            match parse_dslx_outline_with_locations(source) {
                Ok(tree) => Ok(Self::from_outline(source, &tree)),
                Err(error) => Self::partial(source, &error, true),
            }
        } else {
            Self::from_bx(source, &parse_module_with_locations(source))
        }
    }

    /// Borrow the exact import-aware AST used to check this buffer.
    pub fn from_bx(
        source: &str,
        parsed: &Result<Located<Module>, LocationError>,
    ) -> Result<Self, String> {
        match parsed {
            Ok(tree) => Ok(Self::from_module(source, tree)),
            Err(error) => Self::partial(source, error, false),
        }
    }

    /// An unfinished buffer can still expose completed declarations and uses.
    fn partial(source: &str, error: &LocationError, dslx: bool) -> Result<Self, String> {
        let locations = error
            .locations
            .as_ref()
            .ok_or_else(|| error.message.clone())?;
        let mut index = Self::from_locations(source, locations);
        index.partial_imports(source, dslx);
        Ok(index)
    }

    /// Build the index from the declarations themselves, independent of the
    /// order of nodes within each collection.
    fn from_module(source: &str, parsed: &Located<Module>) -> Self {
        let mut index = Self::new(source, &parsed.locations);
        let module = &parsed.value;
        for def in &module.structs {
            index.declare(&def.location, &def.name, DeclarationKind::Struct);
            for field in &def.fields {
                if let Some(site) = field.location.as_ref() {
                    index.add_member(source, site.name_token, DeclarationKind::Field);
                }
            }
        }
        for def in &module.enums {
            index.declare(&def.location, &def.name, DeclarationKind::Enum);
            for member in &def.members {
                if let Some(site) = member.location.as_ref() {
                    index.add_member(source, site.name_token, DeclarationKind::EnumMember);
                }
            }
        }
        for def in &module.type_aliases {
            index.declare(&def.location, &def.name, DeclarationKind::TypeAlias);
        }
        for def in &module.constants {
            index.declare(&def.location, &def.name, DeclarationKind::Constant);
        }
        for def in &module.blocks {
            index.declare(&def.location, &def.name, DeclarationKind::Function);
        }
        for def in &module.extern_blocks {
            index.declare(&def.location, &def.name, DeclarationKind::Function);
        }
        for def in &module.externs {
            index.declare(&def.location, &def.name, DeclarationKind::Function);
        }
        for def in &module.functions {
            if let Some(owner) = def.receiver_type() {
                if let Some(site) = def.location.as_ref() {
                    index.add_method(source, site.name_token, owner);
                }
            } else {
                index.declare(&def.location, &def.name, DeclarationKind::Function);
            }
        }
        for def in &module.tests {
            index.declare(&def.location, &def.name, DeclarationKind::Test);
        }
        for def in &module.invariants {
            index.declare(&def.block.location, &def.block.name, DeclarationKind::Test);
        }
        for path in &module.uses {
            if let Some(site) = path.location.as_ref()
                && let Some(binding) = path.binding()
            {
                index.imports.insert(
                    binding.to_owned(),
                    ImportSpec::Bx {
                        path: path.clone(),
                        offset: site.name.start,
                    },
                );
            }
        }
        index.add_impls(source);
        index
    }

    /// Synthesized nodes without source coordinates are not navigable.
    fn declare(&mut self, location: &NodeLocation, name: &str, kind: DeclarationKind) {
        if let Some(site) = location.as_ref() {
            self.kinds.insert(site.name_token, kind);
            if kind != DeclarationKind::Test {
                self.globals.insert(name.to_owned(), site.name_token);
            }
        }
    }

    /// DSLX imports can be aliased and use dotted module names.
    fn from_outline(source: &str, outline: &Located<DslxOutline>) -> Self {
        let mut index = Self::from_locations(source, &outline.locations);
        for (alias, path) in &outline.value.imports {
            index
                .imports
                .insert(alias.clone(), ImportSpec::DslxModule(path.clone()));
        }
        for path in &outline.value.uses {
            if let Some(name) = path.last() {
                index
                    .imports
                    .insert(name.clone(), ImportSpec::DslxUse(path.clone()));
            }
        }
        index
    }

    /// Recover already written import paths from their component locations
    /// when there is no complete module to query.
    fn partial_imports(&mut self, source: &str, dslx: bool) {
        for (&id, span) in &self.locations.imports {
            let module = span.clone().map(|i| self.word(source, i)).collect();
            self.imports.insert(
                self.word(source, id).to_owned(),
                ImportSpec::DslxModule(module),
            );
        }
        for (&id, path) in &self.locations.uses {
            let components = path
                .iter()
                .map(|&i| self.word(source, i).to_owned())
                .collect();
            let import = if dslx {
                ImportSpec::DslxUse(components)
            } else {
                ImportSpec::Bx {
                    path: UsePath {
                        components,
                        alias: (path.last() != Some(&id)).then(|| self.word(source, id).to_owned()),
                        location: Default::default(),
                    },
                    offset: self.locations.tokens[id].start,
                }
            };
            self.imports
                .insert(self.word(source, id).to_owned(), import);
        }
    }

    /// Fields and variants occupy the namespace of their enclosing type.
    fn add_member(&mut self, source: &str, id: usize, kind: DeclarationKind) {
        if let Some(owner) = self.locations.declarations[&id].parent {
            self.kinds.insert(id, kind);
            self.members
                .entry((owner, false))
                .or_default()
                .insert(self.locations.word(source, id).to_owned(), id);
        }
    }

    /// A type may have several impls, all sharing one method namespace.
    fn add_method(&mut self, source: &str, id: usize, owner: &str) {
        self.kinds.insert(id, DeclarationKind::Method);
        if let Some(&target) = self.globals.get(owner) {
            self.members
                .entry((target, true))
                .or_default()
                .insert(self.locations.word(source, id).to_owned(), id);
        }
    }

    /// Only names that can appear in the document outline need a role here.
    /// Lexical declarations have source ranges but are not outline entries.
    pub fn kind(&self, id: usize) -> DeclarationKind {
        self.kinds
            .get(&id)
            .copied()
            .unwrap_or(DeclarationKind::Local)
    }

    /// The DSLX outline omits some declarations, and a failed parse has no
    /// tree. In those cases, use the recorded item keywords and parent links.
    fn from_locations(source: &str, map: &Arc<SourceMap>) -> Self {
        let mut index = Self::new(source, map);
        let locals: BTreeSet<_> = map.scopes.iter().map(|b| b.name).collect();
        for (&id, decl) in &map.declarations {
            if let Some(parent) = decl.parent {
                if locals.contains(&id) {
                    continue;
                }
                match index.kind(parent) {
                    DeclarationKind::Struct => index.add_member(source, id, DeclarationKind::Field),
                    DeclarationKind::Enum => {
                        index.add_member(source, id, DeclarationKind::EnumMember)
                    }
                    DeclarationKind::Impl => {
                        if let Some(owner) = map.declarations[&parent].annotation {
                            index.add_method(source, id, map.word(source, owner));
                        }
                    }
                    // Parameters and locals are already indexed by scope.
                    _ => continue,
                }
                continue;
            }
            let Some(keyword) = decl.keyword else {
                continue;
            };
            let kind = match map.word(source, keyword) {
                "impl" => DeclarationKind::Impl,
                "struct" => DeclarationKind::Struct,
                "enum" => DeclarationKind::Enum,
                "type" => DeclarationKind::TypeAlias,
                "const" => DeclarationKind::Constant,
                "fn" | "extern" | "block" => DeclarationKind::Function,
                "test" | "invariant" | "quickcheck" => DeclarationKind::Test,
                _ => continue,
            };
            index.kinds.insert(id, kind);
            if !matches!(kind, DeclarationKind::Test | DeclarationKind::Impl) {
                index.globals.insert(index.declaration_name(source, id), id);
            }
        }
        index.add_impls(source);
        index
    }

    /// The semantic AST flattens impls, including empty ones. Their keyword
    /// doubles as their name token in the source map.
    fn add_impls(&mut self, source: &str) {
        for (&id, decl) in &self.locations.declarations {
            if decl.keyword != Some(id) {
                continue;
            }
            self.kinds.insert(id, DeclarationKind::Impl);
            if let Some(target) = decl.annotation
                && let Some(&owner) = self.globals.get(self.locations.word(source, target))
            {
                self.locals.entry("Self".into()).or_default().push(Local {
                    id: owner,
                    scope: target + 1..decl.extent.end,
                });
            }
        }
    }

    /// Lexical extents also survive a parse interrupted by an edit.
    fn new(source: &str, map: &Arc<SourceMap>) -> Self {
        let mut index = Self {
            locations: map.clone(),
            globals: BTreeMap::new(),
            kinds: BTreeMap::new(),
            imports: BTreeMap::new(),
            locals: BTreeMap::new(),
            members: BTreeMap::new(),
        };
        for binding in &map.scopes {
            index
                .locals
                .entry(map.word(source, binding.name).to_owned())
                .or_default()
                .push(Local {
                    id: binding.name,
                    scope: binding.extent.clone(),
                });
        }
        index
    }

    pub fn word<'s>(&self, source: &'s str, i: usize) -> &'s str {
        self.locations.word(source, i)
    }

    pub fn is_identifier(&self, source: &str, i: usize) -> bool {
        is_dslx_member_name(self.word(source, i))
    }

    pub fn declaration_name(&self, source: &str, id: usize) -> String {
        let decl = &self.locations.declarations[&id];
        if self.kind(id) == DeclarationKind::Impl
            && let Some(target) = decl.annotation
        {
            format!("impl {}", self.word(source, target))
        } else if let Some(NameSpans::Qualified { head }) = self.locations.names.get(&id) {
            format!("{}::{}", self.word(source, *head), self.word(source, id))
        } else {
            self.word(source, id).to_owned()
        }
    }

    pub fn member(&self, owner: usize, name: &str, method: bool) -> Option<usize> {
        self.members.get(&(owner, method))?.get(name).copied()
    }

    /// Follow the written annotation, or the outermost name of an untyped
    /// initializer. A pattern's individual names do not have its aggregate
    /// type.
    pub fn type_name(&self, id: usize) -> Option<usize> {
        let decl = self.locations.declarations.get(&id)?;
        if let Some(init) = &decl.initializer {
            if init.pattern != (id..id + 1) {
                return None;
            }
            if init.annotation.is_none() {
                return init.value.name;
            }
        }
        decl.annotation
    }

    /// Resolve lexical names locally, deferring only workspace-dependent links.
    pub fn binding(&self, source: &str, i: usize) -> Option<EditorBinding<'_>> {
        let token = self.locations.tokens.get(i)?;
        let name = self.word(source, i);
        if self.locations.declarations.contains_key(&i) {
            return Some(EditorBinding::DefinedHere(i));
        }
        if let Some(reference) = self.locations.names.get(&i) {
            return match reference {
                NameSpans::Use { leaf } => {
                    if !leaf {
                        return None;
                    }
                    // The binding key is this token or the alias immediately
                    // following it. No other use can occur between them.
                    let (&binding, _) = self.locations.uses.range(i..).next()?;
                    self.imports
                        .get_key_value(self.word(source, binding))
                        .map(|(name, import)| EditorBinding::Imported { name, import })
                }
                NameSpans::Selector { receiver, call } => Some(EditorBinding::MemberOf {
                    receiver: receiver.name?,
                    method: *call,
                }),
                NameSpans::FieldLabel { constructor } => Some(EditorBinding::MemberOf {
                    receiver: *constructor,
                    method: false,
                }),
                NameSpans::Qualified { head } => {
                    // Qualified externs bind the whole path instead of a module
                    // member.
                    let qualified = format!("{}::{name}", self.word(source, *head));
                    Some(match self.globals.get(&qualified) {
                        Some(&id) => EditorBinding::DefinedHere(id),
                        None => EditorBinding::MemberOf {
                            receiver: *head,
                            method: false,
                        },
                    })
                }
            };
        }
        // The lexer saw the whole file, but in skipped syntax we don't
        // know whether an unvisited identifier is bare or a selector.
        if self.locations.is_unparsed(i) {
            return None;
        }
        if let Some(local) = self.locals.get(name).and_then(|bindings| {
            bindings
                .iter()
                .filter(|b| b.scope.contains(&i))
                .max_by_key(|b| b.id)
        }) {
            return Some(EditorBinding::DefinedHere(local.id));
        }
        if let Some(&id) = self.globals.get(name) {
            return Some(EditorBinding::DefinedHere(id));
        }
        self.imports
            .get_key_value(name)
            .filter(|(_, import)| {
                // A later import can qualify a block call even when a bare
                // call at the same position still refers to a builtin.
                import.visible_at(token.start)
                    || matches!(self.locations.names.get(&(i + 2)),
                        Some(NameSpans::Qualified { head }) if *head == i)
            })
            .map(|(name, import)| EditorBinding::Imported { name, import })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_bx::parse_module;

    #[test]
    fn unfinished_file_preserves_the_roles_of_completed_nodes() -> Result<(), String> {
        let source = r#"pub struct Packet<T> { data: T }
struct Word { value: u8 }
impl Word { pub fn get(self) -> u8 { self.value } }
enum Mode: u1 { Idle = 0, Busy = 1 }
type Byte = u8;
pub const STEP = u8:1;
extern fn hw::load() -> Byte;
#[test] fn smoke() {}
fn read(x: Word) -> Byte { x.get() }"#;
        let parsed = parse_module_with_locations(source)?;
        let expected = EditorIndex::from_module(source, &parsed);
        let incomplete = format!("{source}\nfn");
        let actual = EditorIndex::parse(&incomplete, Path::new("word.bx"))?;
        assert_eq!(actual.globals, expected.globals);
        assert_eq!(actual.kinds, expected.kinds);
        assert_eq!(actual.members, expected.members);
        Ok(())
    }

    #[test]
    fn incomplete_method_retains_its_header_and_parsed_bindings() -> Result<(), String> {
        let source = r#"struct Word { value: u8 }
impl Word {
    pub fn get(self) -> Self {
        let copy = (self);
        copy.get("#;
        let index = EditorIndex::parse(source, Path::new("word.bx"))?;
        let owner = index.globals["Word"];
        let method = index
            .member(owner, "get", true)
            .expect("method in progress");
        assert!(!index.globals.contains_key("get"));
        let symbol = &index.locations.declarations[&method];
        assert_eq!(index.kind(method), DeclarationKind::Method);
        assert_eq!(symbol.extent.end, index.locations.tokens.len());
        assert_eq!(
            &source[symbol.signature.start..symbol.signature.end],
            "pub fn get(self) -> Self"
        );
        let selector = index.locations.tokens.len() - 2;
        let Some(EditorBinding::MemberOf {
            receiver,
            method: true,
        }) = index.binding(source, selector)
        else {
            panic!("expected an unfinished method call")
        };
        let Some(EditorBinding::DefinedHere(local)) = index.binding(source, receiver) else {
            panic!("expected the local copy")
        };
        assert_eq!(index.word(source, local), "copy");
        assert_eq!(
            index.type_name(local).map(|i| index.word(source, i)),
            Some("self")
        );
        Ok(())
    }

    #[test]
    fn unparsed_selectors_do_not_resolve_to_unrelated_globals() -> Result<(), String> {
        let source =
            "const valid = true; fn f(p: P) -> bool { let x = valid; let bad = ; p.valid }";
        let index = EditorIndex::parse(source, Path::new("unfinished.bx"))?;
        let valid = index.globals["valid"];
        let uses: Vec<_> = (0..index.locations.tokens.len())
            .filter(|&i| index.word(source, i) == "valid" && i != valid)
            .collect();
        assert!(
            matches!(index.binding(source, uses[0]), Some(EditorBinding::DefinedHere(id)) if id == valid)
        );
        assert!(index.binding(source, uses[1]).is_none());
        Ok(())
    }

    #[test]
    fn unsupported_dslx_body_does_not_hide_later_declarations_or_guess_bindings()
    -> Result<(), String> {
        let source = r#"const valid = true;
fn native(p: Packet) -> bool { let s = `a DSLX string`; p.valid }
pub const DEFAULT = Packet { valid: true };"#;
        let index = EditorIndex::parse(source, Path::new("wire.x"))?;
        let selector = index
            .locations
            .tokens
            .iter()
            .position(|span| source[span.start..].starts_with("valid }"))
            .expect("selector");
        assert!(index.binding(source, selector).is_none());
        let name = index
            .type_name(index.globals["DEFAULT"])
            .expect("constructor");
        assert_eq!(index.word(source, name), "Packet");
        Ok(())
    }

    #[test]
    fn a_local_named_self_is_not_a_method_receiver() -> Result<(), String> {
        let source = "struct P { field: u8 } fn read(p: P) -> u8 { let self = p; self.field }";
        let index = EditorIndex::parse(source, Path::new("local.bx"))?;
        let local = index.locals["self"][0].id;
        let name = index.type_name(local).expect("name of initializer");
        assert_eq!(index.word(source, name), "p");
        Ok(())
    }

    #[test]
    fn scoped_names_do_not_capture_unrelated_occurrences() -> Result<(), String> {
        for (source, name, expected) in [
            // A fold parameter is not in scope in its own annotation.
            (
                "fn sum(xs: u8[1]) -> u8 { fold(xs, u8:0, |fold: uN[fold([u32:8], u32:0, step)], x| fold + x) }",
                "fold",
                vec![None, Some(1), None, Some(1)],
            ),
            // Block callbacks use function identifier rules, so the bang
            // belongs to the local rather than to an inequality operator.
            (
                "block b(clk, xs: u8[2]) -> u8[2] { map(xs, |x| { let a!=x; a! }) }",
                "a!",
                vec![Some(0), Some(0)],
            ),
            // Derived conversions do not name a free function.
            (
                "#[derive(FromBits)] struct S { x: u8 } fn from_bits(x: u8) -> u8 { x } fn decode(x: u8) -> S { S::from_bits(x) }",
                "from_bits",
                vec![Some(0), None],
            ),
            // Neither a validity projection nor a builtin type attribute is
            // a reference to a constant of the same name.
            (
                "const valid = true; struct P { data: u8, valid: bool } block b(clk, p: P) -> P { p } prove_validity!(b, { out.data when out.valid });",
                "valid",
                vec![Some(0), Some(1), None],
            ),
            (
                "const MAX = u8:7; fn f<N: u8>() -> u8 { N } fn g() -> u8 { f<u8::MAX>() }",
                "MAX",
                vec![Some(0), None],
            ),
            // A selector on an unknown receiver is not a parameter reference.
            (
                "struct Packet { valid: bool } fn f(xs: Packet[1], valid: bool) -> bool { xs[u32:0].valid && valid }",
                "valid",
                vec![Some(0), Some(1), None, Some(1)],
            ),
            // A procedural if may first be tried as the trailing property.
            (
                "#[quickcheck] block p(flag: bool, x: u8) -> bool { reg a: u8; if flag { let x = u8:1; a := x; } x == u8:0 }",
                "x",
                vec![Some(0), Some(1), Some(1), Some(0)],
            ),
            // A loop binder is visible in the annotation and body, not the
            // seed.
            (
                "fn f(a: u8) -> u8 { for (i, a): (u32, uN[u32:(uN[a]:8)]) in u32:0..u32:2 { a }(a) }",
                "a",
                vec![Some(0), Some(1), Some(1), Some(1), Some(0)],
            ),
        ] {
            parse_module(source)?;
            let index = EditorIndex::parse(source, Path::new("scopes.bx"))?;
            let occurrences: Vec<_> = (0..index.locations.tokens.len())
                .filter(|&i| index.word(source, i) == name)
                .collect();
            let targets: Vec<_> = occurrences
                .iter()
                .map(|&i| match index.binding(source, i) {
                    Some(EditorBinding::DefinedHere(id)) => {
                        Some(occurrences.binary_search(&id).expect("same spelling"))
                    }
                    None | Some(EditorBinding::MemberOf { .. }) => None,
                    _ => panic!("unexpected nonlocal binding for {name} in {source}"),
                })
                .collect();
            assert_eq!(targets, expected, "{source}");
        }
        Ok(())
    }
}
