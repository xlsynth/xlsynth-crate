// SPDX-License-Identifier: Apache-2.0

//! Classify parsed declarations for the editor outline and member lookup.
//! BX supplies name resolution independently of these presentation roles.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use xlsynth_bx::ast::{Located, LocationError, Module, NameSpans, NodeLocation, SourceMap};
use xlsynth_bx::{SourceBindings, parse_dslx_outline_with_locations, parse_module_with_locations};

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

/// Editor roles attached to the original name tokens of one file.
pub(super) struct EditorIndex {
    pub names: SourceBindings,
    kinds: BTreeMap<usize, DeclarationKind>,
    members: BTreeMap<(usize, bool), BTreeMap<String, usize>>,
}

impl EditorIndex {
    /// Parse a source not already checked as an open BX buffer.
    pub fn parse(source: impl Into<String>, path: &Path) -> Result<Self, String> {
        let source = source.into();
        if path.extension().is_some_and(|e| e == "x") {
            let parsed = parse_dslx_outline_with_locations(&source);
            let names = SourceBindings::from_dslx(source, &parsed)?;
            Ok(Self::from_locations(names))
        } else {
            let parsed = parse_module_with_locations(&source);
            Self::from_bx(source, &parsed)
        }
    }

    fn new(names: SourceBindings) -> Self {
        Self {
            names,
            kinds: BTreeMap::new(),
            members: BTreeMap::new(),
        }
    }

    /// Borrow the exact import-aware AST used to check this buffer.
    pub fn from_bx(
        source: impl Into<String>,
        parsed: &Result<Located<Module>, LocationError>,
    ) -> Result<Self, String> {
        let names = SourceBindings::from_bx(source, parsed)?;
        let Ok(tree) = parsed else {
            return Ok(Self::from_locations(names));
        };
        let mut index = Self::new(names);
        let module = &tree.value;
        for def in &module.structs {
            index.declare(&def.location, DeclarationKind::Struct);
            for field in &def.fields {
                if let Some(site) = field.location.as_ref() {
                    index.add_member(site.name_token, DeclarationKind::Field);
                }
            }
        }
        for def in &module.enums {
            index.declare(&def.location, DeclarationKind::Enum);
            for member in &def.members {
                if let Some(site) = member.location.as_ref() {
                    index.add_member(site.name_token, DeclarationKind::EnumMember);
                }
            }
        }
        for def in &module.type_aliases {
            index.declare(&def.location, DeclarationKind::TypeAlias);
        }
        for def in &module.constants {
            index.declare(&def.location, DeclarationKind::Constant);
        }
        for def in &module.blocks {
            index.declare(&def.location, DeclarationKind::Function);
        }
        for def in &module.extern_blocks {
            index.declare(&def.location, DeclarationKind::Function);
        }
        for def in &module.externs {
            index.declare(&def.location, DeclarationKind::Function);
        }
        for def in &module.functions {
            if let Some(owner) = def.receiver_type() {
                if let Some(site) = def.location.as_ref() {
                    index.add_method(site.name_token, owner);
                }
            } else {
                index.declare(&def.location, DeclarationKind::Function);
            }
        }
        for def in &module.tests {
            index.declare(&def.location, DeclarationKind::Test);
        }
        for def in &module.invariants {
            index.declare(&def.block.location, DeclarationKind::Test);
        }
        index.add_impls();
        Ok(index)
    }

    /// Synthesized nodes without source coordinates are not navigable.
    fn declare(&mut self, location: &NodeLocation, kind: DeclarationKind) {
        if let Some(site) = location.as_ref() {
            self.kinds.insert(site.name_token, kind);
        }
    }

    /// Fields and variants occupy the namespace of their enclosing type.
    fn add_member(&mut self, id: usize, kind: DeclarationKind) {
        if let Some(owner) = self.locations().declarations[&id].parent {
            self.kinds.insert(id, kind);
            let name = self.word(id).to_owned();
            self.members
                .entry((owner, false))
                .or_default()
                .insert(name, id);
        }
    }

    /// A type may have several impls, all sharing one method namespace.
    fn add_method(&mut self, id: usize, owner: &str) {
        self.kinds.insert(id, DeclarationKind::Method);
        if let Some(target) = self.names.global(owner) {
            let name = self.word(id).to_owned();
            self.members
                .entry((target.name_token(), true))
                .or_default()
                .insert(name, id);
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
    fn from_locations(names: SourceBindings) -> Self {
        let map = Arc::clone(names.locations());
        let mut index = Self::new(names);
        let locals: BTreeSet<_> = map.scopes.iter().map(|b| b.name).collect();
        for (&id, decl) in &map.declarations {
            if let Some(parent) = decl.parent {
                if locals.contains(&id) {
                    continue;
                }
                match index.kind(parent) {
                    DeclarationKind::Struct => index.add_member(id, DeclarationKind::Field),
                    DeclarationKind::Enum => index.add_member(id, DeclarationKind::EnumMember),
                    DeclarationKind::Impl => {
                        if let Some(owner) = map.declarations[&parent].annotation {
                            let owner = index.word(owner).to_owned();
                            index.add_method(id, &owner);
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
            let kind = match index.word(keyword) {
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
        }
        index
    }

    /// The semantic AST flattens impls, including empty ones.
    fn add_impls(&mut self) {
        for (&id, decl) in &self.names.locations().declarations {
            if decl.keyword == Some(id) {
                self.kinds.insert(id, DeclarationKind::Impl);
            }
        }
    }

    pub fn locations(&self) -> &SourceMap {
        self.names.locations()
    }

    pub fn word(&self, i: usize) -> &str {
        self.locations().word(self.names.text(), i)
    }

    pub fn declaration_name(&self, id: usize) -> String {
        let decl = &self.locations().declarations[&id];
        if self.kind(id) == DeclarationKind::Impl
            && let Some(target) = decl.annotation
        {
            format!("impl {}", self.word(target))
        } else if let Some(NameSpans::Qualified { head }) = self.locations().names.get(&id) {
            format!("{}::{}", self.word(*head), self.word(id))
        } else {
            self.word(id).to_owned()
        }
    }

    pub fn member(&self, owner: usize, name: &str, method: bool) -> Option<usize> {
        self.members.get(&(owner, method))?.get(name).copied()
    }

    /// Follow the written annotation, or the outermost name of an untyped
    /// initializer. A pattern's individual names do not have its aggregate
    /// type.
    pub fn type_name(&self, id: usize) -> Option<usize> {
        let decl = self.locations().declarations.get(&id)?;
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_bx::SourceBinding;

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
        let expected = EditorIndex::from_bx(source, &parse_module_with_locations(source))?;
        let incomplete = format!("{source}\nfn");
        let actual = EditorIndex::parse(incomplete, Path::new("word.bx"))?;
        for name in ["Packet", "Word", "Mode", "Byte", "STEP", "hw::load", "read"] {
            assert_eq!(
                actual.names.global(name).unwrap().span(),
                expected.names.global(name).unwrap().span()
            );
        }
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
        let owner = index.names.global("Word").unwrap().name_token();
        let method = index
            .member(owner, "get", true)
            .expect("method in progress");
        assert!(index.names.global("get").is_none());
        let symbol = &index.locations().declarations[&method];
        assert_eq!(index.kind(method), DeclarationKind::Method);
        assert_eq!(symbol.extent.end, index.locations().tokens.len());
        assert_eq!(
            &source[symbol.signature.start..symbol.signature.end],
            "pub fn get(self) -> Self"
        );
        let selector = index.names.name_at(source.rfind("get(").unwrap()).unwrap();
        let Some(SourceBinding::MemberOf {
            receiver,
            method: true,
        }) = selector.binding()
        else {
            panic!("expected an unfinished method call")
        };
        let Some(SourceBinding::DefinedHere(local)) = receiver.binding() else {
            panic!("expected the local copy")
        };
        assert_eq!(local.text(), "copy");
        assert_eq!(
            index.type_name(local.name_token()).map(|i| index.word(i)),
            Some("self")
        );
        Ok(())
    }

    #[test]
    fn unparsed_selectors_do_not_resolve_to_unrelated_globals() -> Result<(), String> {
        let source =
            "const valid = true; fn f(p: P) -> bool { let x = valid; let bad = ; p.valid }";
        let index = EditorIndex::parse(source, Path::new("unfinished.bx"))?;
        let valid = index.names.global("valid").unwrap();
        let uses: Vec<_> = index.names.occurrences("valid").collect();
        assert!(matches!(uses[1].binding(), Some(SourceBinding::DefinedHere(id)) if id == valid));
        assert!(uses[2].binding().is_none());
        Ok(())
    }

    #[test]
    fn unsupported_dslx_body_does_not_hide_later_declarations_or_guess_bindings()
    -> Result<(), String> {
        let source = r#"const valid = true;
fn native(p: Packet) -> bool { let s = `a DSLX string`; p.valid }
pub const DEFAULT = Packet { valid: true };"#;
        let index = EditorIndex::parse(source, Path::new("wire.x"))?;
        let selector = index.names.occurrences("valid").nth(1).unwrap();
        assert!(selector.binding().is_none());
        let name = index
            .type_name(index.names.global("DEFAULT").unwrap().name_token())
            .expect("constructor");
        assert_eq!(index.word(name), "Packet");
        Ok(())
    }

    #[test]
    fn a_local_named_self_is_not_a_method_receiver() -> Result<(), String> {
        let source = "struct P { field: u8 } fn read(p: P) -> u8 { let self = p; self.field }";
        let index = EditorIndex::parse(source, Path::new("local.bx"))?;
        let local = index.names.occurrences("self").next().unwrap().name_token();
        let name = index.type_name(local).expect("name of initializer");
        assert_eq!(index.word(name), "p");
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
            // A qualified extern and a bare function occupy distinct names.
            (
                "extern fn hw::load() -> u8; fn load() -> u8 { hw::load() } fn f() -> u8 { load() }",
                "load",
                vec![Some(0), Some(1), Some(0), Some(1)],
            ),
        ] {
            let parsed = parse_module_with_locations(source);
            parsed.as_ref().map_err(ToString::to_string)?;
            let index = EditorIndex::from_bx(source, &parsed)?;
            let occurrences: Vec<_> = index.names.occurrences(name).collect();
            let targets: Vec<_> = occurrences
                .iter()
                .map(|occurrence| match occurrence.binding() {
                    Some(SourceBinding::DefinedHere(target)) => Some(
                        occurrences
                            .iter()
                            .position(|&n| n == target)
                            .expect("same spelling"),
                    ),
                    None | Some(SourceBinding::MemberOf { .. }) => None,
                    _ => panic!("unexpected nonlocal binding for {name} in {source}"),
                })
                .collect();
            assert_eq!(targets, expected, "{source}");
        }
        Ok(())
    }
}
