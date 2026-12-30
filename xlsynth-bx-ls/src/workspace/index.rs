// SPDX-License-Identifier: Apache-2.0

//! Project declarations from BX's source index into editor outline roles.

use std::collections::BTreeMap;
use std::path::Path;

use xlsynth_bx::ast::{Located, LocationError, Module, NameSpans, SourceMap};
use xlsynth_bx::{
    NameRef, SourceBindings, parse_dslx_outline_with_locations, parse_module_with_locations,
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

/// Editor roles attached to the original name tokens of one file.
pub(super) struct EditorIndex {
    pub names: SourceBindings,
    kinds: BTreeMap<usize, DeclarationKind>,
}

impl EditorIndex {
    /// Parse a source not already checked as an open BX buffer.
    pub fn parse(source: impl Into<String>, path: &Path) -> Result<Self, String> {
        let source = source.into();
        if path.extension().is_some_and(|e| e == "x") {
            let parsed = parse_dslx_outline_with_locations(&source);
            SourceBindings::from_dslx(source, &parsed).map(Self::new)
        } else {
            let parsed = parse_module_with_locations(&source);
            Self::from_bx(source, &parsed)
        }
    }

    /// Borrow the exact import-aware AST used to check this buffer.
    pub fn from_bx(
        source: impl Into<String>,
        parsed: &Result<Located<Module>, LocationError>,
    ) -> Result<Self, String> {
        SourceBindings::from_bx(source, parsed).map(Self::new)
    }

    /// Complete and unfinished files share the same outline. Parent names
    /// precede their children, including methods under a written impl.
    fn new(names: SourceBindings) -> Self {
        let map = names.locations();
        let mut kinds = BTreeMap::new();
        for (&id, decl) in &map.declarations {
            if let Some(parent) = decl.parent {
                // Type parameters are children too, but not members.
                if names
                    .name_for_token(id)
                    .and_then(NameRef::declaring_type)
                    .is_none()
                {
                    continue;
                }
                let kind = match kinds.get(&parent) {
                    Some(DeclarationKind::Impl) => DeclarationKind::Method,
                    Some(DeclarationKind::Struct) => DeclarationKind::Field,
                    Some(DeclarationKind::Enum) => DeclarationKind::EnumMember,
                    _ => continue,
                };
                kinds.insert(id, kind);
                continue;
            }
            let Some(keyword) = decl.keyword else {
                continue;
            };
            let kind = match map.word(names.text(), keyword) {
                "impl" => DeclarationKind::Impl,
                "struct" => DeclarationKind::Struct,
                "enum" => DeclarationKind::Enum,
                "type" => DeclarationKind::TypeAlias,
                "const" => DeclarationKind::Constant,
                "fn" | "extern" | "block" => DeclarationKind::Function,
                "test" | "invariant" | "quickcheck" => DeclarationKind::Test,
                _ => continue,
            };
            kinds.insert(id, kind);
        }
        Self { names, kinds }
    }

    /// Lexical declarations have source ranges but are not outline entries.
    pub fn kind(&self, id: usize) -> DeclarationKind {
        self.kinds
            .get(&id)
            .copied()
            .unwrap_or(DeclarationKind::Local)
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_bx::SourceBinding;

    #[test]
    fn outline_preserves_duplicate_members_but_omits_type_parameters() -> Result<(), String> {
        let source = "struct Pair<T> { x: T, x: T } enum Mode: u1 { A = 0, A = 1 }";
        for suffix in ["", " fn"] {
            let index = EditorIndex::parse(format!("{source}{suffix}"), Path::new("pair.bx"))?;
            let roles: Vec<_> = index
                .kinds
                .iter()
                .map(|(&i, &role)| (index.word(i), role))
                .collect();
            assert_eq!(
                roles,
                [
                    ("Pair", DeclarationKind::Struct),
                    ("x", DeclarationKind::Field),
                    ("x", DeclarationKind::Field),
                    ("Mode", DeclarationKind::Enum),
                    ("A", DeclarationKind::EnumMember),
                    ("A", DeclarationKind::EnumMember),
                ]
            );
        }
        Ok(())
    }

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
        let owner = index.names.global("Word").unwrap();
        let method = owner
            .declared_method("get")
            .expect("method in progress")
            .name_token();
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
        assert_eq!(local.initializer_name().unwrap().text(), "self");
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
        let default = index.names.global("DEFAULT").unwrap();
        assert_eq!(default.initializer_name().unwrap().text(), "Packet");
        Ok(())
    }

    #[test]
    fn a_local_named_self_is_not_a_method_receiver() -> Result<(), String> {
        let source = "struct P { field: u8 } fn read(p: P) -> u8 { let self = p; self.field }";
        let index = EditorIndex::parse(source, Path::new("local.bx"))?;
        let local = index.names.occurrences("self").next().unwrap();
        assert!(local.written_type().is_none());
        assert_eq!(local.initializer_name().unwrap().text(), "p");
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
