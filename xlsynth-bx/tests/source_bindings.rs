// SPDX-License-Identifier: Apache-2.0

//! Query written names in a single source snapshot, without checking the
//! module or resolving its imports on disk.

use std::path::Path;
use xlsynth_bx::{
    BindingSource, DeclarationForm as Form, ImportSpec, SourceBinding, SourceBindings,
    parse_dslx_outline_with_locations, parse_module_with_locations,
};

/// Require complete syntax unless the test explicitly exercises recovery.
fn complete(source: &str) -> Result<SourceBindings, String> {
    let parsed = parse_module_with_locations(source);
    parsed.as_ref().map_err(ToString::to_string)?;
    SourceBindings::from_bx(source, &parsed)
}

#[test]
fn name_at_uses_half_open_byte_ranges_and_skips_gaps() -> Result<(), String> {
    let source = r#"// 🦀 copy
fn copy(x: u8) -> u8 { x }"#;
    let bindings = complete(source)?;
    let start = source.find("copy(").unwrap();
    let declaration = bindings.global("copy").unwrap();
    assert!(declaration != complete(source)?.global("copy").unwrap());
    for offset in start..start + 4 {
        let name = bindings.name_at(offset).unwrap();
        assert!(name == declaration);
        assert_eq!(name.text(), "copy");
        assert_eq!(name.span().start, start);
        assert_eq!(name.span().end, start + 4);
    }
    let comment = source.find("copy").unwrap();
    for offset in [comment, start - 1, start + 4, source.len()] {
        assert!(bindings.name_at(offset).is_none());
    }
    Ok(())
}

/// The local alias and the written path can both differ from the queried name.
fn imports(names: &SourceBindings, word: &str, local: &str) -> Vec<String> {
    let mut paths = Vec::new();
    for part in names.occurrences(word) {
        if let Some(SourceBinding::Imported { name, import }) = part.binding() {
            assert_eq!(name.text(), local);
            paths.push(match import {
                ImportSpec::Bx { path, .. } => path.components.join("::"),
                ImportSpec::DslxUse(path) => path.join("::"),
                ImportSpec::DslxModule(path) => path.clone(),
            });
        }
    }
    paths
}

#[test]
fn import_leaves_retain_their_paths_and_local_aliases() -> Result<(), String> {
    for suffix in ["", " fn unfinished("] {
        let bx = format!("use packets as bus; fn read(p: bus::Packet) -> u8 {{ p.data }}{suffix}");
        let parsed = parse_module_with_locations(&bx);
        assert_eq!(parsed.is_ok(), suffix.is_empty());
        for names in [
            SourceBindings::from_bx(&bx, &parsed)?,
            BindingSource::from_bx(parsed)?.bindings(&bx),
            SourceBindings::parse(Path::new("root.bx"), &bx)?,
            SourceBindings::parse(Path::new("untitled"), bx)?,
        ] {
            assert_eq!(imports(&names, "packets", "bus"), ["packets"]);
            assert_eq!(imports(&names, "bus", "bus"), ["packets"; 2]);
        }

        let dslx = format!(
            r#"const pkg = true; const bus = true; import pkg.bus as wire;
use pkg::{{a::Item, b::Item}}; pub type T = (wire::Packet, Item);{suffix}"#
        );
        let parsed = parse_dslx_outline_with_locations(&dslx);
        assert_eq!(parsed.is_ok(), suffix.is_empty());
        for names in [
            SourceBindings::from_dslx(&dslx, &parsed)?,
            SourceBindings::parse(Path::new("root.x"), dslx)?,
        ] {
            let prefix = names.occurrences("pkg").nth(1).unwrap();
            assert!(prefix.binding().is_none());
            assert_eq!(imports(&names, "bus", "wire"), ["pkg.bus"]);
            assert_eq!(imports(&names, "wire", "wire"), ["pkg.bus"; 2]);
            let paths = imports(&names, "Item", "Item");
            assert_eq!(paths, ["pkg::a::Item", "pkg::b::Item", "pkg::b::Item"]);
        }
    }
    Ok(())
}

#[test]
fn deferred_bindings_keep_grouped_import_locations_and_docs() -> Result<(), String> {
    let text = r#"/// Shared helpers.
use device::{math::{mac, Header},
    /// Clock configuration.
    timing as clock};"#;
    let source = BindingSource::from_bx(parse_module_with_locations(text))?;
    let names = source.bindings(text);
    for (leaf, local, qualified, doc) in [
        ("mac", "mac", "device::math::mac", "Shared helpers."),
        ("timing", "clock", "device::timing", "Clock configuration."),
    ] {
        let occurrence = names.occurrences(leaf).next().unwrap();
        let Some(SourceBinding::Imported {
            name,
            import: ImportSpec::Bx { path, offset },
        }) = occurrence.binding()
        else {
            panic!("expected a BX import for {leaf}");
        };
        assert_eq!(name.text(), local);
        assert_eq!(path.components.join("::"), qualified);
        assert_eq!(path.binding(), Some(local));
        assert_eq!(*offset, name.span().start);
        assert_eq!(path.location.as_ref().unwrap().name, name.span());
        assert_eq!(path.location.doc_comment().unwrap().text, doc);
    }
    Ok(())
}

#[test]
fn lexer_failure_leaves_no_bindings_even_for_an_earlier_declaration() {
    let text = "const OK = true; €";
    assert!(BindingSource::from_bx(parse_module_with_locations(text)).is_err());
    for path in ["root.bx", "root.x"] {
        assert!(SourceBindings::parse(Path::new(path), text).is_err());
    }
}

#[test]
fn conflicting_dslx_imports_follow_source_order_during_editing() -> Result<(), String> {
    for (prefix, expected) in [
        ("use a::Item; import b as Item;", ["a::Item", "b", "b"]),
        (
            "import b as Item; use a::Item;",
            ["b", "a::Item", "a::Item"],
        ),
    ] {
        let text = format!("{prefix} pub type T = Item::Ty;");
        let parsed = parse_dslx_outline_with_locations(&text);
        let names = SourceBindings::from_dslx(text, &parsed)?;
        assert_eq!(imports(&names, "Item", "Item"), expected);
    }
    Ok(())
}

#[test]
fn dslx_recovery_keeps_parsed_scopes_but_not_skipped_names() -> Result<(), String> {
    for (suffix, target) in [
        ("import pkg.p as", None),
        ("import pkg.p", None),
        ("const C = p", Some(0)),
        ("const C = p +", Some(0)),
        ("const C = = x.p", None),
        ("impl T { fn f(self) -> bool { self.p } }", None),
        ("fn f(p: bool) -> bool { p", Some(1)),
        ("fn f(p: bool, x: T) -> bool { let bad = ; x.p", None),
    ] {
        let text = format!("const p = true; {suffix}");
        let parsed = parse_dslx_outline_with_locations(&text);
        let names = SourceBindings::from_dslx(text, &parsed)?;
        let occurrences: Vec<_> = names.occurrences("p").collect();
        let actual = match occurrences.last().unwrap().binding() {
            Some(SourceBinding::DefinedHere(name)) => occurrences.iter().position(|&n| n == name),
            None => None,
            _ => panic!("unexpected binding in {suffix}"),
        };
        assert_eq!(actual, target, "{suffix}");
    }
    Ok(())
}

#[test]
fn tuple_indices_are_not_named_receivers() -> Result<(), String> {
    let names = complete("fn f(p: (P, u8)) -> bool { p.0.valid }")?;
    let selector = names.occurrences("valid").next().unwrap();
    assert!(selector.binding().is_none());
    Ok(())
}

#[test]
fn self_refers_to_the_enclosing_impl_target() -> Result<(), String> {
    let source = r#"struct A { x: u8 }
struct B { x: u8 }
impl A { fn copy(self) -> Self { self } }
impl B { fn copy(self) -> Self { self } }"#;
    let bindings = complete(source)?;
    let mut refs = bindings.occurrences("Self");
    for owner in ["A", "B"] {
        let Some(SourceBinding::DefinedHere(target)) = refs.next().unwrap().binding() else {
            panic!("expected a local impl target");
        };
        assert!(Some(target) == bindings.global(owner));
    }
    Ok(())
}

#[test]
fn self_scope_stops_between_impls_and_survives_an_unfinished_method() -> Result<(), String> {
    let source = r#"struct A { x: u8 }
impl A { fn copy(self) -> Self { self } }
struct B { x: Self }
impl B { fn copy(self) -> Self {"#;
    let parsed = parse_module_with_locations(source);
    assert!(parsed.is_err());
    let names = SourceBindings::from_bx(source, &parsed)?;
    let targets = names.occurrences("Self").map(|name| match name.binding() {
        Some(SourceBinding::DefinedHere(target)) => Some(target.text()),
        None => None,
        _ => panic!("unexpected nonlocal Self"),
    });
    assert_eq!(targets.collect::<Vec<_>>(), [Some("A"), None, Some("B")]);
    Ok(())
}

#[test]
fn fields_and_methods_are_separate_per_owner_across_impls() -> Result<(), String> {
    let source = r#"struct A { value: u8 }
struct B { value: u8 }
impl A { fn value(self) -> Self { self } }
impl B { fn value(self) -> Self { self } }
impl A { fn copy(self) -> Self { self } }"#;
    for suffix in ["", " fn unfinished("] {
        let text = format!("{source}{suffix}");
        let parsed = parse_module_with_locations(&text);
        assert_eq!(parsed.is_ok(), suffix.is_empty());
        let names = SourceBindings::from_bx(text, &parsed)?;
        let a = names.global("A").unwrap();
        let b = names.global("B").unwrap();
        let values: Vec<_> = names.occurrences("value").collect();
        assert!(a.declared_member("value") == Some(values[0]));
        assert!(b.declared_member("value") == Some(values[1]));
        assert!(a.declared_method("value") == Some(values[2]));
        assert!(b.declared_method("value") == Some(values[3]));
        assert!(values[0].declaring_type() == Some(a));
        assert!(values[3].declaring_type() == Some(b));
        let copy = a.declared_method("copy").unwrap();
        assert!(copy.declaring_type() == Some(a));
        assert!(copy.written_type() == names.occurrences("Self").last());
        assert!(a.declared_member("copy").is_none());
        assert!(b.declared_method("copy").is_none());
        let impl_target = names.occurrences("A").nth(1).unwrap();
        assert!(impl_target.declared_member("value").is_none());
        assert!(impl_target.declared_method("value").is_none());
    }
    Ok(())
}

#[test]
fn implementations_preserve_empty_and_unfinished_blocks_in_source_order() -> Result<(), String> {
    let source = r#"struct A {}
struct B {}
impl A {}
impl B { fn copy(self) -> Self { self } }
impl A { fn copy(self) -> Self {"#;
    let parsed = parse_module_with_locations(source);
    assert!(parsed.is_err());
    let names = SourceBindings::from_bx(source, &parsed)?;
    let blocks: Vec<_> = names.occurrences("impl").collect();
    let a = names.global("A").unwrap();
    let b = names.global("B").unwrap();
    assert!(
        a.implementations()
            .map(|d| d.name())
            .eq([blocks[0], blocks[2]])
    );
    assert!(b.implementations().map(|d| d.name()).eq([blocks[1]]));
    Ok(())
}

#[test]
fn impl_methods_belong_to_the_struct_even_with_a_conflicting_constant() -> Result<(), String> {
    let names = complete("struct P {} const P = true; impl P { fn f(self) -> Self { self } }")?;
    let mut occurrences = names.occurrences("P");
    let ty = occurrences.next().unwrap();
    let constant = occurrences.next().unwrap();
    assert!(ty.declared_method("f").is_some());
    assert!(constant.declared_method("f").is_none());
    assert_eq!(ty.implementations().count(), 1);
    assert!(constant.implementations().next().is_none());
    let result = names.occurrences("Self").next().unwrap();
    assert!(matches!(result.binding(), Some(SourceBinding::DefinedHere(name)) if name == ty));
    Ok(())
}

#[test]
fn bx_and_dslx_keep_declared_members_and_written_type_occurrences() -> Result<(), String> {
    let source = r#"enum Mode: u1 { Idle = 0, Busy = 1 }
struct Packet<T: type, N: u32> { mode: Mode, data: T[N] }
fn state(p: Packet<u8, 8>) -> Mode { p.mode }"#;
    for suffix in ["", " fn unfinished("] {
        let text = format!("{source}{suffix}");
        let bx = parse_module_with_locations(&text);
        let dslx = parse_dslx_outline_with_locations(&text);
        assert_eq!(bx.is_ok(), suffix.is_empty());
        assert_eq!(dslx.is_ok(), suffix.is_empty());
        for names in [
            SourceBindings::from_bx(text.as_str(), &bx)?,
            SourceBindings::from_dslx(text.as_str(), &dslx)?,
        ] {
            let packet = names.global("Packet").unwrap();
            let mode = names.global("Mode").unwrap();
            assert!(packet.declared_member("T").is_none());
            assert!(packet.declared_member("N").is_none());
            assert!(packet.declared_member("Busy").is_none());
            let busy = names.occurrences("Busy").next().unwrap();
            assert!(mode.declared_member("Busy") == Some(busy));
            assert!(busy.declaring_type() == Some(mode));
            assert!(mode.declared_method("Busy").is_none());

            let field = packet.declared_member("mode").unwrap();
            let state = names.global("state").unwrap();
            let param = names.occurrences("p").next().unwrap();
            assert!(field.written_type() == names.occurrences("Mode").nth(1));
            assert!(state.written_type() == names.occurrences("Mode").nth(2));
            assert!(param.written_type() == names.occurrences("Packet").nth(1));
            assert!(param.declared_member("mode").is_none());
            assert!(param.declaring_type().is_none());
        }
    }
    Ok(())
}

#[test]
fn dslx_constants_keep_qualified_types_and_initializers_distinct() -> Result<(), String> {
    let source = r#"import wire;
const DEFAULT = wire::make();
const TYPED: wire::Packet = DEFAULT;"#;
    let parsed = parse_dslx_outline_with_locations(source);
    parsed.as_ref().map_err(ToString::to_string)?;
    let names = SourceBindings::from_dslx(source, &parsed)?;
    let default = names.global("DEFAULT").unwrap();
    let typed = names.global("TYPED").unwrap();
    assert!(default.written_type().is_none());
    assert_eq!(default.initializer_name().unwrap().text(), "make");
    assert_eq!(typed.written_type().unwrap().text(), "Packet");
    assert!(typed.initializer_name().is_none());
    Ok(())
}

#[test]
fn only_an_unannotated_single_binding_exposes_its_initializer_name() -> Result<(), String> {
    let source = r#"struct Packet { valid: bool }
impl Packet { fn copy(self) -> Self { self } }
fn f(p: Packet, pair: (Packet, Packet)) -> Packet {
    let inferred = (p.copy());
    let typed: Packet = inferred;
    let Packet { valid: flag }: Packet = p;
    let explicit: bool = flag;
    let projected = pair.0;
    let (first, _) = pair;
    typed
}"#;
    let names = complete(source)?;
    let inferred = names.occurrences("inferred").next().unwrap();
    assert!(inferred.written_type().is_none());
    assert!(inferred.initializer_name() == names.occurrences("copy").nth(1));
    let typed = names.occurrences("typed").next().unwrap();
    assert_eq!(typed.written_type().unwrap().text(), "Packet");
    assert!(typed.initializer_name().is_none());
    for spelling in ["flag", "explicit", "first", "projected"] {
        let binding = names.occurrences(spelling).next().unwrap();
        assert!(binding.written_type().is_none(), "{spelling}");
        assert!(binding.initializer_name().is_none(), "{spelling}");
    }
    Ok(())
}

#[test]
fn written_members_keep_duplicates_but_not_type_parameters() -> Result<(), String> {
    let source = "struct Pair<T: type> { x: T, x: T } enum Mode: u1 { A = 0, A = 1 }";
    for suffix in ["", " fn"] {
        let text = format!("{source}{suffix}");
        for names in [
            SourceBindings::from_bx(&text, &parse_module_with_locations(&text))?,
            SourceBindings::from_dslx(&text, &parse_dslx_outline_with_locations(&text))?,
        ] {
            let declarations: Vec<_> = names
                .items()
                .flat_map(|item| std::iter::once(item).chain(item.children()))
                .map(|decl| (decl.name().text(), decl.form()))
                .collect();
            assert_eq!(
                declarations,
                [
                    ("Pair", Form::Struct),
                    ("x", Form::Field),
                    ("x", Form::Field),
                    ("Mode", Form::Enum),
                    ("A", Form::Variant),
                    ("A", Form::Variant),
                ]
            );
        }
    }
    Ok(())
}

#[test]
fn unfinished_file_preserves_items_and_qualified_names() -> Result<(), String> {
    let source = r#"pub struct Packet<T> { data: T }
struct Word { value: u8 }
impl Word { pub fn get(self) -> u8 { self.value } }
enum Mode: u1 { Idle = 0, Busy = 1 }
type Byte = u8;
pub const STEP = u8:1;
extern fn hw::load() -> Byte;
#[test] fn smoke() {}
#[quickcheck] fn check(x: bool) -> bool { x }
fn read(x: Word) -> Byte { x.get() }"#;
    let complete = complete(source)?;
    let text = format!("{source}\nfn");
    let parsed = parse_module_with_locations(&text);
    assert!(parsed.is_err());
    let prefix = SourceBindings::from_bx(text, &parsed)?;
    for name in ["Packet", "Word", "Mode", "Byte", "STEP", "hw::load", "read"] {
        assert_eq!(
            prefix.global(name).unwrap().span(),
            complete.global(name).unwrap().span()
        );
    }
    for names in [&complete, &prefix] {
        let forms: Vec<_> = names.items().map(|item| item.form()).collect();
        assert_eq!(
            forms,
            [
                Form::Struct,
                Form::Struct,
                Form::Impl,
                Form::Enum,
                Form::TypeAlias,
                Form::Constant,
                Form::Extern,
                Form::Test,
                Form::Quickcheck,
                Form::Function,
            ]
        );
        let external = names.global("hw::load").unwrap().declaration().unwrap();
        assert_eq!(external.name().text(), "load");
        assert_eq!(external.qualifier().unwrap().text(), "hw");
    }
    Ok(())
}

#[test]
fn incomplete_method_keeps_its_written_impl_and_local_bindings() -> Result<(), String> {
    let source = r#"struct Word { value: u8 }
impl Word { fn first(self) -> u8 { self.value } }
impl Word {
    /// Read this word.
    pub fn get(self) -> Self {
        let copy = (self);
        copy.get("#;
    let names = SourceBindings::from_bx(source, &parse_module_with_locations(source))?;
    let owner = names.global("Word").unwrap();
    let mut impls = names.items().filter(|d| d.form() == Form::Impl);
    let first = impls.next().unwrap();
    let second = impls.next().unwrap();
    assert_eq!(
        first
            .children()
            .map(|m| m.name().text())
            .collect::<Vec<_>>(),
        ["first"]
    );
    assert!(second.impl_target() == names.occurrences("Word").nth(2));
    let mut children = second.children();
    let method = children.next().unwrap();
    assert!(children.next().is_none());
    assert!(owner.declared_method("get") == Some(method.name()));
    assert!(names.global("get").is_none());
    assert_eq!(method.form(), Form::Method);
    assert_eq!(method.extent().end, names.locations().tokens.len());
    assert_eq!(method.signature(), "pub fn get(self) -> Self");
    assert_eq!(method.leading_comment().unwrap().text, "Read this word.");
    let selector = names.name_at(source.rfind("get(").unwrap()).unwrap();
    assert!(selector.declaration().is_none());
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
    assert_eq!(local.declaration().unwrap().form(), Form::Binding);
    assert_eq!(local.initializer_name().unwrap().text(), "self");
    Ok(())
}

#[test]
fn unparsed_selectors_do_not_resolve_to_unrelated_globals() -> Result<(), String> {
    let source = "const valid = true; fn f(p: P) -> bool { let x = valid; let bad = ; p.valid }";
    let parsed = parse_module_with_locations(source);
    assert!(parsed.is_err());
    let names = SourceBindings::from_bx(source, &parsed)?;
    let valid = names.global("valid").unwrap();
    let uses: Vec<_> = names.occurrences("valid").collect();
    assert!(matches!(uses[1].binding(), Some(SourceBinding::DefinedHere(id)) if id == valid));
    assert!(uses[2].binding().is_none());
    Ok(())
}

#[test]
fn unsupported_dslx_body_keeps_later_declarations_without_guessing_bindings() -> Result<(), String>
{
    let source = r#"const valid = true;
fn native(p: Packet) -> bool { let s = `a DSLX string`; p.valid }
pub const DEFAULT = Packet { valid: true };"#;
    let parsed = parse_dslx_outline_with_locations(source);
    parsed.as_ref().map_err(ToString::to_string)?;
    let names = SourceBindings::from_dslx(source, &parsed)?;
    let selector = names.occurrences("valid").nth(1).unwrap();
    assert!(selector.binding().is_none());
    let default = names.global("DEFAULT").unwrap();
    assert_eq!(default.initializer_name().unwrap().text(), "Packet");
    Ok(())
}

#[test]
fn a_local_named_self_is_not_a_method_receiver() -> Result<(), String> {
    let source = "struct P { field: u8 } fn read(p: P) -> u8 { let self = p; self.field }";
    let names = complete(source)?;
    let local = names.occurrences("self").next().unwrap();
    assert!(local.written_type().is_none());
    assert_eq!(local.initializer_name().unwrap().text(), "p");
    Ok(())
}

#[test]
fn discards_have_no_binding_even_during_recovery() -> Result<(), String> {
    let prefix = r#"struct S { x: u8 }
fn f(_: u8, _: bool, s: S) -> u8 {
    let S { x: _ } = s;
    let (_, x) = (u8:1, u8:2);
    let _ = unroll_for! (_, a) in u8:0..1 { a }(x);
    map([x], |_| match x { _ => x })[0]
}"#;
    for (suffix, count) in [("", 8), (" fn _() {}", 9), (" type _ = u8;", 9)] {
        let source = format!("{prefix}{suffix}");
        let parsed = parse_module_with_locations(&source);
        assert_eq!(parsed.is_ok(), suffix.is_empty(), "{source}");
        let names = SourceBindings::from_bx(source, &parsed)?;
        assert!(names.global("_").is_none());
        assert_eq!(names.occurrences("_").count(), count);
        for occurrence in names.occurrences("_") {
            assert!(occurrence.declaration().is_none());
            assert!(occurrence.binding().is_none());
        }
    }
    Ok(())
}

#[test]
fn scoped_names_do_not_capture_unrelated_occurrences() -> Result<(), String> {
    for (source, name, expected) in [
        // A let shadows the callee after its initializer, a register before
        // its reset. Even an invalid call refers to the nearest binding.
        (
            "extern fn chip(x: u8) -> u8; block b(clk, data: u8) -> u8 { let chip = chip(data); chip(chip) }",
            "chip",
            vec![Some(0), Some(1), Some(0), Some(1), Some(1)],
        ),
        (
            "extern fn chip(x: u8) -> u8; block b(clk) -> u8 { reg chip: u8 = chip(u8:0); chip }",
            "chip",
            vec![Some(0), Some(1), Some(1), Some(1)],
        ),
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
        // Only the initializer sees the extern; the local hides its qualifier
        // both in a direct call and in a named map callback.
        (
            "extern fn hw::load(x: u8) -> u8; fn f(x: u8) -> u8 { let hw = hw::load(x); hw::load(x) + map([x], hw::load)[0] }",
            "load",
            vec![Some(0), Some(0), None, None],
        ),
        // The callback hides the qualifier only after its own signature.
        (
            "extern fn hw::width() -> u32; fn f<hw: fn(uN[hw::width()]) -> u8>() -> u32 { hw::width() }",
            "width",
            vec![Some(0), Some(0), None],
        ),
        // The implicit Self hides the extern qualifier only inside the impl.
        (
            r#"extern fn Self::load(x: u8) -> u8;
struct A { x: u8 }
impl A { fn get(self) -> u8 { const if true { self.x } else { Self::load(self.x) } } }
block other(clk, x: u8) -> u8 { Self::load(x) }"#,
            "load",
            vec![Some(0), None, Some(0)],
        ),
        // Underscore-prefixed names still shadow earlier declarations.
        (
            "fn _op(x: u8, y: u8) -> u8 { x + y } block lane<_op: fn(u8) -> u8>(clk, x: u8) -> u8 { _op(x) }",
            "_op",
            vec![Some(0), Some(1), Some(1)],
        ),
        (
            "fn _step<N: u32>(x: u8) -> u8 { x } fn run(_step: u8) -> u8 { map([u8:0], _step<1>)[0] }",
            "_step",
            vec![Some(0), Some(1), Some(1)],
        ),
        (
            "type _Word = u16; fn f(x: u8) -> u8[1] { type _Word = u8; map([x], |_: _Word| -> _Word { _Word:42 }) }",
            "_Word",
            vec![Some(0), Some(1), Some(1), Some(1), Some(1)],
        ),
    ] {
        let names = complete(source)?;
        let occurrences: Vec<_> = names.occurrences(name).collect();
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
