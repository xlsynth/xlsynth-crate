// SPDX-License-Identifier: Apache-2.0

//! Query written names in a single source snapshot, without checking the
//! module or resolving its imports on disk.

use xlsynth_bx::{
    ImportSpec, SourceBinding, SourceBindings, parse_dslx_outline_with_locations,
    parse_module_with_locations,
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
        let names = SourceBindings::from_bx(bx, &parsed)?;
        assert_eq!(imports(&names, "packets", "bus"), ["packets"]);
        assert_eq!(imports(&names, "bus", "bus"), ["packets"; 2]);

        let dslx = format!(
            r#"const pkg = true; const bus = true; import pkg.bus as wire;
use pkg::{{a::Item, b::Item}}; pub type T = (wire::Packet, Item);{suffix}"#
        );
        let parsed = parse_dslx_outline_with_locations(&dslx);
        assert_eq!(parsed.is_ok(), suffix.is_empty());
        let names = SourceBindings::from_dslx(dslx, &parsed)?;
        let prefix = names.occurrences("pkg").nth(1).unwrap();
        assert!(prefix.binding().is_none());
        assert_eq!(imports(&names, "bus", "wire"), ["pkg.bus"]);
        assert_eq!(imports(&names, "wire", "wire"), ["pkg.bus"; 2]);
        let paths = imports(&names, "Item", "Item");
        assert_eq!(paths, ["pkg::a::Item", "pkg::b::Item", "pkg::b::Item"]);
    }
    Ok(())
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
