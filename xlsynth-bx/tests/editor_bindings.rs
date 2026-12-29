// SPDX-License-Identifier: Apache-2.0

//! Editor clients look up checked let types by declaration token in the
//! source snapshot that supplied the syntax.

use std::collections::BTreeMap;
use std::path::Path;
use xlsynth_bx::ast::Type;
use xlsynth_bx::{EditorSeverity, ImportOptions, check_editor_source};

const U8: Type = Type::Bits {
    signed: false,
    width: 8,
};

/// Query every token so an observation on a use or field label fails the test.
fn observed_types(source: &str) -> Result<Vec<(&str, Type)>, String> {
    let path = Path::new("root.bx");
    let check = check_editor_source(source, path, &ImportOptions::default(), &BTreeMap::new());
    assert_eq!(check.diagnostics, []);
    let map = check.parsed?.locations;
    Ok((0..map.tokens.len())
        .filter_map(|id| {
            let ty = check.binding_types.get(path, id)?;
            assert!(map.declarations.contains_key(&id));
            Some((map.word(source, id), ty.clone()))
        })
        .collect())
}

#[test]
fn function_and_block_lets_keep_their_own_types_across_shadowing() -> Result<(), String> {
    for kind in ["fn", "#[allow(combinational_block)] block"] {
        let source = format!(
            r#"struct Packet {{ payload: u8, valid: bool, tag: u8 }}
{kind} read(p: Packet) -> u8 {{
    let copy = p;
    let Packet {{ valid, payload: data, tag: _ }} = copy;
    let (word, (.., flag)) = (data, (p.tag, valid));
    let copy = flag;
    let fallback = 1;
    if copy {{ word }} else {{ fallback }}
}}"#
        );
        assert_eq!(
            observed_types(&source)?,
            [
                ("copy", Type::Named("Packet".into())),
                ("valid", Type::Bool),
                ("data", U8),
                ("word", U8),
                ("flag", Type::Bool),
                ("copy", Type::Bool),
                ("fallback", U8),
            ]
        );
    }
    Ok(())
}

#[test]
fn deferred_wires_and_repeated_unrolled_lets_use_their_written_names() -> Result<(), String> {
    let source = r#"#[allow(combinational_block)]
block lanes(xs: u8[2]) -> u8[2] {
    let inputs: u8[2];
    inputs = xs;
    unroll_map! x in inputs {
        let pending: u8;
        let value = pending;
        pending = x;
        value
    }
}"#;
    let array = Type::Array {
        element: Box::new(U8),
        size: 2,
    };
    assert_eq!(
        observed_types(source)?,
        [("inputs", array), ("pending", U8), ("value", U8)]
    );
    Ok(())
}

#[test]
fn unrolled_bindings_must_agree_across_all_iterations() -> Result<(), String> {
    let source = r#"fn f(x: u8) -> u8 {
    unroll_for! (i, a) in u32:0..u32:3 {
        let part = x as uN[i + u32:1];
        let byte = part as u8;
        a + byte
    }(u8:0)
}"#;
    assert_eq!(observed_types(source)?, [("byte", U8)]);
    Ok(())
}

#[test]
fn specializations_must_agree_on_each_binding_independently() -> Result<(), String> {
    let template = r#"fn tag<T>(x: T) -> (T, bool) {
    let payload = x;
    let valid = true;
    (payload, valid)
}"#;
    let first = format!("{template}\nfn first(x: u8) -> (u8, bool) {{ tag(x) }}");
    let both = format!("{first}\nfn second(x: bool) -> (bool, bool) {{ tag(x) }}");
    assert_eq!(observed_types(template)?, []);
    assert_eq!(
        observed_types(&first)?,
        [("payload", U8), ("valid", Type::Bool)]
    );
    assert_eq!(observed_types(&both)?, [("valid", Type::Bool)]);
    Ok(())
}

#[test]
fn a_failed_check_publishes_no_types_even_for_earlier_bodies() -> Result<(), String> {
    let source = r#"fn good(x: u8) -> u8 { let y = x; y }
fn bad() -> u8 { let flag = true; flag }"#;
    let path = Path::new("root.bx");
    let check = check_editor_source(source, path, &ImportOptions::default(), &BTreeMap::new());
    assert_eq!(check.diagnostics.len(), 1);
    assert_eq!(check.diagnostics[0].severity, EditorSeverity::Error);
    let map = check.parsed?.locations;
    assert!((0..map.tokens.len()).all(|id| check.binding_types.get(path, id).is_none()));
    Ok(())
}

#[test]
fn imported_names_use_their_own_source_maps() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("root.bx");
    let a = dir.path().join("a.bx");
    let b = dir.path().join("b.bx");
    let library = |ty: &str| format!("pub fn id(x: {ty}) -> {ty} {{ let y = x; y }}");
    let open = BTreeMap::from([(a.clone(), library("u8")), (b.clone(), library("bool"))]);
    let source = "use a; use b; fn f() -> (u8, bool) { (a::id(u8:1), b::id(true)) }";
    let check = check_editor_source(source, &root, &ImportOptions::default(), &open);
    assert_eq!(check.diagnostics, []);
    let mut ids = Vec::new();
    for (file, expected) in [(&a, U8), (&b, Type::Bool)] {
        let import = &check.imports[file];
        let map = &import.parsed.as_ref().unwrap().locations;
        let id = map
            .declarations
            .keys()
            .copied()
            .find(|&i| map.word(&import.text, i) == "y")
            .unwrap();
        assert_eq!(check.binding_types.get(file, id), Some(&expected));
        assert_eq!(check.binding_types.get(&root, id), None);
        ids.push(id);
    }
    assert_eq!(ids[0], ids[1]);
    Ok(())
}

#[test]
fn nominal_types_resolve_to_bx_declarations() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("root.bx");
    let bus = dir.path().join("bus.bx");
    let library = r#"struct Packet<T> { data: T }
pub type Frame = Packet<u8>;
pub enum State: u1 { Idle = 0, Busy = 1 }"#;
    let source = r#"use bus as b;
struct Packet { valid: bool }
fn read(frame: b::Frame, packet: Packet, state: b::State) -> bool {
    let (remote, local, mode, flag) = (frame, packet, state, true);
    flag
}"#;
    let open = BTreeMap::from([(bus.clone(), library.to_owned())]);
    let check = check_editor_source(source, &root, &ImportOptions::default(), &open);
    assert_eq!(check.diagnostics, []);
    let tree = check.parsed?;
    let imported = &check.imports[&bus].parsed.as_ref().unwrap().value;
    let remote = imported.structs[0].location.as_ref().unwrap().name_token;
    let local = tree.value.structs[0].location.as_ref().unwrap().name_token;
    let mode = imported.enums[0].location.as_ref().unwrap().name_token;
    let bindings: Vec<_> = tree
        .locations
        .declarations
        .keys()
        .filter_map(|&id| {
            let ty = check.binding_types.get(&root, id)?;
            let definition = check.binding_types.definition(ty);
            Some((
                tree.locations.word(source, id),
                definition.map(|d| (&d.file, d.name_token)),
            ))
        })
        .collect();
    assert_eq!(
        bindings,
        [
            ("remote", Some((&bus, remote))),
            ("local", Some((&root, local))),
            ("mode", Some((&bus, mode))),
            ("flag", None),
        ]
    );
    Ok(())
}

#[test]
fn abstract_and_unselected_bodies_supply_no_binding_types() -> Result<(), String> {
    let source = r#"fn apply<F: fn(u8) -> u8>(x: u8) -> u8 {
    let abstract_result = F(x);
    abstract_result
}
fn f(x: u8) -> u8 {
    const if true { let selected = x; selected } else { let skipped = x; skipped }
}"#;
    assert_eq!(observed_types(source)?, [("selected", U8)]);
    Ok(())
}

#[test]
fn constructor_fields_and_erased_scopes_keep_committed_types() -> Result<(), String> {
    let source = r#"struct Wrap<T> { value: T }
fn read<T>(wrapped: Wrap<T>, witness: T) -> T { wrapped.value }
fn f(x: u8) -> u8 {
    const_assert!({ let ok = true; ok });
    read(Wrap { value: { let item = 1; item } }, x)
}"#;
    assert_eq!(observed_types(source)?, [("ok", Type::Bool), ("item", U8)]);
    Ok(())
}

#[test]
fn deferred_constructor_keeps_bindings_in_a_reused_map_lane() -> Result<(), String> {
    // zero!() needs the second argument's type. By then the checker has
    // already processed the only lane's lets and will not visit them again.
    let source = r#"struct Wrap<T> { value: T }
fn read<T>(wrapped: Wrap<T>, witness: T) -> bool { true }
fn f(xs: u8[1]) -> bool {
    read(Wrap { value: unroll_map! x in xs { let kept = x; zero!() } }, xs)
}"#;
    assert_eq!(observed_types(source)?, [("kept", U8)]);
    Ok(())
}

#[test]
fn deferred_calls_contribute_only_when_the_specialization_is_used() -> Result<(), String> {
    // The first attempt checks project and leaf at u1 before zero!() forces
    // the constructor to wait for the second argument. The retry uses u8.
    let source = r#"struct Pair<A, B> { left: A, right: B }
fn leaf<T>(x: T) -> T { let inner = x; inner }
fn project<T>(p: (T, u8)) -> T { let captured = leaf(p.0); captured }
fn read<T>(pair: Pair<T, u8>, witness: T) -> bool { true }"#;
    let call = "read(Pair { left: project((1, u8:0)), right: zero!() }, u8:1)";
    let function = format!("{source}\nfn f() -> bool {{ {call} }}");
    let constant = format!("{source}\nconst VALUE = {call};");
    for program in [&function, &constant] {
        assert_eq!(observed_types(program)?, [("inner", U8), ("captured", U8)]);
    }

    // A later call can still reuse the cached u1 specialization.
    let both = format!("{function}\nfn g(x: u1) -> u1 {{ project((x, u8:0)) }}");
    assert_eq!(observed_types(&both)?, []);
    Ok(())
}

#[test]
fn private_inference_does_not_conflict_with_the_actual_specialization() -> Result<(), String> {
    // Inferring the unused callback body probes flag(bool). Only flag(u8)
    // is instantiated by the program, so captured has one concrete type.
    let source = r#"struct Flag { enabled: bool }
fn flag<T>(x: T) -> Flag {
    let captured = x;
    Flag { enabled: true }
}
fn unused<F: fn(u8) -> u8>(x: u8) -> u8 {
    let probe: Flag = flag(true);
    let one = 1;
    const if true { F(one) } else { x }
}
fn main(x: u8) -> Flag { flag(x) }"#;
    assert_eq!(observed_types(source)?, [("captured", U8)]);
    Ok(())
}
