// SPDX-License-Identifier: Apache-2.0

//! Query binding declarations and member uses by token in the source
//! snapshot that supplied the syntax.

use std::collections::BTreeMap;
use std::path::Path;
use xlsynth_bx::ast::{Expr, Type};
use xlsynth_bx::{DiagnosticSeverity, ImportOptions, analyze_source};

const U1: Type = Type::Bits {
    signed: false,
    width: 1,
};
const U8: Type = Type::Bits {
    signed: false,
    width: 8,
};

/// Query every token so an observation on a use or field label fails the test.
fn observed_types(source: &str) -> Result<Vec<(&str, Type)>, String> {
    let path = Path::new("root.bx");
    let check = analyze_source(source, path, &ImportOptions::default(), &BTreeMap::new());
    assert_eq!(check.diagnostics, []);
    let map = check.parsed?.locations;
    Ok((0..map.tokens.len())
        .filter_map(|id| {
            let ty = check.facts.binding_type(path, id)?;
            assert!(map.declarations.contains_key(&id));
            Some((map.word(source, id), ty.clone()))
        })
        .collect())
}

#[test]
fn function_and_block_bindings_keep_their_own_types_across_shadowing() -> Result<(), String> {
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
                ("p", Type::Named("Packet".into())),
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
        [
            ("xs", array.clone()),
            ("inputs", array),
            ("pending", U8),
            ("value", U8),
        ]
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
    assert_eq!(observed_types(source)?, [("x", U8), ("byte", U8)]);
    Ok(())
}

#[test]
fn specializations_must_agree_on_each_binding_independently() -> Result<(), String> {
    for kind in ["fn", "#[allow(combinational_block)] block"] {
        let template = format!(
            r#"{kind} tag<T>(x: T) -> (T, bool) {{
    let payload = x;
    let valid = true;
    (payload, valid)
}}"#
        );
        let first =
            format!("{template}\n{kind} first(a: u8) -> u8 {{ let (one, _) = tag(a); one }}");
        let both = format!("{first}\n{kind} second(b: u1) -> u1 {{ let (two, _) = tag(b); two }}");
        assert_eq!(observed_types(&template)?, []);
        assert_eq!(
            observed_types(&first)?,
            [
                ("x", U8),
                ("payload", U8),
                ("valid", Type::Bool),
                ("a", U8),
                ("one", U8),
            ]
        );
        // Only x and payload conflict across specializations.
        assert_eq!(
            observed_types(&both)?,
            [
                ("valid", Type::Bool),
                ("a", U8),
                ("one", U8),
                ("b", U1),
                ("two", U1),
            ]
        );
    }
    Ok(())
}

#[test]
fn a_failed_check_publishes_no_types_even_for_earlier_bodies() -> Result<(), String> {
    let source = r#"struct Packet { data: u8 }
impl Packet { fn copy(self) -> Self { self } }
fn good(x: Packet) -> u8 { let y = x.copy().data; y }
fn bad() -> u8 { let flag = true; flag }"#;
    let path = Path::new("root.bx");
    let check = analyze_source(source, path, &ImportOptions::default(), &BTreeMap::new());
    assert_eq!(check.diagnostics.len(), 1);
    assert_eq!(check.diagnostics[0].severity, DiagnosticSeverity::Error);
    let map = check.parsed?.locations;
    assert!((0..map.tokens.len()).all(|id| check.facts.binding_type(path, id).is_none()));
    assert!((0..map.tokens.len()).all(|id| check.facts.member_at(path, id).is_none()));
    Ok(())
}

#[test]
fn builtin_calls_have_no_member_declaration() -> Result<(), String> {
    let source = r#"#[derive(ToBits)]
struct Packet { data: u8 }
fn pack(p: Packet) -> u8 { p.to_bits() }"#;
    let path = Path::new("root.bx");
    let check = analyze_source(source, path, &ImportOptions::default(), &BTreeMap::new());
    assert_eq!(check.diagnostics, []);
    let map = check.parsed?.locations;
    assert!((0..map.tokens.len()).all(|id| check.facts.member_at(path, id).is_none()));
    Ok(())
}

#[test]
fn method_selections_compare_declarations_and_results_across_modules()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("root.bx");
    let reader = dir.path().join("reader.bx");
    let a = dir.path().join("a.bx");
    let b = dir.path().join("b.bx");
    // Same nominal spelling and declaration tokens, different source files.
    let packet = r#"pub struct Packet { valid: bool }
impl Packet {
    pub fn copy(self) -> Self { self }
    pub fn ready(self) -> bool { self.valid }
}"#;
    let overlays = BTreeMap::from([
        (a.clone(), packet.to_owned()),
        (b, packet.to_owned()),
        (
            reader.clone(),
            "pub fn read<T>(p: T) -> bool { p.copy().ready() }".to_owned(),
        ),
    ]);
    let first = "use reader; use a; fn one(p: a::Packet) -> bool { reader::read(p) }";
    let both = format!("{first}\nuse b; fn two(p: b::Packet) -> bool {{ reader::read(p) }}");
    for (source, shared) in [(first, false), (both.as_str(), true)] {
        let analysis = analyze_source(source, &root, &ImportOptions::default(), &overlays);
        assert_eq!(analysis.diagnostics, []);
        let tree = &analysis.imports[&reader].parsed.as_ref().unwrap().value;
        let Expr::MethodCall {
            name: ready, args, ..
        } = &tree.functions[0].body
        else {
            panic!("expected .ready()");
        };
        let Expr::MethodCall { name: copy, .. } = &args[0] else {
            panic!("expected .copy()");
        };
        let facts = &analysis.facts;
        let copy = facts
            .member_at(&reader, copy.location.as_ref().unwrap().name_token)
            .unwrap();
        let ready = facts
            .member_at(&reader, ready.location.as_ref().unwrap().name_token)
            .unwrap();
        assert_eq!(ready.ty, Some(Type::Bool));
        if shared {
            assert_eq!(copy.definition, None);
            assert_eq!(ready.definition, None);
            assert_eq!(copy.ty, None);
        } else {
            let module = &analysis.imports[&a].parsed.as_ref().unwrap().value;
            for (selection, method) in [(copy, &module.functions[0]), (ready, &module.functions[1])]
            {
                let target = selection.definition.as_ref().unwrap();
                assert_eq!(target.file, a);
                assert_eq!(
                    target.name_token,
                    method.location.as_ref().unwrap().name_token
                );
            }
            let ty = facts.type_definition(copy.ty.as_ref().unwrap()).unwrap();
            assert_eq!(ty.file, a);
            assert_eq!(
                ty.name_token,
                module.structs[0].location.as_ref().unwrap().name_token
            );
        }
    }
    Ok(())
}

#[test]
fn field_declaration_and_result_type_agree_independently() -> Result<(), Box<dyn std::error::Error>>
{
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("root.bx");
    let library = dir.path().join("reader.bx");
    let a = dir.path().join("a.bx");
    let b = dir.path().join("b.bx");
    // Identical declaration tokens in different files are distinct fields.
    let packet = "pub struct Packet { data: u8 }";
    let reader = r#"pub struct Wrap<T> { item: T }
pub fn read<T>(w: Wrap<T>) -> u8 { w.item.data }"#;
    let open = BTreeMap::from([
        (library.clone(), reader.to_owned()),
        (a.clone(), packet.to_owned()),
        (b.clone(), packet.to_owned()),
    ]);
    let first = r#"use reader;
use a;
fn one(w: reader::Wrap<a::Packet>) -> u8 { reader::read(w) }"#;
    let both =
        format!("{first}\nuse b; fn two(w: reader::Wrap<b::Packet>) -> u8 {{ reader::read(w) }}");
    // A reflected DSLX field has no BX source site. It must still count
    // against agreement with a::Packet.data.
    std::fs::write(dir.path().join("wire.x"), packet)?;
    let mixed = both.replace("use b;", "use wire as b;");
    for (source, shared) in [
        (first, false),
        (both.as_str(), true),
        (mixed.as_str(), true),
    ] {
        let check = analyze_source(source, &root, &ImportOptions::default(), &open);
        assert_eq!(check.diagnostics, []);
        let tree = check.imports[&library].parsed.as_ref().unwrap();
        let Expr::Field { name: outer, value } = &tree.value.functions[0].body else {
            panic!("expected .data");
        };
        let Expr::Field { name: inner, .. } = value.as_ref() else {
            panic!("expected .item");
        };
        let types = &check.facts;
        let item = types
            .member_at(&library, inner.location.as_ref().unwrap().name_token)
            .unwrap();
        let data = types
            .member_at(&library, outer.location.as_ref().unwrap().name_token)
            .unwrap();
        let field = tree.value.structs[0].fields[0].location.as_ref().unwrap();
        let definition = item.definition.as_ref().unwrap();
        assert_eq!(definition.file, library);
        assert_eq!(definition.name_token, field.name_token);
        assert_eq!(data.ty, Some(U8));
        if shared {
            assert_eq!(item.ty, None);
            assert_eq!(data.definition, None);
        } else {
            let packet = &check.imports[&a].parsed.as_ref().unwrap().value.structs[0];
            let packet_type = types.type_definition(item.ty.as_ref().unwrap()).unwrap();
            assert_eq!(packet_type.file, a);
            assert_eq!(
                packet_type.name_token,
                packet.location.as_ref().unwrap().name_token
            );
            let definition = data.definition.as_ref().unwrap();
            assert_eq!(definition.file, a);
            assert_eq!(
                definition.name_token,
                packet.fields[0].location.as_ref().unwrap().name_token
            );
        }
    }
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
    let check = analyze_source(source, &root, &ImportOptions::default(), &open);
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
        assert_eq!(check.facts.binding_type(file, id), Some(&expected));
        assert_eq!(check.facts.binding_type(&root, id), None);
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
    let check = analyze_source(source, &root, &ImportOptions::default(), &open);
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
            let ty = check.facts.binding_type(&root, id)?;
            let definition = check.facts.binding_type_definition(&root, id);
            assert_eq!(definition, check.facts.type_definition(ty));
            Some((
                tree.locations.word(source, id),
                definition.map(|d| (&d.file, d.name_token)),
            ))
        })
        .collect();
    assert_eq!(
        bindings,
        [
            ("frame", Some((&bus, remote))),
            ("packet", Some((&root, local))),
            ("state", Some((&bus, mode))),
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
    let source = r#"fn apply<F: fn(u8) -> u8>(arg: u8) -> u8 {
    let abstract_result = F(arg);
    abstract_result
}
fn f(x: u8) -> u8 {
    const if true { let selected = x; selected } else { let skipped = x; skipped }
}"#;
    assert_eq!(observed_types(source)?, [("x", U8), ("selected", U8)]);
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
    assert_eq!(
        observed_types(source)?,
        [
            ("wrapped", Type::Named("Wrap<u8>".into())),
            ("witness", U8),
            ("x", U8),
            ("ok", Type::Bool),
            ("item", U8),
        ]
    );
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
    let array = Type::Array {
        element: Box::new(U8),
        size: 1,
    };
    assert_eq!(
        observed_types(source)?,
        [
            ("wrapped", Type::Named("Wrap<u8[1]>".into())),
            ("witness", array.clone()),
            ("xs", array),
            ("kept", U8),
        ]
    );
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
    let pair = Type::Named("Pair<u8, u8>".into());
    for program in [&function, &constant] {
        assert_eq!(
            observed_types(program)?,
            [
                ("x", U8),
                ("inner", U8),
                ("p", Type::Tuple(vec![U8, U8])),
                ("captured", U8),
                ("pair", pair.clone()),
                ("witness", U8),
            ]
        );
    }

    // A later call can still reuse the cached u1 specialization.
    let both = format!("{function}\nfn g(bit: u1) -> u1 {{ project((bit, u8:0)) }}");
    assert_eq!(
        observed_types(&both)?,
        [("pair", pair), ("witness", U8), ("bit", U1)]
    );
    Ok(())
}

#[test]
fn default_callees_wait_for_a_committed_use_of_the_signature() -> Result<(), String> {
    // Only the discarded project<u1> attempt needs Probe<>. Its default
    // calls leaf and the resulting field layout calls width.
    let source = r#"struct Packet { valid: bool }
struct Pair<A, B> { left: A, right: B }
fn leaf<U>(x: U) -> bool { let copy = x; x.valid && copy.valid }
fn width<U>(flag: U) -> u32 { bit_count<U>() }
struct Probe<V: bool = {leaf(Packet { valid: true })}> { data: uN[width(V as u1)] }
fn project<T, V: bool = {const if bit_count<T>() == u32:1 {
    (Probe<> { data: u1:1 }).data == u1:1
} else { true }}>(p: (T, u8)) -> T { p.0 }
fn read<T>(pair: Pair<T, u8>, witness: T) -> bool { true }
fn f() -> bool { read(Pair { left: project((1, u8:0)), right: zero!() }, u8:1) }"#;
    let pair = Type::Named("Pair<u8, u8>".into());
    let packet = Type::Named("Packet".into());
    let project = ("p", Type::Tuple(vec![U8, U8]));
    assert_eq!(
        observed_types(source)?,
        [project.clone(), ("pair", pair.clone()), ("witness", U8)]
    );

    // The same layout can be reused without ever using the default.
    let explicit = format!("{source}\nfn h() -> u1 {{ (Probe<true> {{ data: u1:1 }}).data }}");
    assert_eq!(
        observed_types(&explicit)?,
        [
            ("flag", U1),
            project.clone(),
            ("pair", pair.clone()),
            ("witness", U8),
        ]
    );

    // Reuse the cached struct default independently of project<u1>.
    let defaulted = format!("{source}\nfn h() -> u1 {{ (Probe<> {{ data: u1:1 }}).data }}");
    assert_eq!(
        observed_types(&defaulted)?,
        [
            ("x", packet.clone()),
            ("copy", packet.clone()),
            ("flag", U1),
            project,
            ("pair", pair.clone()),
            ("witness", U8),
        ]
    );

    // Reusing the cached function signature must recover both calls too.
    let reused = format!("{source}\nfn g(bit: u1) -> u1 {{ project((bit, u8:0)) }}");
    // Only a committed use of leaf can publish x.valid and copy.valid.
    let path = Path::new("root.bx");
    for (program, expected) in [(source, 0), (&reused, 2)] {
        let check = analyze_source(program, path, &ImportOptions::default(), &BTreeMap::new());
        assert_eq!(check.diagnostics, []);
        let map = check.parsed?.locations;
        let count = (0..map.tokens.len())
            .filter(|&id| {
                map.word(program, id) == "valid" && check.facts.member_at(path, id).is_some()
            })
            .count();
        assert_eq!(count, expected);
    }
    assert_eq!(
        observed_types(&reused)?,
        [
            ("x", packet.clone()),
            ("copy", packet),
            ("flag", U1),
            ("pair", pair),
            ("witness", U8),
            ("bit", U1),
        ]
    );
    Ok(())
}

#[test]
fn equal_layouts_can_have_different_default_dependencies() -> Result<(), String> {
    // Only the abstract body defaults D. The two concrete constructors
    // use an explicit prefix and the type supplied by z, respectively.
    let source = r#"fn width<U>(flag: U) -> u32 { let copy = flag; bit_count<U>() }
struct S<T, D: u32 = {width(u8:0)}, N: u32 = {D}> { x: T }
fn unused<F: fn(u8) -> u8>(arg: u8) -> u8 { let s: S<u8> = S { x: arg }; let t = S { x: arg }; F(s.x + t.x) }
struct W<T, N: u32, M: u32 = {u32:1}> { inner: S<u8, 8, N>, tag: T }
struct R<T, N: u32, M: u32 = {u32:1}> { rows: S<u8, 8, N>[2], tag: T }
fn read<T, N: u32, M: u32>(p: W<T, N, M>, y: T) -> u32 { N + M }
fn rows<T, N: u32, M: u32>(r: R<T, N, M>, y: T) -> u32 { N + M }
fn sample(y: u8, z: S<u8, 8, 8>) -> u32 {
    read(W { inner: S<u8, 8> { x: u8:1 }, tag: 1 }, y)
        + rows(R { rows: [S { x: zero!() }, z], tag: 1 }, y)
}"#;
    assert_eq!(
        observed_types(source)?,
        [
            ("p", Type::Named("W<u8, 8, 1>".into())),
            ("y", U8),
            ("r", Type::Named("R<u8, 8, 1>".into())),
            ("y", U8),
            ("y", U8),
            ("z", Type::Named("S<u8, 8, 8>".into())),
        ]
    );
    Ok(())
}

#[test]
fn a_nested_constructor_default_can_supply_the_outer_dimension() -> Result<(), String> {
    // Whether S needs context itself or not, its default supplies N.
    // The final field check sees S<u8, 8> and doesn't need that default.
    let seed = "unroll_for! (i, acc) in u32:0..u32:1 { acc }(S { x: u8:1 })";
    let rows = "[S { x: zero!() }, S<u8> { x: u8:1 }]";
    for (params, field, inner, value) in [
        ("T, ", "T", "S<T, N>", "S { x: 1 }"),
        ("T, ", "T", "S<u8, N>", "S { x: u8:1 }"),
        ("", "u8", "S<N>", "S { x: u8:1 }"),
        ("T, ", "T", "S<u8, N>", seed),
        ("T, ", "T", "S<u8, N>[2]", rows),
    ] {
        let source = format!(
            r#"fn width<U>(flag: U) -> u32 {{ let copy = flag; bit_count<U>() }}
struct S<{params}N: u32 = {{width(u8:0)}}> {{ x: {field} }}
struct W<T, N: u32, M: u32 = {{u32:1}}> {{ inner: {inner}, tag: T }}
fn read<T, N: u32, M: u32>(p: W<T, N, M>, y: T) -> u32 {{ N + M }}
fn sample(y: u8) -> u32 {{ read(W {{ inner: {value}, tag: 1 }}, y) }}"#
        );
        assert_eq!(
            observed_types(&source)?,
            [
                ("flag", U8),
                ("copy", U8),
                ("p", Type::Named("W<u8, 8, 1>".into())),
                ("y", U8),
                ("y", U8),
            ]
        );
    }
    Ok(())
}

#[test]
fn a_dimension_witness_does_not_commit_unrelated_tuple_members() -> Result<(), String> {
    // Only the second tuple member supplies N. The tentative first member
    // calls project<u1> and evaluates P's default; neither is used at u8.
    let source = r#"fn width<U>(flag: U) -> u32 { bit_count<U>() }
struct P<U, D: u32 = {width(zero!<U>())}> { x: U }
fn project<T>(p: (T, u8)) -> T { let copy = p.0; copy }
struct W<T, N: u32, M: u32 = {u32:1}> { rows: (P<u8, 8>, P<u1, N>)[1], tag: T }
fn read<T, N: u32, M: u32>(w: W<T, N, M>, y: T) -> u32 { N + M }
fn sample(y: u8, z: P<u1, 1>) -> u32 {
    read(W { rows: [(P { x: project((1, u8:0)) }, z)], tag: 1 }, y)
}"#;
    assert_eq!(
        observed_types(source)?,
        [
            ("p", Type::Tuple(vec![U8, U8])),
            ("copy", U8),
            ("w", Type::Named("W<u8, 1, 1>".into())),
            ("y", U8),
            ("y", U8),
            ("z", Type::Named("P<u1, 1>".into())),
        ]
    );
    Ok(())
}

#[test]
fn a_contextual_default_keeps_earlier_dependencies_but_not_overridden_siblings()
-> Result<(), String> {
    let source = r#"fn width<U>(flag: U) -> u32 { bit_count<U>() }
struct S<T, D: u32 = {width(u8:0)}, M: u32 = {width(u1:0)}, N: u32 = {{ let M = D; let n = M; n }}> { x: T }
fn read<T, N: u32>(p: S<T, 7, 8, N>, y: T) -> u32 { N }
fn sample(y: u8) -> u32 { read(S { x: 1 }, y) }"#;
    assert_eq!(
        observed_types(source)?,
        [
            ("flag", U8),
            ("p", Type::Named("S<u8, 7, 8, 8>".into())),
            ("y", U8),
            ("y", U8),
        ]
    );
    Ok(())
}

#[test]
fn inferred_layout_calls_belong_to_the_concrete_body() -> Result<(), String> {
    // Solving the type of zero!() may materialize the layout before the
    // checker visits the let statements.
    let source = r#"fn width<T>(flag: T) -> u32 { bit_count<T>() }
struct Probe<T> { data: uN[width(zero!<T>())] }
fn apply<F: fn(u8) -> u8>(arg: u8) -> u8 {
    let p = zero!();
    let typed: Probe<u8> = p;
    F(typed.data)
}"#;
    assert_eq!(observed_types(source)?, []);

    let concrete =
        format!("{source}\nfn id(y: u8) -> u8 {{ y }}\nfn f() -> u8 {{ apply<id>(u8:1) }}");
    let probe = Type::Named("Probe<u8>".into());
    assert_eq!(
        observed_types(&concrete)?,
        [
            ("flag", U8),
            ("arg", U8),
            ("p", probe.clone()),
            ("typed", probe),
            ("y", U8)
        ]
    );
    Ok(())
}

#[test]
fn abstract_callback_does_not_commit_a_default_callee() -> Result<(), String> {
    let source = r#"fn leaf<T>(value: T) -> T { let copy = value; copy }
fn project<T, V: u8 = {leaf(u8:1)}>(p: T) -> T { p }
fn apply<F: fn(u8) -> u8>(arg: u8) -> u8 { F(project(arg)) }"#;
    assert_eq!(observed_types(source)?, []);

    let concrete =
        format!("{source}\nfn id(y: u8) -> u8 {{ y }}\nfn f() -> u8 {{ apply<id>(u8:1) }}");
    assert_eq!(
        observed_types(&concrete)?,
        [
            ("value", U8),
            ("copy", U8),
            ("p", U8),
            ("arg", U8),
            ("y", U8)
        ]
    );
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
fn main(input: u8) -> Flag { flag(input) }"#;
    assert_eq!(
        observed_types(source)?,
        [("x", U8), ("captured", U8), ("input", U8)]
    );
    Ok(())
}
