// SPDX-License-Identifier: Apache-2.0

//! Source ranges follow the declarations they describe without changing
//! semantic equality or hashing.

use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};

use xlsynth_bx::ast::{BindingPattern, Expr, NameSpans, ScopeStatement, SourceMap, Stmt};
use xlsynth_bx::{parse_dslx_outline_with_locations, parse_module, parse_module_with_locations};

/// Read argument spans in callee token order, including nested calls.
fn written_calls<'s>(source: &'s str, map: &SourceMap) -> Vec<(&'s str, Vec<&'s str>)> {
    map.calls
        .iter()
        .map(|(&id, args)| {
            let args = args.iter().map(|s| &source[s.start..s.end]).collect();
            (map.word(source, id), args)
        })
        .collect()
}

/// Read the written formal names without looking up any bindings.
fn written_parameters<'s>(source: &'s str, map: &SourceMap) -> Vec<(&'s str, Vec<&'s str>)> {
    map.value_parameters
        .iter()
        .map(|(&id, names)| {
            let names = names.iter().map(|&i| map.word(source, i)).collect();
            (map.word(source, id), names)
        })
        .collect()
}

#[test]
fn signature_and_result_type_use_original_byte_offsets() -> Result<(), String> {
    let source = r#"struct Packet { valid: bool }
// 🦀 Pass a packet through.
pub fn pass(p: Packet) -> Packet { p }"#;
    let parsed = parse_module_with_locations(source)?;
    assert_eq!(parsed.value, parse_module(source)?);
    let map = &parsed.locations;
    let pass = &parsed.value.functions[0];
    assert_eq!(pass.name, "pass");
    let location = pass.location.as_ref().expect("pass declaration");
    assert_eq!(&source[location.name.start..location.name.end], "pass");
    assert_eq!(location.name.start, source.find("pass(").unwrap());
    assert_eq!(map.tokens[location.name_token], location.name);
    let parameter = pass.params[0].location.as_ref().expect("parameter");
    assert_eq!(
        &source[parameter.extent.start..parameter.extent.end],
        "p: Packet"
    );
    let function = &map.declarations[&location.name_token];
    let result = function.annotation.expect("written return type");
    assert_eq!(map.tokens[result].start, source.rfind("Packet").unwrap());
    let signature = function.signature;
    let extent = location.extent;
    assert_eq!(extent, map.span(function.extent.clone()));
    assert_eq!(
        &source[signature.start..signature.end],
        "pub fn pass(p: Packet) -> Packet"
    );
    assert_eq!(
        &source[extent.start..extent.end],
        "pub fn pass(p: Packet) -> Packet { p }"
    );
    Ok(())
}

#[test]
fn calls_keep_written_arguments_and_only_explicit_data_parameters() -> Result<(), String> {
    let source = r#"struct Packet { data: u8 }
impl Packet { fn add(self, offset: u8) -> u8 { self.data + offset } }
fn id<N: u32>(_: bool, value: uN[N]) -> uN[N] { value }
fn ready() -> bool { true }
extern fn hw::send(data: u8, valid: bool) -> u8;
block forward(clk, rst, p: Packet, x: u8) -> u8 {
    // 🦀 Preserve byte offsets through nested calls and grouping.
    hw::send(p.add(id<8>(true, (x + x))), ready::<>(),)
}"#;
    let parsed = parse_module_with_locations(source)?;
    assert_eq!(parsed.value, parse_module(source)?);
    assert_eq!(
        written_parameters(source, &parsed.locations),
        [
            ("add", vec!["offset"]),
            ("id", vec!["_", "value"]),
            ("ready", vec![]),
            ("send", vec!["data", "valid"]),
            ("forward", vec!["p", "x"]),
        ]
    );
    assert_eq!(
        written_calls(source, &parsed.locations),
        [
            ("send", vec!["p.add(id<8>(true, (x + x)))", "ready::<>()"]),
            ("add", vec!["id<8>(true, (x + x))"]),
            ("id", vec!["true", "(x + x)"]),
            ("ready", vec![]),
        ]
    );
    Ok(())
}

#[test]
fn ordinary_map_arguments_survive_a_forward_import() -> Result<(), String> {
    let source = r#"block before(clk, x: u8) -> u8 { map(x, (x + x)) }
use helpers::map;
fn after(x: u8) -> u8 { map((x), x) }"#;
    let parsed = parse_module_with_locations(source)?;
    assert_eq!(parsed.value, parse_module(source)?);
    assert_eq!(
        written_calls(source, &parsed.locations),
        [("map", vec!["x", "(x + x)"]), ("map", vec!["(x)", "x"])]
    );
    Ok(())
}

#[test]
fn dslx_use_leaves_shadow_builtin_call_syntax() -> Result<(), String> {
    let source = "use helpers::{decode, fold}; fn f(x: u8) -> u8 { fold(true, decode<8>(x)) }";
    let parsed = parse_dslx_outline_with_locations(source)?;
    assert_eq!(
        written_calls(source, &parsed.locations),
        [
            ("fold", vec!["true", "decode<8>(x)"]),
            ("decode", vec!["x"])
        ]
    );
    Ok(())
}

#[test]
fn dslx_imports_do_not_turn_slice_bounds_into_literal_types() -> Result<(), String> {
    let source = r#"#![feature(use_syntax)]
use bounds::START;
const LIMIT = s32:4;
fn keep(v: u4) -> u4 { v }
fn f(x: u8) -> u4 { keep(x[START:LIMIT]) }"#;
    let parsed = parse_dslx_outline_with_locations(source)?;
    assert_eq!(
        written_calls(source, &parsed.locations),
        [("keep", vec!["x[START:LIMIT]"])]
    );
    Ok(())
}

#[test]
fn nested_dslx_parametric_calls_own_their_commas() -> Result<(), String> {
    let source = r#"import lib;
use helpers::wrap;
fn both<N: u32, M: u32>(x: u8) -> u8 { x }
fn id(x: u8) -> u8 { x }
fn f(x: u8) -> u8 { id(both<1, 2>(wrap<3, 4>(lib::inner<5, 6>(x)))) }"#;
    let parsed = parse_dslx_outline_with_locations(source)?;
    assert_eq!(
        written_calls(source, &parsed.locations),
        [
            ("id", vec!["both<1, 2>(wrap<3, 4>(lib::inner<5, 6>(x)))"]),
            ("both", vec!["wrap<3, 4>(lib::inner<5, 6>(x))"]),
            ("wrap", vec!["lib::inner<5, 6>(x)"]),
            ("inner", vec!["x"]),
        ]
    );
    Ok(())
}

#[test]
fn dslx_parameters_hide_template_syntax_only_inside_their_body() -> Result<(), String> {
    let source = r#"fn both<N: u32, M: u32>(x: u8) -> u8 { x }
fn pair(left: bool, right: bool) -> bool { left && right }
fn data(both: u8, b: u8, c: u8, d: u8) -> bool { pair(both < b, c > (d)) }
fn param<both: u8>(b: u8, c: u8, d: u8) -> bool { pair(both < b, c > (d)) }
fn after(x: u8) -> bool { pair(both<1, 2>(x) == x, true) }"#;
    let parsed = parse_dslx_outline_with_locations(source)?;
    assert_eq!(
        written_calls(source, &parsed.locations),
        [
            ("pair", vec!["both < b", "c > (d)"]),
            ("pair", vec!["both < b", "c > (d)"]),
            ("pair", vec!["both<1, 2>(x) == x", "true"]),
            ("both", vec!["x"]),
        ]
    );
    Ok(())
}

#[test]
fn dslx_outline_keeps_call_syntax_across_skipped_bodies() -> Result<(), String> {
    let source = r#"pub fn keep<N: u32>(_: bool, data: uN[N]) -> uN[N] { data }
fn native(x: u8) -> u8 { let y = keep<8>(true, x); let s = `opaque`; y }
pub fn wrapper(x: u8) -> u8 { native(x) }"#;
    let parsed = parse_dslx_outline_with_locations(source)?;
    assert_eq!(
        written_parameters(source, &parsed.locations),
        [
            ("keep", vec!["_", "data"]),
            ("native", vec!["x"]),
            ("wrapper", vec!["x"]),
        ]
    );
    assert_eq!(
        written_calls(source, &parsed.locations),
        [("keep", vec!["true", "x"]), ("native", vec!["x"])]
    );
    Ok(())
}

#[test]
fn locations_follow_cloned_nodes_but_do_not_affect_identity() -> Result<(), String> {
    let source = "type Byte = u8; type Word = u32;";
    let plain = parse_module(source)?;
    let parsed = parse_module_with_locations(source)?;
    assert_eq!(plain, parsed.value);
    let hasher = BuildHasherDefault::<DefaultHasher>::default();
    assert_eq!(
        hasher.hash_one(&plain.type_aliases),
        hasher.hash_one(&parsed.value.type_aliases)
    );
    assert!(
        plain
            .type_aliases
            .iter()
            .all(|a| a.location.as_ref().is_none())
    );

    let mut aliases = parsed.value.type_aliases.clone();
    aliases.reverse();
    let declarations: Vec<_> = aliases
        .iter()
        .map(|alias| {
            let location = alias.location.as_ref().expect("type declaration");
            let span = location.extent;
            (alias.name.as_str(), &source[span.start..span.end])
        })
        .collect();
    assert_eq!(
        declarations,
        [("Word", "type Word = u32;"), ("Byte", "type Byte = u8;")]
    );
    Ok(())
}

#[test]
fn destructuring_lets_locate_each_local_not_the_field_label() -> Result<(), String> {
    let source = r#"struct Packet { payload: u8, valid: bool, tag: u8 }
block read(clk, p: Packet) -> u8 {
    /// Unpack the packet.
    let Packet { valid, payload: data, tag: _ } = p;
    let (data, (.., flag)) = (data, (p.tag, valid));
    let result: u8;
    result = data;
    result
}"#;
    let plain = parse_module(source)?;
    let parsed = parse_module_with_locations(source)?;
    let statements = &parsed.value.blocks[0].statements;
    let hasher = BuildHasherDefault::<DefaultHasher>::default();
    assert_eq!(plain, parsed.value);
    assert_eq!(
        hasher.hash_one(&plain.blocks[0].statements),
        hasher.hash_one(statements)
    );
    let [
        Stmt::LetPattern(record),
        Stmt::LetPattern(tuple),
        Stmt::Wire { name: result, .. },
        ..,
    ] = &statements[..]
    else {
        panic!("expected two patterns and a deferred let");
    };
    let BindingPattern::Struct { fields, .. } = &record.pattern else {
        panic!("expected a struct pattern");
    };
    let BindingPattern::Tuple(parts) = &tuple.pattern else {
        panic!("expected a tuple pattern");
    };
    let [BindingPattern::Name(data), BindingPattern::Tuple(nested)] = &parts[..] else {
        panic!("expected a nested tuple");
    };
    let BindingPattern::Name(flag) = &nested[1] else {
        panic!("expected a binding after the rest marker");
    };
    let valid = &fields[0].1.location;
    let payload = &fields[1].1.location;
    assert_eq!(payload.doc_comment().unwrap().text, "Unpack the packet.");
    assert!(fields[2].1.location.as_ref().is_none());
    let map = &parsed.locations;
    for (location, name, prefix) in [
        (valid, "valid", "valid, payload"),
        (payload, "data", "data, tag"),
        (&data.location, "data", "data, (.."),
        (&flag.location, "flag", "flag))"),
        (&result.location, "result", "result: u8"),
    ] {
        let site = location.as_ref().expect("written binding");
        assert_eq!(site.name.start, source.find(prefix).unwrap());
        assert_eq!(site.name, map.tokens[site.name_token]);
        assert_eq!(map.word(source, site.name_token), name);
        assert_eq!(site.extent, map.declarations[&site.name_token].signature);
    }
    Ok(())
}

#[test]
fn attributed_lets_keep_docs_only_on_written_bindings() -> Result<(), String> {
    let source = r#"block child(clk) -> bool { true }
block parent(clk) -> bool {
    /// Sample the child.
    #[instance_name("sample")]
    let value = child();
    value
}
#[invariant] block prop(clk, value: bool) -> bool {
    /// Prove the sample.
    #[lemma] let fact = value;
    fact
}"#;
    let parsed = parse_module_with_locations(source)?;
    let Stmt::Let { name: value, .. } = &parsed.value.blocks[1].statements[0] else {
        panic!("expected a child instance");
    };
    let statements = &parsed.value.invariants[0].block.statements;
    let [
        Stmt::Let { name: fact, .. },
        Stmt::Let {
            name: observation, ..
        },
    ] = &statements[..]
    else {
        panic!("expected the lemma and synthesized observation");
    };
    assert_eq!(
        value.location.doc_comment().unwrap().text,
        "Sample the child."
    );
    assert_eq!(
        fact.location.doc_comment().unwrap().text,
        "Prove the sample."
    );
    assert!(observation.location.as_ref().is_none());
    Ok(())
}

#[test]
fn source_locations_do_not_leak_into_dimension_display() -> Result<(), String> {
    for dimension in [
        "p.count",
        "({ let n = p.count; n })",
        r#"({
    /// Element count.
    let n = u32:2;
    n
})"#,
        "unroll_for! (i, a) in u32:0..u32:2 { let n = a + u32:1; n }(u32:0)",
    ] {
        let source = format!("block sized(clk) -> u8[{dimension}] {{ [u8:0, u8:0] }}");
        let plain = parse_module(&source)?;
        let parsed = parse_module_with_locations(&source)?;
        assert_eq!(
            parsed.value.blocks[0].result.to_string(),
            plain.blocks[0].result.to_string()
        );
    }
    Ok(())
}

#[test]
fn callback_let_and_call_use_file_token_indices_after_relexing() -> Result<(), String> {
    let source = "block b(clk, xs: u8[2]) -> u8[2] { map(xs, |x| { let a!=x; inc(a!) }) }";
    let parsed = parse_module_with_locations(source)?;
    let Expr::Map(map) = &parsed.value.blocks[0].output else {
        panic!("expected a map");
    };
    let Expr::Scope { statements, .. } = &map.body else {
        panic!("expected a callback scope");
    };
    let ScopeStatement::Let(binding) = &statements[0] else {
        panic!("expected a let");
    };
    let BindingPattern::Name(local) = &binding.pattern else {
        panic!("expected a named binding");
    };
    let site = local.location.as_ref().expect("callback let");
    assert_eq!(site.name.start, source.find("a!=").unwrap());
    assert_eq!(parsed.locations.word(source, site.name_token), "a!");
    assert!(parsed.locations.declarations.contains_key(&site.name_token));
    assert_eq!(
        written_calls(source, &parsed.locations),
        [("inc", vec!["a!"])]
    );
    Ok(())
}

#[test]
fn grouped_use_leaves_retain_their_own_name_and_shared_prefix() -> Result<(), String> {
    let source = r#"/// Shared helpers.
use device::{math::{mac, Header},
    /// Clock configuration.
    timing as clock};"#;
    let parsed = parse_module_with_locations(source)?;
    let map = &parsed.locations;
    for path in &parsed.value.uses {
        let location = path.location.as_ref().expect("use leaf");
        let name = &source[location.name.start..location.name.end];
        assert_eq!(path.binding(), Some(name));
        let comment = path.location.doc_comment().expect("use docs");
        assert_eq!(
            comment.text,
            if name == "clock" {
                "Clock configuration."
            } else {
                "Shared helpers."
            }
        );
        let tokens = &map.uses[&location.name_token];
        let components: Vec<_> = tokens.iter().map(|&id| map.word(source, id)).collect();
        assert_eq!(components, path.components);
    }
    assert_eq!(parsed.value.uses.len(), 3);
    Ok(())
}

#[test]
fn separate_impls_survive_method_flattening() -> Result<(), String> {
    let source = r#"struct Word { value: u8 }
impl Word { fn value(self) -> u8 { self.value } }
impl Word { fn copy(self) -> Self { self } }"#;
    let grouped = r#"struct Word { value: u8 }
impl Word {
    fn value(self) -> u8 { self.value }
    fn copy(self) -> Self { self }
}"#;
    let parsed = parse_module_with_locations(source)?;
    assert_eq!(parsed.value, parse_module(grouped)?);

    let map = &parsed.locations;
    let definition = &parsed.value.structs[0];
    let word = definition.location.as_ref().expect("struct").name_token;
    let field = definition.fields[0]
        .location
        .as_ref()
        .expect("field")
        .name_token;
    assert_eq!(map.word(source, word), "Word");
    assert_eq!(map.word(source, field), "value");
    assert_eq!(map.declarations[&field].parent, Some(word));

    let methods: Vec<_> = parsed
        .value
        .functions
        .iter()
        .map(|f| {
            let id = f.location.as_ref().expect("method").name_token;
            assert!(map.value_parameters[&id].is_empty());
            let parent = map.declarations[&id].parent.expect("enclosing impl");
            assert_eq!(map.word(source, parent), "impl");
            let span = map.span(map.declarations[&parent].extent.clone());
            (
                f.name.as_str(),
                map.word(source, id),
                &source[span.start..span.end],
            )
        })
        .collect();
    assert_eq!(
        methods,
        [
            ("Word.value", "value", source.lines().nth(1).unwrap()),
            ("Word.copy", "copy", source.lines().nth(2).unwrap()),
        ]
    );
    Ok(())
}

#[test]
fn function_locations_exclude_externs_and_tests() -> Result<(), String> {
    let source = r#"extern fn hw::load() -> u8;
fn first() -> u8 { u8:1 }
#[test] fn smoke() {}
fn second() -> u8 { first() }"#;
    let parsed = parse_module_with_locations(source)?;
    let map = &parsed.locations;
    let external = parsed.value.externs[0].location.as_ref().expect("extern");
    let test = parsed.value.tests[0].location.as_ref().expect("test");
    assert_eq!(map.word(source, external.name_token), "load");
    assert_eq!(map.word(source, test.name_token), "smoke");
    let names: Vec<_> = parsed
        .value
        .functions
        .iter()
        .map(|f| {
            let id = f.location.as_ref().expect("function").name_token;
            assert_eq!(map.declarations[&id].parent, None);
            assert_eq!(map.word(source, id), f.name);
            f.name.as_str()
        })
        .collect();
    assert_eq!(names, ["first", "second"]);
    Ok(())
}

#[test]
fn initializer_and_receiver_locations_include_grouping() -> Result<(), String> {
    let source = r#"struct Packet { value: u8 }
impl Packet { fn copy(self) -> Self { self } }
fn read(p: Packet) -> u8 {
    let q: Packet = (p).copy();
    (q.copy()).value
}"#;
    let parsed = parse_module_with_locations(source)?;
    let map = &parsed.locations;
    let text = |range| {
        let span = map.span(range);
        &source[span.start..span.end]
    };
    let init = map
        .declarations
        .values()
        .find_map(|d| d.initializer.as_ref())
        .expect("let initializer");
    assert_eq!(text(init.pattern.clone()), "q");
    let annotation = init.annotation.expect("annotation");
    assert_eq!(&source[annotation.start..annotation.end], "Packet");
    assert_eq!(text(init.value.extent.clone()), "(p).copy()");
    let operands: Vec<_> = map
        .names
        .iter()
        .filter_map(|(&id, site)| {
            let NameSpans::Selector { receiver, call } = site else {
                return None;
            };
            Some((text(receiver.extent.clone()), map.word(source, id), *call))
        })
        .collect();
    assert_eq!(
        operands,
        [
            ("(p)", "copy", true),
            ("q", "copy", true),
            ("(q.copy())", "value", false)
        ]
    );
    let Expr::Scope { result, .. } = &parsed.value.functions[1].body else {
        panic!("expected let scope");
    };
    let Expr::Field { name: selector, .. } = result.as_ref() else {
        panic!("expected a field projection");
    };
    let site = selector.location.as_ref().unwrap();
    assert_eq!(map.word(source, site.name_token), "value");
    assert_eq!(
        &source[site.extent.start..site.extent.end],
        "(q.copy()).value"
    );
    Ok(())
}

#[test]
fn method_selector_locations_do_not_affect_identity() -> Result<(), String> {
    let source = "fn twice(p: Packet) -> Packet { (p).merge(p).merge(p) }";
    let plain = parse_module(source)?;
    let parsed = parse_module_with_locations(source)?;
    let body = &parsed.value.functions[0].body;
    let hasher = BuildHasherDefault::<DefaultHasher>::default();
    assert_eq!(body, &plain.functions[0].body);
    assert_eq!(
        hasher.hash_one(body),
        hasher.hash_one(&plain.functions[0].body)
    );

    let Expr::MethodCall {
        name: outer, args, ..
    } = body
    else {
        panic!("expected an outer method call");
    };
    let Expr::MethodCall { name: inner, .. } = &args[0] else {
        panic!("expected a method call as receiver");
    };
    for (selector, call) in [(inner, "(p).merge(p)"), (outer, "(p).merge(p).merge(p)")] {
        let site = selector.location.as_ref().expect("method selector");
        assert_eq!(site.name, parsed.locations.tokens[site.name_token]);
        assert_eq!(&source[site.name.start..site.name.end], "merge");
        assert_eq!(&source[site.extent.start..site.extent.end], call);
        assert_eq!(
            site.name.start,
            site.extent.start + call.rfind("merge").unwrap()
        );
    }
    Ok(())
}

#[test]
fn split_angles_preserve_parameter_and_annotation_boundaries() -> Result<(), String> {
    let source = r#"use packets::Packet;
block stage<F: fn(u8) -> Packet<2>>(clk) -> Packet<2> {
    let empty:Packet<2>=zero!<Packet<2>>();
    empty
}"#;
    let parsed = parse_module_with_locations(source)?;
    let map = &parsed.locations;
    let parameter = map
        .declarations
        .iter()
        .find(|(id, _)| map.word(source, **id) == "F")
        .expect("callback parameter")
        .1;
    assert_eq!(
        &source[parameter.signature.start..parameter.signature.end],
        "F: fn(u8) -> Packet<2>"
    );
    let init = map
        .declarations
        .values()
        .find_map(|decl| decl.initializer.as_ref())
        .expect("let binding");
    let annotation = init.annotation.expect("type");
    assert_eq!(&source[annotation.start..annotation.end], "Packet<2>");
    Ok(())
}

#[test]
fn incomplete_import_retains_earlier_imported_literal_types() -> Result<(), String> {
    let prefix = "use words::Byte; fn f() -> Byte { Byte:1 } fn complete() {}";
    let parsed = parse_module_with_locations(prefix)?;
    let source = format!("{prefix} use more::{{");
    let error = parse_module_with_locations(&source).unwrap_err();
    assert_eq!(error.message, parse_module(&source).unwrap_err());
    let map = error.locations.expect("parsed prefix");
    assert!(
        map.declarations
            .keys()
            .eq(parsed.locations.declarations.keys())
    );
    Ok(())
}

#[test]
fn location_tracking_preserves_syntax_errors() {
    let source = "fn pass(x: u8) -> u8 { x } use pkg::{Word,";
    assert_eq!(
        parse_module_with_locations(source).unwrap_err().message,
        parse_module(source).unwrap_err()
    );
}

#[test]
fn outer_docs_preserve_original_bytes_across_attributes_and_crlf() -> Result<(), String> {
    let source = r#"//! Module notes 🦀.
/// A packet.
/// Sent over the bus.
///
/// Ready within 1 µs.
#[derive(ToBits)]
pub struct Packet {
    /// The payload is ready.
    ready: bool,
}
/**
 * Forward the packet.
 * Keep its contents intact.
 */
block forward(clk, p: Packet) -> Packet { p }"#
        .replace('\n', "\r\n");
    let parsed = parse_module_with_locations(&source)?;
    assert_eq!(parsed.value, parse_module(&source)?);
    let packet = &parsed.value.structs[0];
    let doc = packet.location.doc_comment().expect("packet docs");
    assert!(doc.is_doc);
    assert_eq!(
        doc.text,
        "A packet.\nSent over the bus.\n\nReady within 1 µs."
    );
    assert_eq!(
        &source[doc.span.start..doc.span.end],
        "/// A packet.\r\n/// Sent over the bus.\r\n///\r\n/// Ready within 1 µs."
    );
    let field = packet.fields[0].location.doc_comment().expect("field docs");
    assert_eq!(field.text, "The payload is ready.");
    assert_eq!(
        &source[field.span.start..field.span.end],
        "/// The payload is ready."
    );
    let block = parsed.value.blocks[0]
        .location
        .doc_comment()
        .expect("block docs");
    assert_eq!(block.text, "Forward the packet.\nKeep its contents intact.");
    assert_eq!(
        &source[block.span.start..block.span.end],
        "/**\r\n * Forward the packet.\r\n * Keep its contents intact.\r\n */"
    );
    Ok(())
}

#[test]
fn only_adjacent_outer_docs_document_a_declaration() -> Result<(), String> {
    let source = r#"//! Module documentation.
type First = u8; /// Trailing comment.
type Second = u16;
/// Detached documentation.

type Third = u32;
// An ordinary comment.
type Fourth = u64;"#;
    let parsed = parse_module_with_locations(source)?;
    for alias in &parsed.value.type_aliases {
        assert!(alias.location.doc_comment().is_none(), "{}", alias.name);
    }
    let location = parsed.value.type_aliases[3]
        .location
        .as_ref()
        .expect("alias");
    let ordinary = location
        .leading_comment
        .as_deref()
        .expect("ordinary comment");
    assert!(!ordinary.is_doc);
    assert_eq!(ordinary.text, "An ordinary comment.");
    Ok(())
}

#[test]
fn unfinished_declaration_retains_its_documentation() {
    let source = "/// Read the packet.\nfn read(p: Packet) -> u8 { outer(inner(p),";
    let error = parse_module_with_locations(source).unwrap_err();
    let map = error.locations.expect("parsed prefix");
    assert_eq!(written_parameters(source, &map), [("read", vec!["p"])]);
    assert_eq!(written_calls(source, &map), [("inner", vec!["p"])]);
    let function = map
        .declarations
        .iter()
        .find_map(|(&id, decl)| (map.word(source, id) == "read").then_some(decl))
        .expect("function");
    let doc = function.leading_comment.as_deref().expect("function docs");
    assert!(doc.is_doc);
    assert_eq!(doc.text, "Read the packet.");
}
