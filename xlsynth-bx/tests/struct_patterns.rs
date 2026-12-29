// SPDX-License-Identifier: Apache-2.0

//! Exercise BX struct let patterns through checking, linking, and PIR lowering.

mod support;

use std::{error::Error, fs};
use support::search_paths;
use tempfile::tempdir;
use xlsynth_bx::{
    ImportOptions, ResetBehavior, check_module, check_source_with_options, compile,
    compile_with_options, empty_package, parse_module,
};
use xlsynth_pir::IrValue;
use xlsynth_pir::block2fn::combinational_block_to_fn;
use xlsynth_pir::ir::NodePayload;
use xlsynth_pir::ir_eval::eval_fn_in_package_value;

#[test]
fn adding_a_source_field_requires_a_wiring_decision() -> Result<(), Box<dyn Error>> {
    let source = r#"
struct Decoded { opcode: u8, valid: bool }
struct Out { alu_valid: bool, opcode: u8, saved: u8 }
fn wire_up(decoded: Decoded, base: Out) -> Out {
    let Decoded { opcode, valid: alu_valid } = decoded;
    Out { opcode, alu_valid, ..base }
}
"#;
    let package = compile(source, empty_package("wiring"), ResetBehavior::default())?;
    let wire = package.get_fn("wire_up").ok_or("missing wire_up")?;
    let args = [
        IrValue::parse_typed("(bits[8]:42, bits[1]:1)")?,
        IrValue::parse_typed("(bits[1]:0, bits[8]:33, bits[8]:9)")?,
    ];
    assert_eq!(
        eval_fn_in_package_value(&package, wire, &args),
        IrValue::parse_typed("(bits[1]:1, bits[8]:42, bits[8]:9)")?
    );

    let extended = source.replace("valid: bool }", "valid: bool, tag: u8 }");
    assert_eq!(
        check_module(&parse_module(&extended)?).unwrap_err(),
        "fn 'wire_up': result: missing field 'Decoded.tag'"
    );
    for choice in ["tag: _", ".."] {
        let explicit = extended.replace("valid: alu_valid", &format!("valid: alu_valid, {choice}"));
        check_module(&parse_module(&explicit)?)?;
    }
    Ok(())
}

#[test]
fn generic_patterns_check_known_fields_before_specialization() -> Result<(), String> {
    let source = r#"
struct Pair<N: u32> { a: uN[N], b: uN[N] }
fn extract<N: u32>(p: Pair<N>) -> uN[N] { let Pair { a, .. } = p; a }
"#;
    check_module(&parse_module(source)?)?;
    for (pattern, expected) in [
        ("a", "missing field 'Pair.b'"),
        ("a, other: _, ..", "unknown field 'Pair.other'"),
    ] {
        let module = parse_module(&source.replace("a, ..", pattern))?;
        assert_eq!(
            check_module(&module).unwrap_err(),
            format!("fn 'extract': {expected}")
        );
    }
    Ok(())
}

#[test]
fn explicit_pattern_arguments_constrain_unsized_initializers() -> Result<(), Box<dyn Error>> {
    for body in [
        "let Word<8> { data } = Word { data: 1 }; (!data) as u16",
        "let Word<8> { data: _ } = Word { data: 1 }; u16:254",
        "let Pair<8> { a, .. } = Pair { a: 1, b: u2:2 }; (!a) as u16",
        "let Pair<8> { .. } = Pair { a: 1, b: u2:2 }; u16:254",
        "const_assert!(true); let Pair<8> { .. } = { let x = !u8:3; Pair { a: 1, b: x } }; u16:254",
        "let Pair<8> { .. } = for (_, p) in u8:0..u8:1 { p }(Pair { a: 1, b: u2:2 }); u16:254",
        "let Pair<8> { a: _, .. } = unroll_for! (_, p) in u8:0..u8:1 { p }(Pair { a: 1, b: u2:2 }); u16:254",
        "let v = 1; let seen = (!v) as u16; let Word<8> { .. } = Word { data: v }; seen",
        "let p = Defaults<2, 8> { a: 0, b: 1 }; let v = 1; let seen = (!v) as u16; let Defaults<2> { b, .. } = p; let q = v + b; seen",
        "let v = 1; let seen = (!v) as u16; let Defaults<2> { .. } = Defaults<2, 8> { a: 0, b: v }; seen",
    ] {
        let source = format!(
            r#"
struct Word<N: u32> {{ data: uN[N] }}
struct Pair<N: u32, M: u32> {{ a: uN[N], b: uN[M] }}
struct Defaults<N: u32, M: u32 = {{4}}> {{ a: uN[N], b: uN[M] }}
fn unpack() -> u16 {{ {body} }}
#[allow(combinational_block)]
block dut() -> u16 {{ {body} }}
"#
        );
        let package = compile(&source, empty_package("widths"), ResetBehavior::default())
            .map_err(|error| format!("{body}: {error}"))?;
        let unpack = package.get_fn("unpack").ok_or("missing unpack")?;
        let dut = combinational_block_to_fn(package.get_block("dut").ok_or("missing dut")?)?;
        // The complement must happen at eight bits, not at the literal's
        // minimum width or the enclosing return width.
        for function in [unpack, &dut] {
            assert_eq!(
                eval_fn_in_package_value(&package, function, &[]),
                IrValue::make_ubits(16, 254)?,
                "{body}"
            );
        }
    }
    Ok(())
}

#[test]
fn partial_pattern_constrains_the_seed_of_a_structural_unroll() -> Result<(), String> {
    let source = r#"
struct Pair<N: u32, M: u32> { a: uN[N], b: uN[M] }
#[allow(combinational_block)]
block child(p: Pair<8, 2>) -> Pair<8, 2> { p }
pub block wrap(x: u2) -> u8 {
    let Pair<8> { a, .. } = unroll_for! (_, p) in u8:0..u8:2 {
        let q = child(p);
        q
    }(Pair { a: 1, b: x });
    a
}
"#;
    let package = compile(source, empty_package("pairs"), ResetBehavior::default())?;
    assert_eq!(
        package
            .get_block("wrap")
            .ok_or("missing wrap")?
            .instantiations
            .len(),
        2
    );
    Ok(())
}

#[test]
fn type_arguments_refer_to_the_outer_scope() -> Result<(), Box<dyn Error>> {
    let source = r#"
struct Packet<T: type, N: u32> { tag: uN[N], data: T }
fn unpack(p: Packet<u8, 4>) -> (u8, u4) {
    const N = u32:4;
    let Packet<u8, N> { data, tag: N } = p;
    (data, N)
}
"#;
    let package = compile(source, empty_package("mixed"), ResetBehavior::default())?;
    let unpack = package.get_fn("unpack").ok_or("missing unpack")?;
    let input = IrValue::parse_typed("(bits[4]:10, bits[8]:91)")?;
    assert_eq!(
        eval_fn_in_package_value(&package, unpack, &[input]),
        IrValue::parse_typed("(bits[8]:91, bits[4]:10)")?
    );
    Ok(())
}

#[test]
fn fields_share_the_call_and_shadow_only_after_the_rhs() -> Result<(), Box<dyn Error>> {
    let source = r#"
struct Frame { left: u8, right: u8, flags: (bool, bool) }
fn make(left: u8, right: u8) -> Frame {
    Frame { left: right, right: left, flags: (true, false) }
}
fn unpack(left: u8, right: u8) -> (u8, u8, bool) {
    let Frame { flags, right, left } = make(left, right);
    let (ok, _) = flags;
    (left, right, ok)
}
"#;
    let package = compile(source, empty_package("frames"), ResetBehavior::default())?;
    let unpack = package.get_fn("unpack").ok_or("missing unpack")?;
    let calls = unpack.nodes.iter().filter(
        |node| matches!(&node.payload, NodePayload::Invoke { to_apply, .. } if to_apply == "make"),
    );
    assert_eq!(calls.count(), 1);
    let args = [IrValue::make_ubits(8, 17)?, IrValue::make_ubits(8, 93)?];
    assert_eq!(
        eval_fn_in_package_value(&package, unpack, &args),
        IrValue::parse_typed("(bits[8]:93, bits[8]:17, bits[1]:1)")?
    );
    Ok(())
}

#[test]
fn bx_member_labels_can_be_renamed_or_discarded() -> Result<(), String> {
    let source = r#"
struct Ports { out: u8, in: u8 }
#[allow(combinational_block)]
block unpack(p: Ports) -> u8 {
    let Ports { out: data, in: _ } = p;
    data
}
"#;
    check_module(&parse_module(source)?)?;
    Ok(())
}

#[test]
fn struct_patterns_are_only_whole_let_bindings() -> Result<(), String> {
    let declarations = r#"
struct Pair { x: u8, y: u8 }
struct Frame { pair: Pair, flags: (bool, bool) }
"#;
    let source = |body: &str| format!("{declarations} fn f(p: Frame) -> bool {{ {body} }}");
    let separate = source(
        "let Frame { pair, flags } = p; let Pair { x, y } = pair; let (ok, _) = flags; ok && x == y",
    );
    check_module(&parse_module(&separate)?)?;
    for binding in [
        "Frame { flags: (ok, _), .. } = p",
        "Frame { pair: Pair { x, y }, .. } = p",
        "(Frame { pair, .. }, _) = (p, false)",
    ] {
        let text = source(&format!("let {binding}; true"));
        assert!(parse_module(&text).is_err(), "accepted {binding}");
    }
    Ok(())
}

#[test]
fn one_child_instance_preserves_per_field_timing_across_rebinding() -> Result<(), String> {
    let source = r#"
struct Taps { live: u8, saved: u8 }
block delay(clk, data: u8) -> Taps @(live: 0, saved: 1) {
    reg q: u8;
    q := data;
    Taps { live: data, saved: q }
}
pub block pipeline(clk, data: u8 @2) -> (u8, u8) @(out_0: 3, out_1: 2) {
    let Taps { saved: data, live }: Taps = delay(data);
    (data, live)
}
"#;
    let package = compile(source, empty_package("taps"), ResetBehavior::default())?;
    let pipeline = package.get_block("pipeline").ok_or("missing pipeline")?;
    assert_eq!(pipeline.instantiations.len(), 1);
    let wrong = source.replace("out_0: 3", "out_0: 2");
    assert_eq!(
        compile(&wrong, empty_package("taps"), ResetBehavior::default()).unwrap_err(),
        "block 'pipeline': output 'out_0': expected cycle 2, got cycle 3"
    );
    Ok(())
}

#[test]
fn imported_patterns_use_the_defining_module_and_specialization() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    let pair = "pub struct Pair<N: u32> { lo: uN[N], hi: uN[N] }";
    fs::write(dir.path().join("native.x"), pair)?;
    let library = r#"
pub fn high<N: u32>(p: Pair<N>) -> uN[N] {
    let Pair<N> { hi, .. } = p;
    hi
}
"#;
    fs::write(dir.path().join("records.bx"), format!("{pair}\n{library}"))?;
    let source = r#"
use records;
use native;
fn pick(a: records::Pair<8>, b: native::Pair<8>) -> (u8, u8, u8) {
    let records::Pair<8> { lo, .. } = a;
    let native::Pair { hi, .. } = b;
    (lo, hi, records::high(a))
}
"#;
    let package = compile_with_options(
        source,
        empty_package("pairs"),
        ResetBehavior::default(),
        &options,
    )?;
    let pick = package.get_fn("pick").ok_or("missing pick")?;
    let args = [
        IrValue::parse_typed("(bits[8]:11, bits[8]:12)")?,
        IrValue::parse_typed("(bits[8]:21, bits[8]:22)")?,
    ];
    assert_eq!(
        eval_fn_in_package_value(&package, pick, &args),
        IrValue::parse_typed("(bits[8]:11, bits[8]:22, bits[8]:12)")?
    );
    let wrong_module = source.replace("let native::Pair", "let records::Pair");
    assert!(check_source_with_options(&wrong_module, &options).is_err());
    Ok(())
}

#[test]
fn invalid_patterns_do_not_bind_by_layout_or_silently_discard_fields() -> Result<(), String> {
    let declarations = r#"
struct Pair { x: u8, y: u8 }
struct Other { x: u8, y: u8 }
struct Tag<N: u32> { value: u8 }
"#;
    for binding in [
        "Pair { .. } = p",
        "Pair { x: _, y: _, } = p",
        "Tag<1> { value } = Tag<1> { value: p.x }",
    ] {
        let source = format!("{declarations} fn f(p: Pair) -> Pair {{ let {binding}; p }}");
        check_module(&parse_module(&source)?)?;
    }
    for binding in [
        "Pair { .., x } = p",
        "Pair { x, .., } = p",
        "Pair { .., .. } = p",
        "Pair { ..rest } = p",
        "Pair { x: .., y } = p",
        "Pair { x: _, x: _, y } = p",
        "Pair { x: a, y: a } = p",
        "Pair { unknown: _, .. } = p",
        "Other { .. } = p",
        "Pair { .. } = (p.x, p.y)",
        "Pair { .. } = p.x",
        "Tag<2> { value } = Tag<1> { value: p.x }",
        "Tag<2> { .. }: Tag<1> = Tag<1> { value: p.x }",
    ] {
        let source = format!("{declarations} fn f(p: Pair) -> Pair {{ let {binding}; p }}");
        assert!(
            check_source_with_options(&source, &ImportOptions::default()).is_err(),
            "accepted {binding}"
        );
    }
    for body in [
        "fn splat(p: Pair) -> Other { Other { ..p } }",
        "block b(clk, p: Pair) -> u8 { reg x: u8; x := p.x; let Pair { x, .. } = p; x }",
    ] {
        let source = format!("{declarations}\n{body}");
        assert!(check_module(&parse_module(&source)?).is_err(), "{body}");
    }
    Ok(())
}

#[test]
fn deferred_patterns_require_record_heads_and_valid_argument_prefixes() -> Result<(), String> {
    let declarations = r#"
struct Packet<N: u32> { data: uN[N] }
type Byte = u8;
enum Mode : u8 { Idle = 0 }
"#;
    for (head, valid) in [
        ("Packet", true),
        ("Packet<8>", true),
        ("Packet<8, 3>", false),
        ("Byte", false),
        ("Mode", false),
    ] {
        // Only the head can be checked here; the RHS need not match it yet.
        let body = format!("let {head} {{ .. }} = x; x");
        for function in [
            format!("fn f<N: u32>(x: u8) -> u8 {{ {body} }}"),
            format!("fn f(x: u8) -> u8 {{ const if true {{ x }} else {{ {body} }} }}"),
        ] {
            let module = parse_module(&format!("{declarations}\n{function}"))?;
            assert_eq!(check_module(&module).is_ok(), valid, "{function}");
        }
    }

    let source = r#"
fn choose<T>(x: T) -> T {
    type Alias = T;
    const if true { x } else { let Alias { data, .. } = x; data }
}
fn run(x: u8) -> u8 { choose(x) }
"#;
    check_module(&parse_module(source)?)?;
    Ok(())
}

#[test]
fn deferred_imported_patterns_check_the_declared_arity() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    fs::write(
        dir.path().join("packets.x"),
        "pub struct Packet<N: u32> { data: uN[N] }",
    )?;
    let source = r#"
use packets;
fn f<N: u32>(p: packets::Packet<N>) -> uN[N] {
    let packets::Packet<N> { data } = p;
    data
}
"#;
    check_source_with_options(source, &options)?;
    let excess = source.replace("Packet<N> {", "Packet<N, 3> {");
    assert!(check_source_with_options(&excess, &options).is_err());
    Ok(())
}
