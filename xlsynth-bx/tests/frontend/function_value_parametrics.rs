// SPDX-License-Identifier: Apache-2.0

use super::support::search_paths;
use std::{error::Error, fs};

use super::directed_expr_eval::compile_dslx_module;
use super::expr_eval::{BlockEvaluator, bx_source, dslx_source};
use tempfile::tempdir;
use xlsynth::dslx::{ImportData, parse_and_typecheck};
use xlsynth_bx::{check_module, check_source_with_options, parse_module};
use xlsynth_pir::{IrValue, ir::NodePayload};

#[test]
fn shared_call_dimensions_infer_sign_and_width_independently() -> Result<(), Box<dyn Error>> {
    let source = r#"
fn width<N: u32>(x: sN[N], y: uN[N]) -> u32 { N }
fn signs<S: bool>(x: xN[S][4], y: xN[S][8]) -> u4 { x as u4 }
fn observe() -> (u32, u32, u32) {
    let x = 0xff;
    let y = 0xf;
    let shifted = ((x >> u1:1) as u32, (y >> u1:1) as u32);
    let witness = (width(x, u16:0), signs(y, s8:0));
    (shifted.0, shifted.1, witness.0)
}
const OBSERVED = observe();
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed("(bits[32]:127, bits[32]:4294967295, bits[32]:16)")?
    );
    Ok(())
}

#[test]
fn explicit_value_arguments_and_named_map_constrain_earlier_uses() -> Result<(), Box<dyn Error>> {
    let source = r#"
fn get<K: u8>() -> u8 { K }
fn mapped(x: s8) -> bool { x < s8:0 }
fn observe() -> (u32, u32, u8, bool[1]) {
    let k = 1;
    let seen_k = (!k) as u32;
    let x = 0xff;
    let seen_x = (x >> u1:1) as u32;
    (seen_k, seen_x, get<k>(), map([x], mapped))
}
const OBSERVED = observe();
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed("(bits[32]:254, bits[32]:4294967295, bits[8]:1, [bits[1]:1])")?
    );
    Ok(())
}

#[test]
fn scoped_constexpr_operands_preserve_inferred_local_widths() -> Result<(), Box<dyn Error>> {
    let argument = "({ let x = 1; let seen = (!x) as u32; let _ = take8(x); seen })";
    let declarations = r#"
fn take8(x: u8) -> u8 { x }
fn get<K: u32>() -> u32 { K }
fn add<K: u32>(x: u32) -> u32 { K + x }
fn width<N: u32>(x: uN[N]) -> u32 { N }
struct Tag<N: u32> { field: uN[N] }
struct Mixed<T, N: u32> { field: uN[N], tag: T }
"#;
    for (expression, expected) in [
        (format!("get<{{{argument}}}>()"), 254),
        (format!("map([u32:0], add<{{{argument}}}>)[u32:0]"), 254),
        (
            format!("width((Tag<{{{argument}}}> {{ field: 0 }}).field)"),
            254,
        ),
        (
            format!("width((Mixed<u8, {{{argument}}}> {{ field: 0, tag: 0 }}).field)"),
            254,
        ),
        (format!("width(zero!<Tag<{{{argument}}}>>().field)"), 254),
        (format!("bit_count<uN[{argument}]>()"), 254),
        (format!("width((uN[256]:7)[0+:uN[{argument}]])"), 254),
        (
            format!("get<{{{}}}>()", argument.replace("= 1;", "= zero!();")),
            255,
        ),
    ] {
        let source =
            format!("{declarations} fn probe() -> u32 {{ {expression} }} const Q = probe();");
        let checked = check_module(&parse_module(&source)?)?;
        assert_eq!(
            checked.constants()[0].value,
            IrValue::make_ubits(32, expected)?,
            "{expression}"
        );
    }
    Ok(())
}

#[test]
fn result_width_uses_a_value_parametric_or_input_shape() -> Result<(), Box<dyn Error>> {
    let source = r#"
fn f<X: u32>() -> uN[X] { zero!() }
fn pack<N: u32>(flags: bool[N]) -> uN[array_size(flags)] {
    flags as uN[array_size(flags)]
}
const RESULT: (u5, u4, u4) = {
    let values = (f<5>(), pack([false, false, false, false]), pack([true, true, true, true]));
    values
};
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed("(bits[5]:0, bits[4]:0, bits[4]:15)")?,
    );

    Ok(())
}

#[test]
fn function_dimensions_cannot_use_data_parameter_values() -> Result<(), Box<dyn Error>> {
    for (param_type, result_type, literal, dimension) in [
        ("u32", "uN[x]", "u32:5", "bit width"),
        ("u32[1]", "uN[x[0]]", "u32[1]:[5]", "bit width"),
        ("u32", "u8[x]", "u32:3", "array length"),
        ("bool", "xN[x][8]", "true", "bit signedness"),
    ] {
        let decl = format!("fn f(x: {param_type}) -> {result_type} {{ zero!() }}");
        for call in [String::new(), format!("const RESULT = f({literal});")] {
            let error = check_module(&parse_module(&format!("{decl} {call}"))?).unwrap_err();
            assert_eq!(
                error,
                format!("fn 'f': {dimension} requires a compile-time constant")
            );
        }
    }
    Ok(())
}

#[test]
fn signature_dimensions_see_earlier_data_parameters_at_specialization() -> Result<(), Box<dyn Error>>
{
    let declarations = r#"
const x = u32:9;
fn narrow<N:u32>(x:u32) -> uN[if N == u32:4 { u32:5 } else { x }] {
    x as uN[if N == u32:4 { u32:5 } else { x }]
}
fn later<N:u32>(x:u32, y:uN[if N == u32:4 { u32:5 } else { x }]) -> u32 { y as u32 }
fn earlier<N:u32>(y:uN[x], x:u32) -> u32 { y as u32 }
fn infer<N:u32>(witness:uN[N], x:u32) -> uN[if N == u32:4 { u32:5 } else { x }] {
    x as uN[if N == u32:4 { u32:5 } else { x }]
}
"#;
    let call = "(narrow<4>(v), later<4>(v, 31), earlier<4>(u9:511, v), infer(u4:0,v))";
    let result = "(u5,u32,u32,u5)";
    let bx = format!("{declarations}\n{}", bx_source("v:u32", result, call));
    let checked = check_module(&parse_module(&bx)?)?;
    let native = format!("{declarations}\n{}", dslx_source("v:u32", result, call));
    assert_eq!(
        BlockEvaluator::lower(&checked, &bx)?.compare_ir(
            &compile_dslx_module(&native, &[])?,
            &[IrValue::make_ubits(32, 63)?],
        )?,
        IrValue::parse_typed("(bits[5]:31, bits[32]:31, bits[32]:511, bits[5]:31)")?
    );

    for (call, result) in [
        ("narrow<3>(u32:9)", "u9"),
        ("later<3>(u32:9,u9:0)", "u32"),
        ("infer(u3:0,u32:9)", "u9"),
    ] {
        let source = format!("{declarations}\nfn sample()->{result} {{ {call} }}");
        let error = check_module(&parse_module(&source)?).unwrap_err();
        assert!(
            error.contains("requires a compile-time constant"),
            "{error}"
        );
        assert!(
            parse_and_typecheck(&source, "sample.x", "sample", &mut ImportData::default()).is_err()
        );
    }
    Ok(())
}

#[test]
fn scalar_and_enum_match_patterns_compare_against_the_bound_parametric()
-> Result<(), Box<dyn Error>> {
    let declarations = r#"
enum Phase:u8 { Cold=2, Hot=7 }
fn number<N:u8>(x:u8) -> bool {
    let _ = { let N = x; N + u8:1 };
    match x { N => true, _ => false }
}
fn phase<P:Phase>(x:Phase) -> bool { match x { P => true, _ => false } }
"#;
    let body = "(number<2>(x), phase<{Phase::Hot}>(x as Phase))";
    let bx = format!("{declarations}\n{}", bx_source("x:u8", "(bool,bool)", body));
    // Only BX permits the nested let to shadow the parametric. Its scope
    // ends before the match, so both programs should still match against N.
    let nested = "let _ = { let N = x; N + u8:1 };";
    let native = format!(
        "{}\n{}",
        declarations.replace(nested, "let _ = { let local = x; local + u8:1 };"),
        dslx_source("x:u8", "(bool,bool)", body)
    );
    let reference = compile_dslx_module(&native, &[])?;
    let checked = check_module(&parse_module(&bx)?)?;
    let evaluator = BlockEvaluator::lower(&checked, &bx)?;
    for (x, expected) in [(2, "(bits[1]:1,bits[1]:0)"), (7, "(bits[1]:0,bits[1]:1)")] {
        assert_eq!(
            evaluator.compare_ir(&reference, &[IrValue::make_ubits(8, x)?])?,
            IrValue::parse_typed(expected)?
        );
    }
    let shadowed = bx.replace(nested, "let N = x;");
    assert!(check_module(&parse_module(&shadowed)?).is_err());
    Ok(())
}

#[test]
fn a_parametric_binding_can_name_a_concrete_imported_dslx_struct() -> Result<(), Box<dyn Error>> {
    let directory = tempdir()?;
    fs::write(
        directory.path().join("cfg.x"),
        "pub struct Config<N:u32> { gain:uN[N] }",
    )?;
    let options = search_paths(&[directory.path()]);
    let declaration = "fn gain<C:cfg::Config<8> = {cfg::Config<8> {gain:u8:3}}>() -> u8 { C.gain }";
    let result = "(u8,u8)";
    let body = "(gain(), gain<{cfg::Config<8> {gain:u8:9}}>())";
    let bx = format!("use cfg;\n{declaration}\n{}", bx_source("", result, body));
    let native = format!(
        "import cfg;\n{declaration}\n{}",
        dslx_source("", result, body)
    );
    let checked = check_source_with_options(&bx, &options)?;
    let reference = compile_dslx_module(&native, &[directory.path()])?;
    assert_eq!(
        BlockEvaluator::lower(&checked, &bx)?.compare_ir(&reference, &[])?,
        IrValue::parse_typed("(bits[8]:3, bits[8]:9)")?
    );
    Ok(())
}

#[test]
fn nominal_parametrics_retain_enum_and_struct_identity_across_bx_imports()
-> Result<(), Box<dyn Error>> {
    let declarations = r#"
pub enum Phase:u8 { Warm=1, Hot=2 }
pub struct Config { gain:u8 }
pub fn code<P:Phase={Phase::Warm}>() -> u8 { P as u8 }
pub fn gain<C:Config={Config {gain:u8:3}}>() -> u8 { C.gain }
"#;
    let result = "(u8,u8,u8,u8)";
    let body = "(code(), code<{Phase::Hot}>(), gain(), gain<{Config {gain:u8:9}}>())";
    let native = format!("{declarations}\n{}", dslx_source("", result, body));
    let reference = compile_dslx_module(&native, &[])?;
    let expected = IrValue::parse_typed("(bits[8]:1, bits[8]:2, bits[8]:3, bits[8]:9)")?;
    let bx = format!("{declarations}\n{}", bx_source("", result, body));
    let checked = check_module(&parse_module(&bx)?)?;
    assert_eq!(
        BlockEvaluator::lower(&checked, &bx)?.compare_ir(&reference, &[])?,
        expected
    );

    let directory = tempdir()?;
    fs::write(directory.path().join("settings.bx"), declarations)?;
    let options = search_paths(&[directory.path()]);
    let imported = format!(
        "use settings::{{code,gain,Config,Phase}};\n{}",
        bx_source("", result, body)
    );
    let checked = check_source_with_options(&imported, &options)?;
    assert_eq!(
        BlockEvaluator::lower(&checked, &imported)?.compare_ir(&reference, &[])?,
        expected
    );

    let other_types = "enum OtherPhase:u8 { Hot=2 } struct OtherConfig { gain:u8 }";
    for wrong_actual in [
        "code<{OtherPhase::Hot}>()",
        "gain<{OtherConfig {gain:u8:9}}>()",
    ] {
        let bx = format!(
            "use settings::{{code,gain}};\n{other_types}\n{}",
            bx_source("", "u8", wrong_actual)
        );
        assert!(
            check_source_with_options(&bx, &options).is_err(),
            "{wrong_actual}"
        );
        let native = format!(
            "{declarations}\n{other_types}\n{}",
            dslx_source("", "u8", wrong_actual)
        );
        assert!(compile_dslx_module(&native, &[]).is_err(), "{wrong_actual}");
    }
    Ok(())
}

#[test]
fn identical_values_reuse_a_function_with_a_literal_body() -> Result<(), Box<dyn Error>> {
    let declaration = "fn tag<K:u8>() -> u8 { K }";
    let body = "(tag<3>(), tag<5>(), tag<u8:3>())";
    let result = "(u8, u8, u8)";
    let bx = format!("{declaration}\n{}", bx_source("", result, body));
    let native = format!("{declaration}\n{}", dslx_source("", result, body));
    let checked = check_module(&parse_module(&bx)?)?;
    assert_eq!(checked.functions().len(), 2);
    assert!(checked.functions().iter().all(|f| f.params.is_empty()));
    let evaluator = BlockEvaluator::lower(&checked, &bx)?;
    let targets = evaluator
        .function
        .nodes
        .iter()
        .filter_map(|n| match &n.payload {
            NodePayload::Invoke { to_apply, .. } => Some(to_apply),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(targets.len(), 3);
    assert_ne!(targets[0], targets[1]);
    assert_eq!(targets[0], targets[2]);
    assert_eq!(
        evaluator.compare_ir(&compile_dslx_module(&native, &[])?, &[])?,
        IrValue::parse_typed("(bits[8]:3, bits[8]:5, bits[8]:3)")?
    );
    Ok(())
}

#[test]
fn computed_actual_uses_caller_scope_while_default_and_body_use_definition_scope()
-> Result<(), Box<dyn Error>> {
    let declarations = r#"
const STEP = u8:2;
fn bump(x:u8) -> u8 { x + u8:1 }
fn combine<A:u8, B:u8={STEP}>(x:u8) -> (u8,u8,u8) { (A, B, x + STEP) }
fn wrapper(x:u8) -> (u8,u8,u8) {
    let STEP = u8:7;
    combine<{bump(STEP)}>(x)
}
"#;
    let bx = format!(
        "{declarations}\n{}",
        bx_source("x:u8", "(u8,u8,u8)", "wrapper(x)")
    );
    let native = format!(
        "{declarations}\n{}",
        dslx_source("x:u8", "(u8,u8,u8)", "wrapper(x)")
    );
    let checked = check_module(&parse_module(&bx)?)?;
    let evaluator = BlockEvaluator::lower(&checked, &bx)?;
    assert_eq!(
        evaluator.compare_ir(
            &compile_dslx_module(&native, &[])?,
            &[IrValue::make_ubits(8, 10)?]
        )?,
        IrValue::parse_typed("(bits[8]:8, bits[8]:2, bits[8]:12)")?
    );
    Ok(())
}

#[test]
fn a_module_constant_can_call_nested_value_specializations() -> Result<(), Box<dyn Error>> {
    let declarations = r#"
fn add<K:u8>(x:u8) -> u8 { x + K }
fn adjust<K:u8>(x:u8) -> u8 { add<K>(add<1>(x)) }
const ANSWER = adjust<2>(u8:39);
"#;
    let bx = format!("{declarations}\n{}", bx_source("", "u8", "ANSWER"));
    let native = format!("{declarations}\n{}", dslx_source("", "u8", "ANSWER"));
    let checked = check_module(&parse_module(&bx)?)?;
    let expected = IrValue::make_ubits(8, 42)?;
    assert_eq!(checked.constants()[0].value, expected);
    let evaluator = BlockEvaluator::lower(&checked, &bx)?;
    assert_eq!(
        evaluator.compare_ir(&compile_dslx_module(&native, &[])?, &[])?,
        expected
    );
    Ok(())
}

#[test]
fn an_explicit_value_typechecks_the_default_with_the_binding_in_scope() -> Result<(), Box<dyn Error>>
{
    let bad = "fn tag<K:u8={u16:1}>() -> u8 { K } fn sample() -> u8 { tag<7>() }";
    assert!(check_module(&parse_module(bad)?).is_err());
    assert!(compile_dslx_module(bad, &[]).is_err());

    let declaration = "fn tag<K:u8={K}>() -> u8 { K }";
    let bx = format!("{declaration}\n{}", bx_source("", "u8", "tag<7>()"));
    let native = format!("{declaration}\n{}", dslx_source("", "u8", "tag<7>()"));
    let checked = check_module(&parse_module(&bx)?)?;
    let evaluator = BlockEvaluator::lower(&checked, &bx)?;
    assert_eq!(
        evaluator.compare_ir(&compile_dslx_module(&native, &[])?, &[])?,
        IrValue::make_ubits(8, 7)?
    );
    Ok(())
}

#[test]
fn array_literal_inference_uses_evidence_from_earlier_arguments() -> Result<(), Box<dyn Error>> {
    let declarations = r#"
fn size<M:u32>(xs:u8[M])->u32 { M }
fn leading<N:u32>(x:uN[N], xs:uN[N][1])->u32 { N }
fn trailing<N:u32>(xs:uN[N][1], x:uN[N])->u32 { N }
"#;
    let empty = format!(
        "{declarations}\nfn sample()->(u32,u32) {{ let e:u8[0]=[]; (size<0>([]), size(e)) }}"
    );
    check_module(&parse_module(&empty)?)?;
    parse_and_typecheck(&empty, "sample.x", "sample", &mut ImportData::default())?;

    let body = "leading(u8:3,[1])";
    let bx = format!("{declarations}\n{}", bx_source("", "u32", body));
    let native = format!("{declarations}\n{}", dslx_source("", "u32", body));
    let checked = check_module(&parse_module(&bx)?)?;
    assert_eq!(
        BlockEvaluator::lower(&checked, &bx)?
            .compare_ir(&compile_dslx_module(&native, &[])?, &[])?,
        IrValue::make_ubits(32, 8)?
    );

    for call in ["size([])", "trailing([1],u8:3)"] {
        let source = format!("{declarations}\nfn sample()->u32 {{ {call} }}");
        assert!(check_module(&parse_module(&source)?).is_err(), "{source}");
        assert!(
            parse_and_typecheck(&source, "sample.x", "sample", &mut ImportData::default()).is_err(),
            "{source}"
        );
    }
    Ok(())
}

#[test]
fn helper_calls_can_compute_slice_widths_and_loop_bounds() -> Result<(), Box<dyn Error>> {
    let declarations = r#"
fn successor(n:u32)->u32 { n + u32:1 }
fn sample_width<N:u32>(x:uN[N])->(uN[N],u32) {
    let slice = x[0+:uN[successor(N)-u32:1]];
    let sum = for (i,acc) in u32:0..successor(N) { acc+i }(u32:0);
    (slice,sum)
}
"#;
    let bx = format!(
        "{declarations}\n{}",
        bx_source("x:u8", "(u8,u32)", "sample_width(x)")
    );
    let native = format!(
        "{declarations}\n{}",
        dslx_source("x:u8", "(u8,u32)", "sample_width(x)")
    );
    let checked = check_module(&parse_module(&bx)?)?;
    assert_eq!(
        BlockEvaluator::lower(&checked, &bx)?.compare_ir(
            &compile_dslx_module(&native, &[])?,
            &[IrValue::make_ubits(8, 127)?]
        )?,
        IrValue::parse_typed("(bits[8]:127, bits[32]:36)")?
    );
    Ok(())
}

#[test]
fn a_callback_template_can_compute_an_actual_with_a_value_parametric_helper()
-> Result<(), Box<dyn Error>> {
    let helpers = r#"
fn value<K:u8>() -> u8 { K }
fn add<K:u8>(x:u8) -> u8 { x+K }
fn identity(x:u8) -> u8 { x }
"#;
    let bx = format!(
        "{helpers}\nfn wrap<F:fn(u8)->u8>(x:u8)->u8 {{ add<{{value<3>()}}>(F(x)) }}\n{}",
        bx_source("x:u8", "u8", "wrap<identity>(x)")
    );
    let native = format!(
        "{helpers}\n{}",
        dslx_source("x:u8", "u8", "add<{value<3>()}>(identity(x))")
    );
    let checked = check_module(&parse_module(&bx)?)?;
    assert_eq!(
        BlockEvaluator::lower(&checked, &bx)?.compare_ir(
            &compile_dslx_module(&native, &[])?,
            &[IrValue::make_ubits(8, 39)?]
        )?,
        IrValue::make_ubits(8, 42)?
    );
    Ok(())
}

#[test]
fn parametric_matches_require_constant_inputs_in_every_arm() -> Result<(), Box<dyn Error>> {
    let declaration = "fn tag<N:u32>()->u32 { N }";
    for (body, accepted) in [
        ("tag<{match true { true=>u32:2, _=>x }}>()", false),
        (
            "let k=match true { true=>u32:2, _=>x }; let alias=k; tag<alias>()",
            false,
        ),
        (
            "tag<{match true { true=>u32:2, _=>if true {u32:2} else {x} }}>()",
            false,
        ),
        (
            "tag<{if true {u32:2} else {match true { true=>u32:2, _=>x }}}>()",
            true,
        ),
        (
            "let k=if true {u32:2} else {x}; tag<{match true { true=>u32:2, _=>k }}>()",
            true,
        ),
    ] {
        let source = format!("{declaration} fn sample(x:u32)->u32 {{ {body} }}");
        let native = parse_and_typecheck(&source, "sample.x", "sample", &mut ImportData::default());
        assert_eq!(native.is_ok(), accepted, "{source}");
        let checked = check_module(&parse_module(&source)?);
        if accepted {
            checked?;
        } else {
            assert!(
                checked
                    .unwrap_err()
                    .contains("requires a compile-time constant"),
                "{source}"
            );
        }
    }

    // Ordinary BX folding can still supply a reset from the selected match arm.
    let bx = format!(
        "{declaration} block b(clk,x:u32)->u32 {{ let k=match true {{ true=>u32:2, _=>x }}; reg q:u32=k; q:=x; q }}"
    );
    let checked = check_module(&parse_module(&bx)?)?;
    let expected = IrValue::make_ubits(32, 2)?;
    assert!(checked.blocks()[0].statements.iter().any(|stmt| {
        matches!(&stmt.kind, xlsynth_bx::check::CheckedStmtKind::Reg { reset: Some(value), .. } if value == &expected)
    }));
    Ok(())
}

#[test]
fn a_bound_conditional_can_supply_a_constexpr_helper_result() -> Result<(), Box<dyn Error>> {
    let declarations = r#"
fn tag<N:u32>()->u32 { N }
fn successor(x:u32)->u32 { x+u32:1 }
fn bound(x:u32)->u32 {
    let a = if true { successor(u32:1) } else { x };
    let b = a;
    tag<b>()
}
"#;
    let bx = format!("{declarations}\n{}", bx_source("x:u32", "u32", "bound(x)"));
    let native = format!(
        "{declarations}\n{}",
        dslx_source("x:u32", "u32", "bound(x)")
    );
    let checked = check_module(&parse_module(&bx)?)?;
    assert_eq!(
        BlockEvaluator::lower(&checked, &bx)?.compare_ir(
            &compile_dslx_module(&native, &[])?,
            &[IrValue::make_ubits(32, 19)?],
        )?,
        IrValue::make_ubits(32, 2)?,
    );
    Ok(())
}

#[test]
fn a_constexpr_index_must_be_in_bounds_when_used_as_a_parametric() -> Result<(), Box<dyn Error>> {
    let declarations = "fn tag<N:u32>()->u32 { N }";
    for (index, accepted) in [(1, true), (2, false)] {
        let body =
            format!("let a=if true {{u32:{index}}} else {{x}}; let k=[u32:3,u32:4][a]; tag<k>()");
        let source = format!("{declarations}\nfn sample(x:u32)->u32 {{ {body} }}");
        let bx = check_module(&parse_module(&source)?);
        let native = parse_and_typecheck(&source, "sample.x", "sample", &mut ImportData::default());
        assert_eq!(bx.is_ok(), accepted, "{source}");
        assert_eq!(native.is_ok(), accepted, "{source}");
    }

    let body = "[u32:3,u32:4][x]";
    let bx = format!("{declarations}\n{}", bx_source("x:u32", "u32", body));
    let native = format!("{declarations}\n{}", dslx_source("x:u32", "u32", body));
    let checked = check_module(&parse_module(&bx)?)?;
    assert_eq!(
        BlockEvaluator::lower(&checked, &bx)?.compare_ir(
            &compile_dslx_module(&native, &[])?,
            &[IrValue::make_ubits(32, 2)?],
        )?,
        IrValue::make_ubits(32, 4)?,
    );
    Ok(())
}
