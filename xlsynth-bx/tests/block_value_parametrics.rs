// SPDX-License-Identifier: Apache-2.0

//! Exercise block specialization, value arguments, and dependent signatures.

mod support;

use std::error::Error;
use std::fs;
use std::path::Path;
use support::search_paths;

use tempfile::tempdir;
use xlsynth::{DslxConvertOptions, XlsIrValue, convert_dslx_to_ir};
use xlsynth_bx::{
    ResetBehavior, check_module, check_module_with_options, compile, compile_with_options,
    empty_package, parse_module,
};
use xlsynth_codegen::{BlockCodegenOptions, emit_system_verilog};
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvaluator, RegisterInit};
use xlsynth_pir::block_inline::inline_all_blocks_in_package;
use xlsynth_pir::block2fn::combinational_block_to_fn;
use xlsynth_pir::ir::Type;
use xlsynth_pir::ir_eval::eval_fn_in_package_value;
use xlsynth_vastly::{FixtureRunner, compile_pipeline_module};

#[test]
fn mixed_struct_port_types_bind_dimensions_inside_the_type_argument() -> Result<(), Box<dyn Error>>
{
    let source = r#"
struct Tagged<T, Tag: u32> { data: T }

block stage<W: u32, N: u32>(clk, input: Tagged<bits[W][N], 7>) -> Tagged<bits[W][N], 7> {
    reg q: bits[W][N];
    q := input.data;
    Tagged { data: q }
}

pub block capture(clk, words: Tagged<u12[3], 7>) -> u12[3] {
    let saved = stage<12, 3>(words);
    saved.data
}
"#;
    let package = compile(source, empty_package("design"), ResetBehavior::default())?;
    let capture = package.get_top_block().ok_or("missing capture")?;
    let [instance] = capture.instantiations.as_slice() else {
        panic!("expected one stage instance");
    };
    let stage = package.get_block(&instance.block).ok_or("missing stage")?;
    let data = stage.get_output_port("data").ok_or("missing data field")?;
    assert_eq!(stage.port_type(data), &Type::new_array(Type::Bits(12), 3));
    Ok(())
}

#[test]
fn block_value_formals_shadow_module_constants_in_their_own_struct_arguments() -> Result<(), String>
{
    let source = r#"
const D = u32:7;
struct Word<W: u32> { x: uN[W] }
block hold<D: Word<D>>(clk, v: bool) -> bool {
    reg q: bool;
    q := v;
    q
}
pub block circuit(clk, v: bool) -> bool {
    let y = hold<{Word<7>{x: u7:1}}>(v);
    y
}
"#;
    check_module(&parse_module(&source.replace("hold<D:", "hold<V:"))?)?;
    assert_eq!(
        check_module(&parse_module(source)?).unwrap_err(),
        "block 'hold': struct 'Word' parametric 'W': unknown value 'D'"
    );
    Ok(())
}

#[test]
fn unused_dimension_dependent_ports_check_independent_struct_arguments() -> Result<(), String> {
    for (formals, arguments, expected) in [
        ("T, Tag: u32", "u8, true", "u32"),
        ("T, Tag: u32", "bits[W], true", "u32"),
        ("T, Tag: u32", "bits[ceillog2(W)], true", "u32"),
        ("T, U, Tag: U", "bits[W], u8, true", "u8"),
        ("T, N: u32, Tag: bits[N]", "bits[W], 8, true", "u8"),
    ] {
        let source = format!(
            r#"
struct Tagged<{formals}> {{ data: T }}
block stage<W: u32>(clk, x: Tagged<{arguments}>) -> bool {{ true }}
pub block top(clk, x: bool) -> bool {{ x }}
"#,
        );
        let error = check_module(&parse_module(&source)?).unwrap_err();
        assert_eq!(
            error,
            format!(
                "block 'stage': struct 'Tagged' parametric 'Tag': expected {expected}, got bool"
            )
        );
    }
    Ok(())
}

#[test]
fn unused_dimension_dependent_ports_check_concrete_struct_defaults() -> Result<(), String> {
    for (formals, expected) in [
        ("T, Tag: u32 = {true}", "u32"),
        ("T, N: u32 = {8}, Tag: bits[N] = {true}", "u8"),
        ("T, N: u32 = {bit_count<T>()}, Tag: u32 = {true}", "u32"),
    ] {
        let source = format!(
            r#"
struct Tagged<{formals}> {{ data: T }}
block stage<W: u32>(clk, x: Tagged<bits[W]>) -> bool {{ true }}
pub block top(clk, x: bool) -> bool {{ x }}
"#,
        );
        let error = check_module(&parse_module(&source)?).unwrap_err();
        assert_eq!(
            error,
            format!(
                "block 'stage': struct 'Tagged' default for 'Tag': expected {expected}, got bool"
            )
        );
    }
    Ok(())
}

#[test]
fn specializing_a_block_checks_the_types_of_forwarded_struct_arguments()
-> Result<(), Box<dyn Error>> {
    let directory = tempdir()?;
    let template = "struct Tag<N: u32, Value: uN[N]> { data: u8 }";
    fs::write(directory.path().join("words.x"), format!("pub {template}"))?;
    let options = search_paths(&[directory.path()]);
    for (decl, name, context) in [
        (template, "Tag", "struct 'Tag' parametric 'Value': "),
        ("use words;", "words::Tag", ""),
    ] {
        let source = format!(
            "{decl} block stage<N: u32, S: bool>(clk, x: {name}<32, S>) -> bool {{ true }}"
        );
        check_module_with_options(&parse_module(&source)?, &options)?;
        let called =
            format!("{source} pub block top(clk) -> bool {{ let q = stage<1, true>(zero!()); q }}");
        assert_eq!(
            check_module_with_options(&parse_module(&called)?, &options).unwrap_err(),
            format!("block 'top': let 'q': call to block 'stage': {context}expected u32, got bool"),
        );
        // N may be one, in which case S is a valid argument for Value.
        let dependent = called.replace("<32, S>", "<N, S>");
        check_module_with_options(&parse_module(&dependent)?, &options)?;
    }
    Ok(())
}

#[test]
fn unused_block_checks_fixed_types_of_omitted_dslx_struct_arguments() -> Result<(), Box<dyn Error>>
{
    let directory = tempdir()?;
    fs::write(
        directory.path().join("words.x"),
        "pub struct Tag<N: u32, Flag: bool = {N != u32:0}, X: u8 = {u8:2}> { data: uN[N] }",
    )?;
    let options = search_paths(&[directory.path()]);
    for (width, context) in [("N", ""), ("32", "words::Tag<u32:32>: ")] {
        let source = format!(
            "use words; block stage<N: u32>(clk, x: words::Tag<{width}>) -> bool {{ true }}"
        );
        assert_eq!(
            check_module_with_options(&parse_module(&source)?, &options).unwrap_err(),
            format!(
                "block 'stage': {context}DSLX struct parametric 'X' of 'words::Tag' has unsupported type 'uN[8]'; expected bool or u32"
            ),
        );
    }
    Ok(())
}

#[test]
fn unused_block_checks_dslx_struct_types_through_default_chains() -> Result<(), Box<dyn Error>> {
    let directory = tempdir()?;
    fs::write(
        directory.path().join("words.x"),
        r#"
const BASE = u32:3;
fn width(v: u32) -> u32 { v + u32:5 }
pub struct Known<N: u32, V: u32 = {BASE}, W: u32 = {width(V)}, X: uN[W] = {uN[W]:0}> { data: uN[N] }
pub struct Dependent<N: u32, V: u32 = {N}, W: u32 = {width(V)}, X: uN[W] = {uN[W]:0}> { data: uN[N] }
"#,
    )?;
    let options = search_paths(&[directory.path()]);
    let source = "use words; block stage<N: u32>(clk, x: words::Known<N>) -> bool { true }";
    assert_eq!(
        check_module_with_options(&parse_module(source)?, &options).unwrap_err(),
        "block 'stage': DSLX struct parametric 'X' of 'words::Known' has unsupported type 'uN[8]'; expected bool or u32",
    );
    let dependent = source.replace("::Known", "::Dependent");
    check_module_with_options(&parse_module(&dependent)?, &options)?;
    Ok(())
}

#[test]
fn dslx_struct_parametrics_resolve_formal_names_in_their_lexical_scope()
-> Result<(), Box<dyn Error>> {
    let directory = tempdir()?;
    let templates = r#"
const N = u32:8;
struct Dims { N: u32 }
pub struct Local<K: u32, W: u32 = {{ let N = u32:7; N + u32:1 }}, X: uN[W] = {uN[W]:0}> { data: uN[K] }
pub struct Field<N: u32, W: u32 = {(Dims { N: u32:8 }).N}, X: uN[W] = {uN[W]:0}> { data: uN[N] }
pub struct FieldType<N: u32, V: uN[(Dims { N: u32:8 }).N]> { data: uN[N] }
pub struct FieldDependent<K: u32, N: uN[K], W: u32 = {(Dims { N: u32:8 }).N}, X: uN[W] = {uN[W]:0}> { data: uN[K] }
pub struct Forward<N: u32, W: u32 = {N}, X: uN[W] = {uN[W]:0}> { data: uN[N] }
pub struct Shorthand<N: u32, W: u32 = {(Dims { N }).N}, X: uN[W] = {uN[W]:0}> { data: uN[N] }
pub struct Select<N: u32, W: u32 = {const if N == u32:32 { u32:32 } else { u32:8 }}, X: uN[W] = {uN[W]:0}> { data: uN[N] }
"#;
    let options = search_paths(&[directory.path()]);
    for inference in ["type_inference_v2", "type_inference_v1"] {
        fs::write(
            directory.path().join("words.x"),
            format!("#![feature({inference})]{templates}"),
        )?;
        for (name, arguments, formal) in [
            ("Local", "N", "X"),
            ("Field", "N", "X"),
            ("FieldType", "N, true", "V"),
            ("FieldDependent", "N, 0", "X"),
        ] {
            let source = format!(
                "use words; block stage<N: u32>(clk, x: words::{name}<{arguments}>) -> bool {{ true }}"
            );
            assert_eq!(
                check_module_with_options(&parse_module(&source)?, &options).err(),
                Some(format!(
                    "block 'stage': DSLX struct parametric '{formal}' of 'words::{name}' has unsupported type 'uN[8]'; expected bool or u32"
                )),
                "{name} {inference}"
            );
        }
        for name in ["Forward", "Shorthand", "Select"] {
            let source = format!(
                r#"
use words;
block stage<N: u32>(clk, x: words::{name}<N>) -> bool {{ true }}
pub block top(clk, x: words::{name}<32>) -> bool {{ let result = stage<32>(x); result }}
"#,
            );
            check_module_with_options(&parse_module(&source)?, &options)?;
        }
    }
    Ok(())
}

#[test]
fn imported_struct_parametric_probes_respect_declaration_order() -> Result<(), Box<dyn Error>> {
    let directory = tempdir()?;
    let file = directory.path().join("words.x");
    let templates = br#"
pub struct Word<N: u32, W: u32 = {clz(u32:1) + u32:1}, X: uN[W] = {uN[W]:0}> { data: uN[N] }
pub struct Annotated<N: u32, X: uN[clz(u32:1) + u32:1]> { data: uN[N] }
"#;
    let shadow = b"fn clz(x: u32) -> u32 { u32:7 }\n";
    let concrete = r#"
use words;
#[allow(combinational_block)]
pub block circuit(clk, a: words::Word<8>, b: words::Annotated<8, 0>) -> u8 { a.data + b.data }
"#;
    let generic = r#"
use words;
#[allow(combinational_block)]
block stage<N: u32>(clk, a: words::Word<N>, b: words::Annotated<N, 0>) -> bits[N] { a.data + b.data }
#[allow(combinational_block)]
pub block circuit(clk, a: words::Word<8>, b: words::Annotated<8, 0>) -> u8 {
    let result = stage<8>(a, b);
    result
}
"#;
    let options = search_paths(&[directory.path()]);
    for inference in ["type_inference_v2", "type_inference_v1"] {
        let mut prefix = format!("#![feature({inference})]\n").into_bytes();
        // This DSLX character occupies one raw byte before both declarations.
        prefix.extend_from_slice(b"fn byte() -> u8 { '\xff' }\n");
        fs::write(&file, [prefix.as_slice(), templates, shadow].concat())?;
        for source in [concrete, generic] {
            compile_with_options(
                source,
                empty_package("design"),
                ResetBehavior::default(),
                &options,
            )
            .map_err(|e| format!("{inference}: {e}"))?;
        }

        // When clz is already in scope, both expressions produce width 8.
        fs::write(&file, [prefix.as_slice(), shadow, templates].concat())?;
        for (name, args) in [("Word", "N"), ("Annotated", "N, 0")] {
            let stage = format!(
                "use words; block stage<N: u32>(clk, word: words::{name}<{args}>) -> bits[N] {{ word.data }}"
            );
            assert_eq!(
                check_module_with_options(&parse_module(&stage)?, &options).err(),
                Some(format!(
                    "block 'stage': DSLX struct parametric 'X' of 'words::{name}' has unsupported type 'uN[8]'; expected bool or u32"
                )),
                "{inference}"
            );
        }
    }
    Ok(())
}

#[test]
fn imported_struct_default_lambda_captures_a_fixed_or_forwarded_block_port_argument()
-> Result<(), Box<dyn Error>> {
    let directory = tempdir()?;
    let word = r#"
pub struct Word<N: u32, BASE: u32,
                W: u32 = {map([u32:0], |x: u32| x + BASE)[u32:0]},
                X: uN[W] = {uN[W]:0}> { data: uN[N], tag: uN[W] }
"#;
    let source = r#"
use words;
block fixed<N: u32>(clk, word: words::Word<N, 32>) -> u32 { word.tag }
block forwarded<N: u32, BASE: u32>(clk, word: words::Word<N, BASE>) -> bits[BASE] { word.tag }
pub block tags(clk, wide: words::Word<8, 32>, narrow: words::Word<32, 1>) -> (u32, u1) {
    let a = fixed<8>(wide);
    let b = forwarded<32, 1>(narrow);
    (a, b)
}
"#;
    let options = search_paths(&[directory.path()]);
    let module = parse_module(source)?;
    let unsupported = parse_module(
        "use words; block fixed<N: u32>(clk, word: words::Word<N, 8>) -> u8 { word.tag }",
    )?;
    for inference in ["type_inference_v2", "type_inference_v1"] {
        fs::write(
            directory.path().join("words.x"),
            format!("#![feature({inference})]{word}"),
        )?;
        check_module_with_options(&module, &options).map_err(|e| format!("{inference}: {e}"))?;
        assert_eq!(
            check_module_with_options(&unsupported, &options)
                .err()
                .as_deref(),
            Some(
                "block 'fixed': DSLX struct parametric 'X' of 'words::Word' has unsupported type 'uN[8]'; expected bool or u32"
            ),
            "{inference}"
        );
    }
    Ok(())
}

#[test]
fn imported_struct_literal_defaults_keep_their_contextual_types() -> Result<(), Box<dyn Error>> {
    let directory = tempdir()?;
    let word = r#"
pub struct Word<TAG: u32, N: u32, V: uN[N] = {0},
                X: uN[if V == uN[N]:0 { N } else { u32:8 }] = {0}> { data: uN[N] }
"#;
    let module = parse_module(
        r#"
use words;
block stage<TAG: u32>(clk, flag: words::Word<TAG, 1>, value: words::Word<TAG, 32>)
    -> (bool, u32) { (flag.data, value.data) }
"#,
    )?;
    let options = search_paths(&[directory.path()]);
    for inference in ["type_inference_v2", "type_inference_v1"] {
        fs::write(
            directory.path().join("words.x"),
            format!("#![feature({inference})]{word}"),
        )?;
        check_module_with_options(&module, &options).map_err(|e| format!("{inference}: {e}"))?;
    }
    Ok(())
}

#[test]
fn mixed_struct_value_type_can_depend_on_a_block_port_dimension() -> Result<(), String> {
    let source = r#"
struct Stamp<T, Init: T, Width: u32 = {bit_count<T>()}> { data: T }
block stage<W: u32>(clk, x: Stamp<bits[W], u8:1>) -> bits[W] { x.data }
pub block top(clk, x: Stamp<u8, u8:1, 8>) -> u8 {
    let result = stage<8>(x);
    result
}
"#;
    check_module(&parse_module(source)?)?;
    Ok(())
}

#[test]
fn imported_delay_specializes_by_depth_and_matches_dslx_cycles() -> Result<(), Box<dyn Error>> {
    let directory = tempdir()?;
    fs::write(
        directory.path().join("stages.bx"),
        r#"
const FIRST = u32:1;
fn end_of_delay(n: u32) -> u32 { FIRST + n }

block stage<T>(clk, data: T) -> T {
    reg q: T = zero!<T>();
    q := data;
    q
}

pub block delay<T, N: u32>(clk, data: T) -> T {
    unroll_for! (_, prev): (u32, T) in FIRST..end_of_delay(N) {
        let next = stage(prev);
        next
    }(data)
}
"#,
    )?;
    let source = r#"
use stages::delay;
const DEPTH = u32:3;

pub block pipeline(clk, x: u8, y: u8) -> (u8, u8, u8, u8) {
    let bypass = delay<0>(x);
    let short = delay<1>(x);
    let deep = delay<DEPTH>(x);
    let other = delay<{u32:1 + u32:2}>(y);
    (bypass, short, deep, other)
}
"#;
    let mut package = compile_with_options(
        source,
        empty_package("design"),
        ResetBehavior::default(),
        &search_paths(&[directory.path()]),
    )?;
    let top = package.get_top_block().expect("pipeline is the top");
    let [bypass, short, deep, other] = top.instantiations.as_slice() else {
        panic!("expected four delay instances");
    };
    for (instance, depth) in [(bypass, 0), (short, 1), (deep, 3), (other, 3)] {
        let delay = package
            .get_block(&instance.block)
            .expect("specialized delay");
        assert_eq!(delay.instantiations.len(), depth);
        assert_eq!(delay.reset.is_some(), depth > 0);
    }
    assert_eq!(deep.block, other.block);

    let reference = convert_dslx_to_ir(
        r#"
fn shift<N: u32>(rst: bool, data: u8, prev: u8[N]) -> u8[N] {
    for (i, next): (u32, u8[N]) in u32:0..N {
        let stage = if rst { u8:0 } else if i == u32:0 { data } else { prev[i - u32:1] };
        update(next, i, stage)
    }(prev)
}

fn step(rst: bool, x: u8, y: u8, prev: (u8[1], u8[3], u8[3])) -> (u8[1], u8[3], u8[3]) {
    (shift<1>(rst, x, prev.0), shift<3>(rst, x, prev.1), shift<3>(rst, y, prev.2))
}
"#,
        Path::new("delay_model.x"),
        &DslxConvertOptions::default(),
    )?;
    let step = reference.ir.get_function("__delay_model__step")?;
    let mut state = XlsIrValue::parse_typed(
        "([bits[8]:0], [bits[8]:0, bits[8]:0, bits[8]:0], [bits[8]:0, bits[8]:0, bits[8]:0])",
    )?;
    inline_all_blocks_in_package(&mut package)?;
    let rtl = emit_system_verilog(&package, &BlockCodegenOptions::default())?;
    let module = compile_pipeline_module(&rtl.system_verilog).unwrap();
    let mut runner = FixtureRunner::new(&module).unwrap();
    let ports = runner.port_bindings();
    let reset = ports.input("rst").unwrap();
    let x = ports.input("x").unwrap();
    let y = ports.input("y").unwrap();
    for (rst, lhs, rhs) in [
        (true, 0x11, 0xaa),
        (false, 0x22, 0xbb),
        (false, 0x33, 0xcc),
        (false, 0x44, 0xdd),
        (false, 0x55, 0xee),
        (true, 0x66, 0xff),
        (false, 0x77, 0x99),
    ] {
        state = step.interpret(&[
            XlsIrValue::make_ubits(1, u64::from(rst))?,
            XlsIrValue::make_ubits(8, lhs)?,
            XlsIrValue::make_ubits(8, rhs)?,
            state,
        ])?;
        let edge = runner
            .step_cycle_with_drive(&mut [], |drive| {
                drive.set_bool(&reset, rst)?;
                drive.set_u64(&x, lhs)?;
                drive.set_u64(&y, rhs)
            })
            .unwrap();
        let expected = [
            lhs,
            state.get_element(0)?.get_element(0)?.to_u64()?,
            state.get_element(1)?.get_element(2)?.to_u64()?,
            state.get_element(2)?.get_element(2)?.to_u64()?,
        ];
        let actual =
            ["out_0", "out_1", "out_2", "out_3"].map(|port| edge.outputs[port].to_u64_if_known());
        assert_eq!(actual, expected.map(Some));
    }
    Ok(())
}

#[test]
fn record_block_options_specialize_array_ports_and_register_behavior() -> Result<(), Box<dyn Error>>
{
    let directory = tempdir()?;
    fs::write(
        directory.path().join("buffers.bx"),
        r#"
pub struct BufferOpts { depth: u32, bypass: bool }
type Options = BufferOpts;
const DEFAULT = BufferOpts { depth: u32:2, bypass: false };

block hold<T>(clk, data: T, enable: bool) -> T {
    reg saved: T = zero!<T>();
    if enable { saved := data; }
    saved
}
#[allow(combinational_block)]
pub block buffer<OPTS: Options = {DEFAULT}>(clk, data: u8[OPTS.depth], enable: bool) -> u8[OPTS.depth] {
    let result = const if OPTS.bypass { data } else { hold(data, enable) };
    result
}
"#,
    )?;
    let source = r#"
use buffers::BufferOpts;
use buffers::buffer;
const PIPE = BufferOpts { bypass: false, depth: u32:2 };
const DEFAULT = BufferOpts { bypass: true, depth: u32:2 };
const WIDE = BufferOpts { depth: u32:3, bypass: false };
pub block circuit(clk, a: u8[2], b: u8[3], enable: bool) -> (u8[2], u8[2], u8[2], u8[3]) {
    let implicit = buffer(a, enable);
    let explicit = buffer<PIPE>(a, enable);
    let direct = buffer<DEFAULT>(a, enable);
    let wide = buffer<WIDE>(b, enable);
    (implicit, explicit, direct, wide)
}
"#;
    let mut package = compile_with_options(
        source,
        empty_package("design"),
        ResetBehavior::default(),
        &search_paths(&[directory.path()]),
    )?;
    let top = package.get_top_block().ok_or("missing circuit")?;
    let [implicit, explicit, direct, wide] = top.instantiations.as_slice() else {
        panic!("expected four buffer instances");
    };
    assert_eq!(implicit.block, explicit.block);
    assert_ne!(implicit.block, direct.block);
    assert_ne!(implicit.block, wide.block);
    for (instance, depth, children) in [(implicit, 2, 1), (direct, 2, 0), (wide, 3, 1)] {
        let buffer = package.get_block(&instance.block).ok_or("missing buffer")?;
        let data = buffer.get_input_port("data").ok_or("missing data")?;
        let out = buffer.get_output_port("out").ok_or("missing out")?;
        let ty = Type::new_array(Type::Bits(8), depth);
        assert_eq!(buffer.port_type(data), &ty);
        assert_eq!(buffer.port_type(out), &ty);
        assert_eq!(buffer.instantiations.len(), children);
    }

    inline_all_blocks_in_package(&mut package)?;
    let rtl = emit_system_verilog(&package, &BlockCodegenOptions::default())?;
    let module = compile_pipeline_module(&rtl.system_verilog).unwrap();
    let mut runner = FixtureRunner::new(&module).unwrap();
    let ports = runner.port_bindings();
    let reset = ports.input("rst").unwrap();
    let enable = ports.input("enable").unwrap();
    let a = ports.input("a").unwrap();
    let b = ports.input("b").unwrap();
    for (rst, en, words, wide_words, saved, wide_saved) in [
        (true, true, 0x1234, 0xabcdef, 0, 0),
        (false, true, 0x5678, 0x010203, 0x5678, 0x010203),
        (false, false, 0x9abc, 0x040506, 0x5678, 0x010203),
        (false, true, 0xff00, 0x070809, 0xff00, 0x070809),
        (true, false, 0x4321, 0x654321, 0, 0),
    ] {
        let edge = runner
            .step_cycle_with_drive(&mut [], |drive| {
                drive.set_bool(&reset, rst)?;
                drive.set_bool(&enable, en)?;
                drive.set_u64(&a, words)?;
                drive.set_u64(&b, wide_words)
            })
            .unwrap();
        let actual =
            ["out_0", "out_1", "out_2", "out_3"].map(|port| edge.outputs[port].to_u64_if_known());
        assert_eq!(actual, [saved, saved, words, wide_saved].map(Some));
    }
    Ok(())
}

#[test]
fn record_block_actuals_require_nominally_typed_constants() -> Result<(), String> {
    for (arg, diagnostic) in [
        ("OTHER", "expected BufferOpts, got Other"),
        (
            "runtime",
            "value parametric requires a compile-time constant",
        ),
    ] {
        let source = format!(
            r#"
struct BufferOpts {{ depth: u32 }}
struct Other {{ depth: u32 }}
const OTHER = Other {{ depth: u32:3 }};
block buffer<C: BufferOpts>(x: u32) -> u32 {{ C.depth + x }}
pub block circuit(runtime: BufferOpts, x: u32) -> u32 {{ let result = buffer<{arg}>(x); result }}
"#
        );
        let error = check_module(&parse_module(&source)?).unwrap_err();
        assert_eq!(
            error,
            format!(
                "block 'circuit': let 'result': value parametric 'C' of block 'buffer': {diagnostic}"
            )
        );
    }
    Ok(())
}

#[test]
fn concrete_record_block_parametrics_preserve_wide_fields() -> Result<(), Box<dyn Error>> {
    let source = r#"
struct Mask<N: u32> { value: bits[N] }
const LOW = Mask<128> { value: uN[128]:1 };
const HIGH = Mask<128> { value: uN[128]:0x10000000000000001 };
#[allow(combinational_block)]
block masked<M: Mask<128>>(x: uN[128]) -> uN[128] { x ^ M.value }
pub block circuit(x: uN[128]) -> (uN[128], uN[128]) {
    let a = masked<LOW>(x);
    let b = masked<HIGH>(x);
    (a, b)
}
"#;
    let mut package = compile(source, empty_package("design"), ResetBehavior::default())?;
    inline_all_blocks_in_package(&mut package)?;
    let function = combinational_block_to_fn(package.get_top_block().ok_or("missing circuit")?)?;
    assert_eq!(
        eval_fn_in_package_value(&package, &function, &[IrValue::make_ubits(128, 3)?]),
        IrValue::parse_typed("(bits[128]:2, bits[128]:0x10000000000000002)")?
    );
    Ok(())
}

#[test]
fn signed_block_parametrics_preserve_all_reset_bits_and_reuse_specializations()
-> Result<(), Box<dyn Error>> {
    let source = r#"
type Word = sN[96];
block capture<V: Word = {Word:-2}>(clk, x: Word) -> Word {
    reg q: Word = V;
    q := x;
    q
}
pub block circuit(clk, x: Word) -> (Word, Word, Word) {
    let a = capture(x);
    let b = capture<{-2}>(x);
    let c = capture<Word:0x1_ffff_ffff_ffff_fffe>(x);
    (a, b, c)
}
"#;
    let package = compile(source, empty_package("design"), ResetBehavior::default())?;
    let circuit = package.get_top_block().ok_or("missing circuit")?;
    let [a, b, c] = circuit.instantiations.as_slice() else {
        panic!("expected three capture instances");
    };
    assert_eq!(a.block, b.block);
    assert_ne!(b.block, c.block);
    for (instance, reset) in [
        (a, "bits[96]:0xffff_ffff_ffff_ffff_ffff_fffe"),
        (c, "bits[96]:0x1_ffff_ffff_ffff_fffe"),
    ] {
        let capture = package
            .get_block(&instance.block)
            .ok_or("missing capture")?;
        let [q] = capture.registers.as_slice() else {
            panic!("expected one register");
        };
        assert_eq!(q.reset_value, Some(IrValue::parse_typed(reset)?));
    }
    Ok(())
}

#[test]
fn input_and_result_inference_supply_dependent_block_defaults() -> Result<(), Box<dyn Error>> {
    let source = r#"
#[allow(combinational_block)]
block mask<N: u32, V: uN[N] = {N as uN[N]}>(x: uN[N]) -> uN[N] { x ^ V }
#[allow(combinational_block)]
block seed<N: u32, V: uN[N] = {N as uN[N]}>() -> uN[N] { V }
#[allow(combinational_block)]
block clear<T>() -> T { zero!<T>() }
pub block circuit(x: u11) -> (u11, u5, (u9, bool)) {
    let masked = mask(x);
    let seeded: u5 = seed();
    let cleared: (u9, bool) = clear();
    (masked, seeded, cleared)
}
"#;
    let mut package = compile(source, empty_package("design"), ResetBehavior::default())?;
    inline_all_blocks_in_package(&mut package)?;
    let function = combinational_block_to_fn(package.get_top_block().ok_or("missing circuit")?)?;
    assert_eq!(
        eval_fn_in_package_value(&package, &function, &[IrValue::make_ubits(11, 255)?]),
        IrValue::parse_typed("(bits[11]:244, bits[5]:5, (bits[9]:0, bits[1]:0))")?,
    );
    Ok(())
}

#[test]
fn expected_block_result_constrains_earlier_uses_of_a_literal_binding() -> Result<(), Box<dyn Error>>
{
    let source = r#"
#[allow(combinational_block)]
block add<T, BIAS: T = {T:1}>(x: T) -> T { x + BIAS }
#[allow(combinational_block)]
block invert<N: u32>(x: uN[N]) -> uN[N] { !x }
pub block circuit() -> (u16, u8, u8, u1) {
    let x = 1;
    let earlier = add(x);
    let y: u8 = add(x);
    let z: u8 = invert(x);
    let unconstrained = 1;
    let compact = add(unconstrained);
    (earlier as u16, y, z, compact)
}
"#;
    let mut package = compile(
        source,
        empty_package("typed_call"),
        ResetBehavior::default(),
    )?;
    inline_all_blocks_in_package(&mut package)?;
    let function = combinational_block_to_fn(package.get_top_block().ok_or("missing circuit")?)?;
    assert_eq!(
        eval_fn_in_package_value(&package, &function, &[]),
        IrValue::parse_typed("(bits[16]:2, bits[8]:2, bits[8]:254, bits[1]:0)")?
    );
    let typed = parse_module(&source.replace("let x = 1;", "let x: u1 = 1;"))?;
    assert_eq!(
        check_module(&typed).unwrap_err(),
        "block 'circuit': let 'y': input 'x', call to block 'add': expected u8, got u1"
    );
    Ok(())
}

#[test]
fn a_later_use_types_generic_call_literal_arguments() -> Result<(), Box<dyn Error>> {
    let source = r#"
#[allow(combinational_block)]
block same<N:u32>(x:uN[N]) -> uN[N] { x }
fn pair<T>(x:T, y:T) -> (T,T) { (x,y) }
pub block circuit() -> (u8,(s7,s7)) {
    let a = same(1);
    let b = pair(-1,2);
    (a,b)
}
"#;
    let mut package = compile(source, empty_package("design"), ResetBehavior::default())?;
    inline_all_blocks_in_package(&mut package)?;
    let function = combinational_block_to_fn(package.get_top_block().ok_or("missing circuit")?)?;
    assert_eq!(
        eval_fn_in_package_value(&package, &function, &[]),
        IrValue::parse_typed("(bits[8]:1, (bits[7]:127, bits[7]:2))")?,
    );
    Ok(())
}

#[test]
fn computed_parametric_port_dimensions_type_earlier_literal_uses() -> Result<(), Box<dyn Error>> {
    let source = r#"
const OFFSET = u32:3;
fn next(x: u32) -> u32 { x + u32:1 }
#[allow(combinational_block)]
block pass<N:u32={OFFSET + u32:1}, W:u32={N + N}>(x:uN[W]) -> bool { x == 1 }
fn odd<N:u32>(x:uN[next(N)]) -> bool { x == 1 }
pub block circuit() -> (u16, u16, u16, bool, bool, bool) {
    let OFFSET = u32:6;
    let a = 1;
    let b = 1;
    let c = 1;
    let first = (!a) as u16;
    let second = (!b) as u16;
    let third = (!c) as u16;
    let defaulted = pass(a);
    let explicit = pass<{OFFSET + u32:1}>(b);
    let calculated = odd<{next(OFFSET)}>(c);
    (first, second, third, defaulted, explicit, calculated)
}
"#;
    let mut package = compile(source, empty_package("design"), ResetBehavior::default())?;
    inline_all_blocks_in_package(&mut package)?;
    let function = combinational_block_to_fn(package.get_top_block().ok_or("missing circuit")?)?;
    assert_eq!(
        eval_fn_in_package_value(&package, &function, &[]),
        IrValue::parse_typed(
            "(bits[16]:254, bits[16]:16382, bits[16]:254, bits[1]:1, bits[1]:1, bits[1]:1)"
        )?,
    );
    Ok(())
}

#[test]
fn inferred_data_widths_and_record_defaults_type_dependent_port_operands()
-> Result<(), Box<dyn Error>> {
    let source = r#"
struct Options { width:u32 }
const DEFAULT = Options { width:u32:12 };
#[allow(combinational_block)]
block selected<C:Options={DEFAULT}>(x:uN[C.width]) -> bool { x == 1 }
fn wider<N:u32>(xs:u7[N], x:uN[N+u32:1]) -> bool { x == 1 }
fn next_width<N:u32>(witness:uN[N], x:uN[N+u32:1]) -> bool { x == 1 }
pub block circuit(xs:u7[2]) -> (u16, u16, u16, bool, bool, bool) {
    let a = 1;
    let b = 1;
    let first = (!a) as u16;
    let second = (!b) as u16;
    let c = 1;
    let witness = 1;
    let third = (!c) as u16;
    let ok = selected(a);
    let wide = wider(xs, b);
    let late = next_width(witness, c);
    let typed:u7 = witness;
    (first, second, third, ok, wide, late)
}
"#;
    let mut package = compile(source, empty_package("design"), ResetBehavior::default())?;
    inline_all_blocks_in_package(&mut package)?;
    let function = combinational_block_to_fn(package.get_top_block().ok_or("missing circuit")?)?;
    let input = IrValue::parse_typed("[bits[7]:0, bits[7]:0]")?;
    assert_eq!(
        eval_fn_in_package_value(&package, &function, &[input]),
        IrValue::parse_typed(
            "(bits[16]:4094, bits[16]:6, bits[16]:254, bits[1]:1, bits[1]:1, bits[1]:1)"
        )?,
    );
    Ok(())
}

#[test]
fn expected_results_and_projected_data_witnesses_type_computed_input_widths()
-> Result<(), Box<dyn Error>> {
    let source = r#"
#[allow(combinational_block)]
block draw<N:u32>(x:uN[N+u32:1]) -> uN[N] { x as uN[N] }
fn combine<N:u32, M:u32>(anchor:uN[M], x:uN[N+M]) -> (bool,uN[N]) { (true,x as uN[N]) }
pub block circuit() -> (u16,u16,u16,u8,(bool,u8),(bool,u8)) {
    let a = 1;
    let b = 1;
    let c = 1;
    let anchor = 1;
    let observed = ((!a) as u16, (!b) as u16, (!c) as u16);
    let result = draw(a);
    let inverted = combine(!anchor,b);
    let projected = combine((anchor,true).0,c);
    let _:u3 = anchor;
    (observed.0,observed.1,observed.2,result,inverted,projected)
}
"#;
    let mut package = compile(source, empty_package("design"), ResetBehavior::default())?;
    inline_all_blocks_in_package(&mut package)?;
    let function = combinational_block_to_fn(package.get_top_block().ok_or("missing circuit")?)?;
    assert_eq!(
        eval_fn_in_package_value(&package, &function, &[]),
        IrValue::parse_typed(
            "(bits[16]:510, bits[16]:2046, bits[16]:2046, bits[8]:1, (bits[1]:1, bits[8]:1), (bits[1]:1, bits[8]:1))"
        )?,
    );
    Ok(())
}

#[test]
fn enum_block_parametrics_keep_definition_scope_and_caller_identity() -> Result<(), Box<dyn Error>>
{
    let directory = tempdir()?;
    let options = search_paths(&[directory.path()]);
    fs::write(
        directory.path().join("settings.bx"),
        r#"
pub enum Phase: u8 { Cold = 2, Hot = 7 }
type Mode = Phase;
const DEFAULT = Phase::Cold;
#[allow(combinational_block)]
block configured<T, INIT: T>(x: T) -> T { INIT }
pub block stage<P: Mode = {DEFAULT}>(x: Phase) -> Phase {
    let q = configured<P>(x);
    q
}
"#,
    )?;
    let source = r#"
use settings;
enum Phase: u8 { Hot = 7 }
const DEFAULT = settings::Phase::Hot;
pub block circuit(x: settings::Phase) -> (u8, u8) {
    let a = settings::stage(x);
    let b = settings::stage<DEFAULT>(x);
    (a as u8, b as u8)
}
"#;
    let mut package = compile_with_options(
        source,
        empty_package("design"),
        ResetBehavior::default(),
        &options,
    )?;
    inline_all_blocks_in_package(&mut package)?;
    let function = combinational_block_to_fn(package.get_top_block().ok_or("missing circuit")?)?;
    assert_eq!(
        eval_fn_in_package_value(&package, &function, &[IrValue::make_ubits(8, 7)?]),
        IrValue::parse_typed("(bits[8]:2, bits[8]:7)")?,
    );
    for (argument, diagnostic) in [
        ("{Phase::Hot}", "got Phase"),
        ("u8:7", "got u8"),
        ("x", "requires a compile-time constant"),
    ] {
        let wrong = source.replace("stage<DEFAULT>", &format!("stage<{argument}>"));
        let error = check_module_with_options(&parse_module(&wrong)?, &options).unwrap_err();
        assert!(error.contains(diagnostic), "{argument}: {error}");
    }
    Ok(())
}

#[test]
fn value_and_callable_arguments_follow_declaration_order() -> Result<(), Box<dyn Error>> {
    let source = r#"
fn inc(x: u8) -> u8 { x + u8:1 }
fn double(x: u32) -> u32 { x + x }

#[allow(combinational_block)]
block apply<T, F: fn(T) -> T, N: u32, G: fn(u32) -> u32>(clk, x: T) -> (T, u32) {
    (F(x), G(N))
}

block relay<T, OFFSET: u32>(clk, x: T) -> (T, u32) {
    let offset: uN[OFFSET + u32:1] = OFFSET as uN[OFFSET + u32:1];
    let result = apply<inc, {(offset as u32) + u32:2}, double>(x);
    result
}

pub block pipeline(clk, x: u8) -> (u8, u32) {
    let depth = double(u32:1) + u32:1;
    let result = relay<depth>(x);
    result
}
"#;
    let mut package = compile(source, empty_package("design"), ResetBehavior::default())?;
    inline_all_blocks_in_package(&mut package)?;
    let top = package.get_top_block().expect("pipeline is the top");
    let function = combinational_block_to_fn(top)?;
    let input = IrValue::make_ubits(8, 19)?;
    let expected =
        IrValue::make_tuple(&[IrValue::make_ubits(8, 20)?, IrValue::make_ubits(32, 10)?]);
    assert_eq!(
        eval_fn_in_package_value(&package, &function, &[input]),
        expected
    );
    Ok(())
}

#[test]
fn a_dependent_callback_result_types_the_next_block_value_argument() -> Result<(), Box<dyn Error>> {
    let source = r#"
fn extend(x: u4) -> u8 { x as u8 }
fn truncate(x: u12) -> s6 { x as s6 }
#[allow(combinational_block)]
block adjust<Out, N: u32, F: fn(uN[N]) -> Out, OFFSET: Out>(x: uN[N]) -> Out {
    F(x) + OFFSET
}
pub block circuit(x: u4, y: u12) -> (u8, s6) {
    let a = adjust<4, extend, 200>(x);
    let b = adjust<12, truncate, {-5}>(y);
    (a, b)
}
"#;
    let mut package = compile(source, empty_package("design"), ResetBehavior::default())?;
    inline_all_blocks_in_package(&mut package)?;
    let function = combinational_block_to_fn(package.get_top_block().ok_or("missing circuit")?)?;
    assert_eq!(
        eval_fn_in_package_value(
            &package,
            &function,
            &[IrValue::make_ubits(4, 15)?, IrValue::make_ubits(12, 65)?],
        ),
        IrValue::parse_typed("(bits[8]:215, bits[6]:60)")?,
    );
    Ok(())
}

#[test]
fn block_value_formals_resolve_u32_aliases_in_their_declaration_scope() -> Result<(), Box<dyn Error>>
{
    let directory = tempdir()?;
    let options = search_paths(&[directory.path()]);
    fs::write(directory.path().join("shape.bx"), "pub type Dim = u32;")?;
    fs::write(directory.path().join("native.x"), "pub type Count = u32;")?;
    fs::write(
        directory.path().join("pipe.bx"),
        r#"
use shape;
type Word = shape::Dim;
#[allow(combinational_block)]
pub block bump<N: Word>(clk, x:u32) -> u32 { x + N }
"#,
    )?;
    let source = r#"
use pipe;
use native::Count;
use shape;
type Word = u8;
block relay<N: shape::Dim, M: Count>(clk, x:u32) -> u32 {
    let first = pipe::bump<N>(x);
    let second = pipe::bump<M>(first);
    second
}
block circuit(clk, x:u32) -> u32 { let q = relay<3, u32:5>(x); q }
"#;
    let mut package = compile_with_options(
        source,
        empty_package("design"),
        ResetBehavior::default(),
        &options,
    )?;
    inline_all_blocks_in_package(&mut package)?;
    let function = combinational_block_to_fn(package.get_top_block().ok_or("missing circuit")?)?;
    assert_eq!(
        eval_fn_in_package_value(&package, &function, &[IrValue::make_ubits(32, 10)?]),
        IrValue::make_ubits(32, 18)?
    );
    for source in [
        "type Dim = s32; block b<N:Dim>(clk, x:u32)->u32 { x }",
        "type Dim = u32; block b<Dim,N:Dim>(clk,x:Dim)->Dim { x }",
    ] {
        check_module_with_options(&parse_module(source)?, &options)?;
    }
    for source in [
        "use shape; block b<shape:u32,N:shape::Dim>(clk,x:u32)->u32 { x }",
        "use shape; block b<shape:fn(u8)->u8,N:shape::Dim>(clk,x:u32)->u32 { x }",
        "use shape::Dim; block b<Dim:fn(u8)->u8,N:Dim>(clk,x:u32)->u32 { x }",
        "type Dim = u32; block b<N:Dim>(clk,x:u32)->u32 { x } block c(clk,x:u32)->u32 { let q=b<u8:1>(x); q }",
    ] {
        assert!(
            check_module_with_options(&parse_module(source)?, &options).is_err(),
            "{source}"
        );
    }
    let forward = "block b<N:Dim>(clk,x:u32)->u32 { x } type Dim=u32;";
    check_module(&parse_module(forward)?)?;
    assert_eq!(
        check_module(&parse_module(&format!(
            "#![require_define_before_use]\n{forward}"
        ))?)
        .unwrap_err(),
        "in 'b': 'Dim' is declared later in the module"
    );
    Ok(())
}

#[test]
fn block_value_parametrics_accept_tuple_and_array_aliases() -> Result<(), Box<dyn Error>> {
    let source = r#"
type Pair = (u8, s5);
type Row = u4[2];
#[allow(combinational_block)]
block settings<P: Pair, R: Row>() -> (Pair, Row) { (P, R) }
pub block circuit() -> (Pair, Row) {
    let q = settings<{(42, -5)}, {[7, 13]}>();
    q
}
"#;
    let mut package = compile(source, empty_package("design"), ResetBehavior::default())?;
    inline_all_blocks_in_package(&mut package)?;
    let function = combinational_block_to_fn(package.get_top_block().ok_or("missing circuit")?)?;
    assert_eq!(
        eval_fn_in_package_value(&package, &function, &[]),
        IrValue::parse_typed("((bits[8]:42, bits[5]:27), [bits[4]:7, bits[4]:13])")?,
    );
    for wrong in [
        source.replace("P: Pair", "P: (u8, s5)"),
        source.replace("R: Row", "R: u4[2]"),
    ] {
        let error = parse_module(&wrong)
            .and_then(|m| check_module(&m))
            .unwrap_err();
        assert!(
            error.contains("bits, bool, enum, or struct type"),
            "{error}"
        );
    }
    Ok(())
}

#[test]
fn inferred_aggregate_block_parameters_initialize_and_capture_registers()
-> Result<(), Box<dyn Error>> {
    for (ty, zero_literal, init_literal, zero, init, data) in [
        (
            "(u8, s5)",
            "(0, 0)",
            "(42, -5)",
            "(bits[8]:0, bits[5]:0)",
            "(bits[8]:42, bits[5]:27)",
            "(bits[8]:9, bits[5]:3)",
        ),
        (
            "u4[2]",
            "[0, 0]",
            "[7, 13]",
            "[bits[4]:0, bits[4]:0]",
            "[bits[4]:7, bits[4]:13]",
            "[bits[4]:9, bits[4]:3]",
        ),
    ] {
        let source = format!(
            r#"
block hold<T, INIT: T = {{zero!<T>()}}>(clk, x: T) -> T {{
    reg q: T = INIT;
    q := x;
    q
}}
const IDLE: {ty} = {zero_literal};
pub block circuit(clk, x: {ty}) -> ({ty}, {ty}, {ty}, {ty}) {{
    let implicit = hold(x);
    let explicit = hold<IDLE>(x);
    let typed = hold::<{ty}, IDLE>(x);
    let other = hold<{{{init_literal}}}>(x);
    (implicit, explicit, typed, other)
}}
"#
        );
        let package = compile(&source, empty_package("design"), ResetBehavior::default())?;
        let circuit = package.get_top_block().ok_or("missing circuit")?;
        let [implicit, explicit, typed, other] = circuit.instantiations.as_slice() else {
            panic!("expected four hold instances");
        };
        assert_eq!(implicit.block, explicit.block);
        assert_eq!(implicit.block, typed.block);
        assert_ne!(implicit.block, other.block);

        let zero = IrValue::parse_typed(zero)?;
        let init = IrValue::parse_typed(init)?;
        let data = IrValue::parse_typed(data)?;
        let eval = BlockEvaluator::prepare(&package, "circuit")?;
        let state = eval.initial_state(RegisterInit::AllZeros)?;
        let reset = eval.step(&state, &[IrValue::bool(true), data.clone()])?;
        let capture = eval.step(&reset.next_state, &[IrValue::bool(false), data.clone()])?;
        assert_eq!(
            capture.outputs,
            [zero.clone(), zero.clone(), zero.clone(), init]
        );
        let next = eval.step(&capture.next_state, &[IrValue::bool(false), zero])?;
        assert_eq!(
            next.outputs,
            [data.clone(), data.clone(), data.clone(), data]
        );
    }
    Ok(())
}

#[test]
fn boolean_block_defaults_use_declaration_scope_and_share_specializations()
-> Result<(), Box<dyn Error>> {
    let directory = tempdir()?;
    fs::write(
        directory.path().join("stages.bx"),
        r#"
type Flag = bool;
const BASE = u32:2;
fn offset(split: bool) -> u32 { if split { BASE + u32:3 } else { BASE } }
#[allow(combinational_block)]
pub block stage<SPLIT: Flag = {false}, N: u32 = {offset(SPLIT)}>(x: u32) -> u32 {
    x + N
}
"#,
    )?;
    let source = r#"
use stages::stage;
pub block circuit(x: u32) -> (u32, u32, u32, u32) {
    let BASE = u32:9;
    let a = stage(x);
    let b = stage<false, 2>(x);
    let c = stage<true>(x);
    let d = stage<true, BASE>(x);
    (a, b, c, d)
}
"#;
    let mut package = compile_with_options(
        source,
        empty_package("design"),
        ResetBehavior::default(),
        &search_paths(&[directory.path()]),
    )?;
    let top = package.get_top_block().ok_or("missing circuit")?;
    let [a, b, c, d] = top.instantiations.as_slice() else {
        panic!("expected four stage instances");
    };
    assert_eq!(a.block, b.block);
    assert_ne!(a.block, c.block);
    assert_ne!(c.block, d.block);
    inline_all_blocks_in_package(&mut package)?;
    let function = combinational_block_to_fn(package.get_top_block().ok_or("missing circuit")?)?;
    let expected = IrValue::parse_typed("(bits[32]:12, bits[32]:12, bits[32]:15, bits[32]:19)")?;
    assert_eq!(
        eval_fn_in_package_value(&package, &function, &[IrValue::make_ubits(32, 10)?]),
        expected
    );
    Ok(())
}

#[test]
fn explicit_block_types_preserve_nominal_specialization_identity() -> Result<(), Box<dyn Error>> {
    let source = r#"
struct Tagged<N: u32> { data: uN[N] }
struct Other { data: u8 }
type Alias = Tagged<8>;
#[allow(combinational_block)]
block width<T: type = Alias>() -> u32 { bit_count<T>() }
block circuit() -> (u32, u32, u32, u32) {
    let a = width();
    let b = width<Alias>();
    let c = width<Other>();
    let d = width<Tagged<8>>();
    (a, b, c, d)
}
"#;
    let package = compile(source, empty_package("design"), ResetBehavior::default())?;
    let top = package.get_top_block().ok_or("missing circuit")?;
    let [defaulted, alias, other, explicit] = top.instantiations.as_slice() else {
        panic!("expected four width instances");
    };
    assert_eq!(defaulted.block, alias.block);
    assert_ne!(defaulted.block, other.block);
    assert_eq!(defaulted.block, explicit.block);
    Ok(())
}

#[test]
fn a_block_type_default_resolves_before_later_type_parameters() -> Result<(), Box<dyn Error>> {
    let source = r#"
type U = u8;
fn widen(x: u8) -> u12 { x as u12 }
#[allow(combinational_block)]
block width<T: type = U, U: type = u16>() -> u32 { bit_count<T>() + bit_count<U>() }
#[allow(combinational_block)]
block mapped<T, R, F: fn(T) -> R, Pair: type = (T, R)>(x: T) -> u32 { bit_count<Pair>() }
block circuit(x: u8) -> (u32, u32) {
    let a = width();
    let b = mapped<widen>(x);
    (a, b)
}
"#;
    let mut package = compile(source, empty_package("design"), ResetBehavior::default())?;
    inline_all_blocks_in_package(&mut package)?;
    let function = combinational_block_to_fn(package.get_top_block().ok_or("missing circuit")?)?;
    assert_eq!(
        eval_fn_in_package_value(&package, &function, &[IrValue::make_ubits(8, 7)?]),
        IrValue::parse_typed("(bits[32]:24,bits[32]:20)")?,
    );
    Ok(())
}

#[test]
fn defaulted_block_types_constrain_data_ports_and_results() -> Result<(), String> {
    let source = r#"
#[allow(combinational_block)]
block identity<T: type = u8>(x: T) -> T { x }
#[allow(combinational_block)]
block zeros<T: type = u8>() -> T { zero!() }
block circuit(x: u12) -> (u12, u12) {
    let y = identity<u12>(x);
    let z = zeros<u12>();
    (y, z)
}
"#;
    check_module(&parse_module(source)?)?;
    for name in ["identity", "zeros"] {
        let defaulted = source.replace(&format!("{name}<u12>"), name);
        assert!(
            check_module(&parse_module(&defaulted)?).is_err(),
            "{defaulted}"
        );
    }
    Ok(())
}

#[test]
fn explicit_block_types_supply_callback_inputs_and_literal_context() -> Result<(), Box<dyn Error>> {
    let source = r#"
fn widen(x: u8) -> u16 { (x as u16) + u16:1 }
#[allow(combinational_block)]
block relay<T, R, F: fn(T) -> R>(x: T) -> R { F(x) }
#[allow(combinational_block)]
block configured<T, F: fn(T) -> u16>(x: u16) -> u16 { x ^ F(zero!<T>()) }
pub block circuit(x: u8) -> (u16, u16, u16) {
    let typed = relay<u8, u16, widen>(3);
    let inferred = relay<widen>(x);
    let phantom = configured<u8, widen>(u16:8);
    (typed, inferred, phantom)
}
"#;
    let mut package = compile(source, empty_package("design"), ResetBehavior::default())?;
    let top = package.get_top_block().ok_or("missing circuit")?;
    assert_eq!(top.instantiations[0].block, top.instantiations[1].block);
    inline_all_blocks_in_package(&mut package)?;
    let function = combinational_block_to_fn(package.get_top_block().ok_or("missing circuit")?)?;
    assert_eq!(
        eval_fn_in_package_value(&package, &function, &[IrValue::make_ubits(8, 5)?]),
        IrValue::parse_typed("(bits[16]:4,bits[16]:6,bits[16]:9)")?,
    );
    Ok(())
}

#[test]
fn overridden_block_default_omits_its_native_helper_from_ir() -> Result<(), Box<dyn Error>> {
    let directory = tempdir()?;
    fs::write(
        directory.path().join("config.x"),
        "pub fn split() -> bool { false }",
    )?;
    let source = r#"
use config;
#[allow(combinational_block)]
block stage<SPLIT: bool = {config::split()}>(x: bool) -> bool { SPLIT && x }
pub block pipeline(x: bool) -> bool { let q = stage<true>(x); q }
"#;
    let package = compile_with_options(
        source,
        empty_package("design"),
        ResetBehavior::default(),
        &search_paths(&[directory.path()]),
    )?;
    assert!(package.get_fn("__config__split").is_none());
    Ok(())
}

#[test]
fn omitted_block_defaults_follow_required_callbacks_in_calls_and_skipped_loops()
-> Result<(), Box<dyn Error>> {
    let source = r#"
fn invert(x: bool) -> bool { !x }
#[allow(combinational_block)]
block select<S: bool = {false}, F: fn(bool) -> bool, ENABLE: bool = {S}>(x: bool) -> bool {
    if ENABLE { F(x) } else { x }
}
block circuit(x: bool) -> bool {
    let v = select<true, invert>(x);
    unroll_for! (_, prev): (u32, bool) in u32:0..u32:0 {
        let next = select<false, invert>(prev);
        next
    }(v)
}
"#;
    let mut package = compile(source, empty_package("design"), ResetBehavior::default())?;
    inline_all_blocks_in_package(&mut package)?;
    let function = combinational_block_to_fn(package.get_top_block().ok_or("missing circuit")?)?;
    assert_eq!(
        eval_fn_in_package_value(&package, &function, &[IrValue::make_ubits(1, 1)?]),
        IrValue::make_ubits(1, 0)?
    );
    Ok(())
}

#[test]
fn unused_block_defaults_resolve_names_at_the_declaration() -> Result<(), String> {
    for default in ["MISSING", "LATER", "AFTER", "input"] {
        let source = format!(
            "block stage<S:bool={{{default}}}, LATER:bool={{true}}>(input:bool)->bool {{ input }} const AFTER = true;"
        );
        let error = check_module(&parse_module(&source)?).unwrap_err();
        assert!(error.contains("default for 'S'"), "{error}");
        assert!(error.contains(default), "{error}");
    }
    Ok(())
}

#[test]
fn later_block_formals_can_use_a_defaulted_type() -> Result<(), Box<dyn Error>> {
    let source = r#"
fn inc(x: u8) -> u8 { x + u8:1 }
#[allow(combinational_block)]
block apply<T: type = u8, F: fn(T) -> T>(x: T) -> T { F(x) }
#[allow(combinational_block)]
block fill<N: u32, T: type = uN[N], V: T>() -> T { V }
pub block parent() -> (u8, u12) {
    let x = apply<inc>(3);
    let y = fill<12, 300>();
    (x, y)
}
"#;
    let mut package = compile(source, empty_package("design"), ResetBehavior::default())?;
    inline_all_blocks_in_package(&mut package)?;
    let function = combinational_block_to_fn(package.get_top_block().ok_or("missing parent")?)?;
    assert_eq!(
        eval_fn_in_package_value(&package, &function, &[]),
        IrValue::parse_typed("(bits[8]:4, bits[12]:300)")?
    );
    Ok(())
}

#[test]
fn unused_block_formals_reject_forward_parametric_references() {
    for formals in [
        "F: fn(T) -> T, T: type = u8",
        "F: fn(bool) -> T, T: type",
        "V: T, T: type = u8",
        "T: type = U, U: type = u8",
        "T: type = uN[N], N: u32",
    ] {
        let source = format!("block missing<{formals}>(clk) -> bool {{ true }}");
        assert!(
            parse_module(&source)
                .and_then(|m| check_module(&m))
                .is_err(),
            "{source}"
        );
    }
}

#[test]
fn contextual_record_probes_use_the_value_formals_declaration_scope() -> Result<(), Box<dyn Error>>
{
    let source = r#"
type Word = u32;
struct Packet<E, Size: u32 = {bit_count<E>()}> { data: E }
#[allow(combinational_block)]
block width<K_DECL, Word: type, Size: u32>(p: Packet<uN[K], Size>, x: Word) -> u32 { Size }
pub block parent() -> u32 {
    let size = width(Packet { data: 1 }, u8:42);
    size
}
"#;
    for (declaration, expected) in [
        ("K: Word = {u32:5}", 5),
        ("K: u32 = {bit_count<Word>()}", 32),
    ] {
        let source = source.replace("K_DECL", declaration);
        let mut package = compile(&source, empty_package("design"), ResetBehavior::default())?;
        inline_all_blocks_in_package(&mut package)?;
        let function = combinational_block_to_fn(package.get_top_block().ok_or("missing parent")?)?;
        assert_eq!(
            eval_fn_in_package_value(&package, &function, &[]),
            IrValue::make_ubits(32, expected)?
        );
    }
    Ok(())
}

#[test]
fn block_type_default_uses_a_contextual_record_dimension() -> Result<(), Box<dyn Error>> {
    let source = r#"
struct Packet<E, W: u32 = {8}> { tag: E }
#[allow(combinational_block)]
block width<E, W: u32, T: type = uN[W]>(pkt: Packet<E, W>, x: E) -> u32 { bit_count<T>() }
pub block parent() -> u32 {
    let out = width(Packet { tag: 3 }, u12:2);
    out
}
"#;
    let mut package = compile(source, empty_package("design"), ResetBehavior::default())?;
    inline_all_blocks_in_package(&mut package)?;
    let function = combinational_block_to_fn(package.get_top_block().ok_or("missing parent")?)?;
    assert_eq!(
        eval_fn_in_package_value(&package, &function, &[]),
        IrValue::make_ubits(32, 8)?
    );
    Ok(())
}

#[test]
fn explicit_block_type_dimensions_use_the_callers_constexpr_scope() -> Result<(), String> {
    let source = r#"
#[allow(combinational_block)]
block width<T>() -> u32 { bit_count<T>() }
pub block circuit(xs: u8[3], n: u32) -> u32 {
    let count = width<uN[array_size(xs)]>();
    count
}
"#;
    check_module(&parse_module(source)?)?;
    let runtime = source.replace("array_size(xs)", "n");
    let error = check_module(&parse_module(&runtime)?).unwrap_err();
    assert!(
        error.contains("constant") || error.contains("constexpr"),
        "{error}"
    );
    Ok(())
}

#[test]
fn unannotated_inputs_use_block_type_default_dimensions() -> Result<(), String> {
    let source = r#"
type Word = u9;
fn width(n: u32) -> u32 { n + u32:1 }
#[allow(combinational_block)]
block take<T: type = u12, R: type = uN[width(bit_count<T>())]>(x: R) -> bool { true }
#[allow(combinational_block)]
block pair<T, R: type = uN[bit_count<T>()]>(p: T, x: R) -> bool { true }
#[allow(combinational_block)]
block module_word<R: type = uN[bit_count<Word>()]>(x: R) -> bool { true }
block parent<Word>(p: Word, width: u8) -> (bool, bool, bool) {
    let a = 1;
    let b = 2;
    let c = 3;
    let first = take(a);
    let second = pair(p, b);
    let third = module_word(c);
    (first, second, third)
}
pub block circuit(p: (u8, u9)) -> (bool, bool, bool) {
    let result = parent(p, u8:0);
    result
}
"#;
    check_module(&parse_module(source)?)?;
    Ok(())
}

#[test]
fn unannotated_inputs_use_the_runtime_arrays_static_size() -> Result<(), String> {
    let source = r#"
#[allow(combinational_block)]
block take<T>(x: T) -> bool { true }
pub block circuit(p: (u8[7], u32)) -> bool {
    let n = 1;
    let result = take<uN[array_size(p.0)]>(n);
    result
}
"#;
    check_module(&parse_module(source)?)?;
    let runtime = source.replace("array_size(p.0)", "p.1");
    let error = check_module(&parse_module(&runtime)?).unwrap_err();
    assert!(
        error.contains("constant") || error.contains("constexpr"),
        "{error}"
    );
    Ok(())
}

#[test]
fn imported_and_nested_type_dimensions_constrain_unannotated_inputs() -> Result<(), Box<dyn Error>>
{
    let directory = tempdir()?;
    fs::write(
        directory.path().join("wire.x"),
        "pub type Word = u12; pub const LANES = u32:4; pub fn count(n: u32) -> u32 { n }",
    )?;
    fs::write(
        directory.path().join("library.bx"),
        r#"
fn zero!() -> u32 { u32:4 }
#[allow(combinational_block)]
pub block take<N: u32 = {8}, T: type = uN[N + zero!<u32>()]>(x: T) -> bool { true }
"#,
    )?;
    let options = search_paths(&[directory.path()]);
    let source = r#"
use wire;
use library;
fn zero!() -> u32 { u32:9 }
struct Config { lanes: u32 }
fn width<N: u32>() -> u32 { N }
#[allow(combinational_block)]
block take<FORMALS>(x: T) -> bool { true }
pub block circuit() -> u32 {
    let n = 1;
    let observed = (!n) as u32;
    let result = CALL(n);
    if result { observed } else { u32:0 }
}
"#;
    for (formals, call) in [
        ("T: type = uN[bit_count<wire::Word>()]", "take"),
        ("T", "take<uN[bit_count<wire::Word>()]>"),
        ("N: u32 = {12}, T: type = uN[bit_count<uN[N]>()]", "take"),
        ("T: type = uN[width<12>()]", "take"),
        ("N: u32 = {12}, T: type = uN[width<N>()]", "take"),
        ("N: u32 = {12}, T: type = uN[wire::count(N)]", "take"),
        ("N: u32 = {8}, T: type = uN[N + wire::LANES]", "take"),
        ("T", "library::take"),
        (
            "N: u32 = {8}, T: type = uN[(Config { lanes: N + u32:4 }).lanes]",
            "take",
        ),
    ] {
        let source = source.replace("FORMALS", formals).replace("CALL", call);
        let mut package = compile_with_options(
            &source,
            empty_package("design"),
            ResetBehavior::default(),
            &options,
        )?;
        inline_all_blocks_in_package(&mut package)?;
        let function =
            combinational_block_to_fn(package.get_top_block().ok_or("missing circuit")?)?;
        assert_eq!(
            eval_fn_in_package_value(&package, &function, &[]),
            IrValue::u32(4094),
            "{formals}, {call}"
        );
    }
    let conflicting = source
        .replace("FORMALS", "N: u32, T: type = uN[width<N>()]")
        .replace(
            "let result = CALL(n);",
            "let other = take<9>(n); let result = take<12>(n);",
        );
    let error = check_module_with_options(&parse_module(&conflicting)?, &options).unwrap_err();
    assert!(
        error.contains("conflicting widths for inferred binding 'n'"),
        "{error}"
    );
    Ok(())
}

#[test]
fn a_self_referencing_type_default_requires_an_explicit_binding() -> Result<(), String> {
    let source = r#"
type T = u16;
#[allow(combinational_block)]
block width<T: type = T>() -> u32 { bit_count<T>() }
pub block circuit() -> u32 { let result = width<u8>(); result }
"#;
    for module in [source.to_owned(), source.replace("type T = u16;", "")] {
        check_module(&parse_module(&module)?)?;
        let omitted = module.replace("width<u8>()", "width()");
        let error = check_module(&parse_module(&omitted)?).unwrap_err();
        assert!(error.contains("default for type parameter 'T'"), "{error}");
    }
    Ok(())
}

#[test]
fn fixed_type_defaults_are_checked_at_the_declaration() -> Result<(), String> {
    let module = parse_module("block width<T: type = uN[u8:8]>() -> u32 { bit_count<T>() }")?;
    let error = check_module(&module).unwrap_err();
    assert!(
        error.contains("default for type parameter 'T': expected u32, got u8"),
        "{error}"
    );
    Ok(())
}

#[test]
fn explicit_type_checks_its_dependent_default_in_declaration_scope() -> Result<(), String> {
    let source = r#"
block width<N: u32, T: type = uN[(N, N)]>() -> u32 { bit_count<T>() }
pub block circuit() -> u32 { let n = width<4, u8>(); n }
"#;
    let error = check_module(&parse_module(source)?).unwrap_err();
    assert!(error.contains("default for type parameter 'T'"), "{error}");
    Ok(())
}

#[test]
fn block_defaults_preserve_required_positions_and_types() -> Result<(), String> {
    for (parametrics, call, expected) in [
        (
            "S: bool = {false}, F: fn(bool) -> bool",
            "stage(x)",
            "expects 2 explicit parametric arguments",
        ),
        (
            "S: bool = {false}, N: u32",
            "stage<true>(x)",
            "expects 2 explicit parametric arguments",
        ),
        (
            "S: bool = {false}",
            "stage<x>(x)",
            "requires a compile-time constant",
        ),
        (
            "S: bool = {false}",
            "stage<u32:1>(x)",
            "expected bool, got u32",
        ),
        ("S: bool = {u32:1}", "stage(x)", "default for 'S'"),
        ("S: bool = {u32:1}", "stage<true>(x)", "default for 'S'"),
        ("S: bool = {x}", "stage(x)", "default for 'S'"),
    ] {
        let source = format!(
            "block stage<{parametrics}>(x:bool)->bool {{ S }} block top(x:bool)->bool {{ let y={call}; y }}"
        );
        let error = check_module(&parse_module(&source)?).unwrap_err();
        assert!(error.contains(expected), "{source}: {error}");
    }
    Ok(())
}

#[test]
fn block_value_actuals_must_be_explicit_compile_time_u32_values() -> Result<(), String> {
    for (call, expected) in [
        (
            "configured(x)",
            "expects 1 explicit parametric arguments, got 0",
        ),
        (
            "configured<x>(x)",
            "value parametric requires a compile-time constant",
        ),
        ("configured<u8:1>(x)", "expected u32, got u8"),
        (
            "configured<1, 2>(x)",
            "expects 1 explicit parametric arguments, got 2",
        ),
    ] {
        let source = format!(
            r#"
block configured<N: u32>(clk, x: u32) -> u32 {{ x + N }}
pub block pipeline(clk, x: u32) -> u32 {{ let result = {call}; result }}
"#,
        );
        let error = check_module(&parse_module(&source)?).unwrap_err();
        assert!(error.contains(expected), "{call}: {error}");
    }
    Ok(())
}

#[test]
fn skipped_unroll_checks_only_visible_child_signatures() -> Result<(), String> {
    let source = |port: &str, callee: &str, trips: u32| {
        format!(
            r#"
block configured<N: u32>(clk, x: u32) -> u32 {{ x + N }}
pub block pipeline(clk, {port}: u32) -> u32 {{
    unroll_for! (_, x): (u32, u32) in u32:0..u32:{trips} {{
        let value = {callee}(x);
        value
    }}({port})
}}
"#
        )
    };
    for (callee, count) in [
        ("configured", 0),
        ("configured<>", 0),
        ("configured<1, 2>", 2),
    ] {
        // A port cannot take parametrics, even when not invoked.
        for trips in [0, 1] {
            let checked = check_module(&parse_module(&source("configured", callee, trips))?);
            let expected = match (count, trips) {
                (0, 0) => {
                    checked?;
                    continue;
                }
                (0, _) => "'configured' names a local value here",
                _ => "'configured' does not accept parametric arguments",
            };
            let error = checked.unwrap_err();
            assert!(error.ends_with(expected), "{error}");
        }

        // Without the shadowing port, even a skipped loop checks the child.
        let unshadowed = source("data", callee, 0);
        let error = check_module(&parse_module(&unshadowed)?).unwrap_err();
        assert!(
            error.contains(&format!(
                "expects 1 explicit parametric arguments, got {count}"
            )),
            "{error}"
        );
    }
    Ok(())
}

#[test]
fn imported_block_value_formals_hide_qualified_externs() -> Result<(), Box<dyn Error>> {
    let directory = tempdir()?;
    let options = search_paths(&[directory.path()]);
    let module = parse_module(
        r#"
use stages::stage;
pub block pipeline(clk, x: u8) -> u8 {
    let result = stage<3>(x);
    result
}
"#,
    )?;
    for formal in ["offset", "chip"] {
        fs::write(
            directory.path().join("stages.bx"),
            format!(
                r#"extern fn chip::step(x: u8) -> u8;
#[allow(combinational_block)]
pub block stage<{formal}: u32>(clk, x: u8) -> u8 {{ chip::step(x) + ({formal} as u8) }}"#
            ),
        )?;
        let result = check_module_with_options(&module, &options);
        if formal == "chip" {
            let error = result.unwrap_err();
            assert!(
                error.ends_with("'chip' names a local value here"),
                "{error}"
            );
        } else {
            result?;
        }
    }
    Ok(())
}

#[test]
fn block_value_parametrics_determine_port_and_register_shapes() -> Result<(), Box<dyn Error>> {
    let directory = tempdir()?;
    fs::write(
        directory.path().join("banks.bx"),
        r#"
const W = u32:31;
const N = u32:7;

pub block storage<W: u32, N: u32>(clk, data: bits[W][N]) -> bits[W][N] {
    reg q: bits[W][N] = zero!<bits[W][N]>();
    q := data;
    q
}

pub block bank<T, N: u32>(clk, data: T[N]) -> T[N] {
    reg q: T[N];
    q := data;
    q
}
"#,
    )?;
    let source = r#"
use banks;
const W = u32:5;
const N = u32:3;

pub block circuit(clk, small: u5[3], large: u13[2]) -> (u5[3], u13[2], u13[2]) {
    let a = banks::storage<W, N>(small);
    let b = banks::storage<13, 2>(large);
    let c = banks::bank<2>(b);
    (a, b, c)
}
"#;
    let package = compile_with_options(
        source,
        empty_package("design"),
        ResetBehavior::default(),
        &search_paths(&[directory.path()]),
    )?;
    let top = package.get_top_block().ok_or("missing circuit")?;
    let [small, large, bank] = top.instantiations.as_slice() else {
        panic!("expected three storage instances");
    };
    for (instance, width, depth) in [(small, 5, 3), (large, 13, 2), (bank, 13, 2)] {
        let child = package.get_block(&instance.block).ok_or("missing child")?;
        let shape = Type::new_array(Type::Bits(width), depth);
        let data = child.get_input_port("data").ok_or("missing data port")?;
        let out = child.get_output_port("out").ok_or("missing out port")?;
        assert_eq!(child.port_type(data), &shape);
        assert_eq!(child.port_type(out), &shape);
        let [q] = child.registers.as_slice() else {
            panic!("expected one array register");
        };
        assert_eq!(q.ty, shape);
    }
    Ok(())
}

#[test]
fn block_port_dimensions_specialize_nested_struct_arguments() -> Result<(), String> {
    let source = r#"
struct Bank<T> { words: T }

block save<W: u32, N: u32>(clk, bank: Bank<bits[W][N]>) -> Bank<bits[W][N]> {
    reg q: Bank<bits[W][N]>;
    q := bank;
    q
}

block circuit(clk, bank: Bank<u9[4]>) -> Bank<u9[4]> {
    let saved = save<9, 4>(bank);
    saved
}
"#;
    let package = compile(source, empty_package("design"), ResetBehavior::default())?;
    let top = package.get_top_block().ok_or("missing circuit")?;
    let output = top.get_output_port("words").ok_or("missing words port")?;
    assert_eq!(top.port_type(output), &Type::new_array(Type::Bits(9), 4));
    Ok(())
}

#[test]
fn block_ports_forward_nested_struct_value_arguments_and_defaults() -> Result<(), String> {
    let source = r#"
struct Word<N: u32, Wide: bool = {N == u32:8}> { data: uN[N] }
struct Envelope<T> { item: T }

block hold<N: u32 = {7}>(clk, x: Envelope<Word<{N + u32:1}>>)
    -> Envelope<Word<{N + u32:1}>> {
    reg q: Envelope<Word<{N + u32:1}>>;
    q := x;
    q
}
pub block circuit(clk, a: Envelope<Word<8, true>>, b: Envelope<Word<17, false>>) -> (u8, u17) {
    let byte = hold(a);
    let wide = hold<16>(b);
    (byte.item.data, wide.item.data)
}
"#;
    let package = compile(source, empty_package("design"), ResetBehavior::default())?;
    let circuit = package.get_top_block().ok_or("missing circuit")?;
    let [byte, wide] = circuit.instantiations.as_slice() else {
        panic!("expected two hold instances");
    };
    for (instance, width) in [(byte, 8), (wide, 17)] {
        let hold = package.get_block(&instance.block).ok_or("missing hold")?;
        let output = hold.get_output_port("item").ok_or("missing item")?;
        assert_eq!(
            hold.port_type(output),
            &Type::Tuple(vec![Box::new(Type::Bits(width))])
        );
    }
    // The phantom argument gives these inputs different types despite their
    // identical layouts.
    let wrong = source.replace("a: Envelope<Word<8, true>>", "a: Envelope<Word<8, false>>");
    assert!(check_module(&parse_module(&wrong)?).is_err());
    // Only the specialized child port gives the nested unsized literal its
    // width.
    let literal = source.replace("hold(a)", "hold(Envelope { item: Word { data: 1 } })");
    check_module(&parse_module(&literal)?)?;
    Ok(())
}

#[test]
fn mixed_block_port_infers_type_and_forwards_value_from_separate_sources() -> Result<(), String> {
    let source = r#"
struct Stamp<T, Tag: u32> { payload: T }
block save<T, N: u32>(clk, packet: Stamp<T, N>) -> Stamp<T, N> {
    reg q: T;
    q := packet.payload;
    Stamp { payload: q }
}
pub block circuit(clk, x: Stamp<s11, 5>) -> s11 {
    let saved = save<5>(x);
    saved.payload
}
"#;
    let package = compile(source, empty_package("design"), ResetBehavior::default())?;
    let top = package.get_top_block().ok_or("missing circuit")?;
    let [instance] = top.instantiations.as_slice() else {
        panic!("expected one save instance");
    };
    let save = package.get_block(&instance.block).ok_or("missing save")?;
    assert_eq!(save.registers[0].ty, Type::Bits(11));
    Ok(())
}

#[test]
fn block_port_signedness_controls_extension_at_each_call() -> Result<(), Box<dyn Error>> {
    let source = r#"
#[allow(combinational_block)]
block widen<S: bool>(x: xN[S][8]) -> xN[S][16] { x as xN[S][16] }
#[allow(combinational_block)]
pub block circuit(x: u8) -> (s16, u16) {
    let signed = widen<true>(x as s8);
    let unsigned = widen<false>(x);
    (signed, unsigned)
}
"#;
    let mut package = compile(source, empty_package("design"), ResetBehavior::default())?;
    inline_all_blocks_in_package(&mut package)?;
    let circuit = combinational_block_to_fn(package.get_top_block().ok_or("missing circuit")?)?;
    assert_eq!(
        eval_fn_in_package_value(&package, &circuit, &[IrValue::make_ubits(8, 255)?]),
        IrValue::make_tuple(&[IrValue::make_sbits(16, -1)?, IrValue::make_ubits(16, 255)?]),
    );
    let wrong = source.replace("widen<true>(x as s8)", "widen<true>(x)");
    assert_eq!(
        check_module(&parse_module(&wrong)?).unwrap_err(),
        "block 'circuit': let 'signed': input 'x', call to block 'widen': expected s8, got u8",
    );
    Ok(())
}

#[test]
fn unused_block_with_dependent_signedness_checks_its_known_bit_width() -> Result<(), String> {
    let source = r#"
block oversized<S: bool>(clk, x: xN[S][1000001][2]) -> bool { true }
pub block top(clk, x: bool) -> bool { x }
"#;
    let err = check_module(&parse_module(source)?).unwrap_err();
    assert!(
        err.contains("bit width 1000001 exceeds DSLX maximum of 1000000"),
        "{err}"
    );
    Ok(())
}

#[test]
fn zero_width_and_empty_block_specializations_have_zero_packed_width() -> Result<(), String> {
    for (formal, actual) in [("uN[N]", "uN[0]"), ("u8[N]", "u8[0]"), ("T", "uN[0]")] {
        let source = format!(
            r#"
block stage<T, N: u32>(clk, tag: T, size: uN[N], x: {formal}[2147483647][2147483647][5]) -> bool {{ true }}
pub block top(clk, x: {actual}[2147483647][2147483647][5]) -> bool {{
    let result = stage<0>(uN[0]:0, uN[0]:0, x);
    result
}}
"#
        );
        check_module(&parse_module(&source)?)?;
        if formal != "T" {
            let error =
                check_module(&parse_module(&source.replace("stage<0>", "stage<1>"))?).unwrap_err();
            assert!(error.contains("packed type width overflow"), "{error}");
        }
    }
    Ok(())
}

#[test]
fn port_width_can_be_a_literal_typed_by_a_block_parameter() -> Result<(), String> {
    let source = r#"
block stage<T>(clk, sample: T, data: bits[T:0x8]) -> bits[T:0x8] {
    reg q: bits[T:0x8];
    q := data;
    q
}
pub block circuit(clk, x: u8) -> u8 { let q = stage(u32:0, x); q }
"#;
    let package = compile(source, empty_package("design"), ResetBehavior::default())?;
    let circuit = package.get_top_block().ok_or("missing circuit")?;
    let out = circuit.get_output_port("out").ok_or("missing output")?;
    assert_eq!(circuit.port_type(out), &Type::Bits(8));
    Ok(())
}

#[test]
fn dimension_dependent_ports_preserve_the_nominal_type_behind_an_alias() -> Result<(), String> {
    let source = r#"
struct Record { byte: u8 }
type Saved = Record;
struct Wrap<U, Tag: u32> { data: U }
block stage<Record, L: u32>(clk, t: Record, w: Wrap<Saved[L], 7>) -> u8 {
    w.data[u32:0].byte
}
pub block circuit(clk, x: u16, w: Wrap<Saved[1], 7>) -> u8 {
    let q = stage<1>(x, w);
    q
}
"#;
    check_module(&parse_module(source)?)?;
    Ok(())
}

#[test]
fn explicit_block_types_preserve_struct_aliases_in_ports_and_callbacks() -> Result<(), String> {
    let source = r#"
struct T { byte: u8 }
type Original = T;
fn pair(x: Original) -> (Original, bool) { (x, true) }
fn wrong(x: u16) -> (Original, bool) { (Original { byte: x as u8 }, true) }
#[allow(combinational_block)]
block identity<T>(item: Original) -> Original { item }
#[allow(combinational_block)]
block apply<T, R, F: fn(Original) -> (Original, R)>(item: Original) -> (Original, R) { F(item) }
pub block circuit(v: Original) -> (Original, bool) {
    let alias = identity<u16>(v);
    let result = apply<u16, pair>(alias);
    result
}
"#;
    check_module(&parse_module(source)?)?;

    let wrong_port = source.replace("identity<u16>(v)", "identity<u16>(u16:1)");
    assert_eq!(
        check_module(&parse_module(&wrong_port)?).unwrap_err(),
        "block 'circuit': let 'alias': input 'item', call to block 'identity': expected T, got u16",
    );
    let wrong_callback = source.replace("apply<u16, pair>", "apply<u16, wrong>");
    assert_eq!(
        check_module(&parse_module(&wrong_callback)?).unwrap_err(),
        "block 'circuit': let 'result': callable parameter 'F' of block 'apply': callback 'wrong' has parameter types (u16), expected (T)",
    );
    Ok(())
}

#[test]
fn unused_block_checks_output_names_from_a_shadowed_struct_alias() -> Result<(), String> {
    let source = r#"
struct Record { byte: u8 }
type Saved = Record;
block stage<Record, W: u32>(clk, t: Record, x: bits[W], byte: u8) -> Saved {
    Saved { byte }
}
pub block top(clk, x: u8) -> u8 { x }
"#;
    let error = check_module(&parse_module(source)?).unwrap_err();
    assert_eq!(error, "block 'stage': duplicate name 'byte'");
    Ok(())
}

#[test]
fn unused_block_checks_known_output_names_on_value_parametric_structs() -> Result<(), String> {
    let source = r#"
struct Word<N: u32> { data: uN[N] }
block stage<N: u32>(clk, data: uN[N]) -> Word<N> { Word { data } }
pub block top(clk, x: u8) -> u8 { x }
"#;
    assert_eq!(
        check_module(&parse_module(source)?).unwrap_err(),
        "block 'stage': duplicate name 'data'",
    );
    Ok(())
}

#[test]
fn specializing_a_struct_port_accepts_a_large_array_layout() -> Result<(), String> {
    let source = r#"
struct Word<Tag: u32> { payload: u32 }
block stage<N: u32>(clk, words: Word<N>[33000]) -> bool { true }
pub block top(clk, words: Word<1>[33000]) -> bool {
    let result = stage<1>(words);
    result
}
"#;
    check_module(&parse_module(source)?)?;
    Ok(())
}

#[test]
fn block_value_parametric_ports_require_the_specialized_input_shape() -> Result<(), String> {
    for (width, depth) in [(4, 3), (5, 2)] {
        let source = format!(
            r#"
block storage<W: u32, N: u32>(clk, data: bits[W][N]) -> bits[W][N] {{
    reg q: bits[W][N];
    q := data;
    q
}}
pub block circuit(clk, data: u{width}[{depth}]) -> u5[3] {{
    let q = storage<5, 3>(data);
    q
}}
"#,
        );
        let error = check_module(&parse_module(&source)?).unwrap_err();
        assert_eq!(
            error,
            format!(
                "block 'circuit': let 'q': input 'data', call to block 'storage': expected u5[3], got u{width}[{depth}]"
            )
        );
    }
    Ok(())
}

#[test]
fn block_port_length_defaults_can_use_the_inferred_element_type() -> Result<(), String> {
    let source = r#"
type Dim = u32;
block bank<T, N: Dim = {bit_count<T>()}>(clk, data: T[N]) -> T[N] {
    reg q: T[N];
    q := data;
    q
}
block circuit(clk, a: u3[3], b: u3[2]) -> (u3[3], u3[2]) {
    let from_type = bank(a);
    let explicit = bank<2>(b);
    (from_type, explicit)
}
"#;
    let package = compile(source, empty_package("design"), ResetBehavior::default())?;
    let circuit = package.get_top_block().ok_or("missing circuit")?;
    assert_eq!(circuit.instantiations.len(), 2);
    for (instance, length) in circuit.instantiations.iter().zip([3, 2]) {
        let bank = package.get_block(&instance.block).ok_or("missing bank")?;
        assert_eq!(bank.registers[0].ty, Type::new_array(Type::Bits(3), length));
    }
    Ok(())
}

#[test]
fn specializing_a_port_checks_the_type_of_its_size_or_signedness() -> Result<(), String> {
    for (ty, value, formal, diagnostic) in [
        ("bits[V]", "true", "bool", "expected u32, got bool"),
        ("u8[V]", "true", "bool", "expected u32, got bool"),
        ("xN[V][8]", "1", "u32", "expected bool, got u32"),
    ] {
        let source = format!("block bank<V: {formal}>(clk, x: {ty}) -> {ty} {{ x }}");
        check_module(&parse_module(&source)?)?;
        let called =
            format!("{source} pub block top(clk) -> u8 {{ let q = bank<{value}>(u8:0); q }}");
        let error = check_module(&parse_module(&called)?).unwrap_err();
        assert_eq!(
            error,
            format!("block 'top': let 'q': call to block 'bank': {diagnostic}")
        );
    }
    Ok(())
}

#[test]
fn block_port_dimension_expressions_specialize_in_the_declaring_module()
-> Result<(), Box<dyn Error>> {
    let directory = tempdir()?;
    fs::write(
        directory.path().join("banks.bx"),
        r#"
const N = u32:32;
const PAD = u32:2;
fn slots(n: u32) -> u32 { n + PAD }
struct Words<T, Tag: u32> { words: T }

pub block bank<N: u32>(clk, data: uN[ceillog2(N)][slots(N)]) -> Words<bits[ceillog2(N)][N + PAD], 7> {
    reg q: bits[ceillog2(N)][N + PAD];
    q := data;
    Words { words: q }
}
"#,
    )?;
    let source = r#"
use banks::bank;
const N = u32:8;
const PAD = u32:10;
fn slots(n: u32) -> u32 { n + PAD }

pub block circuit(clk, empty_bits: uN[0][3], small: u3[10], large: u4[11]) -> (uN[0][3], u3[10], u4[11]) {
    let z = bank<1>(empty_bits);
    let a = bank<N>(small);
    let b = bank<9>(large);
    (z.words, a.words, b.words)
}
"#;
    let package = compile_with_options(
        source,
        empty_package("design"),
        ResetBehavior::default(),
        &search_paths(&[directory.path()]),
    )?;
    let circuit = package.get_top_block().ok_or("missing circuit")?;
    let [empty_bits, small, large] = circuit.instantiations.as_slice() else {
        panic!("expected three bank instances");
    };
    for (instance, width, length) in [(empty_bits, 0, 3), (small, 3, 10), (large, 4, 11)] {
        let bank = package.get_block(&instance.block).ok_or("missing bank")?;
        let input = bank.get_input_port("data").ok_or("missing data input")?;
        let output = bank
            .get_output_port("words")
            .ok_or("missing words output")?;
        let ty = Type::new_array(Type::Bits(width), length);
        assert_eq!(bank.port_type(input), &ty);
        assert_eq!(bank.port_type(output), &ty);
    }
    Ok(())
}

#[test]
fn computed_block_input_width_rejects_a_mismatched_argument() -> Result<(), String> {
    let source = r#"
block index<N: u32>(clk, x: bits[ceillog2(N)]) -> bits[ceillog2(N)] { x }
pub block circuit(clk, x: u4) -> u3 { let y = index<5>(x); y }
"#;
    assert_eq!(
        check_module(&parse_module(source)?).unwrap_err(),
        "block 'circuit': let 'y': input 'x', call to block 'index': expected u3, got u4",
    );
    Ok(())
}

#[test]
fn unused_dependent_block_dimensions_check_all_names_in_declaration_scope() -> Result<(), String> {
    for signature in [
        "(clk, input: u32, x: bits[N + input]) -> u32 { input }",
        "(clk, input: u32) -> u8[N + input] { zero!() }",
        "(clk, input: u32, x: Word<{N + input}>) -> u32 { input }",
        "(clk, input: u32) -> xN[N == input][8] { zero!() }",
    ] {
        let header = "const input = u32:4; struct Word<W: u32> { data: uN[W] } block bank<N: u32>";
        check_module(&parse_module(&format!("{header}{signature}"))?)?;
        let missing = signature
            .replace("+ input", "+ missing")
            .replace("== input", "== missing");
        let error = check_module(&parse_module(&format!("{header}{missing}"))?).unwrap_err();
        assert_eq!(error, "block 'bank': unknown value 'missing'");
    }
    Ok(())
}

#[test]
fn generic_port_annotations_see_the_types_of_earlier_inputs() -> Result<(), String> {
    let operand = "if N == u32:4 { u32:5 } else { x }";
    for (result, concrete) in [
        (format!("uN[{operand}]"), "u5"),
        (format!("u8[{operand}]"), "u8[5]"),
        (format!("xN[{operand} == u32:5][8]"), "s8"),
        (format!("Word<{{{operand}}}>"), "Word<5>"),
    ] {
        // The input port shadows the module constant even for a literal
        // argument at the call site.
        let decl = format!(
            "const x = u32:5; struct Word<W: u32> {{ data: bits[W] }} block stage<N: u32>(clk, x: u32, value: {result}) -> {result} {{ value }}"
        );
        let used = format!(
            "{decl} pub block top(clk, a: {concrete}) -> {concrete} {{ let q = stage<4>(u32:5, a); q }}"
        );
        check_module(&parse_module(&used)?)?;
        let runtime = used.replace("stage<4>(", "stage<3>(");
        let error = check_module(&parse_module(&runtime)?).unwrap_err();
        assert!(
            error.contains("requires a compile-time constant"),
            "{result}: {error}"
        );
        let missing = decl.replace("else { x }", "else { missing }");
        assert_eq!(
            check_module(&parse_module(&missing)?).unwrap_err(),
            "block 'stage': unknown value 'missing'",
            "{result}"
        );
    }
    Ok(())
}

#[test]
fn generic_block_port_widths_use_input_shapes_independently_of_input_values() -> Result<(), String>
{
    let source = r#"
block capture<N: u32>(clk, flags: bool[N], value: uN[array_size(flags)]) -> uN[array_size(flags)] {
    reg q: uN[array_size(flags)];
    q := value;
    q
}
pub block circuit(clk) -> (u4, u4, u2) {
    let low = capture<4>(bool[4]:[false, ...], u4:0);
    let high = capture<4>(bool[4]:[true, ...], u4:15);
    let short = capture<2>(bool[2]:[true, ...], u2:3);
    (low, high, short)
}
"#;
    let package = compile(source, empty_package("design"), ResetBehavior::default())?;
    let circuit = package.get_top_block().ok_or("missing circuit")?;
    let [low, high, short] = circuit.instantiations.as_slice() else {
        panic!("expected three capture instances");
    };
    assert_eq!(low.block, high.block);
    assert_ne!(low.block, short.block);
    for (instance, width) in [(low, 4), (short, 2)] {
        let capture = package
            .get_block(&instance.block)
            .ok_or("missing capture")?;
        assert_eq!(capture.registers[0].ty, Type::Bits(width));
    }
    Ok(())
}

#[test]
fn a_width_that_reads_an_input_is_rejected_at_block_specialization() -> Result<(), String> {
    let decl = "const x = u32:8; block stage<N: u32>(clk, x: u32) -> uN[x] { zero!() }";
    check_module(&parse_module(decl)?)?;
    let called = format!("{decl} pub block top(clk) -> u8 {{ let q = stage<1>(u32:8); q }}");
    assert_eq!(
        check_module(&parse_module(&called)?).unwrap_err(),
        "block 'top': let 'q': call to block 'stage': bit width requires a compile-time constant",
    );
    Ok(())
}

#[test]
fn current_port_shadows_module_values_before_its_type_is_available() -> Result<(), String> {
    let decl = "const x = u32:8; block stage<N: u32>(clk, x: uN[x]) -> bool { true }";
    check_module(&parse_module(decl)?)?;
    let called = format!("{decl} block top(clk) -> bool {{ let q = stage<4>(u8:1); q }}");
    let error = check_module(&parse_module(&called)?).unwrap_err();
    assert!(error.contains("'x'"), "{error}");
    Ok(())
}

#[test]
fn unused_dependent_block_dimensions_reject_shadowed_helpers() -> Result<(), String> {
    let helpers = r#"
fn bump(x: u32) -> u32 { x + u32:1 }
fn apply<F: fn(u32) -> u32>(x: u32) -> u32 { F(x) }
"#;
    for (port, width, diagnostic) in [
        (
            "apply",
            "apply<bump>(N)",
            "'apply' does not accept parametric arguments",
        ),
        ("bump", "apply<bump>(N)", "'bump' names a local value here"),
        (
            "map",
            "N + map([u32:1], bump)[u32:0]",
            "'map' names a local value in this type argument",
        ),
        (
            "bump",
            "N + map([u32:1], bump)[u32:0]",
            "'bump' names a local value here",
        ),
    ] {
        let source = format!(
            r#"
{helpers}
block stage<N: u32>(clk, {port}: bool, y: bits[{width}]) -> bool {{ true }}
pub block circuit(clk, x: u8) -> u8 {{ x }}
"#
        );
        let error = check_module(&parse_module(&source)?).unwrap_err();
        assert_eq!(error, format!("block 'stage': {diagnostic}"), "{width}");
    }
    Ok(())
}

#[test]
fn computed_port_dimensions_can_use_inferred_types_and_boolean_values() -> Result<(), String> {
    let source = r#"
block wire<T, EXTRA: bool>(clk, sample: T, data: bits[bit_count<T>() + (EXTRA as u32)])
    -> bits[bit_count<T>() + (EXTRA as u32)] {
    reg q: bits[bit_count<T>() + (EXTRA as u32)];
    q := data;
    q
}
pub block circuit(clk, a: u3, b: u4) -> (u3, u4) {
    let narrow = wire<false>(a, a);
    let wide = wire<true>(a, b);
    (narrow, wide)
}
"#;
    let package = compile(source, empty_package("design"), ResetBehavior::default())?;
    let circuit = package.get_top_block().ok_or("missing circuit")?;
    let [narrow, wide] = circuit.instantiations.as_slice() else {
        panic!("expected two wire instances");
    };
    for (instance, width) in [(narrow, 3), (wide, 4)] {
        let wire = package.get_block(&instance.block).ok_or("missing wire")?;
        assert_eq!(wire.registers[0].ty, Type::Bits(width));
    }
    Ok(())
}

#[test]
fn scoped_port_dimensions_respect_local_bindings() -> Result<(), String> {
    let source = r#"
block stage<N: u32>(clk, x: bits[{ let N = N + u32:1; N }]) -> bits[{ let N = u32:3; N }] {
    x as u3
}
pub block circuit(clk, x: u5) -> u3 { let q = stage<4>(x); q }
"#;
    check_module(&parse_module(source)?)?;

    let unused = r#"
block stage<N: u32>(clk, x: bits[{ let N = true; N }]) -> bool { true }
pub block circuit(clk, x: bool) -> bool { x }
"#;
    let error = check_module(&parse_module(unused)?).unwrap_err();
    assert_eq!(error, "block 'stage': expected u32, got bool");
    Ok(())
}

#[test]
fn a_match_pattern_compares_against_the_block_parameter_when_computing_a_width()
-> Result<(), String> {
    let source = r#"
block select<N: u32>(clk, x: bits[match u32:1 { N => u32:4, _ => u32:7 }]) -> u8 { x as u8 }
pub block circuit(clk, a: u4, b: u7) -> (u8, u8) {
    let matched = select<1>(a);
    let unmatched = select<2>(b);
    (matched, unmatched)
}
"#;
    check_module(&parse_module(source)?)?;
    Ok(())
}

#[test]
fn computed_mixed_struct_dimensions_respect_alias_layout_bounds() -> Result<(), String> {
    let source = r#"
type Lane = u16;
struct Bank<T, Tag: u32> { words: T }
block make<N: u32>(clk, x: bool) -> Bank<Lane[N + u32:1], 7> {
    Bank { words: zero!<Lane[N + u32:1]>() }
}
pub block circuit(clk, x: bool) -> bool { let q = make<2147483647>(x); x }
"#;
    check_module(&parse_module(
        &source.replace("make<2147483647>", "make<7>"),
    )?)?;
    let error = check_module(&parse_module(source)?).unwrap_err();
    assert_eq!(
        error,
        "block 'circuit': let 'q': call to block 'make': array length 2147483648 exceeds BX maximum of 2147483647"
    );
    Ok(())
}
