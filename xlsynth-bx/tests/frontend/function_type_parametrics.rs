// SPDX-License-Identifier: Apache-2.0

use super::directed_expr_eval::compile_dslx_module;
use super::expr_eval::{BlockEvaluator, bx_source, dslx_source};
use super::function_parametrics::invoke_targets;
use super::support::search_paths;
use std::{error::Error, fs};
use tempfile::tempdir;
use xlsynth_bx::ast::Type;
use xlsynth_bx::{
    ResetBehavior, check_module, check_source_with_options, empty_package, lower_module,
    parse_module,
};
use xlsynth_pir::IrValue;
use xlsynth_pir::block2fn::combinational_block_to_fn;
use xlsynth_pir::ir::NodePayload;
use xlsynth_pir::ir_eval::eval_fn_in_package_value;
use xlsynth_pir::ir_parser::Parser;

const ZIP_WITH: &str = r#"
pub fn zip_with<A, B, R, F: fn(A, B) -> R, N: u32>(xs: A[N], ys: B[N]) -> R[N] {
    for (i, acc) in u32:0..N {
        update(acc, i, F(xs[i], ys[i]))
    }(zero!<R[N]>())
}
"#;

#[test]
fn function_type_defaults_constrain_earlier_local_uses() -> Result<(), Box<dyn Error>> {
    let source = r#"
type Word = u7;
fn pick<N:u32, T:type = uN[N]>(witness:uN[N], x:T) -> T { x }
fn id<T:type = Word>(x:T) -> T { x }
fn echo<A:type, B:type = A>(a:A, x:B) -> B { x }
fn probe() -> (u32, u32, u32, u32) {
    type Word = u16;
    let x = 1;
    let observed_x = (!x) as u32;
    let _ = pick(u9:0, x);
    let y = 1;
    let observed_y = (!y) as u32;
    let _ = id(y);
    let z = 1;
    let observed_z = (!z) as u32;
    let _ = id<Word>(z);
    let v = 1;
    let observed_v = (!v) as u32;
    let _ = echo(u13:0, v);
    (observed_x, observed_y, observed_z, observed_v)
}
const ANSWER = probe();
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed("(bits[32]:510, bits[32]:126, bits[32]:65534, bits[32]:8190)")?
    );
    Ok(())
}

#[test]
fn a_value_shadowing_an_alias_occupies_the_value_slot() -> Result<(), Box<dyn Error>> {
    let source = r#"
fn take<T, N: u32 = {u32:9}>(tag: T, x: uN[N]) -> uN[N] { x }
fn probe() -> (u32, u32) {
    type W = u11;
    let inner = {
        const W = u32:5;
        let x = 1;
        let before = (!x) as u32;
        let _ = take<W>(u11:0, x);
        before
    };
    (inner, bit_count<W>())
}
const ANSWER = probe();
"#;
    let checked = check_module(&parse_module(source)?)?;
    // The later call infers T from the tag and N from W, not its default.
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed("(bits[32]:30, bits[32]:11)")?
    );
    Ok(())
}

#[test]
fn transitive_type_and_value_defaults_constrain_earlier_local_uses() -> Result<(), Box<dyn Error>> {
    let source = r#"
fn keep<V:T, M:u32={u32:7}, N:u32={M+u32:1}, T:type=uN[N], U:type=uN[(V as u32)+u32:1]>(x:U)->U { x }
fn probe() -> (u32,u32,u32,u32) {
    let x = 1;
    let a = (!x) as u32;
    let _ = keep<7>(x);
    const M = u32:3;
    let y = 1;
    let b = (!y) as u32;
    let _ = keep<{!0},M>(y);
    let z = 1;
    let c = (!z) as u32;
    let _ = keep<{!0},M,u32:3,u2>(z);
    let w = 1;
    let d = (!w) as u32;
    let _ = keep<{!0},M,u32:3,u2,u6>(w);
    (a,b,c,d)
}
const OBSERVED = probe();
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed("(bits[32]:254, bits[32]:65534, bits[32]:14, bits[32]:62)")?
    );
    Ok(())
}

#[test]
fn dependent_defaults_use_the_callee_scope_for_inference() -> Result<(), Box<dyn Error>> {
    let source = r#"
const STEP = u32:2;
fn wide(x: u8) -> u7 { x as u7 }
fn keep<A, F: fn(u8) -> A, N: u32 = {bit_count<A>() + STEP}, U: type = uN[N]>(x: U) -> U { x }
fn probe() -> u32 {
    type A = u3;
    const STEP = u32:5;
    let x = 1;
    let before = (!x) as u32;
    let _ = keep<wide>(x);
    before
}
const ANSWER = probe();
"#;
    let checked = check_module(&parse_module(source)?)?;
    // The callback result supplies A and the module supplies STEP.
    assert_eq!(
        checked.constants().last().unwrap().value,
        IrValue::make_ubits(32, 510)?
    );
    Ok(())
}

#[test]
fn a_type_default_can_use_an_earlier_callback_result() -> Result<(), Box<dyn Error>> {
    let source = r#"
fn extend(x:u8) -> u13 { x as u13 }
fn pair() -> (u8,u8) { (0,1) }
fn pair_width<A, F:fn()->(A,T), T:type=A>() -> u32 { bit_count<T>() }
fn measure<A, F:fn(u8)->A, T:type = A>(x:u8) -> u32 { bit_count<T>() }
const WIDTH = (measure<extend>(u8:0), pair_width<pair>());
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed("(bits[32]:13, bits[32]:8)")?
    );
    Ok(())
}

#[test]
fn imported_callback_results_constrain_locals_through_type_defaults() -> Result<(), Box<dyn Error>>
{
    let dir = tempdir()?;
    fs::write(
        dir.path().join("oracle.x"),
        r#"
pub fn fixed() -> u13 { u13:0 }
pub fn echo<N:u32>(x:uN[N]) -> uN[N] { x }
struct Packet { payload:u11 }
pub type Wire = Packet;
pub fn packet<N:u32>(x:uN[N]) -> Wire { Packet { payload:x as u11 } }
"#,
    )?;
    let source = r#"
use oracle;
fn keep<A, F:fn()->A, T:type=A>(x:T)->T { x }
fn through<A, F:fn(B)->A, B:type=u9, T:type=A>(x:T)->T { x }
fn zero_value<T>()->T { zero!() }
fn probe()->(u32,u32,u32) {
    let x=1;
    let before_fixed=(!x) as u32;
    let _=keep<oracle::fixed>(x);
    let y=1;
    let before_generic=(!y) as u32;
    let _=through<oracle::echo>(y);
    let z=zero_value();
    let before_nominal=(!z.payload) as u32;
    let _=through<oracle::packet>(z);
    (before_fixed,before_generic,before_nominal)
}
const ANSWER=probe();
"#;
    let checked = check_source_with_options(source, &search_paths(&[dir.path()]))?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed("(bits[32]:8190, bits[32]:510, bits[32]:2047)")?
    );
    Ok(())
}

#[test]
fn native_callbacks_take_nominal_input_witnesses_from_the_calling_body()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("oracle.x"),
        r#"#![feature(generics)]
pub struct Word { payload:u7 }
pub fn make() -> Word { Word { payload:u7:0 } }
pub fn filled<N:u32>() -> Word { Word { payload:N as u7 } }
pub fn measure<T:type>(value:T) -> u13 { u13:0 }
"#,
    )?;
    let source = r#"
use oracle;
fn keep<B,A,F:fn(B)->A,T:type=A>(w:B,x:T)->T { x }
fn keep_last<B,A,F:fn(B)->A,T:type=A>(x:T,w:B)->T { x }
fn zero_value<T>()->T { zero!() }
fn probe()->(u32,u32,u32,u32,u32) {
    let x=1;
    let first=(!x) as u32;
    let _=keep<oracle::measure>(oracle::Word { payload:u7:1 }, x);
    let y=1;
    let last=(!y) as u32;
    let _=keep_last<oracle::measure>(y, oracle::Word { payload:u7:1 });
    let z=1;
    let factory=(!z) as u32;
    let _=keep<oracle::measure>(oracle::make(), z);
    let w=zero_value();
    let v=1;
    let later=(!v) as u32;
    let _=keep<oracle::measure>(w, v);
    let _:oracle::Word=w;
    let p=1;
    let explicit=(!p) as u32;
    let _=keep<oracle::measure>(oracle::filled<u32:7>(), p);
    (first,last,factory,later,explicit)
}
const OBSERVED=probe();
"#;
    let checked = check_source_with_options(source, &search_paths(&[dir.path()]))?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed(
            "(bits[32]:8190, bits[32]:8190, bits[32]:8190, bits[32]:8190, bits[32]:8190)"
        )?
    );
    Ok(())
}

#[test]
fn earlier_value_and_callback_annotations_can_use_a_later_type_default()
-> Result<(), Box<dyn Error>> {
    let forward = r#"
fn witness<V:T,N:u32,T:type=uN[N]>(x:uN[N])->T { V }
fn configured<V:T,N:u32={u32:8},T:type=uN[N]>() -> T { V }
fn with_width<N:T,T:type=u8,U:type=uN[(N as u32) + u32:1]>(x:U)->U { x }
fn computed() -> u32 {
    let x = 1;
    let observed = (!x) as u32;
    let _ = with_width<7>(x);
    observed
}
fn narrow<N:T, T:type = u8>() -> T { N }
fn default_width<N:u32={bit_count<T>()}, T:type=u8, U:type=uN[N]>(x:U)->U { x }
fn inc(x:u8) -> u8 { x + u8:1 }
fn apply<F:fn(T)->T, T:type = u8>(x:T) -> T { F(x) }
const CASES = (narrow<7>(), apply<inc>(u8:6), witness<1>(u8:0), witness<1>(u16:0), computed(), default_width(1), configured<1>(), configured<1,16>());
"#;
    let checked = check_module(&parse_module(forward)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed(
            "(bits[8]:7, bits[8]:7, bits[8]:1, bits[16]:1, bits[32]:254, bits[8]:1, bits[8]:1, bits[16]:1)"
        )?
    );
    Ok(())
}

#[test]
fn forward_type_defaults_bind_transitive_value_and_type_prerequisites() -> Result<(), Box<dyn Error>>
{
    let source = r#"
fn with_values<V:T, M:u32={u32:7}, N:u32={M+u32:1}, T:type=uN[N]>() -> T { V }
fn with_type<V:T, Q:type=u32, N:Q={u32:8}, T:type=uN[N]>() -> T { V }
const ANSWERS = (with_values<1>(), with_values<1,9>(), with_type<1>());
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed("(bits[8]:1, bits[10]:1, bits[8]:1)")?
    );
    Ok(())
}

#[test]
fn map_annotation_does_not_capture_a_shadowed_type_default_dependency() -> Result<(), Box<dyn Error>>
{
    // The call resolves to the element, not to the outer N whose type is T.
    let source = r#"
fn run<N: T, T: type = uN[map([u32:8],
    |N: uN[const if true { u32:32 } else { N() }]| N)[u32:0]]>() -> T { N }
const GOOD = run<7>();"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(checked.constants()[0].value, IrValue::make_ubits(8, 7)?);
    Ok(())
}

#[test]
fn forward_type_and_value_default_cycles_require_an_independent_binding()
-> Result<(), Box<dyn Error>> {
    let definition = "fn cyclic<N:T, T:type=uN[N as u32]>() -> T { N }";
    let source = format!("{definition} const BAD = cyclic<7>();");
    let err = check_module(&parse_module(&source)?).unwrap_err();
    assert_eq!(
        err,
        "const 'BAD': cyclic dependency in default for type parameter 'T'"
    );
    let source = format!("{definition} const GOOD = cyclic<7,u8>();");
    let checked = check_module(&parse_module(&source)?)?;
    assert_eq!(checked.constants()[0].value, IrValue::make_ubits(8, 7)?);
    Ok(())
}

#[test]
fn an_imported_dslx_default_constrains_a_local_before_its_call() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(dir.path().join("wire.x"), "pub type Word = u11;")?;
    let source = r#"
use wire;
fn keep<T:type = wire::Word>(x:T) -> T { x }
fn probe() -> u32 {
    let wire = true;
    let n = 1;
    let before_call = (!n) as u32;
    let _ = keep(n);
    if wire { before_call } else { u32:0 }
}
const ANSWER = probe();
"#;
    let checked = check_source_with_options(source, &search_paths(&[dir.path()]))?;
    assert_eq!(checked.constants()[0].value, IrValue::make_ubits(32, 2046)?);
    Ok(())
}

#[test]
fn omitted_type_default_must_match_input_and_result_contexts() -> Result<(), Box<dyn Error>> {
    let functions = "fn id<T:type=u8>(x:T)->T { x } fn clear<T:type=u8>()->T { zero!() }";
    for body in ["id(u16:1)", "clear()", "map([u16:1], id)[u32:0]"] {
        let source = format!("{functions} fn mismatched() -> u16 {{ {body} }}");
        assert!(check_module(&parse_module(&source)?).is_err(), "{body}");
    }
    let source = format!(
        "{functions} const VALUES = (id(3), clear(), clear<u16>(), map([u16:1], id<u16>));"
    );
    let checked = check_module(&parse_module(&source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed("(bits[8]:3, bits[8]:0, bits[16]:0, [bits[16]:1])")?
    );
    Ok(())
}

#[test]
fn factory_results_take_concrete_record_and_operand_types() -> Result<(), Box<dyn Error>> {
    let source = r#"
enum Mode : u3 { Off = 0, On = 1 }
struct Packet<N:u32> { payload:uN[N] }
struct Pair<T:type, N:u32> { item:T, tag:uN[N] }
fn cleared<T>() -> T { zero!<T>() }
fn probe() -> (u8, u7, bool, bool, bool, bool) {
    let p = zero!();
    let annotated: Packet<8> = p;
    let pair = cleared();
    type Nested = Pair<Packet<7>, 3>;
    let nested: Nested = pair;
    let e = zero!();
    type State = Mode;
    let bytes = cleared();
    let word = zero!();
    let lanes = cleared();
    (!annotated.payload, !nested.item.payload, e == State::Off, bytes == "abc",
     word == u4:0 ++ u4:0, lanes == [u8:0] ++ [u8:1])
}
const ANSWER = probe();
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed(
            "(bits[8]:255, bits[7]:127, bits[1]:1, bits[1]:0, bits[1]:1, bits[1]:0)"
        )?
    );
    Ok(())
}

#[test]
fn an_imported_record_annotation_types_an_earlier_factory() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("records.x"),
        "pub struct Word<N:u32, M:u32={N}> { value:uN[M] }",
    )?;
    let source = r#"
use records;
struct Local { valid:bool }
fn probe() -> u9 {
    let pair = zero!();
    const N = u32:8;
    let (w, local): (records::Word<{N+u32:1}>, Local) = pair;
    if local.valid { w.value } else { !w.value }
}
"#;
    for shadow in ["type Word = u32;", "type records = u32;"] {
        let source = format!(
            r#"
use records;
use records::Word;
fn take<N:u32>(x:Word<N>) -> uN[N] {{ x.value }}
fn take_qualified<N:u32>(x:records::Word<N>) -> uN[N] {{ x.value }}
fn run() -> (u8,u9) {{
    {shadow}
    let a=zero!(); let b=zero!();
    (take<8>(a), take_qualified<9>(b))
}}
const OK = run();
"#
        );
        let module = check_source_with_options(&source, &search_paths(&[dir.path()]))?;
        assert_eq!(
            module.constants()[0].value,
            IrValue::parse_typed("(bits[8]:0, bits[9]:0)")?
        );
    }
    let checked = check_source_with_options(source, &search_paths(&[dir.path()]))?;
    let package = lower_module(&checked, empty_package("records"), ResetBehavior::default())?;
    let probe = package.get_fn("probe").ok_or("missing probe")?;
    assert_eq!(
        eval_fn_in_package_value(&package, probe, &[]),
        IrValue::make_ubits(9, 511)?
    );
    Ok(())
}

#[test]
fn later_uses_type_unannotated_factory_results() -> Result<(), Box<dyn Error>> {
    let declarations = r#"
struct Config { word: u8, valid: bool }
fn cleared<T>() -> T { zero!() }
fn use_config(x: Config) -> u8 { if x.valid { x.word } else { !x.word } }
"#;
    let body = r#"
    let z = cleared();
    let alias = z;
    let xs = zero!();
    let lane = xs[u32:0];
    (use_config(alias), lane, xs)
"#;
    let result = "(u8, u4, u4[2])";
    for program in [
        format!("{declarations} fn run() -> {result} {{ {body} }}"),
        format!(
            "{declarations} #[allow(combinational_block)] pub block run() -> {result} {{ {body} }}"
        ),
    ] {
        let module = check_module(&parse_module(&program)?)?;
        let package = lower_module(
            &module,
            empty_package("factories"),
            ResetBehavior::default(),
        )?;
        let actual = if let Some(block) = package.get_top_block() {
            let func = combinational_block_to_fn(block)?;
            eval_fn_in_package_value(&package, &func, &[])
        } else {
            let func = package.get_fn("run").ok_or("missing run")?;
            eval_fn_in_package_value(&package, func, &[])
        };
        assert_eq!(
            actual,
            IrValue::parse_typed("(bits[8]:255, bits[4]:0, [bits[4]:0, bits[4]:0])")?
        );
    }
    for body in [
        "let z = cleared(); true",
        "let z = cleared(); let a: u8 = z; let b: s8 = z; true",
    ] {
        let source = format!("{declarations} fn bad() -> bool {{ {body} }}");
        assert!(check_module(&parse_module(&source)?).is_err(), "{source}");
    }
    for body in [
        "let pair = (cleared(), zero!()); pair",
        "let (x, y) = cleared(); (x, y)",
    ] {
        let source = format!("{declarations} fn build() -> (u8, u16) {{ {body} }}");
        let module = check_module(&parse_module(&source)?)?;
        let package = lower_module(
            &module,
            empty_package("tuple_factory"),
            ResetBehavior::default(),
        )?;
        let function = package.get_fn("build").ok_or("missing build")?;
        assert_eq!(
            eval_fn_in_package_value(&package, function, &[]),
            IrValue::parse_typed("(bits[8]:0,bits[16]:0)")?
        );
    }
    Ok(())
}

#[test]
fn array_factory_result_can_infer_its_element_from_an_indexed_use() -> Result<(), Box<dyn Error>> {
    for (declaration, call) in [
        ("fn fill<T>() -> T[2] { zero!() }", "fill()"),
        ("fn fill<T, N: u32>() -> T[N] { zero!() }", "fill<2>()"),
        (
            "fn fill<T, N: u32>(anchor: u8[N]) -> T[N] { zero!() }",
            "fill([u8:0, u8:1])",
        ),
        (
            "fn fill<T, N: u32>(anchor: uN[N]) -> T[N] { zero!() }",
            "fill(u2:1)",
        ),
    ] {
        let source = format!(
            "{declaration}\n{}",
            bx_source("", "u8", &format!("let xs = {call}; xs[u32:0]"))
        );
        let module = check_module(&parse_module(&source)?)?;
        assert_eq!(
            BlockEvaluator::lower(&module, &source)?.evaluate(&[])?,
            IrValue::parse_typed("bits[8]:0")?
        );
    }
    Ok(())
}

#[test]
fn expected_register_type_specializes_a_library_factory() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("factory.bx"),
        "pub fn cleared<T>() -> T { zero!<T>() }",
    )?;
    let bx = r#"
use factory::cleared;
struct MyType { valid: bool, data: u8 }
pub block capture(clk, input: MyType) -> MyType {
    reg thing: MyType = cleared();
    thing := input;
    thing
}
"#;
    let checked = check_source_with_options(bx, &search_paths(&[dir.path()]))?;
    let package = lower_module(&checked, empty_package("design"), ResetBehavior::default())?;
    let block = package.get_top_block().ok_or("missing capture block")?;
    assert_eq!(
        block.registers[0].reset_value,
        Some(IrValue::parse_typed("(bits[1]:0, bits[8]:0)")?)
    );
    Ok(())
}

#[test]
fn expected_result_reaches_nested_type_and_value_parametrics() -> Result<(), Box<dyn Error>> {
    let helpers = r#"
fn id<T>(x: T) -> T { x }
fn pair<T>() -> (T, T) { (zero!<T>(), zero!<T>()) }
fn width<N: u32>() -> uN[N] { N as uN[N] }
fn narrow<N: u32>(x: u32, y: uN[if N == u32:4 { u32:5 } else { x }]) -> uN[N] { y as uN[N] }
"#;
    let body = r#"
let byte: u8 = id(0);
let words: (u4[2], u4[2]) = id(pair());
(byte, words, width(), narrow(u32:9, 31))
"#;
    let source = format!(
        "{helpers}{}",
        bx_source("", "(u8, (u4[2], u4[2]), u5, u4)", body)
    );
    let checked = check_module(&parse_module(&source)?)?;
    let evaluator = BlockEvaluator::lower(&checked, &source)?;
    assert_eq!(
        evaluator.evaluate(&[])?,
        IrValue::parse_typed(
            "(bits[8]:0, ([bits[4]:0, bits[4]:0], [bits[4]:0, bits[4]:0]), bits[5]:5, bits[4]:15)"
        )?
    );
    Ok(())
}

#[test]
fn array_rows_use_bound_field_types_while_inferring_sibling_widths() -> Result<(), Box<dyn Error>> {
    let helpers = r#"
fn cleared<T>() -> T { zero!() }
fn pick<T, N: u32>(rows: (T, uN[N])[2]) -> (T, u32) { (rows[u32:1].0, N) }
fn deep<T, N: u32>(rows: ((T, T), T[0], uN[N])[1]) -> (T, u32) { (rows[u32:0].0.1, N) }
fn widths<N: u32, M: u32>(rows: (uN[N], uN[N + u32:1], uN[M])[1]) -> (uN[N], u32) {
    (rows[u32:0].0, M)
}
"#;
    let body = r#"
let typed: (u8, u32) = pick([(zero!(), 1), (cleared(), u16:5)]);
let minimum: (u8, u32) = pick(if true {
    [(cleared(), 1), (37, 255)]
} else {
    [(zero!(), 5), (zero!(), 0)]
});
let nested: (u8, u32) = deep([(cleared(), [], u12:4)]);
let sized: (u8, u32) = widths([(zero!(), cleared(), u11:5)]);
(typed, minimum, nested, sized)
"#;
    let source = format!(
        "{helpers}{}",
        bx_source("", "((u8, u32), (u8, u32), (u8, u32), (u8, u32))", body)
    );
    let checked = check_module(&parse_module(&source)?)?;
    assert_eq!(
        BlockEvaluator::lower(&checked, &source)?.evaluate(&[])?,
        IrValue::parse_typed(
            "((bits[8]:0, bits[32]:16), (bits[8]:37, bits[32]:8), (bits[8]:0, bits[32]:12), (bits[8]:0, bits[32]:11))"
        )?
    );
    Ok(())
}

#[test]
fn dimension_witnesses_defer_fields_with_default_or_explicit_bindings() -> Result<(), Box<dyn Error>>
{
    let helpers = r#"
fn default_width<N: u32 = {u32:8}, M: u32>(row: (uN[N], uN[M])) -> u32 { M }
fn shared_width<N: u32>(row: (uN[N], uN[N])) -> u32 { N }
fn explicit_width<T, N: u32, M: u32>(rows: (T, uN[N], uN[M])[1]) -> (T, u32) {
    (rows[u32:0].0, M)
}
"#;
    let body = r#"
let width = default_width((zero!(), u11:5));
let row: (u8, u32) = explicit_width<8>([(zero!(), zero!(), u11:5)]);
(width, row, shared_width((zero!(), u11:5)))
"#;
    let source = format!("{helpers}{}", bx_source("", "(u32, (u8, u32), u32)", body));
    let checked = check_module(&parse_module(&source)?)?;
    assert_eq!(
        BlockEvaluator::lower(&checked, &source)?.evaluate(&[])?,
        IrValue::parse_typed("(bits[32]:11, (bits[8]:0, bits[32]:11), bits[32]:11)")?
    );
    Ok(())
}

#[test]
fn dimension_witnesses_retain_each_conditional_arms_local_bindings() -> Result<(), Box<dyn Error>> {
    let helpers = r#"
fn pick<M: u32>(row: (u8, uN[M])) -> u32 { M + (row.1 as u32) }
fn choose(flag: bool) -> u32 {
    let a = u8:33;
    let value = pick(if flag {
        let a = u11:5;
        (zero!(), a)
    } else {
        let a = u11:6;
        (zero!(), a)
    });
    value + (a as u32)
}
"#;
    let source = format!(
        "{helpers}{}",
        bx_source("flag: bool", "u32", "choose(flag)")
    );
    let checked = check_module(&parse_module(&source)?)?;
    let evaluator = BlockEvaluator::lower(&checked, &source)?;
    for (flag, expected) in [(true, 49), (false, 50)] {
        assert_eq!(
            evaluator.evaluate(&[IrValue::bool(flag)])?,
            IrValue::u32(expected)
        );
    }
    Ok(())
}

#[test]
fn mixed_dimension_witnesses_use_concrete_fields_in_the_callee_scope() -> Result<(), Box<dyn Error>>
{
    let dir = tempdir()?;
    fs::write(
        dir.path().join("library.bx"),
        r#"
struct Payload { data: u8 }
pub fn pick<T, N: u32>(xs: (Payload, T, uN[N])[1]) -> (T, u8, u32) {
    let row = xs[u32:0];
    (row.1, row.0.data, N)
}
"#,
    )?;
    let helpers = r#"
use library::pick;
struct Payload { flag: bool }
fn fixed<N: u32>(arg: (u8, uN[N])) -> u8 { arg.0 }
"#;
    let source = format!(
        "{helpers}{}",
        bx_source(
            "",
            "(u8, (u8, u8, u32))",
            "(fixed((zero!(), u16:3)), pick([(zero!(), zero!(), u16:4)]))",
        )
    );
    let checked = check_source_with_options(&source, &search_paths(&[dir.path()]))?;
    assert_eq!(
        BlockEvaluator::lower(&checked, &source)?.evaluate(&[])?,
        IrValue::parse_typed("(bits[8]:0, (bits[8]:0, bits[8]:0, bits[32]:16))")?
    );
    Ok(())
}

#[test]
fn pure_calls_reject_missing_and_conflicting_type_evidence() -> Result<(), Box<dyn Error>> {
    let factories = r#"
fn id<T>(x: T) -> T { x }
fn cleared<T>() -> T { zero!<T>() }
fn pair<T>() -> (T, T) { (zero!<T>(), zero!<T>()) }
fn sized<N: u32 = {u32:4}>() -> uN[N] { N as uN[N] }
"#;
    for body in [
        "let x = cleared(); u8:0",
        "let x: u8 = id(u16:1); x",
        "let p: (u8,u16) = pair(); p.0",
        "sized()",
        "sized<16>()",
    ] {
        let source = format!("{factories} fn sample() -> u8 {{ {body} }}");
        assert!(check_module(&parse_module(&source)?).is_err(), "{body}");
    }
    Ok(())
}

#[test]
fn library_zip_with_infers_record_inputs_result_and_length() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(dir.path().join("arrays.bx"), ZIP_WITH)?;
    let records = r#"
struct Reading { valid: bool, value: s8 }
struct Bias { amount: u4 }
struct Adjusted { value: s16, enabled: bool }
fn adjust(x: Reading, b: Bias) -> Adjusted {
    Adjusted { value: (x.value as s16) + (b.amount as s16), enabled: x.valid }
}
"#;
    let params = "xs: Reading[3], ys: Bias[3]";
    let result = "(Adjusted[3], Adjusted[3])";
    let bx = format!(
        "use arrays; use arrays::zip_with;\n{records}\n{}",
        bx_source(
            params,
            result,
            "(arrays::zip_with<adjust>(xs,ys), zip_with<adjust,3>(xs,ys))"
        )
    );
    let options = search_paths(&[dir.path()]);
    let checked = check_source_with_options(&bx, &options)?;
    let evaluator = BlockEvaluator::lower(&checked, &bx)?;
    let targets = invoke_targets(&evaluator);
    assert_eq!(targets.len(), 2);
    assert_eq!(targets[0], targets[1]);
    let native = format!(
        "{records}\n{}",
        dslx_source(
            params,
            result,
            "let adjusted = [adjust(xs[0],ys[0]), adjust(xs[1],ys[1]), adjust(xs[2],ys[2])]; (adjusted,adjusted)"
        )
    );
    let xs = IrValue::parse_typed(
        "[(bits[1]:1,bits[8]:-4),(bits[1]:0,bits[8]:127),(bits[1]:1,bits[8]:-128)]",
    )?;
    let ys = IrValue::parse_typed("[(bits[4]:3),(bits[4]:15),(bits[4]:0)]")?;
    let out = IrValue::parse_typed(
        "[(bits[16]:-1,bits[1]:1),(bits[16]:142,bits[1]:0),(bits[16]:-128,bits[1]:1)]",
    )?;
    assert_eq!(
        evaluator.compare_ir(&compile_dslx_module(&native, &[])?, &[xs, ys])?,
        IrValue::make_tuple(&[out.clone(), out])
    );
    Ok(())
}

#[test]
fn inferred_identity_preserves_nominal_types_in_direct_calls_and_maps() -> Result<(), Box<dyn Error>>
{
    let records = "struct Left { v:u8 } struct Right { v:u8 }";
    let params = "x:Left, y:Right, z:s8";
    let result = "(Left, Right, Left, s8, u8, Right[2])";
    let body = "(id(x), id(y), id<Left>(x), id(z), id(x.v), map([y,y],id<Right>))";
    let bx = format!(
        "{records} fn id<T>(x:T)->T {{ x }} {}",
        bx_source(params, result, body)
    );
    let native = format!(
        "#![feature(generics)]\n{records} fn id<T:type>(x:T)->T {{ x }} {}",
        dslx_source(
            params,
            result,
            "(id(x), id(y), id(x), id(z), id(x.v), map([y,y],id))"
        )
    );
    let checked = check_module(&parse_module(&bx)?)?;
    let evaluator = BlockEvaluator::lower(&checked, &bx)?;
    let targets = invoke_targets(&evaluator);
    assert_eq!(targets.len(), 5);
    assert_ne!(targets[0], targets[1], "same-layout nominal types");
    assert_eq!(targets[0], targets[2]);
    assert_ne!(targets[3], targets[4], "signed and unsigned byte");
    let mapped = evaluator
        .function
        .nodes
        .iter()
        .find_map(|node| match &node.payload {
            NodePayload::Map { to_apply, .. } => Some(to_apply.as_str()),
            _ => None,
        });
    assert_eq!(mapped, Some(targets[1]));
    let args = [
        IrValue::parse_typed("(bits[8]:17)")?,
        IrValue::parse_typed("(bits[8]:51)")?,
        IrValue::parse_typed("bits[8]:-3")?,
    ];
    evaluator.compare_ir(&compile_dslx_module(&native, &[])?, &args)?;
    Ok(())
}

#[test]
fn nested_tuple_and_array_patterns_bind_types_for_body_annotations() -> Result<(), Box<dyn Error>> {
    let generic = r#"
fn swap_first<A:type,B:type,N:u32>(x:(A,B[N]))->(B,A) {
    let head:B = x.1[u32:0];
    (head,x.0)
}
"#;
    let params = "x: (s16, (u8,bool)[2])";
    let result = "((u8,bool),s16)";
    let bx = format!("{generic}{}", bx_source(params, result, "swap_first(x)"));
    let native = format!(
        "#![feature(generics)]\n{generic}{}",
        dslx_source(params, result, "swap_first(x)")
    );
    let checked = check_module(&parse_module(&bx)?)?;
    let evaluator = BlockEvaluator::lower(&checked, &bx)?;
    let args = [IrValue::parse_typed(
        "(bits[16]:-9, [(bits[8]:255,bits[1]:0),(bits[8]:1,bits[1]:1)])",
    )?];
    assert_eq!(
        evaluator.compare_ir(&compile_dslx_module(&native, &[])?, &args)?,
        IrValue::parse_typed("((bits[8]:255,bits[1]:0),bits[16]:-9)")?
    );
    Ok(())
}

#[test]
fn omitted_function_types_use_let_literals_and_tuple_fields() -> Result<(), Box<dyn Error>> {
    let helpers = r#"
fn width<T: type, W: u32 = {bit_count<T>()}>(x: T) -> u32 { W }
fn widths<A: type, B: type>(p: (A, B)) -> (u32, u32) { (bit_count<A>(), bit_count<B>()) }
struct Record { data: u8 }
fn element_width<T: type>(v: T[2]) -> u32 { bit_count<T>() }
const_assert!(width((Record { data: u8:0 }, 7)) == u32:11);
const_assert!(element_width([-1, 7]) == u32:4);
fn sum_width() -> u32 { let v = 5; width(v + 1) }
const_assert!(sum_width() == u32:3);
fn conditional(flag: bool, x: u8) -> (u32, u32) {
    widths(if flag { (x, 1) } else { (x, 3) })
}
const_assert!(conditional(true, u8:0) == (u32:8, u32:2));
fn probe(x: u8) -> (u32, (u32, u32), (u32, u32)) {
    let v = 5;
    (width(v), widths((x, 7)), widths((1, 15)))
}
"#;
    let result = "(u32, (u32, u32), (u32, u32))";
    let bx = format!("{helpers}{}", bx_source("x: u8", result, "probe(x)"));
    let dslx = format!(
        "#![feature(generics)]\n{helpers}{}",
        dslx_source("x: u8", result, "probe(x)")
    );
    let checked = check_module(&parse_module(&bx)?)?;
    let evaluator = BlockEvaluator::lower(&checked, &bx)?;
    let args = [IrValue::parse_typed("bits[8]:0")?];
    assert_eq!(
        evaluator.compare_ir(&compile_dslx_module(&dslx, &[])?, &args)?,
        IrValue::parse_typed("(bits[32]:3, (bits[32]:8, bits[32]:3), (bits[32]:1, bits[32]:4))")?
    );

    // An inline scalar expression alone supplies no type for T.
    for scalar in ["5", "1 + 3", "if true { 1 } else { 3 }"] {
        let bare = format!("{helpers}\nfn sample() -> u32 {{ width({scalar}) }}");
        assert!(check_module(&parse_module(&bare)?).is_err(), "{scalar}");
        assert!(
            compile_dslx_module(&format!("#![feature(generics)]\n{bare}"), &[]).is_err(),
            "{scalar}"
        );
    }
    Ok(())
}

#[test]
fn partially_bound_tuple_fields_keep_their_context_across_rows_and_branches()
-> Result<(), Box<dyn Error>> {
    let source = r#"
fn widths<A: type, B: type>(p: (A, B)) -> u32 { bit_count<A>() + bit_count<B>() }
fn row_widths<A: type, B: type>(p: (A, B)[2]) -> u32 { widths(p[u32:0]) }
fn probe(flag: bool) -> (u32, u32, u32, u32) {
    let rows = row_widths<u8>([(zero!(), 1), (zero!(), 7)]);
    let choice = widths<u8>(if flag { (zero!(), 1) } else { (zero!(), 7) });
    let matched = widths<u8>(match flag { true => (zero!(), 1), _ => (zero!(), 7) });
    let selected = row_widths<u8>(const if true { [(zero!(), 1), (zero!(), 7)] } else { () });
    (rows, choice, matched, selected)
}
const WIDTHS = probe(true);
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed("(bits[32]:11, bits[32]:11, bits[32]:11, bits[32]:11)")?
    );
    Ok(())
}

#[test]
fn callback_result_precedence_follows_the_scope_of_type_defaults() -> Result<(), Box<dyn Error>> {
    let source = r#"
type R = u16;
fn word() -> u8 { 7 }
fn three() -> u3 { 7 }
fn alias_width<Q: type = R, R, F: fn() -> R>(p: (R,u8)) -> (u32,u32) {
    (bit_count<Q>(), bit_count<R>())
}
fn supplied<R, V: T, F: fn() -> R, U: type = R, T: type = U>(p: (R,u8)) -> u32 {
    bit_count<T>()
}
const WIDTHS = (alias_width<word>((7,u8:0)), supplied<u3:1,three>((7,u8:0)));
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed("((bits[32]:16, bits[32]:8), bits[32]:3)")?
    );
    Ok(())
}

#[test]
fn unselected_constexpr_arms_leave_the_callback_result_type_unconstrained()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("oracle.x"),
        r#"
pub fn echo<N: u32>(x: uN[N]) -> uN[N] { x }
pub fn widen<N: u32>(x: uN[N]) -> uN[N + u32:5] { x as uN[N + u32:5] }
"#,
    )?;
    let options = search_paths(&[dir.path()]);
    let source = r#"
use oracle;
fn word(x: u3) -> u8 { x as u8 }
fn callback_dim<R, DEP: bool, F: fn(uN[const if DEP { bit_count<R>() } else { u32:3 }]) -> R>(
    p: (R,R)
) -> u32 { bit_count<R>() }
fn type_default<R, T: type = uN[const if false { bit_count<R>() } else { u32:3 }], F: fn(T) -> R>(
    p: (R,u1)
) -> u32 { bit_count<R>() }
fn value_annotation<R, V: uN[const if false { bit_count<R>() } else { u32:3 }], F: fn(u3) -> R>(
    p: (R,u1)
) -> u32 { bit_count<R>() }
const WIDTHS = (
    callback_dim<false,word>((1,7)),
    callback_dim<false,oracle::widen>((1,7)),
    callback_dim<true,oracle::echo>((7,7)),
    callback_dim<true,oracle::echo>((15,15)),
    type_default<word>((7,u1:0)),
    value_annotation<u3:1,word>((7,u1:0)),
);
"#;
    let checked = check_source_with_options(source, &options)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed(
            "(bits[32]:8, bits[32]:8, bits[32]:3, bits[32]:4, bits[32]:8, bits[32]:8)"
        )?
    );
    let mismatch = source.replace("callback_dim<true,oracle::echo>", "callback_dim<true,word>");
    assert!(check_source_with_options(&mismatch, &options).is_err());
    Ok(())
}

#[test]
fn omitted_function_types_prefer_concrete_witnesses_over_literal_widths()
-> Result<(), Box<dyn Error>> {
    let source = r#"
fn width<A: type, B: type>(p: (A, B), other: B) -> u32 { bit_count<B>() }
fn id<T: type>(x: T) -> T { x }
fn signed_word() -> s9 { 7 }
fn callback_width<R, F: fn() -> R>(p: (R, u8)) -> u32 { bit_count<R>() }
struct Tag<T, N: u32> { data: T }
fn tag8() -> Tag<u8,8> { Tag { data: u8:0 } }
fn tagged_width<R, F: fn() -> Tag<R,{bit_count<R>()}>>(p: (R,u8)) -> u32 { bit_count<R>() }
fn three() -> u3 { 3 }
fn supplied_width<R, V: R, F: fn() -> R>(p: (R,u8)) -> u32 { bit_count<R>() }
fn word() -> u8 { 7 }
fn word_pair() -> (u8,u8) { (7,7) }
fn pair_width<R, F:fn()->(R,uN[bit_count<R>()])>(p:(R,u8)) -> u32 { bit_count<R>() }
fn overridable_width<R, V:u32={bit_count<R>()}, F:fn()->R>(p:(R,u8)) -> (u32,u32) { (bit_count<R>(),V) }
const_assert!(tagged_width<tag8>((7,u8:0)) == u32:8);
const_assert!(supplied_width<u3:5, three>((7,u8:0)) == u32:3);
const_assert!(overridable_width<u32:9, word>((7,u8:0)) == (u32:8,u32:9));
const_assert!(pair_width<word_pair>((7,u8:0)) == u32:8);
fn probe(x: u8) -> (u32, u8, u32) {
    let v = 7;
    let extended: u8 = id(v);
    (width((x, 7), x), !extended, callback_width<signed_word>((7, x)))
}
const VALUES = probe(u8:0);
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed("(bits[32]:8, bits[8]:248, bits[32]:9)")?
    );
    Ok(())
}

#[test]
fn let_bound_aggregate_literals_use_the_preceding_type_witness() -> Result<(), Box<dyn Error>> {
    let params = "xs:s8[1], pair:(s8[1],u8), matrix:s8[1][1], cond:bool";
    let result = "(s8[1],(s8[1],u8),s8[1][1],(s8[1],u8),s8[1],s8[1],(s8[1],u8))";
    let body = r#"
let ys = [0x80];
let other = ([0x80],u8:1);
(pick(xs,ys), pick(pair,other), pick(matrix,[ys]), pick(pair,(ys,u8:1)),
 pick(xs,if cond { let a = ys; a } else { let b = ys; b }),
 pick(xs,match cond {true => ys, _ => ys}),
 pick(pair,({ let a = [0x80]; a },u8:1)))
"#;
    let bx = format!(
        "fn pick<T>(a:T,b:T)->T {{ b }} {}",
        bx_source(params, result, body)
    );
    let native = format!(
        "#![feature(generics)]\nfn pick<T:type>(a:T,b:T)->T {{ b }} {}",
        dslx_source(params, result, body)
    );
    let checked = check_module(&parse_module(&bx)?)?;
    let evaluator = BlockEvaluator::lower(&checked, &bx)?;
    let inputs = [
        IrValue::parse_typed("[bits[8]:7]")?,
        IrValue::parse_typed("([bits[8]:9],bits[8]:2)")?,
        IrValue::parse_typed("[[bits[8]:5]]")?,
        IrValue::parse_typed("bits[1]:1")?,
    ];
    assert_eq!(
        evaluator.compare_ir(&compile_dslx_module(&native, &[])?, &inputs)?,
        IrValue::parse_typed(concat!(
            "([bits[8]:128],([bits[8]:128],bits[8]:1),[[bits[8]:128]],",
            "([bits[8]:128],bits[8]:1),[bits[8]:128],[bits[8]:128],([bits[8]:128],bits[8]:1))"
        ))?
    );

    // The block result also supplies s8[1] when the deferred literal is first.
    let swapped = bx.replace("pick(xs,ys)", "pick(ys,xs)");
    let checked = check_module(&parse_module(&swapped)?)?;
    let swapped = BlockEvaluator::lower(&checked, &swapped)?.evaluate(&inputs)?;
    assert_eq!(swapped.get_element(0)?, inputs[0]);

    let annotated = bx.replace("let ys =", "let ys: u8[1] =");
    assert!(check_module(&parse_module(&annotated)?).is_err());
    Ok(())
}

#[test]
fn tuple_fields_infer_independent_types_and_dimensions() -> Result<(), Box<dyn Error>> {
    let helpers = r#"
fn pick<T,N:u32>(a:T,b:(T,uN[N]))->(T,u32) { (b.0,N) }
fn second<A,B>(a:A,pair:(A,B))->B { pair.1 }
"#;
    let params = "xs:s8[1], pair:(s8[1],u8), matrix:s8[1][1], cond:bool";
    let result = "(((s8[1],u8),u32),(s8[1][1],u32),(s8[1],u32),(s8[1],u32),u16,u16)";
    let body = r#"
let ys = [0x80];
let parts = (ys,u16:5);
(pick(pair,(({let a=[0x80]; a},u8:1),u16:99)),
 pick(matrix,([ys],u16:99)),
 pick(xs,(if cond {let a=ys; a} else {let b=ys; b},u16:99)),
 pick(xs,if cond {let a=ys; (a,u16:9)} else {let b=ys; (b,u16:10)}),
 second(xs,if cond {let a=parts; a} else {let b=parts; b}),
 second(xs,match cond {true => parts, _ => parts}))
"#;
    let bx = format!("{helpers}{}", bx_source(params, result, body));
    let native = format!(
        "#![feature(generics)]\n{}{}",
        helpers
            .replace("<T,N", "<T:type,N")
            .replace("<A,B>", "<A:type,B:type>"),
        dslx_source(params, result, body)
    );
    let checked = check_module(&parse_module(&bx)?)?;
    let evaluator = BlockEvaluator::lower(&checked, &bx)?;
    let inputs = [
        IrValue::parse_typed("[bits[8]:7]")?,
        IrValue::parse_typed("([bits[8]:9],bits[8]:2)")?,
        IrValue::parse_typed("[[bits[8]:9]]")?,
        IrValue::parse_typed("bits[1]:1")?,
    ];
    assert_eq!(
        evaluator.compare_ir(&compile_dslx_module(&native, &[])?, &inputs)?,
        IrValue::parse_typed(
            "((([bits[8]:128],bits[8]:1),bits[32]:16),([[bits[8]:128]],bits[32]:16),([bits[8]:128],bits[32]:16),([bits[8]:128],bits[32]:16),bits[16]:5,bits[16]:5)"
        )?
    );
    Ok(())
}

#[test]
fn explicit_types_bind_phantom_and_mixed_function_formals() -> Result<(), Box<dyn Error>> {
    let source = r#"
fn width<T:type>() -> u32 { bit_count<T>() }
fn plus_one(x:u8) -> u8 { x + u8:1 }
fn apply<N:u32, T, F:fn(T)->T, U, V:U>(x:T) -> (T,U,u32) { (F(x),V,N) }
fn probe() -> (u32,u32,(u8,u16,u32),(u8,u16,u32)) {
    const W = u32:9;
    type Words = uN[W][2];
    (width<Words>(), width<(u8,bool)>(),
     apply<3,u8,plus_one,u16,0xff>(0),
     apply<3,plus_one,u16,0xff>(u8:0))
}
const OUT = probe();
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed(
            "(bits[32]:18,bits[32]:9,(bits[8]:1,bits[16]:255,bits[32]:3),(bits[8]:1,bits[16]:255,bits[32]:3))"
        )?
    );
    Ok(())
}

#[test]
fn explicit_factory_result_supplies_a_sibling_type() -> Result<(), Box<dyn Error>> {
    let source = r#"
fn cleared<T>() -> T { zero!() }
fn width<T, N:u32>(xs:T[N]) -> u32 { N + bit_count<T>() }
fn probe() -> u32 {
    let rows = [cleared(), cleared<(u8,bool)>()];
    width(rows)
}
const OUT = probe();
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(checked.constants()[0].value, IrValue::u32(11));
    Ok(())
}

#[test]
fn invalid_explicit_function_bindings_are_rejected() -> Result<(), Box<dyn Error>> {
    let declarations = r#"
struct A { value: u8 }
struct B { value: u8 }
fn id<T>(x:T) -> T { x }
fn width<T>() -> u32 { bit_count<T>() }
fn mix<T,N:u32>(x:T) -> T { x }
fn use_fn<T,F:fn(T)->T>(x:T) -> T { F(x) }
"#;
    for body in [
        "let _ = width();",
        "let _ = id<u8,u8>(u8:0);",
        "let _ = id<s8>(u8:0);",
        "let _ = id<A>(B { value: u8:0 });",
        "let y:u16 = id<u8>(1);",
        "let _ = mix<u8,u16>(u8:0);",
        "let _ = use_fn<u8>(0);",
        "let _ = use_fn<u8,u8>(0);",
        "let _ = map([u8:0], id<s8>);",
    ] {
        let source = format!("{declarations} fn probe() -> u8 {{ {body} u8:0 }}");
        assert!(check_module(&parse_module(&source)?).is_err(), "{body}");
    }
    Ok(())
}

#[test]
fn resolved_enum_in_callback_result_is_independent_of_same_named_type_parameter()
-> Result<(), Box<dyn Error>> {
    let mut module = parse_module(
        r#"
enum T: u8 { A = 0 }
fn ret() -> T { T::A }
fn apply<T, F: fn() -> T>(x: T) -> T { let _ = F(); x }
const RESULT = apply<ret>(u16:0x1234);
"#,
    )?;
    // AST callers can refer directly to the resolved enum inside this scope.
    module.functions[1].callback_params[0].result = Type::Enum {
        name: "T".into(),
        signed: false,
        width: 8,
    };
    let checked = check_module(&module)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::make_ubits(16, 0x1234)?
    );
    Ok(())
}

#[test]
fn extern_and_imported_callback_results_bind_successive_types() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("words.x"),
        "pub fn describe<N:u32>(x:uN[N])->(uN[N],u32) { (!x,N) }",
    )?;
    let options = search_paths(&[dir.path()]);
    let bx = r#"
use words;
struct Packet { valid:bool, payload:u8 }
extern fn extract(p:Packet)->u8 = "extract_payload";
fn chain<A,B,C,F:fn(A)->B,G:fn(B)->C>(x:A)->C { G(F(x)) }
block sample(clk, p:Packet)->(u8,u32) { chain<extract,words::describe>(p) }
"#;
    let checked = check_source_with_options(bx, &options)?;
    let projection = |field, width| {
        format!(
            r#"package wires
fn extract_payload(p:(bits[1],bits[8]) id=1)->bits[{width}] {{
    ret tuple_index.2: bits[{width}] = tuple_index(p, index={field}, id=2)
}}
"#
        )
    };
    let package = lower_module(
        &checked,
        Parser::new(&projection(1, 8)).parse_and_verify_package()?,
        ResetBehavior::default(),
    )?;
    xlsynth::IrPackage::parse_ir(&package.to_string(), None)?;
    let sample = combinational_block_to_fn(package.get_block("sample").ok_or("missing sample")?)?;
    assert_eq!(
        eval_fn_in_package_value(
            &package,
            &sample,
            &[IrValue::parse_typed("(bits[1]:0,bits[8]:51)")?]
        ),
        IrValue::parse_typed("(bits[8]:204,bits[32]:8)")?
    );
    let incompatible = Parser::new(&projection(0, 1)).parse_and_verify_package()?;
    assert_eq!(
        lower_module(&checked, incompatible, ResetBehavior::default()).unwrap_err(),
        "extern fn 'extract' expects ((bits[1], bits[8])) -> bits[8], but linked IR function 'extract_payload' has ((bits[1], bits[8])) -> bits[1]"
    );
    Ok(())
}

#[test]
fn conflicting_type_and_length_evidence_is_rejected() -> Result<(), Box<dyn Error>> {
    let decls = r#"
struct A { value: u8 }
struct B { value: u8 }
fn pair<T>(a:T, b:T)->(T,T) { (a,b) }
fn combine(a:A,b:B)->u8 { a.value + b.value }
fn wrong(a:B,b:A)->u8 { a.value + b.value }
"#;
    let source = format!(
        "{decls}{ZIP_WITH} fn probe(a:A,b:B)->A {{ let _ = pair(a,a); let _ = zip_with<combine>([a],[b]); a }}"
    );
    check_module(&parse_module(&source)?)?;
    for call in [
        "pair(a,b)",
        "pair([a],[b])",
        "pair((a,u8:1),(a,s8:1))",
        "zip_with<wrong>([a],[b])",
        "zip_with<combine>([a,a],[b])",
        "zip_with<combine,2>([a],[b])",
    ] {
        let source = format!("{decls}{ZIP_WITH} fn probe(a:A,b:B)->A {{ let _ = {call}; a }}");
        let parsed = parse_module(&source)?;
        assert!(check_module(&parsed).is_err(), "{source}");
    }
    Ok(())
}
