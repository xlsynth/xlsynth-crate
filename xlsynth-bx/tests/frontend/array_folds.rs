// SPDX-License-Identifier: Apache-2.0

use super::support::search_paths;
use std::{error::Error, fs};
use tempfile::tempdir;
use xlsynth_bx::{
    ResetBehavior, check_module, check_source_with_options, compile, empty_package, parse_module,
};
use xlsynth_pir::IrValue;
use xlsynth_pir::block2fn::combinational_block_to_fn;
use xlsynth_pir::ir::NodePayload;
use xlsynth_pir::ir_eval::eval_fn_in_package_value;

/// Infer each operand independently so the expected value cannot supply a
/// missing width. The specialized comparison then checks both type and value.
fn check_fold_defaults(source: &str) -> Result<(), String> {
    let same = "fn same<A: type, B: type>(a: A, b: B) -> bool { a == b }";
    check_module(&parse_module(&format!("{same}\n{source}"))?)?;
    Ok(())
}

#[test]
fn callbacks_infer_the_seed_without_a_result_annotation() -> Result<(), Box<dyn Error>> {
    let source = r#"
fn append_digit(acc: u16, digit: u8) -> u16 { acc * u16:10 + (digit as u16) }
fn sum_with_bias(xs: u8[3], bias: u8) -> u8 {
    type Carry = u16;
    let wide_bias: Carry = bias as Carry;
    let sum = fold(xs, zero!(), |acc, x| acc + wide_bias + (x as Carry));
    sum as u8
}
const DIGITS = [u8:1, u8:2, u8:3];
const FORWARD = fold(DIGITS, zero!(), append_digit);
const BACKWARD = rfold(DIGITS, zero!(), append_digit);
const SUM = fold(DIGITS, zero!(), |acc, digit| acc + (digit as u16));
const ANNOTATED = fold(DIGITS, zero!(), |acc, digit| -> u32 { acc + (digit as u32) });
const INITIAL = rfold(u8[0]:[], u32:19, |acc, digit| acc + (digit as u32));
const SPAN = rfold(u8:2..=u8:4, zero!(), append_digit);
const ENCODED = rfold([u3:4, u3:1], zero!(), |acc, x| acc + encode(x));
const_assert!(FORWARD == u16:123);
const_assert!(BACKWARD == u16:321);
const_assert!(SUM == u16:6);
const_assert!(ANNOTATED == u32:6);
const_assert!(INITIAL == u32:19);
const_assert!(SPAN == u16:432);
const_assert!(ENCODED == u2:2);
const_assert!(sum_with_bias(DIGITS, u8:1) == u8:9);
"#;
    check_module(&parse_module(source)?)?;
    Ok(())
}

#[test]
fn fold_seed_inference_sees_enclosing_callback_and_type_parameters() -> Result<(), String> {
    // Avoid let initializers: whole-body inference could otherwise supply
    // the carry types before either fold probes its own free names.
    let source = r#"
fn widen(x: u8) -> u13 { x as u13 }
fn widths<T, F: fn(u8) -> u13>(tag: T) -> (u32, u32) {
    (
        (!fold([u8:2], zero!(), |acc, v| acc + F(v))) as u32,
        (!fold([u8:2], zero!(), |acc, v| -> T { acc })) as u32
    )
}
const ANSWER = widths<widen>(u7:0);
const_assert!(ANSWER == (u32:8189, u32:127));
"#;
    check_module(&parse_module(source)?)?;
    Ok(())
}

#[test]
fn aggregate_accumulators_combine_seed_and_callback_types() -> Result<(), Box<dyn Error>> {
    let source = r#"
struct Box<T: type> { value: T }
fn add(a: Box<u16>, x: u8) -> Box<u16> { Box { value: a.value + (x as u16) } }
struct Word<N: u32> { value: uN[N] }
fn add_word(a: Word<16>, x: u8) -> Word<16> { Word { value: a.value + (x as u16) } }
const BOX = fold([u8:3, u8:4], Box { value: zero!() }, add);
const WORD = fold([u8:3, u8:4], Word { value: zero!() }, add_word);
const PAIR = rfold([u16:7], (u8:3, zero!()), |a, x| (a.0, x));
const_assert!(BOX.value == u16:7);
const_assert!(WORD.value == u16:7);
const_assert!(PAIR == (u8:3, u16:7));

#[allow(combinational_block)]
block sum(tag: u8, xs: u16[2]) -> u16 {
    let pair = fold(xs, (tag, zero!()), |a, x| (a.0, a.1 + x));
    (pair.0 as u16) + pair.1
}
"#;
    let package = compile(
        source,
        empty_package("accumulators"),
        ResetBehavior::default(),
    )?;
    let block = package.get_block("sum").ok_or("missing sum block")?;
    let function = combinational_block_to_fn(block)?;
    let args = [
        IrValue::make_ubits(8, 5)?,
        IrValue::parse_typed("[bits[16]:3, bits[16]:8]")?,
    ];
    assert_eq!(
        eval_fn_in_package_value(&package, &function, &args),
        IrValue::make_ubits(16, 16)?
    );
    Ok(())
}

#[test]
fn aggregate_accumulators_reject_unresolved_or_conflicting_types() -> Result<(), Box<dyn Error>> {
    for call in [
        "fold([u8:7], (u8:0, zero!()), |a, x| a)",
        "fold([u8:7], Other { value: zero!() }, add)",
        "fold([u8:7], Box { value: u8:0 }, add)",
    ] {
        let source = format!(
            r#"
struct Box<T: type> {{ value: T }}
struct Other<T: type> {{ value: T }}
fn add(a: Box<u16>, x: u8) -> Box<u16> {{ a }}
const C = {call};
"#
        );
        assert!(
            check_module(&parse_module(&source)?).is_err(),
            "accepted {call}"
        );
    }
    Ok(())
}

#[test]
fn fold_seeds_get_context_from_a_sibling_or_an_enclosing_step() -> Result<(), Box<dyn Error>> {
    let source = r#"
const XS = [u8:1, u8:2];
const LEFT = [fold(XS, zero!(), |a, x| a), u16:3];
const RIGHT = [u16:3, rfold(XS, zero!(), |a, x| a)];
const STEPS = [fold(XS, zero!(), |a, x| a), rfold(XS, zero!(), |a, x| a + x)];
const NESTED = fold([u16:5], rfold(XS, zero!(), |a, x| a), |a, x| a + x);
fn id<N:u32>(x:uN[N]) -> uN[N] { x }
const GENERIC = id(fold(XS, zero!(), |a, x| a + x));
const WRAPPED = [fold(XS, zero!(), |a, x| a), rfold(XS, zero!(), |a, x| a + x) + 1];
const_assert!(LEFT == [u16:0, u16:3]);
const_assert!(RIGHT == [u16:3, u16:0]);
const_assert!(STEPS == [u8:0, u8:3]);
const_assert!(NESTED == u16:5);
const_assert!(GENERIC == u8:3);
const_assert!(WRAPPED == [u8:0, u8:4]);
"#;
    check_module(&parse_module(source)?)?;
    Ok(())
}

#[test]
fn generic_calls_use_the_same_fold_type_as_a_bound_result() -> Result<(), Box<dyn Error>> {
    let source = r#"
fn id<T: type>(x: T) -> T { x }
fn first<T: type>(a: T, b: T) -> T { a }
fn defaults() -> bool {
    let val = fold([u8:3], (1, zero!()), |a, x| (a.0, x));
    let wrap = id(fold([u8:3], (1, zero!()), |a, x| (a.0, x)));
    let sum = id(fold([1, 2], zero!(), |a, x| a + x));
    let span = id(rfold(1..3, zero!(), |a, x| a + x));
    same(wrap, id(val)) && same(wrap, (u1:1, u8:3)) && same(sum, u2:3) && same(span, u2:3)
}
const_assert!(defaults());
const WIDE = first(fold([u8:3], (1, zero!()), |a, x| (a.0, x)), (u16:2, u8:7));
const PAIR = first(fold([u8:3], (u8:1, zero!()), |a, x| a),
                   rfold([u8:3], (zero!(), u16:2), |a, x| a));
const_assert!(WIDE == (u16:1, u8:3));
const_assert!(PAIR == (u8:1, u16:0));
"#;
    check_fold_defaults(source)?;
    let ambiguous = r#"
fn id<T: type>(x: T) -> T { x }
fn bad() -> () { let _ = id(fold([u8:3], 1, |a, x| a)); () }
"#;
    assert!(check_module(&parse_module(ambiguous)?).is_err());
    Ok(())
}

#[test]
fn folds_supply_missing_value_parametric_widths() -> Result<(), Box<dyn Error>> {
    let source = r#"
fn id<N: u32>(v: uN[N]) -> uN[N] { v }
fn pair<N: u32>(v: (uN[N], u8)) -> (uN[N], u8) { v }
fn first<N: u32>(v: (uN[N], u8), w: uN[N]) -> (uN[N], u8) { v }
fn defaulted<N: u32 = {u32:16}>(v: uN[N]) -> uN[N] { v }
fn defaults() -> bool {
    let scalar = id(fold([1, 2], zero!(), |a, x| a + x));
    let tuple = pair(rfold([u8:3], (1, zero!()), |a, x| (a.0, x)));
    same(scalar, u2:3) && same(tuple, (u1:1, u8:3))
}
const_assert!(defaults());
const WIDER = first(fold([u8:3], (1, zero!()), |a, x| (a.0, x)), u16:2);
const EXPLICIT = id<16>(fold([u8:3], zero!(), |a, x| a));
const DEFAULT = defaulted(rfold([u8:3], zero!(), |a, x| a));
const_assert!(WIDER == (u16:1, u8:3) && EXPLICIT == u16:0 && DEFAULT == u16:0);
"#;
    check_fold_defaults(source)?;
    Ok(())
}

#[test]
fn literal_fold_iterables_supply_accumulator_types_in_either_sibling_order()
-> Result<(), Box<dyn Error>> {
    let open = "fold([u8:1], zero!(), |a, x| a)";
    let sum = "rfold([1, 2], zero!(), |a, x| a + x)";
    for (left, right, result) in [(open, sum, 0), (sum, open, 3)] {
        let source = format!(
            r#"
fn first<T: type>(a: T, b: T) -> T {{ a }}
fn first_bits<N: u32>(a: uN[N], b: uN[N]) -> uN[N] {{ a }}
fn defaults() -> bool {{
    let array = [{left}, {right}];
    let branch = if true {{ {left} }} else {{ {right} }};
    let by_type = first({left}, {right});
    let by_width = first_bits({left}, {right});
    let shared = first_bits({sum}, fold([3, 4], zero!(), |a, x| a + x));
    let encoded = first_bits({open}, fold([1, 2], zero!(), |a, x| encode(x)));
    same(array[0], u2:{result}) && same(branch, u2:{result}) &&
        same(by_type, u2:{result}) && same(by_width, u2:{result}) &&
        same(shared, u3:3) && same(encoded, u1:0)
}}
const_assert!(defaults());
const WIDER = first({sum}, u16:0);
const WIDER_WIDTH = first_bits({sum}, u16:0);
const_assert!(WIDER == u16:3 && WIDER_WIDTH == u16:3);
"#
        );
        check_fold_defaults(&source)?;
    }
    for step in ["a", "1", "a + 1"] {
        let source = format!(
            "fn bad() -> () {{ let _ = [{open}, rfold([1, 2], zero!(), |a, x| {step})]; () }}"
        );
        assert!(
            check_module(&parse_module(&source)?).is_err(),
            "accepted {step}"
        );
    }
    Ok(())
}

#[test]
fn runtime_folds_emit_counted_loops_and_capture_block_inputs() -> Result<(), Box<dyn Error>> {
    let source = r#"
#[allow(combinational_block)]
block sample(xs: u8[3], start: u16, bias: u8) -> (u16,u16) {
    let left = fold(xs, start, |acc, x| acc * u16:10 + ((x + bias) as u16));
    let right = rfold(xs, start, |acc, x| acc * u16:10 + ((x + bias) as u16));
    (left, right)
}
"#;
    let package = compile(source, empty_package("digits"), ResetBehavior::default())?;
    xlsynth::IrPackage::parse_ir(&package.to_string(), None)?;
    let trips = package
        .members
        .iter()
        .flat_map(|m| &m.graph().nodes)
        .filter_map(|n| match &n.payload {
            NodePayload::CountedFor {
                trip_count, stride, ..
            } => Some((*trip_count, *stride)),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(trips, [(3, 1), (3, 1)]);
    let block = package.get_block("sample").ok_or("missing sample block")?;
    let function = combinational_block_to_fn(block)?;
    let args = [
        IrValue::parse_typed("[bits[8]:1,bits[8]:2,bits[8]:3]")?,
        IrValue::make_ubits(16, 5)?,
        IrValue::make_ubits(8, 1)?,
    ];
    assert_eq!(
        eval_fn_in_package_value(&package, &function, &args),
        IrValue::parse_typed("(bits[16]:5234, bits[16]:5432)")?
    );
    Ok(())
}

#[test]
fn later_lambda_annotations_can_use_earlier_parameters() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("rows.bx"),
        r#"
pub fn last_row(rows: u8[2][2], acc: u8[3]) -> u8[2] {
    fold(rows, zero!(), |acc: u8[2], x: u8[array_size(acc)]| -> u8[array_size(x)] { x })
}
"#,
    )?;
    let source = r#"
use rows;
const_assert!(rows::last_row([[u8:1, u8:2], [u8:3, u8:4]], zero!()) == [u8:3, u8:4]);
const_assert!(fold([1, 2], u8:0, |acc, x: u8| acc + x) == u8:3);
const ROW = fold([[1, 2]], [u16:0, u16:1], |acc, x: u16[array_size(acc)]| x);
const_assert!(ROW == [u16:1, u16:2]);
const FROM_ANNOTATION = rfold([[3, 4]], zero!(), |acc: u16[2], x: u16[array_size(acc)]| x);
const_assert!(FROM_ANNOTATION == [u16:3, u16:4]);
const RANGE = rfold(1..4, zero!<u8[8]>(), |acc, x: uN[array_size(acc)]| u8[8]:[x, ...]);
const_assert!(RANGE[0] == u8:1);
"#;
    check_source_with_options(source, &search_paths(&[dir.path()]))?;
    // The carry's shape is statically known even when its contents change per
    // step.
    let value_dependent = "const BAD = fold([1], u32:8, |acc, x: uN[acc]| acc);";
    assert!(check_module(&parse_module(value_dependent)?).is_err());
    Ok(())
}

#[test]
fn folds_check_step_types_even_on_empty_arrays() -> Result<(), Box<dyn Error>> {
    for call in [
        "fold(xs, u16:0, |acc, x| x)",
        "rfold(xs, u16:0, |acc, x: u16| acc + x)",
        "fold(xs, u16:0, unary)",
        "rfold(xs, u16:0, |acc, x| -> u16 { false })",
    ] {
        let source =
            format!("fn unary(x: u16) -> u16 {{ x }} fn probe(xs: u8[0]) -> u16 {{ {call} }}");
        assert!(
            check_module(&parse_module(&source)?).is_err(),
            "accepted {call}"
        );
    }
    let ambiguous = r#"const AMBIGUOUS = fold([u8:1], zero!(), |acc, x| acc);"#;
    assert!(check_module(&parse_module(ambiguous)?).is_err());
    let impure = r#"
block child(clk, x: u8) -> u8 { reg q: u8 = 0; q := x; q }
block probe(clk, xs: u8[0]) -> u8 { fold(xs, u8:0, |acc, x| child(acc + x)) }
"#;
    let error = check_module(&parse_module(impure)?).unwrap_err();
    assert!(error.contains("block 'child'"), "{error}");
    Ok(())
}

#[test]
fn bx_libraries_preserve_callback_scope_and_custom_fold_functions() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("digits.bx"),
        r#"
type Carry = u16;
fn append(acc: Carry, x: u8) -> Carry { acc * Carry:10 + (x as Carry) }
pub fn backwards(xs: u8[3]) -> Carry {
    rfold(xs, zero!(), |a: Carry, x| -> Carry { append(a, x) })
}
pub fn fold(a: u8, b: u8, c: u8) -> u8 { a + b + c }
"#,
    )?;
    fs::write(
        dir.path().join("math.x"),
        r#"
pub fn append_digit(acc: u16, digit: u8) -> u16 { acc * u16:10 + (digit as u16) }
pub fn add_digit<N: u32>(acc: uN[N], digit: u8) -> uN[N] { acc + (digit as uN[N]) }
pub fn add<N: u32>(acc: uN[N], digit: uN[N]) -> uN[N] { acc + digit }
"#,
    )?;
    let options = search_paths(&[dir.path()]);
    let source = r#"
use digits;
use math;
fn combine<F: fn(u16, u8) -> u16>(xs: u8[3]) -> u16 { fold(xs, zero!(), F) }
fn append(a: u16, x: u8) -> u16 { a * u16:10 + (x as u16) }
const XS = [u8:1, u8:2, u8:3];
const VIA_DSLX = rfold(XS, zero!(), math::append_digit);
const_assert!(VIA_DSLX == u16:321);
const VIA_SPECIALIZATION = fold(XS, zero!(), math::add_digit<16>);
const_assert!(VIA_SPECIALIZATION == u16:6);
const VIA_ELEMENT = fold(XS, zero!(), math::add);
const_assert!(VIA_ELEMENT == u8:6);
const_assert!(digits::backwards(XS) == u16:321);
const_assert!(combine<append>(XS) == u16:123);
const_assert!(digits::fold(u8:1, u8:2, u8:3) == u8:6);
"#;
    check_source_with_options(source, &options)?;
    check_source_with_options(
        r#"
use digits::fold;
const ARG = u8:3;
const_assert!(fold(u8:1, u8:2, ARG) == u8:6);
"#,
        &options,
    )?;
    Ok(())
}

#[test]
fn fold_carries_share_partial_tuple_types_with_siblings() -> Result<(), Box<dyn Error>> {
    let source = r#"
const PAIRS = [
    fold([u16:7], (zero!(), u8:1), |a, x| a),
    (u16:3, zero!())
];
const_assert!(PAIRS == [(u16:0, u8:1), (u16:3, u8:0)]);

const TRIPLE = if false {
    (zero!(), zero!(), u32:5)
} else {
    rfold([u16:7], (u8:1, zero!(), zero!()), |a, x| (a.0, x, a.2))
};
const_assert!(TRIPLE == (u8:1, u16:7, u32:0));
fn defaults() -> bool {
    let minima = [
        fold([u8:7], (1, zero!()), |a, x| a),
        (zero!(), u16:2)
    ];
    same(minima, [(u1:1, u16:0), (u1:0, u16:2)])
}
const_assert!(defaults());
"#;
    check_fold_defaults(source)?;
    let open = r#"
fn bad() -> () {
    let _ = [fold([u8:7], (zero!(), zero!()), |a, x| (1, a.1)), (zero!(), u16:2)];
    ()
}
"#;
    assert!(check_module(&parse_module(open)?).is_err());
    Ok(())
}

#[test]
fn infer_record_accumulators_from_callback_fields() -> Result<(), Box<dyn Error>> {
    let source = r#"
struct Box<T: type> { value: T }
struct Word<N: u32> { value: uN[N] }
struct Tagged<N: u32, T: type> { tag: uN[N], payload: T }
const XS = [u8:1, u8:2];
const LAST = fold(XS, zero!(), |a, x| Box { value: x });
const SUM = rfold(XS, Box { value: zero!() }, |a, x| Box { value: a.value + x });
const WORD = fold(XS, zero!(), |a, x| Word { value: x });
const TAGGED = fold(XS, zero!(), |a, x| {
    if x == u8:1 { a } else { Tagged<4> { tag: 0, payload: Box { value: x } } }
});
const BOOL = fold([true], zero!(), |a, x| Box { value: x });
fn read_bool(x: Box<bool>) -> bool { x.value }
const_assert!(LAST.value == u8:2);
const_assert!(SUM.value == u8:3);
const_assert!(WORD.value == u8:2);
const_assert!(TAGGED.tag == u4:0 && TAGGED.payload.value == u8:2);
const_assert!(read_bool(BOOL));
"#;
    check_module(&parse_module(source)?)?;
    Ok(())
}

#[test]
fn aggregate_seed_literals_default_after_callback_and_sibling_constraints()
-> Result<(), Box<dyn Error>> {
    let source = r#"
const XS = [u8:3];
fn defaults() -> bool {
    let partial = fold(XS, (1, zero!()), |a, x| (a.0, x));
    let typed = fold(XS, (1, u8:0), |a, x| (a.0, x));
    let nested = rfold(XS, (zero!(), [-1, 3]), |a, x| (x, a.1));
    same(partial, typed) && same(partial, (u1:1, u8:3)) && same(nested, (u8:3, [s3:-1, s3:3]))
}
const_assert!(defaults());
const CONTEXT = [fold(XS, (1, zero!()), |a, x| (a.0, x)), (u16:2, u8:1)];
const_assert!(CONTEXT == [(u16:1, u8:3), (u16:2, u8:1)]);
"#;
    check_fold_defaults(source)?;
    let ambiguous = "fn bad() -> () { let _ = fold([u8:3], 1, |a, x| a); () }";
    assert!(check_module(&parse_module(ambiguous)?).is_err());
    Ok(())
}

#[test]
fn fold_splat_bases_combine_struct_prefixes_with_callback_fields() -> Result<(), Box<dyn Error>> {
    let source = r#"
struct Tagged<N: u32, T: type> { tag: uN[N], payload: T }
struct Row<T: type, N: u32> { payload: T, tag: uN[N] }
const XS = [u8:3];
const BASE = fold(XS, zero!(), |a, x| Tagged<4> { tag: 1, payload: x });
const BOUND = Tagged<4> { tag: 2, ..BASE };
const INLINE = Tagged<4> { tag: 2, ..fold(XS, zero!(), |a, x| Tagged<4> { tag: 1, payload: x }) };
const OPEN = Tagged<4> { tag: 2, ..rfold(XS, zero!(), |a, x| Tagged { tag: 1, payload: x }) };
const SEED = Tagged<4> { tag: 2, ..fold(XS, Tagged { tag: 1, payload: u8:3 }, |a, x| a) };
const TYPE_PREFIX = Row<u16> { payload: 7, ..fold(XS, zero!(), |a, x| Row { payload: 1, tag: x }) };
const_assert!(BOUND == INLINE && INLINE == OPEN && OPEN == SEED);
const_assert!(TYPE_PREFIX.tag == u8:3 && TYPE_PREFIX.payload == u16:7);
"#;
    check_module(&parse_module(source)?)?;
    for callback in [
        "Tagged<5> { tag: 1, payload: x }",
        "Tagged { tag: u5:1, payload: x }",
    ] {
        let conflict = format!(
            r#"
struct Tagged<N: u32, T: type> {{ tag: uN[N], payload: T }}
const R = Tagged<4> {{ tag: 2, ..fold([u8:3], zero!(), |a, x| {callback}) }};
"#
        );
        assert!(
            check_module(&parse_module(&conflict)?).is_err(),
            "accepted {callback}"
        );
    }
    Ok(())
}

#[test]
fn conditional_splat_bases_share_a_fold_type_across_branches() -> Result<(), Box<dyn Error>> {
    let declaration = "struct Ty<N: u32, T: type, U: type> { n: uN[N], t: T, u: U }";
    let folded = "fold([u8:1], zero!(), |a, x| Ty<4> { n: 1, t: x, u: zero!() })";
    let record = "Ty<4> { n: 2, t: zero!(), u: u16:2 }";
    for (left, right, expected) in [
        (folded, record, "(u8:1, u16:0)"),
        (record, folded, "(u8:0, u16:2)"),
    ] {
        let base = format!("if true {{ {left} }} else {{ {right} }}");
        let open_base = base.replace("Ty<4>", "Ty");
        let source = format!(
            r#"
{declaration}
const BASE = {base};
const BOUND = Ty<4> {{ n: 3, ..BASE }};
const INLINE = Ty<4> {{ n: 3, ..{base} }};
const OPEN = Ty<4> {{ n: 3, ..{open_base} }};
const_assert!(BOUND == INLINE && INLINE == OPEN);
const_assert!((OPEN.t, OPEN.u) == {expected} && OPEN.n == u4:3);
"#
        );
        check_module(&parse_module(&source)?)?;
        let conflict = format!("{declaration} const OUT = Ty<5> {{ n: 3, ..{base} }};");
        assert!(
            check_module(&parse_module(&conflict)?).is_err(),
            "accepted {conflict}"
        );
    }
    Ok(())
}

#[test]
fn imported_record_callbacks_infer_the_nominal_carry() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let library = r#"
pub struct R<N: u32> { word: uN[N] }
pub fn make<N: u32>(x: uN[N]) -> R<N> { R { word: x } }
pub fn step<N: u32>(a: R<N>, x: uN[N]) -> R<N> { make(a.word + x) }
"#;
    fs::write(dir.path().join("carry.x"), library)?;
    fs::write(dir.path().join("other.x"), library)?;
    let options = search_paths(&[dir.path()]);
    for (step, expected) in [
        ("|a, x| -> carry::R<8> { carry::make(x) }", 2),
        ("carry::step<8>", 5),
        ("|a, x| carry::make(x)", 2),
    ] {
        let source = format!(
            r#"
use carry;
const XS = [u8:3, u8:2];
const INFERRED = fold(XS, zero!(), {step});
const TYPED = fold(XS, zero!<carry::R<8>>(), {step});
const_assert!(INFERRED == TYPED && INFERRED.word == u8:{expected});
"#
        );
        check_source_with_options(&source, &options).map_err(|e| format!("{step}: {e}"))?;
    }
    let nested = r#"
use carry;
struct Box<T: type> { value: T }
struct Pair<T: type, U: type> { left: T, right: U }
const MIXED = fold([u8:3], zero!(), |a, x| Pair { left: Box { value: x }, right: carry::make(x) });
const SIBLINGS = [fold([u8:1], zero!(), |a, x| a), rfold([u8:3], zero!(), |a, x| carry::make(x))];
const_assert!(MIXED.left.value == u8:3 && MIXED.right.word == u8:3);
const_assert!(SIBLINGS[u32:0].word == u8:0 && SIBLINGS[u32:1].word == u8:3);
"#;
    check_source_with_options(nested, &options)?;
    let prefix = r#"
use carry;
struct Pair<T: type, N: u32> { left: T, right: uN[N] }
const PREFIX = fold([u8:3], zero!(), |a, x| Pair<carry::R<8>> { left: carry::make(x), right: x });
const_assert!(PREFIX.left.word == u8:3 && PREFIX.right == u8:3);
"#;
    check_source_with_options(prefix, &options)?;
    for step in [
        "|a, x| -> carry::R<16> { carry::make(x) }",
        "|a, x| -> carry::R<8> { other::make(x) }",
        "|a, x| Pair<carry::R<8>> { left: other::make(x), right: x }",
        "|a, x| Pair<carry::R<16>> { left: carry::make(x), right: x }",
    ] {
        let source = format!(
            "use carry; use other; struct Pair<T: type, N: u32> {{ left: T, right: uN[N] }} const R = fold([u8:3], zero!(), {step});"
        );
        assert!(
            check_source_with_options(&source, &options).is_err(),
            "accepted {step}"
        );
    }
    Ok(())
}
