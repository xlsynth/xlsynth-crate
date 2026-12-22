// SPDX-License-Identifier: Apache-2.0

use super::directed_expr_eval::{
    assert_expr_matches_dslx, assert_expr_rejected_by_both, compile_dslx, compile_dslx_module,
};
use super::expr_eval::{BlockEvaluator, ExpressionEvaluator, bx_source, dslx_source};
use xlsynth_bx::check::CheckedStmtKind;
use xlsynth_bx::{ImportOptions, check_module, parse_module};
use xlsynth_pir::IrValue;

#[test]
fn array_builtin_lengths_propagate_from_later_uses() -> Result<(), Box<dyn std::error::Error>> {
    let source = r#"
fn add(x: u8) -> u8 { x + u8:1 }
fn add_k<K: u8>(x: u8) -> u8 { x + K }
fn by_name() -> u8[2] { let xs = zero!(); map(xs, add) }
fn by_parametric_name() -> u8[2] { let xs = zero!(); map(xs, add_k<2>) }
fn by_lambda() -> u8[2] { let xs = zero!(); map(xs, |x| x + u8:3) }
fn zipped() -> (u16, u8)[2] { let xs = zero!(); zip(xs, [u8:4, u8:5]) }
fn selected() -> (u16, u16) {
    let one = 1;
    let priority = 1;
    let observed = ((!one) as u16, (!priority) as u16);
    let cases = zero!();
    let _ = one_hot_sel(one, cases);
    let _ = priority_sel(priority, cases, u8:0);
    let rest: u8[8] = cases;
    observed
}
const VALUES = (by_name(), by_parametric_name(), by_lambda(), zipped(), selected());
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed(
            "([bits[8]:1,bits[8]:1], [bits[8]:2,bits[8]:2], [bits[8]:3,bits[8]:3], [(bits[16]:0,bits[8]:4),(bits[16]:0,bits[8]:5)], (bits[16]:254,bits[16]:254))"
        )?
    );
    Ok(())
}

#[test]
fn zero_and_update_preserve_nested_struct_layout_and_wide_indices()
-> Result<(), Box<dyn std::error::Error>> {
    let declaration = "struct Row { words: s8[2], flags: (bool, u2) }";
    let params = "i: uN[96], row: Row";
    let result = "Row[2]";
    let body = "update(zero!<Row[2]>(), i, row)";
    let evaluator = ExpressionEvaluator::compile_block(
        &format!("{declaration}\n{}", bx_source(params, result, body)),
        &ImportOptions::default(),
        compile_dslx_module(
            &format!("{declaration}\n{}", dslx_source(params, result, body)),
            &[],
        ),
    )?;
    let zero = IrValue::parse_typed("([bits[8]:0, bits[8]:0], (bits[1]:0, bits[2]:0))")?;
    let row = IrValue::parse_typed("([bits[8]:-7, bits[8]:31], (bits[1]:1, bits[2]:3))")?;
    for (index, expected) in [
        ("0", [&row, &zero]),
        ("1", [&zero, &row]),
        ("2", [&zero, &zero]),
        ("0x1_0000_0000_0000_0001", [&zero, &zero]),
    ] {
        let index = IrValue::parse_typed(&format!("bits[96]:{index}"))?;
        assert_eq!(
            evaluator.compare(&[index, row.clone()])?,
            IrValue::make_array(&expected.map(Clone::clone))?
        );
    }
    Ok(())
}

#[test]
fn update_infers_its_arguments_independently() {
    assert_expr_matches_dslx(
        "",
        "u2[2]",
        "let i = 1; update([1, 2], i, u2:3)",
        [(
            vec![],
            IrValue::parse_typed("[bits[2]:1, bits[2]:3]").unwrap(),
        )],
    );
    for body in [
        "update(x, 1, u8:2)",
        "update(x, u2:1, 2 + 1)",
        "update(x, s2:1, u8:2)",
        "update(x, u2:1, s8:2)",
        "update(x, u2:1)",
        "update(u8:2, u2:1, u8:2)",
        "let update = u2:1; update(x, u2:1, u8:2)",
    ] {
        assert_expr_rejected_by_both("x: u8[2]", "u8[2]", body);
    }
}

#[test]
fn update_refines_the_replacement_using_the_index_shape() -> Result<(), Box<dyn std::error::Error>>
{
    let vector = "[bits[8]:3, bits[8]:4, bits[8]:5]";
    let matrix = "[[bits[8]:3, bits[8]:4], [bits[8]:5, bits[8]:6]]";
    for (array_type, input, changed, define_index, later_type) in [
        (
            "u8[3]",
            vector,
            "[bits[8]:1, bits[8]:4, bits[8]:5]",
            "let i = 0;",
            "",
        ),
        (
            "u8[2][2]",
            matrix,
            "[[bits[8]:3, bits[8]:4], [bits[8]:1, bits[8]:6]]",
            "let p = (false, (1, 0)); let i = p.1;",
            "",
        ),
        (
            "u8[2][2]",
            matrix,
            "[[bits[8]:1, bits[8]:4], [bits[8]:5, bits[8]:6]]",
            "let i = zero!();",
            "let tuple_index: (u1, u1) = i;",
        ),
    ] {
        let body = format!(
            "{define_index} let x = 1; let observed = (!x) as u16;
             let updated = update(xs, i, x); {later_type} (observed, updated)"
        );
        let source = bx_source(
            &format!("xs: {array_type}"),
            &format!("(u16, {array_type})"),
            &body,
        );
        let checked = check_module(&parse_module(&source)?)?;
        let actual =
            BlockEvaluator::lower(&checked, &source)?.evaluate(&[IrValue::parse_typed(input)?])?;
        assert_eq!(
            actual,
            IrValue::parse_typed(&format!("(bits[16]:254, {changed})"))?
        );
    }
    Ok(())
}

#[test]
fn array_update_in_constant_contexts_requires_an_in_bounds_index() {
    let source = r#"block seeded(clk) -> u8[2] {
        reg q: u8[2] = update(zero!<u8[2]>(), u3:1, u8:23);
        q := q;
        q
    }"#;
    let checked = check_module(&parse_module(source).unwrap()).unwrap();
    let CheckedStmtKind::Reg { reset, .. } = &checked.blocks()[0].statements[0].kind else {
        panic!("expected q register");
    };
    assert_eq!(
        reset.as_ref().unwrap(),
        &IrValue::parse_typed("[bits[8]:0, bits[8]:23]").unwrap()
    );
    let bad_reset = source.replace("u3:1", "u3:2");
    assert!(check_module(&parse_module(&bad_reset).unwrap()).is_err());
    assert_expr_rejected_by_both(
        "x: u8",
        "u1",
        "let widths = update([u32:1], u1:1, u32:2); x[0+:uN[widths[0]]]",
    );
    // This constant-input call occurs in an ordinary runtime expression.
    assert_expr_matches_dslx(
        "",
        "u8[2]",
        "update([u8:1, u8:2], u2:2, u8:9)",
        [(
            vec![],
            IrValue::parse_typed("[bits[8]:1, bits[8]:2]").unwrap(),
        )],
    );
}

#[test]
fn declared_update_extern_keeps_its_signature() {
    let source = "extern fn update(x: u8) -> u1; block b(clk, x: u8) -> u1 { update(x) }";
    check_module(&parse_module(source).unwrap()).unwrap();
}

#[test]
fn tuple_indices_update_nested_arrays_without_wrapping_wide_indices()
-> Result<(), Box<dyn std::error::Error>> {
    let original = "[[bits[8]:1, bits[8]:2], [bits[8]:3, bits[8]:4]]";
    let changed = "[[bits[8]:1, bits[8]:2], [bits[8]:9, bits[8]:4]]";
    assert_expr_matches_dslx(
        "x: u8[2][2], row: u1, col: uN[96], value: u8",
        "u8[2][2]",
        "update(x, (row, col), value)",
        [
            ("bits[96]:0", changed),
            ("bits[96]:2", original),
            ("bits[96]:0x1_0000_0000_0000_0000", original),
        ]
        .into_iter()
        .map(|(index, result)| {
            Ok((
                [original, "bits[1]:1", index, "bits[8]:9"]
                    .into_iter()
                    .map(IrValue::parse_typed)
                    .collect::<Result<Vec<_>, _>>()?,
                IrValue::parse_typed(result)?,
            ))
        })
        .collect::<Result<Vec<_>, xlsynth_pir::ValueError>>()?,
    );
    Ok(())
}

#[test]
fn array_builtin_expansion_accounts_for_every_projected_type() -> Result<(), String> {
    for (builtin, count, result, body) in [
        ("array_rev", 220000, "Rows", "array_rev(x)"),
        ("zip", 65536, "(Row, Row)[65536]", "zip(x, x)"),
    ] {
        let declarations = format!(
            r#"
struct Row {{ a: bool, b: bool, c: bool }}
type Rows = Row[{count}];
fn identity(x: Rows) -> Rows {{ x }}
"#
        );
        check_module(&parse_module(&declarations)?)?;
        let source = format!("{declarations} fn expanded(x: Rows) -> {result} {{ {body} }}");
        assert_eq!(
            check_module(&parse_module(&source)?).unwrap_err(),
            format!(
                "fn 'expanded': result: {builtin} exceeds the function expansion limit of 1048576"
            )
        );
    }
    Ok(())
}

#[test]
fn array_rev_zip_and_array_size_preserve_element_types() -> Result<(), Box<dyn std::error::Error>> {
    assert_expr_matches_dslx(
        "x: u8[3], y: s4[3]",
        "(u8[3], (u8, s4)[3], u32)",
        "(array_rev(x), zip(x, y), array_size(y))",
        [(
            vec![
                IrValue::parse_typed("[bits[8]:2, bits[8]:4, bits[8]:8]")?,
                IrValue::parse_typed("[bits[4]:-1, bits[4]:-2, bits[4]:-3]")?,
            ],
            IrValue::parse_typed(
                "([bits[8]:8, bits[8]:4, bits[8]:2], [(bits[8]:2, bits[4]:-1), (bits[8]:4, bits[4]:-2), (bits[8]:8, bits[4]:-3)], bits[32]:3)",
            )?,
        )],
    );
    Ok(())
}

#[test]
fn array_slice_uses_witness_length_and_repeats_the_last_element()
-> Result<(), Box<dyn std::error::Error>> {
    let input = IrValue::parse_typed("[bits[8]:1, bits[8]:2]")?;
    let in_bounds = IrValue::parse_typed("[bits[8]:1, bits[8]:2, bits[8]:2]")?;
    let clamped = IrValue::parse_typed("[bits[8]:2, bits[8]:2, bits[8]:2]")?;
    assert_expr_matches_dslx(
        "x: u8[2], start: uN[96]",
        "u8[3]",
        "array_slice(x, start, [0, 0, 0])",
        [
            (
                vec![input.clone(), IrValue::parse_typed("bits[96]:0")?],
                in_bounds,
            ),
            (
                vec![
                    input,
                    IrValue::parse_typed("bits[96]:0x1_0000_0000_0000_0000")?,
                ],
                clamped,
            ),
        ],
    );
    Ok(())
}

#[test]
fn array_slice_infers_a_shared_literal_element_type() -> Result<(), Box<dyn std::error::Error>> {
    // The bundled compiler typechecks the unsized source literals but lowers
    // them at their minimum widths. Give the reference source explicit types
    // so the comparison uses the common element type.
    for (params, result, body, reference, args, expected) in [
        (
            "a: u8[2]",
            "u8[2]",
            "array_slice([0, 0], u2:1, a)",
            "array_slice([u8:0, u8:0], u2:1, a)",
            vec![IrValue::parse_typed("[bits[8]:19, bits[8]:31]")?],
            "[bits[8]:0, bits[8]:0]",
        ),
        (
            "a: u8[3]",
            "u8[3]",
            "array_slice({ let x = 2; [1, x] }, u2:0, a)",
            "array_slice([u8:1, u8:2], u2:0, a)",
            vec![IrValue::parse_typed(
                "[bits[8]:19, bits[8]:31, bits[8]:43]",
            )?],
            "[bits[8]:1, bits[8]:2, bits[8]:2]",
        ),
        (
            "",
            "u3[3]",
            "array_slice([1, 2], u2:0, [0, 7, 0])",
            "array_slice([u3:1, u3:2], u2:0, [0, 7, 0])",
            vec![],
            "[bits[3]:1, bits[3]:2, bits[3]:2]",
        ),
    ] {
        let evaluator = ExpressionEvaluator::compile_block(
            &bx_source(params, result, body),
            &ImportOptions::default(),
            compile_dslx(params, result, reference),
        )?;
        assert_eq!(evaluator.compare(&args)?, IrValue::parse_typed(expected)?);
    }
    Ok(())
}

#[test]
fn array_slice_rejects_explicit_element_mismatches_and_bare_empty_arrays() {
    assert_expr_rejected_by_both("a: u8[2]", "u8[2]", "array_slice([u4:0, 0], u2:1, a)");
    assert_expr_rejected_by_both("a: u8[2]", "u8[0]", "array_slice(a, u2:1, [])");
}
