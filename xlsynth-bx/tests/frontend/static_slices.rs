// SPDX-License-Identifier: Apache-2.0

//! Check the declaration-local DSLX compatibility rule and compare the
//! selected bits in lowered BX hardware with the DSLX frontend.

use std::error::Error;

use super::directed_expr_eval::compile_dslx;
use super::expr_eval::{ExpressionEvaluator, bx_source};
use super::support::search_paths;
use xlsynth_bx::{ImportOptions, check_module, check_source_with_options, parse_module};
use xlsynth_pir::{IrValue, ir::NodePayload};

#[test]
fn static_slices_need_permission_on_the_containing_declaration() -> Result<(), String> {
    let source = r#"
#[allow(static_slices)]
fn high(x: u8) -> u4 { x[-4:] }
#[allow(combinational_block)]
block sample(x: u8) -> u2 { high(x)[:2] }
"#;
    assert_eq!(
        check_module(&parse_module(source)?).unwrap_err(),
        "block 'sample': static slices require #[allow(static_slices)]; prefer a width slice such as x[start+:u8]"
    );
    check_module(&parse_module(&source.replace("[:2]", "[0+:u2]"))?)?;
    let unused = "fn low<N: u32>(x: uN[N]) -> u1 { x[0:1] }";
    assert_eq!(
        check_module(&parse_module(unused)?).unwrap_err(),
        "fn 'low': static slices require #[allow(static_slices)]; prefer a width slice such as x[start+:u8]"
    );
    Ok(())
}

#[test]
fn static_slices_in_discarded_annotations_still_need_permission() -> Result<(), String> {
    let body = "fn f(x:u8)->u8 { u8:(uN[x[1:2]]:42) }";
    let allowed = format!("#[allow(static_slices)] {}", body.replace("fn f", "fn g"));
    check_module(&parse_module(&allowed)?)?;
    assert_eq!(
        parse_module(&format!("{allowed}\n{body}")).unwrap_err(),
        "2:28: static slices in discarded literal types require #[allow(static_slices)]; prefer a width slice"
    );
    Ok(())
}

#[test]
fn static_slice_bounds_can_have_names_that_look_like_bit_widths() -> Result<(), String> {
    check_module(&parse_module(
        r#"
#[allow(static_slices)]
fn halves(x: u8) -> (u4, u4, u4, u4) {
    const s0 = s32:4;
    const u65 = s32:0;
    (x[s0:], x[u65:4], x[(0):[s32:4][0]], x[(s32:0):[s32:4][0]])
}
"#,
    )?)?;
    Ok(())
}

#[test]
fn static_slices_match_dslx_for_omitted_negative_and_clipped_bounds() -> Result<(), Box<dyn Error>>
{
    let params = "x: u32";
    let result = "(u22, u5, u8, u8, u32, u2, u4, uN[0])";
    let body = r#"(
        x[0:22], x[-5:], x[:-24], x[-13:-5], x[:],
        x[30:40], x[-40:8][4:], x[12:8],
    )"#;
    let bx = format!(
        "#[allow(static_slices)]\n{}",
        bx_source(params, result, body)
    );
    let evaluator = ExpressionEvaluator::compile_block(
        &bx,
        &ImportOptions::default(),
        compile_dslx(params, result, body),
    )?;
    assert!(evaluator.bx.function.nodes.iter().any(|node| matches!(
        node.payload,
        NodePayload::BitSlice {
            start: 27,
            width: 5,
            ..
        }
    )));
    assert_eq!(
        evaluator.compare(&[IrValue::u32(0xd3bc_719e)])?,
        IrValue::parse_typed(
            "(bits[22]:0x3c719e, bits[5]:26, bits[8]:0x9e, bits[8]:0x77, bits[32]:0xd3bc719e, bits[2]:3, bits[4]:9, bits[0]:0)"
        )?
    );
    Ok(())
}

#[test]
fn static_slice_bounds_specialize_and_fold_in_constant_expressions() -> Result<(), Box<dyn Error>> {
    let source = r#"
#[allow(static_slices)]
fn high<N: u32>(x: uN[N]) -> u4 {
    const START = (N as s32) - 4;
    x[START:]
}
#[allow(static_slices)]
fn middle(x: u8) -> u3 {
    const start = s32:1;
    x[start:4]
}
#[allow(static_slices)]
const FIELDS = (
    high(u8:0xad), high(uN[68]:0xb_0000_0000_0000_0000), middle(u8:0xce),
    (u8:0xad)[sN[96]:-0x8000_0000_0000_0000:sN[96]:4],
);
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed("(bits[4]:10, bits[4]:11, bits[3]:7, bits[4]:13)")?
    );
    Ok(())
}

#[test]
fn inferred_slice_bounds_keep_their_initialized_values() -> Result<(), Box<dyn Error>> {
    let source = r#"
#[allow(static_slices, local_let_as_const)]
fn fields(x: u8) -> (u3, uN[0], u8, u7, u5, u6, u6, uN[0]) {
    let START = 4;
    let END = 0x8;
    let N = 5;
    (x[START:s2:-1], x[END:s4:-1], x[s4:0:END], x[0x8:s4:-1],
     x[-N:], x[N + N:], x[-3:s2:-1], x[0:sN[0]:0])
}
const RESULT = fields(u8:0xad);
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed(
            "(bits[3]:2, bits[0]:0, bits[8]:0xad, bits[7]:0x2d, bits[5]:21, bits[6]:43, bits[6]:22, bits[0]:0)"
        )?
    );
    Ok(())
}

#[test]
fn static_bounds_use_the_selected_operands_storage_width() -> Result<(), Box<dyn Error>> {
    let source = r#"
type Bound = s8;
#[allow(static_slices, local_let_as_const)]
fn fields(x: u16) -> (u12, u12, u12, u16, u2, u14) {
    let a = 4;
    (x[if true { -a } else { 0 }:],
     x[match true { true => -a, _ => s32:0 }:],
     x[-a:], x[a + a:],
     x[s8:0:if true { const B: Bound = -3; !B } else { s8:4 }],
     x[if true { let b = 5; !b } else { s8:4 }:])
}
const RESULT = fields(u16:0x1234);
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed(
            "(bits[12]:0x123, bits[12]:0x123, bits[12]:0x123, bits[16]:0x1234, bits[2]:0, bits[14]:0x48d)"
        )?
    );
    Ok(())
}

#[test]
fn static_slice_colons_distinguish_imported_constants_from_literal_types()
-> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    std::fs::write(
        dir.path().join("fields.bx"),
        r#"
pub const START = s32:4;
pub const OFFSETS = [s8:4];
pub type Bound = s8;
pub type Index = u32;
#[allow(static_slices)]
pub fn high(x: u8) -> u4 { x[START:] }
"#,
    )?;
    let source = r#"
use fields;
use fields::START;
fn high(x: u8) -> u4 { fields::high(x) }
fn first(xs: u8[2]) -> u8 { xs[fields::Index:0] }
#[allow(static_slices)]
fn slices(x: u8) -> (u4, u4, u4, u4) {
    (x[fields::START:8], x[START:], x[fields::OFFSETS[0]:8], x[fields::Bound:4:])
}
"#;
    check_source_with_options(source, &search_paths(&[dir.path()]))?;
    Ok(())
}

#[test]
fn static_slice_permission_does_not_relax_const_binding_rules() -> Result<(), String> {
    let source = "#[allow(static_slices)] fn f(x: u8) -> u4 { let start = s32:4; x[start:] }";
    assert_eq!(
        check_module(&parse_module(source)?).unwrap_err(),
        "fn 'f': compile-time expression captures let binding 'start'; use a const binding or #[allow(local_let_as_const)]"
    );
    check_module(&parse_module(
        &source.replace("static_slices", "static_slices, local_let_as_const"),
    )?)?;
    Ok(())
}

#[test]
fn static_slices_require_unsigned_bits_and_compatible_constant_bounds() -> Result<(), String> {
    let runtime = "static slice bounds must be compile-time constants";
    let overflow = "static slice bounds must fit in a signed 64-bit integer";
    for (params, body, error) in [
        (
            "x: s8",
            "x[:4]",
            "static slice requires an unsigned bit value, got s8",
        ),
        (
            "x: u8[2]",
            "x[:1]",
            "static slice requires an unsigned bit value, got u8[2]",
        ),
        (
            "x: u8",
            "x[u32:4:]",
            "static slice bounds must be signed integers, got u32",
        ),
        ("x: u8", "x[s8:0:s16:4]", "expected s8, got s16"),
        (
            "x: u8",
            "x[2147483648:s64:-4]",
            "preceding integer literals require 33 signed bits, got s32",
        ),
        ("x: u8", "x[sN[96]:-0x8000_0000_0000_0001:]", overflow),
        ("x: u8", "x[:sN[96]:0x8000_0000_0000_0000]", overflow),
        ("x: u8, i: s32", "x[i:]", runtime),
        ("x: u8, i: s32", "x[:i]", runtime),
    ] {
        let source = format!("#[allow(static_slices)] fn f({params}) -> u4 {{ {body} }}");
        assert_eq!(
            check_module(&parse_module(&source)?).unwrap_err(),
            format!("fn 'f': result: {error}"),
            "{source}"
        );
    }
    Ok(())
}
