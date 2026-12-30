// SPDX-License-Identifier: Apache-2.0

//! Exercise stage contracts through the same lowering path as BX compilation.

use crate::{ResetBehavior, check_module, empty_package, lower_module, parse_module};

fn check_ir(source: &str) -> Result<(), String> {
    check_ir_with_reset(source, ResetBehavior::default())
}

fn check_ir_with_reset(source: &str, reset: ResetBehavior) -> Result<(), String> {
    let checked = check_module(&parse_module(source)?)?;
    lower_module(&checked, empty_package("timing"), reset)?;
    Ok(())
}

#[test]
fn accepts_aligned_operands_and_constants() -> Result<(), String> {
    let source = "block add(x: u32 @2, y: u32 @2) -> u32 @2 { x + y + u32:1 }";
    check_ir(source)?;
    Ok(())
}

#[test]
fn rejects_the_wrong_output_cycle() -> Result<(), String> {
    let source = "block add(x: u32 @0) -> u32 @1 { x + u32:1 }";
    check_module(&parse_module(source)?)?;
    assert_eq!(
        check_ir(source).unwrap_err(),
        "block 'add': expected cycle 1, got cycle 0"
    );
    Ok(())
}

#[test]
fn unannotated_inputs_default_to_zero() -> Result<(), String> {
    let source = "block passthrough(x: u32) -> u32 @1 { x }";
    check_module(&parse_module(source)?)?;
    check_ir(&source.replace("@1", "@0"))?;
    assert_eq!(
        check_ir(source).unwrap_err(),
        "block 'passthrough': expected cycle 1, got cycle 0"
    );
    Ok(())
}

#[test]
fn checks_mismatched_operands_even_when_the_result_is_unused() -> Result<(), String> {
    let used = "block add(x: u32 @0, y: u32 @1) -> u32 @0 { x + y }";
    let unused = r#"block add(x: u32 @0, y: u32 @1) -> u32 @0 {
    let unused = x + y;
    x
}"#;
    for source in [used, unused] {
        assert_eq!(
            check_ir(source).unwrap_err(),
            "block 'add': add combines cycle 0 with cycle 1"
        );
    }
    Ok(())
}

#[test]
fn unsupported_operations_fail_even_when_the_result_is_unused() {
    let source = "block b(x: u8[2], y: u8) -> u8 @0 { let unused = x[u1:0]; y }";
    assert_eq!(
        check_ir(source).unwrap_err(),
        "block 'b': unsupported timing operation 'array_index'"
    );
}

#[test]
fn constant_output_can_satisfy_any_cycle() -> Result<(), String> {
    // Returning 42 does not require seven registers: it is always available.
    let source = "block constant() -> u32 @7 { u32:42 }";
    check_ir(source)?;
    Ok(())
}

#[test]
fn checks_an_ordinary_register() -> Result<(), String> {
    let source = "block delay(clk, x: u32 @0) -> u32 @1 { reg q: u32; q := x; q }";
    check_ir(source)?;
    Ok(())
}

#[test]
fn checks_a_register_after_its_input_expression() -> Result<(), String> {
    let source = "block sum(clk, x: u32 @0, y: u32 @0) -> u32 @1 { reg q: u32; q := x + y; q }";
    check_ir(source)?;
    Ok(())
}

#[test]
fn checks_a_two_register_pipeline() -> Result<(), String> {
    let source = r#"block delay(clk, x: u32 @0) -> u32 @2 {
    reg a: u32;
    reg b: u32;
    a := x;
    b := a;
    b
}"#;
    check_ir(source)?;

    let wrong_cycle = source.replace("-> u32 @2", "-> u32 @1");
    assert_eq!(
        check_ir(&wrong_cycle).unwrap_err(),
        "block 'delay': expected cycle 1, got cycle 2"
    );
    Ok(())
}

#[test]
fn enabled_register_requires_aligned_data_and_enable() -> Result<(), String> {
    let source = r#"block capture(clk, en: bool @2, x: u32 @2) -> u32 @3 {
    reg q: u32;
    if en { q := x; }
    q
}"#;
    check_ir(source)?;

    let wrong_enable = source.replace("en: bool @2", "en: bool @1");
    assert_eq!(
        check_ir(&wrong_enable).unwrap_err(),
        "block 'capture': write to 'q' has guard at cycle 1 and data at cycle 2"
    );
    Ok(())
}

#[test]
fn a_register_needs_a_stage_even_if_unused() {
    for output in ["x", "q"] {
        let source = format!("block b(clk, x: u8) -> u8 @0 {{ reg q: u8; q := u8:7; {output} }}");
        assert_eq!(
            check_ir(&source).unwrap_err(),
            "block 'b': cannot infer capture cycle for register 'q'"
        );
    }
}

#[test]
fn enabled_constant_uses_the_enables_cycle() -> Result<(), String> {
    let source =
        "block capture(clk, en: bool @2) -> u32 @3 { reg q: u32; if en { q := u32:7; } q }";
    check_ir(source)?;
    Ok(())
}

#[test]
fn reset_does_not_change_the_capture_stage() -> Result<(), String> {
    let source = r#"block capture(clk, en: bool @2, x: u32 @2) -> u32 @3 {
    reg q: u32 = u32:0;
    if en { q := x; }
    q
}"#;
    check_ir(source)?;

    let wrong_enable = source.replace("en: bool @2", "en: bool @1");
    assert_eq!(
        check_ir(&wrong_enable).unwrap_err(),
        "block 'capture': write to 'q' has guard at cycle 1 and data at cycle 2"
    );
    Ok(())
}

#[test]
fn active_low_reset_does_not_change_the_capture_stage() -> Result<(), String> {
    let source = "block delay(clk, x: u32 @0) -> u32 @1 { reg q: u32 = u32:0; q := x; q }";
    for asynchronous in [false, true] {
        let reset = ResetBehavior {
            asynchronous,
            active_low: true,
        };
        check_ir_with_reset(source, reset)?;
    }
    Ok(())
}

#[test]
fn active_low_reset_is_not_timed_data() -> Result<(), String> {
    let source = r#"#![allow(block_reset_signal)]
block reset_value(clk, rst) -> bool @0 { rst }"#;
    let reset = ResetBehavior {
        active_low: true,
        ..ResetBehavior::default()
    };
    assert!(check_ir_with_reset(source, reset).is_err());
    Ok(())
}

#[test]
fn nested_enables_must_align() -> Result<(), String> {
    let source = r#"block capture(clk, en: bool @2, ready: bool @2, x: u32 @2) -> u32 @3 {
    reg q: u32;
    if en {
        if ready { q := x; }
    }
    q
}"#;
    check_ir(source)?;

    let wrong_guard = source.replace("ready: bool @2", "ready: bool @1");
    assert!(check_ir(&wrong_guard).is_err());
    Ok(())
}

#[test]
fn register_feedback_is_unsupported() -> Result<(), String> {
    let source = "block sum(clk, x: u32 @0) -> u32 @1 { reg q: u32; q := q + x; q }";
    assert!(check_ir(source).is_err());
    Ok(())
}

#[test]
fn checks_a_register_even_when_nobody_uses_its_value() -> Result<(), String> {
    // The output x is fine, but the unused register would overflow the cycle
    // numbering. Its read still has to be checked.
    let source = format!(
        "block delay(clk, x: u32 @{0}) -> u32 @{0} {{ reg q: u32; q := x; x }}",
        u64::MAX
    );
    check_module(&parse_module(&source)?)?;
    assert_eq!(
        check_ir(&source).unwrap_err(),
        "block 'delay': cycle offset overflow at 'q'"
    );
    Ok(())
}

#[test]
fn fixed_output_stage_also_checks_match_arms() -> Result<(), String> {
    check_ir(
        r#"
block route(op: bool, data: u8) -> u8 @0 {
    match op { true => data, false => !data }
}
"#,
    )
}
