// SPDX-License-Identifier: Apache-2.0

//! Check which module declarations displace builtins at each BX call site.

use xlsynth_bx::{check_module, parse_module};

#[test]
fn map_and_its_callback_resolve_independently_in_the_same_block() -> Result<(), String> {
    // Both bodies use builtin map. Only the block can see the later rev,
    // whose wider result distinguishes it from the builtin callback.
    let function = "fn flip(xs: u8[2]) -> u8[2] { map(xs, rev) }";
    let block = "block sample(clk, xs: u8[2]) -> u16[2] { map(flip(xs), rev) }";
    let alias = "type map = u8;";
    let callback = "fn rev(x: u8) -> u16 { x as u16 }";
    let source = format!("{function}\n{block}\n{alias}\n{callback}");
    check_module(&parse_module(&source)?)?;

    let strict = "#![require_define_before_use]";
    assert_eq!(
        check_module(&parse_module(&format!("{strict}\n{source}"))?).unwrap_err(),
        "in 'sample': 'rev' is declared later in the module",
    );
    check_module(&parse_module(&format!(
        "{strict}\n{function}\n{callback}\n{block}\n{alias}"
    ))?)?;

    let shadowed = format!("{function}\n{alias}\n{block}\n{callback}");
    assert_eq!(
        check_module(&parse_module(&shadowed)?).unwrap_err(),
        "block 'sample': result: type alias 'map' cannot be called as a function",
    );
    Ok(())
}

#[test]
fn nonrecursive_type_definitions_see_the_previous_binding() -> Result<(), String> {
    for source in [
        "type array_size = uN[array_size([u8:1, u8:2])];",
        "struct array_size { xs: u8[array_size([u8:1, u8:2])] }",
        "enum array_size: u32 { A = array_size([u8:1, u8:2]) }",
    ] {
        check_module(&parse_module(source)?)?;
    }
    Ok(())
}

#[test]
fn later_zero_does_not_suppress_inference_in_an_earlier_function() -> Result<(), String> {
    // Only the selected arm tells us that x is eight bits wide.
    let source = r#"
type Flag = bool;
fn use8(x: u8) -> () { () }
fn probe() -> u32 {
    let x = 1;
    let _ = const if zero!<Flag>() { () } else { use8(x) };
    (!x) as u32
}
fn zero!() -> u8 { u8:7 }
const_assert!(probe() == u32:254);
"#;
    check_module(&parse_module(source)?)?;
    Ok(())
}

#[test]
fn a_forward_field_can_delay_a_concrete_record_binding() -> Result<(), String> {
    let source = r#"
struct rev { data: Word }
fn flip(x: u8) -> u8 { rev(x) }
fn each(xs: u8[2]) -> u8[2] { map(xs, rev) }
const W = u32:8;
struct Word { data: uN[W] }
"#;
    check_module(&parse_module(source)?)?;
    let after = format!("{source}\nfn late(x: u8) -> u8 {{ rev(x) }}");
    assert_eq!(
        check_module(&parse_module(&after)?).unwrap_err(),
        "fn 'late': result: struct 'rev' cannot be called as a function"
    );
    Ok(())
}

#[test]
fn a_function_without_a_source_position_enters_scope_after_its_signature() -> Result<(), String> {
    let source = r#"
fn flip(x: u8) -> u8 { rev(x) }
fn each(xs: u8[2]) -> u8[2] { map(xs, rev) }
fn rev(x: u8) -> u16 { x as u16 }
fn late(x: u8) -> u16 { rev(x) }
"#;
    let mut module = parse_module(source)?;
    // Missing positions are scheduled last, in the order in the AST.
    module.declaration_order.truncate(2);
    check_module(&module)?;
    Ok(())
}

#[test]
fn a_signature_cannot_call_its_own_unfinished_template() -> Result<(), String> {
    let source = r#"
fn width() -> u32 { u32:8 }
fn f<F: fn() -> u32>(x: uN[f<width>()]) -> u32 { F() }
"#;
    let mut module = parse_module(source)?;
    assert_eq!(
        check_module(&module).unwrap_err(),
        "fn 'f': function 'f' is declared later in the module"
    );
    // Non-strict AST clients can omit a declaration's position. They still
    // must not see a template until its signature has been checked.
    module.declaration_order.retain(|name| name != "f");
    assert_eq!(
        check_module(&module).unwrap_err(),
        "fn 'f': 'f' is not a function with callable parameters"
    );
    Ok(())
}

#[test]
fn a_type_hiding_a_builtin_is_not_an_untyped_constant() -> Result<(), String> {
    let source = r#"
type array_size = u32;
fn f() -> u32 {
    let xs = [u8:1];
    const N = array_size(xs);
    N
}
"#;
    assert_eq!(
        check_module(&parse_module(source)?).unwrap_err(),
        "fn 'f': result: const 'N': type alias 'array_size' cannot be called as a function"
    );
    Ok(())
}
