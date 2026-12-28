// SPDX-License-Identifier: Apache-2.0

//! BX requires explicit constants when a compile-time operand captures a value.

use xlsynth_bx::{check_module, parse_module};

#[test]
fn compile_time_operands_require_const_bindings_by_default() -> Result<(), String> {
    for body in [
        "type Row = u8[N]; (Row:[x, ...])[0]",
        "let y: uN[N + 1] = 0; y as u8",
        "x[0+:uN[N]] as u8",
        "let s = Word<N> { v: 0 }; s.v as u8",
        "const W = N + 1; W as u8",
        "const_assert!(N == 3); x",
        "const if N == 3 { x } else { !x }",
        "const match N { 3 => x, _ => !x }",
    ] {
        let source = format!(
            "struct Word<N: u32> {{ v: uN[N] }} fn f(x: u8) -> u8 {{ let N = u32:3; {body} }}"
        );
        assert_eq!(
            check_module(&parse_module(&source)?).unwrap_err(),
            "fn 'f': compile-time expression captures let binding 'N'; use a const binding or #[allow(local_let_as_const)]",
            "{source}"
        );
        for allowed in [
            source.replace("let N", "const N"),
            source.replace("fn f", "#[allow(local_let_as_const)] fn f"),
        ] {
            check_module(&parse_module(&allowed)?).map_err(|e| format!("{allowed}: {e}"))?;
        }
    }
    Ok(())
}

#[test]
fn allowance_does_not_enable_module_level_let() {
    assert!(parse_module("#[allow(local_let_as_const)] let N = u32:3;").is_err());
}

#[test]
fn allowance_is_lexical_and_still_requires_constant_values() -> Result<(), String> {
    let source = r#"
#[allow(local_let_as_const)]
fn allowed<N: u32>() -> u32 {
    let n = N + 1;
    const K = n;
    K
}
fn strict() -> u32 {
    let K = allowed<2>();
    const_assert!(K == 3);
    K
}
"#;
    assert_eq!(
        check_module(&parse_module(source)?).unwrap_err(),
        "fn 'strict': compile-time expression captures let binding 'K'; use a const binding or #[allow(local_let_as_const)]"
    );
    check_module(&parse_module(&source.replace("let K", "const K"))?)?;
    for body in [
        "const N = n; N",
        "const_assert!(n == 3); n",
        "type Row = u8[n]; n",
        "const if n == 3 { n } else { !n }",
        "const match n { 3 => n, _ => !n }",
    ] {
        let runtime =
            format!("#[allow(local_let_as_const)] fn f(x: u32) -> u32 {{ let n = x; {body} }}");
        assert!(check_module(&parse_module(&runtime)?).is_err(), "{runtime}");
    }
    Ok(())
}

#[test]
fn lexical_bindings_are_checked_before_folding_and_restored_after_shadowing() -> Result<(), String>
{
    let source = r#"
fn f(xs: u8[3]) -> u8 {
    let values = xs;
    let (N, _) = (u32:3, false);
    let x = {
        const N = array_size(values);
        type Row = u8[N];
        let row: Row = values;
        row[0]
    };
    const_assert!({ let N = u32:3; N == 3 });
    const if array_size(values) == 3 { x } else { !x }
}
"#;
    check_module(&parse_module(source)?)?;
    let invalid = source.replace("array_size(values) == 3", "N == 3");
    assert_eq!(
        check_module(&parse_module(&invalid)?).unwrap_err(),
        "fn 'f': compile-time expression captures let binding 'N'; use a const binding or #[allow(local_let_as_const)]"
    );
    Ok(())
}

#[test]
fn blocks_must_opt_in_even_when_a_let_has_a_literal_initializer() -> Result<(), String> {
    let block = r#"block b(x: u8) -> u8 {
        let enabled = true;
        const_assert!(enabled);
        const if enabled { x } else { !x }
    }"#;
    assert_eq!(
        check_module(&parse_module(block)?).unwrap_err(),
        "block 'b': compile-time expression captures let binding 'enabled'; use a const binding or #[allow(local_let_as_const)]"
    );
    let allowed = format!("#[allow(combinational_block, local_let_as_const)] {block}");
    assert!(
        check_module(&parse_module(&allowed)?)?
            .warnings()
            .is_empty()
    );
    Ok(())
}

#[test]
fn only_the_array_size_builtin_can_observe_a_let_without_reading_it() -> Result<(), String> {
    let caller = "fn f() -> u32 { let xs = u32[2]:[1, 2]; const N = array_size(xs); N }";
    let other = "fn array_size(xs: u32[2]) -> u32 { xs[0] }";
    check_module(&parse_module(&format!("{caller} {other}"))?)?;
    check_module(&parse_module(
        &caller.replace("array_size(", "array_size<>("),
    )?)?;
    let projection = r#"
fn first_row_size(input: u8[2][3]) -> u32 {
    let rows = input;
    const N = array_size(rows[0]);
    N
}
"#;
    check_module(&parse_module(projection)?)?;
    let indexed = projection
        .replace("const N", "let i = u32:0; const N")
        .replace("rows[0]", "rows[i]");
    assert_eq!(
        check_module(&parse_module(&indexed)?).unwrap_err(),
        "fn 'first_row_size': compile-time expression captures let binding 'i'; use a const binding or #[allow(local_let_as_const)]"
    );
    let signature = r#"
block b(clk) -> u8[({
    let xs = u32[2]:[1, 2];
    const if array_size(xs) == 2 { u32:2 } else { u32:1 }
})] {
    [u8:0, u8:0]
}
"#;
    check_module(&parse_module(&format!("{signature} {other}"))?)?;
    assert_eq!(
        check_module(&parse_module(&format!("{other} {caller}"))?).unwrap_err(),
        "fn 'f': compile-time expression captures let binding 'xs'; use a const binding or #[allow(local_let_as_const)]"
    );
    let range = "fn f() -> u32 { let n = u32:3; const N = array_size(u32:0..n); N }";
    assert_eq!(
        check_module(&parse_module(range)?).unwrap_err(),
        "fn 'f': compile-time expression captures let binding 'n'; use a const binding or #[allow(local_let_as_const)]"
    );
    Ok(())
}

#[test]
fn array_size_is_visible_until_a_callable_enters_scope() -> Result<(), String> {
    let dimension = "({ let a = [u8:1]; const if array_size(a) == 1 { u32:1 } else { u32:2 } })";
    for source in [
        format!("fn array_size(xs: u8[{dimension}]) -> u32 {{ u32:9 }}"),
        format!("extern fn array_size(xs: u8[{dimension}]) -> u32;"),
        format!("fn f<array_size: fn(u8[{dimension}]) -> u32>() -> u32 {{ u32:1 }}"),
        format!(
            "fn f<T: type = u8[{dimension}], array_size: fn(u8[1]) -> u32>() -> u32 {{ bit_count<T>() }}"
        ),
    ] {
        check_module(&parse_module(&source)?)?;
    }
    let callback = r#"fn f<array_size: fn(u8[1]) -> u32>() -> u32 {
        let xs = [u8:4];
        const N = array_size(xs);
        N
    }"#;
    assert_eq!(
        check_module(&parse_module(callback)?).unwrap_err(),
        "fn 'f': compile-time expression captures let binding 'xs'; use a const binding or #[allow(local_let_as_const)]"
    );
    let block = r#"block b(xs: u8[3]) -> u32 {
        let a = xs;
        const if array_size(a) == 3 { u32:3 } else { u32:4 }
    }"#;
    check_module(&parse_module(&format!("{block} type array_size = u32;"))?)?;
    assert_eq!(
        check_module(&parse_module(&format!(
            "{block} fn array_size(xs: u8[3]) -> u32 {{ u32:4 }}"
        ))?)
        .unwrap_err(),
        "block 'b': compile-time expression captures let binding 'a'; use a const binding or #[allow(local_let_as_const)]"
    );
    Ok(())
}

#[test]
fn methods_can_opt_in_without_granting_the_allowance_to_their_callers() -> Result<(), String> {
    let source = r#"
struct Word { value: u8 }
impl Word {
    #[allow(local_let_as_const)]
    fn low(self) -> u4 {
        let n = u32:4;
        self.value as uN[n]
    }
}
fn caller(w: Word) -> u4 { w.low() }
"#;
    check_module(&parse_module(source)?)?;
    let invalid = source.replace("w.low()", "let n = u32:4; w.low() as uN[n]");
    assert_eq!(
        check_module(&parse_module(&invalid)?).unwrap_err(),
        "fn 'caller': compile-time expression captures let binding 'n'; use a const binding or #[allow(local_let_as_const)]"
    );
    Ok(())
}
