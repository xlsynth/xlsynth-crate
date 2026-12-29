// SPDX-License-Identifier: Apache-2.0

//! BX requires explicit constants when a compile-time operand captures a value.

use xlsynth_bx::{check_module, parse_module, parse_module_with_locations};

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

const OPEN_TYPE: &str = "const 'C': constant requires a type annotation or an initializer with a concrete type at its declaration";

#[test]
fn constants_need_an_independently_concrete_result_type() -> Result<(), String> {
    for initializer in [
        "0xff",
        "-3",
        "1 + 2",
        "1 & 0",
        "if true { 1 } else { 2 }",
        "(true, 1)",
        "[(1, true), (2, false)]",
        "const if true { 1 } else { u8:0 }",
        "{ let n = 0xff; n }",
        "fold([1, 2], zero!(), |a, x| a + x)",
    ] {
        let decl = format!("const C = {initializer};");
        assert_eq!(
            check_module(&parse_module(&decl)?).unwrap_err(),
            OPEN_TYPE,
            "{decl}"
        );
        let local = format!("fn f() {{ {decl} }}");
        assert_eq!(
            check_module(&parse_module(&local)?).unwrap_err(),
            format!("fn 'f': result: {OPEN_TYPE}"),
            "{local}"
        );
    }
    for decl in [
        "const C: s8 = 0xff;",
        "const C = u8:3 + 1;",
        "const C = (true, 1 < 2, 1 as u32);",
        "const C = [1, u8:2];",
        "const C = const if true { u8:1 } else { 0 };",
        "const SIZE = u32:2; const C = bool[SIZE]:[true, false];",
        "const C = (true, 1).0;",
    ] {
        for source in [decl.to_owned(), format!("fn f() {{ {decl} }}")] {
            check_module(&parse_module(&source)?).map_err(|e| format!("{source}: {e}"))?;
        }
    }
    Ok(())
}

#[test]
fn logical_constants_have_the_same_type_directly_and_in_nested_expressions() -> Result<(), String> {
    let body = r#"
const A = 1 && 1;
const B = 0 || 1;
const PAIR = (1 && 1, 0 || 1);
const SELECTED = const if true { 1 && 1 } else { u8:0 };
const_assert!(A && B && PAIR == (true, true) && SELECTED);
"#;
    for source in [body.to_owned(), format!("fn f() {{ {body} }}")] {
        check_module(&parse_module(&source)?).map_err(|e| format!("{source}: {e}"))?;
    }
    Ok(())
}

#[test]
fn later_uses_and_selector_retries_cannot_type_a_constant() -> Result<(), String> {
    for declaration in [
        "const C = raw;",
        "const C = (raw, true);",
        "const C = const if raw < 0 { u8:0 } else { u16:0 };",
        "const C: uN[if raw < 0 { u32:8 } else { u32:16 }] = 0;",
        "type A = uN[if raw < 0 { u32:8 } else { u32:16 }]; const C: A = { let _: u8 = A:0; 0 };",
    ] {
        let source = |body: &str| {
            format!("#[allow(local_let_as_const)] fn f() {{ let raw = 0xff; {body} }}")
        };
        let anchor = "let _: s8 = raw;";
        let early = source(&format!("{anchor} {declaration}"));
        check_module(&parse_module(&early)?).map_err(|e| format!("{early}: {e}"))?;
        let late = source(&format!("{declaration} {anchor}"));
        assert_eq!(
            check_module(&parse_module(&late)?).unwrap_err(),
            format!("fn 'f': result: {OPEN_TYPE}"),
            "{late}"
        );
    }
    let body = "fn f() -> s8 { const C = 0xff; C }";
    assert!(check_module(&parse_module(body)?).is_err());
    let dead = "fn f() -> bool { const if true { true } else { const C = 1; false } }";
    check_module(&parse_module(dead)?)?;
    Ok(())
}

#[test]
fn inactive_arms_cannot_type_constants_or_constrain_earlier_lets() -> Result<(), String> {
    // The signed use makes raw negative. Probing its minimum type (u8)
    // instead would select the arm that supplies a u16 constraint.
    let predicate = "{ let raw = 0xff; let _: s8 = raw; raw < 0 }";
    for selector in [
        format!("const if {predicate} {{ 1 }} else {{ u16:0 }}"),
        format!("const match {predicate} {{ true => 1, _ => u16:0 }}"),
    ] {
        let module = format!("const C = {selector};");
        assert_eq!(
            check_module(&parse_module(&module)?).unwrap_err(),
            OPEN_TYPE
        );
        let typed = selector.replace(" 1", " u16:1");
        let module = format!("const C = {typed}; const_assert!(C == u16:1);");
        check_module(&parse_module(&module)?).map_err(|e| format!("{module}: {e}"))?;
        let indirect = selector.replace("u16:0", "value + u16:0");
        let prefix = format!("let value = 1; let _ = {indirect};");
        for source in [
            format!("fn f() {{ const C = {selector}; }}"),
            format!("#[allow(local_let_as_const)] fn f() {{ {prefix} const C = value; }}"),
        ] {
            assert_eq!(
                check_module(&parse_module(&source)?).unwrap_err(),
                format!("fn 'f': result: {OPEN_TYPE}"),
                "{source}"
            );
        }
        let ordinary = format!("fn f() {{ {prefix} let _: s8 = value; }}");
        check_module(&parse_module(&ordinary)?).map_err(|e| format!("{ordinary}: {e}"))?;
    }
    Ok(())
}

#[test]
fn selectors_replay_established_binding_types() -> Result<(), String> {
    let module = r#"
fn pred() -> bool { true }
const A = const if pred() { u8:1 } else { u16:0 };
const B = const match pred() { true => u8:1, _ => u16:0 };
const_assert!(A == u8:1 && B == u8:1);
"#;
    check_module(&parse_module(module)?)?;
    for predicate in [
        "{ const FLAG = true; FLAG }",
        "{ let z = zero!(); let _: s8 = z; z == 0 }",
        "{ let raw = 0xff; let _: s8 = raw; raw < 0 }",
    ] {
        let source = format!(
            r#"
fn f() {{
    const A = const if {predicate} {{ u8:1 }} else {{ u16:0 }};
    const B = const match {predicate} {{ true => u8:1, _ => u16:0 }};
    const_assert!(A == u8:1 && B == u8:1);
}}
"#
        );
        check_module(&parse_module(&source)?).map_err(|e| format!("{source}: {e}"))?;
    }
    Ok(())
}

#[test]
fn selector_dependencies_use_the_same_refinements_as_the_body() -> Result<(), String> {
    let size = "({ let raw = 0xff; let _: s8 = raw; if raw < 0 { u32:8 } else { u32:16 } })";
    for (setup, predicate) in [
        (format!("type T = uN[{size}];"), "bit_count<T>() == 8"),
        (format!("let xs = u32:0..{size};"), "array_size(xs) == 8"),
    ] {
        let source = format!(
            r#"
#[allow(local_let_as_const)]
fn f() {{
    let value = 1;
    {setup}
    let _ = const if {predicate} {{ 0 }} else {{ value + u16:0 }};
    const C = value;
}}
"#
        );
        let error = check_module(&parse_module(&source)?).unwrap_err();
        assert!(error.ends_with(OPEN_TYPE), "{source}: {error}");
        check_module(&parse_module(&source.replace("const C =", "let _: s8 ="))?)?;
    }
    let slice = format!("fn f() {{ const C = (u16:0)[0+:uN[{size}]]; let _: u8 = C; }}");
    check_module(&parse_module(&slice)?)?;
    Ok(())
}

#[test]
fn copied_declarations_keep_their_own_type_evidence() -> Result<(), String> {
    // Binding b copies the selected arm. Its identical sibling is never typed.
    let arm = "{ const C: uN[raw as u32] = 0; b }";
    let selection = format!("const match (true, false) {{ (true, b) => {arm}, (_, b) => {arm} }}");
    let iteration =
        "unroll_for! (_, acc) in u32:0..u32:1 { { const C: uN[raw as u32] = 0; acc } }(true)";
    for (expr, context) in [
        (selection.as_str(), ""),
        (iteration, "unroll_for! iteration 0: "),
    ] {
        let prefix = "#[allow(local_let_as_const)] fn f() { let raw = 1;";
        let early = format!("{prefix} let _: s8 = raw; let _ = {expr}; }}");
        check_module(&parse_module(&early)?)?;
        let late = format!("{prefix} let _ = {expr}; let _: s8 = raw; }}");
        for module in [
            parse_module(&late)?,
            parse_module_with_locations(&late)?.value,
        ] {
            assert_eq!(
                check_module(&module).unwrap_err(),
                format!("fn 'f': result: {context}{OPEN_TYPE}"),
                "{late}"
            );
        }
        if expr == iteration {
            check_module(&parse_module(&late.replace("..u32:1", "..u32:0"))?)?;
        }
    }
    Ok(())
}

#[test]
fn discarded_constant_annotations_still_resolve_dimension_names() -> Result<(), String> {
    let discarded = "{ const C: uN[N + BAD] = 1; false }";
    for selector in [
        format!("const if true {{ true }} else {discarded}"),
        format!("const match true {{ true => true, _ => {discarded} }}"),
    ] {
        let source = format!("fn f() -> bool {{ const N = u32:1; {selector} }}");
        assert_eq!(
            check_module(&parse_module(&source)?).unwrap_err(),
            "fn 'f': result: unknown value 'BAD'",
            "{source}"
        );
        check_module(&parse_module(&source.replace("BAD", "1"))?)?;
    }
    Ok(())
}

#[test]
fn later_operands_cannot_supply_a_nested_constant_type() -> Result<(), String> {
    for body in [
        "let _ = ({ const C = raw; [C] })[{ let _: u8 = raw; u32:0 }];",
        "let _ = S { x: { const C = raw; C }, ..{ let _: u8 = raw; S { x:0, y:0 } } };",
        "let _: uN[({ const C = raw; u32:8 })] = { let _: u8 = raw; u8:0 };",
        "let _ = id<{({ const C = raw; u32:8 })}>({ let _: u8 = raw; u8:0 });",
    ] {
        let source = format!(
            r#"
struct S {{ x: u8, y: u8 }}
fn id<N: u32>(x: u8) -> u8 {{ x }}
#[allow(local_let_as_const)]
fn f() {{ let raw = 0xff; {body} }}
"#
        );
        let error = check_module(&parse_module(&source)?).unwrap_err();
        assert!(error.ends_with(OPEN_TYPE), "{body}: {error}");
        check_module(&parse_module(
            &source.replace("const C =", "const C: u8 ="),
        )?)?;
    }
    Ok(())
}

#[test]
fn module_initializers_use_established_local_widths() -> Result<(), String> {
    let source = "const C = { let raw = 0xff; let _: s8 = raw; raw }; const_assert!(C < 0);";
    check_module(&parse_module(source)?)?;
    Ok(())
}
