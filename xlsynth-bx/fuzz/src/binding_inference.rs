// SPDX-License-Identifier: Apache-2.0

use crate::eval::expr_eval::bx_source;
use crate::function_oracle::{DslxExecution, FunctionProgram, compare_bx_program};
use crate::input_seed;

/// Compare shared inference across uses with an explicitly typed declaration.
pub fn check_binding_inference(data: &[u8]) -> Result<(), String> {
    let byte = |i| data.get(i).copied().unwrap_or(0);
    let flags = byte(0);
    let width = 2 + u32::from(byte(1) % 126);
    let signed = flags & 1 != 0;
    let bits = |signed, width| format!("{}N[{width}]", if signed { 's' } else { 'u' });
    let first = bits(signed, width);
    let variant = byte(2) % 8;
    let minima = variant >= 4;
    let second = match variant {
        0 => bits(signed, width + 1),
        1 => bits(!signed, width),
        _ => first.clone(),
    };
    let magnitude = u32::from(byte(3)) % (1 << (width - 1).min(8));
    let literal = if signed && flags & 2 != 0 {
        format!("-{}", magnitude.max(1))
    } else {
        magnitude.to_string()
    };
    let functions = format!(
        "fn take_a(x: {first}) -> {first} {{ x }} fn take_b(x: {second}) -> {second} {{ x }}"
    );
    let pure = flags & 4 != 0;
    let generic_block = !pure && !minima && flags & 8 != 0;
    let body = |typed: bool, generic: bool| {
        let decl = if typed {
            format!(": {first}")
        } else {
            String::new()
        };
        let (alias, alias_decl) = if flags & 16 != 0 {
            ("raw", "")
        } else {
            ("alias", "let alias = raw;")
        };
        if minima {
            // A positive power of two with its highest bit set fixes unsigned
            // width. Its negative needs exactly the same width when signed.
            let high_bit = 1u128 << (width - 1);
            let other = if signed {
                format!("-{high_bit}")
            } else {
                high_bit.to_string()
            };
            let raw = format!("let raw{decl} = {literal};");
            let (declarations, operand) = if variant == 6 {
                let ty = if typed {
                    format!(": ({first}, {first})")
                } else {
                    String::new()
                };
                (
                    format!("let (raw, other){ty} = ({literal}, {other});"),
                    "other".to_owned(),
                )
            } else if variant & 1 == 0 {
                (
                    format!("{raw} let other{decl} = {other};"),
                    "other".to_owned(),
                )
            } else {
                (
                    raw,
                    if typed {
                        format!("{first}:{other}")
                    } else {
                        other
                    },
                )
            };
            let compare = format!("let equal = {alias} == {operand};");
            let observe = format!("let seen = (!{alias}) as uN[128];");
            let (earlier, later) = if flags & 32 == 0 {
                (observe, compare)
            } else {
                (compare, observe)
            };
            return format!(
                "{declarations} {alias_decl} {earlier} {later} (seen, raw as uN[128], (equal != flag) as uN[128])"
            );
        }
        let a = if generic { "identity" } else { "take_a" };
        let b = if generic { "identity" } else { "take_b" };
        let mut statements = [
            format!("let a: {first} = {a}(raw);"),
            format!("let b: {second} = {b}({alias});"),
            format!(
                "let seen = if flag {{ (!{alias}) as uN[128] }} else {{ {alias} as uN[128] }};"
            ),
        ];
        if flags & 32 != 0 {
            statements.swap(0, 1);
        }
        statements.rotate_right(usize::from(byte(4)) % 3);
        let initializer = if flags & 64 == 0 {
            literal.clone()
        } else if typed {
            format!("zero!<{first}>()")
        } else {
            "zero!()".to_string()
        };
        format!(
            "let raw{decl} = {initializer}; {alias_decl} {} (seen, a as uN[128], b as uN[128])",
            statements.join(" ")
        )
    };
    let params = "flag: bool";
    let result = "(uN[128], uN[128], uN[128])";
    let bx_functions = if generic_block {
        "#[allow(combinational_block)] block identity<T>(x: T) -> T { x }"
    } else {
        &functions
    };
    for typed in [false, true] {
        let expr = body(typed, generic_block);
        let bx = if pure {
            format!(
                "{bx_functions} fn project({params}) -> {result} {{ {expr} }} {}",
                bx_source(params, result, "project(flag)")
            )
        } else {
            format!("{bx_functions} {}", bx_source(params, result, &expr))
        };
        compare_bx_program(
            &bx,
            FunctionProgram {
                functions: functions.clone(),
                params: params.into(),
                result: result.into(),
                body: body(true, false),
                valid: Some(first == second),
                dslx_ir: true,
                dynamic_index: None,
            },
            input_seed(data),
            DslxExecution::ConcreteConstants,
            Vec::new(),
            &[],
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::check_binding_inference;

    #[test]
    fn compare_named_literal_with_an_explicit_annotation() -> Result<(), String> {
        for flags in [0, 3, 4, 7, 8, 20, 42, 63, 64, 73] {
            for kind in [0, 1, 2, 4, 5, 6] {
                for order in 0..3 {
                    check_binding_inference(&[flags, 71, kind, 53, order])?;
                }
            }
        }
        Ok(())
    }
}
