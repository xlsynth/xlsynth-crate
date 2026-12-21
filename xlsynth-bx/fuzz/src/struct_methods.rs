// SPDX-License-Identifier: Apache-2.0

//! Compare BX method calls and their free function equivalents with DSLX.

use crate::eval::expr_eval::bx_source;
use crate::function_oracle::{DslxExecution, FunctionProgram, compare_bx_program};
use crate::input_seed;

/// Observe the original receiver, each updated field, and the width that
/// `Self` denotes, even when a local alias shadows the struct's name.
pub fn check_struct_methods(data: &[u8]) -> Result<(), String> {
    let [flags, width, tag, depth, mutation, operands] =
        std::array::from_fn(|i| data.get(i).copied().unwrap_or(0));
    let sign = if flags & 1 == 0 { 'u' } else { 's' };
    let word = format!("{sign}N[{}]", width % 96 + 1);
    let tag = format!("uN[{}]", tag % 32 + 1);
    let op = ["+", "-", "^", "|"][usize::from(flags >> 1 & 3)];
    let nested = flags & 8 != 0;
    let payload = if nested { "Payload" } else { &word };
    let init = if nested { "Payload { x, valid }" } else { "x" };
    let read = if nested { "data.x" } else { "data" };
    let update = |p: &str| {
        if nested {
            format!("Payload {{ x: {p}.data.x {op} n, valid: !{p}.data.valid }}")
        } else {
            format!("{p}.data {op} n")
        }
    };
    let records = format!(
        r#"
struct Payload {{ x: {word}, valid: bool }}
struct Packet {{ data: {payload}, tag: {tag} }}
"#
    );
    let shadow = if flags & 16 == 0 {
        ""
    } else {
        "type Packet = u16;"
    };
    let methods = format!(
        r#"
{records}
impl Packet {{
    fn step(self, n: {word}) -> Self {{ Self {{ data: {}, ..self }} }}
    fn width(self) -> u32 {{ {shadow} bit_count<Self>() }}
}}
"#,
        update("self")
    );
    let helpers = format!(
        r#"
{records}
fn step(p: Packet, n: {word}) -> Packet {{ Packet {{ data: {}, ..p }} }}
fn width(p: Packet) -> u32 {{ bit_count<Packet>() }}
"#,
        update("p")
    );
    // Mutate only the first call so both spellings have the same bad argument
    // list.
    let mut invalid_args = match mutation % 8 {
        1 => Some("(y, valid)"),
        2 => Some(""),
        3 => Some("y, x"),
        _ => None,
    };
    let valid = invalid_args.is_none();
    let mut method = "p".to_owned();
    let mut free = "p".to_owned();
    for i in 0..=depth % 4 {
        let operand = if operands & (1 << i) == 0 { "y" } else { "x" };
        let args = invalid_args.take().unwrap_or(operand);
        method = format!("{method}.step({args})");
        let comma = if args.is_empty() { "" } else { ", " };
        free = format!("step({free}{comma}{args})");
    }
    let params = format!("x: {word}, y: {word}, tag: {tag}, valid: bool");
    let result = format!("({word}, {word}, bool, {tag}, u32, u8)");
    let flag = if nested { "q.data.valid" } else { "valid" };
    let body = |value: &str, width: &str, guard: &str, literal: &str| {
        format!(
            r#"
let p = Packet {{ data: {init}, tag }};
let q = {value};
let n = {literal};
let marker: u8 = const if {guard} > u32:32 {{ n }} else {{ u8:0 }};
(p.{read}, q.{read}, {flag}, q.tag, {width}, marker)
"#
        )
    };
    let method_body = |literal| body(&method, "q.width()", "zero!<Packet>().width()", literal);
    let free_body = body(&free, "width(q)", "width(zero!<Packet>())", "1");
    // The pinned DSLX converter emits a u1 for the untyped binding in the
    // selected arm despite the u8 annotation. Give only the reference the
    // expected width so both BX spellings still exercise inference.
    let native = method_body("u8:1");
    let seed = input_seed(data);
    for (decls, sample) in [(&methods, method_body("1")), (&helpers, free_body)] {
        let bx = format!("{decls}\n{}", bx_source(&params, &result, &sample));
        compare_bx_program(
            &bx,
            FunctionProgram {
                functions: methods.clone(),
                params: params.clone(),
                result: result.clone(),
                body: native.clone(),
                valid: Some(valid),
                dslx_ir: true,
                dynamic_index: None,
            },
            seed,
            DslxExecution::ConcreteConstants,
            Vec::new(),
            &[],
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::check_struct_methods;

    #[test]
    fn compare_scalar_and_nested_updates() -> Result<(), String> {
        // Include both sides of the 32-bit branch and words wider than u64.
        for (flags, width) in [(0, 0), (9, 22), (16, 23), (31, 24), (42, 64), (255, 95)] {
            for mutation in 0..=3 {
                for operands in [0b010, 0b101] {
                    check_struct_methods(&[flags, width, 7, 2, mutation, operands])?;
                }
            }
        }
        Ok(())
    }
}
