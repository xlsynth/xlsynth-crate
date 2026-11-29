// SPDX-License-Identifier: Apache-2.0

//! Compare explicit and inferred BX function type bindings with DSLX.

use crate::eval::expr_eval::bx_source;
use crate::function_oracle::{DslxExecution, FunctionProgram, compare_bx_program};
use crate::input_seed;
use crate::struct_type_parameters::Payload;
use std::fs;

const ZIP_WITH: &str = r#"
fn zip_with<A,B,R,F:fn(A,B)->R,N:u32>(xs:A[N], ys:B[N])->R[N] {
    for (i, acc) in u32:0..N { update(acc,i,F(xs[i],ys[i])) }(zero!<R[N]>())
}
"#;

/// Keep the original six-byte zip samples and select the explicit call
/// families with an additional byte.
pub fn check_function_type_parametrics(data: &[u8]) -> Result<(), String> {
    match data.get(6).copied().unwrap_or(0) % 4 {
        0 => check_zip(data, 0),
        family @ (1 | 2) => check_explicit_arguments(data, family),
        _ => check_zip(data, 1 + usize::from(data[0] % 3)),
    }
}

/// Vary both element types, the independent result type and the array length.
fn check_zip(data: &[u8], explicit_types: usize) -> Result<(), String> {
    let mut bytes = data.iter().copied().chain(std::iter::repeat(0));
    let flags = bytes.next().unwrap();
    let left_width = usize::from(bytes.next().unwrap() % 96) + 1;
    let right_width = usize::from(bytes.next().unwrap() % 96) + 1;
    let result_width = usize::from(bytes.next().unwrap() % 96) + 1;
    let len = usize::from(bytes.next().unwrap() % 4) + 1;
    let mutation = bytes.next().unwrap() % 8;
    let left_bits = format!("{}N[{left_width}]", if flags & 1 == 0 { "s" } else { "u" });
    let right_bits = format!("{}N[{right_width}]", if flags & 2 == 0 { "s" } else { "u" });
    let out_bits = format!("uN[{result_width}]");
    let (right, pack_right, read_right) = match (flags >> 2) & 3 {
        0 => ("Right".into(), "Right { value:x }", "b.value"),
        1 => (
            format!("({right_bits},bool)"),
            "(x,x != 0)",
            "if b.1 {b.0} else {!b.0}",
        ),
        2 => (format!("{right_bits}[2]"), "[x,!x]", "b[u32:1]"),
        _ => (right_bits.clone(), "x", "b"),
    };
    let (out, pack_out) = match (flags >> 4) & 3 {
        0 => ("Output".into(), "Output { value:v, flag:v != 0 }"),
        1 => (format!("({out_bits},bool)"), "(v,v == 0)"),
        2 => (format!("{out_bits}[2]"), "[v,!v]"),
        _ => (out_bits.clone(), "v"),
    };
    let helpers = |factory: &str, zero: &str| {
        let condition = if flags & 1 == 0 {
            format!("{zero} != (a.value as bool)")
        } else {
            format!("(a.value as bool) != {zero}")
        };
        format!(
            r#"
struct Left {{ value:{left_bits} }}
struct Right {{ value:{right_bits} }}
struct Output {{ value:{out_bits}, flag:bool }}
{factory}
fn left(x:{left_bits})->Left {{ Left {{ value:x }} }}
fn right(x:{right_bits})->{right} {{ {pack_right} }}
fn combine(a:Left,b:{right})->{out} {{
    let v = (a.value as {out_bits}) - (({read_right}) as {out_bits});
    if {condition} {{ {pack_out} }} else {{ cleared() }}
}}
fn wrong(a:(Left,Left),b:{right})->{out} {{ combine(a.0,b) }}
fn take_left(a:Left,_b:{right})->Left {{ a }}
"#
        )
    };
    let selected = if mutation == 5 { "wrong" } else { "combine" };
    let actual_len = if mutation == 6 { len + 1 } else { len };
    let formal_len = if mutation == 7 { len + 1 } else { len };
    let params = format!("l:{left_bits}[{len}], r:{right_bits}[{actual_len}]");
    let result = format!("({out}[{len}],Left[{len}])");
    let bindings = if flags & 64 == 0 {
        "let xs=map(l,left); let ys=map(r,right);"
    } else {
        "let xs=map(map(l,left),id); let ys=id(map(r,right));"
    };
    let actuals = if flags & 128 == 0 && mutation != 7 {
        selected.to_owned()
    } else {
        format!("{selected},{formal_len}")
    };
    let type_prefix = ["Left", right.as_str(), out.as_str()][..explicit_types].join(",");
    let actuals = if type_prefix.is_empty() {
        actuals
    } else {
        format!("{type_prefix},{actuals}")
    };
    let bx_body = format!("{bindings} (zip_with<{actuals}>(xs,ys), zip_with<take_left>(xs,ys))");
    let bx_helpers = helpers("fn cleared<T>()->T { zero!() }", "zero!()");
    let bx = format!(
        "{bx_helpers}\nfn id<T>(x:T)->T {{ x }}\n{ZIP_WITH}\n{}",
        bx_source(&params, &result, &bx_body)
    );
    // The reference spells out one call per element. Its concrete parameter
    // types enforce the common length and the selected callback signature.
    let elements = (0..formal_len)
        .map(|i| format!("{selected}(xs[u32:{i}],ys[u32:{i}])"))
        .collect::<Vec<_>>()
        .join(", ");
    let dslx_helpers = helpers(
        &format!("fn cleared()->{out} {{ zero!<{out}>() }}"),
        "zero!<bool>()",
    );
    let native = format!(
        "#![feature(generics)]\n{dslx_helpers}\nfn id<T:type>(x:T)->T {{ x }}\n\
         fn zip_ref(xs:Left[{formal_len}],ys:{right}[{formal_len}])->{out}[{formal_len}] {{ [{elements}] }}"
    );
    compare_bx_program(
        &bx,
        FunctionProgram {
            functions: native,
            params,
            result,
            body: format!("{bindings} (zip_ref(xs,ys),xs)"),
            valid: Some(mutation < 5),
            dslx_ir: true,
            dynamic_index: None,
        },
        input_seed(data),
        DslxExecution::ConcreteConstants,
        Vec::new(),
        &[],
    )
}

/// A generic program and the spellings of its caller in both languages.
struct GenericCalls {
    helpers: String,
    params: String,
    result: String,
    bx_body: String,
    native_body: String,
}

/// Reuse and vary type bindings without changing the hardware signature.
fn phantom_calls(left: &Payload, right_arg: &str, flags: u8, mutation: u8) -> GenericCalls {
    let actuals = match mutation {
        0 => format!("<{right_arg}>"),
        1 => format!("<({right_arg},bool)>"),
        2 => format!("<{right_arg}[2]>"),
        3 => "<RightAlias>".into(),
        4 => String::new(),
        5 => "<u32:1>".into(),
        6 => "<Unknown>".into(),
        _ => format!("<{right_arg},LeftAlias>"),
    };
    let callee = if flags & 32 == 0 { "measure" } else { "relay" };
    let body = format!(
        "(measure<LeftAlias>(x), {callee}{actuals}(y), measure<{}>(y))",
        left.ty
    );
    GenericCalls {
        helpers: r#"
fn measure<T: type>(x: u32) -> u32 { x ^ bit_count<T>() }
fn relay<U: type>(x: u32) -> u32 { measure<U>(x) }
"#
        .into(),
        params: "x:u32, y:u32".into(),
        result: "(u32,u32,u32)".into(),
        bx_body: body.clone(),
        native_body: body,
    }
}

/// Exercise positional prefixes, shorthand dimensions and map callbacks at
/// scalar, structural and nominal element types.
fn mixed_calls(
    left: &Payload,
    right: &Payload,
    right_arg: &str,
    flags: u8,
    length: usize,
    mutation: u8,
) -> GenericCalls {
    let type_first = flags & 32 == 0;
    let formals = if type_first {
        "T:type, N:u32"
    } else {
        "N:u32, T:type"
    };
    let ordered = |ty: &str, n: &str| {
        if type_first {
            format!("<{ty},{n}>")
        } else {
            format!("<{n},{ty}>")
        }
    };
    let n = length.to_string();
    let explicit = ordered(right_arg, &n);
    let actuals = match mutation {
        0 | 8 => explicit.clone(),
        1 if type_first => format!("<{right_arg}>"),
        1 | 2 => format!("<{n}>"),
        3 => String::new(),
        4 => ordered(right_arg, &(length + 1).to_string()),
        5 => ordered("Wrong", &n),
        6 if type_first => format!("<{right_arg},RightAlias>"),
        6 => "<RightAlias>".into(),
        _ => ordered(right_arg, "runtime"),
    };
    let callback = if mutation == 8 {
        "identity<Wrong>".to_owned()
    } else if flags & 64 == 0 {
        format!("identity<{right_arg}>")
    } else {
        "identity".into()
    };
    let body = |actuals: &str| {
        format!(
            "let xs={}; let ys={};
             (pick(xs), pick{actuals}(ys), pick{}(xs), map(ys,{callback}))",
            left.array_argument("x", length),
            right.array_argument("y", length),
            ordered("LeftAlias", &n)
        )
    };
    // BX can skip a type formal and explicitly bind the dimension. DSLX
    // needs the preceding type argument to spell the same specialization.
    let native = if mutation == 2 && type_first {
        &explicit
    } else {
        &actuals
    };
    GenericCalls {
        helpers: format!(
            "fn identity<T:type>(x:T)->T {{ x }}
             fn pick<{formals}>(xs:T[N])->(T,u32) {{ (xs[N-u32:1],N) }}
             struct Wrong {{ item:{} }}",
            right.input
        ),
        params: format!(
            "x:{}[{length}], y:{}[{length}], runtime:u32",
            left.input, right.input
        ),
        result: format!(
            "(({},u32),({},u32),({},u32),{}[{length}])",
            left.ty, right.ty, left.ty, right.ty
        ),
        bx_body: body(&actuals),
        native_body: body(native),
    }
}

/// Compare actual generic DSLX calls for phantom parameters and functions
/// whose runtime array supplies witnesses for both a type and a dimension.
fn check_explicit_arguments(data: &[u8], family: u8) -> Result<(), String> {
    let flags = data[0];
    let left = Payload::new(flags & 15, 1 + usize::from(data[1]), "Left", "x");
    let right = Payload::new(data[2] & 15, 1 + usize::from(data[3]), "Right", "y");
    let length = 1 + usize::from(data[4] % 4);
    let mutation = data[5] % if family == 1 { 8 } else { 9 };
    let declarations = format!(
        "{}\n{}\ntype LeftAlias = {};\ntype RightAlias = {};",
        left.declaration, right.declaration, left.ty, right.ty
    );
    // Structural aliases denote the same type across modules. Locally
    // declared records retain their own module's nominal identity.
    let imported = if flags & 128 != 0 && right.declaration.is_empty() {
        let directory = tempfile::tempdir().map_err(|e| e.to_string())?;
        fs::write(
            directory.path().join("payload_types.x"),
            format!("pub type Element = {};", right.ty),
        )
        .map_err(|e| e.to_string())?;
        Some(directory)
    } else {
        None
    };
    let right_arg = if imported.is_some() {
        "payload_types::Element"
    } else if flags & 16 == 0 {
        &right.ty
    } else {
        "RightAlias"
    };
    let calls = if family == 1 {
        phantom_calls(&left, right_arg, flags, mutation)
    } else {
        mixed_calls(&left, &right, right_arg, flags, length, mutation)
    };
    let functions = format!("{declarations}\n{}", calls.helpers);
    let (bx_import, dslx_import) = if imported.is_some() {
        ("use payload_types;", "import payload_types;")
    } else {
        ("", "")
    };
    let bx = format!(
        "{bx_import}\n{functions}\n{}",
        bx_source(&calls.params, &calls.result, &calls.bx_body)
    );
    compare_bx_program(
        &bx,
        FunctionProgram {
            functions: format!("#![feature(generics)]\n{dslx_import}\n{functions}"),
            params: calls.params,
            result: calls.result,
            body: calls.native_body,
            valid: Some(mutation < 4),
            dslx_ir: true,
            dynamic_index: None,
        },
        input_seed(data),
        DslxExecution::ConcreteConstants,
        Vec::new(),
        &imported.iter().map(|dir| dir.path()).collect::<Vec<_>>(),
    )
}

#[cfg(test)]
mod tests {
    use super::check_function_type_parametrics;

    #[test]
    fn compare_generated_function_type_parametrics() -> Result<(), String> {
        for flags in [0, 23, 40, 61, 64, 128, 223] {
            for mutation in [0, 5, 6, 7] {
                check_function_type_parametrics(&[flags, 71, 7, 92, 2, mutation])?;
                check_function_type_parametrics(&[flags, 71, 7, 92, 2, mutation, 3])?;
            }
        }
        Ok(())
    }

    #[test]
    fn compare_explicit_function_type_arguments() -> Result<(), String> {
        for family in 1..=2 {
            for flags in [0, 19, 37, 62, 73, 91, 139] {
                for mutation in 0..if family == 1 { 8 } else { 9 } {
                    check_function_type_parametrics(&[
                        flags,
                        71,
                        15 - (flags & 15),
                        92,
                        2,
                        mutation,
                        family,
                    ])?;
                }
            }
        }
        Ok(())
    }
}
