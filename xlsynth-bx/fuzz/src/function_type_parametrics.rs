// SPDX-License-Identifier: Apache-2.0

//! Compare explicit, inferred and defaulted BX function type bindings with
//! DSLX.

use crate::eval::expr_eval::bx_source;
use crate::function_oracle::{
    DslxExecution, FunctionProgram, check_sources, compare_bx_program, compare_imported_program,
};
use crate::input_seed;
use crate::struct_type_parameters::Payload;
use std::fs;

const ZIP_WITH: &str = r#"
fn zip_with<A,B,R,F:fn(A,B)->R,N:u32>(xs:A[N], ys:B[N])->R[N] {
    for (i, acc) in u32:0..N { update(acc,i,F(xs[i],ys[i])) }(zero!<R[N]>())
}
"#;

/// Keep short zip and explicit-call samples and select other call families
/// with an additional byte.
pub fn check_function_type_parametrics(data: &[u8]) -> Result<(), String> {
    match data.get(7).copied().unwrap_or(0) & 3 {
        1 => check_type_defaults(data),
        2 => check_imported_type_arguments(data),
        3 => check_omitted_type_arguments(data),
        _ => match data.get(6).copied().unwrap_or(0) % 4 {
            0 => check_zip(data, 0),
            family @ (1 | 2) => check_explicit_arguments(data, family),
            _ => check_zip(data, 1 + usize::from(data[0] % 3)),
        },
    }
}

/// Compare independent calls with omitted types, explicit types, and typed
/// operands.
fn check_omitted_type_arguments(data: &[u8]) -> Result<(), String> {
    let flags = data[0];
    let tuple = flags & 1 != 0;
    let bound = flags & 2 != 0;
    let magnitude = u16::from_le_bytes([data[1], data[2]]);
    let negative = flags & 4 != 0 && magnitude != 0;
    let (literal, literal_type) = if negative {
        let width = 1 + u16::BITS - (magnitude - 1).leading_zeros();
        (format!("-{magnitude}"), format!("sN[{width}]"))
    } else {
        let width = u16::BITS - magnitude.leading_zeros();
        (magnitude.to_string(), format!("uN[{width}]"))
    };
    let input = format!(
        "{}N[{}]",
        if flags & 8 == 0 { 'u' } else { 's' },
        1 + u16::from(data[3])
    );
    let pair = |left: &str, right: &str| {
        if flags & 16 == 0 {
            format!("{left},{right}")
        } else {
            format!("{right},{left}")
        }
    };
    let (helper, explicit, item) = if tuple {
        (
            r#"fn observe<A:type,B:type,W:u32={bit_count<B>()}>(v:(A,B))->(u32,u32,u32,u32) {
                (bit_count<A>(), W, v.0 as u32, v.1 as u32)
             }"#,
            pair(&input, &literal_type),
            "(u32,u32,u32,u32)",
        )
    } else {
        (
            "fn observe<T:type,W:u32={bit_count<T>()}>(v:T)->(u32,u32) { (W, v as u32) }",
            literal_type.clone(),
            "(u32,u32)",
        )
    };
    let call = |types: &str, literal: &str| {
        let expr = if tuple {
            format!("({})", pair("x", literal))
        } else {
            literal.to_owned()
        };
        if bound {
            format!("let v = {expr}; observe{types}(v)")
        } else {
            format!("observe{types}({expr})")
        }
    };
    // Each spelling gets its own scope, so explicit types and typed fields
    // cannot constrain the unannotated let or tuple in the omitted call.
    let param = if tuple { "x" } else { "_x" };
    let omitted = format!(
        "fn omitted({param}:{input})->{item} {{ {} }}",
        call("", &literal)
    );
    let mut functions = format!(
        r#"{helper}
fn explicit({param}:{input})->{item} {{ {} }}
fn annotated({param}:{input})->{item} {{ {} }}"#,
        call(&format!("<{explicit}>"), &literal),
        call("", &format!("{literal_type}:{literal}")),
    );
    let agree = if tuple || bound {
        functions.push('\n');
        functions.push_str(&omitted);
        "expected == annotated(x) && expected == omitted(x)"
    } else {
        // Check the lone inline literal's rejection separately, so both
        // frontends must still accept the explicitly typed calls.
        let rejected = format!("{helper}\n{omitted}");
        check_sources(
            &rejected,
            &format!("#![feature(generics)]\n{rejected}"),
            Some(false),
            &[],
        )?;
        "expected == annotated(x)"
    };
    // Compare the explicit value across frontends, and require each frontend's
    // agreement predicate to equal true independently.
    let bx_calls = format!("let expected = explicit(x); (expected, {agree}, true)");
    let dslx_calls = format!("let expected = explicit(x); (expected, true, {agree})");
    let result = format!("({item},bool,bool)");
    let params = format!("x:{input}");
    let bx = format!("{functions}\n{}", bx_source(&params, &result, &bx_calls));
    compare_bx_program(
        &bx,
        FunctionProgram {
            functions: format!("#![feature(generics)]\n{functions}"),
            params,
            result,
            body: dslx_calls,
            valid: Some(true),
            dslx_ir: true,
            dynamic_index: None,
        },
        input_seed(data),
        DslxExecution::ConcreteConstants,
        Vec::new(),
        &[],
    )
}

/// Apply the same imported DSLX function at distinct phantom types and
/// compare inferred, defaulted and explicitly bound suffixes.
fn check_imported_type_arguments(data: &[u8]) -> Result<(), String> {
    let flags = data[0];
    let mapped = flags & 1 != 0;
    let tag_width = 1 + usize::from(data[1]);
    let bits = format!("sN[{tag_width}]");
    let tag = match (flags >> 1) & 3 {
        0 => bits,
        1 => format!("({bits},bool)"),
        2 => format!("{bits}[2]"),
        _ => "shapes::Mark".into(),
    };
    let width = 1 + usize::from(data[2]);
    let bits = format!("{}N[{width}]", if flags & 32 == 0 { 'u' } else { 's' });
    let ones = format!("!{bits}:0");
    let (element, literal, bound_value) = match (flags >> 3) & 3 {
        1 => (
            format!("({bits},bool)"),
            "(0,true)",
            format!("({ones},true)"),
        ),
        2 => (format!("{bits}[2]"), "[0,0]", format!("[{bits}:0,{ones}]")),
        _ => (bits, "0", ones),
    };
    let length = 1 + data[4] % 4;
    let count = 1 + data[3] % 4;
    let bias = u32::from(data[3]) + 7;
    let library = format!(
        r#"#![feature(generics)]
pub struct Mark {{ payload:uN[{tag_width}] }}
pub fn observe<P:type,N:u32,T:type,M:u32={{N+u32:1}},U:type=P>(xs:T[N])->(T,u32,u32,u32) {{
    (xs[N-u32:1],bit_count<P>(),M,bit_count<U>())
}}
pub fn bound<P:type,V:P>(x:u32)->(u32,P) {{ (x,V) }}
"#
    );
    let mutation = data[5] % 14;
    let explicit = if flags & 64 == 0 { "Tag" } else { &tag };
    let middle = match mutation {
        0 | 12 | 13 => explicit.to_owned(),
        1 => format!("{explicit},LENGTH"),
        2 => format!("{explicit},LENGTH,Element"),
        3 => format!("{explicit},LENGTH,Element,{bias}"),
        4 => format!("{explicit},LENGTH,Element,{bias},Element"),
        5 => format!("{explicit},LENGTH,uN[{}]", width + 1),
        6 => format!("{explicit},{}", length + 1),
        7 => format!("{explicit},Element"),
        8 => "u32:1,LENGTH".to_owned(),
        9 => format!("{explicit},LENGTH,Element,runtime"),
        10 => format!("{explicit},LENGTH,Element,{bias},Missing"),
        _ => format!("{explicit},LENGTH,Element,{bias},Tag,1"),
    };
    // Every tag has fewer bits than Other, so merging their otherwise
    // identical specializations changes an observable result.
    let other_width = 2 * tag_width + 2;
    let call = |name: &str, bindings: &str, operand: &str| {
        if mapped {
            format!("map({operand},{name}<{bindings}>)")
        } else {
            format!("{name}<{bindings}>({operand})")
        }
    };
    let last_operand = if !mapped && flags & 128 != 0 {
        format!("[{}]", vec![literal; usize::from(length)].join(","))
    } else {
        "xs".to_owned()
    };
    let body = |name: &str| {
        let (extra, binding) = match mutation {
            12 => ("const WRONG=(V,V,V);", "WRONG"),
            13 => ("", "runtime"),
            _ => ("", "V"),
        };
        let value_operand = if mapped {
            "[runtime,!runtime]"
        } else {
            "runtime"
        };
        format!(
            "type Tag={tag}; type Other=uN[{other_width}]; type Element={element};
             const LENGTH=u32:{length}; const V:Element={bound_value};
             {extra} ({},{},{},{})",
            call("shapes::observe", "Other", "xs"),
            call(name, &middle, "xs"),
            call("shapes::observe", "Other,LENGTH,Element", &last_operand),
            call(
                "shapes::bound",
                &format!("Element,{binding}"),
                value_operand
            )
        )
    };
    let lanes = if mapped {
        format!("[{count}]")
    } else {
        String::new()
    };
    let params = format!("xs:{element}[{length}]{lanes},runtime:u32");
    let item = format!("({element},u32,u32,u32){lanes}");
    let bound_result = format!("(u32,{element}){}", if mapped { "[2]" } else { "" });
    let result = format!("({item},{item},{item},{bound_result})");
    let bx = format!(
        "use shapes; use shapes::observe; fn run({params})->{result} {{ {} }}\n{}",
        body("observe"),
        bx_source(&params, &result, "run(xs,runtime)")
    );
    compare_imported_program(
        "shapes",
        &library,
        &bx,
        FunctionProgram {
            functions: "#![feature(generics)]\nimport shapes;".into(),
            params,
            result,
            body: body("shapes::observe"),
            valid: Some(mutation < 5),
            dslx_ir: true,
            dynamic_index: None,
        },
        input_seed(data),
    )
}

/// Compare declaration-scoped type defaults with positional overrides in the
/// caller.
fn check_type_defaults(data: &[u8]) -> Result<(), String> {
    let flags = data[0];
    let width = usize::from(data[1]) + 1;
    let element = format!("{}N[{width}]", if flags & 1 == 0 { 'u' } else { 's' });
    let shape = (flags >> 1) & 3;
    let declared = match shape {
        0 => element,
        1 => format!("({element}, bool)"),
        _ => format!("{element}[{}]", 1 + data[4] % 3),
    };
    // Keep the caller's alias observably different even for scalar defaults.
    let other_width = width + 1 + usize::from(data[3] % 32);
    let other = format!("uN[{other_width}]");
    let witness_width = usize::from(data[2]) + 1;
    let witness = format!("uN[{witness_width}]");
    let library = format!(
        "type Word = {declared};
         pub fn id<T:type=Word>(v:T)->T {{ v }}
         pub fn cleared<T:type=Word>()->T {{ zero!<T>() }}
         pub fn width_of<T:type=Word>()->u32 {{ bit_count<T>() }}
         pub fn derived<N:u32, A:type, T:type=(uN[N],A)>(w:uN[N], x:A, v:T)->T {{ v }}"
    );
    let mut directory = None;
    let (bx_decls, native_decls, bx_prefix, native_prefix) = if flags & 8 != 0 {
        let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
        fs::write(dir.path().join("bx_defaults.bx"), &library).map_err(|e| e.to_string())?;
        fs::write(
            dir.path().join("native_defaults.x"),
            format!("#![feature(generics)]\n{library}"),
        )
        .map_err(|e| e.to_string())?;
        directory = Some(dir);
        (
            "use bx_defaults;",
            "import native_defaults;",
            "bx_defaults::",
            "native_defaults::",
        )
    } else {
        (library.as_str(), library.as_str(), "", "")
    };
    let mutation = data[5] % 9;
    let output = match mutation {
        0 | 2 => format!("({declared},{other})"),
        1 => format!("({declared}[2],{other}[2])"),
        3 | 4 => format!("(({witness},{declared}),{other})"),
        6 => format!("{other}[2]"),
        8 => format!("({witness},{other})"),
        _ => other.clone(),
    };
    let body = |prefix: &str| {
        let id = format!("{prefix}id");
        let cleared = format!("{prefix}cleared");
        let derived = format!("{prefix}derived");
        let width_of = format!("{prefix}width_of");
        let selected = match mutation {
            0 => {
                let argument = if shape == 0 && flags & 16 != 0 {
                    "0"
                } else {
                    "x"
                };
                format!("({id}({argument}), {id}<Word>(y))")
            }
            1 => format!("(map([x,x],{id}), map([y,y],{id}<Word>))"),
            2 => format!("({cleared}(), {cleared}<Word>())"),
            3 | 4 => {
                let prefix = if mutation == 3 {
                    String::new()
                } else {
                    format!("<{witness_width}>")
                };
                format!(
                    "({derived}{prefix}(w,x,(w,x)), {derived}<{witness_width},{declared},Word>(w,x,y))"
                )
            }
            5 => format!("{id}(y)"),
            6 => format!("map([y,y],{id})"),
            7 => format!("{cleared}()"),
            _ => format!("{derived}(w,x,(w,y))"),
        };
        format!("type Word = {other}; ({selected}, {width_of}(), {width_of}<Word>())")
    };
    let params = format!("w:{witness}, x:{declared}, y:{other}");
    let result = format!("({output},u32,u32)");
    let bx = format!(
        "{bx_decls}\nfn run({params})->{result} {{ {} }}\n{}",
        body(bx_prefix),
        bx_source(&params, &result, "run(w,x,y)")
    );
    compare_bx_program(
        &bx,
        FunctionProgram {
            functions: format!("#![feature(generics)]\n{native_decls}"),
            params,
            result,
            body: body(native_prefix),
            valid: Some(mutation < 5),
            dslx_ir: true,
            dynamic_index: None,
        },
        input_seed(data),
        DslxExecution::ConcreteConstants,
        Vec::new(),
        &directory.iter().map(|dir| dir.path()).collect::<Vec<_>>(),
    )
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
    fn compare_omitted_type_arguments() -> Result<(), String> {
        for (flags, value) in [(0, 5), (1, 7), (2, 0), (3, 127), (6, 8), (21, 3), (31, 1)] {
            check_function_type_parametrics(&[flags, value, 0, 7, 0, 0, 0, 3])?;
        }
        Ok(())
    }

    #[test]
    fn compare_imported_function_type_arguments() -> Result<(), String> {
        for (flags, width_byte) in [
            (32, 0),
            (3, 15),
            (6, 31),
            (52, 127),
            (71, 7),
            (109, 95),
            (128, 200),
            (140, 15),
            (146, 63),
        ] {
            for mutation in 0..14 {
                check_function_type_parametrics(&[flags, 71, width_byte, 92, 2, mutation, 0, 2])?;
            }
        }
        Ok(())
    }

    #[test]
    fn compare_function_type_defaults_and_overrides() -> Result<(), String> {
        for flags in [0, 3, 4, 9, 10, 15, 24] {
            for mutation in 0..9 {
                check_function_type_parametrics(&[flags, 71, 7, 92, 2, mutation, 0, 1])?;
            }
        }
        Ok(())
    }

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
