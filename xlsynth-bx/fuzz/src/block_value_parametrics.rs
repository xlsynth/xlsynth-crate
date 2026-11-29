// SPDX-License-Identifier: Apache-2.0

//! Compare BX block value bindings and unrolls with DSLX function calls.

use crate::eval::expr_eval::bx_source;
use crate::function_oracle::{DslxExecution, FunctionProgram, compare_bx_program};
use crate::input_seed;
use xlsynth_pir::{IrBits, IrFormatPreference};

const FOLD: &str = r#"
    let folded = unroll_for! (i, acc): (u32, u32) in u32:0..N {
        (acc ^ i) + seed
    }(seed);
    (x, folded)
"#;

/// The declared type of the block parameter observed by a generated caller.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ValueFormal {
    Bits,
    Enum,
    DependentWidth,
    InferredType,
    AggregateAlias,
}

/// Compare concrete and dependent value bindings on BX blocks with DSLX
/// functions.
pub fn check_block_value_parametrics(data: &[u8]) -> Result<(), String> {
    let mut bytes = data.iter().copied().chain(std::iter::repeat(0));
    let flags = bytes.next().unwrap();
    let width_byte = bytes.next().unwrap();
    let formal = match data.get(5).copied().unwrap_or(0) % 7 {
        1 => Some(ValueFormal::Bits),
        2 => Some(ValueFormal::Enum),
        3 => Some(ValueFormal::DependentWidth),
        4 => Some(ValueFormal::InferredType),
        5 => Some(ValueFormal::AggregateAlias),
        6 => {
            let other = bytes.next().unwrap();
            let mutation = bytes.next().unwrap() % 10;
            return compare_type_arguments(flags, width_byte, other, mutation, input_seed(data));
        }
        _ => None,
    };
    if let Some(formal) = formal {
        // Enum samples require two distinct member values.
        let width = usize::from(if formal == ValueFormal::Enum {
            width_byte.max(1)
        } else {
            width_byte
        });
        let value = bytes.next().unwrap();
        let other_width = usize::from(bytes.next().unwrap());
        let mutation = bytes.next().unwrap() % 7;
        return compare_typed_bindings(
            formal,
            flags,
            width,
            other_width,
            value,
            mutation,
            input_seed(data),
        );
    }
    let width = usize::from(width_byte % 129) + 1;
    if flags & 128 != 0 {
        let first = 1 + bytes.next().unwrap() % 8;
        let second = 1 + bytes.next().unwrap() % 8;
        let mutation = bytes.next().unwrap() % 8;
        return compare_record_bindings(flags, width, first, second, mutation, input_seed(data));
    }
    let first = bytes.next().unwrap() % 9;
    let mut second = bytes.next().unwrap() % 8;
    if second >= first {
        second += 1;
    }
    let mutation = bytes.next().unwrap() % 12;
    let signedness = if flags & 1 == 0 { 'u' } else { 's' };
    let scalar = format!("{signedness}N[{width}]");
    let payload = match flags >> 1 & 3 {
        0 => scalar,
        1 => format!("({scalar}, bool)"),
        2 => format!("{scalar}[2]"),
        _ => format!("(bool, {scalar}[2])"),
    };
    let (block_formals, block_type) = if flags & 8 == 0 {
        ("T, N: u32", "T")
    } else {
        ("N: u32", payload.as_str())
    };
    let (constant, first_actual) = if flags & 16 == 0 {
        (String::new(), format!("{first}"))
    } else {
        (format!("const DEPTH = u32:{first};"), "DEPTH".into())
    };
    let (binding, second_actual) = if flags & 32 == 0 {
        ("".to_owned(), format!("u32:{second}"))
    } else {
        let base = second / 2;
        let increment = second - base;
        (
            format!("let base = u32:{base};"),
            format!("{{base + u32:{increment}}}"),
        )
    };
    let third_actual = match mutation {
        8 => String::new(),
        9 => format!("<u8:{first}>"),
        10 => "<seed>".into(),
        11 => format!("<{first}, {second}>"),
        _ => format!("<u32:{first}>"),
    };
    let mut bx_decls = format!(
        "{constant}\n#[allow(combinational_block)]\n\
         block fold<{block_formals}>(clk, x: {block_type}, seed: u32) -> ({block_type}, u32) {{
             {FOLD}
         }}"
    );
    let mut dslx_decls = format!(
        "{constant}\nfn fold<N: u32>(x: {payload}, seed: u32) -> ({payload}, u32) {{
             {FOLD}
         }}"
    );
    let callee = if flags & 64 == 0 {
        "fold"
    } else {
        bx_decls.push_str(&format!(
            "\nblock forward<{block_formals}>(clk, x: {block_type}, seed: u32) -> ({block_type}, u32) {{
                 let forwarded = fold<N>(x, seed);
                 forwarded
             }}"
        ));
        dslx_decls.push_str(&format!(
            "\nfn forward<N: u32>(x: {payload}, seed: u32) -> ({payload}, u32) {{
                 fold<N>(x, seed)
             }}"
        ));
        "forward"
    };
    let params = format!("x: {payload}, seed: u32");
    let pair = format!("({payload}, u32)");
    let result = format!("({pair}, {pair}, {pair})");
    let body = format!(
        "{binding}
         let first = {callee}<{first_actual}>(x, seed);
         let second = {callee}<{second_actual}>(x, seed);
         let again = {callee}{third_actual}(x, seed);
         (first, second, again)"
    );
    let bx = format!("{bx_decls}\n{}", bx_source(&params, &result, &body));
    compare_bx_program(
        &bx,
        FunctionProgram {
            functions: dslx_decls,
            params,
            result,
            body,
            valid: Some(mutation < 8),
            dslx_ir: true,
            dynamic_index: None,
        },
        input_seed(data),
        DslxExecution::ConcreteConstants,
        Vec::new(),
        &[],
    )
}

/// Specialize a raw-bit port using types whose identities cannot be recovered
/// from its width. The defaults depend on an earlier value and type.
fn compare_type_arguments(
    flags: u8,
    width: u8,
    element_width: u8,
    mutation: u8,
    seed: u64,
) -> Result<(), String> {
    let width = usize::from(width) + 1;
    let element_width = usize::from(element_width) + 1;
    let sign = if flags & 1 == 0 { 'u' } else { 's' };
    let element = format!("{sign}N[{element_width}]");
    let (actual, actual_width) = match flags >> 1 & 3 {
        0 => (element.clone(), element_width),
        1 => (format!("({element}, bool)"), element_width + 1),
        2 => (format!("{element}[2]"), element_width * 2),
        _ => ("Packet".to_owned(), element_width + 1),
    };
    let mut declarations =
        format!("struct Packet {{ data: {element}, valid: bool }}\ntype Row = {actual};");
    if mutation == 5 || mutation >= 8 && flags & 8 != 0 {
        declarations.push_str(&format!("\ntype U = uN[{width}];"));
    }
    let type_default = match mutation {
        5 | 6 => "U",
        7 => "uN[LATER]",
        _ => "uN[N]",
    };
    let later = if mutation == 7 {
        ", LATER: u32 = {N}"
    } else {
        ""
    };
    let result_default = if mutation >= 8 { "U" } else { "(bool, T)" };
    let type_arg = if flags & 8 == 0 { &actual } else { "Row" };
    let port = "uN[bit_count<T>()]";
    let signature = format!(
        "measure<N: u32 = {{u32:{width}}}, T: type = {type_default}, U: type = {result_default}{later}>(x: {port}) -> ({port}, u32) {{
            (x, bit_count<U>())
        }}"
    );
    let (selected, input_width) = match mutation {
        0 | 9 => (format!("<{element_width}, {type_arg}>"), actual_width),
        1 | 8 => (
            format!("<{element_width}, {type_arg}, {element}>"),
            actual_width,
        ),
        2 => (format!("<{element_width}>"), element_width),
        3 => (format!("<{element_width}, {type_arg}>"), actual_width + 1),
        4 => (String::new(), width + 1),
        _ => (String::new(), width),
    };
    let params = format!("x: uN[{width}], y: uN[{input_width}]");
    let result = format!("((uN[{width}], u32), (uN[{input_width}], u32), (uN[{width}], u32))");
    let (first, again) = if mutation >= 8 {
        let all = format!("<{width}, uN[{width}], (bool, uN[{width}])>");
        (all.clone(), all)
    } else {
        (String::new(), format!("<{width}, uN[{width}]>"))
    };
    let body = format!(
        "let first = measure{first}(x);
         let second = measure{selected}(y);
         let again = measure{again}(x);
         (first, second, again)"
    );
    let bx = format!(
        "{declarations}\n#[allow(combinational_block)]\nblock {signature}\n{}",
        bx_source(&params, &result, &body)
    );
    compare_bx_program(
        &bx,
        FunctionProgram {
            functions: format!("#![feature(generics)]\n{declarations}\nfn {signature}"),
            params,
            result,
            body,
            valid: Some(mutation < 3 || mutation == 5 || mutation == 8),
            dslx_ir: true,
            dynamic_index: None,
        },
        seed,
        DslxExecution::ConcreteConstants,
        Vec::new(),
        &[],
    )
}

/// Observe three calls to the same declaration, varying the binding's type,
/// bits, or constness while keeping its concrete representation observable.
fn compare_typed_bindings(
    formal: ValueFormal,
    flags: u8,
    width: usize,
    other_width: usize,
    value: u8,
    mutation: u8,
    seed: u64,
) -> Result<(), String> {
    let sign = if flags & 1 == 0 { "u" } else { "s" };
    let bits = format!("{sign}N[{width}]");
    let base = IrBits::from_lsb_fn(width, |i| i + 1 < width && i < 8 && value & (1 << i) != 0);
    let hex = |v: &IrBits| v.to_string_fmt(IrFormatPreference::Hex, false);
    let base_hex = hex(&base);
    let first_bits = format!("{bits}:{base_hex}");
    let other = base.or(&IrBits::signed_min_value(width));
    let other_hex = hex(&other);
    let second_bits = format!("{bits}:{other_hex}");
    let inferred_aggregate = formal == ValueFormal::InferredType && flags & 32 != 0;
    let explicit_type = flags & 64 != 0;
    let aggregate = formal == ValueFormal::AggregateAlias || inferred_aggregate;
    let tuple = flags & 4 != 0;
    let concrete_port = if inferred_aggregate { "Alias" } else { &bits };
    let aggregate_literal = |a: &str, b: &str| {
        if tuple {
            format!("({a}, {b})")
        } else {
            format!("[{a}, {b}]")
        }
    };
    let (types, first, second) = match formal {
        ValueFormal::Enum => (
            format!(
                "enum Mode: {bits} {{ A = {first_bits}, B = {second_bits} }}
                     enum Other: {bits} {{ B = {second_bits} }}
                     type Alias = Mode;"
            ),
            "Mode::A".into(),
            "Mode::B".into(),
        ),
        _ if aggregate => (
            if tuple {
                format!("type Alias = ({bits}, {bits});")
            } else {
                format!("type Alias = {bits}[2];")
            },
            aggregate_literal(&first_bits, &first_bits),
            aggregate_literal(&first_bits, &second_bits),
        ),
        _ => (format!("type Alias = {bits};"), first_bits, second_bits),
    };
    let declarations = format!("{types}\nconst FIRST = {first};\nconst SECOND = {second};");
    let symbolic_bits = format!("{sign}N[N]");
    let port = match formal {
        ValueFormal::DependentWidth => symbolic_bits.as_str(),
        ValueFormal::InferredType => "T",
        _ => bits.as_str(),
    };
    let inferred_widths = formal == ValueFormal::DependentWidth && mutation == 0;
    let other_port = if inferred_widths {
        format!("{sign}N[{other_width}]")
    } else {
        concrete_port.to_owned()
    };
    let default = match (mutation, formal) {
        (6, ValueFormal::Enum) => "Other::B".into(),
        (6, _) => format!("{sign}N[{}]:0", width + 1),
        (_, ValueFormal::DependentWidth) => format!("N as {symbolic_bits}"),
        _ => "FIRST".into(),
    };
    let expr = match formal {
        ValueFormal::Enum => format!("x ^ (K as {bits})"),
        ValueFormal::InferredType if inferred_aggregate => "K".into(),
        ValueFormal::AggregateAlias if tuple => "x ^ K.0 ^ K.1".into(),
        ValueFormal::AggregateAlias => "x ^ K[u32:0] ^ K[u32:1]".into(),
        _ => "x ^ K".into(),
    };
    let forward = flags & 2 != 0;
    let definitions = |native: bool| {
        let alias = flags & 4 != 0;
        let binding = match formal {
            ValueFormal::Bits | ValueFormal::Enum if alias => "K: Alias".to_owned(),
            ValueFormal::AggregateAlias => "K: Alias".into(),
            ValueFormal::Bits => format!("K: {bits}"),
            ValueFormal::Enum => "K: Mode".into(),
            // Pinned DSLX needs a concrete formal type to check an explicit
            // K at an outer call. Inferred K uses the same dependent signature.
            ValueFormal::DependentWidth if native && !inferred_widths => {
                format!("N: u32, K: {bits}")
            }
            ValueFormal::DependentWidth => format!("N: u32, K: {symbolic_bits}"),
            ValueFormal::InferredType if native => "T: type, K: T".into(),
            ValueFormal::InferredType => "T, K: T".into(),
        };
        let feature = if native && formal == ValueFormal::InferredType {
            "#![feature(generics)]\n"
        } else {
            ""
        };
        let (decl, clock) = if native {
            ("fn", "")
        } else {
            ("#[allow(combinational_block)]\nblock", "clk, ")
        };
        let sig = format!("<{binding} = {{{default}}}>({clock}x: {port}) -> {port}");
        let mut source = format!("{feature}{declarations}\n{decl} apply{sig} {{ {expr} }}");
        if forward {
            let args = match formal {
                ValueFormal::DependentWidth => "N, K",
                ValueFormal::InferredType if native || explicit_type => "T, K",
                _ => "K",
            };
            source.push_str(&format!(
                "\n{decl} relay{sig} {{ let y = apply<{args}>(x); y }}"
            ));
        }
        source
    };
    let callee = if forward { "relay" } else { "apply" };
    let body = |native: bool| {
        let prefix = match formal {
            ValueFormal::DependentWidth => format!("{width}, "),
            ValueFormal::InferredType if native || explicit_type => format!("{concrete_port}, "),
            _ => String::new(),
        };
        let first_args = if inferred_widths || mutation == 6 || flags & 8 != 0 {
            String::new()
        } else {
            format!("<{prefix}FIRST>")
        };
        let mut local = "let local = SECOND;".to_owned();
        let args = match mutation {
            0 if inferred_widths => format!("<{other_width}>"),
            0 => format!("<{prefix}SECOND>"),
            1 if inferred_aggregate && flags & 16 != 0 && width != 0 => {
                let other_literal = if sign == "s" {
                    other.to_string_fmt(IrFormatPreference::SignedDecimal, false)
                } else {
                    other_hex.clone()
                };
                let literal = aggregate_literal(&base_hex, &other_literal);
                if native {
                    // Pinned DSLX can narrow inline tuple members or emit
                    // duplicate specializations for inline signed arrays.
                    // A typed local preserves the inferred aggregate type.
                    local = format!("let local: Alias = {literal};");
                    format!("<{prefix}local>")
                } else {
                    format!("<{prefix}{{{literal}}}>")
                }
            }
            1 if flags & 16 != 0 && formal != ValueFormal::Enum && !aggregate => {
                format!("<{prefix}{other_hex}>")
            }
            1 => format!("<{prefix}{{{second}}}>"),
            2 => format!("<{prefix}local>"),
            3 => format!("<{prefix}runtime>"),
            4 if formal == ValueFormal::Enum => format!("<{prefix}Other::B>"),
            4 if aggregate && tuple => format!("<{prefix}{{({bits}:0,)}}>"),
            4 if aggregate => format!("<{prefix}{{[{bits}:0]}}>"),
            4 => format!("<{prefix}{sign}N[{}]:0>", width + 1),
            5 if formal == ValueFormal::Enum => format!("<{prefix}{bits}:0>"),
            5 => {
                let opposite = if sign == "u" { "s" } else { "u" };
                let wrong = format!("{opposite}N[{width}]:0");
                if inferred_aggregate {
                    format!("<{prefix}{{{}}}>", aggregate_literal(&wrong, &wrong))
                } else {
                    format!("<{prefix}{wrong}>")
                }
            }
            _ => String::new(),
        };
        format!(
            "{local}
             let runtime = if flag {{ FIRST }} else {{ SECOND }};
             let first = {callee}{first_args}(a);
             let second = {callee}{args}(b);
             let again = {callee}{first_args}(a);
             (first, second, again)"
        )
    };
    let params = format!("a: {concrete_port}, b: {other_port}, flag: bool");
    let result = format!("({concrete_port}, {other_port}, {concrete_port})");
    let bx = format!(
        "{}\n{}",
        definitions(false),
        bx_source(&params, &result, &body(false))
    );
    compare_bx_program(
        &bx,
        FunctionProgram {
            functions: definitions(true),
            params,
            result,
            body: body(true),
            valid: Some(mutation < 3),
            dslx_ir: true,
            dynamic_index: None,
        },
        seed,
        DslxExecution::ConcreteConstants,
        Vec::new(),
        &[],
    )
}

/// Read both record fields from each specialization and pass an array through
/// its field-dependent input and output ports.
fn compare_record_bindings(
    flags: u8,
    width: usize,
    first_depth: u8,
    second_depth: u8,
    mutation: u8,
    seed: u64,
) -> Result<(), String> {
    let first_pop = flags & 1 != 0;
    let second_pop = flags & 2 != 0;
    let records = format!(
        "struct BufferOpts {{ depth: u32, register_pop: bool }}
         struct OtherOpts {{ depth: u32, register_pop: bool }}
         const BUFFER_OPTS = BufferOpts {{ depth: {first_depth}, register_pop: {first_pop} }};
         const SECOND = BufferOpts {{ register_pop: {second_pop}, depth: {second_depth} }};"
    );
    let word = format!("uN[{width}]");
    let first = format!("{word}[{first_depth}]");
    let second = format!("{word}[{second_depth}]");
    let result_type = |port: &str| format!("({port}, bool, u32)");
    let default = if flags & 4 != 0 {
        " = {BUFFER_OPTS}"
    } else {
        ""
    };
    let emit = |decl: &str, derived: &str, length: &str, clock: &str| {
        let port = format!("{word}[{length}]");
        let result = result_type(&port);
        let formals = format!("CFG: BufferOpts{default}{derived}");
        let mut definitions = format!(
            "{records}\n{decl} buffer<{formals}>({clock}x: {port}) -> {result} {{
                 (x, CFG.register_pop, CFG.depth)
             }}"
        );
        if flags & 8 != 0 {
            definitions.push_str(&format!(
                "\n{decl} forward<{formals}>({clock}x: {port}) -> {result} {{
                     let y = buffer<CFG>(x);
                     y
                 }}"
            ));
        }
        definitions
    };
    let bx_decls = emit(
        "#[allow(combinational_block)]\nblock",
        "",
        "CFG.depth",
        "clk, ",
    );
    // Pinned DSLX represents this port dimension through a derived scalar
    // binding. Both callers still provide only the record-valued argument.
    let dslx_decls = emit("fn", ", D: u32 = {CFG.depth}", "D", "");
    let callee = if flags & 8 != 0 { "forward" } else { "buffer" };
    let first_actual = if default.is_empty() {
        "<BUFFER_OPTS>"
    } else {
        ""
    };
    let second_actual = match flags >> 4 & 3 {
        0 => "<SECOND>".to_owned(),
        1 => "<local>".to_owned(),
        _ => format!("<{{BufferOpts {{ depth: {second_depth}, register_pop: {second_pop} }}}}>"),
    };
    let again_actual = match mutation {
        4 => "<runtime>".to_owned(),
        5 => format!("<{{OtherOpts {{ depth: {first_depth}, register_pop: {first_pop} }}}}>"),
        _ => format!("<{{BufferOpts {{ register_pop: {first_pop}, depth: {first_depth} }}}}>"),
    };
    let first_input = if mutation == 6 {
        format!("{word}[{}]", first_depth + 1)
    } else {
        first.clone()
    };
    let second_output = if mutation == 7 {
        format!("{word}[{}]", second_depth + 1)
    } else {
        second.clone()
    };
    let runtime = if mutation == 4 {
        ", runtime: BufferOpts"
    } else {
        ""
    };
    let params = format!("a: {first_input}, b: {second}{runtime}");
    let result = format!(
        "({}, {}, {})",
        result_type(&first),
        result_type(&second_output),
        result_type(&first)
    );
    let body = format!(
        "let local = SECOND;
         let x = {callee}{first_actual}(a);
         let y = {callee}{second_actual}(b);
         let z = {callee}{again_actual}(a);
         (x, y, z)"
    );
    let bx = format!("{bx_decls}\n{}", bx_source(&params, &result, &body));
    compare_bx_program(
        &bx,
        FunctionProgram {
            functions: dslx_decls,
            params,
            result,
            body,
            valid: Some(mutation < 4),
            dslx_ir: true,
            dynamic_index: None,
        },
        seed,
        DslxExecution::ConcreteConstants,
        Vec::new(),
        &[],
    )
}

#[cfg(test)]
mod tests {
    use super::check_block_value_parametrics;

    #[test]
    fn compare_generated_block_value_parametrics() -> Result<(), String> {
        for flags in [0, 7, 56, 97, 126] {
            for mutation in [0, 8, 9, 10, 11] {
                check_block_value_parametrics(&[flags, 128, 0, 6, mutation])?;
                check_block_value_parametrics(&[flags, 7, 5, 0, mutation])?;
            }
        }
        Ok(())
    }

    #[test]
    fn compare_record_block_value_parametrics() -> Result<(), String> {
        for flags in [128, 130, 149, 154, 172] {
            for mutation in [0, 4, 5, 6, 7] {
                // Depth three, including the plain BUFFER_OPTS constant with
                // register_pop false. Use equal depths and then different ones.
                check_block_value_parametrics(&[flags, 7, 2, 2, mutation])?;
                check_block_value_parametrics(&[flags, 128, 2, 5, mutation])?;
            }
        }
        Ok(())
    }

    #[test]
    fn compare_typed_block_value_parametrics() -> Result<(), String> {
        for family in 1..=5 {
            for (flags, width) in [(0, 0), (3, 1), (4, 65), (31, 255)] {
                for mutation in 0..7 {
                    check_block_value_parametrics(&[flags, width, 0xeb, 83, mutation, family])?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn compare_inferred_aggregate_block_value_parametrics() -> Result<(), String> {
        for (flags, width) in [
            (32, 0),
            (36, 1),
            (49, 2),
            (59, 65),
            (54, 255),
            (123, 65),
            (118, 255),
        ] {
            for mutation in 0..7 {
                check_block_value_parametrics(&[flags, width, 0xeb, 83, mutation, 4])?;
            }
        }
        Ok(())
    }

    #[test]
    fn compare_explicit_and_defaulted_type_arguments() -> Result<(), String> {
        for flags in [0, 3, 4, 7, 10, 15] {
            for mutation in 0..10 {
                check_block_value_parametrics(&[flags, 9, 128, mutation, 0, 6])?;
            }
        }
        Ok(())
    }
}
