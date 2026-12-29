// SPDX-License-Identifier: Apache-2.0

//! Check BX bindings against native DSLX struct patterns and named projections.

use crate::eval::expr_eval::{bx_source, dslx_source};
use crate::function_oracle::{DslxExecution, FunctionProgram, check_sources, compare_bx_program};
use crate::input_seed;
use xlsynth_pir::IrValue;

/// How a field appears in the shared BX and DSLX pattern.
enum Binding {
    Name(&'static str),
    Ignore,
    Omit,
}

/// One source member and its destination, before choosing pattern order.
struct Field<'a> {
    name: &'static str,
    ty: &'a str,
    value: &'static str,
    binding: Binding,
}

/// Only selectors need DSLX's ability to read a destructured let in a guard.
enum PatternUse<'a> {
    Value(&'a str),
    ConstGuard(&'a str),
}

/// The BX program, its DSLX reference, and their common input width.
struct Sample {
    bx: String,
    reference: FunctionProgram,
    width: usize,
}

impl Sample {
    /// Exercise the same binding directly in a BX block or in a helper
    /// function.
    fn new(
        in_function: bool,
        width: usize,
        functions: String,
        params: String,
        result: String,
        binding: PatternUse<'_>,
        body: String,
    ) -> Self {
        let (allowance, binding) = match binding {
            PatternUse::Value(binding) => ("", binding),
            PatternUse::ConstGuard(binding) => ("#[allow(local_let_as_const)]\n", binding),
        };
        let bx = if in_function {
            format!(
                "{functions}\n{allowance}fn route({params}) -> {result} {{ {binding} }}\n{}",
                bx_source(&params, &result, "route(x, y)")
            )
        } else {
            format!(
                "{functions}\n{allowance}{}",
                bx_source(&params, &result, binding)
            )
        };
        Self {
            bx,
            reference: FunctionProgram {
                functions,
                params,
                result,
                body,
                valid: Some(true),
                dslx_ir: true,
                dynamic_index: None,
            },
            width,
        }
    }

    /// Expose swaps with distinct inputs and reach both sides of `x == y`.
    fn compare(self, seed: u64) -> Result<(), String> {
        let value = |v| IrValue::make_ubits(self.width, v).map_err(|e| e.to_string());
        compare_bx_program(
            &self.bx,
            self.reference,
            seed,
            DslxExecution::ConcreteConstants,
            vec![vec![value(0)?, value(1)?], vec![value(1)?, value(1)?]],
            &[],
        )
    }
}

/// Vary declaration and pattern order independently of the result's order.
fn generate(flags: u8, width: usize, count: u8, order: u8, mask: u8) -> Sample {
    let sign = if flags & 1 == 0 { 'u' } else { 's' };
    let word = format!("{sign}N[{width}]");
    let (formals, packet, member) = if flags & 2 == 0 {
        ("", "Packet".to_owned(), word.clone())
    } else {
        (
            "<N: u32>",
            format!("Packet<{width}>"),
            format!("{sign}N[N]"),
        )
    };
    let fields = [
        Field {
            name: "left",
            ty: &word,
            value: "x",
            binding: Binding::Name(if flags & 4 == 0 { "left" } else { "y" }),
        },
        Field {
            name: "right",
            ty: &word,
            value: "y",
            binding: Binding::Name(if flags & 8 == 0 { "routed" } else { "x" }),
        },
        Field {
            name: "meta",
            ty: "(bool, u8)",
            value: "(x == y, x as u8)",
            binding: match mask & 3 {
                0 => Binding::Name("meta"),
                1 => Binding::Name("metadata"),
                2 => Binding::Ignore,
                _ => Binding::Omit,
            },
        },
        Field {
            name: "tail",
            ty: "bool",
            value: "x != y",
            binding: match mask >> 2 & 3 {
                0 => Binding::Name("tail"),
                1 => Binding::Name("valid"),
                2 => Binding::Ignore,
                _ => Binding::Omit,
            },
        },
    ];
    let fields = &fields[..2 + usize::from(count % 3)];
    let mut declarations = Vec::new();
    let mut values = Vec::new();
    let mut pattern = Vec::new();
    let mut result = Vec::new();
    let mut outputs = Vec::new();
    let mut projections = Vec::new();
    for field in fields {
        let name = field.name;
        let ty = if field.ty == word { &member } else { field.ty };
        declarations.push(format!("{name}: {ty}"));
        values.push(format!("{name}: {}", field.value));
        match field.binding {
            Binding::Omit => { /* Covered by the final rest. */ }
            Binding::Ignore => pattern.push(format!("{name}: _")),
            Binding::Name(binding) => {
                pattern.push(if name == binding {
                    name.to_owned()
                } else {
                    format!("{name}: {binding}")
                });
                result.push(field.ty);
                outputs.push(binding);
                projections.push(format!("rhs.{name}"));
            }
        }
    }
    declarations.rotate_left(usize::from(order >> 4) % fields.len());
    let rotation = usize::from(order & 7) % pattern.len();
    pattern.rotate_left(rotation);
    if order & 8 == 0 {
        pattern.reverse();
    }
    if pattern.len() < fields.len() || mask & 16 != 0 {
        pattern.push("..".to_owned());
    }
    let pattern_type = if mask & 32 == 0 { "Packet" } else { &packet };
    let pattern = format!("{pattern_type} {{ {} }}", pattern.join(", "));
    let params = format!("x: {word}, y: {word}");
    let members = result.join(", ");
    let result = format!("(({members}), ({members}))");
    let mut functions = format!("struct Packet{formals} {{ {} }}", declarations.join(", "));
    let literal = format!("{packet} {{ {} }}", values.join(", "));
    let rhs = match flags >> 4 & 3 {
        0 => literal,
        1 => format!("if x == y {{ zero!<{packet}>() }} else {{ {literal} }}"),
        _ => {
            functions.push_str(&format!("\nfn make({params}) -> {packet} {{ {literal} }}"));
            "make(x, y)".to_owned()
        }
    };
    let annotation = if flags & 64 == 0 {
        String::new()
    } else {
        format!(": {packet}")
    };
    // Return the BX result twice to check both DSLX oracles in one execution.
    // Project from the same RHS independently of the pattern's order and names.
    let outputs = outputs.join(", ");
    let binding =
        format!("let {pattern}{annotation} = {rhs}; let bound = ({outputs}); (bound, bound)");
    let body = format!(
        "let rhs = {rhs}; let {pattern}{annotation} = rhs; (({outputs}), ({}))",
        projections.join(", ")
    );
    Sample::new(
        flags & 128 != 0,
        width,
        functions,
        params,
        result,
        PatternUse::Value(&binding),
        body,
    )
}

/// Observe an unsized literal before widening so a stale minimum width is
/// visible.
fn generate_inference(flags: u8, width: usize, raw: u8, selector: bool) -> Sample {
    let word = format!("uN[{width}]");
    let wide = format!("uN[{}]", width + 1);
    let params = format!("x: {word}, y: {word}");
    let result = format!("({wide}, {wide})");
    let bits = width.min(8);
    let mut value = i32::from(raw) % (1 << bits);
    let in_function = flags & 128 != 0;
    if selector {
        // Only the selected arm constrains the earlier literal's width.
        let on = flags & 1 != 0;
        let annotation = |bit| if flags & bit == 0 { "" } else { ": Flags" };
        let rhs = if flags & 8 == 0 {
            "base"
        } else {
            "Flags { pad: true, ..base }"
        };
        let body = |ty: &str| {
            format!(
                r#"let v{ty} = {value};
let seen = (!v) as {wide};
let base{} = Flags {{ on: {on}, pad: false }};
let Flags {{ on, .. }}{} = {rhs};
let sum = const if on {{ (v + x) as {wide} }} else {{ v + (y as {wide}) }};
(seen, sum)"#,
                annotation(2),
                annotation(4)
            )
        };
        // The pinned DSLX converter otherwise lowers v at its minimum width
        // before the const conditional constrains it. Keep the patterns
        // identical.
        let selected = if on { &word } else { &wide };
        let reference = body(&format!(": {selected}"));
        return Sample::new(
            in_function,
            width,
            "struct Flags { on: bool, pad: bool }".into(),
            params,
            result,
            PatternUse::ConstGuard(&body("")),
            reference,
        );
    }

    // Neither the unqualified constructor nor the widened result fixes N.
    // Both frontends must get it from the pattern, so do not hoist the RHS.
    let sign = if flags & 1 == 0 {
        'u'
    } else {
        value -= 1 << (bits - 1);
        's'
    };
    let (pattern, local) = if flags & 2 == 0 {
        ("data", "data")
    } else {
        ("data: v", "v")
    };
    let pad = if flags & 4 == 0 { ".." } else { "pad: _" };
    // A partial pattern supplies N while the RHS still determines M.
    let (formals, padding) = if flags & 8 == 0 {
        ("N: u32", "bool")
    } else {
        ("N: u32, M: u32", "uN[M]")
    };
    let functions = format!("struct Packet<{formals}> {{ data: {sign}N[N], pad: {padding} }}");
    let body = format!(
        r#"let Packet<{width}> {{ {pattern}, {pad} }} = Packet {{ data: {value}, pad: x == y }};
((!{local}) as {wide}, ({local} as {wide}) ^ (x as {wide}))"#
    );
    Sample::new(
        in_function,
        width,
        functions,
        params,
        result,
        PatternUse::Value(&body),
        body.clone(),
    )
}

// Reserve one quarter each for inference and malformed bindings.
const FIRST_INFERENCE: u8 = 128;
const FIRST_REJECTION: u8 = 192;
const CONTROL: &str = "Packet { right, left, .. } = p";
const REJECTIONS: &[(&str, &str)] = &[
    (CONTROL, "Packet { right, left } = p"),
    (CONTROL, "Packet { left, left: other, .. } = p"),
    (CONTROL, "Packet { left, unknown: _, .. } = p"),
    (CONTROL, "Packet { left, right: left, .. } = p"),
    (CONTROL, "Packet { .., left } = p"),
    (CONTROL, "Packet { left, .., .. } = p"),
    (CONTROL, "Packet { left: .., .. } = p"),
    (CONTROL, "Other { left, right, .. } = p"),
    (
        "Packet { meta, .. } = p",
        "Packet { meta: (seen, _), .. } = p",
    ),
    (
        "Packet { header, .. } = p",
        "Packet { header: Header { tag }, .. } = p",
    ),
    (
        "(packet, _) = (p, false)",
        "(Packet { left, .. }, _) = (p, false)",
    ),
];

/// Keep the result independent of every binder so another error cannot mask
/// acceptance of a malformed pattern. Check the same module without the defect.
fn check_rejection(case: u8, width: usize, in_function: bool) -> Result<(), String> {
    let members =
        format!("left: uN[{width}], right: uN[{width}], meta: (bool, u8), header: Header");
    let declarations = format!(
        "struct Header {{ tag: bool }}\nstruct Packet {{ {members} }}\nstruct Other {{ {members} }}"
    );
    let (control, invalid) = REJECTIONS[usize::from(case) % REJECTIONS.len()];
    for (binding, valid) in [(control, true), (invalid, false)] {
        let body = format!("let {binding}; true");
        let site = if in_function {
            format!("fn test_pattern(p: Packet) -> bool {{ {body} }}")
        } else {
            bx_source("p: Packet", "bool", &body)
        };
        let bx = format!("{declarations}\n{site}");
        let function = dslx_source("p: Packet", "bool", &body);
        check_sources(
            &bx,
            &format!("{declarations}\n{function}"),
            Some(valid),
            &[],
        )?;
    }
    Ok(())
}

/// Compare source acceptance for malformed patterns and execution for valid
/// ones.
pub fn check_struct_let_patterns(data: &[u8]) -> Result<(), String> {
    let [flags, width, count, order, mask, case] =
        std::array::from_fn(|i| data.get(i).copied().unwrap_or(0));
    let width = 1 + usize::from(width % 129);
    if case >= FIRST_REJECTION {
        check_rejection(case - FIRST_REJECTION, width, flags & 128 != 0)
    } else if case >= FIRST_INFERENCE {
        generate_inference(flags, width, count, case & 1 != 0).compare(input_seed(data))
    } else {
        generate(flags, width, count, order, mask).compare(input_seed(data))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        FIRST_INFERENCE, FIRST_REJECTION, REJECTIONS, check_struct_let_patterns, generate,
    };
    use xlsynth_pir::IrValue;

    #[test]
    fn generated_struct_patterns() -> Result<(), String> {
        for flags in [0, 31, 66, 128, 175, 255] {
            for mask in [0, 5, 10, 15, 16, 37] {
                check_struct_let_patterns(&[flags, 66, 2, flags, mask])?;
            }
        }
        for flags in [0, 128] {
            for case in 0..REJECTIONS.len() {
                check_struct_let_patterns(&[flags, 7, 0, 0, 0, FIRST_REJECTION + case as u8])?;
            }
        }
        Ok(())
    }

    #[test]
    fn pattern_arguments_constrain_unsized_fields() -> Result<(), String> {
        for site in [0, 128] {
            for (flags, width, raw) in [(0, 8, 1), (3, 1, 0), (13, 129, 255), (14, 65, 0)] {
                check_struct_let_patterns(&[site | flags, width - 1, raw, 0, 0, FIRST_INFERENCE])?;
            }
        }
        Ok(())
    }

    #[test]
    fn destructured_selectors_constrain_earlier_literals() -> Result<(), String> {
        for site in [0, 128] {
            for flags in 0..16 {
                check_struct_let_patterns(&[site | flags, 7, 1, 0, 0, FIRST_INFERENCE + 1])?;
            }
        }
        Ok(())
    }

    #[test]
    fn swapped_equal_width_bindings_are_observable() -> Result<(), Box<dyn std::error::Error>> {
        generate(0, 8, 0, 0, 0).compare(0)?;
        let input = IrValue::parse_typed("(bits[8]:0, bits[8]:1)")?;
        let reversed = IrValue::parse_typed("(bits[8]:1, bits[8]:0)")?;
        // A swap in either frontend must disagree with the other. If both
        // swap, only the independent projections can catch it.
        for (swap_bx, swap_dslx) in [(true, false), (false, true), (true, true)] {
            let mut sample = generate(0, 8, 0, 0, 0);
            let swap = |s: &str| s.replace("right: routed, left", "right: left, left: routed");
            if swap_bx {
                sample.bx = swap(&sample.bx);
            }
            if swap_dslx {
                sample.reference.body = swap(&sample.reference.body);
            }
            let error = sample.compare(0).unwrap_err();
            let bx = if swap_bx { &reversed } else { &input };
            let dslx = if swap_dslx { &reversed } else { &input };
            assert_eq!(
                error.lines().next().unwrap(),
                format!("Input {input}: BX returned ({bx}, {bx}), DSLX returned ({dslx}, {input})"),
                "{error}",
            );
        }
        Ok(())
    }
}
