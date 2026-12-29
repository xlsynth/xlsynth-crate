// SPDX-License-Identifier: Apache-2.0

//! Compare static slice typing, constant folding and hardware evaluation
//! without using either frontend's normalization rules to generate widths.

use crate::eval::expr_eval::bx_source;
use crate::function_oracle::{
    DslxExecution, FunctionProgram, OBSERVATION, OBSERVE, compare_bx_program,
};
use crate::input_seed;
use xlsynth_bx::{check_module, parse_module};

/// Bias the endpoints towards both sides of the clipping boundaries while
/// varying their spelling independently, including either omitted endpoint.
fn bound(mode: u8, raw: u8, width: i32, ty: &str, name: &str, setup: &mut String) -> String {
    let value = match (mode >> 3) % 8 {
        0 => i32::from(raw as i8),
        1 => i32::from(raw),
        2 => -i32::from(raw),
        3 => width - i32::from(raw % 3) + 1,
        4 => -width + i32::from(raw % 3) - 1,
        5 => 0,
        6 => width,
        _ => -width,
    };
    match mode % 8 {
        0 | 1 => String::new(),
        2 | 3 => value.to_string(),
        4 => format!("{ty}:{value}"),
        5 => format!("({ty}:{} + 1)", value - 1),
        _ => {
            if mode % 8 == 6 {
                setup.push_str(&format!("const {name}: {ty} = {value};\n"));
            } else {
                setup.push_str(&format!("let {name} = {value};\n"));
            }
            name.into()
        }
    }
}

/// Observe both the inferred type and selected bits, including when the
/// result is empty or all zero. The BX-only allowance belongs on the callee.
pub fn check_static_slices(data: &[u8]) -> Result<(), String> {
    let [flags, width, start, limit, lo, hi] =
        std::array::from_fn(|i| data.get(i).copied().unwrap_or(0));
    let ty = ["s16", "s32", "s64", "sN[96]"][usize::from(flags >> 6)];
    let mut setup = String::new();
    let family = flags & 15;
    let valid = family < 10;
    let expression = match family {
        6 => {
            let mode = hi % 9;
            if mode < 7 {
                setup = format!("let N = {lo};\n");
            }
            let bound = match mode {
                0 => "-N",
                1 => "!N",
                2 => "N + N",
                3 => "if true { -N } else { 0 }",
                4 => "match true { true => -N, _ => 0 }",
                5 => "if true { !N } else { s16:0 }",
                6 => "match true { true => -N, _ => s16:0 }",
                7 => &format!("if true {{ let n = {lo}; !n }} else {{ s16:0 }}"),
                _ => &format!("if true {{ const N: s16 = {lo}; !N }} else {{ s16:0 }}"),
            };
            if start & 1 == 0 {
                format!("x[{bound}:]")
            } else {
                format!("x[:{bound}]")
            }
        }
        // An inferred binding keeps its initialized value, even if the other
        // endpoint supplies a narrow signed type at the reference.
        7 => {
            setup = format!("let START = {lo};\n");
            format!("x[START:s{}:-1]", 2 + hi % 7)
        }
        8 => {
            let size = 2 + lo % 7;
            let value = (1 << (size - 1)) | (hi >> (8 - size));
            setup = format!("let OFFSET = 0x{value:x};\n");
            if start & 1 == 0 {
                format!("x[OFFSET:s{size}:-1]")
            } else {
                format!("x[s{size}:0:OFFSET]")
            }
        }
        // Cross DSLX's signed 64-bit conversion boundary in both directions.
        9 | 10 => {
            let delta = if valid {
                i128::from(lo)
            } else {
                -1 - i128::from(lo)
            };
            let index = if start & 1 == 0 {
                i128::from(i64::MIN) + delta
            } else {
                i128::from(i64::MAX) - delta
            };
            if limit & 1 == 0 {
                format!("x[sN[96]:{index}:]")
            } else {
                format!("x[:sN[96]:{index}]")
            }
        }
        11 => "x[u32:0:]".into(),
        12 => "x[s16:0:s32:1]".into(),
        13 => "x[(x as s32):]".into(),
        14 => "x[:(x as s32)]".into(),
        15 => format!("(x as sN[{width}])[:]"),
        _ => {
            let a = bound(start, lo, width.into(), ty, "START", &mut setup);
            let b = bound(limit, hi, width.into(), ty, "LIMIT", &mut setup);
            let suffix = if flags & 16 != 0 { "[-5:]" } else { "" };
            format!("x[{a}:{b}]{suffix}")
        }
    };
    let word = format!("uN[{width}]");
    let params = format!("x: {word}");
    let signature = if flags & 32 == 0 {
        format!("cut({params})")
    } else {
        "cut<W: u32>(x: uN[W])".into()
    };
    let seed = input_seed(data);
    let cut = format!("fn {signature} -> {OBSERVATION} {{ {setup}observe({expression}) }}");
    let bits = format!("{seed:016x}").repeat(4);
    let folded = format!("const FOLDED = cut(uN[256]:0x{bits} as {word});");
    let functions = format!("{OBSERVE}\n{cut}\n{folded}");
    let body = "cut(x)";
    let block = bx_source(&params, OBSERVATION, body);
    let bx =
        format!("{OBSERVE}\n#[allow(static_slices, local_let_as_const)]\n{cut}\n{folded}\n{block}");
    let denied = format!("{OBSERVE}\n#[allow(local_let_as_const)]\n{cut}\n{folded}");
    if valid && check_module(&parse_module(&denied)?).is_ok() {
        return Err(format!(
            "BX accepted a static slice without permission:\n{denied}"
        ));
    }
    compare_bx_program(
        &bx,
        FunctionProgram {
            functions,
            params,
            result: OBSERVATION.into(),
            body: body.into(),
            valid: Some(valid),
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
    use super::check_static_slices;

    #[test]
    fn compare_static_slice_families() -> Result<(), String> {
        for flags in [
            0, 16, 32, 64, 128, 255, 6, 38, 7, 8, 9, 10, 11, 12, 13, 14, 15, 224,
        ] {
            for sample in [
                [flags, 0, 0, 0, 0, 0],
                [flags, 32, 2, 4, 0, 22],
                [flags, 97, 6, 0, 251, 0],
                [flags, 65, 5, 7, 24, 2],
                [flags, 8, 37, 30, 0, 0],
                [flags, 16, 2, 0, 5, 7],
                [flags, 16, 3, 0, 5, 8],
            ] {
                check_static_slices(&sample)?;
            }
        }
        Ok(())
    }
}
