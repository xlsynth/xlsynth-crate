// SPDX-License-Identifier: Apache-2.0

//! Move one expression across a BX let boundary without changing its consumer.

use crate::eval::expr_eval::{BlockEvaluator, bx_source};
use xlsynth_bx::{check_module, parse_module};

/// Each layer preserves the array length. Only annotated callbacks supply
/// an element type independently of the producer and the final consumer.
fn array_layer(choice: u8, lanes: String, word: &str) -> String {
    match choice & 7 {
        0 => lanes,
        1 => format!("({lanes}, true).0"),
        2 => format!("array_rev({lanes})"),
        3 => format!("map({lanes}, id)"),
        4 => format!("map({lanes}, |x| x)"),
        5 => format!("map({lanes}, |x: {word}| x)"),
        6 => format!("map({lanes}, |x| -> {word} {{ x }})"),
        _ => format!("[{lanes}][0]"),
    }
}

/// Independently choose the array producer, two layers around the extraction
/// site, and the use that may (or may not) determine the element type.
fn array_body([op, flags, seed, index, layers, site]: [u8; 6], extract: bool) -> (String, String) {
    let lo = seed % 4;
    let hi = 4 + (seed / 4) % 8;
    let inclusive = flags & 1 != 0;
    let dots = if inclusive { "..=" } else { ".." };
    let count = hi - lo + u8::from(inclusive);
    let sign = if flags & 2 == 0 { 'u' } else { 's' };
    let width = if flags & 4 == 0 {
        5 + (seed / 32) % 4
    } else {
        2
    };
    let word = format!("{sign}{width}");
    // Unlike a decimal endpoint, arithmetic needs its own width before a
    // result type can supply the element type.
    let limit = if flags & 8 == 0 {
        hi.to_string()
    } else {
        format!("({} + 2)", hi - 2)
    };
    // A lexical scope may add sequencing, but its result must retain both
    // literal evidence and the distinction between a minimum and a fixed type.
    let scoped = site & 2 != 0;
    let limit = if scoped && extract {
        format!("({{ let outer = {{ let inner = {limit}; inner }}; outer }})")
    } else {
        limit
    };
    let (mut lanes, count) = match flags >> 6 {
        0 => (format!("({lo}{dots}{limit})"), count),
        1 if inclusive => (
            format!("(if true {{ [{lo}, {limit}] }} else {{ [{hi}, {lo}] }})"),
            2,
        ),
        1 => (format!("[{lo}, {limit}]"), 2),
        2 => (format!("({word}:{lo}{dots}{limit})"), count),
        _ => (format!("[{word}:{lo}, {limit}]"), 2),
    };
    let mut prefix = String::new();
    if site & 1 != 0 {
        prefix = format!("let original = {lanes};");
        lanes = "original".into();
    }
    let mut cut = |position, expr: String| {
        if extract && !scoped && site / 4 % 3 == position {
            prefix.push_str(&format!(" let extracted = {expr};"));
            "extracted".to_owned()
        } else {
            expr
        }
    };
    let lanes = cut(0, lanes);
    let lanes = cut(1, array_layer(layers, lanes, &word));
    let lanes = cut(2, array_layer(layers >> 4, lanes, &word));
    let (result, expr) = match op % 5 {
        0 => (format!("{word}[{count}]"), lanes),
        1 => {
            let item = format!("{lanes}[{}]", index % count);
            let sum = if flags & 16 == 0 {
                format!("{item} + {word}:1")
            } else {
                format!("{word}:1 + {item}")
            };
            (word, sum)
        }
        2 => (
            format!("(u32, {word}[{count}])"),
            format!("let xs = {lanes}; let n = array_size(xs); (n, xs)"),
        ),
        3 => ("u32".into(), format!("array_size({lanes})")),
        _ => ("(u32, u32)".into(), format!("shape({lanes})")),
    };
    (result, format!("{prefix} {expr}"))
}

/// Keep a width witness independent of the cut: an untyped inline argument
/// need not supply the same generic specialization as a named value.
fn scalar_body(
    [op, flags, seed, call, projection, site]: [u8; 6],
    extract: bool,
) -> (String, String) {
    // The largest possible inclusive range has 32 elements.
    let width = 3 + seed % 3;
    let typed = |n: u8| {
        if flags & 4 == 0 {
            format!("u{width}:{n}")
        } else {
            format!("encode(uN[{}]:{})", 1 << width, 1 << n)
        }
    };
    let n = 1 + (seed / 3) % 3;
    let mut prefix = String::new();
    let mut suffix = String::new();
    let operand = match flags & 3 {
        0 => format!("({n} + {})", typed(0)),
        1 => typed(n),
        _ => {
            let raw = if flags & 3 == 3 {
                suffix = format!("let _: u{width} = raw;");
                n.to_string()
            } else {
                typed(n)
            };
            prefix = format!("let raw = {raw}; let alias = raw;");
            "alias".into()
        }
    };
    let mut cut = |position, expr: String| {
        if extract && site % 4 == position {
            prefix.push_str(&format!(" let extracted = {expr};"));
            "extracted".to_owned()
        } else {
            expr
        }
    };
    let x = cut(
        0,
        match seed / 9 % 3 {
            0 => operand,
            1 => format!("(!{operand})"),
            _ => format!("({operand} + 2)"),
        },
    );
    let x = cut(
        1,
        match call % 6 {
            0 => x,
            1 => format!("id({x})"),
            2 => format!("pass({x})"),
            3 => format!("rev({x})"),
            4 => format!("clz({x})"),
            _ => format!("ctz({x})"),
        },
    );
    let x = match projection % 3 {
        0 => cut(2, x),
        1 => format!("{}.0", cut(2, format!("({x}, true)"))),
        _ => format!("{}[0]", cut(2, format!("[{x}, 0]"))),
    };
    let bound = |n: u8| {
        if flags & 8 == 0 {
            n.to_string()
        } else {
            typed(n)
        }
    };
    let x = match op % 5 {
        0 => cut(3, x),
        1 => cut(3, format!("({x} << 1)")),
        2 => cut(3, format!("({x} >> 1)")),
        3 => format!("{}[0]", cut(3, format!("({x}..=({} + 2))", bound(3)))),
        _ => format!("array_size({})", cut(3, format!("({}..={x})", bound(0)))),
    };
    let result = if op % 5 == 4 {
        "u32".into()
    } else {
        format!("u{width}")
    };
    let peer = if op % 5 == 4 {
        "u32:1".into()
    } else {
        typed(1)
    };
    let sum = if flags & 16 == 0 {
        format!("{x} + {peer}")
    } else {
        format!("{peer} + {x}")
    };
    (result, format!("{prefix} let y = {sum}; {suffix} y"))
}

/// Exercise the same inference paths in a block and in a pure helper.
fn source(choices: [u8; 6], extract: bool) -> String {
    let (result, body) = if choices[0] % 10 < 5 {
        scalar_body(choices, extract)
    } else {
        array_body(choices, extract)
    };
    // Extracting an endpoint intentionally turns it into a captured let.
    // Permit that spelling in both samples to isolate type inference.
    let capture = if matches!(choices[0] % 10, 3 | 4) {
        "#[allow(local_let_as_const)] "
    } else {
        ""
    };
    let sample = if choices[1] & 32 == 0 {
        format!("{capture}{}", bx_source("", &result, &body))
    } else {
        format!(
            "{capture}fn probe() -> {result} {{ {body} }}\n{}",
            bx_source("", &result, "probe()")
        )
    };
    format!(
        r#"fn id<T>(x: T) -> T {{ x }}
fn pass<N: u32>(x: uN[N]) -> uN[N] {{ x }}
fn shape<W: u32, N: u32>(x: uN[W][N]) -> (u32, u32) {{ (W, N) }}
{sample}"#
    )
}

/// Both programs must parse. Only typechecking may reject a generated pair.
pub fn check_let_extraction(data: &[u8]) -> Result<(), String> {
    let choices = std::array::from_fn(|i| data.get(i).copied().unwrap_or(0));
    let inline = source(choices, false);
    let extracted = source(choices, true);
    let compare = || {
        let a = check_module(&parse_module(&inline)?);
        let b = check_module(&parse_module(&extracted)?);
        match (a, b) {
            (Ok(a), Ok(b)) => {
                let left = BlockEvaluator::lower(&a, &inline)?.evaluate(&[])?;
                let right = BlockEvaluator::lower(&b, &extracted)?.evaluate(&[])?;
                if left != right {
                    return Err(format!(
                        "inline returned {left}, extracted returned {right}"
                    ));
                }
                Ok(())
            }
            // Descending ranges, unsized arithmetic bounds and overly narrow
            // element types can legitimately fail in both forms.
            (Err(_), Err(_)) => Ok(()),
            (a, b) => Err(format!(
                "inline error: {:?}, extracted error: {:?}",
                a.err(),
                b.err()
            )),
        }
    };
    compare().map_err(|e| format!("{e}\nInline:\n{inline}\nExtracted:\n{extracted}"))
}

#[cfg(test)]
mod tests {
    use super::{check_let_extraction, source};
    use xlsynth_bx::{check_module, parse_module};

    #[test]
    fn concrete_operands_reach_evaluation_at_every_cut() -> Result<(), String> {
        for op in 0..5 {
            for site in 0..4 {
                let choices = [op, 1, 21, 1, site, site];
                check_module(&parse_module(&source(choices, false))?)?;
                check_let_extraction(&choices)?;
            }
        }
        Ok(())
    }

    #[test]
    fn range_extraction_exercises_valid_and_invalid_contexts() -> Result<(), String> {
        for op in 5..10 {
            for flags in [0, 35, 4, 8] {
                for site in 0..4 {
                    let choices = [op, flags, 6, 2, site % 2, site];
                    let inline = source(choices, false);
                    let checked = check_module(&parse_module(&inline)?);
                    let valid = flags != 8 && (flags != 4 || op >= 8);
                    assert_eq!(checked.is_ok(), valid, "{inline}: {:?}", checked.err());
                    check_let_extraction(&choices)?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn composed_arrays_reach_evaluation_for_every_consumer() -> Result<(), String> {
        // Cross every consumer (including array_size and shape) with bare
        // ranges, array literals and conditionals. Check acceptance explicitly:
        // the metamorphic comparison alone would also allow two rejections.
        for op in 5..10 {
            for flags in [0, 64, 65, 128, 192] {
                for (layers, site) in [
                    (2, 0),    // Extract the producer under array_rev.
                    (3, 0),    // Named identity.
                    (4, 0),    // Inferred lambda.
                    (5, 0),    // Annotated parameter.
                    (6, 0),    // Annotated result.
                    (0x32, 4), // Extract array_rev under a named map.
                    (0x23, 8), // Extract the entire reversed map.
                    (0x52, 0), // Annotated map of an inline reversal.
                    (0x24, 4), // Extract an inferred map under array_rev.
                    (0x71, 8), // Compose tuple and array projections.
                ] {
                    let choices = [op, flags, 102, 0, layers, site];
                    let inline = source(choices, false);
                    check_module(&parse_module(&inline)?).map_err(|e| format!("{e}\n{inline}"))?;
                    check_let_extraction(&choices)?;
                }
            }
        }
        Ok(())
    }
}
