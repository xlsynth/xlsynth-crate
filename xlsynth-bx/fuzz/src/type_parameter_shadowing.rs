// SPDX-License-Identifier: Apache-2.0

//! Rename a generic item's type formal without changing any uses of its
//! shadowing local. Exercise both interpretations of the colon in BX.

use xlsynth_bx::{check_module, parse_module};

/// Specialize the same body with and without a name collision. Its local
/// can start a slice but cannot supply a literal's type, even if overwritten.
pub fn check_type_parameter_shadowing(data: &[u8]) -> Result<(), String> {
    let [flags, width, start, span] = std::array::from_fn(|i| data.get(i).copied().unwrap_or(0));
    let width = 2 + width % 128;
    let start = start % width;
    let limit = start + 1 + span % (width - start);
    let (item, clock) = if flags & 1 == 0 {
        ("block", "clk, ")
    } else {
        ("fn", "")
    };
    let bound = if flags & 2 == 0 {
        start.to_string()
    } else {
        format!("s32:{start}")
    };
    let family = (flags >> 2) & 7;
    // A single-name `let _` can hide a type even though it discards its value.
    let local = if family == 3 && flags & 128 != 0 {
        "_"
    } else {
        "T"
    };
    let (expr, bits, expected) = match family {
        0 => (format!("x[T:{limit}]"), limit - start, Outcome::Valid),
        1 => (format!("x[T:s32:{limit}]"), limit - start, Outcome::Valid),
        2 => ("x[T:]".into(), width - start, Outcome::Valid),
        // The checker never sees an overwritten annotation.
        3 => (format!("u8:({local}:0)"), 8, Outcome::ParseError),
        4 => ("u8:T[1]:0".into(), 8, Outcome::ParseError),
        _ => {
            let pattern = match family {
                5 => "T:0",
                6 => "T:0..=1",
                _ => "0..=T:1",
            };
            (
                format!("match x {{ {pattern} => 1, _ => 0 }}"),
                8,
                Outcome::TypeError,
            )
        }
    };
    // A value formal enables computed dimensions in block annotations.
    let (extra, expr) = if expected == Outcome::ParseError && flags & 64 != 0 {
        (", N: u32 = {u32:1}", format!("u8:uN[{expr}]:1"))
    } else {
        ("", expr)
    };
    let body = format!("let {local} = {bound}; {expr}");
    let body = if flags & 32 == 0 {
        body
    } else {
        format!("match x {{ _ => {{ {body} }} }}")
    };
    for formal in ["U", local] {
        let source = format!(
            r#"#[allow(static_slices, local_let_as_const)]
{item} cut<{formal}{extra}>({clock}x: {formal}) -> uN[{bits}] {{ {body} }}
block wrapper(clk, x: uN[{width}]) -> uN[{bits}] {{ let y = cut(x); y }}"#
        );
        let observed = match parse_module(&source) {
            Err(e) => (Outcome::ParseError, e),
            Ok(module) => match check_module(&module) {
                Err(e) => (Outcome::TypeError, e),
                Ok(_) => (Outcome::Valid, String::new()),
            },
        };
        if observed.0 != expected {
            return Err(format!("expected {expected:?}, got {observed:?}\n{source}"));
        }
    }
    Ok(())
}

/// Which phase must distinguish a slice from a misplaced type annotation.
#[derive(Debug, PartialEq)]
enum Outcome {
    Valid,
    ParseError,
    TypeError,
}

#[cfg(test)]
mod tests {
    use super::check_type_parameter_shadowing;

    #[test]
    fn local_colons_are_independent_of_the_hidden_formal() -> Result<(), String> {
        for flags in 0..=u8::MAX {
            check_type_parameter_shadowing(&[flags, 69, 3, 63])?;
        }
        Ok(())
    }
}
