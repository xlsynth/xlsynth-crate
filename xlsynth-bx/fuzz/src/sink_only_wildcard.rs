// SPDX-License-Identifier: Apache-2.0

//! Exercise discard patterns and references independently of DSLX's handling
//! of underscore-named types and helpers.

use xlsynth_bx::{check_module, parse_module};

/// Replace a named binding by a discard. Keeping a reference to the discarded
/// name must be a syntax error, even when the expression is never evaluated.
pub fn check_sink_only_wildcard(data: &[u8]) -> Result<(), String> {
    let [flags, width] = std::array::from_fn(|i| data.get(i).copied().unwrap_or(0));
    let bits = 1 + width % 129;
    let (item, clock) = if flags & 8 == 0 {
        ("block", "clk, ")
    } else {
        ("fn", "")
    };
    for (binding, read) in [("_item", "_item"), ("_", "x"), ("_", "_")] {
        let expr = match flags & 7 {
            0 => format!("let {binding} = x; {read}"),
            1 => format!("let (_, {binding}) = (x, x); {read}"),
            2 => format!("map([x], |{binding}| {read})[0]"),
            3 => format!("for (_, {binding}) in [x] {{ {read} }}(x)"),
            4 => format!("unroll_for! (_, {binding}) in u32:0..1 {{ {read} }}(x)"),
            5 => format!("match x {{ {binding} => {read} }}"),
            6 => format!("let {binding}: _Word = x; {read}"),
            _ => format!("let {binding} = x; match x {{ _ => {read} }}"),
        };
        let source =
            format!("type _Word = uN[{bits}]; {item} run({clock}x: _Word) -> _Word {{ {expr} }}");
        check(&source, read == "_")?;
    }

    for name in ["_Named", "_"] {
        let role = (flags >> 4) & 7;
        let expr = match role {
            0 => format!("id<{name}>(x)"),
            1 => format!("x as {name}"),
            2 => format!("_Named:({name}:0)"),
            3 => format!("{name}:0"),
            4 => format!("{name}(x)"),
            5 => format!("map([x], {name})[0]"),
            6 => format!("apply<{name}>(x)"),
            _ => format!("{name}<>(x)"),
        };
        let expr = if flags & 128 == 0 {
            expr
        } else {
            format!("const if false {{ {expr} }} else {{ x }}")
        };
        let declaration = if role < 4 {
            format!("type _Named = uN[{bits}];")
        } else {
            format!("fn _Named(x: uN[{bits}]) -> uN[{bits}] {{ x }}")
        };
        let source = format!(
            r#"{declaration}
fn id<T>(x: T) -> T {{ x }}
fn apply<F: fn(uN[{bits}]) -> uN[{bits}]>(x: uN[{bits}]) -> uN[{bits}] {{ F(x) }}
{item} run({clock}x: uN[{bits}]) -> uN[{bits}] {{ let _ = x; {expr} }}"#
        );
        check(&source, name == "_")?;
    }
    Ok(())
}

/// Reject wildcard reads during parsing and check each legal control fully.
fn check(source: &str, reject: bool) -> Result<(), String> {
    match parse_module(source) {
        Err(_) if reject => Ok(()),
        Ok(_) if reject => Err(format!("accepted wildcard reference:\n{source}")),
        parsed => parsed
            .and_then(|m| check_module(&m).map(|_| ()))
            .map_err(|e| format!("{e}\n{source}")),
    }
}

#[cfg(test)]
mod tests {
    use super::check_sink_only_wildcard;

    #[test]
    fn sweep_wildcard_positions() -> Result<(), String> {
        for flags in 0..=u8::MAX {
            check_sink_only_wildcard(&[flags, 71])?;
        }
        Ok(())
    }
}
