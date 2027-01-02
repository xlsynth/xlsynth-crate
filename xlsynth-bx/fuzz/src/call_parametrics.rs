// SPDX-License-Identifier: Apache-2.0

//! Check call spelling and specialization against a known lexical binding.

use std::fs;
use tempfile::tempdir;
use xlsynth_bx::{ImportOptions, check_source_with_options};

/// The binding at the call site, independent of any other declaration of its
/// name.
#[derive(Clone, Copy, PartialEq)]
enum Binding {
    Concrete,
    Template,
    Imported,
    Formal,
    Forward,
    Builtin(&'static str),
}

const BINDINGS: [Binding; 8] = [
    Binding::Concrete,
    Binding::Template,
    Binding::Imported,
    Binding::Formal,
    Binding::Builtin("map"),
    Binding::Builtin("fold"),
    Binding::Builtin("rfold"),
    Binding::Forward,
];

/// Adding a declaration hidden by the callee's lexical binding must not
/// change acceptance or which error is reported, even in a linked library.
fn check_hidden_callee(kind: u8, flags: u8, context: u8, ty: &str) -> Result<(), String> {
    let hidden = match kind % 4 {
        0 => format!("fn f<G: fn({ty}) -> {ty}>(x: {ty}) -> {ty} {{ G(x) }}"),
        1 => format!("block f<N: u32>(clk, x: {ty}) -> {ty} {{ x }}"),
        2 => "fn f<T>(x: T) -> T { x }".to_string(),
        _ => format!("fn f(x: {ty}, y: {ty}) -> {ty} {{ x + y }}"),
    };
    let trips = (flags >> 2) & 1;
    let suffix = ["", "<>", "<1>", "<a>"][usize::from(context % 4)];
    // None of the local declarations introduces parametric slots. Only
    // the selected body needs a callable value.
    let (header, index, valid_call) = match flags % 4 {
        0 => (
            format!("fn run(x: {ty}) -> {ty} {{ let f = x;"),
            "_",
            trips == 0,
        ),
        1 => (
            format!("block run(clk, x: {ty}) -> {ty} {{"),
            "f",
            trips == 0,
        ),
        2 => (
            format!("block run(clk, f: {ty}) -> {ty} {{ let x = f;"),
            "_",
            trips == 0,
        ),
        _ => (
            format!("fn run<f: fn({ty}) -> {ty}>(x: {ty}) -> {ty} {{"),
            "_",
            true,
        ),
    };
    let argument = if context & 4 == 0 { "a" } else { "missing" };
    let call = if flags % 4 == 3 && context & 16 != 0 {
        format!("map([{argument}], f{suffix})[0]")
    } else {
        format!("f{suffix}({argument})")
    };
    let body = if flags % 4 == 3 && context % 128 >= 32 {
        let (item, clock) = if trips == 0 {
            ("fn", "")
        } else {
            ("block", "clk, ")
        };
        let width = if context & 8 == 0 {
            format!("const if true {{ u32:8 }} else {{ {call} }}")
        } else {
            format!("unroll_for! (_, acc) in u8:0..u8:0 {{ {call} }}(u32:8)")
        };
        if context & 64 == 0 {
            format!(
                "{item} run<f: fn({ty}) -> {ty}>({clock}a: {ty}, x: uN[{width}]) -> bool {{ true }}"
            )
        } else {
            format!(
                "const a = {ty}:0; {item} run<f: fn({ty}) -> {ty}, G: fn(uN[{width}]) -> u8>({clock}x: {ty}) -> bool {{ true }}"
            )
        }
    } else if flags % 4 == 2 && context % 32 >= 8 {
        // A signature dimension sees the preceding input even when no
        // concrete data is available to evaluate the call.
        let item = if context & 16 == 0 {
            "fn run("
        } else {
            "block run(clk, "
        };
        let selected = trips != 0;
        format!(
            "{item}f: {ty}, a: {ty}, x: uN[const if {selected} {{ {call} }} else {{ u32:8 }}]) -> bool {{ true }}"
        )
    } else if flags % 4 == 3 && context & 8 != 0 {
        // A default sees earlier formals but not the body scope.
        let (item, clock) = if flags & 4 == 0 {
            ("fn", "")
        } else {
            ("block", "clk, ")
        };
        let default = format!("const if true {{ a }} else {{ {call} }}");
        format!(
            "{item} run<a: {ty}, f: fn({ty}) -> {ty}, n: {ty} = {{{default}}}>({clock}x: {ty}) -> {ty} {{ x }}"
        )
    } else {
        format!("{header} unroll_for! ({index}, a) in u8:0..u8:{trips} {{ {call} }}(x) }}")
    };
    check_hidden_binding(
        &body,
        &format!("{hidden}\n{body}"),
        flags & 8 != 0,
        valid_call && matches!(suffix, "" | "<>") && argument == "a",
    )
}

/// Renaming a callback shadowed by a default's local must not affect replay
/// of that default when the enclosing function or block is specialized.
fn check_default_scope(flags: u8, context: u8, ty: &str) -> Result<(), String> {
    let (item, clock) = if flags & 1 == 0 {
        ("fn", "")
    } else {
        ("block", "clk, ")
    };
    let active = flags & 4 != 0;
    let suffix = ["", "<>", "<1>", "<F>"][usize::from(context % 4)];
    let call = format!("F{suffix}({ty}:0)");
    let expression = if flags & 2 == 0 {
        format!("const if {active} {{ {call} }} else {{ {ty}:1 }}")
    } else {
        let trips = u8::from(active);
        format!("unroll_for! (_, a) in u8:0..u8:{trips} {{ {call} }}({ty}:1)")
    };
    let source = |formal: &str| {
        format!(
            r#"fn id(x: {ty}) -> {ty} {{ x }}
{item} run<{formal}: fn({ty}) -> {ty}, N: {ty} = {{{{
    let F = {ty}:0;
    let y = {expression};
    y
}}}}>({clock}x: {ty}) -> {ty} {{ N }}
pub block sample(clk, x: {ty}) -> {ty} {{ let y = run<id>(x); y }}"#
        )
    };
    check_hidden_binding(
        &source("G"),
        &source("F"),
        flags & 8 != 0,
        !active && matches!(suffix, "" | "<>"),
    )
}

/// Empty parametrics must not let a hidden extern displace a local
/// type's conversions, either in a direct call or as a map callback.
fn check_conversion_scope(flags: u8, context: u8, ty: &str) -> Result<(), String> {
    let source = |suffix: &str| {
        let unpack = if flags & 1 == 0 {
            format!("[chip::from_bits{suffix}(x)]")
        } else {
            format!("map([x], chip::from_bits{suffix})")
        };
        format!(
            r#"#[derive(FromBits, ToBits)] struct Word {{ x: {ty} }}
fn run(x: {ty}) -> {ty} {{
    type chip = Word;
    let words = {unpack};
    map(words, chip::to_bits{suffix})[0]
}}"#
        )
    };
    let suffix = ["", "<>", "::<>"][usize::from(context % 3)];
    let hidden = format!(
        "extern fn chip::from_bits() -> bool; extern fn chip::to_bits() -> bool;\n{}",
        source(suffix)
    );
    check_hidden_binding(&source(""), &hidden, flags & 8 != 0, true)
}

/// A local hides a module qualifier even if only the name, not the
/// signature, is needed. A still earlier formal cannot affect the result.
fn check_qualified_scope(flags: u8, context: u8, ty: &str) -> Result<(), String> {
    let active = flags & 1 != 0;
    let local = if flags & 2 == 0 { "chip" } else { "data" };
    let call = match context % 3 {
        0 => "chip::step(x)",
        1 => "map([x], chip::step)[0]",
        _ => "apply<chip::step>(x)",
    };
    let (result, body) = if context % 4 == 3 {
        // The map element, unlike a fold parameter, enters scope before
        // its own type annotation.
        let width = format!("const if false {{ {call} }} else {{ u32:8 }}");
        (
            "u8",
            format!("map([u8:0], |{local}: uN[{width}]| {local})[0]"),
        )
    } else {
        let expr = if flags & 4 == 0 {
            format!("const if {active} {{ {call} }} else {{ x }}")
        } else {
            let trips = u8::from(active);
            format!("unroll_for! (_, a) in u8:0..u8:{trips} {{ {call} }}(x)")
        };
        (ty, format!("let {local} = x; {expr}"))
    };
    let source = |formal: &str| {
        format!(
            r#"extern fn chip::step(x: {ty}) -> {ty};
fn apply<F: fn({ty}) -> {ty}>(x: {ty}) -> {ty} {{ F(x) }}
fn run<{formal}: fn({ty}) -> {ty}>(x: {ty}) -> {result} {{ {body} }}"#
        )
    };
    let visible = local != "chip";
    check_hidden_binding(
        &source("F"),
        &source(if visible { "G" } else { "chip" }),
        flags & 8 != 0,
        visible,
    )
}

/// A named element shadows a formal inside its annotation. A discarded
/// element leaves even an underscore-named helper or type alias visible.
fn check_map_element(flags: u8, ty: &str) -> Result<(), String> {
    let imported = flags & 8 != 0;
    if flags & 1 == 0 {
        let suffix = if flags & 2 == 0 { "" } else { "<>" };
        let source = |name: &str| {
            format!(
                r#"fn run<N: T, T: type = uN[map([u32:8],
    |{name}: uN[const if true {{ u32:32 }} else {{ {name}{suffix}() }}]| {name})[u32:0]]>() -> T {{ N }}
const GOOD = run<7>();"#
            )
        };
        check_hidden_binding(&source("v"), &source("N"), imported, true)
    } else {
        let separator = if flags & 2 == 0 { "" } else { "::" };
        if flags & 4 != 0 {
            // A function input is a declaration, unlike a lambda wildcard.
            let params = if flags & 16 == 0 {
                format!("(_: {ty})")
            } else {
                "<_: u32>()".into()
            };
            let body = format!("fn run{params} -> {ty} {{ map([{ty}:0], _{separator}<1>)[0] }}");
            let hidden = format!("fn _<A: u32>(x: {ty}) -> {ty} {{ x }}\n{body}");
            return check_hidden_binding(&body, &hidden, imported, false);
        }
        if flags & 16 != 0 {
            // Capturing the argument scope must preserve the type in both
            // lambda annotations when the element is discarded.
            let source = |element: &str| {
                format!(
                    r#"fn first(xs: {ty}[1]) -> {ty} {{ xs[0] }}
fn run(x: {ty}) -> {ty} {{
    first({{ type _ = {ty}; map([x], |{element}: _| -> _ {{ x }}) }})
}}"#
                )
            };
            return check_hidden_binding(&source("v"), &source("_"), imported, true);
        }
        let source = |element: &str| {
            format!(
                r#"fn _<A: u32, B: u32>(x: {ty}) -> {ty} {{ x }}
block run(clk, xs: {ty}[1]) -> {ty}[1] {{
    map(xs, |{element}| map([{ty}:0], _{separator}<1, 2>)[u32:0])
}}"#
            )
        };
        check_hidden_binding(&source("v"), &source("_"), imported, true)
    }
}

/// A shadowed import cannot make a call parse as a struct constructor.
fn check_hidden_import(flags: u8, ty: &str) -> Result<(), String> {
    let dir = tempdir().map_err(|e| e.to_string())?;
    let mut options = ImportOptions::default();
    options.additional_search_paths.push(dir.path());
    let separator = if flags & 1 == 0 { "" } else { "::" };
    let call = format!("library::F{separator}<{ty}>(x)");
    // Overwritten annotations resolve only the head, not its members.
    let discarded = flags & 2 != 0;
    let body = if discarded {
        format!("{ty}:(uN[{call}]:0)")
    } else {
        call
    };
    let source = format!("use library; fn run(library: {ty}, x: {ty}) -> {ty} {{ {body} }}");
    let check = |item| -> Result<Option<String>, String> {
        fs::write(dir.path().join("library.bx"), item).map_err(|e| e.to_string())?;
        Ok(check_source_with_options(&source, &options).err())
    };
    let function = check("pub fn F<T>(x: T) -> T { x }")?;
    let record = check("pub struct F<T> { value: T }")?;
    if function != record || function.is_none() != discarded {
        return Err(format!(
            "unexpected hidden import: {function:?} vs {record:?}\n{source}"
        ));
    }
    Ok(())
}

/// Compare both acceptance and the diagnostic in the same root or library.
fn check_hidden_binding(
    body: &str,
    source: &str,
    imported: bool,
    valid: bool,
) -> Result<(), String> {
    let mut options = ImportOptions::default();
    let dir = if imported {
        Some(tempdir().map_err(|e| e.to_string())?)
    } else {
        None
    };
    if let Some(dir) = &dir {
        options.additional_search_paths.push(dir.path());
    }
    let check = |source: &str| -> Result<Option<String>, String> {
        let root = if let Some(dir) = &dir {
            fs::write(dir.path().join("library.bx"), source).map_err(|e| e.to_string())?;
            "use library;"
        } else {
            source
        };
        Ok(check_source_with_options(root, &options).err())
    };
    let baseline = check(body)?;
    if baseline.is_none() != valid {
        return Err(format!(
            "unexpected baseline (imported={imported}): {baseline:?}\n{body}"
        ));
    }
    let actual = check(source)?;
    if baseline != actual {
        return Err(format!(
            "hidden declaration changed resolution (imported={imported}): {baseline:?} -> {actual:?}\n{source}"
        ));
    }
    Ok(())
}

/// Typed intrinsic spellings and the operands they ordinarily accept.
const TYPED_CALLS: [(&str, &str); 5] = [
    ("bit_count", ""),
    ("element_count", ""),
    ("decode", "u1:0"),
    ("checked_cast", "u1:0"),
    ("widening_cast", "u1:0"),
];

/// Renaming a struct type formal to a typed intrinsic must not turn a
/// non-callable binding into the intrinsic or expose a helper's signature.
fn check_struct_scope(flags: u8, context: u8, ty: &str) -> Result<(), String> {
    let (intrinsic, argument) = TYPED_CALLS[usize::from(flags) % TYPED_CALLS.len()];
    let annotation = if context & 1 == 0 { "" } else { ": type" };
    let separator = if context & 2 == 0 { "" } else { "::" };
    let helper = format!("fn {intrinsic}<N: u32>() -> u32 {{ N }}");
    let (before, after): (&str, &str) = match (context >> 2) % 3 {
        0 => ("", ""),
        1 => (&helper, ""),
        _ => ("", &helper),
    };
    for name in ["T", intrinsic] {
        let source = format!(
            "{before}\nstruct S<{name}{annotation}> {{ data: uN[{name}{separator}<{ty}>({argument})] }}\n{after}"
        );
        let error = check_source_with_options(&source, &ImportOptions::default()).err();
        let expected = format!("struct 'S': '{name}' names a type parameter here");
        if error.as_ref() != Some(&expected) {
            return Err(format!("expected {expected}, got {error:?}\n{source}"));
        }
    }
    Ok(())
}

/// Compare spellings in the same scope. Only one generated binding accepts a
/// type argument; no assumption is made about data arity in skipped bodies.
pub fn check_call_parametrics(data: &[u8]) -> Result<(), String> {
    let [kind, flags, context, width] = std::array::from_fn(|i| data.get(i).copied().unwrap_or(0));
    let ty = format!("u{}", width % 64 + 1);
    if kind & 16 != 0 {
        return match kind % 8 {
            0 | 5 => check_default_scope(flags, context, &ty),
            1 => check_struct_scope(flags, context, &ty),
            2 => check_qualified_scope(flags, context, &ty),
            3 => check_hidden_import(flags, &ty),
            6 => check_conversion_scope(flags, context, &ty),
            _ => check_map_element(flags, &ty),
        };
    }
    if kind & 8 != 0 {
        return check_hidden_callee(kind, flags, context, &ty);
    }
    let binding = BINDINGS[usize::from(kind) % BINDINGS.len()];
    let context = context % 4;
    let callback = flags & 1 != 0;
    let shadow = flags & 2 != 0;
    let concrete = format!("fn id(x: {ty}) -> {ty} {{ x }}");
    let mut options = ImportOptions::default();
    let dir;
    let mut after = String::new();
    let mut formals = String::new();
    let (name, before) = match binding {
        Binding::Concrete => ("id", concrete),
        Binding::Template => ("id", "fn id<T>(x: T) -> T { x }".into()),
        Binding::Imported => {
            dir = tempdir().map_err(|e| e.to_string())?;
            fs::write(dir.path().join("native.x"), format!("pub {concrete}"))
                .map_err(|e| e.to_string())?;
            options.additional_search_paths.push(dir.path());
            if flags & 4 == 0 {
                ("native::id", "use native;".into())
            } else {
                ("id", "use native::id;".into())
            }
        }
        Binding::Formal => {
            let mut before = concrete;
            if shadow {
                before.push_str("\nfn F<T>(x: T) -> T { x }");
            }
            formals = format!("<F: fn({ty}) -> {ty}>");
            after = format!("fn test(x: {ty}) -> {ty} {{ run<id>(x) }}");
            ("F", before)
        }
        Binding::Forward => {
            let names = [
                "id",
                "zero!",
                "all_ones!",
                "decode",
                "bit_count",
                "element_count",
                "widening_cast",
                "checked_cast",
            ];
            let name = names[usize::from(flags) % names.len()];
            after = format!("fn {name}(x: {ty}) -> {ty} {{ x }}");
            (name, String::new())
        }
        Binding::Builtin(name) => {
            if shadow {
                after = format!("struct {name}<T> {{ data: T }}");
            }
            (
                name,
                format!("fn add(a: {ty}, b: {ty}) -> {ty} {{ a + b }}"),
            )
        }
    };

    let explicit = format!("<{ty}>");
    for suffix in ["", "<>", "::<>", &explicit] {
        // Overwritten dimensions only resolve names. Nonempty type lists on
        // forward calls can select a typed intrinsic instead of the helper.
        if (context == 3 || binding == Binding::Forward) && suffix == explicit {
            continue;
        }
        let call = match binding {
            Binding::Builtin("map") => format!("map{suffix}([a], rev)[0]"),
            Binding::Builtin(_) => format!("{name}{suffix}([a], a, add)"),
            Binding::Forward => format!("{name}{suffix}(a)"),
            _ if callback => format!("map([a], {name}{suffix})[0]"),
            _ => format!("{name}{suffix}(a)"),
        };
        let body = match context {
            0 => format!("let a = x; {call}"),
            3 if binding != Binding::Forward => format!("let a = x; {ty}:(uN[{call}]:1)"),
            n => format!("unroll_for! (_, a) in u8:0..u8:{} {{ {call} }}(x)", n - 1),
        };
        let source = if binding == Binding::Forward {
            format!(
                "#[allow(combinational_block)] block run(clk, x: {ty}) -> {ty} {{ {body} }}\n{after}"
            )
        } else {
            format!("{before}\nfn run{formals}(x: {ty}) -> {ty} {{ {body} }}\n{after}")
        };
        let checked = check_source_with_options(&source, &options);
        if suffix != explicit || binding == Binding::Template {
            checked.map_err(|e| format!("{e}\n{source}"))?;
        } else if checked.is_ok() {
            return Err(format!(
                "accepted a type argument on a non-template:\n{source}"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{BINDINGS, TYPED_CALLS, check_call_parametrics};

    #[test]
    fn sweep_shadowed_defaults() -> Result<(), String> {
        for flags in 0..16 {
            for context in 0..4 {
                check_call_parametrics(&[16, flags, context, 7])?;
            }
        }
        Ok(())
    }

    #[test]
    fn sweep_struct_scopes() -> Result<(), String> {
        for flags in 0..TYPED_CALLS.len() as u8 {
            for context in 0..12 {
                check_call_parametrics(&[17, flags, context, 7])?;
            }
        }
        Ok(())
    }

    #[test]
    fn sweep_hidden_declarations() -> Result<(), String> {
        for kind in 8..12 {
            for flags in 0..16 {
                let contexts = match flags % 4 {
                    2 => 24,
                    3 => 96,
                    _ => 8,
                };
                for context in 0..contexts {
                    check_call_parametrics(&[kind, flags, context, 7])?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sweep_call_scopes() -> Result<(), String> {
        for kind in 0..BINDINGS.len() as u8 {
            for flags in 0..8 {
                for context in 0..4 {
                    check_call_parametrics(&[kind, flags, context, 7])?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sweep_qualified_scopes() -> Result<(), String> {
        for flags in 0..16 {
            for context in 0..4 {
                check_call_parametrics(&[18, flags, context, 7])?;
            }
        }
        for flags in [0, 1, 8, 9] {
            for context in 0..3 {
                check_call_parametrics(&[22, flags, context, 7])?;
            }
        }
        Ok(())
    }

    #[test]
    fn sweep_hidden_imports() -> Result<(), String> {
        for flags in 0..4 {
            check_call_parametrics(&[19, flags, 0, 7])?;
        }
        Ok(())
    }

    #[test]
    fn sweep_map_elements() -> Result<(), String> {
        for flags in [
            0, 1, 2, 3, 5, 7, 8, 9, 10, 11, 13, 15, 17, 21, 23, 25, 29, 31,
        ] {
            check_call_parametrics(&[20, flags, 0, 7])?;
        }
        Ok(())
    }
}
