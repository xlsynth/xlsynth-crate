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

/// Compare spellings in the same scope. Only one generated binding accepts a
/// type argument; no assumption is made about data arity in skipped bodies.
pub fn check_call_parametrics(data: &[u8]) -> Result<(), String> {
    let [kind, flags, context, width] = std::array::from_fn(|i| data.get(i).copied().unwrap_or(0));
    let binding = BINDINGS[usize::from(kind) % BINDINGS.len()];
    let ty = format!("u{}", width % 64 + 1);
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
    use super::{BINDINGS, check_call_parametrics};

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
}
