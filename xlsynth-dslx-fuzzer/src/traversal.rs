// SPDX-License-Identifier: Apache-2.0

//! Small ordinary functions whose entire input domain fits in one bytecode run.

use crate::SourceModule;

pub const INPUTS: [(bool, bool); 4] = [(false, false), (false, true), (true, false), (true, true)];

/// Independent result for one input. A failed assertion has no return value.
/// Some repeat/omission rules have no agreed count, so compare the engines
/// directly for those visits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Expected {
    pub value: Option<bool>,
    pub visits: Option<[usize; 2]>,
}

impl Expected {
    fn returned(value: bool) -> Self {
        Self {
            value: Some(value),
            visits: Some([0, 0]),
        }
    }

    fn marked(value: bool, first: usize, second: usize) -> Self {
        Self {
            value: Some(value),
            visits: Some([first, second]),
        }
    }
}

/// Original source tree, with the entry file last, and its exhaustive oracle.
#[derive(Debug)]
pub struct TraversalCase {
    pub family: &'static str,
    pub modules: Vec<SourceModule>,
    pub expected: [Expected; 4],
    pub allow_nonexhaustive: bool,
}

impl TraversalCase {
    fn new(family: &'static str, declarations: &str, body: &str, expected: [Expected; 4]) -> Self {
        let text = format!("{declarations}pub fn main(x: bool, y: bool) -> bool {{ {body} }}\n");
        Self {
            family,
            modules: vec![SourceModule {
                name: "sample".into(),
                text,
            }],
            expected,
            allow_nonexhaustive: false,
        }
    }
}

/// Put the same observable call directly in a child expression or bind it
/// first. Repeating a value and repeating the evaluation can differ.
fn aggregate(kind: u8, flags: u8, size: usize) -> TraversalCase {
    let bound = flags & 1 != 0;
    let checked = flags & 2 != 0;
    let assertion = if checked {
        r#"assert!(v, "traversal_assert"); "#
    } else {
        ""
    };
    let mut declarations =
        format!("fn mark(v: bool) -> bool {{ trace_fmt!(\"visit_a\"); {assertion}v }}\n");
    let (family, call, use_site) = match kind {
        0 => (
            "ellipsis",
            "mark(x)",
            format!("let a: bool[{size}] = [BASE, ...]; a[y as u32]"),
        ),
        1 => {
            let fields = (0..size)
                .map(|i| format!("f{i}: bool"))
                .collect::<Vec<_>>()
                .join(", ");
            let values = (0..size)
                .map(|i| format!("f{i}: field"))
                .collect::<Vec<_>>()
                .join(", ");
            declarations.push_str(&format!(
                "struct S {{ {fields} }}\nfn make(v: bool) -> S {{ let field = mark(v); S {{ {values} }} }}\n"
            ));
            (
                "struct_splat",
                "make(x)",
                "S { f0: y, ..BASE }.f1".to_string(),
            )
        }
        2 => (
            "array_size",
            "[mark(x), y]",
            "array_size(BASE) == u32:2".to_string(),
        ),
        _ => (
            "select_ellipsis",
            "mark(x)",
            format!("priority_sel(u{size}:1, bool[{size}]:[BASE, ...], y)"),
        ),
    };
    let body = if bound {
        format!("let a0 = {call}; {}", use_site.replace("BASE", "a0"))
    } else {
        use_site.replace("BASE", call)
    };
    // As in the array_size contract, an inline operand supplies only its
    // type. An explicit binding always runs the call.
    let evaluated = bound || kind != 2;
    let expected = INPUTS.map(|(x, _)| Expected {
        value: (!checked || !evaluated || x).then_some(kind == 2 || x),
        visits: bound.then_some([1, 0]),
    });
    TraversalCase::new(family, &declarations, &body, expected)
}

/// Distinguish branches with separate markers, even when they return the same
/// bit. A checked first marker must fail only on a reached false argument.
fn guarded(kind: u8, flags: u8, length: usize) -> TraversalCase {
    let checked = flags & 2 != 0;
    let assertion = if checked {
        "assert!(v, \"traversal_assert\"); "
    } else {
        ""
    };
    let declarations = format!(
        "fn first(v: bool) -> bool {{ trace_fmt!(\"visit_a\"); {assertion}v }}\n\
         fn second(v: bool) -> bool {{ trace_fmt!(\"visit_b\"); v }}\n"
    );
    let inverted = flags & 1 != 0;
    let guard = if inverted { "!y" } else { "y" };
    let (family, body) = match kind {
        0 => ("discard", format!("let _ = first(x); second({guard})")),
        1 => (
            "nested_guard",
            format!(
                "if {guard} {{ match x {{ true => second(!x), _ => first(x) }} }} else {{ second(x) }}"
            ),
        ),
        _ => (
            "loop_guard",
            format!(
                "for (i, acc): (u32, bool) in u32:0..u32:{length} {{\n\
             if (i as bool) == ({guard}) {{ acc ^ first(x) }} else {{ second(!acc) }}\n\
             }}(x)"
            ),
        ),
    };
    let expected = INPUTS.map(|(x, y)| {
        let select = y ^ inverted;
        let mut observation = match kind {
            0 => Expected::marked(select, 1, 1),
            1 if select && !x => Expected::marked(false, 1, 0),
            1 => Expected::marked(x && !select, 0, 1),
            _ => {
                let first = (length + usize::from(!select)) / 2;
                let second = length - first;
                let toggles = second + if x { first } else { 0 };
                Expected::marked(x ^ (toggles % 2 == 1), first, second)
            }
        };
        if checked && !x && observation.visits.is_some_and(|counts| counts[0] > 0) {
            observation.value = None;
        }
        observation
    });
    TraversalCase::new(family, &declarations, &body, expected)
}

/// Exercise calls reachable only through the address of a slice or index.
fn address(slice: bool, flags: u8) -> TraversalCase {
    let flip = flags & 2 != 0;
    let block = flags & 8 != 0;
    let imported = !block && flags & 4 != 0;
    let checked = flags & 16 != 0;
    let arg = if block { "y" } else { "i" };
    let effect = if checked {
        format!(r#"assert!({arg}, "traversal_assert")"#)
    } else {
        r#"trace_fmt!("visit_a")"#.into()
    };
    let helper = format!("pub fn addr<F: bool>(i: bool) -> u32 {{ {effect}; (i ^ F) as u32 }}\n");
    let (declarations, call) = if block {
        let index = if flip { "!y" } else { "y" };
        ("", format!("{{ {effect}; {index} }}"))
    } else if imported {
        ("import offset;\n", format!("offset::addr<{flip}>(y)"))
    } else {
        (helper.as_str(), format!("addr<{flip}>(y)"))
    };
    let (binding, index) = if flags & 1 != 0 {
        (format!("let j = {call}; "), "j")
    } else {
        (String::new(), call.as_str())
    };
    let (family, body) = if slice {
        ("slice_start", format!("{binding}((!x) ++ x)[{index}+:u1]"))
    } else {
        ("array_index", format!("{binding}[x, !x][{index}]"))
    };
    let mut case = TraversalCase::new(
        family,
        declarations,
        &body,
        INPUTS.map(|(x, y)| Expected {
            value: (!checked || y).then_some(x ^ y ^ flip),
            visits: Some([usize::from(!checked), 0]),
        }),
    );
    if imported {
        case.modules.insert(
            0,
            SourceModule {
                name: "offset".into(),
                text: helper,
            },
        );
    }
    case
}

/// A successful name pattern returning its own name always returns the
/// subject, whether the language binds the name or compares it for equality.
fn pattern(flags: u8) -> TraversalCase {
    let (binding, name) = match flags & 3 {
        0 => ("", "y"),
        1 => ("let local = y; ", "local"),
        2 => ("", "fresh"),
        _ => ("const C = true; ", "C"),
    };
    let constant_body = flags & 4 != 0;
    let result = if constant_body { "true" } else { name };
    let fallback = if flags & 8 != 0 || name == "C" {
        if constant_body {
            ", _ => true"
        } else {
            ", _ => x"
        }
    } else {
        ""
    };
    let mut case = TraversalCase::new(
        "name_pattern",
        "",
        &format!("{binding}match x {{ {name} => {result}{fallback} }}"),
        INPUTS.map(|(x, _)| Expected::returned(constant_body || x)),
    );
    case.allow_nonexhaustive = fallback.is_empty() && matches!(name, "y" | "local");
    case
}

/// Observe a constant argument via folding and a runtime argument via a call.
/// Swapping a shadowing block for a renamed binding preserves the result.
fn folded(flags: u8) -> TraversalCase {
    let name = if flags & 1 == 0 { "n" } else { "m" };
    let argument = flags & 2 != 0;
    let block = format!("{{ let {name} = !n; {name} }}");
    let expression = if flags & 4 == 0 {
        format!("({block}) ^ n")
    } else {
        format!("match false {{ true => {block}, _ => n }}")
    };
    let declarations =
        format!("fn read(n: bool) -> bool {{ {expression} }}\nconst K = read({argument});\n");
    TraversalCase::new(
        "folded_scope",
        &declarations,
        "if x { K } else { read(y) }",
        INPUTS.map(|(x, y)| Expected::returned(flags & 4 == 0 || if x { argument } else { y })),
    )
}

/// Consume the same lexical expression as an ordinary index, a range bound,
/// a slice bound or a specialization argument. The low bit selects y or x.
fn folded_index(flags: u8) -> TraversalCase {
    let name = if flags & 1 == 0 { "n" } else { "m" };
    let outer = u8::from(flags & 2 != 0);
    let inner = 1 - outer;
    let block = format!("{{ let {name} = u32:{inner}; {name} }}");
    let (expression, select_x) = if flags & 4 == 0 {
        (format!("({block}) ^ n"), true)
    } else {
        (
            format!("match false {{ true => {block}, _ => n }}"),
            outer == 1,
        )
    };
    let (family, declarations, select) = match (flags >> 4) & 3 {
        0 => ("range_index", "", "(x ++ y)[(v..=v)[0]+:u1]"),
        1 => ("slice_bound", "", "(x ++ y)[v as s32:(v as s32) + s32:1]"),
        2 => (
            "specialized_index",
            "fn pick<N: u32>(a: bool, b: bool) -> bool { (a ++ b)[N+:u1] }\n",
            "pick<{v}>(x, y)",
        ),
        _ => ("runtime_index", "", "(x ++ y)[v+:u1]"),
    };
    TraversalCase::new(
        family,
        declarations,
        &format!("let n = u32:{outer}; let v = {expression}; {select}"),
        INPUTS.map(|(x, y)| Expected::returned(if select_x { x } else { y })),
    )
}

/// Vary the module and value parameter independently at the second call.
fn specialization(flags: u8) -> TraversalCase {
    let first = flags & 1 != 0;
    let second = flags & 2 != 0;
    let shared = flags & 4 != 0;
    let (imports, other) = if shared {
        ("import left;\n", "left")
    } else {
        ("import left;\nimport right;\n", "right")
    };
    let a = format!("left::pick<{first}>(x)");
    let b = format!("{other}::pick<{second}>(x)");
    let body = if flags & 8 == 0 {
        format!("if y {{ {a} }} else {{ {b} }}")
    } else {
        format!("if !y {{ {b} }} else {{ {a} }}")
    };
    let mut case = TraversalCase::new(
        "specialization",
        imports,
        &body,
        INPUTS.map(|(x, y)| Expected::returned(x ^ if y { first } else { second ^ !shared })),
    );
    case.modules.insert(
        0,
        SourceModule {
            name: "left".into(),
            text: "pub fn pick<F: bool>(v: bool) -> bool { v ^ F }\n".into(),
        },
    );
    if !shared {
        case.modules.insert(
            1,
            SourceModule {
                name: "right".into(),
                text: "pub fn pick<F: bool>(v: bool) -> bool { !(v ^ F) }\n".into(),
            },
        );
    }
    case
}

/// Decode a traversal family, independent spelling choices and a bounded size.
pub fn generate(data: &[u8]) -> TraversalCase {
    let family = data.first().copied().unwrap_or(4) % 12;
    let flags = data.get(1).copied().unwrap_or_default();
    let size = usize::from(data.get(2).copied().unwrap_or(1) % 7);
    let mut case = match family {
        0..=3 => aggregate(family, flags, size + 2),
        4..=6 => guarded(family - 4, flags, size),
        7 | 8 => address(family == 7, flags),
        9 => pattern(flags),
        10 if flags & 8 != 0 => folded_index(flags),
        10 => folded(flags),
        _ => specialization(flags),
    };
    for (depth, &choice) in data.iter().skip(3).take(4).enumerate() {
        wrap(&mut case, depth, choice);
    }
    case
}

/// Compose child calls inside independent visiting contexts. Swapping operands
/// permutes the truth table, while an inactive arm suppresses all child events.
fn wrap(case: &mut TraversalCase, depth: usize, choice: u8) {
    let entry = case.modules.last_mut().expect("generated entry module");
    let name = format!("stage_{depth}");
    entry.text = entry
        .text
        .replacen("pub fn main(", &format!("fn {name}("), 1);
    if choice & 4 != 0 {
        case.expected.swap(1, 2);
    }
    let args = if choice & 4 != 0 { "y, x" } else { "x, y" };
    let call = format!("{name}({args})");
    let body = match choice % 4 {
        0 => format!("if x {{ {call} }} else {{ y }}"),
        1 => format!("match y {{ false => {call}, _ => !x }}"),
        2 => format!("let _ = {call}; x ^ y"),
        _ => format!("for (_, acc): (u32, bool) in u32:0..u32:2 {{ acc ^ {call} }}(x)"),
    };
    entry.text.push_str(&format!(
        "pub fn main(x: bool, y: bool) -> bool {{ {body} }}\n"
    ));
    for ((x, y), obs) in INPUTS.into_iter().zip(&mut case.expected) {
        match choice % 4 {
            0 if !x => *obs = Expected::returned(y),
            1 if y => *obs = Expected::returned(!x),
            2 => obs.value = obs.value.map(|_| x ^ y),
            3 => {
                // Two XORs with the same bit cancel, but both calls execute.
                obs.value = obs.value.map(|_| x);
                obs.visits = obs.visits.map(|counts| counts.map(|n| n * 2));
            }
            _ => {} // A selected child contributes its original observation.
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folded_consumers_and_renamed_controls_select_the_same_bit() {
        for consumer in [0x08, 0x18, 0x28, 0x38] {
            for (flags, select_x) in [(0, true), (2, true), (4, false), (6, true)] {
                let case = generate(&[10, consumer | flags]);
                let control = generate(&[10, consumer | flags | 1]);
                assert_eq!(case.expected, control.expected);
                assert_eq!(
                    case.expected,
                    INPUTS.map(|(x, y)| Expected::returned(if select_x { x } else { y }))
                );
            }
        }
    }

    #[test]
    fn swapped_guard_masks_failure_and_discard_preserves_it() {
        // First swap the arguments to the checked call, then guard it by x.
        let case = generate(&[4, 2, 0, 6, 0]);
        assert_eq!(case.expected[0], Expected::returned(false));
        assert_eq!(case.expected[1], Expected::returned(true));
        assert_eq!(case.expected[2].value, None);
        assert_eq!(case.expected[3], Expected::marked(false, 1, 1));
    }

    #[test]
    fn repeated_call_cancels_value_but_multiplies_both_visits() {
        let case = generate(&[4, 0, 0, 3, 3]);
        assert_eq!(
            case.expected,
            INPUTS.map(|(x, _)| Expected::marked(x, 4, 4))
        );
    }

    #[test]
    fn checked_slice_start_and_hoisted_control_have_identical_semantics() {
        let direct = generate(&[7, 0x18]);
        let bound = generate(&[7, 0x19]);
        assert_eq!(direct.expected, bound.expected);
        assert_eq!(
            direct.expected.map(|obs| obs.value),
            [None, Some(true), None, Some(false)]
        );
        assert_eq!(
            direct.modules[0].text,
            r#"pub fn main(x: bool, y: bool) -> bool { ((!x) ++ x)[{ assert!(y, "traversal_assert"); y }+:u1] }
"#
        );
    }
}
