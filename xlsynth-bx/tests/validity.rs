// SPDX-License-Identifier: Apache-2.0

use std::{error::Error, fs, path::Path};
use tempfile::tempdir;
use xlsynth_bx::{
    ImportOptions, ResetBehavior, ast::Type, check::ValidityRoot, check_editor_source,
    check_module, check_source_with_options, compile, empty_package, lower_module, parse_module,
};
use xlsynth_pir::{
    block_inline::inline_all_blocks_in_package,
    validity::{self, SignalKind},
};

const DELAY: &str = r#"
struct Word { valid: bool, data: u8 }
pub block delay2(clk, advance: bool, valid_in: bool, data_in: u8) -> Word {
    reg v0: bool = false;
    reg d0: u8;
    reg v1: bool = false;
    reg d1: u8;
    if advance {
        v0 := valid_in;
        d0 := data_in;
        v1 := v0;
        d1 := d0;
    }
    Word { valid: v1, data: d1 }
}
"#;

const RULES: &str = r#"
prove_validity!(delay2, {
    data_in: valid_in,
    d0: v0,
    d1: v1,
    out.data: out.valid,
});
"#;

#[test]
fn resolves_inputs_registers_and_result_without_changing_ir() -> Result<(), String> {
    let source = format!("{DELAY}{RULES}");
    let checked = check_module(&parse_module(&source)?)?;
    let rules = &checked.blocks()[0].validity;
    let [input, first, second, result] = rules.as_slice() else {
        panic!("expected four rules, got {rules:?}");
    };
    assert_eq!(input.data.root, ValidityRoot::Input("data_in".into()));
    assert_eq!(input.guard.root, ValidityRoot::Input("valid_in".into()));
    for (rule, d, v) in [(first, "d0", "v0"), (second, "d1", "v1")] {
        assert_eq!(rule.data.root, ValidityRoot::Register(d.into()));
        assert_eq!(rule.guard.root, ValidityRoot::Register(v.into()));
    }
    assert_eq!(result.data.root, ValidityRoot::Output);
    assert_eq!(result.data.indices, [1]);
    assert_eq!(result.guard.root, ValidityRoot::Output);
    assert_eq!(result.guard.indices, [0]);
    let forward = format!("{}{DELAY}", RULES.replace(": ", " when "));
    let other = check_module(&parse_module(&forward)?)?;
    assert_eq!(rules, &other.blocks()[0].validity);

    let lower = |s: &str| compile(s, empty_package("sample"), ResetBehavior::default());
    assert_eq!(lower(&source)?.to_string(), lower(DELAY)?.to_string());
    Ok(())
}

#[test]
fn port_only_rules_allow_nested_fields_and_contextual_when() -> Result<(), String> {
    let source = r#"
struct Frame { word: (bool, u8) }
block capture(clk, when: bool, x: u8) -> Frame {
    reg saved: (bool, u8);
    saved := (when, x);
    Frame { word: saved }
}
prove_validity!(capture, {
    x when when,
    out.word.1 when out.word.0,
});
"#;
    let checked = check_module(&parse_module(source)?)?;
    let [input, output] = checked.blocks()[0].validity.as_slice() else {
        panic!("only the two declared rules should be present");
    };
    assert_eq!(input.guard.root, ValidityRoot::Input("when".into()));
    assert_eq!(output.data.indices, [0, 1]);
    assert_eq!(output.guard.indices, [0, 0]);
    let package = lower_module(&checked, empty_package("sample"), ResetBehavior::default())?;
    let block = package.get_top_block().unwrap();
    assert_eq!(block.validity[1].data.name, "word");
    assert_eq!(block.validity[1].data.indices, [1]);
    assert_eq!(block.validity[1].guard.indices, [0]);
    Ok(())
}

#[test]
fn imported_rules_follow_each_concrete_specialization() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("stages.bx"),
        r#"
pub block hold<T>(clk, item: (u1, T)) -> (u1, T) {
    reg saved: (u1, T);
    saved := item;
    saved
}
prove_validity!(hold, { item.1: item.0, saved.1: saved.0, out.1: out.0 });
"#,
    )?;
    let source = r#"
use stages::hold;
pub block pair(clk, v: u1, x: u8, y: u16) -> ((u1, u8), (u1, u16)) {
    let a = hold((v, x));
    let b = hold((v, y));
    (a, b)
}
"#;
    let checked = check_source_with_options(
        source,
        &ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        },
    )?;
    let mut widths = Vec::new();
    for block in checked.blocks() {
        if block.name == "pair" {
            assert!(block.validity.is_empty());
        } else {
            assert_eq!(block.validity.len(), 3);
            let Type::Bits { width, .. } = block.validity[1].data.ty else {
                panic!("unresolved register payload");
            };
            widths.push(width);
        }
    }
    widths.sort();
    assert_eq!(widths, [8, 16]);
    let mut package = lower_module(&checked, empty_package("sample"), ResetBehavior::default())?;
    let children = validity::catalog(&package);
    assert_eq!(children.len(), 2);
    for (name, rules) in children {
        assert_eq!(rules.len(), 3);
        assert_eq!(rules[2].data.name, "out_1");
        assert_eq!(rules[2].guard.name, "out_0");
        validity::resolve(package.get_block(name).unwrap(), rules)?;
    }
    inline_all_blocks_in_package(&mut package)?;
    let top = package.get_top_block().unwrap();
    let rules = validity::resolve(top, &top.validity)?;
    assert_eq!(rules.len(), 2);
    assert_ne!(rules[0].data.node, rules[1].data.node);
    for rule in rules {
        assert_eq!(rule.data.path.kind, SignalKind::Register);
        assert_eq!(rule.data.node, rule.guard.node);
        assert_eq!(rule.data.path.indices, [1]);
        assert_eq!(rule.guard.path.indices, [0]);
    }
    Ok(())
}

#[test]
fn whole_result_rules_expand_and_stale_metadata_is_rejected() -> Result<(), String> {
    let lower = |s: &str| compile(s, empty_package("sample"), ResetBehavior::default());
    let annotated = lower(&format!(
        "{DELAY}prove_validity!(delay2, {{ out: advance }});"
    ))?;
    let outputs = &annotated.get_top_block().unwrap().validity;
    assert_eq!(outputs.len(), 2);
    assert_eq!(outputs[0].data.name, "valid");
    assert_eq!(outputs[1].data.name, "data");
    assert_eq!(outputs[0].guard, outputs[1].guard);

    let mut plain = lower(DELAY)?;
    let mut map = validity::ValidityMap::from([("delay2".into(), outputs.clone())]);
    map.insert("missing".into(), Vec::new());
    assert!(validity::attach(&mut plain, map.clone()).is_err());
    assert!(validity::catalog(&plain).is_empty());
    map.remove("missing");
    map.get_mut("delay2").unwrap()[0].guard.name = "data_in".into();
    assert!(validity::attach(&mut plain, map).is_err());
    assert!(validity::catalog(&plain).is_empty());
    Ok(())
}

#[test]
fn invalid_paths_report_the_offending_source_range() {
    for (rules, offending, reason) in [
        (
            "missing: v0",
            "missing",
            "expected a data input, register, or 'out'",
        ),
        ("out.bad: v1", "out.bad", "unknown field 'Word.bad'"),
        ("d0: d1", "d1", "guard must be bool, got u8"),
        ("d0: v0, d0: v1", "d0", "duplicate payload"),
        (
            "out.data: v1, out: advance",
            "out.data",
            "a parent payload already has a guard",
        ),
        ("v0: v0", "v0", "a guard must be unconditionally observable"),
        (
            "d0: out.valid, out: advance",
            "out.valid",
            "a guard must be unconditionally observable",
        ),
    ] {
        let source = format!("{DELAY}prove_validity!(delay2, {{ {rules} }});");
        let checked = check_editor_source(
            &source,
            Path::new("delay.bx"),
            &ImportOptions::default(),
            &Default::default(),
        );
        let [error] = checked.diagnostics.as_slice() else {
            panic!("expected one diagnostic for {rules}");
        };
        let span = error.span.unwrap();
        assert_eq!(&source[span.start..span.end], offending);
        assert_eq!(
            error.message,
            format!("block 'delay2': prove_validity! path '{offending}': {reason}")
        );
    }
}

#[test]
fn out_does_not_silently_shadow_a_register() -> Result<(), String> {
    let block = r#"
block capture(clk, x: u8, v: bool) -> (bool, u8) {
    reg out: u8;
    out := x;
    (v, out)
}
"#;
    check_module(&parse_module(block)?)?;
    let source = format!("{block}prove_validity!(capture, {{ out: v }});");
    assert_eq!(
        check_module(&parse_module(&source)?).unwrap_err(),
        "block 'capture': prove_validity! path 'out': 'out' is ambiguous with the block result"
    );
    Ok(())
}

#[test]
fn declarations_require_one_local_block_and_paths() {
    for source in [
        format!("{RULES}{DELAY}{RULES}"),
        format!("#![require_define_before_use]\n{RULES}{DELAY}"),
        format!("fn delay2() -> bool {{ true }}{RULES}"),
        format!("{DELAY}pub {RULES}"),
        format!("{DELAY}prove_validity!(delay2, {{}});"),
        format!("{DELAY}prove_validity!(delay2, {{ d0: v0 && advance }});"),
        format!("{DELAY}prove_validity!(delay2, {{ d0 v0 }});"),
    ] {
        assert!(parse_module(&source).is_err(), "{source}");
    }
}

#[test]
fn validity_submits_one_universal_query() -> Result<(), String> {
    use std::num::NonZeroUsize;
    use xlsynth_bx::invariant_prover::{
        InvariantMode, InvariantQueryResult, InvariantResult, check_invariant,
    };

    let suite = xlsynth_bx::prepare_validity_proof(
        &format!("{DELAY}{RULES}"),
        Path::new("delay.bx"),
        empty_package("delay"),
        ResetBehavior::default(),
        &ImportOptions::default(),
        true,
        None,
    )?;
    let proof = suite.properties.into_iter().next().unwrap().proof?;
    let mut calls = 0;
    let result = check_invariant(
        &proof,
        InvariantMode::Induction,
        NonZeroUsize::new(16).unwrap(),
        |query| {
            calls += 1;
            // Two copies of four registers and three inputs plus physical
            // reset. An initialization edge would add another frame of inputs.
            assert_eq!(query.get_top_fn().unwrap().params.len(), 16);
            Ok(InvariantQueryResult::Proved)
        },
    )?;
    assert_eq!(calls, 1);
    assert_eq!(result, InvariantResult::Proved { depth: 1 });
    Ok(())
}
