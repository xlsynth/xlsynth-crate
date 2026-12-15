// SPDX-License-Identifier: Apache-2.0

#[path = "validity/inference.rs"]
mod inference;

use std::{error::Error, fs, num::NonZeroUsize, path::Path};
use tempfile::tempdir;
use xlsynth_bx::invariant_prover::{
    InvariantMode, InvariantQueryResult, InvariantResult, check_invariant,
};
use xlsynth_bx::{
    ImportOptions, ResetBehavior, ast::Type, check::ValidityRoot, check_editor_source,
    check_module, check_source_with_options, compile, empty_package, lower_module, parse_module,
};
use xlsynth_pir::{
    IrValue,
    block_inline::inline_all_blocks_in_package,
    ir_eval::{FnEvalResult, eval_fn_in_package},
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
    input data_in when valid_in,
    output out.data when out.valid,
});
"#;

#[test]
fn resolves_only_ports_and_infers_both_stages_without_changing_ir() -> Result<(), String> {
    let source = format!("{DELAY}{RULES}");
    let checked = check_module(&parse_module(&source)?)?;
    let rules = &checked.blocks()[0].validity;
    let [input, result] = rules.as_slice() else {
        panic!("expected two port rules, got {rules:?}");
    };
    assert_eq!(input.data.root, ValidityRoot::Input("data_in".into()));
    assert_eq!(input.guard.root, ValidityRoot::Input("valid_in".into()));
    assert_eq!(result.data.root, ValidityRoot::Output);
    assert_eq!(result.data.indices, [1]);
    assert_eq!(result.guard.root, ValidityRoot::Output);
    assert_eq!(result.guard.indices, [0]);
    let forward = format!("{RULES}{DELAY}");
    let other = check_module(&parse_module(&forward)?)?;
    assert_eq!(rules, &other.blocks()[0].validity);

    let lower = |s: &str| compile(s, empty_package("sample"), ResetBehavior::default());
    let annotated = lower(&source)?;
    assert_eq!(annotated.to_string(), lower(DELAY)?.to_string());
    let block = annotated.get_top_block().unwrap();
    let rules = validity::resolve(block, &block.validity)?;
    let [_, _, first, second] = rules.as_slice() else {
        panic!("expected two port rules and two inferred rules, got {rules:?}");
    };
    for (rule, d, v) in [(first, "d0", "v0"), (second, "d1", "v1")] {
        assert_eq!(rule.data.path.kind, SignalKind::Register);
        assert_eq!(rule.data.path.name, d);
        assert_eq!(rule.guard.path.kind, SignalKind::Register);
        assert_eq!(rule.guard.path.name, v);
    }
    Ok(())
}

#[test]
fn port_rules_allow_nested_fields_and_contextual_keywords() -> Result<(), String> {
    let source = r#"
struct Frame { word: (bool, u8) }
block capture(clk, when: bool, input: u8) -> Frame {
    reg saved: (bool, u8);
    saved := (when, input);
    Frame { word: saved }
}
prove_validity!(capture, {
    input input when when,
    output out.word.1 when out.word.0,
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
    let state = &block.validity[2];
    assert_eq!(state.data.name, "saved");
    assert_eq!(state.data.indices, [1]);
    assert_eq!(state.guard.name, "saved");
    assert_eq!(state.guard.indices, [0]);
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
prove_validity!(hold, { input item.1 when item.0, output out.1 when out.0 });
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
            assert_eq!(block.validity.len(), 2);
            let Type::Bits { width, .. } = block.validity[1].data.ty else {
                panic!("unresolved output payload");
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
        assert_eq!(rules[1].data.name, "out_1");
        assert_eq!(rules[1].guard.name, "out_0");
        assert_eq!(rules[2].data.kind, SignalKind::Register);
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
        "{DELAY}prove_validity!(delay2, {{ output out when advance }});"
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
            "input missing when valid_in",
            "missing",
            "expected a data input or 'out'",
        ),
        (
            "output out.bad when out.valid",
            "out.bad",
            "unknown field 'Word.bad'",
        ),
        (
            "input advance when data_in",
            "data_in",
            "guard must be bool, got u8",
        ),
        (
            "input data_in when valid_in, input data_in when advance",
            "data_in",
            "duplicate payload",
        ),
        (
            "input d0 when valid_in",
            "d0",
            "register validity is inferred, not declared",
        ),
        (
            "input data_in when v0",
            "v0",
            "register validity is inferred, not declared",
        ),
        (
            "output out.data when v1",
            "v1",
            "register validity is inferred, not declared",
        ),
        (
            "input data_in when out.valid",
            "out.valid",
            "an input guard must be a data input",
        ),
        (
            "output out.data when out.valid, output out when advance",
            "out.data",
            "a parent payload already has a guard",
        ),
        (
            "input valid_in when valid_in",
            "valid_in",
            "a guard must be unconditionally observable",
        ),
        (
            "output out.data when out.valid, output out.valid when advance",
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
    let source = format!("{block}prove_validity!(capture, {{ output out when v }});");
    assert_eq!(
        check_module(&parse_module(&source)?).unwrap_err(),
        "block 'capture': prove_validity! path 'out': 'out' is ambiguous with the block result"
    );
    Ok(())
}

#[test]
fn validity_rules_require_when_instead_of_colon() {
    let source = format!(
        r#"prove_validity!(delay2, {{
    input data_in: valid_in,
}});{DELAY}"#
    );
    assert_eq!(
        parse_module(&source).unwrap_err(),
        "2:18: expected 'when', found ':'"
    );
}

#[test]
fn declarations_require_one_local_block_and_paths() {
    for source in [
        format!("{RULES}{DELAY}{RULES}"),
        format!("#![require_define_before_use]\n{RULES}{DELAY}"),
        format!("fn delay2() -> bool {{ true }}{RULES}"),
        format!("{DELAY}pub {RULES}"),
        format!("{DELAY}prove_validity!(delay2, {{}});"),
        format!("{DELAY}prove_validity!(delay2, {{ data_in when valid_in }});"),
        format!("{DELAY}prove_validity!(delay2, {{ out.data when out.valid }});"),
        format!("{DELAY}prove_validity!(delay2, {{ register d0 when v0 }});"),
        format!("{DELAY}prove_validity!(delay2, {{ input out.data when valid_in }});"),
        format!("{DELAY}prove_validity!(delay2, {{ output data_in when out.valid }});"),
        format!("{DELAY}prove_validity!(delay2, {{ input data_in when valid_in && advance }});"),
        format!("{DELAY}prove_validity!(delay2, {{ input data_in valid_in }});"),
    ] {
        assert!(parse_module(&source).is_err(), "{source}");
    }
}

#[test]
fn validity_submits_one_universal_query() -> Result<(), String> {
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

#[test]
fn linked_register_rules_cannot_depend_on_declaration_order() -> Result<(), String> {
    let child = r#"
pub block child(clk, x: bool) -> bool {
    reg d: bool;
    reg v: bool;
    reg w: bool;
    d := x;
    v := x;
    w := x;
    d && v && w
}
"#;
    let parent = r#"
extern block child(clk, x: bool) -> bool;
pub block parent(clk, x: bool, valid: bool) -> bool {
    let value = child(x);
    value
}
prove_validity!(parent, { input x when valid });
"#;
    // Linked PIR metadata bypasses the BX frontend.
    let mut package = compile(child, empty_package("linked"), ResetBehavior::default())?;
    let state = |name: &str| validity::SignalPath {
        kind: SignalKind::Register,
        name: name.into(),
        indices: Vec::new(),
    };
    let original = validity::ValidityRule {
        data: state("d"),
        guard: state("v"),
    };
    let mut conflicting = original.clone();
    conflicting.guard.name = "w".into();
    package
        .get_block_mut("child")
        .unwrap()
        .validity
        .push(original);
    for reverse in [false, true] {
        let mut linked = package.clone();
        let rules = &mut linked.get_block_mut("child").unwrap().validity;
        rules.push(conflicting.clone());
        if reverse {
            rules.reverse();
        }
        let error = xlsynth_bx::prepare_validity_proof(
            parent,
            Path::new("parent.bx"),
            linked,
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
            Some("parent"),
        )
        .err()
        .expect("duplicate register rule must be rejected");
        assert!(error.contains("duplicate validity payload"), "{error}");
    }
    Ok(())
}

#[test]
fn sidecars_reject_overlapping_fields_and_hidden_guards() -> Result<(), String> {
    let mut package = compile(
        r#"
pub block capture(clk, req: (bool, bool), valid: bool) -> bool {
    reg saved: bool;
    saved := valid && req.0 && req.1;
    saved
}
prove_validity!(capture, { input req.1 when req.0 });
"#,
        empty_package("sample"),
        ResetBehavior::default(),
    )?;
    let field = package.get_top_block().unwrap().validity[0].clone();
    let mut whole = field.clone();
    whole.data.indices.clear();
    whole.guard.name = "valid".into();
    whole.guard.indices.clear();
    let mut hidden = whole.clone();
    hidden.data.indices.push(0);
    for (extra, reason) in [
        (whole, "overlapping validity payload"),
        (hidden, "unconditionally observable"),
    ] {
        for rules in [
            vec![field.clone(), extra.clone()],
            vec![extra.clone(), field.clone()],
        ] {
            let map = validity::ValidityMap::from([("capture".into(), rules)]);
            let error = validity::attach(&mut package, map).unwrap_err();
            assert!(error.contains(reason), "{error}");
            assert_eq!(
                package.get_top_block().unwrap().validity,
                std::slice::from_ref(&field)
            );
        }
    }
    Ok(())
}

#[test]
fn validity_replay_identifies_the_failing_assertion_and_copy() -> Result<(), String> {
    let source = r#"pub block capture(clk, valid: bool, data: bool) -> bool {
    assert!(valid == valid, "identity");
    assert!(valid, "requires_valid");
    data
}
prove_validity!(capture, { input data when valid, output out when valid });
"#;
    let suite = xlsynth_bx::prepare_validity_proof(
        source,
        Path::new("capture.bx"),
        empty_package("sample"),
        ResetBehavior::default(),
        &ImportOptions::default(),
        true,
        None,
    )?;
    let proof = suite.properties.into_iter().next().unwrap().proof?;
    // Unequal valid bits make the validity premise false. The assertion
    // must still be checked and replayed on the offending side.
    for (left, right, side) in [(false, true, "left"), (true, false, "right")] {
        let result = check_invariant(
            &proof,
            InvariantMode::Induction,
            NonZeroUsize::MIN,
            |query| {
                let model = [left, right, false, false].map(IrValue::bool).to_vec();
                let FnEvalResult::Success(result) =
                    eval_fn_in_package(query, query.get_top_fn().unwrap(), &model)
                else {
                    return Err("assertion query did not evaluate".into());
                };
                assert_eq!(result.value, IrValue::bool(false));
                Ok(InvariantQueryResult::Counterexample(model))
            },
        )?;
        let InvariantResult::Disproved { trace } = result else {
            panic!("{result:?}")
        };
        assert!(
            trace.contains(&format!("IR assertion '{side}_requires_valid' failed")),
            "{trace}"
        );
        assert!(trace.contains("capture.bx:3:5"), "{trace}");
    }
    Ok(())
}
