// SPDX-License-Identifier: Apache-2.0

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
    data_in when valid_in,
    out.data when out.valid,
});
"#;

#[test]
fn a_two_stage_pipeline_keeps_only_declared_ports_without_changing_ir() -> Result<(), String> {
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
    let [input, output] = rules.as_slice() else {
        panic!("expected only the two declared ports, got {rules:?}");
    };
    assert_eq!(input.data.path.kind, SignalKind::Input);
    assert_eq!(input.data.path.name, "data_in");
    assert_eq!(input.guard.path.name, "valid_in");
    assert_eq!(output.data.path.kind, SignalKind::Output);
    assert_eq!(output.data.path.name, "data");
    assert_eq!(output.guard.path.name, "valid");
    Ok(())
}

#[test]
fn explicit_state_rules_resolve_renamed_registers_without_changing_ir() -> Result<(), String> {
    let source = r#"
struct Output { valid: bool, data: (u8, u8) }
pub block design(clk, load: bool, x: u8) -> Output {
    reg valid: bool = false;
    reg data: (u8, u8);
    valid := load;
    if load { data := (x, x); }
    Output { valid, data }
}
"#;
    let annotated = format!(
        r#"{source}
prove_validity!(design, {{
    x when load,
    state data.0 when valid,
    out.data when out.valid,
}});
"#
    );
    let checked = check_module(&parse_module(&annotated)?)?;
    let rule = &checked.blocks()[0].validity[1];
    assert_eq!(rule.data.root, ValidityRoot::Register("data".into()));
    assert_eq!(rule.data.indices, [0]);
    assert_eq!(rule.guard.root, ValidityRoot::Register("valid".into()));
    let package = lower_module(&checked, empty_package("sample"), ResetBehavior::default())?;
    let plain = compile(source, empty_package("sample"), ResetBehavior::default())?;
    assert_eq!(plain.to_string(), package.to_string());
    let top = package.get_top_block().unwrap();
    let rules = validity::resolve(top, &top.validity)?;
    let fields: Vec<_> = rules
        .iter()
        .filter(|r| r.data.path.kind == SignalKind::Register)
        .map(|r| (r.data.path.to_string(), r.guard.path.to_string()))
        .collect();
    // The other field has identical wiring, but is not a declared lemma.
    assert_eq!(fields, [("data__1.0".into(), "valid__1".into())]);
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
    input when when,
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
    assert_eq!(block.validity.len(), 2);
    Ok(())
}

#[test]
fn validity_distinguishes_a_port_named_state_from_a_state_lemma() -> Result<(), String> {
    let source = r#"
block capture(clk, state: u8, output: bool) -> (bool, u8) {
    reg when: u8;
    reg ready: bool = false;
    when := state;
    ready := output;
    (ready, when)
}
prove_validity!(capture, {
    state when output,
    state when when ready,
    out.1 when out.0,
});
"#;
    let checked = check_module(&parse_module(source)?)?;
    let [input, lemma, output] = checked.blocks()[0].validity.as_slice() else {
        panic!("expected one input, one state lemma and one output");
    };
    assert_eq!(input.data.root, ValidityRoot::Input("state".into()));
    assert_eq!(lemma.data.root, ValidityRoot::Register("when".into()));
    assert_eq!(output.data.root, ValidityRoot::Output);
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
prove_validity!(hold, {
    item.1 when item.0,
    out.1 when out.0,
    state saved.1 when saved.0,
});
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
        "{DELAY}prove_validity!(delay2, {{ out when advance }});"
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
            "missing when valid_in",
            "missing",
            "expected a data input, register, or 'out'",
        ),
        (
            "out.bad when out.valid",
            "out.bad",
            "unknown field 'Word.bad'",
        ),
        (
            "advance when data_in",
            "data_in",
            "guard must be bool, got u8",
        ),
        (
            "data_in when valid_in, data_in when advance",
            "data_in",
            "duplicate payload",
        ),
        (
            "data_in when valid_in, d0 when v0",
            "d0",
            "register payloads require the 'state' prefix",
        ),
        (
            "data_in when valid_in, state out.data when v0",
            "out.data",
            "expected a register payload",
        ),
        (
            "data_in when v0",
            "v0",
            "an input guard must be a data input",
        ),
        ("out.data when v1", "v1", "an output guard must be a port"),
        (
            "data_in when valid_in, state data_in when v0",
            "data_in",
            "expected a register payload",
        ),
        (
            "data_in when valid_in, state d0 when advance",
            "advance",
            "a state guard must be a register",
        ),
        (
            "data_in when valid_in, state d0 when out.valid",
            "out.valid",
            "a state guard must be a register",
        ),
        (
            "data_in when valid_in, state d0 when d1",
            "d1",
            "guard must be bool, got u8",
        ),
        (
            "data_in when valid_in, state d0 when v0, state v0 when v1",
            "v0",
            "a guard must be unconditionally observable",
        ),
        (
            "data_in when valid_in, state d0 when v0, state d0 when v1",
            "d0",
            "duplicate payload",
        ),
        (
            "data_in when out.valid",
            "out.valid",
            "an input guard must be a data input",
        ),
        (
            "out.data when out.valid, out when advance",
            "out.data",
            "a parent payload already has a guard",
        ),
        (
            "valid_in when valid_in",
            "valid_in",
            "a guard must be unconditionally observable",
        ),
        (
            "out.data when out.valid, out.valid when advance",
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
    let source = format!("{block}prove_validity!(capture, {{ out when v }});");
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
    data_in: valid_in,
}});{DELAY}"#
    );
    assert_eq!(
        parse_module(&source).unwrap_err(),
        "2:12: expected 'when', found ':'"
    );
}

#[test]
fn validity_rejects_explicit_port_directions() {
    for (label, rule) in [
        ("input", "data_in when valid_in"),
        ("output", "out.data when out.valid"),
    ] {
        let source = format!("prove_validity!(delay2, {{\n    {label} {rule},\n}});{DELAY}");
        assert_eq!(
            parse_module(&source).unwrap_err(),
            format!(
                "2:5: write port rules as 'payload when guard' without a direction, found '{label}'"
            )
        );
    }
}

#[test]
fn declarations_require_one_local_block_and_paths() {
    for source in [
        format!("{RULES}{DELAY}{RULES}"),
        format!("#![require_define_before_use]\n{RULES}{DELAY}"),
        format!("fn delay2() -> bool {{ true }}{RULES}"),
        format!("{DELAY}pub {RULES}"),
        format!("{DELAY}prove_validity!(delay2, {{}});"),
        format!("{DELAY}prove_validity!(delay2, {{ register d0 when v0 }});"),
        format!("{DELAY}prove_validity!(delay2, {{ state d0 when v0 }});"),
        format!(
            "{DELAY}prove_validity!(delay2, {{ data_in when valid_in, output out when advance }});"
        ),
        format!("{DELAY}prove_validity!(delay2, {{ data_in when valid_in && advance }});"),
        format!("{DELAY}prove_validity!(delay2, {{ data_in valid_in }});"),
    ] {
        assert!(parse_module(&source).is_err(), "{source}");
    }
}

#[test]
fn port_only_induction_checks_the_base_and_step_without_a_state_lemma() -> Result<(), String> {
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
    let mut widths = Vec::new();
    let result = check_invariant(
        &proof,
        InvariantMode::Induction,
        NonZeroUsize::new(16).unwrap(),
        |query| {
            widths.push(query.get_top_fn().unwrap().params.len());
            Ok(InvariantQueryResult::Proved)
        },
    )?;
    // Eight power-up registers, six data inputs per frame, and one
    // shared reset level except on the forced initial reset edge.
    assert_eq!(widths, [8 + 6 + 7, 8 + 7 + 7]);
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
prove_validity!(parent, { x when valid });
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
prove_validity!(capture, { req.1 when req.0 });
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
    let source = r#"enum Op : u2 { Idle = 0, Run = 3 }
pub block capture(clk, valid: bool, data: Op) -> Op {
    assert!(valid == valid, "identity");
    assert!(data == Op::Run, "requires_data");
    data
}
prove_validity!(capture, { data when valid, out when valid });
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
    let inputs = |lv, rv, left, right| {
        vec![
            IrValue::bool(lv),
            IrValue::bool(rv),
            IrValue::make_ubits(2, left).unwrap(),
            IrValue::make_ubits(2, right).unwrap(),
        ]
    };
    // Either copy may receive an undeclared encoding on a bubble.
    // The port is masked, but the inline assertion still sees it.
    for (left, right, side) in [(1, 3, "left"), (3, 2, "right")] {
        let result = check_invariant(
            &proof,
            InvariantMode::Induction,
            NonZeroUsize::MIN,
            |query| {
                let model = inputs(false, false, left, right);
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
            trace.contains(&format!("IR assertion '{side}_requires_data' failed")),
            "{trace}"
        );
        assert!(trace.contains("capture.bx:4:5"), "{trace}");
    }
    // Reject disagreeing guards, disagreeing valid payloads, and even
    // matching undeclared encodings when the payload is valid.
    for model in [
        inputs(false, true, 0, 3),
        inputs(true, true, 0, 3),
        inputs(true, true, 1, 1),
    ] {
        let err = check_invariant(
            &proof,
            InvariantMode::Induction,
            NonZeroUsize::MIN,
            |query| {
                let FnEvalResult::Success(result) =
                    eval_fn_in_package(query, query.get_top_fn().unwrap(), &model)
                else {
                    return Err("input predicate did not evaluate".into());
                };
                assert_eq!(result.value, IrValue::bool(true));
                Ok(InvariantQueryResult::Counterexample(model.clone()))
            },
        )
        .unwrap_err();
        assert_eq!(
            err,
            "counterexample replay failed: counterexample violates the validity input contract"
        );
    }
    Ok(())
}

/// Enumerate every input to the small Boolean obligations below. This
/// exercises the same queries and counterexample replay without an SMT solver.
fn check_contract(source: &str, depth: usize) -> Result<InvariantResult, String> {
    let suite = xlsynth_bx::prepare_validity_proof(
        source,
        Path::new("design.bx"),
        empty_package("sample"),
        ResetBehavior::default(),
        &ImportOptions::default(),
        true,
        Some("design"),
    )?;
    let proof = suite.properties.into_iter().next().unwrap().proof?;
    check_invariant(
        &proof,
        InvariantMode::Induction,
        NonZeroUsize::new(depth).unwrap(),
        |query| {
            let top = query.get_top_fn().unwrap();
            assert!(
                top.param_nodes()
                    .all(|p| p.ty == xlsynth_pir::ir::Type::Bits(1))
            );
            assert!(top.params.len() <= 14);
            for bits in 0..1usize << top.params.len() {
                let model: Vec<_> = (0..top.params.len())
                    .map(|i| IrValue::bool(bits & (1 << i) != 0))
                    .collect();
                let FnEvalResult::Success(result) = eval_fn_in_package(query, top, &model) else {
                    return Err("validity query did not evaluate".into());
                };
                if result.value == IrValue::bool(false) {
                    return Ok(InvariantQueryResult::Counterexample(model));
                }
                assert_eq!(result.value, IrValue::bool(true));
            }
            Ok(InvariantQueryResult::Proved)
        },
    )
}

#[test]
fn a_computed_output_guard_can_mask_power_up_but_not_a_later_leak() -> Result<(), String> {
    let source = r#"
pub block design(clk, read: bool) -> (bool, bool) {
    reg ready: bool = false;
    reg saved: bool;
    ready := true;
    saved := read;
    (ready && read, saved)
}
prove_validity!(design, { out.1 when out.0 });
"#;
    // The computed guard has no register alias. Sharing the drive on
    // every edge, including initialization, still proves the property.
    assert_eq!(
        check_contract(source, 1)?,
        InvariantResult::Proved { depth: 1 }
    );
    let bad = source.replace("saved := read;", "if read { saved := read; }");
    let InvariantResult::Disproved { trace } = check_contract(&bad, 2)? else {
        panic!("expected a held power-up value to escape");
    };
    assert!(trace.contains("initial reset edge:"), "{trace}");
    assert!(trace.contains("at cycle 1: property is false"), "{trace}");
    Ok(())
}

#[test]
fn a_declared_state_lemma_must_itself_hold_from_reset() -> Result<(), String> {
    let source = r#"
pub block design(clk, load: bool) -> (bool, bool) {
    reg ready: bool = false;
    reg saved: bool;
    ready := load;
    if load { saved := load; }
    (ready, saved)
}
prove_validity!(design, { out.1 when out.0, state saved when ready });
"#;
    assert_eq!(
        check_contract(source, 1)?,
        InvariantResult::Proved { depth: 1 }
    );
    // The output is hidden, but the explicit lemma claims the old payload
    // agrees even on the very first sample. It is not a power-up assumption.
    let bad = source
        .replace("= false;", "= true;")
        .replace("(ready, saved)", "(!ready, saved)");
    let InvariantResult::Disproved { trace } = check_contract(&bad, 1)? else {
        panic!("expected a false state lemma");
    };
    assert!(
        trace.contains("at cycle 0: lemma 'state saved when ready' is false"),
        "{trace}"
    );
    Ok(())
}

#[test]
fn feedback_cannot_leak_an_invalid_payload_through_the_valid_bit() -> Result<(), String> {
    let source = r#"
pub block design(clk, advance: bool) -> (bool, bool) {
    reg valid: bool = false;
    reg data: bool;
    if advance {
        valid := data;
        data := valid;
    }
    (valid, data)
}
prove_validity!(design, { out.1 when out.0 });
"#;
    // After reset the two copies may hold different data. Advancing
    // moves that difference into the always-observable valid bit.
    let InvariantResult::Disproved { trace } = check_contract(source, 2)? else {
        panic!("expected the payload to change the valid bit");
    };
    assert!(trace.contains("at cycle 1: property is false"), "{trace}");
    let good = source.replace("valid := data", "valid := valid");
    assert_eq!(
        check_contract(&good, 1)?,
        InvariantResult::Proved { depth: 1 }
    );
    Ok(())
}

#[test]
fn all_two_bit_updates_respect_initialization_and_output_visibility() -> Result<(), String> {
    // Entry i's truth table is the four bits of i, indexed by (data, valid).
    let functions = [
        "false",
        "!valid && !data",
        "valid && !data",
        "!data",
        "!valid && data",
        "!valid",
        "valid != data",
        "!(valid && data)",
        "valid && data",
        "valid == data",
        "valid",
        "valid || !data",
        "data",
        "!valid || data",
        "valid || data",
        "true",
    ];
    for (v, next_valid) in functions.iter().enumerate() {
        for (d, next_data) in functions.iter().enumerate() {
            let source = format!(
                r#"
pub block design(clk) -> (bool, bool) {{
    reg valid: bool;
    reg data: bool;
    valid := {next_valid};
    data := {next_data};
    (valid, data)
}}
prove_validity!(design, {{ out.1 when out.0 }});
"#
            );
            // Only states 00 and 10 are distinct but indistinguishable.
            // They must still agree after the update, including on validity.
            let observed = |state: usize| {
                let bit = 1usize << state;
                (v & bit != 0).then_some(d & bit != 0)
            };
            let preserved = observed(0b00) == observed(0b10);

            // Without reset even the two initial valid bits may differ.
            let InvariantResult::Disproved { trace } = check_contract(&source, 1)? else {
                panic!("expected a power-up failure: {source}");
            };
            assert!(trace.contains("at cycle 0: property is false"), "{trace}");

            // On reset the control clears but the data update still runs.
            // A constant update makes the two copies identical after reset.
            // Otherwise both 00 and 10 are possible and any difference in
            // their observations after one edge is reachable.
            let reset = source.replace("valid: bool;", "valid: bool = false;");
            let result = check_contract(&reset, 2)?;
            if preserved || d == 0 || d == 15 {
                assert!(
                    matches!(result, InvariantResult::Proved { .. }),
                    "{source}: {result:?}"
                );
            } else {
                let InvariantResult::Disproved { trace } = result else {
                    panic!("{source}: {result:?}");
                };
                assert!(trace.contains("at cycle 1: property is false"), "{trace}");
            }
        }
    }
    Ok(())
}
