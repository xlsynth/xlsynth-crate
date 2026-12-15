// SPDX-License-Identifier: Apache-2.0

//! End-to-end checks of the generated relation without a solver dependency.

use std::{num::NonZeroUsize, path::Path};
use xlsynth_bx::invariant_prover::{
    InvariantMode, InvariantQueryResult, InvariantResult, check_invariant,
};
use xlsynth_bx::{ImportOptions, ResetBehavior, compile, empty_package};
use xlsynth_pir::{
    IrBits, IrValue,
    ir_eval::{FnEvalResult, eval_fn_in_package},
    ir_value_utils::ir_value_from_bits_with_type,
    validity::{self, SignalKind},
};

/// Evaluate the actual one-step obligation on every pair of states and
/// inputs of a tiny block. Exercise counterexample replay without an SMT
/// dependency in the frontend test suite.
fn check_small_contract(source: &str, should_prove: bool) -> Result<(), String> {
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
    let result = check_invariant(
        &proof,
        InvariantMode::Induction,
        NonZeroUsize::MIN,
        |query| {
            let top = query.get_top_fn().unwrap();
            let width: usize = top.param_nodes().map(|p| p.ty.bit_count()).sum();
            assert!(width <= 12, "keep exhaustive cases small");
            for mut assignment in 0..(1usize << width) {
                let mut model = Vec::new();
                for param in top.param_nodes() {
                    let bits = IrBits::from_lsb_fn(param.ty.bit_count(), |_| {
                        let bit = assignment & 1 != 0;
                        assignment >>= 1;
                        bit
                    });
                    model.push(ir_value_from_bits_with_type(&bits, &param.ty));
                }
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
    )?;
    match result {
        InvariantResult::Proved { depth: 1 } if should_prove => Ok(()),
        InvariantResult::Disproved { .. } if !should_prove => Ok(()),
        other => Err(format!("unexpected validity result: {other:?}\n{source}")),
    }
}

#[test]
fn input_alone_infers_a_pending_payload_but_not_the_accumulator() -> Result<(), String> {
    let source = r#"
pub block design(clk, valid_in: bool, data_in: bool) -> bool {
    reg pending: bool;
    reg payload_q: bool;
    reg total: bool;
    pending := valid_in;
    payload_q := data_in;
    if pending { total := total != payload_q; }
    total
}
prove_validity!(design, { input data_in when valid_in });
"#;
    check_small_contract(source, true)?;
    check_small_contract(&source.replace(":= data_in;", ":= !data_in;"), true)?;
    // The current output still matches; only the next total is dirty.
    check_small_contract(&source.replace("if pending", "if !pending"), false)?;
    check_small_contract(&source.replace(":= valid_in;", ":= !valid_in;"), false)
}

#[test]
fn a_computation_can_combine_payloads_with_the_same_guard() -> Result<(), String> {
    let source = r#"
pub block design(clk, v: bool, x: bool, y: bool) -> bool {
    reg pending: bool;
    reg payload: bool;
    pending := v;
    payload := x != y;
    pending && payload
}
prove_validity!(design, { input x when v, input y when v });
"#;
    check_small_contract(source, true)?;
    let independent = source
        .replace("clk, v:", "clk, w: bool, v:")
        .replace("y when v", "y when w");
    check_small_contract(&independent, false)
}

#[test]
fn a_constant_register_write_does_not_inherit_a_payload_guard() -> Result<(), String> {
    let source = r#"
pub block design(clk, v: bool, x: bool) -> bool {
    reg pending: bool;
    reg flag: bool;
    pending := v;
    flag := x == x;
    flag
}
prove_validity!(design, { input x when v });
"#;
    check_small_contract(source, true)?;
    check_small_contract(&source.replace("x == x", "true"), true)?;
    check_small_contract(&source.replace("x == x", "x && !x"), true)?;
    check_small_contract(&source.replace("x == x", "x"), false)
}

#[test]
fn register_pairing_requires_an_unambiguous_matching_enable() -> Result<(), String> {
    let source = r#"
pub block design(clk, req: (bool, bool, bool)) -> bool {
    reg pending: bool;
    reg payload: bool;
    if req.0 { pending := req.1; }
    if req.0 { payload := req.2; }
    pending && payload
}
prove_validity!(design, { input req.2 when req.1 });
"#;
    check_small_contract(source, true)?;
    check_small_contract(
        &source.replace("if req.0 { pending", "if !req.0 { pending"),
        false,
    )?;
    let ambiguous = source
        .replace("reg pending:", "reg other: bool; reg pending:")
        .replace("pending := req.1;", "pending := req.1; other := req.1;")
        .replace("pending &&", "other && pending &&");
    let package = compile(
        &ambiguous,
        empty_package("sample"),
        ResetBehavior::default(),
    )?;
    let [only] = package.get_top_block().unwrap().validity.as_slice() else {
        panic!("cannot choose a guard by register name or declaration order");
    };
    assert_eq!(only.data.kind, SignalKind::Input);
    Ok(())
}

#[test]
fn separately_lowered_enables_can_sample_together() -> Result<(), String> {
    let source = r#"
pub block design(clk, stall: bool, v: bool, x: bool) -> bool {
    reg pending: bool;
    reg data: bool;
    if !stall { pending := v; }
    if !stall { data := x; }
    pending && data
}
prove_validity!(design, { input x when v });
"#;
    check_small_contract(source, true)?;
    check_small_contract(
        &source.replace("!stall { data", "stall == false { data"),
        true,
    )?;
    check_small_contract(&source.replace("!stall { data", "stall { data"), false)?;
    let always = source
        .replace("if !stall { pending := v; }", "pending := v;")
        .replace("if !stall", "if true");
    check_small_contract(&always, true)?;
    let compound = source
        .replace("clk,", "clk, go: bool,")
        .replace("!stall { pending", "go && !stall { pending")
        .replace("!stall { data", "!stall && go { data");
    check_small_contract(&compound, true)?;
    check_small_contract(
        &compound.replace("!stall && go", "(go && !stall) == true"),
        true,
    )?;
    check_small_contract(&compound.replace("!stall && go", "!stall || go"), false)
}

#[test]
fn input_contract_crosses_two_instances_without_child_annotations() -> Result<(), String> {
    let source = r#"
block delay(clk, item: (bool, bool)) -> (bool, bool) {
    reg saved: (bool, bool);
    saved := item;
    saved
}
pub block design(clk, item: (bool, bool)) -> bool {
    let first = delay(item);
    let second = delay(first);
    second.0 && second.1
}
prove_validity!(design, { input item.1 when item.0 });
"#;
    check_small_contract(source, true)?;
    check_small_contract(&source.replace("second.0 &&", "!second.0 &&"), false)
}

#[test]
fn a_parent_must_tolerate_an_invalid_child_payload() -> Result<(), String> {
    // Both input ports always agree. The only possible difference is in
    // the child's invalid state, whose guard is not a port of the parent.
    let source = r#"
block delay(clk, v: bool, x: bool) -> (bool, bool) {
    reg pending: bool;
    reg saved: bool;
    pending := v;
    saved := x;
    (pending, saved)
}
prove_validity!(delay, { output out.1 when out.0 });

pub block design(clk, v: bool, x: bool) -> bool {
    let item = delay(v, x);
    item.0 && item.1
}
prove_validity!(design, { output out when v });
"#;
    check_small_contract(source, true)?;
    check_small_contract(&source.replace("item.0 && item.1", "item.1"), false)
}

#[test]
fn nested_payloads_do_not_hide_unconditional_output_fields() -> Result<(), String> {
    let source = r#"
pub block design(clk, item: (bool, (bool, bool))) -> (bool, (bool, bool)) {
    reg saved: (bool, (bool, bool));
    saved := item;
    saved
}
prove_validity!(design, { input item.1 when item.0, output out.1 when out.0 });
"#;
    check_small_contract(source, true)?;
    // The second bit of the payload is now observable on every cycle.
    check_small_contract(
        &source.replace("output out.1 when", "output out.1.0 when"),
        false,
    )
}

#[test]
fn a_register_aliased_as_an_output_guard_is_not_itself_hidden() -> Result<(), String> {
    let source = r#"
pub block design(clk, v: bool, x: bool, y: bool) -> (bool, bool, bool, bool) {
    reg a: bool;
    reg b: bool;
    reg c: bool;
    a := v;
    b := x;
    c := y;
    (a, b, b, c)
}
prove_validity!(design, { output out.1 when out.0, output out.3 when out.2 });
"#;
    let mut package = compile(source, empty_package("sample"), ResetBehavior::default())?;
    let block = package.get_top_block_mut().unwrap();
    let [_, _, state] = block.validity.as_slice() else {
        panic!("the only inferred pair should be c when b");
    };
    assert_eq!(state.data.kind, SignalKind::Register);
    assert_eq!(state.data.name, "c");
    assert_eq!(state.guard.name, "b");
    let original = block.validity.clone();
    validity::infer_registers(block, |_| None)?;
    assert_eq!(block.validity, original);
    validity::resolve(block, &block.validity)?;
    Ok(())
}

#[test]
fn output_alone_rejects_revalidating_a_stale_register() -> Result<(), String> {
    let source = r#"
pub block design(clk, load: bool, x: bool) -> (bool, bool) {
    reg ready: bool;
    reg saved: bool;
    ready := load;
    if load { saved := x; }
    (ready, saved)
}
prove_validity!(design, { output out.1 when out.0 });
"#;
    check_small_contract(source, true)?;
    check_small_contract(&source.replace("ready := load", "ready := true"), false)
}

#[test]
fn helper_calls_preserve_the_stale_state_check() -> Result<(), String> {
    let source = r#"
fn pass(x: bool) -> bool { x }
fn pass_pair(z: (bool, bool)) -> (bool, bool) { z }
fn pair(v: bool, d: bool) -> (bool, bool) { (pass(v), pass(d)) }
pub block design(clk, load: bool, x: bool) -> (bool, bool) {
    reg ready: bool = false;
    reg saved: bool;
    ready := load;
    if load { saved := x; }
    (ready, saved)
}
prove_validity!(design, { output out.1 when out.0 });
"#;
    for result in [
        "(ready, pass(saved))",
        "(pass(ready), saved)",
        "pass_pair((ready, saved))",
        "pair(ready, saved)",
    ] {
        let wrapped = source.replace("(ready, saved)", result);
        check_small_contract(&wrapped, true)?;
        // With no input rule the only witness is a difference in saved.
        check_small_contract(&wrapped.replace("ready := load", "ready := true"), false)?;
    }
    Ok(())
}

#[test]
fn input_guard_follows_helper_calls_across_an_unannotated_child() -> Result<(), String> {
    let source = r#"
fn pass(x: bool) -> bool { x }
block capture(clk, v: bool, x: bool) -> bool {
    reg pending: bool;
    reg saved: bool;
    pending := pass(v);
    saved := x;
    pending && saved
}
pub block design(clk, v: bool, x: bool) -> bool {
    let result = capture(v, x);
    result
}
prove_validity!(design, { input x when v });
"#;
    check_small_contract(source, true)?;
    check_small_contract(&source.replace("pending &&", "!pending &&"), false)?;
    // Look at the callee body rather than assuming every unary call is a wire.
    check_small_contract(&source.replace("{ x }", "{ !x }"), false)
}

#[test]
fn output_wires_preserve_the_stale_state_check() -> Result<(), String> {
    let source = r#"
pub block design(clk, load: bool, x: bool) -> (bool, bool) {
    reg valid: bool;
    reg data: bool;
    valid := true;
    if load { data := x; }
    (valid, data)
}
prove_validity!(design, { output out.1 when out.0 });
"#;
    for output in [
        "(valid, data ^ false)",
        "(true && valid, data)",
        "(!(!valid), false || data)",
        "(valid != false, true == data)",
        "(valid && !false, if data { true } else { false })",
        "(valid, if load { data ^ false } else { data })",
        "(valid, if true { data } else { x })",
    ] {
        let wrapped = source.replace("(valid, data)", output);
        check_small_contract(&wrapped, false)?;
        check_small_contract(&wrapped.replace("valid := true", "valid := load"), true)?;
    }
    Ok(())
}

#[test]
fn computed_outputs_preserve_stale_state_coverage() -> Result<(), String> {
    let source = r#"
pub block design(clk, load: bool, x: bool) -> (bool, bool) {
    reg ready: bool = false;
    reg saved: bool;
    ready := load;
    if load { saved := x; }
    (ready, saved)
}
prove_validity!(design, { input x when load, output out.1 when out.0 });
"#;
    // These are different spellings of the same wire, on either side
    // of the rule. A bubble must not make stale contents observable.
    for result in [
        "(ready, (saved && x) || (saved && !x))",
        "((x && ready) || (ready && !x), saved)",
        "(ready, [saved, saved][x as u1])",
        "([ready, ready][x as u1], saved)",
    ] {
        let wrapped = source.replace("(ready, saved)", result);
        for good in [wrapped.replace("input x when load, ", ""), wrapped] {
            check_small_contract(&good, true)?;
            check_small_contract(&good.replace("ready := load", "ready := true"), false)?;
        }
    }
    Ok(())
}

#[test]
fn held_payload_coverage_survives_an_output_computation() -> Result<(), String> {
    let source = r#"
pub block design(clk, load: bool, x: bool) -> (bool, bool) {
    reg ready: bool;
    reg saved: bool;
    ready := load;
    if load { saved := x; }
    (ready, !saved)
}
prove_validity!(design, { output out.1 when out.0 });
"#;
    for result in ["!saved", "if load { x } else { saved }"] {
        let good = source.replace("!saved", result);
        check_small_contract(&good, true)?;
        check_small_contract(&good.replace("ready := load", "ready := true"), false)?;
    }
    // A constant has no state to cover, even if the original expression
    // mentioned a register that may still contain an old value.
    let constant = source
        .replace("!saved", "saved && !saved")
        .replace("ready := load", "ready := true");
    check_small_contract(&constant, true)
}

#[test]
fn coverage_tracks_only_the_selected_tuple_field() -> Result<(), String> {
    let source = r#"
pub block design(clk, load: bool, x: bool, y: bool) -> (bool, bool, bool) {
    reg ready: bool;
    reg saved: (bool, bool);
    ready := load;
    if load { saved := (x, y); }
    let selected = if x { (!saved.0, x) } else { (saved.0, saved.1) };
    (ready, selected.0, saved.1)
}
prove_validity!(design, { output out.1 when out.0 });
"#;
    // The mux's other field is not part of the payload. In particular
    // saved.1 must still agree on every cycle.
    check_small_contract(source, true)?;
    check_small_contract(&source.replace("ready := load", "ready := true"), false)
}

#[test]
fn coverage_follows_a_transformed_payload_across_an_instance() -> Result<(), String> {
    let source = r#"
block hold(clk, load: bool, x: u2) -> (bool, u2) {
    reg ready: bool;
    reg saved: u2;
    ready := load;
    if load { saved := x; }
    (ready, saved)
}
pub block design(clk, load: bool, x: u2) -> (bool, u2) {
    let item = hold(load, x);
    (item.0, item.1 + u2:1)
}
prove_validity!(design, { output out.1 when out.0 });
"#;
    check_small_contract(source, true)?;
    check_small_contract(&source.replace("ready := load", "ready := true"), false)
}

/// Check that missing state coverage fails before the solver sees a
/// query, and that the diagnostic names both ends of the gap.
fn check_coverage_error(source: &str, output: &str, register: &str) {
    let Err(error) = xlsynth_bx::prepare_validity_proof(
        source,
        Path::new("design.bx"),
        empty_package("sample"),
        ResetBehavior::default(),
        &ImportOptions::default(),
        true,
        Some("design"),
    ) else {
        panic!("uncovered register {register} must not silently start equal");
    };
    assert!(error.contains("validity coverage"), "{error}");
    assert!(
        error.contains(output) && error.contains(&format!("'{register}'")),
        "{error}"
    );
}

#[test]
fn coverage_does_not_treat_a_computed_guard_as_a_wire() -> Result<(), String> {
    let source = r#"
pub block design(clk, load: bool, x: bool) -> (bool, bool) {
    reg ready: bool;
    reg saved: bool;
    ready := load;
    if load { saved := x; }
    (!ready, saved)
}
prove_validity!(design, { output out.1 when out.0 });
"#;
    for guard in ["!ready", "ready && x", "ready || (x && load)"] {
        check_coverage_error(&source.replace("!ready", guard), "out_1", "saved");
    }
    check_small_contract(&source.replace("!ready", "!(!ready)"), true)
}

#[test]
fn missing_coverage_is_reported_for_each_guarded_output() -> Result<(), String> {
    let source = r#"
pub block design(clk, load: bool, x: bool, y: bool) -> (bool, bool, bool) {
    reg ready: bool;
    reg pair: (bool, bool);
    ready := load;
    pair := (x, y);
    (ready, pair.0, pair.0 != pair.1)
}
prove_validity!(design, { output out.1 when out.0, output out.2 when out.0 });
"#;
    // The first output identifies pair.0 when ready. This is not evidence
    // that the second output's other operand pair.1 is covered as well.
    check_coverage_error(source, "out_2", "pair.1");

    // Input propagation can establish both guards without guessing.
    let covered = source.replace(
        "output out.1",
        "input x when load, input y when load, output out.1",
    );
    check_small_contract(&covered, true)
}

#[test]
fn only_identity_masks_expose_a_wide_register_pair() -> Result<(), String> {
    let source = r#"
pub block design(clk, v: bool, x: uN[128]) -> (bool, uN[128]) {
    reg valid: bool;
    reg data: uN[128];
    valid := v;
    data := x;
    (valid, data ^ uN[128]:0)
}
prove_validity!(design, { output out.1 when out.0 });
"#;
    for (expr, is_wire) in [
        ("data ^ uN[128]:0", true),
        ("uN[128]:0 + data", true),
        ("data - uN[128]:0", true),
        ("uN[128]:0 - data", false),
        ("uN[128]:0xffffffffffffffffffffffffffffffff & data", true),
        ("data & uN[128]:0xffffffffffffffff", false),
        ("data ^ uN[128]:0x10000000000000000", false),
    ] {
        let package = compile(
            &source.replace("data ^ uN[128]:0", expr),
            empty_package("sample"),
            ResetBehavior::default(),
        )?;
        let block = package.get_top_block().unwrap();
        assert_eq!(block.validity.len(), 1 + usize::from(is_wire), "{expr}");
    }
    Ok(())
}

#[test]
fn feedback_cannot_turn_an_observed_guard_into_a_payload() -> Result<(), String> {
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
prove_validity!(design, { output out.1 when out.0 });
"#;
    // After reset the two copies may hold different data. Advancing
    // moves that difference into the always-observable valid bit.
    check_small_contract(source, false)?;
    check_small_contract(&source.replace("valid := data", "valid := !data"), false)?;
    check_small_contract(&source.replace("valid := data", "valid := valid"), true)
}

#[test]
fn feedback_is_checked_before_and_after_inlining() -> Result<(), String> {
    let source = r#"
block inner(clk) -> (bool, bool) {
    reg valid: bool;
    reg data: bool;
    valid := data;
    data := valid;
    (valid, data)
}
pub block design(clk) -> (bool, bool) {
    let item = inner();
    (item.0 == true, item.1 ^ false)
}
prove_validity!(design, { output out.1 when out.0 });
"#;
    // Discover the pair through the parent, or import it from the child.
    check_small_contract(source, false)?;
    let annotated = format!("{source}prove_validity!(inner, {{ output out.1 when out.0 }});");
    check_small_contract(&annotated, false)
}

#[test]
fn a_payload_cannot_be_promoted_to_guard_a_different_register() -> Result<(), String> {
    // data is a copy of v, but the output already identifies data as
    // conditionally observable. It cannot also act as a guard for saved.
    let source = r#"
pub block design(clk, v: bool, x: bool) -> (bool, bool, bool) {
    reg valid: bool;
    reg data: bool;
    reg saved: bool;
    valid := true;
    data := v;
    saved := x;
    (valid, data, saved)
}
prove_validity!(design, { input x when v, output out.1 when out.0 });
"#;
    check_small_contract(source, false)?;
    check_small_contract(&source.replace("saved := x;", "if v { saved := x; }"), true)
}

#[test]
fn all_two_bit_state_updates_agree_with_the_output_contract() -> Result<(), String> {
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
prove_validity!(design, {{ output out.1 when out.0 }});
"#
            );
            // Only states 00 and 10 are distinct but indistinguishable.
            // They must still agree after the update, including on validity.
            let observed = |state: usize| {
                let bit = 1usize << state;
                (v & bit != 0).then_some(d & bit != 0)
            };
            check_small_contract(&source, observed(0b00) == observed(0b10))?;
        }
    }
    Ok(())
}

#[test]
fn guards_and_unguarded_registers_are_always_observable() -> Result<(), String> {
    let source = r#"
pub block design(clk, valid: bool, x: bool) -> bool {
    reg saved: bool;
    if valid { saved := x; }
    saved
}
prove_validity!(design, { input x when valid });
"#;
    check_small_contract(source, true)?;
    check_small_contract(&source.replace("if valid", "if !valid"), false)?;
    check_small_contract(
        &source.replace("if valid { saved := x; }", "saved := x;"),
        false,
    )?;

    let stage = r#"
pub block design(clk, v: bool, x: bool) -> (bool, bool) {
    reg pending: bool = false;
    reg saved: bool;
    pending := v;
    saved := x;
    (pending, saved)
}
prove_validity!(design, { input x when v, output out.1 when out.0 });
"#;
    check_small_contract(stage, true)?;
    check_small_contract(&stage.replace("pending := v", "pending := v || x"), false)?;
    // Resetting the valid bit high exposes an invalid captured input.
    check_small_contract(&stage.replace("= false;", "= true;"), false)
}
