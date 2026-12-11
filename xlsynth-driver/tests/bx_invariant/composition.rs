// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::Path;

use anyhow::Result;
use serde_json::{Value, json};

use super::run;

pub(super) const REGISTERED_OUTPUTS: &str =
    include_str!("../../examples/bx-compositional-invariants/registered_outputs.bx");
pub(super) const REGISTERED_PLAN: &str =
    include_str!("../../examples/bx-compositional-invariants/registered_outputs.json");

/// Exercise the checked proof rules through the public JSON-file CLI.
pub(super) fn run_plan(
    dir: &Path,
    source: &str,
    invariant: &str,
    plan: &Value,
    success: bool,
) -> Result<(String, String)> {
    fs::write(dir.join("plan.json"), serde_json::to_vec_pretty(plan)?)?;
    run(
        dir,
        source,
        "bx-prove-invariant",
        &["--invariant", invariant, "--tactic_json=plan.json"],
        success,
    )
}

#[test]
fn registered_output_transfer_needs_matching_one_cycle_history() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let plan: Value = serde_json::from_str(REGISTERED_PLAN)?;
    // With an empty strengthening relation, the two arbitrary parent
    // registers need not agree. A certificate supplies their reachable fact.
    let plain = json!({"tactic":"Induct", "lemmas":[]});
    let (_, diagnostic) = run_plan(
        dir.path(),
        REGISTERED_OUTPUTS,
        "parent_registered",
        &plain,
        false,
    )?;
    assert!(
        diagnostic.contains("Induct property implication"),
        "{diagnostic}"
    );

    let (report, _) = run_plan(
        dir.path(),
        REGISTERED_OUTPUTS,
        "parent_registered",
        &plan,
        true,
    )?;
    assert_eq!(
        report,
        "invariant parent_registered ... proved at k=1\n1 proved; 0 bounded; 0 disproved; 0 inconclusive; 0 errors\n"
    );

    // The mapped child input still uses this cycle's mask, but both child
    // registers now use the mask from two cycles ago. Reset still matches.
    let mut shifted = plan.clone();
    let transfer = &mut shifted["transfers"]["registered"];
    transfer["history"]["older_mask"] = json!({
        "initial": {"literal": "bits[1]:0"},
        "next": {"call":"on_edge","args":[{"ref":"history.mask_q"},{"ref":"reset"}]}
    });
    for register in ["output_q", "reference_q"] {
        transfer["state"][register]["args"][1] = json!({"ref":"history.older_mask"});
    }
    let (report, diagnostic) = run_plan(
        dir.path(),
        REGISTERED_OUTPUTS,
        "parent_registered",
        &shifted,
        false,
    )?;
    assert_eq!(
        report,
        "invariant parent_registered ... INCONCLUSIVE\n0 proved; 0 bounded; 0 disproved; 1 inconclusive; 0 errors\n"
    );
    assert!(diagnostic.contains("edge correspondence"), "{diagnostic}");
    let (child, _) = run(
        dir.path(),
        REGISTERED_OUTPUTS,
        "bx-prove-invariant",
        &["--invariant=child_registered"],
        true,
    )?;
    assert_eq!(
        child,
        "invariant child_registered ... proved at k=1\n1 proved; 0 bounded; 0 disproved; 0 inconclusive; 0 errors\n"
    );
    Ok(())
}

#[test]
fn transfer_match_must_be_initialized_and_the_child_must_imply_the_parent_fact() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut plan: Value = serde_json::from_str(REGISTERED_PLAN)?;
    // A false match would vacuously discharge the edge and observation
    // implications. An initialized parent run must actually admit the match.
    plan["transfers"]["registered"]["match"] = json!({"literal":"bits[1]:0"});
    let (_, diagnostic) = run_plan(
        dir.path(),
        REGISTERED_OUTPUTS,
        "parent_registered",
        &plan,
        false,
    )?;
    assert!(
        diagnostic.contains("transfer 'registered' initialization"),
        "{diagnostic}"
    );

    // Equality of the child registers allows both to be clear.
    plan["transfers"]["registered"]["match"] = json!({"literal":"bits[1]:1"});
    plan["transfers"]["registered"]["fact"] = json!({"ref":"state.output_q"});
    let (_, diagnostic) = run_plan(
        dir.path(),
        REGISTERED_OUTPUTS,
        "parent_registered",
        &plan,
        false,
    )?;
    assert!(
        diagnostic.contains("observation implication"),
        "{diagnostic}"
    );
    Ok(())
}

#[test]
fn a_property_subgoal_can_only_use_the_current_child_sample() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut plan: Value = serde_json::from_str(REGISTERED_PLAN)?;
    plan["subgoals"]["property"]["sample"] = json!("next");
    let (_, diagnostic) = run_plan(
        dir.path(),
        REGISTERED_OUTPUTS,
        "parent_registered",
        &plan,
        false,
    )?;
    assert!(
        diagnostic.contains("transfer fact unavailable at this sample"),
        "{diagnostic}"
    );
    Ok(())
}

#[test]
fn have_checks_parent_assertions_on_nonreset_edges() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"#![allow(block_reset_signal)]
// This assertion is false during reset to exercise the assertion sampling mask.
#[invariant] block monitored(clk, rst) -> bool {
    assert!(!rst, "operating");
    true
}"#;
    let plan = json!({
        "tactic":"Induct", "lemmas":[],
        "subgoals":{"property":{"rule":"Have","fact":{"ref":"property"}}}
    });
    run_plan(dir.path(), source, "monitored", &plan, true)?;
    let broken = source.replace("assert!(!rst,", "assert!(rst,");
    let (report, diagnostic) = run_plan(dir.path(), &broken, "monitored", &plan, false)?;
    assert_eq!(
        report,
        "invariant monitored ... INCONCLUSIVE\n0 proved; 0 bounded; 0 disproved; 1 inconclusive; 0 errors\n"
    );
    assert!(
        diagnostic.contains("goal/Have continuation: obligation remains open"),
        "{diagnostic}"
    );
    Ok(())
}

#[test]
fn transfer_checks_parent_and_child_marked_lookups_with_distinct_choice_types() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(
        dir.path().join("lookups.ir"),
        r#"package lookups
fn narrow(i: bits[1] id=1) -> bits[1] {
    table: bits[1][1] = literal(value=[0], id=2)
    ret value: bits[1] = array_index(table, indices=[i], assumed_in_bounds=true, id=3)
}
fn wide(i: bits[1] id=4) -> bits[2] {
    table: bits[2][1] = literal(value=[0], id=5)
    ret value: bits[2] = array_index(table, indices=[i], assumed_in_bounds=true, id=6)
}"#,
    )?;
    let source = r#"extern fn narrow(i: bool) -> bool;
extern fn wide(i: bool) -> u2;
#[invariant] block child(clk, rst, i: bool) -> bool {
    reg q: bool = false;
    q := if i { false } else { wide(i) != u2:0 };
    !q
}
#[invariant] block parent(clk, rst, i: bool) -> bool {
    reg q: bool = false;
    q := if i { false } else { narrow(i) };
    !q
}"#;
    let plan = json!({
        "tactic":"Induct","lemmas":[],
        "transfers":{"row":{
            "child":"child","state":{"q":{"ref":"state.q"}},"inputs":{"i":{"ref":"input.i"}},
            "fact":{"ref":"property"}
        }},
        "subgoals":{"property":{"rule":"UseInvariant","transfer":"row","sample":"current"}}
    });
    fs::write(dir.path().join("plan.json"), serde_json::to_vec(&plan)?)?;
    let flags = [
        "--invariant=parent",
        "--tactic-json=plan.json",
        "--link-ir=lookups.ir",
    ];
    run(dir.path(), source, "bx-prove-invariant", &flags, true)?;
    // The reference lookup always returns zero. Only the alternate execution
    // can violate this inline assertion, and the child fact cannot discharge
    // it.
    let asserted = source.replace(
        "q := if i { false } else { narrow(i) };",
        "q := if i { false } else { narrow(i) };\n    assert!(!narrow(i), \"zero\");",
    );
    let (_, diagnostic) = run(dir.path(), &asserted, "bx-prove-invariant", &flags, false)?;
    assert!(
        diagnostic.contains("obligation remains open"),
        "{diagnostic}"
    );
    // Both reference lookups return zero. An unguarded write can capture a
    // different arbitrary value at index one even with a proved child fact.
    let broken = source.replace("if i { false } else { narrow(i) }", "narrow(i)");
    let (report, diagnostic) = run(dir.path(), &broken, "bx-prove-invariant", &flags, false)?;
    assert_eq!(
        report,
        "invariant parent ... INCONCLUSIVE\n0 proved; 0 bounded; 0 disproved; 1 inconclusive; 0 errors\n"
    );
    assert!(
        diagnostic.contains("obligation remains open"),
        "{diagnostic}"
    );
    Ok(())
}

#[test]
fn proof_calls_resolve_bx_names_and_linked_ir_symbols() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"pub fn stage(value: bool) -> bool { !value }
extern fn flip(value: bool) -> bool = "invert";
#[invariant] block helpers_agree(clk, value: bool) -> bool {
    stage(value) == flip(value)
}"#;
    fs::write(
        dir.path().join("helpers.ir"),
        r#"package helpers
fn flip(value: bits[1] id=1) -> bits[1] {
  ret result: bits[1] = identity(value, id=2)
}
fn invert(value: bits[1] id=3) -> bits[1] {
  ret result: bits[1] = not(value, id=4)
}
fn raw_forward(value: bits[1] id=5) -> bits[1] {
  ret result: bits[1] = invoke(value, to_apply=flip, id=6)
}"#,
    )?;
    // BX renames the IR keyword stage and binds flip to invert. The raw IR
    // symbol invert also remains callable. Inside raw_forward, the IR invoke
    // of flip still calls the original identity function.
    for (helper, operand) in [
        ("stage", "bits[1]:0"),
        ("flip", "bits[1]:0"),
        ("invert", "bits[1]:0"),
        ("raw_forward", "bits[1]:1"),
    ] {
        let plan = json!({
            "tactic":"Induct", "lemmas":[],
            "subgoals":{"property":{
                "rule":"Have", "fact":{"call":helper,"args":[{"literal":operand}]}
            }}
        });
        fs::write(dir.path().join("plan.json"), serde_json::to_vec(&plan)?)?;
        let (report, _) = run(
            dir.path(),
            source,
            "bx-prove-invariant",
            &[
                "--invariant=helpers_agree",
                "--tactic-json=plan.json",
                "--link-ir=helpers.ir",
            ],
            true,
        )?;
        assert_eq!(
            report,
            "invariant helpers_agree ... proved at k=1\n1 proved; 0 bounded; 0 disproved; 0 inconclusive; 0 errors\n",
            "{helper}"
        );
    }
    Ok(())
}

#[test]
fn transfer_checks_warm_reset_even_after_a_matching_initial_reset() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = format!(
        "{REGISTERED_OUTPUTS}\n{}",
        r#"pub fn first_reset_only(value: bool, reset: bool, started: bool) -> bool {
    if reset && !started { false } else { value }
}"#
    );
    let mut plan: Value = serde_json::from_str(REGISTERED_PLAN)?;
    let history = &mut plan["transfers"]["registered"]["history"];
    history["started"] = json!({
        "initial": {"literal":"bits[1]:0"}, "next": {"literal":"bits[1]:1"}
    });
    history["mask_q"]["next"] = json!({
        "call":"first_reset_only", "args":[{"ref":"input.mask"},{"ref":"reset"},{"ref":"history.started"}]
    });
    let (_, diagnostic) = run_plan(dir.path(), &source, "parent_registered", &plan, false)?;
    assert!(diagnostic.contains("edge correspondence"), "{diagnostic}");
    // A true intermediate fact cannot replace the generated register
    // equality on a later asserted reset edge.
    plan["transfers"]["registered"]["edge_correspondence"] = json!({"groups":[
        {"registers":["output_q"], "proof":{"rule":"Have", "fact":{"ref":"current.child.property"}}}
    ]});
    let (_, diagnostic) = run_plan(dir.path(), &source, "parent_registered", &plan, false)?;
    assert!(
        diagnostic.contains("output_q") && diagnostic.contains("Have continuation"),
        "{diagnostic}"
    );
    Ok(())
}

#[test]
fn current_child_guarantee_can_justify_the_next_matching_edge() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = format!(
        "{REGISTERED_OUTPUTS}\n{}",
        r#"
pub fn on_reset_or_equal(reset: bool, left: bool, right: bool) -> bool {
    reset || same_bit(left, right)
}
#[invariant] block guarded_parent(clk, rst, data: bool) -> bool {
    reg output_q: bool = false;
    reg reference_q: bool = false;
    #[lemma] let agree = same_bit(output_q, reference_q);
    output_q := data;
    reference_q := if agree { data } else { !data };
    agree
}"#
    );
    // The arbitrary pre-edge parent state can disagree. Once the simulation
    // matches, the child guarantee establishes 'agree', which determines the
    // selected register update and the next value of the history bit.
    let plan = json!({
        "tactic":"Induct", "lemmas":["agree"],
        "transfers":{"registered":{
            "child":"child_registered",
            "state":{"output_q":{"ref":"state.output_q"},"reference_q":{"ref":"state.reference_q"}},
            "inputs":{"data":{"ref":"input.data"}},
            "history":{"matched":{
                "initial":{"literal":"bits[1]:1"},
                "next":{"call":"on_reset_or_equal","args":[{"ref":"reset"},{"ref":"state.output_q"},{"ref":"state.reference_q"}]}
            }},
            "match":{"ref":"history.matched"},
            "fact":{"call":"same_bit","args":[{"ref":"state.output_q"},{"ref":"state.reference_q"}]}
        }},
        "subgoals":{
            "initialization":{"rule":"UseInvariant","transfer":"registered","sample":"current"},
            "preservation":{"rule":"UseInvariant","transfer":"registered","sample":"next"}
        }
    });
    run_plan(dir.path(), &source, "guarded_parent", &plan, true)?;
    // Assuming the child's next guarantee on the parent's next state here
    // would make the broken edge vacuously match. Its input must instead be
    // clocked using the already matched current state and current guarantee.
    let broken = source.replace("if agree { data } else { !data }", "!data");
    let (_, diagnostic) = run_plan(dir.path(), &broken, "guarded_parent", &plan, false)?;
    assert!(diagnostic.contains("edge correspondence"), "{diagnostic}");
    Ok(())
}

#[test]
fn an_inadmissible_child_input_or_unproved_child_cannot_license_a_parent_fact() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"enum Drive : u2 { Hold = 0, Swap = 3 }
#[invariant] block legal_child(clk, drive: Drive) -> bool {
    drive == Drive::Hold || drive == Drive::Swap
}
#[invariant] block raw_parent(clk, data: u2) -> bool { true }
"#;
    let mut plan = json!({
        "tactic":"Induct", "lemmas":[],
        "transfers":{"drive":{
            "child":"legal_child", "state":{}, "inputs":{"drive":{"ref":"input.data"}},
            "fact":{"literal":"bits[1]:1"}
        }},
        "subgoals":{"property":{"rule":"UseInvariant","transfer":"drive","sample":"current"}}
    });
    let (_, diagnostic) = run_plan(dir.path(), source, "raw_parent", &plan, false)?;
    assert!(diagnostic.contains("input admissibility"), "{diagnostic}");
    plan["transfers"]["drive"]["inputs"]["drive"] = json!({"literal":"bits[2]:0"});
    run_plan(dir.path(), source, "raw_parent", &plan, true)?;
    // This child fails for Swap even though this application drives only Hold.
    let false_child = source.replace(" || drive == Drive::Swap", "");
    let (_, diagnostic) = run_plan(dir.path(), &false_child, "raw_parent", &plan, false)?;
    assert!(
        diagnostic.contains("child invariant 'legal_child'"),
        "{diagnostic}"
    );
    Ok(())
}

#[test]
fn transfer_proves_every_fixed_lane_and_instantiates_the_consumers_lane() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = format!(
        "{REGISTERED_OUTPUTS}\n{}",
        r#"
pub fn lane(value: u2, index: bool) -> bool {
    if index { (value & u2:2) != u2:0 } else { (value & u2:1) != u2:0 }
}
#[invariant]
block parent_lanes(clk, rst, data: u2, selected: bool) -> bool {
    reg output_bank: u2 = u2:0;
    reg reference_bank: u2 = u2:0;
    output_bank := data;
    reference_bank := data;
    same_bit(lane(output_bank, selected), lane(reference_bank, selected))
}"#
    );
    let lane = |reference| {
        json!({
            "call":"lane", "args":[{"ref":reference},{"ref":"index.i"}]
        })
    };
    let mut plan = json!({
        "tactic":"Induct", "lemmas":[],
        "transfers":{"lane_transfer":{
            "child":"child_registered",
            "indices":{"i":{"type":"bits[1]","actual":{"ref":"input.selected"}}},
            "state":{"output_q":lane("state.output_bank"), "reference_q":lane("state.reference_bank")},
            "inputs":{"data":lane("input.data")},
            "fact":{"call":"same_bit","args":[lane("state.output_bank"),lane("state.reference_bank")]}
        }},
        "subgoals":{"property":{"rule":"UseInvariant", "transfer":"lane_transfer", "sample":"current"}}
    });
    run_plan(dir.path(), &source, "parent_lanes", &plan, true)?;
    // Even a consumer that asks only for lane zero needs a valid certificate
    // for every fixed index. This input mapping fails when the index is one.
    let zero = json!({"literal":"bits[1]:0"});
    plan["transfers"]["lane_transfer"]["indices"]["i"]["actual"] = zero.clone();
    plan["transfers"]["lane_transfer"]["inputs"]["data"]["args"][1] = zero;
    let (_, diagnostic) = run_plan(dir.path(), &source, "parent_lanes", &plan, false)?;
    assert!(diagnostic.contains("edge correspondence"), "{diagnostic}");
    Ok(())
}

#[test]
fn have_checks_the_theorem_and_every_instantiated_premise() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"pub fn clear(x: bool) -> bool { !x }
pub fn gated_clear(x: bool, enable: bool) -> bool { !(x && enable) }
#[invariant] block quiet(clk, rst, enable: bool) -> bool {
    reg q: bool = false;
    q := false;
    #[lemma] let q_clear = clear(q);
    gated_clear(q, enable)
}"#;
    let formal = |name: &str| json!({"ref":format!("param.{name}")});
    let mut plan = json!({
        "tactic":"Induct", "lemmas":["q_clear"],
        "theorems":{"clear_gate":{
            "parameters":{"x":"bits[1]","enable":"bits[1]"},
            "premises":[{"call":"clear","args":[formal("x")]}],
            "conclusion":{"call":"gated_clear","args":[formal("x"),formal("enable")]}
        }},
        "subgoals":{"property":{
            "rule":"Have", "fact":{"call":"gated_clear","args":[{"ref":"state.q"},{"ref":"input.enable"}]},
            "proof":{"rule":"UseTheorem","theorem":"clear_gate",
                "arguments":{"x":{"ref":"state.q"},"enable":{"ref":"input.enable"}},
                "premises":[{"rule":"Solve"}]},
            "then":{"rule":"Solve"}
        }}
    });
    let mut all_stages = plan.clone();
    let cut = plan["subgoals"]["property"].clone();
    all_stages["subgoals"]["initialization"] = cut.clone();
    all_stages["subgoals"]["preservation"] = cut;
    run_plan(dir.path(), source, "quiet", &all_stages, true)?;
    // A trivially valid continuation cannot certify a false intermediate
    // fact. The proof of the fact has only the assumptions that precede Have.
    let mut circular_cut = plan.clone();
    circular_cut["subgoals"]["property"] = json!({
        "rule":"Have","fact":{"literal":"bits[1]:0"}
    });
    let (_, diagnostic) = run_plan(dir.path(), source, "quiet", &circular_cut, false)?;
    assert!(
        diagnostic.contains("goal/Have fact: obligation remains open"),
        "{diagnostic}"
    );
    // Dropping the theorem premise makes the claimed theorem false, even
    // though the caller's register q is clear on every reachable cycle.
    let mut false_theorem = plan.clone();
    false_theorem["theorems"]["clear_gate"]["premises"] = json!([]);
    false_theorem["subgoals"]["property"]["proof"]["premises"] = json!([]);
    let (_, diagnostic) = run_plan(dir.path(), source, "quiet", &false_theorem, false)?;
    assert!(
        diagnostic.contains("theorem clear_gate: obligation remains open"),
        "{diagnostic}"
    );
    // The theorem is valid, but clear(enable) does not hold for every input.
    // The original property is still provable and must not hide this failure.
    plan["subgoals"]["property"]["proof"]["arguments"]["x"] = json!({"ref":"input.enable"});
    let (_, diagnostic) = run_plan(dir.path(), source, "quiet", &plan, false)?;
    assert!(
        diagnostic.contains("UseTheorem 'clear_gate'/premise 1"),
        "{diagnostic}"
    );
    plan["subgoals"]["property"]["proof"]["arguments"]["x"] = json!({"literal":"bits[2]:0"});
    let (_, diagnostic) = run_plan(dir.path(), source, "quiet", &plan, false)?;
    assert!(
        diagnostic.contains("argument 'x' expects bits[1], got bits[2]"),
        "{diagnostic}"
    );
    Ok(())
}
