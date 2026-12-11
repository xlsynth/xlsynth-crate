// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use serde_json::{Value, json};

use super::composition::{REGISTERED_OUTPUTS, REGISTERED_PLAN, run_plan};
use super::run;

#[test]
fn edge_groups_apply_producer_theorems_and_check_ungrouped_registers() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = format!(
        "{REGISTERED_OUTPUTS}\n{}",
        r#"
pub fn captures(q: bool, data: bool, reset: bool) -> bool {
    same_bit(q, on_edge(data, reset))
}
pub fn captures_masked(q: bool, mask_q: bool, data: bool, mask: bool, reset: bool) -> bool {
    captures(masked(q, mask_q), masked(data, mask), reset)
}"#
    );
    let mut plan: Value = serde_json::from_str(REGISTERED_PLAN)?;
    let formal = |name: &str| json!({"ref":format!("param.{name}")});
    // The producer and its history both capture pre-edge inputs. Applying
    // the theorem must establish both capture premises on this parent edge.
    plan["theorems"] = json!({"producer":{
        "parameters":{"q":"bits[1]", "mask_q":"bits[1]", "data":"bits[1]", "mask":"bits[1]", "reset":"bits[1]"},
        "premises":[
            {"call":"captures","args":[formal("q"), formal("data"), formal("reset")]},
            {"call":"captures","args":[formal("mask_q"), formal("mask"), formal("reset")]}
        ],
        "conclusion":{"call":"captures_masked","args":[formal("q"), formal("mask_q"), formal("data"), formal("mask"), formal("reset")]}
    }});
    plan["transfers"]["registered"]["edge_correspondence"] = json!({"groups":[
        {"registers":["output_q"],"proof":{
            "rule":"UseTheorem","theorem":"producer","arguments":{
                "q":{"ref":"next.state.output_q"}, "mask_q":{"ref":"next.history.mask_q"},
                "data":{"ref":"current.input.data"}, "mask":{"ref":"current.input.mask"},
                "reset":{"ref":"current.reset"}
            }
        }},
        {"registers":["reference_q"],"proof":{
            "rule":"Have","fact":{"ref":"current.child.property"},"then":{"rule":"Solve"}
        }}
    ]});
    run_plan(dir.path(), &source, "parent_registered", &plan, true)?;

    // The mapping still commutes, but the producer did not capture the fresh
    // input supplied after the edge. This theorem instance must stay open.
    let mut bad_premise = plan.clone();
    bad_premise["transfers"]["registered"]["edge_correspondence"]["groups"][0]["proof"]["arguments"]
        ["data"] = json!({"ref":"next.input.data"});
    let (_, diagnostic) = run_plan(
        dir.path(),
        &source,
        "parent_registered",
        &bad_premise,
        false,
    )?;
    assert!(
        diagnostic.contains("UseTheorem 'producer'/premise 1"),
        "{diagnostic}"
    );

    let transfer = &mut plan["transfers"]["registered"];
    transfer["edge_correspondence"]["groups"]
        .as_array_mut()
        .unwrap()
        .pop();
    transfer["history"]["older_mask"] = json!({
        "initial":{"literal":"bits[1]:0"},
        "next":{"call":"on_edge","args":[{"ref":"history.mask_q"},{"ref":"reset"}]}
    });
    transfer["state"]["reference_q"]["args"][1] = json!({"ref":"history.older_mask"});
    let (report, diagnostic) = run_plan(dir.path(), &source, "parent_registered", &plan, false)?;
    assert_eq!(
        report,
        "invariant parent_registered ... INCONCLUSIVE\n0 proved; 0 bounded; 0 disproved; 1 inconclusive; 0 errors\n"
    );
    assert!(
        diagnostic.contains(r#"edge correspondence ungrouped registers ["reference_q"]"#),
        "{diagnostic}"
    );
    // Putting the delayed register in the producer's group must still prove
    // its equality, even when the theorem establishes the first register's.
    plan["transfers"]["registered"]["edge_correspondence"]["groups"][0]["registers"] =
        json!(["output_q", "reference_q"]);
    let (_, diagnostic) = run_plan(dir.path(), &source, "parent_registered", &plan, false)?;
    assert!(
        diagnostic.contains(r#"registers ["output_q", "reference_q"]"#)
            && diagnostic.contains("UseTheorem 'producer'/conclusion"),
        "{diagnostic}"
    );
    let (report, _) = run(
        dir.path(),
        &source,
        "bx-prove-invariant",
        &["--invariant=child_registered"],
        true,
    )?;
    assert_eq!(
        report,
        "invariant child_registered ... proved at k=1\n1 proved; 0 bounded; 0 disproved; 0 inconclusive; 0 errors\n"
    );
    Ok(())
}

#[test]
fn edge_groups_preserve_match_on_warm_reset_after_covering_all_registers() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = format!(
        "{REGISTERED_OUTPUTS}\n{}",
        r#"
pub fn reset_before_start(reset: bool, started: bool) -> bool { !reset || !started }
"#
    );
    let mut plan: Value = serde_json::from_str(REGISTERED_PLAN)?;
    let transfer = &mut plan["transfers"]["registered"];
    transfer["edge_correspondence"] = json!({"groups":[
        {"registers":["output_q", "reference_q"],"proof":{"rule":"Solve"}}
    ]});
    transfer["history"]["started"] = json!({
        "initial":{"literal":"bits[1]:0"},"next":{"literal":"bits[1]:1"}
    });
    transfer["history"]["matched"] = json!({
        "initial":{"literal":"bits[1]:1"},
        "next":{"call":"reset_before_start","args":[{"ref":"reset"},{"ref":"history.started"}]}
    });
    transfer["match"] = json!({"ref":"history.matched"});
    let (_, diagnostic) = run_plan(dir.path(), &source, "parent_registered", &plan, false)?;
    assert!(
        diagnostic.contains("edge correspondence match preservation"),
        "{diagnostic}"
    );
    Ok(())
}

#[test]
fn edge_group_proofs_cannot_assume_the_transfer_or_its_successor_guarantee() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut plan: Value = serde_json::from_str(REGISTERED_PLAN)?;
    for (proof, diagnostic_text) in [
        (
            json!({
                "rule":"Have","fact":{"literal":"bits[1]:1"},
                "proof":{"rule":"UseInvariant","transfer":"registered","sample":"current"}
            }),
            "transfer fact unavailable at this sample",
        ),
        (
            json!({"rule":"Have","fact":{"ref":"next.child.property"}}),
            "unknown proof reference 'next.child.property'",
        ),
        (
            json!({"rule":"Have","fact":{"ref":"goal"}}),
            "unknown proof reference 'goal'",
        ),
    ] {
        plan["transfers"]["registered"]["edge_correspondence"] = json!({"groups":[{
            "registers":["output_q"],"proof":proof
        }]});
        let (_, diagnostic) = run_plan(
            dir.path(),
            REGISTERED_OUTPUTS,
            "parent_registered",
            &plan,
            false,
        )?;
        assert!(diagnostic.contains(diagnostic_text), "{diagnostic}");
    }
    Ok(())
}

#[test]
fn explicit_groups_reject_unknown_duplicate_and_empty_register_lists() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut plan: Value = serde_json::from_str(REGISTERED_PLAN)?;
    let group = |registers: &[&str]| json!({"registers":registers, "proof":{"rule":"Solve"}});
    for (groups, diagnostic_text) in [
        (
            vec![group(&["missing"])],
            "unknown child register 'missing'",
        ),
        (
            vec![group(&["output_q", "output_q"])],
            "duplicate child register 'output_q'",
        ),
        (
            vec![group(&["output_q", "reference_q"]), group(&["reference_q"])],
            "duplicate child register 'reference_q'",
        ),
        (vec![group(&[])], "empty register group"),
    ] {
        plan["transfers"]["registered"]["edge_correspondence"] = json!({"groups":groups});
        let (_, diagnostic) = run_plan(
            dir.path(),
            REGISTERED_OUTPUTS,
            "parent_registered",
            &plan,
            false,
        )?;
        assert!(diagnostic.contains(diagnostic_text), "{diagnostic}");
    }
    Ok(())
}

#[test]
fn indexed_transfer_checks_the_joint_domain_before_using_a_selected_match() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut plan: Value = serde_json::from_str(REGISTERED_PLAN)?;
    let equal_indices = json!({"call":"same_bit","args":[{"ref":"index.i"},{"ref":"index.k"}]});
    let index_zero = json!({"literal":"bits[1]:0"});
    let transfer = &mut plan["transfers"]["registered"];
    transfer["indices"] = json!({
        "i":{"type":"bits[1]","actual":index_zero,"valid":equal_indices},
        "k":{"type":"bits[1]","actual":index_zero}
    });
    // The current match holds precisely on the domain. Assuming the selected
    // match before proving membership would make an invalid selection vacuous.
    transfer["match"] = equal_indices;
    transfer["edge_correspondence"] = json!({"groups":[{
        "registers":["output_q"],"proof":{
            "rule":"UseCurrentChild","indices":{
                "i":{"ref":"current.input.data"},"k":{"ref":"current.input.data"}
            }
        }
    }]});
    run_plan(
        dir.path(),
        REGISTERED_OUTPUTS,
        "parent_registered",
        &plan,
        true,
    )?;

    let mut bad_edge_index = plan.clone();
    bad_edge_index["transfers"]["registered"]["edge_correspondence"]["groups"][0]["proof"]["indices"]
        ["k"] = index_zero;
    let (_, diagnostic) = run_plan(
        dir.path(),
        REGISTERED_OUTPUTS,
        "parent_registered",
        &bad_edge_index,
        false,
    )?;
    assert!(
        diagnostic.contains("UseCurrentChild/index validity"),
        "{diagnostic}"
    );

    let mut bad_consumer = plan.clone();
    bad_consumer["transfers"]["registered"]["indices"]["i"]["actual"] = json!({"ref":"input.data"});
    let (_, diagnostic) = run_plan(
        dir.path(),
        REGISTERED_OUTPUTS,
        "parent_registered",
        &bad_consumer,
        false,
    )?;
    assert!(
        diagnostic.contains("UseInvariant 'registered' at current/index validity"),
        "{diagnostic}"
    );

    plan["transfers"]["registered"]["indices"]["i"]["valid"] = json!({"ref":"input.data"});
    let (_, diagnostic) = run_plan(
        dir.path(),
        REGISTERED_OUTPUTS,
        "parent_registered",
        &plan,
        false,
    )?;
    assert!(
        diagnostic.contains("unknown proof reference 'input.data'"),
        "{diagnostic}"
    );
    Ok(())
}

#[test]
fn current_child_requires_exact_typed_indices_from_the_current_edge_group() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut plan: Value = serde_json::from_str(REGISTERED_PLAN)?;
    let transfer = &mut plan["transfers"]["registered"];
    transfer["indices"] = json!({"i":{"type":"bits[1]","actual":{"ref":"input.data"}}});
    transfer["edge_correspondence"] = json!({"groups":[{
        "registers":["output_q"], "proof":{"rule":"UseCurrentChild","indices":{}}
    }]});
    for indices in [
        json!({}),
        json!({"i":{"ref":"index.i"},"extra":{"ref":"index.i"}}),
        json!({"i":{"literal":"bits[2]:0"}}),
        json!({"i":{"ref":"next.input.data"}}),
    ] {
        plan["transfers"]["registered"]["edge_correspondence"]["groups"][0]["proof"]["indices"] =
            indices;
        let (_, diagnostic) = run_plan(
            dir.path(),
            REGISTERED_OUTPUTS,
            "parent_registered",
            &plan,
            false,
        )?;
        assert!(diagnostic.contains("UseCurrentChild"), "{diagnostic}");
    }
    plan["transfers"]["registered"]["edge_correspondence"]["groups"] = json!([]);
    plan["subgoals"]["property"] =
        json!({"rule":"UseCurrentChild","indices":{"i":{"ref":"current.input.data"}}});
    let (_, diagnostic) = run_plan(
        dir.path(),
        REGISTERED_OUTPUTS,
        "parent_registered",
        &plan,
        false,
    )?;
    assert!(diagnostic.contains("UseCurrentChild"), "{diagnostic}");
    Ok(())
}
