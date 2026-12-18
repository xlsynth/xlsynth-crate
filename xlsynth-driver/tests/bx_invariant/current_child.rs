// SPDX-License-Identifier: Apache-2.0

//! Indexed edge proofs can select child observations from the current parent
//! sample while keeping each child's inputs, history and bounds choices local.

use std::fs;

use anyhow::Result;
use serde_json::{Value, json};

use super::composition::run_plan;
use super::run;

const CHILD: &str = r#"
pub fn row_at(row0: bool, row1: bool, index: bool) -> bool {
    if index { row1 } else { row0 }
}
pub fn clear(value: bool) -> bool { !value }

#[invariant] block child_clear(clk, rst) -> bool {
    reg q: bool = false;
    q := q;
    clear(q)
}"#;

/// Watch an arbitrary row for the transition proof, and consume the result
/// for the current input's selection in the parent property.
fn copy_plan() -> Value {
    let row = json!({"call":"row_at","args":[
        {"ref":"state.row0"},{"ref":"state.row1"},{"ref":"index.i"}
    ]});
    json!({
        "tactic":"Induct", "lemmas":[],
        "transfers":{"rows":{
            "child":"child_clear", "inputs":{}, "state":{"q":row},
            "indices":{"i":{"type":"bits[1]","actual":{"ref":"input.selected"}}},
            "fact":{"call":"clear","args":[row]},
            "edge_correspondence":{"groups":[{"registers":["q"],"proof":{
                "rule":"UseCurrentChild","indices":{"i":{"ref":"current.input.selected"}}
            }}]}
        }},
        "subgoals":{"property":{"rule":"UseInvariant","transfer":"rows","sample":"current"}}
    })
}

#[test]
fn copy_selected_row_uses_the_current_child_at_the_selected_index() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = format!(
        "{CHILD}\n{}",
        r#"
#[invariant] block copy_rows(clk, rst, selected: bool) -> bool {
    reg row0: bool = false;
    reg row1: bool = false;
    let data = row_at(row0, row1, selected);
    row0 := data;
    row1 := data;
    clear(data)
}"#
    );
    let plan = copy_plan();
    let (report, _) = run_plan(dir.path(), &source, "copy_rows", &plan, true)?;
    assert_eq!(
        report,
        "invariant copy_rows ... proved at k=1\n1 proved; 0 bounded; 0 disproved; 0 inconclusive; 0 errors\n"
    );

    // The arbitrary watched row can differ from the producer's selected row.
    let mut watched_only = plan.clone();
    watched_only["transfers"]["rows"]["edge_correspondence"]["groups"][0]["proof"] =
        json!({"rule":"Solve"});
    let (_, diagnostic) = run_plan(dir.path(), &source, "copy_rows", &watched_only, false)?;
    assert!(
        diagnostic.contains("transfer 'rows' edge correspondence"),
        "{diagnostic}"
    );

    // Reset still initializes every row, but an ordinary edge now sets both.
    let inverted = source.replace(":= data;", ":= !data;");
    let (report, diagnostic) = run_plan(dir.path(), &inverted, "copy_rows", &plan, false)?;
    assert_eq!(
        report,
        "invariant copy_rows ... INCONCLUSIVE\n0 proved; 0 bounded; 0 disproved; 1 inconclusive; 0 errors\n"
    );
    assert!(
        diagnostic.contains("transfer 'rows' edge correspondence"),
        "{diagnostic}"
    );
    let (report, _) = run(
        dir.path(),
        &inverted,
        "bx-prove-invariant",
        &["--invariant=child_clear"],
        true,
    )?;
    assert_eq!(
        report,
        "invariant child_clear ... proved at k=1\n1 proved; 0 bounded; 0 disproved; 0 inconclusive; 0 errors\n"
    );
    Ok(())
}

#[test]
fn selected_row_uses_its_own_input_and_live_history() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = format!(
        "{CHILD}\n{}",
        r#"
pub fn xor_bit(x: bool, y: bool) -> bool { x ^ y }
pub fn equal_bit(x: bool, y: bool) -> bool { x == y }
pub fn next_tag(mask: bool, reset: bool, index: bool) -> bool {
    if reset { index } else { mask ^ index }
}
pub fn row_contract(data: bool, tag: bool, index: bool, selected: bool) -> bool {
    (index != selected) || (data == tag)
}
#[invariant] block child_when_read(clk, rst, read: bool) -> bool {
    reg q: bool = false;
    q := false;
    !read || clear(q)
}
#[invariant] block encoded_rows(clk, rst, selected: bool, mask: bool) -> bool {
    reg row0: bool = false;
    reg row1: bool = true;
    reg mask_q: bool = false;
    let data = row_at(row0, row1, selected);
    let decoded = data ^ mask_q ^ selected;
    mask_q := mask;
    row0 := decoded ^ mask;
    row1 := !(decoded ^ mask);
    equal_bit(data, mask_q ^ selected)
}"#
    );
    let mut plan = copy_plan();
    let transfer = &mut plan["transfers"]["rows"];
    let row = transfer["state"]["q"].clone();
    let tag = json!({"call":"xor_bit","args":[{"ref":"state.mask_q"},{"ref":"index.i"}]});
    transfer["child"] = json!("child_when_read");
    transfer["inputs"]["read"] =
        json!({"call":"equal_bit","args":[{"ref":"index.i"},{"ref":"input.selected"}]});
    transfer["history"] = json!({"tag":{
        "initial":{"ref":"index.i"},
        "next":{"call":"next_tag","args":[{"ref":"input.mask"},{"ref":"reset"},{"ref":"index.i"}]}
    }});
    transfer["match"] = json!({"call":"equal_bit","args":[{"ref":"history.tag"},tag]});
    transfer["state"]["q"] = json!({"call":"xor_bit","args":[row,{"ref":"history.tag"}]});
    transfer["fact"] =
        json!({"call":"row_contract","args":[row,tag,{"ref":"index.i"},{"ref":"input.selected"}]});
    run_plan(dir.path(), &source, "encoded_rows", &plan, true)?;

    // The child at j observes read=true and row[j] == mask_q ^ j. Reusing
    // the watched tag[i] would justify writing one encoding to both rows.
    // Reinitializing tag[j] would also discard the violating mask_q=true
    // frames when assuming the selected match.
    let raw_copy = source
        .replace(
            "row0 := decoded ^ mask;",
            "row0 := if mask_q { data ^ mask_q ^ mask } else { decoded ^ mask };",
        )
        .replace(
            "row1 := !(decoded ^ mask);",
            "row1 := if mask_q { data ^ mask_q ^ mask } else { !(decoded ^ mask) };",
        );
    let (_, diagnostic) = run_plan(dir.path(), &raw_copy, "encoded_rows", &plan, false)?;
    assert!(
        diagnostic.contains("transfer 'rows' edge correspondence"),
        "{diagnostic}"
    );
    Ok(())
}

#[test]
fn sibling_selections_get_fresh_child_bounds_choices() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(
        dir.path().join("lookup.ir"),
        r#"package lookup
fn lookup(i: bits[1] id=1) -> bits[1] {
    table: bits[1][1] = literal(value=[0], id=2)
    ret value: bits[1] = array_index(table, indices=[i], assumed_in_bounds=true, id=3)
}"#,
    )?;
    let source = format!(
        "{CHILD}\n{}",
        r#"
extern fn lookup(i: bool) -> bool;
#[invariant] block guarded_child(clk, rst, i: bool) -> bool {
    reg q: bool = false;
    q := if i { false } else { lookup(i) };
    clear(q)
}
#[invariant] block merge_rows(clk, rst, selected: bool) -> bool {
    reg row0: bool = false;
    reg row1: bool = false;
    let data = row0 || row1;
    row0 := data;
    row1 := data;
    clear(row_at(row0, row1, selected))
}"#
    );
    let mut plan = copy_plan();
    let rows = &mut plan["transfers"]["rows"];
    rows["child"] = json!("guarded_child");
    rows["inputs"]["i"] = json!({"ref":"index.i"});
    // Both branches expand the guarded lookup in the same IR builder.
    // Each sample needs a fresh parameter for its arbitrary out-of-bounds
    // result.
    rows["edge_correspondence"]["groups"][0]["proof"] = json!({
        "rule":"Have","fact":{"call":"clear","args":[{"ref":"current.state.row0"}]},
        "proof":{"rule":"UseCurrentChild","indices":{"i":{"literal":"bits[1]:0"}}},
        "then":{"rule":"UseCurrentChild","indices":{"i":{"literal":"bits[1]:1"}}}
    });
    fs::write(dir.path().join("plan.json"), serde_json::to_vec(&plan)?)?;
    let (report, _) = run(
        dir.path(),
        &source,
        "bx-prove-invariant",
        &[
            "--invariant=merge_rows",
            "--tactic-json=plan.json",
            "--link-ir=lookup.ir",
        ],
        true,
    )?;
    assert_eq!(
        report,
        "invariant merge_rows ... proved at k=1\n1 proved; 0 bounded; 0 disproved; 0 inconclusive; 0 errors\n"
    );
    Ok(())
}
