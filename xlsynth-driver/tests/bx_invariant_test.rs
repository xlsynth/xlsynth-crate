// SPDX-License-Identifier: Apache-2.0

//! End-to-end soundness checks for bounded and inductive BX properties.

#![cfg(feature = "has-bitwuzla")]

use std::fs;
use std::path::Path;
use std::process::Command;

use anyhow::Result;

#[path = "bx_invariant/composition.rs"]
mod composition;

const PARITY: &str = r#"#[invariant]
block parity_equivalent(clk, rst, toggle: bool) -> bool {
    reg lhs: u2 = u2:0;
    reg rhs: bool = false;
    #[lemma]
    let lhs_is_live = lhs < u2:2;
    if toggle {
        if lhs_is_live { lhs := lhs ^ u2:1; }
        rhs := !rhs;
    }
    (lhs == u2:1) == rhs
}
"#;

fn run(
    root: &Path,
    source: &str,
    command: &str,
    flags: &[&str],
    success: bool,
) -> Result<(String, String)> {
    fs::write(root.join("suite.bx"), source)?;
    let output = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
        .current_dir(root)
        .env_remove("RUST_LOG")
        .env("NO_COLOR", "1")
        .args([command, "suite.bx"])
        .args(flags)
        .output()?;
    let stdout = String::from_utf8(output.stdout)?;
    let stderr = String::from_utf8(output.stderr)?;
    assert_eq!(output.status.success(), success, "{stdout}\n{stderr}");
    Ok((stdout, stderr))
}

const TACTIC_SUITE: &str = r#"enum Drive : u2 { Hold = 0, Swap = 3 }
#[invariant]
block registers_stay_clear_other(clk, rst) -> bool {
    #[lemma] let decoy = true;
    false
}
#[invariant]
block registers_stay_clear(clk, rst, drive: Drive) -> bool {
    reg a: bool = false;
    reg b: bool = false;
    if drive == Drive::Swap {
        a := b;
        b := a;
    }
    #[lemma] let a_clear = !a;
    #[lemma] let b_clear = !b;
    #[lemma] let a_set = a;
    !(a || b) && (drive == Drive::Hold || drive == Drive::Swap)
}
"#;

#[test]
fn inline_assertion_needs_three_induction_steps() -> Result<()> {
    // Reset reaches only zero. The unreachable sequence 1, 2, 3 defeats
    // induction at k=2, but has no legal predecessor at k=3.
    let source = r#"pub block counter(clk) -> u2 {
    reg q: u2 = 0;
    q := if q == 0 { u2:0 } else { q + u2:1 };
    assert!(q != u2:3);
    q
}"#;
    let dir = tempfile::tempdir()?;
    for polarity in ["--reset-active-low=false", "--reset-active-low=true"] {
        let (open, _) = run(
            dir.path(),
            source,
            "bx-prove-invariant",
            &["--top=counter", "--max-depth=2", polarity],
            false,
        )?;
        assert_eq!(
            open,
            "block assertions counter ... INCONCLUSIVE\n0 proved; 0 bounded; 0 disproved; 1 inconclusive; 0 errors\n"
        );
        let (proved, _) = run(
            dir.path(),
            source,
            "bx-prove-invariant",
            &["--top=counter", "--max-depth=3", polarity],
            true,
        )?;
        assert_eq!(
            proved,
            "block assertions counter ... proved at k=3\n1 proved; 0 bounded; 0 disproved; 0 inconclusive; 0 errors\n"
        );
    }
    Ok(())
}

#[test]
fn nested_assertions_replay_the_first_bad_edge_in_both_modes() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(
        dir.path().join("child.bx"),
        r#"pub block count(clk, enable: bool) -> u2 {
    reg q: u2 = 0;
    q := q + u2:1;
    assert!(q <= u2:3, "early");
    if enable { assert!(q != u2:2, "late"); }
    q
}"#,
    )?;
    let source = r#"use child::count;
pub block wrapper(clk, enable: bool) -> u2 {
    let value = count(enable);
    value
}
#[invariant]
block observe(clk, rst, enable: bool) -> bool {
    let value = wrapper(enable);
    value <= u2:3
}"#;
    let (bounded, _) = run(
        dir.path(),
        source,
        "bx-prove-invariant",
        &["--top=wrapper", "--mode=bmc", "--max-depth=2"],
        true,
    )?;
    assert_eq!(
        bounded,
        "block assertions wrapper ... passed 2 bounded cycles\n0 proved; 1 bounded; 0 disproved; 0 inconclusive; 0 errors\n"
    );
    // The imported child contributes to the wrapper, not a separate entry
    // point.
    let (all, _) = run(
        dir.path(),
        source,
        "bx-prove-invariant",
        &["--mode=bmc", "--max-depth=2"],
        true,
    )?;
    assert_eq!(
        all,
        format!(
            "invariant observe ... passed 2 bounded cycles\n0 proved; 1 bounded; 0 disproved; 0 inconclusive; 0 errors\n{bounded}"
        )
    );
    for selection in ["--top=wrapper", "--invariant=observe"] {
        for mode in ["--mode=bmc", "--mode=induction"] {
            let (report, trace) = run(
                dir.path(),
                source,
                "bx-prove-invariant",
                &[selection, mode, "--max-depth=3", "--reset-active-low"],
                false,
            )?;
            assert!(
                report.contains("1 disproved; 0 inconclusive; 0 errors"),
                "{report}"
            );
            assert!(
                trace.contains(
                    "at cycle 2: IR assertion 'late' failed: assertion failed at child.bx:5:17"
                ),
                "{trace}"
            );
            assert!(
                trace.contains("cycle 2: [enable=bits[1]:1, rst=false]"),
                "{trace}"
            );
        }
    }
    Ok(())
}

#[test]
fn direct_proofs_check_only_the_selected_assertions_over_legal_inputs() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"enum Op : u2 { Idle = 0, Run = 3 }
block valid(op: Op) -> bool {
    if op != Op::Idle { assert!(op == Op::Run); }
    false
}
block invalid(x: bool) -> bool { assert!(x); x }
block empty(clk, x: bool) -> bool { reg q: bool; q := x; q }
#[invariant] block other(clk) -> bool { false }"#;
    run(
        dir.path(),
        source,
        "bx-prove-invariant",
        &["--top=valid"],
        true,
    )?;
    for (flags, expected) in [
        (
            vec!["--top=invalid"],
            "IR assertion failed: assertion failed at suite.bx:6:",
        ),
        (vec!["--top=empty"], "has no reachable inline assertions"),
        (vec!["--top=missing"], "no block named 'missing'"),
        (
            vec!["--top=valid", "--invariant=other"],
            "cannot be used with",
        ),
    ] {
        let (report, diagnostic) = run(dir.path(), source, "bx-prove-invariant", &flags, false)?;
        assert!(diagnostic.contains(expected), "{diagnostic}");
        if flags == ["--top=empty"] {
            assert!(report.is_empty(), "{report}");
        }
    }
    Ok(())
}

#[test]
fn induct_checks_the_selected_relation_and_exact_property() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let flags = [
        "--invariant=registers_stay_clear",
        "--tactic_json=tactic.json",
    ];
    let tactic_path = dir.path().join("tactic.json");
    fs::write(
        &tactic_path,
        r#"{"tactic":"Induct","lemmas":["a_clear","b_clear"]}"#,
    )?;
    let (status, _) = run(dir.path(), TACTIC_SUITE, "bx-prove-invariant", &flags, true)?;
    assert_eq!(
        status,
        "invariant registers_stay_clear ... proved at k=1\n1 proved; 0 bounded; 0 disproved; 0 inconclusive; 0 errors\n"
    );

    // Reset clears a. Either bit can feed the other, so both clear bits are
    // needed for the relation to be closed under a clock. The empty relation
    // cannot imply the property on an arbitrary state, even though the
    // property itself is inductive.
    for (lemmas, obligation) in [
        (vec!["a_set"], "Induct reset establishment"),
        (vec!["a_clear"], "Induct clock preservation"),
        (vec![], "Induct property implication"),
    ] {
        let tactic = serde_json::json!({"tactic": "Induct", "lemmas": lemmas});
        fs::write(&tactic_path, serde_json::to_vec(&tactic)?)?;
        let (status, diagnostic) = run(
            dir.path(),
            TACTIC_SUITE,
            "bx-prove-invariant",
            &flags,
            false,
        )?;
        assert_eq!(
            status,
            "invariant registers_stay_clear ... INCONCLUSIVE\n0 proved; 0 bounded; 0 disproved; 1 inconclusive; 0 errors\n"
        );
        let expected = format!("{obligation}: failed for lemmas {lemmas:?}");
        assert!(
            diagnostic.lines().any(|line| line == expected),
            "{diagnostic}"
        );
    }
    Ok(())
}

#[test]
fn induct_resolves_lemmas_only_on_the_selected_invariant() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(
        dir.path().join("tactic.json"),
        r#"{"tactic":"Induct","lemmas":["decoy"]}"#,
    )?;
    for (selector, expected) in [
        (
            "--invariant=registers_stay_clear",
            "unknown lemma 'decoy' in invariant 'registers_stay_clear'",
        ),
        (
            "--invariant=registers_stay",
            "no #[invariant] block named 'registers_stay'",
        ),
    ] {
        let (_, diagnostic) = run(
            dir.path(),
            TACTIC_SUITE,
            "bx-prove-invariant",
            &[selector, "--tactic_json=tactic.json"],
            false,
        )?;
        assert!(diagnostic.contains(expected), "{diagnostic}");
    }
    Ok(())
}

#[test]
fn tactic_json_requires_a_named_induction_goal() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("tactic.json");
    fs::write(&path, r#"{"tactic":"Induct","lemmas":[]}"#)?;
    let tactic = "--tactic_json=tactic.json";
    let goal = "--invariant=registers_stay_clear";
    for (flags, expected) in [
        (vec![tactic], "--invariant"),
        (vec![tactic, "--invariant=a,b"], "exactly one --invariant"),
        (
            vec![tactic, goal, "--mode=bmc"],
            "Induct requires --mode induction",
        ),
    ] {
        let (_, diagnostic) = run(
            dir.path(),
            TACTIC_SUITE,
            "bx-prove-invariant",
            &flags,
            false,
        )?;
        assert!(diagnostic.contains(expected), "{diagnostic}");
    }
    fs::write(
        &path,
        r#"{"tactic":"Induct","lemmas":[],"property":"registers_stay_clear_other"}"#,
    )?;
    let (_, diagnostic) = run(
        dir.path(),
        TACTIC_SUITE,
        "bx-prove-invariant",
        &[tactic, goal],
        false,
    )?;
    assert!(
        diagnostic.contains("unknown field `property`"),
        "{diagnostic}"
    );

    let (status, _) = run(
        dir.path(),
        TACTIC_SUITE,
        "bx-prove-invariant",
        &["--invariant=registers_stay_clear_other"],
        false,
    )?;
    assert_eq!(
        status,
        "invariant registers_stay_clear_other ... DISPROVED\n0 proved; 0 bounded; 1 disproved; 0 inconclusive; 0 errors\n"
    );
    Ok(())
}

#[test]
fn induct_checks_reachable_operations_after_lemma_selection() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let tactic_path = dir.path().join("tactic.json");
    let flags = [
        "--invariant=chosen",
        "--tactic_json=tactic.json",
        "--warnings-as-errors=false",
    ];
    let source = r#"#[invariant]
block chosen(clk, x: u4) -> bool {
    let (p, q) = umulp(x, x);
    #[lemma] let unused = p == q;
    true
}
"#;
    let nested = r#"fn pair(x: u4) -> bool {
    let (p, q) = umulp(x, x);
    p == q
}
fn compare_parts(x: u4) -> bool { pair(x) }
#[invariant] block chosen(clk, x: u4) -> bool {
    #[lemma] let unused = compare_parts(x);
    true
}
"#;
    let empty = r#"{"tactic":"Induct","lemmas":[]}"#;
    let selected = r#"{"tactic":"Induct","lemmas":["unused"]}"#;
    fs::write(&tactic_path, empty)?;
    for bx in [source, nested] {
        let (status, _) = run(dir.path(), bx, "bx-prove-invariant", &flags, true)?;
        assert_eq!(
            status,
            "invariant chosen ... proved at k=1\n1 proved; 0 bounded; 0 disproved; 0 inconclusive; 0 errors\n"
        );
    }

    let property_uses_lemma = source.replace("    true\n", "    unused\n");
    let effectful = r#"block monitored(clk, x: u4) -> bool {
    assert!(x == u4:0, "zero_input");
    x == u4:0
}
#[invariant] block chosen(clk, x: u4) -> bool {
    #[lemma] let unused = monitored(x);
    true
}
"#;
    for (tactic, bx, expected) in [
        (selected, source, "reachable partial-product multiply"),
        (selected, nested, "reachable partial-product multiply"),
        (
            empty,
            property_uses_lemma.as_str(),
            "reachable partial-product multiply",
        ),
        (
            empty,
            effectful,
            "Induct property implication: failed for lemmas []",
        ),
    ] {
        fs::write(&tactic_path, tactic)?;
        let (_, diagnostic) = run(dir.path(), bx, "bx-prove-invariant", &flags, false)?;
        assert!(diagnostic.contains(expected), "{diagnostic}");
    }
    Ok(())
}

#[test]
fn independently_proved_lemma_closes_equivalence() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let (proved, _) = run(
        dir.path(),
        PARITY,
        "bx-prove-invariant",
        &["--engine=bitwuzla"],
        true,
    )?;
    assert_eq!(
        proved,
        "invariant parity_equivalent ... proved at k=1\n1 proved; 0 bounded; 0 disproved; 0 inconclusive; 0 errors\n"
    );
    // Demoting the annotation preserves the value and both machines' behavior.
    let bare = PARITY.replace("#[lemma]", "");
    let (open, diagnostic) = run(
        dir.path(),
        &bare,
        "bx-prove-invariant",
        &["--max-depth=4"],
        false,
    )?;
    assert_eq!(
        open,
        "invariant parity_equivalent ... INCONCLUSIVE\n0 proved; 0 bounded; 0 disproved; 1 inconclusive; 0 errors\n"
    );
    assert!(
        diagnostic.contains("property induction step remains open at k=4"),
        "{diagnostic}"
    );
    let (bounded, _) = run(
        dir.path(),
        &bare,
        "bx-prove-invariant",
        &["--mode=bmc", "--max-depth=4"],
        true,
    )?;
    assert_eq!(
        bounded,
        "invariant parity_equivalent ... passed 4 bounded cycles\n0 proved; 1 bounded; 0 disproved; 0 inconclusive; 0 errors\n"
    );
    run(
        dir.path(),
        PARITY,
        "bx-test",
        &["--invariant-cycles=4", "--quickcheck-trials=4"],
        true,
    )?;
    Ok(())
}

#[test]
fn a_marked_lookup_can_affect_an_assertion_only_off_reset() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(
        dir.path().join("lookup.ir"),
        r#"package linked
fn lookup(i: bits[1] id=1) -> bits[1] {
  table: bits[1][1] = literal(value=[1], id=2)
  ret value: bits[1] = array_index(table, indices=[i], assumed_in_bounds=true, id=3)
}
"#,
    )?;
    // The reference lookup always returns true. Only the arbitrary
    // out-of-range result can falsify the active hardware assertion.
    let source = r#"#![allow(block_reset_signal)]
extern fn lookup(i: bool) -> bool;
block monitored(clk, rst) -> bool {
    assert!(lookup(rst), "in_bounds");
    true
}"#;
    for polarity in ["--reset-active-low=false", "--reset-active-low=true"] {
        let flags = ["--top=monitored", "--link-ir=lookup.ir", polarity];
        run(dir.path(), source, "bx-prove-invariant", &flags, true)?;
        let broken = source.replace("lookup(rst)", "lookup(!rst)");
        let (_, trace) = run(dir.path(), &broken, "bx-prove-invariant", &flags, false)?;
        assert!(
            trace.contains("observable assumed_in_bounds violation"),
            "{trace}"
        );
        assert!(trace.contains("frame 1 node 3=bits[1]:0"), "{trace}");
    }
    Ok(())
}

#[test]
fn proves_bounds_inductively_and_detects_a_changed_final_register() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(
        dir.path().join("lookup.ir"),
        r#"package linked
fn lookup(i: bits[2] id=1) -> bits[1] {
  table: bits[1][3] = literal(value=[0, 1, 0], id=2)
  ret value: bits[1] = array_index(table, indices=[i], assumed_in_bounds=true, id=3)
}
"#,
    )?;
    let safe = r#"extern fn lookup(i: u2) -> bool;
#[invariant] block ring(clk, rst) -> bool {
    reg q: u2 = u2:0;
    q := if q == u2:2 { u2:0 } else { q + u2:1 };
    #[lemma] let valid = q < u2:3;
    lookup(q) == lookup(q)
}
"#;
    let (report, _) = run(
        dir.path(),
        safe,
        "bx-prove-invariant",
        &["--link-ir=lookup.ir", "--max-depth=1"],
        true,
    )?;
    assert_eq!(
        report,
        "invariant ring ... proved at k=1\n1 proved; 0 bounded; 0 disproved; 0 inconclusive; 0 errors\n"
    );

    let wrapping = r#"extern fn lookup(i: u2) -> bool;
#[invariant] block wrapping(clk, rst) -> bool {
    reg q: u2 = u2:0;
    reg previous: bool;
    q := q + u2:1;
    previous := lookup(if rst { u2:0 } else { q });
    previous == previous
}
"#;
    let flags = ["--link-ir=lookup.ir", "--mode=bmc", "--max-depth=3"];
    let (report, _) = run(dir.path(), wrapping, "bx-prove-invariant", &flags, true)?;
    assert_eq!(
        report,
        "invariant wrapping ... passed 3 bounded cycles\n0 proved; 1 bounded; 0 disproved; 0 inconclusive; 0 errors\n"
    );
    let flags = ["--link-ir=lookup.ir", "--mode=bmc", "--max-depth=4"];
    let (report, trace) = run(dir.path(), wrapping, "bx-prove-invariant", &flags, false)?;
    assert_eq!(
        report,
        "invariant wrapping ... DISPROVED\n0 proved; 0 bounded; 1 disproved; 0 inconclusive; 0 errors\n"
    );
    assert!(
        trace.contains("observable assumed_in_bounds violation"),
        "{trace}"
    );
    assert!(trace.contains("power-up registers: ["), "{trace}");
    assert!(trace.contains("cycle 3: [rst=false]"), "{trace}");
    assert!(trace.contains("frame 4 node 3=bits[1]:1"), "{trace}");
    Ok(())
}

#[test]
fn reports_the_solver_model_when_a_marked_lookup_can_change_a_lemma() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(
        dir.path().join("lookup.ir"),
        r#"package linked
fn lookup(i: bits[2] id=1) -> bits[1] {
  table: bits[1][3] = literal(value=[1, 1, 1], id=2)
  ret value: bits[1] = array_index(table, indices=[i], assumed_in_bounds=true, id=3)
}
"#,
    )?;
    let source = r#"extern fn lookup(i: u2) -> bool;
#[invariant] block reads(clk, i: u2) -> bool {
    #[lemma] let first = lookup(u2:0);
    #[lemma]
    let selected = lookup(i);
    true
}
"#;
    let (report, trace) = run(
        dir.path(),
        source,
        "bx-prove-invariant",
        &["--link-ir=lookup.ir", "--mode=bmc", "--max-depth=1"],
        false,
    )?;
    assert_eq!(
        report,
        "invariant reads ... DISPROVED\n0 proved; 0 bounded; 1 disproved; 0 inconclusive; 0 errors\n"
    );
    assert!(
        trace.contains("observable assumed_in_bounds violation"),
        "{trace}"
    );
    assert!(trace.contains("i=bits[2]:3"), "{trace}");
    assert!(trace.contains("frame 0 node 3=bits[1]:0"), "{trace}");
    Ok(())
}

#[test]
fn reachable_false_helpers_cannot_strengthen_a_proof() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"#[invariant]
block bad_helper(clk, rst) -> bool {
    reg count: u2 = u2:0;
    count := count + u2:1;
    #[lemma]
    let stays_small = count < u2:2;
    true
}
"#;
    let (_, diagnostic) = run(
        dir.path(),
        source,
        "bx-prove-invariant",
        &["--max-depth=2"],
        false,
    )?;
    assert!(
        diagnostic.contains("lemma group induction step remains open at k=2"),
        "{diagnostic}"
    );
    for mode in ["--mode=induction", "--mode=bmc"] {
        let (status, trace) = run(
            dir.path(),
            source,
            "bx-prove-invariant",
            &[mode, "--max-depth=3"],
            false,
        )?;
        assert_eq!(
            status,
            "invariant bad_helper ... DISPROVED\n0 proved; 0 bounded; 1 disproved; 0 inconclusive; 0 errors\n"
        );
        assert!(trace.contains("stays_small"), "{trace}");
    }
    let vacuous = source
        .replace("count < u2:2", "false")
        .replace("    true", "    false");
    let (_, trace) = run(dir.path(), &vacuous, "bx-prove-invariant", &[], false)?;
    assert!(trace.contains("stays_small"), "{trace}");
    Ok(())
}

#[test]
fn arbitrary_power_up_and_repeated_resets_are_in_the_initialized_check() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"#[invariant]
block arbitrary_power_up(clk, rst, write: bool) -> bool {
    reg held: bool;
    if write { held := false; }
    !held
}
#[invariant]
block reset_can_recur(clk, rst) -> bool {
    reg sampled: bool = false;
    sampled := true;
    !(rst && sampled)
}
#[invariant]
block before_first_clock(clk) -> bool {
    reg sampled: bool;
    sampled := false;
    !sampled
}
"#;
    let (status, _) = run(
        dir.path(),
        source,
        "bx-prove-invariant",
        &["--max-depth=2", "--reset-active-low"],
        false,
    )?;
    assert_eq!(
        status,
        "invariant arbitrary_power_up ... DISPROVED\ninvariant reset_can_recur ... DISPROVED\ninvariant before_first_clock ... DISPROVED\n0 proved; 0 bounded; 3 disproved; 0 inconclusive; 0 errors\n"
    );
    Ok(())
}

#[test]
fn longer_induction_and_jointly_inductive_lemmas() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"#[invariant]
block shift(clk, rst) -> bool {
    reg a: bool = false;
    reg b: bool = false;
    a := b;
    b := false;
    !a
}
#[invariant]
block mutually_preserved(clk, rst) -> bool {
    reg a: bool = false;
    reg b: bool = false;
    a := b;
    b := a;
    #[lemma]
    let a_clear = !a;
    #[lemma]
    let b_clear = !b;
    !(a || b)
}
"#;
    let (status, _) = run(
        dir.path(),
        source,
        "bx-prove-invariant",
        &["--max-depth=2"],
        true,
    )?;
    assert_eq!(
        status,
        "invariant shift ... proved at k=2\ninvariant mutually_preserved ... proved at k=1\n2 proved; 0 bounded; 0 disproved; 0 inconclusive; 0 errors\n"
    );
    Ok(())
}

#[test]
fn compares_imported_dslx_steps_on_a_shared_typed_input() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(
        dir.path().join("parity.x"),
        r#"pub fn f(i: bool, s: u2) -> (bool, u2) {
    let next = if s < u2:2 && i { s ^ u2:1 } else { s };
    (s == u2:1, next)
}
pub fn g(i: bool, s: bool) -> (bool, bool) {
    (s, s ^ i)
}
"#,
    )?;
    let source = r#"use parity;
enum Command : u2 { Hold = 0, Toggle = 3 }
struct Drive { cmd: Command }
#[invariant]
block parity_from_library(clk, rst, drive: Drive) -> bool {
    reg lhs: u2 = u2:0;
    reg rhs: bool = false;
    #[lemma]
    let valid_command = drive.cmd == Command::Hold || drive.cmd == Command::Toggle;
    #[lemma]
    let lhs_is_live = lhs < u2:2;
    let toggle = drive.cmd == Command::Toggle;
    let (a, next_a) = parity::f(toggle, lhs);
    let (b, next_b) = parity::g(toggle, rhs);
    lhs := next_a;
    rhs := next_b;
    a == b
}
"#;
    let (status, _) = run(
        dir.path(),
        source,
        "bx-prove-invariant",
        &["--max-depth=1"],
        true,
    )?;
    assert_eq!(
        status,
        "invariant parity_from_library ... proved at k=1\n1 proved; 0 bounded; 0 disproved; 0 inconclusive; 0 errors\n"
    );
    Ok(())
}

#[test]
fn proves_observational_equivalence_examples_and_distinguishes_failures() -> Result<()> {
    let examples =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/bx-observational-equivalence");
    let dir = tempfile::tempdir()?;
    for module in [
        "add_vs_widening.x",
        "binary_vs_one_hot_latched_detector.x",
        "unreachable_state_elimination.x",
    ] {
        fs::copy(examples.join(module), dir.path().join(module))?;
    }
    let harness = fs::read_to_string(examples.join("equivalence.bx"))?;
    let flags = ["--engine=bitwuzla", "--max-depth=3"];
    let (proved, _) = run(dir.path(), &harness, "bx-prove-invariant", &flags, true)?;
    assert_eq!(
        proved,
        r#"invariant widened_accumulator ... proved at k=1
invariant latched_detector ... proved at k=3
invariant parity ... proved at k=1
3 proved; 0 bounded; 0 disproved; 0 inconclusive; 0 errors
"#
    );

    // The adder disagrees at cycle 0. Without its lemma, parity can start an
    // induction step in a dead state.
    let adder = dir.path().join("add_vs_widening.x");
    let wrong_sum = fs::read_to_string(&adder)?.replace("i_wide + s", "i_wide + s + u16:1");
    fs::write(adder, wrong_sum)?;
    let no_parity_lemma = harness.replace("#[lemma]", "");
    let (status, diagnostic) = run(
        dir.path(),
        &no_parity_lemma,
        "bx-prove-invariant",
        &flags,
        false,
    )?;
    assert_eq!(
        status,
        r#"invariant widened_accumulator ... DISPROVED
invariant latched_detector ... proved at k=3
invariant parity ... INCONCLUSIVE
1 proved; 0 bounded; 1 disproved; 1 inconclusive; 0 errors
"#
    );
    assert!(
        diagnostic.contains("invariant 'widened_accumulator' at cycle 0:"),
        "{diagnostic}"
    );
    Ok(())
}

#[test]
fn selected_assertions_filter_proof_and_replay() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"pub block child(clk, x: bool) -> bool {
    assert!(x, "first");
    assert!(x == x, "safe");
    assert!(x, "second");
    x
}
pub block wrapper(clk, x: bool) -> bool {
    let value = child(x);
    value
}"#;
    for mode in ["--mode=bmc", "--mode=induction"] {
        let check = |selection: &str, success| {
            run(
                dir.path(),
                source,
                "bx-prove-invariant",
                &["--top=wrapper", mode, selection],
                success,
            )
        };
        let (report, _) = check("--assertions=safe", true)?;
        assert!(report.contains("wrapper [safe]"), "{report}");
        assert_eq!(check("--assertions=safe, safe", true)?.0, report);
        let (_, trace) = check("--assertions=safe,second", false)?;
        assert!(trace.contains("IR assertion 'second' failed"), "{trace}");
    }
    for (flag, expected) in [
        (
            "--assertions=safe,missing",
            "unknown assertion label 'missing'",
        ),
        ("--assertions=safe,", "nonempty assertion label"),
    ] {
        let (_, err) = run(
            dir.path(),
            source,
            "bx-prove-invariant",
            &["--top=wrapper", flag],
            false,
        )?;
        assert!(err.contains(expected), "{err}");
    }
    Ok(())
}

#[test]
fn exact_subset_checks_each_selected_label_and_ignores_the_rest() -> Result<()> {
    let dir = tempfile::tempdir()?;
    for mode in ["--mode=bmc", "--mode=induction"] {
        for (left, right, failure) in [
            (true, true, None),
            (false, true, Some("left")),
            (true, false, Some("right")),
        ] {
            let source = format!(
                r#"pub block subset(clk, x: bool) -> bool {{
    assert!(false, "excluded");
    assert!({left}, "left");
    assert!({right}, "right");
    x
}}"#
            );
            let (_, trace) = run(
                dir.path(),
                &source,
                "bx-prove-invariant",
                &["--top=subset", mode, "--assertions=right,left"],
                failure.is_none(),
            )?;
            if let Some(label) = failure {
                assert!(
                    trace.contains(&format!("IR assertion '{label}' failed")),
                    "{trace}"
                );
            }
            assert!(!trace.contains("excluded"), "{trace}");
        }
    }
    Ok(())
}

#[test]
fn selected_label_checks_every_child_instance() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"pub block child(clk, x: bool) -> bool {
    assert!(x, "selected");
    x
}
pub block wrapper(clk, x: bool) -> bool {
    let a = child(true);
    let b = child(false);
    a || b || x
}"#;
    for mode in ["--mode=bmc", "--mode=induction"] {
        let (_, trace) = run(
            dir.path(),
            source,
            "bx-prove-invariant",
            &["--top=wrapper", mode, "--assertions=selected"],
            false,
        )?;
        assert!(
            trace.contains("IR assertion 'b__selected' failed"),
            "{trace}"
        );
    }
    Ok(())
}

#[test]
fn selection_requires_reachable_source_labels() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"pub block other(clk, x: bool) -> bool {
    assert!(x, "unreachable");
    x
}
pub block root(clk, x: bool) -> bool {
    assert!(false);
    assert!(true, "safe");
    x
}"#;
    let check =
        |flags: &[&str], success| run(dir.path(), source, "bx-prove-invariant", flags, success);
    check(&["--top=root", "--assertions=safe"], true)?;
    let (_, err) = check(&["--top=root", "--assertions=safe,unreachable"], false)?;
    assert!(
        err.contains("unknown assertion label 'unreachable'"),
        "{err}"
    );
    let (_, err) = check(&["--assertions=safe"], false)?;
    assert!(err.contains("--top <BLOCK>"), "{err}");
    Ok(())
}

#[test]
fn direct_block_proof_compares_data_outputs_and_only_committed_registers() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(
        dir.path().join("lookup.ir"),
        r#"package linked
fn lookup(i: bits[2] id=1) -> bits[8] {
  a: bits[8][2] = literal(value=[17, 29], id=2)
  ret value: bits[8] = array_index(a, indices=[i], assumed_in_bounds=true, id=3)
}"#,
    )?;
    let source = r#"extern fn lookup(i: u2) -> u8;
block guarded(clk, i: u2) -> u8 {
    reg saved: u8 = u8:0;
    let bad = lookup(i);
    if i < u2:2 { saved := bad; }
    let result = if i < u2:2 { bad } else { bad ^ bad };
    result ^ saved
}"#;
    let flags = ["--top=guarded", "--link-ir=lookup.ir", "--max-depth=1"];
    // The out-of-range result cancels at the output and the write is disabled.
    let (report, _) = run(dir.path(), source, "bx-prove-invariant", &flags, true)?;
    assert!(report.contains("proved at k=1"), "{report}");
    for (from, to) in [
        ("bad ^ bad", "bad"),
        ("if i < u2:2 { saved := bad; }", "saved := bad;"),
    ] {
        let broken = source.replace(from, to);
        let (_, trace) = run(dir.path(), &broken, "bx-prove-invariant", &flags, false)?;
        assert!(
            trace.contains("observable assumed_in_bounds violation"),
            "{trace}"
        );
        assert!(trace.contains("node 3=bits[8]:"), "{trace}");
    }
    Ok(())
}

#[test]
fn invariant_filter_matches_full_names() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"#[invariant] block safe(clk, x: u8) -> bool { (x % u8:10) < u8:10 }
#[invariant] block unsafe_case(clk, x: u8) -> bool { x == u8:0 }"#;
    let command = "bx-prove-invariant";
    let (report, _) = run(
        dir.path(),
        source,
        command,
        &["--test_filter=s.fe", "--solver=bitwuzla"],
        true,
    )?;
    assert!(report.contains("invariant safe ... proved"), "{report}");
    for (args, expected) in [
        (vec!["--test-filter=afe"], "no proof targets matched"),
        (
            vec!["--test-filter=.*", "--assertions=label"],
            "cannot be used with",
        ),
        (vec!["--test-filter=["], "invalid --test-filter"),
        (vec!["--test-filter=safe)|(?:case"], "invalid --test-filter"),
        (
            vec!["--test-filter=.*", "--top=safe"],
            "cannot be used with",
        ),
        (
            vec!["--test-filter=.*", "--invariant=safe"],
            "cannot be used with",
        ),
    ] {
        let (_, error) = run(dir.path(), source, command, &args, false)?;
        assert!(error.contains(expected), "{error}");
    }
    Ok(())
}

#[test]
fn default_invariant_proof_includes_independent_assertions() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"pub block check_range(x: u8) -> u8 { assert!(x < u8:10); x }
#[invariant] block unrelated(clk, x: u8) -> bool { (x % u8:10) < u8:10 }"#;
    let check =
        |args: &[&str], ok| run(dir.path(), source, "bx-prove-invariant", args, ok).map(|r| r.0);
    let invariant = check(&["--invariant=unrelated"], true)?;
    let assertion = check(&["--test-filter=check_range"], false)?;
    assert!(assertion.contains("block assertions check_range ... DISPROVED"));
    assert_eq!(check(&[], false)?, format!("{invariant}{assertion}"));
    Ok(())
}

#[test]
fn unasserted_register_logic_does_not_require_prover_support() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"pub block product(clk, x: u4) -> u4 {
    reg q: u4 = 0;
    let (lo, hi) = umulp(x, x);
    q := lo + hi;
    q
}
#[invariant] block unrelated(clk) -> bool { true }"#;
    let prove = |src, args: &[&str], ok| run(dir.path(), src, "bx-prove-invariant", args, ok);
    assert_eq!(
        prove(source, &[], true)?,
        prove(source, &["--invariant=unrelated"], true)?
    );
    let checked = source.replace("q := lo + hi;", "q := lo + hi; assert!(q == 0);");
    let (_, error) = prove(&checked, &[], false)?;
    assert!(
        error.contains("reachable partial-product multiply"),
        "{error}"
    );
    Ok(())
}

#[test]
fn validity_selects_concrete_wrappers_without_proving_templates() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"block lane<N: u32>(clk, v: bool, x: uN[N]) -> uN[N] {
    reg data: uN[N] = 0;
    data := if v { x } else { uN[N]:0 };
    data
}
prove_validity!(lane, { x when v });
pub block wrapper(clk, v: bool, x: u8) -> u8 {
    let data = lane<8>(v, x);
    data
}
prove_validity!(wrapper, { x when v });"#;
    let prove = |args: &[&str], ok| run(dir.path(), source, "bx-prove-validity", args, ok);
    let expected = prove(&["--top=wrapper"], true)?;
    assert_eq!(prove(&[], true)?, expected);
    assert_eq!(prove(&["--test-filter=.*"], true)?, expected);
    let (report, error) = prove(&["--top=lane"], false)?;
    assert!(
        report.is_empty() && error.contains("needs a concrete instantiation"),
        "{report}{error}"
    );
    Ok(())
}

#[test]
fn each_proof_command_checks_exact_lists_in_source_order() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"block a(clk, v: bool, x: bool) -> bool { reg q: bool = false; q := v && x; q }
block b(clk, v: bool, x: bool) -> bool { reg q: bool = false; q := v && x; q }
prove_validity!(a, { x when v });
prove_validity!(b, { x when v });
block bad(x: bool) -> bool { assert!(x); x }
#[invariant] block ia(clk) -> bool { true }
#[invariant] block ib(clk) -> bool { true }
#[invariant] block ic(clk) -> bool { false }
#[quickcheck] block qa() -> bool { tick!(); true }
#[quickcheck] block qb() -> bool { tick!(); true }
#[quickcheck] block qc() -> bool { tick!(); false }"#;
    for (command, selector, first, second) in [
        ("bx-prove-invariant", "--invariant", "ia", "ib"),
        ("bx-prove-quickcheck", "--quickcheck", "qa", "qb"),
        ("bx-prove-validity", "--top", "a", "b"),
    ] {
        let check = |args: &[&str], ok| run(dir.path(), source, command, args, ok);
        let names = format!("{second}, {first},{second}");
        let (report, _) = check(&[selector, &names], true)?;
        let cases: Vec<_> = report
            .lines()
            .filter_map(|line| line.split_once(" ... "))
            .map(|(s, _)| s.split_whitespace().last().unwrap())
            .collect();
        assert_eq!(cases, [first, second], "{report}");
        assert_eq!(
            report,
            check(&["--test-filter", &format!("{first}|{second}")], true)?.0
        );
        for (args, expected) in [
            (vec![selector, &format!("{first},missing")], "missing"),
            (vec![selector, &format!("{first},")], "nonempty name"),
            (
                vec![selector, first, "--test-filter=.*"],
                "cannot be used with",
            ),
        ] {
            let (report, error) = check(&args, false)?;
            assert!(
                report.is_empty() && error.contains(expected),
                "{report}{error}"
            );
        }
    }
    Ok(())
}

#[test]
fn empty_proof_suites_succeed_only_without_a_selector() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = "pub block plain(clk, x: bool) -> bool { reg q: bool = false; q := x; q }";
    for command in [
        "bx-prove-invariant",
        "bx-prove-quickcheck",
        "bx-prove-validity",
        "bx-prove-all",
    ] {
        let (report, _) = run(dir.path(), source, command, &[], true)?;
        assert_eq!(report, "No BX proof obligations found\n");
        let (_, error) = run(dir.path(), source, command, &["--test-filter=.*"], false)?;
        assert!(error.contains("no proof targets matched"), "{error}");
        run(dir.path(), "pub block broken(", command, &[], false)?;
        let invalid = "pub block broken(x: u8) -> bool { x }";
        run(dir.path(), invalid, command, &[], false)?;
        let unlinked = r#"extern block child(clk, x: u8) -> u8;
pub block wrapper(clk, x: u8) -> u8 { let y = child(x); y }"#;
        let (_, error) = run(dir.path(), unlinked, command, &[], false)?;
        assert!(error.contains("no linked IR block"), "{error}");
    }
    Ok(())
}

#[test]
fn child_assertions_are_checked_with_and_without_parent_constraints() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"block child(clk, x: bool) -> bool { assert!(x, "guard"); x }
pub block parent(clk) -> bool { let safe = child(true); safe }"#;
    let check =
        |args: &[&str], ok| run(dir.path(), source, "bx-prove-invariant", args, ok).map(|r| r.0);
    let report = check(&[], false)?;
    assert_eq!(
        report,
        "block assertions child ... DISPROVED\nblock assertions parent ... proved at k=1\n1 proved; 0 bounded; 1 disproved; 0 inconclusive; 0 errors\n"
    );
    assert_eq!(
        check(&["--test-filter=parent"], true)?,
        check(&["--top=parent"], true)?
    );
    Ok(())
}

#[test]
fn prove_all_filters_across_groups_and_continues_after_failure() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"pub block capture(clk, v: bool, x: bool) -> bool {
    reg q: bool = false;
    let next = v && x;
    assert!(!next || v);
    q := next;
    q
}
prove_validity!(capture, { x when v });
#[invariant] block other(clk) -> bool { false }
#[quickcheck] block fixed() -> bool { tick!(); true }"#;
    let output = |command, flags: &[&str], ok| {
        run(dir.path(), source, command, flags, ok).map(|(report, _)| report)
    };
    let bounded = ["--mode=bmc", "--max-depth=2"];
    let invariants = output("bx-prove-invariant", &bounded, false)?;
    let validity = output("bx-prove-validity", &bounded, true)?;
    let quickcheck = output("bx-prove-quickcheck", &[], true)?;
    assert_eq!(
        output("bx-prove-all", &bounded, false)?,
        format!("{invariants}{validity}{quickcheck}")
    );
    assert_eq!(
        output("bx-prove-all", &["--test-filter=fixed"], true)?,
        quickcheck
    );
    let filtered = ["--mode=bmc", "--max-depth=2", "--test-filter=capture|fixed"];
    let assertions = output("bx-prove-invariant", &filtered, true)?;
    assert_eq!(
        output("bx-prove-all", &filtered, true)?,
        format!("{assertions}{validity}{quickcheck}")
    );
    Ok(())
}

#[test]
fn prove_all_skips_missing_groups_but_checks_the_source() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    assert_eq!(
        run(root, PARITY, "bx-prove-all", &[], true)?,
        run(root, PARITY, "bx-prove-invariant", &[], true)?
    );
    let (_, error) = run(
        root,
        PARITY,
        "bx-prove-all",
        &["--test-filter=missing"],
        false,
    )?;
    assert!(error.contains("no proof targets matched"), "{error}");
    Ok(())
}
