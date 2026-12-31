// SPDX-License-Identifier: Apache-2.0

//! Exercise BX QuickCheck proofs and concrete replay of solver witnesses.

#![cfg(feature = "has-bitwuzla")]

use std::fs;
use std::path::Path;
use std::process::Command;

use anyhow::Result;

/// Runs the command on a BX module and returns its report and diagnostics.
fn prove(root: &Path, source: &str, args: &[&str], success: bool) -> Result<(String, String)> {
    fs::write(root.join("suite.bx"), source)?;
    let mut arguments = vec!["bx-prove-quickcheck", "suite.bx", "--solver=bitwuzla"];
    arguments.extend_from_slice(args);
    run(root, &arguments, success)
}

fn run(root: &Path, args: &[&str], success: bool) -> Result<(String, String)> {
    let output = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
        .current_dir(root)
        .env_remove("RUST_LOG")
        .env("NO_COLOR", "1")
        .args(args)
        .output()?;
    let stdout = String::from_utf8(output.stdout)?;
    let stderr = String::from_utf8(output.stderr)?;
    assert_eq!(output.status.success(), success, "{stdout}\n{stderr}");
    Ok((stdout, stderr))
}

#[test]
fn function_quickchecks_replay_the_same_legal_input_without_a_clock() -> Result<()> {
    let dir = tempfile::tempdir()?;
    // The single legal encoding fixes the witness for both the solver and
    // random trials, and the second property fails on any other encoding.
    let source = r#"enum Mode : u3 { Idle = 5 }
#[quickcheck]
fn never_idle(mode: Mode) -> bool {
    mode != Mode::Idle
}
#[quickcheck]
fn always_idle(mode: Mode) -> bool {
    mode == Mode::Idle
}
"#;
    let (report, witness) = prove(dir.path(), source, &[], false)?;
    assert_eq!(
        report,
        r#"quickcheck never_idle ... DISPROVED
quickcheck always_idle ... proved
1 proved; 1 disproved; 0 inconclusive; 0 errors
"#
    );
    assert_eq!(
        witness,
        r#"suite.bx:4:5: test 'never_idle': assertion failed: quickcheck property returned false
  inputs: [mode=bits[3]:5]
xlsynth-driver: bx-prove-quickcheck: BX QuickCheck proof suite did not pass
"#
    );

    let (report, witness) = run(
        dir.path(),
        &[
            "bx-test",
            "suite.bx",
            "--block-backend=vastly",
            "--cross-check-backend=pir",
            "--quickcheck-trials=3",
            "--seed=38",
        ],
        false,
    )?;
    assert_eq!(
        report,
        r#"quickcheck never_idle: 1 concrete trials (seed 38)
test never_idle ... FAILED
quickcheck always_idle: 3 concrete trials (seed 38)
test always_idle ... ok
1 passed; 1 failed
"#
    );
    assert_eq!(
        witness,
        r#"suite.bx:4:5: test 'never_idle': assertion failed: quickcheck property returned false
  seed 38, trial 1
  inputs: [mode=bits[3]:5]
Replay with the same options and --seed=38
xlsynth-driver: bx-test: BX tests failed
"#
    );
    Ok(())
}

const COUNTER: &str = r#"struct Drive { increment: u8, enable: bool }
block counter(clk, drive: Drive) -> u8 {
    reg total: u8 = u8:0;
    if drive.enable { total := total + drive.increment; }
    total
}
#[quickcheck]
block counter_matches(trace: Drive[4]) -> bool {
    reg drive: Drive;
    reg expected: u8;
    let total = counter(drive);
    tick!(rst: true);
    for row in trace {
        drive := row;
        if row.enable { expected := expected + row.increment; }
        tick!();
        assert_eq(total, expected);
    }
    total == expected
}
"#;

#[test]
fn proves_counter_and_replays_broken_enable_and_reset() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let (report, _) = prove(dir.path(), COUNTER, &[], true)?;
    assert_eq!(
        report,
        "quickcheck counter_matches ... proved\n1 proved; 0 disproved; 0 inconclusive; 0 errors\n"
    );

    for (old, new, expected_replay) in [
        (
            "if drive.enable { total := total + drive.increment; }",
            "total := total + drive.increment;",
            "bits[1]:0), tick!()]", // First mismatch must be a disabled increment.
        ),
        (
            "reg total: u8 = u8:0;",
            "reg total: u8;",
            "at tick 2: assert_eq failed", // A nonzero power-up value survives reset.
        ),
    ] {
        let (report, witness) = prove(dir.path(), &COUNTER.replace(old, new), &[], false)?;
        assert_eq!(
            report,
            "quickcheck counter_matches ... DISPROVED\n0 proved; 1 disproved; 0 inconclusive; 0 errors\n"
        );
        for text in [
            "suite.bx:17:",
            "at tick ",
            "inputs: [trace=",
            "concrete initial registers:",
            "stimulus trace:",
            "tick!(rst: true)",
            "drive :=",
            expected_replay,
        ] {
            assert!(witness.contains(text), "missing {text:?} in {witness}");
        }
    }
    Ok(())
}

#[test]
fn quantifies_each_initial_register_and_checks_samples_and_the_final_value() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"block latch(clk, en: bool, d: u8) -> u8 {
    reg q: u8 = u8:0;
    if en { q := d; }
    q
}
#[quickcheck]
block sampled(d: u8, reset: bool) -> bool {
    reg en: bool;
    reg data: u8;
    let q = latch(en, data);
    en := false;
    let before = q;
    tick!();
    assert_eq(q, before);
    en := true;
    data := d;
    tick!(rst: reset);
    let sample = q;
    data := !d;
    tick!();
    assert_eq(q, !d);
    if reset { assert_eq(sample, u8:0); } else { assert_eq(sample, d); }
    en := reset;
    if en { en := false; } else { assert!(!reset, "disabled_outside_reset"); }
    assert!(!en, "enable_cleared");
    for i in u8:2..u8:5 {
        en := true;
        data := i;
        tick!();
        assert_eq(q, i);
    }
    true
}
#[quickcheck]
block independent_power_up() -> bool {
    let a = latch(false, u8:0);
    let b = latch(false, u8:0);
    tick!();
    assert_eq(a, b);
    true
}
#[quickcheck]
block never_three(n: u8) -> bool {
    let q = latch(true, n);
    tick!();
    q != u8:3
}
"#;
    let (report, witness) = prove(dir.path(), source, &["--reset-active-low"], false)?;
    assert_eq!(
        report,
        "quickcheck sampled ... proved\nquickcheck independent_power_up ... DISPROVED\nquickcheck never_three ... DISPROVED\n1 proved; 2 disproved; 0 inconclusive; 0 errors\n"
    );
    assert!(
        witness.contains("suite.bx:39:5: test 'independent_power_up' at tick 1: assert_eq failed")
            && witness.contains("test 'never_three' at tick 1")
            && witness.contains("inputs: [n=bits[8]:3]"),
        "{witness}"
    );
    Ok(())
}

#[test]
fn captures_loop_array_at_entry_and_restricts_nested_enums_to_declared_values() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"enum Op : u3 { Hold = 1, Load = 5 }
struct Row { op: Op, data: u8 }
#[quickcheck]
block rows_match(rows: Row[3]) -> bool {
    reg pending: Row[3] = rows;
    reg i: u32;
    for row in pending {
        assert!(row.op == Op::Hold || row.op == Op::Load, "legal_operation");
        assert_eq(row, rows[i]);
        pending := Row[3]:[Row { op: Op::Hold, data: u8:0 }, ...];
        i := i + u32:1;
    }
    true
}
"#;
    let (report, _) = prove(dir.path(), source, &[], true)?;
    assert_eq!(
        report,
        "quickcheck rows_match ... proved\n1 proved; 0 disproved; 0 inconclusive; 0 errors\n"
    );
    Ok(())
}

#[test]
fn rejects_a_tick_nested_under_a_runtime_condition() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"#[quickcheck]
block conditional(run: bool, rows: u8[2]) -> bool {
    if run {
        for row in rows {
            tick!();
        }
    }
    true
}
#[quickcheck] block fixed() -> bool { tick!(); true }
"#;
    let (report, diagnostics) = prove(dir.path(), source, &[], false)?;
    assert_eq!(
        report,
        "quickcheck conditional ... INCONCLUSIVE\nquickcheck fixed ... proved\n1 proved; 0 disproved; 1 inconclusive; 0 errors\n"
    );
    assert!(
        diagnostics.contains("suite.bx:5:13: conditional tick!"),
        "{diagnostics}"
    );
    run(
        dir.path(),
        &["bx-test", "suite.bx", "--quickcheck-trials=4"],
        true,
    )?;
    Ok(())
}

#[test]
fn bounds_expansion_of_both_the_test_schedule_and_reachable_hardware_loops() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"#[quickcheck]
block too_many_edges() -> bool {
    for i in u32:0..u32:2048 {
        for j in u32:0..u32:2048 {
            tick!();
        }
    }
    true
}
"#;
    let (_, diagnostics) = prove(dir.path(), source, &[], false)?;
    assert!(
        diagnostics.contains("suite.bx:4:9:") && diagnostics.contains("symbolic unrolling limit"),
        "{diagnostics}"
    );
    fs::write(
        dir.path().join("long.ir"),
        r#"package long
fn step(i: bits[32] id=1, acc: bits[8] id=2) -> bits[8] {
  ret inverted: bits[8] = not(acc, id=3)
}
fn many(x: bits[8] id=4) -> bits[8] {
  ret result: bits[8] = counted_for(x, trip_count=100000000, stride=1, body=step, id=5)
}
"#,
    )?;
    let source = r#"extern fn many(x: u8) -> u8;
#[quickcheck]
block expensive(x: u8) -> bool {
    many(x) == x
}
"#;
    let (_, diagnostics) = prove(dir.path(), source, &["--link-ir=long.ir"], false)?;
    assert!(
        diagnostics.contains("suite.bx:4:") && diagnostics.contains("symbolic unrolling limit"),
        "{diagnostics}"
    );
    Ok(())
}

#[test]
fn bounds_block_instance_expansion_before_flattening_only_the_selected_hierarchy() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut source = String::from(
        r#"block level0(clk, x: bool) -> bool {
    reg q: bool;
    q := x;
    q
}
"#,
    );
    for level in 1..=20 {
        let child = level - 1;
        source.push_str(&format!(
            r#"block level{level}(clk, x: bool) -> bool {{
    let a = level{child}(x);
    let b = level{child}(!x);
    a ^ b
}}
"#,
        ));
    }
    source.push_str(
        r#"#[quickcheck] block large(x: bool) -> bool {
    let out = level20(x);
    tick!();
    out == x
}
#[quickcheck] block small() -> bool { true }
"#,
    );
    let (report, diagnostics) = prove(dir.path(), &source, &[], false)?;
    assert_eq!(
        report,
        "quickcheck large ... INCONCLUSIVE\nquickcheck small ... proved\n1 proved; 0 disproved; 1 inconclusive; 0 errors\n"
    );
    assert!(diagnostics.contains("block hierarchy exceeds the symbolic unrolling limit of 1048576 work units before flattening"), "{diagnostics}");
    Ok(())
}

#[test]
fn inline_assertions_sample_only_on_enabled_nonreset_ticks() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"block check(clk, valid: bool, good: bool) -> bool {
    if valid { assert!(good, "valid_needs_good"); }
    good
}
#[quickcheck] block safe(reset: bool) -> bool {
    reg valid: bool;
    reg good: bool;
    let out = check(valid, good);
    valid := true;
    good := false;
    assert!(!out, "low_before_tick");
    valid := reset;
    tick!(rst: reset);
    valid := true;
    good := true;
    tick!();
    out
}
#[quickcheck] block unsafe_edge(reset: bool) -> bool {
    let out = check(true, false);
    tick!(rst: reset);
    !out
}"#;
    for polarity in ["--reset-active-low=false", "--reset-active-low=true"] {
        let (report, trace) = prove(dir.path(), source, &[polarity], false)?;
        assert_eq!(
            report,
            "quickcheck safe ... proved\nquickcheck unsafe_edge ... DISPROVED\n1 proved; 1 disproved; 0 inconclusive; 0 errors\n"
        );
        assert!(
            trace.contains("at tick 0: IR assertion 'bx_inst_0.valid_needs_good' failed"),
            "{trace}"
        );
        assert!(trace.contains("inputs: [reset=bits[1]:0]"), "{trace}");
    }
    Ok(())
}

#[test]
fn checks_linked_array_bounds_and_rejects_hardware_assertions_in_loop_bodies() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(
        dir.path().join("linked.ir"),
        r#"package linked
fn lookup(a: bits[8][3] id=1, i: bits[2] id=2) -> bits[8] {
  ret selected: bits[8] = array_index(a, indices=[i], assumed_in_bounds=true, id=3)
}
fn step(i: bits[2] id=4, acc: bits[8] id=5) -> bits[8] {
  t: token = after_all(id=6)
  bad: bits[1] = literal(value=0, id=7)
  checked: token = assert(t, bad, message="bad step", label="step_valid", id=8)
  ret result: bits[8] = identity(acc, id=9)
}
block through_loop(clk: clock, x: bits[8], out: bits[8]) {
  x: bits[8] = input_port(name=x, id=10)
  result: bits[8] = counted_for(x, trip_count=2, stride=1, body=step, id=11)
  out: () = output_port(result, name=out, id=12)
}
"#,
    )?;
    let source = r#"extern fn lookup(a: u8[3], i: u2) -> u8;
const DATA: u8[3] = [u8:1, u8:2, u8:3];
#[quickcheck]
block guarded_lookup(i: u2) -> bool {
    if i < u2:3 { assert_eq(lookup(DATA, i), lookup(DATA, i)); }
    true
}
#[quickcheck]
block lookup_contract(i: u2) -> bool {
    lookup(DATA, i) == DATA[i]
}
"#;
    let (report, diagnostics) = prove(dir.path(), source, &["--link-ir=linked.ir"], false)?;
    assert_eq!(
        report,
        "quickcheck guarded_lookup ... proved\nquickcheck lookup_contract ... DISPROVED\n1 proved; 1 disproved; 0 inconclusive; 0 errors\n"
    );
    assert!(
        diagnostics.contains("observable assumed_in_bounds violation")
            && diagnostics.contains("arbitrary values: [frame 0 node 3="),
        "{diagnostics}"
    );
    assert!(
        diagnostics.contains("inputs: [i=bits[2]:3]"),
        "{diagnostics}"
    );
    assert!(!diagnostics.contains("stimulus trace:"), "{diagnostics}");

    // At the same out-of-range index, the reference itself fails this
    // assertion. Preserve the original test's source location and tick trace.
    let broken = source.replace(
        "lookup(DATA, i) == DATA[i]",
        "tick!();\n    if i == u2:3 { assert_eq(lookup(DATA, i), u8:0); }\n    true",
    );
    let (_, diagnostics) = prove(dir.path(), &broken, &["--link-ir=linked.ir"], false)?;
    assert_eq!(
        diagnostics,
        r#"suite.bx:11:20: test 'lookup_contract' at tick 1: assert_eq failed: actual bits[8]:3, expected bits[8]:0
  inputs: [i=bits[2]:3]
  concrete initial registers: []
  stimulus trace: [tick!()]
xlsynth-driver: bx-prove-quickcheck: BX QuickCheck proof suite did not pass
"#
    );

    let loop_property = r#"extern block through_loop(clk, x: u8) -> u8;
#[quickcheck]
block loop_contract(x: u8) -> bool {
    let result = through_loop(x);
    tick!();
    result == x
}
"#;
    let (_, diagnostics) = prove(dir.path(), loop_property, &["--link-ir=linked.ir"], false)?;
    assert!(
        diagnostics.contains("loop_contract")
            && diagnostics.contains("hardware assertion 'step_valid'"),
        "{diagnostics}"
    );
    prove(
        dir.path(),
        "#[quickcheck] block unrelated() -> bool { true }",
        &["--link-ir=linked.ir"],
        true,
    )?;
    Ok(())
}

#[test]
fn discarded_tuple_fields_are_unobservable_even_across_feedback() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"extern block leaf(clk, i: u8, feedback: bool) -> bool;

block loopback(clk, i: u8) -> bool {
    let wire: bool;
    let result = leaf(i, wire);
    wire = result;
    result
}

#[quickcheck] block direct() -> bool { let result = leaf(u8:2, false); result }
#[quickcheck] block connected() -> bool { let result = loopback(u8:2); result }
"#;
    fs::write(
        dir.path().join("checked.ir"),
        r#"package checked
block leaf(clk: clock, i: bits[8], feedback: bits[1], out: bits[1]) {
  i: bits[8] = input_port(name=i)
  feedback: bits[1] = input_port(name=feedback)
  xs: bits[8][2] = literal(value=[17, 29])
  checked: bits[8] = array_index(xs, indices=[i], assumed_in_bounds=true)
  visible: bits[1] = literal(value=1)
  joined: (bits[1], bits[8], bits[1]) = tuple(visible, checked, feedback)
  projected: bits[1] = tuple_index(joined, index=0)
  out: () = output_port(projected, name=out)
}
"#,
    )?;
    let (report, diagnostics) = prove(dir.path(), source, &["--link-ir=checked.ir"], true)?;
    assert_eq!(
        report,
        concat!(
            "quickcheck direct ... proved\n",
            "quickcheck connected ... proved\n",
            "2 proved; 0 disproved; 0 inconclusive; 0 errors\n"
        )
    );
    assert_eq!(diagnostics, "");
    // Clocked simulation uses ordinary array semantics, so the discarded
    // access also permits scheduling the feedback through separate tuple
    // fields.
    let (report, diagnostics) = run(
        dir.path(),
        &[
            "bx-test",
            "suite.bx",
            "--link-ir=checked.ir",
            "--quickcheck-trials=1",
            "--seed=38",
        ],
        true,
    )?;
    assert_eq!(
        report,
        concat!(
            "quickcheck direct: 1 concrete trials (seed 38)\n",
            "test direct ... ok\n",
            "quickcheck connected: 1 concrete trials (seed 38)\n",
            "test connected ... ok\n",
            "2 passed; 0 failed\n"
        )
    );
    assert_eq!(diagnostics, "");
    Ok(())
}

#[test]
fn mapped_loop_updates_matter_only_when_the_result_reaches_a_sample() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(
        dir.path().join("updates.ir"),
        r#"package updates
fn step(k: bits[129] id=1, acc: bits[2] id=2, key: bits[2] id=3) -> bits[2] {
  wide: bits[129] = zero_ext(key, new_bit_count=129, id=4)
  col: bits[129] = add(k, wide, id=5)
  row: bits[1] = literal(value=1, id=6)
  table: bits[1][3][2] = literal(value=[[0, 0, 0], [0, 0, 0]], id=7)
  unused: bits[1][3][2] = array_update(table, row, indices=[row, col], assumed_in_bounds=true, id=8)
  ret result: bits[2] = identity(acc, id=9)
}
fn walk(key: bits[2] id=10) -> bits[2] {
  ret result: bits[2] = counted_for(key, trip_count=2, stride=1, body=step, invariant_args=[key], id=11)
}
fn sweep(keys: bits[2][2] id=12) -> bits[2][2] {
  ret result: bits[2][2] = map(keys, to_apply=walk, id=13)
}
fn zero_trip(key: bits[2] id=14) -> bits[2] {
  ret result: bits[2] = counted_for(key, trip_count=0, stride=1, body=step, invariant_args=[key], id=15)
}
"#,
    )?;
    let source = r#"extern fn sweep(keys: u2[2]) -> u2[2];
extern fn zero_trip(key: u2) -> u2;
#[quickcheck] block bounded(key: u2) -> bool {
    let keys = [key & u2:1, u2:1];
    sweep(keys) == keys
}
#[quickcheck] block empty_loop(key: u2) -> bool { zero_trip(key) == key }
#[quickcheck] block last_iteration() -> bool {
    let keys = [u2:0, u2:2];
    sweep(keys) == keys
}
"#;
    let (discarded, _) = prove(dir.path(), source, &["--link-ir=updates.ir"], true)?;
    assert_eq!(
        discarded.lines().last(),
        Some("3 proved; 0 disproved; 0 inconclusive; 0 errors")
    );
    // A valid update to row 1 leaves row 0 unchanged. An arbitrary result
    // of the out-of-range update can change bit [0][0] and the loop carry.
    let file = dir.path().join("updates.ir");
    let live = fs::read_to_string(&file)?.replace(
        "ret result: bits[2] = identity(acc, id=9)",
        r#"zero: bits[1] = literal(value=0, id=16)
  bit: bits[1] = array_index(unused, indices=[zero, zero], id=17)
  mask: bits[2] = zero_ext(bit, new_bit_count=2, id=18)
  ret result: bits[2] = xor(acc, mask, id=9)"#,
    );
    fs::write(file, live)?;
    let (report, witness) = prove(dir.path(), source, &["--link-ir=updates.ir"], false)?;
    assert_eq!(
        report,
        "quickcheck bounded ... proved\nquickcheck empty_loop ... proved\nquickcheck last_iteration ... DISPROVED\n2 proved; 1 disproved; 0 inconclusive; 0 errors\n"
    );
    assert!(
        witness.contains("observable assumed_in_bounds violation") && witness.contains("node 8="),
        "{witness}"
    );
    Ok(())
}
