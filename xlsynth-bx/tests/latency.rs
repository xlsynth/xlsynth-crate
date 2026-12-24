// SPDX-License-Identifier: Apache-2.0

//! Exercise partial timing assertions on the IR emitted by BX.

use xlsynth_bx::{ResetBehavior, compile, empty_package};

/// Compare exactly the IR the production compiler hands to its caller.
fn lower(source: &str) -> Result<String, String> {
    compile(source, empty_package("latency"), ResetBehavior::default()).map(|p| p.to_string())
}

#[test]
fn unrelated_state_and_sibling_fields_do_not_set_the_latency() -> Result<(), String> {
    let source = r#"
const LATENCY = u32:1;
struct Response { tag: u8, count: u8 }
struct Ports { response: Response }
pub block pipe(clk, id: u8) -> Ports {
    reg r: Response;
    let launch = Response { tag: id, count: r.count + u8:1 };
    assert_latency!(launch.tag, out.response.tag, LATENCY);
    r := launch;
    Ports { response: r }
}
"#;
    let without = source.replace(
        "assert_latency!(launch.tag, out.response.tag, LATENCY);",
        "",
    );
    assert_eq!(lower(source)?, lower(&without)?);
    let early = source.replace("response: r", "response: launch");
    let error = lower(&early).unwrap_err();
    assert!(
        error.contains("launch.tag -> out.response.tag: expected 1 cycles, found 0"),
        "{error}"
    );
    Ok(())
}

#[test]
fn the_same_child_can_be_instantiated_at_different_depths() -> Result<(), String> {
    let source = r#"
block delay(clk, x: u8) -> u8 {
    reg q: u8;
    q := x;
    q
}
pub block pipe(clk, x: u8, y: u8) -> u8 {
    let a = delay(x);
    let b = delay(a);
    let c = delay(y);
    assert_latency!(x, out, 2);
    assert_latency!(y, out, 1);
    b + c
}
"#;
    lower(source)?;
    let skew = lower(&source.replace("b + c", "b + a + c")).unwrap_err();
    assert!(skew.contains("paths disagree"), "{skew}");
    let missing = lower(&source.replace("b + c", "b")).unwrap_err();
    assert!(missing.contains("no path"), "{missing}");
    Ok(())
}

#[test]
fn reject_feedback_that_carries_the_selected_signal() {
    let source = r#"
pub block sum(clk, x: u8) -> u8 {
    reg q: u8;
    q := q + x;
    assert_latency!(x, out, 1);
    q
}
"#;
    let error = lower(source).unwrap_err();
    assert!(error.contains("paths disagree"), "{error}");
}

#[test]
fn packed_shift_register_is_a_pipeline_not_an_accumulator() -> Result<(), String> {
    let source = r#"
fn taps(history: u24, x: u8) -> (u8, u24) {
    let all = history ++ x;
    (all[24+:u8], all as u24)
}
pub block pipe(clk, x: u8) -> u8 {
    reg history: u24;
    let (q, next) = taps(history, x);
    history := next;
    assert_latency!(x, out, 3);
    q
}
"#;
    lower(source)?;
    let err = lower(&source.replace("24+:", "16+:")).unwrap_err();
    assert!(err.contains("expected 3 cycles, found 2"), "{err}");
    Ok(())
}

#[test]
fn grouped_outputs_check_each_capture_against_the_whole_grant() -> Result<(), String> {
    let source = r#"
struct Tag { id: u8, sector: u8 }
struct Ports { id: u8, sector: u8 }
pub block pipe(clk, x: u8, y: u8) -> Ports {
    let grant = Tag { id: x, sector: y };
    reg first: Tag;
    reg last: Tag;
    first := grant;
    last := first;
    assert_latency!(grant, [out.id, out.sector,], 2);
    Ports { id: last.id, sector: last.sector }
}
"#;
    lower(source)?;
    let bypass = source.replace("sector: last.sector", "sector: grant.sector");
    let early = lower(&bypass).unwrap_err();
    assert!(
        early.contains("grant -> out.sector: expected 2 cycles, found 0"),
        "{early}"
    );
    let skew = lower(&source.replace("id: last.id", "id: last.id ^ first.sector")).unwrap_err();
    assert!(skew.contains("grant -> out.id: paths disagree"), "{skew}");
    let missing = lower(&source.replace("sector: last.sector", "sector: u8:0")).unwrap_err();
    assert!(
        missing.contains("grant -> out.sector: no path"),
        "{missing}"
    );

    // A different field at the right cycle is aligned but has the wrong source.
    let swapped = source.replace("id: last.id", "id: last.sector");
    lower(&swapped)?;
    let require_id = swapped.replace(
        "    Ports {",
        "    assert_latency!(grant.id, out.id, 2);\n    Ports {",
    );
    let error = lower(&require_id).unwrap_err();
    assert!(error.contains("grant.id -> out.id: no path"), "{error}");
    Ok(())
}

#[test]
fn grouped_inputs_must_each_reach_the_output() -> Result<(), String> {
    let source = r#"
pub block pipe(clk, x: u8, y: u8) -> u8 {
    reg q: u8;
    q := x + y;
    assert_latency!([x, y], out, 1);
    q
}
"#;
    lower(source)?;
    let error = lower(&source.replace("x + y", "x")).unwrap_err();
    assert!(error.contains("y -> out: no path"), "{error}");
    for (args, reason) in [
        ("[], out", "nonempty"),
        ("x, []", "nonempty"),
        ("[x, y], [out]", "common source or output"),
    ] {
        let error = lower(&source.replace("[x, y], out", args)).unwrap_err();
        assert!(error.contains(reason), "{error}");
    }
    Ok(())
}

#[test]
fn choose_the_start_of_a_read_pipeline() -> Result<(), String> {
    let source = r#"
block memory(clk, row: u8) -> u8 {
    reg first: u8;
    reg second: u8;
    first := row;
    second := first;
    second
}
pub block bank(clk, grant: u8[2]) -> u8 {
    reg address: u8;
    address := grant[0];
    let data = memory(address);
    assert_latency!(grant[0], out, 3);
    assert_latency!(address, out, 2);
    data
}
"#;
    lower(source)?;
    let swapped = source.replace("address := grant[0]", "address := grant[1]");
    let error = lower(&swapped).unwrap_err();
    assert!(error.contains("grant[0] -> out: no path"), "{error}");
    let bypass = source.replace("memory(address)", "memory(grant[0])");
    let error = lower(&bypass).unwrap_err();
    assert!(error.contains("expected 3 cycles, found 2"), "{error}");
    Ok(())
}

#[test]
fn explicit_launch_checks_local_join_without_an_absolute_stage() -> Result<(), String> {
    let source = r#"
struct Packet { tag: u8, id: u8 }
pub block pipe(clk, launch: Packet, unrelated: u8) -> u8 {
    reg saved: Packet;
    saved := launch;
    let left = saved.tag;
    let right = saved.id;
    assert_aligned!(launch, [left, right]);
    left + right + unrelated
}
"#;
    lower(source)?;
    let early = lower(&source.replace("right = saved.id", "right = launch.id")).unwrap_err();
    assert!(
        early.contains("left @1") && early.contains("right @0") && early.contains("saved(+1)"),
        "{early}"
    );
    let unrelated = lower(&source.replace("right = saved.id", "right = unrelated")).unwrap_err();
    assert!(unrelated.contains("no path"), "{unrelated}");
    Ok(())
}

#[test]
fn assertions_require_an_explicit_launch() {
    for assertion in [
        "assert_latency!(out, 1);",
        "assert_aligned!([x, out]);",
        "assert_aligned!(x, [out]);",
        "assert_latency!(out, x, 0);",
        "if enable { assert_latency!(x, out, 0); }",
    ] {
        let source = format!("pub block pipe(clk, x: u8, enable: bool) -> u8 {{ {assertion} x }}");
        assert!(lower(&source).is_err(), "accepted {assertion}");
    }
}
