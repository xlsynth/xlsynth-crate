// SPDX-License-Identifier: Apache-2.0

//! Exercise deferred connections across BX block boundaries and check how
//! combinational cycles are traced back to their source.

mod support;

use std::error::Error;
use std::fs;
use std::path::Path;
use support::search_paths;

use tempfile::tempdir;
use xlsynth_bx::{
    ImportOptions, ResetBehavior, check_source_file_with_options, compile, empty_package,
    lower_module, run_tests,
};
use xlsynth_codegen::{BlockCodegenOptions, emit_system_verilog};
use xlsynth_pir::block_inline::inline_all_blocks_in_package;
use xlsynth_vastly::{FixtureRunner, compile_pipeline_module};

#[test]
fn deferred_ready_wire_handles_backpressure() -> Result<(), Box<dyn Error>> {
    let source = r#"
struct FlowOut<T> { push_ready: bool, pop_valid: bool, pop_data: T }

block flow_reg_rev<T>(clk, push_valid: bool, push_data: T, pop_ready: bool) -> FlowOut<T> {
    reg saved_valid: bool = false;
    reg saved_data: T = zero!<T>();
    let hold = !saved_valid && push_valid && !pop_ready;
    saved_valid := (saved_valid && !pop_ready) || hold;
    if hold { saved_data := push_data; }
    FlowOut {
        push_ready: !saved_valid,
        pop_valid: saved_valid || push_valid,
        pop_data: if saved_valid { saved_data } else { push_data },
    }
}

block flow_reg_fwd<T>(clk, push_valid: bool, push_data: T, pop_ready: bool) -> FlowOut<T> {
    reg valid_q: bool = false;
    reg data_q: T = zero!<T>();
    let push_ready = !valid_q || pop_ready;
    if push_ready { valid_q := push_valid; }
    if push_ready && push_valid { data_q := push_data; }
    FlowOut { push_ready, pop_valid: valid_q, pop_data: data_q }
}

block flow_reg_both<T>(clk, push_valid: bool, push_data: T, pop_ready: bool) -> FlowOut<T> {
    let mid_ready: bool;
    let rev = flow_reg_rev(push_valid, push_data, mid_ready);
    let fwd = flow_reg_fwd(rev.pop_valid, rev.pop_data, pop_ready);
    mid_ready = fwd.push_ready;
    FlowOut { push_ready: rev.push_ready, pop_valid: fwd.pop_valid, pop_data: fwd.pop_data }
}

pub block pipeline(clk, push_valid: bool, push_data: u8, pop_ready: bool) -> FlowOut<u8> {
    let flow = flow_reg_both(push_valid, push_data, pop_ready);
    flow
}
"#;

    let mut package = compile(source, empty_package("flow"), ResetBehavior::default())?;
    xlsynth::IrPackage::parse_ir(&package.to_string(), None)?;
    inline_all_blocks_in_package(&mut package)?;
    let rtl = emit_system_verilog(&package, &BlockCodegenOptions::default())?;
    let module = compile_pipeline_module(&rtl.system_verilog).unwrap();
    let mut runner = FixtureRunner::new(&module).unwrap();
    let ports = runner.port_bindings();
    let reset = ports.input("rst").unwrap();
    let valid = ports.input("push_valid").unwrap();
    let data = ports.input("push_data").unwrap();
    let ready = ports.input("pop_ready").unwrap();
    let mut trace = Vec::new();
    for (rst, push_valid, push_data, pop_ready) in [
        (true, false, 0, false),
        (false, true, 11, false),
        (false, true, 22, false),
        (false, true, 33, false),
        (false, true, 33, true),
        (false, true, 33, true),
        (false, false, 0, true),
        (true, true, 44, false),
    ] {
        let cycle = runner
            .step_cycle_with_drive(&mut [], |drive| {
                drive.set_bool(&reset, rst)?;
                drive.set_bool(&valid, push_valid)?;
                drive.set_u64(&data, push_data)?;
                drive.set_bool(&ready, pop_ready)
            })
            .unwrap();
        trace.push(["push_ready", "pop_valid", "pop_data"].map(|port| {
            cycle.outputs[port]
                .to_u64_if_known()
                .expect("output is known after reset")
        }));
    }
    assert_eq!(
        trace,
        [
            [1, 0, 0],
            [1, 1, 11],
            [0, 1, 11],
            [0, 1, 11],
            [1, 1, 22],
            [1, 1, 33],
            [1, 0, 33],
            [1, 0, 0],
        ]
    );
    Ok(())
}

#[test]
fn nested_unrolls_give_each_child_its_own_deferred_input() -> Result<(), String> {
    let source = r#"
block delay<T>(clk, data: T) -> T {
    reg q: T = zero!();
    q := data;
    q
}

pub block totals(clk, data: u8[2]) -> u8[2] {
    unroll_map! x in data {
        let next: u8;
        let total = delay(next);
        let delayed = unroll_for! (_, acc) in u32:0..u32:2 {
            let next: u8;
            let buffered = delay(next);
            next = acc;
            buffered
        }(x);
        next = total + delayed;
        total
    }
}

#[test] block independent_lanes() {
    reg data: u8[2];
    let sums = totals(data);
    tick!(rst: true);
    data := [1, 7];
    tick!();
    assert_eq(sums, u8[2]:[0, 0]);
    data := [2, 3];
    tick!();
    assert_eq(sums, u8[2]:[0, 0]);
    tick!();
    assert_eq(sums, u8[2]:[1, 7]);
    tick!();
    assert_eq(sums, u8[2]:[3, 10]);
}
"#;
    let report = run_tests(
        source,
        Path::new("lanes.bx"),
        empty_package("lanes"),
        ResetBehavior::default(),
        &ImportOptions::default(),
        true,
    )?;
    assert_eq!(report.tests.len(), 1);
    assert_eq!(report.tests[0].failure, None);
    Ok(())
}

#[test]
fn deferred_aggregate_wires_can_drive_earlier_expressions() -> Result<(), Box<dyn Error>> {
    let source = r#"
#[allow(combinational_block)]
pub block select_pair(clk, choose: bool, left: (u8, u16), right: (u8, u16)) -> (u8, u16) {
    let pending: (u8, u16);
    let incremented = pending.0 + u8:1;
    pending = if choose { left } else { right };
    (incremented, pending.1)
}
"#;
    let package = compile(source, empty_package("pairs"), ResetBehavior::default())?;
    xlsynth::IrPackage::parse_ir(&package.to_string(), None)?;
    Ok(())
}

#[test]
fn deferred_wires_require_one_driver_of_the_declared_type() {
    for (body, expected) in [
        ("let signal: u8; signal", "wire 'signal' has no driver"),
        (
            "let signal: u8; signal = u8:1; signal = u8:2; signal",
            "multiple drivers for wire 'signal'",
        ),
        (
            "let signal: u8; signal = u16:1; signal",
            "driver of wire 'signal': expected u8, got u16",
        ),
        (
            "let signal: u8; if true { signal = u8:1; } signal",
            "conditional driver for wire 'signal'",
        ),
        (
            "if true { let signal: u8; } u8:0",
            "conditional declaration of wire 'signal'",
        ),
        (
            "let signal: u8; signal := u8:1; signal",
            "wire 'signal' must be driven with '='",
        ),
        (
            "let signal = u8:0; signal = u8:1; signal",
            "'signal' is not a declared wire",
        ),
    ] {
        let source = format!("block sample(clk) -> u8 {{ {body} }}");
        let error = compile(&source, empty_package("wires"), ResetBehavior::default()).unwrap_err();
        assert_eq!(error, format!("block 'sample': {expected}"), "{body}");
    }
}

#[test]
fn unrolled_wire_drivers_are_local_and_single_assignment() {
    for (drivers, output, expected) in [
        ("", "lanes[0]", "let 'lanes': wire 'signal' has no driver"),
        (
            "signal = x; signal = x;",
            "lanes[0]",
            "let 'lanes': multiple drivers for wire 'signal'",
        ),
        (
            "signal = u16:1;",
            "lanes[0]",
            "let 'lanes': unroll_map! iteration 0: driver of wire 'signal': expected u8, got u16",
        ),
        (
            "let (signal, _) = (x, x); signal = x;",
            "lanes[0]",
            "let 'lanes': duplicate name 'signal'",
        ),
        ("signal = x;", "signal", "result: unknown value 'signal'"),
    ] {
        let source = format!(
            r#"block sample(clk, data: u8[2]) -> u8 {{
    let lanes = unroll_map! x in data {{
        let signal: u8;
        {drivers}
        signal
    }};
    {output}
}}"#
        );
        let error = compile(&source, empty_package("wires"), ResetBehavior::default()).unwrap_err();
        assert_eq!(error, format!("block 'sample': {expected}"));
    }
}

#[test]
fn nested_loop_cannot_drive_an_outer_wire_even_if_skipped() {
    for count in [0, 2] {
        let source = format!(
            r#"block sample(clk, x: u8) -> u8 {{
    unroll_for! (_, a) in u32:0..u32:{count} {{
        let w: u8;
        w = a;
        unroll_for! (_, b) in u32:0..u32:1 {{ w = b; w }}(a)
    }}(x)
}}"#
        );
        let error = compile(&source, empty_package("wires"), ResetBehavior::default()).unwrap_err();
        assert!(error.ends_with("'w' is not a declared wire"), "{error}");
    }
}

#[test]
fn only_an_independent_lane_can_drive_feedback() -> Result<(), String> {
    let source = r#"const UPPER = u3:4;
#[allow(combinational_block)]
block pair(clk, high: u4, low: u4) -> u8 { high ++ low }

pub block route(clk, seed: u4, offset: u3) -> u8 {
    let feedback: u4;
    let word = pair(seed, feedback);
    let upper = u3:4;
    let alias = upper;
    let lower = u3:0;
    feedback = word[4+:u4];
    word
}"#;
    // The upper lane and any zero padding are independent of feedback.
    for start in [
        "4",
        "UPPER",
        "upper",
        "alias",
        "6",
        "8",
        "uN[96]:0x1_0000_0000_0000_0000",
    ] {
        let wiring = source.replace("4+:u4", &format!("{start}+:u4"));
        let package = compile(&wiring, empty_package("lanes"), ResetBehavior::default())?;
        assert_eq!(package.get_top_block().unwrap().instantiations.len(), 1);
    }

    for start in ["0", "lower", "offset"] {
        let cyclic = source.replace("4+:u4", &format!("{start}+:u4"));
        let error = compile(&cyclic, empty_package("lanes"), ResetBehavior::default()).unwrap_err();
        assert!(
            error.starts_with("error: combinational cycle in block 'route'"),
            "{error}"
        );
        assert!(error.contains("<bx>:11:5"), "{error}");
        assert!(error.contains("driver of `feedback`"), "{error}");
        assert!(
            error.contains("`word.out` depends on `word.low`"),
            "{error}"
        );
    }
    Ok(())
}

#[test]
fn deferred_slices_zero_fill_partial_and_oversized_literal_offsets() -> Result<(), String> {
    let source = r#"#[allow(combinational_block)]
block windows(clk, value: u8, offset: u3) -> u16 {
    let word: u8;
    let partial = u3:6;
    let result = word[4+:u4] ++ word[offset+:u4] ++ word[partial+:u4]
        ++ word[uN[96]:0x1_0000_0000_0000_0000+:u4];
    word = value;
    result
}

#[test] block check_windows() {
    let result = windows(u8:0xe5, u3:2);
    tick!();
    assert_eq(result, u16:0xe930);
}"#;
    let report = run_tests(
        source,
        Path::new("windows.bx"),
        empty_package("windows"),
        ResetBehavior::default(),
        &ImportOptions::default(),
        true,
    )?;
    assert_eq!(report.tests.len(), 1);
    assert_eq!(report.tests[0].failure, None);
    Ok(())
}

#[test]
fn combinational_feedback_reports_driver_and_child_call_spans() {
    let source = r#"block pass_through<T>(clk, data: T) -> T { data }

pub block cycle(clk) -> u8 {
    let feedback: u8;
    let forwarded = pass_through(feedback);
    feedback = forwarded;
    forwarded
}
"#;
    let checked =
        check_source_file_with_options(source, Path::new("feedback.bx"), &ImportOptions::default())
            .unwrap();
    let error = lower_module(
        &checked,
        empty_package("feedback"),
        ResetBehavior::default(),
    )
    .unwrap_err();
    let expected = r#"error: combinational cycle in block 'cycle'
 --> feedback.bx:6:5
  |
5 |     let forwarded = pass_through(feedback);
  |     --------------------------------------- `forwarded.out` depends on `forwarded.data`
6 |     feedback = forwarded;
  |     ^^^^^^^^^^^^^^^^^^^^^ driver of `feedback`
  |
  = note: dependency cycle: forwarded.out -> forwarded.data -> feedback -> forwarded.out"#;
    assert_eq!(error, expected);
}

#[test]
fn unrolled_feedback_reports_the_instance_and_loop_body_spans() {
    let source = r#"block pass_through(clk, data: u8) -> u8 { data }

pub block cycle(clk) -> u8[2] {
    unroll_map! _ in u32:0..u32:2 {
        let feedback: u8;
        let forwarded = pass_through(feedback);
        feedback = forwarded;
        forwarded
    }
}
"#;
    let error = compile(source, empty_package("feedback"), ResetBehavior::default()).unwrap_err();
    let expected = r#"error: combinational cycle in block 'cycle'
 --> <bx>:7:9
  |
6 |         let forwarded = pass_through(feedback);
  |         --------------------------------------- `forwarded_0.out` depends on `forwarded_0.data`
7 |         feedback = forwarded;
  |         ^^^^^^^^^^^^^^^^^^^^^ driver of `feedback`
  |
  = note: dependency cycle: forwarded_0.out -> forwarded_0.data -> feedback -> forwarded_0.out"#;
    assert_eq!(error, expected);
}

#[test]
fn imported_generic_block_cycle_reports_its_library_name_and_spans() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let stage = dir.path().join("stage.bx");
    fs::write(
        &stage,
        r#"block pass<T>(clk, value: T) -> T {
    value
}

pub block feedback<T>(clk, unused: T) -> T {
    let wire: T;
    let result = pass(wire); // keep $bx$foo$bar
    wire = result;
    result
}
"#,
    )?;
    let source = r#"use stage::feedback;

pub block wrapper(clk, input: u8) -> u8 {
    let result = feedback(input);
    result
}
"#;
    let options = search_paths(&[dir.path()]);
    let checked = check_source_file_with_options(source, &dir.path().join("design.bx"), &options)?;
    let error =
        lower_module(&checked, empty_package("design"), ResetBehavior::default()).unwrap_err();
    let expected = r#"error: combinational cycle in block 'stage::feedback'
 --> <stage>:8:5
  |
7 |     let result = pass(wire); // keep $bx$foo$bar
  |     ------------------------ `result.out` depends on `result.value`
8 |     wire = result;
  |     ^^^^^^^^^^^^^^ driver of `wire`
  |
  = note: dependency cycle: result.out -> result.value -> wire -> result.out"#
        .replace("<stage>", &stage.display().to_string());
    assert_eq!(error, expected);
    Ok(())
}

#[test]
fn mutually_driven_wire_aliases_are_rejected() {
    let expected = r#"error: combinational cycle in block 'cycle'
 --> <bx>:4:5
  |
4 |     first = second;
  |     ^^^^^^^^^^^^^^^ driver of `first`
5 |     second = first;
  |     --------------- driver of `second`
  |
  = note: dependency cycle: first -> second -> first"#;
    for (annotation, output) in [("", "u8:0"), (" @0", "first")] {
        let source = format!(
            r#"pub block cycle(clk) -> u8{annotation} {{
    let first: u8;
    let second: u8;
    first = second;
    second = first;
    {output}
}}
"#
        );
        let error =
            compile(&source, empty_package("aliases"), ResetBehavior::default()).unwrap_err();
        assert_eq!(error, expected);
    }
}

#[test]
fn deferred_wire_output_cycle_follows_its_driver() -> Result<(), Box<dyn Error>> {
    let check_cycle = |cycle| {
        let source = format!(
            r#"pub block delayed(clk, x: u8) -> u8 @{cycle} {{
    reg q: u8;
    let pending: u8;
    let out = pending;
    pending = q;
    q := x;
    out
}}
"#
        );
        compile(&source, empty_package("delay"), ResetBehavior::default())
    };
    check_cycle(1)?;
    assert_eq!(
        check_cycle(0).unwrap_err(),
        "block 'delayed': expected cycle 0, got cycle 1"
    );
    Ok(())
}
