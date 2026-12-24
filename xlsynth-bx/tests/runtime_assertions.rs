// SPDX-License-Identifier: Apache-2.0

use std::{error::Error, fs, num::NonZeroUsize, path::Path};
use tempfile::tempdir;
use xlsynth_bx::{
    ImportOptions, QuickCheckOptions, ResetBehavior, compile, empty_package,
    run_tests_with_quickcheck,
};
use xlsynth_codegen::{BlockCodegenOptions, emit_system_verilog};
use xlsynth_pir::{
    IrValue,
    block_eval::{BlockEvalError, BlockEvaluator, RegisterInit},
    ir::NodePayload,
};

#[test]
fn clockless_block_checks_each_enabled_assertion_and_preserves_its_output()
-> Result<(), Box<dyn Error>> {
    let source = r#"pub block inspect(valid: bool, value: u8) -> u8 {
    if valid {
        assert!(value != u8:0, "nonzero_payload",);
        if value != u8:1 { assert!(value < u8:8, "payload_in_range",); }
    }
    value
}"#;
    let package = compile(source, empty_package("checks"), ResetBehavior::default())?;
    xlsynth::IrPackage::parse_ir(&package.to_string(), None)?;
    let eval = BlockEvaluator::prepare(&package, "inspect")?;
    let state = eval.initial_state(RegisterInit::AllZeros)?;
    for (valid, data, failure) in [
        (false, 0, None),
        (false, 8, None),
        (true, 1, None),
        (true, 7, None),
        (true, 0, Some("assertion failed at 3:9")),
        (true, 8, Some("assertion failed at 4:28")),
    ] {
        let value = IrValue::make_ubits(8, data)?;
        let inputs = [IrValue::bool(valid), value.clone()];
        match (eval.step(&state, &inputs), failure) {
            (Ok(cycle), None) => assert_eq!(cycle.outputs, [value]),
            (Err(BlockEvalError::Runtime(err)), Some(expected)) => {
                assert_eq!(err.assertion_failures.len(), 1);
                assert_eq!(err.assertion_failures[0].message, expected);
            }
            (result, expected) => {
                panic!("valid={valid}, data={data}: got {result:?}, expected {expected:?}")
            }
        }
    }
    let rtl = emit_system_verilog(&package, &BlockCodegenOptions::default())?;
    assert_eq!(
        rtl.system_verilog
            .lines()
            .map(str::trim)
            .filter(|line| line.starts_with("always_comb begin"))
            .collect::<Vec<_>>(),
        [
            "always_comb begin : nonzero_payload",
            "always_comb begin : payload_in_range"
        ]
    );
    Ok(())
}

#[test]
fn fail_drives_its_fallback_even_when_reset_masks_the_check() -> Result<(), Box<dyn Error>> {
    let source = r#"pub block choose(clk, valid: bool, x: u8) -> u8 {
    reg q: u8 = u8:0;
    q := x;
    if valid { x } else { fail!("missing_value", q + u8:1) }
}"#;
    let package = compile(source, empty_package("checks"), ResetBehavior::default())?;
    let eval = BlockEvaluator::prepare(&package, "choose")?;
    let state = eval.initial_state(RegisterInit::AllZeros)?;
    let x = IrValue::make_ubits(8, 42)?;
    let step = |reset, valid| {
        eval.step(
            &state,
            &[IrValue::bool(reset), IrValue::bool(valid), x.clone()],
        )
    };
    assert_eq!(step(true, false)?.outputs, [IrValue::make_ubits(8, 1)?]);
    assert_eq!(step(false, true)?.outputs, std::slice::from_ref(&x));
    let Err(BlockEvalError::Runtime(err)) = step(false, false) else {
        panic!("an unmasked fail! should trigger")
    };
    assert_eq!(err.assertion_failures.len(), 1);
    assert_eq!(err.assertion_failures[0].label, "missing_value");
    assert_eq!(
        err.assertion_failures[0].message,
        "assertion failed at 4:27"
    );
    Ok(())
}

#[test]
fn fail_replicas_share_one_hardware_label() -> Result<(), Box<dyn Error>> {
    let source = r#"pub block select_lane(index: u8) -> u8 {
    unroll_for! (i, acc) in u8:0..u8:3 {
        if index == i { fail!("bad_lane", i) } else { acc }
    }(u8:0)
}"#;
    let package = compile(source, empty_package("checks"), ResetBehavior::default())?;
    xlsynth::IrPackage::parse_ir(&package.to_string(), None)?;
    let rtl = emit_system_verilog(&package, &BlockCodegenOptions::default())?;
    assert_eq!(
        rtl.system_verilog
            .matches("always_comb begin : bad_lane")
            .count(),
        1
    );
    let eval = BlockEvaluator::prepare(&package, "select_lane")?;
    let state = eval.initial_state(RegisterInit::AllZeros)?;
    for i in 0..3 {
        let Err(BlockEvalError::Runtime(err)) = eval.step(&state, &[IrValue::make_ubits(8, i)?])
        else {
            panic!("lane {i} should fail")
        };
        assert_eq!(err.assertion_failures.len(), 1);
        assert_eq!(err.assertion_failures[0].label, "bad_lane");
    }
    eval.step(&state, &[IrValue::make_ubits(8, 3)?])?;
    Ok(())
}

#[test]
fn fail_replicas_emit_fallback_checks_before_the_enclosing_check() -> Result<(), Box<dyn Error>> {
    let source = r#"pub block nested(x: bool) -> bool {
    fail!("after_loop", unroll_for! (_, acc) in u8:0..u8:2 {
        fail!("outer", fail!("inner", acc))
    }(x))
}"#;
    let package = compile(source, empty_package("checks"), ResetBehavior::default())?;
    let block = package.get_top_block().unwrap();
    let labels = block
        .nodes
        .iter()
        .filter_map(|node| match &node.payload {
            NodePayload::Assert { label, .. } => Some(label.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(labels, ["inner", "outer", "after_loop"]);
    Ok(())
}

#[test]
fn block_ir_masks_assertions_during_its_own_physical_reset() -> Result<(), Box<dyn Error>> {
    let source = r#"pub block hold(clk, enable: bool) -> bool {
    reg q: bool = false;
    assert!(enable, "enable_required");
    q := enable;
    q
}"#;
    for active_low in [false, true] {
        let package = compile(
            source,
            empty_package("checks"),
            ResetBehavior {
                asynchronous: false,
                active_low,
            },
        )?;
        let eval = BlockEvaluator::prepare(&package, "hold")?;
        let state = eval.initial_state(RegisterInit::AllZeros)?;
        let inputs = |reset: bool| [IrValue::bool(reset ^ active_low), IrValue::bool(false)];
        let reset = eval.step(&state, &inputs(true))?;
        let err = eval.step(&reset.next_state, &inputs(false)).unwrap_err();
        let BlockEvalError::Runtime(failure) = err else {
            panic!("{err}");
        };
        let assertion = &failure.assertion_failures[0];
        assert_eq!(assertion.label, "enable_required");
        assert_eq!(assertion.message, "assertion failed at 3:5");
        let rtl = emit_system_verilog(&package, &BlockCodegenOptions::default())?;
        assert!(
            rtl.system_verilog
                .contains("enable_required: assert property (@(posedge clk)")
        );
    }
    Ok(())
}

#[test]
fn standalone_helper_call_checks_only_the_guarded_hardware_path() -> Result<(), Box<dyn Error>> {
    let source = r#"fn require(x: bool) { assert!(x, "set"); }
pub block inspect(en: bool, x: bool) -> bool {
    if en { require(x); }
    x
}"#;
    let package = compile(source, empty_package("checks"), ResetBehavior::default())?;
    let eval = BlockEvaluator::prepare(&package, "inspect")?;
    let state = eval.initial_state(RegisterInit::AllZeros)?;
    let step = eval.step(&state, &[IrValue::bool(false), IrValue::bool(false)])?;
    assert_eq!(step.outputs, [IrValue::bool(false)]);
    let error = eval
        .step(&state, &[IrValue::bool(true), IrValue::bool(false)])
        .unwrap_err();
    assert!(matches!(error, BlockEvalError::Runtime(_)));
    Ok(())
}

#[test]
fn independent_hardware_checks_do_not_introduce_a_wire_cycle() -> Result<(), Box<dyn Error>> {
    let source = r#"fn check(x: u8) -> u8 {
    assert!(x != 0, "nonzero");
    x
}
pub block inspect(x: u8) -> u8 {
    let input: u8;
    let result = check(input);
    input = check(x);
    result
}"#;
    let package = compile(source, empty_package("checks"), ResetBehavior::default())?;
    let eval = BlockEvaluator::prepare(&package, "inspect")?;
    let state = eval.initial_state(RegisterInit::AllZeros)?;
    let value = IrValue::make_ubits(8, 1)?;
    let step = eval.step(&state, std::slice::from_ref(&value))?;
    assert_eq!(step.outputs, [value]);
    let Err(BlockEvalError::Runtime(error)) = eval.step(&state, &[IrValue::make_ubits(8, 0)?])
    else {
        panic!("expected both hardware assertions to fail")
    };
    assert_eq!(error.assertion_failures.len(), 2);
    Ok(())
}

#[test]
fn nested_helper_assertions_respect_block_guard_and_physical_reset() -> Result<(), Box<dyn Error>> {
    let source = r#"fn checked(x: u8) -> u8 {
    assert!(x != u8:0, "nonzero");
    x
}
fn forwarded(x: u8) -> u8 { checked(x) }
pub block hold(clk, enable: bool, x: u8) -> u8 {
    reg q: u8 = u8:0;
    if enable { q := forwarded(x); }
    q
}"#;
    for active_low in [false, true] {
        let package = compile(
            source,
            empty_package("checks"),
            ResetBehavior {
                asynchronous: false,
                active_low,
            },
        )?;
        xlsynth::IrPackage::parse_ir(&package.to_string(), None)?;
        let eval = BlockEvaluator::prepare(&package, "hold")?;
        let state = eval.initial_state(RegisterInit::AllZeros)?;
        let zero = IrValue::make_ubits(8, 0)?;
        let inputs = |reset: bool, enable: bool| {
            [
                IrValue::bool(reset ^ active_low),
                IrValue::bool(enable),
                zero.clone(),
            ]
        };
        let reset = eval.step(&state, &inputs(true, true))?;
        let idle = eval.step(&reset.next_state, &inputs(false, false))?;
        let err = eval
            .step(&idle.next_state, &inputs(false, true))
            .unwrap_err();
        let BlockEvalError::Runtime(failure) = err else {
            panic!("{err}");
        };
        let [check] = failure.assertion_failures.as_slice() else {
            panic!("{failure:?}");
        };
        assert!(check.label.ends_with("_nonzero"), "{}", check.label);
        assert_eq!(check.message, "assertion failed at 2:5");
        let rtl = emit_system_verilog(&package, &BlockCodegenOptions::default())?;
        assert!(
            rtl.system_verilog
                .contains(&format!("{}: assert property (@(posedge clk)", check.label))
        );
    }
    Ok(())
}

#[test]
fn mapped_checks_have_distinct_hardware_labels_and_no_trace_events() -> Result<(), Box<dyn Error>> {
    let source = r#"fn checked(x: u8) -> u8 {
    assert_eq(x, u8:0);
    x
}
pub block check_pair(a: u8, b: u8) -> u8[2] { map([a, b], checked) }"#;
    // Both callback forms make the block assertion-bearing. Neither should
    // trigger the combinational-block warning under the default policy.
    let lambda = source.replace(", checked)", ", |x| checked(x))");
    compile(&lambda, empty_package("lambda"), ResetBehavior::default())?;
    let package = compile(source, empty_package("checks"), ResetBehavior::default())?;
    xlsynth::IrPackage::parse_ir(&package.to_string(), None)?;
    let block = package.get_top_block().unwrap();
    let mut labels = Vec::new();
    for node in &block.nodes {
        assert!(node.payload.callee_name().is_none());
        assert!(!matches!(node.payload, NodePayload::Trace { .. }));
        if let NodePayload::Assert { label, .. } = &node.payload {
            labels.push(label.as_str());
        }
    }
    assert_eq!(labels.len(), 2);
    assert_ne!(labels[0], labels[1]);
    let rtl = emit_system_verilog(&package, &BlockCodegenOptions::default())?;
    let rtl_labels = rtl
        .system_verilog
        .lines()
        .filter_map(|s| s.trim().strip_prefix("always_comb begin : "))
        .collect::<Vec<_>>();
    assert_eq!(rtl_labels, labels);
    let eval = BlockEvaluator::prepare(&package, "check_pair")?;
    let state = eval.initial_state(RegisterInit::AllZeros)?;
    let zeros = [IrValue::make_ubits(8, 0)?, IrValue::make_ubits(8, 0)?];
    assert_eq!(
        eval.step(&state, &zeros)?.outputs,
        [IrValue::make_array(&zeros)?]
    );
    for (a, b, expected) in [(1, 0, labels[0]), (0, 1, labels[1])] {
        let inputs = [IrValue::make_ubits(8, a)?, IrValue::make_ubits(8, b)?];
        let err = eval.step(&state, &inputs).unwrap_err();
        let BlockEvalError::Runtime(failure) = err else {
            panic!("{err}");
        };
        assert_eq!(failure.assertion_failures.len(), 1);
        assert_eq!(failure.assertion_failures[0].label, expected);
    }
    Ok(())
}

#[test]
fn imported_child_assertions_sample_before_each_unmasked_test_edge() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("lib.bx"),
        r#"const RESERVED = u8:255;
fn allowed(x: u8) -> bool { x != RESERVED }
pub block stage<T>(clk, x: T) -> T {
    reg q: T = zero!<T>();
    assert!(allowed(q as u8), "reserved_payload");
    q := x;
    q
}"#,
    )?;
    let source = r#"use lib::stage;
#[test] block unit() {
    reg x: u8;
    let out = stage(x);
    tick!(rst: true);
    x := u8:255;
    tick!();
    assert_eq(out, u8:255);
    tick!(rst: true);
    assert_eq(out, u8:0);
    tick!();
    tick!();
}
#[quickcheck] block property() -> bool {
    let out = stage(u8:255);
    tick!(rst: true);
    tick!();
    tick!();
    out == u8:255
}"#;
    for active_low in [false, true] {
        let report = run_tests_with_quickcheck(
            source,
            Path::new("checks.bx"),
            empty_package("checks"),
            ResetBehavior {
                asynchronous: false,
                active_low,
            },
            &ImportOptions {
                additional_search_paths: vec![dir.path()],
                ..Default::default()
            },
            true,
            QuickCheckOptions {
                trials: NonZeroUsize::MIN,
                cross_check_vastly: true,
                ..Default::default()
            },
        )?;
        assert_eq!(report.tests.len(), 2);
        assert_eq!(
            report.tests[0].failure.as_deref(),
            Some(
                "checks.bx:12:5: test 'unit' at tick 4: IR assertion 'reserved_payload' failed: assertion failed at lib.bx:5:5"
            )
        );
        assert_eq!(
            report.tests[1]
                .failure
                .as_deref()
                .and_then(|s| s.lines().next()),
            Some(
                "checks.bx:18:5: test 'property' at tick 2: IR assertion 'reserved_payload' failed: assertion failed at lib.bx:5:5"
            )
        );
        let four_valued = report.tests[1]
            .quickcheck
            .as_ref()
            .unwrap()
            .four_valued
            .as_ref()
            .unwrap();
        assert_eq!(four_valued.failed, 1);
    }
    Ok(())
}
