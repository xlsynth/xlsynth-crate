// SPDX-License-Identifier: Apache-2.0

//! Check source-level function selection, input validation and assertion
//! diagnostics against both evaluation backends.

use std::error::Error;
use std::fs;
use std::path::Path;

use tempfile::tempdir;
use xlsynth_bx::{
    FunctionEvalMode, FunctionEvaluator, ImportOptions, ResetBehavior, empty_package, run_tests,
};
use xlsynth_pir::IrValue;
use xlsynth_pir::ir_parser::parse_xls_ir_package;

const MODES: [FunctionEvalMode; 2] = [FunctionEvalMode::PirInterp, FunctionEvalMode::Jit];

fn prepare(source: &str, top: &str, mode: FunctionEvalMode) -> Result<FunctionEvaluator, String> {
    FunctionEvaluator::prepare(
        source,
        Path::new("example.bx"),
        &ImportOptions::default(),
        empty_package("example"),
        top,
        mode,
    )
}

#[test]
fn discarded_parameters_keep_their_argument_positions() -> Result<(), Box<dyn Error>> {
    let source = r#"
fn keep<T>(_: u8, _kept: T, _: bool) -> T { _kept }
fn run(_: u8, _discard_0: u16, _: bool) -> u16 { keep(u8:0, _discard_0, false) }
"#;
    for mode in MODES {
        let evaluator = prepare(source, "run", mode)?;
        let inputs = evaluator.parse_inputs("(bits[8]:3, bits[16]:513, bits[1]:1)")?;
        assert_eq!(
            evaluator.evaluate(&inputs[0])?,
            IrValue::make_ubits(16, 513)?
        );
    }
    Ok(())
}

#[test]
fn discarded_parameters_require_positional_records() -> Result<(), Box<dyn Error>> {
    for params in ["_: u8", "_: u8, _: u8"] {
        let source = format!("fn run({params}) -> bool {{ true }}");
        let evaluator = prepare(&source, "run", FunctionEvalMode::PirInterp)?;
        assert_eq!(
            evaluator.parse_inputs("{_: bits[8]:3}").unwrap_err(),
            "use positional tuples for a function with discarded parameters"
        );
    }
    Ok(())
}

#[test]
fn helper_failures_report_the_first_check_and_do_not_poison_later_calls()
-> Result<(), Box<dyn Error>> {
    let source = r#"fn checked(x: u8) -> u8 {
    assert!(x != 0, "nonzero");
    assert_eq(x, 3);
    x
}
fn run(x: u8) -> u8 { checked(x) + 1 }"#;
    for mode in MODES {
        let evaluator = prepare(source, "run", mode)?;
        assert_eq!(
            evaluator
                .evaluate(&IrValue::parse_typed("(bits[8]:0)")?)
                .unwrap_err(),
            "example.bx:2:5: assertion failed: nonzero"
        );
        assert_eq!(
            evaluator
                .evaluate(&IrValue::parse_typed("(bits[8]:2)")?)
                .unwrap_err(),
            "example.bx:3:5: assert_eq failed: actual bits[8]:2, expected bits[8]:3"
        );
        assert_eq!(
            evaluator.evaluate(&IrValue::parse_typed("(bits[8]:3)")?)?,
            IrValue::make_ubits(8, 4)?
        );
    }
    Ok(())
}

#[test]
fn identical_coordinates_in_distinct_helpers_keep_the_defining_file() -> Result<(), Box<dyn Error>>
{
    let directory = tempdir()?;
    let options = ImportOptions {
        additional_search_paths: vec![directory.path()],
        ..Default::default()
    };
    for module in ["left", "right"] {
        fs::write(
            directory.path().join(format!("{module}.bx")),
            r#"pub fn require(x: bool) -> bool {
    assert!(x, "required");
    x
}"#,
        )?;
    }
    let root = Path::new("example.bx");
    let source = r#"use left;
use right;
fn run(x: bool, y: bool) -> bool { left::require(x) && right::require(y) }
#[test] fn first() { assert!(run(false, true), "left_result"); }
#[test] fn second() { assert!(run(true, false), "right_result"); }"#;
    let report = run_tests(
        source,
        root,
        empty_package("example"),
        ResetBehavior::default(),
        &options,
        true,
    )?;
    assert_eq!(report.tests.len(), 2);
    for (test, module) in report.tests.iter().zip(["left", "right"]) {
        let path = directory.path().join(format!("{module}.bx"));
        assert_eq!(
            test.failure,
            Some(format!(
                "{}:2:5: test '{}': assertion failed: required",
                path.display(),
                test.name
            ))
        );
    }
    for mode in MODES {
        let evaluator = FunctionEvaluator::prepare(
            source,
            root,
            &options,
            empty_package("example"),
            "run",
            mode,
        )?;
        let path = directory.path().join("right.bx");
        assert_eq!(
            evaluator
                .evaluate(&IrValue::parse_typed("(bits[1]:1, bits[1]:0)")?)
                .unwrap_err(),
            format!("{}:2:5: assertion failed: required", path.display())
        );
    }
    Ok(())
}

#[test]
fn only_the_selected_function_and_its_dependencies_need_implementations()
-> Result<(), Box<dyn Error>> {
    let source = r#"
extern block device(clk, x: u8) -> u8;
extern fn external(x: u8) -> u8;
fn unrelated(x: u8) -> u8 { external(x) }
block pipeline(clk, x: u8) -> u8 { let y = device(unrelated(x)); y }

struct Byte { data: u8 }
impl Byte { fn bump(self) -> u8 { self.data + 1 } }
fn apply<F: fn(u8) -> u8>(x: u8) -> u8 { F(x) }
fn twice<N: u32>(x: uN[N]) -> uN[N] { x + x }
fn twice_byte(x: u8) -> u8 { twice(x) }
fn run(b: Byte) -> u8 { apply<twice_byte>(b.bump()) }
"#;
    for mode in MODES {
        let evaluator = prepare(source, "run", mode)?;
        let args = IrValue::parse_typed("((bits[8]:20))")?;
        assert_eq!(evaluator.evaluate(&args)?, IrValue::make_ubits(8, 42)?);
    }
    assert_eq!(
        prepare(source, "unrelated", FunctionEvalMode::PirInterp).err(),
        Some("extern fn 'external': no linked IR function for '__example__external'".into())
    );
    Ok(())
}

#[test]
fn only_concrete_free_functions_in_the_source_are_entry_points() -> Result<(), Box<dyn Error>> {
    let source = r#"
struct Byte { data: u8 }
impl Byte { fn get(self) -> u8 { self.data } }
fn id<T>(x: T) -> T { x }
fn apply<F: fn(u8) -> u8>(x: u8) -> u8 { F(x) }
extern fn external(x: u8) -> u8 = "linked";
fn stage(x: u8) -> u8 { id(x) }
block pipe(clk, x: u8) -> u8 { reg q: u8; q := x; q }
#[test] fn check() { assert_eq(stage(u8:1), u8:1); }
#[quickcheck] fn prop(x: u8) -> bool { stage(x) == x }
"#;
    let linked = parse_xls_ir_package(
        "package example\ntop fn linked(x: bits[8] id=1) -> bits[8] { ret r: bits[8] = not(x, id=2) }",
    )
    .map_err(|e| e.to_string())?;
    for top in [
        "linked",
        "external",
        "Byte.get",
        "pipe",
        "check",
        "prop",
        "stage__bx_1",
    ] {
        let result = FunctionEvaluator::prepare(
            source,
            Path::new("example.bx"),
            &ImportOptions::default(),
            linked.clone(),
            top,
            FunctionEvalMode::PirInterp,
        );
        assert_eq!(
            result.err(),
            Some(format!(
                "no BX free function named '{top}' in the input file"
            ))
        );
    }
    for top in ["id", "apply"] {
        assert_eq!(
            prepare(source, top, FunctionEvalMode::PirInterp).err(),
            Some(format!(
                "cannot evaluate parametric function '{top}' directly; select a non-parametric wrapper"
            ))
        );
    }
    Ok(())
}

#[test]
fn wrong_inputs_are_recoverable_for_both_backends() -> Result<(), Box<dyn Error>> {
    for mode in MODES {
        let evaluator = prepare("fn id(next: u8) -> u8 { next }", "id", mode)?;
        for (input, error) in [
            ("bits[8]:1", "expected an argument tuple, got bits[8]"),
            ("()", "argument count mismatch: expected 1, got 0"),
            (
                "(bits[7]:1)",
                "type mismatch for parameter 'next': expected bits[8], got bits[7]",
            ),
        ] {
            assert_eq!(
                evaluator
                    .evaluate(&IrValue::parse_typed(input)?)
                    .unwrap_err(),
                error
            );
        }
        let args = IrValue::parse_typed("(bits[8]:42)")?;
        assert_eq!(evaluator.evaluate(&args)?, IrValue::make_ubits(8, 42)?);
    }
    Ok(())
}

#[test]
fn bound_typed_literals_before_signature_validation() -> Result<(), String> {
    let evaluator = prepare(
        "fn id(x: u8) -> u8 { x }",
        "id",
        FunctionEvalMode::PirInterp,
    )?;
    for (value, reason) in [
        ("bits[1048577]:0".to_owned(), "bit storage"),
        (
            format!("{}bits[8]:1{}", "(".repeat(66), ")".repeat(66)),
            "nesting",
        ),
    ] {
        for (record, prefix) in [
            (format!("({value})"), "failed to parse typed IR value"),
            (format!("{{x: {value}}}"), "failed to parse value for 'x'"),
        ] {
            assert_eq!(
                evaluator.parse_inputs(&record).unwrap_err(),
                format!("{prefix} at line 1: typed value exceeds the {reason} limit")
            );
        }
    }
    Ok(())
}

#[test]
fn guard_large_layouts_before_preparing_either_backend() {
    let source = "fn id(x: u8[1048576]) -> u8[1048576] { x }";
    for mode in MODES {
        assert_eq!(
            prepare(source, "id", mode).err(),
            Some(
                "value of type bits[8][1048576] exceeds the materialization limit of 1048576"
                    .into()
            )
        );
    }
}
