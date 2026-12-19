// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use std::fs;
use std::process::Command;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvaluator, RegisterInit};
use xlsynth_pir::ir::IrFormat;
#[cfg(feature = "has-bitwuzla")]
use xlsynth_pir::ir_eval::eval_fn_in_package_value;
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::ir_utils::{direct_function_references, is_observable_effect_root};

const BLOCK: &str = r#"block carry(x: bits[8], y: bits[8], cin: bits[1], cout: bits[1]) {
  x: bits[8] = input_port(name=x, id=1)
  y: bits[8] = input_port(name=y, id=2)
  cin: bits[1] = input_port(name=cin, id=3)
  r: bits[1] = ext_carry_out(x, y, cin, id=4)
  cout: () = output_port(r, name=cout, id=5)
}"#;

#[test]
fn block_text_diff_compares_matching_formats_and_preserves_input_copies() -> Result<()> {
    let source = format!("package arithmetic\n\ntop {BLOCK}\n");
    let package = Parser::new(&source).parse_and_verify_package()?;
    let block = package.get_top_block().unwrap();
    for (flags, format) in [
        (&[][..], IrFormat::Pir),
        (
            &["--ir-format=xls-compatible"][..],
            IrFormat::XLS_COMPATIBLE,
        ),
    ] {
        let dir = tempfile::tempdir()?;
        fs::write(dir.path().join("input.ir"), &source)?;
        let output = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
            .current_dir(dir.path())
            .args([
                "ir-localized-eco",
                "input.ir",
                "input.ir",
                "--output_dir=out",
                "--compute-text-diff=true",
            ])
            .args(flags)
            .output()?;
        anyhow::ensure!(
            output.status.success(),
            "{flags:?}: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let out = dir.path().join("out");
        let report: serde_json::Value =
            serde_json::from_slice(&fs::read(out.join("eco_report.json"))?)?;
        assert_eq!(report["text_edit_distance_old_to_patched"], 0, "{flags:?}");
        assert_eq!(fs::read_to_string(out.join("old.ir"))?, BLOCK);
        assert_eq!(fs::read_to_string(out.join("new.ir"))?, BLOCK);
        assert_eq!(
            fs::read_to_string(out.join("patched_old.block.ir"))?,
            block.emit_ir(format, false)?
        );
    }
    Ok(())
}

#[test]
fn block_eco_expands_calls_before_comparing_same_named_helpers() -> Result<()> {
    // Only the loop body changes. With x=1, folding indices 0 and 1
    // gives 0 for XOR and 2 for addition.
    let old = r#"package design
fn step(i: bits[8] id=1, acc: bits[8] id=2) -> bits[8] {
  ret next: bits[8] = xor(acc, i, id=3)
}
fn helper(x: bits[8] id=4) -> bits[8] {
  ret result: bits[8] = counted_for(x, trip_count=2, stride=1, body=step, id=5)
}
top block pipe(x: bits[8], out: bits[8]) {
  x: bits[8] = input_port(name=x, id=6)
  y: bits[8] = invoke(x, to_apply=helper, id=7)
  out: () = output_port(y, name=out, id=8)
}
"#;
    let dir = tempfile::tempdir()?;
    run_eco(dir.path(), old, &old.replace("xor(", "add("))?;
    let out = dir.path().join("out");
    let report: serde_json::Value =
        serde_json::from_slice(&fs::read(out.join("eco_report.json"))?)?;
    assert!(report["added_node_count"].as_u64().unwrap() > 0, "{report}");
    for (file, expected) in [("old.ir", 0), ("new.ir", 2), ("patched_old.block.ir", 2)] {
        let block = fs::read_to_string(out.join(file))?;
        let source = format!("package standalone\n\ntop {block}\n");
        let package = Parser::new(&source).parse_and_verify_package()?;
        let top = package.get_top_block().unwrap();
        assert!(direct_function_references(top).is_empty(), "{file}");
        let evaluator = BlockEvaluator::prepare(&package, &top.name)?;
        let state = evaluator.initial_state(RegisterInit::AllZeros)?;
        let step = evaluator.step(&state, &[IrValue::make_ubits(8, 1)?])?;
        assert_eq!(step.outputs, [IrValue::make_ubits(8, expected)?], "{file}");
    }
    Ok(())
}

#[test]
fn block_eco_removes_obsolete_events_from_inlined_helpers() -> Result<()> {
    let events = r#"  tok: token = after_all(id=2)
  tr: token = trace(tok, x, format="x={}", data_operands=[x], verbosity=0, id=3)
  hit: () = cover(x, label="hit", id=4)
  check: token = assert(tr, x, message="must be set", label="positive", id=5)"#;
    let old = format!(
        r#"package design
fn helper(x: bits[1] id=1) -> bits[1] {{
{events}
  ret value: bits[1] = identity(x, id=6)
}}
top block pipe(x: bits[1], out: bits[1]) {{
  x: bits[1] = input_port(name=x, id=7)
  y: bits[1] = invoke(x, to_apply=helper, id=8)
  out: () = output_port(y, name=out, id=9)
}}
"#
    );
    for (new, expected) in [(&old, 3), (&old.replace(events, ""), 0)] {
        let dir = tempfile::tempdir()?;
        run_eco(dir.path(), &old, new)?;
        let patch = fs::read_to_string(dir.path().join("out/patched_old.block.ir"))?;
        let source = format!("package standalone\n\ntop {patch}\n");
        let package = Parser::new(&source).parse_and_verify_package()?;
        let block = package.get_top_block().unwrap();
        assert!(direct_function_references(block).is_empty());
        assert_eq!(
            block
                .nodes
                .iter()
                .filter(|n| is_observable_effect_root(&n.payload))
                .count(),
            expected,
            "{patch}"
        );
    }
    Ok(())
}

#[cfg(feature = "has-bitwuzla")]
#[test]
fn function_eco_replaces_changed_helper_with_standalone_logic() -> Result<()> {
    let old = r#"package design
fn helper(x: bits[8] id=1) -> bits[8] {
  ret result: bits[8] = xor(x, x, id=2)
}
top fn main(x: bits[8] id=3) -> bits[8] {
  ret y: bits[8] = invoke(x, to_apply=helper, id=4)
}
"#;
    let dir = tempfile::tempdir()?;
    run_eco(dir.path(), old, &old.replace("xor(", "add("))?;
    let patched = fs::read_to_string(dir.path().join("out/patched_old.ir"))?;
    let package = Parser::new(&patched).parse_and_verify_package()?;
    assert_eq!(package.members.len(), 1);
    let top = package.get_top_fn().unwrap();
    assert_eq!(top.name, "main");
    assert!(direct_function_references(top).is_empty());
    let result = eval_fn_in_package_value(&package, top, &[IrValue::make_ubits(8, 21)?]);
    assert_eq!(result, IrValue::make_ubits(8, 42)?);
    Ok(())
}

/// Run the CLI and check the proof result when the default solver is available.
fn run_eco(dir: &std::path::Path, old: &str, new: &str) -> Result<()> {
    fs::write(dir.join("old.ir"), old)?;
    fs::write(dir.join("new.ir"), new)?;
    let output = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
        .current_dir(dir)
        .args(["ir-localized-eco", "old.ir", "new.ir", "--output_dir=out"])
        .output()?;
    let stdout = std::str::from_utf8(&output.stdout)?;
    anyhow::ensure!(
        output.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    #[cfg(feature = "has-bitwuzla")]
    assert_eq!(
        stdout
            .lines()
            .find_map(|line| line.trim().strip_prefix("Equivalence: "))
            .and_then(|status| status.split_whitespace().next()),
        Some("proved"),
        "{stdout}"
    );
    Ok(())
}
