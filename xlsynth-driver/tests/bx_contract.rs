// SPDX-License-Identifier: Apache-2.0

//! Exercise the public BX interface through the driver and its Lean consumer.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use anyhow::{Context, Result};
use xlsynth_test_helpers::compare_golden_text;

fn driver(root: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"));
    command.current_dir(root).env("NO_COLOR", "1").args(args);
    command
}

fn stdout(command: &mut Command) -> Result<String> {
    let output = command.output()?;
    assert!(
        output.status.success(),
        "{command:?}: {}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(String::from_utf8(output.stdout)?)
}

fn rejected(output: Output, reason: &str) {
    let diagnostics = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{diagnostics}");
    assert!(output.stdout.is_empty(), "unexpected output: {output:?}");
    assert!(
        diagnostics.contains(reason),
        "expected {reason}: {diagnostics}"
    );
}

const INTERFACE: &[&str] = &["bx-extern-to-lean", "api.bx", "--extern", "delay"];

fn declaration_only(root: &Path) -> Result<String> {
    fs::write(
        root.join("api.bx"),
        "struct Result { second: u8, first: u8 }\nextern block delay(clk, rst, x: u8, y: u8) -> Result;",
    )?;
    stdout(&mut driver(root, INTERFACE))
}

#[test]
fn public_pins_follow_the_declaration() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let interface = declaration_only(root)?;
    compare_golden_text(&interface, "tests/bx_extern_interface.golden.txt");
    assert_eq!(
        stdout(driver(root, INTERFACE).args(["--clock-reset", "sync_high_v1"]))?,
        interface
    );
    for (option, invalid) in [
        ("--clock-reset", "sync_low"),
        ("--reset-active-low", "true"),
        ("--reset-asynchronous", "true"),
        ("--link-ir", "unused.ir"),
    ] {
        rejected(
            driver(root, INTERFACE).args([option, invalid]).output()?,
            option,
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires XLSYNTH_LEAN, exercised in the BX contracts workflow"]
fn lean_can_use_named_pins_without_an_implementation() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let interface = declaration_only(root)?;
    fs::write(
        root.join("Interface.lean"),
        format!(
            "{interface}\nexample (i : Interface.Input) : Interface.Output :=
  {{ second := i.y, first := i.x }}\n"
        ),
    )?;
    let lean = std::env::var_os("XLSYNTH_LEAN").context("set XLSYNTH_LEAN")?;
    stdout(Command::new(lean).current_dir(root).arg("Interface.lean"))?;
    Ok(())
}
