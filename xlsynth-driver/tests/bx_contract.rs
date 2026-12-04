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

fn example(root: &Path) -> Result<()> {
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../xlsynth-lean/examples/block_contract");
    fs::create_dir(root.join("spec"))?;
    fs::create_dir(root.join("proof"))?;
    for file in [
        "caller.bx",
        "delay.ir",
        "pair.bx",
        "spec/Spec.lean",
        "proof/Proof.lean",
    ] {
        fs::copy(source.join(file), root.join(file))?;
    }
    Ok(())
}

fn verify(root: &Path, ir: &str, work: &str, lean: &std::ffi::OsStr) -> Command {
    let mut command = driver(
        root,
        &[
            "bx-verify-link",
            "caller.bx",
            "--extern",
            "delay",
            "--link-ir",
            ir,
            "--spec-dir",
            "spec",
            "--proof-dir",
            "proof",
            "--work-dir",
            work,
            "--lean",
        ],
    );
    command.arg(lean);
    command
}

#[test]
fn unsupported_links_fail_before_proof_compilation() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    example(root)?;
    let ir = fs::read_to_string(root.join("delay.ir"))?;
    let unused = std::ffi::OsStr::new("no-lean");
    let assertion = ir.replace(
        "  out: ()",
        r#"  tok: token = literal(value=token, id=11)
  checked: token = assert(tok, clear, message="unexpected data cycle", label="check", id=12)
  out: ()"#,
    );
    let promise = ir.replace(
        "  ret selected: bits[8] = identity(a, id=3)",
        "  arr: bits[8][1] = array(a, id=11)\n  ret selected: bits[8] = array_index(arr, indices=[b], assumed_in_bounds=true, id=3)",
    );
    for (invalid, reason) in [
        (
            ir.replace("active_low=false", "active_low=true"),
            "active_low=true",
        ),
        (
            ir.replace("asynchronous=false", "asynchronous=true"),
            "asynchronous=true",
        ),
        (assertion, "do not yet cover assertions"),
        (promise, "do not yet cover assumed_in_bounds"),
    ] {
        fs::write(root.join("invalid.ir"), invalid)?;
        rejected(verify(root, "invalid.ir", "work", unused).output()?, reason);
    }
    let caller = root.join("caller.bx");
    fs::write(
        &caller,
        fs::read_to_string(&caller)?.replace("delay(y, x)", "x + y"),
    )?;
    // Removing the child also makes the caller combinational. Allow that
    // warning so this case exercises the missing instantiation check.
    rejected(
        verify(root, "delay.ir", "work", unused)
            .arg("--warnings-as-errors=false")
            .output()?,
        "must instantiate",
    );
    Ok(())
}

#[test]
#[ignore = "requires XLSYNTH_LEAN, exercised in the BX contracts workflow"]
fn proof_follows_the_returned_child_and_its_helpers() -> Result<()> {
    let lean = std::env::var_os("XLSYNTH_LEAN").context("set XLSYNTH_LEAN")?;
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    example(root)?;
    fs::write(
        root.join("pair.ir"),
        stdout(&mut driver(root, &["bx2ir", "pair.bx"]))?,
    )?;

    // The same spec and proof work with either private register layout.
    for (ir, work) in [("delay.ir", "single"), ("pair.ir", "pair")] {
        let linked = stdout(&mut verify(root, ir, work, &lean))?;
        let package = xlsynth_pir::ir_parser::Parser::new(&linked).parse_and_validate_package()?;
        let top = package.get_top_block().context("linked caller")?;
        assert_eq!(top.name, "caller");
        assert_eq!(top.instantiations[0].block, "delay");
        fs::write(root.join("linked.ir"), linked)?;
        let extracted = stdout(&mut driver(
            root,
            &["ir-block-to-lean", "linked.ir", "--top", "delay"],
        ))?;
        assert_eq!(
            extracted,
            fs::read_to_string(root.join(work).join("HW.lean"))?
        );
    }

    // Changing only the helper still links. The old proof must fail even
    // with a genuine object from the successful run beside its source.
    fs::copy(
        root.join("single/Proof.olean"),
        root.join("proof/Proof.olean"),
    )?;
    let ir = fs::read_to_string(root.join("delay.ir"))?;
    fs::write(
        root.join("wrong.ir"),
        ir.replace("identity(a,", "identity(b,"),
    )?;
    stdout(&mut driver(
        root,
        &["bx2ir", "caller.bx", "--link-ir", "wrong.ir"],
    ))?;
    rejected(verify(root, "wrong.ir", "changed", &lean).output()?, "rfl");

    fs::write(
        root.join("proof/Proof.lean"),
        "import Target\naxiom fake : Target.Satisfies\ntheorem Proof.satisfies : Target.Satisfies := fake\n",
    )?;
    rejected(
        verify(root, "delay.ir", "axiom", &lean).output()?,
        "unverified axiom",
    );
    fs::write(root.join("proof/Spec.lean"), "def Spec.Holds := True\n")?;
    rejected(
        verify(root, "delay.ir", "override", &lean).output()?,
        "collides",
    );
    Ok(())
}
