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

// Lean ordinarily reports an unfinished proof as a warning.
fn check_interface(root: &Path) -> Result<()> {
    let lean = std::env::var_os("XLSYNTH_LEAN").context("set XLSYNTH_LEAN")?;
    stdout(
        Command::new(lean)
            .current_dir(root)
            .args(["-DwarningAsError=true", "Interface.lean"]),
    )?;
    Ok(())
}

const INTERFACE: &[&str] = &[
    "bx-extern-to-lean",
    "api.bx",
    "--module-name",
    "tx",
    "--extern",
    "delay",
];

fn declaration_only(root: &Path) -> Result<String> {
    fs::write(
        root.join("api.bx"),
        "struct Result { second: bool, first: u1 }\nextern block delay(clk, rst, x: u1, y: bool) -> Result;",
    )?;
    stdout(&mut driver(root, INTERFACE))
}

// Verifies: The interface requires a module and follows BX pin order.
// Catches: Invalid names, swapped pins or unsupported reset and link options.
#[test]
fn public_pins_follow_the_declaration() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let interface = declaration_only(root)?;
    compare_golden_text(&interface, "tests/bx_extern_interface.golden.txt");
    rejected(
        driver(root, &["bx-extern-to-lean", "api.bx", "--extern", "delay"]).output()?,
        "--module-name",
    );
    let mut invalid_module = INTERFACE.to_vec();
    invalid_module[3] = "network..tx";
    rejected(
        driver(root, &invalid_module).output()?,
        "invalid BX module name",
    );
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

// Verifies: A standalone typed trace preserves the raw pins at every cycle.
// Catches: Mixing up bool and u1, swapping pins, or reading the wrong cycle.
#[test]
#[cfg_attr(
    not(feature = "lean-tests"),
    ignore = "requires lean-tests and XLSYNTH_LEAN"
)]
fn lean_can_use_named_pins_without_an_implementation() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let interface = declaration_only(root)?;
    fs::write(
        root.join("Interface.lean"),
        format!(
            r#"{interface}
open Interface
example (i : Input) : Output := {{ second := i.y, first := i.x }}
example (i : Input) : Bool := i.y
example (i : Input) : BitVec 1 := i.x
example : encodeInput {{ x := 0, y := true }} = {{ x := 0, y := 1 }} := rfl
example : decodeOutput {{ second := 0, first := 1 }} = {{ second := false, first := 1 }} := rfl
example (xs : Nat → Raw.Input) (t : Nat) :
    onRaw (fun inputs k => {{ second := (inputs k).y, first := (inputs k).x }}) xs t =
      {{ second := (xs t).y, first := (xs t).x }} := by
  simp [onRaw, decodeInput, encodeOutput]
"#
        ),
    )?;
    check_interface(root)
}

// Verifies: Source types retain their identity and every physical encoding.
// Catches: Interchangeable records, lost enum names or truncated bits.
#[test]
#[cfg_attr(
    not(feature = "lean-tests"),
    ignore = "requires lean-tests and XLSYNTH_LEAN"
)]
fn imported_and_local_types_remain_distinct_and_lossless() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(
        root.join("protocol.x"),
        r#"pub enum Phase : u2 { WAIT = 0, DONE = 2 }
pub struct Packet { phase: Phase, mark: bool }
pub type Message = Packet;
pub enum Wide : sN[129] { NEG = -1, ALSO_NEG = -1 }
pub enum Empty : u2 {}
"#,
    )?;
    fs::write(
        root.join("api.bx"),
        r#"use protocol;
enum Status : u2 { WAIT = 0, DONE = 2 }
enum State : u2 { rec = 0, FINISHED = 2, casesOn = 2 }
type Flag = bool;
struct Work { phase: Status, mark: Flag }
type Batch = (Work, Work[2]);
struct Snapshot { packet: protocol::Packet, batch: Batch }
extern block delay(clk, rst, job: Work, remote: protocol::Message,
                   wide: protocol::Wide, empty: protocol::Empty, state: State, delta: s1) -> Snapshot;
"#,
    )?;
    let interface = stdout(&mut driver(root, INTERFACE))?;
    let checks = include_str!("fixtures/bx_contract/Imported.lean");
    fs::write(
        root.join("Interface.lean"),
        format!("{interface}\n{checks}"),
    )?;
    check_interface(root)
}

// Verifies: Aliases and projections survive BX output flattening.
// Catches: Lost projections or identity conversions on fields and arrays.
#[test]
#[cfg_attr(
    not(feature = "lean-tests"),
    ignore = "requires lean-tests and XLSYNTH_LEAN"
)]
fn bit_aliases_and_reserved_field_names_survive_flattened_outputs() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(
        root.join("api.bx"),
        r#"type VlId = u9;
struct Lane { rec: VlId, casesOn: u2 }
type Answer = (VlId, Lane);
extern block delay(clk, rst, x: Lane, ids: VlId[2]) -> Answer;
"#,
    )?;
    let interface = stdout(&mut driver(root, INTERFACE))?;
    fs::write(
        root.join("Interface.lean"),
        format!(
            r#"{interface}
open Interface
example (x : Input) : XLS.tx.VlId := x.x.rec
example (x : Input) : (encodeInput x).ids = x.ids := rfl
example (x : Raw.Input) : (decodeInput x).ids = x.ids := rfl
example (y : Output) : XLS.tx.VlId := y.out_0
example (y : Output) : BitVec 2 := y.out_1.casesOn
example (x : XLS.tx.Lane) (v : XLS.tx.VlId) (h : x.rec = v) :
    (XlsCodec.Lane.encode x).1 = v := by
  simp only [XlsCodec.Lane.encode, h]
"#
        ),
    )?;
    check_interface(root)
}

// Verifies: A source type can share the spelling of a derived instance.
// Catches: Instance collisions that depend on declaration order.
#[test]
#[cfg_attr(
    not(feature = "lean-tests"),
    ignore = "requires lean-tests and XLSYNTH_LEAN"
)]
fn generated_instances_do_not_take_source_names() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    for declarations in [
        "struct A { x: u8 }\nstruct instReprA { x: u8 }",
        "enum A : u2 { OTHER = 1 }\nenum instReprA : u2 { OTHER = 1 }",
    ] {
        for inputs in ["a: A, b: instReprA", "b: instReprA, a: A"] {
            fs::write(
                root.join("api.bx"),
                format!("{declarations}\nextern block delay(clk, rst, {inputs}) -> A;"),
            )?;
            let mut args = INTERFACE.to_vec();
            args[3] = "network.tx";
            let interface = stdout(&mut driver(root, &args))?;
            let check = if declarations.starts_with("struct") {
                "example (i : Interface.Input) : BitVec 8 := i.a.x"
            } else {
                "example : XLS.network.tx.A := .OTHER"
            };
            fs::write(
                root.join("Interface.lean"),
                format!(
                    r#"{interface}
#synth Repr XLS.network.tx.A
#synth Repr XLS.network.tx.instReprA
example (i : Interface.Input) : XLS.network.tx.instReprA := i.b
#check_failure fun (i : Interface.Input) => (show XLS.network.tx.A from i.b)
{check}
"#
                ),
            )?;
            check_interface(root)?;
        }
    }
    Ok(())
}
