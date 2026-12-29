// SPDX-License-Identifier: Apache-2.0

//! Compile a register and its handwritten proofs without either parent. Two
//! separate exports must import those same definitions and compiled proofs.

use std::fs;

use anyhow::Result;
use xlsynth_lean::block::{LeanBlockBundle, compile_bx, emit_project, select_block};
use xlsynth_pir::ir_parser::Parser;

#[path = "common/block_project.rs"]
mod block_project;

const REG: &str = include_str!("fixtures/hierarchy/Reg.bx");
const SWAP: &str = include_str!("fixtures/hierarchy/Swap.bx");
const COUNTER: &str = include_str!("fixtures/hierarchy/Counter.bx");

/// A foreign implementation cannot be inferred from its stub, even via a
/// wrapper whose input dependencies already permit whole-node scheduling.
#[test]
fn projects_reject_foreign_helper_bodies() -> Result<()> {
    let source = r#"package foreign_calls

#[ffi_proto("""code_template: "custom_cell {fn} (.x({x}), .out({return}));"
""")]
fn foreign(x: bits[1] id=1) -> bits[1] {
  ret x: bits[1] = param(name=x, id=1)
}
fn nested(x: bits[1] id=2) -> bits[1] {
  ret delegated: bits[1] = invoke(x, to_apply=foreign, id=3)
}
top block caller(x: bits[1], out: bits[1]) {
  x: bits[1] = input_port(name=x, id=4)
  called: bits[1] = invoke(x, to_apply=nested, id=5)
  out: () = output_port(called, name=out, id=6)
}
"#;
    let package = Parser::new(source).parse_and_validate_package()?;
    let Err(error) = emit_project(&package, package.get_top_block().unwrap()) else {
        panic!("exported a foreign helper's stub as concrete hardware");
    };
    assert!(
        format!("{error:#}").contains("foreign function 'foreign'"),
        "{error:#}"
    );
    Ok(())
}

/// A behavioral substitute has an ordinary package body but external RTL.
#[test]
fn projects_reject_behavioral_external_instances() -> Result<()> {
    let source = include_str!("fixtures/hierarchy/Pair.ir").replacen(
        "kind=block)",
        "module_name=external_monitor, kind=behavioral_extern_block)",
        1,
    );
    let package = Parser::new(&source).parse_and_validate_package()?;
    let Err(error) = emit_project(&package, package.get_top_block().unwrap()) else {
        panic!("exported behavioral RTL substitute");
    };
    assert!(
        format!("{error:#}").contains("external instance monitor"),
        "{error:#}"
    );
    Ok(())
}

/// Run the same consumer proofs on both public interfaces.
#[derive(Clone, Copy)]
enum Interface {
    SavedIr,
    CheckedBx,
}

impl Interface {
    fn export(self, top: &str, source: &str) -> Result<LeanBlockBundle> {
        let bx = compile_bx(
            "design",
            source,
            xlsynth_bx::empty_package(top),
            Default::default(),
            &Default::default(),
        )?;
        match self {
            Self::SavedIr => {
                let saved = Parser::new(&bx.package().to_string()).parse_and_validate_package()?;
                emit_project(&saved, select_block(&saved, Some(top))?)
            }
            Self::CheckedBx => bx.emit_readable_project(Some(top)),
        }
    }
}

/// Only the imports and one-bit representation differ. In particular, the
/// two parent proofs apply the same child lemmas on both interfaces.
fn check_reuse(interface: Interface) -> Result<()> {
    let (namespace, signals) = match interface {
        Interface::SavedIr => (
            "XlsRaw",
            r#"abbrev Signal := BitVec 1
abbrev low : Signal := 0
abbrev high : Signal := 1
theorem invertedHigh : BitVec.not high = low := by decide +kernel
abbrev value (y : Output) : Signal := y.out"#,
        ),
        Interface::CheckedBx => (
            "XlsTyped",
            r#"abbrev Signal := Bool
abbrev low : Signal := false
abbrev high : Signal := true
theorem invertedHigh : XlsCodec.decodeBool (BitVec.not (XlsCodec.encodeBool high)) = low := by
  rw [show BitVec.not (XlsCodec.encodeBool high) = 0 from by decide +kernel]
  rfl
abbrev value (y : Output) : Signal := y"#,
        ),
    };
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let child = interface.export("Reg", &format!("{REG}\n{SWAP}\n{COUNTER}"))?;
    let proof = root.join("RegProof.lean");
    fs::write(
        &proof,
        format!(
            "import {namespace}.Reg\nnamespace {namespace}.Reg\n{signals}\n{}\nend {namespace}.Reg\n",
            include_str!("fixtures/hierarchy/RegProof.lean")
        ),
    )?;
    block_project::compile_shared(root, &child, &proof)?;
    for parent in ["Swap", "Counter"] {
        for models in ["XlsRaw", "XlsTyped"] {
            assert!(!root.join(models).join(format!("{parent}.lean")).exists());
        }
    }

    // Each compilation has a different package and only one of the parents.
    // The checked project reuses Reg.olean and RegProof.olean without
    // rebuilding.
    for (parent, source, lemmas) in [
        (
            "Swap",
            SWAP,
            include_str!("fixtures/hierarchy/SwapProof.lean"),
        ),
        (
            "Counter",
            COUNTER,
            include_str!("fixtures/hierarchy/CounterProof.lean"),
        ),
    ] {
        let bundle = interface.export(parent, &format!("{REG}\n{source}"))?;
        let module = format!("{namespace}.{parent}");
        let proof = root.join(format!("{parent}Proof.lean"));
        fs::write(
            &proof,
            format!(
                "import {module}\nimport RegProof\nnamespace {module}\n{lemmas}\nend {module}\n"
            ),
        )?;
        block_project::compile_shared(root, &bundle, &proof)?;
    }

    let both = root.join("Both.lean");
    fs::write(
        &both,
        format!(
            r#"import Lean
import SwapProof
import CounterProof
open {namespace}
example (s : Swap.State) (c : Counter.State) : Reg.State × Reg.State := (s.left, c.count)

-- Check the transitive axioms of both clients, including the instance proofs.
run_cmd do
  for decl in [``Swap.exchange, ``Swap.exchangeUnfoldRight, ``Swap.leftHolds, ``Counter.stopped,
               ``Counter.Instances.count.trace_output, ``Counter.Instances.count.trace_assertions] do
    for ax in ← Lean.collectAxioms decl do
      unless [``propext, ``Classical.choice, ``Quot.sound].contains ax do
        throwError "unexpected axiom {{ax}} in {{decl}}"
"#
        ),
    )?;
    block_project::compile_project(root, [both])
}

#[test]
#[cfg_attr(not(feature = "lean-tests"), ignore = "requires XLSYNTH_LEAN")]
fn saved_ir_reuses_a_register_proof_across_parents() -> Result<()> {
    check_reuse(Interface::SavedIr)
}

#[test]
#[cfg_attr(not(feature = "lean-tests"), ignore = "requires XLSYNTH_LEAN")]
fn checked_bx_reuses_a_register_proof_across_parents() -> Result<()> {
    check_reuse(Interface::CheckedBx)
}

#[test]
fn different_register_write_cannot_reuse_the_same_child_model() -> Result<()> {
    let inverted = REG.replace("cell := data;", "cell := !data;");
    for interface in [Interface::SavedIr, Interface::CheckedBx] {
        let directory = tempfile::tempdir()?;
        let root = directory.path();
        interface.export("Reg", REG)?.write_shared(root)?;
        let original = fs::read(root.join("XlsRaw/Reg.lean"))?;
        let parent = interface.export("Swap", &format!("{inverted}\n{SWAP}"))?;
        let err = parent.write_shared(root).unwrap_err();
        assert!(err.to_string().contains("Reg.lean"), "{err:#}");
        assert_eq!(fs::read(root.join("XlsRaw/Reg.lean"))?, original);
        assert!(!root.join("XlsRaw/Swap.lean").exists());
    }
    Ok(())
}
