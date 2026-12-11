// SPDX-License-Identifier: Apache-2.0

//! Feedback is legal when the selected child output does not depend on the
//! input it drives. A tuple returned by a function can hide that independence.

use anyhow::Result;
use xlsynth_lean::block::{CompiledBx, compile_bx, emit_project};
use xlsynth_pir::ir::NodePayload;
use xlsynth_pir::ir_parser::Parser;

#[cfg(feature = "lean-tests")]
#[path = "common/block_project.rs"]
mod block_project;
#[path = "common/bundle_source.rs"]
mod bundle_source;

const DIRECT: &str = include_str!("fixtures/inverters.bx");

/// Keep the parent wires identical while routing each output through a
/// second block and one field of a function result.
fn nested() -> String {
    DIRECT.replace("Wires { y: !a, z: !b }", "let pair = Split(a, b); pair")
        + r#"
fn invert(a: bool, b: bool) -> (bool, bool) { (!a, !b) }

block Split(clk, a: bool, b: bool) -> Wires {
    let result = invert(a, b);
    Wires { y: result.0, z: result.1 }
}
"#
}

fn compile(source: &str) -> Result<CompiledBx> {
    compile_bx(
        "design",
        source,
        xlsynth_bx::empty_package("example"),
        Default::default(),
        &Default::default(),
    )
}

/// Identity alone would also hold if the exporter copied the gates.
fn check_same_cycle(bx: &CompiledBx) -> Result<()> {
    let saved = bx.package().to_string();
    let package = Parser::new(&saved).parse_and_validate_package()?;
    let top = package.get_top_block().unwrap();
    assert_eq!(top.instantiations.len(), 1);
    let raw = emit_project(&package, top)?;
    let parent = bundle_source::bundle_file(&raw, "XlsRaw/Parent.lean");
    assert!(parent.contains("XlsRaw.Inverters.signals"));
    assert!(!parent.contains("BitVec.not"));

    #[cfg(feature = "lean-tests")]
    {
        let root = tempfile::tempdir()?;
        let client = root.path().join("Physical.lean");
        std::fs::write(
            &client,
            r#"import XlsRaw.Parent
namespace XlsRaw.Parent
example (s : State) : s = ⟨s.gates⟩ := rfl
example (s : State) (x : Input) : (Instances.gates.input s x).a = x.q := rfl
example (s : State) (x : Input) :
    (Instances.gates.input s x).b = (Instances.gates.output s x).y := rfl
example (s : State) (x : Input) : (observe s x).out = (Instances.gates.output s x).z := rfl
theorem series (s : State) (x : Input) : (observe s x).out = x.q :=
  BitVec.not_not (b := x.q)
end XlsRaw.Parent
"#,
        )?;
        block_project::compile_shared(root.path(), &raw, &client)?;
    }
    Ok(())
}

#[test]
fn two_inverters_in_one_instance_cancel_in_the_same_cycle() -> Result<()> {
    check_same_cycle(&compile(DIRECT)?)
}

#[test]
fn nested_instance_can_feed_back_one_field_of_a_tuple_call() -> Result<()> {
    let bx = compile(&nested())?;
    let inverters = bx.package().get_block("Inverters").unwrap();
    let split = bx
        .package()
        .get_block(&inverters.instantiations[0].block)
        .unwrap();
    assert!(
        split
            .nodes
            .iter()
            .any(|n| matches!(n.payload, NodePayload::Invoke { .. }))
    );
    check_same_cycle(&bx)
}

#[test]
fn feeding_back_z_is_a_true_cycle_even_through_a_nested_call() -> Result<()> {
    for source in [DIRECT, &nested()] {
        let Err(error) = compile(&source.replace("b = gates.y", "b = gates.z")) else {
            panic!("BX accepted b = !b");
        };
        assert!(
            format!("{error:#}").contains("combinational cycle"),
            "{error:#}"
        );

        // Bypass BX's cycle check by rewiring the same input in saved IR.
        let saved = compile(source)?.package().to_string();
        let mut package = Parser::new(&saved).parse_and_validate_package()?;
        let top = package.get_top_block_mut().unwrap();
        let z = top
            .nodes
            .iter()
            .position(|n| matches!(
                &n.payload, NodePayload::InstantiationOutput { port_name, .. } if port_name == "z"
            ))
            .unwrap();
        for node in &mut top.nodes {
            if let NodePayload::InstantiationInput { port_name, arg, .. } = &mut node.payload
                && port_name == "b"
            {
                arg.index = z;
            }
        }
        let Err(error) = emit_project(&package, package.get_top_block().unwrap()) else {
            panic!("physical export accepted b = !b");
        };
        assert!(
            format!("{error:#}").contains("combinational cycle"),
            "{error:#}"
        );
    }
    Ok(())
}

#[test]
fn nested_assertion_reuse_checks_the_condition_but_ignores_diagnostic_paths() -> Result<()> {
    let pair = include_str!("fixtures/hierarchy/Pair.ir");
    let root = tempfile::tempdir()?;
    let export = |source: &str| -> Result<()> {
        let package = Parser::new(source).parse_and_validate_package()?;
        let raw = emit_project(&package, package.get_top_block().unwrap())?;
        assert_eq!(raw.files.len(), 3);
        raw.write_shared(root.path())
    };
    export(pair)?;
    export(&pair.replace("zero sample", "child.bx:10: zero sample"))?;
    let error = export(&pair.replace("or_reduce(old", "and_reduce(old")).unwrap_err();
    assert!(error.to_string().contains("Monitor.lean"), "{error:#}");
    Ok(())
}
