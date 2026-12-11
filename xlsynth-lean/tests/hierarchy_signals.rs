// SPDX-License-Identifier: Apache-2.0

//! Feedback is legal when the selected child output does not depend on the
//! input it drives. A tuple returned by a function can hide that independence.

use std::fmt::Write as _;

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

/// Check the independently parsed physical project and the checked BX
/// project. Identity alone would also hold if the exporter copied the gates.
fn check_same_cycle(bx: &CompiledBx) -> Result<()> {
    let saved = bx.package().to_string();
    let package = Parser::new(&saved).parse_and_validate_package()?;
    let top = package.get_top_block().unwrap();
    assert_eq!(top.instantiations.len(), 1);
    let raw = emit_project(&package, top)?;
    let typed = bx.emit_readable_project(None)?;
    for bundle in [&raw, &typed] {
        let parent = bundle_source::bundle_file(bundle, "XlsRaw/Parent.lean");
        assert!(parent.contains("XlsRaw.Inverters.signals"));
        assert!(!parent.contains("BitVec.not"));
    }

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
        let client = root.path().join("Typed.lean");
        std::fs::write(
            &client,
            r#"import XlsTyped.Parent
import Physical
namespace XlsTyped.Parent
example (s : State) : s = ⟨s.gates⟩ := rfl
example (s : State) (x : Input) : observe s x = x.q := by
  rw [← decode_encode_output (observe s x), encoded_observe]
  change XlsCodec.decodeBool (XlsRaw.Parent.observe (encodeState s) (encodeInput x)).out = x.q
  rw [XlsRaw.Parent.series]
  exact XlsCodec.decode_encodeBool x.q
end XlsTyped.Parent
"#,
        )?;
        block_project::compile_shared(root.path(), &typed, &client)?;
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

// Verifies: Reading field 0 of a tuple or a helper result keeps z compact.
// Catches: Retrying the schedule by expanding every call in the block.
#[test]
fn projecting_one_output_preserves_an_unrelated_helper() -> Result<()> {
    // Inlining f16 would exceed the 100,000-node limit even though z
    // already has everything it needs to call f16.
    let mut helpers = String::from(
        r#"package independent
fn f0(x: bits[1] id=1) -> bits[1] {
  ret flipped: bits[1] = not(x, id=2)
}
"#,
    );
    for i in 1..=16 {
        let id = 3 * i;
        writeln!(
            helpers,
            r#"fn f{i}(x: bits[1] id={id}) -> bits[1] {{
  first: bits[1] = invoke(x, to_apply=f{prev}, id={first})
  ret second: bits[1] = invoke(first, to_apply=f{prev}, id={second})
}}"#,
            prev = i - 1,
            first = id + 1,
            second = id + 2,
        )?;
    }
    for pair in ["tuple(a, b, id=53)", "invoke(a, b, to_apply=pair, id=53)"] {
        let source = format!(
            r#"{helpers}
fn pair(a: bits[1] id=58, b: bits[1] id=59) -> (bits[1], bits[1]) {{
  ret both: (bits[1], bits[1]) = tuple(a, b, id=60)
}}
top block Top(a: bits[1], b: bits[1], y: bits[1], z: bits[1]) {{
  a: bits[1] = input_port(name=a, id=51)
  b: bits[1] = input_port(name=b, id=52)
  t: (bits[1], bits[1]) = {pair}
  head: bits[1] = tuple_index(t, index=0, id=54)
  calc: bits[1] = invoke(b, to_apply=f16, id=55)
  y: () = output_port(head, name=y, id=56)
  z: () = output_port(calc, name=z, id=57)
}}"#
        );
        let package = Parser::new(&source).parse_and_validate_package()?;
        let raw = emit_project(&package, package.get_top_block().unwrap())?;
        assert!(bundle_source::bundle_file(&raw, "XlsRaw/Top.lean").len() < 32_768);
    }
    Ok(())
}

/// Each stage applies its predecessor twice to the first input. Carry the
/// second input through both calls, but use it only in the second output.
fn repeated_calls(depth: usize) -> String {
    let mut source = String::from(
        r#"package repeated
fn stage0(x: bits[1] id=1, u: bits[1] id=2) -> bits[1] {
  ret flipped: bits[1] = not(x, id=3)
}
"#,
    );
    for stage in 1..=depth {
        let base = 4 * stage;
        writeln!(
            source,
            r#"fn stage{stage}(x: bits[1] id={base}, u: bits[1] id={u}) -> bits[1] {{
  first: bits[1] = invoke(x, u, to_apply=stage{prev}, id={first})
  ret second: bits[1] = invoke(first, u, to_apply=stage{prev}, id={second})
}}"#,
            u = base + 1,
            first = base + 2,
            second = base + 3,
            prev = stage - 1,
        )
        .unwrap();
    }
    source.push_str(&format!(
        r#"fn pair(a: bits[1] id=101, b: bits[1] id=102) -> (bits[1], bits[1]) {{
  f: bits[1] = invoke(a, b, to_apply=stage{depth}, id=103)
  ret both: (bits[1], bits[1]) = tuple(f, b, id=104)
}}
top block Top(a: bits[1], b: bits[1], y: bits[1], z: bits[1]) {{
  a: bits[1] = input_port(name=a, id=105)
  b: bits[1] = input_port(name=b, id=106)
  both: (bits[1], bits[1]) = invoke(a, b, to_apply=pair, id=107)
  first: bits[1] = tuple_index(both, index=0, id=108)
  last: bits[1] = tuple_index(both, index=1, id=109)
  y: () = output_port(first, name=y, id=110)
  z: () = output_port(last, name=z, id=111)
}}"#
    ));
    source
}

// Verifies: Sixteen levels of nested calls export with bounded source size.
// Catches: Copying both restricted calls at every level.
#[test]
fn repeated_restricted_calls_remain_compact() -> Result<()> {
    // Expanding both calls per stage would exceed the 100,000-node limit.
    let source = repeated_calls(16);
    let package = Parser::new(&source).parse_and_validate_package()?;
    let raw = emit_project(&package, package.get_top_block().unwrap())?;
    assert!(bundle_source::bundle_file(&raw, "XlsRaw/Top.lean").len() < 32_768);
    Ok(())
}

#[cfg(feature = "lean-tests")]
fn check_equations(source: &str, equations: &str) -> Result<()> {
    let package = Parser::new(source).parse_and_validate_package()?;
    let raw = emit_project(&package, package.get_top_block().unwrap())?;
    let root = tempfile::tempdir()?;
    let client = root.path().join("Client.lean");
    std::fs::write(
        &client,
        format!("import XlsRaw.Top\nnamespace XlsRaw.Top\n{equations}\nend XlsRaw.Top\n"),
    )?;
    block_project::compile_shared(root.path(), &raw, &client)
}

// Verifies: Both fields agree with their original equations for all inputs.
// Catches: Mixing up argument fields or dropping a nested operation.
#[cfg(feature = "lean-tests")]
#[test]
fn both_restricted_results_match_the_original_equations() -> Result<()> {
    check_equations(
        &repeated_calls(1),
        r#"example (q : State) (x : Input) : (observe q x).y = x.a :=
  BitVec.not_not (b := x.a)
example (q : State) (x : Input) : (observe q x).z = x.b := rfl"#,
    )
}

// Verifies: Subtraction reads the intended nested fields for every input.
// Catches: Reversing two same-typed field paths in a restricted signature.
#[cfg(feature = "lean-tests")]
#[test]
fn restricted_arguments_preserve_nested_field_order() -> Result<()> {
    let source = r#"package nested
fn difference(p: ((bits[8], bits[8]), (bits[8], bits[8])) id=1, u: bits[8] id=2) -> bits[8] {
  left: (bits[8], bits[8]) = tuple_index(p, index=0, id=3)
  right: (bits[8], bits[8]) = tuple_index(p, index=1, id=4)
  x: bits[8] = tuple_index(right, index=0, id=5)
  y: bits[8] = tuple_index(left, index=1, id=6)
  ret d: bits[8] = sub(x, y, id=7)
}
top block Top(p: ((bits[8], bits[8]), (bits[8], bits[8])), u: bits[8], y: bits[8]) {
  p: ((bits[8], bits[8]), (bits[8], bits[8])) = input_port(name=p, id=8)
  u: bits[8] = input_port(name=u, id=9)
  d: bits[8] = invoke(p, u, to_apply=difference, id=10)
  y: () = output_port(d, name=y, id=11)
}"#;
    check_equations(
        source,
        "example (q : State) (x : Input) : (observe q x).y = x.p.2.1.1 - x.p.1.2.1 := rfl",
    )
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
