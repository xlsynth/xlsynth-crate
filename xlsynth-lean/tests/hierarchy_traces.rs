// SPDX-License-Identifier: Apache-2.0

//! Compare the hierarchical Lean models with the libxls JIT executing PIR's
//! flattened block transition. An explicit trace also checks the sampled
//! outputs, reset and write controls independently of both implementations.
#![cfg(feature = "lean-tests")]

use std::{collections::BTreeMap, fs, time::Instant};

use anyhow::{Context, Error, Result};
use xlsynth::{IrFunctionJit, IrPackage};
use xlsynth_lean::{BlockCycleResult, LeanEvaluator, block};
use xlsynth_pir::{
    IrValue,
    block_inline::{extract_modeled_block_hierarchy, hierarchy_registers},
    block_transition::lower_block_transition,
    call_graph::package_with_reachable_callees,
    ir::{Block, Package},
    ir_parser::Parser,
    libxls_bridge::{value_from_libxls, value_to_libxls},
};

#[path = "common/block_project.rs"]
mod block_project;

const PAIR: &str = include_str!("fixtures/hierarchy/Pair.ir");

/// Each execution carries its own register values. The JIT exposes assertion
/// messages even on a failing edge, so we can compare subsequent edges too.
fn compare_trace(
    evaluator: &LeanEvaluator,
    package: &Package,
    graph: &Block,
    initial: &[IrValue],
    inputs: &[Vec<IrValue>],
    check: impl Fn(usize, &BlockCycleResult, &[String]),
) -> Result<()> {
    let transition = lower_block_transition(package, &graph.name).map_err(Error::msg)?;
    // Lean lists local registers first, then each child subtree in declaration
    // order. Check that the JIT's flat state uses those same slots.
    let hierarchy = extract_modeled_block_hierarchy(package, &graph.name).map_err(Error::msg)?;
    let registers = hierarchy_registers(&hierarchy).map_err(Error::msg)?;
    assert_eq!(transition.registers.len(), registers.len());
    for (flat, local) in transition.registers.iter().zip(&registers) {
        assert_eq!((&flat.name, &flat.ty), (&local.name, &local.ty));
    }
    let function = &transition.function;
    let reference = package_with_reachable_callees(package, function).map_err(Error::msg)?;
    let xls = IrPackage::parse_ir(&reference.to_string(), None)?;
    let jit = IrFunctionJit::new(&xls.get_function(&function.name)?)?;
    let mut state = initial.to_vec();
    let trace = evaluator.eval_block_trace(package, graph, initial, inputs)?;
    assert_eq!(trace.len(), inputs.len());
    for (edge, (input, got)) in inputs.iter().zip(&trace).enumerate() {
        let args = input
            .iter()
            .chain(&state)
            .map(value_to_libxls)
            .collect::<Result<Vec<_>, _>>()?;
        let mut run = jit.run(&args)?;
        let result = value_from_libxls(&run.value, &function.ret_ty)?;
        let (outputs, next_state) = result.as_elements()?.split_at(transition.outputs.len());
        assert_eq!(got.outputs, outputs, "{} edge {edge} outputs", graph.name);
        assert_eq!(
            got.next_state, next_state,
            "{} edge {edge} registers",
            graph.name
        );
        run.assert_messages.sort();
        check(edge, got, &run.assert_messages);
        state.clone_from_slice(next_state);
    }
    Ok(())
}

fn evaluator() -> Result<LeanEvaluator> {
    let lean =
        std::env::var_os("XLSYNTH_LEAN").context("set XLSYNTH_LEAN to the Lean executable")?;
    Ok(LeanEvaluator::new(lean)?)
}

// Unequal initial values make sibling state sharing and a sequential swap
// observable. The monitors are sampled even on disabled and reset edges.
#[test]
fn reset_enable_and_unused_descendants_follow_their_own_wires() -> Result<()> {
    let package = Parser::new(PAIR).parse_and_validate_package()?;
    let graph = package.get_top_block().unwrap();
    let word = |n| IrValue::make_ubits(4, n).unwrap();
    let initial = [15, 4, 7, 9].map(word);
    // rst_n, west_en, east_en, count
    let inputs = [
        [1, 1, 1, 0], // Swap.
        [1, 1, 0, 0], // East holds while west copies it.
        [1, 1, 0, 1], // West increments and wraps to zero.
        [1, 1, 1, 1], // East captures zero.
        [1, 1, 1, 0], // Swap zero back to west.
        [1, 1, 0, 1],
        [1, 1, 0, 1],
        [1, 1, 0, 1],
        [0, 1, 0, 1], // Reset overrides both a write and a hold.
        [1, 0, 0, 0], // Observe the reset values and unreset monitors.
    ]
    .map(|pins| pins.map(|x| IrValue::bool(x != 0)).to_vec());
    // Old west/east outputs and new west, west.monitor, east, east.monitor.
    let expected = [
        ([15, 7], [7, 15, 15, 7]),
        ([7, 15], [15, 7, 15, 15]),
        ([15, 15], [0, 15, 15, 15]),
        ([0, 15], [1, 0, 0, 15]),
        ([1, 0], [0, 1, 1, 0]),
        ([0, 1], [1, 0, 1, 1]),
        ([1, 1], [2, 1, 1, 1]),
        ([2, 1], [3, 2, 1, 1]),
        ([3, 1], [2, 3, 2, 1]),
        ([2, 2], [2, 2, 2, 2]),
    ];
    assert_eq!(inputs.len(), expected.len());
    compare_trace(
        &evaluator()?,
        &package,
        graph,
        &initial,
        &inputs,
        |edge, got, messages| {
            let (old, new) = expected[edge];
            assert_eq!(got.outputs, old.map(word), "edge {edge}");
            assert_eq!(got.next_state, new.map(word), "edge {edge}");
            let checks = BTreeMap::from([
                (vec!["check".into()], !matches!(edge, 2 | 6 | 9)),
                (
                    vec!["west".into(), "monitor".into(), "assert.6".into()],
                    !matches!(edge, 4 | 6),
                ),
                (
                    vec!["east".into(), "monitor".into(), "assert.6".into()],
                    edge != 5,
                ),
            ]);
            assert_eq!(got.assertions, checks, "edge {edge}");
            // XLS identifies failures by message. The exact Lean sites above
            // also distinguish the two instances of the same monitor.
            let expected_messages: &[&str] = match edge {
                2 | 9 => &["equal cells"],
                4 | 5 => &["zero sample"],
                6 => &["equal cells", "zero sample"],
                _ => &[],
            };
            assert_eq!(messages, expected_messages, "edge {edge}");
        },
    )
}

// Replay the same BX circuits used for independent Lean proofs.
#[test]
fn wired_inverters_swap_and_counter_match_the_xls_jit() -> Result<()> {
    let evaluator = evaluator()?;
    let reg = include_str!("fixtures/hierarchy/Reg.bx");
    let swap = include_str!("fixtures/hierarchy/Swap.bx");
    let counter = include_str!("fixtures/hierarchy/Counter.bx");
    let cases = [
        (
            "Parent",
            include_str!("fixtures/inverters.bx").to_owned(),
            vec![],
            vec![vec![0], vec![1]],
        ),
        (
            "Swap",
            format!("{reg}\n{swap}"),
            vec![0, 1],
            vec![
                // Reset, left enable, right enable.
                vec![0, 1, 1],
                vec![0, 0, 0],
                vec![0, 1, 1],
                vec![0, 1, 0],
            ],
        ),
        (
            "Counter",
            format!("{reg}\n{counter}"),
            vec![1],
            vec![
                // Reset, stop.
                vec![0, 0],
                vec![0, 1],
                vec![0, 0],
                vec![1, 1],
            ],
        ),
    ];
    for (top, source, initial, inputs) in cases {
        let bx = block::compile_bx(
            "design",
            &source,
            xlsynth_bx::empty_package("example"),
            Default::default(),
            &Default::default(),
        )?;
        let graph = block::select_block(bx.package(), Some(top))?;
        let bits = |pins: Vec<i32>| {
            pins.into_iter()
                .map(|x| IrValue::bool(x != 0))
                .collect::<Vec<_>>()
        };
        let initial = bits(initial);
        let inputs = inputs.into_iter().map(bits).collect::<Vec<_>>();
        compare_trace(
            &evaluator,
            bx.package(),
            graph,
            &initial,
            &inputs,
            |edge, got, messages| {
                assert!(messages.is_empty(), "{top} edge {edge}: {messages:?}");
                assert!(
                    got.assertions.values().all(|ok| *ok),
                    "{top} edge {edge}: {:?}",
                    got.assertions
                );
            },
        )?;
    }
    Ok(())
}

// An unused grandchild alone can fail the parent's aggregate condition.
// The parent reset reaches both cells for any combination of enables.
#[test]
fn repeated_cells_share_models_and_retain_every_assertion() -> Result<()> {
    let package = Parser::new(PAIR).parse_and_validate_package()?;
    let models = block::emit_project(&package, package.get_top_block().unwrap())?;
    assert_eq!(models.files.len(), 3); // Pair, Cell and Monitor, despite five instances.
    let bytes: usize = models.files.iter().map(|(_, source)| source.len()).sum();
    let root = tempfile::tempdir()?;
    models.write_shared(root.path())?;
    block_project::compile_project(root.path(), [])?; // Warm up the shared IR support.
    let start = Instant::now();
    block_project::compile_project(
        root.path(),
        models.files.iter().map(|(name, _)| root.path().join(name)),
    )?;
    eprintln!(
        "Pair: {} block models, {bytes} source bytes, {:?} checking models",
        models.files.len(),
        start.elapsed()
    );

    let client = root.path().join("CheckPair.lean");
    fs::write(
        &client,
        r#"import XlsRaw.Pair
open XlsRaw.Pair

def state (prev : BitVec 4) : State :=
  { west := { q := 1, monitor := { prev } },
    east := { q := 0, monitor := { prev := 2 } } }
def pins : Input := { rst_n := 1, west_en := 1, east_en := 1, count := 0 }

example : assertionsHold (state 3) pins := by
  unfold assertionsHold checksHold XlsRaw.Cell.checksHold XlsRaw.Monitor.checksHold
  decide
example : ¬ assertionsHold (state 0) pins := by
  unfold assertionsHold checksHold XlsRaw.Cell.checksHold XlsRaw.Monitor.checksHold
  decide
-- Fail only the east monitor, then only the local inequality check.
example : ¬ assertionsHold { state 3 with east := { q := 0, monitor := { prev := 0 } } } pins := by
  unfold assertionsHold checksHold XlsRaw.Cell.checksHold XlsRaw.Monitor.checksHold
  decide
example : ¬ assertionsHold { state 3 with east := { q := 1, monitor := { prev := 2 } } } pins := by
  unfold assertionsHold checksHold XlsRaw.Cell.checksHold XlsRaw.Monitor.checksHold
  decide
example (q : State) (x : Input) :
    (reset q x).next.west.q = 2 ∧ (reset q x).next.east.q = 2 ∧
    (reset q x).next.west.monitor.prev = q.west.q ∧
    (reset q x).next.east.monitor.prev = q.east.q := ⟨rfl, rfl, rfl, rfl⟩
"#,
    )?;
    block_project::compile_project(root.path(), [client])
}

mod tests {
    use std::fmt::Write;

    use super::{PAIR, Parser, Result, block, block_project, fs};

    /// Independently enabled outputs share a large inline calculation. Many
    /// copies of one output also stress the child and parent tuple projections.
    #[test]
    fn wide_groups_share_the_common_calculation() -> Result<()> {
        let mut ir = String::from("package shared\nblock Logic(x: bits[1], en: bits[1]");
        for i in 0..34 {
            write!(ir, ", p{i}: bits[1]")?;
        }
        ir.push_str(
            ") {\n x: bits[1] = input_port(name=x, id=1)\n en: bits[1] = input_port(name=en, id=2)\n",
        );
        let mut last = "x".to_owned();
        for i in 0..176 {
            let next = format!("v{i}");
            writeln!(ir, "  {next}: bits[1] = not({last}, id={})", 3 + i)?;
            last = next;
        }
        writeln!(ir, " gated: bits[1] = and({last}, en, id=179)")?;
        for i in 0..34 {
            let value = if i == 33 { "gated" } else { &last };
            writeln!(
                ir,
                "  p{i}: () = output_port({value}, name=p{i}, id={})",
                180 + i
            )?;
        }
        ir.push_str(
            r#"}
top block Top(a: bits[1], y: bits[1]) {
  instantiation stage(block=Logic, kind=block)
  a: bits[1] = input_port(name=a, id=301)
  x: () = instantiation_input(a, instantiation=stage, port_name=x, id=302)
  last: bits[1] = instantiation_output(instantiation=stage, port_name=p32, id=303)
  enable: () = instantiation_input(last, instantiation=stage, port_name=en, id=304)
  result: bits[1] = instantiation_output(instantiation=stage, port_name=p33, id=305)
  y: () = output_port(result, name=y, id=306)
"#,
        );
        // PIR requires a wire even for each unused output port.
        for i in 0..32 {
            writeln!(
                ir,
                "  unused{i}: bits[1] = instantiation_output(instantiation=stage, port_name=p{i}, id={})",
                307 + i
            )?;
        }
        ir.push('}');
        let package = Parser::new(&ir).parse_and_validate_package()?;
        let models = block::emit_project(&package, package.get_top_block().unwrap())?;
        let logic = &models.files[0].1;
        // Count a representative internal wire in the full and early
        // evaluations.
        assert_eq!(logic.matches("let xls_node_17 :").count(), 2);
        for (_, model) in &models.files {
            assert!(!model.contains(&".2".repeat(16)));
        }
        let dir = tempfile::tempdir()?;
        let client = dir.path().join("Check.lean");
        fs::write(
            &client,
            r#"import XlsRaw.Top
open XlsRaw.Top
example (q : State) (x : Input) :
    (Instances.stage.input q x).en = (Instances.stage.output q x).p32 := rfl
"#,
        )?;
        block_project::compile_shared(dir.path(), &models, &client)
    }

    /// Old child state and actual instance wires must survive physical cuts.
    #[test]
    fn connected_wires_survive_segmented_evaluation() -> Result<()> {
        let mut gates = String::new();
        let mut wire = "a".to_owned();
        for i in 0..176 {
            let next = format!("g{i}");
            writeln!(gates, "  {next}: bits[4] = not({wire}, id={})", 40 + i)?;
            wire = next;
        }
        let source = PAIR.replace(
            "  left: () = output_port(a,",
            &format!("{gates}  left: () = output_port({wire},"),
        );
        let package = Parser::new(&source).parse_and_validate_package()?;
        let models = block::emit_project(&package, package.get_top_block().unwrap())?;
        let model = &models.files.last().unwrap().1;
        assert!(model.contains("def xls_segment_"));
        assert!(model.contains("namespace Cone"));
        let root = tempfile::tempdir()?;
        let client = root.path().join("CheckWires.lean");
        fs::write(
            &client,
            r#"import XlsRaw.Pair
open XlsRaw.Pair
example (q : State) (x : Input) : (Instances.east.input q x).d =
    (Instances.west.output q x).out := rfl
"#,
        )?;
        block_project::compile_shared(root.path(), &models, &client)
    }
}
