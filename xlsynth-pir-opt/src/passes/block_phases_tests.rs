// SPDX-License-Identifier: Apache-2.0

use super::{BlockPhaseInput, split_block_phases};
use xlsynth_pir::block_eval::{BlockEvalGraph, BlockEvalPlan};
use xlsynth_pir::ir::{Binop, NodePayload as P, Unop};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::ir_utils::{operands, verify_no_cycle};

#[test]
fn split_retains_one_shared_producer_per_phase() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package split
top block dut(clk: clock, x: bits[8], y: bits[8], z: bits[8], shared: bits[8], extra: bits[8]) {
  reg a(bits[8])
  reg b(bits[8])
  x: bits[8] = input_port(name=x, id=1)
  y: bits[8] = input_port(name=y, id=2)
  z: bits[8] = input_port(name=z, id=3)
  old_a: bits[8] = register_read(register=a, id=4)
  old_b: bits[8] = register_read(register=b, id=5)
  s: bits[8] = add(x, y, id=6)
  inv: bits[8] = not(s, id=7)
  d: bits[8] = umul(s, z, id=8)
  e: bits[8] = sub(s, old_b, id=9)
  wa: () = register_write(d, register=a, id=10)
  wb: () = register_write(e, register=b, id=11)
  shared: () = output_port(s, name=shared, id=12)
  extra: () = output_port(inv, name=extra, id=13)
}"#;
    let package = Parser::new(ir).parse_and_validate_package()?;
    let plan = BlockEvalPlan::<BlockEvalGraph>::prepare_graph(&package, "dut")?;
    let mut graph = plan.graph().clone();
    let next = graph.results.split_off(2);
    let inputs = [BlockPhaseInput {
        graph: &graph,
        next: &next,
    }];
    let phases = split_block_phases(&package, &inputs, 2)?;
    let settle = &phases.settle[&graph.name];
    let commit = &phases.commit[&graph.name];
    assert_eq!(settle.slots, [Some(0), Some(1)]);
    assert!(settle.next.is_empty());
    assert!(commit.graph.results.is_empty());
    assert_eq!(commit.next.len(), 2);
    for phase in [settle, commit] {
        verify_no_cycle(&phase.graph)?;
        assert_eq!(phase.graph.params.len(), graph.params.len());
        assert_eq!(
            phase
                .graph
                .nodes
                .iter()
                .filter(|n| matches!(n.payload, P::Binop(Binop::Add, ..)))
                .count(),
            1
        );
    }
    assert!(
        settle
            .graph
            .nodes
            .iter()
            .all(|n| !matches!(n.payload, P::Binop(Binop::Umul | Binop::Sub, ..)))
    );
    assert!(
        commit
            .graph
            .nodes
            .iter()
            .all(|n| !matches!(n.payload, P::Unop(Unop::Not, _)))
    );
    let shared = settle.graph.get_node(settle.graph.results[0]);
    for &r in &commit.next {
        let deps = operands(&commit.graph.get_node(r).payload);
        assert_eq!(commit.graph.get_node(deps[0]).text_id, shared.text_id);
    }
    assert!(split_block_phases(&package, &inputs, 3).is_err());
    Ok(())
}

#[test]
fn output_only_effectful_call_is_silent_on_settle_and_live_on_commit()
-> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package split
fn trace_it(x: bits[1] id=1) -> bits[1] {
  t: token = after_all(id=2)
  tr: token = trace(t, x, format="x={}", data_operands=[x], verbosity=0, id=3)
  ret out: bits[1] = not(x, id=4)
}
fn wrapper(x: bits[1] id=5) -> bits[1] {
  ret r: bits[1] = invoke(x, to_apply=trace_it, id=6)
}
top block dut(x: bits[1], y: bits[1]) {
  x: bits[1] = input_port(name=x, id=7)
  a: bits[1] = invoke(x, to_apply=wrapper, id=8)
  y: () = output_port(a, name=y, id=9)
}"#;
    let package = Parser::new(ir).parse_and_validate_package()?;
    let plan = BlockEvalPlan::<BlockEvalGraph>::prepare_graph(&package, "dut")?;
    let graph = plan.graph();
    let inputs = [BlockPhaseInput { graph, next: &[] }];
    let phases = split_block_phases(&package, &inputs, 1)?;
    for phase in [&phases.settle[&graph.name], &phases.commit[&graph.name]] {
        assert_eq!(
            phase
                .graph
                .nodes
                .iter()
                .filter(|n| n.payload.callee_name() == Some("wrapper"))
                .count(),
            1
        );
    }
    assert!(
        phases
            .settle_callees
            .get_fn("trace_it")
            .unwrap()
            .nodes
            .iter()
            .all(|n| !n.payload.is_side_effecting())
    );
    assert!(
        package
            .get_fn("trace_it")
            .unwrap()
            .nodes
            .iter()
            .any(|n| n.payload.is_side_effecting())
    );
    Ok(())
}
