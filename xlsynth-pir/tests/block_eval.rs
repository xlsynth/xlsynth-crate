// SPDX-License-Identifier: Apache-2.0

//! Exercise prepared synchronous blocks through their public interfaces,
//! including the original node identities visible to observers.

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write;

use xlsynth_pir::IrValue;
use xlsynth_pir::block_cycles::eliminate_false_block_cycles;
use xlsynth_pir::block_eval::{
    BlockEvalError, BlockEvalPlan, BlockEvaluator, RegisterInit, test_fixtures,
};
use xlsynth_pir::block_inline::{
    HierarchySchedule, extract_modeled_block_hierarchy, flatten_block_for_evaluation,
    flatten_block_hierarchy, inline_all_blocks_in_package, inline_all_blocks_with_scheduling,
};
use xlsynth_pir::block_transition::lower_block_transition;
use xlsynth_pir::ir::{NodePayload, NodeRef};
use xlsynth_pir::ir_eval::{EvalObserver, SelectEvent, SelectKind};
use xlsynth_pir::ir_parser::Parser;

#[test]
fn mixed_reset_is_sampled_on_the_edge_and_writes_read_old_state() {
    let pkg = Parser::new(test_fixtures::MIXED_RESET)
        .parse_and_validate_package()
        .unwrap();
    let evaluator = BlockEvaluator::prepare(&pkg, "pair").unwrap();
    let low = IrValue::make_ubits(1, 0).unwrap();
    let high = IrValue::make_ubits(1, 1).unwrap();
    let zero = IrValue::make_ubits(8, 0).unwrap();
    let reset = IrValue::make_ubits(8, 7).unwrap();
    let a = IrValue::make_ubits(8, 18).unwrap();
    let b = IrValue::make_ubits(8, 42).unwrap();

    let zeros = evaluator.initial_state(RegisterInit::AllZeros).unwrap();
    assert_eq!(zeros.values(), [zero.clone(), zero]);
    let old = evaluator
        .initial_state(RegisterInit::Supplied(vec![a.clone(), b.clone()]))
        .unwrap();

    let swapped = evaluator
        .step(&old, &[high.clone(), high.clone(), high.clone()])
        .unwrap();
    assert_eq!(swapped.outputs, old.values());
    assert_eq!(swapped.next_state.values(), [b.clone(), a.clone()]);

    let held = evaluator
        .step(&old, &[high.clone(), low.clone(), low.clone()])
        .unwrap();
    assert_eq!(held.next_state.values(), old.values());

    // With a disabled and b enabled, reset takes precedence for a and b samples
    // old a.
    let enabled = evaluator
        .step(&old, &[low.clone(), low.clone(), high.clone()])
        .unwrap();
    assert_eq!(enabled.outputs, old.values());
    assert_eq!(enabled.next_state.values(), [reset.clone(), a.clone()]);

    // With reset still asserted, disabling b now holds its last sampled value.
    let held_on_reset = evaluator
        .step(&enabled.next_state, &[low.clone(), high, low])
        .unwrap();
    assert_eq!(held_on_reset.outputs, enabled.next_state.values());
    assert_eq!(held_on_reset.next_state.values(), [reset, a]);
}

#[test]
fn exclusive_writes_reject_overlap_only_when_reset_is_inactive() {
    let source = test_fixtures::EXCLUSIVE_WRITES;
    let pkg = Parser::new(source).parse_and_validate_package().unwrap();
    let eval = BlockEvaluator::prepare(&pkg, "dual").unwrap();
    let start = eval.initial_state(RegisterInit::AllZeros).unwrap();
    let mut inputs = vec![IrValue::make_ubits(1, 1).unwrap(); 3];
    let reset = eval.step(&start, &inputs).unwrap();
    assert!(reset.outputs.is_empty());
    assert_eq!(
        reset.next_state.values(),
        [IrValue::make_ubits(8, 9).unwrap()]
    );
    inputs[0] = IrValue::make_ubits(1, 0).unwrap();
    assert!(matches!(
        eval.step(&reset.next_state, &inputs),
        Err(BlockEvalError::ConflictingWrites { register, first: 7, second: 8 }) if register == "r"
    ));
    for (x, y, expected) in [(0, 0, 9), (0, 1, 2), (1, 0, 1)] {
        inputs[1] = IrValue::make_ubits(1, x).unwrap();
        inputs[2] = IrValue::make_ubits(1, y).unwrap();
        let outcome = eval.step(&reset.next_state, &inputs).unwrap();
        assert_eq!(
            outcome.next_state.values(),
            [IrValue::make_ubits(8, expected).unwrap()]
        );
    }
}

#[test]
fn aggregate_state_preserves_width_shape_and_random_seed() {
    let source = test_fixtures::AGGREGATE_STATE;
    let pkg = Parser::new(source).parse_and_validate_package().unwrap();
    let eval = BlockEvaluator::prepare(&pkg, "store").unwrap();
    let zeros = eval.initial_state(RegisterInit::AllZeros).unwrap();
    let zero = IrValue::parse_typed("(bits[129]:0, [bits[3]:0, bits[3]:0], bits[0]:0)").unwrap();
    assert_eq!(zeros.values(), [zero.clone()]);
    let seeded = eval
        .initial_state(RegisterInit::Random { seed: 7 })
        .unwrap();
    let replay = eval
        .initial_state(RegisterInit::Random { seed: 7 })
        .unwrap();
    let other = eval
        .initial_state(RegisterInit::Random { seed: 42 })
        .unwrap();
    assert_eq!(seeded.values(), replay.values());
    assert_ne!(seeded.values(), other.values());
    assert_eq!(seeded.values()[0].type_(), zero.type_());

    assert!(eval.initial_state(RegisterInit::Supplied(vec![])).is_err());
    assert!(
        eval.initial_state(RegisterInit::Supplied(vec![
            IrValue::make_ubits(135, 0).unwrap()
        ]))
        .is_err()
    );
    assert!(eval.step(&seeded, &[]).is_err());
    assert!(
        eval.step(&seeded, &[IrValue::make_ubits(135, 0).unwrap()])
            .is_err()
    );
    let step = eval.step(&seeded, std::slice::from_ref(&zero)).unwrap();
    assert_eq!(step.outputs, seeded.values());
    assert_eq!(step.next_state.values(), [zero]);
}

#[test]
fn sibling_instances_use_independent_state_and_commit_together() {
    let source = test_fixtures::SIBLING_STATE;
    let pkg = Parser::new(source).parse_and_validate_package().unwrap();
    let eval = BlockEvaluator::prepare(&pkg, "pair").unwrap();
    assert_eq!(
        eval.registers()
            .iter()
            .map(|reg| reg.name.as_str())
            .collect::<Vec<_>>(),
        ["left.r", "right.r"]
    );
    let left = IrValue::make_ubits(32, 123).unwrap();
    let right = IrValue::make_ubits(32, 456).unwrap();
    let supplied = eval
        .initial_state(RegisterInit::Supplied(vec![left.clone(), right.clone()]))
        .unwrap();
    let mut observed = Observed::default();
    eval.step_with_instance_observer(&supplied, &[], "right", &mut observed)
        .unwrap();
    // The sibling instances share source IDs. Only the right instance's Q
    // and D (the left instance's Q) should appear in this observer.
    assert_eq!(observed.values[&1].1, left);
    assert_eq!(observed.values[&2].1, right);
    assert!(
        eval.step_with_instance_observer(&supplied, &[], "missing", &mut observed)
            .is_err()
    );
    let independent = BlockEvaluator::prepare(&pkg, "pair").unwrap();
    assert!(independent.step(&supplied, &[]).is_err());
    let seeded = eval
        .initial_state(RegisterInit::Random { seed: 42 })
        .unwrap();
    let replay = independent
        .initial_state(RegisterInit::Random { seed: 42 })
        .unwrap();
    assert_eq!(seeded.values(), replay.values());
    let restored_seed = eval
        .initial_state(RegisterInit::Supplied(replay.values().to_vec()))
        .unwrap();
    assert_eq!(
        eval.step(&seeded, &[]).unwrap().outputs,
        eval.step(&restored_seed, &[]).unwrap().outputs
    );
    let exchanged = eval.step(&supplied, &[]).unwrap();
    assert_eq!(exchanged.outputs, supplied.values());
    assert_eq!(exchanged.next_state.values(), [right, left]);
    let restored = eval.step(&exchanged.next_state, &[]).unwrap();
    assert_eq!(restored.next_state.values(), supplied.values());
}

#[test]
fn external_block_evaluates_its_model_with_local_clock_and_reset_ports() {
    let ir = test_fixtures::MODELED_EXTERNAL;
    let pkg = Parser::new(ir).parse_and_validate_package().unwrap();
    let evaluator = BlockEvaluator::prepare(&pkg, "top").unwrap();
    assert_eq!(evaluator.registers()[0].name, "delay.saved");

    let zero = IrValue::make_ubits(8, 0).unwrap();
    let reset = IrValue::make_ubits(8, 42).unwrap();
    let data = IrValue::make_ubits(8, 19).unwrap();
    let start = evaluator.initial_state(RegisterInit::AllZeros).unwrap();
    let asserted = evaluator
        .step(&start, &[IrValue::bool(false), data.clone()])
        .unwrap();
    assert_eq!(asserted.outputs, [zero]);
    assert_eq!(asserted.next_state.values(), [reset.clone()]);

    let released = evaluator
        .step(&asserted.next_state, &[IrValue::bool(true), data.clone()])
        .unwrap();
    assert_eq!(released.outputs, [reset]);
    assert_eq!(released.next_state.values(), [data]);
}

#[test]
fn reachable_opaque_instance_reports_qualified_path_before_inout_rejection() {
    let ir = test_fixtures::OPAQUE_EXTERNAL;
    let mut package = Parser::new(ir).parse_and_validate_package().unwrap();
    BlockEvaluator::prepare(&package, "independent").unwrap();
    flatten_block_hierarchy(&package, "independent").unwrap();
    lower_block_transition(&package, "independent").unwrap();

    let expected = "opaque external block instance 'wrapper.leaf.black_box' of module 'vendor_io' has no behavioral model";
    let Err(BlockEvalError::Preparation(actual)) = BlockEvaluator::prepare(&package, "wrapper")
    else {
        panic!("expected an opaque instance preparation error");
    };
    assert_eq!(actual, expected);
    assert_eq!(
        flatten_block_hierarchy(&package, "wrapper").unwrap_err(),
        expected
    );
    assert_eq!(
        lower_block_transition(&package, "wrapper").unwrap_err(),
        expected
    );

    package.set_top_block("wrapper").unwrap();
    let before = package.to_string();
    assert_eq!(
        inline_all_blocks_in_package(&mut package).unwrap_err(),
        expected
    );
    assert_eq!(package.to_string(), before);
}

/// Original block node identities reported by a prepared evaluator.
#[derive(Default)]
struct Observed {
    values: BTreeMap<usize, (NodeRef, IrValue)>,
    selections: Vec<SelectEvent>,
}

impl EvalObserver for Observed {
    fn on_node_value(&mut self, node: NodeRef, id: usize, value: &IrValue) {
        assert!(self.values.insert(id, (node, value.clone())).is_none());
    }
    fn on_select(&mut self, event: SelectEvent) {
        self.selections.push(event);
    }
}

#[test]
fn helper_feedback_keeps_unrelated_calls_and_eager_function_events() {
    let ir = r#"package feedback
fn observe(x: bits[1] id=1) -> () {
  ret seen: () = cover(x, label="seen", id=2)
}
fn pair(x: bits[1] id=3, y: bits[1] id=4) -> (bits[1], bits[1]) {
  event: () = invoke(x, to_apply=observe, id=5)
  ret p: (bits[1], bits[1]) = tuple(x, y, id=6)
}
fn wrap(x: bits[1] id=7, y: bits[1] id=8) -> (bits[1], bits[1]) {
  ret result: (bits[1], bits[1]) = invoke(x, y, to_apply=pair, id=9)
}
block leaf(x: bits[1], d: bits[1], q: (bits[1], bits[1])) {
  x: bits[1] = input_port(name=x, id=10)
  d: bits[1] = input_port(name=d, id=11)
  fields: (bits[1], bits[1]) = invoke(x, d, to_apply=wrap, id=12)
  q: () = output_port(fields, name=q, id=14)
}
top block parent(x: bits[1], out: bits[1]) {
  instantiation child(block=leaf, kind=block)
  x: bits[1] = input_port(name=x, id=15)
  input: () = instantiation_input(x, instantiation=child, port_name=x, id=16)
  fields: (bits[1], bits[1]) = instantiation_output(instantiation=child, port_name=q, id=17)
  feedback: bits[1] = tuple_index(fields, index=0, id=13)
  drive: () = instantiation_input(feedback, instantiation=child, port_name=d, id=18)
  other: (bits[1], bits[1]) = invoke(x, feedback, to_apply=wrap, id=19)
  bundle: (bits[1], (bits[1], bits[1])) = tuple(x, other, id=22)
  pair_out: (bits[1], bits[1]) = tuple_index(bundle, index=1, id=23)
  second: bits[1] = tuple_index(pair_out, index=1, id=20)
  out: () = output_port(second, name=out, id=21)
}
"#;
    let package = Parser::new(ir).parse_and_verify_package().unwrap();
    let (plan, retained) =
        BlockEvalPlan::prepare_program(&package, "parent", |_| HashSet::from(["leaf"])).unwrap();
    assert!(retained.is_empty());
    let mut calls: Vec<_> = plan
        .graph()
        .nodes
        .iter()
        .filter_map(|n| n.payload.callee_name())
        .collect();
    calls.sort_unstable();
    assert_eq!(calls, ["observe", "wrap"]);
    // Scheduling the feedback must leave the two unrelated tuple reads
    // intact, even as successive helper bodies are exposed.
    assert_eq!(
        plan.graph()
            .nodes
            .iter()
            .filter(|n| matches!(n.payload, NodePayload::TupleIndex { .. }))
            .count(),
        2
    );

    let eval = BlockEvaluator::prepare(&package, "parent").unwrap();
    let state = eval.initial_state(RegisterInit::AllZeros).unwrap();
    let mut seen = Observed::default();
    let cycle = eval
        .step_with_instance_observer(&state, &[IrValue::bool(true)], "child", &mut seen)
        .unwrap();
    assert_eq!(cycle.outputs, [IrValue::bool(true)]);
    let leaf = package.get_block("leaf").unwrap();
    assert_eq!(leaf.get_node(seen.values[&12].0).text_id, 12);
    assert_eq!(
        seen.values[&12].1,
        IrValue::make_tuple(&[IrValue::bool(true), IrValue::bool(true)])
    );
    assert_eq!(cycle.cover_counts.len(), 1);
    let hit = &cycle.cover_counts[0];
    assert_eq!(
        (hit.site.instance.as_str(), hit.site.node_text_id, hit.count),
        ("", 2, 2)
    );

    // A proof must not silently move a directly observed function event
    // into a block when the evaluator cannot replay that expansion.
    let direct = ir.replace(
        "invoke(x, to_apply=observe, id=5)",
        r#"cover(x, label="direct", id=5)"#,
    );
    let package = Parser::new(&direct).parse_and_verify_package().unwrap();
    assert!(BlockEvaluator::prepare(&package, "parent").is_err());
    assert!(flatten_block_for_evaluation(&package, "parent").is_err());

    let cyclic = ir.replace("tuple_index(fields, index=0", "tuple_index(fields, index=1");
    let package = Parser::new(&cyclic).parse_and_verify_package().unwrap();
    assert!(matches!(
        BlockEvaluator::prepare(&package, "parent"),
        Err(BlockEvalError::Preparation(_))
    ));
    assert!(matches!(
        BlockEvalPlan::prepare_program(&package, "parent", |_| HashSet::from(["leaf"])),
        Err(BlockEvalError::Preparation(_))
    ));
}

#[test]
fn feedback_only_expands_the_helper_that_ignores_its_argument() {
    // All three calls are on the cycle, but only keep_first ignores feedback.
    // Even projecting the first field of pair would still require q.
    let ir = r#"package feedback
fn pair(a: bits[1] id=1, b: bits[1] id=2) -> (bits[1], bits[1]) {
  ret fields: (bits[1], bits[1]) = tuple(a, b, id=3)
}
fn keep_first(data: bits[1] id=4, unused: bits[1] id=5) -> bits[1] {
  ret kept: bits[1] = identity(data, id=6)
}
fn expensive(data: bits[1] id=7) -> bits[1] {
  ret inverted: bits[1] = not(data, id=8)
}
block wire(d: bits[1], q: bits[1]) {
  d: bits[1] = input_port(name=d, id=9)
  q: () = output_port(d, name=q, id=10)
}
top block parent(x: bits[1], out: bits[1]) {
  instantiation w(block=wire, kind=block)
  x: bits[1] = input_port(name=x, id=11)
  q: bits[1] = instantiation_output(instantiation=w, port_name=q, id=12)
  fields: (bits[1], bits[1]) = invoke(q, x, to_apply=pair, id=13)
  feedback: bits[1] = tuple_index(fields, index=0, id=14)
  kept: bits[1] = invoke(x, feedback, to_apply=keep_first, id=15)
  d: bits[1] = invoke(kept, to_apply=expensive, id=16)
  drive: () = instantiation_input(d, instantiation=w, port_name=d, id=17)
  out: () = output_port(feedback, name=out, id=18)
}
"#;
    let package = Parser::new(ir).parse_and_verify_package().unwrap();
    let plan = BlockEvalPlan::prepare(&package, "parent").unwrap();
    let flat = flatten_block_for_evaluation(&package, "parent").unwrap();
    let hierarchical = eliminate_false_block_cycles(package.clone()).unwrap();
    for nodes in [
        &plan.function().nodes,
        &flat.get_top_block().unwrap().nodes,
        &hierarchical.get_top_block().unwrap().nodes,
    ] {
        let mut calls: Vec<_> = nodes
            .iter()
            .filter_map(|n| n.payload.callee_name())
            .collect();
        calls.sort_unstable();
        assert_eq!(calls, ["expensive", "pair"]);
    }

    let eval = BlockEvaluator::prepare(&package, "parent").unwrap();
    let state = eval.initial_state(RegisterInit::AllZeros).unwrap();
    for x in [false, true] {
        let step = eval.step(&state, &[IrValue::bool(x)]).unwrap();
        assert_eq!(step.outputs, [IrValue::bool(!x)]);
    }
}

#[test]
fn feedback_expansion_is_bounded_across_nested_helper_calls() {
    let mut ir = String::from(
        r#"package branching
fn f0(x: bits[1] id=1, y: bits[1] id=2) -> bits[1] {
  ret value: bits[1] = identity(x, id=3)
}
"#,
    );
    // The feedback input is unused at every leaf. Each level can expose
    // twice as many calls on the apparent cycle as the previous level.
    for level in 1..=14 {
        let n = 5 * level;
        writeln!(
            ir,
            r#"fn f{level}(x: bits[1] id={n}, y: bits[1] id={}) -> bits[1] {{
  a: bits[1] = invoke(x, y, to_apply=f{prev}, id={})
  b: bits[1] = invoke(x, y, to_apply=f{prev}, id={})
  ret value: bits[1] = xor(a, b, id={})
}}"#,
            n + 1,
            n + 2,
            n + 3,
            n + 4,
            prev = level - 1
        )
        .unwrap();
    }
    // Each instance requires 65,533 copied nodes. A proof expands the
    // definition once but must account for both copies during replay.
    ir.push_str(
        r#"block wire(d: bits[1], q: bits[1]) {
  d: bits[1] = input_port(name=d, id=110)
  q: () = output_port(d, name=q, id=111)
}
block stage(x: bits[1], out: bits[1]) {
  instantiation w(block=wire, kind=block)
  x: bits[1] = input_port(name=x, id=112)
  q: bits[1] = instantiation_output(instantiation=w, port_name=q, id=113)
  result: bits[1] = invoke(x, q, to_apply=f14, id=114)
  drive: () = instantiation_input(result, instantiation=w, port_name=d, id=115)
  out: () = output_port(q, name=out, id=116)
}
top block parent(x: bits[1], out: bits[1]) {
  instantiation a(block=stage, kind=block)
  instantiation b(block=stage, kind=block)
  x: bits[1] = input_port(name=x, id=117)
  a_in: () = instantiation_input(x, instantiation=a, port_name=x, id=118)
  a_out: bits[1] = instantiation_output(instantiation=a, port_name=out, id=119)
  b_in: () = instantiation_input(a_out, instantiation=b, port_name=x, id=120)
  b_out: bits[1] = instantiation_output(instantiation=b, port_name=out, id=121)
  out: () = output_port(b_out, name=out, id=122)
}"#,
    );
    let package = Parser::new(&ir).parse_and_verify_package().unwrap();
    let Err(BlockEvalError::Preparation(message)) = BlockEvaluator::prepare(&package, "parent")
    else {
        panic!("expected bounded feedback expansion");
    };
    assert_eq!(
        message,
        "cannot schedule block 'parent': feedback helper expansion exceeds 100000 additional nodes"
    );
    assert_eq!(
        flatten_block_for_evaluation(&package, "parent").unwrap_err(),
        "block_inline: compaction failed: feedback helper expansion exceeds 100000 additional nodes"
    );
}

#[test]
fn schedules_nested_selected_fields_while_observing_original_nodes() {
    let template = r#"package feedback
block leaf(control: bits[2], feedback: bits[2], result: bits[2]) {
  control: bits[2] = input_port(name=control, id=1)
  feedback: bits[2] = input_port(name=feedback, id=2)
  one: bits[2] = literal(value=1, id=3)
  two: bits[2] = literal(value=2, id=4)
  three: bits[2] = literal(value=3, id=5)
  a: (bits[2], bits[2]) = tuple(one, feedback, id=6)
  b: (bits[2], bits[2]) = tuple(two, feedback, id=7)
  d: (bits[2], bits[2]) = tuple(three, feedback, id=8)
  aa: ((bits[2], bits[2])) = tuple(a, id=9)
  bb: ((bits[2], bits[2])) = tuple(b, id=10)
  dd: ((bits[2], bits[2])) = tuple(d, id=11)
  choice: ((bits[2], bits[2])) = SELECT(id=12)
  alias: ((bits[2], bits[2])) = identity(choice, id=13)
  pair: (bits[2], bits[2]) = tuple_index(alias, index=0, id=14)
  value: bits[2] = tuple_index(pair, index=0, id=15)
  result: () = output_port(value, name=result, id=16)
}
top block connected(control: bits[2], result: bits[2]) {
  instantiation leaf(block=leaf, kind=block)
  control: bits[2] = input_port(name=control, id=17)
  value: bits[2] = instantiation_output(instantiation=leaf, port_name=result, id=18)
  selector: () = instantiation_input(control, instantiation=leaf, port_name=control, id=19)
  loopback: () = instantiation_input(value, instantiation=leaf, port_name=feedback, id=20)
  result: () = output_port(value, name=result, id=21)
}
"#;
    for (select, expected) in [
        ("sel(control, cases=[aa, bb], default=dd", [1, 2, 3, 3]),
        (
            "priority_sel(control, cases=[aa, bb], default=dd",
            [3, 1, 2, 1],
        ),
        ("one_hot_sel(control, cases=[aa, bb]", [0, 1, 2, 3]),
    ] {
        let source = template.replace("SELECT(", &format!("{select}, "));
        let package = Parser::new(&source).parse_and_verify_package().unwrap();
        let evaluator = BlockEvaluator::prepare(&package, "connected").unwrap();
        let mut flat = extract_modeled_block_hierarchy(&package, "connected").unwrap();
        inline_all_blocks_with_scheduling(&mut flat, HierarchySchedule::TupleFields).unwrap();
        let flat_eval = BlockEvaluator::prepare(&flat, "connected").unwrap();
        let state = evaluator.initial_state(RegisterInit::AllZeros).unwrap();
        let flat_state = flat_eval.initial_state(RegisterInit::AllZeros).unwrap();
        for (control, data) in expected.into_iter().enumerate() {
            let input = [IrValue::make_ubits(2, control as u64).unwrap()];
            let mut seen = Observed::default();
            let cycle = evaluator
                .step_with_instance_observer(&state, &input, "leaf", &mut seen)
                .unwrap();
            let data = IrValue::make_ubits(2, data).unwrap();
            assert_eq!(cycle.outputs, [data.clone()]);
            assert_eq!(
                flat_eval.step(&flat_state, &input).unwrap().outputs,
                cycle.outputs
            );
            // Both members equal data since the second member sees loopback.
            let pair = IrValue::make_tuple(&[data.clone(), data.clone()]);
            assert_eq!(
                seen.values[&12].1,
                IrValue::make_tuple(std::slice::from_ref(&pair))
            );
            assert_eq!(seen.values[&14].1, pair);
            assert_eq!(seen.values[&15].1, data);
            assert!(!seen.selections.is_empty());
            assert!(seen.selections.iter().all(|event| event.node_text_id == 12));
        }

        // Both an independently selected branch and the selector itself can
        // carry real feedback. A default participates just like a named case.
        let cyclic_sources = [
            source.replace("tuple(one, feedback", "tuple(feedback, one"),
            source.replace("instantiation_input(control,", "instantiation_input(value,"),
        ];
        for cyclic in cyclic_sources.into_iter().chain(
            select
                .contains("default")
                .then(|| source.replace("tuple(three, feedback", "tuple(feedback, three")),
        ) {
            let package = Parser::new(&cyclic).parse_and_verify_package().unwrap();
            assert!(matches!(
                BlockEvaluator::prepare(&package, "connected"),
                Err(BlockEvalError::Preparation(error)) if error.contains("cycle detected")
            ));
            assert!(
                flatten_block_hierarchy(&package, "connected")
                    .unwrap_err()
                    .contains("combinational cycle in block 'connected'")
            );
        }
    }
}

#[test]
fn observed_nodes_keep_the_original_ids_and_header_order() {
    let source = test_fixtures::CALLED_FUNCTION;
    let pkg = Parser::new(source).parse_and_validate_package().unwrap();
    let block = pkg.get_top_block().unwrap();
    let eval = BlockEvaluator::prepare(&pkg, &block.name).unwrap();
    let state = eval.initial_state(RegisterInit::AllZeros).unwrap();
    let mut seen = Observed::default();
    let inputs = [
        IrValue::make_ubits(8, 9).unwrap(),
        IrValue::make_ubits(1, 1).unwrap(),
        IrValue::make_ubits(8, 3).unwrap(),
    ];
    let cycle = eval.step_with_observer(&state, &inputs, &mut seen).unwrap();
    let expected_output = IrValue::make_ubits(8, 10).unwrap();
    assert_eq!(cycle.outputs, [expected_output.clone()]);
    let by_id: BTreeMap<_, _> = block
        .node_refs()
        .into_iter()
        .map(|r| (block.get_node(r).text_id, r))
        .collect();
    assert_eq!(seen.values.len(), by_id.len());
    for (id, expected) in [
        (1, inputs[2].clone()),
        (2, inputs[0].clone()),
        (3, inputs[1].clone()),
        (4, expected_output.clone()),
        (5, expected_output),
        (6, IrValue::make_ubits(8, 6).unwrap()),
        (7, IrValue::make_tuple(&[])),
    ] {
        assert_eq!(seen.values.get(&id), Some(&(by_id[&id], expected)));
    }
    assert_eq!(
        seen.selections,
        [SelectEvent {
            node_ref: by_id[&5],
            node_text_id: 5,
            select_kind: SelectKind::CaseIndex,
            selected_index: 1,
        }]
    );
}

#[test]
fn rejects_asynchronous_reset_during_preparation() {
    let source = test_fixtures::MIXED_RESET.replace("asynchronous=false", "asynchronous=true");
    let pkg = Parser::new(&source).parse_and_validate_package().unwrap();
    assert!(BlockEvaluator::prepare(&pkg, "pair").is_err());
}

#[test]
fn out_of_bounds_assumed_child_read_registers_last_element() {
    let source = test_fixtures::CHILD_BOUNDS;
    let pkg = Parser::new(source).parse_and_validate_package().unwrap();
    let eval = BlockEvaluator::prepare(&pkg, "parent").unwrap();
    let state = eval.initial_state(RegisterInit::AllZeros).unwrap();
    let data = IrValue::parse_typed("[bits[8]:11, bits[8]:22]").unwrap();
    let first = eval
        .step(&state, &[data.clone(), IrValue::make_ubits(2, 2).unwrap()])
        .unwrap();
    assert_eq!(first.outputs, [IrValue::make_ubits(8, 0).unwrap()]);
    assert_eq!(
        first.next_state.values(),
        [IrValue::make_ubits(8, 22).unwrap()]
    );
    let second = eval
        .step(
            &first.next_state,
            &[data, IrValue::make_ubits(2, 0).unwrap()],
        )
        .unwrap();
    assert_eq!(second.outputs, [IrValue::make_ubits(8, 22).unwrap()]);
    assert_eq!(
        second.next_state.values(),
        [IrValue::make_ubits(8, 11).unwrap()]
    );
}

#[test]
fn outputless_children_execute_each_cover_and_aggregate_function_calls_once() {
    let source = test_fixtures::CALLED_COVER;
    let pkg = Parser::new(source).parse_package().unwrap();
    let eval = BlockEvaluator::prepare(&pkg, "pair").unwrap();
    let state = eval.initial_state(RegisterInit::AllZeros).unwrap();
    for (a, b) in [(true, true), (false, true), (false, false)] {
        let result = eval
            .step(&state, &[IrValue::bool(a), IrValue::bool(b)])
            .unwrap();
        assert!(result.outputs.is_empty());
        let counts: BTreeMap<_, _> = result
            .cover_counts
            .iter()
            .map(|c| {
                (
                    (
                        c.site.instance.as_str(),
                        c.site.node_text_id,
                        c.label.as_str(),
                    ),
                    c.count,
                )
            })
            .collect();
        assert_eq!(
            counts,
            BTreeMap::from([
                (("", 2, "call"), u64::from(a) + u64::from(b)),
                (("left", 6, "child"), u64::from(a)),
                (("right", 6, "child"), u64::from(b)),
            ])
        );
    }
}
