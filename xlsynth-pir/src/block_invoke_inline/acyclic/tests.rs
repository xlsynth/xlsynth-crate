// SPDX-License-Identifier: Apache-2.0

use super::inline_block_invokes_for_acyclicity;
use crate::IrValue;
use crate::block_eval::{BlockEvaluator, RegisterInit};
use crate::ir::NodePayload;
use crate::ir_parser::Parser;
use crate::ir_utils::callees_in_node_order;

const CALL_FEEDBACK: &str = r#"package calls
fn invert(x: bits[1] id=1) -> bits[1] {
  ret inverted: bits[1] = not(x, id=2)
}
fn pair(x: bits[1] id=3, y: bits[1] id=4) -> (bits[1], bits[1]) {
  first: bits[1] = invoke(x, to_apply=invert, id=5)
  ret result: (bits[1], bits[1]) = tuple(first, y, id=6)
}
block wire(d: bits[1], q: bits[1]) {
  d: bits[1] = input_port(name=d, id=7)
  q: () = output_port(d, name=q, id=8)
}
top block parent(x: bits[1], out: bits[1]) {
  instantiation w(block=wire, kind=block)
  x: bits[1] = input_port(name=x, id=9)
  feedback: bits[1] = instantiation_output(instantiation=w, port_name=q, id=10)
  a: (bits[1], bits[1]) = invoke(x, feedback, to_apply=pair, id=11)
  drive: bits[1] = tuple_index(a, index=0, id=12)
  connect: () = instantiation_input(drive, instantiation=w, port_name=d, id=13)
  b: (bits[1], bits[1]) = invoke(feedback, x, to_apply=pair, id=14)
  result: bits[1] = tuple_index(b, index=0, id=15)
  out: () = output_port(result, name=out, id=16)
}
"#;

#[test]
fn leaves_acyclic_calls_and_tuple_reads_unchanged() {
    let source = CALL_FEEDBACK.replace("invoke(x, feedback,", "invoke(x, x,");
    let package = Parser::new(&source).parse_and_verify_package().unwrap();
    let before = package.to_string();
    let after = inline_block_invokes_for_acyclicity(package).unwrap();
    assert_eq!(after.to_string(), before);
}

#[test]
fn preserves_sibling_call_and_nested_call_outside_feedback() {
    let package = Parser::new(CALL_FEEDBACK)
        .parse_and_verify_package()
        .unwrap();
    let after = inline_block_invokes_for_acyclicity(package).unwrap();
    // Only the first pair call is on the cycle. Its nested invert uses x alone.
    let mut calls: Vec<_> = callees_in_node_order(after.get_top_block().unwrap()).collect();
    calls.sort_unstable();
    assert_eq!(calls, ["invert", "pair"]);

    let evaluator = BlockEvaluator::prepare(&after, "parent").unwrap();
    let state = evaluator.initial_state(RegisterInit::AllZeros).unwrap();
    for x in [IrValue::bool(false), IrValue::bool(true)] {
        let step = evaluator.step(&state, std::slice::from_ref(&x)).unwrap();
        assert_eq!(step.outputs, [x]);
    }
}

const TUPLE_FEEDBACK: &str = r#"package tuples
block child(d: bits[1], q: bits[1]) {
  d: bits[1] = input_port(name=d, id=1)
  one: bits[1] = literal(value=1, id=2)
  pair: (bits[1], bits[1]) = tuple(one, d, id=3)
  value: bits[1] = tuple_index(pair, index=0, id=4)
  q: () = output_port(value, name=q, id=5)
}
top block parent(out: bits[1]) {
  instantiation c(block=child, kind=block)
  feedback: bits[1] = instantiation_output(instantiation=c, port_name=q, id=6)
  connect: () = instantiation_input(feedback, instantiation=c, port_name=d, id=7)
  out: () = output_port(feedback, name=out, id=8)
}
"#;

#[test]
fn projects_field_in_child_when_feedback_is_in_parent() {
    let package = Parser::new(TUPLE_FEEDBACK)
        .parse_and_verify_package()
        .unwrap();
    let after = inline_block_invokes_for_acyclicity(package).unwrap();
    let child = after.get_block("child").unwrap();
    assert!(
        !child
            .nodes
            .iter()
            .any(|node| matches!(node.payload, NodePayload::TupleIndex { .. }))
    );
}

#[test]
fn rejects_feedback_through_the_selected_field() {
    let source = TUPLE_FEEDBACK.replace("index=0", "index=1");
    let package = Parser::new(&source).parse_package().unwrap();
    let error = inline_block_invokes_for_acyclicity(package).unwrap_err();
    assert!(error.contains("cycle"), "{error}");
}

#[test]
fn exposes_ignored_argument_before_inlining_other_calls_on_the_cycle() {
    // Both invocations are on the whole-node cycle. Only keep_first creates
    // a false dependency. The pair's selected field really needs feedback.
    let source = CALL_FEEDBACK
        .replace(
            "block wire(",
            r#"fn keep_first(data: bits[1] id=17, unused: bits[1] id=18) -> bits[1] {
  ret kept: bits[1] = identity(data, id=19)
}
block wire("#,
        )
        .replace(
            "invoke(x, feedback, to_apply=pair",
            "invoke(feedback, x, to_apply=pair",
        )
        .replace(
            "connect: () = instantiation_input(drive,",
            r#"pass: bits[1] = invoke(x, drive, to_apply=keep_first, id=20)
  connect: () = instantiation_input(pass,"#,
        );
    let package = Parser::new(&source).parse_and_verify_package().unwrap();
    let after = inline_block_invokes_for_acyclicity(package).unwrap();
    let calls: Vec<_> = callees_in_node_order(after.get_top_block().unwrap()).collect();
    assert_eq!(calls, ["pair", "pair"]);
}
