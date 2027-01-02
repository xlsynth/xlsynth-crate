// SPDX-License-Identifier: Apache-2.0

#[path = "common/block_equiv.rs"]
mod block_equiv;

use std::fmt::Write;

use rand::{RngCore, SeedableRng, rngs::StdRng};
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{
    BlockEvalError, BlockEvaluator, BlockValueKind, RegisterInit, test_fixtures,
};
use xlsynth_pir::ir::NodeRef;
use xlsynth_pir::ir_eval::{EvalObserver, SelectEvent};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir_compiler::ExecutionOptions;
use xlsynth_pir_compiler::block::{CompiledBlock, CompiledBlockError};

/// Directed sequences can end with malformed drives or a failing assertion.
fn compare_clocks(source: &str, top: &str, init: RegisterInit, clocks: &[Vec<IrValue>]) {
    let package = Parser::new(source).parse_package().unwrap();
    block_equiv::compare_block(&package, top, init, clocks, |error| {
        matches!(
            error,
            BlockEvalError::ValueCount {
                kind: BlockValueKind::Input,
                ..
            } | BlockEvalError::ValueType {
                kind: BlockValueKind::Input,
                ..
            } | BlockEvalError::Runtime(_)
        )
    });
}

#[test]
fn random_blocks_match_interpreter_across_ticks() {
    let mut rng = StdRng::seed_from_u64(0);
    let mut data = [0; 8192];
    for _ in 0..32 {
        rng.fill_bytes(&mut data);
        block_equiv::compare_random_block(&data);
    }
}

#[test]
fn edge_sampling_reset_and_enable() {
    let supplied = RegisterInit::Supplied(vec![
        IrValue::make_ubits(8, 18).unwrap(),
        IrValue::make_ubits(8, 42).unwrap(),
    ]);
    let clocks: Vec<_> = [
        [true, true, true],
        [true, false, false],
        [false, false, true],
        [false, true, false],
    ]
    .map(|bits| bits.map(IrValue::bool).to_vec())
    .into();
    compare_clocks(test_fixtures::MIXED_RESET, "pair", supplied, &clocks);
}

#[test]
fn jit_rejects_multiple_writers_even_with_exclusive_enables()
-> Result<(), Box<dyn std::error::Error>> {
    let package = Parser::new(test_fixtures::EXCLUSIVE_WRITES).parse_and_validate_package()?;
    block_equiv::check_multiple_writers(&package, "dual", "r");
    let oracle = BlockEvaluator::prepare(&package, "dual")?;
    let mut state = oracle.initial_state(RegisterInit::AllZeros)?;
    for (drives, expected) in [
        ([true, true, true], 9),
        ([false, false, false], 9),
        ([false, true, false], 1),
        ([false, false, true], 2),
    ] {
        state = oracle.step(&state, &drives.map(IrValue::bool))?.next_state;
        assert_eq!(state.values(), &[IrValue::make_ubits(8, expected)?]);
    }
    assert_eq!(
        oracle
            .step(&state, &[false, true, true].map(IrValue::bool))
            .unwrap_err(),
        BlockEvalError::ConflictingWrites {
            register: "r".into(),
            first: 7,
            second: 8
        }
    );

    let source = r#"package writes
block cell(clk: clock, en: bits[1]) {
  reg stored(bits[1])
  en: bits[1] = input_port(name=en, id=1)
  other: bits[1] = not(en, id=2)
  q: bits[1] = register_read(register=stored, id=3)
  first: () = register_write(en, register=stored, load_enable=en, id=4)
  second: () = register_write(q, register=stored, load_enable=other, id=5)
}
top block outer(clk: clock, enable: bits[1]) {
  instantiation nested(block=cell, kind=block)
  enable: bits[1] = input_port(name=enable, id=6)
  drive: () = instantiation_input(enable, instantiation=nested, port_name=en, id=7)
}
block unrelated(clk: clock) {
}"#;
    let package = Parser::new(source).parse_and_validate_package()?;
    BlockEvaluator::prepare(&package, "outer")?;
    block_equiv::check_multiple_writers(&package, "outer", "nested.stored");
    block_equiv::compare_block(
        &package,
        "unrelated",
        RegisterInit::AllZeros,
        &[vec![]],
        |_| false,
    );
    Ok(())
}

#[test]
fn aggregate_registers_and_invalid_inputs() {
    let value = IrValue::parse_typed(
        "(bits[129]:0x100000000000000000000000000000001, [bits[3]:5, bits[3]:2], bits[0]:0)",
    )
    .unwrap();
    for invalid in [vec![], vec![IrValue::bool(true)]] {
        compare_clocks(
            test_fixtures::AGGREGATE_STATE,
            "store",
            RegisterInit::Random { seed: 42 },
            &[vec![value.clone()], vec![value.clone()], invalid],
        );
    }
}

#[test]
fn token_ports_and_register() {
    let source = r#"package token_state
top block pipeline(clk: clock, d: token, out: token) {
  reg saved(token)
  d: token = input_port(name=d, id=1)
  q: token = register_read(register=saved, id=2)
  w: () = register_write(d, register=saved, id=3)
  out: () = output_port(q, name=out, id=4)
}"#;
    compare_clocks(
        source,
        "pipeline",
        RegisterInit::AllZeros,
        &[
            vec![IrValue::make_token()],
            vec![IrValue::make_token()],
            vec![IrValue::bool(false)],
        ],
    );
}

#[test]
fn native_layout_at_width_boundaries_and_empty_tuple() {
    let ty = "(bits[0], bits[1], bits[63], bits[64], bits[65], ())";
    let source = format!(
        r#"package widths
top block pipeline(clk: clock, d: {ty}, out: {ty}) {{
  reg a({ty})
  reg b({ty})
  d: {ty} = input_port(name=d, id=1)
  qa: {ty} = register_read(register=a, id=2)
  qb: {ty} = register_read(register=b, id=3)
  wa: () = register_write(d, register=a, id=4)
  wb: () = register_write(qa, register=b, id=5)
  out: () = output_port(qb, name=out, id=6)
}}"#
    );
    let value = IrValue::parse_typed("(bits[0]:0, bits[1]:1, bits[63]:0x421234567890abcd, bits[64]:0x8123456789abcdef, bits[65]:0x18023456789abcdef, ())").unwrap();
    compare_clocks(
        &source,
        "pipeline",
        RegisterInit::Random { seed: 19 },
        &vec![vec![value]; 3],
    );
}

#[test]
fn shared_children_and_behavioral_externals() {
    compare_clocks(
        test_fixtures::SIBLING_STATE,
        "pair",
        RegisterInit::Random { seed: 7 },
        &[vec![], vec![], vec![]],
    );
    let data = IrValue::make_ubits(8, 19).unwrap();
    compare_clocks(
        test_fixtures::MODELED_EXTERNAL,
        "top",
        RegisterInit::AllZeros,
        &[
            vec![IrValue::bool(false), data.clone()],
            vec![IrValue::bool(true), data],
            vec![],
        ],
    );
}

#[test]
fn stateless_function_call_uses_header_port_order() {
    let a = IrValue::make_ubits(8, 3).unwrap();
    let b = IrValue::make_ubits(8, 9).unwrap();
    let clocks = [false, true].map(|s| vec![b.clone(), IrValue::bool(s), a.clone()]);
    compare_clocks(
        test_fixtures::CALLED_FUNCTION,
        "observed",
        RegisterInit::AllZeros,
        &clocks,
    );
}

#[test]
fn child_index_clamps_even_with_assumed_in_bounds() {
    let data = IrValue::parse_typed("[bits[8]:11, bits[8]:22]").unwrap();
    let clocks =
        [1, 2, 0, 3, 1].map(|index| vec![data.clone(), IrValue::make_ubits(2, index).unwrap()]);
    compare_clocks(
        test_fixtures::CHILD_BOUNDS,
        "parent",
        RegisterInit::AllZeros,
        &clocks,
    );
}

// Node IDs interleave between the leaf's two cover sites and the ordinary
// callee's cover site. Both siblings execute the same ordinary function.
const CHILD_EVENTS: &str = r#"package events
fn helper(x: bits[1] id=21) -> bits[1] {
  inner: () = cover(x, label="call", id=22)
  ret result: bits[1] = identity(x, id=23)
}
block leaf(x: bits[1]) {
  x: bits[1] = input_port(name=x, id=31)
  first: () = cover(x, label="before", id=37)
  t: token = after_all(id=33)
  called: bits[1] = invoke(x, to_apply=helper, id=34)
  checked: token = assert(t, called, message="missing pulse", label="pulse", id=35)
  tr: token = trace(checked, called, format="pulse={}", data_operands=[x], verbosity=1, id=36)
  last: token = trace(tr, called, format="done", data_operands=[], verbosity=1, id=38)
  missing: bits[1] = not(called, id=39)
  missed: () = cover(missing, label="missing", id=47)
  second: () = cover(called, label="after", id=32)
}
top block pair(clk: clock, a: bits[1], b: bits[1], q: bits[1]) {
  reg saved(bits[1])
  instantiation left(block=leaf, kind=block)
  instantiation right(block=leaf, kind=block)
  a: bits[1] = input_port(name=a, id=40)
  b: bits[1] = input_port(name=b, id=41)
  l: () = instantiation_input(a, instantiation=left, port_name=x, id=42)
  r: () = instantiation_input(b, instantiation=right, port_name=x, id=43)
  old: bits[1] = register_read(register=saved, id=44)
  write: () = register_write(a, register=saved, id=45)
  q: () = output_port(old, name=q, id=46)
}"#;

#[test]
fn diagnostics_from_children_and_calls_clear_each_cycle() {
    let clocks = [
        [true, true],
        [false, true],
        [false, false],
        [true, false],
        [true, true],
    ]
    .map(|bits| bits.map(IrValue::bool).to_vec());
    // Each failing edge needs a fresh continuation. Check all three
    // combinations of failing siblings after a successful edge.
    for failure in &clocks[1..4] {
        compare_clocks(
            CHILD_EVENTS,
            "pair",
            RegisterInit::AllZeros,
            &[clocks[0].clone(), failure.clone()],
        );
    }
    compare_clocks(
        test_fixtures::CALLED_COVER,
        "pair",
        RegisterInit::AllZeros,
        &clocks,
    );
}

/// Only one child emits traces. Their token chain fixes the order even
/// when the independent sibling fails and its assertion is masked.
#[test]
fn outputless_children_preserve_token_order_and_shared_function_counts() {
    let package = Parser::new(CHILD_EVENTS).parse_package().unwrap();
    let compiled = CompiledBlock::compile(&package, "pair").unwrap();
    let mut sim = compiled.new_continuation(RegisterInit::AllZeros).unwrap();
    let inputs = [IrValue::bool(true), IrValue::bool(false)];
    for _ in 0..2 {
        let events = sim.tick_without_assertions(&inputs).unwrap();
        assert!(matches!(&events.trace_messages[..], [first, last]
            if first.message == "pulse=1" && last.message == "done"));
    }
    let CompiledBlockError::Evaluation(BlockEvalError::Runtime(failure)) =
        sim.tick(&inputs).unwrap_err()
    else {
        panic!("expected the right child to fail")
    };
    assert!(matches!(&failure.assertion_failures[..], [a] if a.label == "right.pulse"));
    let mut sim = compiled.new_continuation(RegisterInit::AllZeros).unwrap();
    sim.settle(&[IrValue::bool(true), IrValue::bool(true)])
        .unwrap();
    let events = sim.commit().unwrap();
    let calls: Vec<_> = events
        .cover_counts
        .iter()
        .filter(|c| c.site.node_text_id == 22)
        .collect();
    assert!(matches!(&calls[..], [hit] if hit.site.instance.is_empty() && hit.count == 2));
    assert_eq!(events.trace_messages.len(), 4);
}

/// The shared function cover needs the execution context. Only the
/// version with a block-local cover needs a per-instance event base.
#[test]
fn shared_loop_events_in_outputless_children() -> Result<(), Box<dyn std::error::Error>> {
    for local in ["", r#"hit: () = cover(observed, label="local", id=17)"#] {
        let source = format!(
            r#"package loops
fn tap(x: bits[1] id=1) -> bits[1] {{
  hit: () = cover(x, label="shared", id=2)
  ret result: bits[1] = identity(x, id=3)
}}
fn visit(i: bits[2] id=4, v: bits[1] id=5) -> bits[1] {{
  ret result: bits[1] = invoke(v, to_apply=tap, id=6)
}}
top block worker(x: bits[1]) {{
  x: bits[1] = input_port(name=x, id=7)
  data: bits[1][2] = array(x, x, id=8)
  mapped: bits[1][2] = map(data, to_apply=tap, id=9)
  other: bits[1] = not(x, id=10)
  a: bits[1] = array_index(mapped, indices=[x], id=11)
  b: bits[1] = array_index(mapped, indices=[other], id=12)
  both: bits[1] = and(a, b, id=13)
  carry: bits[1] = counted_for(both, trip_count=2, stride=1, body=visit, id=14)
  value: bits[1] = invoke(carry, to_apply=tap, id=15)
  observed: bits[1] = invoke(value, to_apply=tap, id=16)
  {local}
}}"#
        );
        let mut package = Parser::new(&source)
            .parse_package()
            .map_err(|e| e.to_string())?;
        block_equiv::replicate_block(&mut package)?;
        let clocks = [[true, false], [false, true], [true, true]]
            .map(|bits| bits.map(IrValue::bool).to_vec());
        block_equiv::compare_block(&package, "parent", RegisterInit::AllZeros, &clocks, |_| {
            false
        });
    }
    Ok(())
}

#[test]
fn disabling_observations_keeps_assertions() {
    let package = Parser::new(CHILD_EVENTS).parse_package().unwrap();
    let compiled = CompiledBlock::compile(&package, "pair").unwrap();
    let state = compiled.initial_state(RegisterInit::AllZeros).unwrap();
    let error = compiled
        .step_with_options(
            &state,
            &[IrValue::bool(false), IrValue::bool(true)],
            ExecutionOptions::NO_EVENTS,
        )
        .unwrap_err();
    let CompiledBlockError::Evaluation(BlockEvalError::Runtime(failed)) = error else {
        panic!("expected an assertion failure");
    };
    assert_eq!(failed.assertion_failures.len(), 1);
    assert!(failed.trace_messages.is_empty());
    assert!(failed.cover_counts.is_empty());
    let retry = compiled
        .step_with_options(
            &state,
            &[IrValue::bool(true), IrValue::bool(true)],
            ExecutionOptions::NO_EVENTS,
        )
        .unwrap();
    assert_eq!(retry.outputs, [IrValue::bool(false)]);
    assert!(retry.cover_counts.is_empty());
}

#[test]
fn snapshots_cross_interpreter_and_compilation_boundaries() -> Result<(), Box<dyn std::error::Error>>
{
    let package = Parser::new(test_fixtures::MIXED_RESET).parse_and_validate_package()?;
    let compiled = CompiledBlock::compile(&package, "pair")?;
    let other = CompiledBlock::compile(&package, "pair")?;
    let interpreter = BlockEvaluator::prepare(&package, "pair")?;
    let mut first = compiled.new_continuation(RegisterInit::Random { seed: 4 })?;
    let mut second = compiled.new_continuation(RegisterInit::AllZeros)?;
    let initial = first.snapshot()?;
    let sibling_initial = second.snapshot()?;
    let clocks = [true; 3].map(IrValue::bool);
    first.tick(&clocks)?;
    let after = first.snapshot()?;
    assert_eq!(second.snapshot()?.values(), sibling_initial.values());
    let reference = interpreter.step(&initial, &clocks)?;
    assert_eq!(reference.next_state.values(), after.values());
    assert_eq!(
        other.step(&initial, &clocks)?.next_state.values(),
        after.values()
    );
    let next = other.step(&reference.next_state, &clocks)?;
    assert_eq!(next.next_state.values(), initial.values());
    second.reset(RegisterInit::Supplied(initial.values().to_vec()))?;
    second.tick(&clocks)?;
    assert_eq!(second.snapshot()?.values(), after.values());
    Ok(())
}

/// Validate nested element types before handing register values to native
/// code, even if they have the same byte layout as the expected type.
#[test]
fn trial_reset_and_step_validate_register_shapes() -> Result<(), Box<dyn std::error::Error>> {
    let package = Parser::new(test_fixtures::AGGREGATE_STATE).parse_and_validate_package()?;
    let code = CompiledBlock::compile(&package, "store")?;
    let oracle = BlockEvaluator::prepare(&package, "store")?;
    let mut sim = code.new_continuation(RegisterInit::Random { seed: 5 })?;
    let saved = sim.snapshot()?;
    for values in [
        vec![],
        vec![IrValue::bool(false)],
        vec![IrValue::parse_typed(
            "(bits[129]:1, [bits[4]:2, bits[4]:3], bits[0]:0)",
        )?],
    ] {
        let init = RegisterInit::Supplied(values);
        let expected = oracle.initial_state(init.clone()).unwrap_err();
        block_equiv::check_error(
            &expected,
            &code.initial_state(init.clone()).unwrap_err(),
            "initial state",
        );
        block_equiv::check_error(&expected, &sim.reset(init).unwrap_err(), "trial reset");
        assert_eq!(sim.snapshot()?.values(), saved.values());
    }
    let drives = saved.values();
    for wrong_source in [
        test_fixtures::AGGREGATE_STATE.replace("bits[3][2]", "bits[4][2]"),
        test_fixtures::MIXED_RESET.to_string(),
    ] {
        let package = Parser::new(&wrong_source).parse_and_validate_package()?;
        let top = &package.get_top_block().unwrap().name;
        let wrong =
            BlockEvaluator::prepare(&package, top)?.initial_state(RegisterInit::AllZeros)?;
        let expected = oracle.step(&wrong, drives).unwrap_err();
        block_equiv::check_error(&expected, &code.step(&wrong, drives).unwrap_err(), "step");
    }
    Ok(())
}

#[test]
fn preparation_preserves_reachable_unsupported_block_errors() {
    let asynchronous =
        test_fixtures::MIXED_RESET.replace("asynchronous=false", "asynchronous=true");
    let inout = "package pads\ntop block io(pad: bits[1]) {\n ext_inout_net p(bits[1])\n pad: () = ext_inout_port(name=pad, net=p, id=1)\n}";
    let clock = "package clocks\nblock child(clk: clock) {\n}\ntop block parent() {\n instantiation c(block=child, kind=block)\n}";
    for (source, top) in [
        (asynchronous.as_str(), "pair"),
        (test_fixtures::OPAQUE_EXTERNAL, "wrapper"),
        (test_fixtures::MIXED_RESET, "missing"),
        (inout, "io"),
        (clock, "parent"),
    ] {
        let package = Parser::new(source).parse_package().unwrap();
        let expected = BlockEvaluator::prepare(&package, top).err().unwrap();
        let actual = CompiledBlock::compile(&package, top).err().unwrap();
        block_equiv::check_error(&expected, &actual, source);
    }
    compare_clocks(
        test_fixtures::OPAQUE_EXTERNAL,
        "independent",
        RegisterInit::AllZeros,
        &[vec![]],
    );
}

#[test]
fn unused_callee_result_still_reports_diagnostics_and_can_fail_an_edge() {
    let ir = r#"package dead_call
fn check(x: bits[1] id=1) -> bits[1] {
  one: bits[1] = literal(value=1, id=2)
  t: token = after_all(id=3)
  tr: token = trace(t, one, format="x={}", data_operands=[x], verbosity=0, id=4)
  checked: token = assert(tr, x, message="bit must be set", label="set", id=5)
  ret copy: bits[1] = identity(x, id=6)
}

fn wrapper(x: bits[1] id=12) -> bits[1] {
  unused_check: bits[1] = invoke(x, to_apply=check, id=13)
  ret copy: bits[1] = identity(x, id=14)
}

top block delay(clk: clock, x: bits[1], out: bits[1]) {
  reg q(bits[1])
  x: bits[1] = input_port(name=x, id=7)
  unused: bits[1] = invoke(x, to_apply=wrapper, id=8)
  old: bits[1] = register_read(register=q, id=9)
  write: () = register_write(x, register=q, id=10)
  out: () = output_port(old, name=out, id=11)
}"#;
    let clocks = [true, false, true].map(|x| vec![IrValue::bool(x)]);
    // Pin the unused call's effects independently, so dropping it from
    // the cycle cannot pass by agreement.
    let package = Parser::new(ir).parse_package().unwrap();
    let evaluator = BlockEvaluator::prepare(&package, "delay").unwrap();
    let initial = evaluator.initial_state(RegisterInit::AllZeros).unwrap();
    let first = evaluator.step(&initial, &clocks[0]).unwrap();
    assert_eq!(first.outputs, [IrValue::bool(false)]);
    assert!(matches!(&first.trace_messages[..], [t] if t.message == "x=1"));
    let Err(BlockEvalError::Runtime(failure)) = evaluator.step(&first.next_state, &clocks[1])
    else {
        panic!("the unused call must fail the edge when x is clear");
    };
    assert!(matches!(&failure.trace_messages[..], [t] if t.message == "x=0"));
    assert!(matches!(&failure.assertion_failures[..], [a] if a.label == "set"));
    let retry = evaluator.step(&first.next_state, &clocks[2]).unwrap();
    assert_eq!(retry.outputs, [IrValue::bool(true)]);
    compare_clocks(ir, "delay", RegisterInit::AllZeros, &clocks);
}

#[test]
fn compiler_reports_an_unsupported_zero_length_array() {
    let ir = r#"package empty_array
top block passthrough(x: bits[8][0], y: bits[8][0]) {
  x: bits[8][0] = input_port(name=x, id=1)
  y: () = output_port(x, name=y, id=2)
}"#;
    let package = Parser::new(ir).parse_package().unwrap();
    let evaluator = BlockEvaluator::prepare(&package, "passthrough").unwrap();
    let state = evaluator.initial_state(RegisterInit::AllZeros).unwrap();
    let empty = IrValue::make_array_typed(xlsynth_pir::ir::Type::Bits(8), &[]).unwrap();
    let cycle = evaluator
        .step(&state, std::slice::from_ref(&empty))
        .unwrap();
    assert_eq!(cycle.outputs, [empty]);
    assert!(matches!(
        CompiledBlock::compile(&package, "passthrough"),
        Err(CompiledBlockError::Compiler(
            xlsynth_pir_compiler::CompilerError::UnsupportedType(_)
        ))
    ));
}

#[test]
fn block_keeps_a_same_named_package_callee_reachable() {
    let ir = r#"package coincident_names
fn flip(x: bits[1] id=1) -> bits[1] {
  ret negated: bits[1] = not(x, id=2)
}
fn flip__cycle_0(x: bits[1] id=3) -> bits[1] {
  ret itself: bits[1] = identity(x, id=4)
}
top block flip(x: bits[1], y: bits[1]) {
  x: bits[1] = input_port(name=x, id=5)
  inverted: bits[1] = invoke(x, to_apply=flip, id=6)
  same: bits[1] = invoke(inverted, to_apply=flip__cycle_0, id=7)
  y: () = output_port(same, name=y, id=8)
}"#;
    let clocks = [true, false].map(|x| vec![IrValue::bool(x)]);
    compare_clocks(ir, "flip", RegisterInit::AllZeros, &clocks);
}

#[test]
fn nested_ram_samples_old_data_across_conditional_writes() {
    let ir = r#"package nested
top block dut(clk: clock, i: bits[2], j: bits[2], data: bits[8], mask: bits[8], a: bits[1], b: bits[1], clear: bits[1], q: bits[8][3][2]) {
  reg mem(bits[8][3][2])
  reg guard(bits[8])
  i: bits[2] = input_port(name=i, id=1)
  j: bits[2] = input_port(name=j, id=2)
  data: bits[8] = input_port(name=data, id=3)
  mask: bits[8] = input_port(name=mask, id=4)
  a: bits[1] = input_port(name=a, id=5)
  b: bits[1] = input_port(name=b, id=6)
  clear: bits[1] = input_port(name=clear, id=7)
  old: bits[8][3][2] = register_read(register=mem, id=8)
  guard_old: bits[8] = register_read(register=guard, id=24)
  rd: bits[8] = array_index(old, indices=[i, j], id=9)
  inverse: bits[8] = not(mask, id=10)
  keep: bits[8] = and(rd, inverse, id=11)
  set_bits: bits[8] = and(data, mask, id=12)
  merged: bits[8] = or(keep, set_bits, id=13)
  first: bits[8][3][2] = array_update(old, merged, indices=[i, j], id=14)
  one: bits[2] = literal(value=1, id=15)
  second: bits[8][3][2] = array_update(first, data, indices=[one, j], id=16)
  enabled: bits[8][3][2] = sel(a, cases=[old, second], id=17)
  image: bits[8][3][2] = literal(value=[[1, 2, 3], [4, 5, 6]], id=18)
  next: bits[8][3][2] = sel(clear, cases=[enabled, image], id=19)
  wm: () = register_write(next, register=mem, id=20)
  guard_a: bits[8] = sel(a, cases=[guard_old, data], id=21)
  guard_b: bits[8] = sel(b, cases=[guard_a, rd], id=22)
  wg: () = register_write(guard_b, register=guard, id=25)
  q: () = output_port(old, name=q, id=23)
}"#;
    let clocks = (0u64..128)
        .map(|i| {
            vec![
                IrValue::make_ubits(2, i & 3).unwrap(),
                IrValue::make_ubits(2, (i >> 2) & 3).unwrap(),
                IrValue::make_ubits(8, (i * 43) & 255).unwrap(),
                IrValue::make_ubits(8, (i * 71) & 255).unwrap(),
                IrValue::bool(i & 16 != 0),
                IrValue::bool(i & 32 != 0),
                IrValue::bool(i % 23 == 0),
            ]
        })
        // A repeated read must observe the preceding edge's writes.
        .flat_map(|inputs| [inputs.clone(), inputs])
        .collect::<Vec<_>>();
    compare_clocks(ir, "dut", RegisterInit::Random { seed: 13 }, &clocks);
}

#[test]
fn conditional_ram_updates_obey_reset_and_native_enable() {
    let ir = r#"package ports
top block dut(clk: clock, rst_n: bits[1], a: bits[1], b: bits[1], q: bits[7][2]) {
  #![reset(port="rst_n", asynchronous=false, active_low=true)]
  reg mem(bits[7][2], reset_value=[3, 7])
  reg mirror(bits[7][2])
  rst_n: bits[1] = input_port(name=rst_n, id=1)
  a: bits[1] = input_port(name=a, id=2)
  b: bits[1] = input_port(name=b, id=3)
  old: bits[7][2] = register_read(register=mem, id=4)
  data: bits[7] = literal(value=111, id=5)
  low: bits[1] = literal(value=0, id=17)
  u: bits[7][2] = array_update(old, data, indices=[low], id=6)
  first: bits[7][2] = sel(a, cases=[old, u], id=7)
  v: bits[7][2] = array_update(first, data, indices=[b], id=8)
  second: bits[7][2] = sel(b, cases=[first, v], id=9)
  enabled: bits[1] = or(a, b, id=15)
  write: () = register_write(second, register=mem, load_enable=enabled, reset=rst_n, id=16)
  q: () = output_port(old, name=q, id=10)
  // The mirror can read old storage on the same cycle as a write to mem.
  before: bits[7][2] = register_read(register=mirror, id=11)
  row: bits[7][2] = array_update(before, data, indices=[a], id=12)
  next: bits[7][2] = sel(b, cases=[row, old], id=13)
  wm: () = register_write(next, register=mirror, id=14)
}"#;
    let clocks =
        [0, 5, 6, 4, 7, 3, 4, 6].map(|i| [4, 2, 1].map(|m| IrValue::bool(i & m != 0)).to_vec());
    compare_clocks(ir, "dut", RegisterInit::AllZeros, &clocks);
}

/// Capture the condition of the nested probe, keyed by its original text ID.
#[derive(Default)]
struct ProbeObserver(Vec<IrValue>);

impl EvalObserver for ProbeObserver {
    fn on_select(&mut self, _: SelectEvent) {
        // This observer checks the values driving the events.
    }

    fn on_node_value(&mut self, _: NodeRef, text_id: usize, value: &IrValue) {
        if text_id == 16 {
            self.0.push(value.clone());
        }
    }
}

/// Map formation compacts the top block. The small probe is inlined into a
/// worker shared between two calls, so its events need both path components.
#[test]
fn nested_event_origins_survive_map_formation() -> Result<(), Box<dyn std::error::Error>> {
    let mut source = String::from("package events\nfn mix(a0: bits[8] id=1) -> bits[8] {\n");
    for i in 1..=12 {
        let ret = if i == 12 { "ret " } else { "" };
        writeln!(
            source,
            "  {ret}a{i}: bits[8] = add(a{}, a0, id={})",
            i - 1,
            i + 1
        )?;
    }
    source.push_str(
        r#"}
block probe(flag: bits[1], allow: bits[1]) {
  flag: bits[1] = input_port(name=flag, id=14)
  allow: bits[1] = input_port(name=allow, id=15)
  missing: bits[1] = not(flag, id=16)
  observed: () = cover(missing, label="gap", id=17)
  valid: bits[1] = or(flag, allow, id=18)
  t: token = after_all(id=19)
  check: token = assert(t, valid, message="missing input", label="required", id=20)
}
block worker(x: bits[1], allow: bits[1]) {
  instantiation monitor(block=probe, kind=block)
  x: bits[1] = input_port(name=x, id=21)
  allow: bits[1] = input_port(name=allow, id=22)
"#,
    );
    // Keep the worker above the small-block inlining threshold. These
    // inversions can all disappear during later graph simplification.
    let mut previous = String::from("x");
    for id in 23..33 {
        writeln!(source, "  v{id}: bits[1] = not({previous}, id={id})")?;
        previous = format!("v{id}");
    }
    source.push_str(
        r#"  d: () = instantiation_input(v32, instantiation=monitor, port_name=flag, id=33)
  a: () = instantiation_input(allow, instantiation=monitor, port_name=allow, id=34)
}
top block dut(xs: bits[512], x: bits[1], y: bits[1], allow: bits[1], out: bits[8][64]) {
  instantiation west(block=worker, kind=block)
  instantiation east(block=worker, kind=block)
  xs: bits[512] = input_port(name=xs, id=35)
  x: bits[1] = input_port(name=x, id=36)
  y: bits[1] = input_port(name=y, id=37)
  allow: bits[1] = input_port(name=allow, id=38)
  wx: () = instantiation_input(x, instantiation=west, port_name=x, id=39)
  ey: () = instantiation_input(y, instantiation=east, port_name=x, id=40)
  wa: () = instantiation_input(allow, instantiation=west, port_name=allow, id=41)
  ea: () = instantiation_input(allow, instantiation=east, port_name=allow, id=42)
"#,
    );
    let mut results = Vec::new();
    for i in 0..64 {
        writeln!(
            source,
            "  x{i}: bits[8] = bit_slice(xs, start={}, width=8, id={})",
            i * 8,
            43 + 2 * i
        )?;
        writeln!(
            source,
            "  v{i}: bits[8] = invoke(x{i}, to_apply=mix, id={})",
            44 + 2 * i
        )?;
        results.push(format!("v{i}"));
    }
    writeln!(
        source,
        r#"  data: bits[8][64] = array({}, id=171)
  out: () = output_port(data, name=out, id=172)
  top_hit: () = cover(x, label="present", id=173)
}}"#,
        results.join(", ")
    )?;
    let package = Parser::new(&source).parse_and_verify_package()?;
    let oracle = BlockEvaluator::prepare(&package, "dut")?;
    let state = oracle.initial_state(RegisterInit::AllZeros)?;
    let data = IrValue::make_ubits(512, 0xabcdef)?;
    let clocks = [
        [false, true, true],
        [true, false, true],
        [true, false, false],
    ]
    .map(|bits| {
        let mut inputs = vec![data.clone()];
        inputs.extend(bits.map(IrValue::bool));
        inputs
    });
    let code =
        block_equiv::compare_block(&package, "dut", RegisterInit::AllZeros, &clocks, |error| {
            matches!(error, BlockEvalError::Runtime(_))
        });
    if let Some(count) = code.batched_elements() {
        assert_eq!(count, 64);
    }
    assert!(matches!(code.step(&state, &clocks[2]),
        Err(CompiledBlockError::Evaluation(BlockEvalError::Runtime(failure)))
            if matches!(&failure.assertion_failures[..], [f] if f.label == "east.monitor.required")));
    let step = code.step(&state, &clocks[0])?;
    assert_eq!(step.cover_counts.len(), 3);
    for (path, id, hits) in [
        ("", 173, 0),
        ("west.monitor", 17, 1),
        ("east.monitor", 17, 0),
    ] {
        assert!(
            step.cover_counts.iter().any(|c| {
                c.site.instance == path && c.site.node_text_id == id && c.count == hits
            }),
            "{path} event {id}"
        );
    }
    for (path, missing) in [("west.monitor", true), ("east.monitor", false)] {
        let mut observer = ProbeObserver::default();
        oracle.step_with_instance_observer(&state, &clocks[0], path, &mut observer)?;
        assert_eq!(observer.0, [IrValue::bool(missing)]);
    }
    Ok(())
}

/// Exercise reset checks both below and above the shared-block cost limit.
/// A parent without a reset declaration inherits its children's reset.
#[test]
fn sibling_resets_must_share_one_synchronous_domain() -> Result<(), Box<dyn std::error::Error>> {
    for size in [0, 10] {
        let mut logic = String::new();
        let mut data = String::from("old");
        for i in 0..size {
            writeln!(logic, "  v{i}: bits[8] = not({data}, id={})", 100 + i)?;
            data = format!("v{i}");
        }
        let source = format!(
            r#"package shared
block cell(clk: clock, clear: bits[1]) {{
  #![reset(port="clear", asynchronous=false, active_low=false)]
  reg r(bits[8], reset_value=5)
  clear: bits[1] = input_port(name=clear, id=1)
  old: bits[8] = register_read(register=r, id=2)
{logic}  write: () = register_write({data}, register=r, reset=clear, id=3)
}}
top block pair(clk: clock, rst: bits[1], other: bits[1]) {{
  instantiation west(block=cell, kind=block)
  instantiation east(block=cell, kind=block)
  rst: bits[1] = input_port(name=rst, id=4)
  other: bits[1] = input_port(name=other, id=5)
  computed: bits[1] = not(rst, id=6)
  first: () = instantiation_input(rst, instantiation=west, port_name=clear, id=7)
  second: () = instantiation_input(rst, instantiation=east, port_name=clear, id=8)
}}
block independent(clk: clock) {{
}}"#
        );
        for active_low in [true, false] {
            let legal = source.replace("active_low=false", &format!("active_low={active_low}"));
            let pkg = Parser::new(&legal).parse_and_verify_package()?;
            let clocks = [[active_low, true], [!active_low, false], [active_low, true]]
                .map(|bits| bits.map(IrValue::bool).to_vec());
            let code =
                block_equiv::compare_block(&pkg, "pair", RegisterInit::AllZeros, &clocks, |_| {
                    false
                });
            let state = code.initial_state(RegisterInit::AllZeros)?;
            let edge = code.step(&state, &clocks[1])?;
            assert_eq!(
                edge.next_state.values(),
                &[IrValue::make_ubits(8, 5)?, IrValue::make_ubits(8, 5)?]
            );
        }

        let reset = "instantiation_input(rst, instantiation=east";
        for unsupported in [
            source.replace(reset, "instantiation_input(other, instantiation=east"),
            source.replace(reset, "instantiation_input(computed, instantiation=east"),
            source.replace("  instantiation west", "  #![reset(port=\"rst\", asynchronous=false, active_low=true)]\n  instantiation west"),
            source.replace("asynchronous=false", "asynchronous=true"),
        ] {
            let pkg = Parser::new(&unsupported).parse_and_verify_package()?;
            let expected = BlockEvaluator::prepare(&pkg, "pair").err().expect("unsupported reset");
            assert!(matches!(&expected, BlockEvalError::Preparation(message)
                if message.contains("reset") && (message.contains("west") || message.contains("east"))),
                "{expected}");
            let actual = CompiledBlock::compile(&pkg, "pair").err().expect("unsupported reset");
            block_equiv::check_error(&expected, &actual, &unsupported);
            // Unreachable invalid designs cannot affect a different top.
            CompiledBlock::compile(&pkg, "independent")?;
        }
    }
    Ok(())
}
