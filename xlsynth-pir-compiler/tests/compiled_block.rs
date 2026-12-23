// SPDX-License-Identifier: Apache-2.0

#[path = "common/block_equiv.rs"]
mod block_equiv;

use rand::{RngCore, SeedableRng, rngs::StdRng};
use xlsynth_pir::IrValue;
use xlsynth_pir::block_cycles::legalize_block_wiring;
use xlsynth_pir::block_eval::{BlockEvalError, BlockEvaluator, RegisterInit, test_fixtures};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir_compiler::ExecutionOptions;
use xlsynth_pir_compiler::block::{BlockCompilation, CompiledBlock, CompiledBlockError};

/// Hand-written clocks include invalid inputs and conflicting writes.
fn compare_clocks(source: &str, top: &str, init: RegisterInit, clocks: &[Vec<IrValue>]) {
    let package = Parser::new(source).parse_package().unwrap();
    block_equiv::compare_block(&package, top, init, clocks, |_| true);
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
fn edge_sampling_reset_enable_write_conflict_and_retry() {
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

    let clocks: Vec<_> = [
        [true, true, true],
        [false, true, true],
        [false, false, false],
        [false, false, true],
        [false, true, false],
    ]
    .map(|bits| bits.map(IrValue::bool).to_vec())
    .into();
    compare_clocks(
        test_fixtures::EXCLUSIVE_WRITES,
        "dual",
        RegisterInit::AllZeros,
        &clocks,
    );
}

#[test]
fn aggregate_registers_and_invalid_input_retry() {
    let value = IrValue::parse_typed(
        "(bits[129]:0x100000000000000000000000000000001, [bits[3]:5, bits[3]:2], bits[0]:0)",
    )
    .unwrap();
    compare_clocks(
        test_fixtures::AGGREGATE_STATE,
        "store",
        RegisterInit::Random { seed: 42 },
        &[
            vec![], // A failed first tick must leave outputs unavailable.
            vec![value.clone()],
            vec![],
            vec![IrValue::bool(true)],
            vec![value],
        ],
    );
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
            vec![IrValue::bool(false)],
            vec![IrValue::make_token()],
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
    compare_clocks(CHILD_EVENTS, "pair", RegisterInit::AllZeros, &clocks);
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

/// The checked ABI always needs the execution context here. Only the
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
fn instances_restore_typed_snapshots_and_reject_foreign_states() {
    let package = Parser::new(test_fixtures::MIXED_RESET)
        .parse_package()
        .unwrap();
    let compiled = CompiledBlock::compile(&package, "pair").unwrap();
    let other = CompiledBlock::compile(&package, "pair").unwrap();
    let mut first = compiled
        .new_continuation(RegisterInit::Random { seed: 4 })
        .unwrap();
    let mut second = compiled.new_continuation(RegisterInit::AllZeros).unwrap();
    let initial = first.snapshot().unwrap();
    let sibling_initial = second.snapshot().unwrap();
    let clocks = [
        IrValue::bool(true),
        IrValue::bool(true),
        IrValue::bool(true),
    ];
    first.tick(&clocks).unwrap();
    let after = first.snapshot().unwrap();
    assert_eq!(
        second.snapshot().unwrap().values(),
        sibling_initial.values()
    );
    assert!(matches!(
        other.step(&initial, &clocks),
        Err(CompiledBlockError::Evaluation(BlockEvalError::ForeignState))
    ));
    let foreign = other.initial_state(RegisterInit::AllZeros).unwrap();
    assert!(matches!(
        first.restore(&foreign),
        Err(CompiledBlockError::Evaluation(BlockEvalError::ForeignState))
    ));
    assert_eq!(first.snapshot().unwrap().values(), after.values());
    second.restore(&initial).unwrap();
    second.tick(&clocks).unwrap();
    assert_eq!(second.snapshot().unwrap().values(), after.values());
    first.restore(&initial).unwrap();
    assert_eq!(first.snapshot().unwrap().values(), initial.values());
    assert!(
        compiled
            .initial_state(RegisterInit::Supplied(vec![]))
            .is_err()
    );
    assert!(
        compiled
            .new_continuation(RegisterInit::Supplied(vec![IrValue::bool(true); 2]))
            .is_err()
    );
}

#[test]
fn preparation_reports_a_scheduling_cycle_for_independent_bit_ranges() {
    // The low lane is driven by the high lane of the same instance.
    let ir = r#"package lanes
block pair(high: bits[4], low: bits[4], result: bits[8]) {
  high: bits[4] = input_port(name=high, id=1)
  low: bits[4] = input_port(name=low, id=2)
  word: bits[8] = concat(high, low, id=3)
  result: () = output_port(word, name=result, id=4)
}
top block route(seed: bits[4], result: bits[8]) {
  instantiation u(block=pair, kind=block)
  seed: bits[4] = input_port(name=seed, id=5)
  word: bits[8] = instantiation_output(instantiation=u, port_name=result, id=6)
  upper: bits[4] = bit_slice(word, start=4, width=4, id=7)
  hi: () = instantiation_input(seed, instantiation=u, port_name=high, id=8)
  lo: () = instantiation_input(upper, instantiation=u, port_name=low, id=9)
  result: () = output_port(word, name=result, id=10)
}"#;
    let package = Parser::new(ir).parse_and_verify_package().unwrap();
    assert!(matches!(
        BlockCompilation::prepare(&package, "route"),
        Err(CompiledBlockError::Evaluation(
            BlockEvalError::SchedulingCycle(_)
        ))
    ));
    let flat = legalize_block_wiring(&package, "route").unwrap();
    BlockCompilation::prepare(&flat, "route").unwrap();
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
        assert!(
            matches!(
                actual,
                CompiledBlockError::Evaluation(BlockEvalError::Preparation(_))
            ),
            "{actual}"
        );
        block_equiv::check_error(&expected, &actual, false, source);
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
    // All three runners share the projection. Pin the unused call's effects
    // independently so dropping it from the cycle cannot pass by agreement.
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
fn cycle_function_keeps_a_same_named_package_callee_reachable() {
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
fn nested_ram_samples_old_data_and_rolls_back_on_late_conflict() {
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
  wa: () = register_write(data, register=guard, load_enable=a, id=21)
  wb: () = register_write(rd, register=guard, load_enable=b, id=22)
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
fn independent_ram_write_ports_obey_reset_and_native_enable() {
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
  u: bits[7][2] = array_update(old, data, indices=[a], id=6)
  v: bits[7][2] = array_update(old, data, indices=[a], id=7)
  wa: () = register_write(u, register=mem, load_enable=a, reset=rst_n, id=8)
  wb: () = register_write(v, register=mem, load_enable=b, reset=rst_n, id=9)
  q: () = output_port(old, name=q, id=10)
  // Copying mem into mirror forces fallback after the first arm was projected.
  before: bits[7][2] = register_read(register=mirror, id=11)
  row: bits[7][2] = array_update(before, data, indices=[a], id=12)
  next: bits[7][2] = sel(b, cases=[row, old], id=13)
  wm: () = register_write(next, register=mirror, id=14)
}"#;
    let clocks =
        [0, 5, 6, 4, 7, 3, 4, 6].map(|i| [4, 2, 1].map(|m| IrValue::bool(i & m != 0)).to_vec());
    compare_clocks(ir, "dut", RegisterInit::AllZeros, &clocks);
}
