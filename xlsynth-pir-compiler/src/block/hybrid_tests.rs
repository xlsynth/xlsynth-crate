// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::fmt::Write;

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvalError, BlockEvalPlan, BlockEvaluator, RegisterInit};
use xlsynth_pir::ir::NodePayload;
use xlsynth_pir::ir_eval::AssertionFailure;
use xlsynth_pir::ir_parser::Parser;

use super::{BlockCompilation, CompiledBlockError, callees};
use crate::call_abi::{AbiArgument, InputLocation, InputSource, OutputDestination, OutputLocation};
use crate::{Body, NativeValueLayout, NodeSchedule, ScalarLayout, plan_reachable_functions};

/// Both state pointers travel directly, regardless of register count.
#[test]
fn one_pointer_per_state_buffer() -> Result<(), Box<dyn std::error::Error>> {
    for count in [12, 100] {
        let widths: Vec<_> = [1, 63, 9, 3].into_iter().cycle().take(count).collect();
        let mut ir = String::from("package packed\nblock leaf(clk: clock) {\n");
        for (i, width) in widths.iter().enumerate() {
            writeln!(ir, "  reg r{i}(bits[{width}])")?;
        }
        for (i, width) in widths.iter().enumerate() {
            let id = 3 * i + 1;
            writeln!(
                ir,
                "  q{i}: bits[{width}] = register_read(register=r{i}, id={id})"
            )?;
            writeln!(ir, "  d{i}: bits[{width}] = not(q{i}, id={})", id + 1)?;
            writeln!(
                ir,
                "  w{i}: () = register_write(d{i}, register=r{i}, id={})",
                id + 2
            )?;
        }
        // A one-bit parent register forces padding before the first child.
        ir.push_str(
            r#"}
top block dut(clk: clock, x: bits[1]) {
  reg flag(bits[1])
  instantiation a(block=leaf, kind=block)
  instantiation b(block=leaf, kind=block)
  x: bits[1] = input_port(name=x, id=301)
  q: bits[1] = register_read(register=flag, id=302)
  w: () = register_write(x, register=flag, id=303)
}"#,
        );
        let package = Parser::new(&ir)
            .parse_package()
            .map_err(|e| e.to_string())?;
        let compilation = BlockCompilation::prepare(&package, "dut")?;
        assert_eq!(compilation.retained.len(), 1);
        let code = compilation.compile()?;
        let planned = plan_reachable_functions(
            Some(&code.package),
            Body::Block(&code.top),
            NodeSchedule::Interpreter,
        )?;
        let entry = &planned.plans["dut"].abi;
        assert_eq!(
            entry.arguments,
            [
                AbiArgument::InputTable,
                AbiArgument::OutputTable,
                AbiArgument::Scratch,
                AbiArgument::Context,
                AbiArgument::CurrentState,
                AbiArgument::NextState,
            ]
        );
        let leaf = &planned.plans["leaf"].abi;
        assert_eq!(
            leaf.arguments,
            [AbiArgument::CurrentState, AbiArgument::NextState]
        );
        // Neither block returns a data value. Both describe the state they
        // update, including the parent's two independently packed instances.
        assert_eq!(leaf.inputs.len(), count);
        assert_eq!(leaf.outputs.len(), count);
        assert_eq!(entry.inputs[0].source, InputSource::InputPort(0));
        assert_eq!(entry.inputs[0].location, InputLocation::InputTableEntry(0));
        assert_eq!(entry.outputs.len(), 1 + 2 * count);
        for (i, result) in entry.outputs.iter().enumerate() {
            assert_eq!(result.destination, OutputDestination::NextRegister(i));
            let InputLocation::CurrentState { offset } = entry.inputs[1 + i].location else {
                panic!("expected an ordinary register");
            };
            assert_eq!(result.location, OutputLocation::NextState { offset });
        }
        let mut offsets = Vec::new();
        for node in &code.top.graph.nodes {
            if let NodePayload::Invoke { operands, .. } = &node.payload {
                assert!(operands.is_empty());
                let state = &code.top.storage.child_offsets[&node.text_id];
                assert!(state.in_place.is_none());
                offsets.push(state.current.expect("leaf needs ordinary state"));
            }
        }
        assert_eq!(code.tick_code()?.param_layouts().len(), 1);
        let Some(NativeValueLayout::Tuple { fields, .. }) = &code.top.storage.current_layout else {
            panic!("expected packed current state");
        };
        let [_, a, b] = fields.as_slice() else {
            panic!("expected a parent register and two child states");
        };
        assert_eq!(offsets, [a.offset, b.offset]);
        assert_eq!(a.layout, b.layout);
        assert_eq!(a.offset, a.layout.alignment());
        assert_eq!(b.offset, a.offset + a.layout.byte_count());
        assert_eq!(code.tick_code()?.result_layout().byte_count(), 0);
        assert_eq!(code.tick_code()?.scratch_byte_count(), 0);

        let init = RegisterInit::Random { seed: 91 };
        let mut sim = code.new_continuation(init.clone())?;
        let saved = sim.snapshot()?;
        let oracle = BlockEvaluator::prepare(&package, "dut")?;
        let start = oracle.initial_state(init)?;
        assert_eq!(saved.values(), start.values());
        let inputs = [IrValue::bool(true)];
        let expected = oracle.step(&start, &inputs)?;
        sim.tick(&inputs)?;
        assert_eq!(sim.snapshot()?.values(), expected.next_state.values());
        sim.restore(&saved)?;
        assert_eq!(sim.snapshot()?.values(), start.values());
        sim.tick(&inputs)?;
        assert_eq!(sim.snapshot()?.values(), expected.next_state.values());
    }
    Ok(())
}

/// Two retained calls supply the instance prefix for an inlined assertion.
#[test]
fn nested_assertions_identify_the_failing_instance() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package nested_assertions
block monitor(x: bits[1]) {
  x: bits[1] = input_port(name=x, id=1)
  t: token = after_all(id=2)
  checked: token = assert(t, x, message="missing pulse", label="pulse", id=3)
}
block leaf(x: bits[1]) {
  instantiation probe(block=monitor, kind=block)
  x: bits[1] = input_port(name=x, id=4)
  watch: () = instantiation_input(x, instantiation=probe, port_name=x, id=5)
}
block pair(x: bits[2]) {
  instantiation a(block=leaf, kind=block)
  instantiation b(block=leaf, kind=block)
  x: bits[2] = input_port(name=x, id=6)
  lo: bits[1] = bit_slice(x, start=0, width=1, id=7)
  hi: bits[1] = bit_slice(x, start=1, width=1, id=8)
  ia: () = instantiation_input(lo, instantiation=a, port_name=x, id=9)
  ib: () = instantiation_input(hi, instantiation=b, port_name=x, id=10)
}
top block dut(x: bits[4]) {
  instantiation left(block=pair, kind=block)
  instantiation right(block=pair, kind=block)
  x: bits[4] = input_port(name=x, id=11)
  lo: bits[2] = bit_slice(x, start=0, width=2, id=12)
  hi: bits[2] = bit_slice(x, start=2, width=2, id=13)
  il: () = instantiation_input(lo, instantiation=left, port_name=x, id=14)
  ir: () = instantiation_input(hi, instantiation=right, port_name=x, id=15)
}"#;
    let package = Parser::new(ir).parse_package().map_err(|e| e.to_string())?;
    // Exercise both call boundaries regardless of the small-block threshold.
    let (plan, retained) =
        BlockEvalPlan::prepare_program(&package, "dut", |_| HashSet::from(["leaf", "pair"]))?;
    assert_eq!(retained.len(), 2);
    let code = BlockCompilation {
        package: callees(&package, plan.graph(), &retained)?,
        plan,
        retained,
    }
    .compile()?;
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    for (pulses, label) in [
        (0b1110, "left.a.probe.pulse"),
        (0b1101, "left.b.probe.pulse"),
        (0b1011, "right.a.probe.pulse"),
        (0b0111, "right.b.probe.pulse"),
    ] {
        let error = sim.tick(&[IrValue::make_ubits(4, pulses)?]).unwrap_err();
        let CompiledBlockError::Evaluation(BlockEvalError::Runtime(failure)) = error else {
            return Err(error.into());
        };
        assert_eq!(
            failure.assertion_failures,
            [AssertionFailure {
                label: label.into(),
                message: "missing pulse".into(),
            }]
        );
    }
    Ok(())
}

/// Drive a reset, an enabled or disabled edge, or an uncommitted evaluation.
#[derive(PartialEq)]
enum Drive {
    Reset,
    Write,
    Hold,
    Conflict,
    Settle,
}

/// Two retained levels of state share an edge with a RAM write.
/// A disabled leaf must hold its current value even if the previous evaluation
/// populated its next-state slot and then discarded the result.
#[test]
fn nested_holds_after_settle_and_ram_conflict() -> Result<(), Box<dyn std::error::Error>> {
    // Each retained leaf inlines a monitor. The pair has no local sites,
    // so it must forward its event base to both leaves. Each leaf also
    // owns a one-byte scalar and a three-byte in-place history buffer.
    let ir = r#"package mixed
block monitor(v: bits[8]) {
  v: bits[8] = input_port(name=v, id=63)
  low: bits[1] = bit_slice(v, start=0, width=1, id=64)
  seen: () = cover(low, label="odd", id=65)
}
block leaf(clk: clock, rst: bits[1], en: bits[1], d: bits[8], y: bits[8], selected: bits[16]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  reg r(bits[8], reset_value=23)
  reg history(bits[8][3])
  instantiation probe(block=monitor, kind=block)
  rst: bits[1] = input_port(name=rst, id=1)
  en: bits[1] = input_port(name=en, id=2)
  d: bits[8] = input_port(name=d, id=3)
  watch: () = instantiation_input(d, instantiation=probe, port_name=v, id=66)
  q: bits[8] = register_read(register=r, id=4)
  a: bits[8] = add(q, d, id=5)
  b: bits[8] = xor(a, q, id=6)
  c: bits[8] = sub(b, d, id=7)
  e: bits[8] = xor(c, d, id=8)
  f: bits[8] = add(e, q, id=9)
  g: bits[8] = not(f, id=10)
  h: bits[8] = add(g, d, id=11)
  i: bits[8] = xor(h, q, id=12)
  j: bits[8] = sub(i, d, id=13)
  w: () = register_write(j, register=r, load_enable=en, reset=rst, id=14)
  old: bits[8][3] = register_read(register=history, id=68)
  row: bits[8] = array_index(old, indices=[en], id=69)
  next: bits[8][3] = array_update(old, d, indices=[en], id=70)
  write: () = register_write(next, register=history, id=71)
  sample: bits[8] = xor(row, q, id=72)
  y: () = output_port(sample, name=y, id=15)
  words: bits[8][2] = array(q, j, id=58)
  item: bits[8] = array_index(words, indices=[en], id=59)
  wide: bits[16] = concat(item, d, id=73)
  selected: () = output_port(wide, name=selected, id=60)
}
block pair(clk: clock, rst: bits[1], en: bits[1], d: bits[8], y: bits[8]) {
  reg sum(bits[8])
  instantiation a(block=leaf, kind=block)
  instantiation b(block=leaf, kind=block)
  rst: bits[1] = input_port(name=rst, id=16)
  en: bits[1] = input_port(name=en, id=17)
  d: bits[8] = input_port(name=d, id=18)
  q: bits[8] = register_read(register=sum, id=19)
  inv: bits[8] = not(d, id=20)
  ar: () = instantiation_input(rst, instantiation=a, port_name=rst, id=21)
  ae: () = instantiation_input(en, instantiation=a, port_name=en, id=22)
  ad: () = instantiation_input(d, instantiation=a, port_name=d, id=23)
  br: () = instantiation_input(rst, instantiation=b, port_name=rst, id=24)
  be: () = instantiation_input(en, instantiation=b, port_name=en, id=25)
  bd: () = instantiation_input(inv, instantiation=b, port_name=d, id=26)
  x1_wide: bits[16] = instantiation_output(instantiation=a, port_name=selected, id=27)
  x1: bits[8] = bit_slice(x1_wide, start=8, width=8, id=74)
  x2: bits[8] = instantiation_output(instantiation=b, port_name=y, id=28)
  ya: bits[8] = instantiation_output(instantiation=a, port_name=y, id=61)
  sb_wide: bits[16] = instantiation_output(instantiation=b, port_name=selected, id=62)
  sb: bits[8] = bit_slice(sb_wide, start=8, width=8, id=75)
  x3: bits[8] = add(x1, ya, id=29)
  x4: bits[8] = sub(x2, sb, id=30)
  x5: bits[8] = xor(x3, x4, id=31)
  x6: bits[8] = add(q, x5, id=32)
  x7: bits[8] = xor(x6, inv, id=33)
  x8: bits[8] = sub(x7, x1, id=34)
  w: () = register_write(x8, register=sum, id=35)
  y: () = output_port(x8, name=y, id=36)
}
top block dut(clk: clock, rst: bits[1], en: bits[1], fail: bits[1], d: bits[8], y: bits[8]) {
  reg mem(bits[8][2])
  instantiation left(block=pair, kind=block)
  instantiation right(block=pair, kind=block)
  rst: bits[1] = input_port(name=rst, id=37)
  en: bits[1] = input_port(name=en, id=38)
  fail: bits[1] = input_port(name=fail, id=39)
  enabled: () = cover(en, label="enabled", id=67)
  d: bits[8] = input_port(name=d, id=40)
  old: bits[8][2] = register_read(register=mem, id=41)
  prev: bits[8] = array_index(old, indices=[en], id=42)
  lr: () = instantiation_input(rst, instantiation=left, port_name=rst, id=43)
  le: () = instantiation_input(en, instantiation=left, port_name=en, id=44)
  ld: () = instantiation_input(d, instantiation=left, port_name=d, id=45)
  rr: () = instantiation_input(rst, instantiation=right, port_name=rst, id=46)
  re: () = instantiation_input(en, instantiation=right, port_name=en, id=47)
  rd: () = instantiation_input(prev, instantiation=right, port_name=d, id=48)
  a: bits[8] = instantiation_output(instantiation=left, port_name=y, id=49)
  b: bits[8] = instantiation_output(instantiation=right, port_name=y, id=50)
  data: bits[8] = xor(a, b, id=51)
  next: bits[8][2] = array_update(old, data, indices=[en], id=52)
  other: bits[8][2] = array_update(old, d, indices=[rst], id=53)
  yes: bits[1] = literal(value=1, id=54)
  wa: () = register_write(next, register=mem, load_enable=yes, id=55)
  wb: () = register_write(other, register=mem, load_enable=fail, id=56)
  y: () = output_port(data, name=y, id=57)
}"#;
    let package = Parser::new(ir).parse_package().map_err(|e| e.to_string())?;
    let compilation = BlockCompilation::prepare(&package, "dut")?;
    assert_eq!(compilation.retained.len(), 2);
    let code = compilation.compile()?;
    let planned = plan_reachable_functions(
        Some(&code.package),
        Body::Block(&code.top),
        NodeSchedule::Interpreter,
    )?;
    let byte = ScalarLayout {
        bit_count: 8,
        byte_count: 1,
    };
    let word = ScalarLayout {
        bit_count: 16,
        byte_count: 2,
    };
    for (name, scalars) in [("leaf", &[byte, word][..]), ("pair", &[byte][..])] {
        let abi = &planned.plans[name].abi;
        for (i, &scalar) in scalars.iter().enumerate() {
            let output = &abi.outputs[i];
            assert_eq!(output.destination, OutputDestination::OutputPort(i));
            assert_eq!(output.location, OutputLocation::NativeReturnValue(i));
            assert_eq!(output.layout, NativeValueLayout::Scalar(scalar));
        }
        assert_eq!(
            abi.outputs[scalars.len()].destination,
            OutputDestination::NextRegister(0)
        );
        assert_eq!(
            abi.arguments,
            [
                AbiArgument::Scalar(0),
                AbiArgument::Scalar(1),
                AbiArgument::Scalar(2),
                AbiArgument::Scratch,
                AbiArgument::Context,
                AbiArgument::CurrentState,
                AbiArgument::NextState,
                AbiArgument::InPlaceState,
                AbiArgument::EventBase,
            ]
        );
    }
    let leaf = &planned.plans["leaf"].abi;
    let [_, _, data, r, history] = leaf.inputs.as_slice() else {
        panic!("expected three input ports and two registers");
    };
    assert_eq!(data.source, InputSource::InputPort(2));
    assert_eq!(data.location, InputLocation::NativeScalar(2));
    assert_eq!(r.source, InputSource::Register(0));
    assert_eq!(r.location, InputLocation::CurrentState { offset: 0 });
    assert_eq!(history.source, InputSource::Register(1));
    assert_eq!(history.location, InputLocation::InPlaceState { offset: 0 });
    assert_eq!(
        leaf.outputs[2].location,
        OutputLocation::NextState { offset: 0 }
    );
    assert_eq!(
        leaf.outputs[3].destination,
        OutputDestination::NextRegister(1)
    );
    // InPlace refers to the logical input index, including the three ports.
    assert_eq!(leaf.outputs[3].location, OutputLocation::InPlace(4));
    assert_eq!(leaf.outputs[3].layout, history.layout);

    // The two write data samples, slots 1 and 3, go directly to state.
    // The remaining controls keep their original slot numbers.
    let top = &planned.plans["dut"].abi;
    assert_eq!(top.outputs[0].destination, OutputDestination::OutputPort(0));
    assert_eq!(
        top.outputs[1].destination,
        OutputDestination::WriteConflictControl(2)
    );
    assert_eq!(
        top.outputs[2].destination,
        OutputDestination::WriteConflictControl(4)
    );
    assert_eq!(
        top.outputs[3].destination,
        OutputDestination::NextRegister(0)
    );
    for i in 0..3 {
        assert_eq!(top.outputs[i].location, OutputLocation::OutputTableEntry(i));
    }

    // The pair's own sum occupies only the first byte of ordinary state.
    let mut offsets: Vec<_> = code.top.children["pair"]
        .storage
        .child_offsets
        .values()
        .map(|state| (state.current, state.in_place))
        .collect();
    offsets.sort_unstable();
    assert_eq!(offsets, [(Some(1), Some(0)), (Some(2), Some(3))]);
    // The intermediate block must pass scratch on to the leaf for its array.
    assert!(code.tick_code()?.scratch_byte_count() >= 2);
    let oracle = BlockEvaluator::prepare(&package, "dut")?;
    let init = RegisterInit::Random { seed: 913 };
    let mut sim = code.new_event_continuation(init.clone())?;
    let mut tick = code.new_tick_continuation(init.clone())?;
    let mut state = oracle.initial_state(init)?;
    let sequence = [
        Drive::Reset,
        Drive::Write,
        Drive::Conflict,
        Drive::Hold,
        Drive::Write,
        Drive::Settle,
        Drive::Hold,
        Drive::Write,
    ];
    for (i, drive) in sequence.into_iter().enumerate() {
        let inputs = [
            IrValue::bool(drive == Drive::Reset),
            IrValue::bool(!matches!(drive, Drive::Reset | Drive::Hold)),
            IrValue::bool(drive == Drive::Conflict),
            IrValue::make_ubits(8, i as u64 * 29)?,
        ];
        if drive == Drive::Conflict {
            let previous = sim.output(0)?;
            assert!(matches!(
                oracle.step(&state, &inputs),
                Err(BlockEvalError::ConflictingWrites { .. })
            ));
            assert!(matches!(
                sim.tick(&inputs),
                Err(CompiledBlockError::Evaluation(BlockEvalError::ConflictingWrites {
                    register, first: 55, second: 56,
                })) if register == "mem"
            ));
            assert_eq!(sim.output(0)?, previous);
            assert!(tick.tick(&inputs).is_err());
            tick.restore(&sim.snapshot()?)?;
        } else {
            let expected = oracle.step(&state, &inputs)?;
            sim.settle(&inputs)?;
            if drive != Drive::Settle {
                let events = sim.commit()?;
                tick.tick(&inputs)?;
                assert_eq!(tick.output(0)?, expected.outputs[0]);
                assert_eq!(events.cover_counts.len(), 5);
                for hit in &expected.cover_counts {
                    assert!(
                        events.cover_counts.contains(hit),
                        "missing {hit:?} at step {i}"
                    );
                }
                state = expected.next_state;
            }
            assert_eq!(sim.output(0)?, expected.outputs[0]);
        }
        assert_eq!(sim.snapshot()?.values(), state.values(), "step {i}");
        assert_eq!(tick.snapshot()?.values(), state.values(), "tick {i}");
    }
    Ok(())
}

/// With 65 data ports the shared child takes a pointer table. Its writable
/// state must still be passed separately, at a different offset per instance.
#[test]
fn pointer_table_children_use_separate_in_place_regions() -> Result<(), Box<dyn std::error::Error>>
{
    let mut ir = String::from("package wide_ports\nblock bank(clk: clock");
    for i in 0..65 {
        write!(ir, ", x{i}: bits[8]")?;
    }
    ir.push_str(", y: bits[8]) {\n  reg mem(bits[8][2])\n");
    for i in 0..65 {
        writeln!(ir, "  x{i}: bits[8] = input_port(name=x{i}, id={})", i + 1)?;
    }
    let mut sum = String::from("x0");
    for i in 1..65 {
        writeln!(ir, "  s{i}: bits[8] = add({sum}, x{i}, id={})", i + 65)?;
        sum = format!("s{i}");
    }
    ir.push_str(
        r#"  idx: bits[1] = literal(value=0, id=130)
  old: bits[8][2] = register_read(register=mem, id=131)
  row: bits[8] = array_index(old, indices=[idx], id=132)
  next: bits[8][2] = array_update(old, s64, indices=[idx], id=133)
  w: () = register_write(next, register=mem, id=134)
  y: () = output_port(row, name=y, id=135)
}
top block dut(clk: clock, a: bits[8], b: bits[8]) {
  instantiation left(block=bank, kind=block)
  instantiation right(block=bank, kind=block)
  one: bits[8] = literal(value=1, id=136)
  two: bits[8] = literal(value=2, id=137)
"#,
    );
    for i in 0..65 {
        writeln!(
            ir,
            "  l{i}: () = instantiation_input(one, instantiation=left, port_name=x{i}, id={})",
            138 + i
        )?;
        writeln!(
            ir,
            "  r{i}: () = instantiation_input(two, instantiation=right, port_name=x{i}, id={})",
            203 + i
        )?;
    }
    ir.push_str(
        r#"  qa: bits[8] = instantiation_output(instantiation=left, port_name=y, id=268)
  qb: bits[8] = instantiation_output(instantiation=right, port_name=y, id=269)
  a: () = output_port(qa, name=a, id=270)
  b: () = output_port(qb, name=b, id=271)
}"#,
    );
    let package = Parser::new(&ir)
        .parse_package()
        .map_err(|e| e.to_string())?;
    let code = BlockCompilation::prepare(&package, "dut")?.compile()?;
    let plan = plan_reachable_functions(
        Some(&code.package),
        Body::Block(&code.top),
        NodeSchedule::Interpreter,
    )?;
    assert_eq!(
        plan.plans["bank"].abi.arguments,
        [
            AbiArgument::InputTable,
            AbiArgument::OutputBuffer,
            AbiArgument::Scratch,
            AbiArgument::Context,
            AbiArgument::InPlaceState,
        ]
    );
    let mut sim = code.new_tick_continuation(RegisterInit::AllZeros)?;
    for (a, b) in [(0, 0), (65, 130)] {
        sim.tick(&[])?;
        assert_eq!(sim.output(0)?, IrValue::make_ubits(8, a)?);
        assert_eq!(sim.output(1)?, IrValue::make_ubits(8, b)?);
    }
    Ok(())
}
