// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::fmt::Write;

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvalError, BlockEvaluator, RegisterInit};
use xlsynth_pir::ir::Type;
use xlsynth_pir::ir_eval::AssertionFailure;
use xlsynth_pir::ir_parser::Parser;

use super::{BlockCompilation, CompiledBlockError};
use crate::call_abi::{
    ArgumentId, CallAbi, InputBuffer, InputLocation, InputSource, NativeArgument,
    OutputDestination, OutputLocation, RegisterStorage,
};
use crate::fused_graph::FusedOp;
use crate::{Body, NativeValueLayout, plan_reachable_functions};

/// Both state pointers travel directly, regardless of register count.
#[test]
fn one_pointer_per_state_bank_per_call() -> Result<(), Box<dyn std::error::Error>> {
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
        assert_eq!(compilation.blocks.len(), 2);
        let mut inspect = BlockCompilation::prepare(&package, "dut")?;
        let top = inspect.lower_blocks()?;
        let mut planned = plan_reachable_functions(Some(&inspect.package), Body::Block(&top))?;
        let entry = &planned.plans["dut"].abi;
        let CallAbi::Block(root) = entry else {
            panic!("expected block entry")
        };
        let [
            NativeArgument::InputTable(inputs),
            NativeArgument::PackedOutputBuffer { fields, .. },
            NativeArgument::Scratch(_),
            NativeArgument::Context,
            NativeArgument::NextState(next),
        ] = root.native.arguments.as_slice()
        else {
            panic!("unexpected entry signature")
        };
        assert!(fields.is_empty());
        assert_eq!(
            root.input_ports,
            [InputLocation::PointerTableEntry {
                argument: ArgumentId(0),
                index: 0
            }]
        );
        let [
            InputBuffer::Value {
                source: InputSource::InputPort(0),
                ..
            },
            InputBuffer::CurrentState(current),
        ] = inputs.as_slice()
        else {
            panic!("expected one port and the current state")
        };
        assert_eq!(current, next);
        assert_eq!(current.fields.len(), 2 * count + 1);
        for (i, field) in current.fields.iter().enumerate() {
            assert_eq!(field.register_index, i);
            assert_eq!(
                root.registers[i],
                RegisterStorage::Separate {
                    current: InputLocation::PointerTableEntry {
                        argument: ArgumentId(0),
                        index: 1
                    },
                    next: ArgumentId(4),
                    offset: field.offset,
                }
            );
        }
        let CallAbi::Block(leaf) = &planned.plans["leaf"].abi else {
            panic!("expected retained block")
        };
        assert!(matches!(
            leaf.native.arguments.as_slice(),
            [
                NativeArgument::InputBuffer(InputBuffer::CurrentState(_)),
                NativeArgument::NextState(_)
            ]
        ));
        assert!(leaf.native.returns.is_empty());
        // Retained instances have no data inputs or outputs. Each one
        // maps its logical registers into a distinct slice of the parent.
        assert_eq!(top.calls.len(), 2);
        let mut offsets = Vec::new();
        for (i, call) in top.calls.iter().enumerate() {
            assert_eq!(call.callee, "leaf");
            assert!(call.inputs.is_empty());
            assert_eq!(call.ty, Type::Tuple(vec![]));
            let first = 1 + i * count;
            assert_eq!(call.registers, first..first + count);
            assert_eq!(call.current_offset, current.fields[first].offset);
            offsets.push(call.current_offset);
        }
        // A dropped next-state field is inconsistent even though every
        // current-state read still resolves to the right register.
        let entry = &mut planned.plans.get_mut("dut").unwrap().abi;
        let CallAbi::Block(block) = entry else {
            panic!("expected a block")
        };
        let Some(NativeArgument::NextState(bank)) = block.native.arguments.last_mut() else {
            panic!("expected next state")
        };
        bank.fields.pop();
        assert!(entry.verify().is_err());

        let code = compilation.compile()?;
        let [_, NativeValueLayout::Tuple { fields, .. }] = code.compiler.param_layouts() else {
            panic!("expected a data port and a single state parameter");
        };
        let [_, a, b] = fields.as_slice() else {
            panic!("expected a parent register and two child states");
        };
        assert_eq!(offsets, [a.offset, b.offset]);
        assert_eq!(a.layout, b.layout);
        assert_eq!(a.offset, a.layout.alignment());
        let leaf_type = Type::Tuple(
            widths
                .iter()
                .map(|&width| Box::new(Type::Bits(width)))
                .collect(),
        );
        assert_eq!(*a.layout, NativeValueLayout::from_type(&leaf_type)?);
        // The final u16 and u8 follow a u64, leaving five padding bytes
        // before the next child's first register.
        let last = &code.storage.fields[count];
        assert_eq!(b.offset, last.offset + last.layout.byte_count() + 5);
        assert_eq!(b.offset, a.offset + a.layout.byte_count());
        assert_eq!(code.compiler.result_layout().byte_count(), 0);
        assert_eq!(code.compiler.scratch_byte_count(), 0);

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
        sim.reset(RegisterInit::Supplied(saved.values().to_vec()))?;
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
    let compilation = BlockCompilation::prepare_with_policy(&package, "dut", |_| {
        HashSet::from(["leaf", "pair"])
    })?;
    assert_eq!(compilation.blocks.len(), 3);
    let code = compilation.compile()?;
    let mut sites = code
        .compiler
        .metadata()
        .event_sites
        .iter()
        .map(|site| (site.instance_path.as_str(), site.node_text_id))
        .collect::<Vec<_>>();
    sites.sort_unstable();
    assert_eq!(
        sites,
        [
            ("left.a.probe", 3),
            ("left.b.probe", 3),
            ("right.a.probe", 3),
            ("right.b.probe", 3),
        ]
    );
    for (pulses, label) in [
        (0b1110, "left.a.probe.pulse"),
        (0b1101, "left.b.probe.pulse"),
        (0b1011, "right.a.probe.pulse"),
        (0b0111, "right.b.probe.pulse"),
    ] {
        let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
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
    Settle,
}

/// Two retained levels of state share an edge with an in-place RAM write.
/// A disabled leaf must hold its current value even if the previous evaluation
/// populated its next-state slot and then discarded the result.
#[test]
fn nested_holds_after_discarded_settle() -> Result<(), Box<dyn std::error::Error>> {
    // Each retained leaf inlines a monitor. The pair has no local sites,
    // so it must forward its event base to both leaves.
    let ir = r#"package mixed
block monitor(v: bits[8]) {
  v: bits[8] = input_port(name=v, id=63)
  low: bits[1] = bit_slice(v, start=0, width=1, id=64)
  seen: () = cover(low, label="odd", id=65)
}
block leaf(clk: clock, rst: bits[1], en: bits[1], d: bits[8], y: bits[8], selected: bits[8]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  reg r(bits[8], reset_value=23)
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
  y: () = output_port(q, name=y, id=15)
  words: bits[8][2] = array(q, j, id=58)
  item: bits[8] = array_index(words, indices=[en], id=59)
  selected: () = output_port(item, name=selected, id=60)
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
  x1: bits[8] = instantiation_output(instantiation=a, port_name=selected, id=27)
  x2: bits[8] = instantiation_output(instantiation=b, port_name=y, id=28)
  ya: bits[8] = instantiation_output(instantiation=a, port_name=y, id=61)
  sb: bits[8] = instantiation_output(instantiation=b, port_name=selected, id=62)
  x3: bits[8] = add(x1, ya, id=29)
  x4: bits[8] = sub(x2, sb, id=30)
  x5: bits[8] = xor(x3, x4, id=31)
  x6: bits[8] = add(q, x5, id=32)
  x7: bits[8] = xor(x6, inv, id=33)
  x8: bits[8] = sub(x7, x1, id=34)
  w: () = register_write(x8, register=sum, id=35)
  y: () = output_port(q, name=y, id=36)
}
top block dut(clk: clock, rst: bits[1], en: bits[1], d: bits[8], y: bits[8]) {
  reg mem(bits[8][2])
  instantiation left(block=pair, kind=block)
  instantiation right(block=pair, kind=block)
  rst: bits[1] = input_port(name=rst, id=37)
  en: bits[1] = input_port(name=en, id=38)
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
  write: () = register_write(next, register=mem, id=55)
  y: () = output_port(prev, name=y, id=57)
}"#;
    let package = Parser::new(ir).parse_package().map_err(|e| e.to_string())?;
    let compilation = BlockCompilation::prepare(&package, "dut")?;
    assert_eq!(compilation.blocks.len(), 3);
    let mut inspect = BlockCompilation::prepare(&package, "dut")?;
    let top = inspect.lower_blocks()?;
    let mut planned = plan_reachable_functions(Some(&inspect.package), Body::Block(&top))?;
    // Both output nodes of each leaf share a single synthetic call.
    let pair = &planned.plans["pair"];
    let mut calls = HashSet::new();
    let mut outputs = 0;
    for &op in &pair.order {
        if let FusedOp::BlockOutput { call, index, .. } = pair.graph.op(op) {
            let projection = pair.graph.pir_node_ref(op).expect("PIR output node");
            let FusedOp::BlockCall(child) = pair.graph.op(call) else {
                panic!("expected a retained call")
            };
            assert_eq!(pair.graph.pir_node_ref(call), None);
            assert_eq!(
                top.children["pair"].projections[&projection],
                (child.instance, index)
            );
            calls.insert(call);
            outputs += 1;
        }
    }
    assert_eq!((calls.len(), outputs), (2, 4));
    for (name, output_count) in [("leaf", 2), ("pair", 1)] {
        let CallAbi::Block(abi) = &planned.plans[name].abi else {
            panic!("expected retained block")
        };
        assert!(matches!(
            abi.native.arguments.as_slice(),
            [
                NativeArgument::Scalar {
                    source: InputSource::InputPort(0),
                    ..
                },
                NativeArgument::Scalar {
                    source: InputSource::InputPort(1),
                    ..
                },
                NativeArgument::Scalar {
                    source: InputSource::InputPort(2),
                    ..
                },
                NativeArgument::InputBuffer(InputBuffer::CurrentState(_)),
                NativeArgument::Scratch(_),
                NativeArgument::Context,
                NativeArgument::NextState(_),
                NativeArgument::EventBase,
            ]
        ));
        assert_eq!(abi.output_ports.len(), output_count);
        assert_eq!(abi.native.returns.len(), output_count);
        for i in 0..output_count {
            assert_eq!(abi.output_ports[i], OutputLocation::NativeReturnValue(i));
            assert_eq!(
                abi.native.returns[i].destination,
                OutputDestination::OutputPort(i)
            );
        }
    }
    // A physical return must name the port that references its slot.
    let child = &mut planned.plans.get_mut("leaf").unwrap().abi;
    let CallAbi::Block(block) = child else {
        panic!("expected a block")
    };
    block.native.returns[0].destination = OutputDestination::OutputPort(usize::MAX);
    assert!(child.verify().is_err());

    let CallAbi::Block(root) = &planned.plans["dut"].abi else {
        panic!("expected entry block")
    };
    assert_eq!(
        root.output_ports,
        [OutputLocation::BufferOffset {
            argument: ArgumentId(1),
            offset: 0
        }]
    );
    assert!(matches!(
        root.registers[0],
        RegisterStorage::InPlace {
            current: InputLocation::PointerTableEntry {
                argument: ArgumentId(0),
                index: 3
            },
            offset: 0
        }
    ));
    let code = compilation.compile()?;
    // Only the leaf needs scratch for its two-element array. The intermediate
    // block must still pass that pointer on, and both outputs return directly.
    assert_eq!(code.compiler.scratch_byte_count(), 2);
    let oracle = BlockEvaluator::prepare(&package, "dut")?;
    let init = RegisterInit::Random { seed: 913 };
    let mut sim = code.new_continuation(init.clone())?;
    let mut state = oracle.initial_state(init)?;
    assert_eq!(code.inputs(), oracle.inputs());
    assert_eq!(code.outputs(), oracle.outputs());
    assert_eq!(code.registers(), oracle.registers());
    let sequence = [
        Drive::Reset,
        Drive::Write,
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
            IrValue::make_ubits(8, i as u64 * 29)?,
        ];
        let expected = oracle.step(&state, &inputs)?;
        if drive == Drive::Settle {
            sim.settle(&inputs)?;
        } else {
            let events = sim.tick(&inputs)?;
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
        assert_eq!(sim.snapshot()?.values(), state.values(), "step {i}");
    }
    Ok(())
}

/// Both levels call the same child twice. Each first child's pre-edge read
/// feeds the second child's write, even when a settle is discarded.
#[test]
fn retained_siblings_have_independent_register_banks() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package cascade
block leaf(clk: clock, d: bits[16], y: bits[16]) {
  reg mem(bits[16][2])
  reg head(bits[1])
  d: bits[16] = input_port(name=d, id=1)
  old: bits[16][2] = register_read(register=mem, id=2)
  i: bits[1] = register_read(register=head, id=3)
  j: bits[1] = not(i, id=4)
  first: bits[16] = array_index(old, indices=[i], id=5)
  second: bits[16] = array_index(old, indices=[j], id=6)
  sum: bits[16] = add(first, d, id=7)
  data: bits[16] = xor(sum, second, id=8)
  next: bits[16][2] = array_update(old, data, indices=[i], id=9)
  low: bits[1] = bit_slice(d, start=0, width=1, id=10)
  advance: bits[1] = xor(j, low, id=11)
  value: bits[16] = sub(second, sum, id=12)
  wm: () = register_write(next, register=mem, id=13)
  wh: () = register_write(advance, register=head, id=14)
  y: () = output_port(value, name=y, id=15)
}
block pair(clk: clock, d: bits[16], y: bits[16]) {
  reg acc(bits[16])
  instantiation a(block=leaf, kind=block)
  instantiation b(block=leaf, kind=block)
  d: bits[16] = input_port(name=d, id=16)
  q: bits[16] = register_read(register=acc, id=17)
  source: bits[16] = add(q, d, id=18)
  ia: () = instantiation_input(source, instantiation=a, port_name=d, id=19)
  left: bits[16] = instantiation_output(instantiation=a, port_name=y, id=20)
  mix: bits[16] = xor(left, source, id=21)
  ib: () = instantiation_input(mix, instantiation=b, port_name=d, id=22)
  right: bits[16] = instantiation_output(instantiation=b, port_name=y, id=23)
  sum: bits[16] = add(left, right, id=24)
  delta: bits[16] = sub(right, d, id=25)
  next: bits[16] = add(delta, mix, id=26)
  diff: bits[16] = sub(sum, q, id=27)
  value: bits[16] = xor(diff, source, id=28)
  w: () = register_write(next, register=acc, id=29)
  y: () = output_port(value, name=y, id=30)
}
top block dut(clk: clock, d: bits[16], y: bits[16]) {
  reg saved(bits[16])
  reg history(bits[8][3])
  instantiation a(block=pair, kind=block)
  instantiation b(block=pair, kind=block)
  d: bits[16] = input_port(name=d, id=31)
  prev: bits[16] = register_read(register=saved, id=32)
  old: bits[8][3] = register_read(register=history, id=33)
  source: bits[16] = xor(d, prev, id=34)
  ia: () = instantiation_input(source, instantiation=a, port_name=d, id=35)
  left: bits[16] = instantiation_output(instantiation=a, port_name=y, id=36)
  ib: () = instantiation_input(left, instantiation=b, port_name=d, id=37)
  right: bits[16] = instantiation_output(instantiation=b, port_name=y, id=38)
  i: bits[2] = bit_slice(d, start=0, width=2, id=39)
  data: bits[8] = bit_slice(right, start=0, width=8, id=40)
  next: bits[8][3] = array_update(old, data, indices=[i], id=41)
  wh: () = register_write(next, register=history, id=42)
  ws: () = register_write(right, register=saved, id=43)
  y: () = output_port(right, name=y, id=44)
}"#;
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let compilation = BlockCompilation::prepare(&package, "dut")?;
    assert_eq!(compilation.blocks.len(), 3);
    let mut inspect = BlockCompilation::prepare(&package, "dut")?;
    let lowered = inspect.lower_blocks()?;
    assert_eq!(lowered.calls.len(), 2);
    for (i, call) in lowered.calls.iter().enumerate() {
        let first = 2 + i * 5;
        assert_eq!(call.registers, first..first + 5);
        // Each pair owns a u16 and two u8s in the current bank, and
        // two u16[2] memories in the in-place bank.
        assert_eq!(call.current_offset, 2 + i * 4);
        assert_eq!(call.in_place_offset, 4 + i * 8);
        // The pair accumulator is the first ordinary register. The first
        // leaf's memory is the first register in the in-place bank.
        assert_eq!(call.current_offset, lowered.storage.fields[first].offset);
        assert_eq!(
            call.in_place_offset,
            lowered.storage.fields[first + 1].offset
        );
    }
    let code = compilation.compile()?;
    // Preorder is (saved, history), then (acc, mem, head, mem, head)
    // for each pair. The three-byte history forces padding before the leaves.
    assert_eq!(
        code.storage.in_place,
        [
            false, true, false, true, false, true, false, false, true, false, true, false,
        ]
    );
    let oracle = BlockEvaluator::prepare(&package, "dut")?;
    let init = RegisterInit::Random { seed: 39 };
    let mut sim = code.new_continuation(init.clone())?;
    let saved = sim.snapshot()?;
    for split in [false, true] {
        let mut state = oracle.initial_state(init.clone())?;
        assert_eq!(sim.snapshot()?.values(), state.values());
        for d in [5, 10, 7, 128, 991, 1] {
            let inputs = [IrValue::make_ubits(16, d)?];
            let expected = oracle.step(&state, &inputs)?;
            if split {
                sim.settle(&[IrValue::make_ubits(16, d ^ 0xffff)?])?;
                sim.settle(&inputs)?;
                assert_eq!(sim.output(0)?, expected.outputs[0]);
                assert_eq!(sim.snapshot()?.values(), state.values());
                sim.commit()?;
            } else {
                sim.tick(&inputs)?;
            }
            assert_eq!(sim.output(0)?, expected.outputs[0]);
            state = expected.next_state;
            assert_eq!(
                sim.snapshot()?.values(),
                state.values(),
                "d={d}, split={split}"
            );
        }
        sim.settle(&[IrValue::make_ubits(16, 123)?])?;
        sim.reset(RegisterInit::Supplied(saved.values().to_vec()))?;
        assert!(sim.commit().is_err());
        assert_eq!(sim.snapshot()?.values(), saved.values());
    }
    Ok(())
}
