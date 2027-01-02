// SPDX-License-Identifier: Apache-2.0

use std::fmt::Write;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvaluator, RegisterInit};
use xlsynth_pir::block2fn::combinational_block_to_fn_package;
use xlsynth_pir::ir::{Binop, NodePayload, PackageMember};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::ir_verify::verify_package;
use xlsynth_pir_opt::passes::ir_form_maps::is_map_candidate;

use super::CompiledBlock;
use crate::PirFunctionCompiler;
use crate::optimize::optimize_block_graphs_for_jit;

/// Emit both calls for lane 0, then both for lane 1, etc. Only the chain
/// carries a dependency from one lane to the next.
fn repeated_calls(
    width: usize,
    field_width: usize,
    op: &str,
    count: usize,
    stages: usize,
    chain: bool,
) -> Result<String, std::fmt::Error> {
    let mut ir = format!(
        r#"package parallel
fn mix(input: bits[{width}] id=1, b: bits[{field_width}] id=2) -> bits[{width}] {{
  a: bits[{field_width}] = bit_slice(input, start=0, width={field_width}, id=3)
"#
    );
    let mut x = "a".to_owned();
    let mut id = 4;
    for i in 0..stages {
        writeln!(
            ir,
            r#"  cmp{i}: bits[1] = slt({x}, b, id={id})
  alt{i}: bits[{field_width}] = {op}({x}, b, id={})
  sum{i}: bits[{field_width}] = add({x}, b, id={})
  pick{i}: bits[{field_width}] = sel(cmp{i}, cases=[alt{i}, sum{i}], id={})"#,
            id + 1,
            id + 2,
            id + 3
        )?;
        x = format!("pick{i}");
        id += 4;
    }
    let bits = width * count;
    if width == field_width {
        writeln!(ir, "  ret r: bits[{field_width}] = xor({x}, a, id={id})")?;
    } else {
        // Mix narrow arithmetic with a borrow across the limb boundary.
        writeln!(
            ir,
            r#"  packed: bits[{width}] = concat({x}, a, b, a, {x}, id={id})
  ret r: bits[{width}] = sub(packed, input, id={})"#,
            id + 1
        )?;
        id += 1;
    }
    writeln!(
        ir,
        r#"}}
top block dut(clk: clock, x: bits[{width}], q: bits[{bits}]) {{
  x: bits[{width}] = input_port(name=x, id={})"#,
        id + 1
    )?;
    id += 2;
    let mut last = "x".to_owned();
    for i in 0..count {
        for prefix in ["a", "b"] {
            let src = if chain {
                last
            } else if prefix == "a" {
                "x".to_owned()
            } else {
                format!("a{i}")
            };
            last = format!("{prefix}{i}");
            writeln!(
                ir,
                r#"  k{last}: bits[{field_width}] = literal(value={}, id={id})
  {last}: bits[{width}] = invoke({src}, k{last}, to_apply=mix, id={})"#,
                i + 3,
                id + 1
            )?;
            id += 2;
        }
    }
    let results = (0..count)
        .map(|i| format!("b{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    writeln!(
        ir,
        r#"  all_results: bits[{bits}] = concat({results}, id={id})
  q: () = output_port(all_results, name=q, id={})
}}"#,
        id + 1
    )?;
    Ok(ir)
}

/// A body that qualifies before simplification may lose all its work.
#[test]
fn batch_prefilter_checks_the_simplified_two_input_body() -> Result<(), Box<dyn std::error::Error>>
{
    let ir = repeated_calls(13, 13, "sub", 67, 5, false)?;
    let pkg = Parser::new(&ir).parse_and_validate_package()?;
    let mut mix = pkg.get_fn("mix").ok_or("missing mix")?.clone();
    assert!(crate::is_batch_candidate_after_simplification(mix.clone())?);

    // Cancel the last stage with itself. Packing alone still sees the
    // full chain, but simplification removes it before the JIT forms maps.
    let ret = mix.ret_node_ref.ok_or("missing result")?;
    let NodePayload::Nary(_, args) = &mix.get_node(ret).payload else {
        panic!("expected the final xor");
    };
    let last = args[0];
    mix.get_node_mut(ret).payload = NodePayload::Binop(Binop::Sub, last, last);
    assert!(is_map_candidate(&mix, crate::is_batch_candidate)?);
    assert!(!crate::is_batch_candidate_after_simplification(mix)?);
    Ok(())
}

#[test]
fn shifted_byte_packing_forms_a_batched_map() -> Result<(), Box<dyn std::error::Error>> {
    check_batched_byte_packing(false)
}

#[test]
fn bit_slice_update_packing_forms_a_batched_map() -> Result<(), Box<dyn std::error::Error>> {
    check_batched_byte_packing(true)
}

/// Twelve adds provide enough work to batch. Neither shifts nor slice updates
/// are supported by the bit-sliced backend, so packing must simplify first.
fn check_batched_byte_packing(use_updates: bool) -> Result<(), Box<dyn std::error::Error>> {
    let mut ir = String::from("package packing\nfn broadcast(x: bits[8] id=1) -> bits[128] {\n");
    let mut byte = String::from("x");
    for id in 2..=13 {
        writeln!(ir, "  a{id}: bits[8] = add({byte}, x, id={id})")?;
        byte = format!("a{id}");
    }
    writeln!(
        ir,
        "  y: bits[128] = zero_ext({byte}, new_bit_count=128, id=14)"
    )?;
    let mut fields = vec![String::from("y")];
    for i in 1..16 {
        writeln!(
            ir,
            "  k{i}: bits[8] = literal(value={}, id={})",
            8 * i,
            14 + 2 * i
        )?;
        let id = 15 + 2 * i;
        if use_updates {
            let prior = fields.last().unwrap();
            let ret = if i == 15 { "ret " } else { "" };
            writeln!(
                ir,
                "  {ret}s{i}: bits[128] = bit_slice_update({prior}, k{i}, {byte}, id={id})"
            )?;
        } else {
            writeln!(ir, "  s{i}: bits[128] = shll(y, k{i}, id={id})")?;
        }
        fields.push(format!("s{i}"));
    }
    if !use_updates {
        writeln!(ir, "  ret r: bits[128] = or({}, id=46)", fields.join(", "))?;
    }
    ir.push_str("}\ntop fn f(xs: bits[512] id=47) -> bits[128][64] {\n");
    let mut results = Vec::new();
    for i in 0..64 {
        writeln!(
            ir,
            r#"  x{i}: bits[8] = bit_slice(xs, start={}, width=8, id={})
  v{i}: bits[128] = invoke(x{i}, to_apply=broadcast, id={})"#,
            8 * i,
            48 + 2 * i,
            49 + 2 * i
        )?;
        results.push(format!("v{i}"));
    }
    writeln!(
        ir,
        "  ret ys: bits[128][64] = array({}, id=176)\n}}",
        results.join(", ")
    )?;
    let package = Parser::new(&ir).parse_and_verify_package()?;
    let body = package.get_fn("broadcast").ok_or("missing broadcast")?;
    assert!(!crate::is_batch_candidate(body));
    assert!(crate::is_batch_candidate_after_simplification(
        body.clone()
    )?);
    let compiler = PirFunctionCompiler::compile_package(&package)?;
    if crate::batch::SUPPORTED {
        assert_eq!(compiler.batched_sites, 64);
    }
    let inputs = [IrValue::parse_typed("bits[512]:0xff807f0100")?];
    let top = package.get_top_fn().ok_or("missing top")?;
    let expected = xlsynth_pir::ir_eval::eval_fn_in_package_value(&package, top, &inputs);
    assert_eq!(compiler.run_ir_values(&inputs)?, expected);
    Ok(())
}

#[test]
fn wave_boundaries_partial_vectors_and_scalar_fallback() {
    // Count original calls handled by kernels across both groups. Two
    // 67-element maps cover 134 calls, including both three-element tails.
    // Checking the count catches accidental fallback to the scalar loop.
    for (width, field_width, op, count, stages, chain, sites) in [
        (13, 13, "sub", 7, 5, false, 0),
        (13, 13, "sub", 67, 5, false, 134),
        (65, 13, "sub", 67, 5, false, 134),
        (8, 8, "smul", 64, 5, false, 128),
        // These groups are independent, but their bit-sliced arithmetic
        // costs more than the scalar operations they would replace.
        (13, 13, "smul", 67, 5, false, 0),
        (61, 61, "sub", 65, 5, false, 0),
        (79, 79, "sub", 67, 5, false, 0),
        (13, 13, "sub", 67, 1, false, 0),
        (13, 13, "sub", 67, 5, true, 0),
    ] {
        let ir = repeated_calls(width, field_width, op, count, stages, chain).unwrap();
        let package = Parser::new(&ir).parse_package().unwrap();
        let block = CompiledBlock::compile(&package, "dut").unwrap();
        if crate::batch::SUPPORTED {
            assert_eq!(
                block.compiler.batched_sites, sites,
                "{width}-bit {op}, stages={stages}, chained={chain}"
            );
        }
        let mut instance = block.new_continuation(RegisterInit::AllZeros).unwrap();
        let oracle = BlockEvaluator::prepare(&package, "dut").unwrap();
        let state = oracle.initial_state(RegisterInit::AllZeros).unwrap();
        let pattern = "01".repeat(width / 2);
        let low = &pattern[..width - 1];
        for first in ['0', '1'] {
            let x = IrValue::parse_typed(&format!("bits[{width}]:0b{first}{low}")).unwrap();
            let inputs = [x];
            let expected = oracle.step(&state, &inputs).unwrap();
            instance.tick(&inputs).unwrap();
            assert_eq!(instance.output(0).unwrap(), expected.outputs[0]);
        }
    }
}

#[test]
fn form_maps_in_the_selected_function_even_when_it_is_not_top() {
    let ir = repeated_calls(13, 13, "sub", 64, 5, false).unwrap();
    let package = Parser::new(&ir).parse_and_validate_package().unwrap();
    let mut package =
        combinational_block_to_fn_package(&package, package.get_top_block().unwrap()).unwrap();
    package.set_top_fn("mix").unwrap();
    let entry = package.get_fn("dut").unwrap();
    let compiler = PirFunctionCompiler::compile_package_function(&package, &entry.name).unwrap();
    if crate::batch::SUPPORTED {
        assert_eq!(compiler.batched_sites, 128);
    }
    let inputs = [IrValue::make_ubits(13, 0x1103).unwrap()];
    let expected = xlsynth_pir::ir_eval::eval_fn_in_package_value(&package, entry, &inputs);
    assert_eq!(compiler.run_ir_values(&inputs).unwrap(), expected);
}

#[test]
fn simplify_callees_before_forming_block_and_function_maps()
-> Result<(), Box<dyn std::error::Error>> {
    // The bit-sliced backend cannot execute a shift. Removing the zero shift
    // makes both waves of independent calls eligible for a map.
    let original = repeated_calls(13, 13, "sub", 64, 5, false)?;
    let ir = original.replace(
        "a: bits[13] = bit_slice(input, start=0, width=13, id=3)",
        r#"zero: bits[13] = literal(value=0, id=1000)
  a: bits[13] = shll(input, zero, id=3)"#,
    );
    assert_ne!(
        ir, original,
        "expected to replace the input slice with a shift"
    );
    let package = Parser::new(&ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let block = CompiledBlock::compile(&package, "dut")?;
    let functions =
        combinational_block_to_fn_package(&package, package.get_top_block().ok_or("missing dut")?)?;
    let compiler = PirFunctionCompiler::compile_package(&functions)?;
    if crate::batch::SUPPORTED {
        assert_eq!(block.compiler.batched_sites, 128);
        assert_eq!(compiler.batched_sites, 128);
    }
    Ok(())
}

/// Map formation inserts nodes before the cover. Compaction and inlining
/// can move it again, but the event table still uses its original text ID.
#[test]
fn preserve_event_ids_when_forming_block_maps() -> Result<(), Box<dyn std::error::Error>> {
    let ir = repeated_calls(13, 13, "sub", 64, 5, false)?.replace(
        "  all_results:",
        r#"  bit: bits[1] = bit_slice(b0, start=0, width=1, id=5000)
  hit: () = cover(bit, label="hit", id=5001)
  all_results:"#,
    );
    let mut package = Parser::new(&ir).parse_and_verify_package()?;
    let Some(PackageMember::Block(mut dut)) = package.members.pop() else {
        panic!("expected dut")
    };
    optimize_block_graphs_for_jit(&mut package, &mut dut, &mut [])?;
    if crate::batch::SUPPORTED {
        assert_eq!(
            dut.nodes
                .iter()
                .filter(|n| matches!(n.payload, NodePayload::Map { .. }))
                .count(),
            2
        );
    }
    let events: Vec<_> = dut
        .nodes
        .iter()
        .filter(|n| n.payload.is_side_effecting())
        .map(|n| n.text_id)
        .collect();
    assert_eq!(events, [5001]);
    package.members.push(PackageMember::Block(dut));
    verify_package(&package)?;
    Ok(())
}

/// Keep unused reads and instance outputs, and preserve unit-valued uses
/// of sinks as well as reset and port references through each rebuild.
#[test]
fn remap_block_interfaces_after_unrolling_and_inlining() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package ports
fn step(i: bits[8] id=1, acc: bits[8] id=2) -> bits[8] {
  ret next: bits[8] = add(acc, i, id=3)
}
block child(x: bits[8], y: bits[8]) {
  x: bits[8] = input_port(name=x, id=4)
  tmp: bits[8] = identity(x, id=5)
  y: () = output_port(tmp, name=y, id=6)
}
top block dut(clk: clock, rst: bits[1], x: bits[8], unused: bits[1], y: ((), ())) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  reg r(bits[8], reset_value=1)
  instantiation u(block=child, kind=block)
  x: bits[8] = input_port(name=x, id=7)
  tmp: bits[8] = identity(x, id=8)
  rst: bits[1] = input_port(name=rst, id=9)
  q: bits[8] = register_read(register=r, id=10)
  next: bits[8] = counted_for(tmp, trip_count=2, stride=1, body=step, id=11)
  w: () = register_write(next, register=r, reset=rst, id=12)
  drive: () = instantiation_input(next, instantiation=u, port_name=x, id=13)
  through: bits[8] = instantiation_output(instantiation=u, port_name=y, id=14)
  unused: bits[1] = input_port(name=unused, id=15)
  pair: ((), ()) = tuple(w, drive, id=16)
  y: () = output_port(pair, name=y, id=17)
}"#;
    let mut package = Parser::new(ir).parse_and_verify_package()?;
    let Some(PackageMember::Block(mut dut)) = package.members.pop() else {
        panic!("expected dut")
    };
    let Some(PackageMember::Block(mut child)) = package.members.pop() else {
        panic!("expected child")
    };
    optimize_block_graphs_for_jit(&mut package, &mut dut, std::slice::from_mut(&mut child))?;
    assert!(!child.nodes.iter().any(|n| n.text_id == 5));
    assert_eq!(
        dut.reset.as_ref().map(|r| r.port),
        dut.get_input_port("rst")
    );
    assert!(dut.get_input_port("unused").is_some());
    assert!(dut.register_accesses().read("r").is_ok());
    assert!(dut.nodes.iter().any(|n| n.text_id == 14));
    assert!(!dut.nodes.iter().any(|n| n.payload.callee_name().is_some()));
    let y = dut.output_value(dut.get_output_port("y").ok_or("missing y")?);
    let NodePayload::Tuple(args) = &dut.get_node(y).payload else {
        panic!("expected tuple of unit results")
    };
    assert_eq!(
        args.iter()
            .map(|&n| dut.get_node(n).text_id)
            .collect::<Vec<_>>(),
        [12, 13]
    );
    package
        .members
        .extend([PackageMember::Block(child), PackageMember::Block(dut)]);
    verify_package(&package)?;
    Ok(())
}

#[test]
fn scalar_rewrites_preserve_batch_selection() {
    // Reassociating these XORs would drop the map below the work cutoff.
    check_mapped_function(|_| "xor");
    // The pre-map simplifier would eliminate the repeated ANDs entirely.
    check_mapped_function(|_| "and");
}

#[test]
fn already_mapped_function_with_a_partial_final_word() {
    check_mapped_function(|i| if i % 2 == 0 { "add" } else { "xor" });
}

fn check_mapped_function(operation: impl Fn(usize) -> &'static str) {
    let mut ir = String::from("package array\nfn mix(x: bits[13] id=1) -> bits[13] {\n");
    let mut source = String::from("x");
    for i in 2..=19 {
        let op = operation(i);
        let ret = if i == 19 { "ret " } else { "" };
        writeln!(ir, "  {ret}v{i}: bits[13] = {op}({source}, x, id={i})").unwrap();
        source = format!("v{i}");
    }
    ir.push_str(
        r#"}
top fn f(xs: bits[13][67] id=20) -> bits[13][67] {
  ret ys: bits[13][67] = map(xs, to_apply=mix, id=21)
}"#,
    );
    let package = Parser::new(&ir).parse_and_validate_package().unwrap();
    let compiler = PirFunctionCompiler::compile_package(&package).unwrap();
    if crate::batch::SUPPORTED {
        assert_eq!(compiler.batched_sites, 67);
    }
    for seed in 0..8 {
        let elements: Vec<_> = (0..67)
            .map(|i| IrValue::make_ubits(13, (i * 73 + seed * 1311) % 8192).unwrap())
            .collect();
        let inputs = [IrValue::make_array(&elements).unwrap()];
        let expected = xlsynth_pir::ir_eval::eval_fn_in_package_value(
            &package,
            package.get_top_fn().unwrap(),
            &inputs,
        );
        assert_eq!(compiler.run_ir_values(&inputs).unwrap(), expected);
    }
}

#[test]
fn map_reuses_array_storage_instead_of_per_invoke_scratch() {
    if !crate::batch::SUPPORTED {
        return;
    }
    let count = 67;
    let ir = repeated_calls(13, 13, "sub", count, 5, false).unwrap();
    let package = Parser::new(&ir).parse_and_validate_package().unwrap();
    let block = CompiledBlock::compile(&package, "dut").unwrap();
    assert_eq!(block.compiler.batched_sites, 2 * count);
    // Two waves of native u32 inputs and u16 results, one final concat,
    // plus one argument pointer and alignment padding per map.
    let arrays = 2 * count * (size_of::<u32>() + size_of::<u16>());
    let concat = (13 * count).div_ceil(64) * size_of::<u64>();
    let overhead = 2 * (size_of::<usize>() + size_of::<u64>());
    let bytes = block.compiler.scratch_byte_count();
    assert!(bytes <= arrays + concat + overhead, "used {bytes} bytes");
}

/// The first array feeds two destinations. The second has no output users.
#[test]
fn aggregate_stores_need_no_intermediate_result_tuple() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package stores
top block dut(clk: clock, x: bits[64], y: bits[64], out: bits[64][2]) {
  reg saved(bits[64][2])
  reg unseen(bits[64][2])
  x: bits[64] = input_port(name=x, id=1)
  y: bits[64] = input_port(name=y, id=2)
  prev_saved: bits[64][2] = register_read(register=saved, id=8)
  prev_unseen: bits[64][2] = register_read(register=unseen, id=9)
  xy: bits[64][2] = array(x, y, id=3)
  yx: bits[64][2] = array(y, x, id=4)
  a: () = register_write(xy, register=saved, id=5)
  b: () = register_write(yx, register=unseen, id=6)
  out: () = output_port(xy, name=out, id=7)
}"#;
    let package = Parser::new(ir).parse_package().map_err(|e| e.to_string())?;
    let code = CompiledBlock::compile(&package, "dut")?;
    assert_eq!(code.compiler.scratch_byte_count(), 0);
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    sim.tick(&[IrValue::make_ubits(64, 7)?, IrValue::make_ubits(64, 42)?])?;
    let xy = IrValue::parse_typed("[bits[64]:7, bits[64]:42]")?;
    let yx = IrValue::parse_typed("[bits[64]:42, bits[64]:7]")?;
    assert_eq!(sim.output(0)?, xy);
    assert_eq!(sim.snapshot()?.values(), [xy, yx]);
    Ok(())
}

/// An array that already occupies an output has to survive its final graph
/// use, even if an array_update could otherwise consume it in place.
#[test]
fn stores_remain_live_after_the_last_graph_use() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package stores
top block dut(x: bits[8], y: bits[8], orig: bits[8][2], after: bits[8]) {
  x: bits[8] = input_port(name=x, id=1)
  y: bits[8] = input_port(name=y, id=2)
  xy: bits[8][2] = array(x, y, id=3)
  zero: bits[1] = literal(value=0, id=4)
  yy: bits[8][2] = array_update(xy, y, indices=[zero], id=5)
  first: bits[8] = array_index(yy, indices=[zero], id=6)
  orig: () = output_port(xy, name=orig, id=7)
  after: () = output_port(first, name=after, id=8)
}"#;
    let package = Parser::new(ir).parse_package().map_err(|e| e.to_string())?;
    let code = CompiledBlock::compile(&package, "dut")?;
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    sim.tick(&[IrValue::make_ubits(8, 7)?, IrValue::make_ubits(8, 42)?])?;
    assert_eq!(
        sim.output(0)?,
        IrValue::parse_typed("[bits[8]:7, bits[8]:42]")?
    );
    assert_eq!(sim.output(1)?, IrValue::make_ubits(8, 42)?);
    Ok(())
}

/// The first tuple field drives both a port and next state. Its producer
/// changes twice as the inner and outer calls are inlined.
#[test]
fn nested_tuple_calls_share_register_and_output_roots() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package nested
fn pair(q: bits[8] id=1, x: bits[8] id=2) -> (bits[8], bits[8]) {
  sum: bits[8] = add(q, x, id=3)
  ret fields: (bits[8], bits[8]) = tuple(sum, q, id=4)
}
fn advance(q: bits[8] id=5, x: bits[8] id=6) -> (bits[8], bits[8]) {
  ret result: (bits[8], bits[8]) = invoke(q, x, to_apply=pair, id=7)
}
top block dut(clk: clock, x: bits[8], next: bits[8], prev: bits[8]) {
  reg r(bits[8])
  x: bits[8] = input_port(name=x, id=8)
  q: bits[8] = register_read(register=r, id=9)
  both: (bits[8], bits[8]) = invoke(q, x, to_apply=advance, id=10)
  d: bits[8] = tuple_index(both, index=0, id=11)
  old: bits[8] = tuple_index(both, index=1, id=12)
  w: () = register_write(d, register=r, id=13)
  next: () = output_port(d, name=next, id=14)
  prev: () = output_port(old, name=prev, id=15)
}"#;
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let code = CompiledBlock::compile(&package, "dut")?;
    // Either uninlined tuple return would require a result buffer.
    assert_eq!(code.compiler.scratch_byte_count(), 0);
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    let oracle = BlockEvaluator::prepare(&package, "dut")?;
    let mut state = oracle.initial_state(RegisterInit::AllZeros)?;
    for x in [254, 3, 7] {
        let inputs = [IrValue::make_ubits(8, x)?];
        let expected = oracle.step(&state, &inputs)?;
        sim.tick(&inputs)?;
        assert_eq!(
            [sim.output(0)?, sim.output(1)?],
            expected.outputs.as_slice()
        );
        state = expected.next_state;
        assert_eq!(sim.snapshot()?.values(), state.values());
    }
    Ok(())
}

#[test]
fn inlining_preserves_events_in_ignored_arguments() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package eager
fn observe(x: bits[1] id=1) -> bits[1] {
  hit: () = cover(x, label="seen", id=2)
  ret other: bits[1] = not(x, id=3)
}
fn first(x: bits[1] id=4, unused: bits[1] id=5) -> bits[1] {
  ret keep: bits[1] = identity(x, id=6)
}
top block dut(clk: clock, x: bits[1], out: bits[1]) {
  x: bits[1] = input_port(name=x, id=7)
  arg: bits[1] = invoke(x, to_apply=observe, id=8)
  result: bits[1] = invoke(x, arg, to_apply=first, id=9)
  out: () = output_port(result, name=out, id=10)
}"#;
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let code = CompiledBlock::compile(&package, "dut")?;
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    let oracle = BlockEvaluator::prepare(&package, "dut")?;
    let state = oracle.initial_state(RegisterInit::AllZeros)?;
    for x in [false, true, true] {
        let inputs = [IrValue::bool(x)];
        let expected = oracle.step(&state, &inputs)?;
        let events = sim.tick(&inputs)?;
        assert_eq!(sim.output(0)?, expected.outputs[0]);
        assert_eq!(events.cover_counts, expected.cover_counts);
        if x {
            assert!(matches!(&events.cover_counts[..], [hit] if hit.count == 1));
        }
    }
    Ok(())
}
