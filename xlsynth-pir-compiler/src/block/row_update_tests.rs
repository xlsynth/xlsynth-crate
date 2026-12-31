// SPDX-License-Identifier: Apache-2.0

use std::fmt::Write;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvaluator, RegisterInit};
use xlsynth_pir::ir_parser::Parser;

use super::{BlockCompilation, row_updates};

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

/// Compare the selected storage and both ways of clocking a block against PIR.
fn compare_edges(ir: &str, drives: &[Vec<IrValue>], in_place: bool) -> Result {
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let code = BlockCompilation::prepare(&package, "dut")?.compile()?;
    assert_eq!(code.storage.in_place, [in_place]);
    let oracle = BlockEvaluator::prepare(&package, "dut")?;
    let init = RegisterInit::Random { seed: 72 };
    let mut state = oracle.initial_state(init.clone())?;
    let mut sim = code.new_continuation(init)?;
    for (i, inputs) in drives.iter().enumerate() {
        let expected = oracle.step(&state, inputs)?;
        if i % 2 == 0 {
            sim.settle(inputs)?;
            assert_eq!(sim.snapshot()?.values(), state.values());
            sim.commit()?;
        } else {
            sim.tick(inputs)?;
        }
        for (port, output) in expected.outputs.iter().enumerate() {
            assert_eq!(&sim.output(port)?, output);
        }
        state = expected.next_state;
        assert_eq!(sim.snapshot()?.values(), state.values());
    }
    Ok(())
}

/// The wide rows may borrow each other's storage. One row is always held,
/// and the two enabled rows use opposite polarities.
#[test]
fn reconstruct_rows_with_independent_enables() -> Result {
    let ir = r#"package rows
top block dut(clk: clock, a: bits[1], b: bits[1], out: bits[128][3]) {
  reg mem(bits[128][3])
  a: bits[1] = input_port(name=a, id=1)
  b: bits[1] = input_port(name=b, id=2)
  old: bits[128][3] = register_read(register=mem, id=3)
  i: bits[128] = literal(value=0, id=4)
  j: bits[2] = literal(value=1, id=5)
  k: bits[2] = literal(value=2, id=6)
  x: bits[128] = array_index(old, indices=[i], id=7)
  y: bits[128] = array_index(old, indices=[j], id=8)
  z: bits[128] = array_index(old, indices=[k], id=9)
  u: bits[128] = sel(a, cases=[x, z], id=10)
  v: bits[128] = sel(b, cases=[x, z], id=11)
  next: bits[128][3] = array(u, y, v, id=12)
  write: () = register_write(next, register=mem, id=13)
  out: () = output_port(old, name=out, id=14)
}"#;
    let drives = [[true, false], [false, true], [true, true], [false, false]]
        .map(|bits| bits.map(IrValue::bool).to_vec());
    compare_edges(ir, &drives, true)?;
    // A read from another position is a copy, even for a disabled write.
    compare_edges(
        &ir.replace("array(u, y, v", "array(u, x, v"),
        &drives,
        false,
    )
}

/// Repeated conditional updates used to duplicate the prefix at every
/// select. This exceeds the tree matcher budget unless each base is seen once.
#[test]
fn guarded_chain_reads_the_right_version() -> Result {
    let mut ir = String::from(
        r#"package chain
top block dut(clk: clock, mask: bits[12], i: bits[2], out: bits[8]) {
  reg mem(bits[8][3])
  mask: bits[12] = input_port(name=mask, id=1)
  i: bits[2] = input_port(name=i, id=2)
  a0: bits[8][3] = register_read(register=mem, id=3)
"#,
    );
    for n in 0..12 {
        let id = 4 + n * 4;
        writeln!(
            ir,
            r#"  en{n}: bits[1] = bit_slice(mask, start={n}, width=1, id={id})
  d{n}: bits[8] = literal(value={n}, id={})
  w{n}: bits[8][3] = array_update(a{n}, d{n}, indices=[i], id={})
  a{}: bits[8][3] = sel(en{n}, cases=[a{n}, w{n}], id={})"#,
            id + 1,
            id + 2,
            n + 1,
            id + 3
        )?;
    }
    ir.push_str(
        r#"  mid: bits[8] = array_index(a6, indices=[i], id=52)
  out: () = output_port(mid, name=out, id=53)
  write: () = register_write(a12, register=mem, id=54)
}"#,
    );
    let mut drives = Vec::new();
    for (mask, index) in [(0xfff, 1), (0, 1), (0x240, 0), (0x123, 3), (0x020, 2)] {
        drives.push(vec![
            IrValue::make_ubits(12, mask)?,
            IrValue::make_ubits(2, index)?,
        ]);
    }
    compare_edges(&ir, &drives, true)
}

/// When the old row and select have independent users, the write can
/// skip the store without changing either output. Reading another index
/// or an earlier version must still perform the copy.
#[test]
fn row_hold_requires_the_exact_version_and_indices() -> Result {
    for (read, index, guarded) in [
        ("first", "i", true),
        ("first", "j", false),
        ("old", "i", false),
    ] {
        let ir = format!(
            r#"package rows
top block dut(clk: clock, en: bits[1], i: bits[1], j: bits[1], prev: bits[8], row: bits[8]) {{
  reg mem(bits[8][2][2])
  en: bits[1] = input_port(name=en, id=1)
  i: bits[1] = input_port(name=i, id=2)
  j: bits[1] = input_port(name=j, id=3)
  old: bits[8][2][2] = register_read(register=mem, id=4)
  d: bits[8] = literal(value=42, id=5)
  first: bits[8][2][2] = array_update(old, d, indices=[i, j], id=6)
  x: bits[8] = array_index({read}, indices=[{index}, j], assumed_in_bounds=true, id=7)
  zero: bits[8] = literal(value=0, id=8)
  selected: bits[8] = sel(en, cases=[zero, x], id=9)
  next: bits[8][2][2] = array_update(first, selected, indices=[i, j], id=10)
  write: () = register_write(next, register=mem, id=11)
  prev: () = output_port(x, name=prev, id=12)
  row: () = output_port(selected, name=row, id=13)
}}"#
        );
        let package = Parser::new(&ir)
            .parse_and_validate_package()
            .map_err(|e| e.to_string())?;
        let compilation = BlockCompilation::prepare(&package, "dut")?;
        let graph = compilation.plan.graph();
        let update = row_updates::match_update(graph, graph.results[2]).ok_or("missing update")?;
        assert_eq!(update.guard.map(|g| g.when), guarded.then_some(false));
        let drives = [
            [true, false, true],
            [false, true, false],
            [true, true, false],
        ]
        .map(|bits| bits.map(IrValue::bool).to_vec());
        compare_edges(&ir, &drives, true)?;
    }
    Ok(())
}
