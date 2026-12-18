// SPDX-License-Identifier: Apache-2.0

//! Compare cold calls, exact repeats and single-lane changes with the PIR
//! interpreter. One block uses the same function as a scalar and in a map.

#![no_main]

#[path = "../../tests/common/block_equiv.rs"]
pub mod block_equiv;

use std::fmt::Write;

use libfuzzer_sys::fuzz_target;
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::RegisterInit;
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::ir_random::{DepletableBytes, EntropySource};

fuzz_target!(|data: &[u8]| {
    let seed = DepletableBytes::new(data).take_u64();
    let [length, size, ..] = seed.to_le_bytes();
    let lanes = 64 + usize::from(length % 66);
    let width = 2 + usize::from(size % 11);
    let mut rng = StdRng::seed_from_u64(seed >> 16);
    let ir = block_ir(&mut rng, width, lanes).unwrap();
    let pkg = Parser::new(&ir).parse_and_validate_package().unwrap();

    let bits = |x| IrValue::make_ubits(width, x).unwrap();
    let mut xs = vec![bits(0); lanes];
    let mut clocks = Vec::new();
    let mut scalar = 0;
    for i in 0..4 {
        match i {
            0 => {} // A cold zero key must miss.
            1 => scalar = rng.gen_range(1..1 << width),
            2 => {
                // Change the port but keep the sliced argument identical.
                // This forces a scalar memo hit past the dependency guard.
                scalar |= 1 << width;
                xs[lanes - 1] = bits(1);
            }
            _ => xs[rng.gen_range(0..64)] = bits(2),
        }
        let port = IrValue::make_ubits(width + 1, scalar).unwrap();
        let inputs = vec![port, IrValue::make_array(&xs).unwrap()];
        // After a new scalar, the second tick sees the updated register.
        // Only the third can reuse the entire tick.
        clocks.extend([inputs.clone(), inputs.clone(), inputs]);
    }
    let compiled =
        block_equiv::compare_block(&pkg, "dut", RegisterInit::AllZeros, &clocks, |_| false);
    if let Some(count) = compiled.memoized_sites() {
        assert_eq!(count, 2, "expected a scalar and a batched site\n{ir}");
    }
});

/// Each operation in mix is invertible, so changing any bit passed to
/// mix must change its output. Keep the body large enough to opt into reuse.
fn block_ir(rng: &mut StdRng, width: usize, lanes: usize) -> Result<String, std::fmt::Error> {
    let port_width = width + 1;
    let mut ir = format!(
        r#"package memo
fn mix(x: bits[{width}] id=1) -> bits[{width}] {{
  k: bits[{width}] = literal(value=1, id=2)
  v0: bits[{width}] = xor(x, k, id=3)
"#
    );
    for i in 1..=256 {
        let op = ["add", "sub", "xor"].choose(rng).unwrap();
        let ret = if i == 256 { "ret " } else { "" };
        writeln!(
            ir,
            "  {ret}v{i}: bits[{width}] = {op}(v{}, k, id={})",
            i - 1,
            i + 3
        )?;
    }
    writeln!(
        ir,
        r#"}}
top block dut(clk: clock, s: bits[{port_width}], a: bits[{width}][{lanes}], q: bits[{width}], r: bits[{width}][{lanes}]) {{
  reg prev(bits[{width}])
  s: bits[{port_width}] = input_port(name=s, id=260)
  a: bits[{width}][{lanes}] = input_port(name=a, id=261)
  arg: bits[{width}] = bit_slice(s, start=0, width={width}, id=268)
  v: bits[{width}] = invoke(arg, to_apply=mix, id=262)
  vs: bits[{width}][{lanes}] = map(a, to_apply=mix, id=263)
  old: bits[{width}] = register_read(register=prev, id=266)
  w: () = register_write(v, register=prev, id=267)
  q: () = output_port(old, name=q, id=264)
  r: () = output_port(vs, name=r, id=265)
}}"#
    )?;
    Ok(ir)
}
