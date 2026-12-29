// SPDX-License-Identifier: Apache-2.0

//! Exercise the boundary between loop expansion, constant index analysis and
//! packed RTL. The reference interpreter always sees the original loop.

use std::fmt::Write;
use xlsynth_codegen::{BlockCodegenOptions, Layout, inline_invokes_for_codegen};
use xlsynth_pir::ir::Package;

use crate::semantics::Trace;
use crate::{emit, parse_reference, vastly};

/// One loop, its pre-expansion PIR expectations and the RTL to replay.
struct Case {
    package: Package,
    trace: Trace,
    rtl: String,
}

/// Return the entire loop carry so that copying the wrong untouched range
/// is just as visible as writing the wrong element.
fn loop_ir(dynamic: bool, mut pick: impl FnMut(usize) -> usize) -> String {
    let index = ["i", "wide", "shifted", "masked_index"][pick(4)];
    let rank = 1 + pick(3);
    let depth = 1 + pick(rank);
    let axis = pick(depth);
    let lengths = [8 - pick(8), 4 - pick(4), 2 - pick(2)];
    let length = lengths[axis];
    let leaf = [
        "bits[8]",
        "bits[1]",
        "bits[17]",
        "bits[65]",
        "(bits[3], bits[8])",
        "(bits[1], bits[7][2])",
    ][pick(6)];
    // XLS types spell the outermost array dimension last. Stopping the
    // index path early replaces a whole subarray rather than a single leaf.
    let array_type = |start: usize| {
        lengths[start..rank]
            .iter()
            .rev()
            .fold(leaf.to_owned(), |ty, n| format!("{ty}[{n}]"))
    };
    let array = array_type(0);
    let element = array_type(depth);
    let stride = [1, 0, 2, 3][pick(4)];
    let trips = match pick(11) {
        0 => length,
        1 => length + 1,
        n => n - 2,
    };
    let width = [129, 9, 31, 64, 65, 257][pick(6)];
    let offset = match pick(5) {
        0 => "0".to_owned(),
        1 => (length - 1).to_string(),
        2 => length.to_string(),
        // Truncating 2^128 to a host integer would update element zero.
        3 if width >= 129 => "0x100000000000000000000000000000000".to_owned(),
        _ => (length / 2).to_string(),
    };
    let positions = [pick(8), pick(4), pick(2)];

    // Keep the induction variable on one axis of a mixed path. For a
    // single-index update the runtime coordinate replaces it entirely.
    let mut literals = String::new();
    let mut path = Vec::new();
    for (d, &size) in lengths[..depth].iter().enumerate() {
        if dynamic && d == (axis + 1) % depth {
            path.push("coord".to_owned());
        } else if d == axis {
            path.push(index.to_owned());
        } else {
            let value = positions[d] % size;
            let id = 14 + d;
            writeln!(
                literals,
                "  c{d}: bits[129] = literal(value={value}, id={id})"
            )
            .unwrap();
            path.push(format!("c{d}"));
        }
    }
    let indices = path.join(", ");
    // Vary the replacement with the induction value to expose swapped writes.
    // The low three bits always address one of the eight source lanes.
    format!(
        r#"package update_loop

fn body(i: bits[8] id=1, carry: {array} id=2, values: {element}[8] id=3, coord: bits[3] id=4) -> {array} {{
  wide: bits[{width}] = zero_ext(i, new_bit_count={width}, id=5)
  offset: bits[{width}] = literal(value={offset}, id=6)
  shifted: bits[{width}] = add(wide, offset, id=7)
  zero: bits[3] = literal(value=0, id=8)
  masked: bits[3] = and(coord, zero, id=9)
  extended: bits[{width}] = zero_ext(masked, new_bit_count={width}, id=10)
  masked_index: bits[{width}] = or(shifted, extended, id=11)
  lane: bits[3] = bit_slice(i, start=0, width=3, id=12)
  value: {element} = array_index(values, indices=[lane], id=13)
{literals}  ret updated: {array} = array_update(carry, value, indices=[{indices}], id=17)
}}

top block update_loop(data: {array}, values: {element}[8], coord: bits[3], out: {array}) {{
  data: {array} = input_port(name=data, id=18)
  values: {element}[8] = input_port(name=values, id=19)
  coord: bits[3] = input_port(name=coord, id=20)
  result: {array} = counted_for(data, trip_count={trips}, stride={stride}, body=body, invariant_args=[values, coord], id=21)
  out: () = output_port(result, name=out, id=22)
}}
"#
    )
}

/// Missing choices default to a full, unit-stride fill. Mutating the suffix
/// changes the stimulus without changing the circuit or its presentation.
fn generate(data: &[u8]) -> Case {
    let mut bytes = data.iter();
    let mut pick = |n: usize| usize::from(bytes.next().copied().unwrap_or_default()) % n;
    let dynamic = pick(5) == 4;
    let ir = loop_ir(dynamic, &mut pick);
    let flags = pick(64);
    let seed = *blake3::hash(bytes.as_slice()).as_bytes();
    let package = parse_reference(&ir);
    let trace = Trace::with_seed(&package, seed);
    let expanded = inline_invokes_for_codegen(package.clone(), None)
        .unwrap_or_else(|error| panic!("could not unroll loop: {error}\n{ir}"));
    let options = BlockCodegenOptions {
        layout: if flags & 1 == 0 {
            Layout::None
        } else {
            Layout::Pipeline
        },
        separate_lines: flags & 2 != 0,
        max_inline_depth: flags >> 2,
        ..Default::default()
    };
    let rtl = emit(&expanded, &options);
    if !dynamic {
        assert_eq!(
            rtl.matches("for (genvar ").count(),
            0,
            "constant update generated a loop\n{ir}\n{rtl}"
        );
    }
    Case {
        package,
        trace,
        rtl,
    }
}

/// Check the entire resulting array, including untouched ranges, on every
/// input.
pub fn check(data: &[u8]) {
    let case = generate(data);
    if let Err(error) = vastly::check_combo_trace(&case.rtl, &case.trace) {
        panic!(
            "PIR/Vastly mismatch: {error}\nIR:\n{}\nRTL:\n{}",
            case.package, case.rtl
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iverilog;
    use rand::{RngCore, SeedableRng, rngs::StdRng};

    #[test]
    fn unrolled_updates_match_original_loop_in_both_simulators() {
        let mut rng = StdRng::seed_from_u64(0);
        for len in 0..=24 {
            let mut bytes = vec![0; len];
            rng.fill_bytes(&mut bytes);
            let case = generate(&bytes);
            vastly::check_combo_trace(&case.rtl, &case.trace).unwrap();
            iverilog::assert_rtl_trace(&case.package, &case.rtl, None, &case.trace).unwrap();
        }
    }
}
