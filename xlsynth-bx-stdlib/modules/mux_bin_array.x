// SPDX-License-Identifier: Apache-2.0

import mux_bin;

pub struct Output<M: u32, W: u32> { out_data: bits[W][M], out_valid: bits[M] }

/// Matches Bedrock RTL's br_mux_bin_array. Each output selects independently
/// from the same inputs. A spare code clears only that lane's data and valid.
pub fn mux_bin_array<N: u32, M: u32, W: u32>
    (select: bits[mux_bin::select_width(N)][M], inputs: bits[W][N]) -> Output<M, W> {
    const_assert!(N >= 1 && M >= 1 && W >= 1);
    for (j, result): (u32, Output<M, W>) in 0..M {
        let lane = mux_bin::mux_bin(select[j], inputs);
        Output<M, W> {
            out_data: update(result.out_data, j, lane.out_data),
            out_valid: bit_slice_update(result.out_valid, j, lane.out_valid),
        }
    }(zero!<Output<M, W>>())
}

/// Decode each selector against every input index, including repeated
/// selections and valid inputs whose data happens to be zero.
fn matches_decode<N: u32, M: u32, W: u32>
    (select: bits[mux_bin::select_width(N)][M], inputs: bits[W][N]) -> bool {
    let result = mux_bin_array(select, inputs);
    for (j, ok): (u32, bool) in 0..M {
        let (data, valid) = for (i, (word, hit)): (u32, (bits[W], bool)) in 0..N {
            if (select[j] as u32) == i { (inputs[i], true) } else { (word, hit) }
        }((bits[W]:0, false));
        ok && result.out_data[j] == data && result.out_valid[j+:u1] == valid
    }(true)
}

#[quickcheck(exhaustive)]
fn qc_single_input(select: u1[2], inputs: u3[1]) -> bool { matches_decode(select, inputs) }

#[quickcheck(exhaustive)]
fn qc_spare_code(select: u2[2], inputs: u2[3]) -> bool { matches_decode(select, inputs) }

#[quickcheck]
fn qc_more_outputs_than_inputs(select: u2[5], inputs: u8[4]) -> bool {
    matches_decode(select, inputs)
}
