// SPDX-License-Identifier: Apache-2.0

/// Selects an input word with Bedrock RTL's br_mux_onehot lane ordering.
///
/// A single lane passes through for either select value. For multiple lanes,
/// select bit i enables inputs[i], and all-zero select gives zero. Bedrock
/// expects at most one selected lane. Its synthesized logic and this routine
/// both OR the selected words for multi-hot inputs. With SIMULATION defined
/// and EnableAssertSelectOnehot disabled, the RTL drives X for that case.
pub fn mux_onehot<N: u32, W: u32>(select: bits[N], inputs: bits[W][N]) -> bits[W] {
    const_assert!(N >= 1 && W >= 1);
    if N == 1 { inputs[0] } else { one_hot_sel(select, inputs) }
}

/// Checks each output bit against the selected bits in its input column.
fn selected_columns_match<N: u32, W: u32>(select: bits[N], inputs: bits[W][N]) -> bool {
    const_assert!(N > 1);
    let output = mux_onehot(select, inputs);
    for (bit, valid): (u32, bool) in 0..W {
        let expected = for (lane, set): (u32, bool) in 0..N {
            set || (select[lane+:u1] && inputs[lane][bit+:u1])
        }(false);
        valid && output[bit+:u1] == expected
    }(true)
}

#[quickcheck(exhaustive)]
fn qc_mux_onehot_1x8(select: u1, input: u8) -> bool { mux_onehot(select, [input]) == input }

#[quickcheck(exhaustive)]
fn qc_mux_onehot_3x2(select: u3, inputs: u2[3]) -> bool { selected_columns_match(select, inputs) }

#[quickcheck]
fn qc_mux_onehot_5x32(select: u5, inputs: u32[5]) -> bool { selected_columns_match(select, inputs) }
