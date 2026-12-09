// SPDX-License-Identifier: Apache-2.0

/// State of the N delay stages. The least significant bit of valid and the
/// least significant W-bit word of data belong to stage 1.
pub struct State<W: u32, N: u32> { valid: bits[N], data: bits[W * N] }

/// Tap 0 is the live input. Tap i occupies bit i of out_valid_stages and the
/// W-bit word beginning at i * W in out_stages. The final tap drives out_valid
/// and out_data (the Bedrock RTL port named out).
pub struct Output<W: u32, N: u32> {
    out_valid: bool,
    out_data: bits[W],
    out_valid_stages: bits[N + 1],
    out_stages: bits[W * (N + 1)],
}

/// Computes the live taps and advances the stages before any reset of validity.
pub fn transfer<W: u32, N: u32, FIRST_STAGE_UNGATED: bool = {false}>
    (state: State<W, N>, in_valid: bool, in_data: bits[W]) -> (Output<W, N>, State<W, N>) {
    const_assert!(W >= 1);
    let out_valid_stages = state.valid ++ in_valid;
    let out_stages = state.data ++ in_data;
    let output = Output<W, N> {
        out_valid: out_valid_stages[N+:u1],
        out_data: out_stages[(N * W)+:bits[W]],
        out_valid_stages,
        out_stages,
    };
    let data = for (i, data): (u32, bits[W * N]) in 0..N {
        if out_valid_stages[i+:u1] || (FIRST_STAGE_UNGATED && i == 0) {
            bit_slice_update(data, i * W, out_stages[(i * W)+:bits[W]])
        } else {
            data
        }
    }(state.data);
    let valid = out_valid_stages as bits[N];
    (output, State<W, N> { valid, data })
}

/// Standalone DSLX API. The BX delay calls `transfer` and resets its valid register.
///
/// Transition function for br_delay_valid. Given the before-state and inputs,
/// returns the output taps for that state and the after-state.
///
/// Each stage takes its predecessor's payload if the predecessor is valid and
/// otherwise keeps its own. FIRST_STAGE_UNGATED makes the first stage take
/// in_data on every transition. With rst set, all after-state valid bits clear
/// and the payloads follow the same update rule. With N == 0, the input is the only tap.
pub fn delay_valid_step<W: u32, N: u32, FIRST_STAGE_UNGATED: bool = {false}>
    (state: State<W, N>, rst: bool, in_valid: bool, in_data: bits[W])
    -> (Output<W, N>, State<W, N>) {
    let (output, next) = transfer<W, N, FIRST_STAGE_UNGATED>(state, in_valid, in_data);
    let valid = if rst { 0 } else { next.valid };
    (output, State<W, N> { valid, ..next })
}

/// Checks each tap and the after-state against the predecessor in the before-state.
/// Reset overrides the valid update and leaves the data enable in effect.
fn stages_match<W: u32, N: u32, FIRST_STAGE_UNGATED: bool>
    (state: State<W, N>, rst: bool, in_valid: bool, in_data: bits[W]) -> bool {
    let (output, next) = delay_valid_step<W, N, FIRST_STAGE_UNGATED>(state, rst, in_valid, in_data);
    let (last_valid, last_data, matched) =
        for (i, (prev_valid, prev_data, matched)): (u32, (bool, bits[W], bool)) in 0..N {
            let valid = (state.valid >> i) as bool;
            let data = (state.data >> (i * W)) as bits[W];
            let expected =
                if prev_valid || (FIRST_STAGE_UNGATED && i == 0) { prev_data } else { data };
            let matched = matched && output.out_valid_stages[(i + 1)+:u1] == valid &&
                          output.out_stages[((i + 1) * W)+:bits[W]] == data &&
                          ((next.valid >> i) as bool) == (!rst && prev_valid) &&
                          ((next.data >> (i * W)) as bits[W]) == expected;
            (valid, data, matched)
        }((
            in_valid, in_data,
            output.out_valid_stages[0+:u1] == in_valid && output.out_stages[0+:bits[W]] == in_data,
        ));
    matched && output.out_valid == last_valid && output.out_data == last_data
}

#[quickcheck(exhaustive)]
fn qc_bypass(rst: bool, in_valid: bool, in_data: u2) -> bool {
    let state = zero!<State<2, 0>>();
    stages_match<2, 0, false>(state, rst, in_valid, in_data) &&
    stages_match<2, 0, true>(state, rst, in_valid, in_data)
}

#[quickcheck(exhaustive)]
fn qc_two_stages(state: State<2, 2>, rst: bool, in_valid: bool, in_data: u2) -> bool {
    stages_match<2, 2, false>(state, rst, in_valid, in_data) &&
    stages_match<2, 2, true>(state, rst, in_valid, in_data)
}

#[quickcheck]
fn qc_wide_pipeline(state: State<32, 5>, rst: bool, in_valid: bool, in_data: u32) -> bool {
    stages_match<32, 5, false>(state, rst, in_valid, in_data) &&
    stages_match<32, 5, true>(state, rst, in_valid, in_data)
}
