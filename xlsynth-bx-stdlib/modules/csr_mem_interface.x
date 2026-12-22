// SPDX-License-Identifier: Apache-2.0

import mux_onehot;
import ram_addr_decoder;

/// A single 1RW memory access. Addressing is in memory words, not CSR bytes.
pub struct Request<D: u32, W: u32> {
    addr: bits[ram_addr_decoder::addr_width(D)],
    wr_data: bits[W],
    wr_strb: bits[W / 8],
    wr_en: bool,
}

/// One abortable request slot, a local response and optional pipeline stages.
/// C and W are the CSR and memory data widths. D is the memory depth in words.
pub struct State<C: u32, D: u32, W: u32, REGISTER_MEM_OUTPUTS: bool, REGISTER_RESPONSE_OUTPUTS: bool> {
    valid: bool,
    request: Request<D, W>,
    bypass_valid: bool,
    bypass_error: bool,
    write_ack: bits[(!REGISTER_MEM_OUTPUTS) as u32],
    resp_valid: bits[REGISTER_RESPONSE_OUTPUTS as u32],
    resp_rdata: bits[C * (REGISTER_RESPONSE_OUTPUTS as u32)],
    resp_slverr: bits[REGISTER_RESPONSE_OUTPUTS as u32],
}

/// Read data is meaningful only for read responses. A registered response
/// holds the last read data across writes, errors without reads and idle cycles.
pub struct Output<C: u32, D: u32, W: u32> {
    resp_valid: bool,
    resp_rdata: bits[C],
    resp_slverr: bool,
    resp_decerr: bool,
    mem_access_valid: bool,
    mem_access_addr: bits[ram_addr_decoder::addr_width(D)],
    mem_access_wr_en: bool,
    mem_access_wr_data: bits[W],
    mem_access_wr_strb: bits[W / 8],
}

/// Strobes select the write lane independently of the byte address. Return
/// the memory payload and whether to respond locally, with or without error.
fn decode<A: u32, C: u32, D: u32, W: u32, ENABLE_PARTIAL_WRITES: bool>
    (write: bool, addr: bits[A], data: bits[C], strb: bits[C / 8]) -> (Request<D, W>, bool, bool) {
    const_assert!(C == 32 || C == 64);
    const_assert!(W >= 8 && W <= C && (W & (W - 1)) == 0);
    const B = W / 8;
    const N = C / W;
    const OFFSET = ceillog2(B);
    const_assert!(A >= 1 && D >= 1 && A >= ceillog2(D) + OFFSET);

    // Both arrays use the same DSLX lane order, including the singleton
    // case where the Bedrock mux passes the input through unconditionally.
    let groups = strb as bits[B][N];
    let (lanes, partial) = for (i, (lanes, partial)): (u32, (bits[N], bool)) in 0..N {
        let active = or_reduce(groups[i]);
        (bit_slice_update(lanes, i, active), partial || (active && !and_reduce(groups[i])))
    }((0, false));
    let multiple = (lanes & (lanes - 1)) != 0;
    let misaligned = (addr as bits[OFFSET]) != 0;
    let error = misaligned || (write && (multiple || (partial && !ENABLE_PARTIAL_WRITES)));
    let bypass = error || (write && strb == 0);
    // Zero-extend for a depth-one memory with only byte offset bits.
    let request = Request<D, W> {
        addr: ((addr as bits[A + 1]) >> OFFSET) as bits[ram_addr_decoder::addr_width(D)],
        wr_data: mux_onehot::mux_onehot<N, W>(lanes, data as bits[W][N]),
        wr_strb: mux_onehot::mux_onehot<N, B>(lanes, groups),
        wr_en: write,
    };
    (request, bypass, error)
}

/// Returns (outputs, next state) for br_csr_mem_interface. The caller
/// serializes CSR requests and supplies one return per accepted read.
/// Abort withdraws a stalled offer at the edge; it neither prevents a
/// simultaneous handshake nor filters late memory responses.
pub fn transfer
    <A: u32, C: u32, D: u32, W: u32, REGISTER_MEM_OUTPUTS: bool = {false},
     REGISTER_RESPONSE_OUTPUTS: bool = {false}, ENABLE_PARTIAL_WRITES: bool = {false}>
    (state: State<C, D, W, REGISTER_MEM_OUTPUTS, REGISTER_RESPONSE_OUTPUTS>, req_valid: bool,
     req_write: bool, req_addr: bits[A], req_wdata: bits[C], req_wstrb: bits[C / 8],
     req_abort: bool, mem_access_ready: bool, mem_read_data_valid: bool, mem_read_data: bits[W],
     mem_read_data_err: bool)
    -> (Output<C, D, W>, State<C, D, W, REGISTER_MEM_OUTPUTS, REGISTER_RESPONSE_OUTPUTS>) {
    let (request, bypass, error) =
        decode<A, C, D, W, ENABLE_PARTIAL_WRITES>(req_write, req_addr, req_wdata, req_wstrb);
    let push = req_valid && !bypass;
    let local = req_valid && bypass;

    // The unregistered path only captures a new request when stalled.
    let valid = state.valid || (!REGISTER_MEM_OUTPUTS && push);
    let access = if REGISTER_MEM_OUTPUTS || state.valid { state.request } else { request };
    let capture = push && (REGISTER_MEM_OUTPUTS || !mem_access_ready);
    let hold = valid && !mem_access_ready;
    let accepted_write = valid && mem_access_ready && access.wr_en;

    // A fall-through write needs an extra delay to break the path from
    // req_valid to resp_valid. Read returns have their own timing.
    let ack = if REGISTER_MEM_OUTPUTS { accepted_write } else { state.write_ack as bool };
    let respond = state.bypass_valid || mem_read_data_valid || ack;
    let slverr = if state.bypass_valid {
        state.bypass_error
    } else {
        mem_read_data_valid && mem_read_data_err
    };
    let words = bits[W][C / W]:[mem_read_data, ...];
    let rdata = words as bits[C];
    let output = Output<C, D, W> {
        resp_valid: if REGISTER_RESPONSE_OUTPUTS { state.resp_valid as bool } else { respond },
        resp_rdata: if REGISTER_RESPONSE_OUTPUTS {
            state.resp_rdata as bits[C]
        } else if mem_read_data_valid {
            rdata
        } else {
            0
        },
        resp_slverr: if REGISTER_RESPONSE_OUTPUTS { state.resp_slverr as bool } else { slverr },
        resp_decerr: false,
        mem_access_valid: valid,
        mem_access_addr: access.addr,
        mem_access_wr_en: access.wr_en,
        mem_access_wr_data: access.wr_data,
        mem_access_wr_strb: access.wr_strb,
    };
    const R = REGISTER_RESPONSE_OUTPUTS as u32;
    let next = State<C, D, W, REGISTER_MEM_OUTPUTS, REGISTER_RESPONSE_OUTPUTS> {
        valid: (hold || capture) && !req_abort,
        request: if capture { request } else { state.request },
        bypass_valid: local,
        bypass_error: if local { error } else { state.bypass_error },
        write_ack: accepted_write as bits[(!REGISTER_MEM_OUTPUTS) as u32],
        resp_valid: respond as bits[R],
        resp_rdata: if mem_read_data_valid { rdata as bits[C * R] } else { state.resp_rdata },
        resp_slverr: if respond { slverr as bits[R] } else { state.resp_slverr },
    };
    (output, next)
}
