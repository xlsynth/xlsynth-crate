// SPDX-License-Identifier: Apache-2.0

import mux_onehot;

/// The valid-qualified part of a CSR request. Abort travels independently.
#[derive(ToBits, FromBits)]
pub struct Request<A: u32, C: u32> {
    write: bool,
    addr: bits[A],
    wdata: bits[C],
    wstrb: bits[C / 8],
    privileged: bool,
    secure: bool,
}

/// Request and independently delayed abort at the end of one forward path.
pub struct Lane<A: u32, C: u32> { req_valid: bool, request: Request<A, C>, abort: bool }

/// The data, decode error and slave error travel under a single valid bit.
pub struct Reply<C: u32> { valid: bool, payload: bits[C + 2] }

/// Array element i and bit i always refer to the same downstream.
pub struct Output<A: u32, C: u32, N: u32> {
    upstream_resp_valid: bool,
    upstream_resp_rdata: bits[C],
    upstream_resp_decerr: bool,
    upstream_resp_slverr: bool,
    downstream_req_valid: bits[N],
    downstream_req_write: bits[N],
    downstream_req_addr: bits[A][N],
    downstream_req_wdata: bits[C][N],
    downstream_req_wstrb: bits[C / 8][N],
    downstream_req_privileged: bits[N],
    downstream_req_secure: bits[N],
    downstream_req_abort: bits[N],
}

/// Gate the selected lanes and schedule a local DECERR on a valid miss.
/// The caller supplies at most one selected lane on each valid request.
pub fn route<N: u32>(select_onehot: bits[N], valid: bool) -> (bits[N], bool) {
    const_assert!(N >= 1);
    (if valid { select_onehot } else { 0 }, valid && select_onehot == 0)
}

/// Transpose the forward lanes into the downstream ports. Leave the upstream
/// fields zero for BX to fill independently, so no request depends on a reply.
pub fn forward<A: u32, C: u32, N: u32>(lanes: Lane<A, C>[N]) -> Output<A, C, N> {
    const_assert!(A >= 1 && (C == 32 || C == 64) && N >= 1);
    for (i, p): (u32, Output<A, C, N>) in 0..N {
        let lane = lanes[i];
        let req = lane.request;
        Output<A, C, N> {
            downstream_req_valid: bit_slice_update(p.downstream_req_valid, i, lane.req_valid),
            downstream_req_write: bit_slice_update(p.downstream_req_write, i, req.write),
            downstream_req_addr: update(p.downstream_req_addr, i, req.addr),
            downstream_req_wdata: update(p.downstream_req_wdata, i, req.wdata),
            downstream_req_wstrb: update(p.downstream_req_wstrb, i, req.wstrb),
            downstream_req_privileged: bit_slice_update(
                p.downstream_req_privileged, i, req.privileged),
            downstream_req_secure: bit_slice_update(p.downstream_req_secure, i, req.secure),
            downstream_req_abort: bit_slice_update(p.downstream_req_abort, i, lane.abort),
            ..p
        }
    }(zero!<Output<A, C, N>>())
}

/// Select by returning valid, not the current request. The local DECERR
/// is an extra response lane even for a single downstream.
pub fn merge<C: u32, N: u32>(replies: Reply<C>[N], decerr: bool) -> Reply<C> {
    let (valids, words) = for (i, (mask, data)): (u32, (bits[N], bits[C + 2][N])) in 0..N {
        (bit_slice_update(mask, i, replies[i].valid), update(data, i, replies[i].payload))
    }((0, zero!<bits[C + 2][N]>()));
    let valid = decerr ++ valids;
    Reply<C> {
        valid: or_reduce(valid),
        payload: mux_onehot::mux_onehot(valid, words ++ [bits[C]:0 ++ true ++ false]),
    }
}
