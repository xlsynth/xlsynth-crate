// SPDX-License-Identifier: Apache-2.0

import csr_demux as csr;

/// Every selected bit receives the request, even on a multi-hot input.
/// Exactly a valid request with no recipients schedules a local error.
#[quickcheck(exhaustive)]
fn qc_route(select: u4, valid: bool) -> bool {
    let (enabled, miss) = csr::route(select, valid);
    let matched = for (i, ok): (u32, bool) in 0..4 {
        ok && enabled[i+:u1] == (valid && select[i+:u1])
    }(true);
    matched && (miss || enabled != 0) == valid && !(miss && enabled != 0)
}

/// Check the lane ordering independently of the valid mask. A returning
/// payload contributes exactly when its own retimed valid is asserted.
/// Multiple returns violate the protocol, but the hardware ORs them.
fn paths<A: u32, C: u32, N: u32>
    (lanes: csr::Lane<A, C>[N], replies: csr::Reply<C>[N], miss: bool) -> bool {
    let ports = csr::forward(lanes);
    let reply = csr::merge(replies, miss);
    let (matched, valid, data) =
        for (i, (ok, any, word)): (u32, (bool, bool, bits[C + 2])) in 0..N {
            let lane = lanes[i];
            let request = csr::Request<A, C> {
                write: ports.downstream_req_write[i+:u1],
                addr: ports.downstream_req_addr[i],
                wdata: ports.downstream_req_wdata[i],
                wstrb: ports.downstream_req_wstrb[i],
                privileged: ports.downstream_req_privileged[i+:u1],
                secure: ports.downstream_req_secure[i+:u1],
            };
            let ok = ok && request == lane.request &&
                     ports.downstream_req_valid[i+:u1] == lane.req_valid &&
                     ports.downstream_req_abort[i+:u1] == lane.abort;
            let data = if replies[i].valid { word | replies[i].payload } else { word };
            (ok, any || replies[i].valid, data)
        }((true, miss, if miss { 2 } else { 0 }));
    matched && reply.valid == valid && reply.payload == data
}

#[quickcheck]
fn qc_singleton(lane: csr::Lane<1, 32>, reply: csr::Reply<32>, miss: bool) -> bool {
    paths<1, 32, 1>([lane], [reply], miss)
}

#[quickcheck]
fn qc_three(lanes: csr::Lane<16, 64>[3], replies: csr::Reply<64>[3], miss: bool) -> bool {
    paths<16, 64, 3>(lanes, replies, miss)
}
