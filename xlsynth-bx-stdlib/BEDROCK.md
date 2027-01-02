# Bedrock components in the BX standard library

Use the [component catalog](README.md) to find a block or function. This guide describes how the ports behave, what callers must guarantee and which properties the [tests](tests) check. Some ports cover only a subset of the RTL parameters. The [FIFO staging buffer](#fifo-staging-buffer) intentionally differs from Bedrock to preserve word order.

- [Arbitration](#arbitration) · [Flow registers and buffers](#flow-registers-and-buffers) · [Flow width conversion](#flow-width-conversion) · [Lockstep forks and joins](#lockstep-forks-and-joins) · [Flow demultiplexers](#flow-demultiplexers) · [Flow multiplexers](#flow-multiplexers) · [Flow crossbars](#flow-crossbars) · [Credits](#credits)
- [FIFOs](#fifos) · [RAM](#ram) · [CSR routing](#csr-routing) · [CSR memory interface](#csr-memory-interface) · [Trackers](#trackers)
- [Counters and delays](#counters-and-delays) · [Error detection and correction](#error-detection-and-correction) · [Combinational DSLX ports](#combinational-dslx-ports)
- [Four-state RTL comparisons](#comparing-dslx-routines-with-four-state-rtl) · [Migrating reset-taking DSLX calls](#migrating-reset-taking-dslx-calls)

**Reading the contracts.** A ready/valid transfer happens when both signals are high on the same cycle. A stall is valid without ready. A synchronous reset can change the state stored at the edge without suppressing the current outputs. The DSLX and BX proofs use binary values. Independence from arbitrary uninitialized bits does not imply identical `X` propagation in RTL simulation.

## Arbitration

### Fixed-priority flow arbitration

[`br_flow_arb_fixed<N>`](modules/flow_arb_fixed_block.bx) provides the [fixed mux's](#fixed-priority) handshake without a payload. The [fixed arbiter](modules/arb_fixed.x) gives lower indices priority. When `pop_ready` is high, a lane sees ready if no lower-index lane is valid, even if the lane itself is idle. For example, `push_valid = 0b110` gives `push_ready = 0b011`. Only lane one transfers: `push_valid & push_ready = 0b010`. If both requests persist, lane one wins again.

While stalled, no lane sees ready, but `pop_valid_unstable` still reports whether any lane is valid. [Bedrock's default checks](https://github.com/xlsynth/bedrock-rtl/blob/fb18567dcf4c422df9fec927afa8004f35619867/flow/rtl/br_flow_arb_fixed.sv) require producers to hold valid until acceptance. If all producers withdraw instead, the offer disappears.

`N` must be positive and defaults to one. The [DSLX function](modules/flow_arb_fixed.x) and BX block are combinational at every size. Bedrock uses clock and reset only for assertions. A single lane passes ready and valid straight through.

### Round-robin grants

In [`br_arb_rr`](modules/arb_rr_block.bx), `enable_priority_update` guards only the priority update. The grant still responds to requests while the enable is low. After an enabled grant, the [circular search](modules/arb_rr.x) starts just after the winner. Reset gives lane zero first priority. The [BX invariants](tests/arb_rr_invariant.bx) check the grant and the effect of idle and disabled cycles.

### Round-robin flow arbitration

[`br_flow_arb_rr<N>`](modules/flow_arb_rr_block.bx) provides the [round-robin mux's](#round-robin-selection) handshake without a payload. **`push_ready` is not a grant.** When `pop_ready` is high, every lane that would win if it requested sees ready, including idle lanes. Use `push_valid & push_ready` to identify the accepted lane. For example, after lane one transfers in a three-lane arbiter, `push_valid = 0b001` and `pop_ready = 1` give `push_ready = 0b101`. Lane two is eligible but only lane zero transfers.

While stalled, no lane sees ready and priority holds. `pop_valid_unstable` reports whether any lane is valid, even during a stall. [Bedrock's default checks](https://github.com/xlsynth/bedrock-rtl/blob/fb18567dcf4c422df9fec927afa8004f35619867/flow/rtl/br_flow_arb_rr.sv) require producers to hold valid until acceptance. If all producers withdraw instead, the offer disappears without advancing priority. [Clocked examples](tests/flow_mux_rr_test.bx)

`N` must be positive and defaults to one. A single lane passes ready and valid straight through without flops. Otherwise the arbiter stores an `N`-bit one-hot cursor. Synchronous reset restores lane zero first without gating the current handshake. Initialize the [DSLX transition](modules/flow_arb_rr.x) with `arb_rr::arb_rr_init<N>()`.

### Priority classes

[`br_arb_pri_rr<N, P>`](modules/arb_pri_rr_block.bx) selects the highest numeric priority among requesting lanes. Both the lane count `N` and the priority count `P` default to 2 and must be at least 2. Each requesting lane must supply a known priority below `P`. Inactive lanes may carry any encoding. All priorities share one round-robin cursor. Ties go to the first contender after the last enabled winner, wrapping at `N`. A synchronous reset edge gives lane zero first place in ties. The grant remains live during reset and while updates are disabled.

The [DSLX contract](tests/arb_pri_rr_contract.x) and [BX invariants](tests/arb_pri_rr_invariant.bx) check **conditional fairness**. Between resets, count only enabled arbitrations with a nonempty request. While all active priorities are legal and a lane stays among the highest-priority requesters on each such arbitration, it can lose at most `N - 1` times before winning. Every loss shortens the circular search to that lane. Idle and disabled cycles preserve its progress. Lower-priority lanes can starve. An unused encoding on an active lane violates the contract. The [clocked tests](tests/arb_pri_rr_test.bx) illustrate how the port preserves Bedrock's behavior even in that case.

### Multiple grants

In [`br_arb_multi_rr<N, K>`](modules/arb_multi_rr_block.bx), `2 <= K <= N` and the caller supplies a known `grant_allowed` in `0..=K`. All outputs are observable each cycle, even with updates disabled or reset asserted. `grant_ordered[0]` is the first winner, unused slots are zero, `grant` combines the winners, and `grant_count` counts them. An enabled grant makes the last winner the lowest-priority lane. A reset edge gives lane zero first priority.

The [DSLX contract](tests/arb_multi_rr_contract.x) checks circular order against an independent scan. The [BX invariant](tests/arb_multi_rr_invariant.bx) proves a service bound for `(N, K) = (2, 2), (5, 3), (4, 4)`. Between resets, a continuous requester can be passed by at most `N - 1` competing grants on enabled updates before its next enabled grant. No rival can pass it twice. Other requests and the budget may change each cycle. Disabled updates and zero budgets can postpone service indefinitely.

### Least recently used

[`br_arb_lru<N>`](modules/arb_lru_block.bx) stores one priority bit per pair of requesters. A reset edge gives lower indices priority. An enabled grant moves the winner to lowest priority and preserves the order of every other lane. The grant remains observable while updates are disabled or reset is asserted. With one requester (the default), the grant follows the request and there are no flops.

The [DSLX contract](tests/arb_lru_contract.x) and [BX invariant](tests/arb_lru_invariant.bx) compare the pair bits with an independent ranking of the lanes for `N = 1, 2, 5, 6`. After reset, priority stays strictly ordered and every nonempty request has exactly one winner. Since the last reset or its last enabled win, a lane can lose at most `N - 1` enabled arbitrations in which it requests. Each such loss moves a peer behind it. Request gaps and disabled updates preserve the loss count, so the bound holds even for intermittent requests. It places no limit on elapsed cycles.

### LRU flow arbitration

[`br_flow_arb_lru<N>`](modules/flow_arb_lru_block.bx) provides the [LRU mux's](#least-recently-used-selection) handshake without a payload. Only an accepted lane moves to the back of the order. In the [clocked example](tests/flow_mux_lru_test.bx), serving lane one first leaves the order 0, 2, 1. With only lane two valid and `pop_ready` high, LRU returns `push_ready = 0b101`. Fixed priority would give `0b111` and [round-robin](#round-robin-flow-arbitration) would give `0b100`. All three accept only lane two: use `push_valid & push_ready` to identify the transfer.

While stalled, no lane sees ready and priority holds. `pop_valid_unstable` reports whether any lane is valid. [Bedrock's default checks](https://github.com/xlsynth/bedrock-rtl/blob/fb18567dcf4c422df9fec927afa8004f35619867/flow/rtl/br_flow_arb_lru.sv) require producers to hold valid until acceptance. If all producers withdraw instead, the offer disappears without changing the order.

`N` must be positive and defaults to one. A single lane passes ready and valid through without flops. Initialize the [DSLX transition](modules/flow_arb_lru.x) with all `N × (N - 1) / 2` priority bits set. Synchronous reset restores this lower-index-first order without gating the current handshake. Before reset, the pairwise priorities can form a cycle: with each of three requesting lanes outranked by another, `pop_valid_unstable` is high but no lane wins.

### Weighted round-robin

In `br_arb_weighted_rr`, active lanes with a positive stored balance take priority, with round-robin selection among ties. The current grant depends on the requests and stored state. An enabled grant spends one unit from the winner. If every active lane has zero balance, that same update refills **all** lanes from their live weights, including inactive lanes. An idle lane’s weight must therefore be known on a refill because its balance can influence a later grant. Bedrock expects each weight to be in `1..=MAX_WEIGHT`. Reset clears all balances and restores lane zero to first priority. A single requester passes through with no stored state. [Weighted transition](modules/arb_weighted_rr.x)

The weighted-arbiter proof counts competing grants only when priority updates are enabled. With three lanes, positive weights, and a balance cap of four, each continuously requesting lane waits for at most ten competing enabled grants between resets. Other lanes can change their requests and weights during the wait. A separate two-lane property checks that a full round serves each continuously active lane exactly its configured weight. [Clocked service bound](tests/arb_weighted_rr_invariant.bx) · [Weighted-share property](tests/arb_weighted_rr_contract.x)

### Weighted least recently used

[`br_arb_weighted_lru<N, MAX_WEIGHT, MAX_ACCUMULATED_WEIGHT>`](modules/arb_weighted_lru_block.bx) uses the same [balance updates](modules/arb_weight.x) as weighted round-robin. Among eligible requesters, the least recently served wins. An enabled grant moves the winner behind all peers. Synchronous reset clears balances and gives lower indices priority. The current grant remains live during reset and disabled updates. The defaults are one lane, unit weight and a balance cap equal to `MAX_WEIGHT`. With one lane, grant follows request with no flops.

For multiple lanes, use weights in `1..=MAX_WEIGHT` and a cap `A = MAX_ACCUMULATED_WEIGHT >= MAX_WEIGHT`. A refill samples even idle lanes' weights. Two guarantees follow after reset.

- **Weighted share.** For a fixed nonempty set of requesters, each round starts with a refill and ends when their balances reach zero. In a round completed without reset, each requester wins exactly as many enabled grants as its weight at that refill.
- **Bounded wait.** Since its last enabled win or reset, a lane can lose at most `(N - 1) × A` enabled arbitrations in which it requests. Requests and legal weights can change. Request gaps and disabled updates preserve the loss count. This bounds competing grants, with no limit on elapsed cycles.

To see the bound, consider one rival. While the waiting lane has no credit, the rival can spend its existing balance. Winning moves it behind the waiting lane. Once a refill gives the waiting lane credit, only rivals still ahead can beat it, once each. Each rival therefore accounts for at most `A` losses. The [DSLX contracts](tests/arb_weighted_lru_contract.x) and [BX invariants](tests/arb_weighted_lru_invariant.bx) check the order, shares and progress against an independent ranking. The clocked proofs cover one and three lanes. The [clocked test](tests/arb_weighted_lru_test.bx) reaches eight losses with three lanes and a cap of four.

### Holding a grant

[`br_arb_grant_hold`](modules/arb_grant_hold_block.bx) passes through the upstream grant when no grant is held. An enabled update saves the current grant masked by `grant_hold`. While the saved mask is nonzero it drives the grant and suppresses upstream priority updates. Disabling updates preserves the hold; reset clears it even when updates are disabled. [DSLX transition](modules/arb_grant_hold.x) · [Grant assertions](tests/arb_grant_hold_assertions.bx) · [Clocked tests](tests/arb_grant_hold_test.bx)

## Flow registers and buffers

### Native BX payloads

The [four flow registers](modules/flow_reg.bx) and the [flop-array FIFO](modules/fifo_flops_typed.bx) can store a payload of type `T` directly. Reset empties the stages without resetting the payload. No bit conversions, derives or zero value are required. For example, the [clocked tests](tests/typed_payload_test.bx) use a packet containing a sparse enum with no zero member.

Import the modules and qualify the block names to distinguish them from the similarly named DSLX modules. BX can infer `T` from `push_data` or take it explicitly:

```text
use flow_reg as flow;
use fifo_flops_typed as fifo;

struct Packet { tag: u8, samples: s16[2] }

block buffered(clk, valid: bool, packet: Packet, ready: bool) -> (bool, bool, Packet) {
    let fifo_ready: bool;
    let stage = flow::flow_reg_fwd(valid, packet, fifo_ready);
    let q = fifo::fifo_flops<Packet, 8>(stage.pop_valid, stage.pop_data, ready);
    fifo_ready = q.push_ready;
    (stage.push_ready, q.pop_valid, q.pop_data)
}
```

Choose `flow_reg_none<T>`, `flow_reg_fwd<T>`, `flow_reg_rev<T>` or `flow_reg_both<T>` for the same timing as the respective `br_flow_reg_*` block below. Each returns `push_ready`, `pop_valid` and `pop_data: T`. The [equivalence proof](tests/flow_reg_typed_invariant.bx) compares both handshakes and every valid payload, including stalled words, for one-bit and byte payloads.

### Single-word transfers

In [`br_flow_reg_fwd`](modules/flow_reg_fwd_block.bx), a stalled word remains observable. While `pop_valid = 1` and `pop_ready = 0`, the consumer can still see `pop_data` and expects it to stay known and stable. The register can accept a replacement on the same cycle it pops. Reset clears validity, but an enabled payload still captures. [Forward transition](modules/flow_reg_fwd.x) · [Clocked handshake invariant](tests/flow_reg_fwd_invariant.bx)

In `br_flow_reg_rev`, registered `push_ready` means the buffer is empty. While empty, `pop_data` follows `push_data` even when `push_valid = 0`. An accepted word that stalls is captured and remains observable until it pops or reset empties the buffer. The payload register can capture on a reset edge. Reset restores `push_ready`, so the captured bits stay hidden until a later stalled push overwrites them. [Reverse flow transition](modules/flow_reg_rev.x) · [Clocked handshake invariant](tests/flow_reg_rev_invariant.bx)

In `br_flow_reg_both`, a reverse stage feeds a forward stage. All three public outputs come from registers. When a valid head stalls, the reverse stage can accept and hold a second word. The proof relates the head to `pop_data` under `pop_valid` and the tail to the skid register when `push_ready` is low. Between reset edges, popping a full buffer makes that previously hidden tail observable on the next cycle. [Combined flow transition](modules/flow_reg_both.x) · [Clocked two-entry queue invariant](tests/flow_reg_both_invariant.bx)

In `br_flow_reg_none`, ready and valid both propagate in the current cycle. When the queue is empty, `pop_data` follows `push_data` even on idle cycles. A valid word passes through immediately if the consumer is ready, or is captured and held if it stalls. A full queue offers the stored word and can accept its replacement on the same cycle that the consumer pops it. Reset empties the queue while the payload register still uses its normal capture enable. The invariant counts accepted pushes and pops and checks that independent idle inputs and uninitialized payloads give the same valid head. [Flow transition](modules/flow_reg_none.x) · [Clocked one-entry queue invariant](tests/flow_reg_none_invariant.bx)

### Multiple symbols per transfer

[`br_multi_xfer_reg_fwd<N, W>`](modules/multi_xfer_reg_fwd_block.bx) queues up to `N` symbols of `W` bits, with `N >= 2` and `W >= 1` (defaults 2 and 1). Counts range from zero to `N`. Lane zero is first. Each side transfers the first `min(sendable, receivable)` symbols. The pop outputs are registered. Each pop frees space for a push in the same cycle. For example, popping one from `[a, b, c]` while offering `[d, e]` to a three-lane stage leaves `[b, c, d]`. Bedrock’s default integration checks require the producer to put the unaccepted symbols first in the next cycle’s offer, unchanged and in order. Here the next offer must start with `e` unless reset clears the obligation.

The [transition](modules/multi_xfer_reg_fwd.x) preserves unconsumed symbols in order, even when more symbols arrive during a stall. A reset edge clears the count and every lane. The [DSLX contract](tests/multi_xfer_reg_fwd_contract.x) and [BX invariant](tests/multi_xfer_reg_fwd_invariant.bx) compare all outputs with an independent queue for `(N, W) = (2, 1), (3, 8), (4, 3)`. Unused output lanes stay zero. Input lanes outside the accepted prefix cannot affect the stored queue. These binary proofs allow arbitrary input data on each cycle, including changes to rejected offers.

[`br_multi_xfer_distributor_rr<N, K, W>`](modules/multi_xfer_distributor_rr_block.bx) routes up to `K` symbols of `W` bits to `N` flows per cycle. The defaults are `(2, 2, 1)`, with `2 <= K <= N` and `W >= 1`. Set `push_sendable` to the number of offered symbols (`0..=K`) and put the first in slot zero. **Consumers must not wait for valid before asserting ready.** Each ready flow requests service from the [multi-grant arbiter](#multiple-grants). Only winners see valid, and all other lanes see zero data.

`push_receivable` is the number transferred, not spare capacity. The [distributor](modules/multi_xfer_distributor_rr.x) stores no symbols. The sender must shift any unaccepted suffix down to slot zero for the next offer. In the [clocked example](tests/multi_xfer_distributor_rr_test.bx), flows 1 and 3 take the first two symbols of `[1, 2, 3]`. The forward register retains `3` and appends `4` and `5`. After a stall, all flows are ready. The next three winners are 4, 0 and 1, so the output lanes carry `[4, 5, 0, 0, 3]`.

The search resumes after the last winner. An empty offer or no ready flows leaves priority unchanged. A synchronous reset edge puts flow zero first without gating the current outputs. The [DSLX contract](tests/multi_xfer_distributor_rr_contract.x) and [BX invariants](tests/multi_xfer_distributor_rr_invariant.bx) compare each symbol with a circular scan. Between resets, a continuously ready flow can be passed by at most `N - 1` competing grants before service.

### Selecting a buffer by depth and timing

[`br_flow_buffer<D, W, REGISTER_PUSH, REGISTER_POP>`](modules/flow_buffer_block.bx) selects among the flow registers and the bypass FIFO. The defaults are `D = 1`, `W = 1`, `REGISTER_PUSH = (D > 1)` and `REGISTER_POP = true`. Width must be positive. Bedrock’s assertion and coverage switches are omitted.

| Depth | Supported register settings | Implementation |
|---|---|---|
| 0 | Both flags ignored | Direct wires, including during reset |
| 1 | Neither side or either side alone | One flow register |
| 2 | All four combinations | Two one-entry stages |
| 3 or more | Registered push, either pop setting | Bypass FIFO with a flop array |

At positive depth, registering push readiness prevents a full buffer from accepting a replacement on the same cycle it pops. With registered pop outputs, a push into an empty buffer becomes visible one cycle later. Otherwise the word is visible immediately. Reset empties the buffer at the edge. At depth zero, a stalled output stays stable only if the producer holds valid and data.

The [queue invariant](tests/flow_buffer_invariant.bx) checks every legal mode at depths zero through five with five-bit words. At positive depths it checks the stage and FIFO cores, where the proof can inspect hidden words. In these cores, independent unreset storage and different payloads on idle or rejected pushes cannot affect a valid output. A stalled head stays valid and stable until a pop or reset. Without a reset, a push offer implies a valid head this cycle or the next. While no new pushes are accepted, at most `D` ready cycles drain the queue, even with intervening stalls. [Clocked timing tests](tests/flow_buffer_test.bx)

## Flow width conversion

[`br_flow_serializer`](modules/flow_serializer_block.bx) and [`br_flow_deserializer`](modules/flow_deserializer_block.bx) take `<PUSH_WIDTH, POP_WIDTH, METADATA_WIDTH, MSB_FIRST>`. All widths are positive. The wide width must be an integer multiple `R` of the narrow width. Equal widths give a register-free pass-through with a one-bit count port. The defaults are `<2, 1, 1, false>` and `<1, 2, 1, false>`, respectively. The least significant slice goes first unless `MSB_FIRST` is set. Bit order within each slice never changes.

**Hold the entire input offer until it transfers.** The [serializer](modules/flow_serializer.x) immediately offers the first slice and repeats the word's metadata with every slice. It stores only the slice index. The producer must keep valid, data, last, count and metadata stable until the consumer accepts the final meaningful slice. Only then does the wide input transfer.

The [deserializer](modules/flow_deserializer.x) can accept intermediate slices even when the wide consumer is stalled. It stores at most `R - 1` slices. The completing slice goes directly into the output, so it transfers only when the consumer accepts the word. Keep metadata constant across the slices of each word; the completing slice supplies the output metadata.

Each index uses `ceil(log2(R))` flops. Between resets it changes only on narrow transfers. The deserializer adds `POP_WIDTH - PUSH_WIDTH` data flops, loading only the slot for each accepted intermediate slice. For example, 32→8 uses two flops and 8→32 uses 26. A synchronous reset clears both indices and all stored slices, discarding partial progress without gating the current outputs.

On a packet's final word, `push_last_dont_care_count` tells the serializer to skip that many **narrow slices** at the end of the transmission order, from zero through `R - 1`. The deserializer recognizes the early `last` and reports the same count. Ignore the unused output bits; they need not be zero. On non-final words the serializer ignores the count and the deserializer reports zero. For example, the [clocked test](tests/flow_serdes_test.bx) sends `0x123456` most-significant byte first with one byte omitted. It transfers `0x12`, stalls on `0x34` with `last` set, then completes with `0x1234` in the upper 16 bits.

The [DSLX contracts](tests/flow_serdes_contract.x) and [BX invariants](tests/flow_serdes_invariant.bx) check each direction independently. The [round-trip proof](tests/flow_serdes_roundtrip.bx) connects the blocks directly with matching widths and order. Both BX proofs cover ratios 1, 3 and 4 in both orders. Under arbitrary downstream stalls, the two wide handshakes coincide and the reconstructed word preserves every meaningful bit, metadata and packet boundary.

**Idle ready is different on the two sides.** The serializer computes `push_ready` from the slice index, downstream readiness, `push_last` and the count, even when `push_valid` is low. The [`prove_validity!` checks](tests/flow_serdes_validity.bx) let all idle payload fields vary and compare serializer readiness only on valid offers. With last and count held equal, even idle readiness is independent of data and metadata. Deserializer readiness agrees unconditionally after reset.

## Lockstep forks and joins

**The caller guarantees lockstep.** These blocks route handshake signals without storing state or carrying data. Use the [ordinary fork or join](#forks-joins-and-valves) when the lanes can disagree. The lane count `N` must be positive and defaults to one.

- [`br_flow_fork_lockstep<N>`](modules/flow_fork_lockstep_block.bx) requires all `pop_ready` bits to agree every cycle. The [fork](modules/flow_fork_lockstep.x) returns `pop_ready[0]` as `push_ready` and broadcasts `push_valid` to every consumer, even when all are stalled.
- [`br_flow_join_lockstep<N>`](modules/flow_join_lockstep_block.bx) requires all `push_valid` bits to agree every cycle. The [join](modules/flow_join_lockstep.x) forwards `push_valid[0]` as `pop_valid` and broadcasts `pop_ready` to every producer, even when all are idle.

The [round-trip proof](tests/flow_lockstep_invariant.bx) connects a fork directly to a join and checks the handshake at both ends and on every intermediate lane. One [clocked example](tests/flow_lockstep_test.bx) deliberately breaks lockstep: with `push_valid` high and `pop_ready = 0b001`, the fork reports acceptance even though only lane zero transfers. Bedrock uses clock and reset only for assertions. BX does not check lane agreement at runtime.

## Flow demultiplexers

[`br_flow_demux_select_unstable<N, W>`](modules/flow_demux_select_unstable_block.bx) and [`br_flow_demux_select<N, W>`](modules/flow_demux_select_block.bx) route one input to the output named by `select`. **Only the selected destination determines `push_ready`**, even when the input is idle. The lane count `N` and word width `W` must be positive and both default to one.

- The [live demux](modules/flow_demux_select_unstable.x) broadcasts the word to every lane, routes valid only to the selected lane and returns that lane's `pop_ready`. **Unstable** means changing `select` during a stall can withdraw valid from one output and offer the word to another. [Bedrock's default checks](https://github.com/xlsynth/bedrock-rtl/blob/fb18567dcf4c422df9fec927afa8004f35619867/flow/rtl/br_flow_demux_select_unstable.sv) require the producer to hold valid, data and selection until acceptance.
- The [registered demux](modules/flow_demux_select.x) feeds the same routing logic into one [forward register](modules/flow_reg_fwd.x) per output. An empty lane can accept a word even when its consumer stalls. Later selections cannot move that word. Any number of lanes can pop together, and the selected lane can refill on the same edge. Synchronous reset clears all valid bits but does not suppress an enabled payload write.

In the [clocked example](tests/flow_demux_select_test.bx), all three registers fill. Popping lane one does not unblock a push to lane zero. On the next edge, lanes zero and two pop together and only lane zero takes a replacement.

Keep `select < N` when `push_valid` is high. The index has `max(1, ceil(log2(N)))` bits. A single lane ignores it. For multiple lanes, a spare code admits nothing and does not prevent buffered words from draining. BX returns false for the undefined Bedrock ready read. The [DSLX contracts](tests/flow_demux_select_contract.x) and [BX invariants](tests/flow_demux_select_invariant.bx) check these cases.

## Flow multiplexers

### Binary selection

[`br_flow_mux_select_unstable<N, W>`](modules/flow_mux_select_unstable_block.bx) and [`br_flow_mux_select<N, W>`](modules/flow_mux_select_block.bx) use an explicit lane index rather than arbitration. **Only the selected lane can see ready**, even if it is idle and another lane is valid. The lane count `N` and word width `W` must be positive and both default to one.

- The [live selector](modules/flow_mux_select_unstable.x) passes `pop_ready` back to that lane and forwards its valid bit and word even during a stall. Changing `select` can change the word or withdraw the offer. Bedrock uses clock and reset only for assertions.
- The [registered mux](modules/flow_mux_select.x) feeds the same selector into a [forward register](modules/flow_reg_fwd.x). An empty stage can accept a word even when `pop_ready` is low. A full stage holds its word until it pops and can accept a replacement on the same edge. Synchronous reset clears validity, not the payload. An enabled write still captures data on the reset edge. Even a single lane uses `W + 1` flops.

In the [clocked example](tests/flow_mux_select_test.bx), the register accepts lane two while the consumer stalls. Switching to lane zero and then idle lane one changes the live offer and then drops it. The registered output still holds lane two. When the consumer becomes ready, lane two pops and lane zero takes its place.

**Keep `select < N`**, as required by [Bedrock](https://github.com/xlsynth/bedrock-rtl/blob/fb18567dcf4c422df9fec927afa8004f35619867/flow/rtl/br_flow_mux_select_unstable.sv). The index has `max(1, ceil(log2(N)))` bits. The single-lane datapath ignores the index. For multiple lanes, a spare code selects no lane in BX: the live outputs are zero and the register accepts nothing, though a stored word can still pop. Bedrock's out-of-range array reads are undefined. The [DSLX contracts](tests/flow_mux_select_contract.x) and [BX invariants](tests/flow_mux_select_invariant.bx) also check the BX behavior on these codes.

### Live offers and backpressure

[`br_flow_mux_fixed`](modules/flow_mux_fixed_block.bx), [`br_flow_mux_rr`](modules/flow_mux_rr_block.bx), [`br_flow_mux_lru`](modules/flow_mux_lru_block.bx), [`br_flow_mux_weighted_rr`](modules/flow_mux_weighted_rr_block.bx) and [`br_flow_mux_weighted_lru`](modules/flow_mux_weighted_lru_block.bx) route the winning word in the same cycle. **`_unstable` means the offer can change during backpressure.** All five muxes are deterministic. The current inputs and arbiter state uniquely determine the outputs on each cycle.

While `pop_ready` is low, every `push_ready` bit is low and the arbiter holds its state unless reset. The mux still evaluates the live inputs each cycle.

- `pop_valid_unstable` is high whenever any lane is valid. It stays high through a stall if producers hold valid until acceptance. It can fall if all producers withdraw their requests.
- `pop_data_unstable` follows the current winner. A higher-priority arrival can change the offered word even if every stalled producer holds its data stable. **Sample the word only when both `pop_valid_unstable` and `pop_ready` are high.** After reset, exactly one bit of `push_valid & push_ready` is high on each such cycle.

**An idle lane can be ready in `br_flow_mux_fixed`, `br_flow_mux_rr` and `br_flow_mux_lru`.** When `pop_ready` is high, each lane sees `push_ready` if no higher-priority lane is valid. Its own valid bit has no effect on its readiness. For example, immediately after reset with `pop_ready = 1`, `push_valid = 0b100` gives `push_ready = 0b111`. Only lane two transfers. With a single lane, `push_ready` always follows `pop_ready`. The two weighted muxes assert ready only for the valid winner.

### Fixed priority

The [fixed mux](modules/flow_mux_fixed.x) selects the [flow arbiter's](#fixed-priority-flow-arbitration) live winner even during a stall. It has no flops. A single lane passes its word through even when idle; an idle multi-lane mux drives zero. Neither the live nor the [buffered version](modules/flow_mux_fixed_stable.x) guarantees fairness: if lane zero stays valid, it wins every admission.

In the [clocked example](tests/flow_mux_fixed_test.bx), lane two offers a word while the consumer is stalled. Lane one and then lane zero preempt the live offer. The stable muxes have already accepted lane two, so its word still pops first.

The [DSLX contracts](tests/flow_mux_fixed_contract.x) and [BX invariants](tests/flow_mux_fixed_invariant.bx) check the arbiter and mux against an independent ready mask and payload selection. If you embed selected sources for the fixed mux, include `FLOW_ARB_FIXED_DSLX`. The mux entry points and output type are unchanged.

### Round-robin selection

The [round-robin mux](modules/flow_mux_rr.x) uses the [flow arbiter](#round-robin-flow-arbitration) to select the live word, even during a stall. The search starts just after the last accepted lane and wraps at `N`. After lane one transfers in a three-lane mux, the order is 2, 0, 1. The singleton passes its payload through even when idle.

**Initialize the DSLX cursor with `arb_rr::arb_rr_init<N>()`, not zero.** The handshake guarantee requires a one-hot cursor, which BX establishes on reset and preserves thereafter. For example, with two lanes, an invalid zero cursor and both inputs valid, Bedrock and the port assert `pop_valid_unstable` but grant neither lane.

A continuously valid lane can lose at most `N - 1` competing pops before service, absent reset. Stalls preserve its place, but a pop while it is absent can skip past it. The [DSLX contracts](tests/flow_mux_rr_contract.x) and [BX invariants](tests/flow_mux_rr_invariant.bx) check both the arbiter and the mux against a circular scan. In the [clocked example](tests/flow_mux_rr_test.bx), lane two preempts lane zero during a stall, then lane one preempts both as ready returns. Lane zero wins the third pop despite another stall.

If you embed selected sources for the round-robin mux, include `FLOW_ARB_RR_DSLX` and, for BX, `FLOW_ARB_RR_BLOCK_BX`. The mux entry points and output type are unchanged.

### Burst multiplexers

[`br_flow_burst_mux_fixed<N, W>`](modules/flow_burst_mux_fixed_block.bx), [`br_flow_burst_mux_rr<N, W>`](modules/flow_burst_mux_rr_block.bx) and [`br_flow_burst_mux_lru<N, W>`](modules/flow_burst_mux_lru_block.bx) arbitrate once per burst, with no payload buffering. The lane count `N` and word width `W` must be positive and default to one. Bedrock's default checks expect each stalled producer to hold valid, last and data until acceptance. Sample `pop_last_unstable` and `pop_data_unstable` only when `pop_valid_unstable && pop_ready`.

**The first accepted beat determines the owner.** A new arrival can preempt a stalled first offer. Once a non-final beat transfers, the [grant holder](modules/arb_grant_hold.x) reserves the lane until its last beat transfers. Round-robin and LRU advance priority on the first accepted beat only.

Only the selected lane sees `push_ready` when `pop_ready` is high. In the [clocked example](tests/flow_burst_mux_rr_test.bx), lane one pauses mid-burst. With `push_valid = 0b101` and `pop_ready = 1`, the mux drives `push_ready = 0b010` and `pop_valid_unstable = 0`. Neither an idle `push_last` nor a stalled last beat releases the lane. Even a singleton needs a hold bit to distinguish that gap from an idle mux. Its data and last bit always pass through.

**Fixed priority has no fairness guarantee.** In the [fixed example](tests/flow_burst_mux_fixed_test.bx), lane one wins three consecutive bursts while lane two waits. Once lane two starts a burst, even lane zero must wait for it to finish.

In the [LRU example](tests/flow_burst_mux_lru_test.bx), lane one wins the first burst after reset while lane two waits. When all three lanes next compete, round-robin would start after lane one and choose lane two. LRU moves lane one to the back but leaves zero ahead of two, so zero wins. Lane two gets the next burst even if zero immediately requests again.

For all three DSLX transitions, initialize the `N` hold bits to zero. Synchronous reset restores this state and the order below without gating the current offer.

| DSLX transition | Initial priority | Priority flops | Contract |
|---|---|---|---|
| [Fixed](modules/flow_burst_mux_fixed.x) | Lowest valid index always wins a new burst | Zero | [Strict priority](tests/flow_burst_mux_fixed_contract.x) |
| [Round-robin](modules/flow_burst_mux_rr.x) | `last_grant` one-hot at bit `N - 1` for multiple lanes | `N` if `N > 1`, otherwise zero | [Circular search](tests/flow_burst_mux_rr_contract.x) |
| [LRU](modules/flow_burst_mux_lru.x) | `priority` all ones (lower indices first) | `N × (N - 1) / 2` | [Rank order](tests/flow_burst_mux_lru_contract.x) |

With round-robin or LRU, a continuously valid lane can lose at most `N - 1` **competing burst starts** between resets before its next turn. LRU preserves that progress even across gaps in the lane's requests. This does not bound beats or cycles: the consumer must accept beats and every owner must finish its burst.

The [BX invariants](tests/flow_burst_mux_invariant.bx) check ownership and selection for all three policies and the service bound for round-robin and LRU. The [two-copy proof](tests/flow_burst_mux_validity.bx) checks that an idle lane's last and data cannot affect ownership, priority, handshakes or valid offers.

All three transitions use the [same burst core](modules/flow_burst_mux_core.x). If you embed selected DSLX sources, include `FLOW_BURST_MUX_CORE_DSLX`.

### Stable burst multiplexers

[`br_flow_burst_mux_fixed_stable`](modules/flow_burst_mux_fixed_stable_block.bx), [`br_flow_burst_mux_rr_stable`](modules/flow_burst_mux_rr_stable_block.bx) and [`br_flow_burst_mux_lru_stable`](modules/flow_burst_mux_lru_stable_block.bx) feed the corresponding live burst muxes into the [same output stage](modules/flow_burst_mux_core_stable.x). All three take `<N, W, REGISTER_POP_READY>`. A beat pushed into an empty buffer appears one cycle later. While stalled, `pop_valid`, `pop_last` and `pop_data` stay unchanged until the beat pops or reset empties the buffer.

**A burst ends when the buffer accepts the last beat, not when the consumer pops it.** In the [fixed-priority example](tests/flow_burst_mux_fixed_stable_test.bx), lane two pauses while lane zero waits. Only two can use any available space. Once two's last beat enters the buffer, zero can start a new burst even if that last beat is still waiting to pop.

**Round-robin and LRU advance priority when the buffer accepts the first beat.** In the [round-robin example](tests/flow_burst_mux_rr_stable_test.bx), lane one's single beat is stalled at the output. All three lanes request the next burst. Lane two wins the skid slot ahead of zero, keeps the grant through a gap, then releases it when its last beat enters the buffer. Priority wraps to zero.

In the [LRU example](tests/flow_burst_mux_lru_stable_test.bx), serving zero then two leaves the order 1, 0, 2. When zero and one request the next burst, one wins the skid slot behind two's stalled beat. Fixed priority and round-robin would both pick zero. The service bound above counts competing burst starts, not beats or pops.

- With `REGISTER_POP_READY = false` (default), a single output slot can accept a replacement on the cycle it pops.
- With `REGISTER_POP_READY = true`, a skid slot can accept a second beat behind a stalled head. A full buffer cannot accept on the cycle it pops. There is no combinational path from `pop_ready` to `push_ready`.

The lane count `N` and word width `W` must be positive and default to one. All three policies use `N` hold bits plus `W + 2` bits per slot for data, last and occupancy. Initialize `hold` and `buffer.pop_valid` to zero and, when present, `buffer.buffer_ready` to one. Synchronous reset restores these controls and the priorities below. The payload registers are not reset and can still capture on the reset edge.

- [Fixed](modules/flow_burst_mux_fixed_stable.x) needs no priority state.
- [Round-robin](modules/flow_burst_mux_rr_stable.x) adds an `N`-bit `last_grant` cursor only for `N > 1`; initialize it with `arb_rr::arb_rr_init<N>()`.
- [LRU](modules/flow_burst_mux_lru_stable.x) adds `N × (N - 1) / 2` pairwise `priority` bits; initialize them to all ones for lower indices first.

The [DSLX contract](tests/flow_burst_mux_stable_contract.x) and [BX invariants](tests/flow_burst_mux_stable_invariant.bx) check priority, ownership, the full ready mask and the FIFO order of last and data for all three policies in both modes. The [two-copy proof](tests/flow_burst_mux_validity.bx) also checks that an idle lane cannot affect an occupied skid slot.

If you embed selected sources, include `FLOW_BURST_MUX_CORE_STABLE_DSLX` and, for BX, `FLOW_BURST_MUX_CORE_STABLE_BLOCK_BX`. The fixed-priority entry points and types are unchanged.

### Least recently used selection

The [LRU mux](modules/flow_mux_lru.x) selects the [flow arbiter's](#lru-flow-arbitration) live winner, even during stalls. Since reset or its last transfer, a lane can lose at most `N - 1` pops to rivals while valid. Stalls and gaps in its requests preserve the count. A continuously valid lane therefore transfers by the `N`th cycle with `pop_ready` high, assuming no intervening reset.

The [DSLX contracts](tests/flow_mux_lru_contract.x) and [BX invariants](tests/flow_mux_lru_invariant.bx) check both blocks against an independent ranking of the lanes. In the [three-lane test](tests/flow_mux_lru_test.bx), a new lane preempts the stalled offer and another arrives just as ready returns. Lane two then wins the third pop after two competing transfers.

If you embed selected sources for the LRU mux, include `FLOW_ARB_LRU_DSLX` and, for BX, `FLOW_ARB_LRU_BLOCK_BX`. The mux entry points and output type are unchanged.

### Weighted selection

In the [clocked weighted LRU example](tests/flow_mux_weighted_lru_test.bx), the mux offers `0xa0`, then `0xc2`, then `0xb1` as higher-priority lanes join during a stall. Valid stays high throughout. When the consumer raises `pop_ready`, it accepts only `0xb1`. The other two lanes are still waiting.

The singleton passes its input word through even when idle and has no flops. An idle multi-lane mux drives zero. Bedrock expects legal, positive weights that remain stable during traffic. [Round-robin handshake proof](tests/flow_mux_weighted_rr_invariant.bx)

The [weighted LRU mux](modules/flow_mux_weighted_lru.x) counts completed pops toward the arbiter's service guarantees. With multiple lanes and a fixed nonempty set of valid producers, a round starts at refill and ends when the active balances reach zero. Each active lane transfers exactly as many words in a complete round as its weight at refill. Since reset or its last transfer, a lane can lose at most `(N - 1) × A` transfers to rivals while valid, where `A` is the balance cap. Stalls and gaps in that lane's requests preserve the count. Eventual service for a continuously valid lane requires recurring `pop_ready` and no intervening reset. The [DSLX contracts](tests/flow_mux_weighted_lru_contract.x) and [BX invariants](tests/flow_mux_weighted_lru_invariant.bx) cover the singleton and three lanes. In the same clocked example, the balance cap is four. Lane zero waits through eight competing pops and wins the ninth.

If you embed selected DSLX sources for either weighted mux, include the shared [`flow_mux_weighted.x`](modules/flow_mux_weighted.x) (`FLOW_MUX_WEIGHTED_DSLX`). The round-robin entry points and output type are unchanged.

### Stable outputs

[`br_flow_mux_fixed_stable<N, W, REGISTER_POP_READY>`](modules/flow_mux_fixed_stable_block.bx), [`br_flow_mux_rr_stable<N, W, REGISTER_POP_READY>`](modules/flow_mux_rr_stable_block.bx) and [`br_flow_mux_lru_stable<N, W, REGISTER_POP_READY>`](modules/flow_mux_lru_stable_block.bx) buffer the winning word before presenting it to the consumer. Even with one lane, a push into an empty buffer becomes visible one cycle later. **A stalled head stays valid and unchanged** until it pops or reset empties the buffer. The internal winner can change freely during that stall.

- With `REGISTER_POP_READY = false` (default), a single forward register can replace its head on the same cycle it pops.
- With `REGISTER_POP_READY = true`, a skid slot can accept a second word behind a stalled head. A full buffer reopens for pushes one cycle after a pop. There is no combinational path from `pop_ready` to `push_ready`.

All three use the [same output stage](modules/flow_mux_core_stable.x). Reset clears occupancy, but the unreset payload flops can still capture on that edge. If you embed selected DSLX sources, include `FLOW_MUX_CORE_STABLE_DSLX`. The round-robin and LRU entry points and types are unchanged.

The [round-robin](modules/flow_mux_rr_stable.x) and [LRU](modules/flow_mux_lru_stable.x) transitions update priority on **accepted pushes**, including pushes into the skid slot. A continuously valid lane can lose to at most `N - 1` competing pushes before acceptance, assuming no intervening reset. This bounds admissions, not elapsed cycles or downstream pops. Reset restores lower-index priority.

For example, if lane one is the first to push in a three-lane mux and then all lanes are valid, round-robin next admits lane two, whereas LRU admits lane zero. In either case lane one's word pops first. For the round-robin DSLX state, initialize `last_grant` one-hot at bit `N - 1` for multiple lanes. The singleton has no cursor bits. Start with `pop_valid` clear and, if present, `buffer_ready` set.

Bedrock's default integration checks require producers to hold valid and data while stalled. The [shared FIFO model](tests/flow_mux_stable_model.bx) checks order and output stability even if those inputs change. Each policy has a separate check of the entire ready mask. The round-robin and LRU examples reach their admission bounds in both modes.

The [`prove_validity!` checks](tests/flow_mux_validity.bx) vary each idle lane's data independently for the live fixed mux and all three stable muxes in both modes. After reset, the two executions must agree on every ready and valid bit, every valid output word, arbitration state and any occupied skid word. This proves independence from unobserved data in two-valued logic, not four-state gate-level X propagation.

- Fixed (live and stable): [DSLX contracts](tests/flow_mux_fixed_contract.x), [BX invariants](tests/flow_mux_fixed_invariant.bx), [clocked example](tests/flow_mux_fixed_test.bx).
- Round-robin: [DSLX contracts](tests/flow_mux_rr_stable_contract.x), [BX invariants](tests/flow_mux_rr_stable_invariant.bx), [clocked example](tests/flow_mux_rr_stable_test.bx).
- LRU: [DSLX contracts](tests/flow_mux_lru_stable_contract.x), [BX invariants](tests/flow_mux_lru_stable_invariant.bx), [clocked example](tests/flow_mux_lru_stable_test.bx).

## Flow crossbars

[`br_flow_xbar_fixed`](modules/flow_xbar_fixed_block.bx), [`br_flow_xbar_rr`](modules/flow_xbar_rr_block.bx) and [`br_flow_xbar_lru`](modules/flow_xbar_lru_block.bx) take `<P, Q, W, REGISTER_DEMUX_OUTPUTS, REGISTER_POP_OUTPUTS>`. They route `P` sources to `Q` destinations. Each word is `W` bits. All three dimensions must be positive and default to one. Both register options default to false. BX omits the assertion and coverage parameters of Bedrock's [fixed-priority](https://github.com/xlsynth/bedrock-rtl/blob/fb18567dcf4c422df9fec927afa8004f35619867/flow/rtl/br_flow_xbar_fixed.sv), [round-robin](https://github.com/xlsynth/bedrock-rtl/blob/fb18567dcf4c422df9fec927afa8004f35619867/flow/rtl/br_flow_xbar_rr.sv) and [LRU](https://github.com/xlsynth/bedrock-rtl/blob/fb18567dcf4c422df9fec927afa8004f35619867/flow/rtl/br_flow_xbar_lru.sv) crossbars.

Hold `push_valid[i]`, `push_data[i]` and `push_dest_id[i]` stable while stalled. The destination ID is a binary index of width `max(1, ceil(log2(Q)))` and must be below `Q` when valid. It selects the source's ready bit even when idle. A single destination ignores the ID. For larger `Q`, a spare code routes no request and returns ready low where [Bedrock's indexed read](https://github.com/xlsynth/bedrock-rtl/blob/fb18567dcf4c422df9fec927afa8004f35619867/flow/rtl/br_flow_demux_select_unstable.sv) is undefined.

Each destination arbitrates independently, so distinct destinations can transfer in parallel.

The [fixed-priority mux](modules/flow_mux_fixed.x) always chooses the lowest-index requester. In the [clocked example](tests/flow_xbar_fixed_test.bx), source 0 wins twice while source 1 waits and source 2 transfers to another destination. **Fixed priority has no fairness bound:** source 1 can wait indefinitely if source 0 keeps requesting the same destination.

**Round-robin and LRU advance priority when the mux hands off a word.** Without a pop register this is a pop; with one it is admission to the register. Between resets a continuous requester at that mux can lose at most `P - 1` such handoffs. Stalls and traffic at other destinations do not count.

The [round-robin mux](modules/flow_mux_rr.x) starts just after the last winner and wraps around. The [LRU mux](modules/flow_mux_lru.x) moves the winner to the back and preserves the relative order of the other sources. For example, starting from reset, let source 1 win alone at a three-source mux. When 0 and 2 next compete there, round-robin chooses 2 but [LRU chooses 0](tests/flow_xbar_lru_test.bx).

| Option | Storage added | Effect |
|---|---|---|
| `REGISTER_DEMUX_OUTPUTS` | One slot per source/destination pair | Several sources can push to the same destination together. The mux chooses among stored words. |
| `REGISTER_POP_OUTPUTS` | One slot per destination | A stalled output holds its word. Without this slot a new contender can preempt a stalled offer, even with registered demux outputs. |

Each option adds one cycle of minimum latency. Slots can drain and refill on the same edge; ready remains combinational. Order is preserved per source/destination pair, not across destinations. In the [clocked example](tests/flow_xbar_rr_test.bx), two words from one source pop together at different destinations.

Synchronous reset clears all slot valids and gives source zero first priority everywhere. It does not mask current handshakes or prevent enabled payloads from capturing. For the reset-free DSLX transitions, clear `demux_valid` and `pop_valid` and initialize the arbitration state as follows. Each slot adds `W + 1` flops to the counts below.

| DSLX transition | Initial arbitration state | Arbitration flops |
|---|---|---|
| [`flow_xbar_fixed::transfer`](modules/flow_xbar_fixed.x) | None; the state is just `flow_xbar_core::Buffers` | Zero |
| [`flow_xbar_rr::transfer`](modules/flow_xbar_rr.x) | `last_grant: initial_grants<P, Q>()` | `P × Q` if `P > 1`, otherwise zero |
| [`flow_xbar_lru::transfer`](modules/flow_xbar_lru.x) | `priority: initial_priority<P, Q>()` (all ones) | `Q × P × (P - 1) / 2` |

All three policies use the [same routing and buffering logic](modules/flow_xbar_core.x). If you embed selected DSLX sources, include `FLOW_XBAR_CORE_DSLX`. Without either register option the fixed-priority crossbar is entirely combinational.

The [DSLX contracts](tests/flow_xbar_contract.x) count copies of an arbitrary word at each destination and check strict priority for fixed arbitration and service progress for round-robin and LRU. The [BX scoreboards](tests/flow_xbar_invariant.bx) check the ready masks, independent cursors or LRU orders and every valid offer in all four modes. The [two-copy proof](tests/flow_xbar_validity.bx) lets each idle source change its word and destination independently. Its own ready may change, but no transfer or valid offer may change.

## Credits

### Credit accounting

**Returns precede debits.** A return can fund a spend now, but the spend cannot make room for that return. Outside reset, check `value + (incr_valid ? incr : 0) <= MAX` with an extra bit **before** withholding or subtracting an accepted debit. Use the configured limit, not the largest encoding of the BX counter’s `V` bits. The final balance must also stay in range. With `MAX = 7`, both `0 + 1 - 1` and `6 + 1 - 1` are legal. `7 + 1 - 1` is not: the intermediate sum is 8 even though the net balance is 7. [Bedrock #1394](https://github.com/xlsynth/bedrock-rtl/pull/1394) · [Caller check and fixed-width model](tests/credit_counter_contract.x)

In `br_credit_counter`, the stored balance, available credits, and decrement-ready signal are observable every cycle. A reset edge samples `initial_value`, so that input must be known on the edge that establishes the balance. With known controls and `withhold`, the accounting invariant shows that varying `incr` while `incr_valid = 0`, or `decr` while `decr_valid = 0`, leaves both the observations and the next balance unchanged in the binary model. [Credit counter transition](modules/credit_counter.x) · [Clocked accounting invariant](tests/credit_counter_invariant.bx)

### Sender

In [`br_credit_sender`](modules/credit_sender_block.bx), each `push_ready[i] && push_valid[i]` spends one credit **at acceptance**, even with registered pop outputs. A single flow can be ready while idle. With multiple flows, only the round-robin winners are ready. Under Bedrock’s default push protocol, each stalled producer holds valid and its word until acceptance.

Keep `credit_count + pop_credit <= MAX_CREDIT` before acceptance. The reload and withholding must be at most `MAX_CREDIT`, returns at most `POP_MAX`, and withholding zero if `WITHHOLD = false`. Returns can fund pushes immediately, even from a zero reload. The sender adds the two counts at counter width and subtracts up to `credit_withhold` to get `credit_available`. With one flow and withholding disabled, either nonzero credit source asserts ready outside reset. An illegal return can therefore cause a handshake while the sum wraps to zero, violating Bedrock’s `pop_only_avail_credit_a` assertion.

Either sender or receiver reset blocks new pushes immediately. At the edge, the sender loads `credit_initial`, discards incoming credits and gives lane zero first priority. Current `credit_count` and `credit_available` remain observable during reset. Only local reset drives `pop_sender_in_reset`. With `REGISTER_POP`, this indication and each accepted word arrive one cycle later. A pending word remains valid up to a reset edge, then validity clears. Each unreset payload register holds its last accepted word. Without registration, `pop_data[i]` always follows `push_data[i]`. In either mode, observe a word only when `pop_valid[i]` is high. [Clocked reset and delivery tests](tests/credit_sender_test.bx)

The [sender contract](tests/credit_sender_contract.x) checks admission and debits against a circular scan. The [BX invariant](tests/credit_sender_invariant.bx) checks one, three and four flows, including delivery and both resets. Until the next reset, a continuous requester can be passed by at most `N - 1` competing handshakes before its own. Credit stalls can last indefinitely. Under the caller contract, reported availability covers every acceptance. The proof also checks conservation under the weaker net-balance bound: reload plus returns minus deliveries equals the stored balance plus words pending delivery. Conservation alone does not establish legality.

The [push-credit FIFO proofs](tests/fifo_push_credit_model.bx) track a sender balance, not an instance of `br_credit_sender`. The balance starts at zero and each push must spend a credit delivered on an earlier cycle. Size the sender to hold the full allocation and coordinate both resets so no old word or credit reaches the new allocation, including delayed releases.

**Check both ends of a bypass.** Suppose an empty depth-two FIFO has already delivered both credits. A push can spend an older credit, pop immediately and cause the FIFO to reissue that credit. This is legal for the receiver. The model’s sender balance stays at two, but a sender with `MAX_CREDIT = 2` would see an illegal `2 + 1` before its debit.

**Break the combinational loop.** With all outputs unregistered, wiring `br_credit_sender` to either bypass FIFO makes the sender’s `pop_valid` depend on the very credit the bypass can return. Raising `MAX_CREDIT` fixes the arithmetic, not the loop. Set `REGISTER_POP` on the sender to delay the word until after the debit, or `REGISTER_PUSH` on the FIFO to delay credit delivery. The [reorder buffer](#reordering-responses-with-external-ram) uses the latter: a read can spend a delivery on arrival, but a pop cannot replenish the sender until the next cycle.

### Virtual-channel sender

[`br_credit_sender_vc<N, W, MAX_CREDIT, POP_MAX, REGISTER_POP>`](modules/credit_sender_vc_block.bx) shares one `W`-bit link among `N` virtual channels (VCs). The defaults are `(2, 1, 1, 1, false)`. Each VC has its own balance, reload, returns and withholding. Apply the [credit limits](#credit-accounting) separately to each VC, with `N >= 2`, `W >= 1` and `1 <= POP_MAX <= MAX_CREDIT`. A return can fund a push immediately. An accepted push spends one credit even when delivery is delayed.

**Connect an external arbiter.** The [transition](modules/credit_sender_vc.x) requests service for each valid VC with available credit. Drive `can_grant[i]` high if VC `i` would win by requesting, even when idle. The arbiter must produce `grant == (request & can_grant)` with exactly one winner whenever any VC requests service. The sender always asserts `enable_priority_update`. Only funded, eligible VCs see `push_ready`. The [clocked examples](tests/credit_sender_vc_test.bx) connect fixed-priority and round-robin arbiters. In the latter, VC 1 starts with its only credit withheld. Two returns let it win the next turn and leave two credits after the debit.

Unlike `br_credit_sender`, **neither reset blocks the live handshakes**. Either reset reloads every balance from `credit_initial` at the edge. Only local reset drives `pop_sender_in_reset`. With `REGISTER_POP`, this indication, the word and its VC tag arrive one cycle later. Local reset clears the registered valid bit but a live winner still updates the word and tag. Receiver reset alone does not flush the pop stage. Sample `pop_data` and `pop_vc` only when `pop_valid` is high. The [DSLX contract](tests/credit_sender_vc_contract.x) checks admission and credit conservation. The [BX invariants](tests/credit_sender_vc_invariant.bx) compare both modes with independent per-VC balances and check the raw word and tag even while invalid.

### Receiver

In `br_credit_receiver`, `pop_data[i]` always follows `push_data[i]`. Only `pop_valid[i]` qualifies that lane. The receiver stores no payload. All flows share one credit pool. A credit returned by the attached buffer can fund a release in the same cycle. Withholding reserves part of the pool. A stall stops new releases without blocking data or returns. Either reset suppresses pop valids and new releases and reloads the pool from `credit_initial`. During reset `credit_available` still reflects the current balance, returns and withholding. Only local reset is reported back to the sender. With `REGISTER_PUSH`, both the reset indication and released credits reach the sender one cycle later, even if a stall or reset has since begun. [Receiver transition](modules/credit_receiver.x) · [Clocked timing test](tests/credit_receiver_test.bx)

**No combinational round trip.** With `REGISTER_PUSH = false`, `pop_credit` cannot exceed the credits outstanding **before** this cycle: earlier deliveries minus earlier returns. This includes credits still held by the sender as well as occupied slots. A new credit can fund a push now, but cannot itself be returned now. A word using an older credit can bypass an empty buffer, return its credit and trigger immediate reissue. With `REGISTER_PUSH = true`, a delivery arriving now was issued earlier and can already fund that bypass. The [return monitor](tests/credit_receiver_model.bx) clears outstanding credits on either reset and skips the timing check on that cycle.

The [receiver invariant](tests/credit_receiver_invariant.bx) compares every port under arbitrary inputs and reset skew after local reset. The attached buffer shares local reset and starts empty, with no sender credits and an in-range initial pool. Each push spends a delivered credit and each return frees a slot, possibly on the same cycle. Under these accounting conditions the pool, pending delivery, sender credits and occupied slots sum to the initial capacity, even without the timing check. Timely returns also fit the pool before release. A sender-only reset must leave the buffer empty and reload the same capacity to preserve accounting. Otherwise accounting resumes at the next local reset.

## FIFOs

### Flop-array FIFO

The single-clock [`br_fifo_flops<D, W, BYPASS, REGISTER_POP>`](modules/fifo_flops_block.bx) uses one flop array with combinational reads. Capacity is always `D >= 2`. A full FIFO rejects a push even on a pop. The table counts cycles from a push into an empty FIFO to the first assertion of `pop_valid`.

For [native BX payloads](#native-bx-payloads), use `fifo_flops<T, D, BYPASS, REGISTER_POP>`. The defaults are depth two, bypass enabled and an unregistered pop. The ring stores `T` directly. With `REGISTER_POP`, a forward flow register holds the head and the ring stores the remaining words.

| `BYPASS` | `REGISTER_POP` | Flop-array rows | First valid pop |
|---|---|---|---|
| true | false (default) | D | Same cycle |
| false | false | D | 1 cycle later |
| true | true | D − 1 | 1 cycle later |
| false | true | D | 2 cycles later |

With registered outputs and no bypass, `empty` can be low a cycle before `pop_valid` goes high. This also happens when a push replaces the last word on a pop. With registered outputs and bypass, the registered head replaces one backing row, leaving a single row at depth two.

Reset empties the queue at the edge. Current handshakes and status projections stay live, and enabled writes to the array and head payload still happen. The [FIFO invariant](tests/fifo_flops_invariant.bx) relates two width-based copies and the native FIFO to an independent queue. Across all four modes it checks that all status and handshake outputs agree, valid data agrees even during a stall, and `D` consecutive ready cycles with no pushes drain the FIFO. [DSLX contract](tests/fifo_flops_contract.x) · [Clocked timing tests](tests/fifo_flops_test.bx)

### Flop-array FIFO with push credits

[`br_fifo_flops_push_credit`](modules/fifo_flops_push_credit_block.bx) uses one tile and zero RAM pipeline stages. The table above gives its row count and pop timing. Independently, `REGISTER_PUSH` delays credit delivery and the local reset indication by one cycle. Each pop returns a credit that can fund a release immediately. Stall and withholding limit new releases. A funded push can still enter the FIFO.

Either local or sender reset blocks incoming pushes and new credit releases. The current head and a previously registered credit may remain visible until the edge. At the edge the queue empties and the receiver loads `credit_initial_push`. Neither the flop array nor the head payload is reset. Only local reset is reported to the sender.

The [DSLX contract](tests/fifo_flops_push_credit_contract.x) and [BX invariants](tests/fifo_flops_push_credit_invariant.bx) check all eight modes. Every valid head matches the oldest accepted word, even under backpressure, regardless of uninitialized payloads. The [credit invariant](tests/fifo_push_credit_model.bx) proves that funded pushes have space and that the receiver pool, pending delivery, sender balance and queued items sum to the allocation. The standalone proof starts each allocation with zero sender credits, discards outstanding credits on reset and spends only credits delivered on earlier cycles. When connecting a [sender](#sender), check both the return limit and the combinational path through the bypass. The allocation must be at most `D`, even when `MAX_CREDIT > D`. Withholding must be at most `MAX_CREDIT` and zero when `WITHHOLD = false`.

### FIFO staging buffer

The `br_fifo_staging_buffer` invariant enqueues a RAM word when its read request is accepted. The RAM must return it exactly `LATENCY` cycles later and flush outstanding requests on reset. A bypass accepted in the meantime takes its place behind the read, even when the bypass and response arrive together. The proof checks issue, capacity, pop timing and every valid pop against the queue under arbitrary stalls and idle payloads. `pop_empty` accounts for outstanding reads, so `!pop_empty` can precede `pop_valid`. [Staging transition](modules/fifo_staging_buffer.x) · [Clocked staging invariant](tests/fifo_staging_buffer_invariant.bx)

The port corrects an ordering bug in [Bedrock's registered staging buffer](https://github.com/xlsynth/bedrock-rtl/blob/859cf54acc1d480484882a221fc2a9994a4353e2/fifo/rtl/internal/br_fifo_staging_buffer.sv#L409-L484) when bypass is enabled and `3 <= S <= LATENCY`. All `S` slots can be reserved while the pop register is still empty. The oldest read and the newest word then share a lane in the `S - 1` entry ring. The port sends that read directly to the pop register when it returns, leaving the newer word in the ring. This preserves capacity and uses no extra flops. At `S = LATENCY = 3` with `INCLUSIVE = false`, two reads of 1 and 2 followed by a bypass of 3 pop as 1, 2, 3. Bedrock pops 3, 2, 1. [Clocked ordering regressions](tests/fifo_staging_buffer_test.bx)

### External 1R1W RAM controller

The single-clock `br_fifo_ctrl_1r1w` drives an external RAM. The RAM must accept every request, sample reads on issue and make a write visible to a read of that row one cycle later. With zero read latency and unregistered pop, the controller rereads the head until it pops. Otherwise it stages `LATENCY + 1` words, including the optional pop register. FIFO depth `D` must exceed staging depth. With staging and bypass, `RAM_DEPTH` can be as small as `D - LATENCY - 1`. Otherwise it must be at least `D`.

The controller invariant relates the staged prefix, outstanding reads and unread RAM rows to the same ordered queue. The proof models an unreset RAM, checks that every read addresses a row written since reset, and rules out same-row read/write collisions and overwrites of unread words. It checks status projections and stability of a stalled pop. If the consumer stays ready and pushes stop, the FIFO drains within `D` cycles with bypass or `D + LATENCY + REGISTER_POP` cycles without it. The RAM write data always follows the push data, even when idle. Only valid pops and RAM writes consume their payloads. Synchronous reset empties the FIFO and requires the RAM wrapper to discard pending responses. Current requests and projected counts remain live during reset. [Controller transition](modules/fifo_ctrl_1r1w.x) · [Clocked controller invariant](tests/fifo_ctrl_1r1w_invariant.bx)

### External 1R1W RAM controller with push credits

The single-clock `br_fifo_ctrl_1r1w_push_credit` uses the same FIFO and external RAM contract. The standalone proof funds every push with an earlier delivery. A pop returns one credit, which the receiver can reissue immediately. A full FIFO still rejects a push on that cycle, so the [sender](#sender) must not use that return to push a replacement immediately. `push_credit_stall` prevents new releases while previously funded pushes can continue. With `REGISTER_PUSH`, the sender sees releases and the local reset indication one cycle later. [Credit FIFO transition](modules/fifo_ctrl_1r1w_push_credit.x) · [Full FIFO timing test](tests/fifo_ctrl_1r1w_push_credit_test.bx)

Either reset suppresses new pushes and credit releases. At the reset edge the FIFO empties and the receiver loads `credit_initial_push`. The sender must discard credits from before the reset. The RAM wrapper must discard pending responses on either reset. Pop and read signals and previously registered credits can remain live until that edge. The [credit FIFO invariant](tests/fifo_ctrl_1r1w_push_credit_invariant.bx) checks the queue and tracks the allocation across the receiver pool, registered credits awaiting delivery, sender credits and FIFO items. The allocation must be at most `D`, even if a larger `MAX_CREDIT` widens the counter. Withholding must be at most `MAX_CREDIT` and must be zero if `WITHHOLD = false`. Under this protocol, a funded push always has space. The [shared FIFO model](tests/fifo_ctrl_1r1w_model.bx) also proves that, absent reset, a nonempty FIFO presents its head within `LATENCY + REGISTER_POP` cycles even if the consumer is only intermittently ready. Once the FIFO drains, an exhausted sender receives a credit within one cycle if reset and stall are low and withholding is below the allocation.

The [DSLX contract](tests/fifo_ctrl_1r1w_push_credit_contract.x) proves that clearing FIFO control makes unrelated FIFO states agree on all live words and controls. The [BX invariant](tests/fifo_ctrl_1r1w_push_credit_invariant.bx) checks the credit reload and reset indication. With common inputs, every subsequent output agrees, including during later resets, except `pop_data` when `pop_valid` is low. For a multi-lane bypass buffer, a RAM response outside reset must correspond to a read issued `LATENCY` cycles earlier with no intervening reset. Otherwise a stale lane pointer can determine where the response is stored.

### Shared FIFO reads with pop credits

The shared pop controllers arbitrate `P` RAM read ports among `N` logical FIFOs. The caller manages the heads and the RAM. Use at least two FIFOs and two rows, a positive word width and credit limit, and a power-of-two port count no larger than depth `D`. Hold each valid head and its in-range address until accepted. An empty FIFO must not present a valid head.

Each funded head requests port `head % P`. A [credit return](#credit-accounting) can fund a read immediately. For each FIFO the replenished balance must fit `MAX_CREDIT` before the debit. Initial credit and withholding must also fit this limit. Increasing withholding can withdraw a request even while the head stays valid.

**Built-in LRU.** [`br_fifo_shared_pop_ctrl_credit<P, N, D, W, MAX_CREDIT, REGISTER_DEALLOCATION, LATENCY>`](modules/fifo_shared_pop_ctrl_credit_block.bx) connects the external-arbiter controller to one [LRU arbiter](modules/arb_lru.x) per port. Either reset restores lower-index priority at the edge. Each read moves its winner to the back of that port's order only. In the [clocked example](tests/fifo_shared_pop_ctrl_credit_test.bx), FIFO zero wins on the even bank and then beats FIFO two on the odd bank the next cycle.

The [rank invariants](tests/fifo_shared_pop_ctrl_credit_invariant.bx) check that a FIFO can lose arbitration at most `N - 1` times on a port between wins or resets. A cycle without a request on that port neither counts as a loss nor erases progress, so a gap in funding can delay service indefinitely.

**External arbitration.** [`br_fifo_shared_pop_ctrl_credit_ext_arbiter<P, N, D, W, MAX_CREDIT, REGISTER_DEALLOCATION, LATENCY, ALWAYS_GRANTS>`](modules/fifo_shared_pop_ctrl_credit_ext_arbiter_block.bx) lets the caller supply one arbiter per port. On each port, `arb_grant` must equal `arb_request & arb_can_grant` and select at most one FIFO. With `ALWAYS_GRANTS` (the default), a port with requests must grant one that cycle. Otherwise the arbiter may defer service by making no requester eligible. Priority updates are always enabled. An eligible, funded FIFO can see ready even when idle. [Issue logic](modules/fifo_shared_pop_ctrl_credit_ext_arbiter.x) · [Credit and arbitration contract](tests/fifo_shared_pop_ctrl_credit_ext_arbiter_contract.x)

**A head pops when its read issues, not when the data returns.** Each accepted head spends one credit and releases its row, either immediately or one cycle later with `REGISTER_DEALLOCATION`. The RAM must sample every issued address and return exactly one response on the same port `LATENCY` cycles later. The block delays the winning FIFO ID, but passes through RAM response valid and data. In the [two-port example](tests/fifo_shared_pop_ctrl_credit_ext_arbiter_test.bx), rows 4 and 6 compete for port zero while row 3 uses port one. Row 6 issues a cycle later. All FIFOs can already report empty when the first two words arrive because `pop_empty` follows `ram_empty`.

Neither reset masks current reads or responses. At the edge, either reset reloads `credit_initial_pop`, clears registered deallocations and flushes tag pipeline validity. Tag payloads still capture on their normal enables. Discard outstanding reads across reset, including reads issued on the reset edge. Only local reset drives `pop_sender_in_reset`. The [clocked invariants](tests/fifo_shared_pop_ctrl_credit_ext_arbiter_invariant.bx) check zero-, one- and two-cycle RAM latency, including independent resets.

## RAM

### Address decoding and read responses

In `br_ram_addr_decoder`, tile `i` observes its address under `out_valid[i]` and its write data under `out_data_valid[i]`. A read can assert the address guard alone. At zero stages, the enabled datapath drives the input word on every tile, including idle tiles. With registered stages, reset clears the guards and each payload stage captures only under its own predecessor's guard. The clocked proof tracks the input transaction through the configured delay and checks the tile and payload when each guard is asserted. [Decoder](modules/ram_addr_decoder.x) · [Clocked transaction invariant](tests/ram_addr_decoder_invariant.bx)

In `br_ram_data_rd_pipe`, all width slices of a returning depth tile must be valid together, and at most one depth tile may return a word in a cycle. The reader observes `data` when `valid` is high, after `WIDTH_STAGES + DEPTH_STAGES` cycles. Synchronous reset clears the pipeline valids. A single depth tile still drives its live or retained word during bubbles. With multiple depth tiles, an all-zero output select drives zero. [Read-data join](modules/ram_data_rd_pipe.x) · [Clocked response invariants](tests/ram_data_rd_pipe_invariant.bx)

### Flop arrays

The `br_ram_flops` port covers a single-clock, full-word 1R1W RAM with one tile, zero pipeline stages, and `UseStructuredGates = 0`. Its `rd_data_valid` follows `rd_addr_valid` even for a row that has never been written. With memory reset disabled, the caller can observe arbitrary initial contents on a valid read. A write with known data establishes the addressed row's value. With bypass enabled, a simultaneous read of that row sees the new data immediately. With memory reset enabled, a reset edge establishes zero in every row. The clocked proof tracks the most recent write to an arbitrary row and checks its read data, including on idle reads. [RAM transition](modules/ram_flops.x) · [Clocked RAM invariant](tests/ram_flops_invariant.bx)

The single-clock `br_ram_flops_tile` uses behavioral read muxes (`UseStructuredGates = 0`). Multiple ports may write simultaneously to distinct rows. A masked write establishes only the enabled subwords. With memory reset disabled, a valid read can therefore return a mix of known and unwritten subwords. Bypass forwards each enabled subword immediately and exposes the prior contents of the others, including on a cycle when reset clears the after-state. At depth one every read port drives the sole row even on idle cycles. At greater depths an idle read with an unused address encoding can produce `X` in Bedrock and produces zero in DSLX. [Tile transition](modules/ram_flops_tile.x) · [Clocked subword invariant](tests/ram_flops_tile_invariant.bx)

### Initialization sweeps

[`br_ram_initializer<D, W>`](modules/ram_initializer_block.bx) drives a RAM write port for `D >= 2` rows of `W >= 1` bits (defaults 2 and 1). After the initializer has been reset, sampling `start` while idle begins a sweep on the following cycle. While `busy`, the initializer writes one row per cycle in ascending order from zero and ignores `start`, even on the last write. A held `start` begins another sweep when sampled while idle.

**One uninterrupted sweep fills every row of `br_ram_flops` regardless of its initial contents.** The RAM must accept every write without competing writers. Hold `initial_value` stable from the accepted start through the final write. The initializer forwards this value directly to `wr_data` without storing it. Synchronous reset aborts the sweep and returns the initializer to idle at row zero. With RAM reset disabled, the write on the reset edge still lands and later rows retain their previous contents. Idle alone therefore does not guarantee initialization. [DSLX sweep proof](tests/ram_initializer_contract.x) · [BX proof with an arbitrary RAM row](tests/ram_initializer_invariant.bx) · [Abort and restart test](tests/ram_initializer_test.bx)

## CSR routing

[`br_csr_demux_select_onehot<A, C, N, RETIME>`](modules/csr_demux_block.bx) routes a CSR request to one of `N` downstreams. Supply a one-hot-or-zero selection on each valid request. With no selection, the demux returns `DECERR` one cycle later with zero read data and no slave error. The address width `A` must be positive and the data width `C` must be 32 or 64.

[`br_csr_demux`](modules/csr_demux_block.bx) uses the [address decoder](modules/demux_addr_decode.x) to supply that selection. When `HAS_DEFAULT` is true, the last lane takes misses instead of generating a local error. It has an outgoing mask but no base or size. At least one explicit range is required.

**Hold the selected base stable from issue through delivery on a normalized, delayed lane.** The demux selects a lane at issue using the masked address, but forwards the original address. At delivery it subtracts the **live** base on normalized lanes, then applies the outgoing mask. Changing the base in flight can change the delivered address without changing the destination. Sizes and unselected bases need not stay fixed.

**Timing and abort.** `Timing<3> { stages: [0, 2, 1] }` gives lane 0 a direct path, lane 1 two cycles **each way** and lane 2 one cycle each way. Abort is broadcast with each lane's forward delay, independently of valid. It does not flush requests, replies or a pending decode error. Synchronous reset clears registered valid bits, abort history and the local error. Payload flops still capture on their normal enables, and direct paths remain live.

**One outstanding request.** Do not issue with abort or while waiting for a reply. A downstream may reply at most once, after delivery. The [response mux](modules/csr_demux.x) uses returning valid bits, not the current selection. Simultaneous replies are ORed, not arbitrated. After a timeout, drain or rule out any late reply before reusing the bus.

The [DSLX contracts](tests/csr_demux_contract.x) check routing, lane ordering and response merging. The [BX scoreboard](tests/csr_demux_invariant.bx) checks transaction conservation, timing and payloads for the three delays above, with explicit selection and with decoding both with and without a default. It does not assume eventual replies. The [validity proof](tests/csr_demux_validity.bx) varies idle requests, unstrobed bytes and invalid replies independently. Bases are live configuration even when upstream valid is low. The [clocked tests](tests/csr_demux_test.bx) connect a memory interface and show what happens if a base changes too early.

## CSR memory interface

[`br_csr_mem_interface<A, C, D, W, REGISTER_MEM_OUTPUTS, REGISTER_RESPONSE_OUTPUTS, ENABLE_PARTIAL_WRITES>`](modules/csr_mem_interface_block.bx) connects Bedrock's CSR bus (SCB) to an external single-port memory. It stores one pending request, not the memory itself. Pulse `req_valid` once per transaction. Do not issue another request while one is outstanding or assert `req_abort` with a new request. The memory accepts an offer on `mem_access_valid && mem_access_ready` and supplies exactly one `mem_read_data_valid` return per accepted read. With neither interface registered, return reads no earlier than the cycle after issue to avoid a combinational SCB response.

**Addressing and strobes.** The CSR bus has `A` byte-address bits and `C` data bits (32 or 64). The memory has `D` words of `W` bits (a power of two from 8 through `C`), fitting in that byte range. The [transition](modules/csr_mem_interface.x) removes the byte offset and takes the low memory address bits, at least one even at depth one. If only offset bits exist, BX supplies zero for the missing address bit; Bedrock's slice extends past the port. Decode the range and check permissions upstream. Bedrock's `EnableAddressRangeCheck` controls assertions only, unused row codes pass through, `req_privileged` and `req_secure` are ignored, and `resp_decerr` is always false.

Write strobes, not address bits, select a single `W`-bit lane of the bus. A misaligned access, a write spanning lanes or a partial write with partial writes disabled returns `resp_slverr` without accessing memory. An aligned write with no strobes succeeds without accessing memory. Read data is replicated across all lanes and the memory supplies the read error bit.

**Timing and abort.** Registering memory outputs delays the first offer by one cycle. Otherwise an offer can pass through immediately. Both modes hold a stalled offer until acceptance or abort. Before the optional response register, local completions take one cycle, writes respond on acceptance with registered memory outputs or one cycle after acceptance otherwise, and reads respond on the memory return. Registering responses adds one cycle to all three paths. The registered data holds the last returned word even on writes; observe it only on read responses.

An abort drops a still-stalled request at the edge. **A handshake on the abort edge still counts.** An accepted write is acknowledged and a late read return is forwarded. There are no response tags or stale-return filters: ensure any late response drains before reusing the interface. Synchronous reset clears all state to zero without masking current outputs. Coordinate reset with the memory so an old read cannot be mistaken for a new one.

**Bedrock checks versus hardware.** The port follows synthesized behavior. With assertions enabled, Bedrock's mux can flag multi-lane strobes even though the bridge handles them as an error. Its request buffer also checks for no offer the cycle after abort, which can flag a fresh fall-through request. Neither check gates the datapath. The RTL range checker compares a truncated byte address against a word count even when idle; its separate static capacity check can overflow at 31 or more address bits. The port checks capacity using bit widths instead.

The [DSLX contracts](tests/csr_mem_interface_contract.x) check lane selection, errors and response timing. The [BX scoreboard](tests/csr_mem_interface_invariant.bx) checks all eight modes across arbitrary stalls, aborts and read returns, including overlapping response sources. The [validity proof](tests/csr_mem_interface_validity.bx) varies idle requests, disabled write bytes and invalid read returns independently and compares every response bit, even when idle. [Clocked abort and reset examples](tests/csr_mem_interface_test.bx)

## Trackers

### Sequential allocation

[`br_tracker_sequence<N, A, ID_WIDTH>`](modules/tracker_sequence_block.bx) allocates consecutive IDs modulo `N` and frees them in allocation order. It requires `N >= 2`, `1 <= A <= N` and `ID_WIDTH >= ceil(log2(N))`. The defaults are two IDs, a batch limit of one and the minimum ID width. A synchronous reset edge frees every ID and starts the sequence at zero.

All candidate IDs and both counts reflect the current state, even during reset. The first `alloc_sendable = min(A, free_entry_count)` IDs are free. The caller takes the first `min(alloc_receivable, alloc_sendable)` of them. When `dealloc_valid` is high, `dealloc_size` must be in `1..=min(A, allocated_entry_count)`. That many of the oldest live IDs become free at the edge. They cannot fund an allocation on the same edge. When `dealloc_valid` is low, the size is ignored.

The [DSLX contract](tests/tracker_sequence_contract.x) models the live IDs as a circular interval. The [BX invariants](tests/tracker_sequence_invariant.bx) track the actual accepted IDs in a queue. They check wraparound, no live ID reuse and `free_entry_count + allocated_entry_count = N`. Taking all `N` IDs in one batch leaves the cursor unchanged and the free count at zero. The [clocked tests](tests/tracker_sequence_test.bx) exercise a full ring starting at a nonzero ID and simultaneous allocation and return.

### Free-list allocation

[`br_tracker_freelist<N, A, D, REGISTER_ALLOC, PREALLOCATED, BYPASS, COUNT_DELAY>`](modules/tracker_freelist_block.bx) tracks `N` IDs with up to `A` allocations and `D` returns per cycle. It requires `N > A >= 1` and `D >= 1`. The defaults are two IDs, one port each way, registered allocation, no preallocated IDs, and no bypass.

- The caller takes the first `min(alloc_receivable, alloc_sendable)` IDs, starting at lane zero. Every offered ID is observable, even during a stall. The [bitmap transition](modules/tracker_freelist.x) selects the lowest eligible IDs first. A registered stage appends them behind any unconsumed IDs. A direct offer can change under backpressure.
- Each set bit of `dealloc_valid` qualifies one return ID. Valid IDs must be in range, distinct, and owned by the caller at the start of the cycle. Inactive ports can carry arbitrary IDs. With direct allocation and bypass, an ID can be returned and taken in the same cycle and remains owned.
- A synchronous reset edge restores ownership to the `PREALLOCATED` bitmap and empties the allocation stage and count pipeline. Outputs remain live up to the edge. The single-lane forward register can capture an ID on that edge even though it clears validity. Ignore its ID when `alloc_sendable = 0`. Unused lanes in the other modes are zero after reset.

| `REGISTER_ALLOC` | `BYPASS` | Minimum cycles from return to offer |
|---|---|---:|
| false | true | 0 |
| false | false | 1 |
| true | true | 1 |
| true | false | 2 |

`dealloc_count` counts valid return ports after `COUNT_DELAY` cycles. The delay ranges from zero to the latency in the table and defaults to that latency. If the count is used to return credits early, allow another `latency - COUNT_DELAY` cycles before spending those credits.

The [DSLX contract](tests/tracker_freelist_contract.x) checks both bypass settings against an ascending scan. The [BX invariant](tests/tracker_freelist_invariant.bx) checks that every ID is either owned, staged, or free in the bitmap, with no overlap. On legal returns it checks order, uniqueness, and count timing. Returning `k` IDs guarantees at least `min(k, A)` offers at the latency in the table unless reset intervenes. This is a capacity guarantee. Priority and already staged IDs determine which IDs appear.

The [first-cycle regression](tests/tracker_freelist_test.bx) returns a preallocated ID immediately after reset. With registered allocation and bypass, this can exceed [Bedrock’s encoder assertion bound](https://github.com/xlsynth/bedrock-rtl/blob/ce71c1da052f8f1b38cc0d51bffa582f2ec0d563/tracker/rtl/br_tracker_freelist.sv#L182-L201). The bound has no effect on selection. The port accepts the return and preserves both IDs.

### In-order retirement

[`br_tracker_reorder<N, ID_WIDTH>`](modules/tracker_reorder_block.bx) allocates one ID at a time, accepts completions in any order and retires IDs in allocation order. It requires `N >= 2` and `ID_WIDTH >= ceil(log2(N))`. The defaults are two entries and the minimum ID width.

- An `alloc_valid && alloc_ready` handshake allocates the offered ID. Each `dealloc_valid` must name an unfinished ID allocated on an earlier edge. The tracker records the completion even while retirement is stalled.
- Once the oldest ID's completion is recorded, `dealloc_complete_valid && dealloc_complete_ready` retires it. The ID counts as allocated until that edge. A full tracker can offer it again on the following cycle. Both offers remain stable under backpressure.
- Outputs describe the current state, including while reset is asserted. A synchronous reset edge cancels all outstanding work, clears both cursors and the completion bitmap, and frees all IDs.

The [DSLX contract](tests/tracker_reorder_contract.x) and [BX queue proof](tests/tracker_reorder_invariant.bx) check ordering, count conservation and no live ID reuse under the completion rule above. The [clocked test](tests/tracker_reorder_test.bx) completes IDs in order 2, 0, 1 and retires them in order 0, 1, 2. A separate BX invariant proves that the retirement cursor stays below `N` after reset for **all binary inputs**, even illegal completions. This rules out an undefined [Bedrock bitmap read](https://github.com/xlsynth/bedrock-rtl/blob/ce71c1da052f8f1b38cc0d51bffa582f2ec0d563/tracker/rtl/br_tracker_reorder.sv#L132-L137) at unused cursor encodings. The hardware ignores the input ID while `dealloc_valid` is low, although Bedrock's simulation assertion still requires its padding bits to be zero.

### Reordering responses with external RAM

[`br_tracker_reorder_buffer_ctrl_1r1w<N, ID_WIDTH, W, L, REGISTER_POP>`](modules/tracker_reorder_buffer_ctrl_1r1w_block.bx) adds payloads to the reorder tracker. It uses the same ID bounds and defaults, a positive payload width `W` (default 1), fixed RAM read latency `L` (default 0) and optional registered pop outputs (default off). The caller supplies the ID-indexed 1R1W RAM. The controller has a separate `L + 2` entry response FIFO backed by a flop array.

- Each valid unordered response must name an unfinished ID allocated on an earlier edge. It writes the payload to that ID's RAM address. Reads issue in allocation order, each reserving a FIFO slot until the consumer pops the payload.
- **The ID is freed on read issue.** The RAM must accept every request and return the word sampled at issue exactly `L` cycles later, with `ram_rd_data_valid` aligned to the delayed read strobe. A new owner can overwrite the same row before the old read returns. For `L = 0`, [`read_request`](modules/tracker_reorder_buffer_ctrl_1r1w.x) determines the strobe independently of the response.
- An empty FIFO can forward a returning word immediately. `REGISTER_POP` adds one cycle. The pop port carries data only. `resp_pending` stays high while any accepted allocation awaits a pop, including during RAM latency and backpressure.
- Reset blocks read issue and acceptance of RAM responses immediately. Allocation offers, RAM writes and buffered pops stay live until the edge. That edge discards outstanding work and restores the FIFO credits. The RAM must flush its read-valid pipeline. The registered credit interface keeps new reads blocked for one more cycle.

The [DSLX contract](tests/tracker_reorder_buffer_ctrl_1r1w_contract.x) and [BX invariants](tests/tracker_reorder_buffer_ctrl_1r1w_invariant.bx) track a [queue of allocations](tests/tracker_reorder_buffer_ctrl_1r1w_model.x) through RAM, in-flight reads and buffered responses. They check payload order, credit conservation, `resp_pending` and absence of simultaneous reads and writes to the same row. The [clocked regression](tests/tracker_reorder_buffer_ctrl_1r1w_test.bx) overwrites reused IDs both in flight and behind a stalled pop.

### Reordering responses with a flop array

[`br_tracker_reorder_buffer_flops<N, ID_WIDTH, W, REGISTER_POP>`](modules/tracker_reorder_buffer_flops_block.bx) includes the backing storage. It connects the controller at `L = 0` to an `N × W` flop array with a combinational read, no write bypass and no array reset. An enabled write still updates its row on a reset edge. The controller has two response slots in either pop mode. Registering the pop adds one cycle before the first response is offered.

The controller's bounds and defaults apply. In particular, `N >= 2` and `ID_WIDTH` defaults to `ceil(log2(N))`. [Bedrock's wrapper](https://github.com/xlsynth/bedrock-rtl/blob/ce71c1da052f8f1b38cc0d51bffa582f2ec0d563/tracker/rtl/br_tracker_reorder_buffer_flops.sv#L8-L18) defaults to one ID bit and requires an explicit width for more than two entries.

Under the same completion rule, the [DSLX contract](tests/tracker_reorder_buffer_flops_contract.x) and [BX invariants](tests/tracker_reorder_buffer_flops_invariant.bx) prove that every valid pop after reset carries the correct payload regardless of the initial contents of either flop array. Ignore pop data while pop valid is low. The [clocked test](tests/tracker_reorder_buffer_flops_test.bx) overwrites ID 0 while its earlier response is stalled and checks both pop modes through the last pop.

### Queuing IDs in external pointer RAM

[`br_tracker_linked_list_ctrl<D, P, N, L>`](modules/tracker_linked_list_ctrl_block.bx) keeps one FIFO of IDs across `N` interleaved lists. The controller caches list heads and tails. An external RAM stores the links. The defaults are two IDs, one write port, one list, and zero read latency. Legal configurations have `D >= 2`, `1 <= P <= D`, `1 <= N < D`, and `L >= 0`.

- Every asserted `next_tail_valid[p]` appends an ID. There is no push-side ready signal. IDs must be in range, distinct, and absent from the queue **before** this cycle's pop. A freelist feeding this controller must prevent same-cycle reuse of the popped ID.
- Active ports append in increasing order, skipping holes. Each successive ID goes to the next list. With two lists, appending `[a, b, c, d, e]` builds the chains `a → c → e` and `b → d`. Popping alternates between the lists and returns `a, b, c, d, e` in order.
- Apply each valid pointer write at the edge. A read samples the successor at issue. Return that value with `ptr_ram_rd_data_valid` exactly `L` cycles later, even if the address has since been reused. At zero latency the response is combinational. Observe RAM addresses and data only under their respective valid bits.
- `items` counts all queued IDs. A nonempty queue can have `head_valid = 0` while a read is pending. Once valid, the head stays valid and stable until a pop or reset. Interleaving limits the wait for a nonempty queue's head to `max(0, L + 1 - N)` cycles.

Reset empties the lists and restarts both selectors at list zero. For positive latency, flush pending RAM responses at reset so no pre-reset or reset-edge request returns afterward. Current requests stay live through that edge. Pointer registers keep their normal write enables, and the RAM contents need no initialization.

The [DSLX transition](modules/tracker_linked_list_ctrl.x) separates requests from response handling so a combinational RAM can use the live read address. The [DSLX contract](tests/tracker_linked_list_ctrl_contract.x) and [BX invariants](tests/tracker_linked_list_ctrl_invariant.bx) compare against [one ordered queue](tests/tracker_linked_list_ctrl_model.x). They check occupancy, every valid head, every effective RAM operation, and absence of write/write and read/write address conflicts. The [clocked tests](tests/tracker_linked_list_ctrl_test.bx) connect a zero-latency flop array and exercise sparse, chained appends with two-cycle reads.

## Counters and delays

### Counters

In `br_counter`, both the stored `value` and the combinational `value_next` are observable. Reset samples `initial_value` into storage. An increment or decrement with unknown data can affect `value_next` on the reset cycle even when the sampled reset value is known. With known controls, each change operand contributes only when its valid bit is high and the reinit policy permits the change. [Counter transition](modules/counter.x) · [Clocked count invariant](tests/counter_invariant.bx)

[`br_counter_incr`](modules/counter_incr_block.bx) uses `br_counter` with decrements disabled. Reinitialization selects `initial_value` as the base. With `REINIT_AND_INCR` enabled, a simultaneous valid increment applies to that base. Reset loads `initial_value` without masking the projected count. [DSLX contract](tests/counter_incr_contract.x) · [Clocked invariant](tests/counter_incr_invariant.bx)

In `br_counter_decr`, the register's clock enable is `rst || reinit || decr_valid`. Reset loads `initial_value` into storage without overriding the combinational `value_next`. Unlike the bidirectional counter, the decrement-only block corrects a count only on borrow. For example, with a maximum of six, an idle count of seven before the first reset edge is still visible as seven on both ports. [Decrement transition](modules/counter_decr.x) · [Inline assertions and clocked proofs](modules/counter_decr_block.bx)

### Delay lines without valid bits

[`br_delay` and `br_delay_nr`](modules/delay_block.bx) expose every tap without a valid guard. Tap `i` occupies the word starting at bit `i * W` of `out_stages`. Tap zero always follows the live input, and tap `N` drives `out`. With zero stages (the default), both outputs follow the input even during reset.

A synchronous reset edge fills every registered tap of `br_delay` with `INIT_VALUE` (zero by default). On every other edge, each stage samples its predecessor. `br_delay_nr` has no reset and shifts on every edge. After `i` edges its tap `i` is independent of power-up state. The [DSLX contract](tests/delay_contract.x) and [BX invariants](tests/delay_invariant.bx) check these rules for binary values. In four-state simulation, an unknown input word can still travel through either line. All taps are known after `N` consecutive known samples if the live input and any reset control are also known.

### Loadable shift register

[`br_delay_shift_reg<N, W>`](modules/delay_shift_reg_block.bx) stores `N` words of `W` bits each. Both dimensions must be positive. `N` defaults to one and BX infers `W` from `shift_in`. The low word of `value` is stage zero. The high word drives `shift_out`. Both outputs show the stored data until the rising edge, including during reset. BX omits [Bedrock’s](https://github.com/xlsynth/bedrock-rtl/blob/fb18567dcf4c422df9fec927afa8004f35619867/delay/rtl/br_delay_shift_reg.sv) assertion-only `EnableCoverReinit` parameter.

[`br_delay_shift_reg_const<N, W, INIT_VALUE>`](modules/delay_shift_reg_block.bx) replaces the live `initial_value` port with a compile-time constant for both reset and reinit. `INIT_VALUE` defaults to zero and packs all `W * N` bits, not a single word repeated across stages.

**Reinit selects what to shift.** The [shared transition](modules/delay_shift_reg.x) starts with the parallel load if `reinit` is high and the stored words otherwise. If `shift_en` is high, it shifts those words toward the high end and inserts `shift_in` at stage zero. With one stage, only `shift_in` remains. With three byte stages, asserting both controls with a load of `0xaa_bb_cc` and `shift_in = 0x44` stores `0xbb_cc_44`. Synchronous reset overrides both controls and loads `initial_value` or `INIT_VALUE` **without shifting**.

The [DSLX contract](tests/delay_shift_reg_contract.x) checks the source of each word from arbitrary state. The [BX invariants](tests/delay_shift_reg_invariant.bx) check both outputs across all control combinations and repeated resets. For the default, three-byte and 195-bit cases, they prove the blocks agree after synchronous reset when `initial_value` is tied to `INIT_VALUE`. The [clocked test](tests/delay_shift_reg_test.bx) walks through the byte example.

### Delay lines with valid bits

In `br_delay_valid`, tap zero is the live input. Output word `j`, starting at bit `j * W`, is observable when `out_valid_stages[j]` is high. For registered tap `j >= 1`, the corresponding state guard is `state.valid[j - 1]`. Reset clears those registered guards. With `FIRST_STAGE_UNGATED`, stage one can capture an unknown word while `in_valid = 0`. Its guard is low for that word, and a later valid word arrives with its own payload. [Delay transition](modules/delay_valid.x)

In [`br_delay_valid_nr`](modules/delay_valid_nr_block.bx), even the valid bits start uninitialized. Trust registered tap `j` only after `j` rising edges with known input validity and known payload on valid cycles. Driving `in_valid = 0` for `N` edges flushes every valid bit but does not clear the gated payloads. Tap zero needs no warm-up.

## Error detection and correction

### Single-error detection

In `br_ecc_sed_encoder`, the consumer observes the codeword when `enc_valid` is high. Its low bits carry the input word and its high bit gives the codeword even parity. Enabling the input register delays the data before encoding. Enabling the output register delays the complete codeword. Each adds one cycle, and a reset edge clears the registered valids. With both disabled, the codeword follows the live input even while `data_valid` is low. [Parity encoder](modules/ecc_sed_encoder.x) · [Clocked encoder](modules/ecc_sed_encoder_block.bx)

In `br_ecc_sed_decoder`, `dec_valid` guards the received codeword, its low data bits, and both error flags. Odd parity sets both flags, and the decoder forwards the received bits unchanged even when it detects an error. With both registers disabled, the raw outputs follow the live codeword even when `rcv_valid` is low. Each enabled stage adds one cycle and captures its payload when its incoming valid is high. Synchronous reset clears the registered valids. [Parity decoder](modules/ecc_sed_decoder.x) · [Clocked decoder](modules/ecc_sed_decoder_block.bx)

### Single-error correction and double-error detection

In `br_ecc_secded_encoder`, `enc_valid` qualifies the data, Hsiao parity bits, and full codeword. The data width selects the same matrix as Bedrock for widths 4 through 1024. For example, five data bits produce a 13-bit codeword with five parity bits, three zero padding bits, and the five data bits in descending significance. Each optional register adds one cycle. A registered codeword can hold arbitrary bits before its first capture, including in the padding. Every valid codeword has zero padding. [Hsiao encoder](modules/ecc_secded_encoder.x) · [Clocked encoder](modules/ecc_secded_encoder_block.bx)

In `br_ecc_secded_decoder`, the channel carries the encoder’s data and parity bits. Padding is implicit. On a valid transaction with one changed channel bit, the decoder sets `dec_error_ce` and restores the entire transmitted word, including parity. With two distinct changed bits, it sets `dec_error_due` and forwards the received word. `dec_valid` covers both cases. The optional input, syndrome, and output registers each add one cycle. [SECDED decoder](modules/ecc_secded_decoder.x) · [Clocked decoder](modules/ecc_secded_decoder_block.bx)

## Combinational DSLX ports

These ports are functions rather than clocked BX blocks. The `br_*` names identify the Bedrock components. The linked `.x` files contain the DSLX entry points and their QuickChecks.

### Selection and encoding

[`br_arb_fixed`](modules/arb_fixed.x) grants the lowest-index request. Its `can_grant` mask also includes idle lanes that would win if they requested. A lane's own request never affects its eligibility.

[`br_enc_priority_encoder` and `br_enc_priority_dynamic`](modules/priority_encoder.x) return up to `K` one-hot grants in order, with zeroes for unused slots. `priority_encode` starts at the low end unless `MSB_FIRST` is set. `priority_encode_dynamic` starts just after the one-hot `lowest_prio` and wraps around.

[`br_enc_bin2onehot`](modules/bin2onehot.x) requires an in-range index when valid and clears the mask when invalid. [`br_enc_onehot2bin`](modules/onehot2bin.x) accepts at most one set bit. Its valid bit distinguishes lane zero from an empty mask. [`br_enc_countones`](modules/countones.x) accepts any mask and returns enough bits to represent `N` itself.

### Data routing and shifts

[`br_mux_bin`](modules/mux_bin.x) clears both data and valid for unused indices. [`br_mux_bin_array`](modules/mux_bin_array.x) applies this rule independently to each output. [`br_mux_onehot`](modules/mux_onehot.x) expects at most one selection. A singleton always passes its input through; with multiple lanes an empty selection returns zero.

[`br_demux_addr_decode`](modules/demux_addr_decode.x) compares the masked address against each live range `[base, base + size)`. Zero size disables a range; an `A`-bit size cannot span all `2^A` addresses. Enabled ranges must not wrap or overlap. An overlap selects every matching lane. Bedrock's `addr_valid` and optional checks for power-of-two sizes, alignment and masks that preserve offset bits affect assertions only. The [DSLX contract](tests/demux_addr_decode_contract.x) checks selection and translation separately, including the optional default used by [CSR routing](#csr-routing).

[`br_demux_bin`](modules/demux_bin.x) and [`br_demux_onehot`](modules/demux_onehot.x) broadcast the word to every lane. Only valid is routed. Use an in-range binary index on valid cycles or a one-hot-or-zero mask.

[`br_shift_left`](modules/shift_left.x) moves whole symbols toward higher indices and [`br_shift_right`](modules/shift_right.x) toward lower ones. Both fill vacated lanes with `fill` and clear `out_valid` when the shift exceeds `MAX_SHIFT`. Bedrock packs lane zero at the low end; a DSLX array-to-bits cast puts element zero at the high end.

### Forks, joins and valves

These functions route handshake signals, not payloads. A [`br_flow_fork`](modules/flow_fork.x) transfers to all outputs together. Each output's valid depends on the other outputs' readiness, not its own. [`br_flow_fork_select_multihot`](modules/flow_fork_select_multihot.x) restricts the transfer to selected lanes. An empty selection accepts the push without sending it anywhere.

For independent backpressure, BX also provides [`flow_fork_select_multihot_pending<N>`](modules/flow_fork_select_multihot_pending_block.bx). This is a BX primitive, not a Bedrock port. It uses one bit per lane to remember who has accepted the current push. Each selected lane sees `pop_valid` until its own first handshake, regardless of the other lanes' readiness. The last acceptance completes the push on that cycle. An empty mask completes immediately. Consecutive pushes can use the same mask without a bubble.

Hold `push_valid`, `push_select_multihot` and the externally routed payload stable until `push_valid && push_ready`. The fork buffers neither the selection nor the payload. As in the combinational fork, the mask affects `push_ready` even when idle. Synchronous reset clears acceptance history without gating current outputs. Coordinate reset with the endpoints: a push presented again after reset is a new transaction. [DSLX transition](modules/flow_fork_select_multihot_pending_ctrl.x) · [Exactly-once invariant](tests/flow_fork_select_multihot_pending_invariant.bx) · [Clocked examples](tests/flow_fork_select_multihot_pending_test.bx)

A [`br_flow_join`](modules/flow_join.x) consumes all inputs together. Each input is ready when the consumer is ready and all other inputs are valid. [`br_flow_join_select_multihot`](modules/flow_join_select_multihot.x) joins just the selected lanes. An empty selection suppresses pop valid by default. With `ALLOW_EMPTY_SELECT = false`, the caller must select at least one lane.

[`br_flow_valve`](modules/flow_valve.x) passes ready and valid on enabled lanes and blocks both on disabled lanes. Changing the enable or the selection of a selective join can withdraw an offer during a stall.

## Comparing DSLX routines with four-state RTL

**The guarantee we want for a valid-guarded block is that, after reset, every valid observation is independent of uninitialized storage and invalid input payloads.** A register may hold an unknown word. What matters is whether that word can affect control or become visible as valid data, on this cycle or a later one.

- **Define what the consumer observes.** Ready and valid are observable every cycle. Payload is observable whenever its valid bit is high, including during a stall. A debug tap that reads raw payload every cycle has a stronger contract.
- **State what the caller guarantees.** Reset and handshake controls are known, and input payload is known whenever its valid bit is high. Payload may become unknown again on any cycle with valid low, however long the block has been running.
- **Use the proof that matches the claim.** A two-copy binary proof can establish that arbitrary choices for hidden bits give identical observations. Predicting exactly where `X` appears in simulation requires the four-state semantics of the particular RTL or netlist. Two Boolean-equivalent implementations can propagate `X` differently.

### Candidate contracts

For a transition from inputs and before-state to outputs and after-state, these names describe different guarantees.

| Contract | Assumption | Guarantee |
|---|---|---|
| X-immune | Inputs and before-state may contain unknowns. | Every output and after-state bit is known. |
| X-input-immune | Before-state is known. Inputs may contain unknowns. | Every output and after-state bit is known. |
| Valid-guarded | Reset establishes known control state and known payload under each asserted state guard. Input controls and valid input payloads are known. | Output controls stay known, valid output payloads are known, and the after-state preserves the same guard and payload guarantee. |

A contract can also specify when it begins, such as “all outputs are known starting three cycles after reset.” That claim needs input assumptions both during those three cycles and afterward.

### How to prove the valid-guarded property

Run two copies with identical reset, controls, and valid input payloads. Give them independently chosen initial values for unreset payload storage and independently chosen invalid input payloads on every cycle.

Prove that reset establishes equal control state and equal payload wherever a state guard is high. Then prove that each transition preserves that relation and produces equal observable outputs. The after-state check is what catches an invalid input stored today and exposed as valid several cycles later.

### When four-state behavior matters

With a one-bit `c = X`, SystemVerilog evaluates `c ? 1'b1 : 1'b1` to `1`. The Boolean-equivalent expression `(c & 1'b1) | (~c & 1'b1)` evaluates to `X`. A two-state optimizer is free to choose either form.

The gated, one-stage `br_delay_valid` gives a concrete example at the protocol boundary. First load `8'h00` with `in_valid = 1`. Then, with reset low, present `8'hFF` and `in_valid = X` on a rising edge. Both implementations produce `out_valid = X`. Bedrock’s procedural enable holds `out = 8'h00`, while the emitted BX RTL produces `out = 8'hXX`. Use case equality (`===`) to check raw outputs when that distinction matters. Other reasons to check the RTL directly include a shared bus released to `Z` or an explicit diagnostic `X`, such as Bedrock’s one-hot mux on an illegal multi-hot selection. [Clocked delay wrapper](modules/delay_valid_block.bx) · [One-hot mux simulation conditions](modules/mux_onehot.x)

## Migrating reset-taking DSLX calls

Replace `arb_rr::arb_rr_step(last_grant, rst, enable, request)` with `arb_rr::transfer(last_grant, enable, request)`. Keep the combinational grant and use `arb_rr::arb_rr_init<N>()` instead of the proposed next state on reset. The `br_arb_rr` block interface is unchanged. The mux uses `transfer_with_can_grant` to obtain the eligibility mask as well as the grant and next state.

`counter`, `arb_grant_hold` and `arb_weighted_rr` offer a reset-free `transfer` with the same arguments as their existing `*_step` functions except for `rst`. The existing APIs remain available. If you embed selected DSLX sources for weighted round-robin, include its new import `arb_weight.x` (`ARB_WEIGHT_DSLX`). On a reset edge, `br_counter` loads the live `initial_value`, `br_arb_grant_hold` clears the hold even when updates are disabled, and `br_arb_weighted_rr` restores its initial priority and balances. Their combinational outputs stay live.

In `credit_counter`, `credit_receiver`, `delay_valid`, `fifo_ctrl_1r1w`, `fifo_staging_buffer`, `flow_reg_fwd`, `flow_reg_rev` and `flow_reg_both`, replace `module::module_step(...)` with `module::transfer(...)`. Remove the reset and credit reload arguments. For example, `flow_reg_fwd::transfer(state, push_valid, push_data, pop_ready)` returns push readiness and the proposed state. The clocked `br_*` interfaces for these eight modules are unchanged. The new `fifo_ctrl_1r1w_push_credit` module uses `transfer` from the outset.

For `flow_reg_none`, replace `flow_reg_none_step(state, rst, push_valid, push_data, pop_ready)` with `transfer(state, push_valid, push_data, pop_ready)`. On a reset edge, clear the proposed `valid` bit and keep the proposed `data`. The BX interface and DSLX state layout are unchanged.

For `fifo_flops`, replace `fifo_flops_step(state, rst, push_valid, push_data, pop_ready)` with `transfer<D, W, BYPASS, REGISTER_POP>(state, push_valid, push_data, pop_ready)`. Apply `reset_control(proposed)` at a reset edge. The [new state](modules/fifo_flops.x) is `State<D, W, R, REGISTER_POP>`, where `R = ram_depth(D, BYPASS, REGISTER_POP)`. Pointers, status and the optional pop stage live in `state.ctrl`. The flop array remains in `state.mem`. Existing `br_fifo_flops<D, W, BYPASS>` block calls keep unregistered pop outputs by default.

If the caller models reset, apply the block's reset policy around the transfer. The [forward register](modules/flow_reg_fwd_block.bx) clears validity while preserving enabled payload updates. The [FIFO controller](modules/fifo_ctrl_1r1w_block.bx) selects `reset_control(proposed)` on reset. The [push-credit controller](modules/fifo_ctrl_1r1w_push_credit_block.bx) also guards pushes and new releases and reloads the credit pool. The receiver state, also exposed by `fifo_ctrl_1r1w_push_credit_core`, no longer contains `push_receiver_in_reset`. The receiver and push-credit FIFO transfers leave that output low. BX drives it from the current or previous local reset.
