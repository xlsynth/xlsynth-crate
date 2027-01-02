# xlsynth-bx-stdlib

Reusable BX blocks, DSLX functions and proof helpers. See [Using the BX routines](#using-the-bx-routines) to export or import the library.

The [Bedrock component guide](BEDROCK.md) covers timing, caller obligations, reset behavior and proofs. It also explains [four-state RTL comparisons](BEDROCK.md#comparing-dslx-routines-with-four-state-rtl) and [migrating reset-taking DSLX calls](BEDROCK.md#migrating-reset-taking-dslx-calls).

## Bedrock blocks

Component names link to source files. Section headings link to the corresponding contracts in the guide.

### [Arbitration](BEDROCK.md#arbitration)

- [`br_flow_arb_fixed`](modules/flow_arb_fixed_block.bx) — Arbitrates ready/valid requests without a payload, always choosing the lowest valid lane.
- [`br_arb_rr`](modules/arb_rr_block.bx) — Grants one request in circular order after the last enabled winner.
- [`br_flow_arb_rr`](modules/flow_arb_rr_block.bx) — Arbitrates ready/valid requests in round-robin order without a payload.
- [`br_arb_pri_rr`](modules/arb_pri_rr_block.bx) — Chooses the highest priority and breaks ties round-robin.
- [`br_arb_multi_rr`](modules/arb_multi_rr_block.bx) — Grants up to a caller-supplied budget of requests in circular order.
- [`br_arb_lru`](modules/arb_lru_block.bx) — Grants the least recently served requester.
- [`br_flow_arb_lru`](modules/flow_arb_lru_block.bx) — Arbitrates ready/valid requests without a payload, moving each accepted lane to lowest priority.
- [`br_arb_weighted_rr`](modules/arb_weighted_rr_block.bx) — Favors lanes with positive balances and breaks ties round-robin.
- [`br_arb_weighted_lru`](modules/arb_weighted_lru_block.bx) — Favors lanes with positive balances and breaks ties by least recent service.
- [`br_arb_grant_hold`](modules/arb_grant_hold_block.bx) — Holds a masked grant and pauses upstream priority updates.

### [Flow registers and buffers](BEDROCK.md#flow-registers-and-buffers)

- [`br_flow_reg_none`](modules/flow_reg_none_block.bx) — One-entry fall-through buffer with combinational ready, valid and data paths.
- [`br_flow_reg_fwd`](modules/flow_reg_fwd_block.bx) — Registers valid and data while passing readiness back combinationally.
- [`br_flow_reg_rev`](modules/flow_reg_rev_block.bx) — Registers readiness and saves a word if the consumer stalls.
- [`br_flow_reg_both`](modules/flow_reg_both_block.bx) — Registers both directions and holds up to two words.
- [`flow_reg_none<T>`, `flow_reg_fwd<T>`, `flow_reg_rev<T>`, `flow_reg_both<T>`](modules/flow_reg.bx) — The same four stages for [native BX payloads](BEDROCK.md#native-bx-payloads).
- [`br_multi_xfer_reg_fwd`](modules/multi_xfer_reg_fwd_block.bx) — Buffers several symbols and transfers a variable count each cycle.
- [`br_multi_xfer_distributor_rr`](modules/multi_xfer_distributor_rr_block.bx) — Sends successive symbols to ready flows in round-robin order.
- [`br_flow_buffer`](modules/flow_buffer_block.bx) — Selects wires, flow registers or a FIFO by depth and timing requirements.

### [Flow width conversion](BEDROCK.md#flow-width-conversion)

- [`br_flow_serializer`](modules/flow_serializer_block.bx) — Sends a wide word one narrow slice at a time, skipping unused final slices.
- [`br_flow_deserializer`](modules/flow_deserializer_block.bx) — Assembles narrow slices into a wide word, completing early at packet end.

### [Lockstep forks and joins](BEDROCK.md#lockstep-forks-and-joins)

- [`br_flow_fork_lockstep`](modules/flow_fork_lockstep_block.bx) — Broadcasts valid to consumers that always agree on ready.
- [`br_flow_join_lockstep`](modules/flow_join_lockstep_block.bx) — Broadcasts ready to producers that always agree on valid.

### [Flow demultiplexers](BEDROCK.md#flow-demultiplexers)

- [`br_flow_demux_select_unstable`](modules/flow_demux_select_unstable_block.bx) — Broadcasts data and routes valid to the selected output without buffering.
- [`br_flow_demux_select`](modules/flow_demux_select_block.bx) — Buffers one word per destination so outputs can stall and drain independently.

### [Flow multiplexers](BEDROCK.md#flow-multiplexers)

- [`br_flow_mux_select_unstable`](modules/flow_mux_select_unstable_block.bx) — Routes the lane named by a binary selector without buffering.
- [`br_flow_mux_select`](modules/flow_mux_select_block.bx) — Registers the selected word so later selections cannot change a stalled output.
- [`br_flow_mux_fixed`](modules/flow_mux_fixed_block.bx) — Offers the lowest-index valid input with no buffering.
- [`br_flow_mux_rr`](modules/flow_mux_rr_block.bx) — Selects a live input in round-robin order.
- [`br_flow_mux_lru`](modules/flow_mux_lru_block.bx) — Selects the least recently served valid input.
- [`br_flow_burst_mux_fixed`](modules/flow_burst_mux_fixed_block.bx) — Starts each burst on the lowest-index valid lane and holds it through the last accepted beat.
- [`br_flow_burst_mux_rr`](modules/flow_burst_mux_rr_block.bx) — Selects a lane round-robin and holds it through the last accepted beat.
- [`br_flow_burst_mux_lru`](modules/flow_burst_mux_lru_block.bx) — Starts each burst on the least recently served valid lane and holds it until the burst finishes.
- [`br_flow_burst_mux_fixed_stable`](modules/flow_burst_mux_fixed_stable_block.bx) — Buffers each beat of a fixed-priority burst so last and data stay stable during stalls.
- [`br_flow_burst_mux_rr_stable`](modules/flow_burst_mux_rr_stable_block.bx) — Rotates priority when the buffer accepts a burst's first beat and holds last and data stable during stalls.
- [`br_flow_burst_mux_lru_stable`](modules/flow_burst_mux_lru_stable_block.bx) — Buffers each beat and moves the winning lane behind its peers when the first beat enters the buffer.
- [`br_flow_mux_weighted_rr`](modules/flow_mux_weighted_rr_block.bx) — Shares bandwidth by weight with round-robin tie-breaking.
- [`br_flow_mux_weighted_lru`](modules/flow_mux_weighted_lru_block.bx) — Shares bandwidth by weight and breaks ties by least recent service.
- [`br_flow_mux_fixed_stable`](modules/flow_mux_fixed_stable_block.bx) — Buffers the fixed-priority winner so a stalled output cannot change.
- [`br_flow_mux_rr_stable`](modules/flow_mux_rr_stable_block.bx) — Buffers the round-robin winner so a stalled output cannot change.
- [`br_flow_mux_lru_stable`](modules/flow_mux_lru_stable_block.bx) — Buffers the LRU winner so a stalled output cannot change.

### [Flow crossbars](BEDROCK.md#flow-crossbars)

- [`br_flow_xbar_fixed`](modules/flow_xbar_fixed_block.bx) — Selects the lowest-index requester independently at each destination.
- [`br_flow_xbar_rr`](modules/flow_xbar_rr_block.bx) — Routes each input to one destination with independent round-robin arbitration at each output.
- [`br_flow_xbar_lru`](modules/flow_xbar_lru_block.bx) — Gives each destination its own least-recently-served ordering of the inputs.

### [Credits](BEDROCK.md#credits)

- [`br_credit_counter`](modules/credit_counter_block.bx) — Tracks the balance and reports how many credits remain after withholding.
- [`br_credit_sender`](modules/credit_sender_block.bx) — Admits ready/valid inputs against a shared credit balance.
- [`br_credit_sender_vc`](modules/credit_sender_vc_block.bx) — Shares one output among independently credited virtual channels using an external arbiter.
- [`br_credit_receiver`](modules/credit_receiver_block.bx) — Forwards incoming words and releases credits as buffer space becomes available.

### [FIFOs](BEDROCK.md#fifos)

- [`br_fifo_flops`](modules/fifo_flops_block.bx) — Stores words in a flop array with optional bypass and output registration.
- [`fifo_flops<T, D>`](modules/fifo_flops_typed.bx) — Stores [native BX payloads](BEDROCK.md#native-bx-payloads) with the same FIFO timing and status ports.
- [`br_fifo_flops_push_credit`](modules/fifo_flops_push_credit_block.bx) — Adds a credit-based push interface to the flop-array FIFO.
- [`br_fifo_staging_buffer`](modules/fifo_staging_buffer_block.bx) — Keeps returning RAM reads and bypassed words in FIFO order.
- [`br_fifo_ctrl_1r1w`](modules/fifo_ctrl_1r1w_block.bx) — Controls a FIFO backed by an external RAM with one read and one write port.
- [`br_fifo_ctrl_1r1w_push_credit`](modules/fifo_ctrl_1r1w_push_credit_block.bx) — Controls an external-RAM FIFO with credit-based pushes.
- [`br_fifo_shared_pop_ctrl_credit`](modules/fifo_shared_pop_ctrl_credit_block.bx) — Shares RAM reads among funded FIFOs with independent [LRU arbitration per port](BEDROCK.md#shared-fifo-reads-with-pop-credits).
- [`br_fifo_shared_pop_ctrl_credit_ext_arbiter`](modules/fifo_shared_pop_ctrl_credit_ext_arbiter_block.bx) — Issues credit-backed reads from multiple FIFOs through [externally arbitrated RAM ports](BEDROCK.md#shared-fifo-reads-with-pop-credits).

### [RAM](BEDROCK.md#ram)

- [`br_ram_addr_decoder`](modules/ram_addr_decoder_block.bx) — Routes addresses and write data to the selected RAM tile.
- [`br_ram_data_rd_pipe`](modules/ram_data_rd_pipe_block.bx) — Joins width slices and selects the returning depth tile.
- [`br_ram_flops`](modules/ram_flops_block.bx) — Implements a single-clock, full-word 1R1W RAM with a flop array.
- [`br_ram_flops_tile`](modules/ram_flops_tile_block.bx) — Supports multiple read and write ports and masked writes on one clock.
- [`br_ram_initializer`](modules/ram_initializer_block.bx) — Writes a supplied value to each RAM row in turn.

### [CSR routing](BEDROCK.md#csr-routing)

- [`br_csr_demux_select_onehot`](modules/csr_demux_block.bx) — Routes CSR requests by one-hot selection with independent pipeline depths per downstream.
- [`br_csr_demux`](modules/csr_demux_block.bx) — Routes CSR requests by address range, with optional normalization, masks and a default downstream.

### [CSR memory interface](BEDROCK.md#csr-memory-interface)

- [`br_csr_mem_interface`](modules/csr_mem_interface_block.bx) — Bridges single-outstanding CSR transactions to a backpressured 1RW memory.

### [Trackers](BEDROCK.md#trackers)

- [`br_tracker_sequence`](modules/tracker_sequence_block.bx) — Allocates consecutive IDs and frees them in order, including across wraparound.
- [`br_tracker_freelist`](modules/tracker_freelist_block.bx) — Allocates free IDs and accepts multiple returns per cycle.
- [`br_tracker_linked_list_ctrl`](modules/tracker_linked_list_ctrl_block.bx) — Queues IDs in interleaved linked lists backed by an external pointer RAM.
- [`br_tracker_reorder`](modules/tracker_reorder_block.bx) — Tracks out-of-order completions and retires IDs in allocation order.
- [`br_tracker_reorder_buffer_ctrl_1r1w`](modules/tracker_reorder_buffer_ctrl_1r1w_block.bx) — Reorders response data using an external 1R1W RAM.
- [`br_tracker_reorder_buffer_flops`](modules/tracker_reorder_buffer_flops_block.bx) — Reorders response data using an internal flop array.

### [Counters and delays](BEDROCK.md#counters-and-delays)

- [`br_counter`](modules/counter_block.bx) — Combines increments and decrements with configurable wrap or saturation.
- [`br_counter_incr`](modules/counter_incr_block.bx) — Increments a bounded count and exposes the projected value.
- [`br_counter_decr`](modules/counter_decr_block.bx) — Decrements a bounded count and exposes the projected value.
- [`br_delay`](modules/delay_block.bx) — Delays a word with resettable stages and exposes every tap.
- [`br_delay_nr`](modules/delay_block.bx) — Delays a word with unreset stages and exposes every tap.
- [`br_delay_shift_reg`](modules/delay_shift_reg_block.bx) — Shifts either the stored words or a new parallel load.
- [`br_delay_shift_reg_const`](modules/delay_shift_reg_block.bx) — Uses a compile-time parallel load for reset and reinit, defaulting to zero.
- [`br_delay_valid`](modules/delay_valid_block.bx) — Delays data and validity together, clearing registered valids on reset.
- [`br_delay_valid_nr`](modules/delay_valid_nr_block.bx) — Delays data and validity without reset.

### [Error detection and correction](BEDROCK.md#error-detection-and-correction)

- [`br_ecc_sed_encoder`](modules/ecc_sed_encoder_block.bx) — Adds an even-parity bit.
- [`br_ecc_sed_decoder`](modules/ecc_sed_decoder_block.bx) — Flags odd parity and forwards the received bits unchanged.
- [`br_ecc_secded_encoder`](modules/ecc_secded_encoder_block.bx) — Generates Hsiao parity for single-error correction and double-error detection.
- [`br_ecc_secded_decoder`](modules/ecc_secded_decoder_block.bx) — Corrects a single changed bit and flags two changed bits.

## [Combinational DSLX ports](BEDROCK.md#combinational-dslx-ports)

These names identify the Bedrock RTL components. The links lead to their DSLX functions. The fork, join and valve functions handle handshake signals only.

- [`br_arb_fixed`](modules/arb_fixed.x) — Grants the lowest-index request.
- [`br_enc_bin2onehot`](modules/bin2onehot.x) — Decodes a valid binary index into a one-hot mask.
- [`br_enc_onehot2bin`](modules/onehot2bin.x) — Encodes a one-hot mask as a binary index and valid bit.
- [`br_enc_countones`](modules/countones.x) — Counts set bits, including the all-ones case.
- [`br_enc_priority_encoder`](modules/priority_encoder.x) — Returns up to `K` one-hot winners in fixed priority order.
- [`br_enc_priority_dynamic`](modules/priority_encoder.x) — Returns up to `K` one-hot winners in circular priority order.
- [`br_mux_bin`](modules/mux_bin.x) — Selects a word by binary index and reports whether the index is in range.
- [`br_mux_bin_array`](modules/mux_bin_array.x) — Selects several words independently from the same input array.
- [`br_mux_onehot`](modules/mux_onehot.x) — Selects a word with a one-hot mask.
- [`br_demux_addr_decode`](modules/demux_addr_decode.x) — Decodes a masked address and translates each forwarded address independently.
- [`br_demux_bin`](modules/demux_bin.x) — Broadcasts data and routes valid by binary index.
- [`br_demux_onehot`](modules/demux_onehot.x) — Broadcasts data and routes valid by one-hot mask.
- [`br_shift_left`](modules/shift_left.x) — Shifts symbols toward higher lane indices and fills vacated lanes.
- [`br_shift_right`](modules/shift_right.x) — Shifts symbols toward lower lane indices and fills vacated lanes.
- [`br_flow_fork`](modules/flow_fork.x) — Synchronizes one push with transfers to all outputs.
- [`br_flow_fork_select_multihot`](modules/flow_fork_select_multihot.x) — Synchronizes one push with transfers to the selected outputs.
- [`br_flow_join`](modules/flow_join.x) — Requires all inputs to transfer together for one pop.
- [`br_flow_join_select_multihot`](modules/flow_join_select_multihot.x) — Requires only the selected inputs to transfer together.
- [`br_flow_valve`](modules/flow_valve.x) — Passes or blocks both ready and valid on each lane.

## Other routines and helpers

- [`add_variants`](modules/add_variants.x) — Ripple-carry, parallel-prefix and carry-select adders.
- [`add_seq_variants`](modules/add_seq_variants.x) — Bit-serial and chunked addition.
- [`mul_variants`](modules/mul_variants.x) — Shift-and-add multipliers with different adder structures.
- [`mul_seq_variants`](modules/mul_seq_variants.x) — Bit-serial and chunked multiplication.
- [`bit_scans`](modules/bit_scans.x) — Prefix scans, population counts and carry propagation helpers.
- [`clz_variants`](modules/clz_variants.x) — Linear, prefix-mask and grouped leading-zero counters.
- [`arb_weight`](modules/arb_weight.x) — Balance and refill logic shared by the weighted arbiters.
- [`flow_fork_select_multihot_pending`](modules/flow_fork_select_multihot_pending_block.bx) — Multicasts to selected lanes that can [accept independently](BEDROCK.md#forks-joins-and-valves), using one history bit per lane.
- [`flow_burst_mux_core`](modules/flow_burst_mux_core.x) — Holds the burst owner, routes last and data, and signals accepted burst starts to the arbiter.
- [`flow_burst_mux_core_stable`](modules/flow_burst_mux_core_stable.x) — Packs last and data together for the shared [burst buffer](modules/flow_burst_mux_core_stable_block.bx).
- [`flow_mux_core_stable`](modules/flow_mux_core_stable.x) — Shares the output register and optional skid slot across stable muxes.
- [`flow_mux_weighted`](modules/flow_mux_weighted.x) — Routes a weighted grant to the flow interface.
- [`flow_xbar_core`](modules/flow_xbar_core.x) — Routes requests and ready signals and updates the optional buffers on both sides of each crossbar mux.
- [`ecc_secded_parity`](modules/ecc_secded_parity.x) — Hsiao parity equations and syndrome matching.
- [`pipeline_check::matches_after`](modules/pipeline_check.bx) — Checks a fixed-latency BX pipeline against a reference result.

## Using the BX routines

Export the [library sources](modules) embedded in `xlsynth-driver`:

```shell
xlsynth-driver export-bx-stdlib --output-dir third_party/bx-stdlib
```

The driver creates the directory if needed, refuses to overwrite a nonempty directory and writes the `.bx` and `.x` files directly there. Keep them together so imports resolve. Pass `--dslx-path third_party/bx-stdlib` or set the search path in `xlsynth-toolchain.toml` in the driver's working directory:

```toml
[toolchain.dslx]
dslx_path = ["third_party/bx-stdlib"]
```

An explicit `--dslx-path` replaces the configured list for that invocation. Use `dslx_path`, not `dslx_stdlib_path`: the latter selects the separate DSLX standard library.

**From this checkout**, pass `--dslx-path xlsynth-bx-stdlib/modules` from the repository root. For example, the [pipeline proof](../xlsynth-bx/README.md#comparing-a-fixed-latency-pipeline-with-a-function) imports `use pipeline_check::matches_after;` to compare a block hierarchy with a pure function.

**From Rust**, add `xlsynth-bx-stdlib` as a dependency. Call `xlsynth_bx_stdlib::export_sources(&path)?` and add the destination to `ImportOptions::additional_search_paths`. If the original build tree is still available, you can instead use `xlsynth_bx_stdlib::modules_dir()` or individual file path helpers. To ship just the standalone pipeline checker, write `xlsynth_bx_stdlib::PIPELINE_CHECK_BX` to `pipeline_check.bx`.
