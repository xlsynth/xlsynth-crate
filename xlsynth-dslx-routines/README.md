# xlsynth-dslx-routines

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

### What the Bedrock ports illustrate

In `br_delay_valid`, tap zero is the live input. Output word `j`, starting at bit `j * W`, is observable when `out_valid_stages[j]` is high. For registered tap `j >= 1`, the corresponding state guard is `state.valid[j - 1]`. Reset clears those registered guards. With `FIRST_STAGE_UNGATED`, stage one can capture an unknown word while `in_valid = 0`. Its guard is low for that word, and a later valid word arrives with its own payload. [Delay transition](src/dslx/delay_valid.x)

In `br_flow_reg_fwd`, a stalled word remains observable. While `pop_valid = 1` and `pop_ready = 0`, the consumer can still see `pop_data` and expects it to stay known and stable. In `br_arb_rr`, `enable_priority_update` guards only the priority update. The grant still responds to requests while the enable is low. [Forward flow register](src/dslx/flow_reg_fwd_block.bx) · [Arbiter block](src/dslx/arb_rr_block.bx)

In `br_arb_weighted_rr`, active lanes with a positive stored balance take priority, with round-robin selection among ties. The current grant depends on the requests and stored state. An enabled grant spends one unit from the winner. If every active lane has zero balance, that same update refills **all** lanes from their live weights, including inactive lanes. An idle lane’s weight must therefore be known on a refill because its balance can influence a later grant. Bedrock expects each weight to be in `1..=MAX_WEIGHT`. Reset clears all balances and restores lane zero to first priority. A single requester passes through with no stored state. [Weighted transition](src/dslx/arb_weighted_rr.x)

The weighted-arbiter proof counts competing grants only when priority updates are enabled. With three lanes, positive weights, and a balance cap of four, each continuously requesting lane waits for at most ten competing enabled grants between resets. Other lanes can change their requests and weights during the wait. A separate two-lane property checks that a full round serves each continuously active lane exactly its configured weight. [Clocked service bound](tests/arb_weighted_rr_invariant.bx) · [Weighted-share property](tests/arb_weighted_rr_contract.x)

In `br_flow_reg_rev`, registered `push_ready` means the buffer is empty. While empty, `pop_data` follows `push_data` even when `push_valid = 0`. An accepted word that stalls is captured and remains observable until it pops or reset empties the buffer. The payload register can capture on a reset edge. Reset restores `push_ready`, so the captured bits stay hidden until a later stalled push overwrites them. [Reverse flow transition](src/dslx/flow_reg_rev.x) · [Clocked handshake invariant](tests/flow_reg_rev_invariant.bx)

In `br_flow_reg_both`, a reverse stage feeds a forward stage. All three public outputs come from registers. When a valid head stalls, the reverse stage can accept and hold a second word. The proof relates the head to `pop_data` under `pop_valid` and the tail to the skid register when `push_ready` is low. Between reset edges, popping a full buffer makes that previously hidden tail observable on the next cycle. [Combined flow transition](src/dslx/flow_reg_both.x) · [Clocked two-entry queue invariant](tests/flow_reg_both_invariant.bx)

In `br_flow_reg_none`, ready and valid both propagate in the current cycle. When the queue is empty, `pop_data` follows `push_data` even on idle cycles. A valid word passes through immediately if the consumer is ready, or is captured and held if it stalls. A full queue offers the stored word and can accept its replacement on the same cycle that the consumer pops it. Reset empties the queue while the payload register still uses its normal capture enable. The invariant counts accepted pushes and pops and checks that independent idle inputs and uninitialized payloads give the same valid head. [Flow transition](src/dslx/flow_reg_none.x) · [Clocked one-entry queue invariant](tests/flow_reg_none_invariant.bx)

In `br_credit_counter`, the stored balance, available credits, and decrement-ready signal are observable every cycle. A reset edge samples `initial_value`, so that input must be known on the edge that establishes the balance. With known controls and `withhold`, the accounting invariant shows that varying `incr` while `incr_valid = 0`, or `decr` while `decr_valid = 0`, leaves both the observations and the next balance unchanged in the binary model. [Credit counter transition](src/dslx/credit_counter.x) · [Clocked accounting invariant](tests/credit_counter_invariant.bx)

In `br_counter`, both the stored `value` and the combinational `value_next` are observable. Reset samples `initial_value` into storage. An increment or decrement with unknown data can affect `value_next` on the reset cycle even when the sampled reset value is known. With known controls, each change operand contributes only when its valid bit is high and the reinit policy permits the change. [Counter transition](src/dslx/counter.x) · [Clocked count invariant](tests/counter_invariant.bx)

In `br_counter_decr`, the register's clock enable is `rst || reinit || decr_valid`. Reset loads `initial_value` into storage without overriding the combinational `value_next`. Unlike the bidirectional counter, the decrement-only block corrects a count only on borrow. For example, with a maximum of six, an idle count of seven before the first reset edge is still visible as seven on both ports. [Decrement transition](src/dslx/counter_decr.x) · [Inline assertions and clocked proofs](src/dslx/counter_decr_block.bx)

In `br_ram_addr_decoder`, tile `i` observes its address under `out_valid[i]` and its write data under `out_data_valid[i]`. A read can assert the address guard alone. At zero stages, the enabled datapath drives the input word on every tile, including idle tiles. With registered stages, reset clears the guards and each payload stage captures only under its own predecessor's guard. The clocked proof tracks the input transaction through the configured delay and checks the tile and payload when each guard is asserted. [Decoder](src/dslx/ram_addr_decoder.x) · [Clocked transaction invariant](tests/ram_addr_decoder_invariant.bx)

In `br_ram_data_rd_pipe`, all width slices of a returning depth tile must be valid together, and at most one depth tile may return a word in a cycle. The reader observes `data` when `valid` is high, after `WIDTH_STAGES + DEPTH_STAGES` cycles. Synchronous reset clears the pipeline valids. A single depth tile still drives its live or retained word during bubbles. With multiple depth tiles, an all-zero output select drives zero. [Read-data join](src/dslx/ram_data_rd_pipe.x) · [Clocked response invariants](tests/ram_data_rd_pipe_invariant.bx)

The `br_ram_flops` port covers a single-clock, full-word 1R1W RAM with one tile, zero pipeline stages, and `UseStructuredGates = 0`. Its `rd_data_valid` follows `rd_addr_valid` even for a row that has never been written. With memory reset disabled, the caller can observe arbitrary initial contents on a valid read. A write with known data establishes the addressed row's value. With bypass enabled, a simultaneous read of that row sees the new data immediately. With memory reset enabled, a reset edge establishes zero in every row. The clocked proof tracks the most recent write to an arbitrary row and checks its read data, including on idle reads. [RAM transition](src/dslx/ram_flops.x) · [Clocked RAM invariant](tests/ram_flops_invariant.bx)

In `br_ecc_secded_encoder`, `enc_valid` qualifies the data, Hsiao parity bits, and full codeword. The data width selects the same matrix as Bedrock for widths 4 through 1024. For example, five data bits produce a 13-bit codeword with five parity bits, three zero padding bits, and the five data bits in descending significance. Each optional register adds one cycle. A registered codeword can hold arbitrary bits before its first capture, including in the padding. Every valid codeword has zero padding. [Hsiao encoder](src/dslx/ecc_secded_encoder.x) · [Clocked encoder](src/dslx/ecc_secded_encoder_block.bx)

In `br_ecc_secded_decoder`, the channel carries the encoder’s data and parity bits. Padding is implicit. On a valid transaction with one changed channel bit, the decoder sets `dec_error_ce` and restores the entire transmitted word, including parity. With two distinct changed bits, it sets `dec_error_due` and forwards the received word. `dec_valid` covers both cases. The optional input, syndrome, and output registers each add one cycle. [SECDED decoder](src/dslx/ecc_secded_decoder.x) · [Clocked decoder](src/dslx/ecc_secded_decoder_block.bx)

In `br_ecc_sed_encoder`, the consumer observes the codeword when `enc_valid` is high. Its low bits carry the input word and its high bit gives the codeword even parity. Enabling the input register delays the data before encoding. Enabling the output register delays the complete codeword. Each adds one cycle, and a reset edge clears the registered valids. With both disabled, the codeword follows the live input even while `data_valid` is low. [Parity encoder](src/dslx/ecc_sed_encoder.x) · [Clocked encoder](src/dslx/ecc_sed_encoder_block.bx)

In `br_ecc_sed_decoder`, `dec_valid` guards the received codeword, its low data bits, and both error flags. Odd parity sets both flags, and the decoder forwards the received bits unchanged even when it detects an error. With both registers disabled, the raw outputs follow the live codeword even when `rcv_valid` is low. Each enabled stage adds one cycle and captures its payload when its incoming valid is high. Synchronous reset clears the registered valids. [Parity decoder](src/dslx/ecc_sed_decoder.x) · [Clocked decoder](src/dslx/ecc_sed_decoder_block.bx)

### How to prove the valid-guarded property

Run two copies with identical reset, controls, and valid input payloads. Give them independently chosen initial values for unreset payload storage and independently chosen invalid input payloads on every cycle.

Prove that reset establishes equal control state and equal payload wherever a state guard is high. Then prove that each transition preserves that relation and produces equal observable outputs. The after-state check is what catches an invalid input stored today and exposed as valid several cycles later.

The untiled, zero-RAM-latency `br_fifo_flops` port uses this proof with both empty-bypass settings and unregistered pop outputs. Reset empties the queue. Payload words retain their contents unless written, including on a reset edge. The invariant relates every occupied slot in each ring to the same word in an independent ordered queue. That includes the tail words hidden behind a stalled head. It checks every handshake and status output on every cycle, and `pop_data` whenever `pop_valid` is high. [FIFO transition](src/dslx/fifo_flops.x) · [Clocked FIFO invariant](tests/fifo_flops_invariant.bx)

### When four-state behavior matters

With a one-bit `c = X`, SystemVerilog evaluates `c ? 1'b1 : 1'b1` to `1`. The Boolean-equivalent expression `(c & 1'b1) | (~c & 1'b1)` evaluates to `X`. A two-state optimizer is free to choose either form.

The gated, one-stage `br_delay_valid` gives a concrete example at the protocol boundary. First load `8'h00` with `in_valid = 1`. Then, with reset low, present `8'hFF` and `in_valid = X` on a rising edge. Both implementations produce `out_valid = X`. Bedrock’s procedural enable holds `out = 8'h00`, while the emitted BX RTL produces `out = 8'hXX`. Use case equality (`===`) to check raw outputs when that distinction matters. Other reasons to check the RTL directly include a shared bus released to `Z` or an explicit diagnostic `X`, such as Bedrock’s one-hot mux on an illegal multi-hot selection. [Clocked delay wrapper](src/dslx/delay_valid_block.bx) · [One-hot mux simulation conditions](src/dslx/mux_onehot.x)
