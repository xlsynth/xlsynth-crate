# xlsynth-dslx-routines

## Comparing DSLX routines with four-state RTL

DSLX bits take the values 0 and 1. A two-state equivalence proof checks the outputs and, for a stateful block, the next state that the comparison exposes. An arbitrary initial bit ranges over both 0 and 1. SystemVerilog simulation can also put `X` (unknown) or `Z` (high impedance) on a signal, and the way an RTL expression propagates those values needs a separate check.

### What can the consumer observe?

State the reset sequence, the first cycle covered by the guarantee, and which bits the consumer can observe on each cycle. “All outputs are known starting N cycles after reset” needs input assumptions for the intervening cycles and for every cycle thereafter. A ready/valid interface has a more selective contract. In `br_flow_reg_fwd`, for example, `pop_data` is observable whenever `pop_valid` is high, including a stall with `pop_ready = 0`. Payload may become unknown again on *any* cycle with its valid bit low. [Forward flow register](src/dslx/flow_reg_fwd_block.bx)

Ordinary Boolean operations on known bits produce known bits. An unknown can enter through an input, an uninitialized register, or a read of unwritten memory. For a transition from inputs and before-state to outputs and after-state, consider three candidate contracts.

- **X-immune.** Even with unknown bits in the inputs or before-state, every output and every after-state bit is known.
- **X-input-immune.** Given known before-state, every output and every after-state bit is known even with unknown inputs.
- **Valid-guarded.** Reset establishes known control state, including the guards, and known payload wherever a state guard is high. The caller supplies known controls and known payload for each asserted input guard. Each transition preserves the state contract and produces known output controls (including ready and valid) and known payload wherever an output guard is high.

For `br_delay_valid`, the guard for output word `j` (starting at bit `j * W`) is `out_valid_stages[j]`. Tap zero is the live input. For registered tap `j >= 1`, the state guard is `state.valid[j - 1]`. Synchronous reset clears those registered guards. With `FIRST_STAGE_UNGATED`, stage one can capture unknown input data when `in_valid = 0`. Its valid bit stays low for that word, and any later valid word arrives with its own payload. This is the distinction between initializing every register and ensuring that only initialized payload is observable. [Delay transition](src/dslx/delay_valid.x)

In `br_arb_rr`, `enable_priority_update` controls the priority register. The grant still responds to the current requests when the enable is low, so an unknown request can affect the observed winner even while priority is held. [Arbiter block](src/dslx/arb_rr_block.bx)

### Proving independence from invalid payload

A two-copy BX invariant can express this as an information-flow property. Give both copies the same reset, controls, and valid input payloads. Let their unreset payload registers differ initially, and let their invalid input payloads differ independently on every cycle.

Prove that reset establishes equal control state (including guards and any indices that select live words) and equal stored payload wherever its guard is high. Then prove that each transition preserves that relation and gives equal always-observed outputs and equal valid output payloads. The after-state check covers the case where an idle input is stored now and could affect an observation cycles later. This is a proof recipe. The current port proofs check binary behavior, including grant order and ready/valid handshakes.

That proof establishes that every binary choice for the hidden bits gives the same observations. Four-state simulation also depends on how an expression is written. For example, with a one-bit select `c = X`, SystemVerilog evaluates `c ? 1'b1 : 1'b1` to `1`, but `(c & 1'b1) | (~c & 1'b1)` to `X`. A two-state optimizer can choose either form. A guarantee about the exact placement of Xs therefore needs four-state semantics for the particular RTL or netlist being compared.

### When to check a four-state implementation

Use the binary proof for a contract expressed entirely in terms of known bits. A directed four-state simulation is useful when an unknown can affect what a consumer observes.

- **An unknown can steer an update.** At startup or during reset, an unknown valid bit, enable, selector, or reset can change which payload a simulator stores. Check the first edge that sees the unknown and whether a later valid output can expose it.
- **A consumer observes raw data.** An unreset payload behind a known-low valid bit can be harmless if it is overwritten before the consumer samples it. Debug taps and scoreboards that sample every cycle can still see it. If a shared bus can be released to `Z`, simulate its drivers together and check the value at the receiver.
- **The RTL uses unknowns as diagnostics.** Even known inputs can trigger an explicit `X` or a simulation-only assertion. Bedrock’s multi-lane one-hot mux drives `X` on a multi-hot selector when `SIMULATION` is defined and `EnableAssertSelectOnehot` is disabled. [One-hot mux contract](src/dslx/mux_onehot.x)

For example, load `8'h00` into a gated, one-stage `br_delay_valid` with `in_valid = 1`. Keep reset low, then present `8'hFF` with `in_valid = X` on a rising edge. Both implementations produce `out_valid = X`. Bedrock’s procedural enable holds `out = 8'h00`. The emitted BX RTL merges the old and new words bit by bit and produces `out = 8'hXX`. In a directed test, use case equality (`===`) to check the raw payload as well as the valid bit. A scoreboard that samples only known-valid payloads would miss this difference. [Clocked delay wrapper](src/dslx/delay_valid_block.bx)
