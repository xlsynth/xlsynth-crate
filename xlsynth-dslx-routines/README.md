# xlsynth-dslx-routines

## Comparing DSLX routines with four-state RTL

DSLX bits take the values 0 and 1. A two-state equivalence proof checks the outputs and, for a stateful block, the next state that the comparison exposes. An arbitrary initial bit ranges over both 0 and 1. SystemVerilog simulation can also put `X` (unknown) or `Z` (high impedance) on a signal, and the way an RTL expression propagates those values needs a separate check.

Use the binary proof for a contract expressed entirely in terms of known bits. A directed four-state simulation is useful when an unknown can affect what a consumer observes.

- **An unknown can steer an update.** At startup or during reset, an unknown valid bit, enable, selector, or reset can change which payload a simulator stores. Check the first edge that sees the unknown and whether a later valid output can expose it.
- **A consumer observes raw data.** An unreset payload behind a known-low valid bit can be harmless if it is overwritten before the consumer samples it. Debug taps and scoreboards that sample every cycle can still see it. If a shared bus can be released to `Z`, simulate its drivers together and check the value at the receiver.
- **The RTL uses unknowns as diagnostics.** Even known inputs can trigger an explicit `X` or a simulation-only assertion. Bedrock’s multi-lane one-hot mux drives `X` on a multi-hot selector when `SIMULATION` is defined and `EnableAssertSelectOnehot` is disabled. [One-hot mux contract](src/dslx/mux_onehot.x)

For example, load `8'h00` into a gated, one-stage `br_delay_valid` with `in_valid = 1`. Keep reset low, then present `8'hFF` with `in_valid = X` on a rising edge. Both implementations produce `out_valid = X`. Bedrock’s procedural enable holds `out = 8'h00`. The emitted BX RTL merges the old and new words bit by bit and produces `out = 8'hXX`. In a directed test, use case equality (`===`) to check the raw payload as well as the valid bit. A scoreboard that samples only known-valid payloads would miss this difference. [Clocked delay wrapper](src/dslx/delay_valid_block.bx)
