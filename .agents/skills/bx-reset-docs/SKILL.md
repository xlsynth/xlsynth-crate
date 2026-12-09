---
name: bx-reset-docs
description: Apply when designing or reviewing reset behavior in BX blocks, including blocks that call DSLX transition functions or use the block_reset_signal allowance.
---

# Keep reset in the BX block that owns the registers

For mixed BX/DSLX components, prefer a DSLX transition function that computes outputs and proposed next state without reading reset. Let the BX block guard inputs and select register updates as needed. Keep the local reset indication in BX, even when it is registered or combined with a parameter.

Trace nested calls and state fields too. Prefer a single reset-free `transfer` in each DSLX module. Keep any registered reset indication in BX. If only part of an aggregate resets, a DSLX `reset_control(proposed)` can construct the cleared state without taking a reset signal. BX selects when to use it. See the [push-credit FIFO](../../../xlsynth-dslx-routines/src/dslx/fifo_ctrl_1r1w_push_credit_block.bx).

When migrating a public reset-taking API, update callers and proofs and document the change. Use DSLX to prove properties of transfers and cleared states, and BX to verify the reset wiring and timing.

Prefer register initializers for constant reset values. BX infers the physical reset port from initializers and child blocks. Omit `rst` from a wrapper that only needs to wire reset to a child.

Check which outputs remain live during reset and which registers still update at the reset edge before guarding the whole transition. For example, [the forward flow register](../../../xlsynth-dslx-routines/src/dslx/flow_reg_fwd_block.bx) clears `valid` through its initializer while `data` can still capture. Verify both outputs and next state with reset asserted when moving reset logic across the BX/DSLX boundary.

## Document explicit reset access

When a block needs the reset value, explain why in a comment directly above the block declaration. Prefer `//` to match existing BX code. `///` is also fine. Name the affected outputs or state and explain what a constant register initializer cannot express. Distinguish current-cycle behavior from updates at the reset edge when timing matters. Apply this rule even when the block only passes reset to a DSLX transition.

```text
#![allow(block_reset_signal)]

// Reset loads the current seed input, which can change between resets.
block counter(clk, rst, seed: u8) -> u8 {
    reg count: u8;
    count := if rst { seed } else { count + 1 };
    count
}
```

Ordinary blocks that declare `rst` require `#![allow(block_reset_signal)]` at file scope. A comment on that attribute alone leaves the individual blocks undocumented. Check each block that reads reset, including proof helpers. An invariant that declares `rst` only to select reset-start semantics needs no extra rationale.
