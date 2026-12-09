---
name: bx-reset-docs
description: Apply when designing, proving or reviewing reset behavior in BX blocks and their DSLX transition functions, including uses of block_reset_signal.
---

# Keep reset in the BX block that owns the registers

Treat passing reset to a DSLX function as a design smell. In mixed BX/DSLX components, keep reset in BX and have DSLX compute outputs and proposed next state from ordinary inputs and before-state. Trace nested calls and input structs for local, peer, combined or delayed reset signals. Keep even a registered reset indication in BX.

Guard only the operations the protocol suppresses. For example, the [push-credit FIFO](../../../xlsynth-dslx-routines/src/dslx/fifo_ctrl_1r1w_push_credit_block.bx) gates pushes and stalls new credit releases before calling `transfer`. A DSLX helper such as `reset_control(proposed)` can clear selected fields without taking a reset signal. BX chooses when to store that result.

When migrating a reset-taking API, update callers and proofs and document the change. Avoid retaining a reset argument just for tests or passing a dummy reset through nested steps.

Prefer register initializers for constant reset values. BX infers the physical reset port from initializers and child blocks. Omit `rst` from a wrapper that only needs to wire reset to a child.

Check which outputs remain live during reset and which registers still update at the reset edge before guarding the whole transition. For example, [the forward flow register](../../../xlsynth-dslx-routines/src/dslx/flow_reg_fwd_block.bx) clears `valid` through its initializer while `data` can still capture.

## Prove what reset guarantees

1. Define what is observable and when. Compare controls every cycle and payload whenever its guard is true, including during stalls. Identify which state is live and which requests can still cause external side effects during reset.
2. Use `prove-quickcheck --solver bitwuzla` for the [DSLX contract](../../../xlsynth-dslx-routines/tests/fifo_ctrl_1r1w_push_credit_contract.x). To show independence from power-up state, start with two unrelated states. Prove that clearing control and applying common reload values establish agreement on live state even if invalid payloads differ. Then prove that with common inputs, related states produce equal observations and the transfer preserves the relation. State any protocol assumptions and check how they are tracked, such as pending RAM reads.
3. Use `bx-prove-invariant` in induction mode to [check the clocked block](../../../xlsynth-dslx-routines/tests/fifo_ctrl_1r1w_push_credit_invariant.bx). Verify input guards, live outputs, dynamic reloads, payload enables and reset reporting. An invariant declaring `rst` starts sampling after one reset edge from arbitrary state. Allow later resets during traffic and check peer resets independently. The first reset edge's outputs are outside that invariant's observations.

For RTL equivalence, first compare every output and next-state bit from corresponding arbitrary states with reset unconstrained. Mask only observations the contract explicitly excludes. Post-reset agreement alone does not justify ignoring later reset cycles or pre-reset side effects. These binary proofs do not establish four-state simulation equivalence.

## Document explicit reset access

When a block needs the reset value, explain why in a comment directly above the block declaration. Prefer `//` to match existing BX code. `///` is also fine. Name the affected outputs or state and explain what a constant register initializer cannot express. Distinguish current-cycle behavior from updates at the reset edge when timing matters. If an exception requires passing reset into DSLX, explain why guarding the transfer in BX is insufficient.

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
