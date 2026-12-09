---
name: bx-reset-docs
description: Apply when writing or reviewing BX blocks that read reset, pass it to a transition function, or use the block_reset_signal allowance.
---

# Document explicit reset access in BX

Prefer implicit reset. BX infers the physical reset port from register initializers and child blocks. Omit `rst` from an ordinary wrapper that only needs to wire reset to a child.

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
