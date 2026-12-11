// SPDX-License-Identifier: Apache-2.0

//! Trace equations shared by the physical and typed block interfaces.

/// Expose the shared recursion in the block's namespace.
pub(super) fn write_run(out: &mut String) {
    out.push_str(
        r#"/-- State after the first `t` clock edges, before sampling `input t`. -/
abbrev trace (initial : State) (input : L.Nat → Input) : L.Nat → State :=
  _root_.XlsynthLean.IR.run step initial input

"#,
    );
}
