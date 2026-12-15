// SPDX-License-Identifier: Apache-2.0

//! Trace equations shared by the physical and typed block interfaces.

use std::fmt::Write as _;

/// Expose the shared recursion in the block's namespace.
pub(super) fn write_run(out: &mut String) {
    out.push_str(
        r#"/-- State after the first `t` clock edges, before sampling `input t`. -/
abbrev trace (initial : State) (input : L.Nat → Input) : L.Nat → State :=
  _root_.XlsynthLean.IR.run step initial input

"#,
    );
}

/// Lift the one-edge equations in the open instance namespace to every cycle.
pub(super) fn write_instance_run(out: &mut String, child: &str, field: &str) {
    write!(
        out,
        r#"/-- Inputs on this instance's wires at each cycle of the parent run. -/
abbrev inputs (q : State) (xs : L.Nat → Input) (t : L.Nat) : {child}.Input :=
  input (trace q xs t) (xs t)

theorem trace_eq (q : State) (xs : L.Nat → Input) (t : L.Nat) :
    (trace q xs t).{field} = {child}.trace q.{field} (inputs q xs) t :=
  _root_.XlsynthLean.IR.run_project step {child}.step
    (fun s => s.{field}) input step_eq q xs t

theorem trace_output (q : State) (xs : L.Nat → Input) (t : L.Nat) :
    output (trace q xs t) (xs t) =
      {child}.observe ({child}.trace q.{field} (inputs q xs) t) (inputs q xs t) := by
  rw [output_eq, trace_eq]

theorem trace_assertions (q : State) (xs : L.Nat → Input) (t : L.Nat) :
    (assertions (trace q xs t) (xs t)).{field} =
      {child}.assertions ({child}.trace q.{field} (inputs q xs) t) (inputs q xs t) := by
  rw [assertions_eq, trace_eq]

"#
    )
    .unwrap();
}
