-- SPDX-License-Identifier: Apache-2.0

attribute [local irreducible] Reg.eval Reg.observe Reg.step Reg.assertions

def both : Input := { rst := Reg.low, left_en := Reg.high, right_en := Reg.high }

-- Each instance writes the value read from the other instance before the edge.
theorem exchange (q : State) :
    (step q both).left.cell = q.right.cell ∧ (step q both).right.cell = q.left.cell := by
  constructor
  · rw [Instances.left.step_eq]
    calc
      _ = Reg.value (Instances.right.output q both) := Reg.writeCell q.left _
      _ = q.right.cell := by rw [Instances.right.output_eq, Reg.readCell]
  · rw [Instances.right.step_eq]
    calc
      _ = Reg.value (Instances.left.output q both) := Reg.writeCell q.right _
      _ = q.left.cell := by rw [Instances.left.output_eq, Reg.readCell]

def initial : State := { left := { cell := Reg.low }, right := { cell := Reg.high } }

example : (step initial both).left.cell = Reg.high ∧ (step initial both).right.cell = Reg.low :=
  exchange initial

theorem leftHolds (q : State) (xs : Nat → Input) (n : Nat)
    (h : ∀ t < n, Reg.idle (Instances.left.inputs q xs t)) :
    (trace q xs n).left = q.left :=
  (Instances.left.trace_eq q xs n).trans (Reg.holdFor _ _ n h)

theorem rightHolds (q : State) (xs : Nat → Input) (n : Nat)
    (h : ∀ t < n, Reg.idle (Instances.right.inputs q xs t)) :
    (trace q xs n).right = q.right :=
  (Instances.right.trace_eq q xs n).trans (Reg.holdFor _ _ n h)

example (q : State) (xs : Nat → Input) : (trace q xs 0).right = q.right :=
  rightHolds q xs 0 (by intro t ht; omega)

-- Only the left instance is idle. Its sibling writes on alternate cycles,
-- and reset is active at the boundary immediately after the five edges.
def pulses (t : Nat) : Input :=
  { rst := if t < 5 then Reg.low else Reg.high, left_en := Reg.low,
    right_en := if t % 2 = 0 then Reg.high else Reg.low }

example (q : State) : (trace q pulses 5).left = q.left := by
  apply leftHolds
  intro t ht
  change Reg.idle (Instances.left.input (trace q pulses t) (pulses t))
  rw [pulses, if_pos ht]
  exact ⟨rfl, rfl⟩
