-- SPDX-License-Identifier: Apache-2.0

-- Checked in the Reg namespace before either parent has been exported.
-- Signal, low, high and value denote the interface's one-bit representation.

theorem readCell (q : State) (x : Input) : value (observe q x) = q.cell := by
  rcases q with ⟨b⟩
  cases b <;> rfl

theorem writeCell (q : State) (d : Signal) :
    (step q { rst := low, en := high, data := d }).cell = d := by
  cases d <;> rfl

def idle (x : Input) : Prop := x.rst = low ∧ x.en = low

theorem hold (q : State) (x : Input) (h : idle x) : step q x = q := by
  rcases x with ⟨r, e, d⟩
  change r = low ∧ e = low at h
  obtain ⟨rfl, rfl⟩ := h
  rcases q with ⟨b⟩
  cases b <;> rfl

-- The data can change every cycle. No condition is imposed on edge n.
theorem holdFor (q : State) (xs : Nat → Input) (n : Nat)
    (h : ∀ t < n, idle (xs t)) : trace q xs n = q := by
  induction n with
  | zero => rfl
  | succ n ih =>
    exact (hold (trace q xs n) (xs n) (h n (Nat.lt_succ_self n))).trans
      (ih fun t ht => h t (Nat.lt_succ_of_lt ht))
