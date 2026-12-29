-- SPDX-License-Identifier: Apache-2.0

attribute [local irreducible] Reg.eval Reg.observe Reg.step Reg.assertions

theorem stopped (q : State) (xs : Nat → Input) (n : Nat)
    (h : ∀ t < n, (xs t).rst = Reg.low ∧ (xs t).stop = Reg.high) :
    (trace q xs n).count = q.count := by
  rw [Instances.count.trace_eq]
  apply Reg.holdFor
  intro t ht
  -- The register's enable is the inverse of the parent's stop input.
  change Reg.idle (Instances.count.input (trace q xs t) (xs t))
  have pins := h t ht
  generalize xs t = x at pins ⊢
  rcases x with ⟨r, stop⟩
  change r = Reg.low ∧ stop = Reg.high at pins
  obtain ⟨rfl, rfl⟩ := pins
  exact ⟨rfl, Reg.invertedHigh⟩

-- Match observations even in cycles where the instance is enabled or reset.
example (q : State) (xs : Nat → Input) (t : Nat) :
    Reg.value (Instances.count.output (trace q xs t) (xs t)) =
      (Reg.trace q.count (Instances.count.inputs q xs) t).cell := by
  rw [Instances.count.trace_output, Reg.readCell]

example (q : State) (xs : Nat → Input) (t : Nat) :
    (assertions (trace q xs t) (xs t)).count =
      Reg.assertions (Reg.trace q.count (Instances.count.inputs q xs) t)
        (Instances.count.inputs q xs t) :=
  Instances.count.trace_assertions q xs t
