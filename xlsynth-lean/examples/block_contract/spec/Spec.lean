-- SPDX-License-Identifier: Apache-2.0
import Interface

-- The first result is zero. Each later result is the previous x, for every y.
def Spec.Holds (run : (Nat → Interface.Input) → Nat → Interface.Output) : Prop :=
  ∀ xs, (run xs 0).out = 0 ∧ ∀ t, (run xs (t + 1)).out = (xs t).x
