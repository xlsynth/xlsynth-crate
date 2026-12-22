-- SPDX-License-Identifier: Apache-2.0
import Target

theorem Proof.satisfies : Target.Satisfies := by
  intro q resetData xs
  constructor
  · rfl
  · intro t
    rfl
