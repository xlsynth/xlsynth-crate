-- SPDX-License-Identifier: Apache-2.0

import Agreement

-- Comparing applications can exhaust Lean's depth limit even when the
-- equality between the two functions succeeds.
example (x : _) : Generated.Function.evalPacked x = Frozen.Function.evalPacked x := by
  rfl

-- A proof of equality can also lose the ability to simplify in another file.
-- Use each imported theorem as the only rule, with an arbitrary property.
example (P : _ → Prop) (h : P Frozen.Function.eval) : P Generated.Function.eval := by
  dsimp only [typed]
  exact h

example (P : _ → Prop) (h : P Frozen.Function.evalPacked) : P Generated.Function.evalPacked := by
  dsimp only [packed]
  exact h
