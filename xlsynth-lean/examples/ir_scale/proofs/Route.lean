-- SPDX-License-Identifier: Apache-2.0

import Target
import XlsynthLean.IRDecompose

namespace ScaleProof

abbrev Pair := BitVec 7 × BitVec 7 × Unit
abbrev exchange := Generated.Lhs.ir_exchange

theorem exchange_spec (p : BitVec 1) (pair : Pair) :
    (p = 0 → exchange p pair = pair) ∧
    (p = 1 → exchange p pair = (pair.2.1, pair.1, ())) := by
  constructor <;> intro hp <;> subst p <;> rfl

theorem bypass (p : BitVec 1) (x y : BitVec 7) (hp : p = 0) :
    Generated.Lhs.eval p x y = (x, y, ()) := by
  xls_cut (Generated.Lhs.eval p x y) at exchange using exchange_spec as routed expect 2
  subst p
  have hfirst : routed0 = (x, y, ()) := routed0_spec.1 rfl
  subst routed0
  have returned := routed1_spec.1 rfl
  first
  | exact returned
  | fail "route bypass did not preserve wire order"

theorem equivalent : Target.Equivalent := by
  intro p x y
  rcases BitVec.eq_zero_or_eq_one p with hp | hp
  · have h := bypass p x y hp
    subst p
    exact h
  · xls_cut (Generated.Lhs.eval p x y) at exchange using exchange_spec as routed expect 2
    subst p
    have hfirst : routed0 = (y, x, ()) := routed0_spec.2 rfl
    subst routed0
    exact routed1_spec.2 rfl

end ScaleProof
