-- SPDX-License-Identifier: Apache-2.0

import Target
import XlsynthLean.IRDecompose

namespace ScaleProof

open Lean Meta Elab Tactic

theorem invert_spec (x : BitVec 8) : Generated.Lhs.ir_invert x = ~~~x := rfl
theorem negate_spec (key : BitVec 8) : Generated.Lhs.ir_negate key = -(~~~key) := rfl

theorem equivalent : Target.Equivalent := by
  intro x key
  run_tac withMainContext do
    let some (_, app, _) := (← getMainTarget).eq? | throwError "expected an equality"
    XlsynthLean.IR.sliceCalls app ``Generated.Lhs.ir_invert fun s => do
      let #[a, b] := s.calls | throwError "expected two reachable direct inversions"
      unless a.result.isFVar && b.result.isFVar && a.result != b.result &&
          a.application == b.application do
        throwError "expected distinct bindings for identical calls"
  xls_cut (Generated.Lhs.eval x key) at Generated.Lhs.ir_invert using invert_spec as i expect 2
  xls_cut (Generated.Lhs.eval x key) at Generated.Lhs.ir_negate using negate_spec as n expect 1
  -- Check the wiring while the two results are still abstract. Substituting
  -- the equal values first would hide an incorrect use of i1 in the sum.
  let combine (v : BitVec 8) := Generated.Rhs.ir_mix v key ^^^ (v + v)
  refine Eq.trans (b := (combine i0 + n0) ^^^ i1) ?_ ?_
  · rfl
  refine Eq.trans (b := (-(~~~key) + combine (~~~x)) ^^^ (~~~x)) ?_ ?_
  · rw [i0_spec, i1_spec, n0_spec, BitVec.add_comm (combine (~~~x)) (-(~~~key))]
  · rfl

end ScaleProof
