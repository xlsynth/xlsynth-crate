-- SPDX-License-Identifier: Apache-2.0

import Target
import XlsynthTactics.ProjectBit

namespace ProjectBitExamples

-- Compare a one-bit slice of a packed word with the original input wire.
theorem unpack_flag : Target.Equivalent := by
  intro flag data
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have : i = 0 := Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ hi)
  subst i
  xls_project_bit

-- Keep the middle three bits of the sample above a two-bit tag.
def packet (sample : BitVec 5) (tag : BitVec 2) : BitVec 5 :=
  let payload := sample.extractLsb' 1 3
  payload ++ tag

example (x : BitVec 5) (t : BitVec 2) : (packet x t).getLsbD 1 = t.getLsbD 1 := by
  xls_project_bit

theorem firstPayloadBit (x : BitVec 5) (t : BitVec 2) :
    (packet x t).getLsbD 2 = x.getLsbD 1 := by
  xls_project_bit

def frame (idle : Bool) (data : BitVec 5) : BitVec 7 :=
  if idle then 0 else data ++ 0#2

example (data : BitVec 5) : (frame false data).getLsbD 2 = data.getLsbD 0 := by
  xls_project_bit

example (idle : Bool) (data : BitVec 5) :
    (frame idle data ++ 0#1).getLsbD 3 = (frame idle data).getLsbD 2 := by
  xls_project_bit

example (x : BitVec 5) :
    (((packet x 0).setWidth 8 ||| 32#8).getLsbD 4) = x.getLsbD 3 := by
  let p := packet x 0
  change (p.setWidth 8 ||| 32#8).getLsbD 4 = x.getLsbD 3
  xls_project_bit

example (x : BitVec 5) : (x.setWidth 8).getLsbD 5 = false := by xls_project_bit
example (x : BitVec 5) : (x.setWidth 2).getLsbD 2 = false := by xls_project_bit
example (x : BitVec 5) : (x.extractLsb' 4 3).getLsbD 1 = false := by xls_project_bit
example (x : BitVec 0) : x.getLsbD 0 = false := by xls_project_bit

example (x y : BitVec 4) :
    (x ||| y).getLsbD 2 = (x.getLsbD 2 || y.getLsbD 2) := by
  xls_project_bit

example (x : BitVec 4) : (x ||| 4#4).getLsbD 2 = true := by xls_project_bit

example (n : Nat) :
    (0#4 ||| (BitVec.ofNat 3 n ++ 1#1)).getLsbD 2 = (BitVec.ofNat 3 n).getLsbD 1 := by
  xls_project_bit

-- The wrong source bit needs a hypothesis. Failure must reach the second branch.
example (x : BitVec 5) (t : BitVec 2) (h : x.getLsbD 1 = x.getLsbD 2) :
    (packet x t).getLsbD 2 = x.getLsbD 2 := by
  first | xls_project_bit | exact (firstPayloadBit x t).trans h

example (x : BitVec 5) (i : Nat) : x.getLsbD i = x.getLsbD i := by
  fail_if_success xls_project_bit
  rfl

example (x : BitVec 5) : x = x := by
  fail_if_success xls_project_bit
  rfl

-- Even an unselected input must be instantiated before the tactic closes a goal.
example (x : BitVec 5) : ∃ t, (packet x t).getLsbD 2 = x.getLsbD 1 := by
  refine ⟨?tag, ?_⟩
  all_goals fail_if_success xls_project_bit
  case tag => exact 0
  xls_project_bit

end ProjectBitExamples
