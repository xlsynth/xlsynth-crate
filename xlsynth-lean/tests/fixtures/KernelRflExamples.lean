-- SPDX-License-Identifier: Apache-2.0

import Target
import XlsynthTactics.KernelRfl

-- The two exports have distinct names but compute the same output.
theorem passthrough_eq : Target.Equivalent := by
  intro unused values
  xls_kernel_rfl

example (tag : BitVec 4) (data : BitVec 8) :
    (let packet := tag ++ data; packet) = BitVec.append tag data := by
  xls_kernel_rfl

example {α : Sort u} (x : α) : id x = x := by
  let y := id x
  change y = x
  xls_kernel_rfl

-- A hypothesis can justify an equality that does not hold by reduction.
-- A deferred type error would prevent the second branch from running.
example (a b : BitVec 8) (h : a = b) : a = b := by
  first | xls_kernel_rfl | exact h

example : ∃ x : BitVec 4, x = x := by
  refine ⟨?value, ?_⟩
  all_goals fail_if_success xls_kernel_rfl
  case value => exact 0
  xls_kernel_rfl
