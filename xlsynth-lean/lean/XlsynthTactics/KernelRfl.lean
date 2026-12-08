-- SPDX-License-Identifier: Apache-2.0

import Lean

open Lean Meta Elab Tactic

/-- Close an equality by kernel reduction. Useful when elaborating `rfl` spends
    time comparing large generated terms. Both sides must already be determined. -/
elab "xls_kernel_rfl" : tactic => liftMetaFinishingTactic fun goal => do
  let target ← instantiateMVars (← goal.getType)
  if target.hasMVar then
    throwError "xls_kernel_rfl requires an equality without unresolved metavariables"
  let eq ← whnfHeadPred target fun e => pure (!e.isAppOf ``Eq)
  let some (_, lhs, rhs) := eq.eq? | throwError "xls_kernel_rfl expects an equality"
  -- Assignment alone postpones a mismatch until the declaration is checked,
  -- too late for `first` to try another tactic.
  -- Local let values can still contain assigned metavariables after the
  -- target itself has been instantiated. The kernel cannot resolve them.
  let ctx ← instantiateLCtxMVars (← getLCtx)
  match Kernel.isDefEq (← getEnv) ctx lhs rhs with
  | .ok true => goal.assign (← mkEqRefl lhs)
  | .ok false => throwError "the two sides are not definitionally equal"
  | .error err => throwError "xls_kernel_rfl: {err.toMessageData (← getOptions)}"
