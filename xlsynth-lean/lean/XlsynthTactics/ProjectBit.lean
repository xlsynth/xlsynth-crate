-- SPDX-License-Identifier: Apache-2.0

import Lean

namespace XlsynthTactics.ProjectBit

open Lean Meta Elab Tactic

private def concreteNat (e : Expr) : MetaM Nat := do
  let some n ← getNatValue? (← whnf e)
    | throwError "xls_project_bit needs concrete widths, indices and slice offsets"
  return n

-- A proof may have endpoints definitionally equal to the requested bit and value.
-- This lets the kernel reduce concrete bounds tests in the library's bit equations.
private structure Projection where
  value : Expr
  proof : Expr

private def leaf (bit : Expr) : MetaM Projection := do
  return ⟨bit, ← mkEqRefl bit⟩

private def Projection.prepend (result : Projection) (step : Expr) : MetaM Projection := do
  return { result with proof := ← mkEqTrans step result.proof }

private theorem combineOr (w i : Nat) (x y : BitVec w) (a b : Bool)
    (hx : x.getLsbD i = a) (hy : y.getLsbD i = b) :
    (x ||| y).getLsbD i = (a || b) := by
  rw [BitVec.getLsbD_or, hx, hy]

private def projectOr (w i x y : Expr) (a b : Projection) : MetaM Projection := do
  let h := mkApp8 (mkConst ``combineOr) w i x y a.value b.value a.proof b.proof
  -- Lean computes OR when the left bit is known. A known right bit needs a lemma.
  if a.value.isConstOf ``Bool.true then
    return ⟨a.value, h⟩
  else if a.value.isConstOf ``Bool.false then
    return ⟨b.value, h⟩
  else if b.value.isConstOf ``Bool.true then
    return ⟨b.value, ← mkEqTrans h (mkApp (mkConst ``Bool.or_true) a.value)⟩
  else if b.value.isConstOf ``Bool.false then
    return ⟨a.value, ← mkEqTrans h (mkApp (mkConst ``Bool.or_false) a.value)⟩
  else
    return ⟨mkApp2 (mkConst ``Bool.or) a.value b.value, h⟩

private partial def project (width word : Expr) (index : Nat) : MetaM Projection := withIncRecDepth do
  let i := mkRawNatLit index
  if index ≥ (← concreteNat width) then
    let bound ← mkDecideProof (mkNatLE width i)
    return ⟨toExpr false, mkApp4 (mkConst ``BitVec.getLsbD_of_ge) width word i bound⟩

  -- Reduce known branches to expose their wiring. If the selector remains
  -- symbolic, keep the original word as the source of the bit.
  let stopAt := [
    ``BitVec.append, ``BitVec.extractLsb', ``BitVec.setWidth, ``BitVec.or,
    ``BitVec.ofNat, ``Array.getD
  ]
  let op ← whnfHeadPred word fun e => pure (!stopAt.contains (e.getAppFn.constName?.getD .anonymous))
  let bit := mkApp3 (mkConst ``BitVec.getLsbD) width word i
  match_expr op with
  | BitVec.append m n hi lo =>
    let split ← concreteNat n
    let child ← if index < split then project n lo index else project m hi (index - split)
    child.prepend (mkApp5 (mkConst ``BitVec.getLsbD_append) m n i hi lo)
  | BitVec.extractLsb' n start len x =>
    let child ← project n x ((← concreteNat start) + index)
    child.prepend (mkApp5 (mkConst ``BitVec.getLsbD_extractLsb') n start len x i)
  | BitVec.setWidth n m x =>
    let child ← project n x index
    child.prepend (mkApp4 (mkConst ``BitVec.getLsbD_setWidth) n m x i)
  | BitVec.or n x y =>
    let a ← project n x index
    let b ← if a.value.isConstOf ``Bool.true then
      leaf (mkApp3 (mkConst ``BitVec.getLsbD) n y i)
    else
      project n y index
    projectOr n i x y a b
  | BitVec.ofNat _ data =>
    if let some n ← getNatValue? data then
      leaf (toExpr (n.testBit index))
    else
      leaf bit
  | _ => leaf bit

/-- Prove `word.getLsbD i = expected` by following a concrete index through append,
slice, resize and bitwise OR. Other words can remain symbolic. The projected bit
must be definitionally equal to `expected`. -/
elab "xls_project_bit" : tactic => liftMetaFinishingTactic fun goal => do
  let target ← instantiateMVars (← goal.getType)
  if target.hasMVar then
    throwError "xls_project_bit needs a fully instantiated goal"
  let eq ← whnfHeadPred target fun e => pure (!e.isAppOf ``Eq)
  let some (_, lhs, _) := eq.eq?
    | throwError "xls_project_bit expects an equality"
  let lhs ← whnfHeadPred lhs fun e => pure (!e.isAppOf ``BitVec.getLsbD)
  let_expr BitVec.getLsbD width word i := lhs
    | throwError "xls_project_bit expects getLsbD on the left"
  let result ← project width word (← concreteNat i)
  -- Checking the ascription validates every generated step and both endpoints
  -- before assignment, so a mismatch can fall through to another tactic.
  let proof ← instantiateMVars (mkExpectedPropHint result.proof target)
  if proof.hasMVar then
    throwError "xls_project_bit produced a proof with unresolved metavariables"
  -- Local let values can still contain assigned metavariables.
  let ctx ← instantiateLCtxMVars (← getLCtx)
  match Kernel.check (← getEnv) ctx proof with
  | .ok _ => goal.assign proof
  | .error _ => throwError "xls_project_bit could not prove the goal with the projected bit {result.value}"

end XlsynthTactics.ProjectBit
