-- SPDX-License-Identifier: Apache-2.0
import XlsynthLean.IR
import Std.Tactic.BVDecide
import Lean.Elab.Tactic.Basic
import Lean.Elab.Tactic.ElabTerm
import Lean.Elab.Command
import Lean.Meta.Native
import Lean.Meta.Transform
import Lean.Util.CollectAxioms

/-! Tactics for unfolding exported XLS functions and simplifying their word-level operations.
`#check_ir_axioms` audits the axioms used by a completed theorem and replays native Boolean checks. -/

namespace XlsynthLean.IR

section

variable {α : Type}
private def packFold (w : Nat) (pack : α → Nat) (xs : Array α) : Nat :=
  xs.foldr (fun x acc => (acc <<< w) ||| pack x) 0

-- The extra accumulator can overlap the encoded elements. Use OR throughout.
private theorem foldWithHigh (w : Nat) (pack : α → Nat) (high : Nat) (xs : List α) :
    xs.foldr (fun x acc => (acc <<< w) ||| pack x) high =
      (high <<< (xs.length * w)) ||| xs.foldr (fun x acc => (acc <<< w) ||| pack x) 0 := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldr_cons, ih, List.length_cons, Nat.add_mul, Nat.one_mul,
      Nat.shiftLeft_add, Nat.shiftLeft_or_distrib, Nat.or_assoc]

private theorem packAppend (w : Nat) (pack : α → Nat) (lo hi : Array α) :
    packFold w pack (lo ++ hi) = (packFold w pack hi <<< (lo.size * w)) ||| packFold w pack lo := by
  unfold packFold
  rw [Array.foldr_append]
  simpa only [Array.foldr_toList, Array.length_toList] using
    foldWithHigh w pack (hi.foldr (fun x acc => (acc <<< w) ||| pack x) 0) lo.toList

private theorem packArray_eq_fold (w : Nat) (pack : α → Nat) (depth : Nat) (xs : Array α) :
    packArray w pack depth xs = packFold w pack xs := by
  induction depth generalizing xs with
  | zero => rfl
  | succ k ih =>
    rw [packArray]
    rw [ih, ih, ← packAppend, Array.extract_append_extract, Nat.zero_min,
      Nat.max_eq_right (Nat.div_le_self xs.size 2), Array.extract_size]

/-- Rewrite vector packing as the element-by-element fold, even for encodings
    with bits beyond the declared width. -/
theorem pack_vector_eq_foldr [a : Packed α] {n : Nat} (xs : Vector α n) :
    Packed.pack xs = xs.foldr (fun x acc => (acc <<< a.width) ||| a.pack x) 0 :=
  packArray_eq_fold a.width a.pack _ xs.toArray

end

open Lean in
/-- Follow bare constant abbreviations, including the exported `eval` and user aliases.
    Return the first name that cannot be followed and the aliases visited, outermost first.
    An abbreviation that applies a function to arguments terminates the chain. -/
partial def resolveXlsAliases (env : Environment) (name : Name) : Name × List Name :=
  match env.find? name with
  | some (.defnInfo info) =>
    if info.hints.isAbbrev then
      if let .const target _ := info.value.consumeMData then
        let (decl, aliases) := resolveXlsAliases env target
        (decl, name :: aliases)
      else (name, [])
    else (name, [])
  | _ => (name, [])

open Lean Elab Tactic in
/-- Unfold an XLS function and its local bindings while keeping callees folded. -/
elab "xls_unfold " fn:ident : tactic => do
  let (decl, aliases) := resolveXlsAliases (← getEnv) (← resolveGlobalConstNoOverload fn)
  let names := ((decl :: aliases).map mkIdent).toArray
  evalTactic (← `(tactic| simp only [$[$names:ident],*]))

section

open Lean Meta Elab Tactic

private def stageBody (stage : Expr) : MetaM Expr := do
  let some fn := stage.getAppFn.constName? | throwError "expected a named XLS function"
  let (name, _) := resolveXlsAliases (← getEnv) fn
  let .defnInfo info ← getConstInfo name | throwError "expected a definition for {name}"
  return info.value

/-- Expose shared groups once, preserving local lets and calls to other XLS
    functions. Keep type names until after matching the operator. -/
private def expandGroups (env : Environment) (body : Expr) (expandPairs := false) : CoreM Expr :=
  Core.transform body (pre := fun e => do
    -- Ordinary Nat literals contain no generated helpers. Keep their
    -- applications intact instead of rebuilding each one.
    if let mkApp3 (.const ``OfNat.ofNat _) (.const ``Nat _) (mkRawNatLit _)
        (.app (.const ``instOfNatNat _) (mkRawNatLit _)) := e then
      return .done e
    if let some name := e.constName? then
      if let some (.defnInfo info) := env.find? name then
        -- Visit a segment's lambda once, keeping its varying literals
        -- as arguments at each use.
        if info.type.getForallBody.isAppOfArity ``Segment 2 || info.type.isAppOfArity ``WordRun 1 then
          return .visit info.value
        -- Two models can give the same bundle of wires different type names.
        -- Expose the product once instead of reducing each use during comparison.
        if expandPairs && info.type.isSort && info.value.isAppOfArity ``Prod 2 &&
            info.levelParams.isEmpty && (getReducibilityStatusCore env name matches .reducible) then
          return .visit info.value
    return .continue)

/-- Close an equality of named XLS applications by replacing an operator in the
    left function using the supplied equality. Calls to other functions stay folded. -/
elab "xls_congr " law:term : tactic => withMainContext do
  let h ← instantiateMVars (← elabTerm law none)
  if h.hasExprMVar then throwError "operator equality has unsolved goals"
  let some (type, a, b) := (← inferType h).eq? | throwError "expected an operator equality"
  let goal ← getMainGoal
  let some (_, lhs, rhs) := (← instantiateMVars (← goal.getType)).eq? |
    throwError "expected an equality of XLS applications"
  let env ← getEnv
  let body ← expandGroups env (← stageBody lhs)
  let abstracted ← withLocalDeclD `op type fun x => do
    -- Match the exact operator, including application prefixes like `@BitVec.add 32`.
    let body := body.replace fun e => if e == a then some x else none
    unless body.hasFVar do throwError "operator does not occur in {lhs.getAppFn}"
    return body.abstract #[x]
  -- Reject a mismatched right side before closing the goal, so `first` can try
  -- another tactic without asking the kernel to reduce unrelated operations.
  -- Substitute inside shared terms. Leave the caller's arguments untouched.
  let replaced := abstracted.instantiateBetaRevRange 0 1 #[b]
  let left ← expandGroups env replaced (expandPairs := true)
  let right ← expandGroups env (← stageBody rhs) (expandPairs := true)
  unless ← withReducible (isDefEq (mkAppN left lhs.getAppArgs) (mkAppN right rhs.getAppArgs)) do
    throwError "replacing the operator does not give the right-hand side"
  let f := mkLambda `op .default type (mkAppN abstracted lhs.getAppArgs)
  goal.assign (← mkCongrArg f h)
  replaceMainGoal []

end

/-- Expose a one-bit XLS selector to bit-vector reasoning. -/
theorem sel_bit (s : BitVec 1) (x y d : α) :
    #[x, y].getD s.toNat d = (bif s.getLsbD 0 then y else x) := by
  have h : s = 0 ∨ s = 1 := by bv_decide
  rcases h with rfl | rfl <;> rfl

/-- A one-case priority selector reads bit zero. -/
theorem priority_one (s : BitVec 1) (x d : α) :
    prioritySel s #[x] d = (bif s.getLsbD 0 then x else d) := by
  have h : s = 0 ∨ s = 1 := by bv_decide
  rcases h with rfl | rfl <;> rfl

/-- Case zero has priority over case one. -/
theorem priority_two (s : BitVec 2) (x y d : α) :
    prioritySel s #[x, y] d = (bif s.getLsbD 0 then x else bif s.getLsbD 1 then y else d) := by
  have h : s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3 := by bv_decide
  rcases h with rfl | rfl | rfl | rfl <;> rfl

/-- The executable bound on the shift count preserves logical shift semantics. -/
theorem shrl_min (x : BitVec w) (d : BitVec s) :
    x >>> min d.toNat w = x >>> d := by
  change _ = x >>> d.toNat
  rcases Nat.le_total d.toNat w with h | h
  · rw [Nat.min_eq_left h]
  · rw [Nat.min_eq_right h, BitVec.ushiftRight_eq_zero (Nat.le_refl _), BitVec.ushiftRight_eq_zero h]

/-- Large left shifts can be proved with the usual bit-vector shift operator. -/
theorem shll_min (x : BitVec w) (d : BitVec s) :
    x <<< min d.toNat w = x <<< d := by
  change _ = x <<< d.toNat
  rcases Nat.le_total d.toNat w with h | h
  · rw [Nat.min_eq_left h]
  · rw [Nat.min_eq_right h, BitVec.shiftLeft_eq_zero (Nat.le_refl _), BitVec.shiftLeft_eq_zero h]

/-- Arithmetic right shifts saturate at the sign bit. -/
theorem shra_min (x : BitVec w) (d : BitVec s) :
    x.sshiftRight (min d.toNat w) = x.sshiftRight' d := by
  change _ = x.sshiftRight d.toNat
  rcases Nat.le_total d.toNat w with h | h
  · rw [Nat.min_eq_left h]
  · rw [Nat.min_eq_right h]
    exact BitVec.sshiftRight_eq_sshiftRight_of_le (Nat.le_refl _) h

/-- Introduce word-level hypotheses and expose selectors, shifts, and encoders
    to Lean's bit-vector decision procedures. -/
macro "ir_bv_normalize" : tactic => `(tactic| (
  (try dsimp only) <;> intros <;>
    (try simp only [sel_bit, priority_one, priority_two, shrl_min, shll_min, shra_min,
                    oneHot, encode, List.range, List.range.loop, List.foldl] at *)))

end XlsynthLean.IR

open Lean Elab Command Meta in
/-- Audit the root theorem. Closed Boolean verification obligations from native
    tactics are recomputed, including the LRAT checks used by bv_decide. -/
elab "#check_ir_axioms " theoremName:ident : command => do
  let decl ← resolveGlobalConstNoOverload theoremName
  liftTermElabM do
    let mut verified : Nat := 0
    for ax in ← collectAxioms decl do
      if [``propext, ``Classical.choice, ``Quot.sound].contains ax then
        continue
      let info ← getConstInfo ax
      let some (ty, computation, value) := info.type.eq?
        | throwError "unverified axiom in {decl}: {ax}"
      unless ty.isConstOf ``Bool && value.isConstOf ``Bool.true do
        throwError "unverified axiom in {decl}: {ax}"
      match ← nativeEqTrue `xlsynth_ir_check computation with
      | .success _ => verified := verified + 1
      | .notTrue => throwError "native Boolean check failed for {ax}"
    logInfo m!"{decl}: checked axiom dependencies and replayed {verified} native Boolean checks"
