-- SPDX-License-Identifier: Apache-2.0

import XlsynthLean.IRProof
import Lean.Elab.Tactic.Conv.Basic
import Lean.Elab.Tactic.ElabTerm

/-! Inspect direct helper calls in an exported function and apply proved contracts to their results.
Each live call has its own local let. A cut gives calls with identical operands separate
results while all uses of a single call still share its result. -/

namespace XlsynthLean.IR

open Lean Meta Elab Tactic

/-- A direct call in an exported function. Its result is the local let variable
    for this particular call, even when two calls have identical applications. -/
structure CallSite where
  result : Expr
  application : Expr

/-- The opened let bindings and return expression of a fully applied XLS stage.
    `reachable` lists bindings used in the return, following local dependencies.
    `calls` lists reachable bindings whose value is headed by the selected helper.
    `downstream` lists the other reachable bindings that depend on those results,
    including calls to other helpers. Both lists preserve binding order. -/
structure CallSlice where
  bindings : Array Expr
  reachable : Array Expr
  output : Expr
  calls : Array CallSite
  downstream : Array Expr

private def pairField? (e : Expr) : Option (Nat × Expr) :=
  match e with
  | .proj ``Prod i p => some (i, p)
  | _ =>
    if e.isAppOfArity ``Prod.fst 3 then some (0, e.appArg!)
    else if e.isAppOfArity ``Prod.snd 3 then some (1, e.appArg!)
    else none

private partial def selectedField? (e : Expr) : Option Expr := do
  let (i, arg) ← pairField? e
  let p := arg.consumeMData
  let pair := ((selectedField? p).getD p).consumeMData
  guard (pair.isAppOfArity ``Prod.mk 4)
  let result := pair.getArg! (2+i)
  return (selectedField? result).getD result

private partial def projectTerms (e : Expr) : Expr :=
  e.replace fun part => (selectedField? part).map projectTerms

/-- Recognize an emitted group, including the word constructor used
    around a recurrence. Leave ordinary word operations alone. -/
private def groupRun? (e : Expr) : Option Expr := do
  let e := e.consumeMData
  let run ← if e.isAppOfArity ``BitVec.ofFin 2 then do
      let field := e.appArg!.consumeMData
      match field with
      | .proj ``BitVec 0 arg => some arg.consumeMData
      | _ =>
        guard (field.isAppOfArity ``BitVec.toFin 2)
        some field.appArg!.consumeMData
    else some e
  guard (run.isAppOfArity ``Segment.run 4)
  return run

/-- Recover the nested operations of one binding at its actual operands. -/
private def openWordRun (env : Environment) (rhs : Expr) : Expr := Id.run do
  let app := rhs.consumeMData
  if app.getAppNumArgs == 2 then
    if let some (.defnInfo info) := app.getAppFn.constName?.bind env.find? then
      if info.type.isAppOfArity ``WordRun 1 then
        return info.value.beta app.getAppArgs
  return rhs

/-- Recover original lets from the emitted composition, giving every use
    of a shared group fresh locals. Keep caller arguments abstract until
    transport projections are gone, even if a caller supplies a pair. -/
private partial def openGroups (body : Expr) (params args : Array Expr)
    (ctx : LocalContext) (bindings : Array Expr) :
    MetaM (LocalContext × Array Expr × Expr) := do
  let body := body.consumeMData
  if let some body := groupRun? body then
    let segment := (body.getArg! 2).consumeMData
    let some name := segment.getAppFn.constName?
      | throwError "expected a named XLS segment"
    let some record := (← getConstInfo name).value?
      | throwError "missing body of XLS segment {name}"
    let record := (record.beta segment.getAppArgs).consumeMData
    unless record.isAppOfArity ``Segment.mk 3 do throwError "expected an XLS segment in {name}"
    let run := record.appArg!.consumeMData
    let input := body.appArg!
    let applied := (run.beta #[input]).consumeMData
    if applied.isAppOfArity ``joinAt 5 then
      let pair := applied.appArg!.consumeMData
      unless pair.isAppOfArity ``Prod.mk 4 do throwError "expected paired XLS segments in {name}"
      -- Apply each adapter before opening the child. Its projections
      -- select the child's inputs and may forward other wires past it.
      let first := (pair.getArg! 2).consumeMData.beta #[input]
      let (ctx, bindings, mid) ← openGroups first params args ctx bindings
      let second := (pair.getArg! 3).consumeMData.beta #[mid]
      return ← openGroups second params args ctx bindings
    if applied.isAppOfArity ``Prod.casesOn 5 then
      let pair := ((selectedField? input).getD input).consumeMData
      unless pair.isAppOfArity ``Prod.mk 4 do throwError "expected a pair as input to {name}"
      let leaf := applied.appArg!.beta #[pair.getArg! 2, pair.getArg! 3]
      return ← openGroups leaf params args ctx bindings
    return ← openGroups applied params args ctx bindings
  let mut ctx := ctx
  let mut bindings := bindings
  let mut locals := #[]
  let mut tail := body
  while tail.isLet do
    let rhs := tail.letValue!.instantiateRev locals
    if (groupRun? rhs).isSome then
      let (ctx', bindings', output) ← openGroups rhs params args ctx bindings
      ctx := ctx'
      bindings := bindings'
      locals := locals.push output
    else
      let rhs := projectTerms (openWordRun (← getEnv) rhs)
      let ty := tail.letType!.instantiateRev locals
      let id ← mkFreshFVarId
      ctx := ctx.mkLetDecl id tail.letName! (ty.replaceFVars params args) (rhs.replaceFVars params args)
      locals := locals.push (mkFVar id)
      bindings := bindings.push (mkFVar id)
    tail := tail.letBody!
  return (ctx, bindings, projectTerms (tail.instantiateRev locals))

/-- Inspection needs each individual operation. A cut can keep a chain
    with one result intact because all its inputs contribute and it cannot
    contain a call. When the whole stage is segmented, look inside it. -/
private def withBindings (body : Expr) (args : Array Expr) (inspect : Bool)
    (k : Array Expr → Expr → MetaM α) : MetaM α := do
  let expand := if inspect then (body.find? fun e => e.isConstOf ``Segment.run).isSome
                else (body.beta args).consumeMData.isAppOfArity ``Segment.run 4
  unless expand do
    return ← letTelescope (body.beta args) (preserveNondepLet := false) k
  let params ← args.mapM fun _ => return mkFVar (← mkFreshFVarId)
  let (ctx, bindings, output) ← openGroups (body.beta params) params args (← getLCtx) #[]
  withLCtx' ctx <| k bindings (output.replaceFVars params args)

/-- Open the named application at the selected operands. The continuation
    runs in the local context containing the recovered lets. -/
private def withStageLets (stage : Expr) (inspect : Bool)
    (k : Array Expr → Expr → MetaM α) : MetaM α := do
  let some root := stage.getAppFn.constName? | throwError "expected a named XLS stage application"
  if (← whnf (← inferType stage)).isForall then
    throwError "expected all arguments of the XLS stage {root}"
  let env ← getEnv
  let caller := (resolveXlsAliases env root).1
  let some body := (← getConstInfo caller).value? | throwError "missing body of {caller}"
  withBindings body stage.getAppArgs inspect k

/-- Expose one applied XLS function at the current conversion focus.
    For example, `conv => rhs; xls_open` opens just the right side of
    an equality. Use `xls_open zeta` to substitute local lets before
    changing the goal. Calls to other XLS functions remain folded. -/
elab "xls_open" reduceLets:(" zeta")? : conv => withMainContext do
  let stage ← instantiateMVars (← Conv.getLhs)
  let opened ← withStageLets stage true fun bindings output =>
    mkLetFVars bindings output
  -- A separate zeta step leaves a conversion through the entire let chain
  -- in the proof. Checking that conversion can exceed the kernel depth limit.
  let result ← if reduceLets.isSome then zetaReduce opened (zetaDelta := false) else pure opened
  Conv.changeLhs result

private def withStageBindings (stage : Expr) (inspect : Bool)
    (k : Array Expr → Array Expr → Expr → MetaM α) : MetaM α := do
  withStageLets stage inspect fun bindings output => do
    let mut live := collectFVars {} output
    for binding in bindings.reverse do
      if live.fvarSet.contains binding.fvarId! then
        live := collectFVars live (← binding.fvarId!.getDecl).value
    k bindings (bindings.filter fun b => live.fvarSet.contains b.fvarId!) output

/-- Inspect calls to `helper` within the fully applied, named `stage`.
    Reachability follows local values, stopping at the bodies of called functions.
    Set `expandChains := false` to inspect direct calls to other functions in
    the same export without opening intervening call-free chains. Operations
    inside a folded chain are then absent from the slice. Even with expansion,
    an operator can be nested inside a binding. To find it, search `output`
    and the values of `reachable` with `Expr.find?`.
    Use the expressions inside `k`, or close them with `mkLetFVars slice.bindings`
    before returning. Otherwise the caller loses the local declarations they reference. -/
def sliceCalls (stage : Expr) (helper : Name) (k : CallSlice → MetaM α)
    (expandChains : Bool := true) : MetaM α := do
  let callee := (resolveXlsAliases (← getEnv) helper).1
  withStageBindings stage expandChains fun bindings live output => do
    let mut reached : FVarIdSet := {}
    let mut calls := #[]
    let mut downstream := #[]
    for binding in live do
      let rhs := (← binding.fvarId!.getDecl).value.consumeMData
      if rhs.getAppFn.constName? == some callee then
        calls := calls.push {result := binding, application := rhs}
        reached := reached.insert binding.fvarId!
      else if (rhs.find? fun e => e.isFVar && reached.contains e.fvarId!).isSome then
        downstream := downstream.push binding
        reached := reached.insert binding.fvarId!
    k {bindings, reachable := live, output, calls, downstream}

/-- Instantiate one contract with this call's actual operands, then refold the
    call in the proposition to its shared node by definitional equality. -/
private def specializeCall (law : Expr) (site : CallSite) : MetaM (Expr × Expr) := do
  let proof := mkAppN law site.application.getAppArgs
  unless ← isTypeCorrect proof do
    throwError "contract does not accept the arguments of {site.application}"
  let fact ← inferType proof
  unless ← isProp fact do throwError "expected a proof of a proposition, got {fact}"
  let env ← getEnv
  let refolded ← Meta.transform fact (pre := fun e => do
    if e.getAppNumArgs == site.application.getAppNumArgs then
      if let some (.defnInfo info) := e.getAppFn.constName?.bind env.find? then
        if info.hints.isAbbrev || e.getAppFn == site.application.getAppFn then
          if ← withReducible (isDefEq e site.application) then return .done site.result
    return .continue)
  if refolded == fact then
    throwError "the instantiated contract does not mention the selected call: {fact}"
  return (proof, refolded)

/-- Keep the owning stage application on an opened binding. The value is still
    definitionally the original RHS, and the let itself distinguishes equal calls. -/
private abbrev stageBinding {α β : Type} (_stage : α) (value : β) := value

/-- Expose this stage application in the goal and affected hypotheses, matching
    aliases of `caller` at the same arguments. Keep each reachable sibling call as a
    marked local let so later cuts can still identify it after another cut. -/
private def openStage (goal : MVarId) (stage : Expr) (caller : Name) : MetaM MVarId := goal.withContext do
  let env ← getEnv
  let args := stage.getAppArgs
  let matchesStage := fun (e : Expr) => e.getAppNumArgs == args.size &&
    e.getAppFn.constName?.any (fun n => (resolveXlsAliases env n).1 == caller) &&
    e.getAppArgs == args
  let mentions := fun (e : Expr) => (e.find? matchesStage).isSome
  let affected := (← getLCtx).foldl (init := #[]) fun acc decl =>
    if mentions decl.type || decl.value?.any mentions then acc.push decl.fvarId else acc
  let (reverted, goal) ← goal.revert affected true
  goal.withContext do
    let target ← goal.getType
    unless mentions target do throwError "stage {stage} does not occur in the goal or hypotheses"
    withStageBindings stage false fun _ bindings output => do
      -- Only calls to sibling functions in this export need a persistent
      -- identity. Close ordinary SSA computations as lets at their users.
      let mut calls := #[]
      let mut operands := #[]
      let mut ctx ← getLCtx
      for b in bindings do
        let rhs := (← b.fvarId!.getDecl).value
        if rhs.consumeMData.getAppFn.constName?.any (fun n => n.getPrefix == caller.getPrefix) then
          let closed ← mkLetFVars operands (← mkAppM ``stageBinding #[stage, rhs])
          ctx := ctx.modifyLocalDecl b.fvarId! (·.setValue closed)
          calls := calls.push b
        else
          operands := operands.push b
      let output ← mkLetFVars operands output
      let target := target.replace fun e => if matchesStage e then some output else none
      let type ← withLCtx' ctx <| mkLetFVars calls target (usedLetOnly := false)
      let opened ← goal.replaceTargetDefEq type
      return (← opened.introNP (calls.size + reverted.size)).2

/-- Specialize each contract at its live operands, then forget the selected
    definitions. Other bindings retain their identities for the next cut. -/
private def cutCalls (goal : MVarId) (stage law : Expr) (helper base : Name)
    (count : Option Nat) : MetaM MVarId := goal.withContext do
  let env ← getEnv
  let some root := stage.getAppFn.constName? | throwError "expected a named XLS stage application"
  let caller := (resolveXlsAliases env root).1
  let stage := mkAppN (mkConst caller) stage.getAppArgs
  let markedRhs? := fun (value : Expr) => do
    guard (value.isAppOfArity ``stageBinding 4 && value.getArg! 2 == stage)
    return value.getArg! 3
  let callee := (resolveXlsAliases env helper).1
  let sites (goal : MVarId) : MetaM (Bool × Array (FVarId × Expr × Expr)) := goal.withContext do
    let mut calls := #[]
    let mut opened := false
    for decl in ← getLCtx do
      if let some value := decl.value? then
        let (isStage, call) ← letTelescope value (preserveNondepLet := false) fun operands result => do
          let some rhs := markedRhs? result | return (false, none)
          if rhs.consumeMData.getAppFn.constName? != some callee then return (true, none)
          let site := {result := decl.toExpr, application := rhs.consumeMData : CallSite}
          let (proof, fact) ← specializeCall law site
          return (true, some (decl.fvarId, ← mkLetFVars operands proof, ← mkLetFVars operands fact))
        opened := opened || isStage
        if let some call := call then calls := calls.push call
    return (opened, calls)
  let (opened, calls) ← sites goal
  let (goal, calls) ← if opened then pure (goal, calls) else do
    let goal ← openStage goal stage caller
    pure (goal, (← sites goal).2)
  goal.withContext do
    let ctx ← getLCtx
    if calls.isEmpty then throwError "no reachable calls to {helper} in {stage.getAppFn}"
    if let some expected := count then
      unless calls.size == expected do throwError "expected {expected} calls, found {calls.size}"
    let mut hypotheses := #[]
    let resultName := fun (i : Nat) => ctx.getUnusedName (base.appendAfter (toString i))
    for ((_, proof, fact), i) in calls.zipIdx do
      hypotheses := hypotheses.push {
        userName := ctx.getUnusedName ((resultName i).appendAfter "_spec")
        type := fact, value := proof : Hypothesis}
    let (_, goal) ← goal.assertHypotheses hypotheses
    goal.withContext do
      -- The stronger goal forgets the selected values simultaneously. Its
      -- proof specializes to the original let values in the old context.
      let mut ctx ← getLCtx
      for ((site, _, _), i) in calls.zipIdx do
        let name := resultName i
        ctx := (ctx.setUserName site name).modifyLocalDecl site fun decl =>
          .cdecl decl.index site name decl.type .default decl.kind
      -- A local proof such as `let h : stage x = rhs := rfl` may depend
      -- on the concrete value. Check the generalized telescope once.
      let target ← goal.getType
      let first := (← calls[0]!.1.getDecl).index
      let later := ctx.foldl (init := #[]) fun xs d =>
        if d.index >= first then xs.push d.toExpr else xs
      let generalized ← withLCtx' ctx <| mkForallFVars later target
        (usedLetOnly := false) (generalizeNondepLet := false)
      unless ← isTypeCorrect (← instantiateMVars generalized) do
        throwError "cannot abstract calls to {helper}: the resulting goal or hypotheses depend on their values"
      let next ← mkFreshExprMVarAt ctx (← getLocalInstances) target .syntheticOpaque (← goal.getTag)
      goal.assign next
      return next.mvarId!

/-- Replace each live direct call to the helper with a fresh result and a hypothesis
    giving its contract at the actual operands. `as r` names results and contracts
    in binding order (`r0`, `r0_spec`, ...). `expect n` checks the number of calls.
    The proof author must establish any premises to use a conditional contract.
    The cut fails if a local proof would become ill-typed with abstract results. -/
syntax "xls_cut " term:max " at " ident " using " term:max (" as " ident)? (" expect " num)? : tactic

elab_rules : tactic
| `(tactic| xls_cut $stage:term at $helper:ident using $contract:term $[as $prefixName:ident]? $[expect $count:num]?) =>
  focus do
    let (app, op, law) ← withMainContext do
      let app ← instantiateMVars (← elabTerm stage none)
      let op ← resolveGlobalConstNoOverload helper
      return (app, op, ← instantiateMVars (← elabTerm contract none))
    let base := prefixName.map (·.getId) |>.getD `cut
    replaceMainGoal [← cutCalls (← getMainGoal) app law op base (count.map (·.getNat))]

end XlsynthLean.IR
