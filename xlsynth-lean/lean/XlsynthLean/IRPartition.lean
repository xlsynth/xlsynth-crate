-- SPDX-License-Identifier: Apache-2.0
import Lean

open Lean Elab Term

namespace XlsynthLean.IRPartition

/-- Join independently elaborated SSA fragments by substituting their live inputs and
rebuilding the original local-let evaluator. Lean checks the resulting expression
at the declared public type just as it checks a directly elaborated function. -/
elab "xlsynth_stitch " fragment:ident count:num "[" parameters:ident,* "]" result:ident : term => do
  let ns ← getCurrNamespace
  let mut positions : Std.HashMap Name Nat := {}
  let mut args := #[]
  for param in parameters.getElems do
    positions := positions.insert param.getId args.size
    args := args.push (← elabTerm param none)
  let mut bindings : Array (Name × Expr × Expr × Bool) := #[]
  for i in [:count.getNat] do
    let info ← getConstInfo (ns ++ Name.mkSimple s!"{fragment.getId}{i}")
    let some value := info.value? | throwError "fragment {info.name} has no body"
    let mut body := value
    let mut levels := #[]
    while body.isLambda do
      let name := body.bindingName!.eraseMacroScopes
      if name == `yieldValues then
        -- Only the final expression can refer to the continuation.
        levels := levels.push none
      else
        let some level := positions[name]? | throwError "unknown fragment input {name}"
        levels := levels.push (some level)
      body := body.bindingBody!
    while let .letE name ty rhs tail nondep := body do
      let name := name.eraseMacroScopes
      if positions.contains name then throwError "duplicate SSA binding {name}"
      let next := args.size + bindings.size
      let subst := levels.map fun
        | some level => .bvar (next - 1 - level)
        | none => .bvar next -- an escape would leave the reconstructed term ill-scoped
      bindings := bindings.push (name, ty.instantiateRev subst, rhs.instantiateRev subst, nondep)
      positions := positions.insert name next
      levels := levels.push (some next)
      body := tail
  let some level := positions[result.getId]? | throwError "unknown result {result.getId}"
  let mut term := Expr.bvar (args.size + bindings.size - 1 - level)
  for (name, ty, value, nondep) in bindings.reverse do
    term := Expr.letE name ty value term nondep
  return term.instantiateRev args

end XlsynthLean.IRPartition
