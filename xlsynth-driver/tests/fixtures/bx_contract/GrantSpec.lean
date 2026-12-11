-- SPDX-License-Identifier: Apache-2.0
import Interface

open Interface

def Spec.sample (kind : XLS.tx.GrantKind) : Input :=
  { request := { grant := { kind, tag := 1 }, valid := true },
    fallback := { grant := { kind := .REWIND, tag := 3 }, valid := false } }

def Spec.Holds (run : (Nat → Input) → Nat → Output) : Prop :=
  (run (fun _ => Spec.sample .FREE) 1).freed = true ∧
  (run (fun _ => Spec.sample .DEQUEUE) 1).freed = false ∧
  ∀ xs t, (run xs t).chosen.kind = (xs t).fallback.grant.kind

-- A client that still reads the raw tuple can use the same typed trace.
def Spec.rawHolds (run : (Nat → Raw.Input) → Nat → Raw.Output) : Prop :=
  ∀ xs t, (run xs t).chosen = (xs t).fallback.1
