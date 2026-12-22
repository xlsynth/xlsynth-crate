-- SPDX-License-Identifier: Apache-2.0
import Target
import XlsynthTactics

open Interface

theorem Proof.satisfies : Target.Satisfies := by
  intro q resetData
  refine ⟨rfl, rfl, ?_⟩
  intro xs t
  have roundTrip (i : Input) :
      (decodeInput (encodeInput i)).fallback.grant.kind = i.fallback.grant.kind := by simp
  exact roundTrip (xs t)

example (q : XlsBlock.State) (resetData : Raw.Input) :
    Spec.rawHolds (onRaw (Binding.run q (decodeInput resetData))) := by
  intro xs t
  rw [Binding.run_onRaw]
  rfl

example (reset : BitVec 1) (pins : Raw.Input) :
    Binding.input reset (decodeInput pins) =
      { rst := reset, request := pins.request, fallback := pins.fallback } := by
  rw [Binding.input_decode]
  rfl

example (pins : XlsBlock.Output) :
    encodeOutput (Binding.output pins) = { chosen := pins.chosen, freed := pins.freed } := by
  rw [Binding.encode_output]
  xls_kernel_rfl
