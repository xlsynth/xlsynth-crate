-- SPDX-License-Identifier: Apache-2.0

open Interface

-- The DSLX packet and the BX work item have identical layouts and member names.
example (i : Input) : XLS.tx.Work := i.job
example (i : Input) : XLS.tx.Request := i.remote
example (i : Input) : XLS.protocol.Packet := i.remote
example (o : Output) : XLS.tx.Batch := o.batch
-- BX retains the Boolean annotation. The imported DSLX field has only a bit width.
example (i : Input) : Bool := i.job.mark
example (i : Input) : BitVec 1 := i.remote.mark
example (i : Input) : BitVec 1 := i.delta
example (i : Input) : Output :=
  { packet := { i.remote with phase := .DONE },
    batch := (i.job, #v[i.job, { phase := .WAIT, mark := i.job.mark }]) }
#check_failure fun (i : Input) => (show XLS.tx.Work from i.remote)
#check_failure fun (i : Input) => (show XLS.tx.Status from i.remote.phase)
#check_failure fun (i : Input) => (show BitVec 2 from i.remote.phase)

-- Lean also generates State.rec and State.casesOn. The source spellings
-- must still work in both expressions and patterns.
def isRec (state : XLS.tx.State) : Bool :=
  match state with
  | .rec => true
  | .casesOn => false
  | .«xls:unnamed» .. => false

example : isRec .rec = true := rfl
example : isRec .FINISHED = false := rfl
example : isRec (XlsCodec.State.decode 3) = false := rfl

-- Signed values retain their entire bit pattern, even with multiple names.
example (i : Input) : (encodeInput { i with wide := .NEG }).wide = -1 := rfl
example (i : Input) : ({ i with wide := .NEG } : Input) = { i with wide := .ALSO_NEG } := rfl
example (i : Raw.Input) : (encodeInput (decodeInput i)).empty = i.empty := by simp

example (i : Input) : decodeInput (encodeInput i) = i := by simp
example (i : Raw.Input) : encodeInput (decodeInput i) = i := by simp
example (o : Output) : decodeOutput (encodeOutput o) = o := by simp
example (o : Raw.Output) : encodeOutput (decodeOutput o) = o := by simp

-- A two-bit pin admits two additional values beyond WAIT and DONE.
example : XlsCodec.Status.decode 0 = .WAIT := rfl
example : XlsCodec.Status.decode 2 = .DONE := rfl
example (s : XLS.tx.Status) : XlsCodec.Status.decode (XlsCodec.Status.encode s) = s :=
  XlsCodec.Status.decode_encode s
example (b : BitVec 2) : XlsCodec.Status.encode (XlsCodec.Status.decode b) = b :=
  XlsCodec.Status.encode_decode b
example : XlsCodec.Status.decode 1 ≠ XlsCodec.Status.decode 3 := by
  intro h
  have impossible := congrArg XlsCodec.Status.encode h
  rw [XlsCodec.Status.encode_decode, XlsCodec.Status.encode_decode] at impossible
  exact (by decide : (1 : BitVec 2) ≠ 3) impossible
