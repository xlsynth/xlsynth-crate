-- SPDX-License-Identifier: Apache-2.0

import Std

/-! Operations shared by generated Lean models, including block runs, bit packing and array bounds.
The array lemmas relate the raw model's index and update operations to the vector operations
used in readable block equations. -/

namespace XlsynthLean.IR

/-- State after `t` edges. Cycle `t` observes this state together with `xs t`. -/
def run (step : σ → ι → σ) (initial : σ) (xs : Nat → ι) : Nat → σ
  | 0 => initial
  | t + 1 => step (run step initial xs t) (xs t)

/-- If a state projection respects one edge, it respects every finite run.
The projected input may depend on the entire pre-edge state, including feedback. -/
theorem run_project (step : σ → ι → σ) (childStep : τ → κ → τ)
    (project : σ → τ) (input : σ → ι → κ)
    (edge : ∀ q x, project (step q x) = childStep (project q) (input q x))
    (initial : σ) (xs : Nat → ι) (t : Nat) :
    project (run step initial xs t) =
      run childStep (project initial) (fun n => input (run step initial xs n) (xs n)) t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    exact (edge (run step initial xs t) (xs t)).trans
      (congrArg (fun q => childStep q (input (run step initial xs t) (xs t))) ih)

/-- A group of local computations in one exported function. The input and
output carry exactly the wires needed by later groups. Projecting the function
inside a composition exposes its body to simplification under the input binder. -/
structure Segment (α β : Type) where
  run : α → β

/-- A short expression shared by several groups in a word calculation.
    This type marks it for inspection without unfolding calls to XLS functions. -/
abbrev WordRun (w : Nat) := BitVec w → BitVec w → BitVec w

/-- Compose adjacent groups. Each child has its own input binder, so rewriting
can simplify both bodies without substituting intermediate wire values. -/
def joinAt {α β γ : Type} (x : α) (parts : (α → β) × (β → γ)) : γ :=
  parts.2 (parts.1 x)

/-- The LSB-first bit layout used at the evaluator boundary and by aggregate one-hot select. -/
class Packed (α : Type) where
  width : Nat
  pack : α → Nat
  unpack : Nat → α

instance : Packed (BitVec w) where
  width := w
  pack := BitVec.toNat
  unpack := BitVec.ofNat w

instance : Packed Unit where
  width := 0
  pack _ := 0
  unpack _ := ()

-- Keep the compiler from expanding the pack/unpack call chain for nested products.
@[noinline, nospecialize] private def packProd (a : Packed α) (b : Packed β) (x : α × β) : Nat :=
  (a.pack x.1 <<< b.width) ||| b.pack x.2

@[noinline, nospecialize] private def unpackProd (a : Packed α) (b : Packed β) (x : Nat) : α × β :=
  (a.unpack (x >>> b.width), b.unpack x)

-- The last tuple field and the first array element occupy the low bits.
instance [a : Packed α] [b : Packed β] : Packed (α × β) where
  width := a.width + b.width
  pack := packProd a b
  unpack := unpackProd a b

/-- Halve the array `depth` times so only the top few shifts approach
    the full result width. This performs `2 ^ depth` leaf folds, even
    on an empty array. Use `Packed.pack` on vectors to choose the depth
    from the element count. Lower indices occupy the low bits. -/
def packArray (width : Nat) (pack : α → Nat) : (depth : Nat) → Array α → Nat
  | 0, xs => xs.foldr (fun x acc => (acc <<< width) ||| pack x) 0
  | depth + 1, xs =>
    let lo := xs.extract 0 (xs.size / 2)
    let hi := xs.extract (xs.size / 2) xs.size
    (packArray width pack depth hi <<< (lo.size * width)) ||| packArray width pack depth lo

instance [a : Packed α] : Packed (Vector α n) where
  width := n * a.width
  -- Splitting short vectors costs more than it saves. Start at 256
  -- elements and halve larger ranges into leaves of 128 to 256 elements.
  pack xs := packArray a.width a.pack (n / 128).log2 xs.toArray
  unpack x := Vector.ofFn fun i => a.unpack (x >>> (i.val * a.width))

/-- Signed XLS division saturates according to the dividend when dividing by zero. -/
def sdiv (x y : BitVec w) : BitVec w :=
  if y == 0 then (if x.msb then BitVec.intMin w else BitVec.intMax w) else x.sdiv y

/-- XLS updates only bits inside the destination, even with an arbitrarily wide start. -/
def bitSliceUpdate (x : BitVec w) (start : BitVec i) (v : BitVec k) : BitVec w :=
  if start.toNat ≥ w then x else
    let mask := ((BitVec.allOnes k).setWidth w) <<< start.toNat
    (x &&& ~~~mask) ||| ((v.setWidth w) <<< start.toNat)

/-- Out-of-range reads clamp to the last element of the indexed dimension. -/
def arrayIndex [Inhabited α] (xs : Vector α n) (i : Nat) : α :=
  xs.getD (min i (n - 1)) default

/-- A slice that crosses the end repeats its last element. -/
def arraySlice [Inhabited α] (k : Nat) (xs : Vector α n) (start : Nat) : Vector α k :=
  Vector.ofFn fun i => arrayIndex xs (start + i.val)

/-- Applies a (possibly nested) update only when this dimension is in bounds. -/
def arrayModify (xs : Vector α n) (i : Nat) (f : α → α) : Vector α n :=
  if h : i < n then xs.set i (f xs[i]) else xs

/-- The zero input selects an extra, highest output bit. -/
def oneHot (lsbPriority : Bool) (x : BitVec w) : BitVec (w + 1) :=
  if x == 0 then BitVec.twoPow _ w
  else if lsbPriority then (x &&& -x).setWidth _
  else BitVec.twoPow _ (w - 1 - x.clz.toNat)

/-- Multi-hot input encodes the bitwise OR of every selected index. -/
def encode (outWidth : Nat) (x : BitVec w) : BitVec outWidth :=
  (List.range w).foldl (fun acc i =>
    acc ||| (if x.getLsbD i then BitVec.ofNat outWidth i else 0)) 0

/-- Case zero wins whenever selector bit zero is set. -/
def prioritySel (s : BitVec w) (cases : Array α) (fallback : α) : α :=
  cases.getD (if s == 0 then cases.size else s.ctz.toNat) fallback

/-- All selected case values contribute, including for arrays and tuples. -/
def oneHotSel [p : Packed α] (s : BitVec w) (cases : Array α) : α :=
  p.unpack (cases.toList.zipIdx.foldl (fun acc (v, i) =>
    if s.getLsbD i then acc ||| p.pack v else acc) 0)

/-- On a nonempty vector, using its last element as the fallback implements an XLS read. -/
theorem arrayIndex_eq_getD_back [Inhabited α] [NeZero n] (xs : Vector α n) (i : Nat) :
    arrayIndex xs i = xs.getD i xs.back := by
  have hn := NeZero.ne n
  by_cases h : i < n
  · simp [arrayIndex, Nat.min_eq_left (by omega : i ≤ n - 1), Vector.getD, Array.getD, h]
  · simp [arrayIndex, Nat.min_eq_right (by omega : n - 1 ≤ i), Vector.getD, Array.getD,
      Vector.back_eq_getElem, h, (by omega : n - 1 < n)]

/-- A guarded vector write implements an XLS update. An out-of-range write discards the
result of applying `f` to the fallback element. -/
theorem arrayModify_eq_setIfInBounds [NeZero n] (xs : Vector α n) (i : Nat) (f : α → α) :
    arrayModify xs i f = xs.setIfInBounds i (f (xs.getD i xs.back)) := by
  by_cases h : i < n <;> simp [arrayModify, Vector.setIfInBounds, Array.setIfInBounds, Vector.getD, Array.getD, h]

end XlsynthLean.IR
