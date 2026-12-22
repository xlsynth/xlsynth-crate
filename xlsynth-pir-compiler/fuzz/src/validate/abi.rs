// SPDX-License-Identifier: Apache-2.0

//! Connects PIR parameters and results to the memory accessed by CLIF.
//! The expected C layout comes from the PIR signature, so an incorrect
//! offset in the lowering cannot redefine which bytes the proof observes.

use std::alloc::Layout;
use std::collections::BTreeMap;
use std::ops::Range;

use cranelift_codegen::ir::{
    AbiParam, ExtFuncData, ExternalName, Function, LibCall, Signature, types,
};
use cranelift_codegen::isa::CallConv;
use xlsynth_pir::ir::Type;
use xlsynth_prover::solver::Solver;

use super::Finding::{Failure, Unsupported};
use super::{Bv, Finding, Smt};

/// SSA values distinguish scalar bits from each kind of ABI pointer.
pub(super) enum Value {
    Bits(Bv),
    Table,
    Columns,
    ReadOnly(Bv, i64),
    Scratch(i64),
    Output(i64),
    Selected(usize, i64),
    Inaccessible,
}

use Value::{Bits, Columns, Inaccessible, Output, ReadOnly, Scratch, Selected, Table};

/// A choice of buffer addresses. Indices preserve sharing between nested
/// selects, and the bytes they refer to are read only at the load.
struct Selection {
    condition: Bv,
    when_true: Value,
    when_false: Value,
}

fn bounds() -> Finding {
    Failure("ABI access out of bounds".into())
}

/// Checks the common host pointer representation and calling convention.
fn check_host(sig: &Signature) -> Result<(), Finding> {
    if !cfg!(all(target_endian = "little", target_pointer_width = "64")) {
        return Err(Unsupported("expected a little-endian 64-bit host".into()));
    }
    // CLIF exposes the pointers in declaration order before machine
    // register assignment. Both ABIs use the same scalar carrier layout.
    let expected = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        CallConv::AppleAarch64
    } else {
        CallConv::SystemV
    };
    if sig.call_conv != expected {
        return Err(Unsupported(format!(
            "expected {expected} calling convention, got {}",
            sig.call_conv
        )));
    }
    Ok(())
}

/// Only the built-in memmove with the native pointer signature is modeled.
pub(super) fn is_memmove(f: &Function, ext: &ExtFuncData) -> bool {
    let sig = &f.dfg.signatures[ext.signature];
    let word = AbiParam::new(types::I64);
    ext.name == ExternalName::LibCall(LibCall::Memmove)
        && !ext.patchable
        && sig.call_conv == f.signature.call_conv
        && sig.params == [word; 3]
        && sig.returns == [word]
}

/// A bit-sliced kernel receives pointers to input and output columns.
pub(super) fn column_entry(sig: &Signature) -> Result<[Value; 2], Finding> {
    check_host(sig)?;
    if sig.params != [AbiParam::new(types::I64); 2] || !sig.returns.is_empty() {
        return Err(Failure("incorrect kernel signature".into()));
    }
    Ok([Columns, Output(0)])
}

/// Entry arguments in declaration order. The execution context is inaccessible.
pub(super) fn entry(sig: &Signature) -> Result<[Value; 4], Finding> {
    check_host(sig)?;
    if sig.params != [AbiParam::new(types::I64); 4] || sig.returns != [AbiParam::new(types::I32)] {
        return Err(Failure("incorrect CLIF signature".into()));
    }
    Ok([Table, Output(0), Scratch(0), Inaccessible])
}

impl Value {
    /// Preserves the buffer identity under constant byte displacements.
    pub fn displaced(&self, delta: i64) -> Result<Self, Finding> {
        match self {
            ReadOnly(v, base) => Ok(ReadOnly(
                v.clone(),
                base.checked_add(delta).ok_or_else(bounds)?,
            )),
            Scratch(base) => Ok(Scratch(base.checked_add(delta).ok_or_else(bounds)?)),
            Output(base) => Ok(Output(base.checked_add(delta).ok_or_else(bounds)?)),
            Selected(id, base) => Ok(Selected(*id, base.checked_add(delta).ok_or_else(bounds)?)),
            _ => Err(Unsupported("pointer arithmetic".into())),
        }
    }
}

/// Native integer carrier size in bytes, including padding in the last limb.
pub(super) fn size(width: usize) -> usize {
    if width > 64 {
        width.div_ceil(64) * 8
    } else {
        width.div_ceil(8).next_power_of_two()
    }
}

fn read(s: &mut Smt, bytes: &[Bv]) -> Bv {
    s.concat_many(bytes.iter().rev().collect())
}

/// Symbolic storage with a C layout derived independently from the PIR
/// signature.
pub(super) struct Memory {
    inputs: Vec<Bv>,
    literals: BTreeMap<u32, Bv>,
    output: Vec<Bv>,
    scratch_region: Range<usize>,
    scratch: BTreeMap<usize, Bv>,
    selections: Vec<Selection>,
    fields: Vec<(usize, Range<usize>)>,
    pub initial: Bv,
}

impl Memory {
    /// Zero-extend inputs. Output bytes, including C struct gaps, start
    /// arbitrary.
    pub fn new(s: &mut Smt, args: &[Bv], ty: &Type) -> Result<Self, Finding> {
        let inputs = args
            .iter()
            .map(|v| s.zero_extend_to(v, 8 * size(v.get_width())))
            .collect();
        let types: Vec<&Type> = match ty {
            Type::Tuple(ts) => ts.iter().map(|t| t.as_ref()).collect(),
            ty => vec![ty],
        };
        let mut fields = vec![];
        let mut layout = Layout::new::<()>();
        for ty in types {
            let Type::Bits(width @ 1..) = *ty else {
                return Err(Unsupported(format!("ABI field {ty}")));
            };
            let n = size(width);
            let carrier = Layout::from_size_align(n, n.min(8)).map_err(|_| bounds())?;
            let (next, offset) = layout.extend(carrier).map_err(|_| bounds())?;
            layout = next;
            fields.push((width, offset..offset + n));
        }
        let n = layout.pad_to_align().size();
        Self::allocate(s, inputs, n, fields)
    }

    /// Binds one word per input bit and pads the output to complete tiles.
    pub fn columns(s: &mut Smt, input: Vec<Bv>, output_width: usize) -> Result<Self, Finding> {
        let n = output_width
            .div_ceil(64)
            .checked_mul(64 * 8)
            .ok_or_else(bounds)?;
        Self::allocate(s, input, n, vec![])
    }

    /// Reads all output columns, including padding in the last tile.
    pub fn output_columns(&self, s: &mut Smt) -> Vec<Bv> {
        self.output
            .as_chunks::<8>()
            .0
            .iter()
            .map(|bytes| read(s, bytes))
            .collect()
    }

    /// Output is arbitrary before the first store, including padding.
    fn allocate(
        s: &mut Smt,
        inputs: Vec<Bv>,
        n: usize,
        fields: Vec<(usize, Range<usize>)>,
    ) -> Result<Self, Finding> {
        if n == 0 {
            return Err(Unsupported("empty result".into()));
        }
        let initial = s.declare_fresh("output_before", n.checked_mul(8).ok_or_else(bounds)?)?;
        let output = (0..n).map(|i| s.slice(&initial, i * 8, 8)).collect();
        Ok(Self {
            inputs,
            literals: BTreeMap::new(),
            output,
            scratch_region: 0..0,
            scratch: BTreeMap::new(),
            selections: vec![],
            fields,
            initial,
        })
    }

    /// Model the emitted bytes independently of the expected PIR values.
    pub fn with_literals(mut self, s: &mut Smt, literals: &BTreeMap<u32, Box<[u8]>>) -> Self {
        for (&id, bytes) in literals {
            let bytes: Vec<_> = bytes.iter().map(|&b| s.numerical(8, b.into())).collect();
            self.literals.insert(id, read(s, &bytes));
        }
        self
    }

    /// Read-only data symbols have the same access rules as input buffers.
    pub fn literal_address(&self, id: u32, offset: i64) -> Result<Value, Finding> {
        let contents = self
            .literals
            .get(&id)
            .ok_or_else(|| Failure(format!("missing literal data for symbol {id}")))?;
        Ok(ReadOnly(contents.clone(), offset))
    }

    /// Allows scratch accesses only to this callee's private byte interval,
    /// relative to the scratch pointer passed by its caller.
    pub fn with_scratch(mut self, region: Range<usize>) -> Result<Self, Finding> {
        if region.start > region.end {
            return Err(bounds());
        }
        self.scratch_region = region;
        self.scratch.clear();
        Ok(self)
    }

    /// Rejects overlaps with caller-owned storage, including input pointers.
    fn scratch_range(&self, base: i64, off: i32, width: usize) -> Result<Range<usize>, Finding> {
        let bytes = range(base, off, width)?;
        if bytes.start < self.scratch_region.start || bytes.end > self.scratch_region.end {
            return Err(bounds());
        }
        Ok(bytes)
    }

    /// Only displaceable buffer addresses can be selected for later reads.
    pub fn select_address(
        &mut self,
        condition: Bv,
        x: &Value,
        y: &Value,
    ) -> Result<Value, Finding> {
        let id = self.selections.len();
        self.selections.push(Selection {
            condition,
            when_true: x.displaced(0)?,
            when_false: y.displaced(0)?,
        });
        Ok(Selected(id, 0))
    }

    /// Loads a whole table entry or an in-bounds range of bytes from a buffer.
    pub fn load(
        &self,
        s: &mut Smt,
        addr: &Value,
        off: i32,
        width: usize,
    ) -> Result<Value, Finding> {
        match addr {
            Table | Columns if width == 64 && off >= 0 && off % 8 == 0 => self
                .inputs
                .get(off as usize / 8)
                .cloned()
                .map(|v| {
                    if matches!(addr, Table) {
                        ReadOnly(v, 0)
                    } else {
                        Bits(v)
                    }
                })
                .ok_or_else(bounds),
            _ => self
                .load_buffer(s, addr, off, width, &mut BTreeMap::new())
                .map(Bits),
        }
    }

    /// Checks both alternatives. Memoization lasts for this load only, so
    /// intervening writes to a selected scratch or output buffer stay visible.
    fn load_buffer(
        &self,
        s: &mut Smt,
        addr: &Value,
        off: i32,
        width: usize,
        reads: &mut BTreeMap<(usize, i64), Bv>,
    ) -> Result<Bv, Finding> {
        match addr {
            Selected(id, base) => {
                let key = (*id, *base);
                if let Some(v) = reads.get(&key) {
                    return Ok(v.clone());
                }
                let choice = &self.selections[*id];
                let a = choice.when_true.displaced(*base)?;
                let b = choice.when_false.displaced(*base)?;
                let x = self.load_buffer(s, &a, off, width, reads)?;
                let y = self.load_buffer(s, &b, off, width, reads)?;
                let v = s.ite(&choice.condition, &x, &y);
                reads.insert(key, v.clone());
                Ok(v)
            }
            ReadOnly(v, base) => {
                let bytes = range(*base, off, width)?;
                if bytes.end > v.get_width() / 8 {
                    return Err(bounds());
                }
                if width == v.get_width() {
                    return Ok(v.clone());
                }
                // Even small constants can be aggregates. A three-byte tuple
                // is copied with an i16 load followed by an i8 load.
                Ok(s.slice(v, bytes.start * 8, width))
            }
            Scratch(base) => {
                let bytes = self
                    .scratch_range(*base, off, width)?
                    .rev()
                    .map(|i| {
                        self.scratch
                            .get(&i)
                            .ok_or_else(|| Failure("uninitialized scratch load".into()))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(s.concat_many(bytes))
            }
            Output(base) => {
                let bytes = self
                    .output
                    .get(range(*base, off, width)?)
                    .ok_or_else(bounds)?;
                Ok(read(s, bytes))
            }
            _ => Err(Unsupported("unmodeled ABI load".into())),
        }
    }

    /// Stores the low byte at the lowest address.
    pub fn store(&mut self, s: &mut Smt, addr: &Value, off: i32, v: &Bv) -> Result<(), Finding> {
        if matches!(addr, Selected(..)) {
            return Err(Unsupported("store through a selected address".into()));
        }
        if let Scratch(base) = addr {
            for (i, offset) in self.scratch_range(*base, off, v.get_width())?.enumerate() {
                self.scratch.insert(offset, s.slice(v, i * 8, 8));
            }
            return Ok(());
        }
        let Output(base) = addr else {
            return Err(Failure("store outside output or scratch".into()));
        };
        let dest = range(*base, off, v.get_width())?;
        let bytes = self.output.get_mut(dest).ok_or_else(bounds)?;
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = s.slice(v, i * 8, 8);
        }
        Ok(())
    }

    /// Compare full carriers, excluding C alignment gaps. The PIR encoding
    /// packs the first field into the most significant bits.
    pub fn observations(&self, s: &mut Smt, result: &Bv) -> Vec<(Bv, Bv)> {
        let mut remaining = result.get_width();
        let mut pairs = vec![];
        for (width, range) in &self.fields {
            remaining -= width;
            let field = s.slice(result, remaining, *width);
            let expected = s.zero_extend_to(&field, 8 * range.len());
            let actual = read(s, &self.output[range.clone()]);
            pairs.push((expected, actual));
        }
        assert_eq!(remaining, 0);
        pairs
    }
}

fn range(base: i64, off: i32, width: usize) -> Result<Range<usize>, Finding> {
    if width == 0 || !width.is_multiple_of(8) {
        return Err(Unsupported("ABI access must cover whole bytes".into()));
    }
    let start = base.checked_add(off.into()).ok_or_else(bounds)?;
    let start = usize::try_from(start).map_err(|_| bounds())?;
    Ok(start..start.checked_add(width / 8).ok_or_else(bounds)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validate::{mismatch, solver};

    #[test]
    fn selected_addresses_read_current_memory_and_check_both_buffers() {
        let mut s = solver().unwrap();
        let c = s.declare_fresh("c", 1).unwrap();
        let mut mem = Memory::new(&mut s, &[], &Type::Bits(16))
            .unwrap()
            .with_scratch(0..2)
            .unwrap();
        let addr = mem
            .select_address(c.clone(), &Output(0), &Scratch(0))
            .unwrap()
            .displaced(1)
            .unwrap();
        // Scratch remains uninitialized until after the pointer select.
        assert!(mem.load(&mut s, &addr, 0, 8).is_err());
        let byte = s.numerical(8, 42);
        assert!(mem.store(&mut s, &addr, 0, &byte).is_err());
        mem.store(&mut s, &Scratch(0), 1, &byte).unwrap();
        let Bits(actual) = mem.load(&mut s, &addr, 0, 8).unwrap() else {
            panic!("expected a byte");
        };
        let before = s.slice(&mem.initial, 8, 8);
        let expected = s.ite(&c, &before, &byte);
        let differs = s.ne(&expected, &actual);
        assert!(!mismatch(&mut s, &differs).unwrap());
    }

    #[test]
    fn literal_access_requires_a_defined_symbol_and_in_bounds_read() {
        let mut s = solver().unwrap();
        let literals = BTreeMap::from([(3, Box::<[u8]>::from([0; 16]))]);
        let mut mem = Memory::new(&mut s, &[], &Type::Bits(8))
            .unwrap()
            .with_literals(&mut s, &literals);
        assert!(mem.literal_address(4, 0).is_err());
        let addr = mem.literal_address(3, 8).unwrap();
        assert!(mem.load(&mut s, &addr, 0, 64).is_ok());
        assert!(mem.load(&mut s, &addr, 1, 64).is_err());
        let word = s.numerical(64, 42);
        assert!(mem.store(&mut s, &addr, 0, &word).is_err());
    }

    #[test]
    fn scratch_access_requires_private_initialized_bytes() {
        let mut s = solver().unwrap();
        let word = s.numerical(64, 42);
        let mut mem = Memory::new(&mut s, &[], &Type::Bits(8)).unwrap();
        assert!(mem.store(&mut s, &Scratch(0), 0, &word).is_err());

        let mut mem = mem.with_scratch(8..24).unwrap();
        let addr = Scratch(8);
        assert!(mem.store(&mut s, &addr, -1, &word).is_err());
        assert!(mem.store(&mut s, &addr, 9, &word).is_err());
        mem.store(&mut s, &addr, 0, &word).unwrap();
        assert!(mem.load(&mut s, &addr, 0, 64).is_ok());
        // This load is in bounds but includes an unwritten final byte.
        assert!(mem.load(&mut s, &addr, 1, 64).is_err());
    }
}
