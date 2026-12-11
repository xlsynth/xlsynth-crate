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
    Input(Bv, i64),
    Scratch(i64),
    Output(i64),
    Inaccessible,
}

use Value::{Bits, Columns, Inaccessible, Input, Output, Scratch, Table};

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
            Input(v, base) => Ok(Input(
                v.clone(),
                base.checked_add(delta).ok_or_else(bounds)?,
            )),
            Scratch(base) => Ok(Scratch(base.checked_add(delta).ok_or_else(bounds)?)),
            Output(base) => Ok(Output(base.checked_add(delta).ok_or_else(bounds)?)),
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
    output: Vec<Bv>,
    scratch_region: Range<usize>,
    scratch: BTreeMap<usize, Bv>,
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
            output,
            scratch_region: 0..0,
            scratch: BTreeMap::new(),
            fields,
            initial,
        })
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

    /// Loads a whole table entry, a scalar carrier, or bytes within a buffer.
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
                        Input(v, 0)
                    } else {
                        Bits(v)
                    }
                })
                .ok_or_else(bounds),
            Input(v, base) => {
                let bytes = range(*base, off, width)?;
                if bytes.end > v.get_width() / 8 {
                    return Err(bounds());
                }
                if width == v.get_width() {
                    return Ok(Bits(v.clone()));
                }
                if v.get_width() <= 64 {
                    return Err(Unsupported("partial scalar ABI load".into()));
                }
                Ok(Bits(s.slice(v, bytes.start * 8, width)))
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
                Ok(Bits(s.concat_many(bytes)))
            }
            Output(base) => {
                let bytes = self
                    .output
                    .get(range(*base, off, width)?)
                    .ok_or_else(bounds)?;
                Ok(Bits(read(s, bytes)))
            }
            _ => Err(Unsupported("unmodeled ABI load".into())),
        }
    }

    /// Stores the low byte at the lowest address.
    pub fn store(&mut self, s: &mut Smt, addr: &Value, off: i32, v: &Bv) -> Result<(), Finding> {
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
    use crate::validate::solver;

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
