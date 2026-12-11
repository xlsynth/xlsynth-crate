// SPDX-License-Identifier: Apache-2.0

//! Connects PIR parameters and results to the memory accessed by CLIF.
//! The expected C layout comes from the PIR signature, so an incorrect
//! offset in the lowering cannot redefine which bytes the proof observes.

use std::alloc::Layout;
use std::ops::Range;

use cranelift_codegen::ir::{AbiParam, Signature, types};
use cranelift_codegen::isa::CallConv;
use xlsynth_pir::ir::Type;
use xlsynth_prover::solver::Solver;

use super::Finding::{Failure, Unsupported};
use super::{Bv, Finding, Smt};

/// SSA values distinguish scalar bits from each kind of ABI pointer.
pub(super) enum Value {
    Bits(Bv),
    Table,
    Input(Bv),
    Output(i64),
    Inaccessible,
}

use Value::{Bits, Inaccessible, Input, Output, Table};

fn bounds() -> Finding {
    Failure("ABI access out of bounds".into())
}

/// Entry arguments in declaration order. Scratch and context are inaccessible.
pub(super) fn entry(sig: &Signature) -> Result<[Value; 4], Finding> {
    if !cfg!(all(target_endian = "little", target_pointer_width = "64")) {
        return Err(Unsupported("expected a little-endian 64-bit host".into()));
    }
    // CLIF exposes the four pointers in declaration order before machine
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
    if sig.params != [AbiParam::new(types::I64); 4] || sig.returns != [AbiParam::new(types::I32)] {
        return Err(Failure("incorrect CLIF signature".into()));
    }
    Ok([Table, Output(0), Inaccessible, Inaccessible])
}

impl Value {
    /// Only the output pointer can be displaced, by a constant number of bytes.
    pub fn displaced(&self, delta: i64) -> Result<Self, Finding> {
        match self {
            Output(base) => Ok(Output(base.checked_add(delta).ok_or_else(bounds)?)),
            _ => Err(Unsupported("pointer arithmetic".into())),
        }
    }
}

/// Scalar size and alignment in bytes. The source check limits widths to
/// 1..=64.
fn size(width: usize) -> usize {
    width.div_ceil(8).next_power_of_two()
}

fn read(s: &mut Smt, bytes: &[Bv]) -> Bv {
    s.concat_many(bytes.iter().rev().collect())
}

/// Symbolic storage with a C layout derived independently from the PIR
/// signature.
pub(super) struct Memory {
    inputs: Vec<Bv>,
    output: Vec<Bv>,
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
            let Type::Bits(width @ 1..=64) = *ty else {
                return Err(Unsupported(format!("ABI field {ty}")));
            };
            let n = size(width);
            let carrier = Layout::from_size_align(n, n).unwrap();
            let (next, offset) = layout.extend(carrier).unwrap();
            layout = next;
            fields.push((width, offset..offset + n));
        }
        let n = layout.pad_to_align().size();
        if !(1..=32).contains(&n) {
            return Err(Unsupported("empty or large result".into()));
        }
        let initial = s.declare_fresh("output_before", n * 8)?;
        let output = (0..n).map(|i| s.slice(&initial, i * 8, 8)).collect();
        Ok(Self {
            inputs,
            output,
            fields,
            initial,
        })
    }

    /// Table entries and input carriers must be loaded whole.
    pub fn load(
        &self,
        s: &mut Smt,
        addr: &Value,
        off: i32,
        width: usize,
    ) -> Result<Value, Finding> {
        match addr {
            Table if width == 64 && off >= 0 && off % 8 == 0 => self
                .inputs
                .get(off as usize / 8)
                .cloned()
                .map(Input)
                .ok_or_else(bounds),
            Input(v) if off == 0 && width == v.get_width() => Ok(Bits(v.clone())),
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
        let Output(base) = addr else {
            return Err(Failure("store outside output".into()));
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
    let start = base.checked_add(off.into()).ok_or_else(bounds)?;
    let start = usize::try_from(start).map_err(|_| bounds())?;
    Ok(start..start.checked_add(width / 8).ok_or_else(bounds)?)
}
