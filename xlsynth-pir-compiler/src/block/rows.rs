// SPDX-License-Identifier: Apache-2.0
//! Sample array write operands and apply them only after a successful edge.
use xlsynth_pir::block_eval::PreparedBlock;
use xlsynth_pir::ir::{Fn, NodePayload as P, NodeRef, Type, Unop};

use crate::{NativeTupleFieldLayout, NativeValueLayout, NativeValueStorage};

/// A private result field selects one update tree. Every leaf reads old state,
/// replaces the array, or applies a write to the result of a preceding write.
pub(super) enum Write {
    Hold,
    Replace(NativeValueStorage),
    Select {
        selector: usize,
        arms: Box<[Write; 2]>,
    },
    Update {
        base: Box<Write>,
        indices: Vec<Index>,
        data: usize,
    },
}

/// Field index and extent for a single dimension of a nested array.
pub(super) struct Index {
    field: usize,
    count: usize,
}

/// Capture the old value and every index/data/enable dependency explicitly.
/// Bound expansion of shared update expressions independently of array size.
struct Projection<'a> {
    f: &'a Fn,
    old: NodeRef,
    fields: &'a mut Vec<NodeRef>,
    first: Option<usize>,
    remaining: usize,
    updates: usize,
}

impl Projection<'_> {
    fn sample(&mut self, n: NodeRef) -> usize {
        // Reuse the private data slot before appending extra operands so the
        // original selector, event and output field numbers remain valid.
        if let Some(i) = self.first.take() {
            self.fields[i] = n;
            return i;
        }
        let i = self.fields.len();
        self.fields.push(n);
        i
    }

    /// A disconnected base or a checked update keeps the complete original
    /// write.
    fn visit(&mut self, n: NodeRef) -> Option<Write> {
        self.remaining = self.remaining.checked_sub(1)?;
        if n == self.old {
            return Some(Write::Hold);
        }
        let node = self.f.get_node(n);
        Some(match &node.payload {
            P::Unop(Unop::Identity, arg) => return self.visit(*arg),
            P::Literal(v) => {
                let layout = NativeValueLayout::from_type(&node.ty).ok()?;
                Write::Replace(NativeValueStorage::from_ir_value(&layout, v).ok()?)
            }
            P::Sel {
                selector,
                cases,
                default: None,
            } if cases.len() == 2 && self.f.get_node(*selector).ty == Type::Bits(1) => {
                Write::Select {
                    selector: self.sample(*selector),
                    arms: Box::new([self.visit(cases[0])?, self.visit(cases[1])?]),
                }
            }
            P::ArrayUpdate {
                array,
                value,
                indices,
                assumed_in_bounds: false,
            } if !indices.is_empty() => {
                let base = Box::new(self.visit(*array)?);
                let mut ty = &node.ty;
                let mut path = Vec::with_capacity(indices.len());
                for &idx in indices {
                    let Type::Array(a) = ty else { return None };
                    if !matches!(self.f.get_node(idx).ty, Type::Bits(1..=64)) {
                        return None;
                    }
                    path.push(Index {
                        field: self.sample(idx),
                        count: a.element_count,
                    });
                    ty = &a.element_type;
                }
                self.updates += 1;
                Write::Update {
                    base,
                    indices: path,
                    data: self.sample(*value),
                }
            }
            _ => return None,
        })
    }
}

/// Leave external outputs and the indices of every control field unchanged.
/// Only replace the private data fields of recognized register writes.
pub(super) fn project(plan: &PreparedBlock, f: &mut Fn) -> Vec<Option<Box<Write>>> {
    let Some(ret) = f.ret_node_ref else {
        return vec![];
    };
    let P::Tuple(mut fields) = f.get_node(ret).payload.clone() else {
        return vec![];
    };
    let mut writes = Vec::new();
    if !cfg!(target_endian = "little") {
        return writes;
    }
    for (reg, data) in plan.register_write_samples() {
        let old = f.params[plan.inputs().len() + reg];
        if !matches!(f.get_node(old).ty, Type::Array(_)) {
            continue;
        }
        let original = fields[data];
        let start = fields.len();
        let mut p = Projection {
            f,
            old,
            fields: &mut fields,
            first: Some(data),
            remaining: 64,
            updates: 0,
        };
        if let Some(write) = p.visit(original)
            && p.updates > 0
        {
            if writes.len() <= data {
                writes.resize_with(data + 1, || None)
            }
            writes[data] = Some(Box::new(write));
        } else {
            fields[data] = original;
            fields.truncate(start);
        }
    }
    if !writes.is_empty() {
        f.ret_ty = Type::Tuple(
            fields
                .iter()
                .map(|&n| Box::new(f.get_node(n).ty.clone()))
                .collect(),
        );
        f.nodes[ret.index].ty = f.ret_ty.clone();
        f.nodes[ret.index].payload = P::Tuple(fields);
    }
    writes
}

impl Write {
    /// The caller has finished every old-state read and checked every event
    /// and write conflict. No operation below this point can fail.
    pub fn commit(
        &self,
        mem: &mut NativeValueStorage,
        samples: &NativeValueStorage,
        fields: &[NativeTupleFieldLayout],
    ) {
        let scalar = |i: usize| {
            let field = &fields[i];
            let mut b = [0u8; 8];
            // SAFETY: All index and selector fields are at most 64 bits.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    samples.as_ptr().add(field.offset),
                    b.as_mut_ptr(),
                    field.layout.byte_count(),
                )
            };
            let layout = field.layout.as_scalar().expect("verified bit index");
            u64::from_le_bytes(b) & layout.mask()
        };
        let (data, element) = match self {
            Self::Hold => return,
            Self::Replace(image) => {
                mem.words.copy_from_slice(&image.words);
                return;
            }
            Self::Select { selector, arms } => {
                return arms[scalar(*selector) as usize].commit(mem, samples, fields);
            }
            Self::Update {
                base,
                indices,
                data,
            } => {
                base.commit(mem, samples, fields);
                let mut offset = 0;
                for index in indices {
                    let i = scalar(index.field);
                    if i >= index.count as u64 {
                        return;
                    }
                    offset = offset * index.count + i as usize;
                }
                (*data, offset)
            }
        };
        let field = &fields[data];
        let bytes = field.layout.byte_count();
        // SAFETY: The verified value layout is the indexed element layout.
        // All indices are bounded, and sample and register storage are
        // disjoint.
        unsafe {
            std::ptr::copy_nonoverlapping(
                samples.as_ptr().add(field.offset),
                mem.as_mut_ptr().add(bytes * element),
                bytes,
            )
        }
    }
}
