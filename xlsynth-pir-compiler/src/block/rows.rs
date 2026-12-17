// SPDX-License-Identifier: Apache-2.0

//! Sample array write operands and commit them after the edge succeeds.

use xlsynth_pir::block_eval::PreparedBlock;
use xlsynth_pir::ir::{Fn, NodePayload as P, NodeRef, Type, Unop};

use super::prepared::Samples;
use crate::{NativeValueLayout, NativeValueStorage};

/// How to apply one register write after the cycle has sampled all reads.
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

/// Each dimension needs its own bounds check before flattening the address.
pub(super) struct Index {
    field: usize,
    count: usize,
}

/// Each write owns one result field. Reuse it for the first row's data and
/// append the remaining operands, keeping output and control indices stable.
pub(super) fn project(plan: &PreparedBlock, cycle: &mut Fn) -> Vec<Option<Box<Write>>> {
    let f = plan.function();
    let ret = f.ret_node_ref.expect("prepared cycle has a return value");
    let P::Tuple(fields) = &mut cycle.get_node_mut(ret).payload else {
        unreachable!("prepared cycle returns a tuple");
    };
    let mut writes = Vec::new();
    for (old, slot) in plan.register_write_samples() {
        if !matches!(f.get_node(old).ty, Type::Array(_)) {
            continue;
        }
        let original = fields[slot];
        let start = fields.len();
        let mut projection = Projection {
            f,
            old,
            fields,
            data_slot: Some(slot),
            // Bound expansion when branches share an update chain.
            remaining: 64,
        };
        let write = projection.visit(original);
        if let Some(write) = write
            && projection.data_slot.is_none()
        {
            if writes.is_empty() {
                writes.resize_with(start, || None);
            }
            writes[slot] = Some(Box::new(write));
        } else {
            // Unsupported branch or no indexed write. Keep the original result.
            fields[slot] = original;
            fields.truncate(start);
        }
    }
    if !writes.is_empty() {
        cycle.ret_ty = Type::Tuple(
            fields
                .iter()
                .map(|&n| Box::new(f.get_node_ty(n).clone()))
                .collect(),
        );
        cycle.get_node_mut(ret).ty = cycle.ret_ty.clone();
    }
    writes
}

/// Project one write, borrowing the unmodified graph for all operand lookups.
struct Projection<'a> {
    f: &'a Fn,
    old: NodeRef,
    fields: &'a mut Vec<NodeRef>,
    data_slot: Option<usize>,
    remaining: usize,
}

impl Projection<'_> {
    fn sample(&mut self, n: NodeRef) -> usize {
        let slot = self.fields.len();
        self.fields.push(n);
        slot
    }

    /// Follow the update back to this register or a constant reset image.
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
                let data = if let Some(slot) = self.data_slot.take() {
                    self.fields[slot] = *value;
                    slot
                } else {
                    self.sample(*value)
                };
                Write::Update {
                    base,
                    indices: path,
                    data,
                }
            }
            _ => return None,
        })
    }
}

impl Write {
    /// Apply the base first so later writes win and an out-of-bounds update
    /// preserves the effects of earlier writes.
    /// Return true only if the selected path leaves the array untouched.
    pub(super) fn commit(&self, mem: &mut NativeValueStorage, samples: &Samples<'_>) -> bool {
        match self {
            Self::Hold => true,
            Self::Replace(image) => {
                mem.words.copy_from_slice(&image.words);
                false
            }
            Self::Select { selector, arms } => {
                arms[samples.scalar(*selector) as usize].commit(mem, samples)
            }
            Self::Update {
                base,
                indices,
                data,
            } => {
                let held = base.commit(mem, samples);
                let mut offset = 0;
                for index in indices {
                    let i = samples.scalar(index.field);
                    if i >= index.count as u64 {
                        return held;
                    }
                    offset = offset * index.count + i as usize;
                }
                let value = samples.bytes(*data);
                let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut mem.words);
                let start = offset * value.len();
                bytes[start..start + value.len()].copy_from_slice(value);
                false
            }
        }
    }
}
