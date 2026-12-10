// SPDX-License-Identifier: Apache-2.0

//! Return the operands of an array update instead of copying the whole array.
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
pub(super) fn project(plan: &PreparedBlock, f: &mut Fn) -> Vec<Option<Box<Write>>> {
    let ret = f.ret_node_ref.expect("prepared cycle has a return value");
    let P::Tuple(mut fields) = f.get_node(ret).payload.clone() else {
        unreachable!("prepared cycle returns a tuple");
    };
    let mut writes = Vec::new();
    for (reg, slot) in plan.register_write_samples() {
        let old = f.params[plan.inputs().len() + reg];
        if !matches!(f.get_node(old).ty, Type::Array(_)) {
            continue;
        }
        let mut projection = Projection {
            f,
            old,
            slot,
            first_data: None,
            start: fields.len(),
            extra: Vec::new(),
            // Bound expansion when multiple branches share an update chain.
            remaining: 64,
        };
        let Some(write) = projection.visit(fields[slot]) else {
            continue;
        };
        let Some(data) = projection.first_data else {
            continue;
        };
        if writes.is_empty() {
            writes.resize_with(fields.len(), || None);
        }
        writes[slot] = Some(Box::new(write));
        fields[slot] = data;
        fields.extend(projection.extra);
    }
    if !writes.is_empty() {
        f.ret_ty = Type::Tuple(
            fields
                .iter()
                .map(|&n| Box::new(f.get_node(n).ty.clone()))
                .collect(),
        );
        f.get_node_mut(ret).ty = f.ret_ty.clone();
        f.get_node_mut(ret).payload = P::Tuple(fields);
    }
    writes
}

/// Stage a single candidate locally. An unsupported branch leaves the original
/// write intact, including any checked array access.
struct Projection<'a> {
    f: &'a Fn,
    old: NodeRef,
    slot: usize,
    first_data: Option<NodeRef>,
    start: usize,
    extra: Vec<NodeRef>,
    remaining: usize,
}

impl Projection<'_> {
    fn sample(&mut self, n: NodeRef) -> usize {
        let field = self.start + self.extra.len();
        self.extra.push(n);
        field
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
                let data = if self.first_data.is_some() {
                    self.sample(*value)
                } else {
                    self.first_data = Some(*value);
                    self.slot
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
    pub(super) fn commit(&self, mem: &mut NativeValueStorage, samples: &Samples<'_>) {
        match self {
            Self::Hold => { /* The register already contains its old value. */ }
            Self::Replace(image) => mem.words.copy_from_slice(&image.words),
            Self::Select { selector, arms } => {
                arms[samples.scalar(*selector) as usize].commit(mem, samples);
            }
            Self::Update {
                base,
                indices,
                data,
            } => {
                base.commit(mem, samples);
                let mut offset = 0;
                for index in indices {
                    let i = samples.scalar(index.field);
                    if i >= index.count as u64 {
                        return;
                    }
                    offset = offset * index.count + i as usize;
                }
                samples.copy_to(*data, mem, offset);
            }
        }
    }
}
