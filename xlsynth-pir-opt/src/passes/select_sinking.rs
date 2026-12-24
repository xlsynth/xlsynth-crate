// SPDX-License-Identifier: Apache-2.0

//! Sink selects through scalar operations and tuple projections. The two
//! planners share the representation of a select and how its arms are
//! rebuilt. One-hot selects can combine arms, so they are excluded.

mod scalar;
#[cfg(test)]
mod tests;
mod tuple;

pub(super) use scalar::sink_scalar_operations;
pub(super) use tuple::sink_tuple_projections;

use xlsynth_pir::ir::{NodePayload as P, NodeRef};

/// Two selects with the same shape always choose the same arm.
#[derive(Clone, Copy, PartialEq, Eq)]
struct SelectShape {
    selector: NodeRef,
    priority: bool,
    count: usize,
    has_default: bool,
}

/// A nonempty select borrowed from the graph during planning or rewriting.
#[derive(Clone, Copy)]
struct Select<'a> {
    shape: SelectShape,
    cases: &'a [NodeRef],
    default: Option<NodeRef>,
}

impl<'a> Select<'a> {
    fn match_payload(payload: &'a P) -> Option<Self> {
        let (selector, cases, default, priority) = match payload {
            P::Sel {
                selector,
                cases,
                default,
            } => (*selector, cases, *default, false),
            P::PrioritySel {
                selector,
                cases,
                default: Some(d),
            } => (*selector, cases, Some(*d), true),
            _ => return None,
        };
        if cases.is_empty() {
            return None;
        }
        Some(Self {
            shape: SelectShape {
                selector,
                priority,
                count: cases.len(),
                has_default: default.is_some(),
            },
            cases,
            default,
        })
    }

    /// Visit cases in order, followed by the default when present.
    fn arms(self) -> impl Iterator<Item = NodeRef> + Clone + 'a {
        self.cases.iter().copied().chain(self.default)
    }

    fn get_arm(self, index: usize) -> NodeRef {
        self.cases
            .get(index)
            .copied()
            .or(self.default)
            .expect("matching select arms")
    }
}

impl SelectShape {
    fn arm_count(self) -> usize {
        self.count + usize::from(self.has_default)
    }

    /// Collapse identical arms before allocating any new nodes. Scalar
    /// folding supplies payloads, while tuple projections supply node refs.
    fn rebuild<T: PartialEq>(
        self,
        mut arms: Vec<T>,
        single: impl FnOnce(T) -> P,
        emit: impl FnMut(T) -> NodeRef,
    ) -> P {
        debug_assert_eq!(arms.len(), self.arm_count());
        if arms.iter().all(|arm| arm == &arms[0]) {
            return single(arms.pop().expect("nonempty select"));
        }
        let mut cases: Vec<_> = arms.into_iter().map(emit).collect();
        let default = if self.has_default { cases.pop() } else { None };
        let selector = self.selector;
        if self.priority {
            P::PrioritySel {
                selector,
                cases,
                default,
            }
        } else {
            P::Sel {
                selector,
                cases,
                default,
            }
        }
    }
}
