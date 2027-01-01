// SPDX-License-Identifier: Apache-2.0

//! Select operations for native code generation without changing PIR. A
//! fused operation occupies the node ID of its result. Its inputs are
//! ancestors of that result, so PIR order is still a valid initial order.

use xlsynth_pir::ir::{Node, NodePayload, NodeRef, Type};
use xlsynth_pir::ir_utils::{is_observable_effect_root, operands};

use crate::guarded_updates::GuardedUpdate;
use crate::{Body, CompilerError, NodeSchedule};

/// The operation scheduled and emitted at one PIR result. An ordinary
/// operation uses the original PIR node at the same index.
pub(super) enum FusedOp {
    Pir,
    GuardedUpdate(Box<GuardedUpdate>),
}

impl FusedOp {
    pub fn is_fused(&self) -> bool {
        !matches!(self, Self::Pir)
    }
}

/// Only indexed array updates and memory-backed bit slices can consume
/// their input allocation. The final schedule determines whether it is dead.
pub(super) fn update_source(node: &Node) -> Option<NodeRef> {
    match &node.payload {
        NodePayload::ArrayUpdate { array, indices, .. } if !indices.is_empty() => Some(*array),
        NodePayload::BitSliceUpdate { arg, .. } if matches!(node.ty, Type::Bits(65..)) => {
            Some(*arg)
        }
        _ => None,
    }
}

/// Shared view of a body used from scheduling through emission. The
/// original body still supplies the signature, result stores and effects.
pub(super) struct FusedGraph<'a> {
    pub body: Body<'a>,
    // Allocate the table only when a match changes the graph. The Pir
    // variant requires no extra pointer to the original node.
    ops: Vec<FusedOp>,
}

impl<'a> FusedGraph<'a> {
    /// Select operations and return the live results in initial evaluation
    /// order.
    pub fn build(
        body: Body<'a>,
        schedule: NodeSchedule,
    ) -> Result<(Self, Vec<NodeRef>), CompilerError> {
        if matches!(body, Body::Function(_)) && body.return_node().is_none() {
            return Err(CompilerError::InvalidFunction(format!(
                "function '{}' has no return node",
                body.name
            )));
        }
        let pir = &*body;
        let mut roots: Vec<_> = body.roots().collect();
        roots.extend(
            pir.nodes
                .iter()
                .enumerate()
                .filter(|(_, node)| is_observable_effect_root(&node.payload))
                .map(|(index, _)| NodeRef { index }),
        );
        let mut stack = roots.clone();
        let mut reachable = vec![false; pir.nodes.len()];
        let mut shared = vec![false; pir.nodes.len()];
        while let Some(n) = stack.pop() {
            if n.index >= pir.nodes.len() {
                return Err(CompilerError::InvalidFunction(format!(
                    "node reference {} is out of bounds",
                    n.index
                )));
            }
            if reachable[n.index] {
                shared[n.index] = true;
            } else {
                reachable[n.index] = true;
                stack.extend(operands(&pir.get_node(n).payload));
            }
        }

        // ScalarOnly preserves the original ordering of independent events.
        let scalar_only = matches!(schedule, NodeSchedule::ScalarOnly);
        let mut ops = Vec::new();
        if !scalar_only {
            for (i, node) in pir.nodes.iter().enumerate() {
                if reachable[i]
                    && let Some(write) = GuardedUpdate::find(pir, node, &shared)
                {
                    if ops.is_empty() {
                        ops.resize_with(pir.nodes.len(), || FusedOp::Pir);
                    }
                    ops[i] = FusedOp::GuardedUpdate(Box::new(write));
                }
            }
        }
        let graph = Self { body, ops };
        // Only drop absorbed intermediate values if every use disappeared.
        if graph.has_fusions() {
            reachable.fill(false);
            while let Some(n) = roots.pop() {
                if !reachable[n.index] {
                    reachable[n.index] = true;
                    roots.extend(graph.operands(n));
                }
            }
        }
        let order = if scalar_only {
            reachable
                .iter()
                .enumerate()
                .filter_map(|(index, &live)| live.then_some(NodeRef { index }))
                .collect()
        } else {
            xlsynth_pir::ir_eval::evaluation_order(pir)
                .filter(|n| reachable[n.index])
                .collect()
        };
        Ok((graph, order))
    }

    pub fn len(&self) -> usize {
        self.body.nodes.len()
    }

    pub fn has_fusions(&self) -> bool {
        !self.ops.is_empty()
    }

    pub fn op(&self, n: NodeRef) -> &FusedOp {
        self.ops.get(n.index).unwrap_or(&FusedOp::Pir)
    }

    /// The operation whose result type, storage and emitter apply here.
    pub fn get_node(&self, n: NodeRef) -> &Node {
        match self.op(n) {
            FusedOp::Pir => self.body.get_node(n),
            FusedOp::GuardedUpdate(write) => &write.node,
        }
    }

    /// Include every dependency of the selected operation, preserving
    /// duplicates.
    pub fn operands(&self, n: NodeRef) -> Vec<NodeRef> {
        match self.op(n) {
            FusedOp::Pir => operands(&self.body.get_node(n).payload),
            FusedOp::GuardedUpdate(write) => {
                let mut args = operands(&write.node.payload);
                args.push(write.predicate);
                args
            }
        }
    }
}
