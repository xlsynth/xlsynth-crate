// SPDX-License-Identifier: Apache-2.0

//! Select operations for native code generation without changing PIR. A
//! fused operation occupies the node ID of its result. Its inputs are
//! ancestors of that result, so PIR order is still a valid initial order.

use xlsynth_pir::ir::{self, Node, NodeRef, Type};
use xlsynth_pir::ir_utils::{is_observable_effect_root, operands};

use crate::guarded_updates::{GuardedUpdate, update_operands};
use crate::{Body, CompilerError, NodeSchedule, block};

/// The operation scheduled and emitted at one PIR result. An ordinary
/// operation uses the original PIR node at the same index.
enum FusedOp {
    Pir,
    GuardedUpdate(Box<GuardedUpdate>),
}

/// An update can consume its source allocation if the schedule makes it dead.
pub(super) fn update_source(node: &Node) -> Option<NodeRef> {
    update_operands(node).map(|(source, _)| source)
}

/// Shared view of a body used from scheduling through emission. The
/// original body still supplies the signature, result stores and effects.
pub(super) struct FusedGraph<'a> {
    body: Body<'a>,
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

    pub fn name(&self) -> &str {
        &self.body.name
    }

    pub fn params(&self) -> &[NodeRef] {
        self.body.params()
    }

    pub fn return_node(&self) -> Option<NodeRef> {
        self.body.return_node()
    }

    pub fn is_ffi_function(&self) -> bool {
        self.body
            .as_function()
            .is_some_and(|f| f.ffi_proto().is_some())
    }

    /// The bit-sliced map kernel requires a function with unchanged operands.
    pub fn unfused_function(&self) -> Option<&'a ir::Fn> {
        if self.has_fusions() {
            None
        } else {
            self.body.as_function()
        }
    }

    /// Block-specific metadata for event sites and result placement.
    pub fn block(&self) -> Option<&'a block::LoweredBlock> {
        match self.body {
            Body::Block(b) => Some(b),
            Body::Function(_) => None,
        }
    }

    /// A result producer may supply several ports and register writes.
    pub fn stores(&self, n: NodeRef) -> &[block::Store] {
        self.block()
            .and_then(|b| b.stores.get(&n))
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    pub fn has_destination(&self, n: NodeRef) -> bool {
        match self.body {
            Body::Function(f) => f.ret_node_ref == Some(n),
            Body::Block(b) => b.stores.contains_key(&n),
        }
    }

    fn op(&self, n: NodeRef) -> &FusedOp {
        self.ops.get(n.index).unwrap_or(&FusedOp::Pir)
    }

    /// The operation whose result type, storage and emitter apply here.
    pub fn get_node(&self, n: NodeRef) -> &Node {
        match self.op(n) {
            FusedOp::Pir => self.body.get_node(n),
            FusedOp::GuardedUpdate(write) => &write.node,
        }
    }

    pub fn get_node_ty(&self, n: NodeRef) -> &Type {
        &self.get_node(n).ty
    }

    /// The predicate and the polarity that enables the operation, if guarded.
    pub fn guard(&self, n: NodeRef) -> Option<(NodeRef, bool)> {
        match self.op(n) {
            FusedOp::Pir => None,
            FusedOp::GuardedUpdate(write) => Some((write.predicate, write.when_true)),
        }
    }

    /// Include every dependency of the selected operation, preserving
    /// duplicates.
    pub fn operands(&self, n: NodeRef) -> Vec<NodeRef> {
        let mut args = operands(&self.get_node(n).payload);
        if let Some((predicate, _)) = self.guard(n) {
            args.push(predicate);
        }
        args
    }
}
