// SPDX-License-Identifier: Apache-2.0

//! Select operations for native code generation without changing PIR. A
//! fused operation occupies the node ID of its result. Its inputs are
//! ancestors of that result, so PIR order is still a valid initial order.

use xlsynth_pir::ir::{self, Binop, Node, NodePayload, NodeRef, Type, Unop};
use xlsynth_pir::ir_utils::{is_observable_effect_root, operands};

use crate::conditional_updates::{ConditionalUpdate, update_operands};
use crate::{Body, CompilerError, NodeSchedule, block};

/// A borrowed operation at a PIR result ID. Only a fused write changes the
/// original operands. All operations preserve the result type at that ID.
#[derive(Clone, Copy)]
pub(super) enum FusedOp<'a> {
    Pir {
        node: &'a Node,
        graph: &'a ir::NodeGraph,
    },
    ConditionalUpdate(&'a ConditionalUpdate),
}

impl<'a> FusedOp<'a> {
    /// The effective write has the same storage behavior as its unguarded
    /// counterpart. Keep it private so consumers cannot lose its predicate.
    fn node(&self) -> &'a Node {
        match self {
            Self::Pir { node, .. } => node,
            Self::ConditionalUpdate(write) => &write.node,
        }
    }

    pub fn ty(&self) -> &'a Type {
        &self.node().ty
    }

    /// Include the predicate and preserve repeated uses of the same value.
    pub fn operands(&self) -> Vec<NodeRef> {
        let mut args = operands(&self.node().payload);
        if let Self::ConditionalUpdate(write) = self {
            args.push(write.predicate);
        }
        args
    }

    /// Calls are conservatively effectful until their callee is analyzed.
    pub fn is_side_effecting(&self) -> bool {
        is_observable_effect_root(&self.node().payload)
    }

    /// The callee and arguments for a direct invocation, in ABI order.
    pub fn invoke(&self) -> Option<(&'a str, &'a [NodeRef])> {
        match &self.node().payload {
            NodePayload::Invoke { to_apply, operands } => Some((to_apply, operands)),
            _ => None,
        }
    }

    pub fn callee_name(&self) -> Option<&'a str> {
        self.node().payload.callee_name()
    }

    /// A function argument or a block input port can supply an in-place buffer.
    pub fn is_parameter(&self) -> bool {
        matches!(
            self.node().payload,
            NodePayload::Param | NodePayload::InputPort { .. }
        )
    }

    /// Inputs and constants have storage supplied outside the scratch pool.
    pub fn is_input_or_literal(&self) -> bool {
        matches!(
            self.node().payload,
            NodePayload::Param
                | NodePayload::InputPort { .. }
                | NodePayload::RegisterRead { .. }
                | NodePayload::Literal(_)
        )
    }

    pub fn is_aggregate_constructor(&self) -> bool {
        matches!(
            self.node().payload,
            NodePayload::Tuple(_) | NodePayload::Array(_)
        )
    }

    /// Constructors load scalar views before their first store. A deferred
    /// read can release its backing slot for this very destination.
    pub fn reads_operand_before_writing_destination(&self, operand: NodeRef) -> bool {
        let Self::Pir { graph, .. } = self else {
            return false;
        };
        self.is_aggregate_constructor() && matches!(graph.get_node_ty(operand), Type::Bits(0..=64))
    }

    /// Operands whose storage must remain live for as long as the result.
    pub fn borrowed_operands(&self) -> Vec<NodeRef> {
        match &self.node().payload {
            NodePayload::ArrayIndex { array, indices, .. } => {
                // A deferred scalar read retains the index computation too.
                let mut args = vec![*array];
                args.extend(indices.iter().copied());
                args
            }
            NodePayload::TupleIndex { tuple, .. } => vec![*tuple],
            NodePayload::CountedFor {
                init,
                trip_count: 0,
                ..
            } => vec![*init],
            NodePayload::ArrayUpdate { value, indices, .. } if indices.is_empty() => vec![*value],
            // Scalar identities, gates and selects consume their inputs
            // immediately.
            _ if matches!(self.ty(), Type::Bits(0..=64)) => Vec::new(),
            NodePayload::Unop(Unop::Identity, arg) => vec![*arg],
            NodePayload::Binop(Binop::Gate, _, gated) => vec![*gated],
            NodePayload::Sel { cases, default, .. }
            | NodePayload::PrioritySel { cases, default, .. } => {
                let mut args = cases.clone();
                args.extend(default.iter().copied());
                args
            }
            _ => Vec::new(),
        }
    }

    /// The possible backing allocations of a view. An empty set means
    /// the result cannot be traced to writable operands alone.
    pub fn storage_sources(&self) -> Vec<NodeRef> {
        match &self.node().payload {
            // A disabled gate may also point to shared zero storage.
            NodePayload::Binop(Binop::Gate, _, _) => Vec::new(),
            // Indices affect the address but never own the storage.
            NodePayload::ArrayIndex { array, .. } => vec![*array],
            _ => self.borrowed_operands(),
        }
    }

    /// The operand this write can consume if liveness and ownership permit.
    pub fn in_place_update_operand(&self) -> Option<NodeRef> {
        update_operands(self.node()).map(|(source, _)| source)
    }

    /// Whether the operation writes its result into a destination buffer.
    /// The ABI decides storage for calls, and the planner chooses between
    /// scratch, an output buffer and an in-place update.
    pub fn needs_destination_buffer(&self) -> bool {
        let payload = &self.node().payload;
        match self.ty() {
            Type::Bits(0..=64) | Type::Token => false,
            Type::Bits(_) if self.is_input_or_literal() => false,
            Type::Bits(_) => match payload {
                NodePayload::Unop(Unop::Identity, _)
                | NodePayload::ArrayIndex { .. }
                | NodePayload::TupleIndex { .. }
                | NodePayload::Binop(Binop::Gate, _, _)
                | NodePayload::Sel { .. }
                | NodePayload::PrioritySel { .. }
                | NodePayload::Invoke { .. }
                | NodePayload::CountedFor { .. } => false,
                NodePayload::ArrayUpdate { indices, .. } => !indices.is_empty(),
                _ => true,
            },
            // Array results of invokes and maps always have a backing buffer.
            Type::Array(_)
                if matches!(
                    payload,
                    NodePayload::Invoke { .. } | NodePayload::Map { .. }
                ) =>
            {
                true
            }
            Type::Array(_) | Type::Tuple(_) => match payload {
                NodePayload::ArrayUpdate { indices, .. } => !indices.is_empty(),
                NodePayload::Array(_)
                | NodePayload::Tuple(_)
                | NodePayload::ArrayConcat(_)
                | NodePayload::ArraySlice { .. }
                | NodePayload::Binop(Binop::Umulp | Binop::Smulp, _, _)
                | NodePayload::OneHotSel { .. }
                | NodePayload::ExtNormalizeLeft { .. } => true,
                _ => false,
            },
        }
    }
}

/// Shared view of a body used from scheduling through emission. The
/// original body still supplies the signature, result stores and effects.
pub(super) struct FusedGraph<'a> {
    body: Body<'a>,
    // No per-node storage is needed until the first fusion.
    writes: Vec<Option<Box<ConditionalUpdate>>>,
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
        let mut writes = Vec::new();
        if !scalar_only {
            for (i, node) in pir.nodes.iter().enumerate() {
                if reachable[i]
                    && let Some(write) = ConditionalUpdate::find(pir, node, &shared)
                {
                    if writes.is_empty() {
                        writes.resize_with(pir.nodes.len(), || None);
                    }
                    writes[i] = Some(Box::new(write));
                }
            }
        }
        let graph = Self { body, writes };
        // Only drop absorbed intermediate values if every use disappeared.
        if graph.has_fusions() {
            reachable.fill(false);
            while let Some(n) = roots.pop() {
                if !reachable[n.index] {
                    reachable[n.index] = true;
                    roots.extend(graph.op(n).operands());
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
        !self.writes.is_empty()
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

    pub fn write_controls(&self) -> impl Iterator<Item = NodeRef> + 'a {
        self.body.write_controls()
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

    /// Borrow one operation without cloning a node or its operand list.
    pub fn op(&self, n: NodeRef) -> FusedOp<'_> {
        match self.writes.get(n.index) {
            Some(Some(write)) => FusedOp::ConditionalUpdate(write),
            _ => FusedOp::Pir {
                node: self.body.get_node(n),
                graph: &self.body,
            },
        }
    }
}
