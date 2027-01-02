// SPDX-License-Identifier: Apache-2.0

//! Select operations for native code generation without changing PIR.
//! A fused update occupies its result's node ID. Retained block calls use
//! IDs after the PIR nodes, one per instance in declaration order.

use std::collections::{HashMap, hash_map::Entry};
use std::sync::Arc;
use xlsynth_pir::ir::{self, Binop, Node, NodePayload, NodeRef, Type, Unop};
use xlsynth_pir::ir_utils::{is_observable_effect_root, operands};

use crate::conditional_updates::{ConditionalUpdate, update_operands};
use crate::{Body, CompilerError, block, in_place_analysis::Liveness};

/// An index in a fused graph. PIR nodes keep their indices, while synthetic
/// calls occupy additional slots that have no corresponding PIR node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct FusedOpRef {
    pub index: usize,
}

impl From<NodeRef> for FusedOpRef {
    fn from(node: NodeRef) -> Self {
        Self { index: node.index }
    }
}

/// A scheduled operation and its data dependencies. An instantiation output
/// reads its port from the result of the instance's single call.
#[derive(Clone, Copy)]
pub(super) enum FusedOp<'a> {
    Pir {
        node: &'a Node,
    },
    ConditionalUpdate(&'a ConditionalUpdate),
    BlockCall(&'a block::BlockCall),
    BlockOutput {
        node: &'a Node,
        call: FusedOpRef,
        index: usize,
    },
}

impl<'a> FusedOp<'a> {
    pub fn ty(&self) -> &'a Type {
        match *self {
            Self::Pir { node } | Self::BlockOutput { node, .. } => &node.ty,
            Self::ConditionalUpdate(write) => &write.node.ty,
            Self::BlockCall(call) => &call.ty,
        }
    }

    /// Include all data and control dependencies, preserving repeated uses.
    pub fn operands(&self) -> Vec<FusedOpRef> {
        let inputs = match *self {
            Self::Pir { node } => operands(&node.payload),
            Self::ConditionalUpdate(write) => {
                let mut args = operands(&write.node.payload);
                args.push(write.predicate);
                args
            }
            Self::BlockCall(call) => {
                return call.inputs.iter().copied().map(FusedOpRef::from).collect();
            }
            Self::BlockOutput { call, .. } => return vec![call],
        };
        inputs.into_iter().map(FusedOpRef::from).collect()
    }

    /// Calls are conservatively effectful until their callee is analyzed.
    pub fn is_side_effecting(&self) -> bool {
        match *self {
            Self::Pir { node } => is_observable_effect_root(&node.payload),
            Self::BlockCall(_) => true,
            Self::BlockOutput { .. } | Self::ConditionalUpdate(_) => false,
        }
    }

    pub fn callee_name(&self) -> Option<&'a str> {
        match *self {
            Self::Pir { node } => node.payload.callee_name(),
            Self::BlockCall(call) => Some(&call.callee),
            Self::BlockOutput { .. } | Self::ConditionalUpdate(_) => None,
        }
    }

    /// An explicit sink captures its operand now, ending that read.
    pub fn is_block_sink(self) -> bool {
        matches!(self, Self::Pir {node} if matches!(node.payload, NodePayload::OutputPort{..} | NodePayload::RegisterWrite{..}))
    }

    pub fn is_aggregate_constructor(&self) -> bool {
        let Self::Pir { node } = self else {
            return false;
        };
        matches!(node.payload, NodePayload::Tuple(_) | NodePayload::Array(_))
    }

    /// Operands whose storage must remain live for as long as the result.
    pub fn borrowed_operands(&self) -> Vec<FusedOpRef> {
        // Scalar projections are loaded into SSA at their scheduled node.
        if matches!(self.ty(), Type::Bits(0..=64)) {
            return Vec::new();
        }
        let node = match *self {
            Self::Pir { node } => node,
            Self::BlockOutput { call, .. } => return vec![call],
            Self::BlockCall(_) | Self::ConditionalUpdate(_) => return Vec::new(),
        };
        match &node.payload {
            NodePayload::ArrayIndex { array, .. } => vec![(*array).into()],
            NodePayload::TupleIndex { tuple, .. } => vec![(*tuple).into()],
            NodePayload::CountedFor {
                init,
                trip_count: 0,
                ..
            } => vec![(*init).into()],
            NodePayload::ArrayUpdate { value, indices, .. } if indices.is_empty() => {
                vec![(*value).into()]
            }
            NodePayload::Unop(Unop::Identity, arg) => vec![(*arg).into()],
            NodePayload::Binop(Binop::Gate, _, gated) => vec![(*gated).into()],
            NodePayload::Sel { cases, default, .. }
            | NodePayload::PrioritySel { cases, default, .. } => cases
                .iter()
                .chain(default)
                .copied()
                .map(FusedOpRef::from)
                .collect(),
            _ => Vec::new(),
        }
    }

    /// The possible backing allocations of a view. An empty set means
    /// the result cannot be traced to writable operands alone.
    pub fn storage_sources(&self) -> Vec<FusedOpRef> {
        // A disabled gate may also point to shared zero storage.
        if let Self::Pir { node } = self
            && matches!(node.payload, NodePayload::Binop(Binop::Gate, _, _))
        {
            Vec::new()
        } else {
            self.borrowed_operands()
        }
    }

    /// The operand this write can consume if liveness and ownership permit.
    pub fn in_place_update_operand(&self) -> Option<FusedOpRef> {
        let node = match *self {
            Self::Pir { node } => node,
            Self::ConditionalUpdate(write) => &write.node,
            Self::BlockCall(_) | Self::BlockOutput { .. } => return None,
        };
        update_operands(node).map(|(source, _)| source.into())
    }

    /// Either arm of a two-way buffer select could hold the selected value.
    /// The planner decides whether to overwrite one or just select a pointer.
    pub fn overwrite_choices(&self) -> Option<[FusedOpRef; 2]> {
        if let Self::Pir { node } = *self
            && matches!(node.ty, Type::Array(_) | Type::Bits(65..))
            && let NodePayload::Sel {
                cases,
                default: None,
                ..
            } = &node.payload
            && let [a, b] = cases.as_slice()
        {
            Some([(*a).into(), (*b).into()])
        } else {
            None
        }
    }

    /// Whether the operation writes its result into a destination buffer.
    /// The ABI decides storage for calls, and the planner chooses between
    /// scratch, an output buffer and an in-place update.
    pub fn needs_destination_buffer(&self) -> bool {
        let payload = match *self {
            Self::Pir { node } => &node.payload,
            Self::ConditionalUpdate(_) => return true,
            Self::BlockCall(_) | Self::BlockOutput { .. } => return false,
        };
        match self.ty() {
            Type::Bits(0..=64) | Type::Token => false,
            Type::Bits(_) => match payload {
                NodePayload::Param
                | NodePayload::InputPort { .. }
                | NodePayload::InstantiationOutput { .. }
                | NodePayload::RegisterRead { .. }
                | NodePayload::Literal(_)
                | NodePayload::Unop(Unop::Identity, _)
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

/// A block is scheduled before packing register banks. Keep the selected
/// operations and order together so lowering uses exactly that schedule.
pub(super) struct BlockSchedule {
    pub order: Vec<FusedOpRef>,
    writes: Arc<[Option<Box<ConditionalUpdate>>]>,
    pub liveness: Liveness,
    pub reuse: HashMap<FusedOpRef, FusedOpRef>,
}

/// Shared view of a body used from scheduling through emission. The
/// original body still supplies the signature, result stores and effects.
pub(super) struct FusedGraph<'a> {
    body: Body<'a>,
    stores: HashMap<FusedOpRef, block::Store>,
    // No per-node storage is needed until the first fusion.
    writes: Arc<[Option<Box<ConditionalUpdate>>]>,
    /// Map each register eligible for reuse to its logical next value.
    pub register_candidates: HashMap<FusedOpRef, FusedOpRef>,
}

impl<'a> FusedGraph<'a> {
    /// Select operations and return the live results in initial evaluation
    /// order.
    pub fn build(body: Body<'a>) -> Result<(Self, Vec<FusedOpRef>), CompilerError> {
        if matches!(body, Body::Function(_)) && body.return_node().is_none() {
            return Err(CompilerError::InvalidFunction(format!(
                "function '{}' has no return node",
                body.name
            )));
        }
        // Trace the unfused operations first. The use counts must include
        // retained calls, even if none of their outputs are consumed.
        let mut graph = Self {
            body,
            writes: Arc::default(),
            stores: HashMap::new(),
            register_candidates: HashMap::new(),
        };
        let pir = &*body;
        let mut roots: Vec<_> = graph.return_node().into_iter().collect();
        if let Body::Block(b) = body {
            roots.extend(b.sinks.iter().map(|&(n, _)| FusedOpRef::from(n)));
            // Even a child without output ports may update state or emit
            // events.
            roots.extend((pir.nodes.len()..graph.len()).map(|index| FusedOpRef { index }));
        }
        roots.extend(
            pir.nodes
                .iter()
                .enumerate()
                .filter(|(_, node)| is_observable_effect_root(&node.payload))
                .map(|(index, _)| FusedOpRef { index }),
        );
        let mut stack = roots.clone();
        let mut reachable = vec![false; graph.len()];
        let mut shared = vec![false; graph.len()];
        while let Some(n) = stack.pop() {
            if n.index >= graph.len() {
                return Err(CompilerError::InvalidFunction(format!(
                    "node reference {} is out of bounds",
                    n.index
                )));
            }
            if reachable[n.index] {
                shared[n.index] = true;
            } else {
                reachable[n.index] = true;
                stack.extend(graph.op(n).operands());
            }
        }

        let mut writes = Vec::new();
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
        // Only drop absorbed intermediate values if every use disappeared.
        if !writes.is_empty() {
            graph.writes = writes.into();
            reachable.fill(false);
            while let Some(n) = roots.pop() {
                if !reachable[n.index] {
                    reachable[n.index] = true;
                    roots.extend(graph.op(n).operands());
                }
            }
        }
        let order = match body {
            Body::Function(_) => xlsynth_pir::ir_eval::evaluation_order(pir)
                .filter(|n| reachable[n.index])
                .map(FusedOpRef::from)
                .collect(),
            Body::Block(_) => graph.block_order(reachable)?,
        };
        Ok((graph, order))
    }

    /// Visit a block in PIR order where possible, inserting each retained
    /// call after its inputs and before its first projection. The storage
    /// scheduler needs a topological order to trace borrowed operands.
    fn block_order(&self, mut pending: Vec<bool>) -> Result<Vec<FusedOpRef>, CompilerError> {
        let mut order = Vec::with_capacity(self.len());
        let mut started = vec![false; self.len()];
        let mut stack = Vec::new();
        for index in 0..self.len() {
            if !pending[index] {
                continue;
            }
            stack.push((FusedOpRef { index }, false));
            while let Some((n, finish)) = stack.pop() {
                if !pending[n.index] {
                    continue;
                }
                if finish {
                    pending[n.index] = false;
                    order.push(n);
                } else if started[n.index] {
                    return Err(CompilerError::InvalidFunction(format!(
                        "block '{}' contains a dependency cycle at node {}",
                        self.name(),
                        n.index
                    )));
                } else {
                    started[n.index] = true;
                    stack.push((n, true));
                    for arg in self.op(n).operands().into_iter().rev() {
                        if pending[arg.index] {
                            stack.push((arg, false));
                        }
                    }
                }
            }
        }
        Ok(order)
    }

    /// Save the graph selection without retaining references to the block.
    pub fn finish_schedule(self, order: Vec<FusedOpRef>, liveness: Liveness) -> BlockSchedule {
        BlockSchedule {
            order,
            writes: self.writes,
            liveness,
            reuse: HashMap::new(),
        }
    }

    pub fn scheduled(block: &'a block::LoweredBlock, schedule: &BlockSchedule) -> Self {
        Self {
            body: Body::Block(block),
            writes: schedule.writes.clone(),
            stores: HashMap::new(),
            register_candidates: HashMap::new(),
        }
    }

    pub fn is_register_candidate(&self, n: FusedOpRef) -> bool {
        self.register_candidates.contains_key(&n)
    }

    pub fn len(&self) -> usize {
        self.body.nodes.len() + self.block().map_or(0, |b| b.calls.len())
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

    pub fn return_node(&self) -> Option<FusedOpRef> {
        self.body.return_node().map(FusedOpRef::from)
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

    /// After scheduling, give materializing producers one separate sink
    /// directly. Borrowed values are read at the sink, and in-place updates
    /// already write their destination through the register address.
    pub fn plan_block_stores(&mut self) {
        let Some(b) = self.block() else { return };
        for &(sink, store) in &b.sinks {
            if let block::Store::Register(i) = store
                && b.storage.in_place[i]
            {
                continue;
            }
            let (NodePayload::RegisterWrite { arg, .. } | NodePayload::OutputPort { arg, .. }) =
                b.graph.get_node(sink).payload
            else {
                unreachable!("block sink")
            };
            let arg = FusedOpRef::from(arg);
            let op = self.op(arg);
            if op.callee_name().is_none()
                && op.needs_destination_buffer()
                && !b
                    .schedule
                    .as_ref()
                    .is_some_and(|s| s.reuse.contains_key(&arg))
                && let Entry::Vacant(entry) = self.stores.entry(arg)
            {
                entry.insert(store);
            } else {
                self.stores.insert(sink.into(), store);
            }
        }
    }

    /// A producer may construct its value directly in one coalesced sink.
    pub fn destination(&self, n: FusedOpRef) -> Option<block::Store> {
        self.stores.get(&n).copied()
    }

    pub fn has_destination(&self, n: FusedOpRef) -> bool {
        self.return_node() == Some(n) || self.destination(n).is_some()
    }

    /// Return the original PIR slot for an operation, including a fused
    /// update's result. Synthetic block calls have no PIR slot.
    pub fn pir_node_ref(&self, op: FusedOpRef) -> Option<NodeRef> {
        (op.index < self.body.nodes.len()).then_some(NodeRef { index: op.index })
    }

    /// Borrow one operation without cloning a node or its operand list.
    pub fn op(&self, n: impl Into<FusedOpRef>) -> FusedOp<'_> {
        let n = n.into();
        if let Some(Some(write)) = self.writes.get(n.index) {
            return FusedOp::ConditionalUpdate(write);
        }
        let Some(pir) = self.pir_node_ref(n) else {
            let block = self.block().expect("only block calls are synthetic");
            let instance = n.index - self.body.nodes.len();
            return FusedOp::BlockCall(&block.calls[instance]);
        };
        let node = self.body.get_node(pir);
        if let Body::Block(block) = self.body
            && matches!(node.payload, NodePayload::InstantiationOutput { .. })
        {
            let (instance, index) = block.projections[&pir];
            let call = FusedOpRef {
                index: block.graph.nodes.len() + instance,
            };
            return FusedOp::BlockOutput { node, call, index };
        }
        FusedOp::Pir { node }
    }
}
