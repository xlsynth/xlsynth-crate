// SPDX-License-Identifier: Apache-2.0

//! Plan whole-array input/result and register transitions. A write is a
//! terminal, single-use chain. Schedule all its readers first, then lower
//! that chain into its destination. A hold never executes the other arm.

use std::collections::{HashMap, HashSet};

use cranelift_codegen::ir::{Block, InstBuilder, Value, condcodes::IntCC};
use cranelift_frontend::FunctionBuilder;
use xlsynth_pir::ir::{NodeGraph, NodePayload as P, NodeRef, Type, Unop};
use xlsynth_pir::ir_utils::operands;

use crate::{
    Body, CompilerError, ComputedValue, NativeValueLayout, address_value_for,
    aliased_storage_operands, call_abi::RegisterResult, computed_value_for,
    emit_nonoverlapping_memory_copy, pointer_at_offset, scalar_value_for, store_value_to_storage,
};

/// Each summary grants exact overlap with one input of a pure array result.
/// A one-field retained block has the same native layout as its field.
pub(super) type Summaries = HashMap<String, usize>;

/// One traversal computes use counts and possible parameter aliases. A value
/// can borrow from one input, from none, or from several through a select.
pub(super) struct Analysis<'a> {
    graph: &'a NodeGraph,
    params: &'a [NodeRef],
    uses: Vec<usize>,
    origins: Vec<Origin>,
    summaries: &'a Summaries,
}

/// Which input buffers a memory-backed value can still reference.
#[derive(Clone, Copy, Default, PartialEq)]
enum Origin {
    #[default]
    Local,
    Input(usize),
    Multiple,
}

impl Origin {
    fn union(self, other: Self) -> Self {
        match (self, other) {
            (Self::Local, x) | (x, Self::Local) => x,
            (a, b) if a == b => a,
            _ => Self::Multiple,
        }
    }
}

/// A sequence of single-use expressions in evaluation order. The input
/// itself can have arbitrarily many readers outside the sequence.
struct Chain {
    parameter: usize,
    nodes: Vec<NodeRef>,
    base: NodeRef,
    source: NodeRef,
    tuple: Option<TupleStore>,
}

/// Store siblings before overwriting an array they may still read.
#[derive(Debug)]
struct TupleStore {
    array_field: usize,
    root: NodeRef,
    siblings: Vec<usize>,
}

impl<'a> Analysis<'a> {
    /// Collect uses and possible aliases once for this graph snapshot.
    pub fn new(
        graph: &'a NodeGraph,
        params: &'a [NodeRef],
        roots: impl IntoIterator<Item = NodeRef>,
        summaries: &'a Summaries,
    ) -> Self {
        let mut uses = vec![0; graph.nodes.len()];
        for r in roots {
            uses[r.index] += 1;
        }
        let mut origins = vec![Origin::Local; graph.nodes.len()];
        for (i, p) in params.iter().enumerate() {
            if !matches!(graph.get_node_ty(*p), Type::Bits(0..=64) | Type::Token) {
                origins[p.index] = Origin::Input(i);
            }
        }
        // Include dead users conservatively. Lowering can introduce nil
        // projections, so don't depend on a prior compaction pass.
        for n in xlsynth_pir::ir_utils::get_topological(graph) {
            let node = graph.get_node(n);
            for r in operands(&node.payload) {
                uses[r.index] += 1;
            }
            if !matches!(node.ty, Type::Bits(0..=64) | Type::Token) {
                for operand in aliased_storage_operands(&node.payload) {
                    origins[n.index] = origins[n.index].union(origins[operand.index]);
                }
            }
        }
        Self {
            graph,
            params,
            uses,
            origins,
            summaries,
        }
    }

    /// Locate a full parameter or a projection of its array field. Keep
    /// a possible selection of a literal reset value as a normal read.
    fn source(&self, node: NodeRef, field: Option<usize>) -> Option<(usize, NodeRef)> {
        let f = self.graph;
        let mut source = node;
        if let P::Sel {
            selector,
            cases,
            default: None,
        } = &f.get_node(node).payload
            && cases.len() == 2
            && f.get_node_ty(*selector) == &Type::Bits(1)
            && let Some(literal) = cases
                .iter()
                .position(|&r| matches!(f.get_node(r).payload, P::Literal(_)))
        {
            source = cases[1 - literal];
        }
        let param = match field {
            None => source,
            Some(field) => match f.get_node(source).payload {
                P::TupleIndex { tuple, index } if index == field => tuple,
                _ => return None,
            },
        };
        let Origin::Input(i) = self.origins[param.index] else {
            return None;
        };
        (self.params[i] == param).then_some((i, source))
    }

    /// A register write may overlap any other register transition in the
    /// terminal group. Reject aggregate views of their old storage. Scalars
    /// are loaded before the group, including normally deferred indices.
    fn chain(&self, root: NodeRef, first_state: usize, field: Option<usize>) -> Option<Chain> {
        let f = self.graph;
        if !matches!(f.get_node_ty(root), Type::Array(_))
            || NativeValueLayout::from_type(f.get_node_ty(root))
                .ok()?
                .byte_count()
                == 0
        {
            return None;
        }
        let mut n = root;
        let mut nodes = Vec::new();
        let mut holds = Vec::new();
        let mut reads = Origin::Local;
        let mut updated = false;
        loop {
            if let Some((parameter, source)) = self.source(n, field) {
                if !updated
                    || holds.iter().any(|&r| r != n)
                    || reads == Origin::Multiple
                    || reads == Origin::Input(parameter)
                    || matches!(reads,Origin::Input(i) if i>=first_state)
                {
                    return None;
                }
                nodes.reverse();
                return Some(Chain {
                    parameter,
                    nodes,
                    base: n,
                    source,
                    tuple: None,
                });
            }
            if self.uses[n.index] != 1 {
                return None;
            }
            nodes.push(n);
            n = match &f.get_node(n).payload {
                P::ArrayUpdate {
                    array,
                    value,
                    indices,
                    ..
                } if !indices.is_empty() => {
                    updated = true;
                    for &r in std::iter::once(value).chain(indices) {
                        reads = reads.union(self.origins[r.index]);
                    }
                    *array
                }
                P::Unop(Unop::Identity, x) => *x,
                P::Sel {
                    selector,
                    cases,
                    default: None,
                } if cases.len() == 2 && f.get_node_ty(*selector) == &Type::Bits(1) => {
                    let alternate = cases.iter().position(|&case| {
                        matches!(f.get_node(case).payload, P::Literal(_))
                            || self.source(case, field).is_some()
                    })?;
                    if !matches!(f.get_node(cases[alternate]).payload, P::Literal(_)) {
                        holds.push(cases[alternate]);
                    }
                    cases[1 - alternate]
                }
                P::TupleIndex { tuple, index: 0 }
                    if matches!(f.get_node(*tuple).payload, P::Invoke { .. })
                        && matches!(f.get_node_ty(*tuple),Type::Tuple(fields) if fields.len()==1) =>
                {
                    *tuple
                }
                P::Invoke { to_apply, operands } => {
                    let input = *self.summaries.get(to_apply)?;
                    for (i, r) in operands.iter().enumerate() {
                        if i != input {
                            reads = reads.union(self.origins[r.index]);
                        }
                    }
                    updated = true;
                    *operands.get(input)?
                }
                _ => return None,
            };
        }
    }

    /// Calls on a guarded path can be skipped only for effect-free bodies.
    pub fn result_input(&self, result: NodeRef) -> Option<usize> {
        if self.graph.nodes.iter().any(|node| {
            node.payload.is_side_effecting()
                || node
                    .payload
                    .callee_name()
                    .is_some_and(|name| !self.summaries.contains_key(name))
        }) {
            return None;
        }
        self.chain(result, self.params.len(), None)
            .map(|chain| chain.parameter)
    }

    /// Verify a whole register or one array field returned to its original
    /// position. A sibling view of this same register is consumed first.
    /// Reject cross-register aliases and multiple potentially overlapping
    /// sibling moves instead of assuming tuple construction is sequential.
    fn register_chain(&self, parameter: usize, root: NodeRef, first_state: usize) -> Option<Chain> {
        let P::Tuple(fields) = &self.graph.get_node(root).payload else {
            return self
                .chain(root, first_state, None)
                .filter(|c| c.parameter == parameter);
        };
        if self.uses[root.index] != 1 {
            return None;
        }
        let (array_field, mut chain) = fields.iter().enumerate().find_map(|(i, &r)| {
            let chain = self.chain(r, first_state, Some(i))?;
            (chain.parameter == parameter).then_some((i, chain))
        })?;
        let mut siblings = Vec::new();
        let mut first = None;
        for (i, &r) in fields.iter().enumerate() {
            if i == array_field {
                continue;
            }
            match self.origins[r.index] {
                Origin::Input(index) if index == parameter && first.is_none() => first = Some(i),
                Origin::Input(index) if index < first_state => siblings.push(i),
                Origin::Local => siblings.push(i),
                _ => return None,
            }
        }
        if let Some(i) = first {
            siblings.insert(0, i);
        }
        chain.nodes.push(root);
        chain.tuple = Some(TupleStore {
            array_field,
            root,
            siblings,
        });
        Some(chain)
    }

    /// Select a location before laying out the containing block's ABI.
    pub fn register_result(
        &self,
        parameter: usize,
        root: NodeRef,
        first_state: usize,
        slot: usize,
    ) -> Option<RegisterResult> {
        let chain = self.register_chain(parameter, root, first_state)?;
        Some(RegisterResult {
            slot,
            array_field: chain.tuple.map(|t| t.array_field),
        })
    }
}

/// Values needed at the first write. The base can select a reset
/// literal instead of the original array at the destination address.
#[derive(Debug)]
struct Start {
    source: NodeRef,
    base: NodeRef,
    tuple: Option<TupleStore>,
    choices: Vec<NodeRef>,
}

/// Terminal writes on one concrete schedule. Indirect state slots keep
/// their address even when ordinary state buffers swap on a successful edge.
#[derive(Debug, Default)]
pub(super) struct Writes {
    /// Input whose storage can hold the result if its old value is dead
    /// at the call site. This applies to both direct and pointer-table calls.
    pub reusable_input: Option<usize>,
    pub nodes: HashSet<NodeRef>,
    pub register_roots: HashSet<NodeRef>,
    starts: HashMap<NodeRef, Start>,
    pub preload: HashSet<NodeRef>,
}

impl Writes {
    /// Recompute the proof for each projected schedule. Moving an exclusive
    /// chain to the end is a topological sort with all old reads constrained
    /// before its stores. Reject an unexpected user before emitting code.
    pub fn schedule(
        body: Body<'_>,
        order: &mut Vec<NodeRef>,
        summaries: &Summaries,
    ) -> Result<Self, CompilerError> {
        let mut plan = Self::default();
        let mut chains = Vec::new();
        let params = body.params();
        let result = match body {
            Body::Function(f) => f.ret_node_ref,
            // A settle graph has no next-state pointer but can still read
            // packed state. Only a genuine port can supply the result.
            Body::Block(b) if !b.writes_state && b.graph.results.len() == 1
                && matches!(&b.result_layout,NativeValueLayout::Tuple{fields,..} if fields.len()==1)
                => Some(b.graph.results[0]),
            _ => None,
        }
        .filter(|&r| matches!(body.get_node_ty(r), Type::Array(_)));
        let registers = match body {
            Body::Block(b) if !b.next.is_empty() => {
                Some(b).filter(|b| !b.storage.in_place_registers.is_empty())
            }
            _ => None,
        };
        if result.is_none() && registers.is_none() {
            return Ok(plan);
        }
        let a = Analysis::new(&body, params, body.roots(), summaries);
        if let Some(root) = result
            && let Some(index) = a.result_input(root)
            && match body {
                Body::Function(_) => true,
                Body::Block(b) => {
                    matches!(
                        b.param_layouts.get(index),
                        Some(NativeValueLayout::Array { .. })
                    )
                }
            }
        {
            plan.reusable_input = Some(index);
            chains.push(
                a.chain(root, params.len(), None)
                    .expect("verified result chain"),
            );
        }
        if let Some(b) = registers {
            let first = b.param_layouts.len();
            for (&parameter, &location) in &b.storage.in_place_registers {
                let root = b.next[location.slot];
                let chain = a
                    .register_chain(parameter, root, first)
                    .filter(|c| c.tuple.as_ref().map(|t| t.array_field) == location.array_field)
                    .ok_or_else(|| {
                        CompilerError::InvalidFunction("invalid in-place state assignment".into())
                    })?;
                plan.register_roots.insert(root);
                chains.push(chain);
            }
        }
        if chains.is_empty() {
            return Ok(plan);
        }
        let mut tail = Vec::new();
        for chain in chains {
            let mut choices = Vec::new();
            for &r in &chain.nodes {
                if matches!(body.get_node(r).payload, P::Sel { .. }) {
                    choices.push(r);
                }
                for operand in operands(&body.get_node(r).payload) {
                    if matches!(body.get_node_ty(operand), Type::Bits(1..=64)) {
                        plan.preload.insert(operand);
                    }
                }
                if !plan.nodes.insert(r) {
                    return Err(CompilerError::InvalidFunction(
                        "overlapping in-place writes".into(),
                    ));
                }
                tail.push(r);
            }
            plan.starts.insert(
                chain.nodes[0],
                Start {
                    source: chain.source,
                    base: chain.base,
                    tuple: chain.tuple,
                    choices,
                },
            );
        }
        order.retain(|r| !plan.nodes.contains(r));
        order.extend(tail);
        // Verify the combined schedule, including any anti-dependencies
        // introduced earlier for reusing temporary buffers.
        let mut seen = vec![false; body.nodes.len()];
        for &n in order.iter() {
            if operands(&body.get_node(n).payload)
                .iter()
                .any(|r| !seen[r.index])
            {
                return Err(CompilerError::InvalidFunction(
                    "write precedes an old-value read".into(),
                ));
            }
            seen[n.index] = true;
        }
        Ok(plan)
    }
}

/// CLIF state for the current terminal chain. Each enclosing select branches
/// around the writes it guards. Both arms rejoin with the same destination.
#[derive(Default)]
pub(super) struct Lowering {
    pub destination: Option<Value>,
    joins: HashMap<NodeRef, Block>,
}

impl Lowering {
    /// Set up the first write, sampling tuple siblings before any mutation.
    pub fn begin(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        body: Body<'_>,
        writes: &Writes,
        node: NodeRef,
        output: Value,
        values: &mut [Option<ComputedValue>],
    ) -> Result<(), CompilerError> {
        let Some(Start {
            base,
            source: original,
            tuple,
            choices,
        }) = writes.starts.get(&node)
        else {
            return Ok(());
        };
        let source = address_value_for(values, *base)?;
        let layout = NativeValueLayout::from_type(body.get_node_ty(*base))?;
        let dest = if writes.reusable_input.is_some() {
            output
        } else {
            address_value_for(values, *original)?
        };
        if let Some(t) = tuple {
            let P::TupleIndex { tuple: reg, .. } = body.get_node(*original).payload else {
                unreachable!()
            };
            let register = address_value_for(values, reg)?;
            let NativeValueLayout::Tuple { fields, .. } =
                NativeValueLayout::from_type(body.get_node_ty(reg))?
            else {
                unreachable!()
            };
            let P::Tuple(args) = &body.get_node(t.root).payload else {
                unreachable!()
            };
            for &i in &t.siblings {
                let dst = pointer_at_offset(builder, register, fields[i].offset);
                store_value_to_storage(
                    builder,
                    dst,
                    computed_value_for(values, args[i])?,
                    &fields[i].layout,
                )?;
            }
        }
        if dest != source {
            // A pointer-table caller can choose either exact aliasing or
            // separate buffers. Direct callers already pass an initialized
            // argument.
            let copy = builder.create_block();
            let ready = builder.create_block();
            let different = builder.ins().icmp(IntCC::NotEqual, dest, source);
            builder.ins().brif(different, copy, &[], ready, &[]);
            builder.switch_to_block(copy);
            builder.seal_block(copy);
            emit_nonoverlapping_memory_copy(builder, dest, source, layout.byte_count())?;
            builder.ins().jump(ready, &[]);
            builder.switch_to_block(ready);
            builder.seal_block(ready);
        }
        self.destination = Some(dest);
        for &choice in choices.iter().rev() {
            let P::Sel {
                selector, cases, ..
            } = &body.get_node(choice).payload
            else {
                unreachable!()
            };
            let alternate = usize::from(writes.nodes.contains(&cases[0]));
            let take = scalar_value_for(builder, values, *selector)?;
            let skip = builder.ins().icmp_imm(IntCC::Equal, take, alternate as i64);
            let other = builder.create_block();
            let update = builder.create_block();
            let join = builder.create_block();
            builder.ins().brif(skip, other, &[], update, &[]);
            builder.switch_to_block(other);
            builder.seal_block(other);
            if cases[alternate] != *base {
                store_value_to_storage(
                    builder,
                    dest,
                    computed_value_for(values, cases[alternate])?,
                    &layout,
                )?;
            }
            builder.ins().jump(join, &[]);
            builder.switch_to_block(update);
            builder.seal_block(update);
            self.joins.insert(choice, join);
        }
        Ok(())
    }

    /// Rejoin a guard with its hold or replacement at the same address.
    pub fn finish_choice(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        node: NodeRef,
    ) -> ComputedValue {
        let join = self.joins.remove(&node).expect("scheduled select");
        builder.ins().jump(join, &[]);
        builder.switch_to_block(join);
        builder.seal_block(join);
        ComputedValue::Address(self.destination.expect("open write chain"))
    }
}
