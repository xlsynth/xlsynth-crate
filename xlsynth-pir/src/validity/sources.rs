// SPDX-License-Identifier: Apache-2.0

//! Read-only value numbering for validity inference. The paired transition
//! always uses the original graph, never a simplified copy of the hardware.

use std::borrow::Cow;
use std::collections::HashMap;

use smallvec::SmallVec;

use super::{SignalKind, SignalPath};
use crate::block_invoke_inline::BlockInvokeInliner;
use crate::ir::{self, Binop, Block, NaryOp, NodePayload as P, NodeRef, Type, Unop};
use crate::ir_eval::eval_pure_if_supported;
use crate::ir_match::binop_is_commutative;
use crate::ir_utils::{get_topological, operands, remap_payload_with};
use crate::{IrBits, IrValue};

// A small call graph can expand exponentially. Never fall back to a weaker
// relation if the analysis cannot expose the wiring within this budget.
const MAX_INLINED_NODES: usize = 1 << 20;

/// Use the same bounded call expansion for inference and proof preparation.
/// The original block and its emitted IR do not change.
pub(super) fn analysis_view<'a, 'f>(
    block: &'a Block,
    get_fn: impl Fn(&str) -> Option<&'f ir::Fn>,
) -> Result<Cow<'a, Block>, String> {
    let (view, _) = BlockInvokeInliner::inline_for_analysis(block, get_fn, MAX_INLINED_NODES)?;
    Ok(view)
}

/// A value or a projected field of an aggregate in this graph.
#[derive(Clone, Eq, Hash, PartialEq)]
pub(super) struct Field {
    pub node: NodeRef,
    pub indices: Vec<usize>,
}

impl Field {
    pub fn is_register(&self, block: &Block) -> bool {
        matches!(block.get_node(self.node).payload, P::RegisterRead { .. })
    }

    pub fn register_path(self, block: &Block) -> SignalPath {
        let P::RegisterRead { register } = &block.get_node(self.node).payload else {
            unreachable!("only register pairs are exported");
        };
        SignalPath {
            kind: SignalKind::Register,
            name: register.clone(),
            indices: self.indices,
        }
    }
}

/// Visit just the selected subtree. Arrays are atomic in validity paths.
pub(super) fn leaves(ty: &Type, indices: &[usize], mut visit: impl FnMut(&[usize], &Type)) {
    let mut ty = ty;
    for &index in indices {
        let Type::Tuple(fields) = ty else {
            unreachable!("resolved path")
        };
        ty = &fields[index];
    }
    let mut pending = vec![(ty, indices.to_vec())];
    while let Some((ty, path)) = pending.pop() {
        if let Type::Tuple(fields) = ty {
            for (i, field) in fields.iter().enumerate().rev() {
                let mut child = path.clone();
                child.push(i);
                pending.push((field, child));
            }
        } else {
            visit(&path, ty);
        }
    }
}

/// A small Boolean cone, evaluated for all assignments to its independent
/// wires. Stop at two wires: recognizing a projection must not require a
/// solver or exponential work during ordinary block construction.
#[derive(Clone, Copy)]
struct BitFunction {
    wires: [NodeRef; 2],
    rows: [bool; 4],
}

impl BitFunction {
    // Rows enumerate (a, b) as 00, 10, 01, 11. For a one-wire cone
    // duplicate its wire and ignore the second coordinate.
    const INPUTS: [[bool; 4]; 2] = [[false, true, false, true], [false, false, true, true]];

    fn wire(node: NodeRef) -> Self {
        Self {
            wires: [node; 2],
            rows: Self::INPUTS[0],
        }
    }

    /// Swapping the two inputs exchanges the middle rows.
    fn aligned(mut self, first: NodeRef) -> [bool; 4] {
        if self.wires[0] != first {
            self.rows.swap(1, 2);
        }
        self.rows
    }
}

/// A representative for each node, shared by port and register analysis.
pub(super) struct Sources<'a> {
    pub block: &'a Block,
    representatives: Vec<NodeRef>,
    booleans: [Option<NodeRef>; 2],
}

impl<'a> Sources<'a> {
    /// Share separately lowered expressions by exact typed operation and
    /// operand equality, not by node ID, source position or hash alone.
    pub fn new(block: &'a Block) -> Self {
        let mut sources = Self {
            block,
            representatives: block.node_refs(),
            booleans: [None; 2],
        };
        let mut expressions = HashMap::new();
        let mut complements = HashMap::new();
        let mut functions = HashMap::new();
        let mut uniform_arrays = HashMap::new();
        for node in get_topological(block) {
            let n = block.get_node(node);
            // Keep the identity of independent sources. Port sinks, writes
            // and effect tokens never produce data or a load enable.
            if n.ty.is_nil()
                || n.ty == Type::Token
                || matches!(
                    n.payload,
                    P::InputPort { .. }
                        | P::RegisterRead { .. }
                        | P::InstantiationOutput { .. }
                        | P::ExtInoutRead { .. }
                )
            {
                continue;
            }
            let op = sources.fold_gate(node, &mut functions).unwrap_or_else(|| {
                let payload =
                    remap_payload_with(&n.payload, |(_, arg)| sources.representatives[arg.index]);
                simplify(block, payload)
            });
            sources.representatives[node.index] = match op {
                P::Literal(IrValue::Bits(bits)) if bits.get_bit_count() == 1 => {
                    *sources.booleans[usize::from(!bits.is_zero())].get_or_insert(node)
                }
                P::Unop(Unop::Identity, arg) => arg,
                P::Unop(Unop::Not, arg) => {
                    // Store both directions: !!v is v, but !v is not v.
                    if let Some(&other) = complements.get(&arg) {
                        other
                    } else {
                        complements.insert(arg, node);
                        complements.insert(node, arg);
                        node
                    }
                }
                P::TupleIndex { tuple, index }
                    if let P::Tuple(fields) = &block.get_node(tuple).payload =>
                {
                    sources.representatives[fields[index].index]
                }
                P::ArrayIndex {
                    array, ref indices, ..
                } if indices.len() == 1
                    && let Some(&item) = uniform_arrays.get(&array) =>
                {
                    item
                }
                P::Sel {
                    selector,
                    cases,
                    default,
                } if let Some(bit) = sources.boolean(selector)
                    && let Some(&arg) = cases.get(usize::from(bit)).or(default.as_ref()) =>
                {
                    arg
                }
                op => {
                    if let P::Array(items) = &op
                        && let Some(&first) = items.first()
                        && items.iter().all(|&item| item == first)
                    {
                        uniform_arrays.insert(node, first);
                    }
                    *expressions.entry((&n.ty, op)).or_insert(node)
                }
            };
        }
        sources
    }

    fn boolean(&self, node: NodeRef) -> Option<bool> {
        if self.booleans[0] == Some(node) {
            Some(false)
        } else if self.booleans[1] == Some(node) {
            Some(true)
        } else {
            None
        }
    }

    /// Reuse PIR gate semantics to recognize constants, projections and
    /// inversions even when the same wire reaches a gate by different paths.
    fn fold_gate(
        &self,
        result: NodeRef,
        functions: &mut HashMap<NodeRef, BitFunction>,
    ) -> Option<P> {
        let node = self.block.get_node(result);
        if node.ty != Type::Bits(1)
            || !matches!(
                node.payload,
                P::Binop(..) | P::Nary(..) | P::Unop(..) | P::Sel { .. }
            )
        {
            return None;
        }
        let mut columns = SmallVec::<[(NodeRef, [bool; 4]); 4]>::new();
        let mut wires = SmallVec::<[NodeRef; 2]>::new();
        for arg in operands(&node.payload) {
            let arg = self.representatives[arg.index];
            if let Some(value) = self.boolean(arg) {
                columns.push((arg, [value; 4]));
                continue;
            }
            if self.block.get_node_ty(arg) != &Type::Bits(1) {
                return None;
            }
            let input = functions
                .get(&arg)
                .copied()
                .unwrap_or_else(|| BitFunction::wire(arg));
            for wire in input.wires {
                if !wires.contains(&wire) {
                    if wires.len() == 2 {
                        return None;
                    }
                    wires.push(wire);
                }
            }
            columns.push((arg, input.aligned(wires[0])));
        }
        let values = [IrValue::bool(false), IrValue::bool(true)];
        let mut rows = [false; 4];
        for (assignment, row) in rows.iter_mut().enumerate() {
            let inputs: SmallVec<[_; 4]> = columns
                .iter()
                .map(|(_, column)| &values[usize::from(column[assignment])])
                .collect();
            *row = eval_pure_if_supported(node, &inputs)?.to_bool().ok()?;
        }
        if rows.iter().all(|&row| row == rows[0]) {
            return Some(P::Literal(IrValue::bool(rows[0])));
        }
        // Prefer a base wire. Also keep identities of compound operands,
        // e.g. (a && b) == true, for matching separately lowered enables.
        for (wire, column) in wires
            .iter()
            .copied()
            .zip(BitFunction::INPUTS)
            .chain(columns)
        {
            if rows == column {
                return Some(P::Unop(Unop::Identity, wire));
            }
            if rows == column.map(|bit| !bit) {
                let mut inverse = functions
                    .get(&wire)
                    .copied()
                    .unwrap_or_else(|| BitFunction::wire(wire));
                inverse.rows = inverse.rows.map(|bit| !bit);
                functions.insert(result, inverse);
                return Some(P::Unop(Unop::Not, wire));
            }
        }
        // All nonconstant unary Boolean functions were handled above.
        functions.insert(
            result,
            BitFunction {
                wires: [wires[0], wires[1]],
                rows,
            },
        );
        None
    }

    /// An always-enabled register is equivalent to an unconditional write.
    pub fn enable(&self, node: NodeRef) -> Option<Field> {
        let field = self.field(node, &[]);
        (self.boolean(field.node) != Some(true)).then_some(field)
    }

    pub fn is_constant(&self, field: &Field) -> bool {
        self.boolean(field.node).is_some()
            || matches!(self.block.get_node(field.node).payload, P::Literal(_))
    }

    /// Follow only the selected field of a tuple mux. Its selector still
    /// matters, as do all operands of opaque computations.
    pub fn dependencies(&self, field: &Field) -> Vec<Field> {
        let op = &self.block.get_node(field.node).payload;
        let mux = matches!(
            op,
            P::Sel { .. } | P::PrioritySel { .. } | P::OneHotSel { .. }
        );
        operands(op)
            .into_iter()
            .enumerate()
            .map(|(i, arg)| {
                let path = if mux && i != 0 {
                    field.indices.as_slice()
                } else {
                    &[]
                };
                self.field(arg, path)
            })
            .collect()
    }

    /// Follow aliases and tuple wiring to the underlying value. A projection
    /// of an input or register retains the path within that value.
    pub fn field(&self, mut node: NodeRef, indices: &[usize]) -> Field {
        let mut path: Vec<_> = indices.iter().rev().copied().collect();
        loop {
            node = self.representatives[node.index];
            node = match &self.block.get_node(node).payload {
                P::TupleIndex { tuple, index } => {
                    path.push(*index);
                    *tuple
                }
                P::Tuple(fields) if !path.is_empty() => fields[path.pop().unwrap()],
                _ => break,
            };
        }
        path.reverse();
        Field {
            node,
            indices: path,
        }
    }
}

fn literal(block: &Block, node: NodeRef) -> Option<&IrBits> {
    match &block.get_node(node).payload {
        P::Literal(IrValue::Bits(bits)) => Some(bits),
        _ => None,
    }
}

/// Normalize commutative operands and transparent operations on wider data.
fn simplify(block: &Block, mut payload: P) -> P {
    match &mut payload {
        P::BitSlice {
            arg,
            start: 0,
            width,
        }
        | P::ZeroExt {
            arg,
            new_bit_count: width,
        }
        | P::SignExt {
            arg,
            new_bit_count: width,
        } if block.get_node_ty(*arg) == &Type::Bits(*width) => {
            return P::Unop(Unop::Identity, *arg);
        }
        P::Sel { cases, default, .. }
            if let Some(&first) = cases.first()
                && cases
                    .iter()
                    .chain(default.iter())
                    .all(|&case| case == first) =>
        {
            return P::Unop(Unop::Identity, first);
        }
        P::Binop(op, lhs, rhs) => {
            if binop_is_commutative(*op) && lhs.index > rhs.index {
                std::mem::swap(lhs, rhs);
            }
            if matches!(op, Binop::Add | Binop::Sub)
                && literal(block, *rhs).is_some_and(IrBits::is_zero)
            {
                return P::Unop(Unop::Identity, *lhs);
            }
            if *op == Binop::Add && literal(block, *lhs).is_some_and(IrBits::is_zero) {
                return P::Unop(Unop::Identity, *rhs);
            }
        }
        P::Nary(op @ (NaryOp::And | NaryOp::Or | NaryOp::Xor), args) => {
            let first = args.first().copied();
            args.retain(|&arg| {
                !literal(block, arg).is_some_and(|bits| match op {
                    NaryOp::And => bits.not().is_zero(),
                    _ => bits.is_zero(),
                })
            });
            args.sort_unstable_by_key(|arg| arg.index);
            if *op != NaryOp::Xor {
                args.dedup();
            }
            match args.as_slice() {
                [] if let Some(arg) = first => return P::Unop(Unop::Identity, arg),
                [arg] => return P::Unop(Unop::Identity, *arg),
                [a, b] if *op == NaryOp::Xor => {
                    for (arg, mask) in [(*a, *b), (*b, *a)] {
                        if literal(block, mask).is_some_and(|bits| bits.not().is_zero()) {
                            return P::Unop(Unop::Not, arg);
                        }
                    }
                }
                _ => {}
            }
        }
        _ => {}
    }
    payload
}
