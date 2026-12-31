// SPDX-License-Identifier: Apache-2.0

//! Prove that a direct callee can consume one array argument. This is separate
//! from deciding whether a particular caller owns a disposable array.

use std::collections::HashMap;

use cranelift_codegen::ir::{Block, InstBuilder};
use cranelift_frontend::FunctionBuilder;
use xlsynth_pir::ir::{NodePayload as P, NodeRef, Type, Unop};

use crate::fused_graph::{FusedGraph, FusedOp};
use crate::{CompilerError, ComputedValue, NativeValueLayout, PlannedFunction, scalar_value_for};

/// A select between the updated array and the original parameter.
struct Guard {
    result: NodeRef,
    selector: NodeRef,
    update_on_true: bool,
    held_input: NodeRef,
}

/// Exclusive suffix of updates that may overwrite one input after all other
/// reads. The caller supplies a private, initialized buffer for this input.
pub(crate) struct InPlaceCall {
    pub input: usize,
    pub writes: HashMap<NodeRef, NodeRef>,
    first: NodeRef,
    preload: Vec<NodeRef>,
    guard: Option<Guard>,
}

impl InPlaceCall {
    /// Follow a single-use chain backwards to a parameter. A retained block
    /// packs its one array port at offset zero, with the exact array layout.
    pub fn plan(
        graph: &FusedGraph<'_>,
        order: &mut Vec<NodeRef>,
        params: &[NativeValueLayout],
        callees: &HashMap<String, PlannedFunction<'_>>,
    ) -> Option<Self> {
        let result = match graph.block() {
            None => graph.return_node()?,
            Some(b) if b.registers.is_empty() && b.graph.results.len() == 1 => b.graph.results[0],
            _ => return None,
        };
        if !matches!(graph.op(result).ty(), Type::Array(_)) {
            return None;
        }

        let mut uses = vec![0; graph.len()];
        uses[result.index] = 1;
        for &node in order.iter() {
            let op = graph.op(node);
            if op.is_side_effecting()
                && op.callee_name().is_none_or(|name| {
                    // Only a recursively proven pure, stateless callee may
                    // move past other reads or be skipped by a guard.
                    callees[name].abi.in_place_input().is_none()
                })
            {
                return None;
            }
            for arg in op.operands() {
                uses[arg.index] += 1;
            }
        }

        let mut tail = Vec::new();
        let mut writes = HashMap::new();
        let mut guard = None;
        let mut others = Vec::new();
        let mut n = result;
        loop {
            let op = graph.op(n);
            if op.is_parameter() {
                break;
            }
            if uses[n.index] != 1 {
                return None;
            }
            tail.push(n);
            // A fused predicate can itself be a deferred read of the old
            // array. Capture it before any earlier write in the suffix.
            let node = match op {
                FusedOp::ConditionalUpdate(write) => {
                    others.push(write.predicate);
                    &write.node
                }
                FusedOp::Pir { node, .. } => node,
            };
            let source = match &node.payload {
                P::ArrayUpdate {
                    array,
                    value,
                    indices,
                    ..
                } if !indices.is_empty() => {
                    others.push(*value);
                    others.extend(indices.iter().copied());
                    writes.insert(n, *array);
                    *array
                }
                P::Invoke { to_apply, operands } => {
                    let index = callees[to_apply].abi.in_place_input()?;
                    for (i, &operand) in operands.iter().enumerate() {
                        if i != index {
                            others.push(operand);
                        }
                    }
                    let input = operands[index];
                    writes.insert(n, input);
                    input
                }
                P::Unop(Unop::Identity, value) => *value,
                P::TupleIndex { tuple, index: 0 }
                    if graph.op(*tuple).invoke().is_some()
                        && matches!(graph.op(*tuple).ty(), Type::Tuple(fields) if fields.len() == 1) =>
                {
                    *tuple
                }
                P::Sel {
                    selector,
                    cases,
                    default: None,
                } if n == result
                    && cases.len() == 2
                    && graph.op(*selector).ty() == &Type::Bits(1) =>
                {
                    let hold = cases
                        .iter()
                        .position(|&operand| graph.op(operand).is_parameter())?;
                    guard = Some(Guard {
                        result,
                        selector: *selector,
                        update_on_true: hold == 0,
                        held_input: cases[hold],
                    });
                    cases[1 - hold]
                }
                _ => return None,
            };
            n = source;
        }
        let input = graph.params().iter().position(|&param| param == n)?;
        if writes.is_empty() || params[input].byte_count() == 0 {
            return None;
        }
        if guard.as_ref().is_some_and(|guard| guard.held_input != n) {
            return None;
        }

        // Capture scalar views of the original parameter before the first
        // update. A borrowed array, tuple or wide value must remain distinct.
        let mut borrows = vec![false; graph.len()];
        borrows[n.index] = true;
        for &r in order.iter() {
            if r != n {
                borrows[r.index] = graph
                    .op(r)
                    .borrowed_operands()
                    .iter()
                    .any(|o| borrows[o.index]);
            }
        }
        let mut preload = Vec::new();
        for r in others {
            if borrows[r.index] {
                if !matches!(graph.op(r).ty(), Type::Bits(1..=64)) {
                    return None;
                }
                preload.push(r);
            }
        }
        // Every intermediate has exactly one use, by the next node in tail.
        // All other nodes therefore remain topologically ordered.
        let first = *tail.last()?;
        let mut in_tail = borrows;
        in_tail.fill(false);
        for &r in &tail {
            in_tail[r.index] = true;
        }
        order.retain(|r| !in_tail[r.index]);
        order.extend(tail.into_iter().rev());
        Some(Self {
            input,
            writes,
            first,
            preload,
            guard,
        })
    }

    /// Capture old scalar reads before mutation and branch around the entire
    /// suffix when the original input is selected.
    pub fn begin(
        &self,
        node: NodeRef,
        builder: &mut FunctionBuilder<'_>,
        values: &mut [Option<ComputedValue>],
    ) -> Result<Option<Block>, CompilerError> {
        if node != self.first {
            return Ok(None);
        }
        for &arg in &self.preload {
            scalar_value_for(builder, values, arg)?;
        }
        let Some(guard) = &self.guard else {
            return Ok(None);
        };
        let selector = scalar_value_for(builder, values, guard.selector)?;
        let write = builder.create_block();
        let done = builder.create_block();
        let (yes, no) = if guard.update_on_true {
            (write, done)
        } else {
            (done, write)
        };
        builder.ins().brif(selector, yes, &[], no, &[]);
        builder.switch_to_block(write);
        builder.seal_block(write);
        Ok(Some(done))
    }

    pub fn is_guard(&self, node: NodeRef) -> bool {
        self.guard.as_ref().is_some_and(|g| g.result == node)
    }
}
