// SPDX-License-Identifier: Apache-2.0

//! Forward range propagation under the common conditions at each use.
//! These are observability facts, never unconditional input constraints.

use super::{IntervalSet, RangeValue, eval};
use crate::analysis::conditions::Conditions;
use smallvec::SmallVec;
use xlsynth_pir::ir::{NodeGraph, NodePayload as P, NodeRef, Type};
use xlsynth_pir::ir_utils::operands;
use xlsynth_pir::{IrBits, IrValue};

/// Only revisit a small number of shared dependencies to answer an edge
/// query. The budget is shared across the entire query, not per child.
const QUERY_LIMIT: usize = 12;

/// One cached result per node in dependency order. A missing range is
/// unconstrained. Never allocate facts for arrays or aggregates.
pub(crate) struct ConditionalRanges<'g> {
    graph: &'g NodeGraph,
    facts: Vec<Option<IntervalSet>>,
    contexts: &'g [Option<Conditions>],
}

impl<'g> ConditionalRanges<'g> {
    pub(crate) fn new(graph: &'g NodeGraph, contexts: &'g [Option<Conditions>]) -> Self {
        Self {
            graph,
            contexts,
            facts: vec![None; graph.nodes.len()],
        }
    }

    /// Evaluate once in the context shared by every use. A constant result
    /// can replace the node itself, even if it is unknown outside this context.
    pub(crate) fn propagate(&mut self, r: NodeRef, guards: &Conditions) -> Option<IrBits> {
        let range = self.evaluate(r, guards, &mut 0)?;
        let literal = range.singleton_value().cloned();
        if !range.is_full() {
            self.facts[r.index] = Some(range);
        }
        literal
    }

    /// A shared selector may have weaker facts than this particular edge.
    /// Refine it locally without changing its other consumers.
    pub(crate) fn selector(&self, r: NodeRef, guards: &Conditions) -> Option<IrBits> {
        if let P::Literal(IrValue::Bits(bits)) = &self.graph.get_node(r).payload {
            return Some(bits.clone());
        }
        if let Some(v) = self.facts[r.index]
            .as_ref()
            .and_then(IntervalSet::singleton_value)
        {
            return Some(v.clone());
        }
        if guards.is_empty() {
            return None;
        }
        let mut budget = QUERY_LIMIT;
        self.refine(r, guards, &mut budget)?
            .singleton_value()
            .cloned()
    }

    /// Use the cached result in its original context. Under a stronger
    /// guard, combine it with both direct constraints and a bounded query
    /// on the operands. A conflict means this use is unreachable.
    fn refine(&self, r: NodeRef, guards: &Conditions, budget: &mut usize) -> Option<IntervalSet> {
        if let P::Literal(IrValue::Bits(bits)) = &self.graph.get_node(r).payload {
            return Some(IntervalSet::singleton(bits.clone()));
        }
        let cached = self.facts[r.index].as_ref();
        let direct = guards.range(r);
        if let Some(range) = direct.as_ref().or(cached)
            && range.singleton_value().is_some()
        {
            return Some(range.clone());
        }
        let mut result = direct;
        if *budget > 0 && self.contexts[r.index].as_ref() != Some(guards) {
            *budget -= 1;
            if let Some(range) = self.evaluate(r, guards, budget) {
                result = Some(match result {
                    Some(value) => value.intersect(&range),
                    None => range,
                });
            }
        }
        match (result, cached) {
            (Some(value), Some(old)) => Some(value.intersect(old)),
            (value, old) => value.or_else(|| old.cloned()),
        }
        .filter(|v| !v.is_empty())
    }

    /// Use the same scalar transfers as the unconditional analysis. Bound
    /// fan-in so an edge query cannot rescan a wide shared concatenation.
    fn evaluate(&self, r: NodeRef, guards: &Conditions, budget: &mut usize) -> Option<IntervalSet> {
        let node = self.graph.get_node(r);
        let Type::Bits(_) = node.ty else { return None };
        match &node.payload {
            P::BitSlice { arg, start, width } => {
                if let Some(value) = guards.known_slice(*arg, *start, *width) {
                    return Some(IntervalSet::singleton(value));
                }
            }
            P::Binop(..)
            | P::Unop(..)
            | P::SignExt { .. }
            | P::ZeroExt { .. }
            | P::ExtClz { .. }
            | P::ExtPrioEncode { .. } => {
                // Fixed-arity scalar transfers.
            }
            P::Nary(_, args) | P::Sel { cases: args, .. } if args.len() <= QUERY_LIMIT => {
                // Small variable-arity transfers also have bounded cost.
            }
            _ => return None,
        }
        let args = operands(&node.payload);
        // Bit scans bound their result even for a completely unknown input.
        // Elsewhere, wait for a fact to arrive before allocating intervals.
        let seed = matches!(node.payload, P::ExtClz { .. } | P::ExtPrioEncode { .. });
        if !seed
            && *budget == 0
            && !args
                .iter()
                .any(|&arg| self.facts[arg.index].is_some() || guards.constrains(arg))
        {
            return None;
        }
        // A conditional operand (e.g. a select case) can use its cached
        // range here: whenever it is outside that range, the parent ignores
        // its value. Supply a nonempty range even for an unreachable case.
        let mut inputs = SmallVec::<[(NodeRef, RangeValue); 2]>::new();
        let mut useful = seed;
        for arg in args {
            let Type::Bits(width) = self.graph.get_node_ty(arg) else {
                return None;
            };
            let refined = self.refine(arg, guards, budget);
            useful |=
                refined.is_some() && !matches!(self.graph.get_node(arg).payload, P::Literal(_));
            inputs.push((
                arg,
                RangeValue::Bits(refined.unwrap_or_else(|| IntervalSet::full(*width))),
            ));
        }
        if !useful {
            return None;
        }
        let value = eval::evaluate(node, |r| {
            inputs.iter().find(|(arg, _)| *arg == r).map(|(_, v)| v)
        })
        .ok()?;
        let RangeValue::Bits(bits) = value else {
            return None;
        };
        (!bits.is_empty()).then_some(bits)
    }
}
