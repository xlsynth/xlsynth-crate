// SPDX-License-Identifier: Apache-2.0

//! Select and inline one round of helper calls on false feedback paths.
//! Both hierarchical analysis and connected evaluation use the same
//! priorities, with different policies for events and copied node metadata.

use std::collections::{BTreeSet, HashSet};

use super::{BuilderError, FunctionDependencies, invalid};
use crate::ir::{self, Node, NodeGraph, NodePayload, NodeRef, Type, Unop};

/// Invoke sites in one graph, ordered by node index for deterministic IDs.
#[derive(Default)]
pub(crate) struct CycleInvokes {
    partial_arguments: BTreeSet<usize>,
    tuple_results: BTreeSet<usize>,
}

impl CycleInvokes {
    /// A call may ignore some or all of a feedback operand. Try those calls
    /// before exposing tuple results, which can be expensive to duplicate.
    pub(crate) fn consider<'p>(
        &mut self,
        graph: &NodeGraph,
        index: usize,
        in_component: impl Fn(usize) -> bool,
        functions: &mut FunctionDependencies<'_, 'p>,
        can_inline: impl FnOnce(&'p ir::Fn) -> bool,
    ) -> Result<(), BuilderError> {
        let node = &graph.nodes[index];
        let NodePayload::Invoke { operands, to_apply } = &node.payload else {
            unreachable!("expected an invoke on a feedback path");
        };
        let callee = (functions.get_fn)(to_apply)
            .ok_or_else(|| invalid(format!("missing invoked function '{to_apply}'")))?;
        if callee.ffi_proto().is_some() {
            return Ok(());
        }
        let whole: HashSet<_> = functions
            .dependencies(index, &[], &node.payload)?
            .into_iter()
            .filter(|dep| dep.fields.is_empty())
            .map(|dep| dep.index)
            .collect();
        let sites = if operands
            .iter()
            .any(|arg| in_component(arg.index) && !whole.contains(&arg.index))
        {
            &mut self.partial_arguments
        } else if matches!(node.ty, Type::Tuple(_)) {
            &mut self.tuple_results
        } else {
            return Ok(());
        };
        if can_inline(callee) {
            sites.insert(index);
        }
        Ok(())
    }

    pub(super) fn has_partial_arguments(&self) -> bool {
        !self.partial_arguments.is_empty()
    }

    /// Return the selected batch. The next round must recompute the cycles.
    pub(crate) fn selected(&self) -> &BTreeSet<usize> {
        if self.has_partial_arguments() {
            &self.partial_arguments
        } else {
            &self.tuple_results
        }
    }
}

/// Inline one batch selected by the caller's dependency analysis. Keep the
/// original call nodes as identities so their users and observers remain
/// valid until the caller reschedules the graph.
pub(crate) fn inline_call_sites<'p>(
    graph: &mut NodeGraph,
    sites: &BTreeSet<usize>,
    get_fn: &dyn Fn(&str) -> Option<&'p ir::Fn>,
    mut copy: impl FnMut(&ir::Fn, &[NodeRef], &Node, &mut Vec<Node>) -> Result<NodeRef, String>,
) -> Result<(), String> {
    for &index in sites {
        let call = graph.nodes[index].clone();
        let NodePayload::Invoke { to_apply, operands } = &call.payload else {
            unreachable!("selected an invoke");
        };
        let callee = get_fn(to_apply).ok_or_else(|| format!("missing helper '{to_apply}'"))?;
        let result = copy(callee, operands, &call, &mut graph.nodes)?;
        graph.nodes[index].replace_payload(NodePayload::Unop(Unop::Identity, result));
    }
    Ok(())
}
