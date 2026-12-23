// SPDX-License-Identifier: Apache-2.0

//! Split optimized block PIR into independent output and clock-edge graphs.
//! State and ordinary results are separate roots. Both phases keep all drives
//! and old register parameters in declaration order.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use xlsynth_pir::block_eval::BlockEvalGraph;
use xlsynth_pir::ir::{NodeGraph, NodePayload as P, NodeRef, Package, Type};
use xlsynth_pir::ir_utils::operands;
use xlsynth_pir::live_graph::live_nodes;

use super::dce::{has_observable_effect, retain_live_nodes};

/// One definition and any next-state values written directly by this body.
pub struct BlockPhaseInput<'a> {
    pub graph: &'a BlockEvalGraph,
    pub next: &'a [NodeRef],
}

/// A projected definition, with the new index of each retained result.
pub struct BlockPhase {
    pub graph: BlockEvalGraph,
    pub next: Vec<NodeRef>,
    pub slots: Vec<Option<usize>>,
}

/// The two independent schedules. Commit uses the original function package.
/// Settle suppresses effects even inside ordinary calls, loops and maps.
pub struct BlockPhases<'a> {
    pub settle: HashMap<String, BlockPhase>,
    pub commit: HashMap<String, BlockPhase>,
    pub settle_callees: Cow<'a, Package>,
}

/// Split a verified, dependency-ordered program. Supply ordinary functions
/// first in their own package and retained block definitions in callee-first
/// order, ending with the top. Its first `outputs` results are public ports.
/// Other results are needed to select, check or apply writes at commit.
pub fn split_block_phases<'a>(
    package: &'a Package,
    blocks: &[BlockPhaseInput<'_>],
    outputs: usize,
) -> Result<BlockPhases<'a>, String> {
    let top = blocks.last().ok_or("missing top block")?;
    if outputs > top.graph.results.len() {
        return Err("too many block output ports".into());
    }
    let mut effects = HashSet::new();
    for graph in package.members.iter().map(|m| m.graph()) {
        if graph
            .nodes
            .iter()
            .any(|n| has_observable_effect(&n.payload, &effects))
        {
            effects.insert(graph.name.as_str());
        }
    }
    let mut settle_callees = Cow::Borrowed(package);
    if !effects.is_empty() {
        settle_callees.to_mut().for_each_fn_mut(|f| {
            if effects.contains(f.name.as_str()) {
                suppress_events(&mut f.graph);
                let roots = f.ret_node_ref.as_mut_slice();
                let live = live_nodes(&f.graph, f.params.iter().chain(roots.iter()).copied());
                retain_live_nodes(&mut f.graph, &mut f.params, roots, &live);
            }
        });
    }
    for block in blocks {
        let g = block.graph;
        if g.params
            .iter()
            .chain(&g.results)
            .chain(block.next)
            .any(|r| r.index >= g.nodes.len())
        {
            return Err(format!("invalid interface for {}", g.name));
        }
        for (index, node) in g.nodes.iter().enumerate() {
            if operands(&node.payload).iter().any(|r| r.index >= index) {
                return Err(format!(
                    "{} is not in dependency order at node {index}",
                    g.name
                ));
            }
        }
        if !block.next.is_empty()
            || g.nodes
                .iter()
                .any(|n| has_observable_effect(&n.payload, &effects))
        {
            effects.insert(g.name.as_str());
        }
    }
    Ok(BlockPhases {
        settle: project_hierarchy(blocks, 0..outputs, None)?,
        commit: project_hierarchy(blocks, outputs..top.graph.results.len(), Some(&effects))?,
        settle_callees,
    })
}

/// Event tokens and the empty tuple carry no data. Drop the dependencies
/// used only to report events, preserving any token or unit result users.
fn suppress_events(graph: &mut NodeGraph) {
    for node in &mut graph.nodes {
        match node.payload {
            P::Assert { .. } | P::Trace { .. } => node.payload = P::AfterAll(Vec::new()),
            P::Cover { .. } => node.payload = P::Tuple(Vec::new()),
            _ => {} // Ordinary data computation is unchanged.
        }
    }
}

/// Walk callers first, unioning the result slots needed by all instances
/// before projecting a shared child. The two walks have independent demands.
fn project_hierarchy(
    blocks: &[BlockPhaseInput<'_>],
    ports: std::ops::Range<usize>,
    commit_effects: Option<&HashSet<&str>>,
) -> Result<HashMap<String, BlockPhase>, String> {
    let mut demand: HashMap<_, _> = blocks
        .iter()
        .map(|b| (b.graph.name.as_str(), vec![false; b.graph.results.len()]))
        .collect();
    let top = blocks.last().expect("validated top");
    demand
        .get_mut(top.graph.name.as_str())
        .expect("top result mask")[ports]
        .fill(true);
    let mut phases = HashMap::new();
    for block in blocks.iter().rev() {
        let mut graph = block.graph.clone();
        let required = demand
            .remove(graph.name.as_str())
            .ok_or_else(|| format!("duplicate block {}", graph.name))?;
        let mut slots = Vec::with_capacity(required.len());
        let mut count = 0;
        graph.results.retain(|_| {
            let keep = required[slots.len()];
            slots.push(keep.then_some(count));
            count += usize::from(keep);
            keep
        });
        if commit_effects.is_some() {
            graph.results.extend_from_slice(block.next);
        } else {
            suppress_events(&mut graph.graph);
        }
        let effects = graph.nodes.iter().enumerate().filter_map(|(index, n)| {
            commit_effects
                .is_some_and(|set| has_observable_effect(&n.payload, set))
                .then_some(NodeRef { index })
        });
        let live = live_nodes(
            &graph.graph,
            graph
                .params
                .iter()
                .chain(&graph.results)
                .copied()
                .chain(effects),
        );
        retain_live_nodes(
            &mut graph.graph,
            &mut graph.params,
            &mut graph.results,
            &live,
        );
        let next = graph.results.split_off(count);
        // A retained block result is normally projected immediately. If a
        // caller consumes the tuple itself, preserve every field in its ABI.
        let mut require = |r: NodeRef, slot: Option<usize>| -> Result<(), String> {
            if let P::Invoke { to_apply, .. } = &graph.get_node(r).payload
                && let Some(mask) = demand.get_mut(to_apply.as_str())
            {
                if let Some(index) = slot {
                    *mask
                        .get_mut(index)
                        .ok_or_else(|| format!("invalid result {index} of {to_apply}"))? = true;
                } else {
                    mask.fill(true);
                }
            }
            Ok(())
        };
        for node in &graph.nodes {
            if let P::TupleIndex { tuple, index } = node.payload {
                require(tuple, Some(index))?;
            } else {
                for operand in operands(&node.payload) {
                    require(operand, None)?;
                }
            }
        }
        for &r in graph.results.iter().chain(&next) {
            require(r, None)?;
        }
        phases.insert(graph.name.clone(), BlockPhase { graph, next, slots });
    }

    // Rewrite retained call signatures and projections together, leaving
    // ordinary function calls and the order of surviving ports unchanged.
    let slots: HashMap<_, _> = phases
        .iter()
        .map(|(name, p)| (name.clone(), p.slots.clone()))
        .collect();
    for phase in phases.values_mut() {
        let mut calls = HashMap::new();
        for (i, node) in phase.graph.nodes.iter_mut().enumerate() {
            match &mut node.payload {
                P::Invoke { to_apply, .. } if slots.contains_key(to_apply) => {
                    let fields = &slots[to_apply];
                    let Type::Tuple(types) = &mut node.ty else {
                        return Err(format!("expected tuple result from {to_apply}"));
                    };
                    if fields.len() != types.len() {
                        return Err(format!("wrong result count for {to_apply}"));
                    }
                    let mut keep = fields.iter();
                    types.retain(|_| keep.next().expect("checked field count").is_some());
                    calls.insert(i, fields);
                }
                P::TupleIndex { tuple, index } => {
                    if let Some(fields) = calls.get(&tuple.index) {
                        *index = fields[*index].ok_or("missing projected child result")?;
                    }
                }
                _ => {} // Only retained calls and their users change type.
            }
        }
    }
    Ok(phases)
}

#[cfg(test)]
#[path = "block_phases_tests.rs"]
mod tests;
