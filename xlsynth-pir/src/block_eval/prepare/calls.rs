// SPDX-License-Identifier: Apache-2.0

//! Project shared block definitions into cycle calls. A call samples
//! its entire subtree. Only the root plan commits writes, after the edge.

use std::collections::{HashMap, HashSet};

use super::{BlockEvalGraph, BlockEvalGraphBuilder, Instance, Prepared, RegisterUpdate, Write};
use crate::ir::{
    Block, Node, NodeGraph, NodePayload as P, NodeRef, Package, PackageMember, Type, Unop,
};
use crate::ir_utils::get_sccs;

/// Shared definitions indexed by the original block name. The package verifier
/// orders definitions before their users, so a call can only point backwards.
pub(super) struct Definitions<'a> {
    pub(super) blocks: HashMap<&'a str, &'a Block>,
    pub(super) callees: HashMap<String, Prepared<BlockEvalGraph>>,
    functions: HashSet<&'a str>,
}

impl<'a> Definitions<'a> {
    pub(super) fn new(package: &'a Package) -> Self {
        let mut blocks = HashMap::new();
        let mut functions = HashSet::new();
        for member in &package.members {
            match member {
                PackageMember::Block(b) => {
                    blocks.insert(b.name.as_str(), b);
                }
                PackageMember::Function(f) => {
                    functions.insert(f.name.as_str());
                }
            }
        }
        Self {
            blocks,
            callees: HashMap::new(),
            functions,
        }
    }

    /// Block and function names live in separate namespaces in the input.
    pub(super) fn cycle_name(&self, name: &str) -> String {
        if !self.functions.contains(name) {
            return name.to_owned();
        }
        (0..=self.blocks.len() + self.functions.len())
            .map(|n| format!("{name}__cycle_{n}"))
            .find(|candidate| {
                !self.blocks.contains_key(candidate.as_str())
                    && !self.functions.contains(candidate.as_str())
            })
            .expect("more candidate cycle names than occupied member names")
    }
}

/// Estimate work local to a definition, excluding wiring and tuple packing.
fn local_cost(block: &Block) -> usize {
    block
        .nodes
        .iter()
        .filter(|node| {
            !matches!(
                node.payload,
                P::Nil
                    | P::InputPort { .. }
                    | P::OutputPort { .. }
                    | P::RegisterRead { .. }
                    | P::RegisterWrite { .. }
                    | P::InstantiationInput { .. }
                    | P::InstantiationOutput { .. }
                    | P::Tuple(_)
                    | P::TupleIndex { .. }
                    | P::Unop(Unop::Identity, _)
                    | P::Literal(_)
            )
        })
        .count()
}

/// Choose retained definitions in a reachable, verified hierarchy. Keeping
/// eventful graphs flat preserves instance-specific diagnostics and the order
/// in which independent effects fire. Array register updates must stay visible
/// to the root's indexed-write optimization.
pub(super) fn plan_block_inlining<'a>(package: &'a Package, top: &str) -> Vec<&'a Block> {
    const SMALL_BLOCK: usize = 8;
    const SINGLE_USE_BLOCK: usize = 128;
    let mut uses = HashMap::new();
    for member in &package.members {
        if member.graph().nodes.iter().any(|node| {
            matches!(
                node.payload,
                P::Assert { .. } | P::Trace { .. } | P::Cover { .. }
            )
        }) {
            return Vec::new();
        }
        if let PackageMember::Block(b) = member {
            for inst in &b.instantiations {
                *uses
                    .entry(inst.referenced_block().expect("modeled hierarchy"))
                    .or_insert(0) += 1;
            }
        }
    }
    let mut retained = Vec::new();
    let mut costs = HashMap::new();
    // A combinational child may also compute a row update on behalf of
    // a parent register. Preserve array-valued paths in that case.
    let has_array_registers = package.members.iter().any(|member| {
        matches!(member, PackageMember::Block(b) if b.registers.iter().any(|r| matches!(r.ty, Type::Array(_))))
    });
    let mut array_state = HashSet::new();
    for member in &package.members {
        let PackageMember::Block(block) = member else {
            continue;
        };
        if block.name == top {
            continue;
        }
        let name = block.name.as_str();
        let mut cost = local_cost(block);
        let mut has_array = block
            .registers
            .iter()
            .any(|r| matches!(r.ty, Type::Array(_)));
        for inst in &block.instantiations {
            let child = inst.referenced_block().expect("modeled hierarchy");
            has_array |= array_state.contains(child);
            cost = cost.saturating_add(costs[child]);
        }
        if has_array {
            array_state.insert(name);
        }
        let array_path = has_array
            || (has_array_registers
                && block
                    .output_ports()
                    .any(|r| matches!(block.port_type(r), Type::Array(_))));
        let limit = if uses[name] == 1 {
            SINGLE_USE_BLOCK
        } else {
            SMALL_BLOCK
        };
        if !array_path && cost > limit {
            retained.push(block);
            cost = 1;
        }
        costs.insert(name, cost);
    }
    retained
}

impl RegisterUpdate {
    /// Child result slots start with private output ports. The parent forwards
    /// only the write suffix, so translate each reset, data and enable index.
    fn rebase(&self, outputs: usize, base: usize) -> Self {
        let slot = |i| base + (i - outputs);
        Self {
            reset: self
                .reset
                .as_ref()
                .map(|(i, low, value)| (slot(*i), *low, value.clone())),
            writes: self
                .writes
                .iter()
                .map(|w| Write {
                    data: slot(w.data),
                    enable: w.enable.map(slot),
                    node_id: w.node_id,
                })
                .collect(),
        }
    }
}

impl BlockEvalGraphBuilder<'_, '_> {
    /// Pass the current inputs and the contiguous old register slice. The
    /// invoke occupies node_base, followed by one projection per result.
    pub(super) fn emit_call(
        &mut self,
        inst: &Instance<'_>,
        callee: &Prepared<BlockEvalGraph>,
        graph: &mut NodeGraph,
        fresh_id: &mut impl FnMut() -> Result<usize, &'static str>,
    ) -> Result<(), String> {
        let (parent, name) = inst.parent.expect("only child instances are calls");
        let caller = &self.instances[parent];
        let mut operands = Vec::with_capacity(callee.body.params.len());
        for input in &callee.inputs {
            let arg = caller
                .child_inputs
                .get(&(name, input.name.as_str()))
                .ok_or_else(|| {
                    format!(
                        "missing connection to input '{}' of instance '{}'",
                        input.name, inst.path
                    )
                })?;
            operands.push(caller.projected(*arg));
        }
        let start = self.register_params + inst.register_base;
        operands.extend((start..start + callee.registers.len()).map(|index| NodeRef { index }));
        debug_assert_eq!(graph.nodes.len(), inst.node_base);
        let tuple = NodeRef {
            index: inst.node_base,
        };
        graph.nodes.push(Node {
            name: None,
            pos: None,
            ty: Type::Tuple(
                callee
                    .body
                    .results
                    .iter()
                    .map(|r| Box::new(callee.body.get_node_ty(*r).clone()))
                    .collect(),
            ),
            text_id: fresh_id()?,
            payload: P::Invoke {
                to_apply: callee.body.name.clone(),
                operands,
            },
        });
        let base = self.result.len();
        for (index, &source) in callee.body.results.iter().enumerate() {
            if index >= callee.outputs.len() {
                self.result.push(NodeRef {
                    index: graph.nodes.len(),
                });
            }
            graph.nodes.push(Node {
                name: None,
                pos: None,
                ty: callee.body.get_node_ty(source).clone(),
                text_id: fresh_id()?,
                payload: P::TupleIndex { tuple, index },
            });
        }
        for (i, update) in callee.updates.iter().enumerate() {
            self.updates[inst.register_base + i] = update.rebase(callee.outputs.len(), base);
        }
        Ok(())
    }
}

/// Whole calls introduce false dependencies between otherwise independent
/// ports. On a failed schedule, expand the calls in cyclic components together.
/// A retry may expose further calls lower down the hierarchy.
pub(super) fn expand_feedback(
    graph: &NodeGraph,
    instances: &[Instance<'_>],
    inline: &mut HashSet<String>,
) -> Result<bool, String> {
    let calls: HashMap<_, _> = instances
        .iter()
        .filter(|i| i.callee.is_some())
        .map(|i| (i.node_base, &i.path))
        .collect();
    if calls.is_empty() {
        return Ok(false);
    }
    let before = inline.len();
    for component in get_sccs(graph, |_| []).map_err(|e| e.to_string())? {
        if component.cyclic {
            for node in component.nodes {
                if let Some(path) = calls.get(&node.index) {
                    inline.insert((*path).clone());
                }
            }
        }
    }
    Ok(inline.len() > before)
}
