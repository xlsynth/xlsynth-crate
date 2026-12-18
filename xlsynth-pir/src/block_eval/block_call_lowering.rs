// SPDX-License-Identifier: Apache-2.0

//! Emit calls to shared blocks and identify calls that prevent scheduling.
//! A call samples its entire subtree. Only the root plan commits writes, after
//! the edge.

use std::collections::{HashMap, HashSet};

use super::block_eval_graph_builder::{
    BlockEvalGraph, BlockEvalGraphBuilder, Instance, Prepared, RegisterUpdate, Write,
};
use crate::ir::{Block, Node, NodeGraph, NodePayload as P, NodeRef, Package, PackageMember, Type};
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
