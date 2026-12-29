// SPDX-License-Identifier: Apache-2.0

//! Keep a shared calculation in one Lean definition when several signal
//! groups consume it. The original graph still defines the full evaluation.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use anyhow::Result;
use xlsynth_pir::ir::{Block, NodePayload, NodeRef, Type};
use xlsynth_pir::ir_utils;

use super::{
    BlockContext, CallTargets, Group, Model, Segments, identifier, lean_type, source_record_value,
};
use crate::block::raw;

/// One pure calculation with a single result shared across output groups.
pub(super) struct Common {
    result: NodeRef,
    inputs: BTreeSet<String>,
    order: Vec<NodeRef>,
}

/// Walk backwards from the groups. Where distinct consumers meet, make
/// that wire a new consumer of its operands. This cuts the shared cone
/// at its root without cutting every gate along a shared path.
fn shared_roots(graph: &Block, groups: &[Group], order: &[NodeRef]) -> Vec<NodeRef> {
    if groups.len() < 2 {
        return Vec::new();
    }
    #[derive(Clone, Copy, PartialEq)]
    enum Use {
        Local(usize),
        Shared,
    }
    let mut uses = vec![None; graph.nodes.len()];
    let record = |slot: &mut Option<Use>, user| {
        *slot = Some(match *slot {
            None => user,
            Some(old) if old == user => user,
            Some(_) => Use::Shared,
        });
    };
    for (g, group) in groups.iter().enumerate() {
        for &port in &group.ports {
            record(&mut uses[graph.output_value(port).index], Use::Local(g));
        }
    }
    let mut roots = Vec::new();
    for &r in order.iter().rev() {
        let Some(user) = uses[r.index] else { continue };
        let operands = ir_utils::operands(&graph.get_node(r).payload);
        if operands.is_empty() {
            continue;
        }
        let owner = match user {
            Use::Shared => {
                roots.push(r);
                Use::Local(groups.len() + roots.len())
            }
            local => local,
        };
        for arg in operands {
            record(&mut uses[arg.index], owner);
        }
    }
    roots.reverse();
    roots
}

impl Model {
    /// Whole-node cycles and extra incoming ports require field lowering.
    /// Rank the original graph once. Each common wire then depends on only
    /// the incoming ports of its own cone and the current state.
    pub(super) fn schedule(&mut self, graph: &Block, namespace: &str) -> bool {
        if ir_utils::verify_no_cycle(graph).is_err() {
            return false;
        }
        self.order = ir_utils::get_topological_nodes(&graph.nodes);
        let mut rank = vec![0; graph.nodes.len()];
        for (n, wire) in self.order.iter().enumerate() {
            rank[wire.index] = n;
        }
        let ports: BTreeMap<_, _> = graph
            .input_ports()
            .map(|p| (graph.port_name(p), p))
            .collect();
        let mut seen = vec![0; graph.nodes.len()];
        let mut visit = 0;
        let mut cone = |mut pending: Vec<NodeRef>, calls: &BTreeMap<usize, Vec<NodeRef>>| {
            visit += 1;
            let mut inputs = BTreeSet::new();
            let mut wires = Vec::new();
            while let Some(r) = pending.pop() {
                if seen[r.index] == visit {
                    continue;
                }
                seen[r.index] = visit;
                wires.push(r);
                if let Some(args) = calls.get(&r.index) {
                    pending.extend(args);
                } else {
                    let op = &graph.get_node(r).payload;
                    if let NodePayload::InputPort { name, .. } = op {
                        inputs.insert(name.clone());
                    }
                    pending.extend(ir_utils::operands(op));
                }
            }
            wires.sort_unstable_by_key(|r| rank[r.index]);
            (inputs, wires)
        };
        let mut calls = BTreeMap::new();
        let mut common = Vec::new();
        for result in shared_roots(graph, &self.groups, &self.order) {
            let (inputs, order) = cone(vec![result], &calls);
            let n = result.index;
            calls.insert(n, inputs.iter().map(|name| ports[name.as_str()]).collect());
            common.push(Common {
                result,
                inputs,
                order,
            });
        }
        for group in &mut self.groups {
            let roots = group.ports.iter().map(|&p| graph.output_value(p)).collect();
            let (used, order) = cone(roots, &calls);
            if !used.is_subset(&group.inputs) {
                return false;
            }
            group.order = order;
        }
        // A failed attempt must not leave common-wire calls in the retry.
        for part in &common {
            let n = part.result.index;
            self.targets.insert(
                format!("common {n}"),
                format!("_root_.{namespace}.wire{n} q"),
            );
        }
        self.common = common;
        true
    }

    /// Check the assembled early outputs against the full evaluation once
    /// per block. Parents apply signals_eq without unfolding the child.
    pub(in crate::block::raw) fn write_signals(
        &self,
        out: &mut String,
        calls: CallTargets<'_>,
        block: &BlockContext<'_>,
        names: &[String],
    ) -> Result<()> {
        let ports: BTreeMap<_, _> = block
            .graph
            .input_ports()
            .map(|p| (block.graph.port_name(p), p))
            .collect();
        let mut view = BlockContext {
            package_name: block.package_name,
            file_table: block.file_table,
            graph: Cow::Borrowed(&*block.graph),
            source_block: block.source_block,
            helpers: Vec::new(),
        };
        let emit = |out: &mut String,
                    view: &BlockContext<'_>,
                    name: &str,
                    inputs: &BTreeSet<String>,
                    wires: &[NodeRef],
                    results: &[NodeRef],
                    tuple: Option<Type>|
         -> Result<()> {
            let mut binders = String::new();
            let mut params = BTreeMap::new();
            for (index, port) in inputs.iter().enumerate() {
                let ty = lean_type(view.graph.port_type(ports[port.as_str()]))?;
                write!(binders, " (arg{index} : {ty})")?;
                params.insert(port.clone(), format!("arg{index}"));
            }
            let calls = CallTargets {
                inputs: Some(&params),
                ..calls
            };
            let plan = Segments::for_order(view, wires, results);
            let args = if let Some(plan) = &plan {
                writeln!(out, "namespace Cone{name}\n")?;
                raw::write_stages(out, calls, view, plan, names)?
            } else {
                String::new()
            };
            let ty = tuple
                .as_ref()
                .unwrap_or_else(|| view.graph.get_node_ty(results[0]));
            writeln!(
                out,
                "def {name} (q : State){binders} : {} :=",
                lean_type(ty)?
            )?;
            let value = raw::write_equations(out, calls, view, plan.as_ref(), &args, names, wires)?;
            let result = if tuple.is_some() {
                let mut result = "()".to_owned();
                for &r in results.iter().rev() {
                    result = format!("({}, {result})", value(r)?);
                }
                result
            } else {
                value(results[0])?
            };
            writeln!(out, "  {result}\n")?;
            if plan.is_some() {
                writeln!(
                    out,
                    "end Cone{name}\n\nabbrev {name} := Cone{name}.{name}\n"
                )?;
            }
            Ok(())
        };
        for part in &self.common {
            let n = part.result.index;
            emit(
                out,
                &view,
                &format!("wire{n}"),
                &part.inputs,
                &part.order,
                &[part.result],
                None,
            )?;
            view.graph.to_mut().nodes[n].payload = NodePayload::Invoke {
                to_apply: format!("common {n}"),
                operands: part
                    .inputs
                    .iter()
                    .map(|name| ports[name.as_str()])
                    .collect(),
            };
        }
        let graph = &*view.graph;
        let mut apply = String::from("def signals (q : State) (x : Input) : Output :=\n");
        let mut selected = BTreeMap::new();
        for (g, group) in self.groups.iter().enumerate() {
            let results: Vec<_> = group.ports.iter().map(|&p| graph.output_value(p)).collect();
            emit(
                out,
                &view,
                &format!("signals{g}"),
                &group.inputs,
                &group.order,
                &results,
                Some(group.ty(graph)),
            )?;
            write!(apply, "  let group{g} := signals{g} q")?;
            for name in &group.inputs {
                write!(apply, " x.{}", identifier(name)?)?;
            }
            apply.push('\n');
            for (i, p) in group.ports.iter().enumerate() {
                selected.insert(p.index, format!("group{g}{}.1", ".2".repeat(i)));
            }
        }
        let fields = graph
            .output_ports()
            .map(|p| Ok((identifier(graph.port_name(p))?, selected[&p.index].clone())))
            .collect::<Result<Vec<_>>>()?;
        out.push_str(&apply);
        writeln!(out, "  {}\n", source_record_value(&fields))?;
        out.push_str(
            "theorem signals_eq (q : State) (x : Input) : signals q x = observe q x := rfl\n\n",
        );
        Ok(())
    }
}
