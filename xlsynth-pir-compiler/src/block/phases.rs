// SPDX-License-Identifier: Apache-2.0

//! Bind the two independent PIR schedules to the same continuation layout.

use std::collections::HashMap;
use xlsynth_pir::ir::{NodeRef, Package, Type};
use xlsynth_pir_opt::passes::block_phases::{BlockPhase, BlockPhaseInput, split_block_phases};

use super::{CompiledBlock, LoweredBlock, ResultSlot, Store};
use crate::{
    Body, CompilerError, NativeValueLayout, NodeSchedule, PirFunctionCompiler, reachable_call_graph,
};

/// Compiled once, with independent event tables and memoization layouts.
/// A missing entry reuses an identical combined schedule.
pub(super) struct EventCode {
    pub(super) settle: Option<PirFunctionCompiler>,
    pub(super) commit: Option<PirFunctionCompiler>,
}

/// Propagate demand across shared block calls in definition order.
pub(super) fn compile(block: &CompiledBlock) -> Result<EventCode, CompilerError> {
    let top = &block.top;
    let calls = reachable_call_graph(Some(&block.package), Body::Block(top))?;
    let definitions = calls
        .postorder
        .iter()
        .filter_map(|name| {
            if name == &top.graph.name {
                Some(top)
            } else {
                top.children.get(name)
            }
        })
        .map(|b| BlockPhaseInput {
            graph: &b.graph,
            next: &b.next,
        })
        .collect::<Vec<_>>();
    let phases = split_block_phases(&block.package, &definitions, block.outputs().len())
        .map_err(CompilerError::InvalidFunction)?;
    let edge = &phases.commit[&top.graph.name];
    // Purely combinational blocks have no edge work. A state-only block
    // already computes exactly the requested edge.
    let pure = !top.writes_state && edge.graph.nodes.len() == edge.graph.params.len() + 1;
    let settle = if pure {
        block.tick_code()?;
        None
    } else {
        Some(compile_phase(
            top,
            &phases.settle_callees,
            phases.settle,
            /* commit= */ false,
        )?)
    };
    let commit = if block.outputs().is_empty() {
        block.tick_code()?;
        None
    } else {
        Some(compile_phase(
            top,
            &block.package,
            phases.commit,
            /* commit= */ true,
        )?)
    };
    Ok(EventCode { settle, commit })
}

/// Keep the existing top result layout. Settle writes the port prefix,
/// commit writes only edge operands, and each child returns just the fields
/// that are live in its phase. Neither phase reads the other's storage.
fn compile_phase(
    top: &LoweredBlock,
    package: &Package,
    mut phases: HashMap<String, BlockPhase>,
    commit: bool,
) -> Result<PirFunctionCompiler, CompilerError> {
    let entry = phases.remove(&top.graph.name).expect("split entry");
    let mut root = bind_phase(top, entry, commit, /* entry= */ true)?;
    for (name, phase) in phases {
        let child = bind_phase(&top.children[&name], phase, commit, /* entry= */ false)?;
        root.children.insert(name, child);
    }
    PirFunctionCompiler::compile_body(Some(package), Body::Block(&root), NodeSchedule::Interpreter)
}

/// Reattach native addresses after PIR compaction, accounting for repeated
/// results, child tuple projections and values shared across phases.
fn bind_phase(
    original: &LoweredBlock,
    phase: BlockPhase,
    commit: bool,
    entry: bool,
) -> Result<LoweredBlock, CompilerError> {
    let BlockPhase { graph, next, slots } = phase;
    let result_layout = if entry {
        original.result_layout.clone()
    } else {
        let ty = Type::Tuple(
            graph
                .results
                .iter()
                .map(|&r| Box::new(graph.get_node_ty(r).clone()))
                .collect(),
        );
        NativeValueLayout::from_type(&ty)?
    };
    let mut stores = HashMap::<NodeRef, Vec<Store>>::new();
    let mut result_slots = Vec::with_capacity(graph.results.len());
    for (old, slot) in slots.into_iter().enumerate() {
        if let Some(index) = slot {
            // Projection retains the order of the surviving results. Only the
            // entry shares the original field indices across both phases.
            debug_assert_eq!(index, result_slots.len());
            let original_slot = original.result_slots[old];
            result_slots.push(ResultSlot {
                destination: original_slot.destination,
                field_index: if entry {
                    original_slot.field_index
                } else {
                    index
                },
            });
            stores
                .entry(graph.results[index])
                .or_default()
                .push(Store::Result(index));
        }
    }
    if commit {
        // A single node can supply several registers and output ports.
        // Copy its set of register destinations exactly once.
        let mapping: HashMap<_, _> = original
            .next
            .iter()
            .copied()
            .zip(next.iter().copied())
            .collect();
        for (source, value) in mapping {
            for &store in original.stores.get(&source).into_iter().flatten() {
                if matches!(store, Store::Register(_)) {
                    stores.entry(value).or_default().push(store);
                }
            }
        }
    }
    Ok(LoweredBlock {
        children: HashMap::new(),
        writes_state: commit && original.writes_state,
        param_layouts: original.param_layouts.clone(),
        storage: original.storage.clone(),
        next,
        graph,
        events: if commit {
            original.events.clone()
        } else {
            Default::default()
        },
        result_slots,
        result_layout,
        stores,
    })
}
