// SPDX-License-Identifier: Apache-2.0

//! Plan explicit register writes and pack the ordinary and in-place state
//! banks. Each retained instance occupies a contiguous range in each bank.

use std::collections::HashMap;
use xlsynth_pir::ir::{Node, NodeGraph, NodePayload as P, NodeRef, Register, Type};
use xlsynth_pir::ir_utils::{allocate_node_id, max_node_text_id};

use super::{LoweredBlock, Store};
use crate::fused_graph::{FusedGraph, FusedOpRef};
use crate::{
    Body, CompilerError, NativeTupleFieldLayout, NativeValueLayout, compute_struct_layout,
    in_place_analysis, scheduler,
};

/// Register locations in snapshot order, separated by update strategy.
#[derive(Default)]
pub(crate) struct Storage {
    pub fields: Vec<NativeTupleFieldLayout>,
    pub in_place: Vec<bool>,
    pub has_in_place: bool,
}

/// A local register's graph nodes and its index in the expanded snapshot.
struct RegisterWrite {
    index: usize,
    old: NodeRef,
    sink: NodeRef,
}

/// Resolve the controls on the sole write, preserving the unit-valued sink
/// and its users. The reset select takes precedence over enable and hold.
fn resolve_write(
    graph: &mut NodeGraph,
    register: &Register,
    write: &RegisterWrite,
    active_low: Option<bool>,
    last_id: &mut usize,
) -> Result<NodeRef, CompilerError> {
    let P::RegisterWrite {
        arg,
        load_enable,
        reset,
        ..
    } = graph.get_node(write.sink).payload
    else {
        unreachable!("indexed register write")
    };
    if load_enable.is_none() && reset.is_none() {
        return Ok(arg);
    }
    let mut append = |payload| {
        let n = NodeRef {
            index: graph.nodes.len(),
        };
        graph.nodes.push(Node {
            text_id: allocate_node_id(last_id),
            ty: register.ty.clone(),
            payload,
            name: None,
            pos: None,
        });
        n
    };
    let mut value = arg;
    if let Some(selector) = load_enable
        && value != write.old
    {
        value = append(P::Sel {
            selector,
            cases: vec![write.old, value],
            default: None,
        });
    }
    if let Some(selector) = reset {
        let (Some(low), Some(image)) = (active_low, &register.reset_value) else {
            return Err(CompilerError::InvalidFunction(format!(
                "register '{}' requires reset metadata and a reset value",
                register.name
            )));
        };
        let literal = append(P::Literal(image.clone()));
        value = append(P::Sel {
            selector,
            cases: if low {
                vec![literal, value]
            } else {
                vec![value, literal]
            },
            default: None,
        });
    }
    graph.get_node_mut(write.sink).payload = P::RegisterWrite {
        register: register.name.clone(),
        arg: value,
        load_enable: None,
        reset: None,
    };
    Ok(value)
}

/// Resolve local writes and schedule all sinks before assigning physical
/// offsets. Retained callees have already planned their own registers.
pub(super) fn plan_register_storage(
    block: &mut LoweredBlock,
    register_indices: &[usize],
    children: &HashMap<String, LoweredBlock>,
) -> Result<(), CompilerError> {
    debug_assert_eq!(block.graph.registers.len(), register_indices.len());
    let count =
        register_indices.len() + block.calls.iter().map(|c| c.registers.len()).sum::<usize>();
    if count == 0 {
        return Ok(());
    }
    let mut local = Vec::with_capacity(register_indices.len());
    if !register_indices.is_empty() {
        // Resolve all references before appending control nodes to the graph.
        let accesses = block.graph.register_accesses();
        for (reg, &index) in block.graph.registers.iter().zip(register_indices) {
            let old = accesses
                .read(&reg.name)
                .map_err(CompilerError::InvalidFunction)?;
            let sink = accesses
                .unique_write(&reg.name)
                .map_err(CompilerError::InvalidFunction)?;
            local.push(RegisterWrite { index, old, sink });
        }
    }
    let mut candidates = HashMap::new();
    if !local.is_empty() {
        let active_low = block.graph.reset.as_ref().map(|reset| reset.active_low);
        let mut last_id = max_node_text_id(&block.graph.nodes);
        for (reg, write) in block.graph.registers.iter().zip(&local) {
            block
                .parameters
                .insert(write.old, block.input_count + write.index);
            block.sinks.push((write.sink, Store::Register(write.index)));
            let value =
                resolve_write(&mut block.graph.graph, reg, write, active_low, &mut last_id)?;
            if matches!(reg.ty, Type::Array(_) | Type::Bits(65..))
                && value != write.old
                && NativeValueLayout::from_type(&reg.ty)?.byte_count() != 0
            {
                candidates.insert(write.old.into(), value.into());
            }
        }
    }
    let mut in_place = vec![false; count];
    if !candidates.is_empty() {
        plan_updates(block, &local, candidates, &mut in_place)?;
    }
    block.storage.in_place = in_place;
    pack_banks(block, register_indices, children)
}

/// Only eliminate the store if the complete chain consumes this register.
/// The write remains a scheduled use of the data and produces its unit value.
fn plan_updates(
    block: &mut LoweredBlock,
    local: &[RegisterWrite],
    candidates: HashMap<FusedOpRef, FusedOpRef>,
    in_place: &mut [bool],
) -> Result<(), CompilerError> {
    let (mut graph, initial) = FusedGraph::build(Body::Block(block))?;
    graph.register_candidates = candidates;
    let order = scheduler::schedule(&graph, initial)?;
    let live = in_place_analysis::analyze_liveness(&graph, &order);
    let chains = in_place_analysis::RegisterChains::find(&graph, &order, &live);
    let mut reuse = HashMap::new();
    for write in local {
        let old = FusedOpRef::from(write.old);
        if let Some(&value) = graph.register_candidates.get(&old)
            && chains.bind(old, value, &mut reuse)
        {
            in_place[write.index] = true;
        }
    }
    let mut schedule = graph.finish_schedule(order, live);
    schedule.reuse = reuse;
    block.schedule = Some(schedule);
    Ok(())
}

/// A local register or a retained instance at its first snapshot index.
#[derive(Clone, Copy)]
enum Group<'a> {
    Local(&'a Type),
    Child {
        call: usize,
        child: &'a LoweredBlock,
    },
}

/// An all-in-place child still takes an empty ordinary bank at its entry
/// point. There is no need to allocate a field for it in the parent.
fn child_bank(child: &LoweredBlock, in_place: bool) -> Option<&NativeValueLayout> {
    let banks = &child.param_layouts[child.input_count..];
    match (banks, in_place) {
        ([mutable, _], true) => Some(mutable),
        ([.., ordinary], false) if !bank_fields(ordinary).is_empty() => Some(ordinary),
        _ => None,
    }
}

/// Both register banks use the same native field layout as PIR tuples.
fn bank_fields(layout: &NativeValueLayout) -> &[NativeTupleFieldLayout] {
    let NativeValueLayout::Tuple { fields, .. } = layout else {
        unreachable!("expected a register bank")
    };
    fields
}

/// Pack local fields and retained child layouts in snapshot order. Keep
/// each child's tail padding and rebase its registers onto the parent banks.
fn pack_banks(
    block: &mut LoweredBlock,
    register_indices: &[usize],
    children: &HashMap<String, LoweredBlock>,
) -> Result<(), CompilerError> {
    let storage = &mut block.storage;
    let mut groups = vec![None; storage.in_place.len()];
    for (reg, &index) in block.graph.registers.iter().zip(register_indices) {
        groups[index] = Some(Group::Local(&reg.ty));
    }
    for (call, instance) in block.calls.iter().enumerate() {
        let range = instance.registers.clone();
        if range.is_empty() {
            continue;
        }
        let child = &children[&instance.callee];
        if range.len() != child.storage.fields.len() || range.end > groups.len() {
            return Err(CompilerError::InvalidFunction(format!(
                "invalid register range for {}",
                instance.callee
            )));
        }
        groups[range.start] = Some(Group::Child { call, child });
        storage.in_place[range].copy_from_slice(&child.storage.in_place);
    }

    storage.has_in_place = storage.in_place.contains(&true);
    let pack = |in_place| {
        compute_struct_layout(groups.iter().enumerate().filter_map(|(index, group)| {
            match group.as_ref()? {
                Group::Local(ty) => {
                    (storage.in_place[index] == in_place).then(|| NativeValueLayout::from_type(ty))
                }
                Group::Child { child, .. } => child_bank(child, in_place).cloned().map(Ok),
            }
        }))
    };
    let current = pack(false)?;
    let in_place = storage.has_in_place.then(|| pack(true)).transpose()?;
    let mut ordinary = bank_fields(&current).iter();
    let mut mutable = in_place
        .as_ref()
        .map(bank_fields)
        .unwrap_or_default()
        .iter();
    storage.fields.reserve(groups.len());
    for group in groups.into_iter().flatten() {
        match group {
            Group::Local(_) => {
                let bank = if storage.in_place[storage.fields.len()] {
                    &mut mutable
                } else {
                    &mut ordinary
                };
                storage
                    .fields
                    .push(bank.next().expect("local register field").clone());
            }
            Group::Child { call, child } => {
                let instance = &mut block.calls[call];
                debug_assert_eq!(storage.fields.len(), instance.registers.start);
                if child_bank(child, false).is_some() {
                    instance.current_offset = ordinary.next().expect("child state").offset;
                }
                if child.storage.has_in_place {
                    instance.in_place_offset = mutable.next().expect("child in-place state").offset;
                }
                for (field, &updated) in child.storage.fields.iter().zip(&child.storage.in_place) {
                    let base = if updated {
                        instance.in_place_offset
                    } else {
                        instance.current_offset
                    };
                    storage.fields.push(NativeTupleFieldLayout {
                        layout: field.layout.clone(),
                        offset: base + field.offset,
                    });
                }
            }
        }
    }
    debug_assert_eq!(storage.fields.len(), storage.in_place.len());
    block.param_layouts.extend(in_place);
    block.param_layouts.push(current);
    Ok(())
}
