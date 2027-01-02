// SPDX-License-Identifier: Apache-2.0

//! Plan explicit register writes and pack the ordinary and in-place state
//! banks. Each retained instance occupies a contiguous range in each bank.

use std::collections::HashMap;
use xlsynth_pir::ir::{Node, NodeGraph, NodePayload as P, NodeRef, Register, Type};
use xlsynth_pir::ir_utils::{allocate_node_id, max_node_text_id};

use super::{LoweredBlock, PackedRegister, Store};
use crate::fused_graph::FusedGraph;
use crate::{
    Body, CompilerError, NativeTupleFieldLayout, NativeValueLayout, in_place_analysis, scheduler,
};

/// Register locations in snapshot order, separated by update strategy.
#[derive(Default)]
pub(super) struct Storage {
    pub fields: Vec<NativeTupleFieldLayout>,
    pub in_place: Vec<bool>,
    pub has_in_place: bool,
}

/// A retained definition supplies its bank types and offsets to every caller.
pub(super) struct State {
    current: Type,
    in_place: Option<Type>,
    storage: Storage,
}

impl State {
    pub(super) fn into_storage(self) -> Storage {
        self.storage
    }

    /// An all-in-place subtree contributes no fields to the ordinary bank.
    fn has_current_registers(&self) -> bool {
        matches!(&self.current, Type::Tuple(fields) if !fields.is_empty())
    }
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
    children: &HashMap<String, State>,
) -> Result<State, CompilerError> {
    debug_assert_eq!(block.graph.registers.len(), register_indices.len());
    let count =
        register_indices.len() + block.calls.iter().map(|c| c.registers.len()).sum::<usize>();
    let mut storage = Storage {
        fields: Vec::with_capacity(count),
        in_place: vec![false; count],
        has_in_place: false,
    };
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
                candidates.insert(write.old, value);
            }
        }
    }
    if !candidates.is_empty() {
        plan_updates(block, &mut storage, &local, candidates)?;
    }
    pack_banks(block, register_indices, children, storage)
}

/// Only eliminate the store if the complete chain consumes this register.
/// The write remains a scheduled use of the data and produces its unit value.
fn plan_updates(
    block: &mut LoweredBlock,
    storage: &mut Storage,
    local: &[RegisterWrite],
    candidates: HashMap<NodeRef, NodeRef>,
) -> Result<(), CompilerError> {
    let (mut graph, initial) = FusedGraph::build(Body::Block(block))?;
    graph.register_candidates = candidates;
    let order = scheduler::schedule(&graph, initial)?;
    let live = in_place_analysis::analyze_liveness(&graph, &order);
    let chains = in_place_analysis::RegisterChains::find(&graph, &order, &live);
    let mut reuse = HashMap::new();
    for write in local {
        if let Some(&value) = graph.register_candidates.get(&write.old)
            && chains.bind(write.old, value, &mut reuse)
        {
            storage.in_place[write.index] = true;
        }
    }
    let mut schedule = graph.finish_schedule(order, live);
    schedule.reuse = reuse;
    block.schedule = Some(schedule);
    Ok(())
}

/// One field per local register or per retained instance that uses a bank.
#[derive(Clone, Copy)]
enum Group<'a> {
    Local(&'a Type),
    Child { call: usize, state: &'a State },
}

/// Each physical bank is a native tuple of local registers and child banks.
fn bank_fields(layout: &NativeValueLayout) -> &[NativeTupleFieldLayout] {
    let NativeValueLayout::Tuple { fields, .. } = layout else {
        unreachable!("constructed tuple layout")
    };
    fields
}

/// Preserve snapshot order even when inlining puts a local register after a
/// retained instance. Each child bank is one nested tuple, including padding.
fn pack_banks(
    block: &mut LoweredBlock,
    register_indices: &[usize],
    children: &HashMap<String, State>,
    mut storage: Storage,
) -> Result<State, CompilerError> {
    let mut groups = vec![None; storage.in_place.len()];
    for (reg, &index) in block.graph.registers.iter().zip(register_indices) {
        groups[index] = Some(Group::Local(&reg.ty));
    }
    for (call, instance) in block.calls.iter().enumerate() {
        if instance.registers.is_empty() {
            continue;
        }
        let state = children.get(&instance.callee).ok_or_else(|| {
            CompilerError::InvalidFunction(format!("missing state for {}", instance.callee))
        })?;
        let range = instance.registers.clone();
        if range.len() != state.storage.fields.len() || range.end > groups.len() {
            return Err(CompilerError::InvalidFunction(format!(
                "invalid register range for {}",
                instance.callee
            )));
        }
        groups[range.start] = Some(Group::Child { call, state });
        storage.in_place[range].copy_from_slice(&state.storage.in_place);
    }

    let mut current = Vec::new();
    let mut in_place = Vec::new();
    for (i, group) in groups.iter().enumerate() {
        match group {
            Some(Group::Local(ty)) => {
                let bank = if storage.in_place[i] {
                    &mut in_place
                } else {
                    &mut current
                };
                bank.push(Box::new((*ty).clone()));
            }
            Some(Group::Child { state, .. }) => {
                if state.has_current_registers() {
                    current.push(Box::new(state.current.clone()));
                }
                if let Some(ty) = &state.in_place {
                    in_place.push(Box::new(ty.clone()));
                }
            }
            None => {
                // Interior of a child range, already included in its tuple.
            }
        }
    }
    storage.has_in_place = !in_place.is_empty();
    let current = Type::Tuple(current);
    let in_place = storage.has_in_place.then_some(Type::Tuple(in_place));
    if !groups.is_empty() {
        // Even a wholly in-place block takes an empty current bank.
        let current_layout = NativeValueLayout::from_type(&current)?;
        let in_place_layout = in_place
            .as_ref()
            .map(NativeValueLayout::from_type)
            .transpose()?;
        let mut current_fields = bank_fields(&current_layout).iter();
        let mut in_place_fields = in_place_layout
            .as_ref()
            .map(bank_fields)
            .unwrap_or_default()
            .iter();
        for group in groups.into_iter().flatten() {
            match group {
                Group::Local(_) => {
                    let index = storage.fields.len();
                    let bank = if storage.in_place[index] {
                        &mut in_place_fields
                    } else {
                        &mut current_fields
                    };
                    storage
                        .fields
                        .push(bank.next().expect("local register field").clone());
                }
                Group::Child { call, state } => {
                    let instance = &mut block.calls[call];
                    debug_assert_eq!(storage.fields.len(), instance.registers.start);
                    if state.has_current_registers() {
                        instance.current_offset =
                            current_fields.next().expect("child state").offset;
                    }
                    if state.in_place.is_some() {
                        instance.in_place_offset =
                            in_place_fields.next().expect("child in-place state").offset;
                    }
                    for (reg, &mutable) in state.storage.fields.iter().zip(&state.storage.in_place)
                    {
                        let base = if mutable {
                            instance.in_place_offset
                        } else {
                            instance.current_offset
                        };
                        storage.fields.push(NativeTupleFieldLayout {
                            layout: reg.layout.clone(),
                            offset: base + reg.offset,
                        });
                    }
                }
            }
        }
        debug_assert_eq!(storage.fields.len(), storage.in_place.len());
        block.param_layouts.extend(in_place_layout);
        block.param_layouts.push(current_layout);
    }
    block.registers = storage
        .fields
        .iter()
        .zip(&storage.in_place)
        .map(|(field, &in_place)| PackedRegister {
            offset: field.offset,
            in_place,
        })
        .collect();
    Ok(State {
        current,
        in_place,
        storage,
    })
}
