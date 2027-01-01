// SPDX-License-Identifier: Apache-2.0

//! Plan native register addresses and the stores that drive them. RAMs
//! with indexed writes use a single allocation and commit after validation.

use std::collections::HashMap;
use xlsynth_pir::block_eval::{BlockEvalGraph, BlockEventLayout, RegisterUpdate};
use xlsynth_pir::ir::{Node, NodeGraph, NodePayload as P, NodeRef, Type};

use super::{LoweredBlock, PackedRegister, Store, WriteCheck, rows};
use crate::{CompilerError, NativeTupleFieldLayout, NativeValueLayout};

/// Register locations in snapshot order and operands needed at commit time.
#[derive(Default)]
pub(super) struct Storage {
    pub fields: Vec<NativeTupleFieldLayout>,
    pub ram: Vec<bool>,
    pub deferred_ram_registers: Vec<usize>,
    pub write_fields: Vec<Option<NativeTupleFieldLayout>>,
}

impl Storage {
    pub(super) fn has_deferred_ram(&self) -> bool {
        !self.deferred_ram_registers.is_empty()
    }
}

/// Capture local conflict operands before removing register samples from
/// the results. Retained callees check their own registers.
fn build_write_checks(
    events: &BlockEventLayout,
    updates: &[RegisterUpdate],
    results: &[NodeRef],
) -> Vec<WriteCheck> {
    events
        .write_conflicts
        .iter()
        .map(|&index| {
            let update = &updates[index];
            let enables = update
                .writes
                .iter()
                .map(|write| {
                    let slot = write
                        .enable
                        .expect("verified multi-writer register requires enables");
                    (results[slot], write.node_id)
                })
                .collect();
            let reset = update
                .reset
                .as_ref()
                .map(|&(slot, low, _)| (results[slot], low));
            WriteCheck { enables, reset }
        })
        .collect()
}

/// Assign result space to ports and deferred RAM operands. Ordinary data
/// goes straight to its next-state address.
fn plan_result_storage(
    updates: &[RegisterUpdate],
    deferred_ram_writes: &[Option<Box<rows::Write>>],
    count: usize,
) -> (Storage, Vec<usize>) {
    let mut storage = Storage::default();
    let mut keep = vec![true; count];
    for (i, update) in updates.iter().enumerate() {
        let ram = update
            .writes
            .iter()
            .any(|w| deferred_ram_writes.get(w.data).is_some_and(Option::is_some));
        storage.ram.push(ram);
        if ram {
            storage.deferred_ram_registers.push(i);
        } else {
            if let Some((slot, ..)) = update.reset {
                keep[slot] = false;
            }
            for write in &update.writes {
                keep[write.data] = false;
                if let Some(enable) = write.enable {
                    keep[enable] = false;
                }
            }
        }
    }
    (
        storage,
        keep.iter()
            .enumerate()
            .filter_map(|(i, &keep)| keep.then_some(i))
            .collect(),
    )
}

/// Layout and result numbering needed when binding retained child calls.
pub(super) struct State {
    ty: Type,
    result: Type,
    storage: Storage,
    slots: Vec<Option<usize>>,
}

impl State {
    pub(super) fn into_storage(self) -> Storage {
        self.storage
    }
}

/// Replace the contiguous register arguments of each child with a view
/// starting at its first field. Only output ports still need
/// projections in the parent. Every invoke remains an effect root.
fn group_registers_by_instance<'a>(
    f: &mut NodeGraph,
    registers: &[NodeRef],
    states: &'a HashMap<String, State>,
) -> Result<Vec<Option<&'a State>>, CompilerError> {
    let mut children = vec![None; registers.len()];
    if states.is_empty() {
        return Ok(children);
    }
    let positions: HashMap<_, _> = registers.iter().enumerate().map(|(i, &r)| (r, i)).collect();
    let mut calls = HashMap::new();
    for (i, node) in f.nodes.iter_mut().enumerate() {
        let P::Invoke { to_apply, operands } = &mut node.payload else {
            continue;
        };
        let Some(child) = states.get(to_apply) else {
            continue;
        };
        let first = operands
            .len()
            .checked_sub(child.storage.fields.len())
            .ok_or_else(|| {
                CompilerError::InvalidFunction(format!("missing register arguments for {to_apply}"))
            })?;
        let args = &operands[first..];
        let Some(&base) = positions.get(&args[0]) else {
            return Err(CompilerError::InvalidFunction(format!(
                "missing state for {to_apply}"
            )));
        };
        if registers.get(base..base + args.len()) != Some(args) || children[base].is_some() {
            return Err(CompilerError::InvalidFunction(format!(
                "invalid register range for {to_apply}"
            )));
        }
        children[base] = Some(child);
        operands.truncate(first + 1);
        node.ty = child.result.clone();
        calls.insert(i, &child.slots);
    }
    for node in &mut f.nodes {
        if let P::TupleIndex { tuple, index } = &mut node.payload
            && let Some(samples) = calls.get(&tuple.index)
        {
            match samples[*index] {
                Some(new) => *index = new,
                None => node.payload = P::Nil,
            }
        }
    }
    Ok(children)
}

/// Use one base address for each storage class. Register reads bind directly
/// to a field of the corresponding native argument.
pub(super) fn plan_register_storage(
    mut graph: BlockEvalGraph,
    events: BlockEventLayout,
    updates: &[RegisterUpdate],
    deferred_ram_writes: &[Option<Box<rows::Write>>],
    id: &mut impl FnMut() -> usize,
    children: &HashMap<String, State>,
) -> Result<(LoweredBlock, State), CompilerError> {
    let input_count = graph.params.len() - updates.len();
    let (mut storage, kept) =
        plan_result_storage(updates, deferred_ram_writes, graph.results.len());
    let mut param_layouts = graph.params[..input_count]
        .iter()
        .map(|&n| NativeValueLayout::from_type(graph.get_node_ty(n)))
        .collect::<Result<Vec<_>, _>>()?;
    // Every operand of a register write follows the output ports. Deferred
    // RAM projection can append more operands, but preserves that prefix.
    let output_count = updates
        .iter()
        .flat_map(|u| {
            u.reset.iter().map(|r| r.0).chain(
                u.writes
                    .iter()
                    .flat_map(|w| std::iter::once(w.data).chain(w.enable)),
            )
        })
        .min()
        .unwrap_or(graph.results.len());
    let mut current = Vec::new();
    let mut ram = Vec::new();
    let registers = &graph.params[input_count..];
    let grouped = group_registers_by_instance(&mut graph.graph, registers, children)?;
    let mut groups = Vec::new();
    let mut i = 0;
    while i < registers.len() {
        let child = grouped[i];
        let fields = if storage.ram[i] {
            &mut ram
        } else {
            &mut current
        };
        let source = graph.graph.get_node_mut(registers[i]);
        if let Some(child) = child {
            source.ty = child.ty.clone();
        }
        fields.push(Box::new(source.ty.clone()));
        groups.push((i, child));
        i += child.map_or(1, |c| c.storage.fields.len());
    }
    let ty = Type::Tuple(current.clone());
    let mut next = Vec::new();
    let mut destinations = Vec::new();
    if !registers.is_empty() {
        let fields = |types| -> Result<_, CompilerError> {
            let layout = NativeValueLayout::from_type(&Type::Tuple(types))?;
            let NativeValueLayout::Tuple { fields, .. } = &layout else {
                unreachable!("constructed tuple layout")
            };
            Ok((fields.clone().into_iter(), layout))
        };
        let (mut ram_fields, ram_layout) = fields(ram)?;
        if storage.has_deferred_ram() {
            param_layouts.push(ram_layout);
        }
        let (mut current_fields, current_layout) = fields(current)?;
        param_layouts.push(current_layout);
        for (i, child) in groups {
            let n = registers[i];
            let field = if storage.ram[i] {
                ram_fields.next().expect("RAM field")
            } else {
                let field = current_fields.next().expect("ordinary field");
                if let Some(child) = child {
                    // The first source now denotes the subtuple; its remaining
                    // reads are unreachable. Preserve public snapshot order.
                    // The first register begins at the subtuple base.
                    debug_assert_eq!(child.storage.fields[0].offset, 0);
                    for reg in &child.storage.fields {
                        let offset = field.offset + reg.offset;
                        storage.fields.push(NativeTupleFieldLayout {
                            layout: reg.layout.clone(),
                            offset,
                        });
                    }
                    continue;
                }
                let value = next_value(&mut graph.graph, n, &updates[i], &graph.results, id);
                next.push(value);
                destinations.push(i);
                field
            };
            storage.fields.push(field);
        }
    }
    let write_checks = build_write_checks(&events, updates, &graph.results);
    let operands = std::mem::take(&mut graph.results);
    graph.results = kept.iter().map(|&i| operands[i]).collect();
    let types = graph
        .results
        .iter()
        .map(|&r| Box::new(graph.get_node_ty(r).clone()))
        .collect();
    let result = Type::Tuple(types);
    let result_layout = NativeValueLayout::from_type(&result)?;
    let NativeValueLayout::Tuple { fields, .. } = &result_layout else {
        unreachable!("constructed result layout")
    };
    let mut stores = HashMap::<_, Vec<_>>::new();
    if storage.has_deferred_ram() {
        storage.write_fields.resize(operands.len(), None);
    }
    for (slot, ((&source, &index), field)) in
        graph.results.iter().zip(&kept).zip(fields).enumerate()
    {
        stores.entry(source).or_default().push(Store::Result(slot));
        if storage.has_deferred_ram() {
            storage.write_fields[index] = Some(field.clone());
        }
    }
    for (&n, index) in next.iter().zip(destinations) {
        stores.entry(n).or_default().push(Store::Register(index));
    }
    let mut slots = vec![None; operands.len()];
    for (new, &old) in kept.iter().enumerate() {
        slots[old] = Some(new);
    }
    Ok((
        LoweredBlock {
            children: HashMap::new(),
            input_count,
            output_count,
            registers: storage
                .fields
                .iter()
                .zip(&storage.ram)
                .map(|(field, &deferred)| PackedRegister {
                    offset: field.offset,
                    deferred,
                })
                .collect(),
            next,
            write_checks,
            param_layouts,
            events,
            graph,
            result_layout,
            stores,
        },
        State {
            ty,
            result,
            storage,
            slots,
        },
    ))
}

/// Resolve a register into one value, including holds on disabled
/// writes. A conflict invalidates the whole candidate buffer at the edge.
fn next_value(
    f: &mut NodeGraph,
    old: NodeRef,
    update: &RegisterUpdate,
    samples: &[NodeRef],
    id: &mut impl FnMut() -> usize,
) -> NodeRef {
    let ty = f.get_node_ty(old).clone();
    let mut push = |payload| -> NodeRef {
        let n = NodeRef {
            index: f.nodes.len(),
        };
        f.nodes.push(Node {
            name: None,
            pos: None,
            ty: ty.clone(),
            text_id: id(),
            payload,
        });
        n
    };
    let mut value = old;
    for w in &update.writes {
        let data = samples[w.data];
        value = if let Some(enable) = w.enable {
            push(P::Sel {
                selector: samples[enable],
                cases: vec![value, data],
                default: None,
            })
        } else {
            data
        };
    }
    if let Some((reset, low, literal)) = &update.reset {
        let reset_value = push(P::Literal(literal.clone()));
        let cases = if *low {
            vec![reset_value, value]
        } else {
            vec![value, reset_value]
        };
        value = push(P::Sel {
            selector: samples[*reset],
            cases,
            default: None,
        });
    }
    value
}
