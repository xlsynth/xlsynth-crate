// SPDX-License-Identifier: Apache-2.0

//! Plan native register addresses and the stores that drive them. RAMs
//! with indexed writes share a separate, mutable state bank.

use std::collections::HashMap;
use xlsynth_pir::block_eval::{BlockEvalGraph, BlockEventLayout, RegisterUpdate};
use xlsynth_pir::ir::{Node, NodeGraph, NodePayload as P, NodeRef, Type};

use super::{LoweredBlock, PackedRegister, Store, WriteCheck, terminal_writes};
use crate::{CompilerError, NativeTupleFieldLayout, NativeValueLayout};

/// Register locations in snapshot order, separated by update strategy.
#[derive(Default)]
pub(super) struct Storage {
    pub fields: Vec<NativeTupleFieldLayout>,
    pub in_place: Vec<bool>,
    pub has_in_place: bool,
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

/// Layout and result numbering needed when binding retained child calls.
pub(super) struct State {
    ty: Type,
    result: Type,
    storage: Storage,
    output_count: usize,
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
        calls.insert(i, child.output_count);
    }
    for node in &mut f.nodes {
        if let P::TupleIndex { tuple, index } = &mut node.payload
            && let Some(&count) = calls.get(&tuple.index)
            && *index >= count
        {
            // The child now writes the register directly. Only public ports
            // retain a corresponding tuple element in the call result.
            node.payload = P::Nil;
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
    projection: terminal_writes::Projection,
    id: &mut impl FnMut() -> usize,
    children: &HashMap<String, State>,
) -> Result<(LoweredBlock, State), CompilerError> {
    let input_count = graph.params.len() - updates.len();
    let mut storage = Storage {
        fields: Vec::new(),
        in_place: vec![false; updates.len()],
        has_in_place: false,
    };
    let terminal = projection.bind(&mut graph, &mut storage.in_place);
    storage.has_in_place = storage.in_place.contains(&true);
    let mut param_layouts = graph.params[..input_count]
        .iter()
        .map(|&n| NativeValueLayout::from_type(graph.get_node_ty(n)))
        .collect::<Result<Vec<_>, _>>()?;
    // Register operands follow the public output ports.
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
    let mut in_place = Vec::new();
    let registers = &graph.params[input_count..];
    let grouped = group_registers_by_instance(&mut graph.graph, registers, children)?;
    let mut groups = Vec::new();
    let mut i = 0;
    while i < registers.len() {
        let child = grouped[i];
        let fields = if storage.in_place[i] {
            &mut in_place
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
        let (mut in_place_fields, in_place_layout) = fields(in_place)?;
        if storage.has_in_place {
            param_layouts.push(in_place_layout);
        }
        let (mut current_fields, current_layout) = fields(current)?;
        param_layouts.push(current_layout);
        for (i, child) in groups {
            let n = registers[i];
            let field = if storage.in_place[i] {
                in_place_fields.next().expect("RAM field")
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
    graph.results.truncate(output_count);
    let types = graph
        .results
        .iter()
        .map(|&r| Box::new(graph.get_node_ty(r).clone()))
        .collect();
    let result = Type::Tuple(types);
    let result_layout = NativeValueLayout::from_type(&result)?;
    let mut stores = HashMap::<_, Vec<_>>::new();
    for (slot, &source) in graph.results.iter().enumerate() {
        stores.entry(source).or_default().push(Store::Result(slot));
    }
    for (&n, index) in next.iter().zip(destinations) {
        stores.entry(n).or_default().push(Store::Register(index));
    }
    Ok((
        LoweredBlock {
            children: HashMap::new(),
            input_count,
            terminal,
            registers: storage
                .fields
                .iter()
                .zip(&storage.in_place)
                .map(|(field, &in_place)| PackedRegister {
                    offset: field.offset,
                    in_place,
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
            output_count,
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
