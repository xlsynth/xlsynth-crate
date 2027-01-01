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
    current: Type,
    in_place: Option<Type>,
    result: Type,
    storage: Storage,
    output_count: usize,
}

impl State {
    pub(super) fn into_storage(self) -> Storage {
        self.storage
    }

    /// An all-in-place subtree contributes no fields to the ordinary bank.
    fn has_current_registers(&self) -> bool {
        matches!(&self.current, Type::Tuple(fields) if !fields.is_empty())
    }

    /// Reuse the first register read of each bank as the base pointer for
    /// this instance. The parent has no other uses of the child's registers.
    fn bank_operands(
        &self,
        graph: &mut NodeGraph,
        registers: &[NodeRef],
        empty: &mut Option<NodeRef>,
        id: &mut impl FnMut() -> usize,
    ) -> [Option<NodeRef>; 2] {
        let mut view = |in_place: bool, ty: &Type| {
            let index = self.storage.in_place.iter().position(|&b| b == in_place)?;
            debug_assert_eq!(self.storage.fields[index].offset, 0);
            let source = registers[index];
            graph.get_node_mut(source).ty = ty.clone();
            Some(source)
        };
        let in_place = self
            .in_place
            .as_ref()
            .map(|ty| view(true, ty).expect("in-place register"));
        let current = view(false, &self.current).unwrap_or_else(|| {
            // Every stateful call has a current-state argument. Share one
            // empty tuple across all calls with exclusively in-place state.
            *empty.get_or_insert_with(|| {
                let source = NodeRef {
                    index: graph.nodes.len(),
                };
                graph.nodes.push(Node {
                    name: None,
                    pos: None,
                    text_id: id(),
                    ty: Type::Tuple(vec![]),
                    payload: P::Tuple(vec![]),
                });
                source
            })
        });
        [in_place, Some(current)]
    }
}

/// Replace each child's register arguments with its packed bank pointers.
/// Only output ports still need projections in the parent.
fn group_registers_by_instance<'a>(
    f: &mut NodeGraph,
    registers: &[NodeRef],
    states: &'a HashMap<String, State>,
    id: &mut impl FnMut() -> usize,
) -> Result<Vec<Option<&'a State>>, CompilerError> {
    let mut children = vec![None; registers.len()];
    if states.is_empty() {
        return Ok(children);
    }
    let positions: HashMap<_, _> = registers.iter().enumerate().map(|(i, &r)| (r, i)).collect();
    let mut calls = HashMap::new();
    let mut empty = None;
    for i in 0..f.nodes.len() {
        let node = &f.nodes[i];
        let P::Invoke { to_apply, operands } = &node.payload else {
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
        let banks = child.bank_operands(f, &registers[base..base + args.len()], &mut empty, id);
        let node = &mut f.nodes[i];
        let P::Invoke { operands, .. } = &mut node.payload else {
            unreachable!()
        };
        operands.truncate(first);
        operands.extend(banks.into_iter().flatten());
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
    let grouped = group_registers_by_instance(&mut graph.graph, registers, children, id)?;
    let mut groups = Vec::new();
    let mut i = 0;
    while i < registers.len() {
        let child = grouped[i];
        groups.push((i, child));
        if let Some(child) = child {
            let end = i + child.storage.fields.len();
            storage.in_place[i..end].copy_from_slice(&child.storage.in_place);
            if child.has_current_registers() {
                current.push(Box::new(child.current.clone()));
            }
            if let Some(ty) = &child.in_place {
                in_place.push(Box::new(ty.clone()));
            }
            i = end;
        } else {
            let fields = if storage.in_place[i] {
                &mut in_place
            } else {
                &mut current
            };
            fields.push(Box::new(graph.get_node_ty(registers[i]).clone()));
            i += 1;
        }
    }
    storage.has_in_place = !in_place.is_empty();
    let current = Type::Tuple(current);
    let in_place = storage.has_in_place.then_some(Type::Tuple(in_place));
    let mut next = Vec::new();
    let mut destinations = Vec::new();
    if !registers.is_empty() {
        let mut add_bank = |ty: &Type| -> Result<_, CompilerError> {
            let layout = NativeValueLayout::from_type(ty)?;
            let NativeValueLayout::Tuple { fields, .. } = &layout else {
                unreachable!("constructed tuple layout")
            };
            let fields = fields.clone().into_iter();
            param_layouts.push(layout);
            Ok(fields)
        };
        let mut in_place_fields = in_place
            .as_ref()
            .map(&mut add_bank)
            .transpose()?
            .unwrap_or_default();
        let mut current_fields = add_bank(&current)?;
        for (i, child) in groups {
            if let Some(child) = child {
                // Keep snapshot order while rebasing each class independently.
                // The child writes its own next state and in-place registers.
                let current_base = child
                    .has_current_registers()
                    .then(|| current_fields.next().expect("child state").offset);
                let in_place_base = child
                    .in_place
                    .as_ref()
                    .map(|_| in_place_fields.next().expect("child in-place state").offset);
                for (reg, &mutable) in child.storage.fields.iter().zip(&child.storage.in_place) {
                    let base = if mutable {
                        in_place_base.expect("in-place bank")
                    } else {
                        current_base.expect("ordinary bank")
                    };
                    storage.fields.push(NativeTupleFieldLayout {
                        layout: reg.layout.clone(),
                        offset: base + reg.offset,
                    });
                }
                continue;
            }
            let field = if storage.in_place[i] {
                in_place_fields.next().expect("RAM field")
            } else {
                let value = next_value(
                    &mut graph.graph,
                    registers[i],
                    &updates[i],
                    &graph.results,
                    id,
                );
                next.push(value);
                destinations.push(i);
                current_fields.next().expect("ordinary field")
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
            current,
            in_place,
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
