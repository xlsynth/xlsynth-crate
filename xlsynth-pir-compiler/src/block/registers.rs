// SPDX-License-Identifier: Apache-2.0

//! Plan native register addresses and the stores that drive them. RAMs
//! with indexed writes share a separate, mutable state bank.

use std::collections::{HashMap, HashSet};
use xlsynth_pir::block_eval::{BlockEvalGraph, BlockEventLayout, RegisterUpdate};
use xlsynth_pir::ir::{Node, NodeGraph, NodePayload as P, NodeRef, Type};

use super::{LoweredBlock, PackedRegister, Store, WriteCheck};
use crate::conditional_updates::update_operands;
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
    id: &mut impl FnMut() -> usize,
    children: &HashMap<String, State>,
) -> Result<(LoweredBlock, State), CompilerError> {
    let input_count = graph.params.len() - updates.len();
    let mut storage = Storage {
        fields: Vec::new(),
        in_place: vec![false; updates.len()],
        has_in_place: false,
    };
    let param_layouts = graph.params[..input_count]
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
    // Resolve logical register writes before choosing native addresses. Child
    // instances already made their decisions, including which banks they use.
    let registers = &graph.params[input_count..];
    let grouped = group_registers_by_instance(&mut graph.graph, registers, children, id)?;
    let mut groups = Vec::new();
    let mut local = Vec::new();
    let mut i = 0;
    while i < registers.len() {
        let child = grouped[i];
        groups.push((i, child));
        if let Some(child) = child {
            i += child.storage.fields.len();
        } else {
            local.push(next_value(
                &mut graph.graph,
                i,
                registers[i],
                &updates[i],
                &graph.results,
                id,
            ));
            i += 1;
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
    let mut block = LoweredBlock {
        children: HashMap::new(),
        input_count,
        schedule: None,
        registers: Vec::new(),
        next: local.iter().map(|w| w.result).collect(),
        write_checks,
        param_layouts,
        events,
        graph,
        result_layout,
        stores,
    };
    plan_updates(&mut block, &mut storage, &local)?;

    // Only now are bank membership and offsets known.
    let mut current = Vec::new();
    let mut in_place = Vec::new();
    for &(i, child) in &groups {
        if let Some(child) = child {
            let end = i + child.storage.fields.len();
            storage.in_place[i..end].copy_from_slice(&child.storage.in_place);
            if child.has_current_registers() {
                current.push(Box::new(child.current.clone()));
            }
            if let Some(ty) = &child.in_place {
                in_place.push(Box::new(ty.clone()));
            }
        } else {
            let fields = if storage.in_place[i] {
                &mut in_place
            } else {
                &mut current
            };
            let reg = block.graph.params[input_count + i];
            fields.push(Box::new(block.graph.get_node_ty(reg).clone()));
        }
    }
    storage.has_in_place = !in_place.is_empty();
    let current = Type::Tuple(current);
    let in_place = storage.has_in_place.then_some(Type::Tuple(in_place));
    if !groups.is_empty() {
        let mut add_bank = |ty: &Type| -> Result<_, CompilerError> {
            let layout = NativeValueLayout::from_type(ty)?;
            let NativeValueLayout::Tuple { fields, .. } = &layout else {
                unreachable!("constructed tuple layout")
            };
            let fields = fields.clone().into_iter();
            block.param_layouts.push(layout);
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
                current_fields.next().expect("ordinary field")
            };
            storage.fields.push(field);
        }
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
    Ok((
        block,
        State {
            current,
            in_place,
            result,
            storage,
            output_count,
        },
    ))
}

/// A local register's input and computed next value. A reset or independent
/// whole-register port may replace the updated value at the final select.
struct RegisterValue {
    index: usize,
    old: NodeRef,
    updated: NodeRef,
    result: NodeRef,
}

/// Find complete update chains in the scheduled graph. Until a chain is
/// accepted, its register read is immutable and the write needs a destination.
fn plan_updates(
    block: &mut LoweredBlock,
    storage: &mut Storage,
    local: &[RegisterValue],
) -> Result<(), CompilerError> {
    let mut candidates = HashSet::new();
    for w in local {
        let ty = block.graph.get_node_ty(w.old);
        if matches!(ty, Type::Array(_) | Type::Bits(65..))
            && w.old != w.updated
            && NativeValueLayout::from_type(ty)?.byte_count() != 0
        {
            candidates.insert(w.old);
        } else {
            block
                .stores
                .entry(w.result)
                .or_default()
                .push(Store::Register(w.index));
        }
    }
    if candidates.is_empty() {
        return Ok(());
    }
    let (mut graph, initial) = FusedGraph::build(Body::Block(block))?;
    graph.candidates = candidates;
    let order = scheduler::schedule(&graph, initial)?;
    let last = in_place_analysis::last_reads(&graph, &order);
    let origins = in_place_analysis::register_chains(&graph, &order, &last);
    let mut reuse = HashMap::new();
    let mut replacements = HashMap::new();
    let mut fallback = Vec::new();
    for w in local {
        if !graph.is_register_candidate(w.old) {
            continue;
        }
        // A whole replacement must itself be the last reader of the
        // preceding version, including reads through borrowed views.
        if graph.op(w.updated).in_place_update_operand().is_none()
            || origins[w.updated.index] != Some(w.old)
            || (w.result != w.updated && order[last[w.updated.index]] != w.result)
        {
            fallback.push((w.result, w.index));
            continue;
        }
        let mut n = w.updated;
        while n != w.old {
            if let Some(source) = graph.op(n).in_place_update_operand() {
                reuse.insert(n, source);
                n = source;
            } else {
                debug_assert_eq!(graph.reset_source(n), Some(w.old));
                replacements.insert(n, w.old);
                break;
            }
        }
        if w.result != w.updated {
            replacements.insert(w.result, w.old);
        }
        storage.in_place[w.index] = true;
    }
    let mut schedule = graph.finish_schedule(order, last);
    schedule.reuse = reuse;
    schedule.replacements = replacements;
    block.schedule = Some(schedule);
    for (n, index) in fallback {
        block
            .stores
            .entry(n)
            .or_default()
            .push(Store::Register(index));
    }
    Ok(())
}

/// Resolve the register's logical next value. Concurrently enabled ports
/// fail the edge, so enabled partial ports may be applied in sequence.
fn next_value(
    f: &mut NodeGraph,
    index: usize,
    old: NodeRef,
    update: &RegisterUpdate,
    samples: &[NodeRef],
    id: &mut impl FnMut() -> usize,
) -> RegisterValue {
    let ty = f.get_node_ty(old).clone();
    let mut push = |f: &mut NodeGraph, payload| -> NodeRef {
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
    let select = |enable: usize, held, written| P::Sel {
        selector: samples[enable],
        cases: vec![held, written],
        default: None,
    };
    let mut value = old;
    let mut whole = Vec::new();
    for w in &update.writes {
        let mut data = samples[w.data];
        if data == old {
            // The enable still participates in the separate conflict check.
            continue;
        }
        if update.writes.len() > 1 {
            let node = f.get_node(data);
            if !update_operands(node).is_some_and(|(base, _)| base == old) {
                whole.push(w);
                continue;
            }
            if value != old {
                let mut payload = node.payload.clone();
                match &mut payload {
                    P::ArrayUpdate { array, .. } => *array = value,
                    P::BitSliceUpdate { arg, .. } => *arg = value,
                    _ => unreachable!("matched partial write"),
                }
                data = push(f, payload);
            }
        }
        value = if let Some(enable) = w.enable {
            push(f, select(enable, value, data))
        } else {
            data
        };
    }
    let updated = value;
    for w in whole {
        let data = samples[w.data];
        value = if let Some(enable) = w.enable {
            push(f, select(enable, value, data))
        } else {
            data
        };
    }
    if let Some((reset, low, literal)) = &update.reset {
        let reset_value = push(f, P::Literal(literal.clone()));
        let cases = if *low {
            vec![reset_value, value]
        } else {
            vec![value, reset_value]
        };
        value = push(
            f,
            P::Sel {
                selector: samples[*reset],
                cases,
                default: None,
            },
        );
    }
    RegisterValue {
        index,
        old,
        updated,
        result: value,
    }
}
