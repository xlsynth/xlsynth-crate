// SPDX-License-Identifier: Apache-2.0

//! Plan native register addresses and the stores that drive them.

use crate::in_place::{Analysis, Summaries};
use std::collections::{BTreeMap, HashMap};
use xlsynth_pir::block_eval::{BlockEvalGraph, BlockEventLayout, RegisterUpdate};
use xlsynth_pir::ir::{Node, NodeGraph, NodePayload as P, NodeRef, Type};

use super::{LoweredBlock, Store};
use crate::{CompilerError, NativeTupleFieldLayout, NativeValueLayout};

/// Register locations in snapshot order and operands needed at commit time.
#[derive(Default)]
pub(super) struct Storage {
    pub fields: Vec<NativeTupleFieldLayout>,
    /// Logical register index to byte offset in the one-copy allocation.
    /// Its ordinary packed field contains the stable address instead.
    pub pinned: BTreeMap<usize, usize>,
    pub pinned_bytes: usize,
    pub checked: Vec<usize>,
    pub write_fields: Vec<Option<NativeTupleFieldLayout>>,
}

impl Storage {
    /// Flatten a child field into snapshot order. Pinned fields get a new
    /// offset per instance even when children share a compiled definition.
    fn append(&mut self, field: NativeTupleFieldLayout, pinned: bool) -> Result<(), CompilerError> {
        if pinned {
            let offset = crate::align_up(self.pinned_bytes, field.layout.alignment())?;
            self.pinned_bytes = offset
                .checked_add(field.layout.byte_count())
                .ok_or_else(|| {
                    CompilerError::UnsupportedType("register storage overflow".into())
                })?;
            self.pinned.insert(self.fields.len(), offset);
        }
        self.fields.push(field);
        Ok(())
    }
}

/// Assign result space to ports and controls for conflicting
/// writes. Register data goes straight to its next-state address.
fn plan_result_storage(updates: &[RegisterUpdate], count: usize) -> (Storage, Vec<usize>) {
    let mut storage = Storage::default();
    let mut keep = vec![true; count];
    for (i, update) in updates.iter().enumerate() {
        let conflict = update.writes.len() > 1;
        if conflict {
            storage.checked.push(i);
        }
        if let Some((slot, ..)) = update.reset {
            keep[slot] = conflict;
        }
        for write in &update.writes {
            keep[write.data] = false;
            if let Some(enable) = write.enable {
                keep[enable] = conflict;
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
/// starting at its first field. Only port and conflict samples still need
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

/// Pack registers into one state argument. Retained children receive a
/// pointer to their fields at the same offset in current and next state.
pub(super) fn plan_register_storage(
    mut graph: BlockEvalGraph,
    events: BlockEventLayout,
    updates: &[RegisterUpdate],
    id: &mut impl FnMut() -> usize,
    children: &HashMap<String, State>,
    summaries: &mut Summaries,
) -> Result<(LoweredBlock, State), CompilerError> {
    let input_count = graph.params.len() - updates.len();
    let (mut storage, kept) = plan_result_storage(updates, graph.results.len());
    let mut param_layouts = graph.params[..input_count]
        .iter()
        .map(|&n| NativeValueLayout::from_type(graph.get_node_ty(n)))
        .collect::<Result<Vec<_>, _>>()?;
    let mut sources = (0..input_count).map(|i| (i, 0)).collect::<Vec<_>>();
    let mut current = Vec::new();
    let registers = &graph.params[input_count..];
    let grouped = group_registers_by_instance(&mut graph.graph, registers, children)?;
    let mut groups = Vec::new();
    let mut next = Vec::new();
    let mut local = Vec::new();
    let mut i = 0;
    while i < registers.len() {
        let child = grouped[i];
        let source = graph.graph.get_node_mut(registers[i]);
        if let Some(child) = child {
            source.ty = child.ty.clone();
        } else {
            local.push((i, groups.len()));
            next.push(next_value(
                &mut graph.graph,
                registers[i],
                &updates[i],
                &graph.results,
                id,
            ));
        }
        current.push(Box::new(graph.graph.get_node_ty(registers[i]).clone()));
        groups.push((i, child));
        i += child.map_or(1, |c| c.storage.fields.len());
    }
    let mut indirect = BTreeMap::new();
    if local
        .iter()
        .any(|&(i, _)| match graph.graph.get_node_ty(registers[i]) {
            Type::Array(_) => true,
            Type::Tuple(fields) => fields.iter().any(|ty| matches!(**ty, Type::Array(_))),
            _ => false,
        })
    {
        let roots = kept
            .iter()
            .map(|&i| graph.results[i])
            .chain(next.iter().copied());
        let analysis = Analysis::new(&graph.graph, &graph.params, roots, summaries);
        for (slot, &(i, group)) in local.iter().enumerate() {
            if let Some(result) =
                analysis.register_result(input_count + i, next[slot], input_count, slot)
            {
                indirect.insert(input_count + i, result);
                current[group] = Box::new(Type::Bits(usize::BITS as usize));
            }
        }
    }
    let ty = Type::Tuple(current);
    let mut destinations = Vec::new();
    if !registers.is_empty() {
        let layout = NativeValueLayout::from_type(&ty)?;
        let NativeValueLayout::Tuple { fields, .. } = &layout else {
            unreachable!("constructed tuple layout")
        };
        for ((i, child), field) in groups.into_iter().zip(fields) {
            if let Some(child) = child {
                // The first source now denotes the subtuple. The remaining
                // reads are unreachable. Preserve public snapshot order.
                for (j, reg) in child.storage.fields.iter().enumerate() {
                    let offset = field.offset + reg.offset;
                    sources.push((input_count, if j == 0 { field.offset } else { offset }));
                    storage.append(
                        NativeTupleFieldLayout {
                            layout: reg.layout.clone(),
                            offset,
                        },
                        child.storage.pinned.contains_key(&j),
                    )?;
                }
            } else {
                sources.push((input_count, field.offset));
                destinations.push(field.offset);
                let pinned = indirect.contains_key(&(input_count + i));
                let mut logical = field.clone();
                if pinned {
                    *logical.layout =
                        NativeValueLayout::from_type(graph.graph.get_node_ty(registers[i]))?;
                }
                storage.append(logical, pinned)?;
            }
        }
        param_layouts.push(layout);
    }
    let operands = std::mem::take(&mut graph.results);
    graph.results = kept.iter().map(|&i| operands[i]).collect();
    if updates.is_empty()
        && let [r] = graph.results.as_slice()
        && matches!(graph.get_node_ty(*r), Type::Array(_))
        && let Some(index) =
            Analysis::new(&graph.graph, &graph.params, [*r], summaries).result_input(*r)
    {
        summaries.insert(graph.name.clone(), index);
    }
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
    if !storage.checked.is_empty() {
        storage.write_fields.resize(operands.len(), None);
    }
    for ((&source, &index), field) in graph.results.iter().zip(&kept).zip(fields) {
        stores
            .entry(source)
            .or_default()
            .push(Store::Result(field.offset));
        if !storage.checked.is_empty() {
            storage.write_fields[index] = Some(field.clone());
        }
    }
    for (&n, offset) in next.iter().zip(destinations) {
        stores.entry(n).or_default().push(Store::Register(offset));
    }
    let mut slots = vec![None; operands.len()];
    for (new, &old) in kept.iter().enumerate() {
        slots[old] = Some(new);
    }
    Ok((
        LoweredBlock {
            children: HashMap::new(),
            stateful: !updates.is_empty(),
            sources,
            indirect,
            next,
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
