// SPDX-License-Identifier: Apache-2.0

//! Plan native register addresses and the stores that drive them.

use crate::in_place::{Analysis, Summaries};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use xlsynth_pir::block_eval::{BlockEvalGraph, BlockEventLayout, RegisterUpdate};
use xlsynth_pir::ir::{Node, NodeGraph, NodePayload as P, NodeRef, Type};

use super::{LoweredBlock, RegisterSource, StateOffsets, Store};
use crate::{CompilerError, NativeTupleBuilder, NativeTupleFieldLayout, NativeValueLayout};

/// Native layout and address of one register in snapshot order.
pub(crate) struct RegisterField {
    pub layout: NativeValueLayout,
    pub source: RegisterSource,
}

/// Layout for one block and all its retained instances. Current and next
/// use identical offsets. The in-place buffer is packed independently.
#[derive(Default)]
pub(crate) struct Storage {
    pub current_layout: Option<NativeValueLayout>,
    pub in_place_layout: Option<NativeValueLayout>,
    pub fields: Vec<RegisterField>,
    /// Instance offsets keyed by invoke text ID, stable across phase splitting.
    pub child_offsets: HashMap<usize, StateOffsets>,
    /// Logical register parameter to the next value written in place.
    pub in_place_registers: BTreeMap<usize, crate::call_abi::RegisterResult>,
    pub checked: Vec<usize>,
    pub write_fields: Vec<Option<NativeTupleFieldLayout>>,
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
    result: Type,
    storage: Arc<Storage>,
    slots: Vec<Option<usize>>,
}

/// The first logical register of a retained instance identifies the
/// complete range owned by that call.
#[derive(Clone, Copy)]
struct Instance<'a> {
    text_id: usize,
    state: &'a State,
}

/// Remove child registers from invoke operands. Their addresses are passed
/// through the state arguments. Port and conflict projections stay in PIR.
fn group_registers_by_instance<'a>(
    f: &mut NodeGraph,
    registers: &[NodeRef],
    states: &'a HashMap<String, State>,
) -> Result<Vec<Option<Instance<'a>>>, CompilerError> {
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
        children[base] = Some(Instance {
            text_id: node.text_id,
            state: child,
        });
        operands.truncate(first);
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

/// Pack each child's two layouts independently, including their tail padding.
fn pack_instance(
    current: &mut NativeTupleBuilder,
    in_place: &mut NativeTupleBuilder,
    storage: &mut Storage,
    child: &State,
) -> Result<StateOffsets, CompilerError> {
    let offsets = StateOffsets {
        current: child
            .storage
            .current_layout
            .clone()
            .map(|layout| current.push(layout))
            .transpose()?,
        in_place: child
            .storage
            .in_place_layout
            .clone()
            .map(|layout| in_place.push(layout))
            .transpose()?,
    };
    for reg in &child.storage.fields {
        let source = match reg.source {
            RegisterSource::Current(n) => {
                RegisterSource::Current(offsets.current.expect("current state") + n)
            }
            RegisterSource::InPlace(n) => {
                RegisterSource::InPlace(offsets.in_place.expect("in-place state") + n)
            }
        };
        storage.fields.push(RegisterField {
            source,
            layout: reg.layout.clone(),
        });
    }
    Ok(offsets)
}

/// Select register updates before packing. Only ordinary registers occupy
/// space in current and next state. Each in-place register has one address.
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
    let param_layouts = graph.params[..input_count]
        .iter()
        .map(|&n| NativeValueLayout::from_type(graph.get_node_ty(n)))
        .collect::<Result<Vec<_>, _>>()?;
    let registers = &graph.params[input_count..];
    let grouped = group_registers_by_instance(&mut graph.graph, registers, children)?;
    let mut next = Vec::new();
    let mut local = Vec::new();
    let mut i = 0;
    while i < registers.len() {
        if let Some(instance) = grouped[i] {
            i += instance.state.storage.fields.len();
            continue;
        }
        local.push(i);
        next.push(next_value(
            &mut graph.graph,
            registers[i],
            &updates[i],
            &graph.results,
            id,
        ));
        i += 1;
    }
    let in_place_registers = &mut storage.in_place_registers;
    if local
        .iter()
        .any(|&i| match graph.graph.get_node_ty(registers[i]) {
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
        for (slot, &i) in local.iter().enumerate() {
            let parameter = input_count + i;
            if let Some(result) = analysis.register_result(parameter, next[slot], input_count, slot)
            {
                in_place_registers.insert(parameter, result);
            }
        }
    }

    let mut current = NativeTupleBuilder::new(local.len() - in_place_registers.len());
    let mut in_place = NativeTupleBuilder::new(in_place_registers.len());

    while storage.fields.len() < registers.len() {
        let i = storage.fields.len();
        if let Some(instance) = grouped[i] {
            let offsets = pack_instance(&mut current, &mut in_place, &mut storage, instance.state)?;
            storage.child_offsets.insert(instance.text_id, offsets);
        } else {
            let layout = NativeValueLayout::from_type(graph.graph.get_node_ty(registers[i]))?;
            let source = if storage.in_place_registers.contains_key(&(input_count + i)) {
                RegisterSource::InPlace(in_place.push(layout.clone())?)
            } else {
                RegisterSource::Current(current.push(layout.clone())?)
            };
            storage.fields.push(RegisterField { source, layout });
        }
    }
    storage.current_layout = (!current.fields.is_empty())
        .then(|| current.finish())
        .transpose()?;
    storage.in_place_layout = (!in_place.fields.is_empty())
        .then(|| in_place.finish())
        .transpose()?;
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
    for (&n, i) in next.iter().zip(local) {
        if let RegisterSource::Current(offset) = storage.fields[i].source {
            stores.entry(n).or_default().push(Store::Register(offset));
        }
    }
    let mut slots = vec![None; operands.len()];
    for (new, &old) in kept.iter().enumerate() {
        slots[old] = Some(new);
    }
    let storage = Arc::new(storage);
    Ok((
        LoweredBlock {
            children: HashMap::new(),
            writes_state: !updates.is_empty(),
            storage: Arc::clone(&storage),
            next,
            param_layouts,
            events,
            graph,
            result_layout,
            stores,
        },
        State {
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
