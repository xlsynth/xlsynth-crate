// SPDX-License-Identifier: Apache-2.0

//! Plan tuple projections together to bound duplication across fields.

use super::{Select, SelectShape};
use crate::passes::{append_operation, rebuild_graph_with_insertions};
use std::collections::HashMap;
use std::convert::identity;
use xlsynth_pir::ir::{NodeGraph, NodePayload as P, NodeRef, PosData, Type, Unop};
use xlsynth_pir::live_graph::compute_live_use_counts;

/// Project one field while retaining the selector, case order and default.
/// Existing tuple constructors expose the field directly. For other sources
/// the next simplification round folds literal projections and merges aliases.
fn project_field(
    g: &mut NodeGraph,
    shape: SelectShape,
    mut arms: Vec<NodeRef>,
    index: usize,
    ty: &Type,
    pos: &Option<PosData>,
    last_id: &mut usize,
) -> P {
    for arm in &mut arms {
        *arm = match &g.get_node(*arm).payload {
            P::Tuple(fields) => fields[index],
            _ => append_operation(
                g,
                ty.clone(),
                P::TupleIndex { tuple: *arm, index },
                pos,
                last_id,
            ),
        };
    }
    shape.rebuild(arms, |r| P::Unop(Unop::Identity, r), identity)
}

/// Where to perform a field split on the original graph.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TupleSinkingPlan {
    Keep,
    ProjectUsers,
    ProjectField,
    SplitTuple,
}

/// A constructor repeated in several arms can still disappear when this
/// selection is its only user. Compare each distinct constructor once and
/// forward common fields without cloning the entire case list for them.
fn find_common_tuple_fields(
    g: &NodeGraph,
    select: Select<'_>,
    uses: &[usize],
) -> Option<Vec<Option<NodeRef>>> {
    let mut counts = HashMap::<NodeRef, usize>::new();
    for arm in select.arms() {
        *counts.entry(arm).or_default() += 1;
    }
    // Check ownership before reading fields. Many selects might share the
    // same wide tuple, in which case none should scan or expand it.
    if counts.iter().any(|(r, &count)| uses[r.index] != count) {
        return None;
    }
    let first_arm = select.cases[0];
    let P::Tuple(first) = &g.get_node(first_arm).payload else {
        return None;
    };
    let mut common: Vec<_> = first.iter().copied().map(Some).collect();
    for &arm in counts.keys() {
        if arm == first_arm {
            continue;
        }
        let P::Tuple(fields) = &g.get_node(arm).payload else {
            return None;
        };
        for (shared, &field) in common.iter_mut().zip(fields) {
            if *shared != Some(field) {
                *shared = None;
            }
        }
    }
    // Replace the distinct tuples and one select with one tuple and a
    // select for each varying field. Bound the total size of these operand
    // lists before any sparse priority simplification.
    let select_inputs = 1 + select.shape.arm_count();
    let varying = common.iter().filter(|field| field.is_none()).count();
    let before = select_inputs + counts.len() * first.len();
    let after = first
        .len()
        .checked_add(select_inputs.checked_mul(varying)?)?;
    (after <= before).then_some(common)
}

/// Plan all live projections of each select together. If the tuple itself
/// is observable, split only constructors used exclusively by this select.
pub(in crate::passes) fn sink_tuple_projections(
    g: &mut NodeGraph,
    params: &mut [NodeRef],
    roots: &mut [NodeRef],
    last_id: &mut usize,
    max_nodes: usize,
) -> bool {
    if !g
        .nodes
        .iter()
        .any(|n| matches!(n.ty, Type::Tuple(_)) && Select::match_payload(&n.payload).is_some())
    {
        return false;
    }
    let Some(uses) = compute_live_use_counts(g, roots) else {
        return false;
    };
    let mut projections = vec![0; g.nodes.len()];
    for (i, node) in g.nodes.iter().enumerate() {
        if uses[i] != 0
            && let P::TupleIndex { tuple, .. } = node.payload
        {
            projections[tuple.index] += 1;
        }
    }

    let mut plans = vec![TupleSinkingPlan::Keep; g.nodes.len()];
    let mut common_fields = HashMap::new();
    let mut space = max_nodes.saturating_sub(g.nodes.len());
    let mut extra = 0;
    let mut changed = false;
    for (i, node) in g.nodes.iter().enumerate() {
        if uses[i] == 0 {
            continue;
        }
        if let P::TupleIndex { tuple, .. } = node.payload
            && plans[tuple.index] == TupleSinkingPlan::ProjectUsers
        {
            plans[i] = TupleSinkingPlan::ProjectField;
            continue;
        }
        let Type::Tuple(fields) = &node.ty else {
            continue;
        };
        let Some(select) = Select::match_payload(&node.payload) else {
            continue;
        };
        if fields.is_empty() {
            continue;
        }
        let mut arms = select.arms();
        let constructed = |r: NodeRef| matches!(g.get_node(r).payload, P::Tuple(_));
        let cost = if projections[i] == uses[i] {
            // Projecting even a single field through a chain of selects
            // would expose one more projection per whole-graph sweep.
            // Let inner selects simplify independently first.
            if arms
                .clone()
                .any(|r| Select::match_payload(&g.get_node(r).payload).is_some())
            {
                continue;
            }
            // Charge for duplicating a large case list even if all of the
            // field references already exist. CSE has merged repeated reads.
            let arm_count = select.shape.arm_count();
            let cost = arm_count.saturating_mul(projections[i]);
            if cost > space {
                continue;
            }
            plans[i] = TupleSinkingPlan::ProjectUsers;
            extra += arms.filter(|&r| !constructed(r)).count() * projections[i];
            cost
        } else {
            // The rebuild visits operands first, so a planned split will
            // already be a tuple when its parent projects the fields. Charge
            // each split separately to process long chains in one pass.
            if fields.len() > space
                || !arms
                    .clone()
                    .all(|r| constructed(r) || plans[r.index] == TupleSinkingPlan::SplitTuple)
            {
                continue;
            }
            if arms.any(|r| uses[r.index] != 1) {
                if uses[i] != 1 {
                    continue;
                }
                let Some(common) = find_common_tuple_fields(g, select, &uses) else {
                    continue;
                };
                common_fields.insert(i, common);
            }
            plans[i] = TupleSinkingPlan::SplitTuple;
            extra += fields.len();
            fields.len()
        };
        space -= cost;
        changed = true;
    }
    if !changed {
        return false;
    }
    rebuild_graph_with_insertions(g, params, roots, extra, |g, i, node, mapping| {
        match plans[i] {
            // Projected selects keep their identity until DCE removes them.
            TupleSinkingPlan::Keep | TupleSinkingPlan::ProjectUsers => {}
            TupleSinkingPlan::ProjectField => {
                let P::TupleIndex { tuple, index } = node.payload else {
                    unreachable!("planned projection")
                };
                let select = Select::match_payload(&g.get_node(tuple).payload)
                    .expect("planned tuple selection");
                let p = project_field(
                    g,
                    select.shape,
                    select.arms().collect(),
                    index,
                    &node.ty,
                    &node.pos,
                    last_id,
                );
                node.replace_payload(p);
            }
            TupleSinkingPlan::SplitTuple => {
                let Type::Tuple(types) = &node.ty else {
                    unreachable!("planned tuple")
                };
                let select = Select::match_payload(&node.payload).expect("planned tuple selection");
                let mut fields = Vec::with_capacity(types.len());
                let common = common_fields.get(&i);
                for (index, ty) in types.iter().enumerate() {
                    if let Some(r) = common.and_then(|fields| fields[index]) {
                        fields.push(mapping[r.index]);
                        continue;
                    }
                    let field = project_field(
                        g,
                        select.shape,
                        select.arms().collect(),
                        index,
                        ty,
                        &node.pos,
                        last_id,
                    );
                    fields.push(match field {
                        P::Unop(Unop::Identity, r) => r,
                        p => append_operation(g, ty.as_ref().clone(), p, &node.pos, last_id),
                    });
                }
                node.replace_payload(P::Tuple(fields));
            }
        }
    });
    true
}
