// SPDX-License-Identifier: Apache-2.0

//! Recover guarded stores from the PIR values driving an array register.
//! Matching borrows the graph so shared reads, selects and intermediate
//! versions used by other outputs retain their original semantics.

use xlsynth_pir::ir::{NodeGraph, NodePayload as P, NodeRef, Type};

/// The write is enabled exactly when the selector has this polarity.
pub(super) struct Guard {
    pub selector: NodeRef,
    pub when: bool,
}

/// One indexed write relative to a particular version of an array.
pub(super) struct Update<'a> {
    pub base: NodeRef,
    pub indices: &'a [NodeRef],
    pub data: NodeRef,
    pub guard: Option<Guard>,
}

/// Try both polarities of a two-way select when looking for a hold.
struct Selection {
    hold: NodeRef,
    data: NodeRef,
    guard: Guard,
}

/// Expose both assignments of data and hold to the select arms.
fn match_select(g: &NodeGraph, node: NodeRef) -> Option<[Selection; 2]> {
    let P::Sel {
        selector,
        cases,
        default: None,
    } = &g.get_node(node).payload
    else {
        return None;
    };
    if cases.len() != 2 || g.get_node_ty(*selector) != &Type::Bits(1) {
        return None;
    }
    Some(std::array::from_fn(|i| Selection {
        hold: cases[1 - i],
        data: cases[i],
        guard: Guard {
            selector: *selector,
            when: i == 1,
        },
    }))
}

/// A read of the held row is redundant even with `assumed_in_bounds`.
/// If the index is out of range, the store is a no-op either way.
fn match_read(g: &NodeGraph, read: NodeRef) -> Option<(NodeRef, &[NodeRef])> {
    match &g.get_node(read).payload {
        P::ArrayIndex { array, indices, .. } => Some((*array, indices)),
        _ => None,
    }
}

/// The emitted store checks each index regardless of `assumed_in_bounds`.
fn match_store(g: &NodeGraph, node: NodeRef) -> Option<Update<'_>> {
    let P::ArrayUpdate {
        array,
        value,
        indices,
        ..
    } = &g.get_node(node).payload
    else {
        return None;
    };
    (!indices.is_empty()).then_some(Update {
        base: *array,
        indices,
        data: *value,
        guard: None,
    })
}

/// Both `if en { update(a, i, d) } else { a }` and
/// `update(a, i, if en { d } else { a[i] })` skip a disabled store.
/// A read from another array version or another index is a real copy.
pub(super) fn match_update(g: &NodeGraph, node: NodeRef) -> Option<Update<'_>> {
    if let Some(mut update) = match_store(g, node) {
        if let Some(arms) = match_select(g, update.data)
            && let Some(arm) = arms
                .into_iter()
                .find(|arm| match_read(g, arm.hold) == Some((update.base, update.indices)))
        {
            update.data = arm.data;
            update.guard = Some(arm.guard);
        }
        return Some(update);
    }
    for arm in match_select(g, node)? {
        if let Some(mut update) = match_store(g, arm.data)
            && update.base == arm.hold
        {
            update.guard = Some(arm.guard);
            return Some(update);
        }
    }
    None
}

/// Match an array rebuilt from independently enabled rows. Each disabled
/// arm must read its own constant position in the original register. Thus
/// the stores are disjoint even though all guards read the same version.
pub(super) fn match_reconstruction<'a>(
    g: &'a NodeGraph,
    rows: &[NodeRef],
    is_old: impl Fn(NodeRef) -> bool,
) -> Option<Vec<Update<'a>>> {
    let mut updates = Vec::new();
    for (position, &row) in rows.iter().enumerate() {
        let read = |n| {
            let (array, indices) = match_read(g, n)?;
            if !is_old(array) {
                return None;
            }
            let &[index] = indices else { return None };
            let P::Literal(value) = &g.get_node(index).payload else {
                return None;
            };
            value
                .bits_equals_u64_value(position as u64)
                .then_some((array, indices))
        };
        if read(row).is_some() {
            continue;
        }
        let update = match_select(g, row)?.into_iter().find_map(|arm| {
            let (base, indices) = read(arm.hold)?;
            Some(Update {
                base,
                indices,
                data: arm.data,
                guard: Some(arm.guard),
            })
        })?;
        updates.push(update);
    }
    Some(updates)
}
