// SPDX-License-Identifier: Apache-2.0

//! Local rewrites before map formation and after inlining. No changes to call
//! policy, event ordering, or the identity and order of graph input/result
//! slots.

use super::{
    append_operation, bit_scan_conversion, bitvector_wiring, bitwise_simplification, cse, dce,
    rebuild_graph_with_insertions, select_predicates, select_sinking,
};
use smallvec::SmallVec;
use xlsynth_pir::ir::{
    Binop as B, NaryOp as N, Node, NodeGraph, NodePayload as P, NodeRef, Type, Unop,
};
use xlsynth_pir::ir_eval::fold_literal_node;
use xlsynth_pir::ir_utils::remap_payload_with;
use xlsynth_pir::ir_value_utils::ir_bits_to_usize;
use xlsynth_pir::live_graph::compute_live_use_counts;
use xlsynth_pir::{IrBits, IrValue};

// Bound work per candidate on long chains of slices and aggregate updates.
const MAX_LOOKBACK: usize = 512;

// Limit both the width of newly flattened concats and the cost of searching
// a shared concat for each slice.
const MAX_CONCAT_PARTS: usize = 512;

fn match_literal_bits(g: &NodeGraph, r: NodeRef) -> Option<&IrBits> {
    match &g.get_node(r).payload {
        P::Literal(IrValue::Bits(v)) => Some(v),
        _ => None,
    }
}

/// Recognize only literal zeros. Simplification exposes them to later users.
pub(super) fn is_zero(g: &NodeGraph, r: NodeRef) -> bool {
    match_literal_bits(g, r).is_some_and(IrBits::is_zero)
}

/// Saturate a wide literal index. The operation determines how to treat an
/// out-of-bounds access or shift.
pub(super) fn get_literal_index(g: &NodeGraph, r: NodeRef) -> Option<usize> {
    Some(ir_bits_to_usize(match_literal_bits(g, r)?).unwrap_or(usize::MAX))
}

fn make_identity(r: NodeRef) -> P {
    P::Unop(Unop::Identity, r)
}

pub(super) fn make_zero(w: usize) -> P {
    P::Literal(IrValue::Bits(IrBits::zero(w)))
}

fn get_bit_width(g: &NodeGraph, r: NodeRef) -> usize {
    g.get_node_ty(r).bit_count()
}

/// Match a complete reconstruction of one tuple in its original field order.
fn match_tuple_reconstruction(g: &NodeGraph, fields: &[NodeRef]) -> Option<NodeRef> {
    let P::TupleIndex { tuple, index: 0 } = g.get_node(*fields.first()?).payload else {
        return None;
    };
    let source = g.get_node(tuple);
    // Calls may return fields separately. Keep tuple projections so a
    // caller never needs the callee to materialize the entire tuple.
    if matches!(source.payload, P::Invoke { .. }) {
        return None;
    }
    let Type::Tuple(types) = &source.ty else {
        return None;
    };
    if fields.len() != types.len() {
        return None;
    }
    fields
        .iter()
        .enumerate()
        .all(|(index, &field)| g.get_node(field).payload == P::TupleIndex { tuple, index })
        .then_some(tuple)
}

/// Replace chains of constant-index writes covering the entire array with
/// a constructor. Stop at shared prefixes so each write is visited once.
fn reconstruct_arrays(g: &mut NodeGraph, uses: &[usize]) -> bool {
    let Some(last) = g
        .nodes
        .iter()
        .rposition(|n| matches!(n.payload, P::ArrayUpdate { .. }))
    else {
        return false;
    };
    let mut visited = vec![false; last + 1];
    let mut writes = Vec::new();
    let mut plans = Vec::new();
    for i in (0..=last).rev() {
        if visited[i] || uses[i] == 0 || !matches!(g.nodes[i].payload, P::ArrayUpdate { .. }) {
            continue;
        }
        let Type::Array(ty) = &g.nodes[i].ty else {
            continue;
        };
        let len = ty.element_count;
        writes.clear();
        let mut current = NodeRef { index: i };
        while let P::ArrayUpdate {
            array,
            value,
            indices,
            ..
        } = &g.get_node(current).payload
        {
            let &[index] = indices.as_slice() else { break };
            let Some(at) = get_literal_index(g, index).filter(|&at| at < len) else {
                break;
            };
            visited[current.index] = true;
            writes.push((at, *value));
            current = *array;
            if uses[current.index] != 1 {
                break;
            }
        }
        // A short chain on a large array must not allocate a slot per element.
        if writes.len() < len || len == 0 {
            continue;
        }
        // Preserve the existing in-place constant fold on literal arrays.
        if matches!(g.get_node(current).payload, P::Literal(_))
            && writes
                .iter()
                .all(|&(_, v)| matches!(g.get_node(v).payload, P::Literal(_)))
        {
            continue;
        }
        let mut slots = vec![None; len];
        for &(at, value) in writes.iter().rev() {
            // Apply writes oldest first so the last write to each index wins.
            slots[at] = Some(value);
        }
        if let Some(values) = slots.into_iter().collect::<Option<Vec<_>>>() {
            plans.push((i, values));
        }
    }
    let changed = !plans.is_empty();
    for (i, elements) in plans {
        g.nodes[i].replace_payload(P::Array(elements));
    }
    changed
}

/// A read clamps to the last element and an out-of-range update does
/// nothing. Clamp the read before comparing its index with each write.
fn simplify_array_read(
    g: &NodeGraph,
    mut array: NodeRef,
    indices: &[NodeRef],
    assumed_in_bounds: bool,
) -> Option<P> {
    let mut rest = indices;
    for _ in 0..MAX_LOOKBACK {
        let Some(&i) = rest.first() else {
            return Some(make_identity(array));
        };
        let Type::Array(ty) = g.get_node_ty(array) else {
            return None;
        };
        let Some(at) = get_literal_index(g, i) else {
            break;
        };
        let at = at.min(ty.element_count.checked_sub(1)?);
        match &g.get_node(array).payload {
            P::Array(values) => array = values[at],
            P::ArrayUpdate {
                array: base,
                value,
                indices: idx,
                ..
            } if idx.len() == 1 => {
                let Some(offset) = get_literal_index(g, idx[0]) else {
                    break;
                };
                if offset != at {
                    array = *base;
                    continue;
                }
                array = *value;
            }
            _ => break,
        }
        rest = &rest[1..];
    }
    if rest.is_empty() {
        Some(make_identity(array))
    } else {
        Some(P::ArrayIndex {
            array,
            indices: rest.to_vec(),
            assumed_in_bounds,
        })
    }
}

/// Recognize (1 << i) | (1 >> (width - i)). The shift count must
/// range over exactly 0..width, so the right shift always yields zero
/// and the unextended index is wide enough for the decode.
fn simplify_one_hot_rotate(g: &NodeGraph, args: &[NodeRef], width: usize) -> Option<P> {
    let &[a, b] = args else { return None };
    let (one, left, other, right) = match (&g.get_node(a).payload, &g.get_node(b).payload) {
        (P::Binop(B::Shll, x, l), P::Binop(B::Shrl, y, r))
        | (P::Binop(B::Shrl, y, r), P::Binop(B::Shll, x, l)) => (*x, *l, *y, *r),
        _ => return None,
    };
    if one != other || !match_literal_bits(g, one)?.equals_u64_value(1) {
        return None;
    }
    let strip = |r| match g.get_node(r).payload {
        P::ZeroExt { arg, .. } => arg,
        _ => r,
    };
    let arg = strip(left);
    let P::Binop(B::Sub, size, idx) = g.get_node(strip(right)).payload else {
        return None;
    };
    (strip(idx) == arg
        && width.is_power_of_two()
        && width.ilog2() as usize == get_bit_width(g, arg)
        && ir_bits_to_usize(match_literal_bits(g, size)?)? == width)
        .then_some(P::Decode { arg, width })
}

/// Find the input that contains the entire slice. Concat operands are MSB
/// first.
fn find_slice_source(
    f: &NodeGraph,
    arg: NodeRef,
    mut start: usize,
    width: usize,
) -> Option<(NodeRef, usize)> {
    match &f.get_node(arg).payload {
        P::BitSlice { arg, start: lo, .. } => Some((*arg, start + lo)),
        P::ZeroExt { arg, .. } | P::SignExt { arg, .. } => {
            (start + width <= f.get_node_ty(*arg).bit_count()).then_some((*arg, start))
        }
        P::Nary(N::Concat, parts) => {
            for &part in parts.iter().rev().take(MAX_CONCAT_PARTS) {
                let bits = f.get_node_ty(part).bit_count();
                if start < bits {
                    return (width <= bits - start).then_some((part, start));
                }
                start -= bits;
            }
            None
        }
        _ => None,
    }
}

/// Trace a slice to its source while the entire field comes from one operand.
pub(super) fn simplify_slice(
    g: &NodeGraph,
    mut arg: NodeRef,
    mut start: usize,
    width_out: usize,
) -> Option<P> {
    for _ in 0..MAX_LOOKBACK {
        if start == 0 && get_bit_width(g, arg) == width_out {
            return Some(make_identity(arg));
        }
        let end = start.checked_add(width_out)?;
        match &g.get_node(arg).payload {
            P::ZeroExt { arg: base, .. } if start >= get_bit_width(g, *base) => {
                return Some(make_zero(width_out));
            }
            P::ZeroExt { arg: base, .. } if start == 0 && width_out > get_bit_width(g, *base) => {
                return Some(P::ZeroExt {
                    arg: *base,
                    new_bit_count: width_out,
                });
            }
            P::BitSliceUpdate {
                arg: base,
                start: offset,
                update_value,
            } => {
                let Some(lo) = get_literal_index(g, *offset) else {
                    break;
                };
                let hi = lo.saturating_add(get_bit_width(g, *update_value));
                if start >= hi || end <= lo {
                    arg = *base;
                } else if start >= lo && end <= hi {
                    arg = *update_value;
                    start -= lo;
                } else {
                    break;
                }
            }
            P::Binop(B::Shrl, base, amount) => {
                if let Some(k) = get_literal_index(g, *amount) {
                    if k >= get_bit_width(g, *base) - start {
                        return Some(make_zero(width_out));
                    }
                    if k > get_bit_width(g, *base) - end {
                        break;
                    }
                    start += k;
                    arg = *base;
                } else if start == 0 {
                    // The dynamic slice has the same overshift zero-fill.
                    return Some(P::DynamicBitSlice {
                        arg: *base,
                        start: *amount,
                        width: width_out,
                    });
                } else {
                    break;
                }
            }
            P::Binop(B::Shll, base, amount) => {
                let Some(k) = get_literal_index(g, *amount) else {
                    break;
                };
                if k >= end {
                    return Some(make_zero(width_out));
                }
                if k > start {
                    break;
                }
                start -= k;
                arg = *base;
            }
            _ => {
                let Some((base, offset)) = find_slice_source(g, arg, start, width_out) else {
                    break;
                };
                arg = base;
                start = offset;
            }
        }
    }
    Some(P::BitSlice {
        arg,
        start,
        width: width_out,
    })
}

/// Flatten nested concats without replicating large shared operand lists.
fn flatten_concat(g: &NodeGraph, args: &[NodeRef], uses: &[usize]) -> Option<P> {
    let mut flat = Vec::new();
    let mut changed = false;
    for &arg in args {
        if let P::Nary(N::Concat, parts) = &g.get_node(arg).payload
            && (uses[arg.index] == 1 || parts.len() <= 8)
            && flat.len() + parts.len() <= MAX_CONCAT_PARTS
        {
            flat.extend_from_slice(parts);
            changed = true;
        } else {
            flat.push(arg);
        }
    }
    changed.then_some(P::Nary(N::Concat, flat))
}

/// Recognize a local replacement after all operands have been simplified.
fn simplify_node(g: &NodeGraph, n: NodeRef, uses: &[usize]) -> Option<P> {
    let node = g.get_node(n);
    let w = || node.ty.bit_count();
    match &node.payload {
        P::Tuple(fields) => match_tuple_reconstruction(g, fields).map(make_identity),
        P::TupleIndex { tuple, index } => match &g.get_node(*tuple).payload {
            P::Tuple(fields) => Some(make_identity(fields[*index])),
            _ => None,
        },
        P::Sel {
            selector,
            cases,
            default,
        } => {
            if let Some(i) = get_literal_index(g, *selector) {
                return cases.get(i).copied().or(*default).map(make_identity);
            }
            if let &[a, b] = cases.as_slice()
                && default.is_none()
                && node.ty == Type::Bits(1)
                && let (Some(x), Some(y)) = (match_literal_bits(g, a), match_literal_bits(g, b))
                && x != y
            {
                return Some(P::Unop(
                    if x.is_zero() {
                        Unop::Identity
                    } else {
                        Unop::Not
                    },
                    *selector,
                ));
            }
            // Choosing the other comparison operand only when the inputs
            // are equal is an identity, irrespective of operand order.
            if let [a, b] = cases.as_slice()
                && let P::Binop(op @ (B::Eq | B::Ne), x, y) = g.get_node(*selector).payload
                && ((*a == x && *b == y) || (*a == y && *b == x))
            {
                return Some(make_identity(if op == B::Eq { *a } else { *b }));
            }
            // CSE makes equal expressions share a reference by the next round.
            let (&first, rest) = cases.split_first()?;
            rest.iter()
                .chain(default)
                .all(|&r| r == first)
                .then_some(make_identity(first))
        }
        P::PrioritySel {
            selector,
            cases,
            default,
        } => {
            if let Some(d) = default
                && cases.iter().all(|r| r == d)
            {
                return Some(make_identity(*d));
            }
            let s = match_literal_bits(g, *selector)?;
            let hit = cases
                .iter()
                .enumerate()
                .find(|(i, _)| s.get_bit(*i).unwrap_or(false));
            hit.map(|(_, r)| *r).or(*default).map(make_identity)
        }
        P::ArrayIndex {
            array,
            indices,
            assumed_in_bounds,
        } => simplify_array_read(g, *array, indices, *assumed_in_bounds),
        P::ArrayUpdate {
            array,
            value,
            indices,
            ..
        } => {
            if indices.is_empty() {
                return Some(make_identity(*value));
            }
            let Type::Array(t) = &node.ty else {
                return None;
            };
            if get_literal_index(g, indices[0])? >= t.element_count {
                return Some(make_identity(*array));
            }
            None
        }
        P::Nary(N::Concat, args) => flatten_concat(g, args, uses),
        P::SignExt { arg, .. } | P::ZeroExt { arg, .. } if g.get_node_ty(*arg) == &node.ty => {
            Some(make_identity(*arg))
        }
        P::ZeroExt { arg, new_bit_count }
            if let P::ZeroExt { arg: base, .. } = g.get_node(*arg).payload =>
        {
            Some(P::ZeroExt {
                arg: base,
                new_bit_count: *new_bit_count,
            })
        }
        P::BitSlice { arg, start, width } => simplify_slice(g, *arg, *start, *width),
        P::DynamicBitSlice {
            arg,
            start,
            width: count,
        } => {
            let k = get_literal_index(g, *start)?;
            if k >= get_bit_width(g, *arg) {
                return Some(make_zero(*count));
            }
            if *count <= get_bit_width(g, *arg) - k {
                simplify_slice(g, *arg, k, *count)
            } else {
                None
            }
        }
        P::BitSliceUpdate {
            arg,
            start,
            update_value,
        } => {
            let lo = get_literal_index(g, *start)?;
            if lo >= w() {
                return Some(make_identity(*arg));
            }
            if lo == 0 && get_bit_width(g, *update_value) >= w() {
                return simplify_slice(g, *update_value, 0, w());
            }
            None
        }
        P::Binop(B::Add, x, y) if is_zero(g, *x) => Some(make_identity(*y)),
        P::Binop(B::Add | B::Sub | B::Shll | B::Shrl | B::Shra, x, y) if is_zero(g, *y) => {
            Some(make_identity(*x))
        }
        P::Binop(B::Shll | B::Shrl, _, y) if get_literal_index(g, *y).is_some_and(|k| k >= w()) => {
            Some(make_zero(w()))
        }
        P::Binop(B::Umul | B::Smul, x, y) if is_zero(g, *x) || is_zero(g, *y) => {
            Some(make_zero(w()))
        }
        P::Binop(B::Umul, x, y)
            if match_literal_bits(g, *y).is_some_and(|v| v.equals_u64_value(1))
                && get_bit_width(g, *x) == w() =>
        {
            Some(make_identity(*x))
        }
        P::Binop(B::Umul, x, y)
            if match_literal_bits(g, *x).is_some_and(|v| v.equals_u64_value(1))
                && get_bit_width(g, *y) == w() =>
        {
            Some(make_identity(*y))
        }
        P::Binop(op @ (B::Umul | B::Smul), x, y) => {
            // Multiply already extends each operand according to its
            // signedness.
            let strip = |r| match (op, &g.get_node(r).payload) {
                (B::Umul, P::ZeroExt { arg, .. }) | (B::Smul, P::SignExt { arg, .. }) => *arg,
                _ => r,
            };
            let (a, b) = (strip(*x), strip(*y));
            (a != *x || b != *y).then_some(P::Binop(*op, a, b))
        }
        P::Binop(B::Sub, x, y) if x == y => Some(make_zero(w())),
        P::Binop(B::Eq, x, y) if x == y => Some(P::Literal(IrValue::bool(true))),
        P::Binop(B::Ne, x, y) if x == y => Some(make_zero(1)),
        P::Unop(Unop::Not, x) if let P::Unop(Unop::Not, y) = g.get_node(*x).payload => {
            Some(make_identity(y))
        }
        P::Nary(op @ (N::And | N::Or | N::Xor), args) => {
            // A direct membership test can still simplify when the tag has
            // too many users to sink its individual comparisons.
            if *op == N::Or
                && let Some(selection) = select_predicates::simplify(g, args)
            {
                return Some(selection);
            }
            // Absorption: p | (p & q) = p, and its dual.
            if let &[a, b] = args.as_slice()
                && matches!(op, N::And | N::Or)
            {
                let dual = if *op == N::Or { N::And } else { N::Or };
                for (p, term) in [(a, b), (b, a)] {
                    if let P::Nary(inner, factors) = &g.get_node(term).payload
                        && *inner == dual
                        && factors.len() <= MAX_LOOKBACK
                        && factors.contains(&p)
                    {
                        return Some(make_identity(p));
                    }
                }
            }
            let mut keep = Vec::new();
            for &r in args {
                if is_zero(g, r) {
                    if *op == N::And {
                        return Some(make_zero(w()));
                    }
                    continue;
                }
                if match_literal_bits(g, r).is_some_and(|v| v == &IrBits::all_ones(w())) {
                    if *op == N::Or {
                        return Some(make_identity(r));
                    }
                    if *op == N::And {
                        continue;
                    }
                }
                if *op == N::Xor || keep.last() != Some(&r) {
                    keep.push(r);
                }
            }
            if keep.is_empty() {
                return Some(make_identity(*args.first()?));
            }
            if keep.len() == 1 {
                return Some(make_identity(keep[0]));
            }
            if *op == N::Or
                && let Some(decode) = simplify_one_hot_rotate(g, &keep, w())
            {
                return Some(decode);
            }
            (keep.len() != args.len()).then_some(P::Nary(*op, keep))
        }
        _ => None,
    }
}

/// Walk in dependency order. Forward each replacement immediately into later
/// users and the caller's output slots. Leave unused nodes for reachability
/// analysis to avoid changing the graph's indices.
pub(super) fn redirect_aliases(
    g: &mut NodeGraph,
    roots: &mut [NodeRef],
    mut rewrite: impl FnMut(&mut NodeGraph, NodeRef) -> Option<NodeRef>,
) -> bool {
    let mut changed = false;
    let mut aliases = g.node_refs();
    for index in 0..g.nodes.len() {
        let node = &mut g.nodes[index];
        match node.payload {
            P::Param | P::InputPort { .. } | P::RegisterRead { .. } | P::Nil => continue,
            P::Literal(_) => {
                // CSE may share literals, but they have no operands to remap.
            }
            _ => node.payload = remap_payload_with(&node.payload, |(_, r)| aliases[r.index]),
        }
        if let Some(replacement) = rewrite(g, NodeRef { index }) {
            changed = true;
            aliases[index] = replacement;
        }
    }
    for root in roots {
        *root = aliases[root.index];
    }
    changed
}

/// Move a single-use literal into its update so a chain of constant writes
/// needs only one array. The old slot stays dead until graph compaction.
fn take_updated_literal(g: &mut NodeGraph, r: NodeRef, uses: &[usize]) -> Option<P> {
    let P::ArrayUpdate {
        array,
        value,
        ref indices,
        ..
    } = g.get_node(r).payload
    else {
        return None;
    };
    // Forwarded operands retain their original use in the count, so a
    // single live use must be this update's original edge.
    if uses[array.index] != 1 {
        return None;
    }
    let indices = indices
        .iter()
        .map(|&i| get_literal_index(g, i))
        .collect::<Option<SmallVec<[usize; 2]>>>()?;
    let [base, value] = g.nodes.get_disjoint_mut([array.index, value.index]).ok()?;
    let (P::Literal(array), P::Literal(value)) = (&mut base.payload, &value.payload) else {
        return None;
    };
    array.update_array(&indices, value.clone()).ok()?;
    Some(std::mem::replace(&mut base.payload, P::Nil))
}

/// Return k for an unsigned divisor of exactly 2^k, including k above 63.
fn match_power_of_two(bits: &IrBits) -> Option<usize> {
    let mut nonzero = bits
        .limbs()
        .iter()
        .enumerate()
        .filter(|(_, limb)| **limb != 0);
    let (index, &limb) = nonzero.next()?;
    (limb.is_power_of_two() && nonzero.next().is_none())
        .then(|| index * u64::BITS as usize + limb.trailing_zeros() as usize)
}

/// A priority select with one alternative to the default. Either a
/// particular case must win, or every set bit selects the same value.
#[derive(Clone, Copy)]
enum SparsePriority {
    Single(usize),
    Any,
}

impl SparsePriority {
    fn find(cases: &[NodeRef], default: NodeRef) -> Option<Self> {
        let mut distinct = cases.iter().enumerate().filter(|(_, r)| **r != default);
        let (index, case) = distinct.next()?;
        if distinct.next().is_none() {
            Some(Self::Single(index))
        } else if cases.iter().all(|r| r == case) {
            Some(Self::Any)
        } else {
            None
        }
    }

    /// Reserve the predicate and, for a lower-priority case, its low
    /// selector bits and the constant they must match.
    fn extra_nodes(self) -> usize {
        match self {
            Self::Single(0) | Self::Any => 1,
            Self::Single(_) => 3,
        }
    }
}

/// Prefer OR/NOR for a Boolean prefix. After a gap the first set bit
/// can shadow later hits, so only the sparse rule may still apply.
fn match_priority_prefix(g: &NodeGraph, cases: &[NodeRef], default: NodeRef) -> Option<Expansion> {
    let fallback = match_literal_bits(g, default)?;
    let mut width = 0;
    for (i, &case) in cases.iter().enumerate() {
        if match_literal_bits(g, case)? != fallback {
            if i != width {
                return None;
            }
            width += 1;
        }
    }
    Some(Expansion::PriorityPrefix {
        width,
        invert: !fallback.is_zero(),
    })
}

/// Rewrites requiring new operands. Collect them during the forward sweep
/// and insert all their dependencies in one graph rebuild.
enum Expansion {
    ConditionalUpdate { update_arm: usize },
    UnsignedRemainder { width: usize },
    PriorityPrefix { width: usize, invert: bool },
    SparsePriority(SparsePriority),
    CombineNonzero { values: Vec<NodeRef>, zero: NodeRef },
}

impl Expansion {
    /// Plan only local matches. A shared array update must not be duplicated.
    fn find(g: &NodeGraph, r: NodeRef, uses: &[usize]) -> Option<Self> {
        if let P::PrioritySel {
            cases,
            default: Some(default),
            ..
        } = &g.get_node(r).payload
        {
            if g.get_node_ty(r) == &Type::Bits(1)
                && let Some(prefix) = match_priority_prefix(g, cases, *default)
            {
                return Some(prefix);
            }
            return SparsePriority::find(cases, *default).map(Self::SparsePriority);
        }
        // (x != 0) || (y != 0) is (x | y) != 0. Merge only single-use
        // tests of equal-width scalars, so we remove the original comparisons.
        if let P::Nary(N::Or, terms) = &g.get_node(r).payload
            && terms.len() >= 2
            && g.get_node_ty(r) == &Type::Bits(1)
        {
            let mut values = Vec::new();
            let mut zero = None;
            for &term in terms {
                let P::Binop(B::Ne, a, b) = g.get_node(term).payload else {
                    return None;
                };
                if uses[term.index] != 1 {
                    return None;
                }
                let (v, z) = if is_zero(g, a) {
                    (b, a)
                } else if is_zero(g, b) {
                    (a, b)
                } else {
                    return None;
                };
                if !matches!(g.get_node_ty(v), Type::Bits(2..=64))
                    || g.get_node_ty(*zero.get_or_insert(z)) != g.get_node_ty(v)
                {
                    return None;
                }
                values.push(v);
            }
            return Some(Self::CombineNonzero {
                values,
                zero: zero?,
            });
        }
        if let P::Binop(B::Umod, _, divisor) = g.get_node(r).payload {
            let width = match_power_of_two(match_literal_bits(g, divisor)?)?;
            return Some(Self::UnsignedRemainder { width });
        }
        let P::Sel {
            cases,
            default: None,
            ..
        } = &g.get_node(r).payload
        else {
            return None;
        };
        if cases.len() != 2 {
            return None;
        }
        for (update_arm, &r) in cases.iter().enumerate() {
            if uses[r.index] == 1
                && let P::ArrayUpdate { array, indices, .. } = &g.get_node(r).payload
                && *array == cases[1 - update_arm]
                && !indices.is_empty()
            {
                // The added read must have an element to clamp to in every
                // dimension.
                let mut ty = g.get_node_ty(*array);
                for _ in indices {
                    let Type::Array(a) = ty else { return None };
                    if a.element_count == 0 {
                        return None;
                    }
                    ty = &a.element_type;
                }
                // Array updates can carry tokens, but array_index cannot
                // read an element containing one.
                if ty.contains_token() {
                    return None;
                }
                return Some(Self::ConditionalUpdate { update_arm });
            }
        }
        None
    }
}

/// Turn `p ? update(a, i, x) : a` into `update(a, i, p ? x : a[i])`.
/// Out of bounds, the read clamps but the write still has no effect.
fn simplify_conditional_update(
    g: &mut NodeGraph,
    node: &mut Node,
    update_arm: usize,
    last_id: &mut usize,
) {
    let P::Sel {
        selector,
        mut cases,
        ..
    } = node.payload.clone()
    else {
        unreachable!("planned array select")
    };
    let P::ArrayUpdate {
        array,
        value,
        indices,
        assumed_in_bounds,
    } = g.get_node(cases[update_arm]).payload.clone()
    else {
        unreachable!("planned array update")
    };
    let ty = g.get_node_ty(value).clone();
    let mut insert = |payload| append_operation(g, ty.clone(), payload, &node.pos, last_id);
    cases[update_arm] = value;
    cases[1 - update_arm] = insert(P::ArrayIndex {
        array,
        indices: indices.clone(),
        assumed_in_bounds,
    });
    let selected = insert(P::Sel {
        selector,
        cases,
        default: None,
    });
    node.replace_payload(P::ArrayUpdate {
        array,
        value: selected,
        indices,
        assumed_in_bounds,
    });
}

/// Select the exceptional value only when its case wins. For case i
/// the low i+1 bits must equal 1 << i, even if later bits are also set.
fn simplify_sparse_priority(
    g: &mut NodeGraph,
    node: &Node,
    plan: SparsePriority,
    last_id: &mut usize,
) -> P {
    let P::PrioritySel {
        selector,
        ref cases,
        default: Some(default),
    } = node.payload
    else {
        unreachable!("planned sparse priority select")
    };
    let mut insert =
        |width, payload| append_operation(g, Type::Bits(width), payload, &node.pos, last_id);
    let (predicate, case) = match plan {
        SparsePriority::Any => (insert(1, P::Unop(Unop::OrReduce, selector)), cases[0]),
        SparsePriority::Single(index) => {
            let width = index + 1;
            let low = if width == cases.len() {
                selector
            } else {
                insert(
                    width,
                    P::BitSlice {
                        arg: selector,
                        start: 0,
                        width,
                    },
                )
            };
            let hit = if width == 1 {
                low
            } else {
                let value = IrBits::from_lsb_fn(width, |bit| bit == index);
                let target = insert(width, P::Literal(IrValue::Bits(value)));
                insert(1, P::Binop(B::Eq, low, target))
            };
            (hit, cases[index])
        }
    };
    P::Sel {
        selector: predicate,
        cases: vec![default, case],
        default: None,
    }
}

/// Test whether any of the highest-priority selector bits are set.
/// For a true default the prefix returns false, so negate the test.
fn simplify_priority_prefix(
    g: &mut NodeGraph,
    node: &Node,
    width: usize,
    invert: bool,
    last_id: &mut usize,
) -> P {
    let P::PrioritySel {
        selector,
        default: Some(default),
        ..
    } = node.payload
    else {
        unreachable!("planned priority select")
    };
    if width == 0 {
        return make_identity(default);
    }
    // The least significant bit has highest priority. Reuse the original
    // predicates when the selector was assembled MSB first by concat.
    if let P::Nary(N::Concat, parts) = &g.get_node(selector).payload
        && parts.len() >= width
    {
        let hits = &parts[parts.len() - width..];
        if hits.iter().all(|&r| g.get_node_ty(r) == &Type::Bits(1)) {
            return match hits {
                &[bit] => P::Unop(if invert { Unop::Not } else { Unop::Identity }, bit),
                _ => P::Nary(if invert { N::Nor } else { N::Or }, hits.to_vec()),
            };
        }
    }
    // For a packed selector, reduce just the low bits of interest.
    let low = if width == get_bit_width(g, selector) {
        selector
    } else {
        append_operation(
            g,
            Type::Bits(width),
            P::BitSlice {
                arg: selector,
                start: 0,
                width,
            },
            &node.pos,
            last_id,
        )
    };
    if width == 1 {
        return P::Unop(if invert { Unop::Not } else { Unop::Identity }, low);
    }
    let any = P::Unop(Unop::OrReduce, low);
    if invert {
        let hit = append_operation(g, Type::Bits(1), any, &node.pos, last_id);
        P::Unop(Unop::Not, hit)
    } else {
        any
    }
}

/// Replace `x % 2^k` with the zero-extended low k bits of x. A later slice
/// simplification can look through an extension exposed by inlining.
fn simplify_remainder(g: &mut NodeGraph, node: &mut Node, width: usize, last_id: &mut usize) {
    let P::Binop(B::Umod, x, _) = node.payload else {
        unreachable!("planned unsigned remainder")
    };
    let new_bit_count = node.ty.bit_count();
    if width == 0 {
        node.replace_payload(make_zero(new_bit_count));
        return;
    }
    let arg = append_operation(
        g,
        Type::Bits(width),
        P::BitSlice {
            arg: x,
            start: 0,
            width,
        },
        &node.pos,
        last_id,
    );
    node.replace_payload(P::ZeroExt { arg, new_bit_count });
}

/// State retained from the forward sweep. Use counts include forwarded
/// references, conservatively treating their old sources as shared.
struct Sweep {
    changed: bool,
    uses: Vec<usize>,
    first_sink: Option<usize>,
}

/// Rebuild once per sweep, preserving node order and package-wide IDs.
fn apply_expansions(
    g: &mut NodeGraph,
    params: &mut [NodeRef],
    roots: &mut [NodeRef],
    last_id: &mut usize,
    expansions: &mut Vec<(NodeRef, Expansion)>,
    sweep: &Sweep,
    max_nodes: usize,
) -> bool {
    // Combining selects requires their original shared selector. Defer
    // priority rewrites until sinking has finished, and bound the number
    // of additional predicates introduced for sparse selections.
    let mut spare = max_nodes.saturating_sub(g.nodes.len());
    let mut extra = 0;
    expansions.retain(|(_, plan)| {
        let cost = match plan {
            Expansion::PriorityPrefix { .. } if sweep.first_sink.is_some() => return false,
            Expansion::SparsePriority(p) => {
                let cost = p.extra_nodes();
                if sweep.first_sink.is_some() || cost > spare {
                    return false;
                }
                spare -= cost;
                cost
            }
            Expansion::PriorityPrefix { .. } | Expansion::ConditionalUpdate { .. } => 2,
            Expansion::CombineNonzero { .. } | Expansion::UnsignedRemainder { .. } => 1,
        };
        extra += cost;
        true
    });
    if expansions.is_empty() && sweep.first_sink.is_none() {
        return false;
    }
    let mut plans = expansions.drain(..).peekable();
    let mut remapped_uses = Vec::new();
    rebuild_graph_with_insertions(g, params, roots, extra, |g, i, node, mapping| {
        let expansion = plans.next_if(|(r, _)| r.index == i);
        // Match against the rebuilt prefix. A chain of operations on
        // one select should sink in a single walk through the graph.
        if sweep.first_sink.is_some_and(|first| i >= first)
            && sweep.uses[i] != 0
            && let Some(plan) = select_sinking::ScalarPlan::find(g, node, &remapped_uses)
        {
            plan.apply(g, node, last_id);
        } else if let Some((_, plan)) = expansion {
            match plan {
                Expansion::ConditionalUpdate { update_arm } => {
                    simplify_conditional_update(g, node, update_arm, last_id)
                }
                Expansion::PriorityPrefix { width, invert } => {
                    let result = simplify_priority_prefix(g, node, width, invert, last_id);
                    node.replace_payload(result);
                }
                Expansion::SparsePriority(plan) => {
                    let result = simplify_sparse_priority(g, node, plan, last_id);
                    node.replace_payload(result);
                }
                Expansion::CombineNonzero { values, zero } => {
                    let z = mapping[zero.index];
                    let args = values.iter().map(|v| mapping[v.index]).collect();
                    let merged = append_operation(
                        g,
                        g.get_node_ty(z).clone(),
                        P::Nary(N::Or, args),
                        &node.pos,
                        last_id,
                    );
                    node.replace_payload(P::Binop(B::Ne, merged, z));
                }
                Expansion::UnsignedRemainder { width } => {
                    simplify_remainder(g, node, width, last_id)
                }
            }
        }
        if sweep.first_sink.is_some() {
            // Inserted dependencies are private to the new operation.
            remapped_uses.resize(g.nodes.len(), 1);
            remapped_uses.push(sweep.uses[i]);
        }
    });
    true
}

/// Count live uses for concat flattening and array reuse.
/// Skip graphs with forward references to preserve event order.
fn fold_and_simplify(
    g: &mut NodeGraph,
    roots: &mut [NodeRef],
    mut expansions: Option<&mut Vec<(NodeRef, Expansion)>>,
) -> Option<Sweep> {
    let mut first_sink = None;
    let mut uses = compute_live_use_counts(g, roots)?;
    let mut changed = reconstruct_arrays(g, &uses);
    if changed {
        // A constructor bypasses old writers. Recompute before moving
        // literal storage so a now-dead update cannot steal a live value.
        uses = compute_live_use_counts(g, roots)?;
    }
    let redirected = redirect_aliases(g, roots, |g, r| {
        // Dead users have no entry in their operands' live counts. In
        // particular, a dead update must never take a live array literal.
        if uses[r.index] == 0 {
            return None;
        }
        if let Some(p) = simplify_node(g, r, &uses)
            && p != g.nodes[r.index].payload
        {
            g.nodes[r.index].replace_payload(p);
            changed = true;
        }
        if let P::Unop(Unop::Identity, src) = g.get_node(r).payload {
            // Keep the original edge in the count too. This prevents reuse
            // of a forwarded array or expansion of a newly shared concat
            // until the next sweep recomputes liveness.
            uses[src.index] = uses[src.index].saturating_add(uses[r.index]);
            return Some(src);
        }
        if let Some(literal) = take_updated_literal(g, r, &uses)
            .or_else(|| fold_literal_node(g, g.get_node(r)).map(P::Literal))
        {
            g.nodes[r.index].replace_payload(literal);
            changed = true;
        } else if let Some(plans) = &mut expansions {
            if first_sink.is_none()
                && select_sinking::ScalarPlan::find(g, g.get_node(r), &uses).is_some()
            {
                first_sink = Some(r.index);
            }
            if let Some(plan) = Expansion::find(g, r, &uses) {
                plans.push((r, plan));
            }
        }
        None
    });
    Some(Sweep {
        changed: changed || redirected,
        uses,
        first_sink,
    })
}

/// Reserve existing IDs and bound slice expansion across all wiring rounds.
fn initialize_wiring(g: &NodeGraph, last_id: &mut usize) -> usize {
    // Allow slices to expose the existing concat fields once plus linear
    // growth in the original graph size, shared across all rounds.
    let mut slice_edges = g.nodes.len();
    for node in &g.nodes {
        *last_id = (*last_id).max(node.text_id);
        if let P::Nary(N::Concat, parts) = &node.payload {
            slice_edges = slice_edges.saturating_add(parts.len());
        }
    }
    slice_edges
}

/// Prepare a potential map body. Fixed shifts can hide pure wiring such
/// as OR-ing shifted byte lanes into a packed word. Run distribution only
/// when wiring changed, so unrelated kernels keep their original cost.
/// Supply the largest node ID across all graphs sharing the package.
pub fn simplify_callee_for_map(f: &mut xlsynth_pir::ir::Fn, last_id: &mut usize) {
    let roots = f.ret_node_ref.as_mut_slice();
    let g = &mut f.graph;
    if fold_and_simplify(g, roots, None).is_none() {
        return;
    }
    let mut slice_edges = initialize_wiring(g, last_id);
    let max_nodes = g.nodes.len().saturating_mul(2);
    if bitvector_wiring::simplify(
        g,
        &mut f.params,
        roots,
        last_id,
        &mut slice_edges,
        max_nodes,
    ) {
        bitwise_simplification::simplify(g, &mut f.params, roots, last_id, max_nodes);
        // Forward identities and fold any constant fields exposed by wiring.
        fold_and_simplify(g, roots, None);
    }
    dce::remove_dead_graph_nodes(g, &mut f.params, roots, |_| false);
}

/// Run one forward simplification pass and prune dead operations. Remap all
/// parameters and result slots, preserving tuple projections of calls.
pub fn simplify_graph(g: &mut NodeGraph, params: &mut [NodeRef], roots: &mut [NodeRef]) {
    if fold_and_simplify(g, roots, None).is_some() {
        dce::remove_dead_graph_nodes(g, params, roots, |_| false);
    }
}

/// Simplify a verified function or block graph to a fixed point.
/// Remap `params` and `roots` in place, advancing the caller's largest node
/// ID for new operations. A graph with forward references is left
/// unchanged to avoid reordering independent events. Supply every external
/// result slot, including register writes, so dead nodes can be removed.
pub fn optimize_graph(
    g: &mut NodeGraph,
    params: &mut [NodeRef],
    roots: &mut [NodeRef],
    last_id: &mut usize,
) {
    optimize_graph_with_pure_callees(g, params, roots, last_id, |_| false);
}

/// Like [`optimize_graph`], but allow CSE to merge identical calls, maps and
/// loops and DCE to discard unused ones when their callees are transitively
/// pure. Return false for unresolved callees, including retained block calls.
pub fn optimize_graph_with_pure_callees(
    g: &mut NodeGraph,
    params: &mut [NodeRef],
    roots: &mut [NodeRef],
    last_id: &mut usize,
    is_pure: impl Fn(&str) -> bool,
) {
    let mut slice_edges = initialize_wiring(g, last_id);
    // Keep a single expansion limit across all rounds.
    let max_nodes = g.nodes.len().saturating_mul(2);
    let mut expansions = Vec::new();
    while let Some(sweep) = fold_and_simplify(g, roots, Some(&mut expansions)) {
        let mut changed = sweep.changed;
        changed |= apply_expansions(
            g,
            params,
            roots,
            last_id,
            &mut expansions,
            &sweep,
            max_nodes,
        );
        changed |= cse::eliminate(g, roots, &is_pure);
        changed |= bit_scan_conversion::recognize_bit_scans(g);
        changed |= select_sinking::sink_tuple_projections(g, params, roots, last_id, max_nodes);
        changed |=
            bitvector_wiring::simplify(g, params, roots, last_id, &mut slice_edges, max_nodes);
        changed |= bitwise_simplification::simplify(g, params, roots, last_id, max_nodes);
        changed |= dce::remove_dead_graph_nodes(g, params, roots, &is_pure);
        if !changed {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::{block_eval::BlockEvalPlan, ir::Fn, ir_eval::eval_fn, ir_parser::Parser};

    fn optimized(s: &str, args: &[Vec<IrValue>]) -> Fn {
        let original = Parser::new(s).parse_fn().unwrap();
        let mut f = original.clone();
        let mut last_id = 0;
        optimize_graph(
            &mut f.graph,
            &mut f.params,
            f.ret_node_ref.as_mut_slice(),
            &mut last_id,
        );
        for inputs in args {
            assert_eq!(eval_fn(&original, inputs), eval_fn(&f, inputs));
        }
        f
    }

    #[test]
    fn simplify_sparse_priority_with_nonliteral_values() {
        // Bit 2 wins at 0b1100 but loses at 0b0101 and 0b0110.
        let inputs = (0..16)
            .map(|s| {
                vec![
                    IrValue::make_ubits(4, s).unwrap(),
                    IrValue::make_ubits(8, 42).unwrap(),
                    IrValue::make_ubits(8, 107).unwrap(),
                    IrValue::make_ubits(8, 255).unwrap(),
                ]
            })
            .collect::<Vec<_>>();
        let f = optimized(
            r#"fn f(s: bits[4] id=1, a: bits[8] id=2, b: bits[8] id=3, c: bits[8] id=4) -> (bits[8], bits[8], bits[8], bits[8]) {
  single: bits[8] = priority_sel(s, cases=[a, a, b, a], default=a, id=5)
  any_hit: bits[8] = priority_sel(s, cases=[b, b, b, b], default=a, id=6)
  mixed: bits[8] = priority_sel(s, cases=[a, b, c, a], default=a, id=7)
  constant: bits[8] = priority_sel(s, cases=[a, a, a, a], default=a, id=8)
  ret result: (bits[8], bits[8], bits[8], bits[8]) = tuple(single, any_hit, mixed, constant, id=9)
}"#,
            &inputs,
        );
        let P::Tuple(fields) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            panic!("expected a tuple result")
        };
        for &field in &fields[..2] {
            assert!(matches!(f.get_node(field).payload, P::Sel { .. }));
        }
        assert!(matches!(
            f.get_node(fields[2]).payload,
            P::PrioritySel { .. }
        ));
        assert_eq!(fields[3], f.params[1]);
    }

    #[test]
    fn sparse_priority_tests_all_higher_priority_bits_across_limbs() {
        let mut cases = ["a"; 66];
        cases[64] = "b";
        let inputs = [0, 1, 2, 3, 4, 5, 6, 7].map(|mask| {
            let bits = IrBits::from_lsb_fn(66, |i| match i {
                0 => mask & 1 != 0,
                64 => mask & 2 != 0,
                65 => mask & 4 != 0,
                _ => false,
            });
            vec![IrValue::Bits(bits)]
        });
        let f = optimized(
            &format!(
                r#"fn f(s: bits[66] id=1) -> bits[8] {{
  a: bits[8] = literal(value=42, id=2)
  b: bits[8] = literal(value=107, id=3)
  ret result: bits[8] = priority_sel(s, cases=[{}], default=a, id=4)
}}"#,
                cases.join(", ")
            ),
            &inputs,
        );
        assert!(matches!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::Sel { .. }
        ));
    }

    #[test]
    fn simplify_boolean_priority_prefixes() {
        // Enumerate every four-arm truth pattern, including gaps, and
        // every selector, including collisions and the all-zero default.
        let inputs = (0..16)
            .map(|v| vec![IrValue::make_ubits(4, v).unwrap()])
            .collect::<Vec<_>>();
        for selector in ["s", "joined"] {
            for default in [0, 1] {
                for mask in 0u32..16 {
                    let cases = (0..4)
                        .map(|i| if mask & (1 << i) == 0 { "z" } else { "o" })
                        .collect::<Vec<_>>()
                        .join(", ");
                    let f = optimized(
                        &format!(
                            r#"fn f(s: bits[4] id=1) -> bits[1] {{
  a: bits[1] = bit_slice(s, start=0, width=1, id=2)
  b: bits[1] = bit_slice(s, start=1, width=1, id=3)
  c: bits[1] = bit_slice(s, start=2, width=1, id=4)
  d: bits[1] = bit_slice(s, start=3, width=1, id=5)
  joined: bits[4] = concat(d, c, b, a, id=6)
  z: bits[1] = literal(value=0, id=7)
  o: bits[1] = literal(value=1, id=8)
  fallback: bits[1] = literal(value={default}, id=9)
  ret result: bits[1] = priority_sel({selector}, cases=[{cases}], default=fallback, id=10)
}}"#
                        ),
                        &inputs,
                    );
                    let result = &f.get_node(f.ret_node_ref.unwrap()).payload;
                    let hits = if default == 0 { mask } else { mask ^ 15 };
                    let prefix = (hits + 1).is_power_of_two();
                    assert_eq!(
                        !matches!(result, P::PrioritySel { .. }),
                        prefix || hits.is_power_of_two(),
                        "{selector} {cases} default={default}"
                    );
                    if selector == "joined" && prefix && hits > 1 {
                        let expected = if default == 0 { N::Or } else { N::Nor };
                        assert!(matches!(result, P::Nary(op, _) if *op == expected));
                    }
                }
            }
        }
    }

    #[test]
    fn absorb_redundant_terms_in_either_order() {
        for (outer, inner) in [("or", "and"), ("and", "or")] {
            for args in ["x, term", "term, x"] {
                let f = optimized(
                    &format!(
                        r#"fn f(x: bits[8] id=1, y: bits[8] id=2) -> bits[8] {{
  term: bits[8] = {inner}(y, x, id=3)
  ret result: bits[8] = {outer}({args}, id=4)
}}"#
                    ),
                    &[],
                );
                assert_eq!(f.ret_node_ref, Some(f.params[0]));
            }
        }
    }

    #[test]
    fn sink_a_chain_in_one_rebuild() {
        let mut f = Parser::new(
            r#"fn f(s: bits[1] id=1, x: bits[4] id=2) -> bits[4] {
  one: bits[4] = literal(value=1, id=3)
  v: bits[4] = sel(s, cases=[x, one], id=4)
  next: bits[4] = add(v, one, id=5)
  negated: bits[4] = neg(next, id=6)
  ret result: bits[4] = xor(negated, one, id=7)
}"#,
        )
        .parse_fn()
        .unwrap();
        let mut plans = Vec::new();
        let roots = f.ret_node_ref.as_mut_slice();
        let sweep = fold_and_simplify(&mut f.graph, roots, Some(&mut plans)).unwrap();
        assert!(apply_expansions(
            &mut f.graph,
            &mut f.params,
            roots,
            &mut 7,
            &mut plans,
            &sweep,
            usize::MAX
        ));
        let P::Sel { cases, .. } = &f.graph.get_node(roots[0]).payload else {
            panic!("the final operation should already be a select");
        };
        assert_eq!(get_literal_index(&f.graph, cases[1]), Some(15));
        assert!(matches!(
            f.graph.get_node(cases[0]).payload,
            P::Nary(N::Xor, _)
        ));
    }

    #[test]
    fn select_between_equality_operands() {
        for predicate in ["eq", "ne"] {
            for comparison in ["x, y", "y, x"] {
                for arms in ["x, y", "y, x"] {
                    let f = optimized(
                        &format!(
                            r#"fn f(x: bits[8] id=1, y: bits[8] id=2) -> bits[8] {{
  same: bits[1] = {predicate}({comparison}, id=3)
  ret chosen: bits[8] = sel(same, cases=[{arms}], id=4)
}}"#
                        ),
                        &[],
                    );
                    let index = usize::from((predicate == "ne") ^ arms.starts_with('y'));
                    assert_eq!(f.ret_node_ref, Some(f.params[index]));
                }
            }
        }
    }

    #[test]
    fn combine_single_use_nonzero_tests() {
        let f = optimized(
            r#"fn f(x: bits[2] id=1, y: bits[2] id=2) -> bits[1] {
  z: bits[2] = literal(value=0, id=3)
  a: bits[1] = ne(z, x, id=4)
  b: bits[1] = ne(y, z, id=5)
  ret result: bits[1] = or(a, b, id=6)
}"#,
            &(0..16)
                .map(|v| {
                    vec![
                        IrValue::make_ubits(2, v / 4).unwrap(),
                        IrValue::make_ubits(2, v % 4).unwrap(),
                    ]
                })
                .collect::<Vec<_>>(),
        );
        assert_eq!(
            f.nodes
                .iter()
                .filter(|n| matches!(n.payload, P::Binop(B::Ne, ..)))
                .count(),
            1
        );
        assert!(matches!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::Binop(B::Ne, ..)
        ));
    }

    #[test]
    fn eliminate_reconstructed_nested_tuple_and_dead_projections() {
        let input = IrValue::make_tuple(&[
            IrValue::make_ubits(8, 42).unwrap(),
            IrValue::make_tuple(&[IrValue::bool(true), IrValue::bool(false)]),
        ]);
        let f = optimized(
            r#"fn f(t: (bits[8], (bits[1], bits[1])) id=1) -> (bits[8], (bits[1], bits[1])) {
  a: bits[8] = tuple_index(t, index=0, id=2)
  b: (bits[1], bits[1]) = tuple_index(t, index=1, id=3)
  ret rebuilt: (bits[8], (bits[1], bits[1])) = tuple(a, b, id=4)
}"#,
            &[vec![input]],
        );
        assert_eq!(f.ret_node_ref, Some(f.params[0]));
        assert_eq!(f.nodes.len(), 2); // Nil and the tuple parameter.
    }

    #[test]
    fn preserve_tuple_projections_of_an_invoke() {
        let f = optimized(
            r#"fn f(x: bits[8] id=1) -> (bits[8], bits[8]) {
  call: (bits[8], bits[8]) = invoke(x, to_apply=helper, id=2)
  a: bits[8] = tuple_index(call, index=0, id=3)
  b: bits[8] = tuple_index(call, index=1, id=4)
  ret rebuilt: (bits[8], bits[8]) = tuple(a, b, id=5)
}"#,
            &[],
        );
        let P::Tuple(fields) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            panic!("expected a tuple of individual call results");
        };
        assert_eq!(fields.len(), 2);
        for (i, &field) in fields.iter().enumerate() {
            assert!(matches!(f.get_node(field).payload,
                P::TupleIndex { tuple, index } if index == i
                    && matches!(f.get_node(tuple).payload, P::Invoke { .. })));
        }
    }

    #[test]
    fn preserve_permuted_repeated_mixed_and_partial_tuple_fields() {
        let pair = IrValue::make_tuple(&[IrValue::bool(true), IrValue::bool(false)]);
        let other = IrValue::make_tuple(&[IrValue::bool(false), IrValue::bool(true)]);
        let triple = IrValue::make_tuple(&[
            IrValue::bool(true),
            IrValue::bool(false),
            IrValue::bool(true),
        ]);
        let inputs = [vec![pair, other, triple]];
        for fields in ["a1, a0", "a0, a0", "a0, b1", "c0, c1"] {
            let f = optimized(
                &format!(
                    r#"fn f(a: (bits[1], bits[1]) id=1, b: (bits[1], bits[1]) id=2, c: (bits[1], bits[1], bits[1]) id=3) -> (bits[1], bits[1]) {{
  a0: bits[1] = tuple_index(a, index=0, id=4)
  a1: bits[1] = tuple_index(a, index=1, id=5)
  b1: bits[1] = tuple_index(b, index=1, id=6)
  c0: bits[1] = tuple_index(c, index=0, id=7)
  c1: bits[1] = tuple_index(c, index=1, id=8)
  ret out: (bits[1], bits[1]) = tuple({fields}, id=9)
}}"#
                ),
                &inputs,
            );
            assert!(
                matches!(f.get_node(f.ret_node_ref.unwrap()).payload, P::Tuple(_)),
                "{fields}"
            );
        }
    }

    #[test]
    fn keep_simplifying_when_only_the_operand_order_changes() {
        // The first round only orders the operands. The next removes the
        // repeated a and shares the OR. Only then can sub fold to zero.
        let f = optimized(
            r#"fn f(a: bits[8] id=1, b: bits[8] id=2) -> bits[8] {
  x: bits[8] = or(a, b, a, id=3)
  y: bits[8] = or(a, b, id=4)
  ret difference: bits[8] = sub(x, y, id=5)
}"#,
            &[vec![
                IrValue::make_ubits(8, 5).unwrap(),
                IrValue::make_ubits(8, 12).unwrap(),
            ]],
        );
        assert!(is_zero(&f, f.ret_node_ref.unwrap()));
        // Only the sentinel, both parameters and the literal remain.
        assert_eq!(f.nodes.len(), 4);
    }

    #[test]
    fn preserve_duplicate_results_and_event_order_across_compaction() {
        let mut f = Parser::new(
            r#"fn f(x: bits[1] id=1, unused: bits[1] id=2) -> bits[1] {
  dead: bits[1] = neg(x, id=3)
  condition: bits[1] = not(x, id=4)
  first: () = cover(condition, label="first", id=5)
  call: bits[1] = invoke(x, to_apply=helper, id=6)
  second: () = cover(x, label="second", id=7)
  ret out: bits[1] = identity(condition, id=8)
}"#,
        )
        .parse_fn()
        .unwrap();
        let ret = f.ret_node_ref.unwrap();
        let mut results = [ret, f.params[0], ret];
        let mut id = 8;
        optimize_graph(&mut f.graph, &mut f.params, &mut results, &mut id);
        let ids = f
            .nodes
            .iter()
            .skip(1)
            .map(|n| n.text_id)
            .collect::<Vec<_>>();
        assert_eq!(ids, [1, 2, 4, 5, 6, 7]);
        assert_eq!(results.map(|r| f.get_node(r).text_id), [4, 1, 4]);
        assert!(
            matches!(f.nodes[4].payload, P::Cover { predicate, .. } if predicate == results[0])
        );
    }

    #[test]
    fn select_of_distinct_equal_literals_exposes_zero_to_arithmetic() {
        let inputs: Vec<_> = (0..4)
            .map(|i| {
                vec![
                    IrValue::make_ubits(2, i).unwrap(),
                    IrValue::all_ones_bits(129),
                ]
            })
            .collect();
        let f = optimized(
            r#"fn f(s: bits[2] id=1, x: bits[129] id=2) -> bits[129] {
  a: bits[129] = literal(value=0, id=3)
  b: bits[129] = literal(value=0, id=4)
  d: bits[129] = literal(value=0, id=5)
  z: bits[129] = sel(s, cases=[a, b], default=d, id=6)
  ret sum: bits[129] = add(x, z, id=7)
}"#,
            &inputs,
        );
        assert_eq!(f.ret_node_ref, Some(f.params[1]));
    }

    #[test]
    fn select_of_equal_nonzero_literals_folds_after_cse() {
        let f = optimized(
            r#"fn f(s: bits[1] id=1) -> bits[8] {
  a: bits[8] = literal(value=42, id=2)
  b: bits[8] = literal(value=42, id=3)
  ret out: bits[8] = sel(s, cases=[a, b], id=4)
}"#,
            &[vec![IrValue::bool(false)], vec![IrValue::bool(true)]],
        );
        assert!(
            match_literal_bits(&f, f.ret_node_ref.unwrap())
                .unwrap()
                .equals_u64_value(42)
        );
    }

    #[test]
    fn equal_select_cases_do_not_hide_a_different_default() {
        let inputs: Vec<_> = (0..4)
            .map(|i| vec![IrValue::make_ubits(2, i).unwrap()])
            .collect();
        let f = optimized(
            r#"fn f(s: bits[2] id=1) -> bits[8] {
  a: bits[8] = literal(value=0, id=2)
  b: bits[8] = literal(value=0, id=3)
  d: bits[8] = literal(value=1, id=4)
  ret out: bits[8] = sel(s, cases=[a, b], default=d, id=5)
}"#,
            &inputs,
        );
        assert!(matches!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::Sel { .. }
        ));
    }

    #[test]
    fn rotate_one_to_a_decode_only_when_the_index_cannot_wrap() {
        let source = r#"fn f(i: bits[8] id=1) -> bits[256] {
  one: bits[256] = literal(value=1, id=2)
  amount: bits[256] = zero_ext(i, new_bit_count=256, id=3)
  size: bits[64] = literal(value=256, id=4)
  index: bits[64] = zero_ext(i, new_bit_count=64, id=5)
  diff: bits[64] = sub(size, index, id=6)
  complement: bits[256] = zero_ext(diff, new_bit_count=256, id=7)
  l: bits[256] = shll(one, amount, id=8)
  r: bits[256] = shrl(one, complement, id=9)
  ret result: bits[256] = or(r, l, id=10)
}"#;
        let inputs = (0..256)
            .map(|i| vec![IrValue::make_ubits(8, i).unwrap()])
            .collect::<Vec<_>>();
        let f = optimized(source, &inputs);
        assert!(
            matches!(f.get_node(f.ret_node_ref.unwrap()).payload, P::Decode { arg, width: 256 } if arg == f.params[0])
        );
        for (source, args) in [
            (
                source.replace("bits[8]", "bits[9]"),
                vec![vec![IrValue::make_ubits(9, 256).unwrap()]],
            ),
            (source.replace("value=256", "value=255"), inputs.clone()),
            (source.replace("value=1,", "value=2,"), inputs),
        ] {
            let f = optimized(&source, &args);
            assert!(!matches!(
                f.get_node(f.ret_node_ref.unwrap()).payload,
                P::Decode { .. }
            ));
        }
    }

    #[test]
    fn fold_encode_decode_across_limb_boundaries() {
        let f = optimized(
            r#"fn f() -> (bits[8], bits[8], bits[3]) {
  bits: bits[129] = literal(value=0x100000000000000000000000000000004, id=1)
  index: bits[8] = encode(bits, id=2)
  hot: bits[132] = decode(index, width=132, id=3)
  back: bits[8] = encode(hot, id=4)
  outside: bits[3] = decode(bits, width=3, id=5)
  ret out: (bits[8], bits[8], bits[3]) = tuple(index, back, outside, id=6)
}"#,
            &[vec![]],
        );
        let expected = IrValue::parse_typed("(bits[8]:130, bits[8]:130, bits[3]:0)").unwrap();
        assert_eq!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::Literal(expected)
        );
    }

    #[test]
    fn move_array_select_to_the_written_element_in_either_arm() {
        let array =
            IrValue::parse_typed("[[bits[8]:1, bits[8]:2], [bits[8]:3, bits[8]:4]]").unwrap();
        let mut inputs = Vec::new();
        // Exercise each out-of-bounds dimension independently as well as
        // together.
        for i in 0..4 {
            for j in 0..4 {
                for write in [false, true] {
                    inputs.push(vec![
                        array.clone(),
                        IrValue::make_ubits(2, i).unwrap(),
                        IrValue::make_ubits(2, j).unwrap(),
                        IrValue::bool(write),
                    ]);
                }
            }
        }
        for (arms, assumed) in [("a, updated", false), ("updated, a", true)] {
            let f = optimized(
                &format!(
                    r#"fn f(a: bits[8][2][2] id=1, i: bits[2] id=2, j: bits[2] id=3, en: bits[1] id=4) -> bits[8][2][2] {{
  data: bits[8] = literal(value=42, id=5)
  updated: bits[8][2][2] = array_update(a, data, indices=[i, j], assumed_in_bounds={assumed}, id=6)
  ret out: bits[8][2][2] = sel(en, cases=[{arms}], id=7)
}}"#
                ),
                &inputs,
            );
            xlsynth_pir::ir_verify::verify_function(&f).unwrap();
            let P::ArrayUpdate {
                value,
                assumed_in_bounds,
                ..
            } = f.get_node(f.ret_node_ref.unwrap()).payload
            else {
                panic!("expected a single unconditional update");
            };
            assert_eq!(assumed_in_bounds, assumed);
            assert_eq!(f.get_node_ty(value), &Type::Bits(8));
            assert!(matches!(f.get_node(value).payload, P::Sel { .. }));
            assert!(f.nodes.iter().any(|n| matches!(n.payload, P::ArrayIndex {assumed_in_bounds, ..} if assumed_in_bounds == assumed)));
        }
    }

    #[test]
    fn keep_conditional_updates_of_token_elements_verifiable() {
        let mut f = Parser::new(
            r#"fn f(a: token[2] id=1, t: token id=2, i: bits[1] id=3, p: bits[1] id=4) -> token[2] {
  updated: token[2] = array_update(a, t, indices=[i], id=5)
  ret result: token[2] = sel(p, cases=[a, updated], id=6)
}"#,
        )
        .parse_fn()
        .unwrap();
        xlsynth_pir::ir_verify::verify_function(&f).unwrap();
        optimize_graph(
            &mut f.graph,
            &mut f.params,
            f.ret_node_ref.as_mut_slice(),
            &mut 0,
        );
        xlsynth_pir::ir_verify::verify_function(&f).unwrap();
        assert!(matches!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::Sel { .. }
        ));
    }

    #[test]
    fn avoid_duplicating_a_shared_update() {
        let f = optimized(
            r#"fn f(a: bits[8][4] id=1, i: bits[2] id=2, en: bits[1] id=3) -> (bits[8][4], bits[8][4]) {
  data: bits[8] = literal(value=42, id=4)
  updated: bits[8][4] = array_update(a, data, indices=[i], id=5)
  result: bits[8][4] = sel(en, cases=[a, updated], id=6)
  ret out: (bits[8][4], bits[8][4]) = tuple(result, updated, id=7)
}"#,
            &[],
        );
        assert_eq!(
            f.nodes
                .iter()
                .filter(|n| matches!(n.payload, P::ArrayUpdate { .. }))
                .count(),
            1
        );
        assert!(
            !f.nodes
                .iter()
                .any(|n| matches!(n.payload, P::ArrayIndex { .. }))
        );
    }

    #[test]
    fn simplify_unsigned_remainders_across_limbs() {
        let inputs = [
            IrBits::zero(129),
            IrBits::all_ones(129),
            IrBits::from_lsb_fn(129, |i| matches!(i, 0 | 63 | 64 | 65 | 128)),
        ]
        .map(|v| vec![IrValue::Bits(v)]);
        let f = optimized(
            r#"fn f(x: bits[129] id=1) -> (bits[129], bits[129], bits[129], bits[129]) {
  one: bits[129] = literal(value=1, id=2)
  sixteen: bits[129] = literal(value=16, id=3)
  word: bits[129] = literal(value=0x10000000000000000, id=4)
  high: bits[129] = literal(value=0x100000000000000000000000000000000, id=5)
  a: bits[129] = umod(x, one, id=6)
  b: bits[129] = umod(x, sixteen, id=7)
  c: bits[129] = umod(x, word, id=8)
  d: bits[129] = umod(x, high, id=9)
  ret result: (bits[129], bits[129], bits[129], bits[129]) = tuple(a, b, c, d, id=10)
}"#,
            &inputs,
        );
        xlsynth_pir::ir_verify::verify_function(&f).unwrap();
        let P::Tuple(results) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            panic!("expected tuple");
        };
        assert!(is_zero(&f.graph, results[0]));
        for (&result, expected) in results[1..].iter().zip([4, 64, 128]) {
            let P::ZeroExt {
                arg,
                new_bit_count: 129,
            } = f.get_node(result).payload
            else {
                panic!("expected a zero-extended remainder");
            };
            assert!(matches!(f.get_node(arg).payload,
                P::BitSlice { arg, start: 0, width } if arg == f.params[0] && width == expected));
        }
    }

    #[test]
    fn eliminate_remainder_of_zero_extended_index() {
        for width in [7, 8] {
            let inputs = (0..1u64 << width)
                .map(|v| vec![IrValue::make_ubits(width, v).unwrap()])
                .collect::<Vec<_>>();
            let f = optimized(
                &format!(
                    r#"fn f(x: bits[{width}] id=1) -> bits[256] {{
  index: bits[256] = zero_ext(x, new_bit_count=256, id=2)
  divisor: bits[256] = literal(value=256, id=3)
  ret amount: bits[256] = umod(index, divisor, id=4)
}}"#
                ),
                &inputs,
            );
            xlsynth_pir::ir_verify::verify_function(&f).unwrap();
            assert!(matches!(f.get_node(f.ret_node_ref.unwrap()).payload,
                P::ZeroExt { arg, new_bit_count: 256 } if arg == f.params[0]));
        }
    }

    #[test]
    fn keep_non_power_of_two_and_signed_remainders() {
        let f = optimized(
            r#"fn f(x: bits[65] id=1, y: bits[65] id=2) -> (bits[65], bits[65], bits[65], bits[65]) {
  zero: bits[65] = literal(value=0, id=3)
  split: bits[65] = literal(value=0x10000000000000001, id=4)
  eight: bits[65] = literal(value=8, id=5)
  a: bits[65] = umod(x, zero, id=6)
  b: bits[65] = umod(x, split, id=7)
  c: bits[65] = umod(x, y, id=8)
  d: bits[65] = smod(x, eight, id=9)
  ret result: (bits[65], bits[65], bits[65], bits[65]) = tuple(a, b, c, d, id=10)
}"#,
            &[vec![
                IrValue::all_ones_bits(65),
                IrValue::make_ubits(65, 3).unwrap(),
            ]],
        );
        assert_eq!(
            f.nodes
                .iter()
                .filter(|n| matches!(n.payload, P::Binop(B::Umod | B::Smod, ..)))
                .count(),
            4
        );
    }

    #[test]
    fn strip_only_product_extensions_with_matching_signedness() {
        for op in ["umul", "smul"] {
            let f = optimized(
                &format!(
                    r#"fn f(x: bits[8] id=1, y: bits[7] id=2) -> bits[32] {{
  a: bits[16] = zero_ext(x, new_bit_count=16, id=3)
  b: bits[16] = sign_ext(y, new_bit_count=16, id=4)
  ret product: bits[32] = {op}(a, b, id=5)
}}"#
                ),
                &[vec![IrValue::all_ones_bits(8), IrValue::all_ones_bits(7)]],
            );
            let P::Binop(_, a, b) = f.get_node(f.ret_node_ref.unwrap()).payload else {
                panic!("expected a product");
            };
            assert_eq!([a, b].contains(&f.params[0]), op == "umul");
            assert_eq!([a, b].contains(&f.params[1]), op == "smul");
        }
    }

    #[test]
    fn constant_multiply_uses_result_width() {
        let f = optimized(
            r#"fn f() -> (bits[8], bits[20]) {
  lhs: bits[8] = literal(value=255, id=1)
  rhs: bits[8] = literal(value=3, id=2)
  lo: bits[8] = umul(lhs, rhs, id=3)
  hi: bits[20] = smul(lhs, rhs, id=4)
  ret result: (bits[8], bits[20]) = tuple(lo, hi, id=5)
}"#,
            &[vec![]],
        );
        assert!(matches!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::Literal(_)
        ));
    }

    #[test]
    fn wide_shift_and_slice_zero_fill_at_boundary() {
        let cases: Vec<_> = [0, 1, 64, 65, 100, 128, 129, 255]
            .into_iter()
            .map(|i| {
                vec![
                    IrValue::all_ones_bits(129),
                    IrValue::make_ubits(8, i).unwrap(),
                ]
            })
            .collect();
        let f = optimized(
            r#"fn f(x: bits[129] id=1, k: bits[8] id=2) -> bits[64] {
  shifted: bits[129] = shrl(x, k, id=3)
  ret low: bits[64] = bit_slice(shifted, start=0, width=64, id=4)
}"#,
            &cases,
        );
        assert!(matches!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::DynamicBitSlice { .. }
        ));
    }

    #[test]
    fn construct_array_from_complete_writes_in_index_order() {
        let f = optimized(
            r#"fn f(x: bits[8] id=1, y: bits[8] id=2, z: bits[8] id=3) -> bits[8][3] {
  base: bits[8][3] = literal(value=[0, 0, 0], id=4)
  zero: bits[129] = literal(value=0, id=5)
  one: bits[129] = literal(value=1, id=6)
  two: bits[129] = literal(value=2, id=7)
  a: bits[8][3] = array_update(base, x, indices=[two], id=8)
  b: bits[8][3] = array_update(a, y, indices=[zero], id=9)
  c: bits[8][3] = array_update(b, x, indices=[one], id=10)
  ret d: bits[8][3] = array_update(c, z, indices=[two], id=11)
}"#,
            &[vec![
                IrValue::make_ubits(8, 7).unwrap(),
                IrValue::make_ubits(8, 11).unwrap(),
                IrValue::make_ubits(8, 23).unwrap(),
            ]],
        );
        xlsynth_pir::ir_verify::verify_function(&f).unwrap();
        assert_eq!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::Array(vec![f.params[1], f.params[0], f.params[2]])
        );
        assert_eq!(f.nodes.len(), 5); // Nil, three parameters and the array.
    }

    #[test]
    fn preserve_incomplete_and_dynamic_array_writes() {
        let input = IrValue::parse_typed("[bits[8]:7, bits[8]:11]").unwrap();
        for index in ["zero", "i", "far"] {
            let f = optimized(
                &format!(
                    r#"fn f(a: bits[8][2] id=1, x: bits[8] id=2, i: bits[1] id=3) -> bits[8][2] {{
  zero: bits[1] = literal(value=0, id=4)
  far: bits[129] = literal(value=0x10000000000000001, id=5)
  b: bits[8][2] = array_update(a, x, indices=[zero], id=6)
  ret c: bits[8][2] = array_update(b, x, indices=[{index}], id=7)
}}"#
                ),
                &[vec![
                    input.clone(),
                    IrValue::make_ubits(8, 3).unwrap(),
                    IrValue::bool(false),
                ]],
            );
            assert!(matches!(
                f.get_node(f.ret_node_ref.unwrap()).payload,
                P::ArrayUpdate { .. }
            ));
        }
    }

    #[test]
    fn keep_shared_prefix_when_reconstructing_an_array() {
        let f = optimized(
            r#"fn f(x: bits[8] id=1, y: bits[8] id=2) -> (bits[8][2], bits[8][2]) {
  base: bits[8][2] = literal(value=[0, 0], id=3)
  zero: bits[1] = literal(value=0, id=4)
  one: bits[1] = literal(value=1, id=5)
  shared: bits[8][2] = array_update(base, x, indices=[zero], id=6)
  b: bits[8][2] = array_update(shared, y, indices=[zero], id=7)
  c: bits[8][2] = array_update(b, x, indices=[one], id=8)
  ret result: (bits[8][2], bits[8][2]) = tuple(shared, c, id=9)
}"#,
            &[vec![
                IrValue::make_ubits(8, 7).unwrap(),
                IrValue::make_ubits(8, 11).unwrap(),
            ]],
        );
        let P::Tuple(fields) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            panic!("expected both array results");
        };
        assert!(matches!(
            f.get_node(fields[0]).payload,
            P::ArrayUpdate { .. }
        ));
        assert_eq!(
            f.get_node(fields[1]).payload,
            P::Array(vec![f.params[1], f.params[0]])
        );
    }

    #[test]
    fn reuse_literal_storage_across_single_use_array_updates() {
        let mut f = Parser::new(
            r#"fn f() -> bits[8][3] {
  a: bits[8][3] = literal(value=[0, 0, 0], id=1)
  zero: bits[8] = literal(value=0, id=2)
  one: bits[8] = literal(value=1, id=3)
  two: bits[8] = add(one, one, id=4)
  b: bits[8][3] = array_update(a, two, indices=[zero], id=5)
  c: bits[8][3] = array_update(b, one, indices=[two], id=6)
  ret d: bits[8][3] = array_update(c, one, indices=[one], id=7)
}"#,
        )
        .parse_fn()
        .unwrap();
        let P::Literal(base) = &f.nodes[1].payload else {
            panic!("expected literal")
        };
        let allocation = base.as_elements().unwrap().as_ptr();
        simplify_graph(&mut f.graph, &mut f.params, f.ret_node_ref.as_mut_slice());
        let P::Literal(result) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            panic!("expected folded array")
        };
        assert_eq!(result.as_elements().unwrap().as_ptr(), allocation);
        assert_eq!(
            result,
            &IrValue::parse_typed("[bits[8]:2, bits[8]:1, bits[8]:1]").unwrap()
        );
        assert_eq!(f.nodes.len(), 2); // Nil and the final literal.
    }

    #[test]
    fn preserve_shared_array_results_across_updates_and_aliases() {
        for input in ["a", "alias"] {
            let mut f = Parser::new(&format!(
                r#"fn f() -> bits[8][2] {{
  a: bits[8][2] = literal(value=[1, 2], id=1)
  alias: bits[8][2] = identity(a, id=2)
  i: bits[8] = literal(value=0, id=3)
  ret b: bits[8][2] = array_update({input}, i, indices=[i], id=4)
}}"#
            ))
            .parse_fn()
            .unwrap();
            let mut roots = [NodeRef { index: 2 }, f.ret_node_ref.unwrap()];
            simplify_graph(&mut f.graph, &mut f.params, &mut roots);
            for (r, expected) in roots
                .into_iter()
                .zip(["[bits[8]:1, bits[8]:2]", "[bits[8]:0, bits[8]:2]"])
            {
                assert_eq!(
                    f.get_node(r).payload,
                    P::Literal(IrValue::parse_typed(expected).unwrap())
                );
            }
        }
    }

    #[test]
    fn dead_array_update_cannot_consume_a_live_literal() {
        let f = optimized(
            r#"fn f() -> bits[8] {
  a: bits[8][2] = literal(value=[42, 3], id=1)
  zero: bits[8] = literal(value=0, id=2)
  dead: bits[8][2] = array_update(a, zero, indices=[zero], id=3)
  ret read: bits[8] = array_index(a, indices=[zero], id=4)
}"#,
            &[vec![]],
        );
        assert!(matches!(&f.get_node(f.ret_node_ref.unwrap()).payload,
            P::Literal(value) if value.bits_equals_u64_value(42)));
    }

    #[test]
    fn fold_literal_read_past_an_unrelated_update() {
        let f = optimized(
            r#"fn f(x: bits[8] id=1) -> bits[8] {
  base: bits[8][2] = literal(value=[3, 42], id=2)
  zero: bits[1] = literal(value=0, id=3)
  far: bits[8] = literal(value=7, id=4)
  updated: bits[8][2] = array_update(base, x, indices=[zero], id=5)
  ret read: bits[8] = array_index(updated, indices=[far], id=6)
}"#,
            &[vec![IrValue::make_ubits(8, 9).unwrap()]],
        );
        assert!(matches!(&f.get_node(f.ret_node_ref.unwrap()).payload,
            P::Literal(value) if value.bits_equals_u64_value(42)));
    }

    #[test]
    fn read_clamps_and_update_ignores_out_of_range_index() {
        let f = optimized(
            r#"fn f(a: bits[8] id=1, b: bits[8] id=2, c: bits[8] id=3) -> bits[8] {
  pair: bits[8][2] = array(a, b, id=4)
  one: bits[8] = literal(value=1, id=5)
  far: bits[8] = literal(value=3, id=6)
  w0: bits[8][2] = array_update(pair, c, indices=[one], id=7)
  w1: bits[8][2] = array_update(w0, a, indices=[far], id=8)
  ret r: bits[8] = array_index(w1, indices=[far], id=9)
}"#,
            &[vec![
                IrValue::make_ubits(8, 12).unwrap(),
                IrValue::make_ubits(8, 3).unwrap(),
                IrValue::make_ubits(8, 77).unwrap(),
            ]],
        );
        assert_eq!(f.ret_node_ref, Some(f.params[2]));
    }

    #[test]
    fn preserve_a_forward_reference_without_reordering_events() {
        let mut f = Parser::new(
            r#"fn f(x: bits[1] id=1) -> bits[1] {
  guard: bits[1] = identity(x, id=2)
  hit: () = cover(guard, label="hit", id=3)
  ret result: bits[1] = not(guard, id=4)
}"#,
        )
        .parse_fn()
        .unwrap();
        // Swap two nodes so the cover refers forward to its guard.
        f.nodes.swap(2, 3);
        let P::Cover { predicate, .. } = &mut f.nodes[2].payload else {
            panic!("expected cover")
        };
        predicate.index = 3;
        f.nodes[4].payload = P::Unop(Unop::Not, NodeRef { index: 3 });
        let expected = f.to_string();
        let mut id = 4;
        optimize_graph(
            &mut f.graph,
            &mut f.params,
            f.ret_node_ref.as_mut_slice(),
            &mut id,
        );
        assert_eq!(f.to_string(), expected);
    }

    #[test]
    fn slices_do_not_skip_partially_overlapping_updates() {
        let f = optimized(
            r#"fn f(base: bits[16] id=1, x: bits[8] id=2) -> (bits[4], bits[8], bits[8]) {
  k: bits[8] = literal(value=4, id=3)
  updated: bits[16] = bit_slice_update(base, k, x, id=4)
  low: bits[4] = bit_slice(updated, start=0, width=4, id=5)
  field: bits[8] = bit_slice(updated, start=4, width=8, id=6)
  overlap: bits[8] = bit_slice(updated, start=8, width=8, id=7)
  ret result: (bits[4], bits[8], bits[8]) = tuple(low, field, overlap, id=8)
}"#,
            &[vec![
                IrValue::make_ubits(16, 0xa555).unwrap(),
                IrValue::make_ubits(8, 0x72).unwrap(),
            ]],
        );
        let P::Tuple(fields) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            panic!("expected tuple")
        };
        assert_eq!(fields[1], f.params[1]);
        assert!(
            matches!(f.get_node(fields[0]).payload, P::BitSlice {arg, ..} if arg == f.params[0])
        );
        assert!(
            matches!(f.get_node(fields[2]).payload, P::BitSlice {arg, ..} if matches!(f.get_node(arg).payload, P::BitSliceUpdate { .. }))
        );
    }

    #[test]
    fn packed_fields_retain_bit_order() {
        let f = optimized(
            r#"fn f(x: bits[64] id=1, y: bits[64] id=2) -> bits[128] {
  lo: bits[128] = zero_ext(x, new_bit_count=128, id=3)
  hi: bits[128] = zero_ext(y, new_bit_count=128, id=4)
  offset: bits[8] = literal(value=64, id=5)
  shifted: bits[128] = shll(hi, offset, id=6)
  ret result: bits[128] = or(shifted, lo, id=7)
}"#,
            &[vec![
                IrValue::make_ubits(64, 5).unwrap(),
                IrValue::make_ubits(64, 13).unwrap(),
            ]],
        );
        assert!(matches!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::Nary(N::Concat, _)
        ));
    }

    /// Optimize a three-field pack and check the result against the
    /// interpreter.
    fn optimize_packed_fields(nested: &str, operands: &str, mid: usize, hi: usize) -> Fn {
        optimized(
            &format!(
                r#"fn f(x: bits[32] id=1, y: bits[32] id=2, z: bits[32] id=3) -> bits[96] {{
  lo: bits[96] = zero_ext(x, new_bit_count=96, id=4)
  y_ext: bits[96] = zero_ext(y, new_bit_count=96, id=5)
  z_ext: bits[96] = zero_ext(z, new_bit_count=96, id=6)
  a: bits[8] = literal(value={mid}, id=7)
  b: bits[8] = literal(value={hi}, id=8)
  mid: bits[96] = shll(y_ext, a, id=9)
  hi: bits[96] = shll(z_ext, b, id=10)
  pair: bits[96] = or({nested}, id=11)
  ret result: bits[96] = or({operands}, id=12)
}}"#
            ),
            &[vec![
                IrValue::make_ubits(32, 0x8000_0001).unwrap(),
                IrValue::make_ubits(32, 0x8000_0003).unwrap(),
                IrValue::make_ubits(32, 0x8000_0005).unwrap(),
            ]],
        )
    }

    #[test]
    fn packed_fields_ignore_or_order_and_association() {
        for (nested, operands) in [
            ("lo, mid", "pair, hi"),
            ("mid, hi", "lo, pair"),
            ("hi, lo", "pair, mid"),
            ("lo, mid", "hi, lo, mid"),
        ] {
            let f = optimize_packed_fields(nested, operands, 32, 64);
            assert_eq!(
                f.get_node(f.ret_node_ref.unwrap()).payload,
                P::Nary(N::Concat, vec![f.params[2], f.params[1], f.params[0]]),
                "pair = or({nested}), result = or({operands})"
            );
        }
    }

    #[test]
    fn packed_fields_allow_gaps_overlap_and_truncation() {
        for (operands, mid, hi) in [
            ("mid, hi", 32, 64),     // Missing low field.
            ("lo, hi", 32, 64),      // Interior gap.
            ("lo, mid, hi", 33, 64), // Overlap with the high field.
            ("lo, mid, hi", 32, 65), // Truncated high field.
        ] {
            let f = optimize_packed_fields("lo, mid", operands, mid, hi);
            assert!(matches!(
                f.get_node(f.ret_node_ref.unwrap()).payload,
                P::Nary(N::Concat, _)
            ));
        }
    }

    #[test]
    fn simplification_redirects_port_and_register_roots_in_order()
    -> Result<(), Box<dyn std::error::Error>> {
        let ir = r#"package test
top block delay(clk: clock, x: bits[8], y: bits[8]) {
  reg q(bits[8])
  x: bits[8] = input_port(name=x, id=1)
  old: bits[8] = register_read(register=q, id=2)
  forwarded: bits[8] = identity(x, id=3)
  delayed: bits[8] = identity(old, id=4)
  w: () = register_write(forwarded, register=q, id=5)
  y: () = output_port(delayed, name=y, id=6)
}"#;
        let package = Parser::new(ir)
            .parse_and_validate_package()
            .map_err(|e| e.to_string())?;
        let plan = BlockEvalPlan::prepare_graph(&package, "delay")?;
        let mut cycle = plan.graph().clone();
        simplify_graph(&mut cycle.graph, &mut cycle.params, &mut cycle.results);
        let [x, q] = cycle.params[..] else {
            panic!("expected input port and register read")
        };
        assert_eq!(cycle.results, [q, x]);
        Ok(())
    }

    #[test]
    fn flatten_large_concat_only_into_its_single_live_user() {
        let f = Parser::new(
            r#"fn f(a: bits[1] id=1, b: bits[1] id=2) -> bits[10] {
  wide: bits[9] = concat(a, b, a, b, a, b, a, b, a, id=3)
  other: bits[10] = concat(wide, b, id=4)
  ret out: bits[10] = concat(wide, a, id=5)
}"#,
        )
        .parse_fn()
        .unwrap();
        let other = NodeRef { index: 4 };
        let out = f.ret_node_ref.unwrap();
        // Nine fields exceed the threshold for duplicating a shared concat.
        for (mut roots, expected_parts) in [(vec![out], 10), (vec![out, other], 2)] {
            let mut graph = f.graph.clone();
            fold_and_simplify(&mut graph, &mut roots, None).unwrap();
            let P::Nary(N::Concat, parts) = &graph.get_node(out).payload else {
                panic!("expected a concat")
            };
            assert_eq!(parts.len(), expected_parts);
            assert_eq!(graph.get_node(other).payload, f.get_node(other).payload);
        }
    }

    #[test]
    fn forwarding_a_shared_select_does_not_duplicate_a_large_concat() {
        let f = optimized(
            r#"fn f(a: bits[1] id=1, b: bits[1] id=2, x: bits[9] id=3) -> (bits[10], bits[10]) {
  wide: bits[9] = concat(a, b, a, b, a, b, a, b, a, id=4)
  one: bits[1] = literal(value=1, id=5)
  shared: bits[9] = sel(one, cases=[x, wide], id=6)
  lhs: bits[10] = concat(shared, a, id=7)
  rhs: bits[10] = concat(shared, b, id=8)
  ret result: (bits[10], bits[10]) = tuple(lhs, rhs, id=9)
}"#,
            &[vec![
                IrValue::bool(true),
                IrValue::bool(false),
                IrValue::all_ones_bits(9),
            ]],
        );
        let sizes = f
            .nodes
            .iter()
            .filter_map(|node| match &node.payload {
                P::Nary(N::Concat, args) => Some(args.len()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(sizes, [9, 2, 2]);
    }

    #[test]
    fn remove_no_op_extensions() {
        let f = optimized(
            r#"fn f(x: bits[9] id=1) -> bits[9] {
  s: bits[9] = sign_ext(x, new_bit_count=9, id=2)
  ret z: bits[9] = zero_ext(s, new_bit_count=9, id=3)
}"#,
            &[vec![IrValue::all_ones_bits(9)]],
        );
        assert_eq!(f.ret_node_ref, Some(f.params[0]));
    }

    #[test]
    fn narrow_product_keeps_its_declared_width_for_the_next_add() {
        let f = optimized(
            r#"fn offset() -> bits[32] {
  stride: bits[32] = literal(value=65537, id=1)
  product: bits[32] = umul(stride, stride, id=2)
  ret sum: bits[32] = add(product, stride, id=3)
}"#,
            &[vec![]],
        );
        assert!(matches!(&f.get_node(f.ret_node_ref.unwrap()).payload,
            P::Literal(v) if v.bits_equals_u64_value(196610)));
    }

    #[test]
    fn wide_computed_offset_into_concatenated_fields() {
        let mut f = Parser::new(
            r#"fn field(a: bits[8] id=1, b: bits[8] id=2) -> bits[8] {
  ab: bits[16] = concat(a, b, id=3)
  four: bits[137] = literal(value=4, id=4)
  offset: bits[137] = add(four, four, id=5)
  ret high: bits[8] = dynamic_bit_slice(ab, offset, width=8, id=6)
}"#,
        )
        .parse_fn()
        .unwrap();
        simplify_graph(&mut f.graph, &mut f.params, f.ret_node_ref.as_mut_slice());
        assert_eq!(f.ret_node_ref, Some(f.params[0]));
    }
}
