// SPDX-License-Identifier: Apache-2.0
//! Make independent calls explicit in PIR, before choosing an execution
//! strategy.

use crate::ir::{
    ArrayTypeData, Fn, NaryOp, Node, NodePayload as P, NodeRef, Package, PackageMember, Type,
};
use crate::ir_eval::evaluation_order;
use crate::ir_rebase_ids::package_max_emitted_node_id;
use crate::ir_utils::{
    compact_and_toposort_in_place, is_observable_effect_root, operands, remap_payload_with,
};
use crate::{IrValue, dce};
use std::collections::{BTreeMap, BTreeSet};

/// All arguments must be available before any call's first consumer.
struct Group {
    calls: Vec<NodeRef>,
    first_use: usize,
}

/// Partition the schedule at the earliest consumer of any outstanding result.
fn groups(f: &Fn, order: &[NodeRef]) -> BTreeMap<String, Vec<Group>> {
    // Walking backward leaves the earliest reader in each slot. A value
    // with no readers in the graph can wait until the end of the schedule.
    let mut first_use = vec![order.len(); f.nodes.len()];
    for (i, &n) in order.iter().enumerate().rev() {
        for a in operands(&f.get_node(n).payload) {
            first_use[a.index] = i;
        }
    }
    let mut groups = BTreeMap::<String, Vec<Group>>::new();
    for (i, &n) in order.iter().enumerate() {
        let P::Invoke { to_apply, .. } = &f.get_node(n).payload else {
            continue;
        };
        let list = groups.entry(to_apply.clone()).or_default();
        // We emit the map at the last call in the group. In the sequence
        // a = f(x), b = f(y), c = f(a), we can delay a until b. The call
        // at c reads a, so it starts a new group when i == first_use.
        if list.last().is_none_or(|g| i >= g.first_use) {
            list.push(Group {
                calls: vec![],
                first_use: order.len(),
            });
        }
        let g = list.last_mut().expect("started a group");
        g.calls.push(n);
        g.first_use = g.first_use.min(first_use[n.index]);
    }
    groups
}

/// The new map and its live argument indices in the original signature.
struct Map {
    name: String,
    args: Vec<usize>,
    element: Type,
    calls: Vec<NodeRef>,
}

/// Unary body and its live operands in the original function.
struct UnaryBody {
    body: Fn,
    args: Vec<usize>,
}

/// Specialize a pure helper to map's unary signature. Drop unused inputs and
/// pack multiple live bit vectors into one element, first argument low.
fn unary(f: &Fn) -> Result<Option<UnaryBody>, String> {
    // Delaying even an unused call can change which failure we report
    // first. A bad in-bounds promise can raise an event, and a nested
    // call or loop can hide effects in another function.
    if f.ffi_proto().is_some()
        || f.nodes.iter().any(|n| {
            is_observable_effect_root(&n.payload)
                || matches!(
                    n.payload,
                    P::ArrayIndex {
                        assumed_in_bounds: true,
                        ..
                    } | P::ArrayUpdate {
                        assumed_in_bounds: true,
                        ..
                    }
                )
        })
    {
        return Ok(None);
    }
    let mut body = dce::remove_dead_nodes(f);
    // DCE preserves the original signature. Only pack arguments the body
    // still reads, including a parameter returned directly by the callee.
    let mut used = vec![false; body.nodes.len()];
    used[body.ret_node_ref.expect("verified function").index] = true;
    for n in &body.nodes {
        for a in operands(&n.payload) {
            used[a.index] = true;
        }
    }
    let mut args = Vec::new();
    for (i, p) in std::mem::take(&mut body.params).into_iter().enumerate() {
        if used[p.index] {
            args.push(i);
            body.params.push(p);
        } else {
            body.get_node_mut(p).payload = P::Nil;
        }
    }
    if args.is_empty() || body.param_nodes().any(|n| !matches!(n.ty, Type::Bits(1..))) {
        return Ok(None);
    }
    if args.len() > 1 {
        let Some(bits) = body
            .param_nodes()
            .try_fold(0usize, |w, n| w.checked_add(n.ty.bit_count()))
        else {
            return Ok(None);
        };
        let ty = Type::Bits(bits);
        let packed = NodeRef {
            index: body.nodes.len(),
        };
        body.nodes.push(Node {
            ty,
            payload: P::Param,
            name: Some("map_input".into()),
            text_id: 0,
            pos: None,
        });
        // For f(x: u13, b: u7), the caller packs b ++ x. Reusing the
        // parameter nodes as slices keeps every existing use of x and b
        // wired to the right field of the new input.
        let mut start = 0;
        for p in std::mem::replace(&mut body.params, vec![packed]) {
            let width = body.get_node_ty(p).bit_count();
            body.get_node_mut(p).payload = P::BitSlice {
                arg: packed,
                start,
                width,
            };
            start += width;
        }
    }
    compact_and_toposort_in_place(&mut body)?;
    Ok(Some(UnaryBody { body, args }))
}

/// Replace independent calls in one function of a verified package with maps.
/// The caller chooses which pure bodies and group sizes justify packing.
/// Returns `None` without copying the package if no group qualifies.
pub fn form_maps(
    package: &Package,
    entry: &str,
    min_calls: usize,
    eligible: impl std::ops::Fn(&Fn) -> bool,
) -> Result<Option<Package>, String> {
    let top = package
        .get_fn(entry)
        .ok_or_else(|| format!("missing function {entry}"))?;
    let min = min_calls.max(2);
    if top
        .nodes
        .iter()
        .filter(|n| matches!(n.payload, P::Invoke { .. }))
        .nth(min - 1)
        .is_none()
    {
        return Ok(None);
    }
    let order: Vec<_> = evaluation_order(top).collect();
    let mut next = package_max_emitted_node_id(package);
    let mut fresh = || {
        next = next.checked_add(1).ok_or("exhausted node ids")?;
        Ok::<_, String>(next)
    };
    let mut maps = BTreeMap::new();
    let mut replaced = vec![false; top.nodes.len()];
    let mut helpers = vec![];
    let mut taken: BTreeSet<_> = package
        .members
        .iter()
        .map(|m| m.graph().name.clone())
        .collect();
    for (name, groups) in groups(top, &order) {
        let largest = groups.iter().map(|g| g.calls.len()).max().unwrap_or(0);
        if largest < min {
            continue;
        }
        let f = package
            .get_fn(&name)
            .ok_or_else(|| format!("missing callee {name}"))?;
        let Some(UnaryBody { mut body, args }) = unary(f)? else {
            continue;
        };
        if !eligible(&body) {
            continue;
        }
        let element = body.get_node_ty(body.params[0]).clone();
        // An existing unary function already has the signature map needs.
        // For other signatures, keep the original for scalar call sites
        // and share one packed helper across all groups of this callee.
        if f.params.len() > 1 {
            body.name = format!("{name}__map");
            while !taken.insert(body.name.clone()) {
                body.name.push('_');
            }
            for n in body.nodes.iter_mut().skip(1) {
                // A cloned default name such as add.42 may carry a stale id.
                n.name = matches!(n.payload, P::Param).then(|| "map_input".to_string());
                n.text_id = fresh()?;
            }
        }
        for g in groups.into_iter().filter(|g| g.calls.len() >= min) {
            for &n in &g.calls {
                replaced[n.index] = true;
            }
            let last = *g.calls.last().expect("nonempty group");
            maps.insert(
                last.index,
                Map {
                    name: body.name.clone(),
                    args: args.clone(),
                    element: element.clone(),
                    calls: g.calls,
                },
            );
        }
        if body.name != name {
            helpers.push(PackageMember::Function(body));
        }
    }
    if maps.is_empty() {
        return Ok(None);
    }
    // Rebuild in evaluation order so no independent traces, failed assumptions
    // or assertions can change order. Only pure calls move to the last site.
    let old = &top.nodes;
    let mut alias = vec![NodeRef { index: 0 }; old.len()];
    let mut nodes = Vec::with_capacity(old.len());
    for n in order {
        if !replaced[n.index] {
            let mut node = old[n.index].clone();
            node.payload = remap_payload_with(&node.payload, |(_, a)| alias[a.index]);
            alias[n.index] = NodeRef { index: nodes.len() };
            nodes.push(node);
            continue;
        }
        // Skip earlier calls in the group. The last call has all the
        // inputs, and the first-use check guarantees that no intervening
        // node has tried to read any of their aliases.
        let Some(m) = maps.remove(&n.index) else {
            continue;
        };
        let mut add = |ty: Type, payload: P| -> Result<NodeRef, String> {
            let index = nodes.len();
            nodes.push(Node {
                text_id: fresh()?,
                ty,
                payload,
                name: None,
                pos: None,
            });
            Ok(NodeRef { index })
        };
        let mut rows = Vec::with_capacity(m.calls.len());
        for call in &m.calls {
            let P::Invoke { operands, .. } = &old[call.index].payload else {
                unreachable!()
            };
            // Concat puts its first operand at the high end. Reverse the
            // fields so unary() finds the first live argument at bit 0.
            let fields: Vec<_> = m
                .args
                .iter()
                .rev()
                .map(|&i| alias[operands[i].index])
                .collect();
            rows.push(if fields.len() == 1 {
                fields[0]
            } else {
                add(m.element.clone(), P::Nary(NaryOp::Concat, fields))?
            });
        }
        let element_count = rows.len();
        let array_ty = |ty| {
            Type::Array(ArrayTypeData {
                element_type: Box::new(ty),
                element_count,
            })
        };
        let array = add(array_ty(m.element), P::Array(rows))?;
        let result = old[n.index].ty.clone();
        let out = add(
            array_ty(result.clone()),
            P::Map {
                array,
                to_apply: m.name,
            },
        )?;
        // Each old call becomes a read of its own row. The largest index
        // is element_count - 1, so 64 calls need only six index bits.
        let w = (usize::BITS - (element_count - 1).leading_zeros()) as usize;
        for (i, call) in m.calls.iter().enumerate() {
            let idx = add(
                Type::Bits(w),
                P::Literal(IrValue::make_ubits(w, i as u64).map_err(|e| e.to_string())?),
            )?;
            alias[call.index] = add(
                result.clone(),
                P::ArrayIndex {
                    array: out,
                    indices: vec![idx],
                    assumed_in_bounds: false,
                },
            )?;
        }
    }
    let mut mapped = package.clone();
    let top = mapped.get_fn_mut(entry).expect("checked entry");
    top.nodes = nodes;
    for p in &mut top.params {
        *p = alias[p.index];
    }
    top.ret_node_ref = top.ret_node_ref.map(|n| alias[n.index]);
    mapped.members.extend(helpers);
    Ok(Some(mapped))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir_parser::Parser;

    #[test]
    fn keep_effectful_calls_in_order() {
        let text = r#"package events
fn observe(x: bits[8] id=1) -> bits[8] {
  t: token = after_all(id=2)
  yes: bits[1] = literal(value=1, id=3)
  tr: token = trace(t, yes, format="x={}", data_operands=[x], verbosity=0, id=4)
  ret out: bits[8] = not(x, id=5)
}
top fn f(x: bits[8] id=6, y: bits[8] id=7) -> bits[16] {
  a: bits[8] = invoke(x, to_apply=observe, id=8)
  b: bits[8] = invoke(y, to_apply=observe, id=9)
  ret result: bits[16] = concat(a, b, id=10)
}"#;
        let package = Parser::new(text).parse_and_validate_package().unwrap();
        assert!(form_maps(&package, "f", 2, |_| true).unwrap().is_none());
    }
}
