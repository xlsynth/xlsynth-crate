// SPDX-License-Identifier: Apache-2.0
//! Make independent calls explicit in PIR, before choosing an execution
//! strategy.

use crate::passes::dce;
use std::collections::{BTreeMap, BTreeSet};
use xlsynth_pir::IrValue;
use xlsynth_pir::block_inline::instance_dependencies;
use xlsynth_pir::ir::{
    ArrayTypeData, Fn, NaryOp, Node, NodeGraph, NodePayload as P, NodeRef, Package, PackageMember,
    Type,
};
use xlsynth_pir::ir_eval::evaluation_order;
use xlsynth_pir::ir_rebase_ids::package_max_emitted_node_id;
use xlsynth_pir::ir_utils::{
    allocate_node_id, compact_and_toposort_in_place, get_sccs, is_observable_effect_root, operands,
    remap_payload_with,
};

/// Scalar nodes run first. Calls in this wave can read those nodes or
/// earlier waves, but never another call in the same wave.
#[derive(Default)]
struct Wave<'a> {
    scalar: Vec<NodeRef>,
    calls: BTreeMap<&'a str, Vec<NodeRef>>,
}

/// Calls and loops can hide effects. A bad in-bounds promise can also
/// produce an event, even if nobody reads the result.
fn may_have_effects(p: &P) -> bool {
    is_observable_effect_root(p)
        || matches!(
            p,
            P::ArrayIndex {
                assumed_in_bounds: true,
                ..
            } | P::ArrayUpdate {
                assumed_in_bounds: true,
                ..
            }
        )
}

/// Schedule each node in the first wave that has all of its inputs.
/// For a = f(x), b = f(a), c = f(y), d = f(c), run a and c together,
/// then b and d, even though the input lists b before c.
fn schedule<'a>(
    f: &'a NodeGraph,
    bodies: &BTreeMap<&str, UnaryBody>,
) -> Result<Vec<Wave<'a>>, String> {
    // A retained instance consumes all of its arguments before returning
    // any output. These edges affect both traversal order and wave number:
    // f(x) feeding a child and f(child.out) cannot share a map.
    let dependencies = instance_dependencies(f);
    let inputs = |n: NodeRef| dependencies.get(&n).into_iter().flatten().copied();
    let mut waves = vec![Wave::default()];
    let mut ready = vec![0; f.nodes.len()];
    let mut last_effect = 0;
    let mut schedule_node = |n: NodeRef| {
        let p = &f.get_node(n).payload;
        let wave = operands(p)
            .into_iter()
            .chain(inputs(n))
            .map(|a| ready[a.index])
            .fold(last_effect, usize::max);
        if let P::Invoke { to_apply, .. } = p
            && bodies.contains_key(to_apply.as_str())
        {
            waves[wave].calls.entry(to_apply).or_default().push(n);
            // Scalar logic can use its inputs immediately. A map runs at
            // the end of the wave, so its results feed the next wave.
            ready[n.index] = wave + 1;
            if wave + 1 == waves.len() {
                waves.push(Wave::default());
            }
        } else {
            // If a trace waits for a map, a later independent trace must
            // wait too. Keep subsequent work behind that same boundary.
            if may_have_effects(p) {
                last_effect = wave;
            }
            waves[wave].scalar.push(n);
            ready[n.index] = wave;
        }
    };
    if dependencies.is_empty() {
        evaluation_order(f).for_each(schedule_node);
    } else {
        for component in get_sccs(f, inputs).map_err(|e| e.to_string())? {
            if component.cyclic {
                // Legal feedback may require inlining a child first. Leave
                // such a graph intact rather than batching across a cycle.
                return Ok(Vec::new());
            }
            schedule_node(component.nodes[0]);
        }
    }
    Ok(waves)
}

/// Unary body and its live operands in the original function.
struct UnaryBody {
    body: Fn,
    args: Vec<usize>,
}

/// Specialize a pure helper to map's unary signature. Drop unused inputs and
/// pack multiple live bit vectors into one element, first argument low.
fn unary(f: &Fn) -> Result<Option<UnaryBody>, String> {
    if f.ffi_proto().is_some() || f.nodes.iter().any(|n| may_have_effects(&n.payload)) {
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

/// Check a single callee using the same live argument packing as map formation.
/// This does not check the number or independence of calls at any site.
pub fn is_map_candidate(f: &Fn, eligible: impl std::ops::Fn(&Fn) -> bool) -> Result<bool, String> {
    Ok(unary(f)?.is_some_and(|u| eligible(&u.body)))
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
    let Some(rewrite) = map_calls(package, top, std::iter::empty(), min_calls, eligible)? else {
        return Ok(None);
    };
    let mut mapped = package.clone();
    let top = mapped.get_fn_mut(entry).expect("checked entry");
    top.nodes = rewrite.nodes;
    for p in &mut top.params {
        *p = rewrite.alias[p.index];
    }
    top.ret_node_ref = top.ret_node_ref.map(|n| rewrite.alias[n.index]);
    mapped.members.extend(rewrite.helpers);
    Ok(Some(mapped))
}

/// Form maps directly in a verified function or block graph. Retained blocks
/// share the same name and ID space but are never candidates for batching.
/// Append unary helpers to the package and return the old-to-new node mapping
/// for the caller to remap its interface.
pub fn form_maps_in_graph<'a>(
    package: &mut Package,
    graph: &mut NodeGraph,
    siblings: impl IntoIterator<Item = &'a NodeGraph>,
    min_calls: usize,
    eligible: impl std::ops::Fn(&Fn) -> bool,
) -> Result<Option<Vec<NodeRef>>, String> {
    let Some(rewrite) = map_calls(package, graph, siblings, min_calls, eligible)? else {
        return Ok(None);
    };
    graph.nodes = rewrite.nodes;
    package.members.extend(rewrite.helpers);
    Ok(Some(rewrite.alias))
}

/// A replacement graph and its new helper definitions, ready to commit once
/// all allocations of node IDs have succeeded.
struct MapRewrite {
    nodes: Vec<Node>,
    alias: Vec<NodeRef>,
    helpers: Vec<PackageMember>,
}

/// Share wave scheduling and call packing across functions and block graphs.
fn map_calls<'a>(
    package: &Package,
    top: &NodeGraph,
    siblings: impl IntoIterator<Item = &'a NodeGraph>,
    min_calls: usize,
    eligible: impl std::ops::Fn(&Fn) -> bool,
) -> Result<Option<MapRewrite>, String> {
    let min = min_calls.max(2);
    // Exclude rare or unsupported callees before scheduling. Only calls
    // we know are pure may move past their original position.
    let mut counts = BTreeMap::new();
    for n in &top.nodes {
        if let P::Invoke { to_apply, .. } = &n.payload {
            *counts.entry(to_apply.as_str()).or_insert(0usize) += 1;
        }
    }
    let mut bodies = BTreeMap::new();
    for (name, count) in counts {
        if count < min {
            continue;
        }
        let f = package
            .get_fn(name)
            .ok_or_else(|| format!("missing callee {name}"))?;
        if let Some(mut unary) = unary(f)?
            && eligible(&unary.body)
        {
            // An existing unary function already has the right signature.
            // Otherwise keep the original for scalar calls and share one
            // packed helper across all waves.
            if f.params.len() > 1 {
                unary.body.name.push_str("__map");
            }
            bodies.insert(name, unary);
        }
    }
    if bodies.is_empty() {
        return Ok(None);
    }
    let mut waves = schedule(top, &bodies)?;
    let mut used = BTreeSet::new();
    for wave in &mut waves {
        // Calls below the threshold still run after their inputs. Their
        // consumers are in later waves, so appending them here is safe.
        wave.calls.retain(|&name, calls| {
            if calls.len() < min {
                wave.scalar.append(calls);
                return false;
            }
            used.insert(name);
            true
        });
    }
    bodies.retain(|name, _| used.contains(name));
    if bodies.is_empty() {
        return Ok(None);
    }
    let mut last_id = package_max_emitted_node_id(package);
    let mut taken: BTreeSet<_> = package
        .members
        .iter()
        .map(|m| m.graph().name.clone())
        .collect();
    let mut reserve = |graph: &NodeGraph| {
        taken.insert(graph.name.clone());
        for node in &graph.nodes {
            last_id = last_id.max(node.text_id);
        }
    };
    reserve(top);
    siblings.into_iter().for_each(reserve);
    for (&name, unary) in &mut bodies {
        let body = &mut unary.body;
        if body.name != name {
            while !taken.insert(body.name.clone()) {
                body.name.push('_');
            }
            for n in body.nodes.iter_mut().skip(1) {
                // A cloned default name such as add.42 may carry a stale id.
                n.name = matches!(n.payload, P::Param).then(|| "map_input".to_string());
                n.text_id = allocate_node_id(&mut last_id);
            }
        }
    }
    let old = &top.nodes;
    let mut alias = vec![NodeRef { index: 0 }; old.len()];
    let mut nodes = Vec::with_capacity(old.len());
    for wave in waves {
        for n in wave.scalar {
            let mut node = old[n.index].clone();
            node.payload = remap_payload_with(&node.payload, |(_, a)| alias[a.index]);
            alias[n.index] = NodeRef { index: nodes.len() };
            nodes.push(node);
        }
        for (name, calls) in wave.calls {
            let UnaryBody { body, args } = &bodies[name];
            let element = body.get_node_ty(body.params[0]).clone();
            let mut add = |ty: Type, payload: P| {
                let index = nodes.len();
                nodes.push(Node {
                    text_id: allocate_node_id(&mut last_id),
                    ty,
                    payload,
                    name: None,
                    pos: None,
                });
                NodeRef { index }
            };
            let mut rows = Vec::with_capacity(calls.len());
            for call in &calls {
                let P::Invoke { operands, .. } = &old[call.index].payload else {
                    unreachable!()
                };
                // Concat puts its first operand at the high end. Reverse the
                // fields so unary() finds the first live argument at bit 0.
                let fields: Vec<_> = args
                    .iter()
                    .rev()
                    .map(|&i| alias[operands[i].index])
                    .collect();
                rows.push(if fields.len() == 1 {
                    fields[0]
                } else {
                    add(element.clone(), P::Nary(NaryOp::Concat, fields))
                });
            }
            let element_count = rows.len();
            let array_ty = |ty| {
                Type::Array(ArrayTypeData {
                    element_type: Box::new(ty),
                    element_count,
                })
            };
            let array = add(array_ty(element), P::Array(rows));
            let result = body.ret_ty.clone();
            let out = add(
                array_ty(result.clone()),
                P::Map {
                    array,
                    to_apply: body.name.clone(),
                },
            );
            // Each old call becomes a read of its own row. The largest index
            // is element_count - 1, so 64 calls need only six index bits.
            let w = (usize::BITS - (element_count - 1).leading_zeros()) as usize;
            for (i, call) in calls.iter().enumerate() {
                let idx = add(
                    Type::Bits(w),
                    P::Literal(IrValue::make_ubits(w, i as u64).map_err(|e| e.to_string())?),
                );
                alias[call.index] = add(
                    result.clone(),
                    P::ArrayIndex {
                        array: out,
                        indices: vec![idx],
                        assumed_in_bounds: false,
                    },
                );
            }
        }
    }
    let helpers = bodies
        .into_iter()
        .filter(|(name, unary)| unary.body.name != *name)
        .map(|(_, unary)| PackageMember::Function(unary.body))
        .collect();
    Ok(Some(MapRewrite {
        nodes,
        alias,
        helpers,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::transform_block_graph;
    use xlsynth_pir::ir_eval::eval_fn_in_package;
    use xlsynth_pir::ir_parser::Parser;
    use xlsynth_pir::ir_verify::verify_package;

    #[test]
    fn remap_block_outputs_and_reserve_sibling_ids() -> Result<(), Box<dyn std::error::Error>> {
        let text = r#"package calls
fn mix(x: bits[8] id=1, y: bits[8] id=2) -> bits[8] {
  ret sum: bits[8] = add(x, y, id=3)
}
top block dut(x: bits[8], y: bits[8], a: bits[8], b: bits[8]) {
  x: bits[8] = input_port(name=x, id=4)
  y: bits[8] = input_port(name=y, id=5)
  p: bits[8] = invoke(x, y, to_apply=mix, id=6)
  q: bits[8] = invoke(y, x, to_apply=mix, id=7)
  a: () = output_port(p, name=a, id=8)
  b: () = output_port(q, name=b, id=9)
}"#;
        let mut package = Parser::new(text).parse_and_validate_package()?;
        let block = package.get_top_block().ok_or("missing test block")?;
        let outputs: Vec<_> = block
            .output_ports()
            .map(|p| block.output_value(p))
            .collect();
        let mut graph = block.graph.clone();
        graph.name = "mix__map".into();
        let mut sibling = NodeGraph::new("mix__map_");
        sibling.nodes.push(graph.nodes[1].clone());
        sibling.nodes[1].text_id = 500;

        let alias = form_maps_in_graph(&mut package, &mut graph, [&sibling], 2, |_| true)?
            .ok_or("expected a shared map")?;
        let helper = package
            .get_fn("mix__map__")
            .ok_or("missing packed helper")?;
        assert!(helper.nodes.iter().skip(1).all(|n| n.text_id > 500));
        let mut reads = Vec::new();
        for output in outputs {
            let P::ArrayIndex { array, indices, .. } = &graph.get_node(alias[output.index]).payload
            else {
                panic!("expected map row for each output");
            };
            assert!(
                matches!(&graph.get_node(*array).payload, P::Map { to_apply, .. } if *to_apply == helper.name)
            );
            reads.push(indices[0]);
        }
        assert_ne!(reads[0], reads[1]);
        Ok(())
    }

    /// Emit the child output before its input to exercise both implicit
    /// dependency ordering and the propagation of the producer's wave.
    #[test]
    fn map_waves_follow_instance_inputs() -> Result<(), Box<dyn std::error::Error>> {
        let text = r#"package hierarchy
fn flip(x: bits[8] id=1) -> bits[8] {
  ret r: bits[8] = not(x, id=2)
}
block child(x: bits[8], y: bits[8]) {
  x: bits[8] = input_port(name=x, id=3)
  y: () = output_port(x, name=y, id=4)
}
top block dut(x: bits[8], y: bits[16]) {
  instantiation u(block=child, kind=block)
  x: bits[8] = input_port(name=x, id=5)
  through: bits[8] = instantiation_output(instantiation=u, port_name=y, id=6)
  after: bits[8] = invoke(through, to_apply=flip, id=7)
  before: bits[8] = invoke(x, to_apply=flip, id=8)
  drive: () = instantiation_input(DRIVE, instantiation=u, port_name=x, id=9)
  joined: bits[16] = concat(before, after, id=10)
  y: () = output_port(joined, name=y, id=11)
}"#;
        for (drive, expected_maps) in [("before", 0), ("x", 1)] {
            let mut package =
                Parser::new(&text.replace("DRIVE", drive)).parse_and_verify_package()?;
            let Some(PackageMember::Block(mut dut)) = package.members.pop() else {
                panic!("expected dut")
            };
            transform_block_graph(&mut dut, |graph, roots| {
                if let Some(mapping) = form_maps_in_graph(&mut package, graph, [], 2, |_| true)? {
                    for root in roots {
                        *root = mapping[root.index];
                    }
                }
                Ok(())
            })?;
            assert_eq!(
                dut.nodes
                    .iter()
                    .filter(|n| matches!(n.payload, P::Map { .. }))
                    .count(),
                expected_maps,
                "child input driven by {drive}"
            );
            package.members.push(PackageMember::Block(dut));
            verify_package(&package)?;
        }
        Ok(())
    }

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

    #[test]
    fn keep_independent_traces_in_order_when_the_first_waits_for_a_map() {
        let text = r#"package events
fn flip(x: bits[8] id=1) -> bits[8] {
  ret r: bits[8] = not(x, id=2)
}
top fn f(x: bits[8] id=3) -> bits[8] {
  t: token = after_all(id=4)
  yes: bits[1] = literal(value=1, id=5)
  a: bits[8] = invoke(x, to_apply=flip, id=6)
  b: bits[8] = invoke(x, to_apply=flip, id=7)
  first: token = trace(t, yes, format="first={}", data_operands=[a], verbosity=0, id=8)
  second: token = trace(t, yes, format="second={}", data_operands=[x], verbosity=0, id=9)
  ret result: bits[8] = invoke(b, to_apply=flip, id=10)
}"#;
        let package = Parser::new(text).parse_and_validate_package().unwrap();
        let mapped = form_maps(&package, "f", 2, |_| true).unwrap().unwrap();
        let args = [IrValue::make_ubits(8, 37).unwrap()];
        assert_eq!(
            eval_fn_in_package(&mapped, mapped.get_top_fn().unwrap(), &args),
            eval_fn_in_package(&package, package.get_top_fn().unwrap(), &args)
        );
    }
}
