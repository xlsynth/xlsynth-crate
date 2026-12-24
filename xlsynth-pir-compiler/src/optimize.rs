// SPDX-License-Identifier: Apache-2.0

//! Coordinate PIR optimizations for function and block JIT compilation.
//! CLIF capture uses the function pipeline. AOT uses the original functions.

use std::collections::{HashMap, HashSet};

use xlsynth_pir::block_eval::BlockEvalGraph;
use xlsynth_pir::call_graph::reachable_functions_in_dependency_order;
use xlsynth_pir::ir::{
    FileTable, Fn, MemberType, NodeGraph, NodePayload, NodeRef, Package, PackageMember,
};
use xlsynth_pir_opt::passes::arithmetic_narrowing::narrow_arithmetic;
use xlsynth_pir_opt::passes::guarded_array_updates::expose_guarded_array_updates;
use xlsynth_pir_opt::passes::ir_form_maps::{form_maps_in_graph, is_map_candidate};
use xlsynth_pir_opt::passes::loop_unrolling::unroll_counted_loops;
use xlsynth_pir_opt::passes::simplify::{
    optimize_graph_with_pure_callees, simplify_callee_for_map, simplify_graph,
};

use crate::{CompilerError, batch, function_inlining::Inliner};

/// Prepare an owned callee-first package. A standalone function is a
/// single-member package and receives the same local optimizations.
pub(super) fn optimize_package_for_jit(
    package: Option<&Package>,
    top: &Fn,
) -> Result<Package, CompilerError> {
    let mut prepared = if let Some(pkg) = package {
        let functions = reachable_functions_in_dependency_order(pkg, &[&top.name])
            .map_err(CompilerError::InvalidFunction)?;
        Package {
            name: pkg.name.clone(),
            file_table: pkg.file_table.clone(),
            // Keep the entry last, including after adding map helpers.
            members: functions
                .into_iter()
                .filter(|f| f.name != top.name)
                .map(|f| PackageMember::Function(f.clone()))
                .collect(),
            top: Some((top.name.clone(), MemberType::Function)),
        }
    } else {
        Package {
            name: top.name.clone(),
            file_table: FileTable::new(),
            members: vec![],
            top: Some((top.name.clone(), MemberType::Function)),
        }
    };
    let mut entry = top.clone();
    let mapped = !prepared.members.is_empty()
        && simplify_and_form_maps(
            &mut prepared,
            &mut entry.graph,
            &mut entry.params,
            entry.ret_node_ref.as_mut_slice(),
            &[],
        )?;
    prepared.members.push(PackageMember::Function(entry));
    if mapped {
        xlsynth_pir::ir_verify::verify_package(&prepared)
            .map_err(|e| CompilerError::InvalidFunction(e.to_string()))?;
    }
    optimize_program(&mut prepared, &mut [], None)?;
    Ok(prepared)
}

/// Check a standalone callee before generating independent calls to it.
/// Simplify its body before packing arguments, just as the block JIT does.
pub fn is_batch_candidate_after_simplification(mut f: Fn) -> Result<bool, CompilerError> {
    simplify_callee_for_map(&mut f, &mut 0);
    is_map_candidate(&f, batch::is_batch_eligible).map_err(CompilerError::InvalidFunction)
}

/// Simplify the entry and its callees before grouping independent calls.
/// Existing bit-sliced map bodies must keep their supported operations.
fn simplify_and_form_maps(
    package: &mut Package,
    entry: &mut NodeGraph,
    params: &mut [NodeRef],
    results: &mut [NodeRef],
    retained: &[BlockEvalGraph],
) -> Result<bool, CompilerError> {
    // The package, entry, and retained blocks share one node ID space.
    let mut last_id = 0;
    let existing_maps: HashSet<_> = package
        .members
        .iter()
        .map(PackageMember::graph)
        .chain(retained.iter().map(|b| &b.graph))
        .chain(std::iter::once(&*entry))
        .flat_map(|g| &g.nodes)
        .inspect(|n| last_id = last_id.max(n.text_id))
        .filter_map(|n| match &n.payload {
            NodePayload::Map { to_apply, .. }
                if batch::get_batchable_map_length(&n.ty).is_some() =>
            {
                Some(to_apply.clone())
            }
            _ => None,
        })
        .collect();
    package.for_each_fn_mut(|f| {
        if batch::SUPPORTED && existing_maps.contains(&f.name) && batch::is_batch_eligible(f) {
            return;
        }
        simplify_callee_for_map(f, &mut last_id);
    });
    simplify_graph(entry, params, results);
    if batch::SUPPORTED
        && let Some(mapping) = form_maps_in_graph(
            package,
            entry,
            retained.iter().map(|child| &child.graph),
            batch::LANES,
            batch::is_batch_eligible,
        )
        .map_err(CompilerError::InvalidFunction)?
    {
        for r in params.iter_mut().chain(results) {
            *r = mapping[r.index];
        }
        return Ok(true);
    }
    Ok(false)
}

/// Form maps only in the top graph, before inlining obscures repeated calls.
pub(super) fn optimize_block_graphs_for_jit(
    package: &mut Package,
    top: &mut BlockEvalGraph,
    retained: &mut [BlockEvalGraph],
) -> Result<(), CompilerError> {
    simplify_and_form_maps(
        package,
        &mut top.graph,
        &mut top.params,
        &mut top.results,
        retained,
    )?;
    for child in retained.iter_mut() {
        simplify_graph(&mut child.graph, &mut child.params, &mut child.results);
    }
    optimize_program(package, retained, Some(top))
}

const MAX_UNROLL_TRIP_COUNT: usize = 65_536;

/// Narrow wide arithmetic after simplification exposes constants.
/// Revisit the graph only when narrowing rewrites it.
fn optimize_local_graph(
    graph: &mut NodeGraph,
    params: &mut [NodeRef],
    results: &mut [NodeRef],
    last_id: &mut usize,
    pure: &HashSet<String>,
) {
    let is_pure = |name: &str| pure.contains(name);
    optimize_graph_with_pure_callees(graph, params, results, last_id, is_pure);
    if narrow_arithmetic(graph, params, results, last_id) {
        optimize_graph_with_pure_callees(graph, params, results, last_id, is_pure);
    }
}

/// Collect pure functions in callee-first order. A call with an unused result
/// can still produce an event, including in a map or loop body.
fn optimize_program(
    package: &mut Package,
    retained: &mut [BlockEvalGraph],
    mut top: Option<&mut BlockEvalGraph>,
) -> Result<(), CompilerError> {
    let mut last_id = package
        .members
        .iter()
        .map(PackageMember::graph)
        .chain(retained.iter().chain(top.as_deref()).map(|b| &b.graph))
        .flat_map(|g| &g.nodes)
        .map(|n| n.text_id)
        .max()
        .unwrap_or(0);
    let mut pure = HashMap::<&str, &Fn>::new();
    for member in &mut package.members {
        let PackageMember::Function(f) = member else {
            continue;
        };
        let can_copy = f.ffi_proto().is_none()
            && !f.nodes.iter().any(|n| {
                n.payload.is_side_effecting()
                    || n.payload
                        .callee_name()
                        .is_some_and(|name| !pure.contains_key(name))
            });
        unroll_counted_loops(
            &mut f.graph,
            &mut f.params,
            f.ret_node_ref.as_mut_slice(),
            &mut last_id,
            MAX_UNROLL_TRIP_COUNT,
            |name| pure.get(name).copied(),
        )
        .map_err(CompilerError::InvalidFunction)?;
        if can_copy {
            pure.insert(&f.name, f);
        }
    }
    for block in retained.iter_mut().chain(top.as_deref_mut()) {
        unroll_counted_loops(
            &mut block.graph,
            &mut block.params,
            &mut block.results,
            &mut last_id,
            MAX_UNROLL_TRIP_COUNT,
            |name| pure.get(name).copied(),
        )
        .map_err(CompilerError::InvalidFunction)?;
    }
    let pure: HashSet<String> = pure.into_keys().map(str::to_owned).collect();
    let graphs = package
        .members
        .iter()
        .map(PackageMember::graph)
        .chain(retained.iter().chain(top.as_deref()).map(|b| &b.graph));
    let mut inliner = Inliner::new(graphs, last_id);
    let functions = package
        .members
        .iter_mut()
        .filter_map(|member| match member {
            PackageMember::Function(f) => Some(f),
            _ => None,
        });
    for f in functions {
        let can_copy = pure.contains(&f.name);
        if inliner.is_batch_body(f) {
            continue;
        }
        // Reach a local fixed point before sizing this body for its callers.
        if can_copy {
            inliner.inline_calls(&mut f.graph, &mut f.params, f.ret_node_ref.as_mut_slice())?;
        }
        optimize_local_graph(
            &mut f.graph,
            &mut f.params,
            f.ret_node_ref.as_mut_slice(),
            &mut inliner.last_id,
            &pure,
        );
        if can_copy && f.ret_node_ref.is_some() {
            inliner.consider_callee(f);
        }
    }
    // Every output and register-write operand is an independent result slot.
    for block in retained.iter_mut().chain(top) {
        inliner.inline_calls(&mut block.graph, &mut block.params, &mut block.results)?;
        optimize_local_graph(
            &mut block.graph,
            &mut block.params,
            &mut block.results,
            &mut inliner.last_id,
            &pure,
        );
        expose_guarded_array_updates(
            &mut block.graph,
            &mut block.params,
            &mut block.results,
            &mut inliner.last_id,
        );
    }
    // Once all callers have been optimized, guards exposed in callees
    // cannot be inlined into intermediate positions and simplified again.
    let mut last_id = inliner.last_id;
    package.for_each_fn_mut(|f| {
        expose_guarded_array_updates(
            &mut f.graph,
            &mut f.params,
            f.ret_node_ref.as_mut_slice(),
            &mut last_id,
        );
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::ir::NodePayload as P;
    use xlsynth_pir::ir_parser::Parser;
    use xlsynth_pir::ir_verify::verify_package;

    #[test]
    fn simplify_standalone_and_packaged_leaves_without_editing_the_input() {
        let pkg = Parser::new(
            r#"package leaf
top fn f(x: bits[17] id=1) -> bits[17] {
  ret diff: bits[17] = sub(x, x, id=2)
}"#,
        )
        .parse_and_verify_package()
        .unwrap();
        let input = pkg.get_top_fn().unwrap();
        for package in [None, Some(&pkg)] {
            let compiled = optimize_package_for_jit(package, input).unwrap();
            let f = compiled.get_top_fn().unwrap();
            assert_eq!(
                f.get_node(f.ret_node_ref.unwrap()).payload,
                P::Literal(xlsynth_pir::IrValue::make_ubits(17, 0).unwrap())
            );
            assert_eq!(f.params.len(), 1);
            verify_package(&compiled).unwrap();
        }
        assert!(matches!(
            input.get_node(input.ret_node_ref.unwrap()).payload,
            P::Binop(..)
        ));
    }

    #[test]
    fn fold_unrolled_array_fill_without_mutating_the_input_package()
    -> Result<(), Box<dyn std::error::Error>> {
        let pkg = Parser::new(
            r#"package fill
fn write(i: bits[8] id=1, a: bits[8][4] id=2) -> bits[8][4] {
  ret updated: bits[8][4] = array_update(a, i, indices=[i], id=3)
}
top fn fill() -> bits[8][4] {
  init: bits[8][4] = literal(value=[0, 0, 0, 0], id=4)
  ret result: bits[8][4] = counted_for(init, trip_count=4, stride=1, body=write, id=5)
}"#,
        )
        .parse_and_verify_package()
        .map_err(|e| e.to_string())?;
        let input = pkg.get_top_fn().unwrap();
        let original = input.to_string();
        let optimized = optimize_package_for_jit(Some(&pkg), input)?;
        verify_package(&optimized)?;
        let f = optimized.get_top_fn().unwrap();
        assert_eq!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::Literal(xlsynth_pir::IrValue::parse_typed(
                "[bits[8]:0, bits[8]:1, bits[8]:2, bits[8]:3]"
            )?)
        );
        assert_eq!(input.to_string(), original);
        Ok(())
    }

    #[test]
    fn size_callee_after_simplification_reaches_a_fixed_point()
    -> Result<(), Box<dyn std::error::Error>> {
        // The unrolled sum exceeds the single-use limit. CSE exposes the
        // zero difference, then DCE removes the sum before inlining body.
        let mut package = Parser::new(
            r#"package loops
fn step(i: bits[16] id=1, carry: bits[16] id=2) -> bits[16] {
  ret sum: bits[16] = add(carry, i, id=3)
}
fn body(x: bits[16] id=4) -> bits[16] {
  sum: bits[16] = counted_for(x, trip_count=150, stride=1, body=step, id=5)
  lhs: bits[16] = add(x, sum, id=6)
  rhs: bits[16] = add(sum, x, id=7)
  ret difference: bits[16] = sub(lhs, rhs, id=8)
}
top fn main(x: bits[16] id=9) -> bits[16] {
  ret result: bits[16] = invoke(x, to_apply=body, id=10)
}"#,
        )
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
        optimize_program(&mut package, &mut [], None)?;
        verify_package(&package)?;
        let f = package.get_top_fn().unwrap();
        let P::Literal(value) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            panic!("expected the simplified callee to be inlined")
        };
        assert!(value.bits_equals_u64_value(0));
        Ok(())
    }

    #[test]
    fn inline_only_literal_calls_to_a_large_shared_body() -> Result<(), Box<dyn std::error::Error>>
    {
        // After unrolling its inner loop, body exceeds the shared-call
        // limit. Only the fully dynamic call should remain. The explicit
        // literal call and the two unrolled calls use the same rule.
        let mut package = Parser::new(
            r#"package loops
fn step(i: bits[8] id=1, carry: bits[8] id=2) -> bits[8] {
  ret sum: bits[8] = add(carry, i, id=3)
}
fn body(i: bits[8] id=4, carry: bits[8] id=5) -> bits[8] {
  init: bits[8] = add(i, carry, id=6)
  ret inner: bits[8] = counted_for(init, trip_count=40, stride=1, body=step, id=7)
}
top fn f(x: bits[8] id=8) -> bits[8] {
  ordinary: bits[8] = invoke(x, x, to_apply=body, id=9)
  zero: bits[8] = literal(value=0, id=10)
  fixed: bits[8] = invoke(zero, ordinary, to_apply=body, id=11)
  ret outer: bits[8] = counted_for(fixed, trip_count=2, stride=1, body=body, id=12)
}"#,
        )
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
        optimize_program(&mut package, &mut [], None)?;
        verify_package(&package)?;
        let top = package.get_top_fn().unwrap();
        let calls: Vec<_> = top
            .nodes
            .iter()
            .filter_map(|n| match &n.payload {
                P::Invoke { to_apply, .. } => Some((n.text_id, to_apply.as_str())),
                _ => None,
            })
            .collect();
        assert_eq!(calls, vec![(9, "body")]);
        assert!(
            !top.nodes
                .iter()
                .any(|n| matches!(n.payload, P::CountedFor { .. }))
        );
        // Each inner loop keeps the 39 nonzero increments. Only the
        // second outer iteration has a nonzero initial increment.
        assert_eq!(
            top.nodes
                .iter()
                .filter(|n| matches!(n.payload, P::Binop(xlsynth_pir::ir::Binop::Add, ..)))
                .count(),
            3 * 39 + 1
        );
        Ok(())
    }

    #[test]
    fn merge_duplicate_invokes_only_when_their_descendants_are_pure()
    -> Result<(), Box<dyn std::error::Error>> {
        // Two equal invokes can share a map only when the map body is pure.
        // The caller has a cover so the ordinary inliner leaves both calls
        // intact. The two invokes can then be compared directly.
        let ir = r#"package effects
fn leaf(x: bits[1] id=1) -> bits[1] {
  EFFECT
  ret inverted: bits[1] = not(x, id=3)
}
fn wrap(xs: bits[1][32] id=4) -> bits[1][32] {
  ret mapped: bits[1][32] = map(xs, to_apply=leaf, id=5)
}
top fn f(xs: bits[1][32] id=6, flag: bits[1] id=10) -> (bits[1][32], bits[1][32]) {
  caller: () = cover(flag, label="caller", id=11)
  a: bits[1][32] = invoke(xs, to_apply=wrap, id=7)
  b: bits[1][32] = invoke(xs, to_apply=wrap, id=8)
  ret pair: (bits[1][32], bits[1][32]) = tuple(a, b, id=9)
}"#;
        for (effect, expected_calls) in [("", 1), (r#"hit: () = cover(x, label="hit", id=2)"#, 2)] {
            let source = ir.replace("EFFECT", effect);
            let mut package = Parser::new(&source)
                .parse_and_verify_package()
                .map_err(|e| e.to_string())?;
            optimize_program(&mut package, &mut [], None)?;
            verify_package(&package)?;
            let top = package.get_top_fn().unwrap();
            assert_eq!(
                top.nodes
                    .iter()
                    .filter(|n| matches!(n.payload, P::Invoke { .. }))
                    .count(),
                expected_calls
            );
        }
        Ok(())
    }

    #[test]
    fn merge_duplicate_maps_and_loops_only_when_transitively_pure()
    -> Result<(), Box<dyn std::error::Error>> {
        // Exceed the unroll limit so CSE sees the counted_for nodes themselves.
        let ir = r#"package effects
fn leaf(x: bits[1] id=1) -> bits[1] {
  EFFECT
  ret y: bits[1] = not(x, id=3)
}
fn map_body(x: bits[1] id=4) -> bits[1] {
  ret y: bits[1] = invoke(x, to_apply=leaf, id=5)
}
fn loop_body(i: bits[32] id=6, x: bits[1] id=7) -> bits[1] {
  ret y: bits[1] = invoke(x, to_apply=leaf, id=8)
}
top fn f(xs: bits[1][4] id=9, x: bits[1] id=10) -> (bits[1][4], bits[1][4], bits[1], bits[1]) {
  a: bits[1][4] = map(xs, to_apply=map_body, id=11)
  b: bits[1][4] = map(xs, to_apply=map_body, id=12)
  c: bits[1] = counted_for(x, trip_count=65537, stride=1, body=loop_body, id=13)
  d: bits[1] = counted_for(x, trip_count=65537, stride=1, body=loop_body, id=14)
  ret result: (bits[1][4], bits[1][4], bits[1], bits[1]) = tuple(a, b, c, d, id=15)
}"#;
        for (effect, expected_calls) in [("", 1), (r#"hit: () = cover(x, label="hit", id=2)"#, 2)] {
            let source = ir.replace("EFFECT", effect);
            let mut package = Parser::new(&source)
                .parse_and_verify_package()
                .map_err(|e| e.to_string())?;
            optimize_program(&mut package, &mut [], None)?;
            verify_package(&package)?;
            let top = package.get_top_fn().unwrap();
            for callee in ["map_body", "loop_body"] {
                assert_eq!(
                    top.nodes
                        .iter()
                        .filter(|n| n.payload.callee_name() == Some(callee))
                        .count(),
                    expected_calls,
                    "{callee}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn prune_unused_calls_only_when_transitively_pure() -> Result<(), Box<dyn std::error::Error>> {
        // Keep the loop out of line to test DCE through multiple call kinds,
        // independently of whether their bodies can be copied.
        let ir = r#"package effects
fn leaf(i: bits[32] id=1, x: bits[1] id=2) -> bits[1] {
  EFFECT
  ret y: bits[1] = identity(x, id=4)
}
fn run(x: bits[1] id=5) -> bits[1] {
  ret loop_result: bits[1] = counted_for(x, trip_count=65537, stride=1, body=leaf, id=6)
}
top fn f(x: bits[1] id=7) -> bits[1] {
  unused: bits[1] = invoke(x, to_apply=run, id=8)
  ret result: bits[1] = not(x, id=9)
}"#;
        for (effect, retained) in [
            ("", false),
            (r#"hit: () = cover(x, label="hit", id=3)"#, true),
        ] {
            let source = ir.replace("EFFECT", effect);
            let mut package = Parser::new(&source)
                .parse_and_verify_package()
                .map_err(|e| e.to_string())?;
            optimize_program(&mut package, &mut [], None)?;
            verify_package(&package)?;
            let top = package.get_top_fn().unwrap();
            assert_eq!(
                top.nodes.iter().any(|n| n.payload.callee_name().is_some()),
                retained
            );
        }
        Ok(())
    }

    #[test]
    fn size_limit_retains_calls_to_large_expanded_body() -> Result<(), Box<dyn std::error::Error>> {
        let mut package = Parser::new(
            r#"package loops
fn step(i: bits[16] id=1, carry: bits[16] id=2) -> bits[16] {
  ret sum: bits[16] = add(carry, i, id=3)
}
fn body(i: bits[16] id=4, carry: bits[16] id=5) -> bits[16] {
  ret inner: bits[16] = counted_for(carry, trip_count=1024, stride=1, body=step, id=6)
}
top fn f(x: bits[16] id=7) -> bits[16] {
  ret outer: bits[16] = counted_for(x, trip_count=1024, stride=1, body=body, id=8)
}"#,
        )
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
        optimize_program(&mut package, &mut [], None)?;
        verify_package(&package)?;
        let top = package.get_top_fn().unwrap();
        assert_eq!(
            top.nodes
                .iter()
                .filter(|n| matches!(&n.payload,P::Invoke{ to_apply, .. } if to_apply=="body"))
                .count(),
            1024
        );
        assert!(top.nodes.len() < 3000);
        Ok(())
    }
}
