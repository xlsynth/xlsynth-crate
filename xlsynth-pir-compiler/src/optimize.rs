// SPDX-License-Identifier: Apache-2.0

//! Coordinate PIR optimizations for function and block JIT compilation.
//! CLIF capture uses the function pipeline. AOT uses the original functions.

use std::collections::{HashMap, HashSet};

use xlsynth_pir::block_eval::BlockEvalGraph;
use xlsynth_pir::call_graph::reachable_functions_in_dependency_order;
use xlsynth_pir::ir::{
    FileTable, Fn, MemberType, NodeGraph, NodePayload, NodeRef, Package, PackageMember,
};
use xlsynth_pir_opt::passes::ir_form_maps::{form_maps_in_graph, is_map_candidate};
use xlsynth_pir_opt::passes::loop_unrolling::unroll_counted_loops;
use xlsynth_pir_opt::passes::simplify::{optimize_graph, simplify_graph};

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
    simplify_graph(&mut f.graph, &mut f.params, f.ret_node_ref.as_mut_slice());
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
    let existing_maps: HashSet<_> = package
        .members
        .iter()
        .map(PackageMember::graph)
        .chain(retained.iter().map(|b| &b.graph))
        .chain(std::iter::once(&*entry))
        .flat_map(|g| &g.nodes)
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
        simplify_graph(&mut f.graph, &mut f.params, f.ret_node_ref.as_mut_slice());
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

/// Revisit calls after folding their arguments. Each splice exposes only
/// callees further down the acyclic call graph, including calls nested in
/// newly unrolled iterations.
fn optimize_and_inline(
    graph: &mut NodeGraph,
    params: &mut [NodeRef],
    results: &mut [NodeRef],
    inliner: &mut Inliner<'_>,
) -> Result<(), CompilerError> {
    loop {
        optimize_graph(graph, params, results, &mut inliner.last_id);
        if !inliner.inline_calls(graph, params, results)? {
            return Ok(());
        }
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
    let mut eligible = Vec::new();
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
        eligible.push(can_copy);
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
    for (f, can_copy) in functions.zip(eligible) {
        if !can_copy {
            optimize_graph(
                &mut f.graph,
                &mut f.params,
                f.ret_node_ref.as_mut_slice(),
                &mut inliner.last_id,
            );
            continue;
        }
        // Keep the original kernel for the map. Ordinary calls may still
        // inline a copy without changing the kernel's eligibility.
        if !inliner.is_batch_body(f) {
            optimize_and_inline(
                &mut f.graph,
                &mut f.params,
                f.ret_node_ref.as_mut_slice(),
                &mut inliner,
            )?;
        }
        if f.ret_node_ref.is_some() {
            inliner.consider_callee(f);
        }
    }
    // Every output and register-write operand is an independent result slot.
    for block in retained.iter_mut().chain(top) {
        optimize_and_inline(
            &mut block.graph,
            &mut block.params,
            &mut block.results,
            &mut inliner,
        )?;
    }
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
    fn inline_ordinary_calls_independently_of_maps() -> Result<(), Box<dyn std::error::Error>> {
        // A small scalar map and a full batch both retain the helper, while
        // the ordinary invoke is free to inline its own copy.
        for len in [16, 67] {
            let mut ir = String::from("package shared\nfn mix(x: bits[8] id=1) -> bits[8] {\n");
            let mut value = "x".to_owned();
            for id in 2..=18 {
                let ret = if id == 18 { "ret " } else { "" };
                ir.push_str(&format!(
                    "  {ret}v{id}: bits[8] = add({value}, x, id={id})\n"
                ));
                value = format!("v{id}");
            }
            ir.push_str(&format!(
                r#"}}
top fn f(x: bits[8] id=19, xs: bits[8][{len}] id=20) -> (bits[8], bits[8][{len}]) {{
  single: bits[8] = invoke(x, to_apply=mix, id=21)
  mapped: bits[8][{len}] = map(xs, to_apply=mix, id=22)
  ret both: (bits[8], bits[8][{len}]) = tuple(single, mapped, id=23)
}}"#
            ));
            let p = Parser::new(&ir)
                .parse_and_validate_package()
                .map_err(|e| e.to_string())?;
            let prepared = optimize_package_for_jit(Some(&p), p.get_top_fn().unwrap())?;
            verify_package(&prepared)?;
            let f = prepared.get_top_fn().unwrap();
            assert!(
                f.nodes
                    .iter()
                    .any(|n| matches!(&n.payload, P::Map { to_apply, .. } if to_apply == "mix"))
            );
            assert!(
                !f.nodes
                    .iter()
                    .any(|n| matches!(n.payload, P::Invoke { .. }))
            );
            if len == 67 && batch::SUPPORTED {
                assert!(batch::is_batch_eligible(prepared.get_fn("mix").unwrap()));
            }
        }
        Ok(())
    }

    #[test]
    fn inline_nested_calls_after_folding_unrolled_indices() -> Result<(), Box<dyn std::error::Error>>
    {
        // The inner function exceeds the normal inlining limit. Its offset
        // only becomes a literal after the outer iteration has been inlined.
        let mut package = Parser::new(
            r#"package loops
fn step(i: bits[16] id=1, carry: bits[16] id=2) -> bits[16] {
  ret sum: bits[16] = add(carry, i, id=3)
}
fn inner(x: bits[16] id=4, offset: bits[16] id=5) -> bits[16] {
  seed: bits[16] = add(x, offset, id=6)
  ret total: bits[16] = counted_for(seed, trip_count=80, stride=1, body=step, id=7)
}
fn outer(i: bits[16] id=8, carry: bits[16] id=9) -> bits[16] {
  one: bits[16] = literal(value=1, id=10)
  offset: bits[16] = add(i, one, id=11)
  ret result: bits[16] = invoke(carry, offset, to_apply=inner, id=12)
}
top fn f(x: bits[16] id=13) -> bits[16] {
  ret result: bits[16] = counted_for(x, trip_count=2, stride=1, body=outer, id=14)
}"#,
        )
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
        optimize_program(&mut package, &mut [], None)?;
        verify_package(&package)?;
        // The generic version still calls inner with a dynamic offset.
        let outer = package.get_fn("outer").unwrap();
        assert_eq!(
            outer
                .get_node(outer.ret_node_ref.unwrap())
                .payload
                .callee_name(),
            Some("inner")
        );
        let f = package.get_top_fn().unwrap();
        assert!(f.nodes.iter().all(|n| n.payload.callee_name().is_none()));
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
