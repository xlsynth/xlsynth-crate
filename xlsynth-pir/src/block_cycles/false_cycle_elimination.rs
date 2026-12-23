// SPDX-License-Identifier: Apache-2.0

//! Expose call and tuple dependencies while preserving the block hierarchy.

use std::collections::{BTreeSet, HashMap};

use super::CycleModel;
use super::false_cycle_analysis::{BlockNodeSites, find_false_cycle_sites};
use crate::block_field_projections::materialize_selected_tuple_fields;
use crate::block_invoke_inline::copy_callee;
use crate::ir::{Block, Fn, NodePayload, Package, PackageMember, Unop};
use crate::ir_rebase_ids::package_max_emitted_node_id;
use crate::ir_utils::allocate_node_id;
use crate::ir_verify::{
    verify_cycles_in_hierarchies_with_inouts, verify_package, verify_package_structure,
};

/// Preserve ordinary calls unless whole-node scheduling sees feedback across
/// an instance. Expose selected tuple fields first, then expand calls on
/// remaining cycles one level at a time. Multiple sites can be necessary,
/// and a batch may include more than the minimum needed to break a cycle.
pub fn eliminate_false_block_cycles(package: Package) -> Result<Package, String> {
    expose_dependencies(package, CycleModel::WholeVectors)
}

/// Expose the same call and tuple dependencies as
/// [`eliminate_false_block_cycles`], allowing independent bit ranges to remain
/// connected through instances. Use [`super::legalize_block_wiring`] for a
/// flat, whole-node schedule.
pub fn expose_block_wiring(package: Package) -> Result<Package, String> {
    expose_dependencies(package, CycleModel::BitRanges)
}

/// Preserve unrelated calls and recheck the hierarchy after each rewrite.
fn expose_dependencies(mut package: Package, model: CycleModel) -> Result<Package, String> {
    verify_package_structure(&package).map_err(|error| error.to_string())?;
    let mut last_id = package_max_emitted_node_id(&package);
    let mut changed = BTreeSet::new();
    let mut source_positions = HashMap::new();
    let mut try_fields = true;

    // Original indices remain valid until the final sort. Recompute the
    // hierarchy after each batch: an exposed field can break feedback that
    // would otherwise cause further (possibly nested) inlining.
    while let Some(sites) = find_false_cycle_sites(&package, model).map_err(|e| e.to_string())? {
        if try_fields {
            let mut projected = false;
            for (index, reads) in sites.projections {
                if materialize_selected_tuple_fields(
                    package.members[index].graph_mut(),
                    |node| reads.contains(&node.index),
                    || allocate_node_id(&mut last_id),
                )? {
                    changed.insert(index);
                    projected = true;
                }
            }
            if projected {
                // Projecting through a select can leave a read of an opaque
                // value. Only retry after exposing another callee.
                try_fields = false;
                continue;
            }
        }

        let calls = if sites.partial_arguments.is_empty() {
            sites.tuple_results
        } else {
            sites.partial_arguments
        };
        if calls.is_empty() {
            // Every remaining cycle passed the wiring check. Keep those
            // instance boundaries intact in structural IR.
            if model == CycleModel::BitRanges {
                break;
            }
            return Err(
                "cannot expose dependencies to break whole-node combinational cycle".into(),
            );
        }
        changed.extend(calls.keys().copied());
        inline_selected_calls(&mut package, &calls, &mut last_id, &mut source_positions)?;
        try_fields = true;
    }
    if changed.is_empty() {
        verify_cycles_in_hierarchies_with_inouts(&package).map_err(|error| error.to_string())?;
    } else {
        for index in changed {
            let PackageMember::Block(block) = &mut package.members[index] else {
                unreachable!("rewrote a block");
            };
            block.compact_and_toposort()?;
        }
        verify_package(&package).map_err(|error| error.to_string())?;
    }
    Ok(package)
}

/// Copy a single level of each selected call, retaining all effects and
/// sharing the source-position budget across rounds for each block.
fn inline_selected_calls(
    package: &mut Package,
    calls: &BlockNodeSites,
    last_id: &mut usize,
    source_positions: &mut HashMap<usize, usize>,
) -> Result<(), String> {
    let mut functions = HashMap::new();
    let mut targets = Vec::new();
    for (index, member) in package.members.iter_mut().enumerate() {
        match member {
            PackageMember::Function(function) => {
                functions.insert(function.name.as_str(), &*function);
            }
            PackageMember::Block(block) => {
                if calls.contains_key(&index) {
                    targets.push((index, block));
                }
            }
        }
    }
    for (index, block) in targets {
        let sites = calls[&index]
            .iter()
            .map(|&site| {
                let NodePayload::Invoke { to_apply, .. } = &block.nodes[site].payload else {
                    unreachable!("selected an invoke");
                };
                (site, functions[to_apply.as_str()])
            })
            .collect::<Vec<_>>();
        inline_call_sites(
            block,
            sites,
            last_id,
            source_positions.entry(index).or_default(),
        )?;
    }
    Ok(())
}

/// Expand one level at the selected sites, keeping existing references valid
/// until the caller reschedules the graph.
pub(super) fn inline_call_sites<'a>(
    block: &mut Block,
    sites: impl IntoIterator<Item = (usize, &'a Fn)>,
    last_id: &mut usize,
    source_positions: &mut usize,
) -> Result<(), String> {
    let mut names = block.occupied_names();
    for (node, function) in sites {
        let call = block.nodes[node].clone();
        let NodePayload::Invoke { operands, .. } = &call.payload else {
            unreachable!("selected an invoke");
        };
        let result = copy_callee(
            function,
            operands,
            &call,
            &mut block.nodes,
            &mut names,
            last_id,
            source_positions,
        )?;
        block.nodes[node].replace_payload(NodePayload::Unop(Unop::Identity, result));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::eliminate_false_block_cycles;
    use crate::IrValue;
    use crate::block_eval::{BlockEvaluator, RegisterInit};
    use crate::ir::NodePayload;
    use crate::ir_parser::Parser;
    use crate::ir_utils::callees_in_node_order;

    const CALL_FEEDBACK: &str = r#"package calls
fn invert(x: bits[1] id=1) -> bits[1] {
  ret inverted: bits[1] = not(x, id=2)
}
fn pair(x: bits[1] id=3, y: bits[1] id=4) -> (bits[1], bits[1]) {
  first: bits[1] = invoke(x, to_apply=invert, id=5)
  ret result: (bits[1], bits[1]) = tuple(first, y, id=6)
}
block wire(d: bits[1], q: bits[1]) {
  d: bits[1] = input_port(name=d, id=7)
  q: () = output_port(d, name=q, id=8)
}
top block parent(x: bits[1], out: bits[1]) {
  instantiation w(block=wire, kind=block)
  x: bits[1] = input_port(name=x, id=9)
  feedback: bits[1] = instantiation_output(instantiation=w, port_name=q, id=10)
  a: (bits[1], bits[1]) = invoke(x, feedback, to_apply=pair, id=11)
  drive: bits[1] = tuple_index(a, index=0, id=12)
  connect: () = instantiation_input(drive, instantiation=w, port_name=d, id=13)
  b: (bits[1], bits[1]) = invoke(feedback, x, to_apply=pair, id=14)
  result: bits[1] = tuple_index(b, index=0, id=15)
  out: () = output_port(result, name=out, id=16)
}
"#;

    #[test]
    fn leaves_acyclic_calls_and_tuple_reads_unchanged() {
        let source = CALL_FEEDBACK.replace("invoke(x, feedback,", "invoke(x, x,");
        let package = Parser::new(&source).parse_and_verify_package().unwrap();
        let before = package.to_string();
        let after = eliminate_false_block_cycles(package).unwrap();
        assert_eq!(after.to_string(), before);
    }

    #[test]
    fn preserves_sibling_call_and_nested_call_outside_feedback() {
        let package = Parser::new(CALL_FEEDBACK)
            .parse_and_verify_package()
            .unwrap();
        let after = eliminate_false_block_cycles(package).unwrap();
        // Only the first pair call is on the cycle. Its nested invert uses x
        // alone.
        let mut calls: Vec<_> = callees_in_node_order(after.get_top_block().unwrap()).collect();
        calls.sort_unstable();
        assert_eq!(calls, ["invert", "pair"]);

        let evaluator = BlockEvaluator::prepare(&after, "parent").unwrap();
        let state = evaluator.initial_state(RegisterInit::AllZeros).unwrap();
        for x in [IrValue::bool(false), IrValue::bool(true)] {
            let step = evaluator.step(&state, std::slice::from_ref(&x)).unwrap();
            assert_eq!(step.outputs, [x]);
        }
    }

    const TUPLE_FEEDBACK: &str = r#"package tuples
block child(d: bits[1], q: bits[1]) {
  d: bits[1] = input_port(name=d, id=1)
  one: bits[1] = literal(value=1, id=2)
  pair: (bits[1], bits[1]) = tuple(one, d, id=3)
  value: bits[1] = tuple_index(pair, index=0, id=4)
  q: () = output_port(value, name=q, id=5)
}
top block parent(out: bits[1]) {
  instantiation c(block=child, kind=block)
  feedback: bits[1] = instantiation_output(instantiation=c, port_name=q, id=6)
  connect: () = instantiation_input(feedback, instantiation=c, port_name=d, id=7)
  out: () = output_port(feedback, name=out, id=8)
}
"#;

    #[test]
    fn projects_field_in_child_when_feedback_is_in_parent() {
        let package = Parser::new(TUPLE_FEEDBACK)
            .parse_and_verify_package()
            .unwrap();
        let after = eliminate_false_block_cycles(package).unwrap();
        let child = after.get_block("child").unwrap();
        assert!(
            !child
                .nodes
                .iter()
                .any(|node| matches!(node.payload, NodePayload::TupleIndex { .. }))
        );
    }

    #[test]
    fn rejects_feedback_through_the_selected_field() {
        let source = TUPLE_FEEDBACK.replace("index=0", "index=1");
        let package = Parser::new(&source).parse_package().unwrap();
        let error = eliminate_false_block_cycles(package).unwrap_err();
        assert!(error.contains("cycle"), "{error}");
    }

    #[test]
    fn exposes_ignored_argument_before_inlining_other_calls_on_the_cycle() {
        // Both invocations are on the whole-node cycle. Only keep_first creates
        // a false dependency. The pair's selected field really needs feedback.
        let source = CALL_FEEDBACK
            .replace(
                "block wire(",
                r#"fn keep_first(data: bits[1] id=17, unused: bits[1] id=18) -> bits[1] {
  ret kept: bits[1] = identity(data, id=19)
}
block wire("#,
            )
            .replace(
                "invoke(x, feedback, to_apply=pair",
                "invoke(feedback, x, to_apply=pair",
            )
            .replace(
                "connect: () = instantiation_input(drive,",
                r#"pass: bits[1] = invoke(x, drive, to_apply=keep_first, id=20)
  connect: () = instantiation_input(pass,"#,
            );
        let package = Parser::new(&source).parse_and_verify_package().unwrap();
        let after = eliminate_false_block_cycles(package).unwrap();
        let calls: Vec<_> = callees_in_node_order(after.get_top_block().unwrap()).collect();
        assert_eq!(calls, ["pair", "pair"]);
    }
}
