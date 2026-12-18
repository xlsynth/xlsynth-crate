// SPDX-License-Identifier: Apache-2.0

//! Select ordinary function calls for inlining after map formation, before
//! planning native signatures, liveness, scratch storage and register writes.

use std::collections::{HashMap, HashSet};

use xlsynth_pir::block_eval::{BlockEvalGraph, simplify_graph_wiring};
use xlsynth_pir::block_invoke_inline::append_callee_body;
use xlsynth_pir::ir::{
    Fn, MemberType, NodeGraph, NodePayload as P, NodeRef, Package, PackageMember,
};
use xlsynth_pir::ir_inline::reachable_functions_in_dependency_order;
use xlsynth_pir::ir_utils::{operands, remap_payload_with};

use crate::{CompilerError, batch};

// Allow common aggregate accessors to expose tuple fields and avoid a
// round trip through a call result buffer. A single use can grow further
// because its out-of-line definition usually becomes unreachable.
const SHARED_LIMIT: usize = 64;
const SINGLE_USE_LIMIT: usize = 128;

/// The JIT and CLIF capture must see the same private, callee-first package.
/// AOT continues to compile the original functions.
pub(super) fn prepare_functions(
    package: Option<&Package>,
    top: &Fn,
) -> Result<Option<Package>, CompilerError> {
    let Some(pkg) = package else {
        return Ok(None);
    };
    let mapped = batch::form_maps(package, top)?;
    let pkg = mapped.as_ref().unwrap_or(pkg);
    let functions = reachable_functions_in_dependency_order(pkg, &[&top.name])
        .map_err(CompilerError::InvalidFunction)?;
    if !functions.iter().any(|f| {
        f.nodes
            .iter()
            .any(|n| matches!(n.payload, P::Invoke { .. }))
    }) {
        return Ok(mapped);
    }
    let mut prepared = Package {
        name: pkg.name.clone(),
        file_table: pkg.file_table.clone(),
        members: functions
            .into_iter()
            .map(|f| PackageMember::Function(f.clone()))
            .collect(),
        top: Some((top.name.clone(), MemberType::Function)),
    };
    inline_calls(&mut prepared, &mut [], None)?;
    Ok(Some(prepared))
}

/// Collect sharing counts before rewriting. A map or loop body retains its
/// original entry points even when also targeted by an ordinary invoke.
#[derive(Default)]
struct Uses {
    calls: usize,
    iteration_body: bool,
}

/// Count all stored operations, including previously expanded descendants
/// and dead nodes. Parameters and the nil sentinel are never copied.
fn body_size(f: &Fn) -> usize {
    f.nodes.len().saturating_sub(f.params.len() + 1)
}

/// Only ordinary functions enter this index. A retained block invoke must
/// keep its packed state operands and independent next-state writes.
struct Inliner<'a> {
    candidates: HashMap<&'a str, &'a Fn>,
    last_id: usize,
}

impl Inliner<'_> {
    /// Splice in program order and forward newly exposed tuple projections.
    fn rewrite(
        &mut self,
        graph: &mut NodeGraph,
        params: &mut [NodeRef],
        results: &mut [NodeRef],
    ) -> Result<(), CompilerError> {
        // Leave graphs with no eligible calls untouched.
        if !graph.nodes.iter().any(|node| {
            matches!(&node.payload,
                P::Invoke { to_apply, .. } if self.candidates.contains_key(to_apply.as_str())
            )
        }) {
            return Ok(());
        }

        // Splice in dependency order to preserve independent eager events.
        // Each callee has already been processed, so visit only original sites.
        let mut nodes = Vec::with_capacity(graph.nodes.len());
        let mut aliases: Vec<NodeRef> = Vec::with_capacity(graph.nodes.len());
        for mut node in std::mem::take(&mut graph.nodes) {
            node.payload = remap_payload_with(&node.payload, |(_, arg)| aliases[arg.index]);
            let result = if let P::Invoke { to_apply, operands } = &node.payload
                && let Some(callee) = self.candidates.get(to_apply.as_str())
                // A sparse input ID can exhaust the ID space. Keep the call
                // when we cannot assign fresh IDs to the whole body.
                && self.last_id.checked_add(body_size(callee)).is_some()
            {
                append_callee_body(callee, operands, &mut nodes, &mut self.last_id, |_, _| {
                    Ok(())
                })
                .map_err(CompilerError::InvalidFunction)?
            } else {
                let result = NodeRef { index: nodes.len() };
                nodes.push(node);
                result
            };
            aliases.push(result);
        }
        graph.nodes = nodes;
        for r in params.iter_mut().chain(results.iter_mut()) {
            *r = aliases[r.index];
        }
        simplify_graph_wiring(graph, results);
        Ok(())
    }
}

/// Process reachable functions in dependency order, then the retained block
/// definitions and the entry graph. Never unroll maps or counted loops.
pub(super) fn inline_calls(
    package: &mut Package,
    retained: &mut [BlockEvalGraph],
    top: Option<&mut BlockEvalGraph>,
) -> Result<(), CompilerError> {
    if package.members.is_empty() {
        return Ok(());
    }
    let mut uses = HashMap::<String, Uses>::new();
    let mut last_id = 0;
    let blocks = retained.iter().chain(top.as_deref()).map(|b| &b.graph);
    for graph in package
        .members
        .iter()
        .map(PackageMember::graph)
        .chain(blocks)
    {
        for n in &graph.nodes {
            last_id = last_id.max(n.text_id);
            match &n.payload {
                P::Invoke { to_apply, .. } => uses.entry(to_apply.clone()).or_default().calls += 1,
                P::Map { to_apply, .. } | P::CountedFor { body: to_apply, .. } => {
                    uses.entry(to_apply.clone()).or_default().iteration_body = true;
                }
                _ => continue,
            }
        }
    }
    let mut inliner = Inliner {
        candidates: HashMap::new(),
        last_id,
    };
    let mut pure = HashSet::new();
    for member in &mut package.members {
        let PackageMember::Function(f) = member else {
            continue;
        };
        // A callee may have observable work outside its return cone. Keep
        // its original event identities and all eager argument dependencies.
        if f.ffi_proto().is_some()
            || f.nodes.iter().any(|n| match &n.payload {
                P::Assert { .. } | P::Cover { .. } | P::Trace { .. } => true,
                P::Invoke { to_apply, .. }
                | P::Map { to_apply, .. }
                | P::CountedFor { body: to_apply, .. } => !pure.contains(to_apply.as_str()),
                _ => false,
            })
        {
            continue;
        }
        inliner.rewrite(&mut f.graph, &mut f.params, f.ret_node_ref.as_mut_slice())?;
        pure.insert(f.name.as_str());
        let Some(usage) = uses.get(&f.name) else {
            continue;
        };
        let limit = if usage.calls == 1 {
            SINGLE_USE_LIMIT
        } else {
            SHARED_LIMIT
        };
        // Also bound operand lists so one enormous array is not a cheap copy.
        if usage.iteration_body
            || body_size(f) > limit
            || f.nodes.len() >= crate::memo::MIN_LEAF_NODES
            || f.nodes
                .iter()
                .map(|n| operands(&n.payload).len())
                .sum::<usize>()
                > 4 * limit
        {
            continue;
        }
        inliner.candidates.insert(&f.name, f);
    }
    for block in retained.iter_mut().chain(top) {
        inliner.rewrite(&mut block.graph, &mut block.params, &mut block.results)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write;
    use xlsynth_pir::ir_parser::Parser;
    use xlsynth_pir::ir_verify::verify_package;

    #[test]
    fn repeated_calls_are_independent_of_prior_expansions() -> Result<(), Box<dyn std::error::Error>>
    {
        // The dependent calls cannot be batched into a map. Together they
        // copy over 16K operations while each individual body is small.
        const CALLS: usize = 257;
        let mut ir = String::from("package calls\n");
        let mut id = 1;
        for (name, count) in [("helper", SHARED_LIMIT), ("chain", CALLS)] {
            writeln!(ir, "fn {name}(x: bits[8] id={id}) -> bits[8] {{")?;
            id += 1;
            let mut arg = "x".to_owned();
            for i in 1..=count {
                let ret = if i == count { "ret " } else { "" };
                let op = if name == "helper" {
                    format!("not({arg}, id={id})")
                } else {
                    format!("invoke({arg}, to_apply=helper, id={id})")
                };
                writeln!(ir, "  {ret}v{id}: bits[8] = {op}")?;
                arg = format!("v{id}");
                id += 1;
            }
            writeln!(ir, "}}")?;
        }
        writeln!(
            ir,
            r#"top fn entry(x: bits[8] id={id}) -> bits[8] {{
  ret result: bits[8] = invoke(x, to_apply=chain, id={})
}}"#,
            id + 1
        )?;
        let p = Parser::new(&ir)
            .parse_and_validate_package()
            .map_err(|e| e.to_string())?;
        let prepared = prepare_functions(Some(&p), p.get_top_fn().unwrap())?.unwrap();
        verify_package(&prepared)?;
        let chain = prepared.get_fn("chain").unwrap();
        assert_eq!(body_size(chain), CALLS * SHARED_LIMIT);
        assert!(
            chain
                .nodes
                .iter()
                .all(|n| !matches!(n.payload, P::Invoke { .. }))
        );
        let entry = prepared.get_top_fn().unwrap();
        assert!(
            matches!(&entry.get_node(entry.ret_node_ref.unwrap()).payload,
            P::Invoke { to_apply, .. } if to_apply == "chain")
        );
        Ok(())
    }

    #[test]
    fn exhausting_node_ids_keeps_the_call_and_rewires_its_arguments()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut p = Parser::new(
            r#"package calls
fn twice(x: bits[8] id=1) -> bits[8] {
  sum: bits[8] = add(x, x, id=2)
  ret r: bits[8] = not(sum, id=3)
}
top fn f(x: bits[8] id=4) -> bits[8] {
  a: bits[8] = invoke(x, to_apply=twice, id=5)
  ret b: bits[8] = invoke(a, to_apply=twice, id=6)
}"#,
        )
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
        let f = p.get_fn_mut("f").unwrap();
        let ret = f.ret_node_ref.unwrap();
        f.get_node_mut(ret).text_id = usize::MAX - 2;
        inline_calls(&mut p, &mut [], None)?;
        let f = p.get_top_fn().unwrap();
        let P::Invoke { operands, .. } = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            panic!("second invoke should remain");
        };
        assert_eq!(f.get_node(operands[0]).text_id, usize::MAX);
        verify_package(&p)?;
        Ok(())
    }

    #[test]
    fn doubling_chain_charges_expanded_descendants() -> Result<(), Box<dyn std::error::Error>> {
        let mut ir = String::from(
            r#"package calls
fn f0(x: bits[8] id=1) -> bits[8] {
  ret r: bits[8] = not(x, id=2)
}
"#,
        );
        // Expanding through all twenty levels would copy over a million nodes.
        for level in 1..=20 {
            let prefix = if level == 20 { "top " } else { "" };
            let prev = level - 1;
            let id = level * 4;
            writeln!(
                ir,
                r#"{prefix}fn f{level}(x: bits[8] id={id}) -> bits[8] {{
  a: bits[8] = invoke(x, to_apply=f{prev}, id={})
  b: bits[8] = invoke(x, to_apply=f{prev}, id={})
  ret r: bits[8] = add(a, b, id={})
}}"#,
                id + 1,
                id + 2,
                id + 3
            )?;
        }
        let p = Parser::new(&ir)
            .parse_and_validate_package()
            .map_err(|e| e.to_string())?;
        let prepared = prepare_functions(Some(&p), p.get_top_fn().unwrap())?.unwrap();
        verify_package(&prepared)?;
        assert!(
            prepared
                .members
                .iter()
                .all(|m| m.graph().nodes.len() <= 2 * SHARED_LIMIT + 3)
        );
        let top = prepared.get_top_fn().unwrap();
        assert!(
            top.nodes
                .iter()
                .any(|n| matches!(n.payload, P::Invoke { .. }))
        );
        assert_eq!(p.get_top_fn().unwrap().nodes.len(), 5);
        Ok(())
    }
}
