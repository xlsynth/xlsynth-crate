// SPDX-License-Identifier: Apache-2.0

//! Select ordinary function calls for inlining after map formation, before
//! planning native signatures, liveness, scratch storage and register writes.

use std::collections::{HashMap, HashSet};

use xlsynth_pir::block_invoke_inline::append_callee_body;
use xlsynth_pir::ir::{Fn, NodeGraph, NodePayload as P, NodeRef};
use xlsynth_pir::ir_utils::{operands, remap_payload_with};
use xlsynth_pir_opt::passes::wiring::simplify_graph_wiring;

use crate::{CompilerError, batch};

// Allow common aggregate accessors to expose tuple fields and avoid a
// round trip through a call result buffer. A single use can grow further
// because its out-of-line definition usually becomes unreachable.
const SHARED_LIMIT: usize = 64;
const SINGLE_USE_LIMIT: usize = 128;

// Charge unrolled calls for the whole expanded body, including nested
// iterations. Count edges as well as nodes to bound high-arity operations.
const LOOP_INLINE_BUDGET: usize = 1 << 20;

/// Collect sharing counts before rewriting. A map or loop body retains its
/// original entry points even when also targeted by an ordinary invoke.
#[derive(Default)]
struct Uses {
    calls: usize,
    unrolled: usize,
    iteration_body: bool,
    has_full_batch: bool,
}

/// Charge the remaining body after simplifying and pruning each callee.
/// Parameters and the nil sentinel are never copied.
fn body_size(f: &Fn) -> usize {
    f.nodes.len().saturating_sub(f.params.len() + 1)
}

/// Retained block invokes must keep their packed state operands and independent
/// next-state writes. Only ordinary functions enter the candidate lists.
pub(super) struct Inliner<'a> {
    uses: HashMap<String, Uses>,
    candidates: HashMap<&'a str, &'a Fn>,
    iterations: HashMap<&'a str, &'a Fn>,
    loop_calls: HashSet<usize>,
    remaining: usize,
    pub(super) last_id: usize,
}

impl<'a> Inliner<'a> {
    pub(super) fn new<'g>(
        graphs: impl Iterator<Item = &'g NodeGraph>,
        loop_calls: HashSet<usize>,
        last_id: usize,
    ) -> Self {
        let mut uses = HashMap::<String, Uses>::new();
        for n in graphs.flat_map(|g| &g.nodes) {
            match &n.payload {
                P::Invoke { to_apply, .. } => {
                    let usage = uses.entry(to_apply.clone()).or_default();
                    usage.calls += 1;
                    usage.unrolled += usize::from(loop_calls.contains(&n.text_id));
                }
                P::Map { to_apply, .. } => {
                    let usage = uses.entry(to_apply.clone()).or_default();
                    usage.iteration_body = true;
                    usage.has_full_batch |= batch::batch_length(&n.ty).is_some();
                }
                P::CountedFor { body, .. } => {
                    uses.entry(body.clone()).or_default().iteration_body = true;
                }
                _ => {}
            }
        }
        Self {
            uses,
            candidates: HashMap::new(),
            iterations: HashMap::new(),
            loop_calls,
            remaining: LOOP_INLINE_BUDGET,
            last_id,
        }
    }

    /// Keep the PIR consumed by the bit-sliced backend. Scalar simplification
    /// can invalidate its operation set or undo the map profitability decision.
    pub(super) fn is_batch_body(&self, f: &Fn) -> bool {
        batch::SUPPORTED
            && self.uses.get(&f.name).is_some_and(|u| u.has_full_batch)
            && batch::eligible(f)
    }

    /// Price the compact live body, including any expanded descendants.
    pub(super) fn consider(&mut self, f: &'a Fn) {
        let Some(usage) = self.uses.get(&f.name) else {
            return;
        };
        let nodes = body_size(f);
        let edges = f
            .nodes
            .iter()
            .map(|n| operands(&n.payload).len())
            .sum::<usize>();
        // Literal indices enable specialization of bodies that would be too
        // large for ordinary calls. Charge every copy against one budget.
        if usage.unrolled != 0 {
            let cost = nodes.saturating_add(edges).saturating_mul(usage.unrolled);
            if cost <= self.remaining {
                self.remaining -= cost;
                self.iterations.insert(&f.name, f);
            }
        }
        let limit = if usage.calls == 1 {
            SINGLE_USE_LIMIT
        } else {
            SHARED_LIMIT
        };
        if usage.calls > usage.unrolled
            && !usage.iteration_body
            && nodes <= limit
            && edges <= 4 * limit
            && f.nodes.len() < crate::memo::MIN_LEAF_NODES
        {
            self.candidates.insert(&f.name, f);
        }
    }

    /// An ordinary call can target the same body as an expanded iteration.
    fn candidate(&self, name: &str, id: usize) -> Option<&'a Fn> {
        if self.loop_calls.contains(&id) {
            self.iterations.get(name).copied()
        } else {
            self.candidates.get(name).copied()
        }
    }

    /// Splice in program order and forward newly exposed tuple projections.
    pub(super) fn rewrite(
        &mut self,
        graph: &mut NodeGraph,
        params: &mut [NodeRef],
        results: &mut [NodeRef],
    ) -> Result<(), CompilerError> {
        // Leave graphs with no eligible calls untouched.
        if !graph.nodes.iter().any(|node| {
            matches!(&node.payload,
                P::Invoke { to_apply, .. } if self.candidate(to_apply, node.text_id).is_some()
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
                && let Some(callee) = self.candidate(to_apply, node.text_id)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimize::optimize_package_for_jit;
    use std::fmt::Write;
    use xlsynth_pir::ir_parser::Parser;
    use xlsynth_pir::ir_verify::verify_package;

    #[test]
    fn inlining_accounts_for_effects_in_unused_map_results() {
        let ir = r#"package effects
fn leaf(x: bits[1] id=1) -> bits[1] {
  EFFECT
  ret result: bits[1] = identity(x, id=3)
}
fn wrapper(xs: bits[1][2] id=4) -> bits[1][2] {
  unused: bits[1][2] = map(xs, to_apply=leaf, id=5)
  ret result: bits[1][2] = identity(xs, id=6)
}
top fn entry(xs: bits[1][2] id=7) -> bits[1][2] {
  ret result: bits[1][2] = invoke(xs, to_apply=wrapper, id=8)
}
"#;
        // The map runs even though the wrapper returns its input unchanged.
        for (effect, expected_callee) in [
            ("", None),
            (r#"hit: () = cover(x, label="hit", id=2)"#, Some("wrapper")),
        ] {
            let source = ir.replace("EFFECT", effect);
            let pkg = Parser::new(&source).parse_and_verify_package().unwrap();
            let pkg = optimize_package_for_jit(Some(&pkg), pkg.get_top_fn().unwrap()).unwrap();
            let entry = pkg.get_top_fn().unwrap();
            let result = entry.get_node(entry.ret_node_ref.unwrap());
            assert_eq!(result.payload.callee_name(), expected_callee);
        }
    }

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
                    format!("neg({arg}, id={id})")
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
        let prepared = optimize_package_for_jit(Some(&p), p.get_top_fn().unwrap())?;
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
    fn size_limit_uses_simplified_callee() -> Result<(), Box<dyn std::error::Error>> {
        // The two identical calls in each function would double its size if
        // we waited until after all inlining decisions to run CSE and DCE.
        let mut ir = String::from(
            "package calls\nfn f0(x: bits[8] id=1) -> bits[8] {\n  ret r: bits[8] = not(x, id=2)\n}\n",
        );
        for level in 1..=10 {
            let prefix = if level == 10 { "top " } else { "" };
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
        let prepared = optimize_package_for_jit(Some(&p), p.get_top_fn().unwrap())?;
        verify_package(&prepared)?;
        let top = prepared.get_top_fn().unwrap();
        assert_eq!(body_size(top), 11);
        assert!(
            !top.nodes
                .iter()
                .any(|n| matches!(n.payload, P::Invoke { .. }))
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
        let p = optimize_package_for_jit(Some(&p), p.get_top_fn().unwrap())?;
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
        // Make the second call depend on the first so CSE cannot merge them.
        // Expanding through all twenty levels would copy over a million nodes.
        for level in 1..=20 {
            let prefix = if level == 20 { "top " } else { "" };
            let prev = level - 1;
            let id = level * 4;
            writeln!(
                ir,
                r#"{prefix}fn f{level}(x: bits[8] id={id}) -> bits[8] {{
  a: bits[8] = invoke(x, to_apply=f{prev}, id={})
  b: bits[8] = invoke(a, to_apply=f{prev}, id={})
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
        let prepared = optimize_package_for_jit(Some(&p), p.get_top_fn().unwrap())?;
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
