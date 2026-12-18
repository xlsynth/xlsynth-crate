// SPDX-License-Identifier: Apache-2.0

//! Characterize inputs independently of timed trials. Count a value once
//! across a boundary even if it is used repeatedly on the far side.

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use xlsynth_pir::ir::{Fn, NodePayload};
use xlsynth_pir::ir_inline::reachable_functions_in_dependency_order;
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::ir_utils::{compact_and_toposort_in_place, operands};

pub fn inspect(ir: &str, top: &str, interval: usize) -> Result<Value> {
    ensure!(interval > 0, "expected a positive split interval");
    let package = Parser::new(ir).parse_and_validate_package()?;
    let functions =
        reachable_functions_in_dependency_order(&package, &[top]).map_err(anyhow::Error::msg)?;
    let stats = functions
        .into_iter()
        .map(|f| describe(f.clone(), interval))
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({"top": top, "interval": interval, "functions": stats}))
}

fn describe(mut f: Fn, interval: usize) -> Result<Value> {
    compact_and_toposort_in_place(&mut f).map_err(anyhow::Error::msg)?;
    let output = f.ret_node_ref.context("missing result")?.index;
    let mut last_use = vec![None; f.nodes.len()];
    last_use[output] = Some(f.nodes.len());
    for (i, node) in f.nodes.iter().enumerate().rev() {
        if last_use[i].is_some() {
            for operand in operands(&node.payload) {
                last_use[operand.index].get_or_insert(i);
            }
        }
    }
    let mut retire = vec![0usize; f.nodes.len() + 1];
    let mut depth = vec![0usize; f.nodes.len()];
    let mut computations = 0;
    let mut reachable = 0;
    let mut live = 0;
    let mut peak = 0;
    let mut calls = Vec::new();
    let mut cuts = Vec::new();
    for (i, node) in f.nodes.iter().enumerate() {
        if matches!(node.payload, NodePayload::Nil | NodePayload::Param) {
            continue;
        }
        computations += 1;
        if let NodePayload::Invoke { to_apply, .. } = &node.payload {
            calls.push(
                json!({"position":computations, "id":node.text_id, "callee":to_apply,
                              "reachable":last_use[i].is_some()}),
            );
        }
        live -= retire[i];
        if let Some(end) = last_use[i] {
            reachable += 1;
            depth[i] = 1 + operands(&node.payload)
                .iter()
                .map(|r| depth[r.index])
                .max()
                .unwrap_or(0);
            retire[end] += 1;
            live += 1;
        }
        peak = peak.max(live);
        if computations % interval == 0 {
            cuts.push(json!({"after":computations,"id":node.text_id,"live":live}));
        }
    }
    Ok(
        json!({"function":f.name,"result":f.ret_ty.to_string(),"computations":computations,
        "reachable":reachable,"depth":depth[output],"peak_live_nonparameters":peak,
        "calls":calls,"cuts":cuts}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifests_straddle_both_split_sizes_with_live_work() -> Result<()> {
        let scale: crate::Suite = serde_json::from_str(include_str!("scale.json"))?;
        let splits: crate::Suite = serde_json::from_str(include_str!("splits.json"))?;
        for limit in [160, 256] {
            for size in [limit - 1, limit, limit + 1] {
                assert!(splits.cases.iter().any(|c| c.family == "chain"
                    && c.size == size
                    && c.partition_size.map(|n| n.get()) == Some(limit)
                    && c.workflow == crate::Workflow::Model));
                for workflow in [crate::Workflow::Model, crate::Workflow::Proof] {
                    assert!(scale.cases.iter().any(|c| c.family == "chain"
                        && c.size == size
                        && c.workflow == workflow
                        && c.partition_size.is_none()));
                }
                let stats = inspect(&crate::models::make("chain", size)?, "main", limit)?;
                assert_eq!(stats["functions"][0]["reachable"], size);
            }
        }
        Ok(())
    }

    #[test]
    fn dead_calls_and_repeated_uses_do_not_inflate_width() -> Result<()> {
        let pair = crate::proofs::make("duplicates", 162)?.unwrap();
        let stats = inspect(&pair.ir, &pair.lhs, 160)?;
        let top = stats["functions"].as_array().unwrap().last().unwrap();
        assert_eq!(top["reachable"], 162);
        assert_eq!(top["computations"], 163);
        assert_eq!(top["cuts"].as_array().unwrap().len(), 1);
        // Only weighted is live after computation 160.
        assert_eq!(top["cuts"][0]["live"], 1);
        assert_eq!(top["peak_live_nonparameters"], 2);
        assert!(
            top["calls"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["reachable"] == false)
        );
        Ok(())
    }
}
