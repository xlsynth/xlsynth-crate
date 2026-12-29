// SPDX-License-Identifier: Apache-2.0

#![no_main]

use libfuzzer_sys::fuzz_target;
use log::{debug, info};
use xlsynth_pir::greedy_matching_ged::GreedyMatchSelector;
use xlsynth_pir::matching_ged::{
    IrMatchSet, MatchAction, apply_fn_edits, compute_fn_edit, compute_fn_match,
    convert_match_set_to_edit_set, format_ir_edits, format_match_actions,
};
use xlsynth_pir::node_hashing::functions_structurally_equivalent;
use xlsynth_pir_fuzz::equiv::{
    compute_forward_equivalences, compute_reverse_equivalences_to_observable_roots,
};
use xlsynth_pir_fuzz::generate_full_random_pir_pair;
use xlsynth_pir_opt::passes::dce::remove_dead_nodes;

// Returns the pairs of nodes which are CSE-equivalent between old and new
// graphs. Only unique pairs are returned. If a node is equivalent to multiple
// nodes in the other graph then it is not included.
// Also returns bool indicating whether there are any nodes with multiple
// forward equivalents. The CSE optimization (if it were run on both functions)
// would necessarily remove the multiple equivalences.
fn unique_forward_equivalent_pairs(
    old_fn: &xlsynth_pir::ir::Fn,
    new_fn: &xlsynth_pir::ir::Fn,
) -> (Vec<(usize, usize)>, bool) {
    let eq = compute_forward_equivalences(old_fn, new_fn);
    let mut has_multiple_forward_equivalents = false;
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for (oi, news) in eq.lhs_to_rhs.iter() {
        if news.len() == 0 {
            continue;
        }
        if news.len() > 1 {
            has_multiple_forward_equivalents = true;
            continue;
        }
        let ni: usize = news[0];
        if let Some(olds) = eq.rhs_to_lhs.get(&ni) {
            if olds.len() > 1 {
                has_multiple_forward_equivalents = true;
            }
            if olds.len() == 1 && olds[0] == *oi {
                pairs.push((*oi, ni));
            }
        }
    }
    (pairs, has_multiple_forward_equivalents)
}

// Returns pairs with identical reverse structure leading to the return or
// observable effects. Only unique pairs are returned. If a node is equivalent
// to multiple nodes in the other graph then it is not included.
fn unique_reverse_equivalent_pairs(
    old_fn: &xlsynth_pir::ir::Fn,
    new_fn: &xlsynth_pir::ir::Fn,
) -> Vec<(usize, usize)> {
    let eq = compute_reverse_equivalences_to_observable_roots(old_fn, new_fn);
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for (oi, news) in eq.lhs_to_rhs.iter() {
        if news.len() != 1 {
            continue;
        }
        let ni: usize = news[0];
        if let Some(olds) = eq.rhs_to_lhs.get(&ni) {
            if olds.len() == 1 && olds[0] == *oi {
                pairs.push((*oi, ni));
            }
        }
    }
    pairs
}

fn assert_equivalent_nodes_are_matched(
    old_fn: &xlsynth_pir::ir::Fn,
    new_fn: &xlsynth_pir::ir::Fn,
    matches: &IrMatchSet,
) {
    use std::collections::HashSet;
    let mut matched_pairs: HashSet<(usize, usize)> = HashSet::new();
    for m in matches.matches.iter() {
        if let MatchAction::MatchNodes {
            old_index,
            new_index,
            ..
        } = m
        {
            matched_pairs.insert((usize::from(*old_index), usize::from(*new_index)));
        }
    }

    // Compute uniquely equivalent pairs (forward) and ensure matches exist,
    // skipping pairs where either node is dead.
    let (fwd_pairs, has_multiple_forward_equivalents) =
        unique_forward_equivalent_pairs(old_fn, new_fn);

    // If there are nodes with multiple forward equivalents (CSE equivalence),
    // then it is not guaranteed that equivalent node pairs in old/new
    // graphs will be matched.
    if has_multiple_forward_equivalents {
        return;
    }

    // Compute uniquely equivalent pairs (reverse) and ensure matches exist.
    let rev_pairs = unique_reverse_equivalent_pairs(old_fn, new_fn);

    // Build lookup sets of nodes that participate in a perfect forward/reverse
    // match.
    let fwd_old_nodes: std::collections::HashSet<usize> =
        fwd_pairs.iter().map(|(oi, _)| *oi).collect();
    let fwd_new_nodes: std::collections::HashSet<usize> =
        fwd_pairs.iter().map(|(_, ni)| *ni).collect();
    let rev_old_nodes: std::collections::HashSet<usize> =
        rev_pairs.iter().map(|(oi, _)| *oi).collect();
    let rev_new_nodes: std::collections::HashSet<usize> =
        rev_pairs.iter().map(|(_, ni)| *ni).collect();

    for (oi, ni) in fwd_pairs.iter().copied() {
        if !matched_pairs.contains(&(oi, ni)) {
            // Node also participates in a perfect reverse-equivalent pair.
            if rev_old_nodes.contains(&oi) || rev_new_nodes.contains(&ni) {
                continue;
            }
            panic!(
                "missing MatchNodes for uniquely forward-equivalent pair: {} <-> {}",
                xlsynth_pir::ir::node_textual_id(old_fn, xlsynth_pir::ir::NodeRef { index: oi }),
                xlsynth_pir::ir::node_textual_id(new_fn, xlsynth_pir::ir::NodeRef { index: ni }),
            );
        }
    }

    for (oi, ni) in rev_pairs.into_iter() {
        if !matched_pairs.contains(&(oi, ni)) {
            // Node also participates in a perfect forward-equivalent pair.
            if fwd_old_nodes.contains(&oi) || fwd_new_nodes.contains(&ni) {
                continue;
            }
            panic!(
                "missing MatchNodes for uniquely reverse-equivalent pair: {} <-> {}",
                xlsynth_pir::ir::node_textual_id(old_fn, xlsynth_pir::ir::NodeRef { index: oi }),
                xlsynth_pir::ir::node_textual_id(new_fn, xlsynth_pir::ir::NodeRef { index: ni }),
            );
        }
    }
}

fuzz_target!(|data: &[u8]| {
    info!("Sample generated.");

    let _ = env_logger::builder().is_test(true).try_init();

    let (old_fn, new_fn) = generate_full_random_pir_pair(data);
    info!(
        "IR function pair generated. sizes: old={}, new={}",
        old_fn.nodes.len(),
        new_fn.nodes.len()
    );
    debug!("OLD IR TEXT:\n{}", old_fn);
    debug!("NEW IR TEXT:\n{}", new_fn);
    info!(
        "old_fn.nodes.len() = {}, new_fn.nodes.len() = {}",
        old_fn.nodes.len(),
        new_fn.nodes.len()
    );

    let mut selector = GreedyMatchSelector::new(&old_fn, &new_fn);
    let edits = compute_fn_edit(&old_fn, &new_fn, &mut selector).expect("compute_fn_edit Err");

    let patched = apply_fn_edits(&old_fn, &edits).expect("apply_fn_edits returned Err (greedy)");
    debug!("PATCHED IR TEXT:\n{}", patched);
    debug!(
        "IR EDITS ({}):\n{}",
        edits.edits.len(),
        format_ir_edits(&old_fn, &edits)
    );
    assert!(functions_structurally_equivalent(&patched, &new_fn));

    // Rerun matching after running DCE. This enables more precise testing of
    // expected invariants around equivalence.
    let old_dce = remove_dead_nodes(&old_fn);
    let new_dce = remove_dead_nodes(&new_fn);
    debug!("OLD IR (AFTER DCE):\n{}", old_dce);
    debug!("NEW IR (AFTER DCE):\n{}", new_dce);

    // Compute matches on DCE'd functions with greedy selector.
    let mut sel_dce = GreedyMatchSelector::new(&old_dce, &new_dce);
    let matches = compute_fn_match(&old_dce, &new_dce, &mut sel_dce)
        .expect("compute_fn_match Err (AFTER DCE)");
    debug!(
        "MATCHES (AFTER DCE) ({}):\n{}",
        matches.matches.len(),
        format_match_actions(&old_dce, &new_dce, &matches.matches)
    );
    assert_equivalent_nodes_are_matched(&old_dce, &new_dce, &matches);

    // Convert matches to edits and verify isomorphism on editted graph.
    let edits_dce = convert_match_set_to_edit_set(&old_dce, &new_dce, &matches);
    let patched_dce = apply_fn_edits(&old_dce, &edits_dce)
        .expect("apply_function_edits returned Err (AFTER DCE)");
    debug!("PATCHED IR (AFTER DCE):\n{}", patched_dce);
    assert!(functions_structurally_equivalent(&patched_dce, &new_dce));
});
