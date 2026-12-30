// SPDX-License-Identifier: Apache-2.0

//! Expose assertions at hardware call sites so simulation, proofs, and RTL
//! see the same guarded block checks. Leave ordinary calls and loops intact.

use std::borrow::Cow;
use std::collections::HashMap;

use xlsynth_codegen::DEFAULT_MAX_RTL_EXPANSION_NODES;
use xlsynth_pir::block_invoke_inline::BlockInvokeInliner;
use xlsynth_pir::ir::{NodeGraph, NodePayload, Package, PackageMember, Unop};

use super::{BlockSymbols, EmittedBodies};

/// A helper traces the operands of a failed assert_eq for bx-test. Proofs
/// and RTL need the assertion, not a second event, but must retain its token.
pub(crate) fn bypass_assertion_traces(graph: &mut NodeGraph) {
    for node in &mut graph.nodes {
        if let NodePayload::Trace { token, .. } = node.payload {
            node.replace_payload(NodePayload::Unop(Unop::Identity, token));
        }
    }
}

/// Inline the assertion paths of newly lowered BX blocks. A linked package
/// can have its own unrelated effects and must not be rewritten.
pub(super) fn expose(
    package: &mut Package,
    emitted: &EmittedBodies,
    symbols: &mut BlockSymbols,
) -> Result<(), String> {
    let first_block = emitted.first_block;
    let assertions = &emitted.assertions;
    let local = &package.members[first_block..];
    if local.is_empty() || assertions.effectful.is_empty() {
        return Ok(());
    }
    let mut inliner = BlockInvokeInliner::new(package)?;
    let mut replacements = Vec::new();
    let mut remaining = DEFAULT_MAX_RTL_EXPANSION_NODES;
    for (index, member) in local.iter().enumerate() {
        let PackageMember::Block(block) = member else {
            continue;
        };
        let mut labels = HashMap::new();
        let Cow::Owned(mut expanded) = inliner.inline_block_where(
            &block.name,
            remaining,
            |name| assertions.effectful.contains(name),
            |original, scoped| {
                if let Some(label) = assertions
                    .sites
                    .get(original)
                    .and_then(|site| site.label.as_ref())
                {
                    labels.insert(scoped.to_owned(), label.clone());
                }
            },
        )?
        else {
            continue;
        };
        if !labels.is_empty() {
            symbols.assertion_labels.insert(block.name.clone(), labels);
        }
        remaining -= expanded.nodes.len().saturating_sub(block.nodes.len());
        bypass_assertion_traces(&mut expanded.graph);
        replacements.push((first_block + index, expanded));
    }
    for (index, expanded) in replacements {
        package.members[index] = PackageMember::Block(expanded);
    }
    Ok(())
}
