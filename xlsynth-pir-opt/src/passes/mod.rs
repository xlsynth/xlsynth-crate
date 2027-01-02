// SPDX-License-Identifier: Apache-2.0

//! Transformations of PIR graphs and packages.

use xlsynth_pir::ir::{Block, Node, NodeGraph, NodePayload, NodeRef, PosData, Type};
use xlsynth_pir::ir_utils::remap_payload_with;

pub mod arithmetic_narrowing;
pub mod array_alias_rewrite;
pub mod bit_scan_conversion;
mod bit_slice_update_coalescing;
mod bitvector_wiring;
mod bitwise_simplification;
pub mod constant_shift_choices;
mod cse;
pub mod dce;
pub mod ir_fn_rm_asserts;
pub mod ir_form_maps;
pub mod ir_inline;
pub mod ir_operand_gate;
pub mod ir_outline;
pub mod loop_unrolling;
pub mod low_bit_nonzero;
pub mod predicate_implication;
pub mod priority_result_fusion;
mod priority_select_simplification;
mod select_sinking;
pub mod simplify;
pub mod split_adder;

/// Apply graph passes to a dependency-ordered block. Keep the actual port,
/// register and instance operations live, including unwired reads and unused
/// unit results. The passes also retain events and effectful calls as usual.
///
/// The callback must remap the supplied roots in place as nodes move. The
/// interface follows the resulting node references in declaration order.
pub fn transform_block_graph(
    block: &mut Block,
    transform: impl FnOnce(&mut NodeGraph, &mut [NodeRef]) -> Result<(), String>,
) -> Result<(), String> {
    let original: Vec<_> = block
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(index, node)| {
            matches!(
                node.payload,
                NodePayload::InputPort { .. }
                    | NodePayload::OutputPort { .. }
                    | NodePayload::RegisterRead { .. }
                    | NodePayload::RegisterWrite { .. }
                    | NodePayload::InstantiationInput { .. }
                    | NodePayload::InstantiationOutput { .. }
                    | NodePayload::ExtInoutPort { .. }
                    | NodePayload::ExtInoutRead { .. }
                    | NodePayload::ExtInoutDrive { .. }
                    | NodePayload::ExtInstantiationInout { .. }
            )
            .then_some(NodeRef { index })
        })
        .collect();
    let original_len = block.nodes.len();
    let mut roots = original.clone();
    transform(&mut block.graph, &mut roots)?;
    if roots != original {
        let mut mapping = vec![None; original_len];
        for (old, new) in original.into_iter().zip(roots) {
            mapping[old.index] = Some(new);
        }
        block.remap_node_refs(&mapping)?;
    }
    Ok(())
}

/// Rebuild a dependency-ordered graph once for a batch of insertions. The
/// callback sees the original index and a node with already-remapped inputs.
/// It may append dependencies to the output graph and edit the node before
/// it is emitted. The mapping covers only earlier nodes. External slots
/// retain their identity and order.
fn rebuild_graph_with_insertions(
    graph: &mut NodeGraph,
    params: &mut [NodeRef],
    results: &mut [NodeRef],
    extra_capacity: usize,
    mut rewrite: impl FnMut(&mut NodeGraph, usize, &mut Node, &[NodeRef]),
) {
    let mut mapping = graph.node_refs();
    let old = std::mem::take(&mut graph.nodes);
    graph.nodes.reserve(old.len() + extra_capacity);
    for (index, mut node) in old.into_iter().enumerate() {
        if !matches!(node.payload, NodePayload::Literal(_)) {
            node.payload = remap_payload_with(&node.payload, |(_, r)| mapping[r.index]);
        }
        rewrite(graph, index, &mut node, &mapping[..index]);
        mapping[index] = NodeRef {
            index: graph.nodes.len(),
        };
        graph.nodes.push(node);
    }
    for r in params.iter_mut().chain(results) {
        *r = mapping[r.index];
    }
}

/// Append a new dependency with a fresh package ID and its user's location.
///
/// Panics if the package has exhausted its node IDs.
fn append_operation(
    graph: &mut NodeGraph,
    ty: Type,
    payload: NodePayload,
    pos: &Option<PosData>,
    last_id: &mut usize,
) -> NodeRef {
    let result = NodeRef {
        index: graph.nodes.len(),
    };
    graph.nodes.push(Node {
        name: None,
        text_id: xlsynth_pir::ir_utils::allocate_node_id(last_id),
        ty,
        payload,
        pos: pos.clone(),
    });
    result
}
