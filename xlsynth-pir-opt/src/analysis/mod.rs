// SPDX-License-Identifier: Apache-2.0

//! Facts about values, users and subgraphs in PIR.

use std::fmt;
use xlsynth_pir::ir::{NodeGraph, NodeRef, Type};
use xlsynth_pir::{ValueError, ir_utils, ir_verify};

pub(crate) mod conditions;
pub mod demanded_bits;
pub mod ir_annotate_ranges;
pub mod ir_bool_cones;
pub mod ir_fn_cone_extract;
pub mod ir_fn_mffcs;
pub mod ir_range_info;
pub mod known_bits;
pub mod range_analysis;

/// An invalid graph, type, or requested combination of abstract values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalysisError(pub(crate) String);

impl AnalysisError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for AnalysisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AnalysisError {}

impl From<ValueError> for AnalysisError {
    fn from(error: ValueError) -> Self {
        Self(error.to_string())
    }
}

impl From<String> for AnalysisError {
    fn from(error: String) -> Self {
        Self(error)
    }
}

/// Verify the graph and schedule all nodes or only the requested scalar
/// cones. Seed opaque aggregate-to-scalar boundaries without allocating facts
/// for potentially large arrays.
fn analysis_order(
    graph: &NodeGraph,
    scalar_roots: Option<&[NodeRef]>,
    mut mark_unknown: impl FnMut(NodeRef),
) -> Result<Vec<NodeRef>, AnalysisError> {
    ir_verify::verify_graph_for_analysis(graph)?;
    let mut order = ir_utils::get_topological(graph);
    if let Some(roots) = scalar_roots {
        let mut needed = vec![false; graph.nodes.len()];
        for root in roots {
            if !graph
                .nodes
                .get(root.index)
                .is_some_and(|node| matches!(node.ty, Type::Bits(_)))
            {
                return Err(AnalysisError::new("scalar analysis requires bits roots"));
            }
            needed[root.index] = true;
        }
        for &reference in order.iter().rev() {
            if !needed[reference.index] {
                continue;
            }
            let node = graph.get_node(reference);
            let operands = ir_utils::operands(&node.payload);
            if operands
                .iter()
                .any(|&arg| !matches!(graph.get_node_ty(arg), Type::Bits(_)))
            {
                mark_unknown(reference);
                needed[reference.index] = false;
            } else {
                for arg in operands {
                    needed[arg.index] = true;
                }
            }
        }
        order.retain(|r| needed[r.index]);
    }
    Ok(order)
}
