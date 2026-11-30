// SPDX-License-Identifier: Apache-2.0

//! Relate IR nodes to the expressions selected by the SV emitter.

use xlsynth_pir::ir::NodePayload;
use xlsynth_pir::source_map::{SourceIndex, SourceRange};

use crate::block::BlockEmitter;

/// An SV expression (or write destination) and its originating BX ranges.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct SignalSource {
    pub module: String,
    pub node_id: usize,
    pub expression: Option<String>,
    pub source_ids: Vec<usize>,
}

/// Machine-readable mapping from emitted SV expressions to BX source ranges.
/// Empty source IDs mean the node's provenance could not be resolved.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct SourceMap {
    pub schema_version: u32,
    pub sources: Vec<SourceRange>,
    pub signals: Vec<SignalSource>,
}

/// Capture names after emission, when all allocated wires are known.
pub(crate) fn record_block(
    signals: &mut Vec<SignalSource>,
    index: &SourceIndex<'_>,
    module: &str,
    emitter: &BlockEmitter<'_, '_>,
) {
    for (i, node) in emitter.block.nodes.iter().enumerate() {
        let expression = match &node.payload {
            NodePayload::Nil => continue,
            NodePayload::OutputPort { name, .. } => emitter
                .ports
                .get(name)
                .map(|r| emitter.file.logic_ref_name(*r)),
            NodePayload::RegisterWrite { register, .. } => emitter
                .register_refs
                .get(register)
                .map(|r| emitter.file.logic_ref_name(*r)),
            _ => emitter.values[i]
                .as_ref()
                .map(|v| emitter.file.emit_expression(&v.expr)),
        };
        signals.push(SignalSource {
            module: module.to_owned(),
            node_id: node.text_id,
            expression,
            source_ids: index.resolve(&emitter.package.file_table, node),
        });
    }
}
