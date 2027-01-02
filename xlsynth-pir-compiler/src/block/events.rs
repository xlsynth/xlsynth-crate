// SPDX-License-Identifier: Apache-2.0

//! Retained blocks share machine code and have a separate event range per
//! instance. Only the runtime metadata table needs fully qualified paths.

use std::collections::HashMap;

use xlsynth_pir::block_eval::{
    BlockAssumptionFailure, BlockCoverCount, BlockCycleEvents, BlockEvalSite, BlockRuntimeFailure,
};
use xlsynth_pir::block_inline::{BlockInliningResult, NodeOrigin};
use xlsynth_pir::ir_eval;

use super::{CompiledBlock, CompiledBlockError};
use crate::{AssumptionFailureKind, CompilerError, EventKind, EventSiteMetadata, ExecutionContext};

/// Relative slots for one definition. Node indices can change during
/// optimization, but each local event keeps its transformed PIR text ID.
#[derive(Default)]
pub(crate) struct EventLayout {
    offsets: HashMap<usize, u32>,
    child_offsets: Vec<u32>,
    count: u32,
    /// Only the entry block stores the expanded hierarchy.
    sites: Vec<InstanceSite>,
}

/// A shared event template and its original source in one elaborated instance.
struct InstanceSite {
    transformed_id: usize,
    origin: BlockEvalSite,
}

/// Local events and eventful calls in the order reserved by a definition.
#[derive(Default)]
struct Definition<'a> {
    local: Vec<(usize, &'a NodeOrigin)>,
    children: Vec<(usize, &'a str)>,
}

impl EventLayout {
    /// A retained block also needs a base if only its descendants emit events.
    pub(crate) fn needs_event_base(&self) -> bool {
        self.count != 0
    }

    /// Offset passed to an eventful child, indexed by retained instantiation.
    pub(crate) fn child_offset(&self, instance: usize) -> u32 {
        self.child_offsets[instance]
    }

    /// Number of block sites following the shared function sites in the table.
    pub(crate) fn entry_site_count(&self) -> usize {
        self.sites.len()
    }

    /// Bind the optimized operation to its relative slot and save its metadata
    /// once, even when many instances use this definition.
    pub(crate) fn bind_site(
        &self,
        site: EventSiteMetadata,
        templates: &mut HashMap<usize, EventSiteMetadata>,
    ) -> Result<u32, CompilerError> {
        let &offset = self.offsets.get(&site.node_text_id).ok_or_else(|| {
            CompilerError::InvalidFunction(format!("unknown block event {}", site.node_text_id))
        })?;
        // The package verifier and the inliner's fresh ID allocator guarantee
        // that transformed text IDs are unique across definitions.
        templates.insert(site.node_text_id, site);
        Ok(offset)
    }

    /// Expand the shared templates in the order used by generated base offsets.
    pub(crate) fn append_sites(
        &self,
        templates: &HashMap<usize, EventSiteMetadata>,
        table: &mut Vec<EventSiteMetadata>,
    ) -> Result<(), CompilerError> {
        table
            .len()
            .checked_add(self.sites.len())
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(too_many_sites)?;
        for InstanceSite {
            transformed_id,
            origin,
        } in &self.sites
        {
            let mut site = templates
                .get(transformed_id)
                .ok_or_else(|| {
                    CompilerError::InvalidFunction(format!("missing block event {origin:?}"))
                })?
                .clone();
            site.node_text_id = origin.node_text_id;
            site.instance_path.clone_from(&origin.instance);
            if site.kind == EventKind::Assert {
                site.label =
                    Some(origin.assertion_label(site.label.as_deref().unwrap_or_default()));
            }
            table.push(site);
        }
        Ok(())
    }
}

fn too_many_sites() -> CompilerError {
    CompilerError::UnsupportedType("too many event sites".into())
}

/// Both parts are already escaped and can contain multiple path components.
fn join_paths(prefix: &str, path: &str) -> String {
    match (prefix, path) {
        ("", _) => path.to_owned(),
        (_, "") => prefix.to_owned(),
        _ => format!("{prefix}.{path}"),
    }
}

/// Reserve slots in dependency order, then expand the entry's eventful
/// subtrees in local-sites-first order. The full origin maps can now be
/// dropped.
pub(super) fn plan(blocks: &[BlockInliningResult]) -> Result<Vec<EventLayout>, CompilerError> {
    let mut sizes = HashMap::new();
    let mut layouts = Vec::with_capacity(blocks.len());
    let mut definitions = Vec::with_capacity(blocks.len());
    for prepared in blocks {
        let block = &prepared.block;
        let mut layout = EventLayout::default();
        let mut definition = Definition::default();
        for (index, node) in block.nodes.iter().enumerate() {
            if node.payload.is_side_effecting() {
                let origin = prepared.node_origins[index].as_ref().ok_or_else(|| {
                    CompilerError::InvalidFunction(format!(
                        "missing origin for event {} in block {}",
                        node.text_id, block.name
                    ))
                })?;
                layout.offsets.insert(node.text_id, layout.count);
                layout.count = layout.count.checked_add(1).ok_or_else(too_many_sites)?;
                definition.local.push((node.text_id, origin));
            }
        }
        for (i, instance) in block.instantiations.iter().enumerate() {
            let &(callee, count) = sizes.get(instance.block.as_str()).ok_or_else(|| {
                CompilerError::InvalidFunction(format!(
                    "missing event layout for {}",
                    instance.block
                ))
            })?;
            layout.child_offsets.push(layout.count);
            if count > 0 {
                layout.count = layout.count.checked_add(count).ok_or_else(too_many_sites)?;
                definition
                    .children
                    .push((callee, &prepared.instances[i].path));
            }
        }
        sizes.insert(block.name.as_str(), (layouts.len(), layout.count));
        layouts.push(layout);
        definitions.push(definition);
    }

    let Some(root) = layouts.last_mut().filter(|root| root.needs_event_base()) else {
        return Ok(layouts);
    };
    root.sites.reserve(root.count as usize);
    let mut pending = vec![(definitions.len() - 1, String::new())];
    while let Some((index, prefix)) = pending.pop() {
        let definition = &definitions[index];
        for &(transformed_id, origin) in &definition.local {
            root.sites.push(InstanceSite {
                transformed_id,
                origin: BlockEvalSite {
                    instance: join_paths(&prefix, &origin.instance_path),
                    node_text_id: origin.text_id,
                },
            });
        }
        for &(child, path) in definition.children.iter().rev() {
            pending.push((child, join_paths(&prefix, path)));
        }
    }
    debug_assert_eq!(root.sites.len(), root.count as usize);
    Ok(layouts)
}

impl CompiledBlock {
    /// Translate runtime observations using the source identities in the
    /// compiled event table. Only assertion failures can be masked.
    pub(super) fn decode_events(
        &self,
        context: &ExecutionContext<'_>,
        check_assertions: bool,
    ) -> Result<BlockCycleEvents, CompiledBlockError> {
        let mut events = context.result();
        if !check_assertions {
            events.assertion_failures.clear();
        }
        let result = BlockRuntimeFailure {
            assertion_failures: events
                .assertion_failures
                .into_iter()
                .map(|a| ir_eval::AssertionFailure {
                    message: a.message,
                    label: a.label,
                })
                .collect(),
            assumption_failures: events
                .assumption_failures
                .into_iter()
                .map(|a| BlockAssumptionFailure {
                    site: BlockEvalSite {
                        instance: a.instance_path,
                        node_text_id: a.node_text_id,
                    },
                    kind: match a.kind {
                        AssumptionFailureKind::ArrayIndexOutOfBounds => {
                            ir_eval::AssumptionFailureKind::ArrayIndexOutOfBounds
                        }
                        AssumptionFailureKind::ArrayUpdateOutOfBounds => {
                            ir_eval::AssumptionFailureKind::ArrayUpdateOutOfBounds
                        }
                    },
                })
                .collect(),
            trace_messages: events
                .trace_messages
                .into_iter()
                .map(|t| ir_eval::TraceMessage {
                    message: t.message,
                    verbosity: t.verbosity,
                })
                .collect(),
            cover_counts: events
                .cover_counts
                .into_iter()
                .map(|c| BlockCoverCount {
                    site: BlockEvalSite {
                        instance: c.instance_path,
                        node_text_id: c.node_text_id,
                    },
                    label: c.label,
                    count: c.count,
                })
                .collect(),
        };
        Ok(result.into_events()?)
    }
}
