// SPDX-License-Identifier: Apache-2.0

//! Assign relative event slots to retained blocks and expand only the
//! diagnostic metadata for their instances.

use std::collections::HashMap;
use std::sync::Arc;

use super::BlockEvalSite;
use super::block_eval_graph_builder::{BlockEvalGraph, Prepared};
use crate::ir::NodePayload;

/// Relative slots for one block definition. The keys are projected text
/// IDs, which survive node compaction even when node indices change.
#[derive(Clone, Debug, Default)]
pub struct BlockEventLayout {
    /// A local event's slot or the first slot reserved for a child invoke.
    pub offsets: HashMap<usize, u32>,
    /// Only the entry graph needs the full list of instantiated events.
    pub sites: Arc<[BlockEvent]>,
}

/// One occurrence of a projected event in the elaborated hierarchy.
#[derive(Clone, Debug)]
pub struct BlockEvent {
    /// Projected node in the shared definition, used to find its metadata.
    pub node_id: usize,
    /// Unique ID for the result decoder, disjoint from ordinary function IDs.
    pub result_id: usize,
    /// Path to the retained definition. Any inlined path is already in the
    /// label.
    pub prefix: Arc<str>,
}

#[derive(Default)]
struct Definition {
    layout: BlockEventLayout,
    local: Vec<usize>,
    children: Vec<(String, String)>,
    count: u32,
}

/// Lay out the definition once, after all feedback expansion. Skip calls to
/// subtrees without block sites, even if they invoke an eventful function.
fn layout(
    prepared: &mut Prepared<BlockEvalGraph>,
    definitions: &HashMap<String, Definition>,
) -> Result<Definition, String> {
    let mut def = Definition::default();
    let mut call_paths = std::mem::take(&mut prepared.call_paths);
    let graph = &prepared.body;
    const OVERFLOW: &str = "too many block event sites";
    for (index, node) in graph.nodes.iter().enumerate() {
        if node.payload.is_side_effecting() {
            def.layout.offsets.insert(node.text_id, def.count);
            def.local.push(index);
            def.count = def.count.checked_add(1).ok_or(OVERFLOW)?;
        }
    }
    if call_paths.is_empty() {
        return Ok(def);
    }
    for node in &graph.nodes {
        if let NodePayload::Invoke { to_apply, .. } = &node.payload
            && let Some(child) = definitions.get(to_apply)
        {
            def.layout.offsets.insert(node.text_id, def.count);
            def.count = def.count.checked_add(child.count).ok_or(OVERFLOW)?;
            let path = call_paths
                .remove(&node.text_id)
                .ok_or("missing block call path")?;
            def.children.push((to_apply.clone(), path));
        }
    }
    Ok(def)
}

fn join(prefix: &str, path: &str) -> String {
    match (prefix, path) {
        ("", _) => path.to_owned(),
        (_, "") => prefix.to_owned(),
        _ => format!("{prefix}.{path}"),
    }
}

/// Compute subtree sizes bottom-up, then visit each instance in that same
/// local-sites-first order to populate its range. Function calls have no
/// entry in the layout and keep their original site IDs.
pub(super) fn plan_events(
    root: &mut Prepared<BlockEvalGraph>,
    retained: &mut [Prepared<BlockEvalGraph>],
    fresh_id: &mut impl FnMut() -> Result<usize, &'static str>,
) -> Result<(), String> {
    let mut definitions = HashMap::new();
    for prepared in retained.iter_mut().chain(std::iter::once(&mut *root)) {
        let def = layout(prepared, &definitions)?;
        if def.count != 0 {
            definitions.insert(prepared.body.name.clone(), def);
        }
    }
    if definitions.is_empty() {
        return Ok(());
    }
    let graphs: HashMap<_, _> = retained.iter().map(|p| (p.body.name.as_str(), p)).collect();
    let mut sites = Vec::new();
    let mut covers = HashMap::new();
    let mut pending = vec![(&*root, Arc::<str>::from(""))];
    while let Some((prepared, prefix)) = pending.pop() {
        let def = &definitions[&prepared.body.name];
        for &i in &def.local {
            let node = &prepared.body.nodes[i];
            let result_id = if prefix.is_empty() {
                node.text_id
            } else {
                fresh_id()?
            };
            if !prefix.is_empty() && matches!(node.payload, NodePayload::Cover { .. }) {
                let origin = prepared.origins[i].as_ref().ok_or("missing cover origin")?;
                covers.insert(
                    result_id,
                    BlockEvalSite {
                        instance: join(&prefix, &origin.instance),
                        node_text_id: origin.text_id,
                    },
                );
            }
            sites.push(BlockEvent {
                node_id: node.text_id,
                result_id,
                prefix: prefix.clone(),
            });
        }
        for (callee, path) in def.children.iter().rev() {
            pending.push((graphs[callee.as_str()], Arc::from(join(&prefix, path))));
        }
    }
    debug_assert_eq!(sites.len(), definitions[&root.body.name].count as usize);
    definitions
        .get_mut(&root.body.name)
        .expect("root event layout")
        .layout
        .sites = sites.into();
    root.event_layouts = definitions
        .into_iter()
        .map(|(name, def)| (name, def.layout))
        .collect();
    root.retained_covers = covers;
    Ok(())
}
