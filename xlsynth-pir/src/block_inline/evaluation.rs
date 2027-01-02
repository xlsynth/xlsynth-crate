// SPDX-License-Identifier: Apache-2.0

//! Substitute instances in batches, keeping source identities and logical
//! register positions separate from names in the resulting PIR block.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use super::{
    InstanceBindings, extract_modeled_block_hierarchy, fixed_names, inline_instance_into_block,
    instance_bindings, instance_dependencies, merge_inlined_reset, uniquify_name,
};
use crate::block_eval::BlockEvalField;
use crate::block_field_projections::{materialize_selected_tuple_fields, schedule_with_helpers};
use crate::call_graph::visit_functions;
use crate::ir::{self, Block, Instantiation, NodePayload, NodeRef, Package, PackageMember};
use crate::ir_utils::{direct_function_references, get_sccs};

/// A source node in an instance relative to the prepared block.
#[derive(Clone, Debug)]
pub struct NodeOrigin {
    pub instance_path: Arc<str>,
    pub node: NodeRef,
    pub text_id: usize,
}

/// A remaining instance's original path and slice of the logical snapshot.
#[derive(Debug)]
pub struct RetainedInstance {
    pub path: String,
    pub registers: Range<usize>,
}

/// The retained blocks and their reachable function dependencies after
/// expansion.
#[derive(Debug)]
pub struct InlinedHierarchy {
    /// Callees precede callers, with the selected block last.
    pub blocks: Vec<BlockInliningResult>,
    /// A functions-only package in dependency order, with no designated top.
    pub functions: Package,
}

/// A scheduled PIR block together with its original hierarchy coordinates.
#[derive(Debug)]
pub struct BlockInliningResult {
    pub block: Block,
    /// Indexed by transformed node index. Fresh helper nodes have no origin.
    pub node_origins: Vec<Option<NodeOrigin>>,
    /// All registers in declaration preorder, with escaped relative names.
    pub registers: Vec<BlockEvalField>,
    /// Logical snapshot index of each entry in `block.registers`.
    pub register_indices: Vec<usize>,
    /// Original locations in the same order as `block.instantiations`.
    pub instances: Vec<RetainedInstance>,
}

/// Append an unescaped instance or register name to an escaped path.
pub fn qualified(path: &str, segment: &str) -> String {
    let segment = segment.replace('$', "$$").replace('.', "$d");
    if path.is_empty() {
        segment
    } else {
        format!("{path}.{segment}")
    }
}

/// First reachable instance of each definition, for top-relative diagnostics.
pub fn definition_paths(hierarchy: &Package) -> HashMap<&str, String> {
    match hierarchy.get_top_block() {
        Some(block) => paths_from(hierarchy, &block.name),
        None => HashMap::new(),
    }
}

/// Walk each definition once even when the instance tree has many replicas.
pub(super) fn paths_from<'a>(package: &'a Package, top: &str) -> HashMap<&'a str, String> {
    let blocks = super::index_blocks(package);
    let mut paths = HashMap::new();
    let mut pending = vec![(top, String::new())];
    while let Some((name, path)) = pending.pop() {
        let Some(&block) = blocks.get(name) else {
            continue;
        };
        if paths.contains_key(name) {
            continue;
        }
        for instance in block.instantiations.iter().rev() {
            if let Some(child) = instance.referenced_block() {
                pending.push((child, qualified(&path, &instance.name)));
            }
        }
        paths.insert(block.name.as_str(), path);
    }
    paths
}

/// Allocate new IDs disjoint from the original functions, even when the
/// source package already uses the largest representable ID.
fn fresh_ids(package: &Package) -> impl FnMut() -> usize + use<> {
    let used: HashSet<_> = package
        .members
        .iter()
        .flat_map(|member| member.graph().nodes.iter().map(|node| node.text_id))
        .collect();
    let mut ids = (1..=usize::MAX).filter(move |id| !used.contains(id));
    move || ids.next().expect("IR node ID overflow")
}

/// Inline all instances for interpretation and preserve source identities.
pub fn inline_all_for_evaluation(
    package: &Package,
    top: &str,
) -> Result<BlockInliningResult, String> {
    let hierarchy = extract_modeled_block_hierarchy(package, top)?;
    let definitions = Definitions::new(&hierarchy)?;
    definitions
        .inline(definitions.blocks[top].block, &mut fresh_ids(&hierarchy))
        .map_err(|e| format!("cannot schedule block '{top}': {e}"))
}

/// Return retained definitions in dependency order, with the selected top
/// last. The policy sees the verified reachable hierarchy before inlining.
/// An individual call may still be expanded to resolve feedback.
pub fn inline_for_evaluation(
    package: &Package,
    top: &str,
    retain: impl FnOnce(&Package) -> Result<HashSet<&str>, String>,
) -> Result<InlinedHierarchy, String> {
    let hierarchy = extract_modeled_block_hierarchy(package, top)?;
    let mut definitions = Definitions::new(&hierarchy)?;
    let retained = retain(&hierarchy)?;
    let mut fresh_id = fresh_ids(&hierarchy);
    for member in &hierarchy.members {
        if let PackageMember::Block(block) = member
            && (block.name == top || retained.contains(block.name.as_str()))
        {
            let result = definitions
                .inline(block, &mut fresh_id)
                .map_err(|e| format!("cannot schedule block '{}': {e}", block.name))?;
            definitions.prepared.insert(&block.name, result);
        }
    }

    // Feedback expansion may have removed the last call to a definition.
    let mut called = HashSet::from([top.to_owned()]);
    let mut program = Vec::new();
    for member in hierarchy.members.iter().rev() {
        if let PackageMember::Block(block) = member
            && called.contains(&block.name)
        {
            let result = definitions
                .prepared
                .remove(block.name.as_str())
                .expect("prepared block");
            called.extend(
                result
                    .block
                    .instantiations
                    .iter()
                    .map(|inst| inst.block.clone()),
            );
            program.push(result);
        }
    }
    program.reverse();

    // Resolving feedback can remove the last call to a helper. Follow the
    // surviving calls using the same function index as the scheduler.
    let roots: Vec<_> = program
        .iter()
        .flat_map(|def| direct_function_references(&def.block.graph))
        .collect();
    let ranks: HashMap<_, _> = visit_functions(
        &roots,
        |name| {
            definitions
                .functions
                .get(name)
                .copied()
                .ok_or_else(|| format!("missing function '{name}'"))
        },
        |f| direct_function_references(f).into_iter(),
    )?
    .into_iter()
    .enumerate()
    .map(|(i, f)| (f.name.clone(), i))
    .collect();
    // Move the extracted bodies into dependency order. Blocks and uncalled
    // functions sort past the last reachable function and get discarded.
    let mut functions = hierarchy;
    functions.members.sort_by_cached_key(|member| match member {
        PackageMember::Function(f) => ranks.get(&f.name).copied().unwrap_or(usize::MAX),
        PackageMember::Block(_) => usize::MAX,
    });
    functions.members.truncate(ranks.len());
    functions.top = None;
    Ok(InlinedHierarchy {
        blocks: program,
        functions,
    })
}

/// Keep proof transitions on exactly the same feedback expansion path.
pub(super) fn prepare_flat_package(package: &Package, top: &str) -> Result<Package, String> {
    let mut hierarchy = extract_modeled_block_hierarchy(package, top)?;
    let definitions = Definitions::new(&hierarchy)?;
    let entry = definitions.blocks[top].block;
    let BlockInliningResult {
        mut block,
        node_origins,
        ..
    } = definitions
        .inline(entry, &mut fresh_ids(&hierarchy))
        .map_err(|e| format!("block_inline: compaction failed: {e}"))?;
    // Unlike direct evaluation, proof replay only has the flattened PIR.
    // Keep independently selected assertions identifiable in its diagnostics.
    let mut names = fixed_names(entry);
    names.extend(block.registers.iter().map(|r| (r.name.clone(), 1)));
    for (node, origin) in block.nodes.iter_mut().zip(node_origins) {
        if matches!(
            node.payload,
            NodePayload::Assert { .. } | NodePayload::Cover { .. }
        ) && let Some(origin) = origin
            && !origin.instance_path.is_empty()
        {
            super::reserve_debug_label(
                &mut node.payload,
                &origin.instance_path.replace('.', "__"),
                &mut names,
            );
        }
    }
    hierarchy
        .members
        .retain(|member| matches!(member, PackageMember::Function(_)));
    hierarchy.members.push(PackageMember::Block(block));
    Ok(hierarchy)
}

/// Index immutable definitions and their port bindings once. Earlier
/// prepared callees can be shared by any number of retained calls.
struct Definitions<'p> {
    blocks: HashMap<&'p str, Source<'p>>,
    functions: HashMap<&'p str, &'p ir::Fn>,
    prepared: HashMap<&'p str, BlockInliningResult>,
}

/// Source wiring reused by all copies of a definition. The effective reset
/// may come from a descendant even without a local reset declaration.
struct Source<'p> {
    block: &'p Block,
    bindings: Vec<InstanceBindings>,
    reset: Option<ir::BlockReset>,
}

/// One original child connection in an already copied parent. Node indices
/// are relative to the parent's contiguous range until the final sort.
struct Pending<'a> {
    site: &'a Instantiation,
    path: String,
    bindings: &'a InstanceBindings,
    parent_base: usize,
}

impl<'p> Definitions<'p> {
    /// Index port bindings and propagate one synchronous reset bottom-up
    /// before consulting the inlining policy.
    fn new(hierarchy: &'p Package) -> Result<Self, String> {
        let mut blocks = HashMap::<&str, Source>::new();
        let mut functions = HashMap::new();
        let paths = definition_paths(hierarchy);
        for member in &hierarchy.members {
            let block = match member {
                PackageMember::Block(block) => block,
                PackageMember::Function(f) => {
                    functions.insert(f.name.as_str(), f);
                    continue;
                }
            };
            let path = &paths[block.name.as_str()];
            block.reject_inouts("block evaluation").map_err(|err| {
                if path.is_empty() {
                    err
                } else {
                    format!("instance '{path}': {err}")
                }
            })?;
            let mut reset = block.reset.clone();
            if reset.as_ref().is_some_and(|reset| reset.asynchronous) {
                return Err(format!(
                    "block '{}' at instance '{path}' has an unsupported asynchronous reset",
                    block.name
                ));
            }
            let bindings =
                instance_bindings(block, |name| blocks.get(name).map(|child| child.block))?;
            let clocked = block.clock_port_name().is_some();
            for (site, wires) in block.instantiations.iter().zip(&bindings) {
                let child = &blocks[site.block.as_str()];
                if !clocked && child.block.clock_port_name().is_some() {
                    let child_path = qualified(path, &site.name);
                    return Err(format!(
                        "clocked instance '{child_path}' requires a clock on parent block '{}'",
                        block.name
                    ));
                }
                if let Some(child_reset) = &child.reset {
                    let input = wires.input_for_port(child.block, child_reset.port)?;
                    let child_path = qualified(path, &site.name);
                    if let Err(reason) =
                        merge_inlined_reset(block, &mut reset, child_reset, input, &child_path)
                    {
                        let found = ir::node_textual_id(block, input);
                        let Some(parent) = &reset else {
                            return Err(format!("{reason} (found '{found}')"));
                        };
                        let expected = block.port_name(parent.port);
                        return Err(format!(
                            "{reason} (expected '{expected}' with active_low={}, found '{found}' with active_low={})",
                            parent.active_low, child_reset.active_low
                        ));
                    }
                }
            }
            blocks.insert(
                block.name.as_str(),
                Source {
                    block,
                    bindings,
                    reset,
                },
            );
        }
        Ok(Self {
            blocks,
            functions,
            prepared: HashMap::new(),
        })
    }

    /// Retry only when a cycle forces at least one retained call to expand.
    fn inline(
        &self,
        top: &'p Block,
        fresh_id: &mut impl FnMut() -> usize,
    ) -> Result<BlockInliningResult, String> {
        let mut expand = HashSet::new();
        loop {
            let mut result = self.substitute(top, &expand, fresh_id)?;
            if result.expand_feedback(&mut expand, fresh_id)? {
                continue;
            }
            let mapping = schedule_with_helpers(&mut result.block, fresh_id, &|name| {
                self.functions.get(name).copied()
            })?;
            result.block.remap_node_refs(&mapping)?;
            let mut origins = vec![None; result.block.nodes.len()];
            for (origin, destination) in result.node_origins.into_iter().zip(mapping) {
                if let Some(node) = destination {
                    origins[node.index] = origin;
                }
            }
            result.node_origins = origins;
            return Ok(result);
        }
    }

    /// Copy each selected instance once, wiring its ports without repeatedly
    /// scanning or sorting the growing caller. Visit children in declaration
    /// preorder so local and retained state share one stable numbering.
    fn substitute(
        &self,
        top: &'p Block,
        expand: &HashSet<String>,
        fresh_id: &mut impl FnMut() -> usize,
    ) -> Result<BlockInliningResult, String> {
        let mut result = BlockInliningResult {
            block: top.clone(),
            node_origins: Vec::new(),
            registers: Vec::new(),
            register_indices: Vec::new(),
            instances: Vec::new(),
        };
        result.block.reset = self.blocks[top.name.as_str()].reset.clone();
        result.block.instantiations.clear();
        result.record_scope(top, "");
        if top.instantiations.is_empty() {
            return Ok(result);
        }
        let mut names = fixed_names(top);
        let mut pending = Vec::new();
        self.enqueue_children(&mut pending, top, "", 0);
        while let Some(child) = pending.pop() {
            let name = child.site.block.as_str();
            if let Some(prepared) = self.prepared.get(name)
                && !expand.contains(&child.path)
            {
                result.retain(child, prepared, &mut names);
            } else {
                let block = self.blocks[name].block;
                let base = inline_instance_into_block(
                    &mut result.block,
                    block,
                    child.bindings,
                    child.parent_base,
                    &child.path.replace('.', "__"),
                    &mut names,
                    fresh_id,
                )?;
                result.record_scope(block, &child.path);
                self.enqueue_children(&mut pending, block, &child.path, base);
            }
        }
        debug_assert_eq!(result.register_indices.len(), result.block.registers.len());
        Ok(result)
    }

    /// Push in reverse declaration order for the preorder traversal.
    fn enqueue_children<'a>(
        &'a self,
        pending: &mut Vec<Pending<'a>>,
        block: &'a Block,
        path: &str,
        parent_base: usize,
    ) {
        let bindings = &self.blocks[block.name.as_str()].bindings;
        pending.extend(
            block
                .instantiations
                .iter()
                .zip(bindings)
                .rev()
                .map(|(site, bindings)| Pending {
                    site,
                    path: qualified(path, &site.name),
                    bindings,
                    parent_base,
                }),
        );
    }
}

impl Pending<'_> {
    /// Reference a node copied from the parent of this instance.
    fn parent(&self, node: NodeRef) -> NodeRef {
        NodeRef {
            index: self.parent_base + node.index,
        }
    }
}

impl BlockInliningResult {
    /// Record the source coordinates alongside a newly appended node range.
    fn record_scope(&mut self, source: &Block, path: &str) {
        let instance_path: Arc<str> = path.into();
        self.node_origins.extend(
            source
                .nodes
                .iter()
                .enumerate()
                .skip(if path.is_empty() { 0 } else { 1 })
                .map(|(index, node)| {
                    (!matches!(node.payload, NodePayload::Nil)).then(|| NodeOrigin {
                        instance_path: instance_path.clone(),
                        node: NodeRef { index },
                        text_id: node.text_id,
                    })
                }),
        );
        debug_assert_eq!(self.node_origins.len(), self.block.nodes.len());
        for register in &source.registers {
            self.register_indices.push(self.registers.len());
            self.registers.push(BlockEvalField {
                name: qualified(path, &register.name),
                ty: register.ty.clone(),
            });
        }
    }

    /// Lift the remaining declaration and rename both sides of its wiring.
    /// Source-site groups are local to the original parent, so preserve
    /// the source path separately from the lifted declaration's name.
    fn retain(&mut self, child: Pending, callee: &Self, names: &mut HashMap<String, usize>) {
        let mut declaration = child.site.clone();
        // Feedback may split replicas of a source site even if this
        // declaration itself stayed in its original parent.
        declaration.source_name = None;
        declaration.source_replica_index = None;
        if child.path.contains('.') {
            declaration.name = uniquify_name(&child.path.replace('.', "__"), names);
            for node in child
                .bindings
                .input_nodes
                .iter()
                .chain(&child.bindings.outputs)
            {
                match &mut self.block.get_node_mut(child.parent(*node)).payload {
                    NodePayload::InstantiationInput { instantiation, .. }
                    | NodePayload::InstantiationOutput { instantiation, .. } => {
                        instantiation.clone_from(&declaration.name);
                    }
                    _ => unreachable!("verified connection node"),
                }
            }
        }
        self.block.instantiations.push(declaration);
        let start = self.registers.len();
        self.registers
            .extend(callee.registers.iter().map(|reg| BlockEvalField {
                name: format!("{}.{}", child.path, reg.name),
                ty: reg.ty.clone(),
            }));
        self.instances.push(RetainedInstance {
            path: child.path,
            registers: start..self.registers.len(),
        });
    }

    /// Project reads on apparent cycles before deciding which calls must
    /// expand. Input/output edges are implicit and only used for this check.
    fn expand_feedback(
        &mut self,
        expand: &mut HashSet<String>,
        fresh_id: &mut impl FnMut() -> usize,
    ) -> Result<bool, String> {
        if self.instances.is_empty() {
            return Ok(false);
        }
        let dependencies = instance_dependencies(&self.block);
        let cyclic_nodes = |block: &Block| -> Result<HashSet<NodeRef>, String> {
            let components = get_sccs(block, |node| {
                dependencies.get(&node).into_iter().flatten().copied()
            })
            .map_err(|error| error.to_string())?;
            Ok(components
                .into_iter()
                .filter(|component| component.cyclic)
                .flat_map(|component| component.nodes)
                .collect())
        };
        let mut cyclic = cyclic_nodes(&self.block)?;
        if !cyclic.is_empty()
            && materialize_selected_tuple_fields(
                &mut self.block,
                |node| cyclic.contains(&node),
                fresh_id,
            )?
        {
            cyclic = cyclic_nodes(&self.block)?;
        }
        let calls: HashSet<_> = cyclic
            .into_iter()
            .filter_map(|node| match &self.block.get_node(node).payload {
                NodePayload::InstantiationOutput { instantiation, .. } => Some(instantiation),
                _ => None,
            })
            .collect();
        let mut changed = false;
        for (site, instance) in self.block.instantiations.iter().zip(&self.instances) {
            if calls.contains(&site.name) {
                changed |= expand.insert(instance.path.clone());
            }
        }
        Ok(changed)
    }
}
