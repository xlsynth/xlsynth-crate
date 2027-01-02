// SPDX-License-Identifier: Apache-2.0

//! Select and inline modeled block hierarchies for consumers of flat PIR.

use std::collections::{HashMap, HashSet};

use crate::block_cycles::eliminate_false_block_cycles;
use crate::block_field_projections::schedule_with_tuple_fields;
use crate::ir::{
    self, Block, InstantiationKind, MemberType, NodePayload, NodeRef, PackageMember, Register, Unop,
};
use crate::ir_rebase_ids::package_max_emitted_node_id;
use crate::ir_utils::{
    allocate_node_id, callees_in_node_order, max_node_text_id, remap_payload_with,
};
use crate::validity::SignalKind;

mod bindings;
mod evaluation;

pub use bindings::{InstanceBindings, instance_bindings, instance_dependencies};
pub use evaluation::{
    BlockInliningResult, InlinedHierarchy, NodeOrigin, RetainedInstance, definition_paths,
    inline_all_for_evaluation, inline_for_evaluation, qualified,
};

/// Blocks and functions occupy separate namespaces in a PIR package.
fn member_key(member: &PackageMember) -> (&str, MemberType) {
    match member {
        PackageMember::Block(block) => (&block.name, MemberType::Block),
        PackageMember::Function(function) => (&function.name, MemberType::Function),
    }
}

/// Index definitions by block name independently of the function namespace.
fn index_blocks(package: &ir::Package) -> HashMap<&str, &Block> {
    package
        .members
        .iter()
        .filter_map(|member| match member {
            PackageMember::Block(block) => Some((block.name.as_str(), block)),
            PackageMember::Function(_) => None,
        })
        .collect()
}

/// Rejects an opaque external instance reachable from the selected block, or
/// from any block if no top is given. Check before behavior-dependent work.
pub fn reject_reachable_opaque_extern_blocks(
    package: &ir::Package,
    top: Option<&str>,
) -> Result<(), String> {
    let blocks = index_blocks(package);
    let mut pending = Vec::new();
    if let Some(top) = top {
        if let Some(&block) = blocks.get(top) {
            pending.push((block, None, block.name.as_str()));
        }
    } else {
        pending.extend(
            package
                .members
                .iter()
                .rev()
                .filter_map(|member| match member {
                    PackageMember::Block(block) => Some((block, None, block.name.as_str())),
                    PackageMember::Function(_) => None,
                }),
        );
    }
    let mut visited = HashSet::new();
    let mut paths: Vec<(Option<usize>, &str)> = Vec::new();
    while let Some((block, parent, segment)) = pending.pop() {
        if !visited.insert(block.name.as_str()) {
            continue;
        }
        let path_index = paths.len();
        paths.push((parent, segment));
        for instance in &block.instantiations {
            if matches!(instance.kind, InstantiationKind::OpaqueExternBlock { .. }) {
                let mut components = vec![instance.name.as_str()];
                let mut ancestor = Some(path_index);
                while let Some(index) = ancestor {
                    let (parent, segment) = paths[index];
                    components.push(segment);
                    ancestor = parent;
                }
                let path = components
                    .into_iter()
                    .rev()
                    .map(|segment| qualified("", segment))
                    .collect::<Vec<_>>()
                    .join(".");
                return Err(format!(
                    "opaque external block instance '{path}' of module '{}' has no behavioral model",
                    instance.block
                ));
            }
        }
        pending.extend(block.instantiations.iter().rev().filter_map(|instance| {
            let child = blocks.get(instance.referenced_block()?)?;
            Some((*child, Some(path_index), instance.name.as_str()))
        }));
    }
    Ok(())
}

/// Flattens one block hierarchy, expanding only the calls needed to resolve
/// false cycles and retaining the remaining function dependencies.
/// Registers from a child instance acquire an instance-prefixed name, as do
/// assertion and coverage labels that collide in the parent. External block
/// instances use their behavioral model.
pub fn flatten_block_hierarchy(package: &ir::Package, top: &str) -> Result<ir::Package, String> {
    let hierarchy = collect_block_hierarchy(package, top)?;
    // Instance substitution sorts whole nodes. Expose independent fields
    // before a feedback edge can turn into a cycle in the flattened graph.
    let mut hierarchy = eliminate_false_block_cycles(hierarchy)?;
    inline_all_blocks_in_package(&mut hierarchy)?;
    Ok(hierarchy)
}

/// Build a flat transition using the evaluator's hierarchy and scheduling
/// rules, retaining the original function dependencies for proof callers.
pub fn flatten_block_for_evaluation(
    package: &ir::Package,
    top: &str,
) -> Result<ir::Package, String> {
    evaluation::prepare_flat_package(package, top)
}

/// Extracts one block hierarchy and its function dependencies without inlining.
/// This lets consumers of standard XLS IR exclude unrelated PIR declarations.
pub fn extract_modeled_block_hierarchy(
    package: &ir::Package,
    top: &str,
) -> Result<ir::Package, String> {
    let hierarchy = collect_block_hierarchy(package, top)?;
    crate::ir_verify::verify_package(&hierarchy).map_err(|e| e.to_string())?;
    Ok(hierarchy)
}

/// Collect reachable definitions before assigning package-wide IDs and
/// verifying.
pub(crate) fn collect_block_hierarchy(
    package: &ir::Package,
    top: &str,
) -> Result<ir::Package, String> {
    reject_reachable_opaque_extern_blocks(package, Some(top))?;
    if package.get_block(top).is_none() {
        return Err(format!("block '{top}' not found"));
    }
    let members: HashMap<_, _> = package
        .members
        .iter()
        .map(|member| (member_key(member), member))
        .collect();
    let mut reachable = HashSet::new();
    let mut pending = vec![(top, MemberType::Block)];
    while let Some(key) = pending.pop() {
        if !reachable.insert(key.clone()) {
            continue;
        }
        let member = members
            .get(&key)
            .ok_or_else(|| format!("missing block hierarchy dependency '{}'", key.0))?;
        if let PackageMember::Block(block) = member {
            for instance in &block.instantiations {
                let child = instance.referenced_block().ok_or_else(|| {
                    let paths = evaluation::paths_from(package, top);
                    let path = qualified(&paths[block.name.as_str()], &instance.name);
                    format!(
                        "unsupported extern instance '{path}' in block '{}'",
                        block.name
                    )
                })?;
                pending.push((child, MemberType::Block));
            }
        }
        pending
            .extend(callees_in_node_order(member.graph()).map(|name| (name, MemberType::Function)));
    }
    Ok(ir::Package {
        name: package.name.clone(),
        file_table: package.file_table.clone(),
        members: package
            .members
            .iter()
            .filter(|member| reachable.contains(&member_key(member)))
            .cloned()
            .collect(),
        top: Some((top.to_owned(), MemberType::Block)),
    })
}

/// Inlines block instantiations, substituting the behavioral model for each
/// external block. Only the top block remains after inlining.
pub fn inline_all_blocks_in_package(pkg: &mut ir::Package) -> Result<(), String> {
    inline_all_blocks_with_scheduling(pkg, HierarchySchedule::WholeValues)
}

/// Chooses the dependencies retained when connecting instance boundaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HierarchySchedule {
    /// Preserve eager evaluation of every operand of the original graph.
    WholeValues,
    /// Allow independent tuple fields to be scheduled separately.
    TupleFields,
}

/// Flattens block instances with the specified scheduling semantics.
pub fn inline_all_blocks_with_scheduling(
    pkg: &mut ir::Package,
    schedule: HierarchySchedule,
) -> Result<(), String> {
    let schedule: fn(&mut Block, usize) -> Result<(), String> = match schedule {
        HierarchySchedule::WholeValues => |block, _| block.compact_and_toposort(),
        HierarchySchedule::TupleFields => |block, mut max_text_id| {
            schedule_with_tuple_fields(block, Block::compact_and_toposort, || {
                allocate_node_id(&mut max_text_id)
            })
        },
    };
    inline_and_schedule_blocks(pkg, schedule)
}

/// Restore operand order after substituting a block's instances. The second
/// argument is the largest text ID already in use across the package.
type ScheduleBlock<'a> = &'a mut dyn FnMut(&mut Block, usize) -> Result<(), String>;

/// Share hierarchy substitution with passes that provide their own scheduler.
pub(crate) fn inline_and_schedule_blocks(
    pkg: &mut ir::Package,
    mut schedule: impl FnMut(&mut Block, usize) -> Result<(), String>,
) -> Result<(), String> {
    reject_reachable_opaque_extern_blocks(pkg, pkg.get_top_block().map(|top| top.name.as_str()))?;
    if let Some(top) = pkg.get_top_block() {
        let blocks = index_blocks(pkg);
        let mut selected = HashSet::new();
        let mut pending = vec![top.name.clone()];
        while let Some(name) = pending.pop() {
            if selected.insert(name.clone())
                && let Some(block) = blocks.get(name.as_str())
            {
                block.reject_inouts("block inlining")?;
                pending.extend(
                    block
                        .instantiations
                        .iter()
                        .filter_map(|instance| instance.referenced_block().map(str::to_owned)),
                );
            }
        }
        pkg.members.retain(
            |member| !matches!(member, PackageMember::Block(b) if !selected.contains(&b.name)),
        );
    } else {
        // Without a selected block the inliner processes every block before
        // pruning. Check their pins before mutating any of them.
        for member in &pkg.members {
            if let PackageMember::Block(block) = member {
                block.reject_inouts("block inlining")?;
            }
        }
    }
    // Substitution replaces the block at its original index. Keep this
    // index valid until the final pruning step, even for repeated passes.
    let indices: HashMap<_, _> = pkg
        .members
        .iter()
        .enumerate()
        .filter_map(|(i, member)| match member {
            PackageMember::Block(block) => Some((block.name.clone(), i)),
            PackageMember::Function(_) => None,
        })
        .collect();
    let mut last_id = package_max_emitted_node_id(pkg);
    loop {
        let mut progress = false;
        let mut pending = false;
        for index in 0..pkg.members.len() {
            let PackageMember::Block(block) = &pkg.members[index] else {
                continue;
            };
            if block.instantiations.is_empty() {
                continue;
            }
            // A verified package already lists callees first. Allow callers
            // that have assembled the members in a different order as well.
            let lookup = |name: &str| match &pkg.members[*indices.get(name)?] {
                PackageMember::Block(b) => Some(b),
                PackageMember::Function(_) => unreachable!("indexed block"),
            };
            let Some(flat) =
                inline_block_instantiations(block, lookup, &mut last_id, &mut schedule)?
            else {
                pending = true;
                continue;
            };
            pkg.members[index] = PackageMember::Block(flat);
            progress = true;
        }
        if !pending {
            break;
        }
        if !progress {
            return Err(
                "block_inline: could not inline remaining instantiations (cycle?)".to_string(),
            );
        }
    }
    prune_to_single_top_block(pkg)?;
    Ok(())
}

/// Return logical registers for a verified hierarchy from
/// [`extract_modeled_block_hierarchy`] without copying or scheduling nodes.
/// The order matches block evaluation and inlining, with local declarations
/// followed by child instances in preorder. Names use `instance__register`
/// and avoid collisions in each declaration scope. Bind physical state by
/// slot since inlining debug labels can introduce additional name conflicts.
pub fn hierarchy_registers(package: &ir::Package) -> Result<Vec<Register>, String> {
    let top = package.get_top_block().ok_or("missing top block")?;
    // Reuse each child layout until its last reference. On a deep chain this
    // avoids retaining every intermediate copy of every descendant path.
    let mut uses = HashMap::<&str, usize>::new();
    for member in &package.members {
        if let PackageMember::Block(block) = member {
            for instance in &block.instantiations {
                let name = instance
                    .referenced_block()
                    .ok_or_else(|| format!("missing model for instance '{}'", instance.name))?;
                *uses.entry(name).or_default() += 1;
            }
        }
    }
    let mut layouts = HashMap::<&str, Vec<Register>>::new();
    for member in &package.members {
        let PackageMember::Block(block) = member else {
            continue;
        };
        let mut registers = block.registers.clone();
        if !block.instantiations.is_empty() {
            let mut names = fixed_names(block);
            for instance in &block.instantiations {
                let name = instance.referenced_block().expect("checked model");
                let child = layouts.get(name).ok_or_else(|| {
                    format!("missing register layout for instance '{}'", instance.name)
                })?;
                for reg in child {
                    registers.push(instance_register(&instance.name, reg, &mut names));
                }
                let left = uses.get_mut(name).expect("counted instance");
                *left -= 1;
                if *left == 0 {
                    layouts.remove(name);
                }
            }
        }
        layouts.insert(&block.name, registers);
    }
    layouts
        .remove(top.name.as_str())
        .ok_or_else(|| "missing top register layout".into())
}

/// Scope an instance register, resolving collisions with names already in use.
fn instance_register(
    instance: &str,
    reg: &Register,
    names: &mut HashMap<String, usize>,
) -> Register {
    Register {
        name: uniquify_name(&format!("{instance}__{}", reg.name), names),
        ty: reg.ty.clone(),
        reset_value: reg.reset_value.clone(),
    }
}

/// Collects names that inlined registers and debug labels must avoid. Stock
/// XLS's flat-layout emitter declares registers before reserving labels.
fn fixed_names(block: &Block) -> HashMap<String, usize> {
    let ports = block
        .input_ports()
        .chain(block.output_ports())
        .chain(block.inout_ports())
        .filter(|&port| block.port_type(port).bit_count() != 0)
        .map(|port| block.port_name(port));
    let labels = block.nodes.iter().filter_map(|node| match &node.payload {
        NodePayload::Assert { label, .. } | NodePayload::Cover { label, .. } => {
            Some(label.as_str())
        }
        _ => None,
    });
    block
        .clock_port_name()
        .into_iter()
        .chain(ports)
        .chain(block.instantiations.iter().map(|inst| inst.name.as_str()))
        .chain(block.registers.iter().map(|reg| reg.name.as_str()))
        .chain(labels)
        .map(|name| (name.to_owned(), 1))
        .collect()
}

/// Expand a layer of leaf instances together. Index the original wiring
/// once and defer compaction until every connection has been replaced.
fn inline_block_instantiations<'a>(
    caller: &Block,
    lookup: impl Fn(&str) -> Option<&'a Block>,
    last_id: &mut usize,
    schedule: ScheduleBlock<'_>,
) -> Result<Option<Block>, String> {
    for inst in &caller.instantiations {
        let model = inst.referenced_block().ok_or_else(|| {
            format!(
                "block_inline: cannot inline foreign-function instantiation '{}' of '{}'",
                inst.name, inst.block
            )
        })?;
        let callee = lookup(model).ok_or_else(|| {
            format!(
                "block_inline: instantiation '{}' references missing block '{}'",
                inst.name, inst.block
            )
        })?;
        if !callee.instantiations.is_empty() {
            // Process this definition once all its children are flat.
            return Ok(None);
        }
    }
    let bindings = instance_bindings(caller, &lookup)?;
    let mut block = caller.clone();
    let mut names = fixed_names(caller);
    let mut used_node_names: HashMap<_, _> = block
        .nodes
        .iter()
        .filter_map(|n| n.name.clone().map(|name| (name, 1)))
        .collect();
    let mut aliases = Vec::new();
    let mut resets = Vec::new();
    for (inst, wires) in std::mem::take(&mut block.instantiations)
        .into_iter()
        .zip(bindings)
    {
        let callee = lookup(&inst.block).expect("checked child definition");
        if !callee.registers.is_empty() && block.clock_port_name().is_none() {
            return Err(format!(
                "block_inline: instantiation '{}' has registers but the parent has no clock port",
                inst.name
            ));
        }
        if let Some(child_reset) = &callee.reset {
            let port = wires.input_for_port(callee, child_reset.port)?;
            resets.push((child_reset, port, inst.name.clone()));
        }
        let base = inline_instance_into_block(
            &mut block,
            callee,
            &wires,
            0,
            &inst.name,
            &mut names,
            &mut || allocate_node_id(last_id),
        )?;
        // Flat PIR keeps meaningful source names, with no instance metadata.
        for (node, original) in block.nodes[base + 1..].iter_mut().zip(&callee.nodes[1..]) {
            if !matches!(
                original.payload,
                NodePayload::InputPort { .. } | NodePayload::OutputPort { .. }
            ) {
                reserve_debug_label(&mut node.payload, &inst.name, &mut names);
                node.name = original
                    .name
                    .as_ref()
                    .map(|n| uniquify_name(&format!("{}__{n}", inst.name), &mut used_node_names));
            }
        }
        aliases.extend(callee.input_ports().map(|port| NodeRef {
            index: base + port.index,
        }));
        aliases.extend(wires.outputs);
    }
    let sources = bypass_port_identities(&mut block, &aliases)?;
    // One sibling can pass a top-level reset straight through to another.
    let mut reset = block.reset.take();
    for (child, port, name) in resets {
        let input = sources[port.index].unwrap_or(port);
        merge_inlined_reset(&block, &mut reset, child, input, &name)?;
    }
    block.reset = reset;
    schedule(&mut block, *last_id).map_err(|e| format!("block_inline: compaction failed: {e}"))?;
    // A custom scheduler can allocate more nodes, e.g. field projections.
    *last_id = (*last_id).max(max_node_text_id(&block.nodes));
    Ok(Some(block))
}

/// Redirect only the identities introduced at instance boundaries. A
/// pass-through port can feed another input, even on the same instance.
/// Compress each chain before rewriting all users in one graph walk.
fn bypass_port_identities(
    block: &mut Block,
    aliases: &[NodeRef],
) -> Result<Vec<Option<NodeRef>>, String> {
    let mut sources = vec![None; block.nodes.len()];
    if aliases.is_empty() {
        return Ok(sources);
    }
    for &alias in aliases {
        let NodePayload::Unop(Unop::Identity, source) = block.get_node(alias).payload else {
            unreachable!("inlined port identity")
        };
        sources[alias.index] = Some(source);
    }
    let mut path = Vec::new();
    for &alias in aliases {
        let mut node = alias;
        while let Some(next) = sources[node.index].take() {
            path.push(node);
            node = next;
        }
        if path.contains(&node) {
            return Err("block_inline: cycle through pass-through ports".to_string());
        }
        for port in path.drain(..) {
            sources[port.index] = Some(node);
        }
    }
    for (index, node) in block.nodes.iter_mut().enumerate() {
        if sources[index].is_some() {
            node.payload = NodePayload::Nil;
        } else {
            node.payload =
                remap_payload_with(&node.payload, |(_, r)| sources[r.index].unwrap_or(r));
        }
    }
    Ok(sources)
}

/// Copy a child's registers and any validity rules that still refer to
/// observation boundaries after the child's ports disappear.
fn append_instance_registers(
    caller: &mut Block,
    callee: &Block,
    inst_name: &str,
    names: &mut HashMap<String, usize>,
) -> Result<HashMap<String, String>, String> {
    let mut register_name_map: HashMap<String, String> = HashMap::new();
    for reg in callee.registers.iter() {
        let scoped = instance_register(inst_name, reg, names);
        register_name_map.insert(reg.name.clone(), scoped.name.clone());
        caller.registers.push(scoped);
    }
    // Child ports cease to be observation boundaries. Only register pairs
    // still name resources in the flattened block.
    for rule in &callee.validity {
        if rule.data.kind != SignalKind::Register || rule.guard.kind != SignalKind::Register {
            continue;
        }
        let mut rule = rule.clone();
        for path in [&mut rule.data, &mut rule.guard] {
            path.name = register_name_map
                .get(&path.name)
                .ok_or_else(|| format!("block_inline: unknown validity register '{}'", path.name))?
                .clone();
        }
        caller.validity.push(rule);
    }
    Ok(register_name_map)
}

/// Copy an instance into the caller, returning the base for mapping its
/// non-sentinel node references. The parent may itself be a copied instance.
/// Data connections become identities for observers. The two unit-valued
/// sinks keep their ordinary users. Callers decide when to schedule and
/// whether to keep the identities.
fn inline_instance_into_block(
    caller: &mut Block,
    callee: &Block,
    wires: &InstanceBindings,
    parent_base: usize,
    name: &str,
    names: &mut HashMap<String, usize>,
    fresh_id: &mut impl FnMut() -> usize,
) -> Result<usize, String> {
    let base = caller.nodes.len() - 1;
    let mapped = |n: NodeRef| NodeRef {
        index: base + n.index,
    };
    let parent = |n: NodeRef| NodeRef {
        index: parent_base + n.index,
    };
    let registers = append_instance_registers(caller, callee, name, names)?;
    for node in callee.nodes.iter().skip(1) {
        let payload = remap_payload_with(&node.payload, |(_, operand)| mapped(operand));
        caller.nodes.push(ir::Node {
            text_id: fresh_id(),
            name: None,
            ty: node.ty.clone(),
            payload: rewrite_register_payload(payload, &registers),
            pos: node.pos.clone(),
        });
    }
    for (port, &input) in callee.input_ports().zip(&wires.inputs) {
        caller
            .get_node_mut(mapped(port))
            .replace_payload(NodePayload::Unop(Unop::Identity, parent(input)));
    }
    for &node in &wires.input_nodes {
        caller
            .get_node_mut(parent(node))
            .replace_payload(NodePayload::Tuple(Vec::new()));
    }
    for (port, &output) in callee.output_ports().zip(&wires.outputs) {
        let source = mapped(callee.output_value(port));
        caller
            .get_node_mut(parent(output))
            .replace_payload(NodePayload::Unop(Unop::Identity, source));
        caller
            .get_node_mut(mapped(port))
            .replace_payload(NodePayload::Tuple(Vec::new()));
    }
    Ok(base)
}

/// Carries a child's one reset domain into the parent without changing wiring.
fn merge_inlined_reset(
    caller: &Block,
    reset: &mut Option<ir::BlockReset>,
    child_reset: &ir::BlockReset,
    port: NodeRef,
    instance: &str,
) -> Result<(), String> {
    if !caller
        .nodes
        .get(port.index)
        .is_some_and(|node| matches!(node.payload, NodePayload::InputPort { .. }))
    {
        return Err(format!(
            "block_inline: instantiation '{instance}' reset must connect directly to a parent input port"
        ));
    }
    let mapped = ir::BlockReset {
        port,
        asynchronous: child_reset.asynchronous,
        active_low: child_reset.active_low,
    };
    if reset
        .as_ref()
        .is_some_and(|parent_reset| parent_reset != &mapped)
    {
        return Err(format!(
            "block_inline: instantiation '{instance}' has an incompatible reset port, polarity, or timing"
        ));
    }
    *reset = Some(mapped);
    Ok(())
}

fn rewrite_register_payload(
    payload: NodePayload,
    reg_map: &HashMap<String, String>,
) -> NodePayload {
    match payload {
        NodePayload::RegisterRead { register } => NodePayload::RegisterRead {
            register: reg_map.get(&register).cloned().unwrap_or(register),
        },
        NodePayload::RegisterWrite {
            arg,
            register,
            load_enable,
            reset,
        } => NodePayload::RegisterWrite {
            arg,
            register: reg_map.get(&register).cloned().unwrap_or(register),
            load_enable,
            reset,
        },
        _ => payload,
    }
}

/// Preserve source labels when possible and disambiguate sibling copies
/// in a flat package, where there is no separate instance-path metadata.
fn reserve_debug_label(
    payload: &mut NodePayload,
    instance: &str,
    names: &mut HashMap<String, usize>,
) {
    if let NodePayload::Assert { label, .. } | NodePayload::Cover { label, .. } = payload
        && !label.is_empty()
    {
        if names.contains_key(label) {
            *label = uniquify_name(&format!("{instance}__{label}"), names);
        } else {
            names.insert(label.clone(), 1);
        }
    }
}

/// Reserves a name, appending a numerical suffix when the base is occupied.
pub(crate) fn uniquify_name(base: &str, used: &mut HashMap<String, usize>) -> String {
    if !used.contains_key(base) {
        used.insert(base.to_string(), 1);
        return base.to_string();
    }
    let mut counter = *used.get(base).unwrap_or(&1);
    loop {
        let candidate = format!("{}__{}", base, counter);
        if !used.contains_key(&candidate) {
            used.insert(base.to_string(), counter + 1);
            used.insert(candidate.clone(), 1);
            return candidate;
        }
        counter += 1;
    }
}

fn prune_to_single_top_block(pkg: &mut ir::Package) -> Result<(), String> {
    let top_name = match &pkg.top {
        Some((name, MemberType::Block)) => name.clone(),
        Some((_name, MemberType::Function)) => {
            return Err("block_inline: package top is a function".to_string());
        }
        None => {
            let first = pkg.members.iter().find_map(|m| match m {
                PackageMember::Block(block) => Some(block.name.clone()),
                _ => None,
            });
            first.ok_or_else(|| "block_inline: no block members to keep".to_string())?
        }
    };
    pkg.members.retain(|m| match m {
        PackageMember::Block(block) => block.name == top_name,
        PackageMember::Function(_) => true,
    });
    pkg.top = Some((top_name, MemberType::Block));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir_parser::Parser;

    #[test]
    fn inlining_with_a_function_top_rejects_declaration_only_pins_before_pruning() {
        let source = r#"package pads
top fn main(x: bits[1] id=1) -> bits[1] {
  ret result: bits[1] = identity(x, id=2)
}
block ordinary() {}
block cell(pad: bits[1]) {
  ext_inout_net isolated(bits[1])
  pad: () = ext_inout_port(name=pad, net=isolated, id=3)
}
"#;
        let mut package = Parser::new(source).parse_and_validate_package().unwrap();
        let before = package.to_string();
        let error = inline_all_blocks_in_package(&mut package).unwrap_err();
        assert!(error.contains("ext_inout_net 'isolated'"), "{error}");
        assert_eq!(package.to_string(), before);
    }

    fn parse_pkg(text: &str) -> ir::Package {
        let mut parser = Parser::new(text);
        parser
            .parse_and_validate_package()
            .expect("parse package should succeed")
    }

    fn assert_no_instantiation_nodes(f: &Block) {
        for node in f.nodes.iter() {
            match node.payload {
                NodePayload::InstantiationInput { .. }
                | NodePayload::InstantiationOutput { .. } => {
                    panic!("unexpected instantiation node: {:?}", node.payload);
                }
                _ => {}
            }
        }
    }

    #[test]
    fn inlining_child_instances_keeps_debug_labels_unique_in_the_parent() {
        let package = parse_pkg(
            r#"package checks
block child(clk: clock, value: bits[1]) {
  reg q(bits[1])
  value: bits[1] = input_port(name=value, id=1)
  start_token: token = after_all(id=2)
  a: token = assert(start_token, value, message="child", label="valid_value", id=3)
  b: token = assert(a, value, message="child", label="input_value", id=4)
  c: token = assert(b, value, message="unnamed", id=5)
  event: () = cover(value, label="observed", id=6)
  read_q: bits[1] = register_read(register=q, id=13)
  write_q: () = register_write(value, register=q, id=14)
  d: token = assert(c, read_q, message="child", label="held", id=15)
}

top block parent(clk: clock, input_value: bits[1]) {
  reg held(bits[1])
  instantiation first(block=child, kind=block)
  instantiation second(block=child, kind=block)
  input_value: bits[1] = input_port(name=input_value, id=7)
  first_input: () = instantiation_input(input_value, instantiation=first, port_name=value, id=8)
  second_input: () = instantiation_input(input_value, instantiation=second, port_name=value, id=9)
  start: token = after_all(id=10)
  a: token = assert(start, input_value, message="parent", label="observed", id=11)
  event: () = cover(input_value, label="second__valid_value", id=12)
  held_value: bits[1] = register_read(register=held, id=16)
  store: () = register_write(input_value, register=held, id=17)
  b: token = assert(a, held_value, message="parent", label="first__q", id=18)
}
"#,
        );
        let flattened = flatten_block_hierarchy(&package, "parent").unwrap();
        let block = flattened.get_top_block().unwrap();
        assert_eq!(
            block
                .registers
                .iter()
                .map(|r| r.name.as_str())
                .collect::<Vec<_>>(),
            ["held", "first__q__1", "second__q"]
        );
        let mut labels = block
            .nodes
            .iter()
            .filter_map(|node| match &node.payload {
                NodePayload::Assert { label, message, .. } => {
                    Some((message.as_str(), label.as_str()))
                }
                NodePayload::Cover { label, .. } => Some(("cover", label.as_str())),
                _ => None,
            })
            .collect::<Vec<_>>();
        labels.sort_unstable();
        assert_eq!(
            labels,
            [
                ("child", "first__held"),
                ("child", "first__input_value"),
                ("child", "second__held"),
                ("child", "second__input_value"),
                ("child", "second__valid_value__1"),
                ("child", "valid_value"),
                ("cover", "first__observed"),
                ("cover", "second__observed"),
                ("cover", "second__valid_value"),
                ("parent", "first__q"),
                ("parent", "observed"),
                ("unnamed", ""),
                ("unnamed", ""),
            ]
        );
    }

    #[test]
    fn inlining_preserves_unit_users_of_output_sinks() {
        let mut package = parse_pkg(
            r#"package output_users

block leaf(x: bits[8], out: bits[8], unit: (())) {
  x: bits[8] = input_port(name=x, id=1)
  out: () = output_port(x, name=out, id=2)
  value: (()) = tuple(out, id=3)
  unit: () = output_port(value, name=unit, id=4)
}

top block caller(x: bits[8], out: bits[8], unit: (())) {
  instantiation child(block=leaf, kind=block)
  x: bits[8] = input_port(name=x, id=11)
  data: bits[8] = instantiation_output(instantiation=child, port_name=out, id=12)
  aggregate: (()) = instantiation_output(instantiation=child, port_name=unit, id=13)
  write: () = instantiation_input(x, instantiation=child, port_name=x, id=14)
  out: () = output_port(data, name=out, id=15)
  unit: () = output_port(aggregate, name=unit, id=16)
}
"#,
        );
        inline_all_blocks_in_package(&mut package).unwrap();
        crate::ir_verify::verify_package(&package).unwrap();
        let function =
            crate::block2fn::combinational_block_to_fn(package.get_top_block().unwrap()).unwrap();
        let argument = crate::IrValue::make_ubits(8, 42).unwrap();
        let crate::ir_eval::FnEvalResult::Success(result) =
            crate::ir_eval::eval_fn(&function, &[argument.clone()])
        else {
            panic!("inlined block evaluation failed")
        };
        assert_eq!(
            result.value,
            crate::IrValue::make_tuple(&[
                argument,
                crate::IrValue::make_tuple(&[crate::IrValue::make_tuple(&[])])
            ])
        );
    }

    #[test]
    fn inlining_preserves_unit_users_of_instantiation_input_sinks() {
        let mut package = parse_pkg(
            r#"package unit_connections

block child(x: bits[1], y: bits[1]) {
  x: bits[1] = input_port(name=x, id=1)
  y: () = output_port(x, name=y, id=2)
}

top block parent(x: bits[1], z: ((), bits[1])) {
  instantiation u(block=child, kind=block)
  x: bits[1] = input_port(name=x, id=3)
  connect: () = instantiation_input(x, instantiation=u, port_name=x, id=4)
  result: bits[1] = instantiation_output(instantiation=u, port_name=y, id=5)
  pair: ((), bits[1]) = tuple(connect, result, id=6)
  z: () = output_port(pair, name=z, id=7)
}
"#,
        );
        inline_all_blocks_in_package(&mut package).unwrap();
        crate::ir_verify::verify_package(&package).unwrap();
        let function =
            crate::block2fn::combinational_block_to_fn(package.get_top_block().unwrap()).unwrap();
        let argument = crate::IrValue::make_ubits(1, 1).unwrap();
        let crate::ir_eval::FnEvalResult::Success(result) =
            crate::ir_eval::eval_fn(&function, &[argument.clone()])
        else {
            panic!("inlined block evaluation failed")
        };
        assert_eq!(
            result.value,
            crate::IrValue::make_tuple(&[crate::IrValue::make_tuple(&[]), argument])
        );
    }

    #[test]
    fn inlining_retains_function_callees_and_avoids_their_node_ids() {
        let mut package = parse_pkg(
            r#"package calls

fn invert(x: bits[1] id=15) -> bits[1] {
  ret result: bits[1] = not(x, id=16)
}

block leaf(x: bits[1], y: bits[1]) {
  x: bits[1] = input_port(name=x, id=1)
  value: bits[1] = invoke(x, to_apply=invert, id=2)
  y: () = output_port(value, name=y, id=3)
}

top block parent(x: bits[1], y: bits[1]) {
  instantiation child(block=leaf, kind=block)
  x: bits[1] = input_port(name=x, id=11)
  value: bits[1] = instantiation_output(instantiation=child, port_name=y, id=12)
  write: () = instantiation_input(x, instantiation=child, port_name=x, id=13)
  y: () = output_port(value, name=y, id=14)
}
"#,
        );
        inline_all_blocks_in_package(&mut package).unwrap();
        crate::ir_verify::verify_package(&package).unwrap();
        assert!(package.get_fn("invert").is_some());
        assert!(package.get_block("leaf").is_none());
        assert_eq!(package.members.len(), 2);
        let function =
            crate::block2fn::combinational_block_to_fn(package.get_top_block().unwrap()).unwrap();
        let crate::ir_eval::FnEvalResult::Success(result) = crate::ir_eval::eval_fn_in_package(
            &package,
            &function,
            &[crate::IrValue::make_ubits(1, 0).unwrap()],
        ) else {
            panic!("inlined call evaluation failed")
        };
        assert_eq!(result.value, crate::IrValue::make_ubits(1, 1).unwrap());
    }

    const RESET_HIERARCHY: &str = r#"package reset_hierarchy

block leaf(clk: clock, rst: bits[1], data: bits[8], result: bits[8]) {
  #![reset(port="rst", asynchronous=true, active_low=true)]
  reg state(bits[8], reset_value=7)
  rst: bits[1] = input_port(name=rst, id=1)
  data: bits[8] = input_port(name=data, id=2)
  current: bits[8] = register_read(register=state, id=3)
  write: () = register_write(data, register=state, reset=rst, id=4)
  result: () = output_port(current, name=result, id=5)
}

top block caller(clk: clock, reset_n: bits[1], other: bits[1], data: bits[8], result: bits[8]) {
  instantiation child(block=leaf, kind=block)
  reset_n: bits[1] = input_port(name=reset_n, id=11)
  other: bits[1] = input_port(name=other, id=12)
  data: bits[8] = input_port(name=data, id=13)
  reset_write: () = instantiation_input(reset_n, instantiation=child, port_name=rst, id=14)
  data_write: () = instantiation_input(data, instantiation=child, port_name=data, id=15)
  value: bits[8] = instantiation_output(instantiation=child, port_name=result, id=16)
  result: () = output_port(value, name=result, id=17)
}
"#;

    #[test]
    fn inlining_maps_child_reset_to_parent_input_and_preserves_behavior() {
        let mut package = parse_pkg(RESET_HIERARCHY);
        assert!(package.get_top_block().unwrap().reset.is_none());
        inline_all_blocks_in_package(&mut package).unwrap();
        crate::ir_verify::verify_package(&package).unwrap();
        let block = package.get_top_block().unwrap();
        assert_eq!(
            block.reset,
            Some(ir::BlockReset {
                port: block.get_input_port("reset_n").unwrap(),
                asynchronous: true,
                active_low: true,
            })
        );
        assert_eq!(block.clock_port_name(), Some("clk"));
        assert_eq!(
            block.registers[0].reset_value,
            Some(crate::IrValue::make_ubits(8, 7).unwrap())
        );
    }

    #[test]
    fn inlining_rejects_incompatible_reset_domains_and_derived_reset_ports() {
        for (name, asynchronous, active_low) in [
            ("other", true, true),
            ("reset_n", false, true),
            ("reset_n", true, false),
        ] {
            let mut package = parse_pkg(RESET_HIERARCHY);
            let PackageMember::Block(block) = package.members.last_mut().unwrap() else {
                unreachable!()
            };
            block.reset = Some(ir::BlockReset {
                port: block.get_input_port(name).unwrap(),
                asynchronous,
                active_low,
            });
            crate::ir_verify::verify_package(&package).unwrap();
            assert_eq!(
                inline_all_blocks_in_package(&mut package).unwrap_err(),
                "block_inline: instantiation 'child' has an incompatible reset port, polarity, or timing"
            );
        }
        let derived = RESET_HIERARCHY.replace(
            "  reset_write: () = instantiation_input(reset_n,",
            "  inverted: bits[1] = not(reset_n, id=18)\n  reset_write: () = instantiation_input(inverted,",
        );
        let mut package = parse_pkg(&derived);
        assert_eq!(
            inline_all_blocks_in_package(&mut package).unwrap_err(),
            "block_inline: instantiation 'child' reset must connect directly to a parent input port"
        );
    }

    fn output_node_ref(block: &Block, name: &str) -> NodeRef {
        block.output_value(block.get_output_port(name).expect("output port"))
    }

    fn assert_inverted_input(block: &Block, output: &str, input: &str) {
        let node = block.get_node(output_node_ref(block, output));
        assert_eq!(
            node.payload,
            NodePayload::Unop(ir::Unop::Not, block.get_input_port(input).unwrap())
        );
    }

    #[test]
    fn inline_no_instantiations_is_noop() {
        let pkg_text = r#"package test

top block top(a: bits[1], y: bits[1]) {
  a: bits[1] = input_port(name=a, id=1)
  y: () = output_port(a, name=y, id=2)
}
"#;
        let mut pkg = parse_pkg(pkg_text);
        inline_all_blocks_in_package(&mut pkg).expect("inline should succeed");
        assert_eq!(
            pkg.members.len(),
            1,
            "expected a single block after inlining"
        );
        let block = pkg.get_block("top").unwrap();
        assert!(block.instantiations.is_empty());
        assert_no_instantiation_nodes(block);
        assert_eq!(
            output_node_ref(block, "y"),
            block.get_input_port("a").unwrap()
        );
    }

    #[test]
    fn inline_single_instantiation() {
        let pkg_text = r#"package test

block leaf(a: bits[1], y: bits[1]) {
  a: bits[1] = input_port(name=a, id=1)
  not.2: bits[1] = not(a, id=2)
  y: () = output_port(not.2, name=y, id=3)
}

top block top(a: bits[1], y: bits[1]) {
  instantiation u0(block=leaf, kind=block)
  a: bits[1] = input_port(name=a, id=11)
  instantiation_output.12: bits[1] = instantiation_output(instantiation=u0, port_name=y, id=12)
  instantiation_input.13: () = instantiation_input(a, instantiation=u0, port_name=a, id=13)
  y: () = output_port(instantiation_output.12, name=y, id=14)
}
"#;
        let mut pkg = parse_pkg(pkg_text);
        inline_all_blocks_in_package(&mut pkg).expect("inline should succeed");
        assert_eq!(
            pkg.members.len(),
            1,
            "expected a single block after inlining"
        );
        let block = pkg.get_block("top").unwrap();
        assert!(block.instantiations.is_empty());
        assert_no_instantiation_nodes(block);
        assert_inverted_input(block, "y", "a");
    }

    #[test]
    fn inline_double_instantiation() {
        let pkg_text = r#"package test

block leaf(a: bits[1], y: bits[1]) {
  a: bits[1] = input_port(name=a, id=1)
  not.2: bits[1] = not(a, id=2)
  y: () = output_port(not.2, name=y, id=3)
}

top block top(a: bits[1], y0: bits[1], y1: bits[1]) {
  instantiation u0(block=leaf, kind=block)
  instantiation u1(block=leaf, kind=block)
  a: bits[1] = input_port(name=a, id=11)
  instantiation_output.12: bits[1] = instantiation_output(instantiation=u0, port_name=y, id=12)
  instantiation_output.13: bits[1] = instantiation_output(instantiation=u1, port_name=y, id=13)
  instantiation_input.14: () = instantiation_input(a, instantiation=u0, port_name=a, id=14)
  instantiation_input.15: () = instantiation_input(a, instantiation=u1, port_name=a, id=15)
  y0: () = output_port(instantiation_output.12, name=y0, id=16)
  y1: () = output_port(instantiation_output.13, name=y1, id=17)
}
"#;
        let mut pkg = parse_pkg(pkg_text);
        inline_all_blocks_in_package(&mut pkg).expect("inline should succeed");
        assert_eq!(
            pkg.members.len(),
            1,
            "expected a single block after inlining"
        );
        let block = pkg.get_block("top").unwrap();
        assert!(block.instantiations.is_empty());
        assert_no_instantiation_nodes(block);
        assert_inverted_input(block, "y0", "a");
        assert_inverted_input(block, "y1", "a");
    }

    #[test]
    fn inline_nested_instantiations() {
        let pkg_text = r#"package test

block leaf(a: bits[1], y: bits[1]) {
  a: bits[1] = input_port(name=a, id=1)
  not.2: bits[1] = not(a, id=2)
  y: () = output_port(not.2, name=y, id=3)
}

block mid(a: bits[1], y: bits[1]) {
  instantiation u0(block=leaf, kind=block)
  a: bits[1] = input_port(name=a, id=11)
  instantiation_output.12: bits[1] = instantiation_output(instantiation=u0, port_name=y, id=12)
  instantiation_input.13: () = instantiation_input(a, instantiation=u0, port_name=a, id=13)
  y: () = output_port(instantiation_output.12, name=y, id=14)
}

top block top(a: bits[1], y: bits[1]) {
  instantiation u0(block=mid, kind=block)
  a: bits[1] = input_port(name=a, id=21)
  instantiation_output.22: bits[1] = instantiation_output(instantiation=u0, port_name=y, id=22)
  instantiation_input.23: () = instantiation_input(a, instantiation=u0, port_name=a, id=23)
  y: () = output_port(instantiation_output.22, name=y, id=24)
}
"#;
        let mut pkg = parse_pkg(pkg_text);
        inline_all_blocks_in_package(&mut pkg).expect("inline should succeed");
        assert_eq!(
            pkg.members.len(),
            1,
            "expected a single block after inlining"
        );
        for member in pkg.members.iter() {
            let PackageMember::Block(block) = member else {
                continue;
            };
            assert!(block.instantiations.is_empty());
            assert_no_instantiation_nodes(block);
        }
        let block = pkg.get_block("top").unwrap();
        assert_inverted_input(block, "y", "a");
    }

    #[test]
    fn inline_block_with_register() {
        let pkg_text = r#"package test

block leaf(clk: clock, a: bits[1], y: bits[1]) {
  reg r(bits[1])
  a: bits[1] = input_port(name=a, id=1)
  r_q: bits[1] = register_read(register=r, id=2)
  and.3: bits[1] = and(a, r_q, id=3)
  r_d: () = register_write(and.3, register=r, id=4)
  y: () = output_port(and.3, name=y, id=5)
}

top block top(clk: clock, a: bits[1], y: bits[1]) {
  instantiation u0(block=leaf, kind=block)
  a: bits[1] = input_port(name=a, id=11)
  instantiation_output.12: bits[1] = instantiation_output(instantiation=u0, port_name=y, id=12)
  instantiation_input.13: () = instantiation_input(a, instantiation=u0, port_name=a, id=13)
  y: () = output_port(instantiation_output.12, name=y, id=14)
}
"#;
        let mut pkg = parse_pkg(pkg_text);
        inline_all_blocks_in_package(&mut pkg).expect("inline should succeed");
        let block = pkg.get_block("top").unwrap();
        assert!(block.instantiations.is_empty());
        assert_no_instantiation_nodes(block);
        assert!(
            block.registers.iter().any(|r| r.name == "u0__r"),
            "expected inlined register name"
        );
        let output = block.get_node(output_node_ref(block, "y"));
        let NodePayload::Nary(ir::NaryOp::And, args) = &output.payload else {
            panic!("expected and, got {output:?}");
        };
        assert_eq!(args.len(), 2);
        assert_eq!(args[0], block.get_input_port("a").unwrap());
        assert!(matches!(&block.get_node(args[1]).payload,
            NodePayload::RegisterRead { register } if register == "u0__r"));
    }

    #[test]
    fn inline_register_name_collision_is_uniquified() {
        let pkg_text = r#"package test

block leaf(clk: clock, a: bits[1], y: bits[1]) {
  reg r(bits[1])
  a: bits[1] = input_port(name=a, id=1)
  r_q: bits[1] = register_read(register=r, id=2)
  and.3: bits[1] = and(a, r_q, id=3)
  r_d: () = register_write(and.3, register=r, id=4)
  y: () = output_port(and.3, name=y, id=5)
}

top block top(clk: clock, a: bits[1], y: bits[1]) {
  reg u0__r(bits[1])
  instantiation u0(block=leaf, kind=block)
  a: bits[1] = input_port(name=a, id=11)
  instantiation_output.12: bits[1] = instantiation_output(instantiation=u0, port_name=y, id=12)
  instantiation_input.13: () = instantiation_input(a, instantiation=u0, port_name=a, id=13)
  y: () = output_port(instantiation_output.12, name=y, id=14)
  existing_q: bits[1] = register_read(register=u0__r, id=15)
  existing_d: () = register_write(a, register=u0__r, id=16)
}
"#;
        let mut pkg = parse_pkg(pkg_text);
        inline_all_blocks_in_package(&mut pkg).expect("inline should succeed");
        let block = pkg.get_block("top").unwrap();
        assert!(block.registers.iter().any(|r| r.name == "u0__r"));
        assert!(
            block
                .registers
                .iter()
                .any(|r| r.name.starts_with("u0__r__")),
            "expected uniquified inlined register name"
        );
    }
}
