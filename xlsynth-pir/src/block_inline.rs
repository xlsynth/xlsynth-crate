// SPDX-License-Identifier: Apache-2.0

//! Select and inline modeled block hierarchies for consumers of flat PIR.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::block_cycles::eliminate_false_block_cycles;
use crate::block_field_projections::{
    FeedbackBudget, schedule_with_helpers, schedule_with_tuple_fields,
};
use crate::ir::{
    self, Block, InstantiationKind, MemberType, NodePayload, NodeRef, PackageMember, Register,
};
use crate::ir_utils::{allocate_node_id, get_topological, remap_payload_with};
use crate::validity::SignalKind;

/// Blocks and functions occupy separate namespaces in a PIR package.
fn member_key(member: &PackageMember) -> (&str, MemberType) {
    match member {
        PackageMember::Block(block) => (&block.name, MemberType::Block),
        PackageMember::Function(function) => (&function.name, MemberType::Function),
    }
}

/// Rejects an opaque external instance reachable from the selected block, or
/// from any block if no top is given. Check before behavior-dependent work.
pub fn reject_reachable_opaque_extern_blocks(
    package: &ir::Package,
    top: Option<&str>,
) -> Result<(), String> {
    let blocks: HashMap<_, _> = package
        .members
        .iter()
        .filter_map(|member| match member {
            PackageMember::Block(block) => Some((block.name.as_str(), block)),
            PackageMember::Function(_) => None,
        })
        .collect();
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
                    .map(|segment| segment.replace('$', "$$").replace('.', "$d"))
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

/// Build a flat block for a transition that will be replayed in the evaluator.
/// Schedule after connecting each instance so individual fields can cross a
/// tuple port. Use the evaluator's rules for retaining eager function events.
pub fn flatten_block_for_evaluation(
    package: &ir::Package,
    top: &str,
) -> Result<ir::Package, String> {
    let mut hierarchy = extract_modeled_block_hierarchy(package, top)?;
    let mut copies = HashMap::from([(top.to_owned(), 1usize)]);
    for member in hierarchy.members.iter().rev() {
        if let PackageMember::Block(block) = member {
            let count = copies[&block.name];
            for child in block
                .instantiations
                .iter()
                .filter_map(|i| i.referenced_block())
            {
                let total = copies.entry(child.to_owned()).or_default();
                *total = total.saturating_add(count);
            }
        }
    }
    let mut budget = FeedbackBudget::new();
    let functions: HashMap<_, _> = package
        .members
        .iter()
        .filter_map(|member| match member {
            PackageMember::Function(f) => Some((f.name.as_str(), f)),
            PackageMember::Block(_) => None,
        })
        .collect();
    inline_and_schedule_blocks(&mut hierarchy, |block, mut last_id| {
        budget.copies = copies[&block.name];
        schedule_with_helpers(
            block,
            Block::compact_and_toposort,
            || allocate_node_id(&mut last_id),
            &|name| functions.get(name).copied(),
            &mut budget,
            |_| false,
        )?;
        Ok(())
    })?;
    Ok(hierarchy)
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
                    format!("cannot inline external instance '{}'", instance.name)
                })?;
                pending.push((child, MemberType::Block));
            }
        }
        pending.extend(
            member
                .graph()
                .nodes
                .iter()
                .filter_map(|node| match &node.payload {
                    NodePayload::Invoke { to_apply, .. } | NodePayload::Map { to_apply, .. } => {
                        Some((to_apply.as_str(), MemberType::Function))
                    }
                    NodePayload::CountedFor { body, .. } => {
                        Some((body.as_str(), MemberType::Function))
                    }
                    _ => None,
                }),
        );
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
        HierarchySchedule::TupleFields => schedule_fields,
    };
    inline_and_schedule_blocks(pkg, schedule)
}

/// Project independent tuple fields when wiring a child into its parent.
fn schedule_fields(block: &mut Block, mut max_text_id: usize) -> Result<(), String> {
    schedule_with_tuple_fields(block, Block::compact_and_toposort, || {
        allocate_node_id(&mut max_text_id)
    })
}

/// Restore operand order and retain the original assertion sites for
/// simulation.
pub(crate) fn inline_for_packed_ports(pkg: &mut ir::Package) -> Result<(), String> {
    inline_with_options(
        pkg,
        InlineOptions {
            schedule: &mut schedule_fields,
            qualify_assertions: true,
        },
    )
}

/// Per-substitution policies for scheduling and identifying assertion sites.
struct InlineOptions<'a> {
    /// The second argument is the largest text ID in the package.
    schedule: &'a mut dyn FnMut(&mut Block, usize) -> Result<(), String>,
    qualify_assertions: bool,
}

/// Share hierarchy substitution with passes that provide their own scheduler.
pub(crate) fn inline_and_schedule_blocks(
    pkg: &mut ir::Package,
    mut schedule: impl FnMut(&mut Block, usize) -> Result<(), String>,
) -> Result<(), String> {
    inline_with_options(
        pkg,
        InlineOptions {
            schedule: &mut schedule,
            qualify_assertions: false,
        },
    )
}

/// Substitute leaves until only the selected top remains.
fn inline_with_options(
    pkg: &mut ir::Package,
    mut options: InlineOptions<'_>,
) -> Result<(), String> {
    reject_reachable_opaque_extern_blocks(pkg, pkg.get_top_block().map(|top| top.name.as_str()))?;
    if let Some(top) = pkg.get_top_block() {
        let mut selected = std::collections::BTreeSet::new();
        let mut pending = vec![top.name.clone()];
        while let Some(name) = pending.pop() {
            if selected.insert(name.clone())
                && let Some(block) = pkg.get_block(&name)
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
    loop {
        let mut progress = false;
        let mut has_instantiations = false;
        let block_names: Vec<String> = pkg
            .members
            .iter()
            .filter_map(|m| match m {
                PackageMember::Block(block) => Some(block.name.clone()),
                _ => None,
            })
            .collect();
        for name in block_names {
            let mut block = match pkg.get_block(&name) {
                Some(block) => block.clone(),
                _ => continue,
            };
            if block.instantiations.is_empty() {
                continue;
            }
            has_instantiations = true;
            let inlined = inline_block_instantiations(pkg, &mut block, &mut options)?;
            if inlined {
                pkg.replace_block(&name, block)?;
                progress = true;
            }
        }
        if !has_instantiations {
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

/// Escaping each segment lets state files distinguish a literal dot from a
/// hierarchy separator.
pub fn qualified_path(path: &str, segment: &str) -> String {
    let segment = segment.replace('$', "$$").replace('.', "$d");
    if path.is_empty() {
        segment
    } else {
        format!("{path}.{segment}")
    }
}

/// Format the original assertion site even when simulation changes its node ID.
pub fn qualified_assertion_label(path: &str, label: &str, node_id: usize) -> String {
    let site = if label.is_empty() {
        format!("node {node_id}")
    } else {
        label.to_owned()
    };
    if path.is_empty() {
        site
    } else {
        format!("{path}.{site}")
    }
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

fn inline_block_instantiations(
    pkg: &ir::Package,
    block: &mut Block,
    options: &mut InlineOptions<'_>,
) -> Result<bool, String> {
    let mut inlined_any = false;
    let mut names = fixed_names(block);
    loop {
        let instantiations = block.instantiations.clone();
        let mut did_inline = false;
        for inst in instantiations {
            let model = inst.referenced_block().ok_or_else(|| {
                format!(
                    "block_inline: cannot inline foreign-function instantiation '{}' of '{}'",
                    inst.name, inst.block
                )
            })?;
            let callee = match pkg.get_block(model) {
                Some(block) => block.clone(),
                _ => {
                    return Err(format!(
                        "block_inline: instantiation '{}' references missing block '{}'",
                        inst.name, inst.block
                    ));
                }
            };
            if !callee.instantiations.is_empty() {
                continue;
            }
            let package_max_id = pkg
                .members
                .iter()
                .flat_map(|member| &member.graph().nodes)
                .map(|node| node.text_id)
                .max()
                .unwrap_or(0);
            inline_single_instantiation(
                block,
                &inst.name,
                &callee,
                package_max_id,
                &mut names,
                options,
            )?;
            did_inline = true;
            inlined_any = true;
            break;
        }
        if !did_inline {
            break;
        }
    }
    Ok(inlined_any)
}

fn inline_single_instantiation(
    caller: &mut Block,
    inst_name: &str,
    callee: &Block,
    package_max_id: usize,
    names: &mut HashMap<String, usize>,
    options: &mut InlineOptions<'_>,
) -> Result<(), String> {
    let input_map = collect_instantiation_inputs(caller, inst_name)?;
    let output_map = collect_callee_outputs(callee)?;
    if !callee.registers.is_empty() && caller.clock_port_name().is_none() {
        return Err(format!(
            "block_inline: instantiation '{inst_name}' has registers but the parent has no clock port"
        ));
    }
    let reset = merge_inlined_reset(caller, callee, &input_map, inst_name)?;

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

    let mut max_text_id = caller
        .nodes
        .iter()
        .map(|n| n.text_id)
        .max()
        .unwrap_or(0)
        .max(package_max_id);
    let mut used_node_names: HashMap<String, usize> = caller
        .nodes
        .iter()
        .filter_map(|n| n.name.clone())
        .map(|name| (name, 1))
        .collect();
    let mut mapping: HashMap<usize, NodeRef> = HashMap::new();
    let topo = get_topological(callee);
    for nr in topo {
        if nr.index == 0 {
            continue;
        }
        let node = callee.get_node(nr);
        match &node.payload {
            NodePayload::InputPort { name, .. } => {
                let arg = input_map.get(name).ok_or_else(|| {
                    format!(
                        "block_inline: instantiation '{}' missing input '{}'",
                        inst_name, name
                    )
                })?;
                mapping.insert(nr.index, *arg);
            }
            NodePayload::OutputPort { .. } => {
                // Output sinks are unit-valued and may have ordinary unit
                // users. The external output wiring still uses
                // their data operands.
                let new_ref = NodeRef {
                    index: caller.nodes.len(),
                };
                caller.nodes.push(ir::Node {
                    text_id: allocate_node_id(&mut max_text_id),
                    name: None,
                    ty: ir::Type::nil(),
                    payload: NodePayload::Tuple(Vec::new()),
                    pos: node.pos.clone(),
                });
                mapping.insert(nr.index, new_ref);
            }
            NodePayload::InstantiationInput { .. } | NodePayload::InstantiationOutput { .. } => {
                return Err(format!(
                    "block_inline: callee '{}' still has instantiation nodes",
                    callee.name
                ));
            }
            _ => {
                let new_payload =
                    remap_payload_with(&node.payload, |(_, dep): (usize, NodeRef)| {
                        mapping.get(&dep.index).copied().unwrap_or_else(|| {
                            panic!("block_inline: missing mapping for {}", dep.index)
                        })
                    });
                let mut new_payload = rewrite_register_payload(new_payload, &register_name_map);
                if options.qualify_assertions
                    && let NodePayload::Assert { label, .. } = &mut new_payload
                {
                    *label = qualified_assertion_label(
                        &qualified_path("", inst_name),
                        label,
                        node.text_id,
                    );
                } else if let NodePayload::Assert { label, .. } | NodePayload::Cover { label, .. } =
                    &mut new_payload
                    && !label.is_empty()
                {
                    if names.contains_key(label) {
                        *label = uniquify_name(&format!("{inst_name}__{label}"), names);
                    } else {
                        names.insert(label.clone(), 1);
                    }
                }
                let new_node = ir::Node {
                    text_id: allocate_node_id(&mut max_text_id),
                    name: node.name.as_ref().map(|n| {
                        let base = format!("{}__{}", inst_name, n);
                        uniquify_name(&base, &mut used_node_names)
                    }),
                    ty: node.ty.clone(),
                    payload: new_payload,
                    pos: node.pos.clone(),
                };
                let new_ref = NodeRef {
                    index: caller.nodes.len(),
                };
                caller.nodes.push(new_node);
                mapping.insert(nr.index, new_ref);
            }
        }
    }

    let mut output_replacements: Vec<(NodeRef, NodeRef)> = Vec::new();
    let mut output_aliases = Vec::new();
    let mut input_sinks: Vec<NodeRef> = Vec::new();
    for (idx, node) in caller.nodes.iter().enumerate() {
        match &node.payload {
            NodePayload::InstantiationOutput {
                instantiation,
                port_name,
            } if instantiation == inst_name => {
                let callee_out = output_map.get(port_name).ok_or_else(|| {
                    format!(
                        "block_inline: instantiation '{}' missing output '{}'",
                        inst_name, port_name
                    )
                })?;
                let mapped = mapping.get(&callee_out.index).copied().ok_or_else(|| {
                    format!("block_inline: missing mapping for output '{}'", port_name)
                })?;
                let target = NodeRef { index: idx };
                if let NodePayload::InstantiationOutput { instantiation, .. } =
                    &caller.get_node(mapped).payload
                    && instantiation == inst_name
                {
                    output_aliases.push((target, mapped));
                } else {
                    output_replacements.push((target, mapped));
                }
            }
            NodePayload::InstantiationInput { instantiation, .. } if instantiation == inst_name => {
                input_sinks.push(NodeRef { index: idx });
            }
            _ => {}
        }
    }

    // A pass-through output can be driven by another output of the same
    // instance. Make those aliases explicit before deleting their producers,
    // so substitution is independent of the order of output declarations.
    for (target, source) in output_aliases {
        caller.nodes[target.index].replace_payload(NodePayload::Unop(ir::Unop::Identity, source));
    }
    for (target, replacement) in output_replacements {
        crate::ir_utils::replace_graph_node_with_ref(caller, target, replacement)
            .map_err(|e| format!("block_inline: replace output failed: {e}"))?;
    }
    for target in input_sinks {
        // The connection is gone, but ordinary users still observe its unit
        // value.
        caller.nodes[target.index].payload = NodePayload::Tuple(Vec::new());
        caller.nodes[target.index].name = None;
    }

    caller.instantiations.retain(|inst| inst.name != inst_name);
    caller.reset = reset;

    (options.schedule)(caller, max_text_id)
        .map_err(|e| format!("block_inline: compaction failed: {e}"))?;
    Ok(())
}

/// Carries a child's one reset domain into the parent without changing wiring.
fn merge_inlined_reset(
    caller: &Block,
    callee: &Block,
    inputs: &BTreeMap<String, NodeRef>,
    instance: &str,
) -> Result<Option<ir::BlockReset>, String> {
    let Some(child_reset) = &callee.reset else {
        return Ok(caller.reset.clone());
    };
    let child_name = callee.port_name(child_reset.port);
    let port = inputs.get(child_name).copied().ok_or_else(|| {
        format!("block_inline: instantiation '{instance}' is missing reset input '{child_name}'")
    })?;
    if !caller.input_ports().any(|input| input == port) {
        return Err(format!(
            "block_inline: instantiation '{instance}' reset must connect directly to a parent input port"
        ));
    }
    let mapped = ir::BlockReset {
        port,
        asynchronous: child_reset.asynchronous,
        active_low: child_reset.active_low,
    };
    if let Some(parent_reset) = &caller.reset {
        if parent_reset != &mapped {
            return Err(format!(
                "block_inline: instantiation '{instance}' has an incompatible reset port, polarity, or timing"
            ));
        }
    }
    Ok(Some(mapped))
}

fn collect_instantiation_inputs(
    caller: &Block,
    inst_name: &str,
) -> Result<BTreeMap<String, NodeRef>, String> {
    let mut inputs = BTreeMap::new();
    for node in caller.nodes.iter() {
        if let NodePayload::InstantiationInput {
            instantiation,
            port_name,
            arg,
        } = &node.payload
        {
            if instantiation == inst_name {
                if inputs.insert(port_name.clone(), *arg).is_some() {
                    return Err(format!(
                        "block_inline: duplicate input '{}' for instantiation '{}'",
                        port_name, inst_name
                    ));
                }
            }
        }
    }
    Ok(inputs)
}

fn collect_callee_outputs(callee: &Block) -> Result<BTreeMap<String, NodeRef>, String> {
    let mut outputs = BTreeMap::new();
    for port in callee.output_ports() {
        let name = callee.port_name(port).to_string();
        if outputs
            .insert(name.clone(), callee.output_value(port))
            .is_some()
        {
            return Err(format!("block_inline: duplicate output '{name}'"));
        }
    }
    Ok(outputs)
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
