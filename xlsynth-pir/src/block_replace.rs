// SPDX-License-Identifier: Apache-2.0

//! Replace selected child block implementations without changing their wiring.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::block_cycles::BlockHierarchy;
use crate::block_inline::uniquify_name;
use crate::instance_path::{ScopedInstancePath, Selection, resolve_targets};
use crate::ir::{
    Block, BlockPort, Instantiation, InstantiationKind, MemberType, Package, PackageMember,
    ResetAttribute, Type,
};
use crate::ir_rebase_ids::{package_max_emitted_node_id, rebase_block_ids_in_place};
use crate::ir_verify::verify_package;

/// Bind every selected instance to one implementation.
#[derive(Clone, Debug)]
pub struct Replacement {
    pub targets: Vec<ScopedInstancePath>,
    pub implementation: Implementation,
}

/// An alternate block in the input package or an external RTL implementation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Implementation {
    /// Use this block for both evaluation and RTL emission.
    Block(String),
    /// Keep the original model for evaluation and emit the named RTL module.
    ExternalModule(String),
}

/// Resolve all selections on the input hierarchy and return a verified package
/// rooted at `top`. Keep other definitions available for subsequent passes.
/// Matching interfaces do not guarantee matching behavior.
pub fn replace_instances(
    package: &Package,
    top: &str,
    replacements: &[Replacement],
) -> Result<Package, String> {
    if replacements.is_empty() {
        return Err("expected at least one replacement".into());
    }
    verify_package(package).map_err(|e| e.to_string())?;
    let mut names = HashMap::new();
    let mut blocks = HashMap::new();
    for member in &package.members {
        names.insert(member.graph().name.clone(), 1);
        if let PackageMember::Block(block) = member {
            blocks.insert(block.name.as_str(), block);
            for inst in &block.instantiations {
                if inst.kind.is_external_block()
                    && let Some(name) = inst.rtl_module_name()
                {
                    names.insert(name.to_owned(), 1);
                }
            }
        }
    }
    let mut targets = Vec::new();
    for (i, rule) in replacements.iter().enumerate() {
        if rule.targets.is_empty() {
            return Err(format!("replacements[{i}] requires at least one target"));
        }
        match &rule.implementation {
            Implementation::Block(name) => {
                if !blocks.contains_key(name.as_str()) {
                    return Err(format!(
                        "replacement block '{name}' not found in the input package"
                    ));
                }
            }
            Implementation::ExternalModule(name) => {
                if !crate::ir_builder::is_valid_identifier(name)
                    || !xlsynth_vast::is_system_verilog_simple_identifier(name)
                {
                    return Err(format!("invalid external module name '{name}'"));
                }
                names.insert(name.clone(), 1);
            }
        }
        targets.extend(rule.targets.iter().map(|path| (path, &rule.implementation)));
    }
    let selection = resolve_targets(package, top, targets.iter().map(|t| t.0).enumerate())?;
    check_selection(&selection, &blocks, &targets, top)?;

    let mut rewritten = Vec::new();
    let mut last_id = package_max_emitted_node_id(package);
    let mut variants = Vec::<String>::new();
    let mut cache = HashMap::new();

    // Children precede their callers. Key variants by concrete changes rather
    // than selector spellings, so independent rules can share an
    // implementation.
    for (i, node) in selection.nodes.iter().enumerate() {
        let original = blocks[node.block.as_str()];
        let mut edits = Vec::new();
        for (&index, change) in &node.children {
            let implementation = match change.nested {
                Some(child) => Implementation::Block(variants[child].clone()),
                None => targets[change.rules[0]].1.clone(),
            };
            edits.push((index, implementation));
        }
        let key = (&original.name, edits);
        if let Some(existing) = cache.get(&key) {
            variants.push(String::clone(existing));
            continue;
        }
        let mut block = original.clone();
        for (index, implementation) in &key.1 {
            let instance = &mut block.instantiations[*index];
            match implementation {
                Implementation::Block(name) => instance.block.clone_from(name),
                Implementation::ExternalModule(module_name) => {
                    instance.kind = InstantiationKind::BehavioralExternBlock {
                        module_name: module_name.clone(),
                        parameters: BTreeMap::new(),
                        input_casts: BTreeMap::new(),
                    };
                }
            }
        }
        if i != selection.root {
            block.name = uniquify_name(&original.name, &mut names);
            crate::ir_parser::strip_block_provenance(&mut block).map_err(|e| e.to_string())?;
            rebase_block_ids_in_place(&mut block, last_id).map_err(|e| e.to_string())?;
            last_id = block
                .nodes
                .iter()
                .map(|n| n.text_id)
                .max()
                .unwrap_or(0)
                .max(last_id);
        }
        variants.push(block.name.clone());
        cache.insert(key, block.name.clone());
        rewritten.push(PackageMember::Block(block));
    }
    assemble_package(package, top, rewritten)
}

fn assemble_package(
    package: &Package,
    top: &str,
    rewritten: Vec<PackageMember>,
) -> Result<Package, String> {
    // A replacement can follow the selected top in the input. Emit the
    // rewritten top after its new dependencies and before all its callers.
    let mut result = Package {
        name: package.name.clone(),
        file_table: package.file_table.clone(),
        members: Vec::with_capacity(package.members.len()),
        top: Some((top.to_owned(), MemberType::Block)),
    };
    let mut affected = HashSet::from([top]);
    let mut callers = Vec::new();
    for member in &package.members {
        if let PackageMember::Block(block) = member {
            if block.name == top {
                continue;
            }
            if block
                .instantiations
                .iter()
                .filter_map(Instantiation::referenced_block)
                .any(|name| affected.contains(name))
            {
                affected.insert(block.name.as_str());
                callers.push(member.clone());
                continue;
            }
        }
        result.members.push(member.clone());
    }
    result.members.extend(rewritten);
    result.members.extend(callers);
    verify_package(&result).map_err(|e| e.to_string())?;

    // Changing a child's combinational paths can create feedback in a caller.
    let mut hierarchy = BlockHierarchy::default();
    let get_block = |name: &str| result.get_block(name);
    let get_fn = |name: &str| result.get_fn(name);
    for member in &result.members {
        if let PackageMember::Block(block) = member
            && affected.contains(block.name.as_str())
        {
            hierarchy
                .check(block, &get_block, &get_fn)
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(result)
}

/// A rule shadows every edit below its selected edge. Remember one original
/// path per subtree so even an ancestor conflict can report both selectors.
fn check_selection(
    selection: &Selection,
    blocks: &HashMap<&str, &Block>,
    targets: &[(&ScopedInstancePath, &Implementation)],
    top: &str,
) -> Result<(), String> {
    let mut checked = HashSet::new();
    let mut first_target = Vec::new();
    for node in &selection.nodes {
        let original = blocks[node.block.as_str()];
        for (i, (&index, change)) in node.children.iter().enumerate() {
            let instance = &original.instantiations[index];
            let mut matches = change
                .rules
                .iter()
                .copied()
                .chain(change.nested.map(|id| first_target[id]));
            let target = matches.next().expect("selected child has a change");
            if let Some(other) = matches.next() {
                return Err(format!(
                    "overlapping replacements '{}' and '{}' at '{}.{}'",
                    targets[target].0, targets[other].0, original.name, instance.name
                ));
            }
            if i == 0 {
                first_target.push(target);
            }
            let (path, implementation) = targets[target];
            if change.nested.is_none()
                && let Implementation::Block(name) = implementation
            {
                if name == top || name == &original.name {
                    return Err(format!("recursive replacement of '{path}' with '{name}'"));
                }
                let model = &instance.block;
                if checked.insert((model, name)) {
                    check_interface(blocks[model.as_str()], blocks[name.as_str()]).map_err(
                        |e| format!("cannot replace '{path}' ({model}) with '{name}': {e}"),
                    )?;
                }
            }
        }
    }
    Ok(())
}

/// Port order and local graph indices can differ between implementations.
fn check_interface(model: &Block, replacement: &Block) -> Result<(), String> {
    if model.clock_port_name() != replacement.clock_port_name() {
        return Err(format!(
            "clock mismatch: expected {:?}, got {:?}",
            model.clock_port_name(),
            replacement.clock_port_name()
        ));
    }
    let reset = |b: &Block| {
        b.reset.as_ref().map(|r| ResetAttribute {
            port_name: b.port_name(r.port).to_owned(),
            asynchronous: r.asynchronous,
            active_low: r.active_low,
        })
    };
    if reset(model) != reset(replacement) {
        return Err(format!(
            "reset mismatch: expected {:?}, got {:?}",
            reset(model),
            reset(replacement)
        ));
    }
    let mut ports = data_ports(replacement);
    for (name, (direction, ty)) in data_ports(model) {
        let Some((other_direction, other_ty)) = ports.remove(name) else {
            return Err(format!("missing {direction} port '{name}' of type {ty}"));
        };
        if (direction, ty) != (other_direction, other_ty) {
            return Err(format!(
                "port '{name}' expects {direction} {ty}, got {other_direction} {other_ty}"
            ));
        }
    }
    if let Some((name, (direction, ty))) = ports.first_key_value() {
        return Err(format!("unexpected {direction} port '{name}' of type {ty}"));
    }
    Ok(())
}

/// Index input, output and bidirectional ports by their connection names.
fn data_ports(block: &Block) -> BTreeMap<&str, (&'static str, &Type)> {
    block
        .ports
        .iter()
        .filter_map(|port| {
            let (direction, node) = match port {
                BlockPort::Clock(_) => return None,
                BlockPort::Input(node) => ("input", *node),
                BlockPort::Output(node) => ("output", *node),
                BlockPort::Inout(node) => ("inout", *node),
            };
            Some((block.port_name(node), (direction, block.port_type(node))))
        })
        .collect()
}
