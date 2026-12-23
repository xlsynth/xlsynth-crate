// SPDX-License-Identifier: Apache-2.0

//! Hoist named instances out of a modeled block hierarchy.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::Serialize;

use super::{
    AppliedBlock, ChildAction, Connection, HoistError, HoistedInstance, LogicDirection,
    apply_block, logic_ports, model_interface, serialize_type,
};
use crate::block_inline::{
    collect_block_hierarchy, extract_modeled_block_hierarchy, uniquify_name,
};
use crate::instance_path::{ScopedInstancePath, Selection, resolve_targets};
use crate::ir::{Block, InstantiationKind, MemberType, Package, PackageMember, Type};
use crate::ir_rebase_ids::{package_max_emitted_node_id, rebase_block_ids_in_place};
use crate::ir_verify::group_instances_by_source_name;

/// One source path per enclosing emitted module, including all replicas
/// of each explicit `#[instance_name]` along the path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HoistSpec {
    pub target: ScopedInstancePath,
    /// Bind each non-clock port on the selected instances exactly once.
    pub ports: BTreeMap<String, PortBinding>,
    /// Emit one shared implementation, or leave each instance for the caller
    /// to implement when this field is absent.
    pub emit_block: Option<String>,
}

/// How an instance port connects at its enclosing module boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PortBinding {
    /// Route through a named logic port, even for a direct wire.
    Hoisted(String),
    /// Wire in the wrapper using only original ports and other external pins.
    External,
}

/// The top and module keys are emitted logic module names. Model keys name
/// concrete blocks in the unmodified design.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModuleManifest {
    pub version: u32,
    pub top: String,
    pub models: BTreeMap<String, ModuleInterface>,
    pub modules: BTreeMap<String, EmittedModule>,
}

/// The interface to export when reconstructing a module or providing a
/// replacement. Clock is shared with the parent and listed separately.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModuleInterface {
    pub clock: Option<String>,
    pub ports: BTreeMap<String, ModulePort>,
}

impl ModuleInterface {
    /// Require exactly one binding per non-clock port of the original model.
    fn validate_bindings(
        &self,
        module: &str,
        path: &str,
        bindings: &BTreeMap<String, PortBinding>,
    ) -> Result<(), HoistError> {
        for pin in bindings.keys() {
            if !self.ports.contains_key(pin) {
                return Err(HoistError(format!(
                    "unknown instance port '{path}.{pin}' in module '{module}'"
                )));
            }
        }
        for pin in self.ports.keys() {
            let binding = bindings.get(pin).ok_or_else(|| {
                HoistError(format!(
                    "missing binding for '{path}.{pin}' in module '{module}'"
                ))
            })?;
            if let PortBinding::Hoisted(name) = binding
                && !super::valid_emitted_name(name)
            {
                return Err(HoistError(format!(
                    "invalid port name '{name}' for '{path}.{pin}'"
                )));
            }
        }
        Ok(())
    }
}

/// Direction is relative to the original block, opposite the promoted pin.
/// Width is the number of bits in the packed representation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModulePort {
    #[serde(rename = "type", serialize_with = "serialize_type")]
    pub ty: Type,
    pub width: usize,
    pub direction: LogicDirection,
}

/// The original root model and the cuts made within its implementation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EmittedModule {
    pub model: String,
    /// Data ports present on the emitted logic, each on its namesake net.
    pub logic_ports: BTreeSet<String>,
    /// Original outputs driven directly by a child, keyed by output name.
    pub output_drivers: BTreeMap<String, Connection>,
    pub instances: Vec<ModuleInstance>,
}

/// One occurrence relative to the emitted module.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModuleInstance {
    /// Dotted source path relative to the module. Unnamed ancestors above
    /// the start of a match contribute their concrete names.
    /// Unrolled replicas share this path and have distinct wiring paths.
    pub instance_path: String,
    #[serde(flatten)]
    pub wiring: HoistedInstance,
    /// If absent, the caller supplies an implementation of `wiring.model`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emitted_block: Option<String>,
}

/// Resolve every path against the original hierarchy. Hoist each instance
/// to its nearest enclosing emitted module, defaulting to `logic_top`.
/// Paths match each instantiation's explicit source name before unrolling.
/// Uses of one emitted name must agree on both the model
/// and the hoists inside it. The original package is unchanged.
pub fn hoist_paths(
    package: &Package,
    top: &str,
    logic_top: &str,
    hoists: &[HoistSpec],
) -> Result<(BTreeMap<String, Package>, ModuleManifest), HoistError> {
    validate_specs(logic_top, hoists)?;
    let selection = resolve_targets(package, top, hoists.iter().map(|spec| &spec.target))
        .map_err(HoistError)?;
    let mut hierarchy = extract_modeled_block_hierarchy(package, top).map_err(HoistError)?;
    let mut hoister = Hoister {
        last_id: package_max_emitted_node_id(&hierarchy),
        ..Default::default()
    };
    let mut blocks = HashMap::new();
    for member in &hierarchy.members {
        hoister.names.insert(member.graph().name.clone(), 1);
        if let PackageMember::Block(block) = member {
            blocks.insert(block.name.as_str(), block);
        }
    }
    hoister
        .models
        .insert(top.to_owned(), model_interface(blocks[top], top)?);
    let port_bindings = hoister.collect_port_bindings(&blocks, logic_top, hoists, &selection)?;
    let root = hoister.specialize(&mut hierarchy, &selection, hoists)?;
    hoister.emit(logic_top, top, &root)?;
    let mut emitted = BTreeMap::new();
    let mut used = HashMap::new();
    for (name, (_, root)) in &hoister.roots {
        let logic = collect_block_hierarchy(&hierarchy, root).map_err(HoistError)?;
        for member in &logic.members {
            let PackageMember::Block(block) = member else {
                continue;
            };
            for inst in &block.instantiations {
                if let InstantiationKind::BehavioralExternBlock { module_name, .. } = &inst.kind {
                    used.insert(module_name.clone(), 1);
                }
            }
        }
        emitted.insert(name.clone(), logic);
    }
    for name in hoister.roots.keys() {
        if used.insert(name.to_string(), 1).is_some() {
            return Err(HoistError(format!(
                "logic module name '{name}' is reserved by an external block"
            )));
        }
    }
    let mut manifest = ModuleManifest {
        version: 5,
        top: logic_top.to_owned(),
        models: hoister.models,
        modules: BTreeMap::new(),
    };
    for (name, (model, root)) in hoister.roots {
        let logic = emitted.get_mut(&name).unwrap();
        name_emitted_blocks(logic, &root, &name, &mut used, &hoister.applied)?;
        // A cached specialization can be emitted with different port names.
        let (mut instances, output_drivers) = if let Some(block) = hoister.applied.get(&root) {
            let mut instances = block.hoisted.clone();
            let outputs = block.bypass.finish(&mut instances);
            (instances, outputs)
        } else {
            (Vec::new(), BTreeMap::new())
        };
        super::gather::gather_ports(
            logic,
            &manifest.models,
            &model,
            &port_bindings,
            &mut instances,
            &output_drivers,
        )?;
        crate::ir_verify::verify_package(logic).map_err(|e| HoistError(e.to_string()))?;
        let logic_ports = logic_ports(logic.get_top_block().unwrap());
        manifest.modules.insert(
            name,
            EmittedModule {
                logic_ports,
                output_drivers,
                instances,
                model,
            },
        );
    }
    Ok((emitted, manifest))
}

/// External pins change the wiring inside a specialization. The names of
/// the remaining ports are assigned independently at each emitted boundary.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct HoistTarget<'a> {
    pub(super) emit_block: Option<&'a str>,
    pub(super) external_ports: BTreeSet<&'a str>,
}

#[derive(Default)]
struct Hoister {
    roots: BTreeMap<String, (String, String)>,
    // One original path per variant for wiring diagnostics.
    paths: HashMap<usize, String>,
    models: BTreeMap<String, ModuleInterface>,
    applied: HashMap<String, AppliedBlock>,
    names: HashMap<String, usize>,
    last_id: usize,
}

impl Hoister {
    /// Carry the enclosing emitted boundary and relative source path down
    /// the selection. Replicas share one binding even when reached through
    /// several concrete edges. Validate every binding before editing any net.
    fn collect_port_bindings<'a>(
        &mut self,
        blocks: &HashMap<&str, &Block>,
        logic_top: &'a str,
        hoists: &'a [HoistSpec],
        selection: &Selection,
    ) -> Result<PortBindings<'a>, HoistError> {
        let mut bindings = PortBindings::new();
        let mut matched_paths = HashMap::new();
        let mut contexts = vec![BTreeSet::new(); selection.nodes.len()];
        contexts[selection.root].insert((Some(logic_top), String::new()));
        self.paths.insert(
            selection.root,
            selection.nodes[selection.root].block.clone(),
        );
        for (id, node) in selection.nodes.iter().enumerate().rev() {
            let block = blocks[node.block.as_str()];
            for (module, prefix) in std::mem::take(&mut contexts[id]) {
                for (&index, selected) in &node.children {
                    let inst = &block.instantiations[index];
                    let site = inst.source_name.as_ref().unwrap_or(&inst.name);
                    let relative = format!("{prefix}{site}");
                    if let Some(child) = selected.nested {
                        if !self.paths.contains_key(&child) {
                            self.paths
                                .insert(child, format!("{}.{site}", self.paths[&id]));
                        }
                        let next = match selected.rules.first() {
                            None => (module, format!("{relative}.")),
                            Some(&rule) => match &hoists[rule].emit_block {
                                Some(name) => (Some(name.as_str()), String::new()),
                                None => (None, format!("{relative}.")),
                            },
                        };
                        contexts[child].insert(next);
                    }
                    let Some((&rule, others)) = selected.rules.split_first() else {
                        continue;
                    };
                    let module = module.ok_or_else(|| {
                        HoistError(format!(
                            "cannot hoist '{relative}' through a hoist without an emitted module"
                        ))
                    })?;
                    // Check every matching rule, including overlaps. The
                    // relative path omits replica indices and restarts at each
                    // emit_block.
                    for &index in &selected.rules {
                        let first = matched_paths
                            .entry((module, index))
                            .or_insert_with(|| relative.clone());
                        if *first != relative {
                            return Err(HoistError(format!(
                                "hoists[{index}] target '{}' matches both '{first}' and '{relative}' in module '{module}'. Use separate hoists with more specific paths",
                                hoists[index].target
                            )));
                        }
                    }
                    let spec = &hoists[rule];
                    if others.iter().any(|&i| {
                        hoists[i].emit_block != spec.emit_block || hoists[i].ports != spec.ports
                    }) {
                        return Err(HoistError(format!(
                            "conflicting hoists for path '{relative}' in module '{module}'"
                        )));
                    }
                    let model = match self.models.entry(inst.block.clone()) {
                        std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                        std::collections::btree_map::Entry::Vacant(e) => e.insert(model_interface(
                            blocks[inst.block.as_str()],
                            &format!("{}.{}", block.name, inst.name),
                        )?),
                    };
                    model.validate_bindings(module, &relative, &spec.ports)?;
                    if let Some(previous) = bindings
                        .entry(module)
                        .or_default()
                        .insert(relative.clone(), &spec.ports)
                        && previous != &spec.ports
                    {
                        return Err(HoistError(format!(
                            "conflicting port bindings for '{relative}' in module '{module}'"
                        )));
                    }
                }
            }
        }
        Ok(bindings)
    }

    /// Apply the selected edits child-first. Reuse variants whose internal
    /// wiring agrees even when their enclosing modules name ports differently.
    fn specialize(
        &mut self,
        hierarchy: &mut Package,
        selection: &Selection,
        hoists: &[HoistSpec],
    ) -> Result<String, HoistError> {
        let targets = hoists
            .iter()
            .map(|spec| HoistTarget {
                emit_block: spec.emit_block.as_deref(),
                external_ports: spec
                    .ports
                    .iter()
                    .filter_map(|(pin, binding)| {
                        (*binding == PortBinding::External).then_some(pin.as_str())
                    })
                    .collect(),
            })
            .collect::<Vec<_>>();
        let mut variants = Vec::<String>::new();
        let mut cache = HashMap::<_, String>::new();
        for (id, node) in selection.nodes.iter().enumerate() {
            let model = &node.block;
            let original = hierarchy.get_block(model).unwrap();
            let mut actions = BTreeMap::new();
            for (&index, selected) in &node.children {
                let child = &original.instantiations[index].block;
                let implementation = selected.nested.map_or(child, |id| &variants[id]);
                let action = if let Some(&rule) = selected.rules.first() {
                    let target = &targets[rule];
                    if let Some(module) = target.emit_block {
                        self.emit(module, child, implementation)?;
                    }
                    ChildAction::Hoist(target)
                } else {
                    ChildAction::Retain {
                        implementation: implementation.clone(),
                    }
                };
                actions.insert(index, action);
            }
            let key = (model, actions);
            if let Some(name) = cache.get(&key) {
                variants.push(name.clone());
                continue;
            }
            let mut block = original.clone();
            let groups = group_instances_by_source_name(&block).map_err(HoistError)?;
            // An unnamed ancestor above a match contributes its concrete
            // name to the manifest. Never gather it into a named replica group.
            let mut sites = BTreeSet::new();
            for &index in node.children.keys() {
                let inst = &block.instantiations[index];
                if let Some(site) = &inst.source_name {
                    if sites.insert(site) {
                        crate::instance_path::check_uniform_site(&block, site, &groups[site])
                            .map_err(HoistError)?;
                    }
                } else if let Some(group) = groups.get(&inst.name)
                    && group
                        .instance_indices
                        .iter()
                        .any(|i| node.children.contains_key(i))
                {
                    return Err(HoistError(format!(
                        "ambiguous manifest path '{model}.{}' names both an unnamed instance and a source site",
                        inst.name
                    )));
                }
            }
            let applied = apply_block(
                &mut block,
                &self.paths[&id],
                &key.1,
                &groups,
                &self.applied,
                &self.models,
                &mut self.last_id,
            )?;
            block.name = uniquify_name(model, &mut self.names);
            let name = block.name.clone();
            self.applied.insert(name.clone(), applied);
            hierarchy.members.push(PackageMember::Block(block));
            cache.insert(key, name.clone());
            variants.push(name);
        }
        Ok(variants.swap_remove(selection.root))
    }

    /// Register an emitted name. All uses must select the same original
    /// model and the same specialization of its nested hoists.
    fn emit(&mut self, module: &str, model: &str, variant: &str) -> Result<(), HoistError> {
        let (prev, implementation) = self
            .roots
            .entry(module.to_owned())
            .or_insert_with(|| (model.to_owned(), variant.to_owned()));
        if prev != model {
            return Err(HoistError(format!(
                "module '{module}' would emit both '{prev}' and '{model}'"
            )));
        }
        if implementation != variant {
            return Err(HoistError(format!(
                "module '{module}' has different nested hoists across its instances"
            )));
        }
        Ok(())
    }
}

fn validate_specs(logic_top: &str, hoists: &[HoistSpec]) -> Result<(), HoistError> {
    if hoists.is_empty() {
        return Err(HoistError("specify at least one hoist".into()));
    }
    for name in
        std::iter::once(logic_top).chain(hoists.iter().filter_map(|h| h.emit_block.as_deref()))
    {
        if !super::valid_emitted_name(name) {
            return Err(HoistError(format!("invalid logic module name '{name}'")));
        }
    }
    Ok(())
}

/// Bindings keyed by emitted module name and source path within that module.
pub(super) type PortBindings<'a> =
    HashMap<&'a str, HashMap<String, &'a BTreeMap<String, PortBinding>>>;

/// Separate RTL compilation of two modules must not redeclare a shared
/// helper. Preserve instance names and reserve module names across packages.
fn name_emitted_blocks(
    package: &mut Package,
    root: &str,
    logic_top: &str,
    used: &mut HashMap<String, usize>,
    applied: &HashMap<String, AppliedBlock>,
) -> Result<(), HoistError> {
    let mut last_id = package_max_emitted_node_id(package);
    let mut seen = BTreeSet::new();
    let mut names = HashMap::new();
    for member in &mut package.members {
        let PackageMember::Block(block) = member else {
            continue;
        };
        let model = applied
            .get(&block.name)
            .map_or(&block.name, |a| &a.original);
        let name = if block.name == root {
            logic_top.to_owned()
        } else {
            uniquify_name(&format!("{logic_top}__{model}"), used)
        };
        // Originals precede specializations. Only the first surviving
        // definition can keep the model's provenance and node IDs.
        if !seen.insert(model.clone()) {
            crate::ir_parser::strip_block_provenance(block)
                .map_err(|e| HoistError(e.to_string()))?;
            rebase_block_ids_in_place(block, last_id).map_err(|e| HoistError(e.to_string()))?;
            last_id = block
                .nodes
                .iter()
                .map(|n| n.text_id)
                .max()
                .unwrap_or(0)
                .max(last_id);
        }
        names.insert(block.name.clone(), name.clone());
        block.name = name;
        for inst in &mut block.instantiations {
            inst.block = names[&inst.block].clone();
        }
    }
    package.top = Some((logic_top.to_owned(), MemberType::Block));
    Ok(())
}
