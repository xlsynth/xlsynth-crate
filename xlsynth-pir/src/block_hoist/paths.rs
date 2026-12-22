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
use crate::ir::{Block, InstantiationKind, MemberType, Package, PackageMember, Type};
use crate::ir_builder::is_valid_identifier;
use crate::ir_rebase_ids::{package_max_emitted_node_id, rebase_block_ids_in_place};
use crate::ir_verify::{InstanceGroup, group_instances_by_source_name};

/// A group of instance paths from the original top. Each component matches
/// all replicas of an explicit `#[instance_name]` in its parent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HoistSpec {
    pub instance_paths: Vec<String>,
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
    /// Dotted path of explicit instance names relative to the module.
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
    let requests = collect_requests(logic_top, hoists)?;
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
    let port_bindings =
        hoister.collect_port_bindings(&blocks, top, logic_top, hoists, &requests)?;
    let root = hoister.specialize(&mut hierarchy, top, top, requests)?;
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

/// Hoist targets keyed by the source path relative to the current block.
type Requests<'a> = BTreeMap<&'a str, HoistTarget<'a>>;

/// Shared state for recursive specialization of the original hierarchy.
#[derive(Default)]
struct Hoister<'a> {
    instance_groups: HashMap<String, BTreeMap<String, InstanceGroup>>,
    cache: HashMap<(String, Requests<'a>), String>,
    roots: BTreeMap<String, (String, String)>,
    models: BTreeMap<String, ModuleInterface>,
    applied: HashMap<String, AppliedBlock>,
    names: HashMap<String, usize>,
    last_id: usize,
}

impl<'a> Hoister<'a> {
    /// Validate every path before specialization can reuse a block or analyze
    /// wiring.
    fn collect_port_bindings(
        &mut self,
        blocks: &HashMap<&str, &Block>,
        top: &str,
        logic_top: &'a str,
        hoists: &'a [HoistSpec],
        requests: &Requests<'a>,
    ) -> Result<PortBindings<'a>, HoistError> {
        let mut bindings = HashMap::new();
        for hoist in hoists {
            for path in &hoist.instance_paths {
                let mut module = logic_top;
                let mut relative = path.as_str();
                for (i, _) in path.rmatch_indices('.') {
                    if let Some(parent) = requests.get(&path[..i]) {
                        module = parent.emit_block.ok_or_else(|| HoistError(format!(
                            "cannot hoist '{top}.{path}' through a hoist without an emitted module"
                        )))?;
                        relative = &path[i + 1..];
                        break;
                    }
                }
                let model = self.resolve_model(blocks, top, path)?;
                model.validate_bindings(module, relative, &hoist.ports)?;
                if let Some(previous) = bindings.insert((module, relative), &hoist.ports)
                    && previous != &hoist.ports
                {
                    return Err(HoistError(format!(
                        "conflicting port bindings for '{relative}' in module '{module}' at '{path}'"
                    )));
                }
            }
        }
        Ok(bindings)
    }

    /// Resolve a source path in the original hierarchy, caching groups for
    /// specialization.
    fn resolve_model(
        &mut self,
        blocks: &HashMap<&str, &Block>,
        top: &str,
        path: &str,
    ) -> Result<&ModuleInterface, HoistError> {
        let mut block = blocks[top];
        let mut prefix = top.to_owned();
        let mut sites = path.split('.').peekable();
        while let Some(site) = sites.next() {
            if !self.instance_groups.contains_key(&block.name) {
                self.instance_groups.insert(
                    block.name.clone(),
                    group_instances_by_source_name(block).map_err(HoistError)?,
                );
            }
            let Some(group) = self.instance_groups[&block.name].get(site) else {
                return Err(HoistError(format!(
                    "path '{top}.{path}' matches no reachable instance. Each step must match an explicit #[instance_name]"
                )));
            };
            let mut replicas = group
                .instance_indices
                .iter()
                .map(|&i| &block.instantiations[i]);
            let first = replicas.next().unwrap();
            let original = &first.block;
            if let Some(other) = replicas.find(|i| i.block != *original) {
                return Err(HoistError(format!(
                    "unimplemented: '{prefix}.{site}' refers to different blocks '{original}' and '{}'",
                    other.block
                )));
            }
            block = blocks[original.as_str()];
            if sites.peek().is_none() && !self.models.contains_key(original) {
                let pin_path = format!("{prefix}.{}", first.name);
                self.models
                    .insert(original.clone(), model_interface(block, &pin_path)?);
            }
            prefix.push('.');
            prefix.push_str(site);
        }
        Ok(&self.models[&block.name])
    }

    /// Recursively copy only the blocks on selected paths. Empty requests use
    /// the original definition, and equal suffixes reuse one implementation.
    fn specialize(
        &mut self,
        hierarchy: &mut Package,
        model: &str,
        path: &str,
        requests: Requests<'a>,
    ) -> Result<String, HoistError> {
        if requests.is_empty() {
            return Ok(model.to_owned());
        }
        let key = (model.to_owned(), requests);
        if let Some(name) = self.cache.get(&key) {
            return Ok(name.clone());
        }
        let mut block = hierarchy.get_block(model).unwrap().clone();
        let mut actions = HashMap::new();
        let mut children = BTreeMap::<_, Requests>::new();
        let requests = &key.1;
        for (&request, target) in requests {
            if let Some((site, tail)) = request.split_once('.') {
                children
                    .entry(site)
                    .or_default()
                    .insert(tail, target.clone());
            } else {
                children.entry(request).or_default();
            }
        }
        for (site, nested) in children {
            let child_path = format!("{path}.{site}");
            let group = &self.instance_groups[model][site];
            let original = &block.instantiations[group.instance_indices[0]].block;
            let child = self.specialize(hierarchy, original, &child_path, nested)?;
            let action = if let Some(target) = requests.get(site) {
                if let Some(module) = target.emit_block {
                    self.emit(module, original, &child)?;
                }
                ChildAction::Hoist(target)
            } else {
                ChildAction::Retain {
                    implementation: child,
                }
            };
            actions.insert(site, action);
        }
        let applied = apply_block(
            &mut block,
            path,
            &actions,
            &self.instance_groups[model],
            &self.applied,
            &self.models,
            &mut self.last_id,
        )?;
        block.name = uniquify_name(model, &mut self.names);
        let name = block.name.clone();
        self.applied.insert(name.clone(), applied);
        hierarchy.members.push(PackageMember::Block(block));
        self.cache.insert(key, name.clone());
        Ok(name)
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

/// Index hoists by source path. The specialization key includes the emitted
/// block and external pins. Each emitted module assigns its own port names.
fn collect_requests<'a>(
    logic_top: &str,
    hoists: &'a [HoistSpec],
) -> Result<Requests<'a>, HoistError> {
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
    let mut paths = BTreeMap::new();
    for hoist in hoists {
        if hoist.instance_paths.is_empty() {
            return Err(HoistError("each hoist requires at least one path".into()));
        }
        let target = HoistTarget {
            emit_block: hoist.emit_block.as_deref(),
            external_ports: hoist
                .ports
                .iter()
                .filter_map(|(pin, binding)| {
                    (*binding == PortBinding::External).then_some(pin.as_str())
                })
                .collect(),
        };
        for path in &hoist.instance_paths {
            if !path.split('.').all(is_valid_identifier) {
                return Err(HoistError(format!(
                    "invalid path '{path}': expected dot-separated #[instance_name] values"
                )));
            }
            if let Some(previous) = paths.insert(path.as_str(), target.clone())
                && previous != target
            {
                return Err(HoistError(format!("conflicting hoists for path '{path}'")));
            }
        }
    }
    Ok(paths)
}

/// Bindings keyed by emitted module name and source path within that module.
pub(super) type PortBindings<'a> = HashMap<(&'a str, &'a str), &'a BTreeMap<String, PortBinding>>;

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
