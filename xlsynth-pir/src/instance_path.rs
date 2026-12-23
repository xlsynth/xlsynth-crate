// SPDX-License-Identifier: Apache-2.0

//! Match explicit source instantiations in the original, folded PIR hierarchy.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

use crate::ir::{Block, Instantiation, InstantiationKind, Package, PackageMember};
use crate::ir_builder::is_valid_identifier;
use crate::ir_verify::{InstanceGroup, group_instances_by_source_name};

/// Match a contiguous instance path anywhere under the selected top.
/// An optional scope anchors it at each use of the named PIR block.
/// Each step selects all replicas of that instance name.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ScopedInstancePath {
    pub scope: Option<String>,
    pub path: Vec<String>,
}

/// Parse the same `[block/]instance.child` notation used in diagnostics.
impl std::str::FromStr for ScopedInstancePath {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (scope, path) = match text.split_once('/') {
            Some((block, path)) => (Some(block.to_owned()), path),
            None => (None, text),
        };
        let target = Self {
            scope,
            path: path.split('.').map(str::to_owned).collect(),
        };
        target.validate()?;
        Ok(target)
    }
}

impl ScopedInstancePath {
    fn validate(&self) -> Result<(), String> {
        if self.scope.as_deref() == Some("") {
            return Err(format!(
                "invalid path '{self}': expected a block name before '/'"
            ));
        }
        if self.path.is_empty() || self.path.iter().any(|s| !is_valid_identifier(s)) {
            return Err(format!(
                "invalid path '{self}': expected one or more #[instance_name] values"
            ));
        }
        Ok(())
    }
}

impl fmt::Display for ScopedInstancePath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(scope) = &self.scope {
            write!(f, "{scope}/")?;
        }
        f.write_str(&self.path.join("."))
    }
}

/// A shared block can require different edits under different callers. Each
/// distinct selection is recorded once, after its selected children.
pub(crate) struct Selection {
    pub root: usize,
    pub nodes: Vec<SelectedBlock>,
}

pub(crate) struct SelectedBlock {
    pub block: String,
    /// Keys index the original block's instantiations, including unnamed
    /// ancestors between the top and the start of a matched path.
    pub children: BTreeMap<usize, SelectedInstance>,
}

#[derive(Default)]
pub(crate) struct SelectedInstance {
    /// Keep overlaps so each transformation can apply its own conflict rules.
    pub rules: Vec<usize>,
    pub nested: Option<usize>,
}

/// Target index and the next path component to match.
type Requests = Vec<(usize, usize)>;

/// Resolve all targets before changing any blocks. In a verified package each
/// child precedes its parents, so visits in reverse package order see every
/// incoming request before propagating the remaining paths to children.
pub(crate) fn resolve_targets<'a>(
    package: &Package,
    top: &str,
    targets: impl IntoIterator<Item = &'a ScopedInstancePath>,
) -> Result<Selection, String> {
    let mut reachable = HashSet::from([top]);
    let mut blocks = Vec::new();
    let mut sites = HashMap::<&str, Vec<(&str, &Instantiation)>>::new();
    for member in package.members.iter().rev() {
        if let PackageMember::Block(block) = member
            && reachable.contains(block.name.as_str())
        {
            blocks.push(block);
            for inst in &block.instantiations {
                if let Some(site) = inst.source_name.as_deref() {
                    sites.entry(site).or_default().push((&block.name, inst));
                }
                if inst.kind == InstantiationKind::Block {
                    reachable.insert(&inst.block);
                }
            }
        }
    }
    if blocks.first().is_none_or(|b| b.name != top) {
        return Err(format!("block '{top}' not found"));
    }
    let mut starts = HashMap::<&str, Requests>::new();
    // Request indices determine the order of variants of a shared block.
    // Keep generated names stable when a caller reorders the rules.
    let mut targets = targets.into_iter().enumerate().collect::<Vec<_>>();
    targets.sort_by_key(|&(_, target)| target);
    for (index, &(_, target)) in targets.iter().enumerate() {
        target.validate()?;
        if let Some(scope) = target.scope.as_deref() {
            if !reachable.contains(scope) {
                return Err(format!(
                    "no reachable block named '{scope}' for path '{target}'"
                ));
            }
            starts.entry(scope).or_default().push((index, 0));
        } else {
            let roots = unscoped_roots(&sites, &target.path);
            if roots.is_empty() {
                return Err(format!(
                    "path '{target}' matches no reachable instance. Each step must match an explicit #[instance_name]"
                ));
            }
            for root in roots {
                starts.entry(root).or_default().push((index, 0));
            }
        }
    }
    // Key a visit by the paths inherited from its caller. All visits to the
    // same definition also receive the same locally scoped requests.
    let mut pending = HashMap::<&str, BTreeMap<Requests, usize>>::new();
    pending.entry(top).or_default().insert(vec![], 0);
    let mut next_id = 0;
    let mut visits = Vec::new();
    for block in blocks {
        let local = starts.remove(block.name.as_str()).unwrap_or_default();
        let groups = group_instances_by_source_name(block)?;
        for (mut requests, id) in pending.remove(block.name.as_str()).unwrap_or_default() {
            requests.extend_from_slice(&local);
            let mut children = BTreeMap::<usize, SelectedInstance>::new();
            let mut tails = HashMap::<&str, Requests>::new();
            for (request, step) in requests {
                let (rule, target) = targets[request];
                let site = target.path[step].as_str();
                let Some(group) = groups.get(site) else {
                    return Err(format!(
                        "path '{target}' matches no reachable instance at '{}.{site}'. Each step must match an explicit #[instance_name]",
                        block.name
                    ));
                };
                check_uniform_site(block, site, group)?;
                if step + 1 == target.path.len() {
                    for &index in &group.instance_indices {
                        children.entry(index).or_default().rules.push(rule);
                    }
                } else {
                    tails.entry(site).or_default().push((request, step + 1));
                }
            }
            for (index, inst) in block.instantiations.iter().enumerate() {
                if inst.kind != InstantiationKind::Block {
                    continue;
                }
                let mut inherited = inst
                    .source_name
                    .as_deref()
                    .and_then(|name| tails.get(name))
                    .cloned()
                    .unwrap_or_default();
                inherited.sort_unstable();
                let child = pending
                    .entry(&inst.block)
                    .or_default()
                    .entry(inherited)
                    .or_insert_with(|| {
                        next_id += 1;
                        next_id
                    });
                children.entry(index).or_default().nested = Some(*child);
            }
            visits.push((
                id,
                SelectedBlock {
                    block: block.name.clone(),
                    children,
                },
            ));
        }
    }
    if !pending.is_empty() {
        return Err("missing or out-of-order child in selected hierarchy".to_owned());
    }

    // Discard branches with no edits and number the survivors child-first.
    let mut remap = vec![None; visits.len()];
    let mut nodes = Vec::new();
    for (id, mut visit) in visits.into_iter().rev() {
        visit.children.retain(|_, child| {
            child.nested = child.nested.and_then(|i| remap[i]);
            child.nested.is_some() || !child.rules.is_empty()
        });
        if !visit.children.is_empty() {
            remap[id] = Some(nodes.len());
            nodes.push(visit);
        }
    }
    let root = remap[0].ok_or("no instance paths selected")?;
    Ok(Selection { root, nodes })
}

/// Work backwards from the final site. Each iteration finds the blocks
/// containing the complete suffix, so a partial match never starts a request.
/// Shared definitions and replicas need only one start per block.
fn unscoped_roots<'a>(
    sites: &HashMap<&str, Vec<(&'a str, &Instantiation)>>,
    path: &[String],
) -> HashSet<&'a str> {
    let mut roots = HashSet::new();
    for (step, site) in path.iter().enumerate().rev() {
        let Some(edges) = sites.get(site.as_str()) else {
            return HashSet::new();
        };
        roots = edges
            .iter()
            .filter(|(_, inst)| {
                step + 1 == path.len()
                    || (inst.kind == InstantiationKind::Block
                        && roots.contains(inst.block.as_str()))
            })
            .map(|&(parent, _)| parent)
            .collect();
        if roots.is_empty() {
            break;
        }
    }
    roots
}

/// One site must have a single implementation for all of its replicas.
pub(crate) fn check_uniform_site(
    block: &Block,
    site: &str,
    group: &InstanceGroup,
) -> Result<(), String> {
    let first = &block.instantiations[group.instance_indices[0]];
    for &index in &group.instance_indices {
        let inst = &block.instantiations[index];
        if inst.kind != InstantiationKind::Block {
            return Err(format!(
                "cannot select external instance '{}.{}'",
                block.name, inst.name
            ));
        }
        if inst.block != first.block {
            return Err(format!(
                "unimplemented: '{}.{site}' refers to different blocks '{}' and '{}'",
                block.name, first.block, inst.block
            ));
        }
    }
    Ok(())
}
