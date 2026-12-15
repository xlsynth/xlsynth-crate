// SPDX-License-Identifier: Apache-2.0

//! Payload validity declarations for IR passes. A declaration describes an
//! intended observation boundary. Consumers must prove it safe to exploit.

mod coverage;
mod infer;
mod sources;

pub use coverage::check_output_coverage;
pub use infer::infer_registers;

use std::cell::LazyCell;
use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::ir::{self, Block, NodeRef, Package, PackageMember, RegisterAccesses, Type};

/// Most blocks have no calls. When they do, index the package just once.
pub(crate) fn lookup_functions<'a>(package: &'a Package) -> impl Fn(&str) -> Option<&'a ir::Fn> {
    let functions = LazyCell::new(move || {
        package
            .members
            .iter()
            .filter_map(|member| match member {
                PackageMember::Function(f) => Some((f.name.as_str(), f)),
                PackageMember::Block(_) => None,
            })
            .collect::<HashMap<_, _>>()
    });
    move |name| functions.get(name).copied()
}

/// One payload and its one-bit guard, before or after resolving IR nodes.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValidityRule<P = SignalPath> {
    pub data: P,
    pub guard: P,
}

/// The block resource identified by a signal path.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignalKind {
    Input,
    Register,
    Output,
}

/// A block-local IR name followed by zero-based tuple projections. Names
/// survive graph compaction and IR printing, unlike node indices.
#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignalPath {
    pub kind: SignalKind,
    pub name: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub indices: Vec<usize>,
}

/// A value in the current graph. Apply the path's remaining tuple indices to
/// the input, register read, or value driving the output.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedPath<'a> {
    pub node: NodeRef,
    pub path: &'a SignalPath,
}

/// JSON sidecar keyed by the emitted block names. Standard XLS IR has no
/// syntax for these declarations.
pub type ValidityMap = BTreeMap<String, Vec<ValidityRule>>;

/// Borrow only the annotated blocks, in stable order for serialization.
pub fn catalog(package: &Package) -> BTreeMap<&str, &[ValidityRule]> {
    package
        .members
        .iter()
        .filter_map(|member| match member {
            PackageMember::Block(b) if !b.validity.is_empty() => {
                Some((b.name.as_str(), b.validity.as_slice()))
            }
            _ => None,
        })
        .collect()
}

/// Restore declarations for the listed blocks after parsing their IR. Check
/// all references before replacing any block's metadata.
pub fn attach(package: &mut Package, mut map: ValidityMap) -> Result<(), String> {
    let mut updates = Vec::new();
    for member in &mut package.members {
        if let PackageMember::Block(block) = member
            && let Some(rules) = map.remove(&block.name)
        {
            resolve(block, &rules).map_err(|e| format!("block '{}': {e}", block.name))?;
            updates.push((block, rules));
        }
    }
    if let Some(name) = map.keys().next() {
        return Err(format!("unknown validity block '{name}'"));
    }
    for (block, rules) in updates {
        block.validity = rules;
    }
    Ok(())
}

/// Bind in-memory or sidecar rules to a verified block. Re-resolve after any
/// graph rewrite. Shape checks alone cannot establish observability.
pub fn resolve<'a>(
    block: &Block,
    rules: &'a [ValidityRule],
) -> Result<Vec<ValidityRule<ResolvedPath<'a>>>, String> {
    if rules.is_empty() {
        return Ok(Vec::new());
    }
    resolve_with_registers(block, rules, &block.register_accesses())
}

/// Share the block's register index with state inference.
fn resolve_with_registers<'a>(
    block: &Block,
    rules: &'a [ValidityRule],
    registers: &RegisterAccesses<'_>,
) -> Result<Vec<ValidityRule<ResolvedPath<'a>>>, String> {
    // Sidecars and linked blocks can bypass frontend contract checks. A
    // payload covers its entire subtree, regardless of declaration order.
    let mut payloads = HashSet::new();
    for rule in rules {
        let path = &rule.data;
        if !payloads.insert((path.kind, path.name.as_str(), path.indices.as_slice())) {
            return Err(format!("duplicate validity payload {path:?}"));
        }
    }
    for rule in rules {
        let covered = |path: &SignalPath, n| {
            payloads.contains(&(path.kind, path.name.as_str(), &path.indices[..n]))
        };
        if (0..rule.data.indices.len()).any(|n| covered(&rule.data, n)) {
            return Err(format!("overlapping validity payload {:?}", rule.data));
        }
        if (0..=rule.guard.indices.len()).any(|n| covered(&rule.guard, n)) {
            return Err(format!(
                "validity guard must be unconditionally observable: {:?}",
                rule.guard
            ));
        }
    }
    let mut ports = HashMap::new();
    for port in block.input_ports() {
        ports.insert((SignalKind::Input, block.port_name(port)), port);
    }
    for port in block.output_ports() {
        ports.insert(
            (SignalKind::Output, block.port_name(port)),
            block.output_value(port),
        );
    }
    let bind = |path: &'a SignalPath| {
        let node = match path.kind {
            SignalKind::Register => registers.read(&path.name)?,
            kind => *ports
                .get(&(kind, path.name.as_str()))
                .ok_or_else(|| format!("unknown {kind:?} port '{}'", path.name))?,
        };
        let mut ty = block.get_node_ty(node);
        for &index in &path.indices {
            let Type::Tuple(fields) = ty else {
                return Err(format!(
                    "cannot project field {index} from {ty} in '{}'",
                    path.name
                ));
            };
            ty = fields
                .get(index)
                .ok_or_else(|| format!("field {index} out of bounds in '{}'", path.name))?;
        }
        Ok((ResolvedPath { node, path }, ty))
    };
    rules
        .iter()
        .map(|rule| {
            let (data, _) = bind(&rule.data)?;
            let (guard, ty) = bind(&rule.guard)?;
            if *ty != Type::Bits(1) {
                return Err(format!(
                    "validity guard '{}' must be bits[1], got {ty}",
                    guard.path.name
                ));
            }
            Ok(ValidityRule { data, guard })
        })
        .collect()
}
