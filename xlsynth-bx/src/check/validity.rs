// SPDX-License-Identifier: Apache-2.0

//! Resolve validity declarations in the source namespace of a concrete block.

use std::collections::{BTreeMap, BTreeSet};
use xlsynth_pir::validity::{SignalKind, ValidityRule};

use super::{BlockInterface, CheckFailure, StructTable, compatible};
use crate::ast::{Block, Type, ValidityPath};
use crate::typed::{CheckedValidityPath, ValidityRoot};

/// Check port contracts and optional state lemmas before lowering.
pub(super) fn check(
    block: &Block,
    interface: &BlockInterface,
    registers: &BTreeMap<String, Type>,
    structs: &StructTable,
) -> Result<Vec<ValidityRule<CheckedValidityPath>>, CheckFailure> {
    if block.validity.is_empty() {
        return Ok(Vec::new());
    }
    let inputs: BTreeMap<_, _> = interface
        .params
        .iter()
        .map(|p| (p.name.as_str(), &p.ty))
        .collect();
    let error = |path: &ValidityPath, message: &str| {
        CheckFailure::in_body(
            &block.name,
            Some(path.span),
            format!("prove_validity! path '{path}': {message}"),
        )
    };
    let resolve = |path: &ValidityPath| {
        let name = path.root.as_str();
        let (root, mut ty) = if name == "out" {
            if inputs.contains_key(name) || registers.contains_key(name) {
                return Err(error(path, "'out' is ambiguous with the block result"));
            }
            (ValidityRoot::Output, &interface.result)
        } else if let Some(&ty) = inputs.get(name) {
            (ValidityRoot::Input(name.to_owned()), ty)
        } else if let Some(ty) = registers.get(name) {
            (ValidityRoot::Register(name.to_owned()), ty)
        } else {
            return Err(error(path, "expected a data input, register, or 'out'"));
        };
        let mut indices = Vec::with_capacity(path.fields.len());
        for field in &path.fields {
            let projection = structs.field(ty, field).map_err(|e| error(path, &e))?;
            indices.push(projection.index);
            ty = projection.ty;
        }
        Ok(CheckedValidityPath {
            root,
            indices,
            ty: ty.clone(),
        })
    };

    let mut rules = Vec::with_capacity(block.validity.len());
    for rule in &block.validity {
        let data = resolve(&rule.data)?;
        let guard = resolve(&rule.guard)?;
        match (rule.kind, &data.root) {
            (SignalKind::Input, ValidityRoot::Input(_)) => {
                if !matches!(guard.root, ValidityRoot::Input(_)) {
                    return Err(error(&rule.guard, "an input guard must be a data input"));
                }
            }
            (SignalKind::Register, ValidityRoot::Register(_)) => {
                if !matches!(guard.root, ValidityRoot::Register(_)) {
                    return Err(error(&rule.guard, "a state guard must be a register"));
                }
            }
            (SignalKind::Output, ValidityRoot::Output) => {
                if matches!(guard.root, ValidityRoot::Register(_)) {
                    return Err(error(&rule.guard, "an output guard must be a port"));
                }
            }
            (SignalKind::Input, ValidityRoot::Register(_)) => {
                return Err(error(
                    &rule.data,
                    "register payloads require the 'state' prefix",
                ));
            }
            (SignalKind::Input, _) => return Err(error(&rule.data, "expected an input payload")),
            (SignalKind::Register, _) => {
                return Err(error(&rule.data, "expected a register payload"));
            }
            (SignalKind::Output, _) => return Err(error(&rule.data, "expected an output payload")),
        }
        if !compatible(&guard.ty, &Type::Bool) {
            return Err(error(
                &rule.guard,
                &format!("guard must be bool, got {}", guard.ty),
            ));
        }
        rules.push(ValidityRule { data, guard });
    }

    // A payload covers its entire subtree. Check prefixes against all rules
    // so neither rule order nor a field projection can hide a guarded guard.
    let mut payloads = BTreeSet::new();
    for (rule, source) in rules.iter().zip(&block.validity) {
        if !payloads.insert((&rule.data.root, rule.data.indices.as_slice())) {
            return Err(error(&source.data, "duplicate payload"));
        }
    }
    for (rule, source) in rules.iter().zip(&block.validity) {
        let covered = |path: &CheckedValidityPath, len| {
            payloads.contains(&(&path.root, &path.indices[..len]))
        };
        if (0..rule.data.indices.len()).any(|i| covered(&rule.data, i)) {
            return Err(error(&source.data, "a parent payload already has a guard"));
        }
        if (0..=rule.guard.indices.len()).any(|i| covered(&rule.guard, i)) {
            return Err(error(
                &source.guard,
                "a guard must be unconditionally observable",
            ));
        }
    }
    Ok(rules)
}
