// SPDX-License-Identifier: Apache-2.0

//! Track the register fields behind guarded outputs. Inference can propose
//! a single source; proof preparation checks coverage of every source.

use std::collections::{HashMap, HashSet};

use super::sources::{Field, Sources, analysis_view, leaves};
use super::{SignalKind, SignalPath, lookup_functions};
use crate::ir::{Block, NodePayload, Package, RegisterAccesses};

/// Summarize state contributing to a value without storing a growing
/// register set at every gate. Retain a witness even for mixed cones.
#[derive(Default)]
struct StateUse {
    has_state: bool,
    first_uncovered: Option<Field>,
    multiple: bool,
}

impl StateUse {
    fn include(&mut self, field: &Field) {
        self.has_state = true;
        if self.first_uncovered.get_or_insert_with(|| field.clone()) != field {
            self.multiple = true;
        }
    }
}

/// Memoize by selected field, not just node: neighboring tuple elements may
/// have different guards. During inference all fields are initially unknown;
/// proof preparation instead checks the rules actually present on the block.
#[derive(Default)]
pub(super) struct StateCones {
    covered: HashSet<Field>,
    cache: HashMap<Field, StateUse>,
}

impl StateCones {
    /// A transformation is not a wire. Infer through one only when the
    /// sole source of state is conditionally written and can retain stale
    /// contents. Never guess between several contributors.
    pub fn payload(
        &mut self,
        sources: &Sources<'_>,
        registers: &RegisterAccesses<'_>,
        data: Field,
    ) -> Option<Field> {
        let block = sources.block;
        if data.is_register(block) {
            return Some(data);
        }
        let usage = self.analyze(sources, &data);
        if usage.multiple {
            return None;
        }
        let saved = usage.first_uncovered.as_ref()?;
        let NodePayload::RegisterRead { register } = &block.get_node(saved.node).payload else {
            return None;
        };
        let write = registers.unique_write(register).ok()?;
        let NodePayload::RegisterWrite {
            load_enable: Some(enable),
            ..
        } = block.get_node(write).payload
        else {
            return None;
        };
        sources.enable(enable).map(|_| saved.clone())
    }

    /// Walk the combinational cone in postorder, stopping at register reads.
    /// Sharing the cache across output rules bounds work on reconvergent paths.
    fn analyze(&mut self, sources: &Sources<'_>, root: &Field) -> &StateUse {
        let block = sources.block;
        let mut pending = vec![(root.clone(), None::<Vec<Field>>)];
        while let Some((field, args)) = pending.pop() {
            if self.cache.contains_key(&field) {
                continue;
            }
            let mut state = StateUse::default();
            if field.is_register(block) {
                state.has_state = true;
                leaves(
                    block.get_node_ty(field.node),
                    &field.indices,
                    |indices, _| {
                        let leaf = Field {
                            node: field.node,
                            indices: indices.to_vec(),
                        };
                        if !self.covered.contains(&leaf) {
                            state.include(&leaf);
                        }
                    },
                );
            } else if let Some(args) = args {
                for arg in args {
                    let source = &self.cache[&arg];
                    state.has_state |= source.has_state;
                    state.multiple |= source.multiple;
                    if let Some(register) = &source.first_uncovered {
                        state.include(register);
                    }
                }
            } else if matches!(
                block.get_node(field.node).payload,
                NodePayload::InstantiationOutput { .. }
            ) {
                // Another source of state may appear after flattening.
                state.multiple = true;
            } else if !sources.is_constant(&field) {
                let args = sources.dependencies(&field);
                if !args.is_empty() {
                    pending.push((field, Some(args.clone())));
                    pending.extend(args.into_iter().map(|arg| (arg, None)));
                    continue;
                }
            }
            self.cache.insert(field, state);
        }
        &self.cache[root]
    }
}

/// Include projections in diagnostics: a neighboring tuple field can
/// already be covered even when this one is not.
fn field_name(path: &SignalPath) -> String {
    let mut name = path.name.clone();
    for index in &path.indices {
        name.push('.');
        name.push_str(&index.to_string());
    }
    name
}

/// Check the final flattened relation before building a validity proof.
/// A state-backed guard can revalidate an old payload. Requiring an unknown
/// payload source to start equal would silently remove that counterexample.
/// Do not reject ordinary IR emission: declarations alone are not proofs.
pub fn check_output_coverage(package: &Package, block: &Block) -> Result<(), String> {
    if block.registers.is_empty()
        || !block
            .validity
            .iter()
            .any(|rule| rule.data.kind == SignalKind::Output)
    {
        super::resolve(block, &block.validity)?;
        return Ok(());
    }
    let view = analysis_view(block, lookup_functions(package))?;
    let rules = super::resolve(&view, &view.validity)?;
    let sources = Sources::new(&view);
    let mut cones = StateCones::default();
    for rule in &rules {
        let guard = sources.field(rule.guard.node, &rule.guard.path.indices);
        if guard.is_register(&view) {
            // A guard is always observable, even if it also feeds a payload.
            cones.covered.insert(guard);
        }
        if rule.data.path.kind == SignalKind::Register {
            let data = &rule.data;
            leaves(
                view.get_node_ty(data.node),
                &data.path.indices,
                |indices, _| {
                    cones.covered.insert(sources.field(data.node, indices));
                },
            );
        }
    }
    for rule in rules {
        if rule.data.path.kind != SignalKind::Output {
            continue;
        }
        let guard = sources.field(rule.guard.node, &rule.guard.path.indices);
        if !cones.analyze(&sources, &guard).has_state {
            continue;
        }
        let data = sources.field(rule.data.node, &rule.data.path.indices);
        if let Some(field) = &cones.analyze(&sources, &data).first_uncovered {
            let register = field.clone().register_path(&view);
            return Err(format!(
                "incomplete validity coverage for output '{}': cannot infer a guard for register '{}'; expose the payload and guard directly or supply matching input rules",
                field_name(rule.data.path),
                field_name(&register),
            ));
        }
    }
    Ok(())
}
