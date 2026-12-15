// SPDX-License-Identifier: Apache-2.0

//! Map BX contracts to the actual ports emitted by block lowering.

use xlsynth_pir::validity::{SignalKind, SignalPath, ValidityRule};

use crate::check::{CheckedBlock, CheckedValidityPath, ValidityRoot};

/// Only the outermost result tuple is split into ports. Each remaining
/// projection is relative to the selected physical signal.
pub(super) fn lower(block: &CheckedBlock) -> Vec<ValidityRule> {
    let signal = |path: &CheckedValidityPath| {
        let indices = path.indices.as_slice();
        let (kind, name, indices) = match &path.root {
            ValidityRoot::Input(name) => (SignalKind::Input, name, indices),
            ValidityRoot::Output => {
                let (&index, rest) = indices.split_first().unwrap_or((&0, &[]));
                (SignalKind::Output, &block.output_ports[index].name, rest)
            }
        };
        SignalPath {
            kind,
            name: name.clone(),
            indices: indices.to_vec(),
        }
    };
    let mut rules = Vec::new();
    for rule in &block.validity {
        let guard = signal(&rule.guard);
        if rule.data.root == ValidityRoot::Output && rule.data.indices.is_empty() {
            // A guard on the whole result covers every physical output.
            for port in &block.output_ports {
                rules.push(ValidityRule {
                    data: SignalPath {
                        kind: SignalKind::Output,
                        name: port.name.clone(),
                        indices: Vec::new(),
                    },
                    guard: guard.clone(),
                });
            }
        } else {
            rules.push(ValidityRule {
                data: signal(&rule.data),
                guard,
            });
        }
    }
    rules
}
