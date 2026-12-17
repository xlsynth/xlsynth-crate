// SPDX-License-Identifier: Apache-2.0

//! Lower checked BX `prove_validity!` rules to metadata on a PIR block.
//! This records declarations without adding hardware or proving them.
//!
//! For a block returning `struct Frame { word: (bool, u8) }`, the rule
//! `out.word.1 when out.word.0` lowers as follows:
//!
//! | BX path      | Checked indices | PIR port | PIR indices |
//! |--------------|-----------------|----------|-------------|
//! | `out.word.1` | `[0, 1]`        | `word`   | `[1]`       |
//! | `out.word.0` | `[0, 0]`        | `word`   | `[0]`       |
//!
//! Lowering splits the outer struct into output ports. The first index
//! selects the port; the remaining indices select fields within it.

use std::collections::HashMap;
use xlsynth_pir::validity::{SignalKind, SignalPath, ValidityRule};

use crate::check::{CheckedBlock, CheckedStmtKind, CheckedValidityPath, ValidityRoot};

/// Rewrite each payload and guard using the emitted port or register name.
/// A rule on the whole result, such as `out when enable`, expands to one
/// rule per output port with the same guard.
pub(crate) fn lower(block: &CheckedBlock) -> Vec<ValidityRule> {
    if block.validity.is_empty() {
        return Vec::new();
    }
    // A register sharing the name of a result port gets an IR suffix.
    let renamed: HashMap<_, _> = block
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            CheckedStmtKind::Reg {
                name,
                ir_name: Some(ir),
                ..
            } => Some((name, ir)),
            _ => None,
        })
        .collect();
    let signal = |path: &CheckedValidityPath| {
        let indices = path.indices.as_slice();
        let (kind, name, indices) = match &path.root {
            ValidityRoot::Input(name) => (SignalKind::Input, name, indices),
            ValidityRoot::Register(name) => (
                SignalKind::Register,
                renamed.get(name).copied().unwrap_or(name),
                indices,
            ),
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
