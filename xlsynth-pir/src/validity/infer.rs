// SPDX-License-Identifier: Apache-2.0

//! Infer a candidate state relation from the observation boundary. Nothing
//! here assumes that the block actually preserves it: that is the job of the
//! same paired transition that checks output agreement.

use std::collections::{HashMap, HashSet};
use std::hash::Hash;

use super::coverage::StateCones;
use super::sources::{Field, Sources, analysis_view, leaves};
use super::{ResolvedPath, SignalKind, ValidityRule, resolve_with_registers};
use crate::ir::{self, Block, NodePayload, NodeRef, RegisterAccesses, Type};
use crate::ir_utils::operands;

/// A register field sampling a value on an enabled edge.
struct Capture {
    target: Field,
    enable: Option<Field>,
}

/// A combinational result inherits a guard only if all its nonconstant
/// operands have that guard. Each operand edge is processed at most once.
#[derive(Default)]
struct Join {
    remaining: usize,
    guard: Option<Field>,
}

impl Join {
    /// A missing or differently guarded operand leaves an outstanding
    /// requirement, so the result cannot inherit the first operand's guard.
    fn accepts(&mut self, guard: &Field) -> bool {
        if self.guard.get_or_insert_with(|| guard.clone()) != guard {
            return false;
        }
        self.remaining -= 1;
        self.remaining == 0
    }
}

/// Wiring of the register write cones in one unchanged block. A payload can
/// fan out, but the guard must be sampled unmodified and unambiguously.
#[derive(Default)]
struct Wiring {
    writes: HashMap<Field, Vec<Capture>>,
    copies: HashMap<(Field, Option<Field>), Option<Field>>,
    users: HashMap<Field, Vec<NodeRef>>,
    joins: HashMap<NodeRef, Join>,
}

/// Never choose between different candidates based on declaration order.
fn record_unique<K: Eq + Hash>(map: &mut HashMap<K, Option<Field>>, key: K, value: Field) {
    map.entry(key)
        .and_modify(|old| {
            if old.as_ref() != Some(&value) {
                *old = None;
            }
        })
        .or_insert(Some(value));
}

impl Wiring {
    /// Index registers by source and load enable. Reset is intentionally
    /// left to the proof, which checks both levels of the physical reset.
    fn new(sources: &Sources<'_>, registers: &RegisterAccesses<'_>) -> Self {
        let block = sources.block;
        let mut wiring = Self::default();
        for reg in &block.registers {
            let (Ok(read), Ok(write)) =
                (registers.read(&reg.name), registers.unique_write(&reg.name))
            else {
                continue;
            };
            let NodePayload::RegisterWrite {
                arg, load_enable, ..
            } = block.get_node(write).payload
            else {
                unreachable!("register write index");
            };
            let enable = load_enable.and_then(|node| sources.enable(node));
            leaves(&reg.ty, &[], |indices, ty| {
                let target = Field {
                    node: read,
                    indices: indices.to_vec(),
                };
                let source = sources.field(arg, indices);
                // A folded constant (e.g. x == x) can still have operands
                // in the physical graph. None should propagate a guard.
                if sources.is_constant(&source) {
                    return;
                }
                if *ty == Type::Bits(1) {
                    record_unique(
                        &mut wiring.copies,
                        (source.clone(), enable.clone()),
                        target.clone(),
                    );
                }
                wiring.writes.entry(source).or_default().push(Capture {
                    target,
                    enable: enable.clone(),
                });
            });
        }
        wiring.index_computations(sources);
        wiring
    }

    /// Work backwards from register inputs, visiting shared computations
    /// only once. Do not cross register boundaries or assume a particular
    /// field of an opaque tuple-producing operation is a wire.
    fn index_computations(&mut self, sources: &Sources<'_>) {
        let block = sources.block;
        let mut pending: Vec<_> = self.writes.keys().cloned().collect();
        while let Some(field) = pending.pop() {
            if !field.indices.is_empty() || self.joins.contains_key(&field.node) {
                continue;
            }
            let mut join = Join::default();
            for arg in operands(&block.get_node(field.node).payload) {
                let source = sources.field(arg, &[]);
                if sources.is_constant(&source) {
                    continue;
                }
                join.remaining += 1;
                pending.push(source.clone());
                self.users.entry(source).or_default().push(field.node);
            }
            self.joins.insert(field.node, join);
        }
    }
}

/// Existing rules seed the worklist. Preserve imported state rules and keep
/// guard fields observable, even when two different ports alias one register.
#[derive(Default)]
struct Inference {
    pending: Vec<ValidityRule<Field>>,
    fixed: HashSet<Field>,
    guards: HashSet<Field>,
    inferred: HashMap<Field, Field>,
}

impl Inference {
    /// Input contracts propagate forward. A directly exposed (valid, data)
    /// register pair also identifies stale state without an input contract.
    fn seed(
        sources: &Sources<'_>,
        registers: &RegisterAccesses<'_>,
        rules: Vec<ValidityRule<ResolvedPath<'_>>>,
    ) -> Self {
        let block = sources.block;
        let mut state = Self::default();
        let mut cones = StateCones::default();
        let mut outputs = HashMap::new();
        for rule in rules {
            let data = rule.data;
            let guard = sources.field(rule.guard.node, &rule.guard.path.indices);
            let output = data.path.kind == SignalKind::Output;
            if output && !guard.is_register(block) {
                continue;
            }
            state.guards.insert(guard.clone());
            leaves(
                block.get_node_ty(data.node),
                &data.path.indices,
                |indices, _| {
                    let data = sources.field(data.node, indices);
                    if output {
                        if let Some(payload) = cones.payload(sources, registers, data) {
                            record_unique(&mut outputs, payload, guard.clone());
                        }
                    } else {
                        state.fixed.insert(data.clone());
                        state.pending.push(ValidityRule {
                            data,
                            guard: guard.clone(),
                        });
                    }
                },
            );
        }
        for (data, guard) in outputs {
            if let Some(guard) = guard {
                state.propose(&data, &guard);
            }
        }
        state
    }

    /// Reserve roles before propagating a pair. A swap can suggest the
    /// reverse of an observed pair. Dropping both would require equal
    /// data in the premise and hide corruption of the next valid bit.
    fn propose(&mut self, data: &Field, guard: &Field) {
        let is_payload = |field| self.fixed.contains(field) || self.inferred.contains_key(field);
        if data == guard || self.guards.contains(data) || is_payload(data) || is_payload(guard) {
            return;
        }
        self.inferred.insert(data.clone(), guard.clone());
        self.guards.insert(guard.clone());
        self.pending.push(ValidityRule {
            data: data.clone(),
            guard: guard.clone(),
        });
    }

    /// Follow computations and simultaneous payload/guard captures until
    /// there are no more newly guarded values.
    fn propagate(&mut self, mut wiring: Wiring) {
        while let Some(ValidityRule { data, guard }) = self.pending.pop() {
            if let Some(users) = wiring.users.get(&data) {
                for &node in users {
                    let join = wiring.joins.get_mut(&node).expect("indexed computation");
                    if join.accepts(&guard) {
                        self.pending.push(ValidityRule {
                            data: Field {
                                node,
                                indices: Vec::new(),
                            },
                            guard: guard.clone(),
                        });
                    }
                }
            }
            if let Some(sinks) = wiring.writes.get(&data) {
                for sink in sinks {
                    let key = (guard.clone(), sink.enable.clone());
                    if let Some(Some(valid)) = wiring.copies.get(&key) {
                        self.propose(&sink.target, valid);
                    }
                }
            }
        }
    }
}

/// Infer register guards using the verified block and its callees. Only
/// physical paths leave the analysis view: neither the proof transition nor
/// the emitted hardware is rewritten. Repeat after flattening instances to
/// follow newly connected paths. Consumers must prove the proposed relation.
pub fn infer_registers<'f>(
    block: &mut Block,
    get_fn: impl Fn(&str) -> Option<&'f ir::Fn>,
) -> Result<(), String> {
    if block.validity.is_empty() {
        return Ok(());
    }
    if block.registers.is_empty() {
        super::resolve(block, &block.validity)?;
        return Ok(());
    }
    let view = analysis_view(block, get_fn)?;
    let registers = view.register_accesses();
    let rules = resolve_with_registers(&view, &view.validity, &registers)?;
    let sources = Sources::new(&view);
    let mut state = Inference::seed(&sources, &registers, rules);
    if state.pending.is_empty() {
        return Ok(());
    }
    state.propagate(Wiring::new(&sources, &registers));
    let mut inferred: Vec<_> = state
        .inferred
        .into_iter()
        .map(|(data, guard)| ValidityRule {
            data: data.register_path(&view),
            guard: guard.register_path(&view),
        })
        .collect();
    inferred.sort_by(|a, b| (&a.data.name, &a.data.indices).cmp(&(&b.data.name, &b.data.indices)));
    block.validity.extend(inferred);
    Ok(())
}
