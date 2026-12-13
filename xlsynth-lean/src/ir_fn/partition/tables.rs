// SPDX-License-Identifier: Apache-2.0

//! Build an ordered selection table as its entries become available.
//! Otherwise a single late select keeps every case alive through all
//! intervening leaves. Each piece prepends its entries to a list tail so
//! composing two pieces preserves order without copying the first list.

use std::collections::{BTreeSet, HashMap};
use xlsynth_pir::ir::{Fn as IrFn, NodePayload as P, NodeRef};
use xlsynth_pir::ir_utils::operands;

use super::Field;
use crate::local_expr::select_fallback;

const ITEMS_PER_PIECE: usize = 32;

enum Content {
    Items(Vec<NodeRef>),
    Append(usize, usize),
}

/// A consecutive range of cases and the first leaf that can build it.
struct Piece {
    select: NodeRef,
    leaf: usize,
    content: Content,
}

/// Locates each selection's root and the pieces produced in each leaf.
#[derive(Default)]
pub(super) struct Tables {
    pieces: Vec<Piece>,
    roots: HashMap<usize, usize>,
    // Empty when there are no long selects.
    made: Vec<Vec<usize>>,
}

impl Tables {
    pub(super) fn new(f: &IrFn, leaves: &[Vec<NodeRef>]) -> Self {
        let mut tables = Self::default();
        let mut by_cases = HashMap::new();
        let mut placed = Vec::new();
        for &r in leaves.iter().flatten() {
            let cases = match &f.get_node(r).payload {
                P::Sel { cases, .. }
                | P::PrioritySel { cases, .. }
                | P::OneHotSel { cases, .. } => cases,
                _ => continue,
            };
            if cases.len() <= ITEMS_PER_PIECE {
                continue;
            }
            if placed.is_empty() {
                placed.resize(f.nodes.len(), 0);
                for (index, nodes) in leaves.iter().enumerate() {
                    for node in nodes {
                        placed[node.index] = index;
                    }
                }
                tables.made.resize_with(leaves.len(), Vec::new);
            }
            // Masks and defaults belong to the consumer. Identical ordered
            // wires have the same type and become available together, so
            // their producer only needs to return one list.
            let id = *by_cases
                .entry(cases.as_slice())
                .or_insert_with(|| tables.add(r, cases, &placed));
            tables.roots.insert(r.index, id);
        }
        tables
    }

    pub(super) fn select(&self, piece: usize) -> NodeRef {
        self.pieces[piece].select
    }

    pub(super) fn root(&self, node: NodeRef) -> Option<Field> {
        self.roots.get(&node.index).copied().map(Field::Table)
    }

    fn add(&mut self, select: NodeRef, arms: &[NodeRef], placed: &[usize]) -> usize {
        let count = arms.len().div_ceil(ITEMS_PER_PIECE);
        let (leaf, content) = if count == 1 {
            (
                arms.iter().map(|r| placed[r.index]).max().unwrap(),
                Content::Items(arms.to_vec()),
            )
        } else {
            let (left, right) = arms.split_at(ITEMS_PER_PIECE * (count / 2));
            let a = self.add(select, left, placed);
            let b = self.add(select, right, placed);
            (
                self.pieces[a].leaf.max(self.pieces[b].leaf),
                Content::Append(a, b),
            )
        };
        let id = self.pieces.len();
        self.pieces.push(Piece {
            select,
            leaf,
            content,
        });
        self.made[leaf].push(id);
        id
    }

    // A piece used within its own leaf is inlined. Only an escaping
    // piece needs an output slot in the generated definition.
    pub(super) fn collect_outputs(
        &self,
        leaf: usize,
        live: &mut BTreeSet<Field>,
        output: &mut Vec<Field>,
        reads: &mut BTreeSet<Field>,
    ) {
        let Some(pieces) = self.made.get(leaf) else {
            return;
        };
        for &i in pieces {
            if live.remove(&Field::Table(i)) {
                output.push(Field::Table(i));
                self.require(i, leaf, reads);
            }
        }
    }

    pub(super) fn collect_operands(
        &self,
        f: &IrFn,
        r: NodeRef,
        leaf: usize,
        reads: &mut BTreeSet<Field>,
    ) {
        let op = &f.get_node(r).payload;
        if let Some(&root) = self.roots.get(&r.index) {
            let (selector, fallback) = match op {
                P::Sel {
                    selector,
                    cases,
                    default,
                } => (*selector, select_fallback(*default, cases)),
                P::PrioritySel {
                    selector, default, ..
                } => (*selector, *default),
                P::OneHotSel { selector, .. } => (*selector, None),
                _ => unreachable!("only selectors own case tables"),
            };
            reads.insert(Field::from(selector));
            if let Some(r) = fallback {
                reads.insert(Field::from(r));
            }
            self.require(root, leaf, reads);
        } else {
            reads.extend(operands(op).iter().copied().map(Field::from));
        }
    }

    fn require(&self, i: usize, leaf: usize, live: &mut BTreeSet<Field>) {
        let piece = &self.pieces[i];
        if piece.leaf < leaf {
            live.insert(Field::Table(i));
        } else {
            assert_eq!(piece.leaf, leaf);
            match &piece.content {
                Content::Items(items) => live.extend(items.iter().copied().map(Field::from)),
                Content::Append(a, b) => {
                    self.require(*a, leaf, live);
                    self.require(*b, leaf, live);
                }
            }
        }
    }

    pub(super) fn render(
        &self,
        field: Field,
        incoming: &impl Fn(Field) -> Option<String>,
        local: &impl Fn(NodeRef) -> String,
    ) -> String {
        if let Some(value) = incoming(field) {
            return value;
        }
        let again = |w| self.render(w, incoming, local);
        match field {
            Field::Source(index) => local(NodeRef { index }),
            Field::Table(i) => match &self.pieces[i].content {
                Content::Items(items) => format!(
                    "(fun tail => {} :: tail)",
                    items
                        .iter()
                        .map(|r| again((*r).into()))
                        .collect::<Vec<_>>()
                        .join(" :: ")
                ),
                Content::Append(a, b) => format!(
                    "(fun tail => {} ({} tail))",
                    again(Field::Table(*a)),
                    again(Field::Table(*b))
                ),
            },
        }
    }
}
