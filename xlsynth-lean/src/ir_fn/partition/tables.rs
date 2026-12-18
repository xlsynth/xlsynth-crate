// SPDX-License-Identifier: Apache-2.0

//! Build an ordered selection table as its entries become available.
//! Otherwise a single late select keeps every case alive through all
//! intervening leaves. Each piece prepends its entries to a list tail so
//! composing two pieces preserves order without copying the first list.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

use xlsynth_pir::ir::{Fn as IrFn, NodePayload as P, NodeRef};
use xlsynth_pir::ir_utils::operands;

use super::{Field, GROUPS_PER_LEAF, declare_segment, segment_body};
use crate::local_expr::{LocalRenderer, select_fallback};

const ITEMS_PER_PIECE: usize = 32;
// A single lookup can concentrate thousands of cases in a short leaf.
const INLINE_ITEMS: usize = GROUPS_PER_LEAF * ITEMS_PER_PIECE;

fn prepend(items: &[NodeRef], mut name: impl FnMut(NodeRef) -> String) -> String {
    let mut expr = String::from("(fun tail => ");
    for &r in items {
        write!(expr, "{} :: ", name(r)).unwrap();
    }
    expr.push_str("tail)");
    expr
}

/// Only a finished table is an array. A shared builder can supply a
/// complete lookup and still prepend the same entries to a longer table.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum Content<'a> {
    Items(&'a [NodeRef]),
    Append(usize, usize),
    Finish(usize),
}

/// A consecutive range of cases and the first leaf that can build it.
struct Piece<'a> {
    select: NodeRef,
    leaf: usize,
    content: Content<'a>,
    uses: usize,
}

/// The actual operands of an outlined list builder, in parameter order.
struct Builder {
    name: String,
    args: Vec<NodeRef>,
}

/// Locates each selection's root and the pieces produced in each leaf.
#[derive(Default)]
pub(super) struct Tables<'a> {
    pieces: Vec<Piece<'a>>,
    roots: HashMap<usize, usize>,
    made: Vec<Vec<usize>>,
    bind_locally: Vec<bool>,
    builders: HashMap<usize, Builder>,
}

impl<'a> Tables<'a> {
    pub(super) fn new(f: &'a IrFn, leaves: &[impl AsRef<[NodeRef]>]) -> Self {
        let mut tables = Self::default();
        // Masks and defaults belong to the consumer. Group only identical
        // ordered wires, in first-use order to keep output deterministic.
        let mut selections: Vec<(&[NodeRef], Vec<NodeRef>)> = Vec::new();
        let mut by_cases = HashMap::new();
        for &r in leaves.iter().flat_map(|leaf| leaf.as_ref()) {
            let cases = match &f.get_node(r).payload {
                P::Sel { cases, .. }
                | P::PrioritySel { cases, .. }
                | P::OneHotSel { cases, .. } => cases,
                _ => continue,
            };
            if cases.len() <= ITEMS_PER_PIECE {
                continue;
            }
            let id = *by_cases.entry(cases.as_slice()).or_insert_with(|| {
                selections.push((cases, Vec::new()));
                selections.len() - 1
            });
            selections[id].1.push(r);
        }
        if selections.is_empty() {
            return tables;
        }
        // Keep ordinary array syntax for a small isolated lookup.
        if leaves.len() == 1
            && let [(cases, users)] = selections.as_slice()
            && users.len() == 1
            && cases.len() <= INLINE_ITEMS
        {
            return tables;
        }
        let mut placed = Vec::new();
        if leaves.len() > 1 {
            placed.resize(f.nodes.len(), 0);
            for (index, nodes) in leaves.iter().enumerate() {
                for node in nodes.as_ref() {
                    placed[node.index] = index;
                }
            }
        }
        tables.made.resize_with(leaves.len(), Vec::new);
        let mut shared = (selections.len() > 1).then(HashMap::new);
        for (cases, users) in selections {
            let r = users[0];
            let mut id = tables.add(r, cases, &placed, &mut shared);
            if users.len() > 1 {
                tables.pieces[id].uses += 1;
                id = tables.push(r, tables.pieces[id].leaf, Content::Finish(id));
            }
            tables.pieces[id].uses += users.len();
            for user in users {
                tables.roots.insert(user.index, id);
            }
        }
        tables.bind_locally = tables.local_bindings();
        tables
    }

    /// Two selectors can share thousands of pieces in a single leaf.
    /// Bound the extra nested lets independently of the IR operation count.
    /// Prefer finished arrays, then parents (created after their children).
    /// The remaining pieces stay in the balanced expression.
    fn local_bindings(&self) -> Vec<bool> {
        let mut bind = vec![false; self.pieces.len()];
        for made in &self.made {
            let repeated = made
                .iter()
                .rev()
                .copied()
                .filter(|&i| self.pieces[i].uses > 1);
            let finished = |i: usize| matches!(self.pieces[i].content, Content::Finish(_));
            let arrays = repeated.clone().filter(|&i| finished(i));
            let builders = repeated.filter(|&i| !finished(i));
            for i in arrays.chain(builders).take(GROUPS_PER_LEAF) {
                bind[i] = true;
            }
        }
        bind
    }

    /// Bound how many list constructors Lean must compile in one definition.
    /// The only arguments are already computed case wires. Arithmetic and
    /// each original call remain in place for proofs that inspect them.
    pub(super) fn declare(&mut self, f: &IrFn, ns: &str, out: &mut String) {
        let mut definitions = HashMap::new();
        for pieces in &self.made {
            if pieces.len() <= GROUPS_PER_LEAF {
                continue;
            }
            let entries = pieces.iter().filter_map(|&i| match self.pieces[i].content {
                Content::Items(items) => Some((i, items)),
                Content::Append(..) | Content::Finish(_) => None,
            });
            // A shared piece without a local name can expand more than
            // once. In that case counting distinct entries understates
            // the number of constructors, so outline the builders too.
            let expanded = pieces
                .iter()
                .any(|&i| self.pieces[i].uses > 1 && !self.bind_locally[i]);
            let count = entries.clone().map(|(_, items)| items.len()).sum::<usize>();
            if !expanded && count <= INLINE_ITEMS {
                continue;
            }
            for (i, items) in entries {
                let mut args = Vec::new();
                let term = prepend(items, |r| {
                    let p = args.iter().position(|&a| a == r).unwrap_or_else(|| {
                        args.push(r);
                        args.len() - 1
                    });
                    format!("p{p}")
                });
                let ty = LocalRenderer::Function.lean_type(&f.get_node(items[0]).ty);
                let list = format!("List ({ty})");
                let body = segment_body(&list, &list, &term);
                let name = definitions.entry(body).or_insert_with_key(|body| {
                    let name = format!("{ns}.xls_cases_{i}");
                    let params = (0..args.len())
                        .map(|j| format!("p{j}"))
                        .collect::<Vec<_>>()
                        .join(" ");
                    declare_segment(out, &format!("{name} ({params} : {ty})"), body);
                    name
                });
                self.builders.insert(
                    i,
                    Builder {
                        name: name.clone(),
                        args,
                    },
                );
            }
        }
    }

    pub(super) fn ty(&self, i: usize, f: &IrFn) -> String {
        let piece = &self.pieces[i];
        let item = LocalRenderer::Function.lean_type(&f.get_node(piece.select).ty);
        match piece.content {
            Content::Finish(_) => format!("Array ({item})"),
            Content::Items(_) | Content::Append(..) => format!("(List ({item}) → List ({item}))"),
        }
    }

    fn add(
        &mut self,
        select: NodeRef,
        arms: &'a [NodeRef],
        placed: &[usize],
        shared: &mut Option<HashMap<Content<'a>, usize>>,
    ) -> usize {
        let count = arms.len().div_ceil(ITEMS_PER_PIECE);
        let content = if count == 1 {
            Content::Items(arms)
        } else {
            let (left, right) = arms.split_at(ITEMS_PER_PIECE * (count / 2));
            let a = self.add(select, left, placed, shared);
            let b = self.add(select, right, placed, shared);
            Content::Append(a, b)
        };
        if let Some(index) = shared {
            let id = *index.entry(content).or_insert(self.pieces.len());
            if id < self.pieces.len() {
                return id;
            }
        }
        let leaf = match content {
            Content::Items(_) if placed.is_empty() => 0,
            Content::Items(items) => items.iter().map(|r| placed[r.index]).max().unwrap(),
            Content::Append(a, b) => {
                self.pieces[a].uses += 1;
                self.pieces[b].uses += 1;
                self.pieces[a].leaf.max(self.pieces[b].leaf)
            }
            Content::Finish(_) => unreachable!("only complete tables become arrays"),
        };
        self.push(select, leaf, content)
    }

    fn push(&mut self, select: NodeRef, leaf: usize, content: Content<'a>) -> usize {
        let id = self.pieces.len();
        self.pieces.push(Piece {
            select,
            leaf,
            content,
            uses: 0,
        });
        self.made[leaf].push(id);
        id
    }

    // Only pieces needed by later leaves require output slots.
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
                Content::Finish(builder) => self.require(*builder, leaf, live),
                Content::Items(items) => live.extend(items.iter().copied().map(Field::from)),
                Content::Append(a, b) => {
                    self.require(*a, leaf, live);
                    self.require(*b, leaf, live);
                }
            }
        }
    }

    pub(super) fn bindings<'b>(
        &'b self,
        f: &'b IrFn,
        values: BTreeMap<Field, String>,
        local: &'b dyn Fn(NodeRef) -> String,
    ) -> Bindings<'b> {
        Bindings {
            f,
            tables: self,
            values,
            local,
        }
    }
}

/// Wires and shared tables visible in one Lean definition. Name a shared
/// table at its first lookup or when returning it from its producer. All
/// its case wires are in scope then, including results of distinct calls.
pub(super) struct Bindings<'a> {
    f: &'a IrFn,
    tables: &'a Tables<'a>,
    values: BTreeMap<Field, String>,
    local: &'a dyn Fn(NodeRef) -> String,
}

impl Bindings<'_> {
    pub(super) fn source(&self, r: NodeRef) -> String {
        self.values
            .get(&Field::from(r))
            .cloned()
            .unwrap_or_else(|| (self.local)(r))
    }

    pub(super) fn array(&mut self, r: NodeRef, out: &mut String, sep: &str) -> Option<String> {
        let &id = self.tables.roots.get(&r.index)?;
        let value = self.table(id, out, sep);
        Some(match self.tables.pieces[id].content {
            Content::Finish(_) => value,
            Content::Items(_) | Content::Append(..) => format!("(List.toArray ({value} []))"),
        })
    }

    pub(super) fn output(&mut self, field: Field, out: &mut String) -> String {
        match field {
            Field::Source(index) => self.source(NodeRef { index }),
            Field::Table(i) => self.table(i, out, "\n  "),
        }
    }

    fn table(&mut self, i: usize, out: &mut String, sep: &str) -> String {
        if let Some(value) = self.values.get(&Field::Table(i)) {
            return value.clone();
        }
        let piece = &self.tables.pieces[i];
        let expr = match piece.content {
            Content::Items(items) => {
                if let Some(builder) = self.tables.builders.get(&i) {
                    let mut app = format!("({}", builder.name);
                    for &r in &builder.args {
                        write!(app, " {}", self.source(r)).unwrap();
                    }
                    app.push_str(").run");
                    app
                } else {
                    prepend(items, |r| self.source(r))
                }
            }
            Content::Append(a, b) => {
                let left = self.table(a, out, sep);
                let right = self.table(b, out, sep);
                if self.tables.builders.is_empty() {
                    format!("(fun tail => {left} ({right} tail))")
                } else {
                    // Use named composition throughout functions with
                    // outlined builders. Comparing the nested lambdas
                    // can exceed the kernel's recursion limit.
                    format!("(_root_.Function.comp {left} {right})")
                }
            }
            Content::Finish(builder) => {
                let items = self.table(builder, out, sep);
                format!("(List.toArray ({items} []))")
            }
        };
        if !self.tables.bind_locally[i] {
            return expr;
        }
        let name = format!("table{}", self.values.len());
        let ty = self.tables.ty(i, self.f);
        write!(out, "let {name} : {ty} := {expr}{sep}").unwrap();
        self.values.insert(Field::Table(i), name.clone());
        name
    }
}
