// SPDX-License-Identifier: Apache-2.0

//! Split a topological order into bounded Lean definitions.
//!
//! A parent gives each child just the wires it reads. Values needed later
//! bypass the child, so a wide reduction need not pass all earlier operands
//! through every following definition.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

use xlsynth_pir::IrValue;
use xlsynth_pir::ir::{Fn as IrFn, NodePayload as P, NodeRef, Type, Unop};
use xlsynth_pir::ir_utils::{is_observable_effect_root, operands};

use super::{emit_binding, let_prefix, word_operation};
use crate::LeanError;
use crate::local_expr::{LocalRenderer, WordUnary};
use crate::segments::Stage;

mod literals;
mod products;
mod tables;
mod words;
use literals::{LiteralLeaves, Slots};
use products::{Layout, adapt};
use tables::{Bindings, Tables};
use words::WordRuns;

/// Bound nested lets even for a run consisting entirely of unary operations.
pub(super) const MAX_LEAF_OPERATIONS: usize = 160;

// Single-use unary operations such as a negation on an operand need not
// displace subsequent cuts.
pub(super) const GROUPS_PER_LEAF: usize = 64;

const LOCAL_LEAVES: usize = 4;

/// A single-use unary operation or constructor can share its neighbor's group.
fn paired(payload: &P, uses: usize, arity: impl FnOnce() -> usize) -> bool {
    uses == 1 && (matches!(payload, P::Tuple(_) | P::Array(_)) || arity() == 1)
}

/// Count the uses in this topological order. A computed wire becomes live
/// at its last read and leaves the live set at its definition.
struct WireUses {
    counts: Vec<usize>,
    peak: usize,
    restarts: Vec<usize>,
}

fn wire_uses(f: &IrFn, operations: &[NodeRef]) -> WireUses {
    let mut counts = vec![0; f.nodes.len()];
    let result = f.ret_node_ref.unwrap();
    counts[result.index] = 1;
    let mut live = usize::from(!matches!(f.get_node(result).payload, P::Param));
    let mut peak = live;
    let mut restarts = Vec::new();
    let mut pending = None;
    for (i, &op) in operations.iter().enumerate().rev() {
        let uses = counts[op.index];
        let payload = &f.get_node(op).payload;
        let args = operands(payload);
        // Repeated subgraphs often pass one result to several operations
        // in the next copy. Restart there so a partial leaf at the end of
        // the first copy does not shift the cuts in every following copy.
        if live == 1 && uses > 1 {
            pending = Some((i + 1, 0));
        }
        // Each candidate starts a fresh count, even if the last gap was
        // short. Dense sequences of small joins keep their ordinary cuts.
        if let Some((end, groups)) = &mut pending
            && !paired(payload, uses, || args.len())
        {
            *groups += 1;
            if *groups > LOCAL_LEAVES * GROUPS_PER_LEAF {
                restarts.push(*end);
                pending = None;
            }
        }
        live -= usize::from(uses != 0);
        for arg in args {
            if counts[arg.index] == 0 && !matches!(f.get_node(arg).payload, P::Param | P::Nil) {
                live += 1;
            }
            counts[arg.index] += 1;
        }
        peak = peak.max(live);
    }
    restarts.reverse();
    WireUses {
        counts,
        peak,
        restarts,
    }
}

fn function_leaves(
    f: &IrFn,
    operations: &[NodeRef],
    uses: &[usize],
    restarts: &[usize],
) -> Vec<Vec<NodeRef>> {
    let mut leaves = Vec::new();
    let mut leaf = Vec::new();
    let mut groups = 0;
    let mut cuts = restarts.iter().copied().peekable();
    for (i, &op) in operations.iter().enumerate() {
        let payload = &f.get_node(op).payload;
        // Pack each ready vector before the cut. Count a single-use
        // constructor with its inputs, but still charge for joins.
        let paired = paired(payload, uses[op.index], || operands(payload).len());
        let constructor = paired && matches!(payload, P::Tuple(_) | P::Array(_));
        let vector = matches!(payload, P::Array(_) | P::ArrayConcat(_));
        if cuts.next_if_eq(&i).is_some()
            || leaf.len() == MAX_LEAF_OPERATIONS
            || (groups >= GROUPS_PER_LEAF && !vector && !constructor)
        {
            leaves.push(std::mem::take(&mut leaf));
            groups = 0;
        }
        leaf.push(op);
        if !paired {
            groups += 1;
        }
    }
    leaves.push(leaf);
    leaves
}

/// For a short function, returning many intermediate values through typed
/// products can cost more than elaborating the lets in one definition.
/// Count each value once at its producer, regardless of how many later
/// leaves read it. Stop considering this layout beyond four bounded leaves.
fn prefer_local_bindings(f: &IrFn, leaves: &[Vec<NodeRef>], uses: &[usize]) -> bool {
    if !(2..=LOCAL_LEAVES).contains(&leaves.len()) {
        return false;
    }
    let mut uses = uses.to_vec();
    let mut crossing = 0;
    for leaf in &leaves[..leaves.len() - 1] {
        for &op in leaf {
            for arg in operands(&f.get_node(op).payload) {
                uses[arg.index] -= 1;
            }
        }
        // Only later consumers and the function return remain.
        crossing += leaf.iter().filter(|op| uses[op.index] != 0).count();
    }
    crossing > leaves.len() * GROUPS_PER_LEAF / 2
}

/// Count each computed value from its last use back to its definition,
/// including reads by retained dead nodes. Stop when the peak reaches
/// `limit` if the caller only needs to know whether an order is narrower.
pub(super) fn peak_live_wires(f: &IrFn, ops: &[NodeRef], limit: usize) -> usize {
    let result = f.ret_node_ref.unwrap();
    let mut live = vec![false; f.nodes.len()];
    live[result.index] = !matches!(f.get_node(result).payload, P::Param);
    let mut count = usize::from(live[result.index]);
    let mut peak = count;
    for &op in ops.iter().rev() {
        count -= usize::from(live[op.index]);
        for arg in operands(&f.get_node(op).payload) {
            if !live[arg.index] && !matches!(f.get_node(arg).payload, P::Param | P::Nil) {
                live[arg.index] = true;
                count += 1;
                if count >= limit {
                    return limit;
                }
            }
        }
        peak = peak.max(count);
    }
    peak
}

fn has_wide_live_set(f: &IrFn, ops: &[NodeRef]) -> bool {
    peak_live_wires(f, ops, GROUPS_PER_LEAF + 1) > GROUPS_PER_LEAF
}

/// A single result may stand for these operations in a cut. Each step
/// consumes the previous result once and can transform a side input
/// before using it. Every input must be read in Lean. An array update with
/// an empty index path can ignore its old array, so it cannot be treated
/// as depending on all its PIR operands here.
struct Chain {
    start: usize,
    end: usize,
    inputs: Vec<NodeRef>,
    leaves: Vec<Vec<NodeRef>>,
}

/// Restart grouping at the inputs of a long recurrence. The same recurrence
/// in a callee then gets the same cuts even when unrelated work precedes it
/// in the caller. Leave the caller small enough to expose calls as plain lets.
fn chains(f: &IrFn, ops: &[NodeRef], uses: &[usize]) -> Option<Vec<Chain>> {
    let mut result = Vec::new();
    let mut remaining = 0;
    let mut start = 0;
    while start < ops.len() {
        let mut inputs = Vec::new();
        let mut end = start;
        while end < ops.len() {
            let payload = &f.get_node(ops[end]).payload;
            match payload {
                P::Unop(Unop::Identity, _) => break,
                P::Unop(..) | P::Binop(..) => (),
                P::Nary(_, args) if args.len() == 2 => (),
                _ => break,
            }
            let previous = (end > start).then(|| ops[end - 1]);
            let mut args = operands(payload);
            let mut step = 1;
            // Treat sub(p, neg(key)) like add(p, key) for chain discovery.
            // At the first step the consumer determines input order. The
            // leaf still emits both operations in their original order.
            if let P::Unop(_, input) = payload
                && word_operation(payload)
                && previous != Some(*input)
                && (previous.is_none() || inputs.contains(input))
                && uses[ops[end].index] == 1
                && let Some(&next) = ops.get(end + 1)
                && word_operation(&f.get_node(next).payload)
            {
                let mut reads = operands(&f.get_node(next).payload);
                if reads.len() == 2
                    && let Some(side) = reads.iter_mut().find(|r| **r == ops[end])
                {
                    *side = *input;
                    args = reads;
                    step = 2;
                }
            }
            if previous.is_some_and(|p| uses[p.index] != 1 || !args.contains(&p)) {
                break;
            }
            let old_len = inputs.len();
            for arg in args {
                if Some(arg) != previous && !inputs.contains(&arg) {
                    inputs.push(arg);
                }
            }
            if inputs.len() > 2 {
                inputs.truncate(old_len);
                break;
            }
            end += step;
        }
        end = end.max(start + 1);
        let leaves = if end - start > GROUPS_PER_LEAF {
            function_leaves(f, &ops[start..end], uses, &[])
        } else {
            Vec::new()
        };
        if leaves.len() > 1 {
            result.push(Chain {
                start,
                end,
                inputs,
                leaves,
            });
            remaining += 1;
        } else {
            remaining += end - start;
        }
        if remaining > MAX_LEAF_OPERATIONS {
            return None;
        }
        start = end;
    }
    Some(result)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Field {
    Source(usize),
    Table(usize),
}

impl From<NodeRef> for Field {
    fn from(node: NodeRef) -> Self {
        Self::Source(node.index)
    }
}

/// The middle wires feed the right child and carry any earlier results
/// which must also be available to the parent.
struct Ports {
    input: Vec<Field>,
    output: Vec<Field>,
    middle: Vec<Field>,
}

impl Ports {
    fn join(
        left: &Self,
        right: &Self,
        last_use: &BTreeMap<Field, usize>,
        end: usize,
        result: Option<Field>,
    ) -> Self {
        let mut input = BTreeSet::from_iter(left.input.iter().copied());
        input.extend(
            right
                .input
                .iter()
                .copied()
                .filter(|wire| left.output.binary_search(wire).is_err()),
        );
        // Right results already escape this interval. A left result may
        // instead have its last consumer inside the right child.
        let output = if let Some(result) = result {
            vec![result]
        } else {
            let mut out = right.output.clone();
            out.extend(
                left.output
                    .iter()
                    .copied()
                    .filter(|wire| last_use[wire] >= end),
            );
            out.sort_unstable();
            out
        };
        let mut middle = BTreeSet::from_iter(right.input.iter().copied());
        middle.extend(
            output
                .iter()
                .copied()
                .filter(|wire| right.output.binary_search(wire).is_err()),
        );
        Self {
            input: input.into_iter().collect(),
            output,
            middle: middle.into_iter().collect(),
        }
    }
}

/// Live wires at each stage and their positions in intermediate products.
struct Plan {
    ports: BTreeMap<Stage, Ports>,
    ranks: BTreeMap<Field, usize>,
}

/// Walk backwards once. Record the last consumer of each wire, including
/// the return value after the last leaf. Only fields actually used by a leaf
/// belong in its signature. Copying the entire live set here is quadratic
/// when a wide row of producers precedes all of its consumers.
fn plan(
    leaves: &[Vec<NodeRef>],
    f: &IrFn,
    result: NodeRef,
    tables: &Tables,
    chain_inputs: Option<&[NodeRef]>,
) -> Plan {
    let result = Field::from(result);
    let mut live = BTreeSet::from([result]);
    let mut last_use = BTreeMap::from([(result, leaves.len())]);
    let mut ports = BTreeMap::new();
    for (leaf, ops) in leaves.iter().enumerate().rev() {
        let mut output = Vec::new();
        let mut reads = BTreeSet::new();
        tables.collect_outputs(leaf, &mut live, &mut output, &mut reads);
        for &r in ops.iter().rev() {
            if live.remove(&Field::from(r)) {
                output.push(Field::from(r));
            }
            reads.remove(&Field::from(r));
            tables.collect_operands(f, r, leaf, &mut reads);
        }
        for &wire in &reads {
            last_use.entry(wire).or_insert(leaf);
        }
        live.extend(reads.iter().copied());
        output.sort_unstable();
        ports.insert(
            Stage {
                start: leaf,
                end: leaf + 1,
            },
            Ports {
                input: reads.into_iter().collect(),
                output,
                middle: Vec::new(),
            },
        );
    }
    let root = Stage {
        start: 0,
        end: leaves.len(),
    };
    for stage in root.postorder() {
        if let Some((left, right)) = stage.children() {
            let joined = Ports::join(
                &ports[&left],
                &ports[&right],
                &last_use,
                stage.end,
                (stage == root).then_some(result),
            );
            ports.insert(stage, joined);
        }
    }
    // A recurrence and its copy in a callee may number their inputs
    // differently. Keep first-use order all the way to the first leaf.
    // Otherwise a join can swap the arguments, making it expensive for
    // Lean to compare the two recurrences. A prefix may use just one
    // input.
    if let Some(inputs) = chain_inputs {
        for (stage, wires) in &mut ports {
            if stage.start == 0 {
                wires.input.sort_by_key(|wire| {
                    inputs
                        .iter()
                        .position(|&r| Field::from(r) == *wire)
                        .unwrap()
                });
            }
        }
    } else {
        ports.get_mut(&root).unwrap().input = live.into_iter().collect();
    }
    layout_products(ports, last_use)
}

/// Group wires that leave the live set together. If a and c expire first,
/// ((a, c), (b, d)) lets the next join forward (b, d) intact. Align groups
/// so repeated interfaces also share a shape. Two groups of 19 fields
/// start at 0 and 32, and each splits after 16 fields.
fn layout_products(mut ports: BTreeMap<Stage, Ports>, last_use: BTreeMap<Field, usize>) -> Plan {
    // Wires read only by the first leaf never cross an interior cut.
    let mut wires: Vec<_> = last_use.into_iter().filter(|&(_, last)| last > 0).collect();
    // With at most two wires there is no inner pair to forward.
    let reorder =
        !wires.is_sorted_by_key(|&(_, last)| last) && ports.values().any(|p| p.middle.len() > 2);
    if reorder {
        wires.sort_unstable_by_key(|&(wire, last)| (last, wire));
    }
    let mut next = 0usize;
    for run in wires.chunk_by_mut(|a, b| a.1 == b.1) {
        next = next.next_multiple_of(run.len().next_power_of_two());
        for (_, rank) in run {
            *rank = next;
            next += 1;
        }
    }
    let ranks: BTreeMap<_, _> = wires.into_iter().collect();
    // Ports::join needs wire-number order for its membership searches.
    // Reorder only after the walk, preserving every entry signature.
    if reorder {
        for (stage, wires) in &mut ports {
            if stage.start != 0 {
                wires.input.sort_unstable_by_key(|wire| ranks[wire]);
            }
            wires.middle.sort_unstable_by_key(|wire| ranks[wire]);
            wires.output.sort_unstable_by_key(|wire| ranks[wire]);
        }
    }
    Plan { ports, ranks }
}

/// Renders a function's segments and resolves calls in its enclosing module.
struct Export<'a> {
    f: &'a IrFn,
    callee: &'a dyn Fn(&str) -> Result<String, LeanError>,
}

/// Exact type and value used both as a sharing key and as the Lean declaration.
fn segment_body(input: &str, output: &str, term: &str) -> String {
    format!("_root_.XlsynthLean.IR.Segment ({input}) ({output}) := ⟨{term}⟩")
}

fn has_scalar_literal(f: &IrFn, ops: &[NodeRef]) -> bool {
    ops.iter()
        .any(|&r| matches!(f.get_node(r).payload, P::Literal(IrValue::Bits(_))))
}

fn declare_segment(out: &mut String, head: &str, body: &str) {
    writeln!(out, "@[reducible] def {head} : {body}\n").unwrap();
}

impl Export<'_> {
    fn local(&self, node: NodeRef) -> String {
        format!("n{}", self.f.get_node(node).text_id)
    }

    fn leaf(
        &self,
        ops: &[NodeRef],
        tables: &Tables,
        wires: &Ports,
        (incoming, outgoing): (Layout, Layout),
        result_type: &str,
        runs: Option<&WordRuns>,
    ) -> Result<(String, Slots<'_>), LeanError> {
        let inputs = incoming.leaf_inputs(&wires.input);
        // Names relative to this leaf let identical typed definitions share
        // code even when their applications use different source wires.
        let local = |r: NodeRef| {
            let i = ops.iter().position(|&op| op == r).unwrap();
            format!("n{i}")
        };
        let mut bindings = tables.bindings(self.f, inputs, &local);
        let mut body = String::from("fun w =>\n");
        if wires.input.len() > 1 {
            writeln!(
                body,
                "  Prod.casesOn (motive := fun _ => ({result_type})) w fun a b =>"
            )
            .unwrap();
        }
        let mut slots = Slots::default();
        if let Some(runs) = runs {
            runs.bindings(&mut body, self, ops, &|r| bindings.source(r))?;
        } else {
            let bind_unary = has_scalar_literal(self.f, ops);
            for &r in ops {
                let node = self.f.get_node(r);
                body.push_str("  ");
                if let P::Literal(IrValue::Bits(bits)) = &node.payload {
                    let_prefix(&mut body, node, &bindings.source(r));
                    slots.bind(&mut body, bits);
                } else if bind_unary
                    && let P::Unop(op, arg) = node.payload
                    && let Some(op) = WordUnary::from_pir(op)
                    && let Type::Bits(width) = node.ty
                {
                    let_prefix(&mut body, node, &bindings.source(r));
                    slots.bind_unary(&mut body, &bindings.source(arg), width, op);
                } else {
                    self.binding(&mut body, r, &mut bindings, "\n  ")?;
                }
                body.push('\n');
            }
        }
        body.push_str("  ");
        let result = outgoing.value(&wires.output, |w| bindings.output(w, &mut body));
        body.push_str(&result);
        Ok((body, slots))
    }

    /// Emit children first so a repeated join can refer to the same two
    /// definitions. A shared leaf can take literals and unary operators as
    /// arguments. Join keys include those arguments and all transport
    /// projections.
    fn segments(
        &self,
        out: &mut String,
        ns: &str,
        leaves: &[Vec<NodeRef>],
        result: NodeRef,
        chain_inputs: Option<&[NodeRef]>,
    ) -> Result<String, LeanError> {
        let mut tables = if chain_inputs.is_some() {
            // Arithmetic recurrences contain no lookups.
            Tables::default()
        } else {
            Tables::new(self.f, leaves)
        };
        tables.declare(self.f, ns, out);
        let Plan { ports, ranks } = plan(leaves, self.f, result, &tables, chain_inputs);
        let root = Stage {
            start: 0,
            end: leaves.len(),
        };
        let renderer = LocalRenderer::Function;
        let ty = |wire| match wire {
            Field::Source(index) => renderer.lean_type(&self.f.get_node(NodeRef { index }).ty),
            Field::Table(i) => tables.ty(i, self.f),
        };
        let mut types = HashMap::new();
        let mut definitions = HashMap::new();
        writeln!(out, "namespace {ns}\n").unwrap();
        let runs = if chain_inputs.is_some() {
            Some(WordRuns::declare(out, self.f, leaves)?)
        } else {
            None
        };
        let interior = Layout::Interior(&ranks);
        let input_layout = |start| if start == 0 { Layout::Entry } else { interior };
        let mut literal_leaves = LiteralLeaves::default();
        if runs.is_none() {
            for (start, ops) in leaves.iter().enumerate() {
                if !has_scalar_literal(self.f, ops) {
                    continue;
                }
                let stage = Stage {
                    start,
                    end: start + 1,
                };
                let wires = &ports[&stage];
                let incoming = input_layout(start);
                let input = incoming.ty(&wires.input, &ty, &mut types, out);
                let output = interior.ty(&wires.output, &ty, &mut types, out);
                let (term, slots) =
                    self.leaf(ops, &tables, wires, (incoming, interior), &output, None)?;
                literal_leaves.record(stage, input, output, term, slots);
            }
        }
        let mut segments = literal_leaves.declare(out);
        let has_literal_leaves = !segments.is_empty();
        for stage in root.postorder() {
            if has_literal_leaves && stage.children().is_none() && segments.contains_key(&stage) {
                continue;
            }
            let wires = &ports[&stage];
            let incoming = input_layout(stage.start);
            let input_type = incoming.ty(&wires.input, &ty, &mut types, out);
            let output_type = interior.ty(&wires.output, &ty, &mut types, out);
            let term = if let Some((left, right)) = stage.children() {
                let middle_type = interior.ty(&wires.middle, &ty, &mut types, out);
                let first = adapt(
                    &ports[&left],
                    &segments[&left],
                    &wires.input,
                    &wires.middle,
                    incoming,
                    interior,
                    &input_type,
                );
                let second = adapt(
                    &ports[&right],
                    &segments[&right],
                    &wires.middle,
                    &wires.output,
                    interior,
                    interior,
                    &middle_type,
                );
                format!("fun w => _root_.XlsynthLean.IR.joinAt w ({first}, {second})")
            } else {
                let (term, slots) = self.leaf(
                    &leaves[stage.start],
                    &tables,
                    wires,
                    (incoming, interior),
                    &output_type,
                    runs.as_ref(),
                )?;
                assert!(slots.is_empty(), "literal leaves were already declared");
                term
            };
            let body = segment_body(&input_type, &output_type, &term);
            let name = definitions.entry(body).or_insert_with_key(|body| {
                let name = stage.name();
                declare_segment(out, &name, body);
                name
            });
            segments.insert(stage, name.clone());
        }
        writeln!(out, "end {ns}\n").unwrap();
        let input = Layout::Entry.value(&ports[&root].input, |wire| match wire {
            Field::Source(index) => self.local(NodeRef { index }),
            Field::Table(_) => unreachable!("a table must be built inside the function"),
        });
        // Only parameterized leaves can be applications. The root
        // is a named join, or a lone leaf with no variation.
        Ok(format!("{ns}.{}.run {input}", segments[&root]))
    }

    fn binding(
        &self,
        out: &mut String,
        r: NodeRef,
        bindings: &mut Bindings,
        separator: &str,
    ) -> Result<(), LeanError> {
        let table = bindings.array(r, out, separator);
        emit_binding(out, self.f, r, self.callee, &|r| bindings.source(r), table)
    }

    fn plain(
        &self,
        out: &mut String,
        ops: &[NodeRef],
        bindings: &mut Bindings,
    ) -> Result<(), LeanError> {
        for &r in ops {
            out.push_str("  ");
            self.binding(out, r, bindings, "\n  ")?;
            out.push('\n');
        }
        Ok(())
    }

    fn local_body(
        &self,
        out: &mut String,
        function: &str,
        header: &str,
        ops: &[NodeRef],
        result: NodeRef,
    ) -> Result<(), LeanError> {
        let mut tables = Tables::new(self.f, &[ops]);
        tables.declare(self.f, function, out);
        out.push_str(header);
        let local = |r| self.local(r);
        let mut bindings = tables.bindings(self.f, BTreeMap::new(), &local);
        if ops.len() <= MAX_LEAF_OPERATIONS {
            self.plain(out, ops, &mut bindings)?;
            writeln!(out, "  {}\n", self.local(result)).unwrap();
            return Ok(());
        }
        // Each refine starts a new elaboration step without passing values
        // between definitions. Keep the complete sequence of lets visible.
        out.push_str("  by\n");
        for chunk in ops.chunks(GROUPS_PER_LEAF) {
            out.push_str("    refine (\n");
            for &op in chunk {
                out.push_str("      ");
                self.binding(out, op, &mut bindings, ";\n      ")?;
                out.push_str(";\n");
            }
            out.push_str("      ?_)\n");
        }
        writeln!(out, "    exact {}\n", self.local(result)).unwrap();
        Ok(())
    }
}

pub(super) fn emit(
    out: &mut String,
    scheduled: Cow<'_, IrFn>,
    callee: &dyn Fn(&str) -> Result<String, LeanError>,
    function: &str,
    header: &str,
    ops: &[NodeRef],
) -> Result<(), LeanError> {
    let f = scheduled.as_ref();
    let export = Export { f, callee };
    let result = f.ret_node_ref.unwrap();
    if ops.len() <= GROUPS_PER_LEAF {
        return export.local_body(out, function, header, ops, result);
    }
    let mut wires = wire_uses(f, ops);
    // Keep calls visible in short callers and outline long recurrences.
    // For other functions, decide below whether to keep the bindings local.
    if let Some(chains) = chains(f, ops, &wires.counts)
        && (!chains.is_empty()
            || ops
                .iter()
                .any(|&r| matches!(f.get_node(r).payload, P::Invoke { .. } | P::Map { .. })))
    {
        drop(wires);
        let mut body = header.to_owned();
        let mut tables = Tables::new(f, &[ops]);
        tables.declare(f, function, out);
        let local = |r| export.local(r);
        let mut bindings = tables.bindings(f, BTreeMap::new(), &local);
        let mut first = 0;
        for chain in chains {
            export.plain(&mut body, &ops[first..chain.start], &mut bindings)?;
            let last = ops[chain.end - 1];
            let namespace = format!("{function}.chain_{}", chain.start);
            let term =
                export.segments(out, &namespace, &chain.leaves, last, Some(&chain.inputs))?;
            // Expose the word constructor so matching recurrences can
            // be compared without evaluating each intervening operation.
            let term = if matches!(f.get_node(last).ty, Type::Bits(_)) {
                format!("⟨({term}).toFin⟩")
            } else {
                term
            };
            if chain.start == 0 && chain.end == ops.len() && last == result {
                writeln!(out, "{body}  {term}\n").unwrap();
                return Ok(());
            }
            let ty = LocalRenderer::Function.lean_type(&f.get_node(last).ty);
            writeln!(body, "  let {} : {ty} := {term}", export.local(last)).unwrap();
            first = chain.end;
        }
        export.plain(&mut body, &ops[first..], &mut bindings)?;
        writeln!(out, "{body}  {}\n", export.local(result)).unwrap();
    } else {
        let mut layout = None;
        if ops.len() <= LOCAL_LEAVES * MAX_LEAF_OPERATIONS {
            let leaves = function_leaves(f, ops, &wires.counts, &[]);
            if leaves.len() == 1 || prefer_local_bindings(f, &leaves, &wires.counts) {
                return export.local_body(out, function, header, ops, result);
            }
            if wires.restarts.is_empty() {
                layout = Some(leaves);
            }
        }
        // Expanded arrays already have a schedule. For other pure graphs,
        // try to avoid large products by computing values near their uses.
        // Operand order can make that traversal worse, so only switch if
        // it brings the entire live set within the ordinary group width.
        if matches!(scheduled, Cow::Borrowed(_))
            && wires.peak > GROUPS_PER_LEAF
            && !ops
                .iter()
                .any(|&op| is_observable_effect_root(&f.get_node(op).payload))
        {
            let order = super::arrays::result_order(f, ops);
            if !has_wide_live_set(f, &order) {
                drop(wires);
                wires = wire_uses(f, &order);
                layout = Some(function_leaves(f, &order, &wires.counts, &wires.restarts));
            }
        }
        let leaves =
            layout.unwrap_or_else(|| function_leaves(f, ops, &wires.counts, &wires.restarts));
        drop(wires);
        let term = export.segments(out, function, &leaves, result, None)?;
        writeln!(out, "{header}  {term}\n").unwrap();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LeanModuleName, ir_fn::export_ir_function};
    use xlsynth_pir::ir_parser::Parser;

    #[test]
    fn wires_that_bypass_the_next_leaf_stay_together() {
        let ir = "package bypass
          top fn f(x: bits[8] id=1, y: bits[8] id=2) -> bits[8] {
            a: bits[8] = add(x, y, id=3)
            b: bits[8] = sub(x, y, id=4)
            c: bits[8] = or(x, y, id=5)
            d: bits[8] = and(x, y, id=6)
            e: bits[8] = sub(a, c, id=7)
            g: bits[8] = sub(b, d, id=8)
            ret h: bits[8] = sub(e, g, id=9)
          }";
        let pkg = Parser::new(ir).parse_and_validate_package().unwrap();
        let (f, ops) = super::super::arrays::schedule(pkg.get_fn("f").unwrap()).unwrap();
        let leaves = [ops[..4].to_vec(), vec![ops[4]], ops[5..].to_vec()];
        let plan = plan(&leaves, &f, ops[6], &Tables::new(&f, &leaves), None);
        let outgoing = &plan.ports[&Stage { start: 0, end: 1 }].output;
        let bundle = Layout::Interior(&plan.ranks).value(outgoing, |field| {
            let i = ops.iter().position(|&r| Field::from(r) == field).unwrap();
            ["a", "b", "c", "d"][i].to_string()
        });
        assert_eq!(bundle, "((a, c), (b, d))");
    }

    #[test]
    fn restart_at_isolated_fanout_but_not_dense_or_bypassed_wires() {
        let span = LOCAL_LEAVES * GROUPS_PER_LEAF;
        let restarts = |prefix, bypass| {
            let mut ir = String::from("package p\ntop fn f(x: bits[8] id=1) -> bits[8] {\n");
            // A negated operand adds a node, but must not push a gap of
            // exactly four leaves over the restart threshold.
            ir.push_str("  nx: bits[8] = neg(x, id=2)\n");
            let mut last = String::from("nx");
            for i in 0..prefix + 2 * span {
                let rhs = if i < prefix { "x" } else { last.as_str() };
                writeln!(ir, "  v{i}: bits[8] = add({last}, {rhs}, id={})", i + 3).unwrap();
                last = format!("v{i}");
            }
            let rhs = if bypass { "v0" } else { "x" };
            writeln!(
                ir,
                "  ret out: bits[8] = xor({last}, {rhs}, id={})\n}}",
                prefix + 2 * span + 3
            )
            .unwrap();
            let pkg = Parser::new(&ir).parse_and_validate_package().unwrap();
            let (f, ops) = super::super::arrays::schedule(pkg.get_fn("f").unwrap()).unwrap();
            let wires = wire_uses(&f, &ops);
            assert_eq!(wires.peak, peak_live_wires(&f, &ops, usize::MAX));
            wires.restarts
        };
        assert!(restarts(span, false).is_empty());
        assert_eq!(restarts(span + 1, false), [span + 2]);
        assert!(restarts(span + 2, true).is_empty());
    }

    #[test]
    fn scheduling_wires_near_their_uses_exposes_two_restarts() {
        let mut ir =
            String::from("package p\ntop fn f(x: bits[8] id=1, k: bits[8] id=2) -> bits[8] {\n");
        // In the source order, these wires bypass both reused results.
        for id in 3..=67 {
            writeln!(ir, "  v{id}: bits[8] = sub(x, k, id={id})").unwrap();
        }
        let mut last = "x".to_owned();
        let mut id = 68;
        // The second run starts with the first doubling.
        for length in [257, 256] {
            for _ in 0..length {
                writeln!(ir, "  v{id}: bits[8] = xor({last}, x, k, id={id})").unwrap();
                last = format!("v{id}");
                id += 1;
            }
            writeln!(ir, "  v{id}: bits[8] = add({last}, {last}, id={id})").unwrap();
            last = format!("v{id}");
            id += 1;
        }
        for side in 3..=67 {
            let ret = if side == 67 { "ret " } else { "" };
            writeln!(ir, "  {ret}v{id}: bits[8] = sub({last}, v{side}, id={id})").unwrap();
            last = format!("v{id}");
            id += 1;
        }
        ir.push_str("}\n");

        let pkg = Parser::new(&ir).parse_and_validate_package().unwrap();
        let (f, ops) = super::super::arrays::schedule(pkg.get_fn("f").unwrap()).unwrap();
        assert!(wire_uses(&f, &ops).restarts.is_empty());
        let narrow = super::super::arrays::result_order(&f, &ops);
        assert_eq!(wire_uses(&f, &narrow).restarts, [257, 514]);
        let module = LeanModuleName::new("Repeated").unwrap();
        let model = export_ir_function(&pkg, None, &module).unwrap();
        // Five leaves per run and three for the final doubling and fold.
        assert!(model.lean_source().contains("xls_segment_0_13"));
    }

    #[test]
    fn keep_short_bodies_local_only_when_many_distinct_values_cross_cuts() {
        let export = |producers: usize, distinct: usize| {
            let mut ir =
                String::from("package fanout\ntop fn step(x: bits[8] id=1) -> bits[8] {\n");
            for i in 0..producers {
                writeln!(ir, "  v{i}: bits[8] = add(x, x, id={})", i + 2).unwrap();
            }
            // Read v0 repeatedly. Each other live value is used once.
            let args = (0..distinct).map(|i| format!("v{i}")).collect::<Vec<_>>();
            writeln!(
                ir,
                "  ret result: bits[8] = xor({}, v0, v0, id={})\n}}",
                args.join(", "),
                producers + 2
            )
            .unwrap();
            let pkg = Parser::new(&ir).parse_and_validate_package().unwrap();
            let module = LeanModuleName::new("Fanout").unwrap();
            export_ir_function(&pkg, None, &module)
                .unwrap()
                .lean_source()
                .to_owned()
        };

        // Three leaves with exactly half their group capacity live across
        // a cut still split, even with the two extra reads.
        assert!(export(128, 96).contains("def xls_segment_"));
        let plain = export(128, 97);
        assert!(!plain.contains("def xls_segment_"));
        assert_eq!(plain.matches("  let ").count(), 129);
        assert!(!plain.contains("refine ("));

        let grouped = export(192, 129);
        assert!(!grouped.contains("def xls_segment_"));
        assert_eq!(grouped.matches("refine (").count(), 4);
        assert_eq!(grouped.matches("      let ").count(), 193);
        assert!(grouped.contains("    exact n194\n"));
        assert!(export(256, 256).contains("def xls_segment_"));
    }

    fn unrolled(size: usize, operands: impl Fn(usize, &str) -> String) -> String {
        let mut ir = String::from(
            "package repeat\n\ntop fn step(x: bits[8] id=1, key: bits[8] id=2) -> bits[8] {\n",
        );
        let mut previous = "x".to_owned();
        for i in 0..size {
            let args = operands(i, &previous);
            let ret = if i + 1 == size { "ret " } else { "" };
            writeln!(ir, "  {ret}v{i}: bits[8] = sub({args}, id={})", i + 3).unwrap();
            previous = format!("v{i}");
        }
        ir.push_str("}\n");
        let pkg = Parser::new(&ir).parse_and_validate_package().unwrap();
        let module = LeanModuleName::new("Repeated").unwrap();
        export_ir_function(&pkg, None, &module)
            .unwrap()
            .lean_source()
            .to_owned()
    }

    #[test]
    fn shared_runs_pass_the_actual_operands_in_order() {
        let export = || {
            unrolled(4 * GROUPS_PER_LEAF, |i, previous| {
                if i % GROUPS_PER_LEAF == 8 + i / GROUPS_PER_LEAF {
                    format!("key, {previous}")
                } else {
                    format!("{previous}, key")
                }
            })
        };
        let source = export();
        assert_eq!(source, export());
        // Each distinct leaf subtracts the key eight times in several
        // positions. The one expression with a reversed subtraction must
        // keep its own operands.
        assert_eq!(source.matches("def xls_word_").count(), 1);
        assert_eq!(source.matches("BitVec.sub ").count(), 8 + 4 * 8);
    }

    #[test]
    fn repeated_uses_within_a_leaf_can_change_the_best_group_length() {
        // Three distinct leaves each have two kinds of eight-step blocks.
        // One recurs in full. Only the first half of the other recurs.
        // Both lengths qualify. Changing the frequencies switches the winner.
        for (full_copies, definitions, applications) in [(7, 1, 21), (1, 3, 27)] {
            let source = unrolled(3 * GROUPS_PER_LEAF, |i, previous| {
                let leaf = i / GROUPS_PER_LEAF;
                let block = i % GROUPS_PER_LEAF / 8;
                // Set bits mark the steps that subtract from the key.
                let order = if block < full_copies {
                    [0, 2]
                } else {
                    [4, 8 + 2 * leaf]
                };
                if order[i % 8 / 4] & (1 << (i % 4)) != 0 {
                    format!("key, {previous}")
                } else {
                    format!("{previous}, key")
                }
            });
            assert_eq!(source.matches("def xls_word_").count(), definitions);
            assert_eq!(source.matches(":= xls_word_").count(), applications);
        }
    }

    #[test]
    fn share_identical_definitions_but_keep_each_application() {
        let export = |change_operand| {
            unrolled(8 * GROUPS_PER_LEAF, |i, previous| {
                if change_operand && i == 6 * GROUPS_PER_LEAF - 1 {
                    format!("key, {previous}")
                } else {
                    format!("{previous}, key")
                }
            })
        };
        let same = export(false);
        let changed = export(true);
        assert_eq!(same, export(false));
        assert!(!same.contains("set_option maxRecDepth"));
        // Changing a single subtraction in one repeated leaf creates
        // one new body. Its parents must also use the new definition.
        assert_eq!(
            changed.matches("BitVec.sub ").count(),
            same.matches("BitVec.sub ").count() + GROUPS_PER_LEAF
        );
        assert!(same.contains("def xls_segment_1_2 "));
        assert!(!same.contains("def xls_segment_5_6 "));
        assert!(changed.contains("def xls_segment_5_6 "));
        assert!(changed.contains("xls_segment_5_6.run"));
        assert!(changed.contains("xls_segment_4_6.run"));
    }

    #[test]
    fn repeated_products_share_one_interior_definition() {
        // Each leaf reads the last 19 words of its predecessor. If the
        // product splits move, Lean gets a new body for every repetition.
        let source = unrolled(4 * GROUPS_PER_LEAF, |i, previous| {
            if i < 19 {
                format!("{previous}, key")
            } else {
                format!("{previous}, v{}", i - 19)
            }
        });
        // The entry takes two parameters and the final leaf returns one
        // word. Only the two interior applications can share a definition.
        assert_eq!(source.matches("  let n").count(), 3 * GROUPS_PER_LEAF);
    }

    #[test]
    fn recurrence_helpers_follow_first_use_even_when_parameters_are_reversed() {
        // The first leaf can use just x. Later joins must still agree on
        // the order of x and shift when the same chain appears in a caller.
        let helpers = |params: &str, unary: usize| {
            let mut ir = format!("package cuts\ntop fn step({params}) -> bits[8] {{\n");
            let mut last = "x".to_owned();
            let size = unary + 3 * GROUPS_PER_LEAF + 1;
            for i in 0..size {
                let id = i + 3;
                let op = if i < unary {
                    format!("neg({last}, id={id})")
                } else {
                    format!("shrl({last}, shift, id={id})")
                };
                let ret = if i + 1 == size { "ret " } else { "" };
                writeln!(ir, "  {ret}v{i}: bits[8] = {op}").unwrap();
                last = format!("v{i}");
            }
            ir.push_str("}\n");
            let package = Parser::new(&ir).parse_and_validate_package().unwrap();
            let name = LeanModuleName::new("Cuts").unwrap();
            let exported = export_ir_function(&package, None, &name).unwrap();
            let (defs, _) = exported
                .lean_source()
                .split_once("end ir_step.chain_0")
                .unwrap();
            defs.to_owned()
        };
        for unary in [0, MAX_LEAF_OPERATIONS] {
            assert_eq!(
                helpers("x: bits[8] id=1, shift: bits[4] id=2", unary),
                helpers("shift: bits[4] id=1, x: bits[8] id=2", unary)
            );
        }
    }

    #[test]
    fn local_unary_operands_do_not_move_the_next_cut() {
        for with_neg in [false, true] {
            let mut ir = String::from(
                "package cuts\ntop fn step(x: bits[8] id=1, y: bits[8] id=2) -> bits[8] {\n",
            );
            let mut last = "x".to_owned();
            for i in 0..65 {
                let rhs = if with_neg {
                    writeln!(ir, "  n{i}: bits[8] = neg(y, id={})", 3 + 2 * i).unwrap();
                    format!("sub({last}, n{i}, id={})", 4 + 2 * i)
                } else {
                    format!("add({last}, y, id={})", 4 + 2 * i)
                };
                let ret = if i == 64 { "ret " } else { "" };
                writeln!(ir, "  {ret}v{i}: bits[8] = {rhs}").unwrap();
                last = format!("v{i}");
            }
            ir.push_str("}\n");
            let package = Parser::new(&ir).parse_and_validate_package().unwrap();
            let name = LeanModuleName::new("Cuts").unwrap();
            let exported = export_ir_function(&package, None, &name).unwrap();
            let source = exported.lean_source();
            let (first, second) = source.split_once("def xls_segment_1_2").unwrap();
            let op = if with_neg {
                "BitVec.sub "
            } else {
                "BitVec.add "
            };
            assert_eq!(first.matches(op).count(), 64);
            assert_eq!(second.matches(op).count(), 1);
            assert!(second.contains("IR.joinAt w "));
            // The first negation reads y first, but the subtraction
            // takes x first. Both recurrences must receive (x, y).
            assert!(second.contains("ir_step.chain_0.xls_segment_0_2.run (n1, n2)"));
        }
    }

    #[test]
    fn bound_the_depth_even_when_every_step_is_unary() {
        let mut ir = String::from("package cuts\ntop fn step(x: bits[8] id=1) -> bits[8] {\n");
        let mut last = "x".to_owned();
        for i in 0..=MAX_LEAF_OPERATIONS {
            let ret = if i == MAX_LEAF_OPERATIONS { "ret " } else { "" };
            writeln!(ir, "  {ret}v{i}: bits[8] = neg({last}, id={})", 2 + i).unwrap();
            last = format!("v{i}");
        }
        ir.push_str("}\n");
        let package = Parser::new(&ir).parse_and_validate_package().unwrap();
        let name = LeanModuleName::new("Cuts").unwrap();
        let exported = export_ir_function(&package, None, &name).unwrap();
        let (first, second) = exported
            .lean_source()
            .split_once("def xls_segment_1_2")
            .unwrap();
        let count = |s: &str| {
            s.lines()
                .filter(|line| line.starts_with("  let "))
                .map(|line| line.matches('-').count())
                .sum::<usize>()
        };
        assert_eq!(count(first), MAX_LEAF_OPERATIONS);
        assert_eq!(count(second), 1);
        assert!(first.matches("  let ").count() < MAX_LEAF_OPERATIONS);
        assert_eq!(second.matches("  let ").count(), 1);
    }
}
