// SPDX-License-Identifier: Apache-2.0

//! Nest short runs of single-use word operations. Within a long recurrence,
//! different leaves can share instructions but still pass different wires.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::hash::{DefaultHasher, Hasher};

use xlsynth_pir::ir::{Fn as IrFn, NodePayload as P, NodeRef, Type};
use xlsynth_pir::ir_utils::operands;

use super::Export;
use crate::LeanError;
use crate::ir_fn::{emit_binding, local_rhs, word_operation};
use crate::local_expr::LeanOperand;

const MAX_EXPRESSION_OPS: usize = 8;

/// Bind the previous result before any operation on a side input.
fn groups<'a>(
    f: &'a IrFn,
    ops: &'a [NodeRef],
    length: usize,
) -> impl Iterator<Item = &'a [NodeRef]> {
    let word = move |r: NodeRef| word_operation(&f.get_node(r).payload);
    ops.chunk_by(move |&a, &b| {
        word(a) && word(b) && !matches!(f.get_node(b).payload, P::Unop(_, r) if r != a)
    })
    .flat_map(move |run| run.chunks(length))
}

/// Render either the actual operands or a definition's parameters.
fn expression(
    f: &IrFn,
    group: &[NodeRef],
    variable: &dyn Fn(NodeRef) -> String,
) -> Result<String, LeanError> {
    let name = |r| LeanOperand::Atom(variable(r));
    let mut term = local_rhs(f, group[0], None, name)?;
    for pair in group.windows(2) {
        term = local_rhs(f, pair[1], None, |r| {
            if r == pair[0] {
                LeanOperand::Expression(term.clone())
            } else {
                name(r)
            }
        })?;
    }
    Ok(term)
}

/// A typed expression and the two wires at one use, in parameter order.
struct Run {
    definition: String,
    arguments: [NodeRef; 2],
}

/// Number the external wires by first use. For example, x - y followed
/// by another subtraction of x must differ from a subtraction of y.
fn binary_run(f: &IrFn, group: &[NodeRef], length: usize) -> Result<Option<Run>, LeanError> {
    if group.len() != length {
        return Ok(None);
    }
    let mut inputs = Vec::with_capacity(2);
    let mut previous = None;
    for &r in group {
        for arg in operands(&f.get_node(r).payload) {
            if Some(arg) != previous && !inputs.contains(&arg) {
                if inputs.len() == 2 {
                    return Ok(None);
                }
                inputs.push(arg);
            }
        }
        previous = Some(r);
    }
    let [x, y] = inputs[..] else {
        return Ok(None);
    };
    // All operations in a multi-node group preserve the common width.
    let Type::Bits(width) = f.get_node(x).ty else {
        return Ok(None);
    };
    let term = expression(f, group, &|r| {
        if r == x {
            "x".into()
        } else {
            assert_eq!(r, y);
            "y".into()
        }
    })?;
    Ok(Some(Run {
        definition: format!("_root_.XlsynthLean.IR.WordRun {width} := fun x y => {term}"),
        arguments: [x, y],
    }))
}

const MAX_SAMPLES: usize = 8192;

/// Sample once in each of up to MAX_SAMPLES nearly equal ranges. Vary
/// the position deterministically so a fixed stride cannot consistently
/// pick the same phase of a repeating computation.
fn sample_indices(count: usize) -> impl Iterator<Item = usize> {
    let width = count / MAX_SAMPLES;
    let longer = count % MAX_SAMPLES;
    (0..count.min(MAX_SAMPLES)).map(move |i| {
        let start = i * width + i.min(longer);
        let len = width + usize::from(i < longer);
        if len == 1 {
            return start;
        }
        let mut hash = DefaultHasher::new();
        hash.write_u64(i as u64);
        start + (hash.finish() % len as u64) as usize
    })
}

/// A repeated leaf may share a single definition. Within that definition
/// every occurrence contributes to the cost of its generated body.
#[derive(Default)]
struct Frequency {
    patterns: usize,
    uses: usize,
}

/// Sampling selects a group length and expressions to name. Each use
/// matches the full typed expression and supplies its own wires.
pub(super) struct WordRuns {
    length: usize,
    names: HashMap<String, usize>,
}

impl WordRuns {
    /// Count uses across distinct sequences of eligible expressions.
    fn counts(
        f: &IrFn,
        leaves: &[Vec<NodeRef>],
        length: usize,
    ) -> Result<BTreeMap<String, Frequency>, LeanError> {
        let mut patterns = HashSet::new();
        for i in sample_indices(leaves.len()) {
            let mut keys = Vec::new();
            for group in groups(f, &leaves[i], length) {
                if let Some(run) = binary_run(f, group, length)? {
                    keys.push(run.definition);
                }
            }
            patterns.insert(keys);
        }
        // The map keeps definition names independent of hash iteration order.
        let mut counts = BTreeMap::<String, Frequency>::new();
        for mut keys in patterns {
            keys.sort_unstable();
            for group in keys.chunk_by_mut(|a, b| a == b) {
                let count = counts.entry(std::mem::take(&mut group[0])).or_default();
                count.patterns += 1;
                count.uses += group.len();
            }
        }
        Ok(counts)
    }

    pub(super) fn declare(
        out: &mut String,
        f: &IrFn,
        leaves: &[Vec<NodeRef>],
    ) -> Result<Self, LeanError> {
        const MIN_DISTINCT_LEAVES: usize = 3;
        let mut runs = Self {
            length: MAX_EXPRESSION_OPS,
            names: HashMap::new(),
        };
        if leaves.len() < MIN_DISTINCT_LEAVES {
            return Ok(runs);
        }
        // A long expression may be unique even when its two halves recur
        // frequently. Estimate how many operations each grouping removes:
        // charge one application per use and the full body once. Keep the
        // longer groups on ties, including when nothing can be shared.
        let mut best = BTreeMap::new();
        let mut saved = 0;
        for length in [MAX_EXPRESSION_OPS, MAX_EXPRESSION_OPS / 2] {
            let mut counts = Self::counts(f, leaves, length)?;
            counts.retain(|_, count| count.patterns >= MIN_DISTINCT_LEAVES);
            let score: usize = counts
                .values()
                .map(|count| (length - 1) * count.uses - length)
                .sum();
            if score > saved {
                runs.length = length;
                saved = score;
                best = counts;
            }
        }
        for (i, key) in best.into_keys().enumerate() {
            writeln!(out, "@[reducible] def xls_word_{i} : {key}\n").unwrap();
            runs.names.insert(key, i);
        }
        Ok(runs)
    }

    pub(super) fn bindings(
        &self,
        out: &mut String,
        export: &Export<'_>,
        ops: &[NodeRef],
        variable: &dyn Fn(NodeRef) -> String,
    ) -> Result<(), LeanError> {
        let f = export.f;
        for group in groups(f, ops, self.length) {
            if group.len() == 1 {
                out.push_str("  ");
                emit_binding(out, f, group[0], export.callee, variable, None)?;
                out.push('\n');
                continue;
            }
            let term = if !self.names.is_empty()
                && let Some(run) = binary_run(f, group, self.length)?
                && let Some(i) = self.names.get(&run.definition)
            {
                let [x, y] = run.arguments.map(variable);
                format!("xls_word_{i} {x} {y}")
            } else {
                expression(f, group, variable)?
            };
            writeln!(out, "  let {} := {term}", variable(*group.last().unwrap())).unwrap();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_covers_both_phases_of_alternating_leaves() {
        for n in [0, 1, MAX_SAMPLES, MAX_SAMPLES + 1, 2 * MAX_SAMPLES] {
            let indices: Vec<_> = sample_indices(n).collect();
            assert_eq!(indices.len(), n.min(MAX_SAMPLES));
            assert!(indices.iter().all(|&i| i < n));
            assert!(indices.windows(2).all(|pair| pair[0] < pair[1]));
            if n > MAX_SAMPLES {
                let odd = indices.iter().filter(|&&i| i % 2 == 1).count();
                assert!(odd > MAX_SAMPLES / 4 && odd < 3 * MAX_SAMPLES / 4);
            }
        }
    }
}
