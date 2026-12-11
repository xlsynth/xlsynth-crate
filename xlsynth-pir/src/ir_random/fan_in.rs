// SPDX-License-Identifier: Apache-2.0

//! Structural coverage for wiring a completed random block.

use crate::ir::{Node, NodeRef};
use crate::ir_utils::operands;

const PREFER_UNCOVERED: u64 = 1 << 63;
// Bound the quadratic cone table to 128 KiB regardless of the node budget.
const MAX_NODES: usize = 1024;

pub(super) fn prefer_uncovered(choice: u64) -> bool {
    choice & PREFER_UNCOVERED != 0
}

/// Cached transitive fan-in for one immutable body, including each node itself.
pub(super) struct FanInCoverage {
    /// Row-major bitsets, one row per node in generation order.
    cones: Vec<u64>,
    covered: Vec<u64>,
    ties: Vec<NodeRef>,
}

impl FanInCoverage {
    /// Builds each cone once by unioning those of its already-emitted operands.
    pub(super) fn new(nodes: &[Node]) -> Option<Self> {
        if nodes.len() > MAX_NODES {
            return None;
        }
        let words = nodes.len().div_ceil(64);
        let mut cones = vec![0; nodes.len() * words];
        for (i, node) in nodes.iter().enumerate() {
            let (earlier, rest) = cones.split_at_mut(i * words);
            let row = &mut rest[..words];
            row[i / 64] = 1 << (i % 64);
            for operand in operands(&node.payload) {
                let start = operand.index * words;
                for (dst, src) in row.iter_mut().zip(&earlier[start..start + words]) {
                    *dst |= src;
                }
            }
        }
        Some(Self {
            cones,
            covered: vec![0; words],
            ties: Vec::new(),
        })
    }

    /// Marks the entire path to a control or data source, even for random
    /// picks.
    pub(super) fn cover(&mut self, source: NodeRef) {
        let start = source.index * self.covered.len();
        for (seen, word) in self.covered.iter_mut().zip(&self.cones[start..]) {
            *seen |= word;
        }
    }

    fn score(&self, source: NodeRef) -> u32 {
        let start = source.index * self.covered.len();
        self.covered
            .iter()
            .zip(&self.cones[start..])
            .map(|(seen, word)| (word & !seen).count_ones())
            .sum()
    }

    /// Breaks ties in stable candidate order using the remaining wiring bits.
    fn choose_uncovered(&mut self, candidates: &[NodeRef], choice: u64) -> NodeRef {
        self.ties.clear();
        let mut best = 0;
        for &source in candidates {
            let score = self.score(source);
            if score > best {
                self.ties.clear();
                best = score;
            }
            if score == best {
                self.ties.push(source);
            }
        }
        self.ties[((choice & !PREFER_UNCOVERED) % self.ties.len() as u64) as usize]
    }
}

/// Selects from an existing pool without consuming more body or wiring entropy.
pub(super) fn choose_source(
    candidates: &[NodeRef],
    choice: u64,
    coverage: Option<&mut FanInCoverage>,
) -> NodeRef {
    let uniform = || candidates[(choice % candidates.len() as u64) as usize];
    let Some(coverage) = coverage else {
        return uniform();
    };
    let source = if prefer_uncovered(choice) {
        coverage.choose_uncovered(candidates, choice)
    } else {
        uniform()
    };
    coverage.cover(source);
    source
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Binop, NodePayload, Type, Unop};

    fn node(payload: NodePayload) -> Node {
        Node {
            text_id: 0,
            name: None,
            ty: Type::Bits(1),
            payload,
            pos: None,
        }
    }

    #[test]
    fn overlaps_count_once_and_random_choices_cover_ancestors() {
        let [x, a, b, c, d, e] = std::array::from_fn(|index| NodeRef { index });
        let nodes = [
            node(NodePayload::Param),
            node(NodePayload::Unop(Unop::Not, x)),
            node(NodePayload::Binop(Binop::Add, a, a)),
            node(NodePayload::Unop(Unop::Neg, x)),
            node(NodePayload::Unop(Unop::Not, c)),
            node(NodePayload::Binop(Binop::Add, a, c)),
        ];
        let mut coverage = FanInCoverage::new(&nodes).unwrap();
        // Both b and d initially cover three unique nodes despite b using a
        // twice.
        assert_eq!(coverage.score(b), 3);
        assert_eq!(coverage.choose_uncovered(&[b, d], PREFER_UNCOVERED), b);
        assert_eq!(coverage.choose_uncovered(&[b, d], PREFER_UNCOVERED | 1), d);
        let candidates = [a, b, d];
        assert_eq!(choose_source(&candidates, 0, Some(&mut coverage)), a);
        // Picking a covers x and a. Only c and the sum e are new.
        assert_eq!(coverage.score(e), 2);
        assert_eq!(
            choose_source(&candidates, PREFER_UNCOVERED, Some(&mut coverage)),
            d
        );
        assert_eq!(
            choose_source(&candidates, PREFER_UNCOVERED, Some(&mut coverage)),
            b
        );
    }

    #[test]
    fn cones_span_words_and_oversized_blocks_keep_original_selection() {
        let mut nodes = vec![node(NodePayload::Param); MAX_NODES];
        let first = NodeRef { index: 0 };
        let last = NodeRef {
            index: MAX_NODES - 1,
        };
        nodes[last.index] = node(NodePayload::Unop(Unop::Not, first));
        let mut coverage = FanInCoverage::new(&nodes).unwrap();
        assert_eq!(coverage.score(last), 2);
        coverage.cover(first);
        assert_eq!(coverage.score(last), 1);
        nodes.push(node(NodePayload::Param));
        let mut oversized = FanInCoverage::new(&nodes);
        assert!(oversized.is_none());
        let candidates = [first, last, NodeRef { index: 1 }];
        assert_eq!(
            choose_source(&candidates, PREFER_UNCOVERED, oversized.as_mut()),
            candidates[2]
        );
    }
}
