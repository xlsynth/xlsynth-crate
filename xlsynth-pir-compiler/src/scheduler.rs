// SPDX-License-Identifier: Apache-2.0

//! Prefer scheduling reads before updates without breaking dependencies or
//! observable effect order. The final schedule still needs a liveness check.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use xlsynth_pir::ir::{NodePayload, NodeRef, Type};
use xlsynth_pir::ir_utils::{is_observable_effect_root, operands};

use crate::in_place_analysis::{borrowed_operands, last_reads, update_source};
use crate::{Body, CompilerError, NativeValueLayout};

/// Hard data and effect edges may never be broken. If competing array
/// updates make the preferred order impossible, release the least expensive
/// ready update. Its array gets a separate slot if any readers remain.
#[derive(Default)]
struct Dependencies {
    users: Vec<usize>,
    predecessors: usize,
    writers: Vec<usize>,
    readers: usize,
    copy_bytes: usize,
    released_bytes: usize,
}

/// Schedule nodes that release large buffers first, using the original
/// scalar-pressure or interpreter order as the deterministic tie breaker.
#[derive(Default)]
struct Ready {
    ordinary: BinaryHeap<(usize, Reverse<usize>)>,
    waiting: BinaryHeap<Reverse<(usize, usize)>>,
}

impl Ready {
    fn enqueue(&mut self, pos: usize, deps: &Dependencies) {
        if deps.predecessors != 0 {
            return;
        }
        if deps.readers == 0 {
            self.ordinary.push((deps.released_bytes, Reverse(pos)));
        } else {
            self.waiting.push(Reverse((deps.copy_bytes, pos)));
        }
    }

    fn pop(&mut self, dag: &[Dependencies]) -> Option<usize> {
        if let Some((_, Reverse(pos))) = self.ordinary.pop() {
            return Some(pos);
        }
        while let Some(Reverse((_, pos))) = self.waiting.pop() {
            // A node promoted to the ordinary queue left a stale entry.
            if dag[pos].readers != 0 {
                return Some(pos);
            }
        }
        None
    }
}

/// Add reader-before-update preferences in one scan over the use edges.
/// Choose at most one writer per array. A last read through a deferred view
/// is an estimate until all ordering decisions are complete.
pub(super) fn schedule(body: Body<'_>, order: &mut [NodeRef]) -> Result<(), CompilerError> {
    let source = |n| update_source(&body.get_node(n).payload);
    if !order.iter().any(|&n| source(n).is_some()) {
        return Ok(());
    }
    let last = last_reads(body, order);
    let mut writer = vec![None; body.nodes.len()];
    for (pos, &n) in order.iter().enumerate() {
        if let Some(array) = source(n)
            && last[array.index].pos < order.len()
        {
            writer[array.index] = Some(pos);
        }
    }
    if !writer
        .iter()
        .enumerate()
        .any(|(i, &w)| w.is_some_and(|pos| pos < last[i].pos))
    {
        return Ok(());
    }

    let mut dag: Vec<_> = order.iter().map(|_| Dependencies::default()).collect();
    let mut positions = vec![0; body.nodes.len()];
    let mut effect = None;
    for (pos, &n) in order.iter().enumerate() {
        positions[n.index] = pos;
        let node = body.get_node(n);
        if matches!(node.ty, Type::Array(_)) {
            let bytes = NativeValueLayout::from_type(&node.ty)?.byte_count();
            if let Some(w) = writer[n.index] {
                dag[w].copy_bytes = bytes;
            }
            if last[n.index].pos < order.len()
                && !body.has_destination(n)
                && !matches!(
                    node.payload,
                    NodePayload::Param
                        | NodePayload::InputPort { .. }
                        | NodePayload::RegisterRead { .. }
                        | NodePayload::Literal(_)
                )
            {
                let freed = &mut dag[last[n.index].pos].released_bytes;
                *freed = freed.saturating_add(bytes);
            }
        }
        let views = borrowed_operands(node);
        for arg in operands(&node.payload) {
            dag[positions[arg.index]].users.push(pos);
            dag[pos].predecessors += 1;
            if let Some(w) = writer[arg.index]
                && w != pos
            {
                let reader = if !views.is_empty() {
                    last[n.index].pos
                } else {
                    pos
                };
                if reader < order.len() && reader != w {
                    dag[reader].writers.push(w);
                    dag[w].readers += 1;
                }
            }
        }
        if is_observable_effect_root(&node.payload)
            && let Some(prev) = effect.replace(pos)
        {
            dag[prev].users.push(pos);
            dag[pos].predecessors += 1;
        }
    }

    let mut ready = Ready::default();
    for (pos, deps) in dag.iter().enumerate() {
        ready.enqueue(pos, deps);
    }
    let original = order.to_vec();
    for n in order {
        let pos = ready
            .pop(&dag)
            .expect("the original order satisfies hard dependencies");
        *n = original[pos];
        // A forced writer no longer waits for outstanding readers.
        dag[pos].readers = 0;
        for user in std::mem::take(&mut dag[pos].users) {
            dag[user].predecessors -= 1;
            if dag[user].predecessors == 0 {
                ready.enqueue(user, &dag[user]);
            }
        }
        for writer in std::mem::take(&mut dag[pos].writers) {
            if dag[writer].readers != 0 {
                dag[writer].readers -= 1;
                if dag[writer].readers == 0 {
                    ready.enqueue(writer, &dag[writer]);
                }
            }
        }
    }
    Ok(())
}
