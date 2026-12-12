// SPDX-License-Identifier: Apache-2.0

//! Deterministic nearest-site legalization of movable cells.

use super::grid::{BLOCKED, FREE, Pose};
use super::layout::{MoveMode, MoveUndo};
use super::{Placement, Point};
use anyhow::{Result, ensure};
use std::cmp::Reverse;

/// Walk in order of increasing horizontal distance from an anchor.
fn offsets(center: usize, distance: usize, limit: usize) -> impl Iterator<Item = usize> {
    [
        center.checked_sub(distance),
        (distance != 0).then(|| center + distance),
    ]
    .into_iter()
    .flatten()
    .filter(move |&i| i < limit)
}

impl Placement {
    /// Search weighted Manhattan shells, using the row pitch to relate the
    /// two dimensions. Initial legalization may use the entire grid.
    fn nearest(
        &mut self,
        i: usize,
        cell: usize,
        home: [usize; 2],
        mode: MoveMode,
    ) -> Option<MoveUndo> {
        let f = self.footprint(cell);
        let w = self.grid.width.checked_sub(f.width)? + 1;
        let h = self.grid.height.checked_sub(f.height)? + 1;
        let [x0, y0] = [home[0].min(w - 1), home[1].min(h - 1)];
        let weight = ((self.grid.pitch_dbu[1] as f64 / self.grid.pitch_dbu[0] as f64).round()
            as usize)
            .max(1);
        let mut radius = (w - 1) + (h - 1) * weight;
        if mode == MoveMode::Relocate {
            radius = radius.min(2 * f.width + 4 * weight);
        }
        for dist in 0..=radius {
            for dy in 0..=(dist / weight).min(h - 1) {
                let dx = dist - dy * weight;
                for y in offsets(y0, dy, h) {
                    for x in offsets(x0, dx, w) {
                        if mode == MoveMode::Initial
                            && self.layout.owner[y * self.grid.width + x] != FREE
                        {
                            continue;
                        }
                        let Some(orient) = self.grid.orient(f, x, y) else {
                            continue;
                        };
                        let p = Pose { x, y, orient, cell };
                        if mode == MoveMode::Initial
                            && !f.is_free(&self.layout.owner, self.grid.width, p)
                        {
                            continue;
                        }
                        if let Some(undo) = self.attempt(&[(i, p)], mode) {
                            return Some(undo);
                        }
                    }
                }
            }
        }
        None
    }

    /// Give scarce tall and wide footprints first choice of sites. Ties
    /// follow the continuous target and then the stable instance name.
    pub(super) fn legalize(&mut self, targets: &[Point]) -> Result<()> {
        let mut order = Vec::new();
        let mut required = 0;
        for (i, inst) in self.instances.iter().enumerate() {
            if inst.fixed.is_some() {
                continue;
            }
            let f = self.footprint(self.layout.poses[i].cell);
            ensure!(
                f.width <= self.grid.width && f.height <= self.grid.height,
                "no legal placement for {} within core",
                inst.name
            );
            required += f.width * f.height;
            order.push(i);
        }
        let available = self.grid.mask.iter().filter(|&&s| s == FREE).count();
        ensure!(
            required <= available,
            "insufficient placement capacity: need {required} sites, have {available}"
        );
        order.sort_by(|&a, &b| {
            let rank = |i: usize| {
                let f = self.footprint(self.layout.poses[i].cell);
                Reverse((f.height, f.width))
            };
            rank(a)
                .cmp(&rank(b))
                .then_with(|| targets[a][1].total_cmp(&targets[b][1]))
                .then_with(|| targets[a][0].total_cmp(&targets[b][0]))
                .then_with(|| self.instances[a].name.cmp(&self.instances[b].name))
        });
        for i in order {
            let cell = self.layout.poses[i].cell;
            let f = self.footprint(cell);
            let index = |axis: usize, n: usize| {
                let origin = self.grid.origin[axis] as f64;
                let pitch = self.grid.pitch_dbu[axis] as f64;
                ((targets[i][axis] - origin) / pitch - n as f64 * 0.5)
                    .round()
                    .max(0.) as usize
            };
            let home = [index(0, f.width), index(1, f.height)];
            ensure!(
                self.nearest(i, cell, home, MoveMode::Initial).is_some(),
                "legalization search found no legal placement for {} ({})",
                self.instances[i].name,
                self.shape(cell).name
            );
        }
        Ok(())
    }

    /// Move following or preceding neighbors just far enough to make room.
    /// Multi-row neighbors and fixed obstacles stop a horizontal shift.
    fn push_chain(&self, i: usize, mut p: Pose, right: bool) -> Option<Vec<(usize, Pose)>> {
        let old = self.layout.poses[i];
        let f = self.footprint(p.cell);
        let before = self.footprint(old.cell);
        if f.height != 1 || before.height != 1 {
            return None;
        }
        // Keep the opposite edge fixed. The two cursors track the original
        // row boundary and its new location after compaction.
        let end = old.x + before.width;
        let (mut read, mut edge) = if right {
            (end, old.x + f.width)
        } else {
            p.x = end.checked_sub(f.width)?;
            (old.x, p.x)
        };
        let row = self.layout.row(p.y, self.grid.width);
        let mut moves = vec![(i, p)];
        // Once the moved edge coincides with the old edge, every
        // subsequent footprint is unchanged and need not enter the journal.
        while read != edge {
            let column = if right { read } else { read.checked_sub(1)? };
            let Some(&next) = row.get(column) else { break };
            let gap = if right {
                read.saturating_sub(edge)
            } else {
                edge.saturating_sub(read)
            };
            if next == BLOCKED || gap >= self.grid.min_gap {
                break;
            }
            if next == FREE {
                read = if right { read + 1 } else { read - 1 };
                continue;
            }
            let mut q = self.layout.poses[next];
            let other = self.footprint(q.cell);
            if other.height != 1 || moves.len() > 16 {
                return None;
            }
            if right {
                read = q.x + other.width;
                q.x = edge;
                edge += other.width;
            } else {
                read = q.x;
                edge = edge.checked_sub(other.width)?;
                q.x = edge;
            }
            moves.push((next, q));
        }
        (moves.len() > 1).then_some(moves)
    }

    /// First retain the old origin and orientation. Then try compacting
    /// either side and finally permit a bounded row change.
    pub(super) fn repair(&mut self, i: usize, cell: usize) -> Option<MoveUndo> {
        if self.instances[i].fixed.is_some() {
            return None;
        }
        let old = self.layout.poses[i];
        let p = Pose { cell, ..old };
        if let Some(undo) = self.attempt(&[(i, p)], MoveMode::Relocate) {
            return Some(undo);
        }
        for right in [true, false] {
            if let Some(chain) = self.push_chain(i, p, right)
                && let Some(undo) = self.attempt(&chain, MoveMode::Relocate)
            {
                return Some(undo);
            }
        }
        self.nearest(i, cell, [old.x, old.y], MoveMode::Relocate)
    }
}
