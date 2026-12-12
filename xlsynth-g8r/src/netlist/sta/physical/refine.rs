// SPDX-License-Identifier: Apache-2.0

//! One deterministic sweep over legal cell locations and orientations.

use super::grid::Pose;
use super::layout::MoveMode;
use super::{PhysicalUndo, Placement};
use anyhow::{Context, Result};
use smallvec::SmallVec;

impl Placement {
    /// Try a mirror first, then nearby sites in a fixed order. The grid
    /// supplies the orientation for each destination row.
    fn candidates(&self, old: Pose) -> SmallVec<[Pose; 7]> {
        let footprint = self.footprint(old.cell);
        let mut poses = SmallVec::new();
        if self.grid.can_mirror(footprint) {
            poses.push(Pose {
                orient: old.orient.mirrored(),
                ..old
            });
        }
        let width = footprint.width as isize;
        for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-width, 0), (width, 0)] {
            let (Some(x), Some(y)) = (old.x.checked_add_signed(dx), old.y.checked_add_signed(dy))
            else {
                continue;
            };
            if let Some(orient) = self.grid.orient(footprint, x, y) {
                let pose = Pose {
                    x,
                    y,
                    orient,
                    ..old
                };
                if !poses.contains(&pose) {
                    poses.push(pose);
                }
            }
        }
        poses
    }

    /// Score each incident tree once, including input nets that anchor the
    /// placement but contribute no load to a cell driver.
    fn incident_length_dbu(&self, i: usize) -> f64 {
        self.instances[i]
            .nets
            .iter()
            .map(|&net| &self.wires[net])
            .filter(|wire| !wire.clock)
            .map(|wire| self.length_dbu(wire))
            .sum()
    }

    /// Restore each trial before evaluating the next candidate. Score in
    /// database units to avoid rounding each net separately into microns.
    fn best_move(&mut self, i: usize) -> Option<Pose> {
        let mut best = None;
        let mut shortest = self.incident_length_dbu(i);
        // Fractional pin offsets round when added to a site coordinate.
        // Allow for x and y at both endpoints of both compared distances.
        let scale = self
            .grid
            .bounds()
            .into_iter()
            .map(f64::abs)
            .fold(shortest, f64::max);
        let roundoff = 8.0 * f64::EPSILON * scale;
        for pose in self.candidates(self.layout.poses[i]) {
            let Some(undo) = self.attempt(&[(i, pose)], MoveMode::Relocate) else {
                continue;
            };
            let length = self.incident_length_dbu(i);
            self.restore(undo);
            if shortest - length > roundoff {
                shortest = length;
                best = Some(pose);
            }
        }
        best
    }

    /// Save edits in application order. Undo in reverse because successive
    /// moves can update the same row or wire.
    pub(in crate::netlist) fn refinement(&mut self) -> Result<Vec<PhysicalUndo>> {
        let mut journal = Vec::new();
        for i in 0..self.instances.len() {
            if self.instances[i].fixed.is_some() {
                continue;
            }
            let Some(pose) = self.best_move(i) else {
                continue;
            };
            let edit = self
                .attempt(&[(i, pose)], MoveMode::Relocate)
                .context("failed to replay a legal placement move")
                .and_then(|moves| self.refresh(moves));
            match edit {
                Ok(undo) => journal.push(undo),
                Err(err) => {
                    for undo in journal.into_iter().rev() {
                        self.rollback(undo);
                    }
                    return Err(err);
                }
            }
        }
        Ok(journal)
    }
}
