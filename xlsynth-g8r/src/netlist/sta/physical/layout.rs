// SPDX-License-Identifier: Apache-2.0

//! Validate proposed cell locations and apply a group of edits atomically.

mod spacing;

use super::Placement;
use super::grid::{FREE, Footprint, Grid, Pose};
use anyhow::{Context, Result, ensure};
use spacing::Boundary;
use std::collections::BTreeSet;
use std::ops::Range;

/// An occupied site holds an instance index. The grid supplies the initial
/// mask of free sites and permanent obstacles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Layout {
    pub poses: Vec<Pose>,
    pub owner: Vec<usize>,
    boundaries: Vec<Vec<Boundary>>,
}

impl Layout {
    pub fn new(grid: &Grid, poses: Vec<Pose>) -> Self {
        Self {
            poses,
            owner: grid.mask.clone(),
            boundaries: vec![Vec::new(); grid.height],
        }
    }

    pub fn row(&self, y: usize, width: usize) -> &[usize] {
        &self.owner[y * width..(y + 1) * width]
    }
}

/// Whether the old poses already occupy sites in the layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MoveMode {
    /// The old poses are placeholders. Rollback leaves their sites free.
    Initial,
    /// Release the old sites before moving and reclaim them on rollback.
    Relocate,
}

/// Only changed poses and row boundaries need saving. Occupancy follows
/// directly from the poses, except during initial placement.
#[derive(Debug)]
pub(super) struct MoveUndo {
    pub poses: Vec<(usize, Pose)>,
    rows: Vec<(usize, Vec<Boundary>)>,
    mode: MoveMode,
}

impl Footprint {
    /// One span of the flat occupancy array per row of a checked footprint.
    fn spans(self, p: Pose, stride: usize) -> impl Iterator<Item = Range<usize>> {
        (p.y..p.y + self.height).map(move |y| {
            let start = y * stride + p.x;
            start..start + self.width
        })
    }

    pub fn is_free(self, owner: &[usize], stride: usize, p: Pose) -> bool {
        self.spans(p, stride)
            .all(|span| owner[span].iter().all(|&v| v == FREE))
    }

    fn stamp(self, owner: &mut [usize], stride: usize, p: Pose, id: usize) {
        for span in self.spans(p, stride) {
            owner[span].fill(id);
        }
    }
}

impl Placement {
    /// Only movable masters have a site footprint. Check row tiling and
    /// orientation before reading any sites from the occupancy map.
    fn checked_footprint(&self, p: Pose) -> Option<Footprint> {
        let f = self.shapes.get(p.cell)?.as_ref()?.footprint?;
        let row = self.grid.orient(f, p.x, p.y)?;
        (row == p.orient || self.grid.can_mirror(f) && row.mirrored() == p.orient).then_some(f)
    }

    /// Rebuild occupancy independently before trusting it for spacing checks.
    pub(super) fn check_layout(&self) -> Result<()> {
        let mut rebuilt = self.grid.mask.clone();
        for (i, inst) in self.instances.iter().enumerate() {
            if inst.fixed.is_some() {
                continue;
            }
            let p = self.layout.poses[i];
            let f = self
                .checked_footprint(p)
                .with_context(|| format!("illegal row or orientation for {}", inst.name))?;
            ensure!(
                f.is_free(&rebuilt, self.grid.width, p),
                "overlap with a cell or blockage at {}",
                inst.name
            );
            f.stamp(&mut rebuilt, self.grid.width, p, i);
        }
        ensure!(rebuilt == self.layout.owner, "stale placement occupancy");
        for y in 0..self.grid.height {
            ensure!(self.valid_boundaries(y), "illegal spacing in row {y}");
        }
        Ok(())
    }

    fn stamp_cell(&mut self, p: Pose, id: usize) {
        self.footprint(p.cell)
            .stamp(&mut self.layout.owner, self.grid.width, p, id);
    }

    /// Clear all new positions before restoring any originals. Old and new
    /// footprints of distinct instances can overlap during a chain shift.
    fn unwind(&mut self, undo: MoveUndo, placed: usize) {
        for &(i, _) in &undo.poses[..placed] {
            self.stamp_cell(self.layout.poses[i], FREE);
        }
        for (i, p) in undo.poses {
            self.layout.poses[i] = p;
            if undo.mode == MoveMode::Relocate {
                self.stamp_cell(p, i);
            }
        }
        for (y, old) in undo.rows {
            self.layout.boundaries[y] = old;
        }
    }

    pub(super) fn restore(&mut self, undo: MoveUndo) {
        let n = undo.poses.len();
        self.unwind(undo, n);
    }

    /// Validate every request before releasing any sites. A repeated instance
    /// would leave more occupied footprints than recorded poses.
    fn prepare_moves(&self, moves: &[(usize, Pose)], mode: MoveMode) -> Option<MoveUndo> {
        let mut seen = BTreeSet::new();
        let mut poses = Vec::with_capacity(moves.len());
        for &(i, p) in moves {
            if self.instances.get(i)?.fixed.is_some() || (moves.len() > 1 && !seen.insert(i)) {
                return None;
            }
            self.checked_footprint(p)?;
            poses.push((i, self.layout.poses[i]));
        }
        Some(MoveUndo {
            poses,
            rows: Vec::new(),
            mode,
        })
    }

    /// A mirror or pin-only edit leaves every occupied site and boundary
    /// unchanged. Masters in the same implant class share the same minimum
    /// run and clearance, so equal extents preserve the spacing checks.
    /// Save the old pose for wire estimation and rollback.
    fn same_occupancy(&self, old: Pose, new: Pose) -> bool {
        let a = self.shape(old.cell);
        let b = self.shape(new.cell);
        old.x == new.x && old.y == new.y && a.geometry.size == b.geometry.size && a.class == b.class
    }

    /// Try all moves together and check spacing on the resulting layout.
    ///
    /// - `Some(undo)` means all moves succeeded. Call `restore(undo)` to revert
    ///   them.
    /// - `None` means the moves were rejected and the layout is unchanged.
    ///
    /// This check is conservative and can reject a legal move. It keeps
    /// implant boundaries fixed in untouched rows and tries only a limited
    /// number of boundary combinations in affected rows.
    pub(super) fn attempt(&mut self, moves: &[(usize, Pose)], mode: MoveMode) -> Option<MoveUndo> {
        let mut undo = self.prepare_moves(moves, mode)?;
        if mode == MoveMode::Relocate
            && let &[(i, p)] = moves
            && self.same_occupancy(self.layout.poses[i], p)
        {
            self.layout.poses[i] = p;
            return Some(undo);
        }

        let mut rows = BTreeSet::new();
        if mode == MoveMode::Relocate {
            for &(_, p) in &undo.poses {
                rows.extend(p.y..p.y + self.footprint(p.cell).height);
                self.stamp_cell(p, FREE);
            }
        }
        for (placed, &(i, p)) in moves.iter().enumerate() {
            let f = self.footprint(p.cell);
            if !f.is_free(&self.layout.owner, self.grid.width, p) {
                self.unwind(undo, placed);
                return None;
            }
            rows.extend(p.y..p.y + f.height);
            self.layout.poses[i] = p;
            self.stamp_cell(p, i);
        }
        // Save and clear all affected rows before checking any neighbors.
        undo.rows = rows
            .into_iter()
            .map(|y| (y, std::mem::take(&mut self.layout.boundaries[y])))
            .collect();
        for group in undo.rows.chunk_by(|a, b| a.0 + 1 == b.0) {
            let first = group[0].0;
            let range = first..first + group.len();
            if self.rebuild_boundaries(range).is_none() {
                self.restore(undo);
                return None;
            }
        }
        Some(undo)
    }
}
