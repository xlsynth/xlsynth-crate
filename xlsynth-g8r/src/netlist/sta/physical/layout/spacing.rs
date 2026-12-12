// SPDX-License-Identifier: Apache-2.0

//! Horizontal runs can extend into whitespace. Keep a feasible boundary
//! between different implant classes so adjacent rows can check clearance.

use super::super::grid::{BLOCKED, FREE};
use super::super::{Placement, Shape};
use std::ops::RangeInclusive;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Boundary {
    x: usize,
    clearance: usize,
}

impl Placement {
    /// Boundaries in adjacent rows must align or satisfy both clearances.
    fn clears_neighbors(&self, y: usize, x: usize, clearance: usize) -> bool {
        let rows = &self.layout.boundaries;
        let above = rows.get(y + 1);
        let below = y.checked_sub(1).map(|i| &rows[i]);
        below
            .into_iter()
            .chain(above)
            .flatten()
            .all(|edge| x == edge.x || x.abs_diff(edge.x) >= clearance.max(edge.clearance))
    }

    /// Walk the row once, skipping occupied footprints. A blockage or the
    /// right edge ends a run. A completely empty segment needs no spacer.
    ///
    /// For example, A and B are different implant classes and dots are free
    /// sites.
    ///
    /// ```text
    /// edge  0 1 2 3 4 5 6
    /// site   A A . . B B
    /// ```
    ///
    /// The boundary can lie at edge 2, 3 or 4. If A needs a run of three
    /// sites, only 3 and 4 remain. The caller selects a split or checks a
    /// saved one against this interval and the neighboring rows.
    fn walk_row(
        &self,
        y: usize,
        mut split: impl FnMut(RangeInclusive<usize>, usize) -> Option<usize>,
    ) -> Option<()> {
        let row = self.layout.row(y, self.grid.width);
        let mut previous: Option<&Shape> = None;
        let mut run_start = 0;
        let mut x = 0;
        while x <= row.len() {
            let end = x;
            while row.get(x) == Some(&FREE) {
                x += 1;
            }
            let id = row.get(x).copied().unwrap_or(BLOCKED);
            let gap = x - end;
            if (previous.is_some() || id != BLOCKED) && gap > 0 && gap < self.grid.min_gap {
                return None;
            }
            if id == BLOCKED {
                if previous.is_some_and(|a| x - run_start < a.min_run) {
                    return None;
                }
                previous = None;
                x += 1;
                run_start = x;
                continue;
            }

            let cell = self.layout.poses[id].cell;
            let current = self.shape(cell);
            if let Some(last) = previous
                && last.class != current.class
            {
                let earliest = end.max(run_start + last.min_run);
                run_start = split(earliest..=x, last.clearance.max(current.clearance))?;
            }
            previous = Some(current);
            x += self.footprint(cell).width;
        }
        Some(())
    }

    /// The earliest feasible split leaves the most space for the next run.
    pub(super) fn row_boundaries(&self, y: usize) -> Option<Vec<Boundary>> {
        let mut edges = Vec::new();
        self.walk_row(y, |mut range, clearance| {
            let x = range.find(|&x| self.clears_neighbors(y, x, clearance))?;
            edges.push(Boundary { x, clearance });
            Some(x)
        })?;
        Some(edges)
    }

    /// Check the saved split itself. A neighbor may since have moved away,
    /// making an earlier split possible without invalidating the saved one.
    pub(super) fn valid_boundaries(&self, y: usize) -> bool {
        let mut saved = self.layout.boundaries[y].iter();
        let valid = self.walk_row(y, |range, clearance| {
            let edge = saved.next()?;
            (edge.clearance == clearance
                && range.contains(&edge.x)
                && self.clears_neighbors(y, edge.x, clearance))
            .then_some(edge.x)
        });
        valid.is_some() && saved.next().is_none()
    }
}
