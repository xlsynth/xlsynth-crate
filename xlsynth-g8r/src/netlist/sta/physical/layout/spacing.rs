// SPDX-License-Identifier: Apache-2.0

//! Horizontal runs can extend into whitespace. Keep a feasible boundary
//! between different implant classes so adjacent rows can check clearance.

use super::super::grid::{BLOCKED, FREE};
use super::super::{Placement, Shape};
use std::ops::{Range, RangeInclusive};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Boundary {
    x: usize,
    clearance: usize,
}

impl Boundary {
    fn clears(self, other: Self) -> bool {
        self.x == other.x || self.x.abs_diff(other.x) >= self.clearance.max(other.clearance)
    }

    // The first position to the right that could clear a conflicting edge.
    fn next_clear_x(self, other: Self) -> usize {
        if self.x < other.x {
            other.x
        } else {
            other.x.saturating_add(self.clearance.max(other.clearance))
        }
    }
}

#[derive(Clone, Copy)]
enum SplitChoice<'a> {
    Earliest,
    Forced,
    AtLeast(&'a [Boundary]),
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
            .all(|&edge| edge.clears(Boundary { x, clearance }))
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
    fn row_boundaries(&self, y: usize, choice: SplitChoice<'_>) -> Option<Vec<Boundary>> {
        let mut edges = Vec::new();
        self.walk_row(y, |range, clearance| {
            let mut start = *range.start();
            if let SplitChoice::AtLeast(lower) = choice {
                start = start.max(lower[edges.len()].x);
            }
            let mut allowed =
                (start..=*range.end()).filter(|&x| self.clears_neighbors(y, x, clearance));
            let x = allowed.next()?;
            if !matches!(choice, SplitChoice::Forced) || allowed.next().is_none() {
                edges.push(Boundary { x, clearance });
            }
            Some(x)
        })?;
        Some(edges)
    }

    fn scan_rows(&mut self, rows: impl Iterator<Item = usize>) -> Option<()> {
        for y in rows {
            self.layout.boundaries[y] = self.row_boundaries(y, SplitChoice::Earliest)?;
        }
        Some(())
    }

    /// A single row only needs one scan. If an early choice blocks a later
    /// row, try that end first before searching for compatible splits.
    pub(super) fn rebuild_boundaries(&mut self, rows: Range<usize>) -> Option<()> {
        let forward = self.scan_rows(rows.clone());
        if forward.is_some() || rows.len() == 1 {
            return forward;
        }
        self.layout.boundaries[rows.clone()].fill_with(Vec::new);
        if self.scan_rows(rows.clone().rev()).is_some() {
            return Some(());
        }
        self.layout.boundaries[rows.clone()].fill_with(Vec::new);
        self.propagate_forced(rows.clone())?;
        let solution = self.joint_boundaries(rows.clone())?;
        for (y, edges) in rows.zip(solution) {
            self.layout.boundaries[y] = edges;
        }
        Some(())
    }

    /// A split with just one possible position constrains its neighbors in
    /// every solution. Adding more such constraints can only narrow choices.
    fn propagate_forced(&mut self, rows: Range<usize>) -> Option<()> {
        loop {
            let mut changed = false;
            for y in rows.clone() {
                let fixed = self.row_boundaries(y, SplitChoice::Forced)?;
                changed |= fixed != self.layout.boundaries[y];
                self.layout.boundaries[y] = fixed;
            }
            if !changed {
                return Some(());
            }
        }
    }

    /// Start each row at its earliest splits given the forced boundaries.
    /// For a conflict at a < b, either the left split must reach at least b
    /// or the right split must reach at least a + clearance. Raising one
    /// lower bound can push later splits in that row to the right.
    fn joint_boundaries(&self, group: Range<usize>) -> Option<Vec<Vec<Boundary>>> {
        // Bound the cost of a failed placement trial on highly ambiguous
        // rows. Exhausting the search can reject a move, never admit one.
        const MAX_TRIALS: usize = 64;
        let first = group.start;
        let initial = group
            .map(|y| self.row_boundaries(y, SplitChoice::Earliest))
            .collect::<Option<Vec<_>>>()?;
        let mut pending = vec![initial];
        for _ in 0..MAX_TRIALS {
            let rows = pending.pop()?;
            let Some(options) = conflict(&rows) else {
                return Some(rows);
            };
            for (y, i, x) in options {
                let mut next = rows.clone();
                next[y][i].x = x;
                let bounds = SplitChoice::AtLeast(&next[y]);
                if let Some(edges) = self.row_boundaries(first + y, bounds) {
                    next[y] = edges;
                    pending.push(next);
                }
            }
        }
        None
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

/// Two alternatives (row, boundary index, new minimum x) for the first
/// conflict.
fn conflict(rows: &[Vec<Boundary>]) -> Option<[(usize, usize, usize); 2]> {
    for (y, pair) in rows.windows(2).enumerate() {
        for (i, &a) in pair[0].iter().enumerate() {
            for (j, &b) in pair[1].iter().enumerate() {
                if !a.clears(b) {
                    return Some([(y, i, a.next_clear_x(b)), (y + 1, j, b.next_clear_x(a))]);
                }
            }
        }
    }
    None
}
