// SPDX-License-Identifier: Apache-2.0

//! Spring-based quadratic placement for a mapped netlist.
//!
//! Model each non-clock net as a set of springs between cell centers and
//! I/O pins, with weights normalized per net. Small nets use a clique.
//! Large nets use a star to keep the number of springs linear. I/O pins
//! and fixed cell centers stay anchored while the solver relaxes the other
//! vertices to reduce the weighted sum of squared spring lengths.
//!
//! Springs alone can pull several cells to the same location. Recursive
//! bisection distributes cell area according to each region's available
//! placement capacity. Each round increases the pull toward the resulting
//! spreading targets. Cells can still overlap, so the legalizer searches
//! for compatible sites near the final positions.

use super::{Placement, Point, Rect};

impl Placement {
    /// Return one continuous center position per instance, in netlist order.
    pub(super) fn targets(&self) -> Vec<Point> {
        let core = self.grid.bounds();
        let center = [(core[0] + core[2]) * 0.5, (core[1] + core[3]) * 0.5];
        let capacity = self.grid.capacity();
        let mut points = vec![center; self.instances.len()];
        let mut order = Vec::new();
        let mut areas = Vec::new();
        for (i, inst) in self.instances.iter().enumerate() {
            let size = self.shape(self.layout.poses[i].cell).geometry.size;
            areas.push(size[0] as f64 * size[1] as f64);
            if let Some(at) = inst.fixed {
                for k in 0..2 {
                    points[i][k] = at[k] as f64 + size[k] as f64 * 0.5;
                }
            } else {
                order.push(i);
            }
        }
        order.sort_by_key(|&i| &self.instances[i].name);
        let mut partition = order.clone();
        let mut neighbors = vec![Vec::new(); points.len()];
        for wire in self.wires.iter().filter(|w| !w.clock) {
            let mut nodes = wire.pins.iter().map(|p| p.instance).collect::<Vec<_>>();
            nodes.sort_unstable();
            nodes.dedup();
            for port in &wire.ports {
                nodes.push(points.len());
                points.push(port.point);
                neighbors.push(Vec::new());
            }
            let k = nodes.len();
            if k > 32 {
                let star = points.len();
                points.push(center);
                neighbors.push(Vec::new());
                order.push(star);
                let weight = k as f64 / (k - 1) as f64;
                for &i in &nodes {
                    neighbors[i].push((star, weight));
                    neighbors[star].push((i, weight));
                }
            } else if k > 1 {
                let weight = 1. / (k - 1) as f64;
                for (index, &a) in nodes.iter().enumerate() {
                    for &b in &nodes[index + 1..] {
                        neighbors[a].push((b, weight));
                        neighbors[b].push((a, weight));
                    }
                }
            }
        }
        let mut targets = vec![center; self.instances.len()];
        for _ in 0..35 {
            relax(&mut points, &neighbors, &order, core, &targets, 0., 1.38);
        }
        // Gradually increase the weight of the spreading targets relative
        // to net attraction. These are dimensionless solver parameters.
        for (round, weight) in [
            0.005, 0.01, 0.02, 0.04, 0.08, 0.12, 0.2, 0.4, 0.7, 1., 1.4, 1.8,
        ]
        .into_iter()
        .enumerate()
        {
            let spread = Spread {
                points: &points,
                areas: &areas,
                capacity: &capacity,
            };
            spread.bisect(
                &mut partition,
                core,
                round % 2,
                if round < 5 { 8 } else { 10 },
                &mut targets,
            );
            for _ in 0..4 {
                relax(
                    &mut points,
                    &neighbors,
                    &order,
                    core,
                    &targets,
                    weight,
                    1.12,
                );
            }
        }
        points.truncate(self.instances.len());
        points
    }
}
fn intersection_area(a: Rect, b: Rect) -> f64 {
    (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0)
}
/// Moves each free vertex toward its neighbors and optional spreading target.
fn relax(
    points: &mut [Point],
    neighbors: &[Vec<(usize, f64)>],
    order: &[usize],
    core: Rect,
    targets: &[Point],
    weight: f64,
    relaxation: f64,
) {
    for &i in order {
        let (mut sum, mut total) = targets.get(i).map_or(([0.0; 2], 0.0), |p| {
            ([p[0] * weight, p[1] * weight], weight)
        });
        for &(j, w) in &neighbors[i] {
            sum[0] += w * points[j][0];
            sum[1] += w * points[j][1];
            total += w;
        }
        if total == 0.0 {
            continue;
        }
        for axis in 0..2 {
            let position = points[i][axis] + relaxation * (sum[axis] / total - points[i][axis]);
            points[i][axis] = position.clamp(core[axis], core[axis + 2]);
        }
    }
}

/// Snapshot used to partition the cells into area-proportional regions.
struct Spread<'a> {
    points: &'a [Point],
    areas: &'a [f64],
    capacity: &'a [Rect],
}

impl Spread<'_> {
    /// Choose the nonempty prefix nearest the desired area, leaving at least
    /// one cell for the other side. On a tie keep the earlier cut.
    fn closest_area_cut(&self, ids: &[usize], fraction: f64) -> usize {
        debug_assert!(ids.len() >= 2);
        let target = fraction * ids.iter().map(|&i| self.areas[i]).sum::<f64>();
        let mut best_cut = 1;
        let mut best_error = f64::INFINITY;
        let mut prefix = 0.0;
        for (i, &id) in ids[..ids.len() - 1].iter().enumerate() {
            prefix += self.areas[id];
            let error = (prefix - target).abs();
            if error < best_error {
                best_cut = i + 1;
                best_error = error;
            }
        }
        best_cut
    }

    fn bisect(
        &self,
        ids: &mut [usize],
        bounds: Rect,
        axis: usize,
        depth: usize,
        targets: &mut [Point],
    ) {
        if ids.len() <= 2 || depth == 0 {
            let mut sum = [0.0; 2];
            let mut total = 0.0;
            for r in self.capacity {
                let area = intersection_area(bounds, *r);
                for axis in 0..2 {
                    sum[axis] += area
                        * (bounds[axis].max(r[axis]) + bounds[axis + 2].min(r[axis + 2]))
                        * 0.5;
                }
                total += area;
            }
            let target = if total > 0.0 {
                [sum[0] / total, sum[1] / total]
            } else {
                [(bounds[0] + bounds[2]) * 0.5, (bounds[1] + bounds[3]) * 0.5]
            };
            for &id in ids.iter() {
                targets[id] = target;
            }
            return;
        }
        let mid = (bounds[axis] + bounds[axis + 2]) * 0.5;
        let (mut left, mut right) = (bounds, bounds);
        left[axis + 2] = mid;
        right[axis] = mid;
        let left_capacity: f64 = self
            .capacity
            .iter()
            .map(|r| intersection_area(left, *r))
            .sum();
        let right_capacity: f64 = self
            .capacity
            .iter()
            .map(|r| intersection_area(right, *r))
            .sum();
        ids.sort_unstable_by(|&a, &b| {
            self.points[a][axis]
                .total_cmp(&self.points[b][axis])
                .then(a.cmp(&b))
        });
        let cut = if left_capacity == 0.0 && right_capacity > 0.0 {
            0
        } else if right_capacity == 0.0 && left_capacity > 0.0 {
            ids.len()
        } else {
            let total = left_capacity + right_capacity;
            let fraction = if total > 0.0 {
                left_capacity / total
            } else {
                0.5
            };
            self.closest_area_cut(ids, fraction)
        };
        let (a, b) = ids.split_at_mut(cut);
        if !a.is_empty() {
            self.bisect(a, left, 1 - axis, depth - 1, targets);
        }
        if !b.is_empty() {
            self.bisect(b, right, 1 - axis, depth - 1, targets);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Rect, Spread};

    const CORE: Rect = [0., 0., 8., 1.];

    // Stop after one split. Each target lies in the half assigned to its cell.
    fn check_split(areas: &[f64], capacity: Rect, expected_left: usize) {
        let mut ids: Vec<_> = (0..areas.len()).collect();
        let points: Vec<_> = ids.iter().map(|&i| [i as f64, 0.5]).collect();
        let mut targets = vec![[0.; 2]; ids.len()];
        let spread = Spread {
            points: &points,
            areas,
            capacity: &[capacity],
        };
        spread.bisect(&mut ids, CORE, 0, 1, &mut targets);
        for (i, target) in targets.iter().enumerate() {
            assert_eq!(
                target[0] < 4.,
                i < expected_left,
                "cell {i}, areas {areas:?}, capacity {capacity:?}"
            );
        }
    }

    #[test]
    fn exact_half_includes_the_cell_that_reaches_the_target() {
        for count in [4, 6, 8] {
            check_split(&vec![1.; count], CORE, count / 2);
        }
        check_split(&[1., 1., 2., 4.], CORE, 3);
    }

    #[test]
    fn closest_area_can_fall_on_either_side_of_the_target() {
        check_split(&[1., 3., 3., 3.], CORE, 2);
        check_split(&[2., 2., 1., 2.], CORE, 2);
    }

    #[test]
    fn equal_area_errors_keep_the_earlier_cut() {
        check_split(&[1.; 5], CORE, 2);
    }

    #[test]
    fn split_respects_uneven_and_blocked_capacity() {
        check_split(&[1.; 6], [2., 0., 8., 1.], 2);
        check_split(&[1.; 4], [4., 0., 8., 1.], 0);
        check_split(&[1.; 4], [0., 0., 4., 1.], 4);
    }
}
