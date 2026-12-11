// SPDX-License-Identifier: Apache-2.0

//! Minimum spanning tree length in the Manhattan metric.

use super::Point;
use std::collections::BTreeMap;

pub(super) fn length(points: &[Point]) -> f64 {
    match points.len() {
        0 | 1 => 0.0,
        2 => distance(points[0], points[1]),
        3..=64 => dense(points),
        // Never report a partial tree if the sweep misses a connection.
        _ => sparse(points).unwrap_or_else(|| dense(points)),
    }
}

fn distance(a: Point, b: Point) -> f64 {
    (a[0] - b[0]).abs() + (a[1] - b[1]).abs()
}

/// Prim's algorithm without a distance matrix. Small nets dominate a netlist.
fn dense(points: &[Point]) -> f64 {
    let mut best = vec![f64::INFINITY; points.len()];
    best[0] = 0.0;
    let mut total = 0.0;
    for _ in points {
        let i = (0..points.len())
            .min_by(|&a, &b| best[a].total_cmp(&best[b]))
            .unwrap();
        total += best[i];
        // A positive NaN sorts after all finite and infinite distances.
        best[i] = f64::NAN;
        for (j, &p) in points.iter().enumerate() {
            if !best[j].is_nan() {
                best[j] = best[j].min(distance(p, points[i]));
            }
        }
    }
    total
}

/// For each vertex, a nearest neighbor in each octant suffices for a
/// Manhattan MST. Sweep four orientations because edges are undirected.
/// Each vertex enters and leaves the active set at most once per sweep.
fn octant_edges(points: &[Point]) -> Vec<(f64, usize, usize)> {
    let mut edges = Vec::with_capacity(4 * points.len());
    let mut order: Vec<_> = (0..points.len()).collect();
    let mut axis = vec![0; points.len()];
    // Offset the sweep by one pin so a large common origin does not erase
    // fractional differences in x + y. Measure edges on the original points.
    let [x0, y0] = points[0];
    let mut coords: Vec<Point> = points.iter().map(|[x, y]| [x - x0, y - y0]).collect();
    for turn in 0..4 {
        // Integer keys for decreasing y, coalescing equal coordinates.
        order.sort_unstable_by(|&a, &b| coords[b][1].total_cmp(&coords[a][1]));
        let mut rank = 0;
        for (i, &v) in order.iter().enumerate() {
            if i > 0 && coords[order[i - 1]][1] != coords[v][1] {
                rank += 1;
            }
            axis[v] = rank;
        }
        order.sort_unstable_by(|&i, &j| {
            let [x, y] = coords[i];
            let [a, b] = coords[j];
            (x + y).total_cmp(&(a + b)).then(i.cmp(&j))
        });
        let mut active = BTreeMap::<usize, usize>::new();
        for &i in &order {
            let [x, y] = coords[i];
            // Visit points with y_j <= y_i. For an active point j, the first
            // i in the octant 0 <= dy <= dx minimizes the distance dx + dy.
            while let Some((&key, &j)) = active.range(axis[i]..).next() {
                let [a, b] = coords[j];
                if x - a < y - b {
                    break;
                }
                edges.push((distance(points[i], points[j]), i, j));
                active.remove(&key);
            }
            active.insert(axis[i], i);
        }
        for p in &mut coords {
            if turn % 2 == 0 {
                p.swap(0, 1);
            } else {
                p[0] = -p[0];
            }
        }
    }
    edges
}

/// Run Kruskal on the candidate edges. Return None if they do not span
/// every pin, so the caller can fall back to the dense calculation.
fn sparse(points: &[Point]) -> Option<f64> {
    // Disjoint sets with path compression and union by size.
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut edges = octant_edges(points);
    edges.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut parent: Vec<_> = (0..points.len()).collect();
    let mut size = vec![1; points.len()];
    let mut total = 0.0;
    for (length, i, j) in edges {
        let mut a = root(&mut parent, i);
        let mut b = root(&mut parent, j);
        if a == b {
            continue;
        }
        if size[a] < size[b] {
            std::mem::swap(&mut a, &mut b);
        }
        parent[b] = a;
        size[a] += size[b];
        total += length;
        if size[a] == points.len() {
            return Some(total);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_pcg::Pcg64Mcg;

    #[test]
    fn a_tree_spans_branches_and_counts_coincident_locations_once() {
        assert_eq!(length(&[]), 0.);
        assert_eq!(length(&[[2., 3.]]), 0.);
        assert_eq!(length(&[[2., 3.], [-1., 7.]]), 7.);
        let pins = [[0., 0.], [0., 5.], [3., 0.], [3., 5.], [3., 5.]];
        assert_eq!(length(&pins), 11.);
        assert_eq!(sparse(&pins), Some(11.));
        let row = (0..1024).map(|n| [n as f64, 1.0]).collect::<Vec<_>>();
        assert_eq!(length(&row), 1023.);
        assert_eq!(sparse(&row), Some(1023.));
    }

    #[test]
    fn a_large_origin_preserves_fractional_pin_order() {
        // Three distinct pin locations, padded to exercise the sparse path.
        let origin = 1e9;
        let mut pins = [[origin - 0.4, origin - 8.0]; 65];
        pins[1] = [origin + 1.7, origin - 7.8];
        pins[2] = [origin + 1.1, origin - 7.2];
        assert_eq!(sparse(&pins), Some(dense(&pins)));
    }

    #[test]
    fn octant_sweep_matches_dense_prim_with_ties_and_continuous_coordinates() {
        let mut rng = Pcg64Mcg::seed_from_u64(910);
        for n in [3, 4, 17, 63, 64, 65, 127, 256] {
            for i in 0..32 {
                let mut value = || match i % 3 {
                    0 => rng.gen_range(-3..4) as f64,
                    1 => rng.gen_range(-100..101) as f64 * 0.012,
                    _ => rng.gen_range(-100.0..100.0),
                };
                let points = (0..n).map(|_| [value(), value()]).collect::<Vec<_>>();
                let expected = dense(&points);
                let actual = sparse(&points).expect("octant edges must span all pins");
                assert!(
                    (expected - actual).abs() <= 1e-11 * expected.max(1.0),
                    "different tree lengths for {n} points, {expected} vs {actual}"
                );
            }
        }
    }
}
