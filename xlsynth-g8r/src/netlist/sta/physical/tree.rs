// SPDX-License-Identifier: Apache-2.0

//! Minimum spanning tree length in the Manhattan metric.

use super::Point;

pub(super) fn length(points: &[Point]) -> f64 {
    match points.len() {
        0 | 1 => 0.0,
        2 => distance(points[0], points[1]),
        _ => dense(points),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tree_spans_branches_and_counts_coincident_locations_once() {
        assert_eq!(length(&[]), 0.);
        assert_eq!(length(&[[2., 3.]]), 0.);
        assert_eq!(length(&[[2., 3.], [-1., 7.]]), 7.);
        let pins = [[0., 0.], [0., 5.], [3., 0.], [3., 5.], [3., 5.]];
        assert_eq!(length(&pins), 11.);
        let row = (0..1024).map(|n| [n as f64, 1.0]).collect::<Vec<_>>();
        assert_eq!(length(&row), 1023.);
    }
}
