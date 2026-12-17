// SPDX-License-Identifier: Apache-2.0

//! Overlay compatible DEF rows on a shared occupancy grid. A site from a
//! second row type never contributes capacity twice.

use super::Rect;
use super::def::{BoxDbu, Fixed, Floorplan, Orient, Row};
use super::lef::{Geometry, Master, Site};
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;

pub(super) const BLOCKED: usize = usize::MAX;
pub(super) const FREE: usize = usize::MAX - 1;

/// Orientation at each possible site origin, before fixed obstacles.
#[derive(Debug)]
struct Pattern {
    /// Size of one site of this type in elementary grid sites.
    pitch_sites: [usize; 2],
    mirror: bool,
    starts: Vec<Option<Orient>>,
}

/// Physical extent, compatible row type and horizontal symmetry of a master.
#[derive(Debug, Clone, Copy)]
pub(super) struct Footprint {
    pub width: usize,
    pub height: usize,
    pattern: usize,
    flip_x: bool,
    flip_y: bool,
}

/// A movable cell's lower-left site, orientation and Liberty cell index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Pose {
    pub x: usize,
    pub y: usize,
    pub orient: Orient,
    pub cell: usize,
}

/// The immutable floorplan, indexed in elementary sites rather than microns.
#[derive(Debug)]
pub(super) struct Grid {
    pub origin: [i64; 2],
    /// Size of one elementary site in DEF database units.
    pub pitch_dbu: [i64; 2],
    pub width: usize,
    pub height: usize,
    pub mask: Vec<usize>,
    pub min_gap: usize,
    by_site: BTreeMap<String, usize>,
    patterns: Vec<Pattern>,
}

fn aligned(n: i64, grid: f64) -> bool {
    let ticks = n as f64 / grid;
    (ticks - ticks.round()).abs() < 1e-6
}

/// Resolve omitted steps and validate the full extent of a DEF row array.
fn measure_row(
    row: &Row,
    site: &Site,
    die: BoxDbu,
    grid: Option<f64>,
) -> Result<([i64; 2], [i64; 2])> {
    let mut end = row.origin;
    let mut step = row.step;
    for axis in 0..2 {
        let size = site.size[axis];
        if step[axis] == 0 {
            step[axis] = size;
        }
        let start = row.origin[axis];
        end[axis] += (row.count[axis] - 1) * step[axis] + size;
        ensure!(
            start >= die[axis] && end[axis] <= die[axis + 2],
            "ROW {} extends outside DIEAREA",
            row.site
        );
        ensure!(
            row.count[axis] == 1 || step[axis] >= size && step[axis] % size == 0,
            "unsupported ROW step for {}",
            row.site
        );
        if let Some(grid) = grid {
            ensure!(
                aligned(start, grid) && aligned(size, grid),
                "ROW {} is off the manufacturing grid",
                row.site
            );
        }
    }
    Ok((step, end))
}

/// The oriented cell body in DEF units, before adding any placement halo.
fn fixed_box(name: &str, fixed: &Fixed, geo: &Geometry) -> Result<BoxDbu> {
    let master = geo
        .masters
        .get(&fixed.master)
        .with_context(|| format!("missing LEF master {} for fixed {name}", fixed.master))?;
    let [mut w, mut h] = master.size;
    ensure!(w > 0 && h > 0, "missing SIZE for fixed {name}");
    if matches!(fixed.orient.as_str(), "W" | "E" | "FW" | "FE") {
        std::mem::swap(&mut w, &mut h);
    }
    let [x, y] = fixed.at;
    Ok([x, y, x + w, y + h])
}

/// Check fixed bodies before clipping or rounding them to sites. Halos may
/// overlap, so include them only in the keepouts returned for movable cells.
fn fixed_keepouts(fp: &Floorplan, geo: &Geometry) -> Result<Vec<BoxDbu>> {
    // At a shared x coordinate, remove ending cells before adding neighbors.
    #[derive(PartialEq, Eq, PartialOrd, Ord)]
    enum Edge {
        End,
        Start,
    }

    let mut edges = Vec::with_capacity(2 * fp.fixed.len());
    let mut keepouts = Vec::with_capacity(fp.fixed.len());
    for (name, fixed) in &fp.fixed {
        let [x, y, right, top] = fixed_box(name, fixed, geo)?;
        edges.push((x, Edge::Start, y, top, name));
        edges.push((right, Edge::End, y, top, name));
        let [l, b, r, t] = fixed.halo;
        keepouts.push([x - l, y - b, right + r, top + t]);
    }

    edges.sort_unstable();
    let mut active = BTreeMap::new();
    for (_, edge, bottom, top, name) in edges {
        if edge == Edge::End {
            active.remove(&bottom);
            continue;
        }
        // Active y intervals are disjoint. Of those starting below this
        // cell's top, only the highest one needs to be checked.
        if let Some((_, &(other_top, other))) = active.range(..top).next_back() {
            ensure!(
                other_top <= bottom,
                "fixed components {other} and {name} overlap"
            );
        }
        active.insert(bottom, (top, name));
    }
    Ok(keepouts)
}

impl Grid {
    /// Measure the row arrays before expanding them. Overlay all site types
    /// before reserving obstacles so a later row cannot reopen a blocked site.
    pub fn new(fp: &Floorplan, geo: &Geometry) -> Result<Self> {
        let mut origin = [i64::MAX; 2];
        let mut limit = [i64::MIN; 2];
        let mut pitch_dbu = [i64::MAX; 2];
        let mut sites = BTreeMap::new();
        let mut rows = Vec::with_capacity(fp.rows.len());
        for row in &fp.rows {
            let site = geo
                .sites
                .get(&row.site)
                .with_context(|| format!("unknown DEF ROW site {}", row.site))?;
            let (step, end) = measure_row(row, site, fp.die, geo.grid)?;
            for axis in 0..2 {
                origin[axis] = origin[axis].min(row.origin[axis]);
                limit[axis] = limit[axis].max(end[axis]);
                pitch_dbu[axis] = pitch_dbu[axis].min(site.size[axis]);
            }
            sites.insert(row.site.as_str(), site);
            rows.push((row, step));
        }
        let mut grid = Self::empty(origin, limit, pitch_dbu, sites)?;
        for (row, step) in rows {
            grid.overlay(row, step)?;
        }
        grid.min_gap = grid.minimum_gap(geo);
        for &block in &fp.blocked {
            grid.reserve(block);
        }
        for keepout in fixed_keepouts(fp, geo)? {
            grid.reserve(keepout);
        }
        Ok(grid)
    }

    /// Allocate one shared occupancy map and one orientation map per site type.
    fn empty(
        origin: [i64; 2],
        limit: [i64; 2],
        pitch_dbu: [i64; 2],
        sites: BTreeMap<&str, &Site>,
    ) -> Result<Self> {
        ensure!(!sites.is_empty(), "floorplan has no placement ROWs");
        let width = usize::try_from((limit[0] - origin[0]) / pitch_dbu[0])?;
        let height = usize::try_from((limit[1] - origin[1]) / pitch_dbu[1])?;
        let count = width
            .checked_mul(height)
            .context("placement grid too large")?;
        ensure!(
            count > 0 && count <= i32::MAX as usize / (1 + sites.len()),
            "unsupported placement grid {width} x {height}"
        );
        let mut by_site = BTreeMap::new();
        let mut patterns = Vec::with_capacity(sites.len());
        for (name, site) in sites {
            let [w, h] = site.size;
            ensure!(
                w % pitch_dbu[0] == 0 && h % pitch_dbu[1] == 0,
                "incompatible ROW pitches for {name}"
            );
            by_site.insert(name.to_owned(), patterns.len());
            patterns.push(Pattern {
                pitch_sites: [(w / pitch_dbu[0]) as usize, (h / pitch_dbu[1]) as usize],
                mirror: site.symmetry.y,
                starts: vec![None; count],
            });
        }
        Ok(Self {
            origin,
            pitch_dbu,
            width,
            height,
            mask: vec![BLOCKED; count],
            min_gap: 1,
            by_site,
            patterns,
        })
    }

    /// Each row supplies legal starts for its own site type. Their covered
    /// sites form a union, even for overlapping single- and double-height rows.
    fn overlay(&mut self, row: &Row, step: [i64; 2]) -> Result<()> {
        let pattern = &mut self.patterns[self.by_site[&row.site]];
        let offset = [
            row.origin[0] - self.origin[0],
            row.origin[1] - self.origin[1],
        ];
        ensure!(
            (0..2).all(|k| offset[k] % self.pitch_dbu[k] == 0),
            "incompatible ROW origins for {}",
            row.site
        );
        let [w, h] = pattern.pitch_sites;
        for j in 0..row.count[1] {
            let y = ((offset[1] + j * step[1]) / self.pitch_dbu[1]) as usize;
            for i in 0..row.count[0] {
                let x = ((offset[0] + i * step[0]) / self.pitch_dbu[0]) as usize;
                let slot = &mut pattern.starts[y * self.width + x];
                ensure!(
                    slot.replace(row.orient).is_none_or(|o| o == row.orient),
                    "ambiguous ROW orientation at {x},{y}"
                );
                for r in y..y + h {
                    let start = r * self.width + x;
                    self.mask[start..start + w].fill(FREE);
                }
            }
        }
        Ok(())
    }

    /// Prefer the narrowest spacer. With implant rules but no spacer,
    /// reserve enough room for the narrowest compatible base-row cell.
    fn minimum_gap(&self, geo: &Geometry) -> usize {
        geo.masters
            .values()
            .filter(|m| {
                (m.spacer || !geo.implants.is_empty())
                    && m.size[0] > 0
                    && m.size[1] == self.pitch_dbu[1]
                    && m.site
                        .as_ref()
                        .is_some_and(|s| self.by_site.contains_key(s))
            })
            .min_by_key(|m| (!m.spacer, m.size[0]))
            .map_or(1, |m| {
                ((m.size[0] + self.pitch_dbu[0] - 1) / self.pitch_dbu[0]) as usize
            })
    }

    /// Round outwards to remove every touched site, clipping at the core.
    fn reserve(&mut self, r: BoxDbu) {
        let range = |k: usize, n: usize| {
            let start = (r[k] - self.origin[k]).div_euclid(self.pitch_dbu[k]);
            let end =
                (r[k + 2] - self.origin[k] + self.pitch_dbu[k] - 1).div_euclid(self.pitch_dbu[k]);
            start.clamp(0, n as i64) as usize..end.clamp(0, n as i64) as usize
        };
        let cols = range(0, self.width);
        for y in range(1, self.height) {
            let offset = y * self.width;
            self.mask[offset + cols.start..offset + cols.end].fill(BLOCKED);
        }
    }

    /// Calculate the cell footprint independently of its Liberty area.
    pub fn footprint(&self, m: &Master) -> Result<Footprint> {
        let site = m.site.as_ref().context("missing placement SITE")?;
        let pattern = *self
            .by_site
            .get(site)
            .with_context(|| format!("no compatible ROWs for SITE {site}"))?;
        let p = &self.patterns[pattern];
        ensure!(
            (0..2)
                .all(|k| m.size[k] > 0
                    && m.size[k] % (self.pitch_dbu[k] * p.pitch_sites[k] as i64) == 0),
            "SIZE must cover whole sites on {site}"
        );
        Ok(Footprint {
            width: (m.size[0] / self.pitch_dbu[0]) as usize,
            height: (m.size[1] / self.pitch_dbu[1]) as usize,
            pattern,
            flip_x: m.symmetry.y,
            flip_y: m.symmetry.x,
        })
    }

    /// A placement must be tiled by actual starts of the required site,
    /// including all rows beneath a multi-height master.
    pub fn orient(&self, f: Footprint, x: usize, y: usize) -> Option<Orient> {
        if x.checked_add(f.width)? > self.width || y.checked_add(f.height)? > self.height {
            return None;
        }
        let p = &self.patterns[f.pattern];
        let orient = p.starts[y * self.width + x]?;
        if orient.flip_x() && !f.flip_x || orient.flip_y() && !f.flip_y {
            return None;
        }
        for r in (y..y + f.height).step_by(p.pitch_sites[1]) {
            let row = p.starts[r * self.width + x]?;
            for c in (x..x + f.width).step_by(p.pitch_sites[0]) {
                if p.starts[r * self.width + c] != Some(row) {
                    return None;
                }
            }
        }
        Some(orient)
    }

    pub fn can_mirror(&self, f: Footprint) -> bool {
        self.patterns[f.pattern].mirror && f.flip_x
    }

    pub fn at(&self, x: usize, y: usize) -> [i64; 2] {
        [
            self.origin[0] + x as i64 * self.pitch_dbu[0],
            self.origin[1] + y as i64 * self.pitch_dbu[1],
        ]
    }

    pub fn bounds(&self) -> Rect {
        let [x, y] = self.origin;
        let [u, v] = self.at(self.width, self.height);
        [x as f64, y as f64, u as f64, v as f64]
    }

    /// Disjoint strips for the continuous spreading step, after all keepouts.
    pub fn capacity(&self) -> Vec<Rect> {
        let mut strips = Vec::new();
        for (y, row) in self.mask.chunks_exact(self.width).enumerate() {
            let mut i = 0;
            while i < self.width {
                if row[i] == BLOCKED {
                    i += 1;
                    continue;
                }
                let start = i;
                while i < self.width && row[i] == FREE {
                    i += 1
                }
                let a = self.at(start, y);
                let b = self.at(i, y + 1);
                strips.push([a[0] as f64, a[1] as f64, b[0] as f64, b[1] as f64]);
            }
        }
        strips
    }
}
