// SPDX-License-Identifier: Apache-2.0

//! File and in-memory inputs for floorplan-driven synthesis.

use super::def::Floorplan;
use super::grid::Grid;
use super::lef::Geometry;
use anyhow::{Context, Result, ensure};
use flate2::read::MultiGzDecoder;
use serde::Deserialize;
use std::io::Read;
use std::path::Path;

/// Technology-specific data supplied by the caller for one corner.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicalConfig {
    pub capacitance_ff_per_um: f64,
}

/// Parsed geometry shared by placement, legalization and resizing.
#[derive(Debug)]
pub struct PhysicalInputs {
    pub(super) fp: Floorplan,
    pub(super) geometry: Geometry,
    pub(super) grid: Grid,
    pub(super) ff_per_um: f64,
}

impl PhysicalInputs {
    /// Load a complete floorplan and an ordered set of cell libraries.
    /// Only the physical path reads these files.
    pub fn load(def: &Path, tech: &Path, lefs: &[impl AsRef<Path>], config: &Path) -> Result<Self> {
        let config = serde_json::from_str(&read_text(config)?)
            .with_context(|| format!("reading physical configuration {}", config.display()))?;
        let fp = Floorplan::parse(&read_text(def)?)
            .with_context(|| format!("reading DEF {}", def.display()))?;
        let mut geometry = Geometry::default();
        geometry
            .parse(&read_text(tech)?, fp.units)
            .with_context(|| format!("reading technology LEF {}", tech.display()))?;
        for lef in lefs {
            let path = lef.as_ref();
            geometry
                .parse(&read_text(path)?, fp.units)
                .with_context(|| format!("reading cell LEF {}", path.display()))?;
        }
        Self::new(fp, geometry, config)
    }

    /// Parse the same inputs from memory, with technology definitions first.
    pub fn parse(def: &str, tech: &str, lefs: &[&str], config: PhysicalConfig) -> Result<Self> {
        let fp = Floorplan::parse(def).context("reading floorplan DEF")?;
        let mut geometry = Geometry::default();
        geometry
            .parse(tech, fp.units)
            .context("reading technology LEF")?;
        for (i, text) in lefs.iter().enumerate() {
            geometry
                .parse(text, fp.units)
                .with_context(|| format!("reading cell LEF {}", i + 1))?;
        }
        Self::new(fp, geometry, config)
    }

    /// Validate the wire model and library after all files have been read.
    fn new(fp: Floorplan, geometry: Geometry, config: PhysicalConfig) -> Result<Self> {
        let ff_per_um = config.capacitance_ff_per_um;
        ensure!(
            ff_per_um.is_finite() && ff_per_um > 0.,
            "capacitance_ff_per_um must be finite and positive"
        );
        ensure!(
            geometry.units.is_some(),
            "technology LEF must specify DATABASE MICRONS"
        );
        ensure!(!geometry.masters.is_empty(), "no cell LEF macros");
        let grid = Grid::new(&fp, &geometry)?;
        Ok(Self {
            fp,
            geometry,
            grid,
            ff_per_um,
        })
    }
}

/// Read plain text or a gzip stream independent of filename conventions.
fn read_text(path: &Path) -> Result<String> {
    let data = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if data.starts_with(&[0x1f, 0x8b]) {
        let mut text = String::new();
        MultiGzDecoder::new(data.as_slice())
            .read_to_string(&mut text)
            .with_context(|| format!("decompressing {}", path.display()))?;
        Ok(text)
    } else {
        String::from_utf8(data).with_context(|| format!("decoding {}", path.display()))
    }
}
