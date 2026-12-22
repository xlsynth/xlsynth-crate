// SPDX-License-Identifier: Apache-2.0

//! Validate physical inputs and check proposed cell poses.
//!
//! A `Shape` holds the geometry and spacing rules shared by all instances
//! of a library master. Its `Footprint` describes the sites a movable
//! instance needs. A `Pose` selects the master, lower-left site and
//! orientation for one instance.

mod def;
mod grid;
mod inputs;
mod layout;
mod lef;
mod tokens;

use grid::{Footprint, Grid};
pub use inputs::{PhysicalConfig, PhysicalInputs};
use layout::Layout;
use lef::Master;

type Point = [f64; 2];
type Rect = [f64; 4];

/// A mapped instance and its optional fixed location.
#[derive(Debug)]
struct Instance {
    name: String,
    fixed: Option<[i64; 2]>,
}

/// Static properties indexed by Liberty master. A single implant class is
/// the set of implant layers observed on the master, independent of naming.
#[derive(Debug)]
struct Shape {
    geometry: Master,
    footprint: Option<Footprint>,
    class: usize,
    min_run: usize,
    clearance: usize,
}

/// Proposed poses with their occupancy and row witnesses.
#[derive(Debug)]
struct Placement {
    grid: Grid,
    shapes: Vec<Option<Shape>>,
    instances: Vec<Instance>,
    layout: Layout,
}

impl Placement {
    fn shape(&self, cell: usize) -> &Shape {
        self.shapes[cell].as_ref().expect("bound LEF master")
    }
    fn footprint(&self, cell: usize) -> Footprint {
        self.shape(cell).footprint.expect("movable master")
    }
}

#[cfg(test)]
mod tests;
