// SPDX-License-Identifier: Apache-2.0

//! Floorplan-driven, fixed-connectivity placement for mapped netlists.
//!
//! The same placement supplies pin locations, incremental wire loads and
//! optional exports. The only wire estimate is a Manhattan minimum spanning
//! tree with lumped capacitance. Timing owns receiver and external loads.
//!
//! A `Shape` holds the geometry and spacing rules shared by all instances
//! of a library master. Its `Footprint` describes the sites a movable
//! instance needs. A `Pose` selects the master, lower-left site and
//! orientation for one instance.

use super::{EdgeLoadCapacitance, is_sequential_boundary_cell};
use crate::liberty_model::Library;
use crate::netlist::normalized::NormalizedBitIndex;
use crate::netlist::parse::{Net, NetlistModule, PortDirection};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use string_interner::{StringInterner, backend::StringBackend, symbol::SymbolU32};

mod binding;
mod def;
mod export;
mod grid;
mod inputs;
mod layout;
mod lef;
mod legalize;
mod place;
mod refine;
mod tokens;
mod tree;

use grid::{FREE, Footprint, Grid};
pub use inputs::{PhysicalConfig, PhysicalInputs};
use layout::{Layout, MoveUndo};
use lef::Master;

type Point = [f64; 2];
type Rect = [f64; 4];
type Interner = StringInterner<StringBackend<SymbolU32>>;

/// Shared final load term, after receiver pins and external loads.
pub(super) fn add_wire_load(cap: &mut EdgeLoadCapacitance, wire: f64) -> Result<()> {
    cap.rise += wire;
    cap.fall += wire;
    ensure!(
        cap.rise.is_finite() && cap.fall.is_finite(),
        "physical output load overflows"
    );
    Ok(())
}

/// Metrics from the verified state, independent of requested file formats.
#[derive(Debug, Clone, Serialize)]
pub struct PlacementReport {
    pub port_bits: usize,
    pub placed_instances: usize,
    pub fixed_instances: usize,
    pub available_sites: usize,
    pub occupied_sites: usize,
    /// Cell-driven, non-clock nets with at least one other terminal.
    pub estimated_nets: usize,
    /// Sum of Manhattan minimum spanning tree lengths over estimated nets.
    /// Primary-input nets anchor placement but contribute no wire load here.
    pub tree_length_um: f64,
    /// Wire-only capacitance of the same nets, excluding receiver and external
    /// loads.
    pub wire_capacitance_ff: f64,
    /// Resize attempts blocked by a fixed instance or lack of a legal site.
    pub infeasible_trials: usize,
    /// Neighbor displacements in accepted resize trials, counting repeat moves.
    pub committed_neighbor_moves: usize,
    /// Number of committed local moves, including in-place mirrors.
    pub refinement_moves: usize,
}

/// A connected signal terminal. Pin names stay valid under a compatible
/// substitution, but their locations must be looked up on the current master.
#[derive(Debug)]
struct Pin {
    instance: usize,
    name: String,
}

/// An externally assigned connection on a resolved wire.
#[derive(Debug)]
struct Port {
    /// Declared bit before following the assign to the driver.
    bit: usize,
    point: Point,
}

/// One entry for each normalized bit, with connections on the assign root.
#[derive(Default, Debug)]
struct Wire {
    name: String,
    /// Byte length of the identifier before an optional declared bit select.
    base_len: usize,
    pins: Vec<Pin>,
    ports: Vec<Port>,
    clock: bool,
    driver: Option<usize>,
    /// Direction on the declared port bit, before following assigns.
    port_direction: Option<PortDirection>,
}

impl Wire {
    fn estimated(&self) -> bool {
        !self.clock && self.driver.is_some() && self.pins.len() + self.ports.len() > 1
    }
}

/// A mapped instance and the distinct nets touching its pins.
#[derive(Debug)]
struct Instance {
    name: String,
    fixed: Option<[i64; 2]>,
    nets: Vec<usize>,
}

/// Static properties indexed by Liberty master. A single implant class is
/// the set of implant layers observed on the master, independent of naming.
#[derive(Debug)]
struct Shape {
    name: String,
    geometry: Master,
    footprint: Option<Footprint>,
    class: usize,
    min_run: usize,
    clearance: usize,
}

/// Committed placement in DEF units. No cell library or process constants
/// are embedded in this type. Wires are indexed exactly as in STA.
#[derive(Debug)]
pub struct Placement {
    design: String,
    units: i64,
    ff_per_um: f64,
    unit_ff: f64,
    grid: Grid,
    shapes: Vec<Option<Shape>>,
    instances: Vec<Instance>,
    port_bits: usize,
    wires: Vec<Wire>,
    layout: Layout,
    wire_caps: Vec<f64>,
    infeasible_trials: usize,
    committed_neighbor_moves: usize,
    refinement_moves: usize,
}

/// Original poses, row state and wire loads for one reversible edit.
#[derive(Debug)]
pub(in crate::netlist) struct PhysicalUndo {
    moves: MoveUndo,
    caps: Vec<(usize, f64)>,
}

impl PhysicalUndo {
    pub(in crate::netlist) fn bits(&self) -> impl Iterator<Item = NormalizedBitIndex> + '_ {
        self.caps.iter().map(|&(i, _)| NormalizedBitIndex::new(i))
    }
}

impl Placement {
    /// Establish a legal placement with the mapped cell masters held fixed.
    /// No resize pass or output file is implied.
    pub fn place(
        module: &NetlistModule,
        nets: &[Net],
        interner: &Interner,
        library: &Library,
        inputs: PhysicalInputs,
    ) -> Result<Self> {
        let mut design = binding::bind_netlist(module, nets, interner, library, inputs)?;
        let targets = design.targets();
        design.legalize(&targets)?;
        design.refresh_all()?;
        design.refinement_moves = design.refinement()?.len();
        design.verify()?;
        Ok(design)
    }

    /// Check eligible substitutes up front. A missing LEF is an input error,
    /// whereas an occupied site is a normal rejected search candidate.
    pub(in crate::netlist) fn check_alternatives<'a>(
        &self,
        library: &Library,
        resize_registers: bool,
        alternatives: impl Fn(usize) -> &'a [usize],
    ) -> Result<()> {
        // Collect each used master and the union of its connected pins
        // once. Scanning the entire clock net for every flop is quadratic.
        let mut required = BTreeMap::<usize, BTreeSet<&str>>::new();
        for (i, inst) in self.instances.iter().enumerate() {
            let cell = self.layout.poses[i].cell;
            if inst.fixed.is_none()
                && (resize_registers || !is_sequential_boundary_cell(&library.cells[cell]))
            {
                required.entry(cell).or_default();
            }
        }
        for pin in self.wires.iter().flat_map(|w| &w.pins) {
            let cell = self.layout.poses[pin.instance].cell;
            if self.instances[pin.instance].fixed.is_none()
                && let Some(pins) = required.get_mut(&cell)
            {
                pins.insert(&pin.name);
            }
        }
        for (cell, pins) in required {
            for &alt in alternatives(cell) {
                let name = &library.cells[alt].name;
                let shape = self.shapes[alt]
                    .as_ref()
                    .with_context(|| format!("missing LEF master for resize alternative {name}"))?;
                self.grid
                    .footprint(&shape.geometry)
                    .with_context(|| format!("resize alternative {name}"))?;
                for &pin in &pins {
                    ensure!(
                        shape.geometry.pins.contains_key(pin),
                        "missing rectangular LEF pin geometry for resize alternative {name}.{pin}"
                    );
                }
            }
        }
        Ok(())
    }

    fn shape(&self, cell: usize) -> &Shape {
        self.shapes[cell].as_ref().expect("bound LEF master")
    }
    fn footprint(&self, cell: usize) -> Footprint {
        self.shape(cell).footprint.expect("movable master")
    }

    /// Resolve transformed pin coordinates from the current pose. Never cache
    /// the old master's pin offsets on a same-footprint substitution.
    fn pin_point(&self, pin: &Pin) -> Point {
        let pose = self.layout.poses[pin.instance];
        let m = &self.shape(pose.cell).geometry;
        let [x, y] = self.instances[pin.instance]
            .fixed
            .unwrap_or_else(|| self.grid.at(pose.x, pose.y));
        let [u, v] = m.pins[&pin.name];
        [
            x as f64
                + if pose.orient.flip_x() {
                    m.size[0] as f64 - u
                } else {
                    u
                },
            y as f64
                + if pose.orient.flip_y() {
                    m.size[1] as f64 - v
                } else {
                    v
                },
        ]
    }

    /// Compute the full pin tree in DEF database units, including fractional
    /// pin offsets from the cell geometry.
    fn length_dbu(&self, wire: &Wire) -> f64 {
        let points: Vec<_> = wire
            .pins
            .iter()
            .map(|p| self.pin_point(p))
            .chain(wire.ports.iter().map(|p| p.point))
            .collect();
        tree::length(&points)
    }

    fn length(&self, wire: &Wire) -> f64 {
        self.length_dbu(wire) / self.units as f64
    }

    fn estimate(&self, net: usize) -> Result<f64> {
        let wire = &self.wires[net];
        if !wire.estimated() {
            return Ok(0.);
        }
        let cap = self.length(wire) * self.ff_per_um / self.unit_ff;
        ensure!(
            cap.is_finite(),
            "wire capacitance overflows on {}",
            wire.name
        );
        Ok(cap)
    }

    fn refresh_all(&mut self) -> Result<()> {
        for i in 0..self.wires.len() {
            self.wire_caps[i] = self.estimate(i)?;
        }
        Ok(())
    }

    pub(in crate::netlist) fn caps(&self) -> &[f64] {
        &self.wire_caps
    }

    /// Refresh each affected net once and save only loads that changed.
    fn refresh(&mut self, moves: MoveUndo) -> Result<PhysicalUndo> {
        let mut nets = BTreeSet::new();
        for &(i, _) in &moves.poses {
            nets.extend(self.instances[i].nets.iter().copied());
        }
        let mut undo = PhysicalUndo {
            moves,
            caps: Vec::new(),
        };
        for net in nets {
            let cap = match self.estimate(net) {
                Ok(v) => v,
                Err(e) => {
                    self.rollback(undo);
                    return Err(e);
                }
            };
            if cap != self.wire_caps[net] {
                undo.caps.push((net, self.wire_caps[net]));
                self.wire_caps[net] = cap;
            }
        }
        Ok(undo)
    }

    pub(in crate::netlist) fn try_resize(
        &mut self,
        instance: usize,
        cell: usize,
    ) -> Result<Option<PhysicalUndo>> {
        let Some(moves) = self.repair(instance, cell) else {
            self.infeasible_trials += 1;
            return Ok(None);
        };
        self.refresh(moves).map(Some)
    }

    /// Restore the layout and wire loads from before this edit.
    pub(in crate::netlist) fn rollback(&mut self, undo: PhysicalUndo) {
        self.restore(undo.moves);
        for (net, cap) in undo.caps {
            self.wire_caps[net] = cap;
        }
    }

    pub(in crate::netlist) fn commit_refinement(&mut self, moves: usize) {
        self.refinement_moves += moves;
    }

    pub(in crate::netlist) fn commit(&mut self, undo: PhysicalUndo) {
        self.committed_neighbor_moves += undo.moves.poses.len().saturating_sub(1);
    }

    /// Check that each instance uses the same master in placement and STA.
    pub(in crate::netlist) fn verify_cells(&self, cells: &[usize]) -> Result<()> {
        let placed = self.layout.poses.iter().map(|p| p.cell);
        ensure!(
            placed.eq(cells.iter().copied()),
            "placement and timing masters disagree"
        );
        Ok(())
    }

    /// Check constraints and recompute all normalized wire capacitances.
    pub fn verify(&self) -> Result<()> {
        self.check_layout()?;
        for (i, wire) in self.wires.iter().enumerate() {
            ensure!(
                self.wire_caps[i] == self.estimate(i)?,
                "stale capacitance on {}",
                wire.name
            );
        }
        Ok(())
    }

    pub fn report(&self) -> PlacementReport {
        let wire_capacitance_ff = self.wire_caps.iter().sum::<f64>() * self.unit_ff;
        let fixed_instances = self.instances.iter().filter(|i| i.fixed.is_some()).count();
        PlacementReport {
            port_bits: self.port_bits,
            placed_instances: self.instances.len() - fixed_instances,
            fixed_instances,
            available_sites: self.grid.mask.iter().filter(|&&s| s == FREE).count(),
            occupied_sites: self.layout.owner.iter().filter(|&&s| s < FREE).count(),
            estimated_nets: self.wires.iter().filter(|w| w.estimated()).count(),
            tree_length_um: wire_capacitance_ff / self.ff_per_um,
            wire_capacitance_ff,
            infeasible_trials: self.infeasible_trials,
            committed_neighbor_moves: self.committed_neighbor_moves,
            refinement_moves: self.refinement_moves,
        }
    }
}

#[cfg(test)]
mod tests;
