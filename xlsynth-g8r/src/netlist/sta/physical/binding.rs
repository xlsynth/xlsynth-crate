// SPDX-License-Identifier: Apache-2.0

//! Match the mapped netlist to physical inputs before choosing any locations.

use super::super::{analyze_assign_sources, canonicalize_pin_bit_source, resolve_timing_sources};
use super::def::{Floorplan, Orient};
use super::grid::{Grid, Pose};
use super::layout::Layout;
use super::lef::Geometry;
use super::{Instance, Interner, PhysicalInputs, Pin, Placement, Port, Shape, Wire};
use crate::liberty::io_defaults::capacitance_unit_in_ff;
use crate::liberty_model::{Library, PinDirection};
use crate::netlist::bit_ref;
use crate::netlist::normalized::{BitSource, NormalizedBitIndex, NormalizedNetlistModule};
use crate::netlist::parse::{Net, NetlistModule, PortDirection};
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};

/// Shapes use Liberty indices. Only masters used by the netlist need geometry.
struct BoundLibrary<'a> {
    library: &'a Library,
    by_name: BTreeMap<&'a str, usize>,
    shapes: Vec<Option<Shape>>,
    unit_ff: f64,
}

fn bind_library<'a>(
    library: &'a Library,
    mut geometry: Geometry,
    grid: &Grid,
) -> Result<BoundLibrary<'a>> {
    let unit_ff = capacitance_unit_in_ff(
        &library
            .units
            .as_ref()
            .context("physical wire estimates require Liberty units")?
            .capacitance_unit,
    )
    .map_err(anyhow::Error::msg)?;
    ensure!(
        unit_ff > 0. && unit_ff.is_finite(),
        "invalid Liberty capacitance unit"
    );
    let mut by_name = BTreeMap::new();
    let mut shapes = Vec::with_capacity(library.cells.len());
    let mut classes = BTreeMap::new();
    for (index, cell) in library.cells.iter().enumerate() {
        ensure!(
            by_name.insert(cell.name.as_str(), index).is_none(),
            "duplicate Liberty master {}",
            cell.name
        );
        shapes.push(geometry.masters.remove(&cell.name).map(|m| {
            let mut min_run = 1;
            let mut clearance = 1;
            let sites = |n: i64| ((n + grid.pitch_dbu[0] - 1) / grid.pitch_dbu[0]) as usize;
            for layer in &m.implants {
                let guard = geometry.implants[layer];
                min_run = min_run.max(sites(guard.run));
                clearance = clearance.max(sites(guard.clearance));
            }
            let next = classes.len();
            let class = *classes.entry(m.implants.clone()).or_insert(next);
            Shape {
                name: cell.name.clone(),
                footprint: grid.footprint(&m).ok(),
                geometry: m,
                class,
                min_run,
                clearance,
            }
        }));
    }

    Ok(BoundLibrary {
        library,
        by_name,
        shapes,
        unit_ff,
    })
}

/// Keep instance and pose indices aligned with the normalized netlist.
/// Movable cells receive placeholder poses until legalization.
fn bind_instances(
    normalized: &NormalizedNetlistModule<'_>,
    interner: &Interner,
    bound: &BoundLibrary<'_>,
    fp: &Floorplan,
    grid: &Grid,
    sources: &[BitSource],
    wires: &mut [Wire],
) -> Result<(Vec<Instance>, Vec<Pose>)> {
    let BoundLibrary {
        library,
        by_name,
        shapes,
        ..
    } = bound;
    let mut seen = BTreeSet::new();
    let mut instances = Vec::new();
    let mut poses = Vec::new();
    for (i, inst) in normalized.instances.iter().enumerate() {
        let name = interner
            .resolve(inst.instance_name)
            .context("unknown instance name")?;
        ensure!(seen.insert(name), "duplicate instance {name}");
        let master = interner.resolve(inst.type_name).context("unknown master")?;
        let cell = *by_name
            .get(master)
            .with_context(|| format!("missing Liberty master {master}"))?;
        let shape = shapes[cell]
            .as_ref()
            .with_context(|| format!("missing LEF master {master} for {name}"))?;
        let fixed = fp.fixed.get(name);
        let orient = if let Some(f) = fixed {
            ensure!(
                f.master == master,
                "fixed instance {name} has mismatched master {}",
                f.master
            );
            Orient::parse(&f.orient).with_context(|| format!("fixed logic instance {name}"))?
        } else {
            grid.footprint(&shape.geometry)
                .with_context(|| format!("placing {name} ({master})"))?;
            Orient::N
        };
        poses.push(Pose {
            x: 0,
            y: 0,
            orient,
            cell,
        });
        let mut connected = BTreeSet::new();
        let mut pins = BTreeSet::new();
        let lib = &library.cells[cell];
        for conn in &inst.connections {
            let port = interner.resolve(conn.port).context("unknown pin symbol")?;
            ensure!(pins.insert(port), "duplicate pin {name}:{port}");
            let pin = lib
                .pins
                .iter()
                .find(|p| library.resolve_string(&p.name) == port)
                .with_context(|| format!("missing Liberty pin {master}.{port}"))?;
            let [source] = conn.bits.as_slice() else {
                bail!("expected scalar connection for {name}:{port}")
            };
            // Only inputs follow assigns. Resolving an output to a constant
            // would hide the competing driver on its declared wire.
            let output = pin.direction == PinDirection::Output as i32;
            let bit = if output {
                let BitSource::Bit(bit) = *source else {
                    bail!("output pin {name}:{port} must drive a wire")
                };
                bit
            } else {
                ensure!(
                    pin.direction == PinDirection::Input as i32,
                    "unsupported pin direction for {name}:{port}"
                );
                let BitSource::Bit(bit) = canonicalize_pin_bit_source(*source, sources) else {
                    continue;
                };
                bit
            };
            ensure!(
                shape.geometry.pins.contains_key(port),
                "missing rectangular LEF pin geometry for {master}.{port}"
            );
            connected.insert(bit.index());
            let wire = &mut wires[bit.index()];
            wire.clock |= pin.is_clocking_pin
                || lib
                    .clock_gate
                    .as_ref()
                    .is_some_and(|g| g.clock_pin == port || g.output_pin == port);
            if output {
                ensure!(
                    sources[bit.index()] == *source && wire.driver.is_none(),
                    "multiple drivers for {}",
                    wire.name
                );
                wire.driver = Some(wire.pins.len());
            }
            wire.pins.push(Pin {
                instance: i,
                name: port.to_owned(),
            });
        }
        instances.push(Instance {
            name: name.to_owned(),
            fixed: fixed.map(|f| f.at),
            nets: connected.into_iter().collect(),
        });
    }

    Ok((instances, poses))
}

/// Use the declared port name and range for DEF. A `tran` alias can give
/// distinct physical pins the same normalized bit for connectivity.
fn bind_ports(
    normalized: &NormalizedNetlistModule<'_>,
    interner: &Interner,
    fp: &mut Floorplan,
    sources: &[BitSource],
    wires: &mut [Wire],
) -> Result<()> {
    for port in &normalized.ports {
        let base = interner.resolve(port.name).context("unknown port name")?;
        for (offset, &bit) in port.bits.iter().enumerate() {
            let name = if let Some((msb, lsb)) = port.width {
                let index = bit_ref::select_bit_number(msb, lsb, offset)
                    .context("port bit outside declared range")?;
                format!("{base}[{index}]")
            } else {
                base.to_owned()
            };
            let at = fp
                .ports
                .remove(&name)
                .with_context(|| format!("missing assigned DEF pin {name}"))?;
            let input = port.direction == PortDirection::Input;
            ensure!(
                input || port.direction == PortDirection::Output,
                "unsupported inout port {name}"
            );
            if let BitSource::Bit(root) = sources[bit.index()] {
                let wire = &mut wires[root.index()];
                if input {
                    ensure!(
                        root == bit && wire.driver.is_none() && !wire.input,
                        "multiple drivers for {}",
                        wire.name
                    );
                    wire.input = true;
                }
                wire.ports.push(Port {
                    point: at.map(|v| v as f64),
                });
            } else {
                ensure!(!input, "input {name} has no wire");
            }
        }
    }
    if let Some(extra) = fp.ports.keys().next() {
        bail!("unmatched assigned DEF pin {extra}")
    }

    Ok(())
}

/// Use the same assign roots as timing so each connection lands on one wire.
pub(super) fn bind_netlist(
    module: &NetlistModule,
    nets: &[Net],
    interner: &Interner,
    library: &Library,
    inputs: PhysicalInputs,
) -> Result<Placement> {
    let PhysicalInputs {
        mut fp,
        geometry,
        grid,
        ff_per_um,
    } = inputs;
    let top = interner
        .resolve(module.name)
        .context("unknown module name")?;
    ensure!(
        fp.design == top,
        "DEF design '{}' does not match mapped top '{top}'",
        fp.design
    );

    let bound = bind_library(library, geometry, &grid)?;
    let normalized = NormalizedNetlistModule::new(module, nets, interner)?;
    let assigns = analyze_assign_sources(&normalized, nets, interner)?;
    let sources = resolve_timing_sources(&assigns.bit_sources, &normalized, nets, interner)?;
    // The human-readable STA formatter abbreviates singleton buses.
    // DEF and SPEF need the declared bit number even on a one-bit bus.
    let render = |index| {
        let bit = normalized.bit(index);
        let name = bit_ref::net_name(bit.net, nets, interner);
        if nets[bit.net.0].width.is_some() {
            format!("{name}[{}]", bit.bit_number)
        } else {
            name
        }
    };
    let mut wires = (0..normalized.bit_count())
        .map(|i| Wire {
            name: render(NormalizedBitIndex::new(i)),
            ..Default::default()
        })
        .collect::<Vec<_>>();

    let (instances, poses) = bind_instances(
        &normalized,
        interner,
        &bound,
        &fp,
        &grid,
        &sources,
        &mut wires,
    )?;
    let port_bits = fp.ports.len();
    bind_ports(&normalized, interner, &mut fp, &sources, &mut wires)?;
    for wire in &wires {
        ensure!(
            wire.input || wire.driver.is_some() || wire.pins.is_empty() && wire.ports.is_empty(),
            "missing driver for {}",
            wire.name
        );
    }
    let layout = Layout::new(&grid, poses);
    Ok(Placement {
        units: fp.units,
        ff_per_um,
        unit_ff: bound.unit_ff,
        grid,
        shapes: bound.shapes,
        instances,
        port_bits,
        wire_caps: vec![0.; wires.len()],
        wires,
        layout,
        refinement_moves: 0,
    })
}
