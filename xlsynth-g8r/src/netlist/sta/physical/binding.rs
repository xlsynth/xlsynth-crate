// SPDX-License-Identifier: Apache-2.0

//! Match the mapped netlist to physical inputs before choosing any locations.

use super::def::{Floorplan, Orient};
use super::grid::{Grid, Pose};
use super::layout::Layout;
use super::lef::Geometry;
use super::{Instance, Interner, PhysicalInputs, Pin, Placement, Port, Shape, Wire};
use crate::liberty::io_defaults::capacitance_unit_in_ff;
use crate::liberty_model::{Library, PinDirection};
use crate::netlist::bit_ref;
use crate::netlist::connectivity::binding::{Binding, LibraryIndex};
use crate::netlist::normalized::{BitSource, NormalizedBitIndex, NormalizedNetlistModule};
use crate::netlist::parse::{Net, NetlistModule, PortDirection};
use crate::netlist::sta::is_sequential_boundary_cell;
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};

/// Shapes use Liberty indices. Only masters used by the netlist need geometry.
struct BoundLibrary<'a> {
    library: &'a Library,
    index: LibraryIndex<'a>,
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
    let index = LibraryIndex::new(library)?;
    let mut shapes = Vec::with_capacity(library.cells.len());
    let mut classes = BTreeMap::new();
    for cell in &library.cells {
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
        index,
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
    binding: &mut Binding<'_>,
    wires: &mut [Wire],
) -> Result<(Vec<Instance>, Vec<Pose>)> {
    let BoundLibrary {
        library, shapes, ..
    } = bound;
    let mut seen = BTreeSet::new();
    let mut instances = Vec::new();
    let mut poses = Vec::new();
    for (i, inst) in normalized.instances.iter().enumerate() {
        let name = interner
            .resolve(inst.instance_name)
            .context("unknown instance name")?;
        ensure!(seen.insert(name), "duplicate instance {name}");
        let instance = binding.instance(i)?;
        let cell = instance.cell_index();
        let lib = &library.cells[cell];
        let master = lib.name.as_str();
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

        instance.for_each_pin(is_sequential_boundary_cell(lib), |pin_idx, source| {
            let pin = &lib.pins[pin_idx];
            let port = library.resolve_string(&pin.name);
            let Some(source) = source else {
                // An explicitly open register output has no wire terminal.
                if pin.direction == PinDirection::Output as i32 {
                    return Ok(());
                }
                bail!("expected scalar connection for {name}:{port}");
            };
            let BitSource::Bit(bit) = source else {
                return Ok(());
            };
            ensure!(
                shape.geometry.pins.contains_key(port),
                "missing rectangular LEF pin geometry for {master}.{port}"
            );
            let wire = &mut wires[bit.index()];
            wire.clock |= pin.is_clocking_pin
                || lib
                    .clock_gate
                    .as_ref()
                    .is_some_and(|g| g.clock_pin == port || g.output_pin == port);
            if pin.direction == PinDirection::Output as i32 {
                wire.driver = Some(wire.pins.len());
            }
            wire.pins.push(Pin {
                instance: i,
                name: port.to_owned(),
            });
            Ok(())
        })?;
        instances.push(Instance {
            name: name.to_owned(),
            fixed: fixed.map(|f| f.at),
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
            if let BitSource::Bit(root) = sources[bit.index()] {
                let wire = &mut wires[root.index()];
                if port.direction == PortDirection::Input {
                    // Distinct input ports can share a normalized bit through a
                    // tran.
                    ensure!(!wire.input, "multiple drivers for {}", wire.name);
                    wire.input = true;
                }
                wire.ports.push(Port {
                    point: at.map(|v| v as f64),
                });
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
    let mut binding = Binding::new(&normalized, nets, interner, &bound.index)?;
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
        &mut binding,
        &mut wires,
    )?;
    let port_bits = fp.ports.len();
    let binding = binding.validate()?;
    binding.check_driven()?;
    bind_ports(&normalized, interner, &mut fp, &binding.sources, &mut wires)?;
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
    })
}
