// SPDX-License-Identifier: Apache-2.0

//! Check scalar connections in netlist order. Each consumer builds its own
//! timing or placement data from the same pin and driver checks.

mod assigns;
mod library;

pub(crate) use assigns::{
    analyze_assign_sources, canonicalize_pin_bit_source, resolve_timing_sources,
};
pub(crate) use library::LibraryIndex;

use crate::liberty_model::PinDirection;
use crate::netlist::normalized::{BitSource, NormalizedBitIndex, NormalizedNetlistModule};
use crate::netlist::parse::{Net, NetRef, PortDirection};
use anyhow::{Context, Result, anyhow, ensure};
use std::collections::HashSet;
use string_interner::symbol::SymbolU32;
use string_interner::{StringInterner, backend::StringBackend};

type Interner = StringInterner<StringBackend<SymbolU32>>;

/// Facts about one normalized bit. Assigns count as drivers on their
/// destination, while loads are recorded on the resolved source.
#[derive(Default)]
pub(crate) struct BitConnections {
    pub(crate) input: bool,
    /// Declared output bit, before following assigns.
    pub(crate) output: bool,
    /// Resolved source of at least one declared output.
    pub(crate) drives_output: bool,
    driver_count: usize,
    has_load: bool,
}

/// Collect drivers and loads in netlist order. Only a complete pass can
/// produce a checked binding.
pub(crate) struct Binding<'a> {
    module: &'a NormalizedNetlistModule<'a>,
    nets: &'a [Net],
    interner: &'a Interner,
    index: &'a LibraryIndex<'a>,
    assigns: assigns::AssignSourceAnalysis<'a>,
    sources: Vec<BitSource>,
    bits: Vec<BitConnections>,
    // Taken at the start of each visit and restored only on success.
    next_instance: Option<usize>,
}

/// Exclusive access to the current instance. Visiting its pins consumes it.
#[must_use = "visit the instance's pins before continuing the binding"]
pub(crate) struct InstancePins<'b, 'a> {
    binding: &'b mut Binding<'a>,
    inst_idx: usize,
    cell_idx: usize,
}

/// Connectivity after all pins and module ports have been checked.
pub(crate) struct CheckedBinding {
    pub(crate) sources: Vec<BitSource>,
    pub(crate) bits: Vec<BitConnections>,
    first_undriven: Option<String>,
}

impl<'a> Binding<'a> {
    /// Resolve input aliases and count assignments on their declared bits.
    pub(crate) fn new(
        module: &'a NormalizedNetlistModule<'a>,
        nets: &'a [Net],
        interner: &'a Interner,
        index: &'a LibraryIndex<'a>,
    ) -> Result<Self> {
        let assigns = analyze_assign_sources(module, nets, interner)?;
        let sources = resolve_timing_sources(&assigns.bit_sources, module, nets, interner)?;
        let bits = assigns
            .bit_sources
            .iter()
            .map(|source| BitConnections {
                driver_count: usize::from(source.is_some()),
                ..Default::default()
            })
            .collect();
        Ok(Self {
            module,
            nets,
            interner,
            index,
            assigns,
            sources,
            bits,
            next_instance: Some(0),
        })
    }

    /// Reserve the next instance. Only a successful visit advances the cursor.
    pub(crate) fn instance(&mut self, inst_idx: usize) -> Result<InstancePins<'_, 'a>> {
        let expected = self
            .next_instance
            .take()
            .context("the previous instance's pin visit did not complete")?;
        ensure!(
            inst_idx == expected,
            "expected instance {expected} in netlist order, got instance {inst_idx}"
        );
        let inst = self
            .module
            .instances
            .get(inst_idx)
            .context("no more instances to bind")?;
        let name = self
            .interner
            .resolve(inst.type_name)
            .ok_or_else(|| anyhow!("could not resolve cell type symbol {:?}", inst.type_name))?;
        let cell_idx = self.index.cell_index(name).ok_or_else(|| {
            anyhow!(
                "instance '{}' references unknown cell '{name}'",
                self.interner
                    .resolve(inst.instance_name)
                    .unwrap_or("<unknown>")
            )
        })?;
        Ok(InstancePins {
            binding: self,
            inst_idx,
            cell_idx,
        })
    }

    /// After all pins, check port directions, live expressions and drivers.
    pub(crate) fn validate(mut self) -> Result<CheckedBinding> {
        ensure!(
            self.next_instance == Some(self.module.instances.len()),
            "cannot validate an incomplete pin binding"
        );
        for port in &self.module.ports {
            match port.direction {
                PortDirection::Input => {
                    for bit in &port.bits {
                        self.bits[bit.index()].input = true;
                    }
                }
                PortDirection::Output => {
                    for bit in &port.bits {
                        self.bits[bit.index()].output = true;
                        if let BitSource::Bit(root) = self.sources[bit.index()] {
                            self.bits[root.index()].drives_output = true;
                        }
                    }
                }
                PortDirection::Inout => {
                    return Err(anyhow!(
                        "module port '{}' is inout; basic STA only supports input and output ports",
                        self.interner.resolve(port.name).unwrap_or("<unknown>")
                    ));
                }
            }
        }
        self.assigns
            .check_live(&self.bits, self.module, self.nets, self.interner)?;
        // Some analyses permit floating sources. Defer that error.
        let mut first_undriven = None;
        for (i, bit) in self.bits.iter().enumerate() {
            ensure!(
                !bit.input || bit.driver_count == 0,
                "module input bit '{}' also has an internal driver; basic STA does not support multiply driven primary inputs",
                self.bit_name(i)
            );
            ensure!(
                bit.driver_count <= 1,
                "net bit '{}' has {} drivers; wired multi-driver nets are unsupported in basic STA",
                self.bit_name(i),
                bit.driver_count
            );
            if !bit.input && bit.driver_count == 0 && (bit.has_load || bit.drives_output) {
                first_undriven.get_or_insert_with(|| self.bit_name(i));
            }
        }
        Ok(CheckedBinding {
            sources: self.sources,
            bits: self.bits,
            first_undriven,
        })
    }

    fn bit_name(&self, i: usize) -> String {
        self.module
            .render_bit(NormalizedBitIndex::new(i), self.nets, self.interner)
    }
}

impl CheckedBinding {
    /// Register-boundary analysis permits sources outside the launch set.
    pub(crate) fn check_driven(&self) -> Result<()> {
        if let Some(name) = &self.first_undriven {
            return Err(anyhow!(
                "net bit '{name}' is undriven and is not a module input; basic STA does not support floating source nets"
            ));
        }
        Ok(())
    }
}

impl InstancePins<'_, '_> {
    pub(crate) fn cell_index(&self) -> usize {
        self.cell_idx
    }

    /// Check and visit every connection in order. An open pin has no source.
    /// A pin or visitor error leaves the binding incomplete.
    pub(crate) fn for_each_pin(
        self,
        allow_open_outputs: bool,
        mut visit: impl FnMut(usize, Option<BitSource>) -> Result<()>,
    ) -> Result<()> {
        let Self {
            binding,
            inst_idx,
            cell_idx,
        } = self;
        let inst = &binding.module.instances[inst_idx];
        let instance_name = binding
            .interner
            .resolve(inst.instance_name)
            .unwrap_or("<unknown>");
        let cell = &binding.index.library.cells[cell_idx];
        let cell_name = cell.name.as_str();
        let mut seen = HashSet::with_capacity(inst.connections.len());
        for (position, conn) in inst.connections.iter().enumerate() {
            let pin_name = binding
                .interner
                .resolve(conn.port)
                .ok_or_else(|| anyhow!("could not resolve pin name symbol {:?}", conn.port))?;
            ensure!(
                seen.insert(conn.port),
                "instance '{instance_name}' of '{cell_name}' connects pin '{pin_name}' more than once; duplicate pin bindings are unsupported in basic STA"
            );
            let pin_idx = binding.index.pin_index(cell_idx, pin_name).ok_or_else(|| {
                anyhow!("instance '{instance_name}' of '{cell_name}' references unknown pin '{pin_name}'")
            })?;
            let pin = &cell.pins[pin_idx];
            ensure!(
                conn.bits.len() <= 1,
                "instance '{instance_name}' pin '{cell_name}.{pin_name}' connects {} bits; basic STA requires scalar cell pin connections after bit expansion",
                conn.bits.len()
            );
            let mut source = conn.bits.first().copied();
            if pin.direction == PinDirection::Output as i32 {
                // An output drives its declared bit even when that bit has
                // an assign. Resolving it would hide a driver conflict.
                if let Some(BitSource::Bit(bit)) = source {
                    binding.bits[bit.index()].driver_count += 1;
                } else {
                    let raw =
                        &binding.module.raw.instances[inst.raw_index.0].connections[position].1;
                    ensure!(
                        allow_open_outputs && matches!(raw, NetRef::Unconnected),
                        "instance '{instance_name}' output pin '{cell_name}.{pin_name}' uses unsupported literal or unconnected binding"
                    );
                }
            } else {
                ensure!(
                    source.is_none() || pin.direction == PinDirection::Input as i32,
                    "instance '{instance_name}' pin '{cell_name}.{pin_name}' has unsupported direction value {}",
                    pin.direction
                );
                source = source.map(|s| canonicalize_pin_bit_source(s, &binding.sources));
                if let Some(BitSource::Bit(bit)) = source {
                    binding.bits[bit.index()].has_load = true;
                }
            }
            visit(pin_idx, source)?;
        }
        binding.next_instance = Some(inst_idx + 1);
        Ok(())
    }
}
