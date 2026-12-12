// SPDX-License-Identifier: Apache-2.0

//! Read-only exports of the same committed placement. Ideal connections
//! carry a lumped wire load without adding any resistance or coupling.

use super::{Pin, Placement, PortDirection, Wire};
use anyhow::{Result, ensure};
use std::fmt::{self, Write};

fn escape(s: &str, needs_escape: impl Fn(char) -> bool) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if needs_escape(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

fn def_name(s: &str) -> String {
    // Quote the DEF separators. Punctuation such as '$', '.' or '-' is
    // part of the instance name and must match the parent floorplan.
    escape(s, |c| {
        c.is_ascii_whitespace() || matches!(c, '\\' | '/' | '[' | ']' | '(' | ')' | ';' | '#' | '"')
    })
}

fn spef_name(s: &str) -> String {
    escape(s, |c| !c.is_ascii_alphanumeric() && !matches!(c, '_' | '!'))
}

impl Wire {
    /// Escape brackets in literal names but keep a declared bit select.
    fn spef_name(&self) -> String {
        let (base, select) = self.name.split_at(self.base_len);
        let mut name = spef_name(base);
        name.push_str(select);
        name
    }
}

impl Placement {
    /// A COMPONENTS overlay to read into the existing floorplan. Fixed
    /// objects stay in the parent DEF. The mapped cells remain movable.
    pub fn placement_def(&self) -> String {
        let mut movable: Vec<_> = self
            .instances
            .iter()
            .zip(&self.layout.poses)
            .filter(|(inst, _)| inst.fixed.is_none())
            .collect();
        movable.sort_by_key(|(inst, _)| &inst.name);
        let mut text = format!(
            r#"VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN {} ;
UNITS DISTANCE MICRONS {} ;
COMPONENTS {} ;
"#,
            def_name(&self.design),
            self.units,
            movable.len()
        );
        for (inst, pose) in movable {
            let [x, y] = self.grid.at(pose.x, pose.y);
            writeln!(
                text,
                "- {} {} + PLACED ( {x} {y} ) {} ;",
                def_name(&inst.name),
                def_name(&self.shape(pose.cell).name),
                pose.orient.label()
            )
            .unwrap();
        }
        text.push_str("END COMPONENTS\nEND DESIGN\n");
        text
    }

    fn terminal(&self, pin: &Pin) -> String {
        format!(
            "{}:{}",
            spef_name(&self.instances[pin.instance].name),
            spef_name(&pin.name)
        )
    }

    /// Estimated, wire-only, lumped SPEF. All capacitance is grounded at the
    /// driver. Excluded cell-driven nets have an explicit zero. Primary
    /// inputs have no cell driver and are excluded from the estimate.
    /// Returns an error if the design has no cell-driven net to describe.
    pub fn estimated_spef(&self) -> Result<String> {
        let mut text = format!(
            r#"*SPEF "IEEE 1481-1998"
*DESIGN "{}"
*DATE ""
*VENDOR "XLSynth"
*PROGRAM "xlsynth-g8r"
*VERSION "{}"
*DESIGN_FLOW "PIN_CAP NONE"
*DIVIDER /
*DELIMITER :
*BUS_DELIMITER [ ]
*T_UNIT 1 NS
*C_UNIT 1 FF
*R_UNIT 1 OHM
*L_UNIT 1 HENRY
"#,
            escape(&self.design, |c| matches!(c, '\\' | '"')),
            env!("CARGO_PKG_VERSION")
        );
        self.write_spef_ports(&mut text)?;
        self.write_spef_nets(&mut text)?;
        Ok(text)
    }

    /// Use declarations so aliases and constant outputs keep their own port.
    fn write_spef_ports(&self, text: &mut impl Write) -> fmt::Result {
        let mut ports: Vec<_> = self
            .wires
            .iter()
            .filter_map(|wire| Some((wire, wire.port_direction.as_ref()?)))
            .collect();
        if ports.is_empty() {
            return Ok(());
        }
        ports.sort_by_key(|(wire, _)| &wire.name);
        writeln!(text, "*PORTS")?;
        for (wire, dir) in ports {
            let direction = if *dir == PortDirection::Input {
                "I"
            } else {
                "O"
            };
            writeln!(text, "{} {direction}", wire.spef_name())?;
        }
        Ok(())
    }

    /// The same driver index selects the output pin and the lumped load.
    fn write_spef_nets(&self, text: &mut impl Write) -> Result<()> {
        let mut nets: Vec<_> = self
            .wires
            .iter()
            .zip(&self.wire_caps)
            .filter_map(|(wire, &cap)| Some((wire, wire.driver?, cap)))
            .collect();
        ensure!(
            !nets.is_empty(),
            "cannot export SPEF without a cell-driven net"
        );
        nets.sort_by_key(|(wire, _, _)| &wire.name);
        for (wire, driver, cap) in nets {
            self.write_spef_net(text, wire, driver, cap * self.unit_ff)?;
        }
        Ok(())
    }

    fn write_spef_net(
        &self,
        text: &mut impl Write,
        wire: &Wire,
        driver: usize,
        cap_ff: f64,
    ) -> fmt::Result {
        writeln!(text, "\n*D_NET {} {cap_ff}\n*CONN", wire.spef_name())?;
        let mut sinks = Vec::new();
        for (i, pin) in wire.pins.iter().enumerate() {
            let name = self.terminal(pin);
            let master = &self.shape(self.layout.poses[pin.instance].cell).name;
            let direction = if i == driver { "O" } else { "I" };
            writeln!(text, "*I {name} {direction} *D {}", spef_name(master))?;
            if i != driver {
                sinks.push(name);
            }
        }
        for port in &wire.ports {
            let name = self.wires[port.bit].spef_name();
            writeln!(text, "*P {name} O")?;
            sinks.push(name);
        }
        let source = self.terminal(&wire.pins[driver]);
        writeln!(text, "*CAP\n1 {source} {cap_ff}")?;
        // *CONN lists terminals. Zero-ohm edges connect them electrically
        // without introducing a wire delay or duplicating the capacitance.
        if !sinks.is_empty() {
            writeln!(text, "*RES")?;
            for (index, sink) in sinks.iter().enumerate() {
                writeln!(text, "{} {source} {sink} 0", index + 1)?;
            }
        }
        writeln!(text, "*END")
    }
}
