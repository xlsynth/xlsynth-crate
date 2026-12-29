// SPDX-License-Identifier: Apache-2.0

use super::def::Orient;
use super::grid::Pose;
use super::layout::MoveMode;
use super::*;
use crate::liberty_proto::LibraryUnits;
use crate::netlist::io::{ParsedNetlist, read_gv_from_str};
use crate::netlist::resize::tests::{library, with_complementary_outputs};
use anyhow::Result;

mod layout;
mod readers;

const TECH: &str = r#"
VERSION 5.8 ;
UNITS DATABASE MICRONS 1000 ; END UNITS
MANUFACTURINGGRID 0.01 ;
SITE tile CLASS CORE ; SIZE 1 BY 2 ; SYMMETRY Y ; END tile
SITE tall CLASS CORE ; SIZE 1 BY 4 ; SYMMETRY X Y ; END tall
END LIBRARY"#;

const DEF: &str = r#"
VERSION 5.8 ;
DESIGN m ;
UNITS DISTANCE MICRONS 100 ;
DIEAREA ( -100 -100 ) ( 900 500 ) ;
ROW first tile 0 0 N DO 8 BY 1 STEP 100 0 ;
ROW last tile 0 200 FS DO 8 BY 1 STEP 100 0 ;
ROW over tall 0 0 N DO 8 BY 1 STEP 100 0 ;
PINS 2 ;
- a + NET a + DIRECTION INPUT + FIXED ( -100 100 ) E ;
- y + NET y + DIRECTION OUTPUT + LAYER wire ( -60 0 ) ( 70 30 ) + PLACED ( 900 300 ) S ;
END PINS
END DESIGN"#;

const GV: &str =
    "module m(input a, output y); wire n; BUF1 l(.A(a),.Y(n)); BUF1 r(.A(n),.Y(y)); endmodule";

/// The second strength has the same width as the first, but a shifted pin.
/// All examples use an invented site and library with synthetic dimensions.
fn cells() -> String {
    let mut text = String::new();
    for (size, width, offset) in [(1, 1, 0.7), (2, 1, 0.5), (4, 2, 1.5)] {
        text.push_str(&format!(
            r#"
MACRO BUF{size}
  CLASS CORE ; SITE tile ; ORIGIN 0.1 0 ;
  SYMMETRY X Y ; SIZE {width} BY 2 ;
  PIN A PORT LAYER trace ; RECT 0 0.2 0.2 0.4 ; END END A
  PIN Y PORT LAYER trace ; RECT MASK 2 {offset} 1.4 {} 1.6 ; END END Y
END BUF{size}
"#,
            offset + 0.2
        ));
    }
    text
}

/// Leave one site available beside a fixed buffer.
fn restricted_floorplan() -> String {
    DEF.replace(
        "END DESIGN",
        r#"
COMPONENTS 3 ;
- l BUF1 + FIXED ( 0 0 ) N ;
- r ignored + UNPLACED ;
- keep BUF1 + FIXED ( 300 0 ) N + HALO 100 0 100 0 ;
END COMPONENTS
BLOCKAGES 2 ;
- PLACEMENT RECT ( 500 0 ) ( 800 200 ) ;
- PLACEMENT RECT ( 0 200 ) ( 800 400 ) ;
END BLOCKAGES
END DESIGN"#,
    )
}

fn wire_config(capacitance_ff_per_um: f64) -> PhysicalConfig {
    PhysicalConfig {
        capacitance_ff_per_um,
    }
}

/// Read the synthetic library with the supplied wire estimate.
fn inputs(def: &str, ff_per_um: f64) -> Result<PhysicalInputs> {
    PhysicalInputs::parse(def, TECH, &[&cells()], wire_config(ff_per_um))
}

fn fixture() -> Result<(ParsedNetlist, Library)> {
    let mut lib = library()?;
    lib.units = Some(LibraryUnits {
        capacitance_unit: "1pf".into(),
        ..Default::default()
    });
    Ok((read_gv_from_str(GV)?, lib))
}

fn place(parsed: &ParsedNetlist, lib: &Library, inputs: PhysicalInputs) -> Result<Placement> {
    Placement::place(
        &parsed.modules[0],
        &parsed.nets,
        &parsed.interner,
        lib,
        inputs,
    )
}

#[test]
fn overlapped_rows_and_wire_only_loads() -> Result<()> {
    let (parsed, lib) = fixture()?;
    let a = place(&parsed, &lib, inputs(DEF, 1.)?)?;
    let b = place(&parsed, &lib, inputs(DEF, 2.)?)?;
    assert_eq!(a.report().available_sites, 16);
    assert_eq!(a.report().occupied_sites, 2);
    assert_eq!(a.report().estimated_nets, 2);
    assert_eq!(a.report().port_bits, 2);
    assert!(
        a.wire_caps
            .iter()
            .zip(&b.wire_caps)
            .all(|(x, y)| 2. * x == *y)
    );
    assert!(a.report().tree_length_um > 0.);
    assert_eq!(a.report().tree_length_um, a.report().wire_capacitance_ff);
    Ok(())
}

fn cell_id(lib: &Library, name: &str) -> usize {
    lib.cells.iter().position(|c| c.name == name).unwrap()
}

#[test]
fn fixed_instances_halos_blockages_and_infeasibility() -> Result<()> {
    let (parsed, lib) = fixture()?;
    let restricted = restricted_floorplan();
    let placed = place(&parsed, &lib, inputs(&restricted, 0.5)?)?;
    assert_eq!(placed.report().available_sites, 1);
    assert_eq!(placed.report().fixed_instances, 1);
    assert_eq!(placed.layout.poses[1].x, 1);
    placed.verify()?;
    let impossible = restricted.replace("500 0", "100 0");
    assert!(
        place(&parsed, &lib, inputs(&impossible, 0.5)?)
            .unwrap_err()
            .to_string()
            .contains("insufficient placement capacity")
    );
    Ok(())
}

#[test]
fn wire_estimates_match_placed_pin_distances() -> Result<()> {
    let (parsed, lib) = fixture()?;
    // Freeze the two-row example so the test is independent of solver tuning.
    let two_rows = DEF.replace(
        "END DESIGN",
        r#"COMPONENTS 2 ;
- l BUF1 + FIXED ( 200 0 ) N ;
- r BUF1 + FIXED ( 500 200 ) FS ;
END COMPONENTS
END DESIGN"#,
    );
    // Only the cell-driven nets n and y contribute, at 0.5 fF per micron.
    for (def, n_um, y_um, total_um, total_ff) in [
        (two_rows, 4.5, 3.6, 8.1, 4.05),
        (restricted_floorplan(), 1.5, 8.6, 10.1, 5.05),
    ] {
        let placed = place(&parsed, &lib, inputs(&def, 0.5)?)?;
        let report = placed.report();
        assert_eq!(report.estimated_nets, 2);
        assert!(
            (report.tree_length_um - total_um).abs() < 1e-9,
            "{report:?}"
        );
        assert!(
            (report.wire_capacitance_ff - total_ff).abs() < 1e-9,
            "{report:?}"
        );
        for (name, um) in [("n", n_um), ("y", y_um)] {
            let i = placed.wires.iter().position(|w| w.name == name).unwrap();
            assert!(
                (placed.length(&placed.wires[i]) - um).abs() < 1e-9,
                "{name}"
            );
            // The fixture's Liberty unit is pF.
            let expected_pf = um * 0.5 / 1000.;
            assert!((placed.wire_caps[i] - expected_pf).abs() < 1e-12, "{name}");
        }
    }
    Ok(())
}

#[test]
fn cell_output_cannot_drive_an_assigned_net() -> Result<()> {
    let (_, lib) = fixture()?;
    for rhs in ["1'b0", "1'b1", "1'bx", "a"] {
        let gv = GV.replace("wire n;", &format!("wire n; assign n = {rhs};"));
        let parsed = read_gv_from_str(&gv)?;
        let error = place(&parsed, &lib, inputs(DEF, 0.5)?).unwrap_err();
        assert_eq!(
            error.to_string(),
            "net bit 'n' has 2 drivers; wired multi-driver nets are unsupported in basic STA",
            "{gv}"
        );
    }
    Ok(())
}

#[test]
fn combinational_output_must_drive_a_wire() -> Result<()> {
    let (_, lib) = fixture()?;
    for output in ["1'b0", ""] {
        let parsed = read_gv_from_str(&format!(
            "module m(input a, output y); BUF1 l(.A(a),.Y({output})); assign y = a; endmodule"
        ))?;
        let error = place(&parsed, &lib, inputs(DEF, 0.5)?).unwrap_err();
        assert_eq!(
            error.to_string(),
            "instance 'l' output pin 'BUF1.Y' uses unsupported literal or unconnected binding"
        );
    }
    Ok(())
}

#[test]
fn cell_inputs_accept_direct_and_assigned_constants() -> Result<()> {
    let (_, lib) = fixture()?;
    let parsed = read_gv_from_str(
        r#"module m(input a, output y);
        wire n;
        wire unused;
        assign n = 1'b1;
        BUF1 l(.A(1'b0), .Y(unused));
        BUF1 r(.A(n), .Y(y));
        endmodule"#,
    )?;
    let placed = place(&parsed, &lib, inputs(DEF, 0.5)?)?;
    assert_eq!(placed.report().estimated_nets, 1);
    Ok(())
}

#[test]
fn tran_ports_keep_both_def_pins_on_one_wire() -> Result<()> {
    let (_, lib) = fixture()?;
    let parsed = read_gv_from_str("module m(input a, output y); tran(y, a); endmodule")?;
    let placed = place(&parsed, &lib, inputs(DEF, 0.5)?)?;
    let wire = placed.wires.iter().find(|w| w.input).unwrap();
    assert_eq!(wire.ports.len(), 2);
    assert_eq!(wire.ports[0].point, [-100., 100.]);
    assert_eq!(wire.ports[1].point, [900., 300.]);
    Ok(())
}

#[test]
fn tran_ports_preserve_declared_bus_indices() -> Result<()> {
    let (_, lib) = fixture()?;
    let parsed =
        read_gv_from_str("module m(input [2:3] a, output [7:6] y); tran(y, a); endmodule")?;
    let def = r#"DESIGN m ;
UNITS DISTANCE MICRONS 100 ;
DIEAREA ( 0 0 ) ( 800 200 ) ;
ROW first tile 0 0 N DO 8 BY 1 STEP 100 0 ;
PINS 4 ;
- a[2] + FIXED ( 0 50 ) E ;
- a[3] + FIXED ( 0 150 ) E ;
- y[6] + FIXED ( 800 150 ) W ;
- y[7] + FIXED ( 800 50 ) W ;
END PINS
END DESIGN"#;
    let placed = place(&parsed, &lib, inputs(def, 0.5)?)?;
    // The LSBs a[3] and y[6] share a wire, as do a[2] and y[7].
    for (name, y) in [("a[3]", 150.), ("a[2]", 50.)] {
        let wire = placed.wires.iter().find(|w| w.name == name).unwrap();
        assert_eq!(wire.ports.len(), 2);
        assert_eq!(wire.ports[0].point, [0., y]);
        assert_eq!(wire.ports[1].point, [800., y]);
    }
    Ok(())
}

#[test]
fn binding_errors_are_explicit() -> Result<()> {
    let (parsed, lib) = fixture()?;
    let wrong = DEF.replace("DESIGN m", "DESIGN other");
    assert!(
        place(&parsed, &lib, inputs(&wrong, 0.25)?)
            .unwrap_err()
            .to_string()
            .contains("mapped top")
    );
    let wrong = DEF.replace("- y + NET", "- bad + NET");
    assert!(
        place(&parsed, &lib, inputs(&wrong, 0.25)?)
            .unwrap_err()
            .to_string()
            .contains("assigned DEF pin y")
    );
    Ok(())
}

#[test]
fn mirrored_pins_include_the_cell_origin() -> Result<()> {
    let (_, lib) = fixture()?;
    let parsed = read_gv_from_str("module m(input a,output y); BUF1 l(.A(a),.Y(y)); endmodule")?;
    let mut design = place(&parsed, &lib, inputs(DEF, 1.)?)?;
    let cell = cell_id(&lib, "BUF1");
    for (orient, row, expected) in [
        (Orient::N, 0, [90., 150.]),
        (Orient::Fn, 0, [10., 150.]),
        (Orient::Fs, 1, [90., 250.]),
        (Orient::S, 1, [10., 250.]),
    ] {
        design
            .attempt(
                &[(
                    0,
                    Pose {
                        x: 0,
                        y: row,
                        orient,
                        cell,
                    },
                )],
                MoveMode::Relocate,
            )
            .unwrap();
        design.refresh_all()?;
        design.verify()?;
        let wire = design.wires.iter().find(|w| w.name == "y").unwrap();
        assert_eq!(wire.ports[0].point, [900., 300.]);
        let pin = design.pin_point(&wire.pins[0]);
        assert!(
            pin.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-9),
            "{pin:?}"
        );
    }
    Ok(())
}

/// Only the connected register pins need LEF geometry.
fn flop_inputs() -> Result<PhysicalInputs> {
    let def = DEF
        .replace("PINS 2", "PINS 3")
        .replace("END PINS", "- c + FIXED ( 0 100 ) S ; END PINS");
    let flop = r#"MACRO DFF1
    CLASS CORE ; SITE tall ; SIZE 2 BY 4 ; SYMMETRY X Y ;
    PIN D PORT LAYER route ; RECT 0 1 0.2 1.2 ; END END D
    PIN Q PORT LAYER route ; RECT 1 2 1.2 2.2 ; END END Q
    PIN CLK PORT LAYER route ; RECT 0 3 0.2 3.2 ; END END CLK
    END DFF1"#;
    PhysicalInputs::parse(&def, TECH, &[&cells(), flop], wire_config(0.5))
}

#[test]
fn open_register_output_has_no_wire_terminal() -> Result<()> {
    let (_, lib) = fixture()?;
    let lib = with_complementary_outputs(lib)?;
    let place_ff = |pins: &str| {
        let parsed = read_gv_from_str(&format!(
            "module m(input a, input c, output y); DFF1 ff(.CLK(c), .Q(y), {pins}); endmodule"
        ))?;
        place(&parsed, &lib, flop_inputs()?)
    };
    let omitted = place_ff(".D(a)")?;
    let open = place_ff(".D(a), .QN()")?;
    assert_eq!(open.report().estimated_nets, 1);
    assert_eq!(open.wire_caps, omitted.wire_caps);

    for (pins, diagnostic) in [
        (".D(a), .QN(), .QN()", "connects pin 'QN' more than once"),
        (
            ".D(a), .QN(1'b0)",
            "output pin 'DFF1.QN' uses unsupported literal",
        ),
        (".D()", "expected scalar connection for ff:D"),
    ] {
        let err = place_ff(pins).unwrap_err();
        assert!(err.to_string().contains(diagnostic), "{err}");
    }
    Ok(())
}

#[test]
fn no_clock_or_primary_input_wire_load_and_tall_cell_on_overlay() -> Result<()> {
    let (_, lib) = fixture()?;
    let parsed = read_gv_from_str(
        r#"module m(input a,input c,output y);
    wire clk;
    BUF1 l(.A(c),.Y(clk));
    DFF1 ff(.D(a),.CLK(clk),.Q(y));
    endmodule"#,
    )?;
    let placed = place(&parsed, &lib, flop_inputs()?)?;
    assert_eq!(placed.report().occupied_sites, 5);
    assert_eq!(placed.report().estimated_nets, 1);
    let p = placed.layout.poses[1];
    assert_eq!(p.y, 0);
    for y in 0..2 {
        assert_eq!(placed.layout.owner[y * placed.grid.width + p.x], 1);
    }
    for (wire, &cap) in placed.wires.iter().zip(&placed.wire_caps) {
        assert_eq!(cap > 0., wire.name == "y");
        if wire.name == "clk" {
            assert!(wire.clock);
        }
    }
    Ok(())
}
