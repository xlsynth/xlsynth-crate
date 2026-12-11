// SPDX-License-Identifier: Apache-2.0

use super::def::Orient;
use super::grid::Pose;
use super::layout::MoveMode;
use super::*;
use crate::liberty_model::PinDirection;
use crate::liberty_proto::LibraryUnits;
use crate::netlist::io::{ParsedNetlist, read_gv_from_str};
use crate::netlist::resize::{
    ResizeOptions, ResizeReport, resize_netlist, resize_netlist_physical, tests::library,
};
use crate::netlist::sta::incremental::{
    BoundaryDelays, IncrementalSta, TimingEdit, TimingMutation, TrialOptions, TrialOutcome,
    measure_boundary_delays_with_library,
};
use crate::netlist::sta::{PreparedStaLibrary, StaOptions, WireLoadModel};
use anyhow::{Context, Result, bail};

mod layout;
mod readers;
mod refinement;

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
    assert_eq!(a.placement_def(), b.placement_def());
    assert!(
        a.wire_caps
            .iter()
            .zip(&b.wire_caps)
            .all(|(x, y)| 2. * x == *y)
    );
    assert!(a.report().tree_length_um > 0.);
    assert_eq!(a.report().tree_length_um, a.report().wire_capacitance_ff);
    assert_eq!(a.estimated_spef()?.matches("*D_NET ").count(), 2);
    Ok(())
}

/// Run physical resizing on the single module in a test netlist.
fn resize(
    parsed: &mut ParsedNetlist,
    lib: &Library,
    options: &ResizeOptions,
    physical: PhysicalInputs,
) -> Result<(ResizeReport, Placement)> {
    resize_netlist_physical(
        &mut parsed.modules[0],
        &parsed.nets,
        &mut parsed.interner,
        lib,
        options,
        physical,
    )
}

#[test]
fn physical_resize_checkpoints_full_sta() -> Result<()> {
    let (mut parsed, lib) = fixture()?;
    let opts = ResizeOptions {
        max_area_growth: 5.,
        ..Default::default()
    };
    let (report, placement) = resize(&mut parsed, &lib, &opts, inputs(DEF, 1.)?)?;
    assert!(report.upsize.accepted > 0);
    assert!(report.final_delay.input_to_output < report.initial_delay.input_to_output);
    placement.verify()?;
    Ok(())
}

fn cell_id(lib: &Library, name: &str) -> usize {
    lib.cells.iter().position(|c| c.name == name).unwrap()
}

/// Place two independent output drivers side by side. Growing the left
/// driver requires moving the other driver's unrelated output wire.
fn neighbors() -> Result<(ParsedNetlist, Library, Placement)> {
    let (_, lib) = fixture()?;
    let parsed = read_gv_from_str(
        "module m(input a,output y,output z); BUF1 l(.A(a),.Y(y)); BUF1 r(.A(a),.Y(z)); endmodule",
    )?;
    let def = DEF.replace("PINS 2", "PINS 3").replace(
        "END PINS",
        "- z + NET other + FIXED ( 900 100 ) N ; END PINS",
    );
    let mut design = place(&parsed, &lib, inputs(&def, 10.)?)?;
    set_neighbors(&mut design, &lib, Orient::N)?;
    Ok((parsed, lib, design))
}

/// Keep the same two sites when reversing the drivers for a sweep.
fn set_neighbors(design: &mut Placement, lib: &Library, orient: Orient) -> Result<()> {
    let left = Pose {
        x: 2,
        y: 0,
        orient,
        cell: cell_id(lib, "BUF1"),
    };
    let right = Pose { x: 3, ..left };
    design
        .attempt(&[(0, left), (1, right)], MoveMode::Relocate)
        .context("placing neighboring output drivers")?;
    design.refresh_all()?;
    design.verify()
}

/// A single visit interrupts propagation through the two changed drivers.
const ONE_VISIT: TrialOptions = TrialOptions {
    cell_budget: 1,
    limits: None,
};

/// Start one timing session for the entire sequence of trial edits.
fn incremental_sta<'lib>(
    parsed: &ParsedNetlist,
    lib: &'lib Library,
    options: StaOptions,
    design: Placement,
) -> Result<IncrementalSta<'lib>> {
    IncrementalSta::new_with_placement(
        &parsed.modules[0],
        &parsed.nets,
        &parsed.interner,
        lib,
        options,
        Some(design),
    )
}

/// Recompute timing independently using the committed wire loads.
fn full_sta(
    parsed: &ParsedNetlist,
    lib: &Library,
    options: StaOptions,
    design: &Placement,
) -> Result<BoundaryDelays> {
    measure_boundary_delays_with_library(
        &parsed.modules[0],
        &parsed.nets,
        &parsed.interner,
        &PreparedStaLibrary::new(lib)?,
        options,
        Some(design),
    )
}

#[test]
fn neighbor_shift_reject_error_limit_and_commit_match_full_sta() -> Result<()> {
    let (mut parsed, lib, design) = neighbors()?;
    let old_layout = design.layout.clone();
    let old_caps = design.wire_caps.clone();
    let old_spef = design.estimated_spef()?;
    let alt = cell_id(&lib, "BUF4");
    let opts = StaOptions {
        module_output_load: 0.2,
        ..Default::default()
    };
    let mut sta = incremental_sta(&parsed, &lib, opts, design)?;
    let old = sta.score();
    let check_restored = |sta: &IncrementalSta<'_>| -> Result<()> {
        let design = sta.placement().unwrap();
        assert_eq!(sta.score(), old);
        assert_eq!(design.layout, old_layout);
        assert_eq!(design.wire_caps, old_caps);
        assert_eq!(design.estimated_spef()?, old_spef);
        assert_eq!(design.report().committed_neighbor_moves, 0);
        design.verify_cells(sta.cell_indices())?;
        design.verify()
    };
    let edit = TimingEdit {
        new_bits: 0,
        mutations: vec![TimingMutation::Resize {
            instance: 0,
            cell: alt,
        }],
    };
    let result = sta.trial_edit(&edit, ONE_VISIT, |_, _| panic!("over budget"))?;
    assert_eq!(result.outcome, TrialOutcome::PropagationLimit);
    assert_eq!(sta.propagated_instances(), 1);
    check_restored(&sta)?;
    let trial = sta.trial_edit(&edit, TrialOptions::default(), |_, _| bail!("test veto"));
    assert_eq!(trial.unwrap_err().to_string(), "test veto");
    check_restored(&sta)?;
    let result = sta.trial_edit(&edit, TrialOptions::default(), |_, affected| {
        assert!(affected.contains(&0) && affected.contains(&1));
        Ok(false)
    })?;
    assert_eq!(result.outcome, TrialOutcome::Rejected);
    check_restored(&sta)?;
    let result = sta.trial_edit(&edit, TrialOptions::default(), |_, _| Ok(true))?;
    assert_eq!(result.outcome, TrialOutcome::Accepted);
    let design = sta.placement().unwrap();
    assert_eq!(design.layout.poses[1].x, 4);
    assert_eq!(design.report().committed_neighbor_moves, 1);
    assert_eq!(
        design
            .wire_caps
            .iter()
            .zip(&old_caps)
            .filter(|(a, b)| a != b)
            .count(),
        2
    );
    design.verify()?;
    design.verify_cells(sta.cell_indices())?;
    parsed.modules[0].instances[0].type_name = parsed.interner.get_or_intern("BUF4");
    let full = full_sta(&parsed, &lib, opts, design)?;
    assert_eq!(sta.score(), full);
    Ok(())
}

#[test]
fn same_footprint_substitution_moves_output_pin() -> Result<()> {
    let (_, lib, mut placement) = neighbors()?;
    let base = placement.layout.clone();
    let before = placement.wire_caps.clone();
    let edit = placement.try_resize(0, cell_id(&lib, "BUF2"))?.unwrap();
    assert_eq!(placement.layout.owner, base.owner);
    assert_eq!(edit.bits().count(), 1);
    assert_ne!(placement.wire_caps, before);
    placement.verify()?;
    placement.rollback(edit);
    assert_eq!(placement.layout, base);
    assert_eq!(placement.wire_caps, before);
    Ok(())
}

#[test]
fn fixed_instances_halos_blockages_and_infeasibility() -> Result<()> {
    let (parsed, lib) = fixture()?;
    let restricted = restricted_floorplan();
    let mut placed = place(&parsed, &lib, inputs(&restricted, 0.5)?)?;
    assert_eq!(placed.report().available_sites, 1);
    assert_eq!(placed.report().fixed_instances, 1);
    assert_eq!(placed.layout.poses[1].x, 1);
    let before = placed.layout.clone();
    let alt = cell_id(&lib, "BUF4");
    assert!(placed.try_resize(0, alt)?.is_none());
    assert!(placed.try_resize(1, alt)?.is_none());
    assert_eq!(placed.layout, before);
    assert_eq!(placed.report().infeasible_trials, 2);
    placed.verify()?;
    assert_eq!(
        placed.placement_def(),
        r#"VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN m ;
UNITS DISTANCE MICRONS 100 ;
COMPONENTS 1 ;
- r BUF1 + PLACED ( 100 0 ) N ;
END COMPONENTS
END DESIGN
"#
    );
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
        assert_eq!(error.to_string(), "multiple drivers for n", "{gv}");
    }
    Ok(())
}

#[test]
fn cell_output_must_drive_a_wire() -> Result<()> {
    let (_, lib) = fixture()?;
    let parsed = read_gv_from_str(
        "module m(input a, output y); BUF1 l(.A(a),.Y(1'b0)); BUF1 r(.A(a),.Y(y)); endmodule",
    )?;
    let error = place(&parsed, &lib, inputs(DEF, 0.5)?).unwrap_err();
    assert_eq!(error.to_string(), "output pin l:Y must drive a wire");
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
fn binding_errors_are_explicit_and_affine_loads_do_not_stack() -> Result<()> {
    let (mut parsed, lib) = fixture()?;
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
    let lef = cells().replace("BUF2", "other");
    let missing = PhysicalInputs::parse(DEF, TECH, &[&lef], wire_config(1.))?;
    let original = parsed.modules[0].clone();
    let error = resize(&mut parsed, &lib, &ResizeOptions::default(), missing).unwrap_err();
    assert!(error.to_string().contains("resize alternative BUF2"));
    assert_eq!(parsed.modules[0], original);
    let mut opts = ResizeOptions::default();
    opts.timing.wire_load = WireLoadModel {
        constant_capacitance: 1.,
        capacitance_per_sink: 0.,
    };
    let error = resize(&mut parsed, &lib, &opts, inputs(DEF, 1.)?).unwrap_err();
    assert!(error.to_string().contains("cannot be combined"));
    assert_eq!(parsed.modules[0], original);
    Ok(())
}

#[test]
fn spef_lumps_wire_capacitance_at_the_driver_in_femtofarads() -> Result<()> {
    let (_, lib) = fixture()?;
    // List the sink first. The driver need not be the first pin on the net.
    let parsed = read_gv_from_str(
        "module m(input a, output y); wire n; BUF1 r(.A(n),.Y(y)); BUF1 l(.A(a),.Y(n)); endmodule",
    )?;
    let placed = place(&parsed, &lib, inputs(&restricted_floorplan(), 0.5)?)?;
    let spef = placed.estimated_spef()?;
    // The fixture stores pF internally. The 1.5 micron wire at 0.5 fF/um
    // contributes 0.75 fF to both the net total and the one grounded load.
    assert!(spef.contains("*C_UNIT 1 FF\n"));
    assert!(spef.contains(
        "*D_NET n 0.75
*CONN
*I r:A I *D BUF1
*I l:Y O *D BUF1
*CAP
1 l:Y 0.75
*RES
1 l:Y r:A 0
*END
"
    ));
    assert!(spef.contains("*CAP\n1 r:Y 4.3\n*RES\n1 r:Y y 0\n*END\n"));
    assert!(!spef.contains("*D_NET a "));
    Ok(())
}

#[test]
fn spef_connects_each_sink_once_and_leaves_a_dangling_driver_alone() -> Result<()> {
    let (_, lib) = fixture()?;
    let parsed = read_gv_from_str(
        "module m(input a, output y); wire d; BUF1 l(.A(a),.Y(y)); BUF1 r(.A(y),.Y(d)); endmodule",
    )?;
    let spef = place(&parsed, &lib, inputs(DEF, 1.)?)?.estimated_spef()?;
    assert!(spef.contains("*RES\n1 l:Y r:A 0\n2 l:Y y 0\n*END\n"));
    assert!(spef.contains("*D_NET d 0\n*CONN\n*I r:Y O *D BUF1\n*CAP\n1 r:Y 0\n*END\n"));
    assert_eq!(spef.matches("*RES\n").count(), 1);
    Ok(())
}

#[test]
fn spef_distinguishes_literal_brackets_from_a_bus_select() -> Result<()> {
    let (_, lib) = fixture()?;
    let parsed = read_gv_from_str(
        r#"module m(input a, output y);
    wire [7:7] n;
    wire \n[7] ;
    BUF1 l$1(.A(a), .Y(n[7]));
    BUF1 \r$1.a-2 (.A(n[7]), .Y(\n[7] ));
    assign y = \n[7] ;
    endmodule"#,
    )?;
    let placed = place(&parsed, &lib, inputs(DEF, 1.)?)?;
    assert!(placed.placement_def().contains("- r$1.a-2 BUF1 + PLACED"));
    let spef = placed.estimated_spef()?;
    assert!(spef.contains(r"*I l\$1:Y O *D BUF1"));
    assert!(spef.contains(r"1 l\$1:Y r\$1\.a\-2:A 0"));
    assert_eq!(spef.matches("*D_NET n[7] ").count(), 1);
    assert_eq!(spef.matches(r"*D_NET n\[7\] ").count(), 1);
    Ok(())
}

#[test]
fn spef_lists_aliases_and_constant_outputs_without_inventing_drivers() -> Result<()> {
    let (_, lib) = fixture()?;
    for source in ["a", "1'b0"] {
        let gv = format!(
            "module m(input a, output y); wire d; BUF1 b(.A(a),.Y(d)); assign y = {source}; endmodule"
        );
        let parsed = read_gv_from_str(&gv)?;
        let spef = place(&parsed, &lib, inputs(DEF, 1.)?)?.estimated_spef()?;
        assert!(spef.contains("*PORTS\na I\ny O\n"));
        assert!(spef.contains("*D_NET d 0\n"));
        assert_eq!(spef.matches("*D_NET ").count(), 1);
    }
    Ok(())
}

#[test]
fn spef_requires_a_cell_driver_but_def_does_not() -> Result<()> {
    let (_, lib) = fixture()?;
    let parsed = read_gv_from_str("module m(input a, output y); assign y=a; endmodule")?;
    let placed = place(&parsed, &lib, inputs(DEF, 1.)?)?;
    assert!(placed.placement_def().contains("COMPONENTS 0 ;"));
    let error = placed.estimated_spef().unwrap_err();
    assert!(error.to_string().contains("cell-driven net"));
    Ok(())
}

#[test]
fn declared_singletons_follow_assigns_and_def_delimiters() -> Result<()> {
    let (_, lib) = fixture()?;
    let parsed = read_gv_from_str(
        r#"module m(input [7:7] a,output [2:2] y);
    wire n;
    BUF1 l(.A(a[7]),.Y(n));
    assign y[2]=n;
    endmodule"#,
    )?;
    let def = DEF
        .replace("DESIGN m", r#"BUSBITCHARS "<>" ; DESIGN m"#)
        .replace("- a + NET a", "- a<7> + NET unrelated")
        .replace("- y + NET y", "- y<2> + NET alias");
    let placed = place(&parsed, &lib, inputs(&def, 1.)?)?;
    let spef = placed.estimated_spef()?;
    assert_eq!(placed.report().estimated_nets, 1);
    assert!(spef.contains("a[7] I\n"));
    assert!(spef.contains("*D_NET n "));
    assert!(spef.contains("*P y[2] O"));
    assert_eq!(spef.matches("*D_NET").count(), 1);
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

#[test]
fn equal_size_implant_switch_cannot_split_an_undersized_run() -> Result<()> {
    let (parsed, lib) = fixture()?;
    let tech = TECH.replace(
        "END LIBRARY",
        r#"
LAYER red TYPE IMPLANT ; WIDTH 2 ; SPACING 1 ;
PROPERTY LEF58_WIDTH "WIDTH 1.5 ZEROPRL ;" ;
END red
LAYER blue TYPE IMPLANT ; WIDTH 2 ; END blue
END LIBRARY"#,
    );
    let lef = cells()
        .replace("END BUF1", "OBS LAYER red ; RECT 0 0 1 2 ; END END BUF1")
        .replace("END BUF2", "OBS LAYER blue ; RECT 0 0 1 2 ; END END BUF2");
    let def = DEF.replace(
        "END DESIGN",
        r#"BLOCKAGES 1 ;
- PLACEMENT RECT ( 200 0 ) ( 800 200 ) RECT ( 0 200 ) ( 800 400 ) ;
END BLOCKAGES END DESIGN"#,
    );
    let inp = PhysicalInputs::parse(&def, &tech, &[&lef], wire_config(0.5))?;
    let mut placement = place(&parsed, &lib, inp)?;
    assert_eq!(placement.shape(cell_id(&lib, "BUF1")).clearance, 2);
    let before = placement.layout.clone();
    let caps = placement.wire_caps.clone();
    assert!(placement.try_resize(0, cell_id(&lib, "BUF2"))?.is_none());
    assert_eq!(placement.layout, before);
    assert_eq!(placement.wire_caps, caps);
    placement.verify()?;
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
    let def = DEF
        .replace("PINS 2", "PINS 3")
        .replace("END PINS", "- c + FIXED ( 0 100 ) S ; END PINS");
    let flop = r#"MACRO DFF1
    CLASS CORE ; SITE tall ; SIZE 2 BY 4 ; SYMMETRY X Y ;
    PIN D PORT LAYER route ; RECT 0 1 0.2 1.2 ; END END D
    PIN Q PORT LAYER route ; RECT 1 2 1.2 2.2 ; END END Q
    PIN CLK PORT LAYER route ; RECT 0 3 0.2 3.2 ; END END CLK
    END DFF1"#;
    let inputs = PhysicalInputs::parse(
        &def,
        TECH,
        &[&cells(), flop],
        PhysicalConfig {
            capacitance_ff_per_um: 0.5,
        },
    )?;
    let placed = place(&parsed, &lib, inputs)?;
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
    assert!(placed.estimated_spef()?.contains("*D_NET clk 0\n"));
    Ok(())
}

#[test]
fn global_sweep_restores_or_commits_all_moved_cells_and_loads() -> Result<()> {
    let (parsed, lib, mut design) = neighbors()?;
    // Deliberately point both drivers away from their output ports.
    // The sweep can strictly reduce both incident wire lengths.
    set_neighbors(&mut design, &lib, Orient::Fn)?;
    let start_moves = design.report().refinement_moves;
    let before = design.layout.clone();
    let caps = design.wire_caps.clone();
    let opts = StaOptions::default();
    let mut sta = incremental_sta(&parsed, &lib, opts, design)?;
    let score = sta.score();
    let limited = sta.trial_refinement(ONE_VISIT, |_, _| panic!("over budget"))?;
    assert_eq!(limited.outcome, TrialOutcome::PropagationLimit);
    assert_eq!(limited.propagated_instances, 1);
    assert_eq!(sta.score(), score);
    assert_eq!(sta.placement().unwrap().layout, before);
    assert_eq!(sta.placement().unwrap().wire_caps, caps);
    let work = sta.trial_refinement(TrialOptions::default(), |_, affected| {
        assert!(affected.contains(&0) && affected.contains(&1));
        Ok(false)
    })?;
    assert_eq!(work.touched_nets, 2);
    assert_eq!(work.propagated_instances, 2);
    assert_eq!(work.outcome, TrialOutcome::Rejected);
    assert_eq!(sta.score(), score);
    let design = sta.placement().unwrap();
    assert_eq!(design.layout, before);
    assert_eq!(design.wire_caps, caps);
    assert_eq!(design.report().refinement_moves, start_moves);
    design.verify()?;
    let work = sta.trial_refinement(TrialOptions::default(), |_, _| Ok(true))?;
    assert_eq!(work.outcome, TrialOutcome::Accepted);
    assert_eq!(work.propagated_instances, 2);
    let design = sta.placement().unwrap();
    assert_eq!(design.report().refinement_moves, start_moves + 2);
    assert!(design.wire_caps.iter().sum::<f64>() < caps.iter().sum::<f64>());
    design.verify()?;
    let full = full_sta(&parsed, &lib, opts, design)?;
    assert_eq!(sta.score(), full);
    Ok(())
}

/// A replacement that just fits the external capacitance limit stops
/// fitting once the wire to the output port is included. Exercise the
/// production resize policy, including its cached electrical veto.
#[test]
fn wire_load_can_veto_an_otherwise_improving_replacement() -> Result<()> {
    let (_, mut lib) = fixture()?;
    let netlist = "module m(input a, output y); BUF1 l(.A(a),.Y(y)); endmodule";
    let options = ResizeOptions {
        max_area_growth: 5.0,
        max_downsize_rounds: 0,
        timing: StaOptions {
            module_output_load: 0.2,
            ..Default::default()
        },
        ..Default::default()
    };
    let run = |lib: &Library, options: &ResizeOptions| {
        let mut parsed = read_gv_from_str(netlist)?;
        resize(&mut parsed, lib, options, inputs(DEF, 10.)?)
    };
    let (unrestricted, _) = run(&lib, &options)?;
    assert!(unrestricted.upsize.accepted > 0);
    let no_growth = ResizeOptions {
        max_area_growth: 0.0,
        ..options.clone()
    };
    let (limited, original) = run(&lib, &no_growth)?;
    assert_eq!(limited.upsize.accepted, 0);
    for cell in &mut lib.cells {
        if matches!(cell.name.as_str(), "BUF2" | "BUF4") {
            let y = cell
                .pins
                .iter_mut()
                .find(|p| p.direction == PinDirection::Output as i32)
                .unwrap();
            y.max_capacitance = Some(0.201);
        }
    }
    let (vetoed, placement) = run(&lib, &options)?;
    assert!(vetoed.upsize.trials > 0);
    assert_eq!(vetoed.upsize.accepted, 0);
    assert_eq!(vetoed.initial_delay, vetoed.final_delay);
    assert_eq!(placement.placement_def(), original.placement_def());
    assert_eq!(placement.estimated_spef()?, original.estimated_spef()?);
    let mut stock = read_gv_from_str(netlist)?;
    let report = resize_netlist(
        &mut stock.modules[0],
        &stock.nets,
        &mut stock.interner,
        &lib,
        &options,
    )?;
    assert!(report.upsize.accepted > 0);
    Ok(())
}
