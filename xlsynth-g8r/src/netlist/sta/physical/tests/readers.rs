// SPDX-License-Identifier: Apache-2.0

use super::super::def::{Floorplan, Orient};
use super::super::{PhysicalConfig, PhysicalInputs, lef, tokens};
use anyhow::Result;
use flate2::{Compression, write::GzEncoder};
use std::io::Write;

const DEF: &str = include_str!("../testdata/floorplan.def");
const TECH: &str = include_str!("../testdata/tech.lef");
const CELLS: &str = include_str!("../testdata/cells.lef");

/// Add statements to a valid one-row floorplan.
fn with_def(extra: &str) -> Result<Floorplan> {
    Floorplan::parse(&format!(
        "DESIGN D ; UNITS DISTANCE MICRONS 100 ; DIEAREA (0 0) (200 200) ;
         ROW r Tile 0 0 N ; {extra} END DESIGN"
    ))
}

#[test]
fn row_arrays_retain_orientation_and_pitch() -> Result<()> {
    let fp = Floorplan::parse(DEF)?;
    assert_eq!(fp.die, [-50, -25, 450, 325]);
    assert_eq!(fp.rows.len(), 4);
    for (row, (origin, orient, count, step)) in fp.rows.iter().zip([
        ([-50, 0], Orient::N, [10, 1], [50, 0]),
        ([-50, 100], Orient::Fs, [10, 1], [50, 0]),
        ([0, 200], Orient::S, [1, 1], [0, 0]),
        ([50, 200], Orient::Fn, [1, 1], [0, 0]),
    ]) {
        assert_eq!(row.site, "Tile");
        assert_eq!(row.origin, origin);
        assert_eq!(row.orient, orient);
        assert_eq!(row.count, count);
        assert_eq!(row.step, step);
    }
    Ok(())
}

#[test]
fn signal_anchors_distinguish_a_bus_bit_from_a_literal_name() -> Result<()> {
    let fp = Floorplan::parse(DEF)?;
    assert_eq!(fp.ports.len(), 4);
    assert_eq!(fp.ports["lane[1]"], [-50, 50]);
    assert_eq!(fp.ports["lane<1>"], [450, 150]);
    assert_eq!(fp.ports["top"], [150, 325]);
    assert_eq!(fp.ports["bottom"], [200, -25]);
    Ok(())
}

#[test]
fn multiple_ports_must_agree_on_one_location() -> Result<()> {
    let pin = |second: &str| {
        with_def(&format!(
            "PINS 1 ; - x + PORT + FIXED (4 5) N + PORT + FIXED {second} N ; END PINS"
        ))
    };
    assert_eq!(pin("(4 5)")?.ports["x"], [4, 5]);
    assert!(pin("(4 6)").is_err());
    assert!(with_def("PINS 1 ; - x + NET n ; END PINS").is_err());
    Ok(())
}

#[test]
fn fixed_and_cover_cells_and_hard_blockages_reserve_sites() -> Result<()> {
    let fp = Floorplan::parse(DEF)?;
    assert_eq!(fp.fixed.len(), 2);
    let cell = &fp.fixed["lock[2]"];
    assert_eq!(cell.master, "Seed");
    assert_eq!(cell.at, [0, 0]);
    assert_eq!(cell.halo, [1, 2, 3, 4]);
    let fill = &fp.fixed["fill"];
    assert_eq!(fill.master, "Gap");
    assert_eq!(fill.at, [300, 100]);
    assert_eq!(fill.orient, "FS");
    assert_eq!(fill.halo, [0; 4]);
    assert_eq!(fp.blocked, [[200, 100, 250, 200], [350, 0, 400, 100]]);
    Ok(())
}

#[test]
fn unmodeled_placement_restrictions_are_rejected() -> Result<()> {
    with_def("REGIONS 0 ; END REGIONS GROUPS 0 ; END GROUPS")?;
    for statement in [
        "REGIONS 1 ; - box (0 0) (1 1) ; END REGIONS",
        "COMPONENTS 1 ; - a Seed + PLACED (0 0) N + HALO 1 2 3 4 ; END COMPONENTS",
        "BLOCKAGES 1 ; - PLACEMENT + SOFT RECT (0 0) (1 1) ; END BLOCKAGES",
        "BLOCKAGES 1 ; - PLACEMENT + PARTIAL 50 RECT (0 0) (1 1) ; END BLOCKAGES",
    ] {
        assert!(with_def(statement).is_err(), "{statement}");
    }
    Ok(())
}

#[test]
fn def_checks_counts_and_coordinate_bounds() {
    for statement in [
        "PINS 1 ; END PINS",
        "COMPONENTS 0 ; - extra Seed ; END COMPONENTS",
        "ROW bad Tile 2147483648 0 N ;",
        "ROW bad Tile 0 0 E ;",
        "ROW bad Tile 0 0 N DO 2 BY 0 STEP 50 100 ;",
        "BLOCKAGES 1 ; - PLACEMENT RECT (8 0) (1 1) ; END BLOCKAGES",
    ] {
        assert!(with_def(statement).is_err(), "{statement}");
    }
}

/// Read the fixture floorplan with the requested cell libraries in order.
fn geometry(libraries: &[&str]) -> Result<lef::Geometry> {
    let config = PhysicalConfig {
        capacitance_ff_per_um: 0.125,
    };
    Ok(PhysicalInputs::parse(DEF, TECH, libraries, config)?.geometry)
}

#[test]
fn footprints_and_pin_points_use_def_units() -> Result<()> {
    let g = geometry(&[CELLS])?;
    assert_eq!(g.units, Some(1000));
    assert_eq!(g.grid, Some(0.5));
    let tile = &g.sites["Tile"];
    assert_eq!(tile.size, [50, 100]);
    assert_eq!(tile.symmetry, lef::Symmetry { x: true, y: true });
    let seed = &g.masters["Seed"];
    assert_eq!(seed.site.as_deref(), Some("Tile"));
    assert_eq!(seed.size, [100, 100]);
    assert_eq!(seed.symmetry, tile.symmetry);
    assert!(!seed.spacer);
    assert!(g.masters["Gap"].spacer);
    // A's bounding center falls in the gap, closer to the masked second port.
    assert_eq!(seed.pins["A"], [62.5, 31.25]);
    assert_eq!(seed.pins["Z"], [37.5, 62.5]);
    Ok(())
}

#[test]
fn implant_guards_round_up_only_fractional_distances() -> Result<()> {
    let mut g = geometry(&[CELLS])?;
    let layers = &g.masters["Seed"].implants;
    assert_eq!(layers.len(), 1);
    assert!(layers.contains("Stripe"));
    assert_eq!(g.implants["Stripe"].run, 8);
    // The larger width without ZEROPRL does not apply to clearance.
    assert_eq!(g.implants["Stripe"].clearance, 4);
    // 0.07 * 100 is just above seven in floating point.
    g.parse("LAYER I TYPE IMPLANT ; WIDTH 0.07 ; END I", 100)?;
    assert_eq!(g.implants["I"].run, 7);
    Ok(())
}

#[test]
fn lef_checks_named_endings_and_geometry() {
    for text in [
        "LAYER I TYPE IMPLANT ; END J",
        "MACRO A SIZE 1 BY 1 ; END B",
        "MACRO A PIN p END q END A",
        "MACRO A SIZE 0.015 BY 1 ; END A",
        "MACRO A PIN p PORT RECT 1 0 0 1 ; END END p END A",
    ] {
        assert!(lef::Geometry::default().parse(text, 100).is_err(), "{text}");
    }
}

#[test]
fn repeated_libraries_must_agree() -> Result<()> {
    assert_eq!(geometry(&[CELLS, CELLS])?.masters.len(), 2);
    for extra in [
        "MACRO Gap SIZE 2 BY 1 ; END Gap",
        "SITE Tile SIZE 2 BY 1 ; END Tile",
        "UNITS DATABASE MICRONS 150 ; END UNITS",
        "UNITS DATABASE MICRONS 200 ; END UNITS",
    ] {
        assert!(geometry(&[CELLS, extra]).is_err(), "{extra}");
    }
    Ok(())
}

#[test]
fn quoted_section_end_and_escaped_quote_are_not_terminators() -> Result<()> {
    let fp = with_def(
        r#"SPECIALNETS 1 ; - p + PROPERTY note "fake END SPECIALNETS ;" ; END SPECIALNETS
           ROW next Tile 0 100 FS ;"#,
    )?;
    assert_eq!(fp.rows[1].origin, [0, 100]);
    let mut text = tokens::Tokens::new(r#""ends in an escape\""#);
    assert!(text.next().is_err());
    Ok(())
}

#[test]
fn load_detects_gzip_by_content_and_validates_the_wire_model() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let floor = dir.path().join("patch.def");
    let tech = dir.path().join("tech.lef.gz");
    let cells = dir.path().join("cells.lef");
    let model = dir.path().join("model.json");
    let mut data = Vec::new();
    for part in DEF.as_bytes().chunks(DEF.len().div_ceil(2)) {
        let mut writer = GzEncoder::new(&mut data, Compression::fast());
        writer.write_all(part)?;
        writer.finish()?;
    }
    std::fs::write(&floor, data)?;
    std::fs::write(&tech, TECH)?;
    std::fs::write(&cells, CELLS)?;
    std::fs::write(&model, r#"{"capacitance_ff_per_um":0.125}"#)?;
    let load = || PhysicalInputs::load(&floor, &tech, &[&cells], &model);
    let inputs = load()?;
    assert_eq!(inputs.ff_per_um, 0.125);
    assert_eq!(inputs.fp.ports["bottom"], [200, -25]);
    assert_eq!(inputs.geometry.masters["Seed"].pins["A"], [62.5, 31.25]);

    std::fs::write(&model, r#"{"capacitance_ff_per_um":0}"#)?;
    assert!(load().is_err());
    Ok(())
}
