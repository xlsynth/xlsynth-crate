// SPDX-License-Identifier: Apache-2.0

use super::*;

/// Choose the initial sites explicitly so the tests isolate the local sweep.
fn at_targets(gv: &str, physical: PhysicalInputs, targets: &[Point]) -> Result<Placement> {
    let (_, lib) = fixture()?;
    let parsed = read_gv_from_str(gv)?;
    let mut design = binding::bind_netlist(
        &parsed.modules[0],
        &parsed.nets,
        &parsed.interner,
        &lib,
        physical,
    )?;
    design.legalize(targets)?;
    design.refresh_all()?;
    design.verify()?;
    Ok(design)
}

const BUFFER: &str = "module m(input a, output y); BUF1 l(.A(a), .Y(y)); endmodule";

#[test]
fn a_later_translation_beats_the_first_improving_mirror() -> Result<()> {
    let def = DEF
        .replace("( -100 100 )", "( -100 0 )")
        .replace("( 900 300 )", "( -100 100 )");
    let mut design = at_targets(BUFFER, inputs(&def, 0.5)?, &[[350., 100.]])?;
    let before = design.layout.clone();
    let caps = design.wire_caps.clone();

    // Moving left shortens the two nets from 990 to 790 database units.
    // Mirroring in place would also improve them, but only to 970.
    let edits = design.refinement()?;
    assert_eq!(edits.len(), 1);
    assert_eq!(
        design.layout.poses[0],
        Pose {
            x: 2,
            ..before.poses[0]
        }
    );
    assert!((design.report().tree_length_um - 4.4).abs() < 1e-9);
    design.verify()?;
    for edit in edits.into_iter().rev() {
        design.rollback(edit);
    }
    assert_eq!(design.layout, before);
    assert_eq!(design.wire_caps, caps);
    design.verify()
}

#[test]
fn equal_length_in_database_units_keeps_the_original_site() -> Result<()> {
    let def = DEF
        .replace("( -100 100 )", "( 0 35 )")
        .replace("( 900 300 )", "( 700 138 )");
    let mut design = at_targets(BUFFER, inputs(&def, 0.5)?, &[[350., 100.]])?;
    // Moving left changes 325 + 322 to 225 + 422. Converting each net to
    // microns first can make the second sum appear slightly smaller.
    assert!(design.refinement()?.is_empty());
    assert_eq!(design.layout.poses[0].x, 3);
    assert!((design.report().tree_length_um - 3.22).abs() < 1e-9);
    design.verify()
}

#[test]
fn fractional_pin_offsets_do_not_break_a_tie() -> Result<()> {
    let def = DEF
        .replace("( -100 100 )", "( 400 30 )")
        .replace("( 900 300 )", "( 700 150 )");
    // Put A at x = 20.2 database units within the buffer. Both neighbors
    // have the same total length of 230.2 as the original site.
    let tech = TECH.replace("MANUFACTURINGGRID 0.01", "MANUFACTURINGGRID 0.001");
    let lef = cells().replace("RECT 0 0.2 0.2 0.4", "RECT 0 0.2 0.204 0.4");
    let physical = PhysicalInputs::parse(&def, &tech, &[&lef], wire_config(0.5))?;
    let mut design = at_targets(BUFFER, physical, &[[550., 100.]])?;
    assert!(design.refinement()?.is_empty());
    assert_eq!(design.layout.poses[0].x, 5);
    assert!((design.report().tree_length_um - 1.1).abs() < 1e-9);
    design.verify()
}

#[test]
fn reversed_ports_favor_two_mirrors_and_shared_wire_rollback() -> Result<()> {
    let def = DEF
        .replace("( -100 100 )", "( 900 100 )")
        .replace("( 900 300 )", "( -100 300 )");
    let mut design = at_targets(GV, inputs(&def, 0.5)?, &[[550., 100.], [250., 300.]])?;
    let before = design.layout.clone();
    let caps = design.wire_caps.clone();
    assert!((design.report().tree_length_um - 10.3).abs() < 1e-9);
    assert!((design.report().wire_capacitance_ff - 5.15).abs() < 1e-9);

    let edits = design.refinement()?;
    assert_eq!(edits.len(), 2);
    for (old, new) in before.poses.iter().zip(&design.layout.poses) {
        assert_eq!(
            *new,
            Pose {
                orient: old.orient.mirrored(),
                ..*old
            }
        );
    }
    design.verify()?;
    // Only the cell-driven nets n and y contribute to the report.
    assert!((design.report().tree_length_um - 8.1).abs() < 1e-9);
    assert!((design.report().wire_capacitance_ff - 4.05).abs() < 1e-9);

    let (parsed, lib) = fixture()?;
    let placed = place(&parsed, &lib, inputs(&def, 0.5)?)?;
    assert_eq!(placed.report().refinement_moves, 2);
    assert_eq!(placed.layout, design.layout);
    assert_eq!(placed.wire_caps, design.wire_caps);

    // Undo the shared net in reverse order.
    for edit in edits.into_iter().rev() {
        design.rollback(edit);
    }
    assert_eq!(design.layout, before);
    assert_eq!(design.wire_caps, caps);
    design.verify()
}

#[test]
fn a_load_error_on_the_second_mirror_undoes_the_whole_sweep() -> Result<()> {
    let def = DEF
        .replace("( -100 100 )", "( 900 30 )")
        .replace("( 900 300 )", "( 270 500 )");
    // The first mirror shortens the internal net. The second shortens it
    // again but increases y from 3.7 to 4.1 microns. Force an overflow
    // only on wires longer than four microns.
    let physical = inputs(&def, f64::MAX / 4.)?;
    let mut design = at_targets(GV, physical, &[[450., 100.], [250., 100.]])?;
    let before = design.layout.clone();
    let caps = design.wire_caps.clone();
    let err = design.refinement().unwrap_err();
    assert!(err.to_string().contains("wire capacitance overflows on y"));
    assert_eq!(design.layout, before);
    assert_eq!(design.wire_caps, caps);
    design.verify()
}
