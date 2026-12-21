// SPDX-License-Identifier: Apache-2.0

//! Exercise the grid and reversible placement edits without a search pass.

use super::super::def::Orient;
use super::super::grid::{FREE, Pose};
use super::super::layout::MoveMode;
use super::*;

#[test]
fn overlapping_rows_share_capacity() -> Result<()> {
    let input = inputs(DEF, 1.)?;
    assert_eq!(input.fp.design, "m");
    assert_eq!(input.ff_per_um, 1.);
    let grid = &input.grid;
    assert_eq!(grid.bounds(), [0., 0., 800., 400.]);
    assert_eq!(grid.capacity().len(), 2);
    let restricted = inputs(&restricted_floorplan(), 0.5)?;
    assert_eq!(restricted.grid.capacity(), vec![[100., 0., 200., 200.]]);
    let cell = grid.footprint(&input.geometry.masters["BUF1"])?;
    assert!(grid.can_mirror(cell));
    assert_eq!(grid.orient(cell, 0, 1), Some(def::Orient::Fs));
    Ok(())
}

#[test]
fn grid_rejects_incompatible_rows() {
    for (from, to, message) in [
        (
            "last tile 0",
            "last tile 1",
            "incompatible ROW origins for tile",
        ),
        ("STEP 100", "STEP 150", "extends outside DIEAREA"),
        ("STEP 100", "STEP 50", "unsupported ROW step for tile"),
        ("over tall", "over missing", "unknown DEF ROW site missing"),
        (
            "last tile 0 200 FS",
            "last tile 0 0 FS",
            "ambiguous ROW orientation at 0,0",
        ),
    ] {
        let err = inputs(&DEF.replacen(from, to, 1), 1.).expect_err(message);
        assert!(err.to_string().contains(message), "{err}");
    }
    assert!(inputs(&DEF.replace("DO 8 BY 1 STEP 100 0", "DO 8 BY 1"), 1.).is_ok());
}

#[test]
fn rotated_fixed_cells_and_partial_site_blockages_round_outward() -> Result<()> {
    let def = DEF.replace(
        "END DESIGN",
        r#"
COMPONENTS 1 ;
- pad BUF1 + FIXED ( 100 0 ) W + HALO 1 0 1 0 ;
END COMPONENTS
BLOCKAGES 1 ;
- PLACEMENT RECT ( -50 210 ) ( 1 220 ) RECT ( 790 210 ) ( 810 220 ) ;
END BLOCKAGES
END DESIGN"#,
    );
    // Rotating BUF1 gives a 200 by 100 box. Its halo touches two more sites.
    let grid = inputs(&def, 1.)?.grid;
    assert_eq!(
        grid.capacity(),
        [[400., 0., 800., 200.], [100., 200., 700., 400.]]
    );
    Ok(())
}

#[test]
fn fixed_components_reject_overlapping_footprints() {
    for (first, second) in [
        // Identical footprints outside the rows are invisible to the site mask.
        ("BUF1 + FIXED ( -100 0 ) N", "BUF1 + FIXED ( -100 0 ) N"),
        // Rotating the first cell makes the intersection one DBU on each axis.
        ("BUF1 + FIXED ( 0 0 ) W", "BUF1 + COVER ( 199 99 ) N"),
        // A larger cell completely contains the rotated one.
        ("BUF4 + FIXED ( 0 0 ) N", "BUF1 + FIXED ( 0 50 ) FE"),
    ] {
        let def = DEF.replace(
            "END DESIGN",
            &format!("COMPONENTS 2 ; - a {first} ; - b {second} ; END COMPONENTS END DESIGN"),
        );
        let err = inputs(&def, 1.).unwrap_err();
        assert_eq!(err.to_string(), "fixed components a and b overlap", "{def}");
    }
}

#[test]
fn fixed_components_allow_touching_edges_and_overlapping_halos() -> Result<()> {
    // a and b touch inside a site. c touches a from above. Only the halos
    // of b and d overlap, and the blockage covers part of a.
    let def = DEF.replace(
        "END DESIGN",
        r#"
COMPONENTS 4 ;
- a BUF1 + FIXED ( 50 0 ) N ;
- b BUF1 + FIXED ( 150 0 ) N + HALO 0 0 75 0 ;
- c BUF1 + FIXED ( 50 200 ) FS ;
- d BUF1 + COVER ( 350 0 ) N + HALO 75 0 0 0 ;
END COMPONENTS
BLOCKAGES 1 ;
- PLACEMENT RECT ( 50 0 ) ( 100 100 ) ;
END BLOCKAGES
END DESIGN"#,
    );
    assert_eq!(
        inputs(&def, 1.)?.grid.capacity(),
        [[500., 0., 800., 200.], [200., 200., 800., 400.]]
    );
    Ok(())
}

#[test]
fn grid_rejects_out_of_range_origins_without_overflow() -> Result<()> {
    let input = inputs(DEF, 1.)?;
    let cell = input.grid.footprint(&input.geometry.masters["BUF1"])?;
    assert_eq!(input.grid.orient(cell, usize::MAX, 0), None);
    assert_eq!(input.grid.orient(cell, 0, usize::MAX), None);
    Ok(())
}

/// Place two unit cells of different implant classes in each of two rows.
fn two_rows(min_run: usize) -> Result<Placement> {
    layout_with_rows(min_run, 2, ["A.B", "A.B"])
}

/// A and B denote unit cells of different classes. Dots are empty sites.
fn layout_with_rows(min_run: usize, clearance: usize, rows: [&str; 2]) -> Result<Placement> {
    let mut input = inputs(DEF, 1.)?;
    let grid = input.grid;
    let mut shapes = Vec::new();
    for (class, name) in ["BUF1", "BUF2"].into_iter().enumerate() {
        let geometry = input.geometry.masters.remove(name).expect("test master");
        shapes.push(Some(Shape {
            name: name.into(),
            footprint: Some(grid.footprint(&geometry)?),
            geometry,
            class,
            min_run,
            clearance,
        }));
    }
    let mut poses = Vec::new();
    for (y, row) in rows.iter().enumerate() {
        let orient = if y == 0 { Orient::N } else { Orient::Fs };
        for (x, site) in row.char_indices() {
            let cell = match site {
                'A' => 0,
                'B' => 1,
                '.' => continue,
                _ => panic!("unexpected site {site}"),
            };
            poses.push(Pose { x, y, orient, cell });
        }
    }
    let instances = (0..poses.len())
        .map(|i| Instance {
            name: format!("i{i}"),
            fixed: None,
        })
        .collect();
    let moves: Vec<_> = poses.iter().copied().enumerate().collect();
    let layout = Layout::new(&grid, poses);
    let mut design = Placement {
        units: input.fp.units,
        ff_per_um: input.ff_per_um,
        unit_ff: 1.,
        port_bits: 0,
        wires: Vec::new(),
        wire_caps: Vec::new(),

        grid,
        shapes,
        instances,
        layout,
    };
    design
        .attempt(&moves, MoveMode::Initial)
        .expect("valid initial placement");
    design.check_layout()?;
    Ok(design)
}

#[test]
fn check_supplied_poses_and_undo_failed_edits() -> Result<()> {
    let mut design = two_rows(1)?;
    let before = design.layout.clone();
    let first = before.poses[0];
    let second = before.poses[1];
    assert!(design.attempt(&[(1, first)], MoveMode::Relocate).is_none());
    assert_eq!(design.layout, before);
    design.layout.poses[1] = first;
    assert!(design.check_layout().is_err());
    design.layout.poses[1] = Pose {
        orient: Orient::Fs,
        ..second
    };
    assert!(design.check_layout().is_err());
    design.layout.poses[1] = second;
    design.layout.owner[0] = FREE;
    assert!(design.check_layout().is_err());
    Ok(())
}

#[test]
fn duplicate_instance_in_group_cannot_leave_a_second_footprint() -> Result<()> {
    let mut design = two_rows(1)?;
    let before = design.layout.clone();
    let p = before.poses[1];
    let moves = [(1, Pose { x: 3, ..p }), (1, Pose { x: 4, ..p })];
    assert!(design.attempt(&moves, MoveMode::Relocate).is_none());
    assert_eq!(design.layout, before);
    Ok(())
}

#[test]
fn fixed_instance_is_rejected_before_looking_up_a_movable_footprint() -> Result<()> {
    let mut design = two_rows(1)?;
    let mut p = design.layout.poses[0];
    design.instances[0].fixed = Some([0, 0]);
    // A fixed master need not have a compatible placement site.
    design.shapes[0].as_mut().expect("test shape").footprint = None;
    p.x = 1;
    let before = design.layout.clone();
    assert!(design.attempt(&[(0, p)], MoveMode::Relocate).is_none());
    assert_eq!(design.layout, before);
    Ok(())
}

#[test]
fn swaps_and_partial_placement_failures_restore_occupancy() -> Result<()> {
    let mut design = two_rows(1)?;
    let before = design.layout.clone();
    let a = before.poses[0];
    let b = before.poses[1];
    let swap = [(0, Pose { x: b.x, ..a }), (1, Pose { x: a.x, ..b })];
    let undo = design
        .attempt(&swap, MoveMode::Relocate)
        .expect("simultaneous swap");
    design.check_layout()?;
    design.restore(undo);
    assert_eq!(design.layout, before);
    let overlap = [swap[0], (1, b)];
    assert!(design.attempt(&overlap, MoveMode::Relocate).is_none());
    assert_eq!(design.layout, before);
    Ok(())
}

#[test]
fn adjacent_rows_can_shift_their_boundaries_together() -> Result<()> {
    let mut design = two_rows(1)?;
    let before = design.layout.clone();
    let to_one = |i: usize| {
        let mut pose = before.poses[i];
        pose.x = 1;
        (i, pose)
    };
    // Both rows change from A.B to .AB. Their splits move from 1 to 2.
    let aligned = [to_one(0), to_one(2)];
    let undo = design
        .attempt(&aligned, MoveMode::Relocate)
        .expect("the new splits align");
    design.check_layout()?;
    design.restore(undo);
    assert_eq!(design.layout, before);

    // AB and .AB force different splits only one site apart.
    let conflicting = [to_one(1), to_one(2)];
    assert!(design.attempt(&conflicting, MoveMode::Relocate).is_none());
    assert_eq!(design.layout, before);
    Ok(())
}

#[test]
fn moving_between_rows_can_remove_a_neighboring_boundary() -> Result<()> {
    let mut design = layout_with_rows(1, 2, ["A.B", "BA"])?;
    // Moving A down leaves only B above, so AAB can split at 2 below.
    let dest = Pose {
        x: 1,
        ..design.layout.poses[0]
    };
    design
        .attempt(&[(3, dest)], MoveMode::Relocate)
        .expect("the vacated row has no boundary");
    design.check_layout()
}

#[test]
fn both_rows_can_need_later_splits() -> Result<()> {
    // The split at 2 forces B.A to split there as well. This pushes
    // the remaining split in .AB.A from 3 to 4.
    layout_with_rows(1, 2, [".AB.A", "B.A"])?;
    layout_with_rows(1, 2, ["B.A", ".AB.A"])?;
    // With clearance 3, neither row can keep its earliest splits at 1
    // and 3. Both rows can use 1 and 4, with no initially forced split.
    layout_with_rows(1, 3, ["A.B.A", "A.B.A"])?;
    Ok(())
}

#[test]
fn valid_saved_split_survives_when_an_earlier_split_becomes_available() -> Result<()> {
    let mut design = two_rows(1)?;
    let a = design.layout.poses[2];
    let b = design.layout.poses[3];
    // The split at 1 on the first row forces the second row to split at 3.
    let before = design.layout.clone();
    assert!(
        design
            .attempt(&[(2, Pose { x: 1, ..a })], MoveMode::Relocate)
            .is_none()
    );
    assert_eq!(design.layout, before);
    let shift = [(2, Pose { x: 1, ..a }), (3, Pose { x: 3, ..b })];
    design
        .attempt(&shift, MoveMode::Relocate)
        .expect("legal shift");
    // Removing the first split makes 2 possible. The saved 3 remains legal.
    let same = Pose {
        cell: 0,
        ..design.layout.poses[1]
    };
    design
        .attempt(&[(1, same)], MoveMode::Relocate)
        .expect("merged run");
    design.check_layout()
}

#[test]
fn spacing_failure_restores_boundaries_of_previously_checked_rows() -> Result<()> {
    let mut design = two_rows(2)?;
    let before = design.layout.clone();
    let merge = Pose {
        cell: 0,
        ..before.poses[1]
    };
    let too_close = Pose {
        x: 1,
        ..before.poses[3]
    };
    assert!(
        design
            .attempt(&[(1, merge), (3, too_close)], MoveMode::Relocate)
            .is_none()
    );
    assert_eq!(design.layout, before);
    design.check_layout()
}

#[test]
fn initial_collision_restores_unoccupied_sites() -> Result<()> {
    let mut design = two_rows(1)?;
    let p = design.layout.poses[0];
    design.layout = Layout::new(&design.grid, design.layout.poses.clone());
    let before = design.layout.clone();
    assert!(
        design
            .attempt(&[(0, p), (1, p)], MoveMode::Initial)
            .is_none()
    );
    assert_eq!(design.layout, before);
    Ok(())
}

#[test]
fn spacer_width_limits_gaps_at_both_edges_and_between_cells() -> Result<()> {
    let mut input = inputs(DEF, 1.)?;
    input
        .geometry
        .masters
        .get_mut("BUF4")
        .expect("test spacer")
        .spacer = true;
    let grid = Grid::new(&input.fp, &input.geometry)?;
    assert_eq!(grid.min_gap, 2);
    let mut design = two_rows(1)?;
    design.grid = grid;
    let poses = design.layout.poses.clone();
    design.layout = Layout::new(&design.grid, poses.clone());
    let before = design.layout.clone();
    for (left, right) in [(1, 4), (0, 2), (0, 6)] {
        let moves = [
            (
                0,
                Pose {
                    x: left,
                    ..poses[0]
                },
            ),
            (
                1,
                Pose {
                    x: right,
                    ..poses[1]
                },
            ),
        ];
        assert!(design.attempt(&moves, MoveMode::Initial).is_none());
        assert_eq!(design.layout, before);
    }
    design
        .attempt(
            &[(0, poses[0]), (1, Pose { x: 3, ..poses[1] })],
            MoveMode::Initial,
        )
        .expect("two free sites");
    Ok(())
}
