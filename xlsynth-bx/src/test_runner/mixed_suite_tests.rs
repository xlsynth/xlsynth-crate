// SPDX-License-Identifier: Apache-2.0

//! Exercise shared lowering and execution across pure and clocked BX tests.

use std::num::NonZeroUsize;
use std::path::Path;
use xlsynth_pir::ir_parser::parse_xls_ir_package;

use super::{
    BxTestOptions, QuickCheckOptions, TestSuite, prepare_quickcheck_proofs, run_tests_with_options,
    run_tests_with_quickcheck,
};
use crate::{ImportOptions, ResetBehavior, bx_import, check, empty_package};

const HELPERS_AND_PURE_TEST: &str = r#"
extern fn lookup(xs: u8[2], i: u8) -> u8;
fn identity(x: u8) -> u8 { x }
fn keep(x: u8) -> u8 {
    let (_, y) = (lookup([x, x], x), identity(x));
    y
}
fn forward(x: u8) -> u8 { keep(x) }
block inner(clk, x: u8) -> u8 {
    reg q: u8;
    q := forward(x);
    q
}
block outer(clk, x: u8) -> u8 { let q = inner(x); q }
#[test] fn pure() { assert_eq(keep(u8:0), u8:0); }
"#;

const NESTED_QUICKCHECK: &str = r#"
#[quickcheck] block nested(x: u8) -> bool {
    let d = x | u8:2;
    let q = outer(d);
    tick!();
    q == d
}
"#;

// Verifies: Separate lowering tracks reachable helpers with test discards.
// Catches: Missing nested calls or counting helpers in zero-trip loops.
#[test]
fn clocked_lowering_depends_on_reachable_functions_with_discards() -> Result<(), String> {
    for (clocked_test, needs_clocked_package) in [
        (
            "#[test] block disjoint() { assert_eq(identity(u8:7), u8:7); }",
            false,
        ),
        (
            "#[test] block direct() { assert_eq(keep(u8:7), u8:7); }",
            true,
        ),
        (
            "#[quickcheck] block zero_trip(x: u8) -> bool { (for (_, a) in u8:0..u8:0 { keep(a) }(x)) == x }",
            false,
        ),
        (NESTED_QUICKCHECK, true),
    ] {
        let source = format!("{HELPERS_AND_PURE_TEST}{clocked_test}");
        let options = ImportOptions::default();
        let (root, imports) = bx_import::read_for_tests(&source, &options)?;
        let mut suite = TestSuite {
            reserved: Default::default(),
            programs: Vec::new(),
            invariants: Vec::new(),
        };
        let checked = check::check_sources_with_roots(
            &root,
            imports,
            &options,
            check::CheckRoots::WithTests(&mut suite),
            |_| {},
            None,
        )?;
        assert!(checked.functions_with_test_discards.contains("keep"));
        assert_eq!(
            suite
                .pure_harnesses_for_clocked_lowering(&checked)
                .is_some(),
            needs_clocked_package,
            "{clocked_test}"
        );
    }
    Ok(())
}

#[test]
fn nested_quickcheck_and_pure_helper_share_a_marked_lookup() -> Result<(), String> {
    let source = format!(
        r#"{HELPERS_AND_PURE_TEST}{NESTED_QUICKCHECK}
#[quickcheck] fn in_range(x: bool) -> bool {{
    let index = x as u8;
    keep(index) == index
}}"#
    );
    // Only the pure tests supply an in-range index to the helper.
    let package = parse_xls_ir_package(
        r#"package mixed
fn lookup(xs: bits[8][2] id=1, i: bits[8] id=2) -> bits[8] {
    ret selected: bits[8] = array_index(xs, indices=[i], assumed_in_bounds=true, id=3)
}"#,
    )
    .map_err(|e| e.to_string())?;
    let report = run_tests_with_quickcheck(
        &source,
        Path::new("mixed.bx"),
        package.clone(),
        ResetBehavior::default(),
        &ImportOptions::default(),
        true,
        QuickCheckOptions {
            trials: NonZeroUsize::MIN,
            cross_check_vastly: true,
            ..Default::default()
        },
    )?;
    let [pure, nested, in_range] = report.tests.as_slice() else {
        panic!("expected a unit test and both QuickChecks");
    };
    assert_eq!(pure.failure, None);
    assert_eq!(nested.failure, None);
    let quickcheck = nested.quickcheck.as_ref().unwrap();
    assert_eq!(quickcheck.trials, 1);
    assert_eq!(quickcheck.four_valued.as_ref().unwrap().passed, 1);
    assert_eq!(in_range.failure, None);
    assert!(in_range.quickcheck.as_ref().unwrap().four_valued.is_none());

    // The clocked lowering omits pure harnesses. Proof preparation must
    // select the right package per property, just like concrete execution.
    let suite = prepare_quickcheck_proofs(
        &source,
        Path::new("mixed.bx"),
        package,
        ResetBehavior::default(),
        &ImportOptions::default(),
        true,
    )?;
    let names = suite
        .properties
        .into_iter()
        .map(|case| case.proof.map(|_| case.name))
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(names, ["nested", "in_range"]);
    Ok(())
}

#[test]
fn concrete_tests_check_intermediates_in_lowered_callees() -> Result<(), String> {
    let source = r#"
extern fn select_first(x: u8) -> u8;
#[test] fn skipped() {
    if false {
        let _ = select_first(u8:3);
        assert_eq(select_first(u8:3), u8:3);
        for x in [u8:4] { assert_eq(select_first(x), x); }
    }
}
#[test] fn dynamic() {
    for i in u8:0..2 {
        if i > 1 { assert_eq(select_first(i), i); }
    }
}
#[test] fn sampled() { assert_eq(select_first(u8:3), u8:3); }
#[quickcheck] block clocked(x: u8) -> bool { select_first(x) == x }
"#;
    let package = parse_xls_ir_package(
        r#"package example
fn select_first(x: bits[8] id=1) -> bits[8] {
    arr: bits[8][1] = array(x, id=2)
    i: bits[1] = literal(value=0, id=3)
    expanded: bits[8][1048576] = array_slice(arr, i, width=1048576, id=4)
    ret first: bits[8] = array_index(expanded, indices=[i], id=5)
}"#,
    )
    .map_err(|e| e.to_string())?;
    let report = run_tests_with_quickcheck(
        source,
        Path::new("example.bx"),
        package,
        ResetBehavior::default(),
        &ImportOptions::default(),
        true,
        QuickCheckOptions {
            trials: NonZeroUsize::MIN,
            ..Default::default()
        },
    )?;
    let [skipped, dynamic, sampled, clocked] = report.tests.as_slice() else {
        panic!("expected four tests");
    };
    assert_eq!(skipped.failure, None);
    // A runtime select predicates the assertion, not its data operands.
    // The safety check must reject the oversized intermediate before the
    // ordinary interpreter or JIT tries to construct it.
    let expected = "value of type bits[8][1048576] exceeds the materialization limit of 1048576";
    for test in [dynamic, sampled, clocked] {
        assert!(
            test.failure.as_deref().unwrap().contains(expected),
            "{test:?}"
        );
    }
    assert_eq!(clocked.quickcheck.as_ref().unwrap().trials, 0);
    Ok(())
}

#[test]
fn rtl_budget_applies_only_to_property_cross_checks() -> Result<(), String> {
    let source = r#"
fn plus_two(x: u8) -> u8 {
    for (_, acc) in u8:0..u8:2 { acc + u8:1 }(x)
}
#[quickcheck] block procedural(x: u8) -> bool { plus_two(x) == x + u8:2 }
#[invariant] block persistent(clk, x: u8) -> bool { plus_two(x) == x + u8:2 }
"#;
    for (cross_check_vastly, max_rtl_expansion_nodes) in [(false, 0), (true, 0), (true, 128)] {
        let report = run_tests_with_options(
            source,
            Path::new("budget.bx"),
            empty_package("budget"),
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
            BxTestOptions {
                quickcheck: QuickCheckOptions {
                    trials: NonZeroUsize::MIN,
                    cross_check_vastly,
                    ..Default::default()
                },
                invariant_cycles: NonZeroUsize::MIN,
                max_rtl_expansion_nodes,
                ..Default::default()
            },
        )?;
        assert_eq!(report.tests.len(), 2);
        for test in &report.tests {
            if cross_check_vastly && max_rtl_expansion_nodes == 0 {
                let expected = format!(
                    "expanding calls in block 'bx_test_{}' exceeds the budget of 0 additional IR nodes",
                    test.name
                );
                // The procedural runner prefixes its backend diagnostic with a
                // source location.
                let message = test.failure.as_deref().expect("RTL expansion should fail");
                assert_eq!(message.rsplit(": ").next(), Some(expected.as_str()));
            } else {
                assert_eq!(test.failure, None);
                assert_eq!(test.quickcheck.as_ref().unwrap().trials, 1);
            }
        }
    }
    Ok(())
}
