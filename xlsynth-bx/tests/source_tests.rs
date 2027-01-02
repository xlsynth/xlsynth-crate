// SPDX-License-Identifier: Apache-2.0

//! Exercise BX test bodies from source through execution and failure reporting.

mod support;

use std::{error::Error, fs, num::NonZeroUsize, path::Path};
use support::search_paths;

use tempfile::tempdir;

use xlsynth::dslx::{ImportData, parse_and_typecheck};
use xlsynth_bx::{
    BlockBackend, BxTestOptions, BxTestReport, ImportOptions, QuickCheckOptions, ResetBehavior,
    compile, empty_package, parse_module, prepare_quickcheck_proofs, run_test_file, run_tests,
    run_tests_with_options,
};
use xlsynth_pir::IrValue;
use xlsynth_pir::ir_parser::parse_xls_ir_package;

/// Run a self-contained source file with the default synchronous clock domain.
fn run(source: &str) -> Result<BxTestReport, String> {
    run_tests(
        source,
        Path::new("suite.bx"),
        empty_package("suite"),
        ResetBehavior::default(),
        &ImportOptions::default(),
        true,
    )
}

#[test]
fn test_file_runs_only_root_cases_with_supplied_options() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let library = tempdir()?;
    fs::write(library.path().join("choice.x"), "pub const VALUE = true;")?;
    fs::write(dir.path().join("choice.x"), "pub const VALUE = false;")?;
    fs::write(
        dir.path().join("sibling.bx"),
        r#"pub fn echo(x: bool) -> bool { x }
#[test] fn imported() { assert_eq(true, false); }"#,
    )?;
    let path = dir.path().join("my-suite.bx");
    fs::write(
        &path,
        r#"use choice;
use sibling::echo;
#[test] block paths() { assert_eq(echo(choice::VALUE), true); }
#[quickcheck] fn identity(x: bool) -> bool { echo(x) == x }
#[invariant] block holds(clk, x: bool) -> bool { echo(x) == x }"#,
    )?;
    let options = BxTestOptions {
        quickcheck: QuickCheckOptions {
            trials: NonZeroUsize::new(3).unwrap(),
            seed: 42,
            ..Default::default()
        },
        ..Default::default()
    };
    let run = run_test_file(&path, &search_paths(&[library.path()]), options)?;
    run.require_all_passed()?;
    let names: Vec<_> = run.tests.iter().map(|case| case.name.as_str()).collect();
    assert_eq!(names, ["paths", "identity", "holds"]);
    assert!(run.invariant_names.contains("holds"));
    for case in &run.tests[1..] {
        let qc = case.quickcheck.as_ref().unwrap();
        assert_eq!((qc.seed, qc.trials), (42, 3));
    }
    Ok(())
}

#[test]
fn test_file_distinguishes_file_errors_from_empty_runs() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let path = dir.path().join("empty.bx");
    let run = || run_test_file(&path, &ImportOptions::default(), BxTestOptions::default());
    let error = run().unwrap_err();
    assert!(error.contains(&path.display().to_string()), "{error}");
    fs::write(&path, "pub block echo(x: bool) -> bool { x }")?;
    let error = run().unwrap_err();
    assert!(error.ends_with("BX warnings treated as errors"), "{error}");
    fs::write(&path, "pub fn echo(x: bool) -> bool { x }")?;
    assert_eq!(run()?.require_all_passed(), Err("no BX tests found".into()));
    Ok(())
}

#[test]
fn test_file_reports_all_failures_in_source_order() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let path = dir.path().join("failures.bx");
    fs::write(
        &path,
        r#"#[test] fn z() { assert!(false, "first"); }
#[test] fn pass() { assert_eq(true, true); }
#[test] block a() { tick!(); assert!(false, "last"); }"#,
    )?;
    let run = run_test_file(&path, &ImportOptions::default(), BxTestOptions::default())?;
    assert_eq!(
        run.require_all_passed().unwrap_err(),
        format!(
            r#"z: {0}:1:18: test 'z': assertion failed: first
a: {0}:3:30: test 'a' at tick 1: assertion failed: last"#,
            path.display()
        )
    );
    Ok(())
}

#[test]
fn quickcheck_keeps_unnamed_function_arguments_positional() -> Result<(), String> {
    let report = run("#[quickcheck] fn p(_: u8, x: bool, _: u16) -> bool { x || !x }")?;
    assert_eq!(report.tests[0].failure, None);
    Ok(())
}

#[test]
fn quickcheck_signature_precedes_shadowing_body_lets() -> Result<(), String> {
    let report = run(r#"
const N = u32:4;
#[quickcheck] block property(x: uN[N]) -> bool {
    let N = x;
    N == x
}
"#)?;
    assert_eq!(report.tests[0].failure, None);
    Ok(())
}

#[test]
fn clocked_const_guards_see_forward_helpers_that_shadow_builtins() -> Result<(), String> {
    let source = r#"
#[test] block clocked() {
    let n = u32:3;
    let y = const if array_size(n) == 3 { true } else { false };
    assert_eq(y, true);
}
fn array_size(n: u32) -> u32 { n }
"#;
    assert_eq!(
        run(source).unwrap_err(),
        "suite.bx: test 'clocked': compile-time expression captures let binding 'n'; use a const binding or #[allow(local_let_as_const)]"
    );
    let report = run(&format!("#[allow(local_let_as_const)]{source}"))?;
    assert_eq!(report.tests[0].failure, None);
    Ok(())
}

#[test]
fn source_test_assertions_accept_trailing_commas() -> Result<(), String> {
    let report = run(r#"
#[test] fn pure() {
    assert_eq(
        u8:2 + u8:3,
        u8:5,
    );
    assert!(true, "pure",)
}
#[test] block clocked() {
    tick!();
    assert_eq(true, true,);
    assert!(true, "clocked",);
}
"#)?;
    assert_eq!(report.tests.len(), 2);
    for test in &report.tests {
        assert_eq!(test.failure, None, "{}", test.name);
    }
    Ok(())
}

#[test]
fn one_edge_advances_all_children_and_procedural_lets_take_snapshots() -> Result<(), String> {
    let source = r#"
struct Sample { data: u8, valid: bool }
block delay<T>(clk, x: T) -> T {
    reg q: T = zero!<T>();
    q := x;
    q
}
#[test] block pipeline() {
    reg x: u8;
    let first = delay(x);
    let second = delay(first);
    tick!(rst: true);
    for i in u8:1..=u8:4 {
        x := i;
        let before = first;
        let Sample { data: saved, valid } = Sample { data: first, valid: true };
        assert_eq(before, i - u8:1);
        tick!();
        assert_eq(valid, true);
        assert_eq(saved, before);
        assert_eq(second, before);
        assert_eq(first, i);
    }
    tick!(rst: true);
    assert_eq(first, u8:0);
    assert_eq(second, u8:0);
}"#;
    let report = run(source)?;
    assert_eq!(report.tests.len(), 1);
    assert_eq!(report.tests[0].failure, None);
    let hardware = compile(source, empty_package("hardware"), ResetBehavior::default())?;
    // The only synthesizable declaration is generic and the test is its only
    // caller.
    assert!(hardware.members.is_empty());
    Ok(())
}

#[test]
fn unrolled_product_and_maps_specialize_clocked_cells_like_nested_ranges()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let cells = r#"
use grid;

block cell<R: u32, C: u32>(clk, value: u8, enable: bool) -> u8 {
    reg q: u8 = u8:0;
    if enable { q := value + ((R * u32:10 + C) as u8); }
    q
}
pub block mapped(clk, data: u8[3][2], enable: bool[3][2]) -> u8[3][2] {
    unroll_for! ((r, c), acc) in grid::product<2, 3>() {
        let lane = cell<r, c>(data[r][c], enable[r][c]);
        update(acc, (r, c), lane)
    }(zero!<u8[3][2]>())
}
pub block nested(clk, data: u8[3][2], enable: bool[3][2]) -> u8[3][2] {
    unroll_for! (r, rows) in u32:0..u32:2 {
        unroll_for! (c, acc) in u32:0..u32:3 {
            let lane = cell<r, c>(data[r][c], enable[r][c]);
            update(acc, (r, c), lane)
        }(rows)
    }(zero!<u8[3][2]>())
}
pub block flat_map(clk, data: u8[3][2], enable: bool[3][2]) -> u8[6] {
    unroll_map! (r, c) in grid::product<2, 3>() {
        cell<r, c>(data[r][c], enable[r][c])
    }
}
pub block nested_map(clk, data: u8[3][2], enable: bool[3][2]) -> u8[3][2] {
    unroll_map! r in u32:0..u32:2 {
        unroll_map! c in u32:0..u32:3 {
            let lane = cell<r, c>(data[r][c], enable[r][c]);
            lane
        }
    }
}"#;
    let source = r#"
use cells;
#[test] block lanes() {
    reg data: u8[3][2];
    reg enable: bool[3][2];
    let flat = cells::mapped(data, enable);
    let nested = cells::nested(data, enable);
    let collected = cells::flat_map(data, enable);
    let matrix = cells::nested_map(data, enable);
    tick!(rst: true);
    assert_eq(flat, nested);
    assert_eq(matrix, nested);
    assert_eq(collected, flat[0] ++ flat[1]);
    data := [[u8:1, u8:2, u8:3], [u8:4, u8:5, u8:6]];
    enable := [[true, false, true], [false, true, false]];
    tick!();
    assert_eq(flat, nested);
    assert_eq(matrix, nested);
    assert_eq(collected, flat[0] ++ flat[1]);
    assert_eq(flat, [[u8:1, u8:0, u8:5], [u8:0, u8:16, u8:0]]);
    data := zero!<u8[3][2]>();
    enable := [[false, true, false], [true, false, true]];
    tick!();
    assert_eq(flat, nested);
    assert_eq(matrix, nested);
    assert_eq(collected, flat[0] ++ flat[1]);
    assert_eq(flat, [[u8:1, u8:1, u8:5], [u8:10, u8:16, u8:12]]);
}"#;
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    for mapped in [
        cells.to_owned(),
        cells.replace(
            "unroll_for! ((r, c), acc) in grid::product<2, 3>()",
            "let coordinates = grid::product<2, 3>(); unroll_for! ((r, c), acc) in coordinates",
        ),
    ] {
        fs::write(dir.path().join("cells.bx"), mapped)?;
        let report = run_tests(
            source,
            &dir.path().join("test_grid.bx"),
            empty_package("grid_test"),
            ResetBehavior::default(),
            &search_paths(&[dir.path(), &examples]),
            true,
        )?;
        assert_eq!(report.tests.len(), 1);
        assert_eq!(report.tests[0].failure, None);
    }
    Ok(())
}

#[test]
fn a_constant_array_factory_can_use_counted_for_inside_a_clocked_fold() -> Result<(), String> {
    let source = r#"
fn offsets<N: u32>() -> u8[N] {
    for (i, xs) in u32:0..N { update(xs, i, (i as u8) + u8:1) }(zero!<u8[N]>())
}
block fold(clk, x: u8) -> u8 {
    reg q: u8 = 0;
    q := for (n, acc) in offsets<3>() { acc * u8:2 + n }(x);
    q
}
#[test] block trial() {
    reg x: u8;
    let folded = fold(x);
    x := u8:2;
    tick!();
    assert_eq(folded, u8:27);
}
"#;
    let structural_fold = source.replace("q := for", "q := unroll_for!");
    for design in [source, &structural_fold] {
        let report = run(design)?;
        assert_eq!(report.tests.len(), 1);
        assert_eq!(report.tests[0].failure, None);
    }
    Ok(())
}

#[test]
fn pure_tests_run_scoped_table_loops_and_report_the_executed_assertion() -> Result<(), String> {
    let source = r#"fn bx_test_pure(x: u4) -> u4 { x + u4:1 }
#[test] fn pure() {
    for (a, b) in [(u4:2, u4:3), (u4:15, u4:0)] {
        let inc = bx_test_pure(a);
        if b == u4:0 { assert_eq(inc, u4:0); }
        else { assert_eq(inc, b); }
    }
    for i in u8:4..u8:4 { assert!(false, "empty_range"); }
}
#[test] fn scoped_failure() {
    let x = u8:1;
    if false { assert!(false, "skipped"); }
    if true { let x = u8:2; assert_eq(x, u8:2); }
    assert!(x == u8:3, "outer_binding")
}"#;
    let report = run(source)?;
    assert_eq!(report.tests.len(), 2);
    assert_eq!(report.tests[0].failure, None);
    assert_eq!(
        report.tests[1].failure.as_deref(),
        Some("suite.bx:14:5: test 'scoped_failure': assertion failed: outer_binding")
    );
    Ok(())
}

#[test]
fn unit_tests_use_function_scope_and_whole_body_inference() -> Result<(), String> {
    let report = run(r#"#[test] fn inferred() {
    type Word = u8;
    const N = u8:3;
    let initial = zero!();
    let sum = for (i, a) in u8:0..N {
        assert_eq(a, i);
        a + 1
    }(initial);
    assert_eq(sum, Word:3);
    let counted = for (i, a) in u8:0..N { assert_eq(i, a); a + 1 }(0);
    assert_eq(counted, u8:3);
    { let x = sum + 1; assert_eq(x, Word:4); () }
}"#)?;
    assert_eq!(report.tests[0].failure, None);
    Ok(())
}

#[test]
fn test_folds_can_return_aggregates_or_discard_their_result() -> Result<(), String> {
    let source = r#"#[test] fn folds() {
    let pair = for (x, (sum, seen)) in [u8:1, u8:2, u8:3] {
        assert!(sum < 6, "partial_sum");
        (sum + x, seen || x == 2)
    }((u8:0, false));
    assert_eq(pair, (u8:6, true));
    assert_eq(for (i, acc): (u8, u16) in 0..4 {
        assert!(i < 4, "sum_index");
        acc + (i as u16)
    }(0), u16:6);
    assert_eq(for (_, acc) in u8:2..2 { assert!(false, "empty_range"); acc }(u8:7), u8:7);
    let xs = for (i, acc) in 0..2 {
        assert_eq(if i == 0 {
            assert_eq(i, 0);
            (0, 1)
        } else {
            assert_eq(i, 1);
            (0, 1)
        }, (u8:0, u8:1));
        update(acc, i, i as u8)
    }(u8[2]:[0, 0]);
    assert_eq(xs, [u8:0, u8:1]);
    let ys = map(xs, |x| {
        for (i, acc) in u8:0..2 { assert_eq(acc, x + i); acc + 1 }(x)
    });
    assert_eq(ys, [u8:2, u8:3]);
    let _ = for (i, ()) in 0..4 { assert!(i < 4, "unit_index"); }(());
    for (i, acc) in u8:0..3 { assert_eq(acc, i); acc + 1 }(u8:0);
    for (i, _): (u8, ()) in 0..3 {
        assert_eq(i + i, i * 2);
        i + 1;
    }(())
}"#;
    let report = run(source)?;
    assert_eq!(report.tests[0].failure, None);
    Ok(())
}

#[test]
fn test_folds_report_the_first_reached_failure_with_its_operands() -> Result<(), String> {
    let source = r#"#[test] fn discarded() {
    for (i, acc) in u8:0..5 {
        assert!(i < 3, "later_failure");
        assert_eq(acc, 1);
        acc + 1
    }(u8:1);
}
#[test] fn nested() {
    let limit = u8:2;
    let sum = for (i, total) in u8:0..2 {
        for (j, acc) in u8:0..3 {
            if j == 2 {
                assert!(acc < limit, "limit_reached");
            } else {
                assert!(j < 2, "unselected");
            };
            acc + i
        }(total)
    }(u8:0);
    assert_eq(sum, 3);
}"#;
    let report = run(source)?;
    assert_eq!(report.tests.len(), 2);
    assert_eq!(
        report.tests[0].failure.as_deref(),
        Some(
            "suite.bx:4:9: test 'discarded': assert_eq failed: actual bits[8]:2, expected bits[8]:1"
        )
    );
    assert_eq!(
        report.tests[1].failure.as_deref(),
        Some("suite.bx:13:17: test 'nested': assertion failed: limit_reached")
    );
    Ok(())
}

#[test]
fn folding_a_result_does_not_erase_an_inner_assertion() -> Result<(), String> {
    let source = r#"#[test] fn folded() {
    let _ = unroll_for! (_, a) in u8:0..1 {
        for (_, x) in u8:0..1 { assert!(false, "inner"); x }(a)
    }(u8:0);
}
#[test] fn empty() {
    for (_, a) in (for (_, xs) in u8:0..1 { assert!(false, "iterable"); xs }(u8[0]:[])) {
        a
    }(());
}"#;
    let report = run(source)?;
    assert_eq!(
        report.tests[0].failure.as_deref(),
        Some("suite.bx:3:33: test 'folded': assertion failed: inner")
    );
    assert_eq!(
        report.tests[1].failure.as_deref(),
        Some("suite.bx:7:45: test 'empty': assertion failed: iterable")
    );
    Ok(())
}

#[test]
fn function_assertion_labels_match_dslx() {
    for (body, valid) in [
        (r#"assert!(true, "check_1");"#, true),
        (r#"assert!(true, ("_ok"),);"#, true),
        (r#"assert!(true, "a"); assert!(true, "A");"#, true),
        (r#"assert!(true, "logic");"#, true),
        ("assert!(true);", false),
        (r#"assert!(true, "");"#, false),
        (r#"assert!(true, "0bad");"#, false),
        (r#"assert!(true, "a$b");"#, false),
        (r#"assert!(true, "two\x20words");"#, false),
        (r#"assert!(true, "a", "b");"#, false),
        (
            r#"if true { assert!(true, "ok"); } else { assert!(false, "o\x6b"); }"#,
            false,
        ),
    ] {
        let source = format!("#[test] fn example() {{ {body} }}");
        let dslx = parse_and_typecheck(&source, "labels.x", "labels", &mut ImportData::default());
        assert_eq!(dslx.is_ok(), valid, "DSLX: {source}");
        assert_eq!(parse_module(&source).is_ok(), valid, "BX: {source}");
    }
}

#[test]
fn helper_assertions_follow_the_selected_path_and_argument_order() -> Result<(), String> {
    let report = run(r#"fn check(x: u8) -> u8 {
    assert_eq(x, 0);
    x
}
fn require_zero(x: u8) {
    assert!(x == 0, "expected_zero");
}
fn apply<F: fn(u8) -> u8>(x: u8) -> u8 { F(x) }
fn select(enable: bool, x: u8) -> u8 {
    if enable { require_zero(x); }
    match (enable, x) {
        (false, _) => u8:0,
        (_, value) => apply<check>(value),
    }
}
#[test] fn inactive() { assert_eq(select(false, 2), 0); }
#[test] fn active() { select(true, 2); }
#[test] fn nested() { require_zero(apply<check>(3)); }
#[test] fn arguments() { assert_eq(check(4), check(5)); }
#[test] fn selector() {
    let _ = if check(6) == 0 { check(7) } else { check(8) };
}"#)?;
    let failures: Vec<_> = report.tests.iter().map(|t| t.failure.as_deref()).collect();
    assert_eq!(
        failures,
        [
            None,
            Some("suite.bx:6:5: test 'active': assertion failed: expected_zero"),
            Some(
                "suite.bx:2:5: test 'nested': assert_eq failed: actual bits[8]:3, expected bits[8]:0"
            ),
            Some(
                "suite.bx:2:5: test 'arguments': assert_eq failed: actual bits[8]:4, expected bits[8]:0"
            ),
            Some(
                "suite.bx:2:5: test 'selector': assert_eq failed: actual bits[8]:6, expected bits[8]:0"
            ),
        ]
    );
    Ok(())
}

#[test]
fn discarded_helper_calls_in_maps_folds_and_unrolls_keep_the_first_failure() -> Result<(), String> {
    let report = run(r#"fn check(x: u8) -> u8 {
    assert_eq(x, 0);
    x
}
fn step(sum: u8, x: u8) -> u8 { sum + check(x) }
fn table(xs: u8[3]) { for x in xs { check(x); } }
fn mapped(enable: bool, xs: u8[3]) {
    if enable { let _ = map(xs, check); }
}
#[test] fn skipped() {
    mapped(false, [u8:1, 2, 3]);
    for (_, a) in u8:0..0 { check(1); a }(());
}
#[test] fn named() { mapped(true, [u8:0, 2, 3]); }
#[test] fn lambda() { let _ = map([u8:0, 3, 4], |x| check(x)); }
#[test] fn folded() { let _ = rfold([u8:3, 4, 0], u8:0, step); }
#[test] fn looped() { table([u8:0, 5, 6]); }
#[test] fn unrolled() {
    let _ = unroll_for! (i, a) in u8:0..2 {
        { check(i); check(i + 6); a }
    }(());
}"#)?;
    assert_eq!(report.tests.len(), 6);
    assert_eq!(report.tests[0].failure, None);
    for (test, actual) in report.tests[1..].iter().zip(2..=6) {
        assert_eq!(
            test.failure,
            Some(format!(
                "suite.bx:2:5: test '{}': assert_eq failed: actual bits[8]:{actual}, expected bits[8]:0",
                test.name
            ))
        );
    }
    Ok(())
}

#[test]
fn runtime_effects_are_specific_to_the_concrete_specialization() -> Result<(), String> {
    let source = r#"fn one() -> u32 { u32:1 }
fn check<N: u32>(x: u8) -> u8 {
    const if N == 0 { x } else { assert_eq(x, 0); x }
}
fn maybe(enable: bool, x: u8) -> u8 {
    if enable { check<{if true { one() } else { u32:0 }}>(x) } else { x }
}
#[allow(combinational_block)]
block pure(clk, x: u8) -> u8 { check<0>(x) }
#[test] fn inactive() { assert_eq(maybe(false, 1), 1); }
#[test] fn active() { assert_eq(maybe(true, 2), 2); }"#;
    let report = run(source)?;
    assert_eq!(report.tests[0].failure, None);
    assert_eq!(
        report.tests[1].failure.as_deref(),
        Some(
            "suite.bx:3:34: test 'active': assert_eq failed: actual bits[8]:2, expected bits[8]:0"
        )
    );
    Ok(())
}

#[test]
fn clocked_actions_only_check_helpers_when_sampled() -> Result<(), String> {
    let source = r#"fn require_set(x: bool) -> bool {
    assert!(x, "required");
    true
}
#[test] block selected() {
    reg x: bool;
    if x { assert!(require_set(false), "unused"); }
    tick!();
    x := true;
    assert!(require_set(x), "used");
    x := false;
    tick!();
}
#[test] block unticked() {
    assert!(require_set(false), "returned_true");
}
#[test] block mapped() {
    tick!();
    let flags = map([true, false], require_set);
    assert_eq(flags, [true, true]);
}
fn require(x: bool) { assert!(x, "set"); }
#[test] block standalone() {
    if false { require(false); }
    require(false);
}
#[quickcheck] block property(x: bool) -> bool {
    require(false);
    x == x
}"#;
    for block_backend in [
        BlockBackend::Pir,
        BlockBackend::Cranelift,
        BlockBackend::Vastly,
    ] {
        let report = run_tests_with_options(
            source,
            Path::new("sample.bx"),
            empty_package("sample"),
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
            BxTestOptions {
                block_backend,
                ..Default::default()
            },
        )?;
        assert_eq!(report.tests[0].failure, None, "{block_backend:?}");
        assert_eq!(
            report.tests[1].failure.as_deref(),
            Some(
                "sample.bx:15:13: test 'unticked' at tick 0: assertion failed: call to 'require_set'"
            ),
            "{block_backend:?}"
        );
        assert_eq!(
            report.tests[2].failure.as_deref(),
            Some("sample.bx:19:5: test 'mapped' at tick 1: assertion failed: loop body"),
            "{block_backend:?}"
        );
        assert_eq!(
            report.tests[3].failure.as_deref(),
            Some(
                "sample.bx:25:5: test 'standalone' at tick 0: assertion failed: call to 'require'"
            )
        );
        let failure = report.tests[4].failure.as_deref().expect("helper failure");
        assert_eq!(
            failure.lines().next(),
            Some("sample.bx:28:5: test 'property' at tick 0: assertion failed: call to 'require'")
        );
    }
    Ok(())
}

#[test]
fn clocked_comparison_samples_the_actual_helper_before_the_expected_helper() -> Result<(), String> {
    let report = run(r#"fn check(x: u8) -> u8 {
    assert_eq(x, 0);
    x
}
#[test] block compare() {
    for i in [u8:1] {
        if i != 0 { assert_eq(check(i), check(2)); }
    }
}"#)?;
    assert_eq!(
        report.tests[0].failure.as_deref(),
        Some("suite.bx:7:31: test 'compare' at tick 0: assertion failed: call to 'check'")
    );
    Ok(())
}

#[test]
fn asserting_helpers_are_rejected_in_compile_time_expressions() {
    for caller in [
        "block b(clk) -> bool { reg q: bool = wrapper(true); q }",
        "const VALUE = wrapper(true);",
        "fn f() { const_assert!(wrapper(true)); }",
        "fn f() { const VALUE = wrapper(true); }",
        "fn f() { const if wrapper(true) { () } else { () } }",
        r#"fn f() { for i in u8:0..({ wrapper(false); u8:2 }) { assert!(i < 2, "index"); } }"#,
        "fn f() -> u8 { ceillog2({ wrapper(false); u8:2 }) }",
        "fn f() -> u8[1] { map({ wrapper(false); [u8:2] }, ceillog2) }",
    ] {
        let source = format!(
            r#"fn check(x: bool) -> bool {{ assert!(x, "required"); x }}
fn wrapper(x: bool) -> bool {{ check(x) }}
{caller}"#
        );
        let error = run(&source).expect_err(caller);
        assert!(
            error.contains("function 'wrapper' contains runtime assertions"),
            "{caller}: {error}"
        );
    }
}

#[test]
fn test_assertions_keep_operand_and_map_order() -> Result<(), String> {
    let report = run(r#"#[test] fn before_map() {
    assert!(false, "first");
    let _ = map([u8:1], |x| { for (_, a) in u8:0..1 { assert!(false, "mapped"); a }(x) });
}
#[test] fn inside_map() {
    let n = u8:1;
    let _ = map([u8:1, u8:2, u8:3], |x| { assert_eq(x, n); x });
    assert!(false, "after");
}
#[test] fn comparison() {
    assert_eq(for (_, a) in u8:0..1 { assert!(false, "left"); a }(1),
              { assert!(false, "right"); u8:1 });
}
#[test] fn tuple() {
    let _ = (for (_, a) in u8:0..1 { assert!(false, "left"); a }(u8:1),
             { assert!(false, "right"); u8:1 });
}
#[test] fn conditional() {
    assert_eq(if true { assert!(false, "left"); u8:1 } else { u8:2 },
              { assert!(false, "right"); u8:1 });
}
#[test] fn seeded() {
    for (_, a) in u8:0..2 { assert!(false, "body"); a }({
        assert!(false, "seed");
        u8:0
    });
}
#[test] fn unrolled() {
    let _ = unroll_for! (i, a) in u8:0..2 {
        { assert!(i == 0, "iteration_one"); assert!(false, "iteration_zero"); a }
    }(u8:0);
}"#)?;
    let failures: Vec<_> = report
        .tests
        .iter()
        .map(|test| test.failure.as_deref())
        .collect();
    assert_eq!(
        failures,
        [
            Some("suite.bx:2:5: test 'before_map': assertion failed: first"),
            Some(
                "suite.bx:7:43: test 'inside_map': assert_eq failed: actual bits[8]:2, expected bits[8]:1"
            ),
            Some("suite.bx:11:39: test 'comparison': assertion failed: left"),
            Some("suite.bx:15:38: test 'tuple': assertion failed: left"),
            Some("suite.bx:19:25: test 'conditional': assertion failed: left"),
            Some("suite.bx:24:9: test 'seeded': assertion failed: seed"),
            Some("suite.bx:30:45: test 'unrolled': assertion failed: iteration_zero"),
        ]
    );
    Ok(())
}

#[test]
fn test_statements_do_not_hide_same_named_helpers_in_value_expressions() -> Result<(), String> {
    let report = run(r#"fn assert_eq(x: u8, y: u8) -> bool { x == y }
#[test] fn helper() {
    let ok = if true { assert_eq(u8:1, u8:1) } else { false };
    assert!(ok, "equal_inputs");
    let result = for (_, _) in u8:0..2 { assert_eq(u8:0, u8:1) }(true);
    assert!(!result, "unequal_inputs");
    for x in [u8:1] { if true { assert_eq(x, u8:2) } }
}"#)?;
    assert_eq!(
        report.tests[0].failure.as_deref(),
        Some(
            "suite.bx:7:33: test 'helper': assert_eq failed: actual bits[8]:1, expected bits[8]:2"
        )
    );
    let report = run(r#"#[test] fn local() {
    for i in u8:0..2 { let assert_eq = true; assert_eq(i, 0) }
}"#)?;
    assert_eq!(
        report.tests[0].failure.as_deref(),
        Some("suite.bx:2:46: test 'local': assert_eq failed: actual bits[8]:1, expected bits[8]:0")
    );
    Ok(())
}

#[test]
fn test_assertions_in_generic_match_arms_see_their_bindings() -> Result<(), String> {
    let report = run(r#"fn one<T: type>(x: T, y: T) -> T { x }
#[test] fn guarded() {
    let pair = one(match true {
        false => { assert!(false, "inactive"); (0, 0) },
        v => { assert!(v, "bound_value"); (1, 2) },
    }, (u8:1, u8:2));
    assert_eq(pair, (u8:1, u8:2));
}"#)?;
    assert_eq!(report.tests[0].failure, None);
    Ok(())
}

#[test]
fn discarded_loop_checks_only_run_in_the_first_matching_arm() -> Result<(), String> {
    let report = run(r#"#[test] fn selected() {
    for i in u8:0..3 {
        if i != 0 {
            let _ = match i {
                1 => (),
                0..=2 => {
                    for (_, acc) in u8:0..2 {
                        assert_eq(i, acc);
                        acc + 1
                    }(u8:2);
                    assert!(false, "after_loop");
                },
                _ => { assert!(false, "default"); },
            };
        }
    }
}"#)?;
    assert_eq!(
        report.tests[0].failure.as_deref(),
        Some(
            "suite.bx:8:25: test 'selected': assert_eq failed: actual bits[8]:2, expected bits[8]:3"
        )
    );
    Ok(())
}

#[test]
fn discarded_map_reports_the_first_active_failing_element() -> Result<(), String> {
    let report = run(r#"#[test] fn guarded_map() {
    for i in u8:0..2 {
        if i == 1 {
            let _ = map(u8:0..4, |x| {
                if x != 0 {
                    assert_eq(x, i);
                    x
                } else { x }
            });
            assert!(false, "after_map");
        }
    }
}"#)?;
    assert_eq!(
        report.tests[0].failure.as_deref(),
        Some(
            "suite.bx:6:21: test 'guarded_map': assert_eq failed: actual bits[8]:2, expected bits[8]:1"
        )
    );
    Ok(())
}

#[test]
fn nested_unroll_checks_run_in_iteration_order_before_source_site_order() -> Result<(), String> {
    let report = run(r#"#[test] fn grid() {
    let _ = unroll_map! row in u8:0..2 {
        unroll_for! (col, acc) in u8:0..3 {
            assert!(row == 0, "later_row");
            assert!(col < 2, "later_column");
            assert_eq(acc, 0);
            acc + 1
        }(u8:0)
    };
}"#)?;
    assert_eq!(
        report.tests[0].failure.as_deref(),
        Some("suite.bx:6:13: test 'grid': assert_eq failed: actual bits[8]:1, expected bits[8]:0")
    );
    Ok(())
}

#[test]
fn test_folds_report_the_first_failure_across_body_boundaries() -> Result<(), String> {
    let source = r#"#[test] fn before_loop() {
    assert_eq((u8:2 * 2) + 3, 8);
    for i in u8:0..2 { assert_eq(i, 3); }
}
#[test] fn after_loop() {
    for i in u8:0..2 {
        for j in u8:0..2 { assert_eq(j, i + 1); }
        assert_eq(i, 2);
    }
    assert_eq(u8:3, 4);
}"#;
    let report = run(source)?;
    assert_eq!(
        report.tests[0].failure.as_deref(),
        Some(
            "suite.bx:2:5: test 'before_loop': assert_eq failed: actual bits[8]:7, expected bits[8]:8"
        )
    );
    assert_eq!(
        report.tests[1].failure.as_deref(),
        Some(
            "suite.bx:7:28: test 'after_loop': assert_eq failed: actual bits[8]:0, expected bits[8]:1"
        )
    );
    Ok(())
}

#[test]
fn procedural_tests_and_quickcheck_properties_read_matched_fields() -> Result<(), String> {
    let source = r#"
        #![require_define_before_use]
        #[test] fn pure() {
            let picked = match (true, (u8:3, u8:4)) {
                (true, (word, _)) => word,
                (false, (_, word)) => word,
            };
            assert_eq(picked, u8:3);
        }
        #[quickcheck] block selects_member(left: bool, a: u8) -> bool {
            tick!();
            match (left, (a, !a)) {
                (true, (word, _)) => word == a,
                (false, (_, word)) => word != a,
            }
        }
    "#;
    let report = run(source)?;
    assert_eq!(report.tests.len(), 2);
    for test in report.tests {
        assert_eq!(test.failure, None, "{}", test.name);
    }
    Ok(())
}

#[test]
fn clocked_test_preserves_procedural_constants_as_range_bounds() -> Result<(), String> {
    let source = r#"#[allow(local_let_as_const)]
#[test] block count() {
    reg edges: u8;
    tick!();
    let base = u8:2;
    if true {
        let (start, (count, previous)) = (u8:0, (base + u8:1, edges));
        edges := u8:4;
        for _ in start..count {
            edges := edges + u8:1;
            tick!();
            assert_eq(previous, u8:0);
        }
    }
    assert_eq(edges, u8:7);
}"#;
    let report = run(source)?;
    assert_eq!(report.tests[0].failure, None);
    Ok(())
}

#[test]
fn discarded_runtime_captures_do_not_change_constant_range_bounds() -> Result<(), String> {
    let source = r#"#[allow(local_let_as_const)]
fn pick(x: u8) -> u8 {
    let start = for (i, a) in u8:0..u8:1 {
        let values = map([a], |word| { let (_, kept) = (x + i, word); kept });
        values[u8:0]
    }(u8:0);
    for (i, a) in start..u8:3 { a + i }(u8:0)
}
#[test] block smoke() { tick!(); }
#[test] fn pure() { assert_eq(pick(u8:42), u8:3); }"#;
    let report = run(source)?;
    assert_eq!(report.tests.len(), 2);
    for test in report.tests {
        assert_eq!(test.failure, None, "{}", test.name);
    }
    Ok(())
}

#[test]
fn only_pure_test_callees_link_discarded_fields() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("lib.bx"),
        r#"extern fn missing(x: u8) -> u8;
fn observe(x: u8) -> u8 { let (_, kept) = (missing(x), x); kept }
pub fn keep(x: u8) -> u8 { let (_, kept) = (observe(x), x); kept }
#[test] fn library_test() { assert_eq(keep(u8:0), u8:0); }"#,
    )?;
    let options = search_paths(&[dir.path()]);
    let source = r#"use lib::keep;
fn unused(x: u8) -> u8 { keep(x) }
#[test] block clocked() { assert_eq(keep(u8:3), u8:3); }
#[test] fn zero_trip() {
    assert_eq(for (_, a) in u8:0..u8:0 { keep(a) }(u8:7), u8:7);
}"#;
    let run = |source: &str| {
        run_tests(
            source,
            Path::new("suite.bx"),
            empty_package("suite"),
            ResetBehavior::default(),
            &options,
            true,
        )
    };
    let report = run(source)?;
    assert_eq!(report.tests.len(), 2);
    for test in report.tests {
        assert_eq!(test.failure, None, "{}", test.name);
    }
    let reachable =
        format!("{source}\n#[test] fn reaches_helper() {{ assert_eq(unused(u8:3), u8:3); }}");
    assert_eq!(
        run(&reachable).unwrap_err(),
        "suite.bx: extern fn 'missing': no linked IR function for '__suite__missing'"
    );
    Ok(())
}

#[test]
fn pure_test_predicates_assertions_on_large_folds_in_untaken_branches() -> Result<(), String> {
    let source = r#"fn sum(x: u32) -> u32 {
    for (i, a) in u32:0..u32:1000000 { a + i }(x)
}
#[test] fn skipped_fold() {
    for i in u32:0..u32:4 {
        if i > u32:3 { assert_eq(sum(i), u32:0); }
        assert!(i <= u32:3, "in_range");
    }
}"#;
    let report = run(source)?;
    assert_eq!(report.tests[0].failure, None);
    Ok(())
}

const MARKED_LOOKUP: &str = r#"package linked
fn lookup(a: bits[8][2] id=1, i: bits[8] id=2) -> bits[8] {
    ret selected: bits[8] = array_index(a, indices=[i], assumed_in_bounds=true, id=3)
}"#;

#[test]
fn pure_tests_clamp_linked_reads_in_reached_statements_and_helpers() -> Result<(), String> {
    let package = parse_xls_ir_package(MARKED_LOOKUP).map_err(|e| e.to_string())?;
    let source = r#"extern fn lookup(a: u8[2], i: u8) -> u8;
const DATA: u8[2] = [u8:17, u8:29];
#[test] fn linked_reads() {
    assert_eq({ let value = lookup(DATA, u8:0); value }, u8:17);
    for i in [u8:1, u8:2] {
        assert_eq(lookup(DATA, i), u8:29);
        assert_eq(DATA[i], u8:29);
    }
}
fn selected_lane<N: u32>(index: u8) -> u8[2] {
    unroll_map! lane in u32:0..u32:2 {
        const if lane == N { lookup(DATA, index) } else { u8:0 }
    }
}
#[test] fn selected_lanes() {
    assert_eq(selected_lane<1>(u8:2), [u8:0, u8:29]);
    assert_eq(selected_lane<2>(u8:2), [u8:0, u8:0]);
}
fn choose_table<READ: bool>(en: bool, index: u8) -> u8[1] {
    let values = if en {
        unroll_map! _ in u32:0..u32:1 {
            const if READ { let item = lookup(DATA, index); item } else { u8:42 }
        }
    } else {
        unroll_map! i in u32:0..u32:1 { const if i == u32:0 { zero!() } else { u8:9 } }
    };
    values
}
#[test] fn conditional_table() {
    assert_eq(choose_table<false>(false, u8:2), [u8:0]);
    assert_eq(choose_table<false>(true, u8:2), [u8:42]);
    assert_eq(choose_table<true>(true, u8:2), [u8:29]);
}"#;
    let report = run_tests(
        source,
        Path::new("suite.bx"),
        package,
        ResetBehavior::default(),
        &ImportOptions::default(),
        true,
    )?;
    assert_eq!(report.tests.len(), 3);
    for test in report.tests {
        assert_eq!(test.failure, None, "{}", test.name);
    }
    Ok(())
}

#[test]
fn pure_tests_link_folded_and_discarded_unroll_array_factories() -> Result<(), String> {
    for binding in [
        "let bad = lookup(DATA, index);",
        "let (_, keep) = (lookup(DATA, index), u8:0);",
    ] {
        for (size, element, step) in [
            (2, "item", "acc + item"),
            (2, "_", "acc"),
            (0, "item", "acc + item"),
        ] {
            let source = format!(
                r#"extern fn lookup(a: u8[2], i: u8) -> u8;
const DATA: u8[2] = [u8:17, u8:29];
fn build<N: u32>(index: u8) -> u8[N] {{ {binding} zero!<u8[N]>() }}
fn folded() -> u8 {{
    unroll_for! ({element}, acc) in build<{size}>(u8:2) {{ {step} }}(u8:0)
}}
#[test] fn pure() {{ assert_eq(folded(), u8:0); }}
#[test] block hardware() {{ assert_eq(folded(), u8:0); }}
"#
            );
            let run = |package| {
                run_tests(
                    &source,
                    Path::new("suite.bx"),
                    package,
                    ResetBehavior::default(),
                    &ImportOptions::default(),
                    false,
                )
            };
            // The folded result is constant, but the pure test must retain
            // the initializer and therefore still require the linked callee.
            assert_eq!(
                run(empty_package("suite")).unwrap_err(),
                "suite.bx: extern fn 'lookup': no linked IR function for '__suite__lookup'",
                "{source}"
            );
            let package = parse_xls_ir_package(MARKED_LOOKUP).map_err(|e| e.to_string())?;
            let report = run(package)?;
            assert_eq!(report.tests[0].failure, None, "{source}");
            assert_eq!(report.tests[1].failure, None, "{source}");
        }
    }
    Ok(())
}

#[test]
fn test_checker_reports_misuse_at_the_statement_even_in_empty_loops() {
    for (source, expected) in [
        (
            "#[test] fn example() { u8:1 }",
            "suite.bx:1:24: test 'example': expected (), got u8",
        ),
        (
            r#"#[test] fn example() {
    if false { assert!(u8:1, "not_bool"); }
}"#,
            "suite.bx:2:5: test 'example': expected bool, got u8",
        ),
        (
            r#"#[test] fn example() {
    for (_, _) in u8:0..1 {
        const_assert!(for (i, ok) in u8:0..1 { assert_eq(i, 0); ok }(true));
    }(())
}"#,
            "suite.bx:2:5: test 'example': 3:9: const_assert!: a runtime assertion cannot occur in a compile-time expression",
        ),
        (
            r#"#[test] fn example() {
    let _ = (u8:1)[0+:uN[if false { assert!(false, "width"); u32:1 } else { u32:1 }]];
}"#,
            "suite.bx:2:13: test 'example': a runtime assertion cannot occur in a compile-time expression",
        ),
        (
            r#"#[test] fn example() {
    for (_, _) in u8:0..0 { assert!(true, "empty_loop"); false }(u8:0);
}"#,
            "suite.bx:2:5: test 'example': expected u8, got bool",
        ),
        (
            r#"#[test] block example() {
    for _ in u8:0..u8:0 { missing := u8:3; }
}"#,
            "suite.bx:2:27: test 'example': 'missing' is not a stimulus register",
        ),
        (
            r#"#[test] block example() {
    tick!();
    reg drive: u8;
}"#,
            "suite.bx:3:5: test 'example': declare stimulus registers in the initial block test setup",
        ),
    ] {
        assert_eq!(run(source).unwrap_err(), expected);
    }
}

#[test]
fn quickcheck_checks_parameter_types_and_trailing_predicates_only_in_test_mode()
-> Result<(), String> {
    for (source, expected) in [
        (
            "#[quickcheck] fn p(x: u8, x: u16) -> bool { true }",
            "suite.bx:1:18: quickcheck 'p': duplicate name 'x'",
        ),
        (
            "#[quickcheck] fn p(x: u8) -> bool {\n    x\n}",
            "suite.bx:2:5: test 'p': expected bool, got u8",
        ),
        (
            "type Word = u8;\n#[quickcheck] fn p() -> Word { true }",
            "suite.bx:2:18: quickcheck 'p': BX quickcheck functions must return bool, got u8",
        ),
        (
            "#[quickcheck] block p(x: u8, x: u16) -> bool { true }",
            "suite.bx:1:21: quickcheck 'p': duplicate name 'x'",
        ),
        (
            "#[quickcheck] block p(x: u8) -> bool {\n    x := u8:0;\n    true\n}",
            "suite.bx:2:5: test 'p': 'x' is not a stimulus register",
        ),
        (
            "#[quickcheck] block p(x: u8) -> bool {\n    tick!();\n    x\n}",
            "suite.bx:3:5: test 'p': expected bool, got u8",
        ),
        (
            "type Word = u8;\n#[quickcheck] block p() -> Word { true }",
            "suite.bx:2:21: quickcheck 'p': BX quickcheck blocks must return bool, got u8",
        ),
    ] {
        let hardware = compile(source, empty_package("hardware"), ResetBehavior::default())?;
        assert!(hardware.members.is_empty());
        assert_eq!(run(source).unwrap_err(), expected);
    }
    Ok(())
}

#[test]
fn quickcheck_functions_obey_pure_call_scope() {
    for (source, expected) in [
        (
            r#"fn id(x: bool) -> bool { x }
#[quickcheck] fn p(id: bool) -> bool {
    id(id)
}"#,
            "suite.bx:3:5: test 'p': 'id' names a local value here",
        ),
        (
            r#"block child(clk, x: bool) -> bool { x }
#[quickcheck] fn p(x: bool) -> bool {
    child(x)
}"#,
            "suite.bx:3:5: test 'p': pure function cannot call block 'child'",
        ),
        (
            r#"#[quickcheck] fn p(x: bool) -> bool {
    later(x)
}
fn later(x: bool) -> bool { x }"#,
            "suite.bx:2:5: test 'p': function 'later' is declared later in the module",
        ),
    ] {
        assert_eq!(run(source).unwrap_err(), expected);
    }
}

#[test]
fn quickcheck_accepts_local_and_imported_predicate_type_aliases() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(dir.path().join("types.bx"), "pub type Flag = bool;")?;
    fs::write(dir.path().join("native.x"), "pub type Flag = bool;")?;
    let source = r#"
use types;
use native;
type Pred = bool;
#[quickcheck] block local(v: Pred) -> Pred { v || !v }
#[quickcheck] block imported(v: types::Flag) -> types::Flag { v || !v }
#[quickcheck] block dslx(v: native::Flag) -> native::Flag { v || !v }
#[quickcheck] fn pure(v: types::Flag) -> native::Flag { v || !v }
"#;
    let report = run_tests(
        source,
        Path::new("suite.bx"),
        empty_package("suite"),
        ResetBehavior::default(),
        &search_paths(&[dir.path()]),
        true,
    )?;
    assert_eq!(report.tests.len(), 4);
    for test in report.tests {
        assert_eq!(test.failure, None, "{}", test.name);
    }
    Ok(())
}

#[test]
fn clocked_tests_mask_linked_assertions_and_ignore_bounds_hints() -> Result<(), String> {
    let package = parse_xls_ir_package(
        r#"package linked
fn check(good: bits[1] id=1) -> bits[1] {
  t: token = after_all(id=2)
  checked: token = assert(t, good, message="bad value", label="value_ok", id=3)
  ret value: bits[1] = identity(good, id=4)
}
fn lookup(xs: bits[8][2] id=5, i: bits[8] id=6) -> bits[8] {
  ret selected: bits[8] = array_index(xs, indices=[i], assumed_in_bounds=true, id=7)
}
fn update(xs: bits[8][2] id=8, i: bits[8] id=9) -> bits[8][2] {
  ret updated: bits[8][2] = array_update(xs, i, indices=[i], assumed_in_bounds=true, id=10)
}
block guarded(clk: clock, good: bits[1], out: bits[1]) {
  good: bits[1] = input_port(name=good, id=11)
  value: bits[1] = invoke(good, to_apply=check, id=12)
  out: () = output_port(value, name=out, id=13)
}"#,
    )
    .map_err(|e| e.to_string())?;
    let source = r#"extern block guarded(clk, good: bool) -> bool;
extern fn lookup(xs: u8[2], i: u8) -> u8;
extern fn update(xs: u8[2], i: u8) -> u8[2];
const DATA: u8[2] = [u8:17, u8:29];
block counter(clk) -> u8 {
    reg q: u8 = u8:12;
    q := q + u8:1;
    q
}
#[test] block recover() {
    reg good: bool = false;
    reg index: u8;
    let value = guarded(good);
    let q = counter();
    tick!(rst: true);
    assert_eq(q, u8:12);
    assert_eq(value, false);
    good := true;
    index := u8:2;
    tick!();
    assert_eq(q, u8:13);
    assert_eq(lookup(DATA, index), u8:29);
    assert_eq(update(DATA, index), DATA);
    index := u8:0;
    tick!();
    assert_eq(q, u8:14);
    assert_eq(value, true);
    assert_eq(lookup(DATA, index), u8:17);
    assert_eq(update(DATA, index), [u8:0, u8:29]);
}
#[test] block after_reset() {
    let value = guarded(false);
    tick!(rst: true);
    tick!();
    assert_eq(value, false);
}
#[test] fn pure() {
    assert_eq(lookup(DATA, u8:2), u8:29);
    assert_eq(update(DATA, u8:2), DATA);
}
"#;
    for block_backend in [
        BlockBackend::Cranelift,
        BlockBackend::Pir,
        BlockBackend::Vastly,
    ] {
        let label = match block_backend {
            BlockBackend::Cranelift | BlockBackend::Pir => "value_ok",
            // RTL lowering prefixes the label with the inlined call site.
            BlockBackend::Vastly => "invoke_12_value_ok",
        };
        for active_low in [false, true] {
            let report = run_tests_with_options(
                source,
                Path::new("linked.bx"),
                package.clone(),
                ResetBehavior {
                    active_low,
                    asynchronous: false,
                },
                &ImportOptions::default(),
                true,
                BxTestOptions {
                    block_backend,
                    ..Default::default()
                },
            )?;
            assert_eq!(report.tests[0].failure, None, "{block_backend:?}");
            assert_eq!(
                report.tests[1].failure,
                Some(format!(
                    "linked.bx:34:5: test 'after_reset' at tick 1: IR assertion '{label}' failed: bad value"
                ))
            );
            assert_eq!(report.tests[2].failure, None);
        }
    }
    Ok(())
}

#[test]
fn clocked_backend_selects_two_or_four_state_power_up() -> Result<(), String> {
    let source = r#"block delay(clk) -> u8 {
    reg q: u8 = u8:7;
    q := u8:9;
    q
}
#[test] block power_up() {
    let q = delay();
    assert_eq(q, u8:0);
    tick!(rst: true);
    assert_eq(q, u8:7);
    tick!();
    assert_eq(q, u8:9);
}
"#;
    assert_eq!(run(source)?.tests[0].failure, None);
    let backends = [
        BlockBackend::Cranelift,
        BlockBackend::Pir,
        BlockBackend::Vastly,
    ];
    for block_backend in backends {
        for cross_check_backend in std::iter::once(None).chain(
            backends
                .into_iter()
                .filter(|peer| *peer != block_backend)
                .map(Some),
        ) {
            let report = run_tests_with_options(
                source,
                Path::new("suite.bx"),
                empty_package("suite"),
                ResetBehavior::default(),
                &ImportOptions::default(),
                true,
                BxTestOptions {
                    block_backend,
                    cross_check_backend,
                    ..Default::default()
                },
            )?;
            assert_eq!(report.tests[0].failure.as_deref(),
                (block_backend == BlockBackend::Vastly).then_some(
                "suite.bx:8:5: test 'power_up' at tick 0: output 'out_0' contains unknown bits: 8'bxxxxxxxx"),
                "{block_backend:?} vs {cross_check_backend:?}");
        }
    }
    Ok(())
}

#[test]
fn empty_array_circuit_keeps_two_state_clock_semantics() -> Result<(), String> {
    let source = r#"block delay(clk) -> u8 {
    reg q: u8 = u8:7;
    q := u8:9;
    q
}
#[test] block empty_array() {
    reg xs: u8[0];
    let q = delay();
    assert_eq(xs, u8[0]:[]);
    assert_eq(q, u8:0);
    tick!(rst: true);
    assert_eq(q, u8:7);
    tick!();
    assert_eq(q, u8:9);
}"#;
    assert_eq!(run(source)?.tests[0].failure, None);
    let report = run_tests_with_options(
        source,
        Path::new("suite.bx"),
        empty_package("suite"),
        ResetBehavior::default(),
        &ImportOptions::default(),
        true,
        BxTestOptions {
            cross_check_backend: Some(BlockBackend::Pir),
            ..Default::default()
        },
    )?;
    assert!(
        report.tests[0]
            .failure
            .as_ref()
            .is_some_and(|e| e.contains("zero-length native"))
    );
    Ok(())
}

#[test]
fn clocked_backends_replay_the_same_seeded_quickcheck_trial() -> Result<(), String> {
    let source = r#"block latch_value(clk, en: bool, x: u8) -> u8 {
    reg q: u8 = u8:7;
    if en { q := x; }
    q
}
#[quickcheck] block hold(x: u8) -> bool {
    reg en: bool;
    let q = latch_value(en, x);
    assert_eq(en, false);
    let before = q;
    tick!();
    assert_eq(q, before);
    en := true;
    tick!(rst: true);
    assert_eq(q, u8:7);
    tick!();
    assert_eq(q, x);
    if x < u8:32 { assert_eq(before, u8:0); }
    true
}"#;
    for block_backend in [
        BlockBackend::Cranelift,
        BlockBackend::Pir,
        BlockBackend::Vastly,
    ] {
        let report = run_tests_with_options(
            source,
            Path::new("trial.bx"),
            empty_package("trial"),
            ResetBehavior {
                active_low: true,
                asynchronous: false,
            },
            &ImportOptions::default(),
            true,
            BxTestOptions {
                block_backend,
                quickcheck: QuickCheckOptions {
                    seed: 0,
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;
        let test = &report.tests[0];
        assert_eq!(test.quickcheck.as_ref().unwrap().trials, 2);
        assert_eq!(
            test.failure.as_deref(),
            Some(
                r#"trial.bx:18:20: test 'hold' at tick 3: assert_eq failed: actual bits[8]:211, expected bits[8]:0
  seed 0, trial 2
  inputs: [x=bits[8]:24]
  concrete initial registers: [bx_inst_0__q=bits[8]:211]
  stimulus trace: [en := bits[1]:0, tick!(), en := bits[1]:1, tick!(rst: true), tick!()]"#
            ),
            "{block_backend:?}"
        );
    }
    Ok(())
}

/// Register draws follow declaration preorder, even when the parent register
/// sorts after a child and occupies the usual replay name of the other child.
/// Inlining the left child's assertion also occupies the first suffixed name.
#[test]
fn seeded_quickcheck_replays_distinct_child_state_across_backends() -> Result<(), String> {
    let source = r#"block delay(clk, x: u8) -> u8 {
    reg q: u8;
    assert!(true, "delay__1__q__1");
    q := x;
    q
}
block pipeline(clk, x: u8) -> (u8, u8, u8) {
    reg delay__1__q: u8;
    let left = delay(x);
    let right = delay(left);
    delay__1__q := right;
    (left, right, delay__1__q)
}
#[quickcheck] block shift(x: u8) -> bool {
    reg data: u8;
    let stages = pipeline(data);
    data := x;
    let before = stages;
    tick!();
    assert_eq(stages, (x, before.0, before.1));
    if x == 0 { assert_eq(before, (u8:0, u8:0, u8:0)); }
    true
}"#;
    let expected = r#"shift.bx:21:17: test 'shift' at tick 1: assert_eq failed: actual (bits[8]:122, bits[8]:92, bits[8]:83), expected (bits[8]:0, bits[8]:0, bits[8]:0)
  seed 0, trial 2
  inputs: [x=bits[8]:0]
  concrete initial registers: [bx_inst_0__delay__0__q=bits[8]:122, bx_inst_0__delay__1__q=bits[8]:83, bx_inst_0__delay__1__q__1=bits[8]:92]
  stimulus trace: [data := bits[8]:0, data := bits[8]:0, tick!()]"#;
    let backends = [
        BlockBackend::Cranelift,
        BlockBackend::Pir,
        BlockBackend::Vastly,
    ];
    for block_backend in backends {
        for peer in backends.into_iter().filter(|peer| *peer != block_backend) {
            let report = run_tests_with_options(
                source,
                Path::new("shift.bx"),
                empty_package("shift"),
                ResetBehavior::default(),
                &ImportOptions::default(),
                true,
                BxTestOptions {
                    block_backend,
                    cross_check_backend: Some(peer),
                    quickcheck: QuickCheckOptions {
                        seed: 0,
                        trials: NonZeroUsize::new(2).unwrap(),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )?;
            assert_eq!(
                report.tests[0].failure.as_deref(),
                Some(expected),
                "{block_backend:?} vs {peer:?}"
            );
        }
    }
    let suite = prepare_quickcheck_proofs(
        source,
        Path::new("shift.bx"),
        empty_package("shift"),
        ResetBehavior::default(),
        &ImportOptions::default(),
        true,
    )?;
    let proof = suite.properties.into_iter().next().unwrap().proof?;
    let model = [0, 83, 122, 92].map(|n| IrValue::make_ubits(8, n).unwrap());
    assert_eq!(
        proof.replay(&model)?,
        expected.replace("  seed 0, trial 2\n", "")
    );
    Ok(())
}
