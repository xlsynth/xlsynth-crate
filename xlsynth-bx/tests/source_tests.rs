// SPDX-License-Identifier: Apache-2.0

mod support;

use std::{error::Error, fs, path::Path};
use support::search_paths;

use tempfile::tempdir;

use xlsynth_bx::{
    BlockBackend, BxTestOptions, BxTestReport, ImportOptions, QuickCheckOptions, ResetBehavior,
    compile, empty_package, run_tests, run_tests_with_options,
};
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
    for i in u8:4..u8:4 { assert!(false, "empty range"); }
}
#[test] fn scoped_failure() {
    let x = u8:1;
    if false { assert!(false, "skipped"); }
    if true { let x = u8:2; assert_eq(x, u8:2); }
    assert!(x == u8:3, "outer binding")
}"#;
    let report = run(source)?;
    assert_eq!(report.tests.len(), 2);
    assert_eq!(report.tests[0].failure, None);
    assert_eq!(
        report.tests[1].failure.as_deref(),
        Some("suite.bx:14:5: test 'scoped_failure': assertion failed: outer binding")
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
    let source = r#"#[test] block count() {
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
    let source = r#"fn pick(x: u8) -> u8 {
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
fn pure_test_skips_work_in_untaken_branches() -> Result<(), String> {
    let source = r#"fn sum(x: u32) -> u32 {
    for (i, a) in u32:0..u32:1000000 { a + i }(x)
}
#[test] fn skipped_fold() {
    for i in u32:0..u32:4 {
        if i > u32:3 { assert_eq(sum(i), u32:0); }
        assert!(i <= u32:3);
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
