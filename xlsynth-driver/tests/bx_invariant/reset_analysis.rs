// SPDX-License-Identifier: Apache-2.0

//! Compare actual reset edits against the reference, never a candidate
//! against itself or different edits checked only in isolation.

use std::fs;

use anyhow::Result;
use xlsynth_test_helpers::compare_golden_text;

use super::{run, run_file};

const PIPE: &str = r#"fn reset_candidate(x: u16) -> u16 { x + u16:1 }
struct Output { valid: bool, data: u16 }
pub block pipe(clk, v: bool, x: u16) -> Output {
    reg ready: bool = false;
    reg data_q: u16 = u16:0;
    ready := v;
    if v { data_q := reset_candidate(x); }
    Output { valid: ready, data: data_q }
}
prove_validity!(pipe, { x when v, out.data when out.valid });
"#;

fn analyze(source: &str, flags: &[&str], success: bool) -> Result<String> {
    let dir = tempfile::tempdir()?;
    let (stdout, _) = run(dir.path(), source, "bx-analyze-resets", flags, success)?;
    assert_eq!(fs::read_to_string(dir.path().join("suite.bx"))?, source);
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    Ok(stdout)
}

/// Exercise the separate output path and leave the original available for
/// a byte-for-byte comparison.
fn rewrite(source: &str, flags: &[&str]) -> Result<String> {
    let dir = tempfile::tempdir()?;
    let mut args = vec!["--bx-out=optimized.bx"];
    args.extend_from_slice(flags);
    let (report, _) = run(dir.path(), source, "bx-analyze-resets", &args, true)?;
    assert_eq!(report, analyze(source, flags, true)?);
    assert_eq!(fs::read_to_string(dir.path().join("suite.bx"))?, source);
    Ok(fs::read_to_string(dir.path().join("optimized.bx"))?)
}

/// No failed verification may publish a file or leave a temporary copy.
fn expect_rewrite_error(source: &str, reason: &str) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let (_, error) = run(
        dir.path(),
        source,
        "bx-analyze-resets",
        &["--bx-out=out.bx"],
        false,
    )?;
    assert!(error.contains(reason), "{error}");
    assert_eq!(fs::read_to_string(dir.path().join("suite.bx"))?, source);
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    Ok(())
}

#[test]
fn bx_out_removes_only_the_proved_initializer_and_keeps_comments() -> Result<()> {
    let source = PIPE
        .replace(
            "reg data_q: u16 = u16:0;",
            "// reg data_q: u16 = u16:0;\n    reg data_q: u16 = u16:0;  // payload 🦀",
        )
        .replace('\n', "\r\n");
    let expected = source.replace(" = u16:0;  //", ";          //");
    for polarity in ["--reset-active-low=false", "--reset-active-low=true"] {
        assert_eq!(rewrite(&source, &[polarity])?, expected);
    }
    let strict = PIPE.replace(", out.data when out.valid", "");
    assert_eq!(rewrite(&strict, &[])?, strict);
    Ok(())
}

#[test]
fn bx_out_keeps_unguarded_siblings_observable_across_trials() -> Result<()> {
    let source = r#"struct Frame { word: (bool, (u8, u8)) }
pub block pipe(clk, v: bool, x: u8) -> Frame {
    reg ready: bool = false;
    reg lo: u8 = u8:0;
    reg hi: u8 = u8:1;
    ready := v;
    if v { lo := x; hi := !x; }
    Frame { word: (ready, (lo, hi)) }
}
prove_validity!(pipe, { x when v, out.word.1.0 when out.word.0, out.word.1.1 when out.word.0 });
"#;
    let both = source.replace(" = u8:0;", ";").replace(" = u8:1;", ";");
    assert_eq!(rewrite(source, &[])?, both);
    let lo_only = source.replace(", out.word.1.1 when out.word.0", "");
    assert_eq!(rewrite(&lo_only, &[])?, lo_only.replace(" = u8:0;", ";"));
    Ok(())
}

#[test]
fn bx_out_preserves_assertions_when_the_filename_changes() -> Result<()> {
    // The generated assertion message includes filename, line and column.
    // The first assertion also shares a line with the initializer.
    let source = PIPE.replace(
        "reg data_q: u16 = u16:0;",
        r#"reg data_q: u16 = u16:0; assert!(true, "payload");
    assert!(true);"#,
    );
    let expected = source.replace(" = u16:0; assert!", ";         assert!");
    assert_eq!(rewrite(&source, &[])?, expected);
    Ok(())
}

#[test]
fn bx_out_preserves_comments_inside_a_multiline_reset() -> Result<()> {
    let before = r#"reg data_q: u16 = /* reset; = */ (
        // Keep this explanation.
        u16:0);  // read by the next stage"#;
    let after = r#"reg data_q: u16;  /* reset; = */
        // Keep this explanation.
                 // read by the next stage"#;
    let source = PIPE.replace("reg data_q: u16 = u16:0;", before);
    assert_eq!(rewrite(&source, &[])?, source.replace(before, after));
    Ok(())
}

#[test]
fn bx_out_targets_the_declaring_block_not_a_same_named_register() -> Result<()> {
    let sibling = r#"block other(clk, v: bool) -> u16 {
    reg data: u16 = u16:0;
    if v { data := u16:1; }
    data
}
"#;
    // The local register also collides with the output port in PIR.
    let pipe = PIPE.replace("data_q", "data");
    let source = format!("{sibling}{pipe}").trim_end().to_owned();
    let expected = format!(
        "{sibling}{}",
        pipe.replace("reg data: u16 = u16:0;", "reg data: u16;")
    );
    assert_eq!(rewrite(&source, &["--top=pipe"])?, expected.trim_end());
    Ok(())
}

#[test]
fn bx_out_checks_imports_at_the_destination_before_writing() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let (helper, body) = PIPE.split_once('\n').unwrap();
    let source = format!("use ops::reset_candidate;\n{body}");
    for folder in ["src", "dst"] {
        fs::create_dir(root.join(folder))?;
        fs::write(root.join(folder).join("ops.bx"), format!("pub {helper}\n"))?;
    }
    fs::write(root.join("src/suite.bx"), &source)?;
    let analyze =
        |args: &[&str], success| run_file(root, "src/suite.bx", "bx-analyze-resets", args, success);
    // Different files with identical contents today may diverge tomorrow.
    let (_, error) = analyze(&["--bx-out=dst/optimized.bx"], false)?;
    assert!(error.contains("different imports"), "{error}");
    assert!(!root.join("dst/optimized.bx").exists());

    // A new module in the working directory would shadow src/ops.bx.
    for name in ["ops.bx", "ops.x"] {
        analyze(&["--dslx-path=src", "--bx-out", name], false)?;
        assert!(!root.join(name).exists());
    }

    analyze(&["--dslx-path=src", "--bx-out=dst/optimized.bx"], true)?;
    assert_eq!(
        fs::read_to_string(root.join("dst/optimized.bx"))?,
        source.replace(" = u16:0;", ";")
    );
    assert_eq!(fs::read_to_string(root.join("src/suite.bx"))?, source);
    Ok(())
}

#[test]
#[cfg(unix)]
fn bx_out_checks_each_module_binding_not_just_the_set_of_files() -> Result<()> {
    // For a::E = {0, 1} the load always clears q, even on a reset edge.
    // Swapping a and b makes 2 legal, so removing the reset would expose true.
    let source = r#"#![allow(block_reset_signal)]
use a;
use b;
pub block design(clk, rst, x: a::E, y: b::E) -> (bool, u2) {
    reg q: bool = false;
    q := (x as u2) == u2:2;
    (q, y as u2)
}
"#;
    for ext in ["bx", "x"] {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        for folder in ["src", "aligned", "swapped"] {
            fs::create_dir(root.join(folder))?;
        }
        fs::write(root.join("src/design.bx"), source)?;
        for (name, other, value) in [("a", "b", 1), ("b", "a", 2)] {
            let file = root.join(format!("src/{name}.{ext}"));
            fs::write(&file, format!("pub enum E: u2 {{ A=0, B={value} }}\n"))?;
            std::os::unix::fs::symlink(&file, root.join(format!("aligned/{name}.{ext}")))?;
            std::os::unix::fs::symlink(&file, root.join(format!("swapped/{other}.{ext}")))?;
        }
        let analyze = |output: &str, success| {
            run_file(
                root,
                "src/design.bx",
                "bx-analyze-resets",
                &["--bx-out", output],
                success,
            )
        };
        analyze("aligned/out.bx", true)?;
        assert_eq!(
            fs::read_to_string(root.join("aligned/out.bx"))?,
            source.replace(" = false;", ";")
        );
        let (_, error) = analyze("swapped/out.bx", false)?;
        assert!(error.contains("different imports"), "{error}");
        assert!(!root.join("swapped/out.bx").exists());
    }
    Ok(())
}

#[test]
fn bx_out_does_not_clobber_files_or_follow_links() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("suite.bx");
    let existing = dir.path().join("existing.bx");
    fs::write(&input, PIPE)?;
    fs::write(&existing, "unrelated")?;
    fs::hard_link(&input, dir.path().join("alias.bx"))?;
    #[cfg(unix)]
    std::os::unix::fs::symlink("missing.bx", dir.path().join("link.bx"))?;
    for target in [
        "suite.bx",
        "existing.bx",
        "alias.bx",
        #[cfg(unix)]
        "link.bx",
    ] {
        let (_, error) = run_file(
            dir.path(),
            "suite.bx",
            "bx-analyze-resets",
            &["--bx-out", target],
            false,
        )?;
        assert!(error.contains("already exists"), "{error}");
        assert_eq!(fs::read_to_string(&input)?, PIPE);
        assert_eq!(fs::read_to_string(&existing)?, "unrelated");
        assert!(!dir.path().join("missing.bx").exists());
    }
    Ok(())
}

#[test]
fn bx_out_rejects_dropping_the_implicit_reset_port() -> Result<()> {
    let source = r#"pub block design(clk) -> bool {
    reg q: bool = false;
    q := false;
    q
}
"#;
    expect_rewrite_error(source, "reset port")?;
    let explicit =
        format!("#![allow(block_reset_signal)]\n{source}").replace("(clk)", "(clk, rst)");
    assert_eq!(rewrite(&explicit, &[])?, explicit.replace(" = false;", ";"));
    Ok(())
}

#[test]
fn bx_out_requires_a_final_proof_even_when_there_were_no_trials() -> Result<()> {
    // The output can expose an arbitrary power-up value. An empty list of
    // candidates does not establish the two-copy validity property.
    let source = r#"pub block uninitialized(clk, en: bool) -> bool {
    reg q: bool;
    if en { q := false; }
    q
}
"#;
    assert!(analyze(source, &[], true)?.contains("0 of 0 reset bits removable"));
    expect_rewrite_error(source, "rewritten BX failed equivalence")
}

#[test]
fn only_the_masked_payload_loses_reset_for_either_polarity() -> Result<()> {
    let report = analyze(PIPE, &[], true)?;
    compare_golden_text(&report, "tests/bx_invariant/reset_analysis.golden.txt");
    // Lowering must disambiguate these registers from the output ports.
    // The report should still identify them by their BX names.
    let renamed = PIPE.replace("ready", "valid").replace("data_q", "data");
    assert_eq!(
        analyze(&renamed, &[], true)?,
        report.replace("ready", "valid").replace("data_q", "data")
    );
    assert_eq!(
        analyze(PIPE, &["--reset-active-low", "--top=pipe"], true)?,
        report
    );
    let strict = PIPE.replace(", out.data when out.valid", "");
    let debug = PIPE
        .replace("data: u16 }", "data: u16, debug: u16 }")
        .replace("data: data_q }", "data: data_q, debug: data_q }");
    for source in [strict, debug] {
        assert_eq!(
            analyze(&source, &[], true)?,
            "reset analysis: pipe\n  data_q [16]: keep (counterexample)\n  ready [1]: keep (counterexample)\n0 of 17 reset bits removable\n"
        );
    }
    Ok(())
}

#[test]
fn removing_the_last_reset_still_samples_the_reset_edge() -> Result<()> {
    let source = r#"pub block design(clk) -> bool {
    reg q: bool = false;
    q := true;
    q
}
"#;
    // Each version alone is deterministic. The two designs nevertheless
    // disagree at cycle 0: without a reset the ordinary write wins.
    assert_eq!(
        analyze(source, &[], true)?,
        "reset analysis: design\n  q [1]: keep (counterexample)\n0 of 1 reset bits removable\n"
    );
    let identical = source.replace("q := true", "q := false");
    assert_eq!(
        analyze(&identical, &[], true)?,
        "reset analysis: design\n  q [1]: removable\n1 of 1 reset bits removable (proved together at k=1)\n"
    );
    Ok(())
}

#[test]
fn independent_successes_do_not_authorize_their_union() -> Result<()> {
    let source = r#"pub block design(clk) -> bool {
    reg a: bool = false;
    reg b: bool = false;
    a := true;
    b := true;
    a && b
}
"#;
    // Either register alone can lose reset. Both together change the AND
    // at cycle 0. Reversing the observation makes only the union safe.
    assert_eq!(
        analyze(source, &[], true)?,
        "reset analysis: design\n  a [1]: removable\n  b [1]: keep (counterexample with earlier removals)\n1 of 2 reset bits removable (proved together at k=1)\n"
    );
    assert_eq!(rewrite(source, &[])?, source.replacen(" = false;", ";", 1));
    assert_eq!(
        analyze(&source.replace("a && b", "a != b"), &[], true)?,
        "reset analysis: design\n  a [1]: removable\n  b [1]: removable\n2 of 2 reset bits removable (proved together at k=1)\n"
    );
    let both = format!("#![allow(block_reset_signal)]\n{source}")
        .replace("(clk)", "(clk, rst)")
        .replace("a && b", "a != b");
    assert_eq!(rewrite(&both, &[])?, both.replace(" = false;", ";"));
    Ok(())
}

#[test]
fn stalls_require_a_proof_not_just_a_bounded_pass() -> Result<()> {
    let source = r#"pub block pipe(clk, advance: bool, v: bool, x: u8) -> (bool, u8) {
    reg ready: bool = false;
    reg saved: u8 = u8:0;
    if advance { ready := v; }
    if advance && v { saved := x; }
    (ready && advance, saved)
}
prove_validity!(pipe, { x when v, out.1 when out.0 });
"#;
    let short = ["--max-depth=1"];
    let open = analyze(source, &short, false)?;
    assert!(open.contains("saved [8]: keep (inconclusive:"), "{open}");
    assert!(open.ends_with("0 of 9 reset bits removable\n"), "{open}");
    // An inconclusive trial must not leave a partial source file behind.
    assert_eq!(
        analyze(source, &["--max-depth=1", "--bx-out=out.bx"], false)?,
        open
    );
    let lemma = source.replace("x when v", "x when v, state saved when ready");
    let closed = analyze(&lemma, &short, true)?;
    assert_eq!(rewrite(&lemma, &short)?, lemma.replace(" = u8:0;", ";"));
    assert!(
        closed.ends_with("8 of 9 reset bits removable (proved together at k=1)\n"),
        "{closed}"
    );
    let deeper = analyze(source, &["--max-depth=2"], true)?;
    assert!(
        deeper.ends_with("8 of 9 reset bits removable (proved together at k=2)\n"),
        "{deeper}"
    );
    let (_, error) = run(
        tempfile::tempdir()?.path(),
        source,
        "bx-analyze-resets",
        &["--mode=bmc"],
        false,
    )?;
    assert!(error.contains("--mode"), "{error}");
    Ok(())
}

#[test]
fn invalid_inputs_and_reasserted_reset_are_not_ignored() -> Result<()> {
    // The reset edit alone is harmless under identical drives, but this
    // reversed enable exposes invalid input differences on a later cycle.
    let leaky = PIPE.replace("ready := v;", "ready := !v;").replace(
        "if v { data_q := reset_candidate(x); }",
        "data_q := reset_candidate(x);",
    );
    let identical = leaky.replace("x when v, ", "");
    assert!(analyze(&identical, &[], true)?.contains("data_q [16]: removable"));
    let retained = analyze(&leaky, &[], true)?;
    assert!(
        retained.contains("data_q [16]: keep (counterexample)"),
        "{retained}"
    );

    // The cold reset edge is not sampled, but a later one is. The extra
    // observation on that edge makes the unreset payload visible.
    let warm = format!("#![allow(block_reset_signal)]\n{PIPE}")
        .replace("pipe(clk,", "pipe(clk, rst,")
        .replace("valid: ready,", "valid: ready || rst,");
    for polarity in ["--reset-active-low=false", "--reset-active-low=true"] {
        assert_eq!(analyze(&warm, &[polarity], true)?, retained);
    }
    Ok(())
}

#[test]
fn a_hidden_difference_can_reach_a_valid_output_later() -> Result<()> {
    let source = r#"pub block delayed(clk, v: bool, x: u8) -> (bool, u8) {
    reg phase: u2 = u2:0;
    reg saved: u8 = u8:0;
    if phase != u2:3 { phase := phase + u2:1; }
    if v { saved := x; }
    (phase == u2:3, saved)
}
prove_validity!(delayed, { x when v, out.1 when out.0 });
"#;
    let early = analyze(source, &["--max-depth=3"], false)?;
    assert!(early.contains("saved [8]: keep (inconclusive:"), "{early}");
    let witness = analyze(source, &["--max-depth=4"], true)?;
    assert!(
        witness.contains("saved [8]: keep (counterexample)"),
        "{witness}"
    );
    let overwritten = source.replace("if v { saved := x; }", "saved := if v { x } else { u8:0 };");
    let proved = analyze(&overwritten, &[], true)?;
    assert!(proved.contains("saved [8]: removable"), "{proved}");
    Ok(())
}

#[test]
fn state_is_reproved_across_the_edit_not_assumed() -> Result<()> {
    let source = r#"pub block gated(clk, v: bool, x: u8) -> (bool, u8) {
    reg ready: bool = true;
    reg started: bool = false;
    reg saved: u8 = u8:0;
    ready := v;
    started := true;
    saved := x;
    (ready && started, saved)
}
prove_validity!(gated, { x when v, out.1 when out.0 });
"#;
    let masked = analyze(source, &[], true)?;
    assert!(masked.contains("saved [8]: removable"), "{masked}");
    // At cycle 0 ready is true but started is false. Only the lemma
    // observes saved. It holds in the original but not after removing reset.
    let lemma = source.replace("x when v", "x when v, state saved when ready");
    run(
        tempfile::tempdir()?.path(),
        &lemma,
        "bx-prove-validity",
        &[],
        true,
    )?;
    let retained = analyze(&lemma, &[], true)?;
    assert!(
        retained.contains("saved [8]: keep (counterexample)"),
        "{retained}"
    );
    Ok(())
}

#[test]
fn removing_reset_exposes_an_unchecked_read_on_the_reset_edge() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"#![allow(block_reset_signal)]
extern fn lookup(i: bool) -> bool;
pub block design(clk, rst) -> bool {
    reg q: bool = false;
    q := lookup(rst);
    q
}
"#;
    let linked = r#"package linked
fn lookup(i: bits[1] id=1) -> bits[1] {
  table: bits[1][1] = literal(value=[0], id=2)
  ret value: bits[1] = array_index(table, indices=[i], assumed_in_bounds=true, id=3)
}
"#;
    let flags = ["--link-ir=lookup.ir"];
    // Index one is out of bounds only during reset. The edited register
    // commits that arbitrary result instead of loading the reset constant.
    fs::write(dir.path().join("lookup.ir"), linked)?;
    let (marked, _) = run(dir.path(), source, "bx-analyze-resets", &flags, true)?;
    assert!(marked.contains("q [1]: keep (counterexample)"), "{marked}");
    fs::write(
        dir.path().join("lookup.ir"),
        linked.replace(", assumed_in_bounds=true", ""),
    )?;
    let (clamped, _) = run(dir.path(), source, "bx-analyze-resets", &flags, true)?;
    assert!(clamped.contains("q [1]: removable"), "{clamped}");
    Ok(())
}

#[test]
fn linked_effects_are_not_silently_dropped_from_observation() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = r#"extern block observer(clk, x: bool) -> bool;
pub block design(clk) -> bool {
    reg q: bool = false;
    q := true;
    let y = observer(q);
    y
}
"#;
    let linked = r#"package linked
block observer(clk: clock, x: bits[1], out: bits[1]) {
  x: bits[1] = input_port(name=x, id=1)
  cover.2: () = cover(x, label="event", id=2)
  zero: bits[1] = literal(value=0, id=3)
  out: () = output_port(zero, name=out, id=4)
}
"#;
    let flags = ["--link-ir=linked.ir", "--top=design"];
    fs::write(dir.path().join("linked.ir"), linked)?;
    let (_, error) = run(dir.path(), source, "bx-analyze-resets", &flags, false)?;
    assert!(error.contains("traces or coverage events"), "{error}");
    // With no event the edited bit cannot affect the constant output.
    let pure = linked
        .lines()
        .filter(|line| !line.contains("cover.2"))
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(dir.path().join("linked.ir"), pure)?;
    let (report, _) = run(dir.path(), source, "bx-analyze-resets", &flags, true)?;
    assert!(report.contains("q [1]: removable"), "{report}");
    Ok(())
}

#[test]
fn scopes_removals_to_the_selected_block_and_preserves_assertions() -> Result<()> {
    let source = r#"block child(clk, x: bool) -> bool {
    reg child_q: bool = false;
    child_q := x;
    child_q
}
pub block design(clk, x: bool) -> bool {
    let y = child(x);
    reg saved: bool = false;
    if x { saved := false; }
    assert!(!saved, "cleared");
    y
}
"#;
    // Only the assertion observes the changed power-up bit. Do not check
    // just the data outputs or accidentally analyze the child register.
    assert_eq!(
        analyze(source, &[], true)?,
        "reset analysis: design\n  saved [1]: keep (counterexample)\n0 of 1 reset bits removable\n"
    );
    assert_eq!(rewrite(source, &[])?, source);
    let resetless = source.replace("saved: bool = false", "saved: bool");
    assert_eq!(
        analyze(&resetless, &[], true)?,
        "reset analysis: design\n0 of 0 reset bits removable\n"
    );
    Ok(())
}
