// SPDX-License-Identifier: Apache-2.0

use flate2::{Compression, write::GzEncoder};
use std::io::Write;
use std::path::Path;
use std::process::Command;

use prost::Message;
use xlsynth_g8r::liberty::model::library_to_proto;
use xlsynth_g8r::liberty::parser::parse_liberty_files;
use xlsynth_test_helpers::compare_golden_text;

/// A timing library and one mapped buffer with two eligible strengths.
fn fixture(root: &Path) -> anyhow::Result<()> {
    let raw = root.join("cells.lib");
    std::fs::write(
        &raw,
        r#"library(test) {
        capacitive_load_unit(1, pf);
        cell(BUF1) { area: 1; pin(A) { direction: input; capacitance: 1; }
            pin(Y) { direction: output; function: "A";
                timing() { related_pin: "A"; timing_sense: positive_unate;
                    cell_rise(scalar) { values("2"); } cell_fall(scalar) { values("2"); }
                    rise_transition(scalar) { values("1"); } fall_transition(scalar) { values("1"); } } } }
        cell(BUF2) { area: 2; pin(A) { direction: input; capacitance: 2; }
            pin(Y) { direction: output; function: "A";
                timing() { related_pin: "A"; timing_sense: positive_unate;
                    cell_rise(scalar) { values("1"); } cell_fall(scalar) { values("1"); }
                    rise_transition(scalar) { values("1"); } fall_transition(scalar) { values("1"); } } } }
    }"#,
    )?;
    let mut library = parse_liberty_files(&[&raw]).map_err(anyhow::Error::msg)?;
    library.default_output_load = Some(4.0);
    let proto = root.join("cells.proto");
    std::fs::write(&proto, library_to_proto(library)?.encode_to_vec())?;
    let input = root.join("input.gv");
    std::fs::write(
        &input,
        "module m(input a, output y); BUF1 b(.A(a), .Y(y)); endmodule",
    )?;
    Ok(())
}

#[test]
fn resizes_with_proto_load_default_and_writes_verified_report() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let proto = dir.path().join("cells.proto");
    let input = dir.path().join("input.gv");
    let report = dir.path().join("report.json");
    let output = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
        .arg("gv-resize")
        .arg("--netlist")
        .arg(&input)
        .arg("--liberty_proto")
        .arg(&proto)
        .args(["--max-area-growth", "1", "--report-json"])
        .arg(&report)
        .output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    compare_golden_text(
        &String::from_utf8(output.stdout)?,
        "tests/gv_resize.golden.v",
    );
    compare_golden_text(
        &std::fs::read_to_string(&report)?,
        "tests/gv_resize_report.golden.txt",
    );
    Ok(())
}

/// Split the LEFs to exercise ordered repeatable inputs and transparent gzip.
fn physical_fixture(root: &Path) -> anyhow::Result<()> {
    fixture(root)?;
    let mut def = GzEncoder::new(
        std::fs::File::create(root.join("floor.def.gz"))?,
        Compression::default(),
    );
    def.write_all(
        br#"DESIGN m ;
UNITS DISTANCE MICRONS 100 ;
DIEAREA ( 0 0 ) ( 500 100 ) ;
ROW R generic 0 0 N DO 5 BY 1 STEP 100 0 ;
PINS 2 ;
- a + FIXED ( 0 50 ) N ;
- y + FIXED ( 500 50 ) S ;
END PINS
END DESIGN"#,
    )?;
    def.finish()?;
    std::fs::write(
        root.join("tech.lef"),
        "UNITS DATABASE MICRONS 100 ; END UNITS SITE generic SIZE 1 BY 1 ; END generic",
    )?;
    for i in [1, 2] {
        std::fs::write(
            root.join(format!("buf{i}.lef")),
            format!(
                r#"MACRO BUF{i}
CLASS CORE ; SIZE {i} BY 1 ; SITE generic ;
PIN A PORT LAYER signal ; RECT 0 0 0.1 1 ; END END A
PIN Y PORT LAYER signal ; RECT 0.8 0 1 1 ; END END Y
END BUF{i}"#
            ),
        )?;
    }
    std::fs::write(
        root.join("private.json"),
        r#"{"capacitance_ff_per_um":0.5}"#,
    )?;
    Ok(())
}

fn driver(root: &Path, physical: bool) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"));
    cmd.current_dir(root).args([
        "gv-resize",
        "--netlist=input.gv",
        "--liberty_proto=cells.proto",
        "--max-area-growth=1",
    ]);
    if physical {
        cmd.args([
            "--floorplan-def=floor.def.gz",
            "--tech-lef=tech.lef",
            "--cell-lef=buf1.lef",
            "--cell-lef=buf2.lef",
            "--physical-config=private.json",
        ]);
    }
    cmd
}

#[test]
fn physical_outputs_are_independent_read_only_views() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    physical_fixture(root)?;
    let stock = driver(root, false).output()?;
    assert!(stock.status.success());
    let absent = driver(root, false)
        .arg("--physical-config=not-found")
        .output()?;
    assert!(absent.status.success());
    assert_eq!(stock.stdout, absent.stdout);
    let mut first = None;
    for mask in 0..4 {
        let mut cmd = driver(root, true);
        let def = format!("out{mask}.def");
        let spef = format!("out{mask}.spef");
        if mask & 1 != 0 {
            cmd.arg("--output-def").arg(&def);
        }
        if mask & 2 != 0 {
            cmd.arg("--output-spef").arg(&spef);
        }
        let out = cmd.arg("--report-json=report.json").output()?;
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let json = std::fs::read_to_string(root.join("report.json"))?;
        let report: serde_json::Value = serde_json::from_str(&json)?;
        assert_eq!(report["placement"]["placed_instances"], 1);
        assert_eq!(report["placement"]["estimated_nets"], 1);
        let result = (out.stdout, json);
        assert_eq!(first.get_or_insert_with(|| result.clone()), &result);
        assert_eq!(root.join(def).exists(), mask & 1 != 0);
        assert_eq!(root.join(spef).exists(), mask & 2 != 0);
    }
    assert_eq!(
        std::fs::read(root.join("out1.def"))?,
        std::fs::read(root.join("out3.def"))?
    );
    assert_eq!(
        std::fs::read(root.join("out2.spef"))?,
        std::fs::read(root.join("out3.spef"))?
    );
    assert!(std::fs::read_to_string(root.join("out3.def"))?.contains("- b BUF2 + PLACED"));
    let estimate = std::fs::read_to_string(root.join("out3.spef"))?;
    assert!(estimate.contains("*I b:Y O *D BUF2"));
    assert!(estimate.contains("*RES\n1 b:Y y 0\n*END\n"));
    assert!(estimate.contains("*DESIGN_FLOW \"PIN_CAP NONE\""));
    Ok(())
}

#[test]
fn only_spef_requires_a_cell_driver() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    physical_fixture(root)?;
    std::fs::write(
        root.join("input.gv"),
        "module m(input a, output y); assign y=a; endmodule",
    )?;
    let def = driver(root, true).arg("--output-def=empty.def").output()?;
    assert!(
        def.status.success(),
        "{}",
        String::from_utf8_lossy(&def.stderr)
    );
    assert!(std::fs::read_to_string(root.join("empty.def"))?.contains("COMPONENTS 0 ;"));
    let spef = driver(root, true)
        .arg("--output-spef=empty.spef")
        .output()?;
    assert!(!spef.status.success());
    let error = String::from_utf8(spef.stderr)?;
    assert!(error.contains("cell-driven net"), "{error}");
    assert!(!root.join("empty.spef").exists());
    Ok(())
}

#[test]
fn redirected_netlist_cannot_append_to_an_input() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    physical_fixture(root)?;
    let input = root.join("buf2.lef");
    let original = std::fs::read(&input)?;
    let out = driver(root, true)
        .stdout(std::fs::OpenOptions::new().append(true).open(&input)?)
        .arg("--output-def=out.def")
        .output()?;
    assert!(!out.status.success());
    let err = String::from_utf8(out.stderr)?;
    assert!(err.contains("stdout aliases input"), "{err}");
    assert_eq!(std::fs::read(input)?, original);
    assert!(!root.join("out.def").exists());
    Ok(())
}

#[test]
fn bad_inputs_and_aliased_outputs_fail_without_writing() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    physical_fixture(root)?;
    let original = std::fs::read(root.join("floor.def.gz"))?;
    for args in [
        vec!["--output-def=floor.def.gz"],
        vec!["--output-def=out", "--output-spef=./out"],
        vec!["--report-json=out", "--output-spef=out"],
        vec!["--wire-capacitance-constant-ff=1"],
    ] {
        let out = driver(root, true).args(args).output()?;
        assert!(!out.status.success());
        assert!(out.stdout.is_empty());
        assert!(!root.join("out").exists());
    }
    assert_eq!(std::fs::read(root.join("floor.def.gz"))?, original);
    for flag in [
        "--output-def=out",
        "--output-spef=out",
        "--floorplan-def=floor.def.gz",
    ] {
        let out = driver(root, false).arg(flag).output()?;
        assert!(!out.status.success() && out.stdout.is_empty());
    }
    for config in [
        r#"{}"#,
        r#"{"capacitance_ff_per_um":0}"#,
        r#"{"capacitance_ff_per_um":1e999}"#,
    ] {
        std::fs::write(root.join("private.json"), config)?;
        let out = driver(root, true).arg("--output-def=out").output()?;
        assert!(!out.status.success() && out.stdout.is_empty());
        assert!(!root.join("out").exists());
    }
    Ok(())
}
