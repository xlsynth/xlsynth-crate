// SPDX-License-Identifier: Apache-2.0

//! Tests for the gv-instance-csv driver subcommand.

mod testdata;

use flate2::read::GzDecoder;
use std::fs::File;
use std::io::Read;
use std::process::Command;

/// Returns decompressed file as string.
fn read_gzipped_csv(path: &std::path::Path) -> String {
    let f = File::open(path).unwrap();
    let mut gz = GzDecoder::new(f);
    let mut s = String::new();
    gz.read_to_string(&mut s).expect("decompress csv.gz");
    s
}

#[test]
fn test_gv_instance_csv_minimal_netlist() {
    let in_file = testdata::path("gv_instance_csv/minimal.gv");
    let out_file = tempfile::NamedTempFile::new().unwrap();
    let exe = env!("CARGO_BIN_EXE_xlsynth-driver");
    let status = Command::new(exe)
        .arg("gv-instance-csv")
        .arg("--input")
        .arg(&in_file)
        .arg("--output")
        .arg(out_file.path())
        .status()
        .expect("run driver");
    assert!(status.success(), "process failed: {status}");
    let s = read_gzipped_csv(out_file.path());
    // Header + rows: module_name,instance_name,cell_type\n
    let lines: Vec<_> = s.lines().collect();
    assert_eq!(lines.len(), 3, "should be 2 instances found plus header");
    assert_eq!(lines[0], "module_name,instance_name,cell_type");
    assert!(
        lines.iter().any(|&l| l == "test,inst1,NAND2"),
        "missing inst1"
    );
    assert!(
        lines.iter().any(|&l| l == "test,inst2,NOR2"),
        "missing inst2"
    );
}

#[test]
fn test_gv_instance_csv_feedthrough_module() {
    let in_file = testdata::path("gv_instance_csv/feedthrough.gv");
    let out_file = tempfile::NamedTempFile::new().unwrap();
    let exe = env!("CARGO_BIN_EXE_xlsynth-driver");
    let status = Command::new(exe)
        .arg("gv-instance-csv")
        .arg("--input")
        .arg(&in_file)
        .arg("--output")
        .arg(out_file.path())
        .status()
        .expect("run driver");
    assert!(status.success(), "process failed: {status}");
    let s = read_gzipped_csv(out_file.path());
    // Header + rows: module_name,instance_name,cell_type\n
    let lines: Vec<_> = s.lines().collect();
    assert_eq!(lines.len(), 3, "should be 2 instances found plus header");
    assert_eq!(lines[0], "module_name,instance_name,cell_type");
    assert!(
        lines.iter().any(|&l| l == "top,u_feed,feedthrough"),
        "missing u_feed"
    );
    assert!(
        lines.iter().any(|&l| l == "top,inst1,NAND2"),
        "missing inst1"
    );
}

#[test]
fn test_gv_instance_csv_feedthrough_module_bus() {
    let in_file = testdata::path("gv_instance_csv/feedthrough_bus.gv");
    let out_file = tempfile::NamedTempFile::new().unwrap();
    let exe = env!("CARGO_BIN_EXE_xlsynth-driver");
    let status = Command::new(exe)
        .arg("gv-instance-csv")
        .arg("--input")
        .arg(&in_file)
        .arg("--output")
        .arg(out_file.path())
        .status()
        .expect("run driver");
    assert!(status.success(), "process failed: {status}");
    let s = read_gzipped_csv(out_file.path());
    // Header + rows: module_name,instance_name,cell_type\n
    let lines: Vec<_> = s.lines().collect();
    assert_eq!(lines.len(), 3, "should be 2 instances found plus header");
    assert_eq!(lines[0], "module_name,instance_name,cell_type");
    assert!(
        lines.iter().any(|&l| l == "top_bus,u_feed,feedthrough_bus"),
        "missing u_feed"
    );
    assert!(
        lines.iter().any(|&l| l == "top_bus,inst1,NAND2"),
        "missing inst1"
    );
}
