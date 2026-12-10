// SPDX-License-Identifier: Apache-2.0

mod testdata;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::process::Output;
#[cfg(unix)]
use std::{os::fd::OwnedFd, os::unix::net::UnixStream, process::Stdio};

use xlsynth_g8r::aig_serdes::g8r::load_gate_fn_from_path;
use xlsynth_g8r::aig_serdes::load_aiger_auto::load_aiger_auto_from_path;
use xlsynth_g8r::aig_sim::gate_sim::PreparedGateSim;
use xlsynth_g8r::gate_builder::GateBuilderOptions;
use xlsynth_g8r::test_utils::structurally_equivalent;
use xlsynth_pir::IrBits;

fn cone_liberty() -> PathBuf {
    testdata::path("netlist2aig_test/cone.textproto")
}

fn run_gv2aig(netlist_path: &Path, liberty_path: &Path) -> (tempfile::TempDir, PathBuf, Output) {
    run_netlist2aig("gv2aig", netlist_path, Some(liberty_path), None)
}

fn run_ugv2aig(netlist_path: &Path) -> (tempfile::TempDir, PathBuf, Output) {
    run_netlist2aig("ugv2aig", netlist_path, None, None)
}

fn run_netlist2aig(
    command_name: &str,
    netlist_path: &Path,
    liberty_path: Option<&Path>,
    module_name: Option<&str>,
) -> (tempfile::TempDir, PathBuf, Output) {
    run_netlist2aig_with_options(
        command_name,
        netlist_path,
        liberty_path,
        module_name,
        None,
        &[],
    )
}

fn run_netlist2aig_with_options(
    command_name: &str,
    netlist_path: &Path,
    liberty_path: Option<&Path>,
    module_name: Option<&str>,
    boundaries_text: Option<&str>,
    extra_args: &[&str],
) -> (tempfile::TempDir, PathBuf, Output) {
    let driver = env!("CARGO_BIN_EXE_xlsynth-driver");
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let out_path = temp_dir.path().join("out.aag");

    let mut command = Command::new(driver);
    command
        .arg(command_name)
        .arg("--netlist")
        .arg(netlist_path)
        .arg("--aiger-out")
        .arg(out_path.as_os_str());

    if let Some(module_name) = module_name {
        command.arg("--module_name").arg(module_name);
    }

    if let Some(liberty_path) = liberty_path {
        command.arg("--liberty_proto").arg(liberty_path);
    }
    if let Some(boundaries_text) = boundaries_text {
        let boundaries_path = temp_dir.path().join("boundaries.json");
        std::fs::write(&boundaries_path, boundaries_text).expect("write boundaries");
        command
            .arg("--cone_boundary_file")
            .arg(boundaries_path.as_os_str());
    }
    command.args(extra_args);

    let output = command
        .output()
        .expect("netlist-to-AIG invocation should run");
    (temp_dir, out_path, output)
}

fn assert_success(output: &Output) {
    assert!(
        output.status.success(),
        "netlist conversion failed: status={:?}\nstdout={}\nstderr={}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
fn gv2aig_emits_parseable_aiger() {
    let liberty_path = testdata::path("netlist2aig_test/parseable_aiger.textproto");
    let netlist_path = testdata::path("netlist2aig_test/parseable_aiger.v");

    let (_temp_dir, out_path, output) = run_gv2aig(&netlist_path, &liberty_path);
    assert_success(&output);

    let loaded = load_aiger_auto_from_path(&out_path, GateBuilderOptions::no_opt())
        .expect("load liberty-backed aiger");
    assert!(
        !loaded.gate_fn.gates.is_empty(),
        "expected non-empty GateFn"
    );
}

#[test]
fn gv2g8r_emits_native_text_and_optional_binary() {
    let directory = tempfile::tempdir().unwrap();
    let netlist =
        testdata::path("netlist2aig_test/gv2g8r_emits_native_text_and_optional_binary/and2.gv");
    let liberty = cone_liberty();

    let text_path = directory.path().join("and2.g8r");
    let binary_path = directory.path().join("and2.g8rbin");
    let output = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
        .arg("gv2g8r")
        .arg("--netlist")
        .arg(&netlist)
        .arg("--liberty_proto")
        .arg(&liberty)
        .arg("--bin-out")
        .arg(&binary_path)
        // Exercise the previous spelling retained as a compatibility alias.
        .arg("--collapse_sequential")
        .arg("false")
        .output()
        .unwrap();
    assert_success(&output);
    std::fs::write(&text_path, output.stdout).unwrap();
    for output_path in [text_path, binary_path] {
        let graph = load_gate_fn_from_path(&output_path).unwrap();
        let mut simulator = PreparedGateSim::new(&graph);
        for bits in 0..4 {
            assert_eq!(
                simulator.eval_outputs(&[
                    IrBits::make_ubits(1, bits & 1).unwrap(),
                    IrBits::make_ubits(1, (bits >> 1) & 1).unwrap(),
                ]),
                vec![IrBits::make_ubits(1, (bits & 1) & ((bits >> 1) & 1)).unwrap()]
            );
        }
    }
}

#[cfg(unix)]
#[test]
fn gv2g8r_writes_binary_before_clean_broken_pipe_exit() {
    let directory = tempfile::tempdir().unwrap();
    let netlist =
        testdata::path("netlist2aig_test/gv2g8r_emits_native_text_and_optional_binary/and2.gv");
    let liberty = cone_liberty();
    let binary_path = directory.path().join("and2.g8rbin");

    // Closing the peer before spawning makes the first stdout write fail with
    // BrokenPipe without depending on process scheduling or pipe capacity.
    let (peer, stdout) = UnixStream::pair().unwrap();
    drop(peer);
    let stdout: OwnedFd = stdout.into();
    let output = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
        .arg("gv2g8r")
        .arg("--netlist")
        .arg(&netlist)
        .arg("--liberty_proto")
        .arg(&liberty)
        .arg("--bin-out")
        .arg(&binary_path)
        .stdout(Stdio::from(stdout))
        .output()
        .unwrap();
    assert_success(&output);
    let graph = load_gate_fn_from_path(&binary_path).unwrap();
    assert_eq!(graph.inputs.len(), 2);
    assert_eq!(graph.outputs.len(), 1);
}

#[test]
fn gv2aig_load_enable_feedback_requires_opt_in() {
    let liberty_path =
        testdata::path("netlist2aig_test/load_enable_feedback_requires_opt_in.textproto");
    let netlist_path = testdata::path("netlist2aig_test/load_enable_feedback_requires_opt_in.v");

    let (_default_dir, _default_path, default_output) = run_gv2aig(&netlist_path, &liberty_path);
    assert!(!default_output.status.success());
    assert_eq!(
        String::from_utf8_lossy(&default_output.stderr),
        include_str!("golden/gv2aig_sequential_cells_disabled.golden.txt")
    );

    let (_feedback_dir, _feedback_path, feedback_output) = run_netlist2aig_with_options(
        "gv2aig",
        &netlist_path,
        Some(&liberty_path),
        None,
        None,
        &["--collapse_sequential_cells", "true"],
    );
    assert!(!feedback_output.status.success());
    assert_eq!(
        String::from_utf8_lossy(&feedback_output.stderr),
        include_str!("golden/gv2aig_load_enable_feedback.golden.txt")
    );

    let (_enabled_dir, enabled_path, enabled_output) = run_netlist2aig_with_options(
        "gv2aig",
        &netlist_path,
        Some(&liberty_path),
        None,
        None,
        &[
            "--collapse_sequential_cells",
            "true",
            "--collapse_load_enable_feedback",
        ],
    );
    assert_success(&enabled_output);
    let loaded = load_aiger_auto_from_path(&enabled_path, GateBuilderOptions::no_opt())
        .expect("load AIGER with collapsed load-enable feedback");
    let mut sim = PreparedGateSim::new(&loaded.gate_fn);
    for data in 0..=1 {
        for enable in 0..=1 {
            let outputs = sim.eval_outputs(&[
                IrBits::make_ubits(1, data).unwrap(),
                IrBits::make_ubits(1, enable).unwrap(),
                IrBits::make_ubits(1, 0).unwrap(),
            ]);
            assert_eq!(outputs, vec![IrBits::make_ubits(1, data & enable).unwrap()]);
        }
    }
}

#[test]
fn ugv2aig_emits_parseable_aiger_for_structural_assigns() {
    let netlist_path = testdata::path("netlist2aig_test/parseable_aiger_for_structural_assigns.v");

    let (_temp_dir, out_path, output) = run_ugv2aig(&netlist_path);
    assert_success(&output);

    let loaded = load_aiger_auto_from_path(&out_path, GateBuilderOptions::no_opt())
        .expect("load structural assign aiger");
    assert!(
        !loaded.gate_fn.gates.is_empty(),
        "expected non-empty GateFn"
    );
}

#[test]
fn ugv2aig_supports_vector_xor() {
    let netlist_path = testdata::path("netlist2aig_test/vector_xor.v");

    let (_temp_dir, out_path, output) = run_ugv2aig(&netlist_path);
    assert_success(&output);
    load_aiger_auto_from_path(&out_path, GateBuilderOptions::no_opt())
        .expect("load vector xor aiger");
}

#[test]
fn ugv2aig_supports_bus_slice_assembly() {
    let netlist_path = testdata::path("netlist2aig_test/bus_slice_assembly.v");

    let (_temp_dir, out_path, output) = run_ugv2aig(&netlist_path);
    assert_success(&output);
    load_aiger_auto_from_path(&out_path, GateBuilderOptions::no_opt())
        .expect("load bus slice assembly aiger");
}

#[test]
fn ugv2aig_supports_bare_literal_tieoff_resize() {
    let netlist_path = testdata::path("netlist2aig_test/bare_literal_tieoff_resize.v");

    let (_temp_dir, out_path, output) = run_ugv2aig(&netlist_path);
    assert_success(&output);
    load_aiger_auto_from_path(&out_path, GateBuilderOptions::no_opt())
        .expect("load literal tie-off structural aiger");
}

#[test]
fn ugv2aig_supports_declarations_after_assigns() {
    let netlist_path = testdata::path("netlist2aig_test/declarations_after_assigns.v");

    let (_temp_dir, out_path, output) = run_ugv2aig(&netlist_path);
    assert_success(&output);
    load_aiger_auto_from_path(&out_path, GateBuilderOptions::no_opt())
        .expect("load declarations-after-assigns structural aiger");
}

#[test]
fn ugv2aig_supports_acyclic_overlapping_slice_dependencies() {
    let netlist_path = testdata::path("netlist2aig_test/acyclic_overlapping_slice_dependencies.v");

    let (_temp_dir, out_path, output) = run_ugv2aig(&netlist_path);
    assert_success(&output);
    load_aiger_auto_from_path(&out_path, GateBuilderOptions::no_opt())
        .expect("load overlapping-slice structural aiger");
}

#[test]
fn ugv2aig_supports_ascending_packed_range_selects() {
    let netlist_path = testdata::path("netlist2aig_test/ascending_packed_range_selects.v");

    let (_temp_dir, out_path, output) = run_ugv2aig(&netlist_path);
    assert_success(&output);
    load_aiger_auto_from_path(&out_path, GateBuilderOptions::no_opt())
        .expect("load ascending-range structural aiger");
}

#[test]
fn ugv2aig_rejects_mixed_width_bitwise_ops() {
    let netlist_path = testdata::path("netlist2aig_test/mixed_width_bitwise_ops.v");

    let (_temp_dir, _out_path, output) = run_ugv2aig(&netlist_path);
    assert!(
        !output.status.success(),
        "mixed-width bitwise ops should fail\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("exact-width bitwise operands"),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
fn ugv2aig_scopes_port_lookup_to_selected_module() {
    let netlist_path = testdata::path("netlist2aig_test/scopes_port_lookup_to_selected_module.v");

    let (_temp_dir, out_path, output) =
        run_netlist2aig("ugv2aig", &netlist_path, None, Some("top"));
    assert_success(&output);
    load_aiger_auto_from_path(&out_path, GateBuilderOptions::no_opt())
        .expect("load selected-module structural aiger");
}

#[test]
fn ugv2aig_rejects_cycles() {
    let netlist_path = testdata::path("netlist2aig_test/cycles.v");

    let (_temp_dir, _out_path, output) = run_ugv2aig(&netlist_path);
    assert!(
        !output.status.success(),
        "cycle should fail\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("dependency cycle") || stderr.contains("unresolved recursion"),
        "unexpected stderr: {}",
        stderr
    );
}

#[test]
fn gv2aig_supports_preserved_wiring_assigns() {
    let liberty_path = testdata::path("netlist2aig_test/preserved_wiring_assigns.textproto");
    let netlist_path = testdata::path("netlist2aig_test/preserved_wiring_assigns.v");

    let (_temp_dir, out_path, output) = run_gv2aig(&netlist_path, &liberty_path);
    assert_success(&output);
    load_aiger_auto_from_path(&out_path, GateBuilderOptions::no_opt())
        .expect("load liberty-backed preserved assign aiger");
}

#[test]
fn gv2aig_requires_liberty() {
    let source = testdata::path("netlist2aig_test/passthrough.v");
    let (_dir, _path, output) = run_netlist2aig("gv2aig", &source, None, None);
    assert_eq!(output.status.code(), Some(2));
    assert_eq!(
        String::from_utf8_lossy(&output.stderr),
        include_str!("goldens/gv2aig_requires_liberty.golden.txt")
    );
}

#[test]
fn aig2ugv_output_roundtrips_through_ugv2aig() {
    let dir = tempfile::tempdir().unwrap();
    let input_path = dir.path().join("input.aag");
    std::fs::write(
        &input_path,
        r#"aag 3 2 0 1 1
2
4
6
6 2 5
i0 a
i1 b
o0 y
c
"#,
    )
    .unwrap();
    let emitted = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
        .arg("aig2ugv")
        .arg(&input_path)
        .args(["--module-name", "top"])
        .output()
        .unwrap();
    assert_success(&emitted);
    let ugv = dir.path().join("emitted.v");
    std::fs::write(&ugv, emitted.stdout).unwrap();
    let (_output_dir, output_path, output) = run_ugv2aig(&ugv);
    assert_success(&output);
    let original = load_aiger_auto_from_path(&input_path, GateBuilderOptions::no_opt()).unwrap();
    let rebuilt = load_aiger_auto_from_path(&output_path, GateBuilderOptions::no_opt()).unwrap();
    assert!(structurally_equivalent(&original.gate_fn, &rebuilt.gate_fn));
}

#[test]
fn gv2aig_boundaries_select_named_inputs_and_outputs() {
    let netlist_path =
        testdata::path("netlist2aig_test/boundaries_select_named_inputs_and_outputs.v");
    let boundaries_text = r#"
{
  "sources": [
    "value=input_port:a"
  ],
  "sinks": [
    "result=output_port:y"
  ]
}
"#;

    let (_temp_dir, out_path, output) = run_netlist2aig_with_options(
        "gv2aig",
        &netlist_path,
        Some(&cone_liberty()),
        None,
        Some(boundaries_text),
        &[],
    );
    assert_success(&output);
    let loaded = load_aiger_auto_from_path(&out_path, GateBuilderOptions::no_opt())
        .expect("load extracted AIGER");
    assert_eq!(
        loaded
            .gate_fn
            .inputs
            .iter()
            .map(|input| input.name.as_str())
            .collect::<Vec<_>>(),
        vec!["value_0", "value_1"]
    );
    assert_eq!(
        loaded
            .gate_fn
            .outputs
            .iter()
            .map(|output| output.name.as_str())
            .collect::<Vec<_>>(),
        vec!["result_0", "result_1"]
    );
    let mut sim = PreparedGateSim::new(&loaded.gate_fn);
    for value in 0..=3 {
        let outputs = sim.eval_outputs(&[
            IrBits::make_ubits(1, value & 1).unwrap(),
            IrBits::make_ubits(1, (value >> 1) & 1).unwrap(),
        ]);
        assert_eq!(
            outputs,
            vec![
                IrBits::make_ubits(1, (value & 1) ^ 1).unwrap(),
                IrBits::make_ubits(1, ((value >> 1) & 1) ^ 1).unwrap(),
            ]
        );
    }
}

#[test]
fn gv2aig_default_and_cone_cli_match_regexp_boundary_file() {
    let netlist_path =
        testdata::path("netlist2aig_test/default_and_cone_cli_match_regexp_boundary_file.v");
    let boundaries_text = r#"
{
  "sources": ["input_port:enable", "input_port_regex:data_[0-9]{1,2}"],
  "sinks": ["output_port:result_1", "output_port_regex:result_2"]
}
"#;
    let (_file_dir, file_path, file_output) = run_netlist2aig_with_options(
        "gv2aig",
        &netlist_path,
        Some(&cone_liberty()),
        None,
        Some(boundaries_text),
        &[],
    );
    assert_success(&file_output);
    let (_default_dir, default_path, default_output) = run_gv2aig(&netlist_path, &cone_liberty());
    assert_success(&default_output);
    let (_cli_dir, cli_path, cli_output) = run_netlist2aig_with_options(
        "gv2aig",
        &netlist_path,
        Some(&cone_liberty()),
        None,
        None,
        &[
            "--cone_sources",
            "input_port:enable",
            "--cone_sources",
            "input_port_regex:data_[0-9]{1,2}",
            "--cone_sinks",
            "output_port:result_1",
            "--cone_sinks",
            "output_port_regex:result_2",
        ],
    );
    assert_success(&cli_output);
    let file_aig = std::fs::read(file_path).unwrap();
    assert_eq!(file_aig, std::fs::read(cli_path).unwrap());
    assert_eq!(file_aig, std::fs::read(default_path).unwrap());
}
