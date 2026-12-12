// SPDX-License-Identifier: Apache-2.0

#![cfg(unix)]

use std::ffi::OsStr;
use std::fmt::Write;
#[cfg(target_os = "linux")]
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::process::Command;

use prost::Message;
use xlsynth_g8r::aig::{AigBitVector, GateBuilder, GateBuilderOptions, SequentialGateFn};
use xlsynth_g8r::aig_serdes::g8r::{emit_g8r, encode_g8r_binary};
use xlsynth_g8r::block2sequential::block_ir_to_sequential_gate_fn_with_controls;
use xlsynth_g8r::gatify::ir2gate::GatifyOptions;
use xlsynth_g8r::liberty::model::library_to_proto;
use xlsynth_g8r::liberty::parser::parse_liberty_files;
use xlsynth_g8r::liberty_proto::Library;
use xlsynth_g8r::netlist::io::read_gv_from_str;
use xlsynth_g8r::test_utils::{interesting_ir_roundtrip_cases, load_interesting_ir_roundtrip_case};
use xlsynth_test_helpers::compare_golden_text;

/// Writes the Liberty fixtures and returns the protobuf library.
fn fixture(dir: &Path) -> anyhow::Result<Library> {
    let raw = dir.join("cells.lib");
    std::fs::write(
        &raw,
        r#"library(test) {
        capacitive_load_unit(1, pf);
        cell(BUF) { area: 1; pin(A) { direction: input; }
            pin(Y) { direction: output; function: "A"; } }
        cell(INV) { area: 1; pin(A) { direction: input; }
            pin(Y) { direction: output; function: "!A"; } }
        cell(DFF) { area: 2; pin(D) { direction: input; } pin(CLK) { clock: true; }
            pin(Q) { direction: output; function: "IQ"; }
            ff(IQ,IQN) { clocked_on: "CLK"; next_state: "D"; } }
        cell(DFFN) { area: 3; pin(D) { direction: input; } pin(CLK) { clock: true; }
            pin(QN) { direction: output; function: "IQN"; }
            ff(IQ,IQN) { clocked_on: "CLK"; next_state: "D"; } }
    }"#,
    )?;
    let mut library = parse_liberty_files(&[&raw]).map_err(anyhow::Error::msg)?;
    library.reference_buffer_cell = Some("BUF".into());
    library.default_output_load = Some(0.004);
    let library = library_to_proto(library)?;
    std::fs::write(dir.join("cells.proto"), library.encode_to_vec())?;
    Ok(library)
}

/// Builds the CLI invocation while keeping all external tools explicit.
fn command(dir: &Path, input: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"));
    command
        .arg("g8r2gv")
        .arg(input)
        .arg("--mapper=abc")
        // These structural fixtures intentionally have no timing tables.
        .arg("--g8r-resize=false")
        .arg("--liberty")
        .arg(dir.join("cells.lib"))
        .arg("--liberty-proto")
        .arg(dir.join("cells.proto"))
        .arg("--abc-path")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/testdata/fake_abc.py"))
        .env("NO_COLOR", "1")
        .env_remove("RUST_LOG");
    command
}

#[test]
fn mapper_specific_options_reject_explicit_mismatches_before_reading_design() -> anyhow::Result<()>
{
    for (flags, expected) in [
        (
            vec!["--liberty", "unused.lib"],
            "--liberty requires the ABC mapper (--mapper abc with --liberty)",
        ),
        (
            vec!["--abc-path", "unused"],
            "--abc-path requires the ABC mapper (--mapper abc with --liberty)",
        ),
        (
            vec!["--mapper=native", "--abc-path", "unused"],
            "--abc-path requires the ABC mapper (--mapper abc with --liberty)",
        ),
        (
            vec!["--mapper=native", "--liberty", "unused.lib"],
            "--liberty requires the ABC mapper (--mapper abc with --liberty)",
        ),
        (
            vec![
                "--mapper=abc",
                "--liberty",
                "unused.lib",
                "--strategy=delay",
            ],
            "--strategy requires --mapper native",
        ),
        (
            vec![
                "--mapper=abc",
                "--liberty",
                "unused.lib",
                "--fanout-opt=false",
            ],
            "--fanout-opt requires --mapper native",
        ),
        (
            vec![
                "--mapper=abc",
                "--liberty",
                "unused.lib",
                "--area-recovery=false",
            ],
            "--area-recovery requires --mapper native",
        ),
    ] {
        for (command, input) in [("g8r2gv", "unused.g8r"), ("bx2gv", "unused.bx")] {
            let r = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
                .args([command, input, "--liberty-proto", "unused.proto"])
                .args(&flags)
                .output()?;
            assert!(!r.status.success());
            assert_eq!(
                String::from_utf8(r.stderr)?,
                format!("xlsynth-driver: {command}: {expected}\n")
            );
        }
    }
    Ok(())
}

#[test]
fn shared_signatures_accept_both_serializations_and_preserve_ports() {
    for case in interesting_ir_roundtrip_cases() {
        let design =
            SequentialGateFn::from_gate_fn(load_interesting_ir_roundtrip_case(case).gate_fn);
        let dir = tempfile::tempdir().unwrap();
        fixture(dir.path()).unwrap();
        let mut results = Vec::new();
        for (extension, bytes) in [
            ("g8r", emit_g8r(&design).unwrap().into_bytes()),
            ("g8rbin", encode_g8r_binary(&design).unwrap()),
        ] {
            let input = dir.path().join(format!("input.{extension}"));
            std::fs::write(&input, bytes).unwrap();
            let result = command(dir.path(), &input).output().unwrap();
            assert!(
                result.status.success(),
                "{}: {}",
                case.name,
                String::from_utf8_lossy(&result.stderr)
            );
            assert!(result.stderr.is_empty());
            let text = String::from_utf8(result.stdout).unwrap();
            let parsed = read_gv_from_str(&text).unwrap();
            let actual = parsed.modules[0]
                .ports
                .iter()
                .map(|p| {
                    (
                        parsed.interner.resolve(p.name).unwrap().to_owned(),
                        p.width.map_or(1, |(a, b)| (a - b + 1) as usize),
                    )
                })
                .collect::<Vec<_>>();
            let expected = design
                .inputs
                .iter()
                .map(|id| {
                    let p = &design.transition.inputs[id.index()];
                    (p.name.clone(), p.get_bit_count())
                })
                .chain(design.outputs.iter().map(|id| {
                    let p = &design.transition.outputs[id.index()];
                    (p.name.clone(), p.get_bit_count())
                }))
                .filter(|(_, width)| *width != 0)
                .collect::<Vec<_>>();
            assert_eq!(actual, expected, "{}", case.name);
            assert!(parsed.modules[0].instances.is_empty());
            results.push(text);
        }
        assert_eq!(results[0], results[1]);
    }
}

#[test]
fn protobuf_output_shared_with_stderr_fails_before_mapping() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    // The destination check must run before the driver tries to load this
    // input.
    let input = dir.path().join("missing.g8r");
    let pb = dir.path().join("mapped.pb");
    let diagnostics = dir.path().join("diagnostics.json");
    let mut expected_stderr = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
        .arg("--version")
        .env("NO_COLOR", "1")
        .env("RUST_LOG", "info")
        .output()?
        .stderr;
    expected_stderr.extend_from_slice(
        b"xlsynth-driver: g8r2gv: protobuf netlist output must not refer to stderr\n",
    );
    for named_output in [false, true] {
        let stderr = std::fs::File::create(&pb)?;
        let mut cmd = command(dir.path(), &input);
        if named_output {
            cmd.arg("--output").arg(&pb);
        } else {
            // Reproduce shell redirection to the same open file: >mapped.pb
            // 2>&1.
            cmd.args(["--netlist-format", "pb"])
                .stdout(stderr.try_clone()?);
        }
        let rejected = cmd
            .arg("--diagnostics-out")
            .arg(&diagnostics)
            .env("RUST_LOG", "info")
            .stderr(stderr)
            .output()?;
        assert_eq!(rejected.status.code(), Some(1));
        assert!(rejected.stdout.is_empty());
        assert_eq!(std::fs::read(&pb)?, expected_stderr);
        assert!(!diagnostics.try_exists()?);
    }
    Ok(())
}

#[test]
fn boundary_registers_script_constraints_and_diagnostics() {
    let mut builder = GateBuilder::new("top".into(), GateBuilderOptions::no_opt());
    let a = builder.add_input("a".into(), 2);
    let and = builder.add_and_binary(*a.get_lsb(0), *a.get_lsb(1));
    builder.add_output(
        "y".into(),
        AigBitVector::from_lsb_is_index_0(&[and, and.negate()]),
    );
    let design = SequentialGateFn::from_gate_fn(builder.build());
    let dir = tempfile::tempdir().unwrap();
    fixture(dir.path()).unwrap();
    let input = dir.path().join("input.g8r");
    std::fs::write(&input, emit_g8r(&design).unwrap()).unwrap();
    let script = dir.path().join("passes.abc");
    std::fs::write(&script, "&get -n; &nf; &put\n# no trailing newline").unwrap();
    let diagnostics = dir.path().join("diagnostics.json");
    let abc_stdout = dir.path().join("abc.stdout");
    let abc_stderr = dir.path().join("abc.stderr");
    let map = || {
        let mut cmd = command(dir.path(), &input);
        cmd.args([
            "--add-clk-port",
            "clk",
            "--flop-inputs",
            "--flop-outputs",
            "--module-name",
            "mapped_top",
            "--register-cell",
            "DFFN",
            "--output-load-ff",
            "7",
        ])
        .arg("--abc-script")
        .arg(&script)
        .arg("--diagnostics-out")
        .arg(&diagnostics)
        .arg("--abc-stdout-out")
        .arg(&abc_stdout)
        .arg("--abc-stderr-out")
        .arg(&abc_stderr);
        cmd
    };
    let mut cmd = map();
    cmd.env("XLSYNTH_TEST_ABC_STDOUT", "elapsed: 0.01s\n")
        .env("XLSYNTH_TEST_ABC_STDERR", "peak memory: 100\n");
    let result = cmd.output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(result.stderr.is_empty());
    compare_golden_text(
        &String::from_utf8(result.stdout.clone()).unwrap(),
        "tests/g8r2gv_boundary.golden.v",
    );
    assert_eq!(
        std::fs::read_to_string(&abc_stdout).unwrap(),
        "elapsed: 0.01s\n"
    );
    assert_eq!(
        std::fs::read_to_string(&abc_stderr).unwrap(),
        "peak memory: 100\n"
    );
    let first_diagnostics = std::fs::read(&diagnostics).unwrap();
    // Raw tool logs may vary between otherwise identical invocations. Neither
    // the netlist nor the diagnostics JSON should change with them.
    let repeated = cmd
        .env("XLSYNTH_TEST_ABC_STDOUT", "elapsed: 0.02s\n")
        .env("XLSYNTH_TEST_ABC_STDERR", "peak memory: 200\n")
        .output()
        .unwrap();
    assert!(
        repeated.status.success(),
        "{}",
        String::from_utf8_lossy(&repeated.stderr)
    );
    assert!(repeated.stderr.is_empty());
    assert_eq!(result.stdout, repeated.stdout);
    assert_eq!(first_diagnostics, std::fs::read(&diagnostics).unwrap());
    assert_eq!(
        std::fs::read_to_string(&abc_stdout).unwrap(),
        "elapsed: 0.02s\n"
    );
    assert_eq!(
        std::fs::read_to_string(&abc_stderr).unwrap(),
        "peak memory: 200\n"
    );
    let mut json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&diagnostics).unwrap()).unwrap();
    json["executable"] = "<abc>".into();
    json["raw_liberty_files"] = serde_json::json!(["<liberty>"]);
    compare_golden_text(
        &(serde_json::to_string_pretty(&json).unwrap() + "\n"),
        "tests/g8r2gv_diagnostics.golden.txt",
    );

    std::fs::remove_file(&diagnostics).unwrap();
    let binary = cmd.args(["--netlist-format", "pb"]).output().unwrap();
    assert!(
        binary.status.success(),
        "{}",
        String::from_utf8_lossy(&binary.stderr)
    );
    assert!(binary.stderr.is_empty());
    assert_eq!(first_diagnostics, std::fs::read(&diagnostics).unwrap());
    let pb = dir.path().join("mapped.pb");
    for (flag, filename, format_args, expected) in [
        ("-o", OsStr::new("mapped.pb"), &[][..], &binary.stdout),
        (
            "--output",
            OsStr::new("mapped.proto"),
            &[][..],
            &binary.stdout,
        ),
        // The default macOS filesystem only accepts UTF-8 filenames.
        #[cfg(target_os = "linux")]
        (
            "--output",
            OsStr::from_bytes(b"mapped-\xff.proto"),
            &[][..],
            &binary.stdout,
        ),
        (
            "--output",
            OsStr::new("verilog.pb"),
            &["--netlist-format", "gv"][..],
            &result.stdout,
        ),
    ] {
        let path = dir.path().join(filename);
        let named = map()
            .arg(flag)
            .arg(&path)
            .args(format_args)
            .output()
            .unwrap();
        assert!(
            named.status.success(),
            "{filename:?}: {}",
            String::from_utf8_lossy(&named.stderr)
        );
        assert!(named.stdout.is_empty(), "{filename:?}");
        assert_eq!(&std::fs::read(path).unwrap(), expected, "{filename:?}");
    }
    let restored = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
        .arg("pb2gv")
        .arg(&pb)
        .output()
        .unwrap();
    assert!(
        restored.status.success(),
        "{}",
        String::from_utf8_lossy(&restored.stderr)
    );
    assert_eq!(result.stdout, restored.stdout);
}

#[test]
fn explicit_controls_and_clock_validation() {
    let design = block_ir_to_sequential_gate_fn_with_controls(
        r#"package controls
top block top(clk: clock, rst: bits[1], data: bits[2], en: bits[1], out: bits[2]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  reg state(bits[2], reset_value=3)
  rst: bits[1] = input_port(name=rst, id=1)
  data: bits[2] = input_port(name=data, id=2)
  en: bits[1] = input_port(name=en, id=3)
  q: bits[2] = register_read(register=state, id=4)
  d: () = register_write(data, register=state, load_enable=en, reset=rst, id=5)
  out: () = output_port(q, name=out, id=6)
}
"#,
        GatifyOptions::all_opts_disabled(),
    )
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    fixture(dir.path()).unwrap();
    let input = dir.path().join("input.g8rbin");
    std::fs::write(&input, encode_g8r_binary(&design).unwrap()).unwrap();
    let result = command(dir.path(), &input).output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let parsed = read_gv_from_str(&String::from_utf8(result.stdout).unwrap()).unwrap();
    assert_eq!(parsed.modules[0].instances.len(), 2);
    let rejected = command(dir.path(), &input)
        .args(["--add-clk-port", "other"])
        .output()
        .unwrap();
    assert_eq!(rejected.status.code(), Some(1));
    assert!(rejected.stdout.is_empty());
    assert_eq!(
        String::from_utf8(rejected.stderr).unwrap(),
        "xlsynth-driver: g8r2gv: --add-clk-port 'other' does not match the stored design clock 'clk'\n"
    );
}

#[test]
fn cleanup_registers_is_opt_in_and_merges_duplicate_state() {
    let design = block_ir_to_sequential_gate_fn_with_controls(
        r#"package duplicates
top block top(clk: clock, data: bits[1], out: bits[2]) {
  reg first(bits[1])
  reg second(bits[1])
  data: bits[1] = input_port(name=data, id=1)
  q0: bits[1] = register_read(register=first, id=2)
  q1: bits[1] = register_read(register=second, id=3)
  d0: () = register_write(data, register=first, id=4)
  d1: () = register_write(data, register=second, id=5)
  value: bits[2] = concat(q0, q1, id=6)
  out: () = output_port(value, name=out, id=7)
}
"#,
        GatifyOptions::all_opts_disabled(),
    )
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    fixture(dir.path()).unwrap();
    let input = dir.path().join("input.g8r");
    std::fs::write(&input, emit_g8r(&design).unwrap()).unwrap();
    for (cleanup, expected_registers) in [(false, 2), (true, 1)] {
        let mut cmd = command(dir.path(), &input);
        if cleanup {
            cmd.arg("--cleanup-registers");
        }
        let result = cmd.output().unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(result.stderr.is_empty());
        let parsed = read_gv_from_str(&String::from_utf8(result.stdout).unwrap()).unwrap();
        let module = &parsed.modules[0];
        // This design is all wires and registers, so no combinational cell can
        // hide a missing cleanup or an accidental polarity-repair inverter.
        assert_eq!(module.instances.len(), expected_registers);
        for instance in &module.instances {
            assert_eq!(parsed.interner.resolve(instance.type_name), Some("DFF"));
        }
        let output = module
            .ports
            .iter()
            .find(|p| parsed.interner.resolve(p.name) == Some("out"))
            .unwrap();
        assert_eq!(output.width, Some((1, 0)));
    }
}

#[test]
fn defaults_resolve_independently_and_invalid_options_fail_cleanly() {
    let mut builder = GateBuilder::new("top".into(), GateBuilderOptions::no_opt());
    let a = builder.add_input("a".into(), 1);
    builder.add_output("y".into(), a);
    let design = SequentialGateFn::from_gate_fn(builder.build());
    let dir = tempfile::tempdir().unwrap();
    let library = fixture(dir.path()).unwrap();
    let input = dir.path().join("input.g8r");
    std::fs::write(&input, emit_g8r(&design).unwrap()).unwrap();
    for (missing_driver, missing_load, flags) in [
        (true, false, vec!["--driving-cell", "BUF"]),
        (false, true, vec!["--output-load-ff", "9"]),
        (
            true,
            true,
            vec!["--driving-cell", "BUF", "--output-load-ff", "9"],
        ),
    ] {
        let mut lib = library.clone();
        if missing_driver {
            lib.reference_buffer_cell = None;
        }
        if missing_load {
            lib.default_output_load = None;
            lib.units = None;
        }
        std::fs::write(dir.path().join("cells.proto"), lib.encode_to_vec()).unwrap();
        let result = command(dir.path(), &input).args(flags).output().unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let missing = command(dir.path(), &input).output().unwrap();
        assert_eq!(missing.status.code(), Some(1));
        assert!(missing.stdout.is_empty());
    }
    std::fs::write(dir.path().join("cells.proto"), library.encode_to_vec()).unwrap();
    let mut errors = String::new();
    for flags in [
        vec!["--output-load-ff", "0"],
        vec!["--output-load-ff", "NaN"],
        vec!["--driving-cell", "INV"],
        vec!["--flop-inputs"],
    ] {
        let result = command(dir.path(), &input).args(&flags).output().unwrap();
        assert_eq!(result.status.code(), Some(1));
        assert!(result.stdout.is_empty());
        writeln!(
            errors,
            "{}\n{}",
            flags.join(" "),
            String::from_utf8(result.stderr).unwrap()
        )
        .unwrap();
    }
    compare_golden_text(
        &format!("{}\n", errors.trim_end()),
        "tests/g8r2gv_errors.golden.txt",
    );
    assert!(
        !command(dir.path(), &input)
            .args(["--timeout-seconds", "0"])
            .output()
            .unwrap()
            .status
            .success()
    );

    let output = dir.path().join("mapped.pb");
    let alias = dir.path().join("alias");
    let new_output = dir.path().join("new.pb");
    std::fs::write(&output, b"original contents").unwrap();
    std::fs::hard_link(&output, &alias).unwrap();
    for (destination, flag, sidecar) in [
        (&output, "--diagnostics-out", &output),
        (&output, "--abc-stdout-out", &alias),
        (&output, "--abc-stderr-out", &alias),
        (&new_output, "--diagnostics-out", &new_output),
    ] {
        let rejected = command(dir.path(), &input)
            .arg("--output")
            .arg(destination)
            .arg(flag)
            .arg(sidecar)
            .output()
            .unwrap();
        assert_eq!(rejected.status.code(), Some(1), "{flag}");
        assert!(rejected.stdout.is_empty(), "{flag}");
        assert_eq!(
            String::from_utf8(rejected.stderr).unwrap(),
            format!(
                "xlsynth-driver: g8r2gv: {flag} and --output must name different destinations\n"
            )
        );
        assert_eq!(
            std::fs::read(&output).unwrap(),
            b"original contents",
            "{flag}"
        );
    }
    assert!(!new_output.try_exists().unwrap());

    let diagnostics = dir.path().join("diagnostics.json");
    std::fs::write(&diagnostics, b"original diagnostics").unwrap();
    let rejected = command(dir.path(), &input)
        .arg("--output")
        .arg(dir.path())
        .arg("--diagnostics-out")
        .arg(&diagnostics)
        .output()
        .unwrap();
    assert_eq!(rejected.status.code(), Some(1));
    assert!(rejected.stdout.is_empty());
    assert_eq!(std::fs::read(diagnostics).unwrap(), b"original diagnostics");
}

#[test]
fn physical_outputs_cannot_overwrite_mapper_inputs() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let source = root.join("mapper-input");
    std::fs::write(&source, b"original")?;
    std::fs::hard_link(&source, root.join("overlay.def"))?;
    // Validate the destinations before loading any design or invoking ABC.
    for flag in ["--abc-script", "--abc-path"] {
        let out = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
            .current_dir(root)
            .args([
                "g8r2gv",
                "unused.g8r",
                "--mapper=abc",
                "--liberty=unused.lib",
                "--liberty-proto=unused.proto",
                flag,
                "./mapper-input",
                "--floorplan-def=unused.def",
                "--tech-lef=unused.tech.lef",
                "--cell-lef=unused.lef",
                "--physical-config=unused.json",
                "--output-def=overlay.def",
            ])
            .output()?;
        let err = String::from_utf8(out.stderr)?;
        assert!(!out.status.success() && out.stdout.is_empty());
        assert!(err.contains("--output-def aliases input"), "{flag}: {err}");
        assert_eq!(std::fs::read(&source)?, b"original");
    }
    Ok(())
}

/// Both native mapping tests use the same single inverter and vary the
/// library, strategy, and output anchor independently.
fn write_inverter(root: &Path) -> anyhow::Result<()> {
    let mut builder = GateBuilder::new("m".into(), GateBuilderOptions::no_opt());
    let a = builder.add_input("a".into(), 1);
    builder.add_output(
        "y".into(),
        AigBitVector::from_lsb_is_index_0(&[a.get_lsb(0).negate()]),
    );
    let design = SequentialGateFn::from_gate_fn(builder.build());
    let g8r = emit_g8r(&design).map_err(anyhow::Error::msg)?;
    std::fs::write(root.join("input.g8r"), g8r)?;
    Ok(())
}

fn inverter_command(root: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"));
    cmd.current_dir(root).args([
        "g8r2gv",
        "input.g8r",
        "--module-name=m",
        "--liberty-proto=cells.proto",
    ]);
    cmd
}

const INVERTER_FLOORPLAN: &[&str] = &[
    "--floorplan-def=pins.def",
    "--tech-lef=tech.lef",
    "--cell-lef=cells.lef",
    "--physical-config=rc.json",
];

#[test]
fn area_mapping_places_the_final_graph_without_enabling_resizing() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fixture(root)?;
    write_inverter(root)?;
    std::fs::write(
        root.join("pins.def"),
        r#"DESIGN m ;
UNITS DISTANCE MICRONS 100 ;
DIEAREA ( 0 0 ) ( 500 100 ) ;
ROW R example 0 0 N DO 5 BY 1 STEP 100 0 ;
PINS 2 ;
- a + FIXED ( 0 50 ) N ;
- y + FIXED ( 500 50 ) S ;
END PINS
END DESIGN"#,
    )?;
    std::fs::write(
        root.join("tech.lef"),
        "UNITS DATABASE MICRONS 100 ; END UNITS SITE example SIZE 1 BY 1 ; END example",
    )?;
    std::fs::write(
        root.join("cells.lef"),
        r#"MACRO INV
CLASS CORE ; SIZE 1 BY 1 ; SITE example ;
PIN A PORT LAYER signal ; RECT 0 0 0.1 1 ; END END A
PIN Y PORT LAYER signal ; RECT 0.8 0 1 1 ; END END Y
END INV"#,
    )?;
    std::fs::write(root.join("rc.json"), r#"{"capacitance_ff_per_um":0.5}"#)?;
    let run = |extra: &[&str]| {
        inverter_command(root)
            .arg("--strategy=area")
            .args(extra)
            .output()
    };
    let stock = run(&[])?;
    assert!(
        stock.status.success(),
        "{}",
        String::from_utf8_lossy(&stock.stderr)
    );
    let place = |extra: &[&str]| run(&[INVERTER_FLOORPLAN, extra].concat());
    let placed = place(&["--output-def=placed.def", "--output-spef=estimated.spef"])?;
    assert!(
        placed.status.success(),
        "{}",
        String::from_utf8_lossy(&placed.stderr)
    );
    assert_eq!(stock.stdout, placed.stdout);
    assert!(std::fs::read_to_string(root.join("placed.def"))?.contains(" INV + PLACED"));
    assert!(std::fs::read_to_string(root.join("estimated.spef"))?.contains(" O *D INV"));
    let bad = place(&["-o", "shared", "--output-def=./shared"])?;
    assert!(!bad.status.success() && !root.join("shared").exists());
    let source = root.join("input.g8r");
    let original = std::fs::read(&source)?;
    let alias = place(&["--output-spef=./input.g8r"])?;
    assert!(!alias.status.success());
    assert!(String::from_utf8_lossy(&alias.stderr).contains("aliases input"));
    assert_eq!(std::fs::read(source)?, original);
    Ok(())
}

/// INV1 is faster at small loads. INV2 wins as the wire load grows.
fn write_inverter_library(root: &Path) -> anyhow::Result<()> {
    let mut lib = String::from(
        r#"library(test) {
        capacitive_load_unit(1, pf);
        lu_table_template(delay) { variable_1: input_net_transition;
            variable_2: total_output_net_capacitance;
            index_1("0,1"); index_2("0,1"); }"#,
    );
    std::fs::write(
        root.join("tech.lef"),
        "UNITS DATABASE MICRONS 100 ; END UNITS SITE tile SIZE 1 BY 1 ; END tile",
    )?;
    let mut lef = String::new();
    for (name, area, function, sense, delay) in [
        ("BUF", "1", "A", "positive_unate", "2,3"),
        ("INV1", "1", "!A", "negative_unate", "0.1,5"),
        ("INV2", "1.01", "!A", "negative_unate", "0.5,1"),
    ] {
        lib.push_str(&format!(
            r#"
cell({name}) {{ area: {area};
  pin(A) {{ direction: input; capacitance: 0.01; }}
  pin(Y) {{ direction: output; function: "{function}";
    timing() {{ related_pin: "A"; timing_sense: {sense};
      cell_rise(delay) {{ values("{delay}", "{delay}"); }}
      cell_fall(delay) {{ values("{delay}", "{delay}"); }}
      rise_transition(delay) {{ values("0.1,0.2", "0.1,0.2"); }}
      fall_transition(delay) {{ values("0.1,0.2", "0.1,0.2"); }}
    }}
  }}
}}"#
        ));
        lef.push_str(&format!(
            r#"MACRO {name}
CLASS CORE ; SIZE 1 BY 1 ; SITE tile ;
PIN A PORT LAYER signal ; RECT 0 0 0.1 1 ; END END A
PIN Y PORT LAYER signal ; RECT 0.9 0 1 1 ; END END Y
END {name}
"#
        ));
    }
    lib.push('}');
    let raw = root.join("cells.lib");
    std::fs::write(&raw, lib)?;
    let mut library = parse_liberty_files(&[&raw]).map_err(anyhow::Error::msg)?;
    library.default_output_load = Some(0.01);
    library.reference_buffer_cell = Some("BUF".into());
    std::fs::write(
        root.join("cells.proto"),
        library_to_proto(library)?.encode_to_vec(),
    )?;
    std::fs::write(root.join("cells.lef"), lef)?;
    Ok(())
}

/// Moving one output anchor across the die crosses the delay curves of
/// two inverters. Only the normal post-map resize should change the cell.
#[test]
fn default_native_mapping_resizes_with_wire_load_only_after_assembly() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    write_inverter(root)?;
    write_inverter_library(root)?;
    let floorplan = |output_x: u32| {
        format!(
            r#"DESIGN m ;
UNITS DISTANCE MICRONS 100 ;
DIEAREA ( 0 0 ) ( 1000 100 ) ;
ROW R tile 0 0 N DO 5 BY 1 STEP 100 0 ;
PINS 2 ;
- a + FIXED ( 0 50 ) W ;
- y + FIXED ( {output_x} 50 ) E ;
END PINS
END DESIGN"#
        )
    };
    let pins = root.join("pins.def");
    std::fs::write(&pins, floorplan(100))?;
    std::fs::write(root.join("rc.json"), r#"{"capacitance_ff_per_um":100}"#)?;
    let invoke = |extra: &[&str], logging: bool| -> anyhow::Result<String> {
        let filter = if logging {
            "xlsynth_driver::physical=info"
        } else {
            "error"
        };
        let output = inverter_command(root)
            .env("RUST_LOG", filter)
            .args(extra)
            .output()?;
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stderr = String::from_utf8(output.stderr)?;
        let active = extra.iter().any(|s| s.starts_with("--floorplan-def="));
        assert_eq!(
            stderr.contains("physical placement verified"),
            logging && active,
            "{stderr}"
        );
        if logging && active {
            assert!(stderr.contains("movable_cells=1 fixed_cells=0 io_bits=2 estimated_nets=1"));
        }
        Ok(String::from_utf8(output.stdout)?)
    };
    let run = |extra: &[&str]| invoke(extra, false);
    let inputs = std::fs::read_dir(root)?.count();
    let stock = run(&[])?;
    assert!(stock.contains("INV1 "), "{stock}");
    assert_eq!(invoke(&[], true)?, stock);
    // A shared kit configuration alone must never activate physical mode.
    assert_eq!(
        run(&[
            "--tech-lef=missing.tech.lef",
            "--cell-lef=missing.cells.lef",
            "--physical-config=missing.json",
        ])?,
        stock
    );
    let place = |extra: &[&str]| run(&[INVERTER_FLOORPLAN, extra].concat());
    assert_eq!(place(&[])?, stock);
    std::fs::write(&pins, floorplan(1000))?;
    let fixed = place(&["--g8r-resize=false"])?;
    assert_eq!(fixed, stock);
    let physical = place(&[])?;
    assert!(physical.contains("INV2 "), "{physical}");
    assert_eq!(invoke(INVERTER_FLOORPLAN, true)?, physical);
    assert_eq!(std::fs::read_dir(root)?.count(), inputs);

    // Independent sidecars must serialize the accepted master even when
    // requested separately. No export can influence the resize decision.
    let def = "--output-def=placed.def";
    let spef = "--output-spef=estimate.spef";
    assert_eq!(place(&[def])?, physical);
    let placement = std::fs::read_to_string(root.join("placed.def"))?;
    assert!(placement.contains(" INV2 + PLACED"));
    assert!(!root.join("estimate.spef").try_exists()?);
    std::fs::remove_file(root.join("placed.def"))?;
    assert_eq!(place(&[spef])?, physical);
    let estimate = std::fs::read_to_string(root.join("estimate.spef"))?;
    assert!(estimate.contains(" O *D INV2"));
    assert!(!root.join("placed.def").try_exists()?);
    std::fs::remove_file(root.join("estimate.spef"))?;
    assert_eq!(place(&[def, spef])?, physical);
    assert_eq!(std::fs::read_to_string(root.join("placed.def"))?, placement);
    assert_eq!(
        std::fs::read_to_string(root.join("estimate.spef"))?,
        estimate
    );
    assert_eq!(run(&[])?, stock);
    Ok(())
}
