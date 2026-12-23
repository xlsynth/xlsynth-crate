// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::Path;
use std::process::Command;

use prost::Message;
use prost_reflect::{DescriptorPool, DynamicMessage};
use serde_json::json;
use xlsynth_pir::block_hoist::{HoistSpec, PortBinding, hoist_paths};
use xlsynth_pir::instance_path::ScopedInstancePath;
use xlsynth_pir::ir::IrFormat;
use xlsynth_pir::ir_parser::Parser;

const DRIVER: &str = env!("CARGO_BIN_EXE_xlsynth-driver");

const PIPELINE: &str = r#"package design

block delay(clk: clock, v: bits[8], out: bits[8]) {
  reg q(bits[8])
  v: bits[8] = input_port(name=v, id=1)
  prev: bits[8] = register_read(register=q, id=2)
  w: () = register_write(v, register=q, id=3)
  out: () = output_port(prev, name=out, id=4)
}

block pipeline(clk: clock, x: bits[8], out: bits[8]) {
  instantiation a(block=delay, source_name=first, kind=block)
  instantiation b(block=delay, source_name=last, kind=block)
  x: bits[8] = input_port(name=x, id=5)
  a_in: () = instantiation_input(x, instantiation=a, port_name=v, id=6)
  a_out: bits[8] = instantiation_output(instantiation=a, port_name=out, id=7)
  b_in: () = instantiation_input(a_out, instantiation=b, port_name=v, id=8)
  b_out: bits[8] = instantiation_output(instantiation=b, port_name=out, id=9)
  out: () = output_port(b_out, name=out, id=10)
}
"#;

#[test]
fn explicit_top_selects_an_unmarked_pir_hierarchy() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(root.join("src.ir"), PIPELINE)?;
    fs::write(
        root.join("hoists.textproto"),
        r#"hoists {
            target { path: "first" }
            ports { instance_port: "v" external: true }
            ports { instance_port: "out" external: true }
        }
        hoists {
            target { path: "last" }
            ports { instance_port: "v" external: true }
            ports { instance_port: "out" external: true }
        }"#,
    )?;
    let args = [
        "ir-block-hoist",
        "src.ir",
        "--logic-top=logic_top",
        "--hoists=hoists.textproto",
        "--output-dir=out",
    ];
    let error = run(root, &args).unwrap_err();
    assert!(error.to_string().contains("--top"), "{error}");
    assert!(!root.join("out").exists());

    let args = [&args[..], &["--top=pipeline"]].concat();
    run(root, &args)?;
    let logic = fs::read_to_string(root.join("out/logic_top.block.ir"))?;
    let manifest = fs::read(root.join("out/manifest.json"))?;
    run(root, &args)?;
    assert_eq!(
        fs::read_to_string(root.join("out/logic_top.block.ir"))?,
        logic
    );
    assert_eq!(fs::read(root.join("out/manifest.json"))?, manifest);
    assert_eq!(fs::read_to_string(root.join("src.ir"))?, PIPELINE);
    assert_eq!(fs::read_dir(root.join("out"))?.count(), 2);

    let input = json!({"type":"bits[8]", "direction":"input", "width":8});
    let output = json!({"type":"bits[8]", "direction":"output", "width":8});
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&manifest)?,
        json!({
            "version":5, "top":"logic_top",
            "models":{
                "delay":{"clock":"clk", "ports":{"v":input,"out":output}},
                "pipeline":{"clock":"clk", "ports":{"x":input,"out":output}},
            },
            "modules":{"logic_top":{
                "model":"pipeline", "logic_ports":[], "output_drivers":{"out":"b__out"},
                "instances":[
                    {"instance_path":"first", "path":["a"], "model":"delay", "clock":{"clk":"clk"},
                     "connections":{"v":"x","out":"a__out"}},
                    {"instance_path":"last", "path":["b"], "model":"delay", "clock":{"clk":"clk"},
                     "connections":{"v":"a__out","out":"b__out"}}
                ]
            }}
        })
    );
    let pkg = Parser::new(&logic).parse_and_verify_package()?;
    let top = pkg.get_top_block().unwrap();
    assert!(top.instantiations.is_empty());
    assert_eq!(top.clock_port_name(), Some("clk"));
    assert_eq!(top.ports.len(), 1);
    let sv = run(root, &["block2sv", "out/logic_top.block.ir"])?;
    let module = xlsynth_vastly::compile_pipeline_module(std::str::from_utf8(&sv)?).unwrap();
    assert!(module.combo.input_ports.is_empty());
    assert!(module.combo.output_ports.is_empty());
    Ok(())
}

#[test]
fn hoist_outputs_cannot_overwrite_the_package_or_specification() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let hoists = r#"hoists {
        target { path: "first" }
        emit_block: "delay_impl"
        ports { instance_port: "v" external: true }
        ports { instance_port: "out" hoisted_port: "delayed" }
    }"#;
    for (input, spec) in [
        ("delay_impl.block.ir", "hoists.textproto"),
        ("input.ir", "manifest.json"),
    ] {
        fs::write(root.join(input), PIPELINE)?;
        fs::write(root.join(spec), hoists)?;
        let error = run(
            root,
            &[
                "ir-block-hoist",
                input,
                "--top=pipeline",
                "--logic-top=core",
                "--output-dir=.",
                "--hoists",
                spec,
            ],
        )
        .unwrap_err();
        assert!(error.to_string().contains("overwrite"), "{error}");
        assert_eq!(fs::read_to_string(root.join(input))?, PIPELINE);
        assert_eq!(fs::read_to_string(root.join(spec))?, hoists);
        assert!(!root.join("core.block.ir").exists());
    }
    Ok(())
}

#[test]
fn hoist_named_paths_and_emit_both_levels() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(
        root.join("filters.bx"),
        r#"
block delay<W: u32>(clk, x: uN[W]) -> uN[W] {
    reg q: uN[W];
    q := x;
    q
}
pub block delta(clk, x: u8) -> u8 {
    #[instance_name("first_delay")]
    let recent = delay<8>(x);
    let previous = delay<8>(recent);
    x - previous
}
"#,
    )?;
    fs::write(
        root.join("combine.bx"),
        r#"
use filters;
pub block combine(clk, x: u8, y: u8) -> (u8, u8) {
    #[instance_name("lhs")]
    let a = filters::delta(x);
    #[instance_name("rhs")]
    let b = filters::delta(y);
    (a, a + b)
}
"#,
    )?;
    fs::write(
        root.join("hoists.textproto"),
        r#"
hoists {
  target { path: "lhs" }
  emit_block: "delta_impl"
  ports { instance_port: "x" external: true }
  ports { instance_port: "out" hoisted_port: "lhs_result" }
}
hoists {
  target { path: "rhs" }
  emit_block: "delta_impl"
  ports { instance_port: "x" external: true }
  ports { instance_port: "out" hoisted_port: "rhs_result" }
}
hoists {
  target { scope { source_file: "filters.bx" block_name: "delta" } path: "first_delay" }
  ports { instance_port: "x" external: true }
  ports { instance_port: "out" hoisted_port: "first_result" }
}
"#,
    )?;
    let original = run(root, &["bx2ir", "combine.bx"])?;
    fs::write(root.join("combine.ir"), &original)?;
    run(
        root,
        &[
            "ir-block-hoist",
            "combine.ir",
            "--logic-top=combined",
            "--output-dir=out",
            "--hoists=hoists.textproto",
        ],
    )?;
    let out = root.join("out");
    assert_eq!(fs::read(root.join("combine.ir"))?, original);
    // Ordinary code generation uses the requested hardware names even when
    // the BX result bindings have different names.
    let sv = String::from_utf8(run(root, &["block2sv", "combine.ir"])?)?;
    for name in ["lhs", "rhs", "first_delay", "previous"] {
        assert!(sv.contains(&format!(" {name} (")), "{sv}");
    }
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(out.join("manifest.json"))?)?;
    assert_eq!(manifest["version"], 5);
    let modules = &manifest["modules"];
    assert_eq!(modules.as_object().unwrap().len(), 2);
    let combined = &modules["combined"];
    let instances = combined["instances"].as_array().unwrap();
    assert_eq!(instances.len(), 2);
    // The left result feeds the adder and passes through to the first output.
    assert_eq!(combined["output_drivers"], json!({}));
    assert_eq!(
        combined["logic_ports"],
        json!(["lhs_result", "out_0", "out_1", "rhs_result"])
    );
    for (inst, (name, input)) in instances.iter().zip([("lhs", "x"), ("rhs", "y")]) {
        assert_eq!(inst["instance_path"], name);
        assert_eq!(inst["path"], json!([name]));
        assert_eq!(inst["emitted_block"], "delta_impl");
        assert_eq!(
            inst["connections"],
            json!({"x": input, "out": format!("{name}_result")})
        );
    }
    // The same input drives the external delay and the local subtraction.
    assert_eq!(
        modules["delta_impl"]["logic_ports"],
        json!(["first_result", "out", "x"])
    );
    let delay = &modules["delta_impl"]["instances"][0];
    assert_eq!(
        delay["connections"],
        json!({"x": "x", "out": "first_result"})
    );
    assert_eq!(delay["instance_path"], "first_delay");
    assert_eq!(delay["path"], json!(["first_delay"]));
    assert!(delay.get("emitted_block").is_none());
    let delta_sv = String::from_utf8(run(root, &["block2sv", "out/delta_impl.block.ir"])?)?;
    assert!(delta_sv.contains("module delta_impl("));
    let sv = String::from_utf8(run(root, &["block2sv", "out/combined.block.ir"])?)?;
    let module = xlsynth_vastly::compile_pipeline_module(&sv).unwrap();
    assert_eq!(module.module_name, "combined");
    assert_eq!(module.combo.input_ports.len(), 2);
    assert_eq!(module.combo.output_ports.len(), 2);
    let mut runner = xlsynth_vastly::FixtureRunner::new(&module).unwrap();
    let ports = runner.port_bindings();
    let lhs = ports.input_with_width("lhs_result", 8).unwrap();
    let rhs = ports.input_with_width("rhs_result", 8).unwrap();
    let cycle = runner
        .step_cycle_with_drive(&mut [], |drive| {
            drive.set_u64(&lhs, 7)?;
            drive.set_u64(&rhs, 4)
        })
        .unwrap();
    assert_eq!(cycle.outputs["out_0"].to_u64_if_known(), Some(7));
    assert_eq!(cycle.outputs["out_1"].to_u64_if_known(), Some(11));
    Ok(())
}

#[test]
fn source_paths_select_all_iterations_under_one_channel() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    // Only the first bias receives the channel input directly. Its
    // feedthrough must still occupy element zero of the requested array.
    let source = RGB_PIPELINE.replace("transform(value + u8:1)", "transform(value)");
    let external = RED_BIAS_HOIST.replace(r#"hoisted_port: "bias_input""#, "external: true");
    let error = hoist_rgb(dir.path(), &source, &external).unwrap_err();
    assert!(
        error.to_string().contains("red.step.bias.x")
            && error.to_string().contains("cannot be external"),
        "{error}"
    );
    assert!(!dir.path().join("out").exists());

    let manifest = hoist_rgb(dir.path(), &source, RED_BIAS_HOIST)?;
    let instances = manifest["modules"]["mixer"]["instances"]
        .as_array()
        .unwrap();
    assert_eq!(instances.len(), 3);
    for (i, op) in instances.iter().enumerate() {
        assert_eq!(op["instance_path"], "red.step.bias");
        assert_eq!(op["path"], json!(["red", format!("step_{i}"), "bias"]));
        assert_eq!(op["replica_shape"], json!([3]));
        assert_eq!(op["replica_indices"], json!([i]));
        assert_eq!(
            op["connections"],
            json!({
                "x": {"port": "bias_input", "indices": [i]},
                "out": {"port": "bias_output", "indices": [i]}
            })
        );
    }

    // The sibling and unannotated channels retain the complete transform.
    let text = fs::read_to_string(dir.path().join("out/mixer.block.ir"))?;
    let package = Parser::new(&text).parse_and_validate_package().unwrap();
    let top = package.get_top_block().unwrap();
    assert_eq!(top.instantiations.len(), 3);
    // One mixer, two channel variants, two transform variants and two leaves.
    assert_eq!(package.members.len(), 7);
    for channel in &top.instantiations {
        let body = package.get_block(&channel.block).unwrap();
        assert_eq!(body.instantiations.len(), 3);
        for step in &body.instantiations {
            let transform = package.get_block(&step.block).unwrap();
            let retained: Vec<_> = transform
                .instantiations
                .iter()
                .map(|i| i.name.as_str())
                .collect();
            match channel.name.as_str() {
                "red" => assert_eq!(retained, ["complement"]),
                "blue" | "green" => assert_eq!(retained, ["bias", "complement"]),
                name => panic!("unexpected channel {name}"),
            }
        }
    }
    let sv = String::from_utf8(run(dir.path(), &["block2sv", "out/mixer.block.ir"])?)?;
    assert!(sv.contains("input logic [2:0][7:0] bias_output"), "{sv}");
    Ok(())
}

#[test]
fn hoisted_arrays_preserve_direct_and_computed_links_between_replicas() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let manifest = hoist_rgb(
        dir.path(),
        r#"
block delay(clk, x: u8) -> u8 {
    reg q: u8;
    q := x;
    q
}
pub block rgb(clk, sample: u8) -> u8 {
    unroll_for! (_, value) in u32:0..u32:2 {
        unroll_for! (_, item) in u32:0..u32:2 {
            #[instance_name("tap")]
            let result = delay(item);
            result
        }(!value)
    }(sample)
}
"#,
        r#"hoists {
            target { path: "tap" }
            ports { instance_port: "x" hoisted_port: "to_taps" }
            ports { instance_port: "out" hoisted_port: "from_taps" }
        }"#,
    )?;
    let mixer = &manifest["modules"]["mixer"];
    assert_eq!(mixer["output_drivers"], json!({}));
    let taps = mixer["instances"].as_array().unwrap();
    assert_eq!(taps.len(), 4);
    for (i, tap) in taps.iter().enumerate() {
        assert_eq!(
            tap["connections"],
            json!({
                "x": {"port": "to_taps", "indices": [i / 2, i % 2]},
                "out": {"port": "from_taps", "indices": [i / 2, i % 2]},
            })
        );
    }
    let sv = String::from_utf8(run(dir.path(), &["block2sv", "out/mixer.block.ir"])?)?;
    let module = xlsynth_vastly::compile_pipeline_module(&sv).unwrap();
    let mut runner = xlsynth_vastly::FixtureRunner::new(&module).unwrap();
    let ports = runner.port_bindings();
    let sample = ports.input_with_width("sample", 8).unwrap();
    let replies = ports.input_with_width("from_taps", 32).unwrap();
    let cycle = runner
        .step_cycle_with_drive(&mut [], |drive| {
            drive.set_u64(&sample, 0x55)?;
            drive.set_u64(&replies, 0x4433_2211)
        })
        .unwrap();
    // Invert the input to each pair and forward the first reply directly.
    assert_eq!(
        cycle.outputs["to_taps"].to_u64_if_known(),
        Some(0x33dd_11aa)
    );
    assert_eq!(cycle.outputs["out"].to_u64_if_known(), Some(0x44));
    Ok(())
}

#[test]
fn replica_dimensions_follow_the_path_across_blocks() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let manifest = hoist_rgb(
        dir.path(),
        r#"
block delay(clk, x: u8) -> u8 {
    reg q: u8;
    q := x;
    q
}
block channel(clk, sample: u8) -> u8 {
    unroll_for! (_, value) in u32:4..u32:6 {
        #[instance_name("tap")]
        let delayed = delay(value + u8:1);
        delayed + u8:1
    }(sample)
}
pub block rgb(clk, samples: u8[3]) -> u8[3] {
    unroll_map! sample in samples {
        #[instance_name("lane")]
        let result = channel(sample);
        result
    }
}
"#,
        r#"hoists {
            target { path: ["lane", "tap"] }
            ports { instance_port: "x" hoisted_port: "tap_input" }
            ports { instance_port: "out" hoisted_port: "tap_output" }
        }"#,
    )?;
    let taps = manifest["modules"]["mixer"]["instances"]
        .as_array()
        .unwrap();
    assert_eq!(taps.len(), 6);
    for (i, tap) in taps.iter().enumerate() {
        let (lane, step) = (i / 2, i % 2);
        assert_eq!(
            tap["path"],
            json!([format!("lane_{lane}"), format!("tap_{step}")])
        );
        assert_eq!(tap["replica_shape"], json!([3, 2]));
        assert_eq!(tap["replica_indices"], json!([lane, step]));
        assert_eq!(
            tap["connections"],
            json!({
                "x": {"port": "tap_input", "indices": [lane, step]},
                "out": {"port": "tap_output", "indices": [lane, step]},
            })
        );
    }
    let sv = String::from_utf8(run(dir.path(), &["block2sv", "out/mixer.block.ir"])?)?;
    let module = xlsynth_vastly::compile_pipeline_module_with_top(&sv, "mixer").unwrap();
    for port in ["tap_output", "tap_input"] {
        assert_eq!(module.combo.decls[port].packed_dims, [3, 2, 8]);
    }
    let mut runner = xlsynth_vastly::FixtureRunner::new(&module).unwrap();
    let ports = runner.port_bindings();
    let samples = ports.input_with_width("samples", 24).unwrap();
    let replies = ports.input_with_width("tap_output", 48).unwrap();
    let cycle = runner
        .step_cycle_with_drive(&mut [], |drive| {
            drive.set_u64(&samples, 0x30_20_10)?;
            drive.set_u64(&replies, 0x3635_2625_1615)
        })
        .unwrap();
    // Each lane sends sample + 1, then tap[0] + 2, and returns tap[1] + 1.
    assert_eq!(
        cycle.outputs["tap_input"].to_u64_if_known(),
        Some(0x3731_2721_1711)
    );
    assert_eq!(cycle.outputs["out"].to_u64_if_known(), Some(0x37_27_17));
    Ok(())
}

#[test]
fn named_paths_survive_a_pir_round_trip() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let expected = hoist_rgb(root, RGB_PIPELINE, RED_BIAS_HOIST)?;
    let text = fs::read_to_string(root.join("rgb.ir"))?;
    for i in 0..3 {
        assert!(text.contains(&format!("source_name=step, source_replica_index=[{i}]")));
    }
    let package = Parser::new(&text).parse_and_verify_package()?;
    assert_eq!(package.emit_ir(IrFormat::Pir)?, text);

    let requests = [HoistSpec {
        target: ScopedInstancePath {
            scope: None,
            path: vec!["red".into(), "step".into(), "bias".into()],
        },
        ports: [
            ("x".into(), PortBinding::Hoisted("bias_input".into())),
            ("out".into(), PortBinding::Hoisted("bias_output".into())),
        ]
        .into(),
        emit_block: None,
    }];
    let (modules, manifest) = hoist_paths(&package, "rgb", "mixer", &requests)?;
    assert_eq!(serde_json::to_value(&manifest)?, expected);
    let mixer = &modules["mixer"];
    assert_eq!(
        mixer.emit_ir(IrFormat::Pir)?,
        fs::read_to_string(root.join("out/mixer.block.ir"))?
    );
    for (directory, lowering, format) in [
        ("xls", "desugar", IrFormat::XLS_COMPATIBLE),
        ("ffi", "as-ffi", IrFormat::XLS_COMPATIBLE_WITH_FFI),
    ] {
        run(
            root,
            &[
                "ir-block-hoist",
                "rgb.ir",
                "--logic-top=mixer",
                "--hoists=hoists.textproto",
                "--output-dir",
                directory,
                "--ir-format=xls-compatible",
                "--extension-lowering",
                lowering,
            ],
        )?;
        let dir = root.join(directory);
        let exported = fs::read_to_string(dir.join("mixer.block.ir"))?;
        assert!(!exported.contains("source_name="));
        assert!(!exported.contains("source_replica_index="));
        xlsynth::IrPackage::parse_ir(&exported, None)?;
        assert_eq!(mixer.emit_ir(format)?, exported);
        assert_eq!(fs::read_to_string(root.join("rgb.ir"))?, text);
        assert_eq!(
            fs::read(root.join("out/manifest.json"))?,
            fs::read(dir.join("manifest.json"))?
        );
    }
    Ok(())
}

#[test]
fn shared_module_and_nested_hoists_are_order_independent() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut hoists = [
        r#"hoists {
          target { path: "red" }
          emit_block: "channel_impl"
          ports { instance_port: "x" external: true }
          ports { instance_port: "out" hoisted_port: "red_result" }
        }"#,
        r#"hoists {
          target { path: "blue" }
          emit_block: "channel_impl"
          ports { instance_port: "x" external: true }
          ports { instance_port: "out" hoisted_port: "blue_result" }
        }"#,
        r#"hoists {
          target { path: ["red", "step", "bias"] }
          ports { instance_port: "x" hoisted_port: "bias_input" }
          ports { instance_port: "out" external: true }
        }"#,
        r#"hoists {
          target { path: ["blue", "step", "bias"] }
          ports { instance_port: "x" hoisted_port: "bias_input" }
          ports { instance_port: "out" external: true }
        }"#,
        r#"hoists {
          target { path: ["red", "step", "complement"] }
          ports { instance_port: "x" external: true }
          ports { instance_port: "out" hoisted_port: "inverted" }
        }"#,
        r#"hoists {
          target { path: ["blue", "step", "complement"] }
          ports { instance_port: "x" external: true }
          ports { instance_port: "out" hoisted_port: "inverted" }
        }"#,
    ];
    let manifest = hoist_rgb(dir.path(), RGB_PIPELINE, &hoists.join("\n"))?;
    hoists.reverse();
    let reversed = tempfile::tempdir()?;
    assert_eq!(
        manifest,
        hoist_rgb(reversed.path(), RGB_PIPELINE, &hoists.join("\n"))?
    );
    for file in ["out/mixer.block.ir", "out/channel_impl.block.ir"] {
        assert_eq!(
            fs::read(dir.path().join(file))?,
            fs::read(reversed.path().join(file))?
        );
    }
    let modules = &manifest["modules"];
    let channels = modules["mixer"]["instances"].as_array().unwrap();
    assert_eq!(channels.len(), 2);
    for (i, name) in ["red", "blue"].iter().enumerate() {
        assert_eq!(channels[i]["path"], json!([name]));
        assert_eq!(channels[i]["emitted_block"], "channel_impl");
        assert_eq!(channels[i]["connections"]["out"], format!("{name}_result"));
    }
    let ops = modules["channel_impl"]["instances"].as_array().unwrap();
    assert_eq!(ops.len(), 6);
    let (pairs, _) = ops.as_chunks::<2>();
    for (step, pair) in pairs.iter().enumerate() {
        for (op, name) in pair.iter().zip(["bias", "complement"]) {
            assert_eq!(op["instance_path"], format!("step.{name}"));
            assert_eq!(op["path"], json!([format!("step_{step}"), name]));
            assert!(op.get("emitted_block").is_none());
        }
        let bias = &pair[0]["connections"];
        let complement = &pair[1]["connections"];
        assert_eq!(bias["x"], json!({"port": "bias_input", "indices": [step]}));
        assert_eq!(
            complement["out"],
            json!({"port": "inverted", "indices": [step]})
        );
        // The link between the hoisted blocks bypasses the logic.
        assert!(bias["out"].is_string());
        assert_eq!(bias["out"], complement["x"]);
    }
    Ok(())
}

#[test]
fn source_paths_require_explicit_names_at_every_step() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    for path in [
        &["red", "step", "adjusted"][..],
        &["red", "step_0", "bias"],
        &["green"],
        &["green", "step", "bias"],
        &["red", "", "bias"],
    ] {
        let spec = format!(r#"hoists {{ target {{ path: {path:?} }} }}"#);
        let error = hoist_rgb(dir.path(), RGB_PIPELINE, &spec).unwrap_err();
        assert!(error.to_string().contains(&path.join(".")), "{error}");
        assert!(error.to_string().contains("#[instance_name]"), "{error}");
        assert!(!dir.path().join("out/manifest.json").exists());
    }
    Ok(())
}

#[test]
fn invalid_hoists_identify_the_spec_before_writing_outputs() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let error = hoist_rgb(dir.path(), RGB_PIPELINE, "hoists {}").unwrap_err();
    assert!(error.to_string().contains("missing target"), "{error}");
    assert!(!dir.path().join("out").exists());

    for (fields, message) in [
        ("", "missing binding"),
        (r#"emti_block: "impl""#, "emti_block"),
        (r#"emit_block: """#, "invalid logic module name"),
        (
            r#"ports { instance_port: "out" }"#,
            "hoisted_port or external: true",
        ),
        (
            r#"ports { instance_port: "out" external: false }"#,
            "hoisted_port or external: true",
        ),
        (
            r#"ports { instance_port: "out" hoisted_port: "" }"#,
            "empty hoisted_port",
        ),
        (
            r#"ports { hoisted_port: "result" }"#,
            "nonempty instance_port",
        ),
        (
            r#"ports { instance_port: "out" hoisted_port: "result" external: true }"#,
            "connection",
        ),
        (
            r#"ports { instance_port: "out" hoisted_port: "one" }
            ports { instance_port: "out" external: true }"#,
            "duplicate instance_port 'out'",
        ),
        (
            r#"ports { instance_port: "out" external: true }
            ports { instance_port: "x" external: true }"#,
            "cannot be external",
        ),
    ] {
        let spec = format!(r#"hoists {{ target {{ path: "red" }} {fields} }}"#);
        let error = hoist_rgb(dir.path(), RGB_PIPELINE, &spec).unwrap_err();
        let diagnostic = error.to_string();
        assert!(diagnostic.contains("hoists.textproto"), "{diagnostic}");
        assert!(diagnostic.contains(message), "{diagnostic}");
        assert!(!dir.path().join("out").exists());
    }
    Ok(())
}

#[test]
fn malformed_binary_hoists_do_not_write_outputs() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(root.join("src.ir"), PIPELINE)?;
    // A length-delimited hoist with a truncated payload.
    fs::write(root.join("broken.pb"), [0x0a, 0x02, 0x0a])?;
    let error = run(
        root,
        &[
            "ir-block-hoist",
            "src.ir",
            "--top=pipeline",
            "--logic-top=core",
            "--hoists=broken.pb",
            "--output-dir=out",
        ],
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("parsing hoists from 'broken.pb'"),
        "{error}"
    );
    assert!(!root.join("out").exists());
    Ok(())
}

#[test]
fn binary_and_text_hoists_produce_identical_outputs() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    hoist_rgb(root, RGB_PIPELINE, RED_BIAS_HOIST)?;
    let pool = DescriptorPool::decode(
        include_bytes!(concat!(env!("OUT_DIR"), "/block_specs.bin")).as_slice(),
    )?;
    let descriptor = pool
        .get_message_by_name("xlsynth.hoist.HoistConfig")
        .unwrap();
    let config = DynamicMessage::parse_text_format(descriptor, RED_BIAS_HOIST)?;
    fs::write(root.join("hoists.pb"), config.encode_to_vec())?;
    run(
        root,
        &[
            "ir-block-hoist",
            "rgb.ir",
            "--logic-top=mixer",
            "--hoists=hoists.pb",
            "--output-dir=binary",
        ],
    )?;
    for file in ["manifest.json", "mixer.block.ir"] {
        assert_eq!(
            fs::read(root.join("out").join(file))?,
            fs::read(root.join("binary").join(file))?
        );
    }
    Ok(())
}

const RED_BIAS_HOIST: &str = r#"hoists {
  target { path: ["red", "step", "bias"] }
  ports { instance_port: "x" hoisted_port: "bias_input" }
  ports { instance_port: "out" hoisted_port: "bias_output" }
}"#;

const RGB_PIPELINE: &str = r#"
block increment(clk, x: u8) -> u8 {
    reg q: u8;
    q := x + u8:1;
    q
}
block invert(clk, x: u8) -> u8 {
    reg q: u8;
    q := !x;
    q
}
block transform(clk, x: u8) -> u8 {
    #[instance_name("bias")]
    let adjusted = increment(x);
    #[instance_name("complement")]
    let flipped = invert(adjusted);
    flipped
}
block channel(clk, x: u8) -> u8 {
    unroll_for! (_, value) in u32:4..u32:7 {
        #[instance_name("step")]
        let updated = transform(value + u8:1);
        updated + u8:1
    }(x)
}
pub block rgb(clk, r: u8, g: u8, b: u8) -> u8 {
    #[instance_name("red")]
    let first = channel(r);
    #[instance_name("blue")]
    let second = channel(b);
    let green = channel(g);
    first + second + green
}
"#;

fn hoist_rgb(dir: &Path, source: &str, hoists: &str) -> anyhow::Result<serde_json::Value> {
    fs::write(dir.join("hoists.textproto"), hoists)?;
    fs::write(dir.join("rgb.bx"), source)?;
    let ir = run(dir, &["bx2ir", "rgb.bx"])?;
    fs::write(dir.join("rgb.ir"), ir)?;
    run(
        dir,
        &[
            "ir-block-hoist",
            "rgb.ir",
            "--logic-top=mixer",
            "--output-dir=out",
            "--hoists=hoists.textproto",
        ],
    )?;
    Ok(serde_json::from_slice(&fs::read(
        dir.join("out/manifest.json"),
    )?)?)
}

fn run(dir: &Path, args: &[&str]) -> anyhow::Result<Vec<u8>> {
    let output = Command::new(DRIVER).current_dir(dir).args(args).output()?;
    anyhow::ensure!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(output.stdout)
}
