// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::Path;
use std::process::Command;

use anyhow::{Result, ensure};
use prost::Message;
use xlsynth_pir::ir::IrFormat;
use xlsynth_pir::ir_parser::Parser;

pub mod proto {
    include!(concat!(env!("OUT_DIR"), "/xlsynth.block_transforms.rs"));
}

use proto::{ReplaceConfig, Replacement, ScopedInstancePath, replacement::Implementation};

const DRIVER: &str = env!("CARGO_BIN_EXE_xlsynth-driver");
const STREAM: &str = r#"
block delay(clk, x: u8) -> u8 {
    reg q: u8;
    q := x;
    q
}
block lane<N: u32>(clk, sample: u8) -> u8 {
    unroll_for! (_, value) in u32:0..N {
        #[instance_name("tap")]
        let next_value = delay(value);
        next_value
    }(sample)
}
pub block path_pair(clk, x: u8, y: u8) -> (u8, u8) {
    #[instance_name("left")]
    let a = lane<2>(x);
    #[instance_name("right")]
    let b = lane<3>(y);
    (a, b)
}
"#;

/// An unscoped path selects every tap in both specializations. Incrementing
/// the value once per tap makes the number of replacements observable.
#[test]
fn unscoped_target_replaces_or_hoists_both_lanes() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(root.join("stream.bx"), STREAM)?;
    fs::write(
        root.join("impl.bx"),
        r#"pub block increment(clk, x: u8) -> u8 {
    reg q: u8;
    q := x + u8:1;
    q
}"#,
    )?;
    fs::write(root.join("impl.ir"), run(root, &["bx2ir", "impl.bx"])?)?;
    let input = run(root, &["bx2ir", "stream.bx", "--link-ir=impl.ir"])?;
    fs::write(root.join("stream.ir"), &input)?;
    let target = r#"{ path: ["tap"] }"#;
    fs::write(
        root.join("replace.textproto"),
        format!(r#"replacements {{ targets {target} replacement_block: "increment" }}"#),
    )?;
    let args = ["ir-block-replace", "stream.ir", "--spec=replace.textproto"];
    let output = run(root, &args)?;
    // Two disjoint flags select the same taps as the unscoped rule.
    let flags = [
        "ir-block-replace",
        "stream.ir",
        "--target=left.tap",
        "--target=path_pair/right.tap",
        "--replacement-block=increment",
    ];
    assert_eq!(run(root, &flags)?, output);
    fs::write(root.join("result.ir"), &output)?;
    let package = Parser::new(&output).parse_and_verify_package()?;
    assert_eq!(package.get_top_block().unwrap().name, "path_pair");
    let xls = run(root, &[&args[..], &["--ir-format=xls-compatible"]].concat())?;
    assert_eq!(xls, package.emit_ir(IrFormat::XLS_COMPATIBLE)?);
    xlsynth::IrPackage::parse_ir(&xls, None)?;
    assert_eq!(
        evaluate(root, "result.ir")?,
        "(bits[8]:0, bits[8]:0)\n(bits[8]:1, bits[8]:1)\n(bits[8]:7, bits[8]:2)\n(bits[8]:7, bits[8]:10)\n"
    );

    let mut rules = String::new();
    for side in ["left", "right"] {
        rules.push_str(&format!(
            r#"
hoists {{
  target {{ path: "{side}" }}
  emit_block: "{side}_impl"
  ports {{ instance_port: "sample" external: true }}
  ports {{ instance_port: "out" external: true }}
}}
"#
        ));
    }
    rules.push_str(&format!(
        r#"
hoists {{
  target {target}
  ports {{ instance_port: "x" hoisted_port: "to_taps" }}
  ports {{ instance_port: "out" hoisted_port: "from_taps" }}
}}
"#
    ));
    fs::write(root.join("hoists.textproto"), rules)?;
    run(
        root,
        &[
            "ir-block-hoist",
            "stream.ir",
            "--logic-top=core",
            "--hoists=hoists.textproto",
            "--output-dir=out",
        ],
    )?;
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(root.join("out/manifest.json"))?)?;
    for (module, count) in [("left_impl", 2), ("right_impl", 3)] {
        let taps = manifest["modules"][module]["instances"].as_array().unwrap();
        assert_eq!(taps.len(), count);
        for (index, tap) in taps.iter().enumerate() {
            assert_eq!(tap["instance_path"], "tap");
            assert_eq!(tap["connections"]["out"]["indices"][0], index);
        }
    }
    assert_eq!(fs::read_to_string(root.join("stream.ir"))?, input);
    Ok(())
}

/// The first pass inserts a prelinked block with a named child. The second
/// pass selects that child and binds it to the displaced implementation.
#[test]
fn replace_a_child_introduced_by_a_previous_pass() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(
        root.join("lane.bx"),
        r#"block leaf(clk, x: u8) -> u8 {
    reg q: u8;
    q := x;
    q
}
pub block lane(clk, x: u8) -> u8 {
    #[instance_name("tap")]
    let y = leaf(x);
    y
}
"#,
    )?;
    fs::write(root.join("lane.ir"), run(root, &["bx2ir", "lane.bx"])?)?;
    fs::write(
        root.join("design.bx"),
        r#"block alternate(clk, x: u8) -> u8 {
    reg q: u8;
    q := x + u8:1;
    q
}
pub block design(clk, x: u8) -> u8 {
    #[instance_name("left")]
    let y = alternate(x);
    y
}
"#,
    )?;
    fs::write(
        root.join("design.ir"),
        run(root, &["bx2ir", "design.bx", "--link-ir=lane.ir"])?,
    )?;
    fs::write(
        root.join("parent.textproto"),
        r#"replacements { targets { path: "left" } replacement_block: "lane" }"#,
    )?;
    fs::write(
        root.join("child.textproto"),
        r#"replacements { targets { path: ["left", "tap"] } replacement_block: "alternate" }"#,
    )?;
    let first = run(
        root,
        &["ir-block-replace", "design.ir", "--spec=parent.textproto"],
    )?;
    fs::write(root.join("first.ir"), first)?;
    let second = run(
        root,
        &["ir-block-replace", "first.ir", "--spec=child.textproto"],
    )?;
    let package = Parser::new(&second).parse_and_verify_package()?;
    let left = &package.get_top_block().unwrap().instantiations[0];
    let lane = package.get_block(&left.block).unwrap();
    assert_eq!(lane.instantiations[0].block, "alternate");
    Ok(())
}

#[test]
fn unscoped_paths_match_complete_sequences_at_any_depth() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(
        root.join("design.ir"),
        r#"package design
block leaf() {}
block alternate() {}
block lane() {
  instantiation tap(block=leaf, source_name=tap, kind=block)
}
block wrapper() {
  instantiation left(block=lane, source_name=left, kind=block)
  instantiation right(block=lane, source_name=right, kind=block)
}
block other() {
  instantiation left(block=wrapper, source_name=left, kind=block)
}
top block pair() {
  instantiation left(block=lane, source_name=left, kind=block)
  instantiation nested(block=other, kind=block)
}
"#,
    )?;
    // The first "left" below nested is only a partial match. The next
    // "left" starts a complete path, while "right" breaks the sequence.
    for (scope, nested) in [("", true), (r#"scope: "pair""#, false)] {
        let target = format!(r#"{{ {scope} path: ["left", "tap"] }}"#);
        fs::write(
            root.join("replace.textproto"),
            format!(r#"replacements {{ targets {target} replacement_block: "alternate" }}"#),
        )?;
        let output = run(
            root,
            &["ir-block-replace", "design.ir", "--spec=replace.textproto"],
        )?;
        let package = Parser::new(&output).parse_and_verify_package()?;
        let model = |path: &str| {
            let mut block = package.get_top_block().unwrap();
            for step in path.split('.') {
                let inst = block
                    .instantiations
                    .iter()
                    .find(|i| i.name == step)
                    .unwrap();
                block = package.get_block(&inst.block).unwrap();
            }
            block.name.as_str()
        };
        assert_eq!(model("left.tap"), "alternate");
        assert_eq!(
            model("nested.left.left.tap"),
            if nested { "alternate" } else { "leaf" }
        );
        assert_eq!(model("nested.left.right.tap"), "leaf");

        fs::write(
            root.join("hoists.textproto"),
            format!("hoists {{ target {target} }}"),
        )?;
        let result = run(
            root,
            &[
                "ir-block-hoist",
                "design.ir",
                "--logic-top=core",
                "--hoists=hoists.textproto",
                "--output-dir=out",
            ],
        );
        if nested {
            // The path restriction also applies to blocks without ports.
            let error = result.unwrap_err().to_string();
            for expected in ["left.tap", "nested.left.left.tap", "separate hoists"] {
                assert!(error.contains(expected), "{error}");
            }
            assert!(!root.join("out").exists());
            continue;
        }
        result?;
        let manifest: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("out/manifest.json"))?)?;
        let taps = manifest["modules"]["core"]["instances"].as_array().unwrap();
        assert_eq!(taps.len(), 1);
        assert_eq!(taps[0]["instance_path"], "left.tap");
    }
    Ok(())
}

#[test]
fn binary_spec_scopes_replacement_to_one_pir_specialization() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(root.join("stream.bx"), STREAM)?;
    let input = run(root, &["bx2ir", "stream.bx"])?;
    fs::write(root.join("stream.ir"), &input)?;
    let package = Parser::new(&input).parse_and_verify_package()?;
    let top = package.get_top_block().unwrap();
    let left = top
        .instantiations
        .iter()
        .find(|i| i.name == "left")
        .unwrap();
    let config = ReplaceConfig {
        replacements: vec![Replacement {
            targets: vec![ScopedInstancePath {
                scope: Some(left.block.clone()),
                path: vec!["tap".into()],
            }],
            implementation: Some(Implementation::ExternalModule("DelayCell".into())),
        }],
    };
    fs::write(root.join("spec.pb"), config.encode_to_vec())?;
    let args = [
        "ir-block-replace",
        "stream.ir",
        "--spec=spec.pb",
        "--top=path_pair",
    ];
    let output = run(root, &args)?;
    let flags = [
        "ir-block-replace",
        "stream.ir",
        &format!("--target={}/tap", left.block),
        "--external-module=DelayCell",
    ];
    assert_eq!(run(root, &flags)?, output);
    fs::write(root.join("result.ir"), &output)?;
    assert_eq!(evaluate(root, "result.ir")?, evaluate(root, "stream.ir")?);
    let sv = run(root, &["block2sv", "result.ir"])?;
    assert_eq!(sv.matches("DelayCell tap_").count(), 2);
    assert_eq!(sv.matches("delay tap_").count(), 3);

    let error = run(root, &[&args[..], &["--ir-format=xls-compatible"]].concat()).unwrap_err();
    assert!(error.to_string().contains("external block"), "{error}");
    Ok(())
}

#[test]
fn invalid_replacements_report_the_spec_and_write_nothing() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(root.join("stream.bx"), STREAM)?;
    fs::write(root.join("stream.ir"), run(root, &["bx2ir", "stream.bx"])?)?;
    for (rule, expected) in [
        (
            r#"targets { path: "left" }"#,
            "replacement_block or external_module",
        ),
        (
            r#"targets { scope: "missing_lane" path: "tap" } external_module: "Cell""#,
            "no reachable block",
        ),
        (
            r#"targets { path: "left.tap" } external_module: "Cell""#,
            "left.tap",
        ),
        (
            r#"targets { path: "left" } replacement_block: "unknown""#,
            "unknown",
        ),
        (
            r#"targets { path: "left" } replacement_block: "delay" external_module: "Cell""#,
            "implementation",
        ),
    ] {
        fs::write(
            root.join("bad.textproto"),
            format!("replacements {{ {rule} }}"),
        )?;
        let error = run(
            root,
            &["ir-block-replace", "stream.ir", "--spec=bad.textproto"],
        )
        .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("bad.textproto") && message.contains(expected),
            "{message}"
        );
    }
    Ok(())
}

#[test]
fn invalid_replacement_flags_report_the_problem_and_write_nothing() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(root.join("stream.bx"), STREAM)?;
    fs::write(root.join("stream.ir"), run(root, &["bx2ir", "stream.bx"])?)?;
    fs::write(
        root.join("valid.textproto"),
        r#"replacements { targets { path: "tap" } external_module: "DelayCell" }"#,
    )?;
    let spec = "--spec=valid.textproto";
    let target = "--target=tap";
    let block = "--replacement-block=delay";
    let external = "--external-module=DelayCell";
    for (flags, expected) in [
        (&[][..], "--target"),
        (&[target], "--replacement-block"),
        (&[block], "--target"),
        (&[external], "--target"),
        (&[target, block, external], "--external-module"),
        (&[spec, target], "--target"),
        (&[spec, target, block], "--target"),
        (&[spec, block], "--replacement-block"),
        (&[spec, external], "--external-module"),
        (&["--target=", external], "--target"),
        (&["--target=/tap", external], "/tap"),
        (&["--target=path_pair/", external], "path_pair/"),
        (
            &["--target=path_pair/left/tap", external],
            "path_pair/left/tap",
        ),
        (&["--target=left..tap", external], "left..tap"),
        (&["--target=left.missing", external], "left.missing"),
    ] {
        let args = [&["ir-block-replace", "stream.ir"][..], flags].concat();
        let message = run(root, &args).unwrap_err().to_string();
        assert!(
            message.contains(expected) && !message.contains("panicked"),
            "{flags:?}: {message}"
        );
    }
    Ok(())
}

fn evaluate(dir: &Path, input: &str) -> Result<String> {
    fs::write(
        dir.join("values.irvals"),
        "(bits[8]:5, bits[8]:7)\n".repeat(4),
    )?;
    run(
        dir,
        &[
            "ir-block-eval",
            input,
            "--initial-state-all-zeros",
            "--input-irvals=values.irvals",
        ],
    )
}

fn run(dir: &Path, args: &[&str]) -> Result<String> {
    let output = Command::new(DRIVER).current_dir(dir).args(args).output()?;
    if !output.status.success() {
        assert!(
            output.stdout.is_empty(),
            "{args:?} wrote output despite failing"
        );
    }
    ensure!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(String::from_utf8(output.stdout)?)
}
