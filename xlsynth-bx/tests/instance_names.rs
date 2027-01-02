// SPDX-License-Identifier: Apache-2.0

//! Check how BX block calls acquire hardware names and source metadata in IR.

use std::error::Error;
use std::fs;
use std::path::Path;

use xlsynth_bx::{
    ImportOptions, ResetBehavior, SourceTracking, check_source_with_options, compile,
    compile_source_file, empty_package, parse_module,
};
use xlsynth_codegen::{BlockCodegenOptions, emit_system_verilog};
use xlsynth_pir::ir::Package;
use xlsynth_vastly::compile_pipeline_module_with_top;

fn compile_design(source: &str) -> Result<Package, String> {
    compile(source, empty_package("test"), ResetBehavior::default())
}

#[test]
fn implicit_names_follow_the_callee_across_binding_renames() -> Result<(), Box<dyn Error>> {
    let repeated = ["delay__0", "delay__1"];
    for (body, expected) in [
        ("let output = delay(x); output", &["delay"][..]),
        ("let a = delay(x); let b = delay(a); b", &repeated),
        (
            "let delay__1 = delay(x); let delay__0 = delay(delay__1); delay__0",
            &repeated,
        ),
        (
            "let a = delay(x); let b = delay(a); let c = delay__0(b); c",
            &["delay__1", "delay__2", "delay__0"],
        ),
        (
            r#"let tap = delay(x); #[instance_name("tap")] let b = delay(tap); b"#,
            &["delay", "tap"],
        ),
        (
            r#"#[instance_name("tap")] let a = delay(x); let tap = delay(a); tap"#,
            &["tap", "delay"],
        ),
    ] {
        let source = format!(
            r#"block delay(clk, x: u8) -> u8 {{ reg q: u8; q := x; q }}
block delay__0(clk, x: u8) -> u8 {{ reg q: u8; q := x; q }}
pub block parent(clk, x: u8) -> u8 {{ {body} }}"#
        );
        let package = compile_design(&source)?;
        // Check that `delay delay (...)` elaborates even when the result
        // is named `output` or another instantiation follows it.
        let rtl = emit_system_verilog(&package, &BlockCodegenOptions::default())?;
        compile_pipeline_module_with_top(&rtl.system_verilog, "parent")
            .map_err(|e| format!("{e:?}"))?;
        let parent = package.get_top_block().unwrap();
        assert_eq!(
            parent
                .instantiations
                .iter()
                .map(|inst| inst.name.as_str())
                .collect::<Vec<_>>(),
            expected,
            "{body}"
        );
    }
    Ok(())
}

#[test]
fn renaming_a_binding_cannot_displace_a_register_or_child() -> Result<(), String> {
    let source = r#"
struct Output { delay: bool }
block delay(clk, x: bool) -> bool { reg q: bool; q := x; q }
pub block parent(clk, x: bool) -> Output {
    let first = delay(x);
    let second = delay(first);
    reg delay: bool;
    delay := second;
    Output { delay }
}
"#;
    let original = compile_design(source)?;
    let renamed = compile_design(&source.replace("first", "delay__1"))?;
    assert_eq!(original.to_string(), renamed.to_string());
    let parent = original.get_top_block().unwrap();
    assert_eq!(parent.registers[0].name, "delay__1");
    assert_eq!(parent.instantiations[0].name, "delay__0");
    assert_eq!(parent.instantiations[1].name, "delay__2");
    Ok(())
}

#[test]
fn implicit_names_skip_ports_and_later_hardware_declarations() -> Result<(), String> {
    let source = r#"
struct Output { delay: bool }
block delay(clk, x: bool) -> bool { reg q: bool; q := x; q }
pub block parent(clk, x: bool) -> Output {
    let first = delay(x);
    reg delay__0: bool;
    delay__0 := first;
    if x { assert!(delay__0, "delay__1"); }
    #[instance_name("delay__2")] let last = delay(delay__0);
    Output { delay: last }
}
"#;
    let package = compile_design(source)?;
    let parent = package.get_top_block().unwrap();
    assert_eq!(
        parent
            .instantiations
            .iter()
            .map(|inst| (inst.name.as_str(), inst.source_name.as_deref()))
            .collect::<Vec<_>>(),
        [("delay__3", None), ("delay__2", Some("delay__2"))]
    );
    Ok(())
}

#[test]
fn instance_source_names_survive_specialization_and_nested_unrolling() -> Result<(), Box<dyn Error>>
{
    let lib = tempfile::tempdir()?;
    fs::create_dir(lib.path().join("pipeline"))?;
    fs::write(
        lib.path().join("pipeline/delays.bx"),
        r#"
block delay<T>(clk, sample: T) -> T {
    reg previous: T;
    previous := sample;
    previous
}
pub block delay_lines<T>(clk, samples: T[3]) -> T[3] {
    unroll_map! sample in samples {
        unroll_for! (_, value) in u32:5..u32:7 {
            #[instance_name("tap")]
            let delayed = delay(value);
            delayed
        }(sample)
    }
}
"#,
    )?;
    let options = ImportOptions {
        additional_search_paths: vec![lib.path()],
        ..Default::default()
    };
    let source = r#"
use pipeline::delays::delay_lines;
pub block design(clk, x: u7[3], y: u12[3]) -> (u7[3], u7[3], u12[3]) {
    #[instance_name("preprocess")]
    let a = delay_lines(x);
    let b = delay_lines(a);
    let c = delay_lines(y);
    (a, b, c)
}
"#;
    for tracking in [
        None,
        Some(SourceTracking::Positions),
        Some(SourceTracking::Ranges),
    ] {
        let compiled = compile_source_file(
            source,
            Path::new("top.bx"),
            &options,
            empty_package("test"),
            ResetBehavior::default(),
            tracking,
        )?;
        let top = compiled.package.get_top_block().unwrap();
        let [a, b, c] = top.instantiations.as_slice() else {
            panic!("expected three delay_lines instantiations")
        };
        assert_eq!(a.block, b.block);
        assert_ne!(a.block, c.block);
        assert_eq!(a.name, "preprocess");
        assert_eq!(b.name, "delay_lines__0");
        assert_eq!(c.name, "delay_lines__1");
        assert_eq!(a.source_name.as_deref(), Some("preprocess"));
        assert_eq!(b.source_name, None);
        assert_eq!(c.source_name, None);
        assert!(
            top.instantiations
                .iter()
                .all(|inst| inst.source_replica_index.is_none())
        );
        for symbol in [&a.block, &c.block] {
            let lines = compiled.package.get_block(symbol).unwrap();
            let names = [
                "tap_0_0", "tap_0_1", "tap_1_0", "tap_1_1", "tap_2_0", "tap_2_1",
            ];
            assert_eq!(lines.instantiations.len(), names.len());
            for (i, (tap, name)) in lines.instantiations.iter().zip(names).enumerate() {
                assert_eq!(tap.name, name);
                assert_eq!(tap.source_name.as_deref(), Some("tap"));
                assert_eq!(tap.source_replica_index, Some(vec![i / 2, i % 2]));
            }
        }
    }
    Ok(())
}

#[test]
fn single_trip_dimensions_are_preserved_and_sparse_replicas_rejected() -> Result<(), String> {
    let source = r#"
block delay(clk, x: u8) -> u8 {
    reg q: u8;
    q := x;
    q
}

pub block tail(clk, x: u8) -> u8 {
    unroll_for! (count, prev) in u32:1..u32:2 {
        unroll_for! (_, input_value) in u32:0..count {
            let first = delay(input_value);
            #[instance_name("tap")]
            let q = delay(first);
            q
        }(prev)
    }(x)
}
"#;
    let package = compile_design(source)?;
    let [first, tap] = package.get_top_block().unwrap().instantiations.as_slice() else {
        panic!("expected two delay instantiations")
    };
    assert_eq!(first.name, "delay");
    assert_eq!(first.source_name, None);
    assert!(first.source_replica_index.is_none());
    assert_eq!(tap.name, "tap_0_0");
    assert_eq!(tap.source_name.as_deref(), Some("tap"));
    assert_eq!(tap.source_replica_index, Some(vec![0, 0]));

    // The extra outer iteration has no inner iterations, leaving [0, 0]
    // missing.
    let sparse = source.replace("u32:1..u32:2", "u32:0..u32:2");
    let err = compile_design(&sparse).unwrap_err();
    assert!(err.contains("incomplete replicas of 'tap'"), "{err}");
    Ok(())
}

#[test]
fn shadowing_a_callback_does_not_rename_the_child() -> Result<(), String> {
    let source = r#"
fn id(x: u8) -> u8 { x }
block delay(clk, x: u8) -> u8 { reg q: u8; q := x; q }
block stage<F: fn(u8) -> u8>(clk, x: u8) -> u8 { let F = delay(F(x)); F }
pub block sample(clk, x: u8) -> u8 { let y = stage<id>(x); y }
"#;
    let package = xlsynth_bx::compile(source, empty_package("test"), ResetBehavior::default())?;
    let top = package.get_top_block().unwrap();
    let stage = package.get_block(&top.instantiations[0].block).unwrap();
    assert_eq!(stage.instantiations[0].name, "delay");
    Ok(())
}

#[test]
fn instance_names_survive_renamed_and_destructured_bindings() -> Result<(), String> {
    let source = r#"
#[allow(combinational_block)]
block leaf(x: u8) -> (u8, u8) { (x, x) }
pub block pair(x: u8) -> u8 {
    #[instance_name("first")] let out = leaf(x);
    #[instance_name("second")] let (a, b) = leaf(out.0);
    a + b
}
"#;
    let renamed = source.replace("out", "first");
    for src in [source, &renamed] {
        let compiled = compile_design(src)?;
        let pair = compiled.get_top_block().unwrap();
        assert_eq!(pair.instantiations.len(), 2);
        for (inst, name) in pair.instantiations.iter().zip(["first", "second"]) {
            assert_eq!(inst.name, name);
            assert_eq!(inst.source_name.as_deref(), Some(name));
        }
    }
    let plain = compile_design(
        &source
            .replace(r#"#[instance_name("first")]"#, "")
            .replace(r#"#[instance_name("second")]"#, ""),
    )?;
    let pair = plain.get_top_block().unwrap();
    assert_eq!(
        pair.instantiations
            .iter()
            .map(|inst| (inst.name.as_str(), inst.source_name.as_deref()))
            .collect::<Vec<_>>(),
        [("leaf__0", None), ("leaf__1", None)]
    );
    Ok(())
}

#[test]
fn instance_names_are_validated_before_expansion() {
    let dup = r#"
block unused<T>(clk, x: T) -> T[0] {
    #[instance_name("tap")] let a = child(x);
    unroll_map! i in u32:0..u32:0 {
        #[instance_name("tap")] let b = child(x);
        b
    }
}
"#;
    assert!(
        parse_module(dup)
            .unwrap_err()
            .contains("duplicate instance name 'tap'")
    );
    for invalid in ["", "a.b", "x/y", "0", "two words"] {
        let source =
            format!("block top() -> u8 {{ #[instance_name({invalid:?})] let x = leaf(); x }}");
        assert!(
            parse_module(&source)
                .unwrap_err()
                .contains("quoted instance name")
        );
    }
    for reserved in ["bits", "module"] {
        let source =
            format!("block top() -> u8 {{ #[instance_name({reserved:?})] let x = leaf(); x }}");
        let err = parse_module(&source).unwrap_err();
        assert!(
            err.contains(&format!("reserved instance name '{reserved}'")),
            "{err}"
        );
    }
}

#[test]
fn instance_names_cannot_annotate_deferred_wires() {
    let source = r#"block top(x: u8) -> u8 { #[instance_name("tap")] let a: u8; a = x; a }"#;
    let err = parse_module(source).unwrap_err();
    assert!(err.contains("expected '=', found ';'"), "{err}");
}

#[test]
fn instance_names_require_a_direct_block_instantiation() {
    for expr in ["f(x)", "x + x"] {
        let source = format!(
            r#"fn f(x: u8) -> u8 {{ x }}
block top(x: u8) -> u8 {{ #[instance_name("wrong")] let a = {expr}; a }}"#
        );
        let err = check_source_with_options(&source, &ImportOptions::default()).unwrap_err();
        assert!(
            err.contains(r#"#[instance_name("wrong")] must annotate a let binding that directly instantiates a block"#),
            "{err}"
        );
    }
}

#[test]
fn instance_name_collisions_are_errors() {
    for (name, body) in [
        ("x", r#"#[instance_name("x")] let a = leaf(x); a"#),
        ("out", r#"#[instance_name("out")] let a = leaf(x); a"#),
        (
            "q",
            r#"#[instance_name("q")] let a = leaf(x); reg q: u8; q := a; q"#,
        ),
        (
            "tap_0",
            r#"
            #[instance_name("tap_0")] let a = leaf(x);
            unroll_for! (_, b) in u32:4..u32:5 {
                #[instance_name("tap")] let c = leaf(b);
                c
            }(a)
        "#,
        ),
    ] {
        let source = format!(
            r#"block leaf(clk, x: u8) -> u8 {{ reg q: u8; q := x; q }}
pub block parent(clk, x: u8) -> u8 {{ {body} }}"#
        );
        let err = check_source_with_options(&source, &ImportOptions::default()).unwrap_err();
        assert!(
            err.contains(&format!("instance name '{name}' collides with")),
            "{err}"
        );
    }
}
