// SPDX-License-Identifier: Apache-2.0

//! Measure how imported parametric signatures affect full BX compilation.
//! Run with `cargo bench -p xlsynth-bx --bench function_annotations`.

use std::error::Error;
use std::fmt::Write;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use xlsynth_bx::{CompilationSession, ImportOptions, ResetBehavior, empty_package};

/// Give each isolated annotation check a transitive graph to typecheck.
/// Only the constants are reachable from the compiled block.
fn fixture(root: &Path, mixed: bool) -> Result<String, Box<dyn Error>> {
    let mut dependency = String::from("pub const BIAS = u32:1;\n");
    for depth in 0..6 {
        let name = format!("layer_{depth}");
        for i in 0..16 {
            writeln!(
                dependency,
                "pub fn add_{i}(x: u32) -> u32 {{ x + BIAS + {i} }}"
            )?;
        }
        fs::write(root.join(format!("{name}.x")), dependency)?;
        dependency = format!("import {name};\npub const BIAS = {name}::BIAS + u32:1;\n");
    }

    let mut ops = dependency;
    if mixed {
        ops.push_str("type Word = u32;\n");
    }
    let mut bx = String::from(
        r#"use ops;
pub block Pipeline(clk, x: u32) -> u32 {
    reg q: u32 = 0;
"#,
    );
    // Annotation caches are per function and position. Use distinct callees
    // and inferred locals so BX consults binding, parameter and result types.
    let mut input = String::from("x");
    for i in 0..16 {
        let ty = match (mixed, i % 4) {
            (true, 0) => "uN[N]",
            (true, 1) => "Word",
            _ => "u32",
        };
        writeln!(
            ops,
            "pub fn step_{i}<N: u32>(x: {ty}) -> {ty} {{ x + ((N + BIAS) as {ty}) }}"
        )?;
        writeln!(bx, "    let v{i} = ops::step_{i}<32>({input});")?;
        input = format!("v{i}");
    }
    writeln!(bx, "    q := {input};\n    q\n}}")?;
    fs::write(root.join("ops.x"), ops)?;
    Ok(bx)
}

fn main() -> Result<(), Box<dyn Error>> {
    for (workload, mixed) in [("fixed", false), ("mixed", true)] {
        let dir = tempfile::tempdir()?;
        let source = fixture(dir.path(), mixed)?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let mut samples = [("fresh", Vec::new()), ("repeat", Vec::new())];
        let mut expected_ir = None;
        for _ in 0..9 {
            let mut session = CompilationSession::new(&options);
            for (_, trials) in &mut samples {
                let package = empty_package("bench");
                let start = Instant::now();
                let result =
                    black_box(session.compile(&source, package, ResetBehavior::default())?);
                let elapsed = start.elapsed();
                let stats = session.last_import_stats();
                assert!(stats.inference_probes > 0);
                trials.push((elapsed, stats.native_contexts));

                let ir = result.to_string();
                if let Some(expected) = &expected_ir {
                    assert_eq!(&ir, expected);
                } else {
                    expected_ir = Some(ir);
                }
            }
        }
        for (phase, mut trials) in samples {
            trials.sort_unstable();
            let (median, contexts) = trials[trials.len() / 2];
            assert!(trials.iter().all(|&(_, count)| count == contexts));
            println!(
                "{workload} {phase}: median {median:.3?}, range {:.3?}..{:.3?}, fresh contexts {contexts}",
                trials[0].0,
                trials[trials.len() - 1].0,
            );
        }
    }
    Ok(())
}
