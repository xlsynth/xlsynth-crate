// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::num::NonZeroUsize;
#[cfg(feature = "lean-tests")]
use std::{path::Path, process::Command};

#[cfg(feature = "lean-tests")]
use xlsynth_lean::write_lean_support;
use xlsynth_lean::{LeanFunctionExportOptions, LeanModuleName, write_ir_function_modules};
use xlsynth_pir::ir_parser::Parser;

const IR: &str = include_str!("fixtures/partition.ir");

#[test]
fn small_functions_keep_the_single_module() {
    let dir = tempfile::tempdir().unwrap();
    let package = Parser::new(include_str!("fixtures/word_map.ir"))
        .parse_and_validate_package()
        .unwrap();
    let module = LeanModuleName::new("Generated.Function").unwrap();
    write_ir_function_modules(
        &package,
        None,
        &module,
        dir.path(),
        LeanFunctionExportOptions {
            partition_size: NonZeroUsize::new(16),
            proof_only: false,
        },
    )
    .unwrap();
    assert_eq!(
        fs::read_to_string(dir.path().join("Generated/Function.lean")).unwrap(),
        include_str!("goldens/word_map.lean")
    );
    assert_eq!(
        fs::read_dir(dir.path().join("Generated/Function"))
            .unwrap()
            .count(),
        1
    );
}

#[test]
fn independent_fragments_share_only_the_callee_module() {
    let dir = tempfile::tempdir().unwrap();
    let package = Parser::new(IR).parse_and_validate_package().unwrap();
    let module = LeanModuleName::new("Example.Split").unwrap();
    write_ir_function_modules(
        &package,
        None,
        &module,
        dir.path(),
        LeanFunctionExportOptions {
            partition_size: NonZeroUsize::new(1),
            proof_only: false,
        },
    )
    .unwrap();
    let groups: serde_json::Value = serde_json::from_slice(
        &fs::read(dir.path().join("Example/Split/build-groups.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        groups,
        serde_json::json!({"schema_version":1,"groups":[
            ["XlsynthLean.IRPartition"],["Example.Split.F0"],["Example.Split.F1P0","Example.Split.F1P1"],["Example.Split.F1"],["Example.Split"]
        ]})
    );
}

#[cfg(feature = "lean-tests")]
fn compile(root: &Path, module: &str) {
    let stem = module.replace('.', "/");
    let out = Command::new(std::env::var_os("XLSYNTH_LEAN").expect("set XLSYNTH_LEAN"))
        .args(["-o", &format!("{stem}.olean"), &format!("{stem}.lean")])
        .env("LEAN_PATH", root)
        .current_dir(root)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{module}: {}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[cfg(feature = "lean-tests")]
#[test]
fn lean_kernel_identifies_the_evaluators_for_all_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write_lean_support(root).unwrap();
    compile(root, "XlsynthLean.IR");
    let package = Parser::new(IR).parse_and_validate_package().unwrap();
    for (name, size, proof_only) in [
        ("Flat", None, false),
        ("Split", NonZeroUsize::new(1), false),
        ("ProofFlat", None, true),
        ("ProofSplit", NonZeroUsize::new(2), true),
    ] {
        write_ir_function_modules(
            &package,
            None,
            &LeanModuleName::new(name).unwrap(),
            root,
            LeanFunctionExportOptions {
                partition_size: size,
                proof_only,
            },
        )
        .unwrap();
        if size.is_some() {
            let plan: serde_json::Value = serde_json::from_slice(
                &fs::read(root.join(name).join("build-groups.json")).unwrap(),
            )
            .unwrap();
            for group in plan["groups"].as_array().unwrap() {
                for module in group.as_array().unwrap() {
                    compile(root, module.as_str().unwrap());
                }
            }
        } else {
            compile(root, name);
        }
    }
    fs::write(root.join("Check.lean"), "import Flat\nimport Split\nimport ProofFlat\nimport ProofSplit\n\nexample : Flat.eval = Split.eval := rfl\nexample : Flat.eval = ProofFlat.eval := rfl\nexample : Flat.eval = ProofSplit.eval := rfl\nexample : Flat.evalPacked = ProofSplit.evalPacked := rfl\n#guard Split.evalPacked 137 == Flat.evalPacked 137\n").unwrap();
    compile(root, "Check");
}
