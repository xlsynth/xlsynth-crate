// SPDX-License-Identifier: Apache-2.0

//! Selects the ISLE specifications from the compiler's own Cranelift package.
//! The validator can then interpret the same instruction set that the
//! compiler uses, even when Cargo resolves a different release or source.

use std::env;

use cargo_metadata::{MetadataCommand, PackageId, Resolve};

/// Follows a specific dependency edge even if the graph contains other
/// versions.
fn dependency<'a>(graph: &'a Resolve, from: &PackageId, name: &str) -> &'a PackageId {
    let mut deps = graph[from].deps.iter().filter(|dep| dep.name == name);
    let dep = deps
        .next()
        .unwrap_or_else(|| panic!("{from} has no {name} dependency"));
    assert!(
        deps.next().is_none(),
        "ambiguous {name} dependency of {from}"
    );
    &dep.pkg
}

/// Locates the instruction specs in the same package that defines the CLIF
/// types.
fn main() {
    // Only the symbolic validator needs the ISLE specifications.
    if !cfg!(feature = "has-bitwuzla") {
        return;
    }
    // Read the fuzz workspace's existing resolution without updating the
    // lockfile or fetching packages for unrelated targets.
    let metadata = MetadataCommand::new()
        .other_options(vec![
            "--frozen".into(),
            "--filter-platform".into(),
            env::var("TARGET").unwrap(),
        ])
        .exec()
        .expect("cannot locate Cranelift sources in the fuzz workspace");
    let graph = metadata.resolve.as_ref().unwrap();
    let fuzz = graph.root.as_ref().unwrap();
    let compiler = dependency(graph, fuzz, "xlsynth_pir_compiler");
    let codegen = dependency(graph, compiler, "cranelift_codegen");
    assert_eq!(
        codegen,
        dependency(graph, fuzz, "cranelift_codegen"),
        "validator and compiler must use the same Cranelift package"
    );
    assert_eq!(
        dependency(graph, codegen, "cranelift_isle"),
        dependency(graph, fuzz, "cranelift_isle"),
        "validator must use Cranelift's own ISLE parser"
    );

    let spec = metadata[codegen]
        .manifest_path
        .parent()
        .unwrap()
        .join("src/inst_specs.isle");
    println!("cargo:rerun-if-changed=Cargo.lock");
    println!(
        "cargo:rerun-if-changed={}",
        metadata[compiler].manifest_path
    );
    println!("cargo:rerun-if-changed={spec}");
    println!("cargo:rustc-env=CRANELIFT_INST_SPECS={spec}");
}
