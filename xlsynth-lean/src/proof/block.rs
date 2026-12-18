// SPDX-License-Identifier: Apache-2.0

//! Compile the owner's contract before introducing any implementation or
//! proof modules. The proof checker then replays the theorem against that
//! fixed specification and the generated child model.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use super::{
    DeferredProofLibraries, LeanIrAxiomPolicy, LeanIrProofSources, LeanProofFailure,
    LeanProofOutput, LeanTheoremName, ProofInputs, absolute_path, check_proof_against_target,
    compile_module, copy_source, order_proof_modules, prepare_empty_work_directory,
    proof_module_name, run_with_diagnostics,
};
use crate::LeanError;
use crate::ir_proof::FIXED_IR_PROOF_FILES;
use crate::process::resolve_lean_executable;
use crate::support::{IR_SUPPORT, write_file};

/// Lean sources generated for the selected block and its public interface.
pub(crate) struct BlockProofModules<'a> {
    pub(crate) interface: &'a str,
    pub(crate) hw: &'a str,
    pub(crate) binding: &'a str,
    pub(crate) target: &'a str,
}

/// Compile the owner's spec with the public interface and pinned libraries.
/// Only then stage the hardware and check the proof against the fixed target.
pub(crate) fn check_block_proof(
    lean: &Path,
    work: &Path,
    spec_dir: &Path,
    proof_dir: &Path,
    generated: BlockProofModules<'_>,
) -> Result<LeanProofOutput, LeanProofFailure> {
    let lean = resolve_lean_executable(lean)?;
    let work = absolute_path(work)?;
    prepare_empty_work_directory(&work)?;

    // Discover both trees before writing anything, even if work is nested
    // inside one of them. Only source files enter the fresh Lean search path.
    let mut names = BTreeSet::new();
    let mut spec = source_modules(spec_dir, "Spec.lean", &mut names)?;
    let proof = source_modules(proof_dir, "Proof.lean", &mut names)?;
    let sources = LeanIrProofSources {
        root: proof_dir.to_owned(),
        module: proof_dir.join("Proof.lean"),
        theorem: LeanTheoremName::new("Proof.satisfies")?,
        modules: proof
            .iter()
            .filter(|path| path.as_path() != Path::new("Proof.lean"))
            .map(|path| proof_dir.join(path))
            .collect(),
    };

    IR_SUPPORT.write_to(&work)?;
    run_with_diagnostics(&lean, &work, |result| {
        let mut target_modules = IR_SUPPORT
            .module_paths()
            .map(PathBuf::from)
            .collect::<Vec<_>>();
        for &(path, contents) in FIXED_IR_PROOF_FILES {
            write_file(&work, Path::new(path), contents)?;
            target_modules.push(path.into());
        }
        write_file(
            &work,
            Path::new("Interface.lean"),
            generated.interface.as_bytes(),
        )?;
        target_modules.push("Interface.lean".into());
        for relative in &target_modules {
            compile_module(
                &lean,
                &work,
                relative,
                "generated target compilation",
                result,
            )?;
        }

        for relative in &spec {
            copy_source(spec_dir.join(relative), &work, relative)?;
        }
        let order = order_proof_modules(&lean, &work, &mut spec, &target_modules, &[])?;
        for relative in order.modules {
            compile_module(&lean, &work, &relative, "spec compilation", result)?;
        }
        target_modules.extend(spec);

        for (name, source) in [
            ("HW.lean", generated.hw),
            ("Binding.lean", generated.binding),
            ("Target.lean", generated.target),
        ] {
            let relative = Path::new(name);
            write_file(&work, relative, source.as_bytes())?;
            compile_module(
                &lean,
                &work,
                relative,
                "generated target compilation",
                result,
            )?;
            target_modules.push(relative.to_owned());
        }
        check_proof_against_target(
            &lean,
            &work,
            &target_modules,
            ProofInputs::Ir(&sources, LeanIrAxiomPolicy::ReplayNativeChecks),
            DeferredProofLibraries::default(),
            result,
        )
    })
}

/// Collect regular Lean sources without following links. Reject collisions
/// across both owners, including on case-insensitive filesystems.
fn source_modules(
    root: &Path,
    entry: &str,
    names: &mut BTreeSet<String>,
) -> Result<Vec<PathBuf>, LeanError> {
    let mut modules = Vec::new();
    // Remove a trailing slash so symlink_metadata also checks the root itself.
    let mut pending = BTreeSet::from([(root.components().collect::<PathBuf>(), PathBuf::new())]);
    while let Some((path, relative)) = pending.pop_first() {
        let io = |source| LeanError::Io {
            operation: "reading Lean source tree",
            path: path.clone(),
            source,
        };
        let metadata = fs::symlink_metadata(&path).map_err(io)?;
        if metadata.is_symlink() {
            return Err(LeanError::InvalidProofSources(format!(
                "symlink in Lean source tree: {}",
                path.display()
            )));
        } else if metadata.is_dir() {
            for child in fs::read_dir(&path).map_err(io)? {
                let child = child.map_err(io)?;
                pending.insert((child.path(), relative.join(child.file_name())));
            }
        } else if metadata.is_file() && relative.extension().is_some_and(|ext| ext == "lean") {
            let name = proof_module_name(&relative, false)?
                .as_str()
                .to_ascii_lowercase();
            if matches!(
                name.split('.').next(),
                Some("interface" | "hw" | "binding" | "xlsynthlean")
            ) || !names.insert(name)
            {
                return Err(LeanError::InvalidProofSources(format!(
                    "module {} collides with another artifact",
                    path.display()
                )));
            }
            modules.push(relative);
        }
    }
    if !modules.iter().any(|path| path == Path::new(entry)) {
        return Err(LeanError::InvalidProofSources(format!(
            "missing required module {}",
            root.join(entry).display()
        )));
    }
    Ok(modules)
}
