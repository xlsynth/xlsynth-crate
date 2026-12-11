// SPDX-License-Identifier: Apache-2.0

//! Compiles generated Lean projects against the repository's embedded IR
//! support module.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use xlsynth_lean::block::LeanBlockBundle;

/// Runs `XLSYNTH_LEAN` with imports from this temporary project only.
fn compile_lean(root: &Path, source: &Path) -> Result<()> {
    let lean =
        std::env::var_os("XLSYNTH_LEAN").context("set XLSYNTH_LEAN to the Lean executable")?;
    let output = std::process::Command::new(lean)
        .current_dir(root)
        .env_remove("LEAN_SYSROOT")
        .env("LEAN_PATH", root)
        .arg("-o")
        .arg(source.with_extension("olean"))
        .arg(source)
        .output()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    // Lean's default exit status permits incomplete proofs.
    let admission = "declaration uses `sorry`";
    ensure!(
        output.status.success() && !stdout.contains(admission) && !stderr.contains(admission),
        "Lean failed to check {}:\n{stdout}\n{stderr}",
        source.display(),
    );
    Ok(())
}

/// Compiles the supplied files in order, writing an `.olean` beside each
/// source.
///
/// List dependencies before their importers so Lean can find their objects
/// under `root`. Use the bundled `XlsynthLean.IR` if present, otherwise
/// supply the repository's copy.
///
/// # Errors
///
/// Returns an error if setup or compilation fails. A failing Lean process
/// reports the source path and both output streams.
pub fn compile_project(root: &Path, sources: impl IntoIterator<Item = PathBuf>) -> Result<()> {
    let support = root.join("XlsynthLean/IR.lean");
    if !support.try_exists()? {
        std::fs::create_dir_all(support.parent().unwrap())?;
        std::fs::write(&support, include_str!("../../lean/XlsynthLean/IR.lean"))?;
    }
    if !support.with_extension("olean").try_exists()? {
        compile_lean(root, &support)?;
    }
    for source in sources {
        compile_lean(root, &source)?;
    }
    Ok(())
}

/// Check a new export and its client against modules already built in this
/// test's project. `write_shared` checks source identity before we reuse any
/// previously compiled object.
#[allow(dead_code)] // Leaf-only test binaries use compile_project directly.
pub fn compile_shared(root: &Path, bundle: &LeanBlockBundle, client: &Path) -> Result<()> {
    bundle.write_shared(root)?;
    let missing = bundle
        .files
        .iter()
        .map(|(name, _)| root.join(name))
        .filter(|source| !source.with_extension("olean").is_file());
    compile_project(root, missing.chain([client.to_path_buf()]))
}
