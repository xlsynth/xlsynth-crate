// SPDX-License-Identifier: Apache-2.0

//! Compile the actual module layout emitted by a driver. Only the published
//! comparison prebuilds XlsynthLean.IR. IRPartition is always timed.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

use super::{Limits, Tools, checked};

pub fn lean(tools: &Tools, dir: &Path, limits: Limits) -> Command {
    let mut cmd = Command::new(&tools.lean);
    cmd.current_dir(dir).env("LEAN_PATH", dir).arg("-j1");
    if limits == Limits::Published {
        cmd.args(["-DmaxHeartbeats=0", "-DmaxRecDepth=40000"]);
    }
    cmd
}

fn module(tools: &Tools, root: &Path, dir: &Path, name: &str, limits: Limits) -> Result<()> {
    ensure!(
        name.split('.')
            .all(|part| !part.is_empty()
                && part.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')),
        "invalid module {name}"
    );
    let stem = dir.join(name.replace('.', "/"));
    checked(
        root,
        name,
        lean(tools, dir, limits)
            .arg("-o")
            .arg(stem.with_extension("olean"))
            .arg(stem.with_extension("lean")),
    )?;
    Ok(())
}

/// Stage only source and the compiler pin, even if the library has been built.
pub fn stage_ir(
    tools: &Tools,
    library: &Path,
    root: &Path,
    dir: &Path,
    limits: Limits,
) -> Result<()> {
    let ir = Path::new("XlsynthLean/IR.lean");
    fs::create_dir(dir.join("XlsynthLean"))?;
    fs::copy(library.join("lean-toolchain"), dir.join("lean-toolchain"))?;
    fs::copy(library.join(ir), dir.join(ir)).context("copying XlsynthLean/IR.lean")?;
    if limits == Limits::Published {
        module(tools, root, dir, "XlsynthLean.IR", Limits::Shipped)?;
    }
    Ok(())
}

/// The exporter's build manifest lists groups in dependency order.
/// Modules in the same group can compile in parallel.
#[derive(Deserialize)]
struct Groups {
    schema_version: u32,
    groups: Vec<Vec<String>>,
}

pub fn compile(tools: &Tools, root: &Path, dir: &Path, limits: Limits) -> Result<()> {
    // Exporters can move work into IR.lean, so include its build in each
    // ordinary trial, after any diagnostic edits to the staged sources.
    if limits != Limits::Published {
        module(tools, root, dir, "XlsynthLean.IR", Limits::Shipped)?;
    }
    let manifest = dir.join("Generated/Function/build-groups.json");
    if !manifest.try_exists()? {
        return module(tools, root, dir, "Generated.Function", limits);
    }
    let plan: Groups = serde_json::from_slice(&fs::read(manifest)?)?;
    ensure!(plan.schema_version == 1, "unknown module manifest");
    for group in plan.groups {
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| -> Result<()> {
            let workers = (0..tools.jobs.min(group.len()))
                .map(|_| {
                    scope.spawn(|| -> Result<()> {
                        while let Some(name) = group.get(next.fetch_add(1, Ordering::Relaxed)) {
                            module(tools, root, dir, name, limits)?;
                        }
                        Ok(())
                    })
                })
                .collect::<Vec<_>>();
            for worker in workers {
                worker.join().expect("module worker panicked")?;
            }
            Ok(())
        })?;
    }
    ensure!(
        dir.join("Generated/Function.olean").is_file(),
        "missing entry module"
    );
    Ok(())
}

pub fn files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            files.extend(self::files(&entry.path())?);
        } else {
            files.push(entry.path());
        }
    }
    files.sort();
    Ok(files)
}

/// Use the frozen driver to build a second namespace from the exact input.
/// A proof against a second export from the candidate could miss a shared
/// change to the semantics. Keep this check outside the timed directory.
pub fn compare(tools: &Tools, trial: &Path, top: &str) -> Result<()> {
    let report: serde_json::Value = serde_json::from_slice(&fs::read(trial.join("result.json"))?)?;
    let limits: Limits = serde_json::from_value(report["case"]["limits"].clone())?;
    let dir = trial.join("comparison");
    fs::create_dir(&dir)?;
    let target = trial.join("target");
    for path in files(&target)? {
        let copy = dir.join(path.strip_prefix(&target)?);
        fs::create_dir_all(copy.parent().unwrap())?;
        fs::copy(path, copy)?;
    }
    checked(
        &dir,
        "reference",
        Command::new(&tools.driver)
            .arg("ir-fn-to-lean")
            .arg(trial.join("input.ir"))
            .args(["--top", top, "--module", "Frozen.Function", "--output-dir"])
            .arg(&dir),
    )?;
    module(tools, &dir, &dir, "Frozen.Function", limits)?;
    fs::write(
        dir.join("Agreement.lean"),
        "import Frozen.Function\nimport Generated.Function\n\n\
         theorem typed : Generated.Function.eval = Frozen.Function.eval := rfl\n\
         theorem packed : Generated.Function.evalPacked = Frozen.Function.evalPacked := rfl\n\
         #print axioms typed\n#print axioms packed\n",
    )?;
    module(tools, &dir, &dir, "Agreement", limits)?;
    print!("{}", fs::read_to_string(dir.join("logs/Agreement/stdout"))?);
    Ok(())
}

/// Diagnostic runs keep the original file alongside a list of the exact
/// removed lines. Only rewrite the standalone numeric settings emitted by
/// the two known exporters. Never silently edit scoped options or proofs.
pub fn options(dir: &Path, originals: Option<&Path>) -> Result<Vec<String>> {
    let mut options = Vec::new();
    for path in files(dir)? {
        if path.extension().is_none_or(|s| s != "lean") {
            continue;
        }
        let relative = path.strip_prefix(dir)?;
        let source = fs::read_to_string(&path)?;
        let mut removed = Vec::new();
        for (i, line) in source.lines().enumerate() {
            let Some(rest) = line.trim_start().strip_prefix("set_option ") else {
                continue;
            };
            options.push(format!("{}:{} {line}", relative.display(), i + 1));
            if originals.is_some()
                && matches!(
                    rest.split_whitespace().next(),
                    Some("maxRecDepth" | "maxHeartbeats" | "synthInstance.maxSize")
                )
            {
                let (_, value) = rest.split_once(' ').context("missing option value")?;
                ensure!(
                    line.starts_with("set_option ") && value.parse::<usize>().is_ok(),
                    "cannot normalize scoped or unfamiliar option: {line}"
                );
                removed.push(i);
            }
        }
        if let Some(backup) = originals.filter(|_| !removed.is_empty()) {
            let original = backup.join(relative);
            fs::create_dir_all(original.parent().unwrap())?;
            fs::write(original, &source)?;
            let normalized: String = source
                .split_inclusive('\n')
                .enumerate()
                .filter_map(|(i, line)| removed.binary_search(&i).is_err().then_some(line))
                .collect();
            fs::write(&path, normalized)?;
        }
    }
    Ok(options)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "lean-tests")]
    #[test]
    fn only_published_models_start_compilation_with_prebuilt_ir() -> Result<()> {
        let tools = Tools {
            driver: PathBuf::new(),
            lean: std::env::var_os("XLSYNTH_LEAN")
                .context("set XLSYNTH_LEAN")?
                .into(),
            jobs: 1,
        };
        let library = Path::new(env!("CARGO_MANIFEST_DIR")).join("lean");
        for limits in [Limits::Shipped, Limits::RemoveOverrides, Limits::Published] {
            let tmp = tempfile::tempdir()?;
            let root = tmp.path();
            let dir = root.join("target");
            fs::create_dir(&dir)?;
            stage_ir(&tools, &library, root, &dir, limits)?;
            let ir = dir.join("XlsynthLean/IR.olean");
            assert_eq!(ir.is_file(), limits == Limits::Published, "{limits:?}");
            if limits == Limits::Published {
                // The timed build must use the prebuilt module without
                // compiling it a second time.
                fs::remove_file(dir.join("XlsynthLean/IR.lean"))?;
            }
            fs::create_dir_all(dir.join("Generated/Function"))?;
            // Both the manifest and flat paths need a fresh IR build.
            if limits == Limits::Shipped {
                fs::write(
                    dir.join("Generated/Function/build-groups.json"),
                    r#"{"schema_version":1,"groups":[["Generated.Function"]]}"#,
                )?;
            }
            fs::write(
                dir.join("Generated/Function.lean"),
                "import XlsynthLean.IR\n",
            )?;
            compile(&tools, root, &dir, limits)?;
            assert!(ir.is_file());
            assert!(dir.join("Generated/Function.olean").is_file());
        }
        Ok(())
    }

    #[test]
    fn normalization_is_separate_and_preserves_every_other_byte() -> Result<()> {
        let root = tempfile::tempdir()?;
        let dir = root.path().join("model");
        let backup = root.path().join("original");
        fs::create_dir(&dir)?;
        let source =
            "set_option maxRecDepth 5000\nset_option linter.unusedVariables false\n#check Nat";
        fs::write(dir.join("M.lean"), source)?;
        assert_eq!(options(&dir, None)?.len(), 2);
        assert_eq!(options(&dir, Some(&backup))?.len(), 2);
        assert_eq!(fs::read_to_string(backup.join("M.lean"))?, source);
        assert_eq!(
            fs::read_to_string(dir.join("M.lean"))?,
            "set_option linter.unusedVariables false\n#check Nat"
        );
        Ok(())
    }
}
