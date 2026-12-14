// SPDX-License-Identifier: Apache-2.0

//! Opt-in end-to-end benchmarks. See README.md for the timing boundaries.

mod build;
mod models;
mod oracle;
mod proofs;
mod shape;
mod trial;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Limits {
    #[default]
    Shipped,
    Published,
    RemoveOverrides,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Workflow {
    Model,
    Proof,
}

/// One benchmark trial with a workload, workflow and settings.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Case {
    family: String,
    size: usize,
    workflow: Workflow,
    #[serde(default)]
    limits: Limits,
    #[serde(default)]
    partition_size: Option<NonZeroUsize>,
    #[serde(default)]
    proof_only: bool,
    /// Number of equivalence models to build simultaneously in a proof trial.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model_jobs: Option<usize>,
    /// Path to already lowered IR for a pinned external design.
    #[serde(default)]
    ir: Option<PathBuf>,
    #[serde(default)]
    top: Option<String>,
}

impl Case {
    fn jobs(&self, module_jobs: usize) -> Result<usize> {
        match (self.workflow, self.model_jobs) {
            (Workflow::Model, None) => Ok(module_jobs),
            (Workflow::Proof, None | Some(1)) => Ok(1),
            (Workflow::Proof, Some(2)) => Ok(2),
            _ => bail!("model_jobs must be 1 or 2 and applies only to proof trials"),
        }
    }
}

/// Trials in run order and a limit on parallel modules in model trials.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Suite {
    _spdx: Option<String>,
    jobs: NonZeroUsize,
    cases: Vec<Case>,
}

struct Tools {
    driver: PathBuf,
    lean: PathBuf,
    jobs: usize,
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    fs::write(path, serde_json::to_vec_pretty(value)?)?;
    Ok(())
}

/// Keep a command and its output even when a later stage fails. Separate
/// logs also let concurrent modules finish without sharing a pipe.
fn run(root: &Path, name: &str, command: &mut Command) -> Result<(Duration, bool)> {
    let log = root.join("logs").join(name);
    fs::create_dir_all(&log)?;
    fs::write(log.join("command"), format!("{command:?}\n"))?;
    command
        .stdout(fs::File::create(log.join("stdout"))?)
        .stderr(fs::File::create(log.join("stderr"))?);
    let start = Instant::now();
    let status = command
        .status()
        .with_context(|| format!("starting {name}"))?;
    let elapsed = start.elapsed();
    write_json(
        &log.join("exit.json"),
        &json!({
            "status": status.to_string(), "seconds": elapsed.as_secs_f64()
        }),
    )?;
    Ok((elapsed, status.success()))
}

fn checked(root: &Path, name: &str, command: &mut Command) -> Result<Duration> {
    let (elapsed, ok) = run(root, name, command)?;
    ensure!(
        ok,
        "{name} failed, see {}",
        root.join("logs").join(name).display()
    );
    Ok(elapsed)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    if let [verb, driver, lean, trial, top] = args.as_slice()
        && verb == Path::new("compare")
    {
        let tools = Tools {
            driver: driver.canonicalize()?,
            lean: std::path::absolute(lean)?,
            jobs: 1,
        };
        return build::compare(
            &tools,
            &trial.canonicalize()?,
            top.to_str().context("expected a function name")?,
        );
    }
    if let [verb, ir, top, interval] = args.as_slice()
        && verb == Path::new("inspect")
    {
        let shape = shape::inspect(
            &fs::read_to_string(ir)?,
            top.to_str().context("expected a function name")?,
            interval
                .to_str()
                .context("expected a split interval")?
                .parse()?,
        )?;
        println!("{}", serde_json::to_string_pretty(&shape)?);
        return Ok(());
    }
    let [driver, lean, library, manifest, output] = args.as_slice() else {
        bail!("usage: ir_scale DRIVER LEAN XLSYNTH_LEAN_DIR MANIFEST NEW_OUTPUT_DIR");
    };
    let input = fs::read(manifest)?;
    let suite: Suite = serde_json::from_slice(&input)?;
    ensure!(!suite.cases.is_empty(), "empty benchmark suite");
    let mut tools = Tools {
        driver: driver.canonicalize().context("locating release driver")?,
        // Keep the executable name when the path is an elan proxy.
        lean: std::path::absolute(lean)?,
        jobs: suite.jobs.get(),
    };
    fs::create_dir(output).context("the output directory must be new")?;
    let output = output.canonicalize()?;
    fs::write(output.join("manifest.json"), input)?;
    checked(
        &output,
        "driver-version",
        Command::new(&tools.driver).arg("--version"),
    )?;
    if suite.cases.iter().any(|c| c.workflow == Workflow::Model) {
        checked(
            &output,
            "lean-version",
            Command::new(&tools.lean)
                .current_dir(library)
                .arg("--version"),
        )?;
    }
    let mut failures = 0;
    for (i, case) in suite.cases.iter().enumerate() {
        let root = output.join(format!("{i:04}"));
        fs::create_dir(&root)?;
        let mut report = trial::Report::input();
        let jobs = case.jobs(suite.jobs.get());
        let limit = jobs.as_ref().ok().copied();
        let result = jobs.and_then(|limit| {
            tools.jobs = limit;
            trial::measure(&tools, library, case, &root, &mut report)
        });
        failures += usize::from(result.is_err());
        let row = json!({
            "case": case, "index": i, "jobs": limit,
            "outcome": match &result {
                Ok(outcome) => outcome,
                Err(_) => "failed",
            },
            "error": result.err().map(|e| format!("{e:#}")),
            "measurement": report,
        });
        write_json(&root.join("result.json"), &row)?;
        println!("{row}");
    }
    ensure!(failures == 0, "{failures} trial(s) failed");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proof_jobs_are_independent_of_the_module_limit() {
        let mut case: Case = serde_json::from_value(json!({
            "family": "pr", "workflow": "proof", "size": 128
        }))
        .unwrap();
        assert_eq!(case.jobs(4).unwrap(), 1);
        for count in [0, 3] {
            case.model_jobs = Some(count);
            assert!(case.jobs(4).is_err());
        }
        case.model_jobs = Some(2);
        assert_eq!(case.jobs(4).unwrap(), 2);
        case.workflow = Workflow::Model;
        assert!(case.jobs(4).is_err());
        case.model_jobs = None;
        assert_eq!(case.jobs(4).unwrap(), 4);
    }
}
