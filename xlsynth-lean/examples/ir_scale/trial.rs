// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use serde::Serialize;

use super::{Case, Limits, Tools, Workflow, build, checked, models, oracle, proofs, run};

/// Missing timings mean the stage never completed. Never score a timeout
/// or a successful prefix of a failed trial as a completed measurement.
#[derive(Default, Serialize)]
pub struct Report {
    stage: &'static str,
    export_s: Option<f64>,
    compile_s: Option<f64>,
    first_execution_s: Option<f64>,
    verified_proof_s: Option<f64>,
    native_checks_replayed: Option<u64>,
    proof_recheck_s: Option<f64>,
    vector_checks_s: Option<f64>,
    source_bytes: u64,
    olean_bytes: u64,
    options_from: &'static str,
    options: Vec<String>,
}

impl Report {
    /// Include invalid worker settings among the input failures.
    pub fn input() -> Self {
        Self {
            stage: "input",
            ..Self::default()
        }
    }
}

fn model_input(case: &Case) -> Result<(String, String)> {
    if let (Some(ir), Some(top)) = (&case.ir, &case.top) {
        ensure!(
            case.size == 1
                && (case.family == "external"
                    || (case.family == "sha256" && top == "__sha256__main")),
            "file inputs require family external (or sha256 with __sha256__main) and size 1"
        );
        return Ok((fs::read_to_string(ir)?, top.clone()));
    }
    ensure!(
        case.ir.is_none() && case.top.is_none(),
        "supply both ir and top"
    );
    match proofs::make(&case.family, case.size)? {
        Some(proof) => Ok((proof.ir, proof.lhs)),
        None => Ok((models::make(&case.family, case.size)?, "main".into())),
    }
}

pub fn measure(
    tools: &Tools,
    library: &Path,
    case: &Case,
    root: &Path,
    report: &mut Report,
) -> Result<&'static str> {
    let dir = root.join("target");
    fs::create_dir(&dir)?;
    let result = match case.workflow {
        Workflow::Model => model(tools, library, case, root, &dir, report),
        Workflow::Proof => proof(tools, case, root, &dir, report),
    };
    // Keep evidence of the effective settings on failures too. This scan is
    // deliberately outside both end-to-end timers.
    record_artifacts(root, case.workflow, report)?;
    if result.is_ok() {
        report.stage = "complete";
    }
    result
}

fn record_artifacts(root: &Path, workflow: Workflow, report: &mut Report) -> Result<()> {
    // The checker stages its own trusted helpers. A prepared copy can differ
    // even when the proof source and generated models are unchanged.
    report.options_from = if workflow == Workflow::Proof && root.join("checked").is_dir() {
        "checked"
    } else {
        "target"
    };
    let artifacts = root.join(report.options_from);
    report.options = build::options(&artifacts, None)?;
    for path in build::files(&artifacts)? {
        if workflow == Workflow::Model
            && path.parent() == Some(artifacts.join("XlsynthLean").as_path())
            && path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("IR.")
        {
            continue;
        }
        match path.extension().and_then(|s| s.to_str()) {
            Some("lean") => report.source_bytes += fs::metadata(path)?.len(),
            Some("olean") => report.olean_bytes += fs::metadata(path)?.len(),
            _ => {}
        }
    }
    Ok(())
}

fn normalize(case: &Case, root: &Path, dir: &Path) -> Result<Duration> {
    if case.limits != Limits::RemoveOverrides {
        return Ok(Duration::ZERO);
    }
    let start = Instant::now();
    let options = build::options(dir, Some(&root.join("original")))?;
    super::write_json(&root.join("original-options.json"), &options)?;
    Ok(start.elapsed())
}

fn execute(tools: &Tools, root: &Path, dir: &Path, limits: Limits, name: &str) -> Result<Duration> {
    let elapsed = checked(
        root,
        name,
        build::lean(tools, dir, limits)
            .arg("--run")
            .arg(root.join(format!("{name}.lean"))),
    )?;
    let stdout = fs::read_to_string(root.join("logs").join(name).join("stdout"))?;
    ensure!(
        stdout.lines().last() == Some(oracle::SUCCESS),
        "{name} did not confirm the result"
    );
    Ok(elapsed)
}

fn model(
    tools: &Tools,
    library: &Path,
    case: &Case,
    root: &Path,
    dir: &Path,
    report: &mut Report,
) -> Result<&'static str> {
    let (ir, top) = model_input(case)?;
    let input = root.join("input.ir");
    fs::write(&input, &ir)?;
    report.stage = "stage IR support";
    build::stage_ir(tools, library, root, dir, case.limits)?;
    if !case.proof_only {
        report.stage = "oracle";
        let (first, all) = oracle::check_source(&ir, &top, &case.family, case.size)?;
        fs::write(root.join("First.lean"), first)?;
        fs::write(root.join("Vectors.lean"), all)?;
    }
    let mut export = Command::new(&tools.driver);
    export
        .arg("ir-fn-to-lean")
        .arg(input)
        .args(["--top", &top])
        .arg("--output-dir")
        .arg(dir);
    if let Some(n) = case.partition_size {
        export.arg("--partition-size").arg(n.to_string());
    }
    if case.proof_only {
        export.arg("--proof-only");
    }
    report.stage = "export";
    let start = Instant::now();
    report.export_s = Some(checked(root, "export", &mut export)?.as_secs_f64());
    let override_removal_time = normalize(case, root, dir)?;
    report.stage = "compile";
    let compiling = Instant::now();
    build::compile(tools, root, dir, case.limits)?;
    report.compile_s = Some(compiling.elapsed().as_secs_f64());
    if case.proof_only {
        return Ok("compiled_noncomputable");
    }
    report.stage = "first execution";
    execute(tools, root, dir, case.limits, "First")?;
    report.first_execution_s = Some((start.elapsed() - override_removal_time).as_secs_f64());
    report.stage = "vector checks";
    report.vector_checks_s = Some(execute(tools, root, dir, case.limits, "Vectors")?.as_secs_f64());
    Ok("executed")
}

fn checker_command(tools: &Tools) -> Command {
    let mut command = Command::new(&tools.driver);
    command.arg("ir-fn-lean-check");
    if tools.jobs == 2 {
        command.args(["--model-jobs", "2"]);
    }
    command
}

fn proof(
    tools: &Tools,
    case: &Case,
    root: &Path,
    dir: &Path,
    report: &mut Report,
) -> Result<&'static str> {
    ensure!(
        case.partition_size.is_none() && !case.proof_only && case.limits != Limits::Published,
        "the proof workflow has no direct-export flags or published Lean invocation"
    );
    ensure!(
        case.ir.is_none() && case.top.is_none(),
        "external IR needs a matching proof"
    );
    let pair = match proofs::make(&case.family, case.size)? {
        Some(proof) => proof,
        None => models::equivalence(&case.family, case.size)?,
    };
    let input = root.join("input.ir");
    let source = root.join("proof-source/Proof.lean");
    let work = root.join("checked");
    let audit = root.join("audit.json");
    fs::write(&input, pair.ir)?;
    fs::create_dir(source.parent().unwrap())?;
    fs::write(&source, pair.source)?;
    report.stage = "prepare";
    let start = Instant::now();
    report.export_s = Some(
        checked(
            root,
            "prepare",
            Command::new(&tools.driver)
                .arg("ir-fn-lean-prepare")
                .arg("--lhs")
                .arg(&input)
                .arg("--rhs")
                .arg(&input)
                .args(["--lhs-top", &pair.lhs, "--rhs-top", &pair.rhs])
                .arg("--output-dir")
                .arg(dir),
        )?
        .as_secs_f64(),
    );
    let override_removal_time = normalize(case, root, dir)?;
    report.stage = "check";
    let mut check = checker_command(tools);
    check
        .arg("--target-dir")
        .arg(dir)
        .arg("--proof")
        .arg(source)
        .args(["--proof-theorem", pair.theorem])
        .arg("--lean")
        .arg(&tools.lean)
        .arg("--work-dir")
        .arg(&work)
        .arg("--output-json")
        .arg(&audit);
    let (_, ok) = run(root, "check", &mut check)?;
    let elapsed = start.elapsed() - override_removal_time;
    let raw = fs::read_to_string(audit).context("missing checker report")?;
    let outcome: serde_json::Value = serde_json::from_str(&raw)?;
    if pair.expect_failure {
        let diagnostic = outcome["error"].as_str().unwrap_or_default();
        ensure!(
            !ok && outcome["status"] == "failed"
                && diagnostic.contains("user proof compilation")
                && diagnostic.contains("route bypass did not preserve wire order"),
            "wrong outcome for swapped wires, inspect audit.json"
        );
        return Ok("rejected_swapped_wires");
    }
    ensure!(
        ok && outcome["status"] == "accepted_by_lean" && outcome["audit_performed"] == true,
        "proof was not accepted and audited, inspect audit.json"
    );
    report.verified_proof_s = Some(elapsed.as_secs_f64());
    report.native_checks_replayed = outcome["native_checks_replayed"].as_u64();
    // Isolate re-elaboration with compiled models. This does not re-audit the
    // theorem and is never used as the end-to-end proof result.
    report.stage = "proof recheck";
    report.proof_recheck_s = Some(
        checked(
            root,
            "recheck",
            build::lean(tools, &work, case.limits).arg("Proof.lean"),
        )?
        .as_secs_f64(),
    );
    Ok("verified")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checker_only_requests_parallelism_for_two_jobs() {
        let mut tools = Tools {
            driver: "xlsynth-driver".into(),
            lean: "lean".into(),
            jobs: 1,
        };
        let serial = checker_command(&tools);
        assert!(serial.get_args().eq(["ir-fn-lean-check"]));
        tools.jobs = 2;
        let parallel = checker_command(&tools);
        assert!(
            parallel
                .get_args()
                .eq(["ir-fn-lean-check", "--model-jobs", "2"])
        );
    }

    #[test]
    fn report_follows_the_helpers_staged_by_the_checker() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path();
        let mut report = Report::default();
        fs::create_dir(root.join("target"))?;
        fs::write(root.join("target/IRProof.lean"), "-- normalized")?;
        record_artifacts(root, Workflow::Proof, &mut report)?;
        assert_eq!(report.options_from, "target");
        assert!(report.options.is_empty());

        fs::create_dir(root.join("checked"))?;
        fs::write(
            root.join("checked/IRProof.lean"),
            "set_option maxRecDepth 5000\n",
        )?;
        let mut report = Report::default();
        record_artifacts(root, Workflow::Proof, &mut report)?;
        assert_eq!(report.options_from, "checked");
        assert_eq!(
            report.options,
            ["IRProof.lean:1 set_option maxRecDepth 5000"]
        );
        Ok(())
    }

    #[test]
    fn fixed_controls_require_size_zero() -> Result<()> {
        for (family, top) in [("route-control", "twice"), ("duplicates-control", "both")] {
            let mut case: Case = serde_json::from_value(serde_json::json!({
                "family": family, "size": 0, "workflow": "model"
            }))?;
            assert_eq!(model_input(&case)?.1, top);
            case.size = 6144;
            assert!(model_input(&case).is_err(), "{family}");
        }
        Ok(())
    }

    #[test]
    fn file_inputs_cannot_replace_generated_cases() -> Result<()> {
        let input = tempfile::NamedTempFile::new()?;
        let mut case: Case = serde_json::from_value(serde_json::json!({
            "family":"chain", "size":6144, "workflow":"model",
            "ir":input.path(), "top":"main"
        }))?;
        assert!(model_input(&case).is_err());
        case.family = "external".into();
        assert!(model_input(&case).is_err());
        case.size = 1;
        assert_eq!(model_input(&case)?.1, "main");
        Ok(())
    }
}
