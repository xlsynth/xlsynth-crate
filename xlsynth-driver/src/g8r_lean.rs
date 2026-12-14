// SPDX-License-Identifier: Apache-2.0

use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Arg, ArgAction, ArgMatches, Command};
use serde::Serialize;
use xlsynth_g8r::aig_serdes::g8r::load_gate_fn_from_path;
use xlsynth_lean::{
    LeanIrAxiomPolicy, LeanIrModelCompilation, LeanIrProofOptions, LeanIrProofSources,
    LeanProofSources, LeanTheoremName, prepare_equivalence_target, run_equivalence_proof,
    run_ir_function_equivalence_proof_with_options,
};

use crate::common::write_stdout;

/// Defines the command that prepares an AAG-backed Lean equivalence target.
pub fn prepare_command() -> Command {
    Command::new("g8r-lean-prepare")
        .about("Emits two AAG files and one Lean equivalence target using the shared AAG loader")
        .arg(
            Arg::new("lhs")
                .long("lhs")
                .required(true)
                .value_name("PATH")
                .help("Left combinational .g8r or .g8rbin design"),
        )
        .arg(
            Arg::new("rhs")
                .long("rhs")
                .required(true)
                .value_name("PATH")
                .help("Right combinational .g8r or .g8rbin design"),
        )
        .arg(
            Arg::new("output-dir")
                .long("output-dir")
                .required(true)
                .value_name("DIR")
                .help("Directory for the generated Lean target bundle"),
        )
}

/// Defines the command that runs a user proof against a prepared target.
pub fn check_command(name: &'static str) -> Command {
    let command = Command::new(name)
        .about("Runs a supplied Lean proof against a prepared equivalence target")
        .arg(
            Arg::new("target-dir")
                .long("target-dir")
                .required(true)
                .value_name("DIR")
                .help("Target bundle written by the corresponding prepare command"),
        )
        .arg(
            Arg::new("proof-root")
                .long("proof-root")
                .value_name("DIR")
                .help(
                    "Root used for Lean module paths; defaults to the directory containing --proof",
                ),
        )
        .arg(
            Arg::new("proof-source")
                .long("proof-source")
                .value_name("PATH")
                .action(ArgAction::Append)
                .help("Additional Lean module under the proof root; repeat for multiple modules"),
        )
        .arg(
            Arg::new("lean")
                .long("lean")
                .required(true)
                .value_name("PATH")
                .help("Explicit Lean executable path"),
        )
        .arg(
            Arg::new("work-dir")
                .long("work-dir")
                .value_name("DIR")
                .help("Empty proof work directory; defaults to a temporary directory"),
        )
        .arg(
            Arg::new("output-json")
                .long("output-json")
                .value_name("PATH")
                .help("Write a machine-readable result and captured diagnostics"),
        );
    let proof = Arg::new("proof")
        .long("proof")
        .required(true)
        .value_name("PATH");
    if name == "ir-fn-lean-check" {
        command
            .arg(proof.help("Lean module defining the equivalence theorem"))
            .arg(
                Arg::new("proof-theorem")
                    .long("proof-theorem")
                    .required(true)
                    .value_name("NAME")
                    .value_parser(LeanTheoremName::new)
                    .help("Qualified name of the theorem proving Target.Equivalent"),
            )
            .arg(
                Arg::new("model-jobs")
                    .long("model-jobs")
                    .value_name("1|2")
                    .default_value("1")
                    .value_parser(|jobs: &str| match jobs {
                        "1" => Ok(LeanIrModelCompilation::Sequential),
                        "2" => Ok(LeanIrModelCompilation::Parallel),
                        _ => Err("expected 1 or 2"),
                    })
                    .help("Use 2 to build Lhs and Rhs concurrently with two Lean workers per model. Both models must fit in memory at once"),
            )
            .arg(
                Arg::new("reject-native-checks")
                    .long("reject-native-checks")
                    .action(ArgAction::SetTrue)
                    .help("Require the theorem to depend only on propext, Classical.choice and Quot.sound"),
            )
    } else {
        command.arg(proof.help(
            "File containing a complete Lean proof term for Target.Equivalent, such as by ...",
        ))
    }
}

/// Checks graph interfaces and writes AAG files with one shared-loader target.
pub fn handle_prepare(matches: &ArgMatches) -> Result<(), String> {
    let lhs = load_gate_fn_from_path(Path::new(matches.get_one::<String>("lhs").unwrap()))?;
    let rhs = load_gate_fn_from_path(Path::new(matches.get_one::<String>("rhs").unwrap()))?;
    prepare_equivalence_target(&lhs, &rhs)
        .map_err(|error| error.to_string())?
        .write_to(Path::new(matches.get_one::<String>("output-dir").unwrap()))
        .map_err(|error| error.to_string())
}

/// Machine-readable outcome of a Lean proof invocation.
#[derive(Serialize)]
struct CheckReport {
    status: &'static str,
    audit_performed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    native_checks_replayed: Option<usize>,
    lean_version: Option<String>,
    elapsed_ms: u128,
    stdout: String,
    stderr: String,
    error: Option<String>,
}

/// Stages proof inputs, invokes Lean, and emits optional JSON on either
/// outcome.
pub fn handle_check(matches: &ArgMatches, word_level: bool) -> Result<(), String> {
    let proof = PathBuf::from(matches.get_one::<String>("proof").unwrap());
    let proof_root = matches
        .get_one::<String>("proof-root")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            proof
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf()
        });
    let modules = matches
        .get_many::<String>("proof-source")
        .into_iter()
        .flatten()
        .map(PathBuf::from)
        .collect();
    let temporary = if matches.get_one::<String>("work-dir").is_none() {
        Some(
            tempfile::Builder::new()
                .prefix("xlsynth-lean-check-")
                .tempdir()
                .map_err(|error| error.to_string())?,
        )
    } else {
        None
    };
    let work_root = matches
        .get_one::<String>("work-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| temporary.as_ref().unwrap().path().to_path_buf());
    let started = Instant::now();
    let lean = Path::new(matches.get_one::<String>("lean").unwrap());
    let target = Path::new(matches.get_one::<String>("target-dir").unwrap());
    let outcome = if word_level {
        let sources = LeanIrProofSources {
            root: proof_root,
            module: proof,
            theorem: matches
                .get_one::<LeanTheoremName>("proof-theorem")
                .unwrap()
                .clone(),
            modules,
        };
        let axiom_policy = if matches.get_flag("reject-native-checks") {
            LeanIrAxiomPolicy::RejectNativeChecks
        } else {
            LeanIrAxiomPolicy::ReplayNativeChecks
        };
        let options = LeanIrProofOptions {
            axiom_policy,
            model_compilation: *matches
                .get_one::<LeanIrModelCompilation>("model-jobs")
                .unwrap(),
        };
        run_ir_function_equivalence_proof_with_options(lean, target, &sources, &work_root, options)
    } else {
        let sources = LeanProofSources {
            root: proof_root,
            body: proof,
            modules,
        };
        run_equivalence_proof(lean, target, &sources, &work_root)
    };
    let report = match outcome {
        Ok(output) => CheckReport {
            status: "accepted_by_lean",
            audit_performed: output.native_checks_replayed.is_some(),
            native_checks_replayed: output.native_checks_replayed,
            lean_version: Some(output.lean_version),
            elapsed_ms: started.elapsed().as_millis(),
            stdout: output.stdout,
            stderr: output.stderr,
            error: None,
        },
        Err(failure) => CheckReport {
            status: "failed",
            audit_performed: false,
            native_checks_replayed: None,
            lean_version: failure.lean_version,
            elapsed_ms: started.elapsed().as_millis(),
            stdout: failure.stdout,
            stderr: failure.stderr,
            error: Some(failure.error.to_string()),
        },
    };
    if let Some(path) = matches.get_one::<String>("output-json") {
        let json = serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?;
        std::fs::write(path, format!("{json}\n"))
            .map_err(|error| format!("writing Lean proof report '{path}': {error}"))?;
    }
    if let Some(error) = report.error {
        return Err(error);
    }
    write_stdout(&report.stdout);
    if !report.stderr.is_empty() {
        eprint!("{}", report.stderr);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::error::ErrorKind;
    use xlsynth_lean::LeanIrModelCompilation;

    use super::check_command;

    #[test]
    fn theorem_selection_and_proof_options_are_ir_only() {
        let inputs = [
            "--target-dir",
            "target",
            "--proof",
            "Proof.lean",
            "--lean",
            "lean",
        ];
        let ir_args = ["ir-fn-lean-check"].into_iter().chain(inputs);
        let gate_args = ["g8r-lean-check"].into_iter().chain(inputs);
        let theorem = ["--proof-theorem", "Proof.equivalent"];
        assert_eq!(
            check_command("ir-fn-lean-check")
                .try_get_matches_from(ir_args.clone())
                .unwrap_err()
                .kind(),
            ErrorKind::MissingRequiredArgument
        );
        let ir_args = ir_args.chain(theorem);
        let default = check_command("ir-fn-lean-check")
            .try_get_matches_from(ir_args.clone())
            .unwrap();
        assert!(!default.get_flag("reject-native-checks"));
        assert_eq!(
            default.get_one::<LeanIrModelCompilation>("model-jobs"),
            Some(&LeanIrModelCompilation::Sequential)
        );
        assert!(
            check_command("ir-fn-lean-check")
                .try_get_matches_from(ir_args.clone().chain(["--model-jobs", "3"]))
                .is_err()
        );
        let strict = check_command("ir-fn-lean-check")
            .try_get_matches_from(ir_args.chain(["--reject-native-checks", "--model-jobs", "2"]))
            .unwrap();
        assert!(strict.get_flag("reject-native-checks"));
        assert_eq!(
            strict.get_one::<LeanIrModelCompilation>("model-jobs"),
            Some(&LeanIrModelCompilation::Parallel)
        );
        check_command("g8r-lean-check")
            .try_get_matches_from(gate_args.clone())
            .unwrap();
        assert_eq!(
            check_command("g8r-lean-check")
                .try_get_matches_from(gate_args.clone().chain(theorem))
                .unwrap_err()
                .kind(),
            ErrorKind::UnknownArgument
        );
        assert_eq!(
            check_command("g8r-lean-check")
                .try_get_matches_from(gate_args.clone().chain(["--model-jobs", "2"]))
                .unwrap_err()
                .kind(),
            ErrorKind::UnknownArgument
        );
        assert_eq!(
            check_command("g8r-lean-check")
                .try_get_matches_from(gate_args.chain(["--reject-native-checks"]))
                .unwrap_err()
                .kind(),
            ErrorKind::UnknownArgument
        );
    }
}
