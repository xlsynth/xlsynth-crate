// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::thread;

use xlsynth_g8r::aig::GateFn;

use crate::gate_fn::export_gate_fn_aag;
use crate::ir_proof::FIXED_IR_PROOF_FILES;
use crate::process::{ProcessOutput, resolve_lean_executable, run_lean_process};
use crate::support::{AIG_PROOF_SUPPORT, IR, IR_SUPPORT, Module, TOOLCHAIN_PATH, write_file};
use crate::{InterfaceDirection, LeanError, LeanModuleName};

mod block;
pub(crate) use block::{BlockProofModules, check_block_proof};

const CHECK_SOURCE: &str = r#"-- SPDX-License-Identifier: Apache-2.0

import Target
import UserProof

example : Target.Equivalent := UserProof.equivalent
"#;

const TARGET_MODULE: &str = "Target.lean";
const TARGET_ARTIFACTS: &[&str] = &["Lhs.aag", "Rhs.aag", TARGET_MODULE, "Check.lean"];
const IR_MODELS: [&str; 2] = ["Generated/Lhs.lean", "Generated/Rhs.lean"];

const TACTIC_SOURCES: &[(&str, &[u8])] = include!(concat!(env!("OUT_DIR"), "/tactics.rs"));

/// Mechanically generated circuits and root proposition for an equivalence
/// proof.
#[derive(Debug, Clone)]
pub struct LeanEquivalenceTarget {
    lhs_aag: String,
    rhs_aag: String,
    input_count: usize,
    output_count: usize,
}

impl LeanEquivalenceTarget {
    /// Writes the complete prepared target using a fixed portable layout.
    pub fn write_to(&self, root: &Path) -> Result<(), LeanError> {
        AIG_PROOF_SUPPORT.write_to(root)?;
        write_file(root, Path::new("Lhs.aag"), self.lhs_aag.as_bytes())?;
        write_file(root, Path::new("Rhs.aag"), self.rhs_aag.as_bytes())?;
        let target_source = target_source(self.input_count, self.output_count);
        write_file(root, Path::new(TARGET_MODULE), target_source.as_bytes())?;
        write_file(root, Path::new("Check.lean"), CHECK_SOURCE.as_bytes())
    }
}

/// Defines both circuits through the shared AAG loader and the root
/// proposition.
fn target_source(input_count: usize, output_count: usize) -> String {
    format!(
        r#"-- SPDX-License-Identifier: Apache-2.0

import XlsynthLean.Aag

namespace Generated.Lhs

def circuit : XlsynthLean.Aig.Circuit {input_count} {output_count} :=
  (XlsynthLean.Aag.parse {input_count} {output_count}
    (include_str "Lhs.aag")).toOption.get (by native_decide)

def eval (inputs : BitVec {input_count}) : BitVec {output_count} :=
  circuit.eval inputs

end Generated.Lhs

namespace Generated.Rhs

def circuit : XlsynthLean.Aig.Circuit {input_count} {output_count} :=
  (XlsynthLean.Aag.parse {input_count} {output_count}
    (include_str "Rhs.aag")).toOption.get (by native_decide)

def eval (inputs : BitVec {input_count}) : BitVec {output_count} :=
  circuit.eval inputs

end Generated.Rhs

namespace Target

abbrev Equivalent : Prop :=
  XlsynthLean.Aig.Circuit.Equivalent Generated.Lhs.circuit Generated.Rhs.circuit

end Target
"#
    )
}

/// User-authored proof body, with helper paths relative to `root`.
///
/// The body is a complete Lean term, such as `by ...`. The runner generates
/// `UserProof.lean` with imports and the fixed theorem declaration. Helpers
/// retain their paths relative to `root`, which determine their Lean module
/// names. A helper can import `XlsynthTactics` to use the bundled tactics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeanProofSources {
    pub root: PathBuf,
    pub body: PathBuf,
    pub modules: Vec<PathBuf>,
}

/// Fully qualified Lean declaration name selected by an IR equivalence target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeanTheoremName(String);

impl LeanTheoremName {
    /// Accept dotted identifiers (including names declared at the root).
    pub fn new(name: &str) -> Result<Self, LeanError> {
        let valid = name.split('.').all(|part| {
            let mut chars = part.chars();
            chars.next().is_some_and(|c| c.is_alphabetic() || c == '_')
                && chars.all(|c| c.is_alphanumeric() || c == '_' || c == '\'')
        });
        if !valid || name.split('.').next() == Some("_root_") {
            return Err(LeanError::InvalidProofSources(format!(
                "invalid Lean proof theorem name {name:?}"
            )));
        }
        Ok(Self(name.to_owned()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// A user module defining the selected IR theorem, and its available imports.
/// The runner supplies imported `XlsynthTactics` modules automatically.
/// A supplied copy of a bundled module must have identical contents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeanIrProofSources {
    pub root: PathBuf,
    pub module: PathBuf,
    pub theorem: LeanTheoremName,
    pub modules: Vec<PathBuf>,
}

/// Axiom policy applied to the selected IR theorem and its dependencies.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LeanIrAxiomPolicy {
    /// Allow the three standard axioms and replay closed Boolean checks.
    #[default]
    ReplayNativeChecks,
    /// Allow only `propext`, `Classical.choice`, and `Quot.sound`.
    RejectNativeChecks,
}

/// How to compile the two generated IR models before building the target.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LeanIrModelCompilation {
    /// Compile Lhs, then Rhs, using Lean's default thread count.
    #[default]
    Sequential,
    /// Compile independent models concurrently with `-j2` per Lean process.
    /// Both models must fit in memory together.
    Parallel,
}

/// Model compilation and theorem verification settings for an IR proof.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LeanIrProofOptions {
    pub axiom_policy: LeanIrAxiomPolicy,
    pub model_compilation: LeanIrModelCompilation,
}

/// Captured diagnostics from a successful equivalence proof check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeanProofOutput {
    /// Version string reported by the selected Lean executable.
    pub lean_version: String,
    /// Number of distinct native Boolean axioms replayed across the target
    /// and proof. Successful checks always return `Some`, including `Some(0)`.
    pub native_checks_replayed: Option<usize>,
    /// Combined standard output from the compilation steps.
    pub stdout: String,
    /// Combined standard error from the compilation steps.
    pub stderr: String,
}

impl LeanProofOutput {
    fn append(&mut self, output: &ProcessOutput) {
        self.stdout.push_str(&output.stdout);
        self.stderr.push_str(&output.stderr);
    }
}

/// A failed proof invocation with its available version and process
/// diagnostics.
#[derive(Debug, thiserror::Error)]
#[error("{error}")]
pub struct LeanProofFailure {
    /// Underlying staging, process, or proof error.
    #[source]
    pub error: Box<LeanError>,
    /// Version reported by Lean, if the version query succeeded.
    pub lean_version: Option<String>,
    /// Standard output through the first failure in build order. If Lhs
    /// fails, output from a concurrent Rhs build is omitted.
    pub stdout: String,
    /// Standard error through the same first failure as `stdout`.
    pub stderr: String,
}

impl LeanProofFailure {
    /// Adds diagnostics from completed compilation steps to a failure.
    fn with_output(error: LeanError, output: &LeanProofOutput) -> Self {
        let mut failure = Self::from(error);
        failure.lean_version = Some(output.lean_version.clone());
        failure.stdout.insert_str(0, &output.stdout);
        failure.stderr.insert_str(0, &output.stderr);
        failure
    }
}

impl From<LeanError> for LeanProofFailure {
    fn from(error: LeanError) -> Self {
        let (stdout, stderr) = match &error {
            LeanError::ProcessFailed { stdout, stderr, .. } => (stdout.clone(), stderr.clone()),
            _ => (String::new(), String::new()),
        };
        Self {
            error: Box::new(error),
            lean_version: None,
            stdout,
            stderr,
        }
    }
}

/// Prepares the exact Lean equivalence target for two combinational gate
/// graphs.
///
/// Input and output ports must have matching names and widths in the same
/// order.
pub fn prepare_equivalence_target(
    lhs: &GateFn,
    rhs: &GateFn,
) -> Result<LeanEquivalenceTarget, LeanError> {
    validate_matching_interfaces(lhs, rhs)?;
    let (interface, lhs_aag) = export_gate_fn_aag(lhs)?;
    let (_, rhs_aag) = export_gate_fn_aag(rhs)?;
    Ok(LeanEquivalenceTarget {
        lhs_aag,
        rhs_aag,
        input_count: interface.input_bit_count(),
        output_count: interface.output_bit_count(),
    })
}

/// Runs a supplied proof against a prepared target in an empty work directory.
///
/// The proof body is inserted into a generated declaration of
/// `UserProof.equivalent : Target.Equivalent`. Every supplied helper module is
/// imported mechanically. Dependencies are discovered with Lean's `--src-deps`
/// mode and compiled in dependency order. Solver selection is left to Lean's
/// default lookup.
///
/// The verifier rechecks the theorem against the prepared target and audits
/// its transitive dependencies. It accepts only `propext`, `Classical.choice`,
/// `Quot.sound` and closed Boolean checks it successfully replays using Lean's
/// compiler. A reachable `sorry` fails. This function does not sandbox Lean.
pub fn run_equivalence_proof(
    lean_executable: &Path,
    target_root: &Path,
    proof_sources: &LeanProofSources,
    work_root: &Path,
) -> Result<LeanProofOutput, LeanProofFailure> {
    let artifacts = AIG_PROOF_SUPPORT
        .paths()
        .chain(TARGET_ARTIFACTS.iter().copied())
        .collect::<Vec<_>>();
    run_prepared_proof(
        lean_executable,
        target_root,
        ProofInputs::Aig(proof_sources),
        work_root,
        &artifacts,
        LeanIrModelCompilation::Sequential,
    )
}

/// Checks the named theorem against the generated IR equality, replaying
/// native Boolean checks in its transitive axiom dependencies.
pub fn run_ir_function_equivalence_proof(
    lean_executable: &Path,
    target_root: &Path,
    proof_sources: &LeanIrProofSources,
    work_root: &Path,
) -> Result<LeanProofOutput, LeanProofFailure> {
    run_ir_function_equivalence_proof_with_policy(
        lean_executable,
        target_root,
        proof_sources,
        work_root,
        LeanIrAxiomPolicy::ReplayNativeChecks,
    )
}

/// Compiles the models sequentially and enforces the given IR axiom policy.
pub fn run_ir_function_equivalence_proof_with_policy(
    lean_executable: &Path,
    target_root: &Path,
    proof_sources: &LeanIrProofSources,
    work_root: &Path,
    policy: LeanIrAxiomPolicy,
) -> Result<LeanProofOutput, LeanProofFailure> {
    run_ir_function_equivalence_proof_with_options(
        lean_executable,
        target_root,
        proof_sources,
        work_root,
        LeanIrProofOptions {
            axiom_policy: policy,
            ..Default::default()
        },
    )
}

/// Checks the named IR equivalence theorem with the selected model build mode
/// and axiom policy. Parallel builds wait for both models and report the
/// Lhs error if both fail.
pub fn run_ir_function_equivalence_proof_with_options(
    lean_executable: &Path,
    target_root: &Path,
    proof_sources: &LeanIrProofSources,
    work_root: &Path,
    options: LeanIrProofOptions,
) -> Result<LeanProofOutput, LeanProofFailure> {
    let artifacts = IR_SUPPORT
        .paths()
        .chain(IR_MODELS)
        .chain([TARGET_MODULE])
        .chain(FIXED_IR_PROOF_FILES.iter().map(|&(path, _)| path))
        .collect::<Vec<_>>();
    run_prepared_proof(
        lean_executable,
        target_root,
        ProofInputs::Ir(proof_sources, options.axiom_policy),
        work_root,
        &artifacts,
        options.model_compilation,
    )
}

/// Selects the target's support files and the verifier's axiom policy.
#[derive(Clone, Copy)]
enum ProofInputs<'a> {
    Aig(&'a LeanProofSources),
    Ir(&'a LeanIrProofSources, LeanIrAxiomPolicy),
}

/// Stages the fixed target before any user modules and checks the generated
/// root theorem.
fn run_prepared_proof(
    lean_executable: &Path,
    target_root: &Path,
    proof_sources: ProofInputs<'_>,
    work_root: &Path,
    artifacts: &[&str],
    model_compilation: LeanIrModelCompilation,
) -> Result<LeanProofOutput, LeanProofFailure> {
    let lean_executable = resolve_lean_executable(lean_executable)?;
    let work_root = absolute_path(work_root)?;
    prepare_empty_work_directory(&work_root)?;
    let fixed_files = match proof_sources {
        ProofInputs::Aig(_) => &[][..],
        ProofInputs::Ir(..) => FIXED_IR_PROOF_FILES,
    };
    let deferred = copy_prepared_target(target_root, &work_root, artifacts, fixed_files)?;
    run_with_diagnostics(&lean_executable, &work_root, |result| {
        let generated_modules = compile_target(
            &lean_executable,
            &work_root,
            proof_sources,
            model_compilation,
            result,
        )?;
        check_proof_against_target(
            &lean_executable,
            &work_root,
            &generated_modules,
            proof_sources,
            deferred,
            result,
        )
    })
}

/// Preserve the Lean version and completed steps' diagnostics on failure.
fn run_with_diagnostics(
    lean: &Path,
    work: &Path,
    run: impl FnOnce(&mut LeanProofOutput) -> Result<(), LeanError>,
) -> Result<LeanProofOutput, LeanProofFailure> {
    let version_output = run_lean_process(
        lean,
        work,
        &[work],
        "version query",
        &[OsString::from("--version")],
    )?;
    let mut result = LeanProofOutput {
        lean_version: version_output.stdout.trim().to_string(),
        native_checks_replayed: None,
        stdout: String::new(),
        stderr: String::new(),
    };

    run(&mut result).map_err(|error| LeanProofFailure::with_output(error, &result))?;
    Ok(result)
}

/// Freeze the compiled target before Lean sees candidate code, including
/// during dependency discovery. Kernel replay uses these original objects.
fn check_proof_against_target(
    lean: &Path,
    work: &Path,
    target_modules: &[PathBuf],
    proof_sources: ProofInputs<'_>,
    deferred: DeferredProofLibraries,
    result: &mut LeanProofOutput,
) -> Result<(), LeanError> {
    let ir_selection = match proof_sources {
        ProofInputs::Aig(_) => None,
        ProofInputs::Ir(ir, policy) => Some((&ir.theorem, policy)),
    };
    let mut target_objects = read_compiled_modules(work, target_modules)?;
    let mut proof_modules = stage_proof_sources(proof_sources, work, target_modules)?;
    let order = order_proof_modules(
        lean,
        work,
        &mut proof_modules,
        target_modules,
        deferred.sources,
    )?;
    if !order.libraries.is_empty() {
        compile_ir_libraries(
            lean,
            work,
            order.libraries,
            &deferred.toolchain_pin,
            &mut target_objects,
            result,
        )?;
    }
    for relative in order.modules {
        compile_module(lean, work, &relative, "user proof compilation", result)?;
    }
    verify_compiled_proof(
        lean,
        work,
        target_objects,
        &proof_modules,
        ir_selection,
        result,
    )
}

/// Builds the support modules, the IR models (if any), then their target.
fn compile_target(
    lean: &Path,
    root: &Path,
    inputs: ProofInputs<'_>,
    mode: LeanIrModelCompilation,
    result: &mut LeanProofOutput,
) -> Result<Vec<PathBuf>, LeanError> {
    let (support, model_compilation) = match inputs {
        ProofInputs::Aig(_) => (AIG_PROOF_SUPPORT, None),
        ProofInputs::Ir(..) => (IR_SUPPORT, Some(mode)),
    };
    let compile = |path: &str, flags: &[&str]| {
        run_module_compilation(
            lean,
            root,
            Path::new(path),
            "generated target compilation",
            flags,
        )
    };
    let mut modules = Vec::new();
    for path in support.module_paths() {
        result.append(&compile(path, &[])?);
        modules.push(PathBuf::from(path));
    }
    if let Some(mode) = model_compilation {
        match mode {
            LeanIrModelCompilation::Sequential => {
                for path in IR_MODELS {
                    result.append(&compile(path, &[])?);
                }
            }
            LeanIrModelCompilation::Parallel => {
                let [lhs, rhs] = IR_MODELS;
                let flags = ["-j2"];
                thread::scope(|scope| -> Result<(), LeanError> {
                    let left = thread::Builder::new()
                        .spawn_scoped(scope, || compile(lhs, &flags))
                        .map_err(|source| LeanError::Io {
                            operation: "starting model compilation thread",
                            path: root.join(lhs),
                            source,
                        })?;
                    let right = compile(rhs, &flags);
                    // Wait for both processes before propagating either
                    // failure. Keep the same diagnostic order as a sequential
                    // build.
                    let left = left
                        .join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                    result.append(&left?);
                    result.append(&right?);
                    Ok(())
                })?;
            }
        }
        modules.extend(IR_MODELS.map(PathBuf::from));
    }
    result.append(&compile(TARGET_MODULE, &[])?);
    modules.push(PathBuf::from(TARGET_MODULE));
    Ok(modules)
}

/// Discovery selects libraries, but no files from the proof directory can
/// supply their trusted inputs. Use the original IR module and toolchain pin.
fn compile_ir_libraries(
    lean: &Path,
    work_root: &Path,
    libraries: &[Module],
    toolchain: &[u8],
    target_objects: &mut BTreeMap<PathBuf, Vec<u8>>,
    result: &mut LeanProofOutput,
) -> Result<(), LeanError> {
    let build = tempfile::tempdir().map_err(LeanError::TemporaryDirectory)?;
    let root = build.path();
    write_file(root, Path::new(TOOLCHAIN_PATH), toolchain)?;
    for (path, bytes) in target_objects.iter() {
        if path.starts_with("XlsynthLean") {
            write_file(root, path, bytes)?;
        }
    }
    let mut modules = Vec::new();
    for &(name, source) in libraries {
        let path = Path::new(name);
        write_file(root, path, source)?;
        compile_module(lean, root, path, "IR proof library compilation", result)?;
        modules.push(path.to_path_buf());
    }
    let objects = read_compiled_modules(root, &modules)?;
    for (path, bytes) in &objects {
        write_file(work_root, path, bytes)?;
    }
    target_objects.extend(objects);
    Ok(())
}

/// Reads the public .olean and any split module parts that Lean emitted.
fn read_compiled_modules(
    root: &Path,
    modules: &[PathBuf],
) -> Result<BTreeMap<PathBuf, Vec<u8>>, LeanError> {
    let mut files = BTreeMap::new();
    for module in modules {
        for extension in ["olean", "olean.server", "olean.private", "ir.sig", "ir"] {
            let relative = module.with_extension(extension);
            let path = root.join(&relative);
            match fs::read(&path) {
                Ok(bytes) => {
                    files.insert(relative, bytes);
                }
                Err(error)
                    if extension != "olean" && error.kind() == std::io::ErrorKind::NotFound =>
                {
                    // Legacy Lean modules have no separate module parts.
                }
                Err(source) => {
                    return Err(LeanError::Io {
                        operation: "reading compiled Lean module",
                        path,
                        source,
                    });
                }
            }
        }
    }
    Ok(files)
}

/// Starts the crate-owned checker without user sources or frontend extensions
/// on its Lean search path. Only declared compiled modules cross this boundary.
fn verify_compiled_proof(
    lean: &Path,
    work_root: &Path,
    target_objects: BTreeMap<PathBuf, Vec<u8>>,
    proof_modules: &[PathBuf],
    ir_selection: Option<(&LeanTheoremName, LeanIrAxiomPolicy)>,
    result: &mut LeanProofOutput,
) -> Result<(), LeanError> {
    let verification = tempfile::Builder::new()
        .prefix("xlsynth-lean-verify-")
        .tempdir()
        .map_err(LeanError::TemporaryDirectory)?;
    let root = verification.path();
    let objects = root.join("modules");
    let proof_objects = read_compiled_modules(work_root, proof_modules)?;
    for (path, bytes) in target_objects.into_iter().chain(proof_objects) {
        if objects.join(&path).exists() {
            return Err(LeanError::InvalidProofSources(format!(
                "compiled module path {} collides with another artifact",
                path.display()
            )));
        }
        write_file(&objects, &path, &bytes)?;
    }
    let verifier = Path::new("VerifyEquivalence.lean");
    write_file(
        root,
        verifier,
        include_bytes!("../lean/VerifyEquivalence.lean"),
    )?;
    let mut args = vec![
        OsString::from("--run"),
        root.join(verifier).into_os_string(),
        objects.into_os_string(),
    ];
    if let Some((theorem, policy)) = ir_selection {
        let mode = match policy {
            LeanIrAxiomPolicy::ReplayNativeChecks => "ir",
            LeanIrAxiomPolicy::RejectNativeChecks => "ir-strict",
        };
        args.push(mode.into());
        args.push(theorem.as_str().into());
    } else {
        args.push("aig".into());
    }
    for module in proof_modules {
        if module != Path::new("UserProof.lean") {
            // Project names were validated at staging. The library can also
            // supply modules under XlsynthLean, a reserved project name.
            args.push(module_components(module)?.join(".").into());
        }
    }
    let output = run_lean_process(lean, root, &[], "equivalence check", &args)?;
    result.append(&output);
    if output.stdout.lines().last() != Some("xlsynth: verified UserProof.equivalent") {
        return Err(LeanError::Protocol(
            "equivalence verifier exited without confirming the root theorem".into(),
        ));
    }
    // Require the verifier's private audit result regardless of any messages
    // printed while compiling the proof.
    let path = root.join("native-checks-replayed.json");
    let bytes = fs::read(&path).map_err(|source| LeanError::Io {
        operation: "reading axiom audit result",
        path,
        source,
    })?;
    result.native_checks_replayed = Some(serde_json::from_slice(&bytes)?);
    Ok(())
}

/// Prepares and checks a proof body in a temporary directory.
pub fn check_equivalence_proof(
    lean_executable: &Path,
    lhs: &GateFn,
    rhs: &GateFn,
    proof_file: &Path,
) -> Result<LeanProofOutput, LeanProofFailure> {
    let target = prepare_equivalence_target(lhs, rhs)?;
    let temporary = tempfile::Builder::new()
        .prefix("xlsynth-lean-proof-")
        .tempdir()
        .map_err(LeanError::TemporaryDirectory)?;
    let target_root = temporary.path().join("target");
    target.write_to(&target_root)?;
    let proof_sources = LeanProofSources {
        root: proof_file
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf(),
        body: proof_file.to_path_buf(),
        modules: Vec::new(),
    };
    run_equivalence_proof(
        lean_executable,
        &target_root,
        &proof_sources,
        &temporary.path().join("work"),
    )
}

/// Resolves a path lexically without changing symlink-based logical paths.
fn absolute_path(path: &Path) -> Result<PathBuf, LeanError> {
    std::path::absolute(path).map_err(|source| LeanError::Io {
        operation: "resolving path",
        path: path.to_path_buf(),
        source,
    })
}

/// Creates the work directory and rejects files from an earlier invocation.
fn prepare_empty_work_directory(root: &Path) -> Result<(), LeanError> {
    fs::create_dir_all(root).map_err(|source| LeanError::Io {
        operation: "creating proof work directory",
        path: root.to_path_buf(),
        source,
    })?;
    let mut entries = fs::read_dir(root).map_err(|source| LeanError::Io {
        operation: "reading proof work directory",
        path: root.to_path_buf(),
        source,
    })?;
    if let Some(entry) = entries.next() {
        entry.map_err(|source| LeanError::Io {
            operation: "reading proof work directory entry",
            path: root.to_path_buf(),
            source,
        })?;
        return Err(LeanError::WorkDirectoryNotEmpty(root.to_path_buf()));
    }
    Ok(())
}

/// Inputs for trusted libraries that may be compiled after proof discovery.
/// Block proofs have no deferred libraries because the spec may import them.
#[derive(Default)]
struct DeferredProofLibraries {
    sources: &'static [Module],
    toolchain_pin: Vec<u8>,
}

/// Capture the toolchain pin before Lean sees any candidate sources.
fn copy_prepared_target(
    source_root: &Path,
    work_root: &Path,
    artifacts: &[&str],
    fixed_files: &'static [Module],
) -> Result<DeferredProofLibraries, LeanError> {
    let mut toolchain = Vec::new();
    for relative in artifacts {
        if let Some((_, contents)) = fixed_files.iter().find(|(path, _)| path == relative) {
            write_file(work_root, Path::new(relative), contents)?;
            continue;
        }
        let source_path = source_root.join(relative);
        let contents = fs::read(&source_path).map_err(|source| LeanError::Io {
            operation: "reading prepared Lean target",
            path: source_path,
            source,
        })?;
        write_file(work_root, Path::new(relative), &contents)?;
        if *relative == TOOLCHAIN_PATH {
            toolchain = contents;
        }
    }
    Ok(DeferredProofLibraries {
        sources: fixed_files,
        toolchain_pin: toolchain,
    })
}

/// Stages the declared modules and generates the fixed root theorem.
fn stage_proof_sources(
    sources: ProofInputs<'_>,
    work_root: &Path,
    target_modules: &[PathBuf],
) -> Result<Vec<PathBuf>, LeanError> {
    let (root, entry, helpers, theorem) = match sources {
        ProofInputs::Aig(s) => (&s.root, &s.body, &s.modules, None),
        ProofInputs::Ir(s, _) => (&s.root, &s.module, &s.modules, Some(&s.theorem)),
    };
    let root = absolute_path(root)?;
    let entry = absolute_path(entry)?;
    if entry.extension().and_then(|v| v.to_str()) != Some("lean") || !entry.starts_with(&root) {
        return Err(LeanError::InvalidProofSources(format!(
            "proof file {} must be a .lean file under proof root {}",
            entry.display(),
            root.display()
        )));
    }
    let mut staged = BTreeMap::<PathBuf, PathBuf>::new();
    let mut modules = vec![PathBuf::from("UserProof.lean")];
    let mut imports = Vec::new();
    let reserved = target_modules.iter().collect::<BTreeSet<_>>();
    // The named entry module comes first so the verifier can check the
    // selected declaration's module of origin independently of user syntax.
    let entry_module = theorem.map(|_| entry.as_path());
    for path in entry_module
        .into_iter()
        .chain(helpers.iter().map(PathBuf::as_path))
    {
        let source_path = absolute_path(path)?;
        if theorem.is_none() && source_path == entry {
            return Err(LeanError::InvalidProofSources(
                "the proof body must not also appear in modules".to_string(),
            ));
        }
        let relative = source_path
            .strip_prefix(&root)
            .map_err(|_| {
                LeanError::InvalidProofSources(format!(
                    "{} is outside proof root {}",
                    source_path.display(),
                    root.display()
                ))
            })?
            .to_path_buf();
        if relative.as_os_str().is_empty()
            || relative
                .components()
                .any(|component| !matches!(component, Component::Normal(_)))
        {
            return Err(LeanError::InvalidProofSources(format!(
                "invalid proof-relative path {}",
                relative.display()
            )));
        }
        let module_name = proof_module_name(&relative, theorem.is_none())?;
        if theorem.is_none() || source_path == entry {
            imports.push(module_name);
        }
        modules.push(relative.clone());
        if reserved.contains(&relative) || staged.insert(relative.clone(), source_path).is_some() {
            return Err(LeanError::InvalidProofSources(format!(
                "proof path {} collides with another artifact",
                relative.display()
            )));
        }
    }
    for (relative, source_path) in staged {
        copy_source(source_path, work_root, &relative)?;
    }
    let body_source = match theorem {
        Some(name) => format!("_root_.{}", crate::gate_fn::quoted_lean_name(name.as_str())),
        None => fs::read_to_string(&entry).map_err(|source| LeanError::Io {
            operation: "reading Lean proof body",
            path: entry,
            source,
        })?,
    };
    let source = user_proof_source(&body_source, &imports);
    write_file(work_root, Path::new("UserProof.lean"), source.as_bytes())?;
    Ok(modules)
}

fn copy_source(source_path: PathBuf, work: &Path, relative: &Path) -> Result<(), LeanError> {
    let contents = fs::read(&source_path).map_err(|source| LeanError::Io {
        operation: "reading Lean proof input",
        path: source_path,
        source,
    })?;
    write_file(work, relative, &contents)
}

/// Generates the imports and fixed theorem declaration around a Lean term.
fn user_proof_source(body: &str, imports: &[LeanModuleName]) -> String {
    let mut source = String::from("-- SPDX-License-Identifier: Apache-2.0\n\nimport Target\n");
    for module in imports {
        source.push_str("import ");
        source.push_str(&module.lean_identifier());
        source.push('\n');
    }
    source.push_str("\ntheorem UserProof.equivalent : Target.Equivalent := (\n");
    source.push_str(body);
    if !body.ends_with('\n') {
        source.push('\n');
    }
    source.push_str(")\n");
    source
}

fn module_components(path: &Path) -> Result<Vec<String>, LeanError> {
    if path.extension().and_then(|value| value.to_str()) != Some("lean") {
        return Err(LeanError::InvalidProofSources(format!(
            "proof module {} must have a .lean extension",
            path.display()
        )));
    }
    let without_extension = path.with_extension("");
    without_extension
        .components()
        .map(|component| {
            component
                .as_os_str()
                .to_str()
                .map(str::to_owned)
                .ok_or_else(|| {
                    LeanError::InvalidProofSources(format!(
                        "proof module path {} is not UTF-8",
                        path.display()
                    ))
                })
        })
        .collect()
}

/// Returns the validated module name implied by a helper's relative path.
fn proof_module_name(path: &Path, reserve_gate_checker: bool) -> Result<LeanModuleName, LeanError> {
    let parts = module_components(path)?;
    if parts.first().is_some_and(|part| {
        (reserve_gate_checker && part.eq_ignore_ascii_case("Check"))
            || ["Generated", "Target", "UserProof"]
                .iter()
                .any(|reserved| part.eq_ignore_ascii_case(reserved))
    }) {
        return Err(LeanError::InvalidProofSources(format!(
            "proof module path {} uses a generated module root",
            path.display()
        )));
    }
    let name = LeanModuleName::new(parts.join("."))?;
    if name.source_path() != path {
        return Err(LeanError::InvalidProofSources(format!(
            "proof module path {} must use a directory per module component",
            path.display()
        )));
    }
    Ok(name)
}

/// IR proofs already have fixed copies of the IR modules. Gate proofs can
/// import the same modules as ordinary dependencies subject to replay.
fn stage_tactics(
    root: &Path,
    generated: &BTreeSet<PathBuf>,
) -> Result<BTreeSet<PathBuf>, LeanError> {
    let mut available = BTreeSet::new();
    for &(name, source) in TACTIC_SOURCES
        .iter()
        .chain(FIXED_IR_PROOF_FILES)
        .chain([&IR])
    {
        let path = Path::new(name);
        if generated.contains(path) {
            continue;
        }
        let staged = root.join(path);
        if staged.exists() {
            // The specification may have staged a tactic that only the proof
            // imports. Callers can also supply an identical copy.
            let existing = fs::read(&staged).map_err(|source| LeanError::Io {
                operation: "reading staged Lean module",
                path: staged,
                source,
            })?;
            if existing != source {
                return Err(LeanError::InvalidProofSources(format!(
                    "{name} conflicts with the bundled Lean library. Remove the copy or rename the project module"
                )));
            }
        } else {
            write_file(root, path, source)?;
        }
        available.insert(path.to_path_buf());
    }
    Ok(available)
}

/// The checker builds the trusted libraries in isolation, then compiles the
/// declared proof modules in dependency order.
struct ProofOrder {
    libraries: &'static [Module],
    modules: Vec<PathBuf>,
}

/// Order every declared proof module, including helpers the entry does not
/// import. An import of a fixed library requires all earlier libraries too.
/// Append other tactics to the replay list, keeping the IR entry first.
fn order_proof_modules(
    lean_executable: &Path,
    work_root: &Path,
    proof_modules: &mut Vec<PathBuf>,
    generated_modules: &[PathBuf],
    libraries: &'static [Module],
) -> Result<ProofOrder, LeanError> {
    let canonical_root = fs::canonicalize(work_root).map_err(|source| LeanError::Io {
        operation: "canonicalizing proof work directory",
        path: work_root.to_path_buf(),
        source,
    })?;
    let mut proof_set = proof_modules.iter().cloned().collect::<BTreeSet<_>>();
    // Keep target libraries out of proof replay even when they have
    // only been staged as source.
    let generated_set = generated_modules
        .iter()
        .cloned()
        .chain(libraries.iter().map(|(path, _)| PathBuf::from(path)))
        .collect::<BTreeSet<_>>();
    let mut available = stage_tactics(work_root, &generated_set)?;
    let mut pending = BTreeMap::<PathBuf, BTreeSet<PathBuf>>::new();
    let mut required = 0;
    let mut next = 0;
    while let Some(relative) = proof_modules.get(next).cloned() {
        next += 1;
        let output = run_lean_process(
            lean_executable,
            work_root,
            &[work_root],
            "proof dependency discovery",
            &[
                OsString::from("--src-deps"),
                OsString::from("-R"),
                work_root.as_os_str().to_os_string(),
                work_root.join(&relative).into_os_string(),
            ],
        )?;
        let mut dependencies = BTreeSet::new();
        for line in output.stdout.lines().filter(|line| !line.trim().is_empty()) {
            let path = PathBuf::from(line.trim());
            let canonical = fs::canonicalize(&path).map_err(|source| LeanError::Io {
                operation: "resolving Lean source dependency",
                path,
                source,
            })?;
            let Ok(dependency) = canonical.strip_prefix(&canonical_root) else {
                continue;
            };
            if available.remove(dependency) && proof_set.insert(dependency.to_path_buf()) {
                proof_modules.push(dependency.to_path_buf());
            }
            if proof_set.contains(dependency) {
                dependencies.insert(dependency.to_path_buf());
            } else if let Some(i) = libraries
                .iter()
                .position(|(p, _)| Path::new(p) == dependency)
            {
                required = required.max(i + 1);
            } else if !generated_set.contains(dependency) {
                return Err(LeanError::InvalidProofSources(format!(
                    "{} imports undeclared proof module {}",
                    relative.display(),
                    dependency.display()
                )));
            }
        }
        pending.insert(relative, dependencies);
    }
    let mut ordered = Vec::with_capacity(pending.len());
    while !pending.is_empty() {
        let ready = pending
            .iter()
            .filter_map(|(module, dependencies)| dependencies.is_empty().then_some(module.clone()))
            .collect::<Vec<_>>();
        if ready.is_empty() {
            return Err(LeanError::InvalidProofSources(format!(
                "proof module import cycle among: {}",
                pending
                    .keys()
                    .map(|path| path.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
        for module in ready {
            pending.remove(&module);
            for dependencies in pending.values_mut() {
                dependencies.remove(&module);
            }
            ordered.push(module);
        }
    }
    Ok(ProofOrder {
        libraries: &libraries[..required],
        modules: ordered,
    })
}

/// Compiles one module and appends its diagnostics to the successful-run
/// result.
fn compile_module(
    lean_executable: &Path,
    work_root: &Path,
    relative: &Path,
    operation: &'static str,
    result: &mut LeanProofOutput,
) -> Result<(), LeanError> {
    result.append(&run_module_compilation(
        lean_executable,
        work_root,
        relative,
        operation,
        &[],
    )?);
    Ok(())
}

/// Runs Lean for a single module, keeping its diagnostics local to the build.
fn run_module_compilation(
    lean_executable: &Path,
    work_root: &Path,
    relative: &Path,
    operation: &'static str,
    flags: &[&str],
) -> Result<ProcessOutput, LeanError> {
    let source = work_root.join(relative);
    let mut args = flags.iter().map(OsString::from).collect::<Vec<_>>();
    args.extend([
        OsString::from("-R"),
        work_root.as_os_str().to_os_string(),
        OsString::from("-o"),
        source.with_extension("olean").into_os_string(),
        source.into_os_string(),
    ]);
    run_lean_process(lean_executable, work_root, &[work_root], operation, &args)
}

/// Checks ordered port metadata before performing any proof I/O.
fn validate_matching_interfaces(lhs: &GateFn, rhs: &GateFn) -> Result<(), LeanError> {
    validate_ports(
        InterfaceDirection::Input,
        lhs.inputs
            .iter()
            .map(|port| (port.name.as_str(), port.get_bit_count())),
        rhs.inputs
            .iter()
            .map(|port| (port.name.as_str(), port.get_bit_count())),
    )?;
    validate_ports(
        InterfaceDirection::Output,
        lhs.outputs
            .iter()
            .map(|port| (port.name.as_str(), port.get_bit_count())),
        rhs.outputs
            .iter()
            .map(|port| (port.name.as_str(), port.get_bit_count())),
    )
}

/// Reports the first count, name, or width mismatch for one port direction.
fn validate_ports<'lhs, 'rhs>(
    direction: InterfaceDirection,
    lhs: impl ExactSizeIterator<Item = (&'lhs str, usize)>,
    rhs: impl ExactSizeIterator<Item = (&'rhs str, usize)>,
) -> Result<(), LeanError> {
    if lhs.len() != rhs.len() {
        return Err(LeanError::InterfacePortCountMismatch {
            direction,
            lhs: lhs.len(),
            rhs: rhs.len(),
        });
    }
    for (port_index, ((lhs_name, lhs_width), (rhs_name, rhs_width))) in lhs.zip(rhs).enumerate() {
        if lhs_name != rhs_name {
            return Err(LeanError::InterfacePortNameMismatch {
                direction,
                port_index,
                lhs: lhs_name.to_string(),
                rhs: rhs_name.to_string(),
            });
        }
        if lhs_width != rhs_width {
            return Err(LeanError::InterfacePortWidthMismatch {
                direction,
                port_index,
                lhs: lhs_width,
                rhs: rhs_width,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "lean-tests")]
    use std::path::{Path, PathBuf};

    use super::LeanTheoremName;
    #[cfg(feature = "lean-tests")]
    use super::{
        LeanError, LeanProofOutput, compile_module, order_proof_modules, read_compiled_modules,
        verify_compiled_proof, write_file,
    };

    #[cfg(feature = "lean-tests")]
    #[test]
    fn delayed_ir_library_build_uses_the_captured_module_and_toolchain() {
        let lean = PathBuf::from(std::env::var_os("XLSYNTH_LEAN").expect("set XLSYNTH_LEAN"));
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let pin = root.join(super::TOOLCHAIN_PATH);
        let ir = Path::new("XlsynthLean/IR.lean");
        let mut output = LeanProofOutput {
            lean_version: String::new(),
            native_checks_replayed: None,
            stdout: String::new(),
            stderr: String::new(),
        };
        crate::support::write_toolchain(root).unwrap();
        let toolchain = std::fs::read(&pin).unwrap();
        let source = br#"def capturedPin := include_str "../lean-toolchain""#;
        write_file(root, ir, source).unwrap();
        compile_module(&lean, root, ir, "compiling test fixture", &mut output).unwrap();
        let mut objects = read_compiled_modules(root, &[ir.to_path_buf()]).unwrap();

        // Neither file is available after discovery.
        let ir_object = root.join(ir.with_extension("olean"));
        std::fs::remove_file(&ir_object).unwrap();
        std::fs::remove_file(&pin).unwrap();
        let library = br#"import XlsynthLean.IR
example : capturedPin = (include_str "../lean-toolchain") := rfl
"#;
        super::compile_ir_libraries(
            &lean,
            root,
            &[("XlsynthLean/IRProof.lean", library)],
            &toolchain,
            &mut objects,
            &mut output,
        )
        .unwrap();
        assert!(objects.contains_key(Path::new("XlsynthLean/IRProof.olean")));
        assert!(!ir_object.exists());
        assert!(!pin.exists());
    }

    #[test]
    fn theorem_selector_accepts_names_and_rejects_lean_expressions() {
        for name in ["equivalent", "Adder.Proofs.eq'", "Adder.eq₁"] {
            assert_eq!(LeanTheoremName::new(name).unwrap().as_str(), name);
        }
        for name in [
            "",
            "Adder..eq",
            "proof.",
            "_root_.foo",
            "by rfl",
            "Foo.(eq)",
            "a\nb",
        ] {
            assert!(LeanTheoremName::new(name).is_err(), "{name:?}");
        }
    }

    #[cfg(feature = "lean-tests")]
    #[test]
    fn indirect_tactic_imports_join_replay_after_the_entry() {
        let lean = PathBuf::from(std::env::var_os("XLSYNTH_LEAN").expect("set XLSYNTH_LEAN"));
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write_file(root, Path::new("Entry.lean"), b"import Helper\n").unwrap();
        write_file(root, Path::new("Helper.lean"), b"import XlsynthTactics\n").unwrap();
        // One bundled module is also an explicitly supplied proof helper.
        super::stage_tactics(root, &Default::default()).unwrap();
        let supplied = [
            "Entry.lean".into(),
            "Helper.lean".into(),
            "XlsynthTactics/KernelRfl.lean".into(),
        ];
        // AIG proofs replay the IR tactics along with the other helpers.
        let mut replay = supplied.to_vec();
        let order = order_proof_modules(&lean, root, &mut replay, &[], &[]).unwrap();
        assert!(order.libraries.is_empty());

        // A module omitted from replay would be treated as a trusted import.
        assert_eq!(replay[0], Path::new("Entry.lean"));
        for &(module, _) in super::TACTIC_SOURCES {
            let count = replay
                .iter()
                .filter(|p| p.as_path() == Path::new(module))
                .count();
            assert_eq!(count, 1, "{module} must be replayed exactly once");
        }
        for module in ["IR", "IRProof", "IRDecompose"] {
            assert!(replay.contains(&PathBuf::from(format!("XlsynthLean/{module}.lean"))));
        }

        // The same imports in an IR proof select both deferred libraries
        // for isolated compilation. All other tactics still undergo replay.
        let mut expected_ir_replay = replay;
        expected_ir_replay.retain(|path| !path.starts_with("XlsynthLean"));
        let mut replay = supplied.to_vec();
        let order = order_proof_modules(
            &lean,
            root,
            &mut replay,
            &[super::IR.0.into()],
            super::FIXED_IR_PROOF_FILES,
        )
        .unwrap();
        assert_eq!(order.libraries.len(), 2);
        assert_eq!(replay, expected_ir_replay);
    }

    #[test]
    fn accepts_matching_library_copies_and_rejects_conflicting_ones() {
        let dir = tempfile::tempdir().unwrap();
        let module = std::path::Path::new("XlsynthTactics/KernelRfl.lean");
        let generated = Default::default();
        super::stage_tactics(dir.path(), &generated).unwrap();
        let available = super::stage_tactics(dir.path(), &generated).unwrap();
        // The specification can stage a file without importing it.
        assert!(available.contains(module));
        let source = b"-- Project-specific version\n";
        super::write_file(dir.path(), module, source).unwrap();
        let error = super::stage_tactics(dir.path(), &generated).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("conflicts with the bundled Lean library")
        );
        assert_eq!(std::fs::read(dir.path().join(module)).unwrap(), source);
    }

    /// Verify against the saved target, optionally compiling the proof with a
    /// different one.
    #[cfg(feature = "lean-tests")]
    fn verify_compiled_fixture(
        target: &str,
        replacement: Option<&str>,
        modules: &[(&str, &str)],
    ) -> Result<(), LeanError> {
        let lean = PathBuf::from(std::env::var_os("XLSYNTH_LEAN").expect("set XLSYNTH_LEAN"));
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let mut output = LeanProofOutput {
            lean_version: String::new(),
            native_checks_replayed: None,
            stdout: String::new(),
            stderr: String::new(),
        };
        let mut compile = |name: &str, source: &str| -> Result<(), LeanError> {
            let path = Path::new(name);
            write_file(root, path, source.as_bytes())?;
            compile_module(&lean, root, path, "compiling test fixture", &mut output)
        };

        compile("Target.lean", target).unwrap();
        let original = read_compiled_modules(root, &["Target.lean".into()])
            .unwrap_or_else(|error| panic!("reading compiled target {target}: {error}"));
        if let Some(replacement) = replacement {
            compile("Target.lean", replacement).unwrap();
        }
        let mut paths = Vec::new();
        for &(name, source) in modules {
            compile(name, source).unwrap();
            paths.push(name.into());
        }
        verify_compiled_proof(&lean, root, original, &paths, None, &mut output)
    }

    #[cfg(feature = "lean-tests")]
    #[test]
    fn rejects_a_wrapper_that_omits_the_original_target_dependencies() {
        // Both types reduce to True, but only the original mentions premise.
        let failure = verify_compiled_fixture(
            "axiom premise : True\nabbrev Target.Equivalent := (fun _ : True => True) premise",
            None,
            &[(
                "UserProof.lean",
                "import Target\ntheorem UserProof.equivalent : True := True.intro",
            )],
        )
        .unwrap_err();
        assert!(
            failure.to_string().contains("expected Target.Equivalent"),
            "{failure}"
        );
    }

    #[cfg(feature = "lean-tests")]
    #[test]
    fn rejects_a_precompiled_proof_for_a_different_target() {
        let target = |root_rhs: u32, helper_rhs: u32| {
            format!(
                "abbrev Target.Equivalent : Prop := (0 : Nat) = {root_rhs}\n\
                 abbrev Target.Other : Prop := (0 : Nat) = {helper_rhs}"
            )
        };
        let matching = target(0, 0);
        let modules = [
            (
                "Helper.lean",
                "import Target\ntheorem Helper.unused : Target.Other := rfl",
            ),
            (
                "UserProof.lean",
                "import Helper\ntheorem UserProof.equivalent : Target.Equivalent := rfl",
            ),
        ];
        verify_compiled_fixture(&matching, None, &modules).unwrap();

        // The declaration names match in every target. Replay must check even
        // imported declarations that the selected theorem does not depend on.
        for (original, declaration) in [
            (target(1, 0), "UserProof.equivalent"),
            (target(0, 1), "Helper.unused"),
        ] {
            let failure = verify_compiled_fixture(&original, Some(&matching), &modules)
                .expect_err("accepted a proof compiled against a different target");
            let context = format!("while replaying declaration '{declaration}'");
            assert!(
                matches!(
                    &failure,
                    LeanError::ProcessFailed {
                        operation: "equivalence check",
                        stderr,
                        ..
                    } if stderr.contains(&context) && stderr.contains("declaration type mismatch")
                ),
                "expected a replay failure for {declaration}, got: {failure}"
            );
        }
    }
}
