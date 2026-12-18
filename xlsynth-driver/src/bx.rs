// SPDX-License-Identifier: Apache-2.0

//! Parse BX command-line options and drive checking, lowering, and export.

use std::collections::BTreeSet;
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use clap::{Arg, ArgAction, ArgMatches, Command, value_parser};
use regex::Regex;
use xlsynth::dslx;
use xlsynth_bx::invariant_prover::{
    InvariantMode, InvariantResult, InvariantSelection, InvariantTactic, check_invariant_suite,
};
use xlsynth_bx::{
    BlockBackend, BlockProofKind, BxTestOptions, CompiledFile, ImportOptions, QuickCheckOptions,
    ResetBehavior, SourceTracking, compile_source_file_with_import_paths, empty_package,
    prepare_quickcheck_proofs, prepare_selected_block_assertion_proof,
    prepare_selected_invariant_proofs, run_tests_with_options,
};
use xlsynth_g8r::block2sequential::optimize_and_lower_bx_block;
use xlsynth_g8r::process_ir_path::CanonicalG8rOptions;
use xlsynth_lean::block;
use xlsynth_pir::block_invoke_inline::inline_block_invokes_in_package;
use xlsynth_pir::ir::{MemberType, Package, PackageMember};
use xlsynth_pir::ir_parser::parse_xls_ir_package;
use xlsynth_pir::ir_utils::is_valid_package_name;
use xlsynth_prover::prover::types::{BoolPropertyResult, ProverFn};
use xlsynth_prover::prover::{SolverChoice, SolverLimits, prover_for_choice_with_limits};

use crate::common::{
    DEFAULT_WARNINGS_AS_ERRORS, ir_output_args, parse_ir_format, write_stdout, write_stdout_line,
};
use crate::mapped_netlist_output::{output_paths_alias, path_aliases_stream};
use crate::toolchain_config::{ToolchainConfig, get_dslx_search_paths, get_dslx_stdlib_path};
use crate::{g8r2gv, ir2gates};

/// Defines the command for vendoring the driver's bundled BX and DSLX sources.
pub fn export_bx_stdlib_command() -> Command {
    Command::new("export-bx-stdlib")
        .about("Write the bundled BX standard library to disk for use with --dslx-path")
        .arg(
            Arg::new("output-dir")
                .long("output-dir")
                .value_name("DIR")
                .required(true)
                .value_parser(value_parser!(PathBuf))
                .help("New or empty directory for the .bx and .x files"),
        )
}

/// Exports the embedded library without relying on the build-time source tree.
pub fn export_bx_stdlib(matches: &ArgMatches) -> Result<()> {
    let dir = matches
        .get_one::<PathBuf>("output-dir")
        .expect("clap requires --output-dir");
    xlsynth_bx_stdlib::export_sources(dir)
        .with_context(|| format!("failed to export to '{}'", dir.display()))
}

fn link_ir_arg() -> Arg {
    Arg::new("link-ir")
        .long("link-ir")
        .value_name("PACKAGE")
        .value_parser(value_parser!(PathBuf))
        .help("IR package providing implementations for BX extern declarations")
}

fn add_bx_input_args(command: Command) -> Command {
    command
        .arg(
            Arg::new("input")
                .value_name("BX_FILE")
                .required(true)
                .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("dslx_path")
                .long("dslx-path")
                .visible_alias("dslx_path")
                .value_name("DIRS")
                .help("Semicolon-separated BX and DSLX import directories (overrides the toolchain path)"),
        )
        .arg(
            Arg::new("warnings-as-errors")
                .long("warnings-as-errors")
                .help("Treat BX source warnings as errors (default true)")
                .num_args(0..=1)
                .require_equals(true)
                .default_missing_value("true")
                .value_parser(value_parser!(bool)),
        )
        .arg(
            Arg::new("dslx_stdlib_path")
                .long("dslx-stdlib-path")
                .visible_alias("dslx_stdlib_path")
                .value_name("DIR")
                .help("Override the DSLX standard library directory"),
        )
}

fn add_bx_source_args(command: Command) -> Command {
    add_bx_input_args(command)
        .arg(link_ir_arg())
        .arg(reset_flag(
            "reset-active-low",
            "Use active-low reset (default active-high)",
        ))
}

fn reset_flag(name: &'static str, help: &'static str) -> Arg {
    Arg::new(name)
        .long(name)
        .help(help)
        .num_args(0..=1)
        .require_equals(true)
        .default_missing_value("true")
        .default_value("false")
        .value_parser(value_parser!(bool))
}

fn module_name_arg() -> Arg {
    Arg::new("module-name")
        .long("module-name")
        .value_name("MODULE")
        .help("Full dotted BX module name for declarations in the input file")
}

fn block_contract_args(command: Command) -> Command {
    add_bx_input_args(command)
        .arg(module_name_arg().required(true))
        .arg(
            Arg::new("extern")
                .long("extern")
                .required(true)
                .value_name("BLOCK")
                .help("Clocked extern block declared in the BX file"),
        )
}

pub fn extern_to_lean_command() -> Command {
    block_contract_args(
        Command::new("bx-extern-to-lean")
            .about("Writes public Lean data pins from a BX extern declaration to stdout"),
    )
    .arg(
        Arg::new("clock-reset")
            .long("clock-reset")
            .value_parser([block::SYNC_HIGH_V1])
            .default_value(block::SYNC_HIGH_V1)
            .help(
                "Observe from the cycle after one synchronous high reset edge, then keep reset low",
            ),
    )
}

pub fn verify_ir_command() -> Command {
    let path = |name: &'static str, help: &'static str| {
        Arg::new(name)
            .long(name)
            .required(true)
            .value_parser(value_parser!(PathBuf))
            .help(help)
    };
    block_contract_args(Command::new("bx-verify-ir").about(
        "Checks a child package against a BX extern and writes its verified interface as JSON",
    ))
    .after_help("The child IR must declare a synchronous active-high reset. Observation starts one cycle after the reset edge, with reset held low.")
    .arg(link_ir_arg().required(true))
    .arg(path(
        "spec-dir",
        "Owner's Lean specification directory containing Spec.lean",
    ))
    .arg(path(
        "proof-dir",
        "Trusted Lean proof sources including Proof.lean",
    ))
    .arg(path(
        "work-dir",
        "Fresh directory for the generated models and proof build",
    ))
    .arg(path("lean", "Path to the Lean executable"))
}

fn with_contract(
    matches: &ArgMatches,
    input: BxInput<'_>,
    run: impl FnOnce(block::ExternContract<'_>, Package) -> Result<()>,
) -> Result<()> {
    let source =
        xlsynth_bx::check_with_source(&input.source, &input.imports).map_err(anyhow::Error::msg)?;
    report_warnings(
        input.path,
        input.warnings_as_errors,
        source.checked.warnings(),
    )?;
    let contract = block::ExternContract::from_source(
        &source,
        matches
            .get_one::<String>("module-name")
            .expect("required --module-name"),
        matches
            .get_one::<String>("extern")
            .expect("required --extern"),
    )?;
    run(contract, input.package)
}

pub fn extern_to_lean(matches: &ArgMatches, config: &Option<ToolchainConfig>) -> Result<()> {
    with_bx_source(matches, config, None, |input| {
        with_contract(matches, input, |contract, _| {
            write_stdout(&contract.emit_interface()?);
            Ok(())
        })
    })
}

pub fn verify_ir(matches: &ArgMatches, config: &Option<ToolchainConfig>) -> Result<()> {
    with_bx_input(matches, config, |input| {
        with_contract(matches, input, |contract, package| {
            let verified = contract.verify_ir(
                package,
                block::BlockProof {
                    lean: matches.get_one::<PathBuf>("lean").expect("required --lean"),
                    spec_dir: matches
                        .get_one::<PathBuf>("spec-dir")
                        .expect("required --spec-dir"),
                    proof_dir: matches
                        .get_one::<PathBuf>("proof-dir")
                        .expect("required --proof-dir"),
                    work_dir: matches
                        .get_one::<PathBuf>("work-dir")
                        .expect("required --work-dir"),
                },
            )?;
            eprintln!(
                "{}\n{}{}",
                verified.proof.lean_version, verified.proof.stdout, verified.proof.stderr
            );
            if let Some(count) = verified.proof.native_checks_replayed {
                eprintln!("Verified Proof.satisfies and replayed {count} native checks.");
            }
            write_stdout_line(&serde_json::to_string(&verified.contract)?);
            Ok(())
        })
    })
}

/// Compilation commands emit a design with one selected top block.
fn add_bx_args(command: Command) -> Command {
    add_bx_source_args(command)
        .arg(reset_flag(
            "reset-asynchronous",
            "Use asynchronous reset (default synchronous)",
        ))
        .arg(
            Arg::new("top")
                .long("top")
                .value_name("BLOCK")
                .help("Select the top block (defaults to the sole BX block or unique pub block)"),
        )
}

pub fn bx_test_command() -> Command {
    let command = Command::new("bx-test")
        .about("Runs unit tests, clocked QuickChecks and invariants in a BX file");
    add_bx_source_args(command)
        .arg(
            Arg::new("block-backend")
                .long("block-backend")
                .value_parser(["cranelift", "pir", "vastly"])
                .default_value("cranelift")
                .help("Simulator for #[test] and #[quickcheck] blocks"),
        )
        .arg(crate::common::max_rtl_expansion_nodes_arg(Some(
            BxTestOptions::default().max_rtl_expansion_nodes,
        )))
        .arg(
            Arg::new("quickcheck-trials")
                .long("quickcheck-trials")
                .value_name("COUNT")
                .value_parser(value_parser!(NonZeroUsize))
                .help("Random trials per QuickCheck or invariant block (default 100)"),
        )
        .arg(
            Arg::new("invariant-cycles")
                .long("invariant-cycles")
                .value_name("COUNT")
                .value_parser(value_parser!(NonZeroUsize))
                .help("Sampled cycles per invariant trial (default 16)"),
        )
        .arg(
            Arg::new("seed")
                .long("seed")
                .value_name("U64")
                .value_parser(value_parser!(u64))
                .help("QuickCheck random seed (default 0)"),
        )
        .arg(
            Arg::new("cross-check-backend")
                .long("cross-check-backend")
                .value_parser(["cranelift", "pir", "vastly"])
                .conflicts_with("cross-check-vastly")
                .help("Compare clocked tests against a second simulator from identical concrete state"),
        )
        .arg(
            Arg::new("cross-check-vastly")
                .long("cross-check-vastly")
                .action(ArgAction::SetTrue)
                .help("Legacy Vastly cross-check with additional X runs for QuickChecks and invariants"),
        )
}

pub fn bx2ir_command() -> Command {
    add_bx_args(Command::new("bx2ir").about("Compiles BX source to a block IR package"))
        .args(ir_output_args())
        .arg(module_name_arg().requires("verified-contract"))
        .arg(
            Arg::new("verified-contract")
                .long("verified-contract")
                .value_name("FILE")
                .value_parser(value_parser!(PathBuf))
                .requires_all(["module-name", "link-ir", "top"])
                .conflicts_with_all(["source-positions", "source-map-out", "validity-out"])
                .help("Check the selected hierarchy against bx-verify-ir output. Supply the same child package to both commands"),
        )
        .arg(
            Arg::new("source-positions")
                .long("source-positions")
                .action(ArgAction::SetTrue)
                .help("Include standard XLS source positions in IR"),
        )
        .arg(
            Arg::new("source-map-out").long("source-map-out").help(
                "Write exact BX expression ranges as JSON and include source positions in IR",
            ),
        )
        .arg(
            Arg::new("validity-out")
                .long("validity-out")
                .value_name("JSON")
                .help("Write payload guards keyed by physical IR block name as JSON. Cannot be used with --verified-contract."),
        )
}

fn test_filter_arg() -> Arg {
    Arg::new("test-filter")
        .long("test-filter")
        .visible_alias("test_filter")
        .value_name("REGEX")
        .help("Select proof targets whose full source name matches the regular expression")
}

/// Match exact names as an alternative to a regex on the same command.
fn proof_names_arg(flag: &'static str) -> Arg {
    Arg::new(flag)
        .long(flag)
        .value_name("NAME,...")
        .value_delimiter(',')
        .conflicts_with("test-filter")
}

pub fn bx_prove_all_command() -> Command {
    let command = add_bx_source_args(
        Command::new("bx-prove-all")
            .about("Check BX invariants, assertions, validity contracts and clocked QuickChecks"),
    )
    .arg(test_filter_arg())
    .arg(crate::solver_arg_with_toolchain(
        "SMT solver for all proofs",
        false,
    ));
    invariant_args(command)
}

pub fn bx_prove_validity_command() -> Command {
    let command = add_bx_source_args(
        Command::new("bx-prove-validity")
            .arg(test_filter_arg())
            .about("Checks observable output agreement by k-induction or bounded model checking"),
    )
    .arg(
        proof_names_arg("top")
            .value_name("BLOCK,...")
            .help("Check only the validity contracts on these blocks"),
    )
    .arg(crate::solver_arg_with_toolchain(
        "SMT solver for the validity proof",
        false,
    ));
    invariant_args(command)
}

pub fn bx_prove_quickcheck_command() -> Command {
    let command = Command::new("bx-prove-quickcheck")
        .arg(test_filter_arg())
        .arg(proof_names_arg("quickcheck").help("Prove only these clocked QuickChecks"))
        .about("Proves clocked QuickCheck properties over their bounded tick schedules");
    add_bx_source_args(command)
        .arg(crate::solver_arg_with_toolchain(
            "SMT solver for the bounded proof",
            false,
        ))
        .arg(time_limit_arg())
}

fn time_limit_arg() -> Arg {
    Arg::new("time-limit-ms")
        .long("time-limit-ms")
        .value_name("MS")
        .value_parser(value_parser!(u64).range(1..))
        .help("Positive time limit per solver check in milliseconds (in-process Bitwuzla only)")
}

pub fn bx_prove_invariant_command() -> Command {
    let command = add_bx_source_args(
        Command::new("bx-prove-invariant")
            .arg(test_filter_arg().conflicts_with("top"))
            .about("Checks BX invariants and inline block assertions by k-induction or bounded model checking"),
    )
    .arg(
        Arg::new("top")
            .long("top")
            .value_name("BLOCK")
            .conflicts_with("invariant")
            .help("Check inline assertions and the effects of marked array accesses on this block's outputs and registers"),
    )
    .arg(
        proof_names_arg("assertions")
            .requires("top")
            .value_name("LABEL,...")
            .help("Check only these comma-separated assertion labels in the selected block and its children"),
    )
    .arg(proof_names_arg("invariant").help("Check only these #[invariant] blocks"))
    .arg(
        Arg::new("tactic-json")
            .long("tactic-json")
            .visible_alias("tactic_json")
            .value_name("PATH")
            .value_parser(value_parser!(PathBuf))
            .requires("invariant")
            .help("Read an induction tactic for exactly one selected invariant from a JSON file"),
    )
    .arg(
        crate::solver_arg_with_toolchain("SMT solver for the proof", false).visible_alias("engine"),
    );
    invariant_args(command)
}

fn invariant_args(command: Command) -> Command {
    command
        .arg(
            Arg::new("mode")
                .long("mode")
                .value_parser(["induction", "bmc"])
                .default_value("induction")
                .help("Prove an unbounded invariant or check a bounded prefix"),
        )
        .arg(
            Arg::new("max-depth")
                .long("max-depth")
                .value_name("K")
                .default_value("16")
                .value_parser(value_parser!(NonZeroUsize))
                .help("Maximum induction depth or number of sampled cycles in BMC mode"),
        )
        .arg(time_limit_arg())
}

/// Define the Lean exporter CLI, with mutually exclusive DSLX and IR link
/// inputs.
pub fn bx_to_lean_command() -> Command {
    add_bx_args(Command::new("bx-to-lean").about("Generates raw and readable Lean for a BX block"))
        .arg(
            Arg::new("link-dslx")
                .long("link-dslx")
                .value_name("MODULE.x")
                .conflicts_with("link-ir")
                .help("Implement BX extern functions from DSLX. --output-dir also retains supported source signatures"),
        )
        .arg(
            Arg::new("output-dir")
                .long("output-dir")
                .value_name("NEW_DIR")
                .value_parser(value_parser!(PathBuf))
                .required_unless_present("project-dir")
                .help("Create a new directory for the five Lean modules of a single leaf block"),
        )
        .arg(crate::ir_block_to_lean::block_name_arg())
        .arg(
            Arg::new("bx-module")
                .long("bx-module")
                .value_name("MODULE")
                .requires("project-dir")
                .help("Dotted source module name when exporting a library directly (e.g. ip.parts). Defaults to the file stem"),
        )
        .arg(
            Arg::new("project-dir")
                .long("project-dir")
                .value_name("DIR")
                .value_parser(value_parser!(PathBuf))
                .conflicts_with("output-dir")
                .help("Write importable physical and typed models for the selected block and its children, reusing identical sources"),
        )
}

pub fn bx2gv_command() -> Command {
    g8r2gv::add_mapping_args(
        add_bx_args(
            Command::new("bx2gv")
                .about("Compiles BX source and maps it to a Liberty gate-level netlist"),
        ),
        "area",
        "false",
    )
}

/// Marks the requested block, honoring the frontend's inferred top by default.
fn select_top(package: &mut Package, requested: Option<&str>) -> Result<()> {
    if let Some(name) = requested {
        return package.set_top_block(name).map_err(anyhow::Error::msg);
    }
    if matches!(package.top, Some((_, MemberType::Block))) {
        return Ok(());
    }
    let blocks: Vec<_> = package
        .members
        .iter()
        .filter_map(|member| match member {
            PackageMember::Block(block) => Some(block.name.as_str()),
            PackageMember::Function(_) => None,
        })
        .collect();
    match blocks.as_slice() {
        [only] => package.top = Some(((*only).to_owned(), MemberType::Block)),
        [] => bail!("package contains no top-level block"),
        _ => bail!(
            "multiple blocks ({}) without a selected top; specify --top",
            blocks.join(", ")
        ),
    }
    Ok(())
}

/// Input and frontend options resolved for one BX command invocation.
struct BxInput<'a> {
    path: &'a Path,
    source: String,
    package: Package,
    imports: ImportOptions<'a>,
    warnings_as_errors: bool,
}

/// Reads the BX source and link package and resolves toolchain search paths.
fn with_bx_input<T>(
    matches: &ArgMatches,
    config: &Option<ToolchainConfig>,
    run: impl FnOnce(BxInput<'_>) -> Result<T>,
) -> Result<T> {
    let link = matches.get_one::<PathBuf>("link-ir").map(PathBuf::as_path);
    with_bx_source(matches, config, link, run)
}

fn with_bx_source<T>(
    matches: &ArgMatches,
    config: &Option<ToolchainConfig>,
    link: Option<&Path>,
    run: impl FnOnce(BxInput<'_>) -> Result<T>,
) -> Result<T> {
    let path = matches
        .get_one::<PathBuf>("input")
        .expect("clap requires BX_FILE");
    let source = fs::read_to_string(path)
        .with_context(|| format!("failed to read BX file '{}'", path.display()))?;
    let package = if let Some(link) = link {
        let ir = fs::read_to_string(link)
            .with_context(|| format!("failed to read linked IR file '{}'", link.display()))?;
        parse_xls_ir_package(&ir).map_err(|error| {
            anyhow!(
                "failed to parse linked IR file '{}': {error}",
                link.display()
            )
        })?
    } else {
        let name = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .filter(|name| is_valid_package_name(name))
            .unwrap_or("design");
        empty_package(name)
    };
    let mut paths = get_dslx_search_paths(matches, config);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
        && !paths.iter().any(|p| p == parent)
    {
        paths.push(parent.to_path_buf());
    }
    let stdlib = get_dslx_stdlib_path(matches, config);
    let imports = ImportOptions {
        dslx_stdlib_path: stdlib.as_deref().map(Path::new),
        additional_search_paths: paths.iter().map(PathBuf::as_path).collect(),
    };
    let warnings_as_errors = matches
        .get_one::<bool>("warnings-as-errors")
        .copied()
        .unwrap_or(DEFAULT_WARNINGS_AS_ERRORS);
    run(BxInput {
        path,
        source,
        package,
        imports,
        warnings_as_errors,
    })
}

/// Compiles the input and its imports, then selects the requested top block.
fn compile_input(
    matches: &ArgMatches,
    config: &Option<ToolchainConfig>,
    tracking: Option<SourceTracking>,
    import_paths: Option<&mut BTreeSet<PathBuf>>,
) -> Result<CompiledFile> {
    with_bx_input(matches, config, |input| {
        let reset = ResetBehavior {
            active_low: matches.get_flag("reset-active-low"),
            asynchronous: matches.get_flag("reset-asynchronous"),
        };
        let mut compiled = compile_source_file_with_import_paths(
            &input.source,
            input.path,
            &input.imports,
            input.package,
            reset,
            tracking,
            import_paths,
        )
        .map_err(|error| anyhow!("{}: {error}", input.path.display()))?;
        select_top(
            &mut compiled.package,
            matches.get_one::<String>("top").map(String::as_str),
        )?;
        report_warnings(input.path, input.warnings_as_errors, &compiled.warnings)?;
        Ok(compiled)
    })
}

/// Report every warning with the input path before applying the caller's
/// warning policy.
fn report_warnings(
    path: &Path,
    warnings_as_errors: bool,
    warnings: &[xlsynth_bx::BxWarning],
) -> Result<()> {
    for warning in warnings {
        eprintln!("{}", warning.display_with_root(path));
    }
    if warnings_as_errors && !warnings.is_empty() {
        bail!("BX warnings treated as errors");
    }
    Ok(())
}

/// The optional JSON outputs share the same file-identity checks.
struct BxSidecars<'a> {
    source_map: Option<&'a Path>,
    validity: Option<&'a Path>,
}

impl<'a> BxSidecars<'a> {
    /// Reject collisions known before compilation, even for invalid BX.
    fn from_matches(matches: &'a ArgMatches) -> Result<Self> {
        let paths = Self {
            source_map: matches.get_one::<String>("source-map-out").map(Path::new),
            validity: matches.get_one::<String>("validity-out").map(Path::new),
        };
        if let (Some(map), Some(rules)) = (paths.source_map, paths.validity)
            && output_paths_alias(map, rules)?
        {
            bail!("--validity-out and --source-map-out require different paths");
        }
        for path in paths.outputs() {
            if path_aliases_stream(
                path,
                &same_file::Handle::stdout()?,
                &["/dev/stdout", "/dev/fd/1"],
            )? {
                bail!("output '{}' must not refer to stdout", path.display());
            }
            if path_aliases_stream(
                path,
                &same_file::Handle::stderr()?,
                &["/dev/stderr", "/dev/fd/2"],
            )? {
                bail!("output '{}' must not refer to stderr", path.display());
            }
        }
        paths.check_inputs(
            ["input", "link-ir"]
                .into_iter()
                .filter_map(|arg| matches.get_one::<PathBuf>(arg)),
        )?;
        Ok(paths)
    }

    fn outputs(&self) -> impl Iterator<Item = &'a Path> {
        self.source_map.into_iter().chain(self.validity)
    }

    fn check_inputs<'p>(&self, inputs: impl IntoIterator<Item = &'p PathBuf>) -> Result<()> {
        for input in inputs {
            for output in self.outputs() {
                if output_paths_alias(output, input)? {
                    bail!(
                        "output '{}' would overwrite input '{}'",
                        output.display(),
                        input.display()
                    );
                }
            }
        }
        Ok(())
    }
}

pub fn bx2ir(matches: &ArgMatches, config: &Option<ToolchainConfig>) -> Result<()> {
    let sidecars = BxSidecars::from_matches(matches)?;
    let tracking = if sidecars.source_map.is_some() {
        Some(SourceTracking::Ranges)
    } else if matches.get_flag("source-positions") {
        Some(SourceTracking::Positions)
    } else {
        None
    };
    let (package, sources) = if let Some(path) = matches.get_one::<PathBuf>("verified-contract") {
        let contract: block::ResolvedContract = serde_json::from_slice(
            &fs::read(path).with_context(|| format!("reading {}", path.display()))?,
        )
        .with_context(|| format!("reading verified contract {}", path.display()))?;
        let package = with_bx_input(matches, config, |input| {
            let reset = ResetBehavior {
                active_low: matches.get_flag("reset-active-low"),
                asynchronous: matches.get_flag("reset-asynchronous"),
            };
            if reset.active_low || reset.asynchronous {
                bail!("verified contracts require synchronous active-high reset");
            }
            let mut linked = xlsynth_bx::compile_with_source(
                &input.source,
                input.package,
                reset,
                &input.imports,
            )
            .map_err(|error| anyhow!("{}: {error}", input.path.display()))?;
            select_top(
                &mut linked.package,
                matches.get_one::<String>("top").map(String::as_str),
            )?;
            report_warnings(
                input.path,
                input.warnings_as_errors,
                linked.checked.warnings(),
            )?;
            contract.check_link(
                &linked,
                matches
                    .get_one::<String>("module-name")
                    .expect("required --module-name"),
            )?;
            Ok(linked.package)
        })?;
        (package, Vec::new())
    } else {
        let writing_sidecars = sidecars.source_map.is_some() || sidecars.validity.is_some();
        let mut imports = BTreeSet::new();
        let compiled = compile_input(
            matches,
            config,
            tracking,
            writing_sidecars.then_some(&mut imports),
        )?;
        sidecars.check_inputs(&imports)?;
        (compiled.package, compiled.source_ranges)
    };
    let package = inline_block_invokes_in_package(package).map_err(anyhow::Error::msg)?;
    // Capture the catalog before emission consumes the package. Do not
    // write either sidecar until the requested IR format has succeeded.
    let validity_output = if let Some(path) = sidecars.validity {
        let rules = xlsynth_pir::validity::catalog(&package);
        Some((path, serde_json::to_vec_pretty(&rules)?))
    } else {
        None
    };
    let ir = package.into_ir(parse_ir_format(matches))?;
    if let Some(path) = sidecars.source_map {
        fs::write(path, serde_json::to_vec_pretty(&sources)?)
            .with_context(|| format!("failed to write BX source catalog '{}'", path.display()))?;
    }
    if let Some((path, json)) = validity_output {
        fs::write(path, json).with_context(|| {
            format!(
                "failed to write BX validity declarations '{}'",
                path.display()
            )
        })?;
    }
    write_stdout(&ir);
    Ok(())
}

/// Runs each unit test in the input file and reports all assertion failures.
pub fn bx_test(matches: &ArgMatches, config: &Option<ToolchainConfig>) -> Result<()> {
    with_bx_input(matches, config, |input| {
        let reset = ResetBehavior {
            active_low: matches.get_flag("reset-active-low"),
            asynchronous: false,
        };
        let defaults = BxTestOptions::default();
        let backend = |flag| {
            matches
                .get_one::<String>(flag)
                .map(|name| match name.as_str() {
                    "cranelift" => BlockBackend::Cranelift,
                    "pir" => BlockBackend::Pir,
                    "vastly" => BlockBackend::Vastly,
                    _ => unreachable!("clap validates the block backend"),
                })
        };
        let invariant_cycles = matches
            .get_one::<NonZeroUsize>("invariant-cycles")
            .copied()
            .unwrap_or(defaults.invariant_cycles);
        let report = run_tests_with_options(
            &input.source,
            input.path,
            input.package,
            reset,
            &input.imports,
            input.warnings_as_errors,
            BxTestOptions {
                block_backend: backend("block-backend").unwrap_or_default(),
                cross_check_backend: backend("cross-check-backend"),
                quickcheck: QuickCheckOptions {
                    trials: matches
                        .get_one::<NonZeroUsize>("quickcheck-trials")
                        .copied()
                        .unwrap_or(defaults.quickcheck.trials),
                    seed: matches
                        .get_one::<u64>("seed")
                        .copied()
                        .unwrap_or(defaults.quickcheck.seed),
                    cross_check_vastly: matches.get_flag("cross-check-vastly"),
                },
                invariant_cycles,
                max_rtl_expansion_nodes: matches
                    .get_one::<usize>("max-rtl-expansion-nodes")
                    .copied()
                    .unwrap_or(defaults.max_rtl_expansion_nodes),
            },
        )
        .map_err(anyhow::Error::msg)?;
        for warning in report.warnings {
            eprintln!("{}", warning.display_with_root(input.path));
        }
        let total = report.tests.len();
        let mut failed = 0;
        for test in report.tests {
            if let Some(qc) = test.quickcheck {
                if report.invariant_names.contains(&test.name) {
                    write_stdout_line(&format!(
                        "invariant {}: {} concrete trials of {invariant_cycles} cycles (seed {})",
                        test.name, qc.trials, qc.seed
                    ));
                } else {
                    write_stdout_line(&format!(
                        "quickcheck {}: {} concrete trials (seed {})",
                        test.name, qc.trials, qc.seed
                    ));
                }
                if let Some(four) = qc.four_valued {
                    write_stdout_line(&format!(
                        "  Vastly from X: {} true, {} false, {} indeterminate",
                        four.passed, four.failed, four.indeterminate
                    ));
                    if let Some(f) = four.first_false {
                        eprintln!("first four-valued false: {f}");
                    }
                    if let Some(f) = four.first_indeterminate {
                        eprintln!("first four-valued indeterminate: {f}");
                    }
                }
            }
            if let Some(failure) = test.failure {
                failed += 1;
                write_stdout_line(&format!("test {} ... FAILED", test.name));
                eprintln!("{failure}");
            } else {
                write_stdout_line(&format!("test {} ... ok", test.name));
            }
        }
        write_stdout_line(&format!("{} passed; {failed} failed", total - failed));
        if failed != 0 {
            bail!("BX tests failed");
        }
        Ok(())
    })
}

fn bx_prover(matches: &ArgMatches) -> Result<Box<dyn xlsynth_prover::prover::Prover>> {
    let choice = matches
        .get_one::<String>("solver")
        .expect("clap supplies a default solver")
        .parse::<SolverChoice>()
        .map_err(anyhow::Error::msg)?;
    let limit = matches.get_one::<u64>("time-limit-ms").copied();
    if limit.is_some() && choice != SolverChoice::Bitwuzla {
        bail!("--time-limit-ms requires --solver=bitwuzla");
    }
    let prover = prover_for_choice_with_limits(
        choice,
        None,
        SolverLimits {
            time_limit_per_ms: limit,
            ..Default::default()
        },
    );
    Ok(prover)
}

/// Check the pattern on its own so an unmatched parenthesis cannot close
/// the group and bypass the full-name anchors.
fn proof_filter(pattern: &str) -> Result<Regex, regex::Error> {
    Regex::new(pattern)?;
    Regex::new(&format!(r"\A(?:{pattern})\z"))
}

/// Match source names while keeping the declaration order of each suite.
enum ProofSelection<'a> {
    All,
    Filter(Regex),
    Names(BTreeSet<&'a str>),
}

impl<'a> ProofSelection<'a> {
    fn from_args(matches: &'a ArgMatches, flag: Option<&str>) -> Result<Self> {
        if let Some(flag) = flag
            && let Some(values) = matches.get_many::<String>(flag)
        {
            let names: BTreeSet<_> = values.map(|name| name.trim()).collect();
            if names.contains("") {
                bail!("--{flag} expects a nonempty name");
            }
            return Ok(Self::Names(names));
        }
        match matches.get_one::<String>("test-filter") {
            Some(pattern) => Ok(Self::Filter(
                proof_filter(pattern).context("invalid --test-filter regular expression")?,
            )),
            None => Ok(Self::All),
        }
    }

    fn matches(&self, name: &str) -> bool {
        match self {
            Self::All => true,
            Self::Filter(re) => re.is_match(name),
            Self::Names(names) => names.contains(name),
        }
    }

    /// Validate the whole list before running any solver. Retaining cases in
    /// place also keeps a repeated name from running the same target twice.
    fn select<T>(
        &self,
        cases: &mut Vec<T>,
        name: impl Fn(&T) -> &str,
        missing: impl Fn(&str) -> String,
    ) -> Result<()> {
        cases.retain(|case| self.matches(name(case)));
        if let Self::Names(names) = self {
            let found: BTreeSet<_> = cases.iter().map(name).collect();
            if let Some(unknown) = names.difference(&found).next() {
                bail!(missing(unknown));
            }
        }
        Ok(())
    }
}

/// Returns true if the group ran any proofs.
type ProofGroup = fn(&ArgMatches, &Option<ToolchainConfig>, &ProofSelection<'_>) -> Result<bool>;

/// Run each requested group, then handle failures and unmatched filters once.
pub fn bx_prove(
    command: &str,
    matches: &ArgMatches,
    config: &Option<ToolchainConfig>,
) -> Result<()> {
    let (name_flag, groups): (Option<&str>, &[ProofGroup]) = match command {
        "bx-prove-invariant" => (Some("invariant"), &[prove_invariants]),
        "bx-prove-validity" => (Some("top"), &[prove_validity]),
        "bx-prove-quickcheck" => (Some("quickcheck"), &[prove_quickchecks]),
        "bx-prove-all" => (None, &[prove_invariants, prove_validity, prove_quickchecks]),
        _ => unreachable!("BX proof command"),
    };
    let selected = ProofSelection::from_args(matches, name_flag)?;
    let mut matched = false;
    let mut failures = Vec::new();
    for prove in groups {
        match prove(matches, config, &selected) {
            Ok(found) => matched |= found,
            Err(error) => failures.push(format!("{error:#}")),
        }
    }
    if !failures.is_empty() {
        failures.dedup();
        bail!("{}", failures.join("; "));
    }
    if matched {
        return Ok(());
    }
    if let Some(pattern) = matches.get_one::<String>("test-filter") {
        let path = matches
            .get_one::<PathBuf>("input")
            .expect("clap requires BX_FILE");
        bail!(
            "no proof targets matched --test-filter '{pattern}' in {}",
            path.display()
        );
    }
    write_stdout_line("No BX proof obligations found");
    Ok(())
}

impl BxInput<'_> {
    /// Prepare only direct block targets that match this command's selection.
    fn block_proofs(
        &self,
        reset: ResetBehavior,
        kind: BlockProofKind,
        selected: &ProofSelection<'_>,
    ) -> Result<xlsynth_bx::BxInvariantSuite> {
        xlsynth_bx::prepare_block_proofs(
            &self.source,
            self.path,
            &self.package,
            reset,
            &self.imports,
            self.warnings_as_errors,
            |name| selected.matches(name).then_some(kind),
        )
        .map_err(anyhow::Error::msg)
    }
}

fn prove_validity(
    matches: &ArgMatches,
    config: &Option<ToolchainConfig>,
    selected: &ProofSelection<'_>,
) -> Result<bool> {
    let prover = bx_prover(matches)?;
    with_bx_input(matches, config, |input| {
        let reset = ResetBehavior {
            active_low: matches.get_flag("reset-active-low"),
            asynchronous: false,
        };
        let kind = BlockProofKind::Validity {
            explicit: matches!(selected, ProofSelection::Names(_)),
        };
        let mut suite = input.block_proofs(reset, kind, selected)?;
        selected.select(
            &mut suite.properties,
            |c| &c.name,
            |name| format!("block '{name}' has no prove_validity! rules"),
        )?;
        if suite.properties.is_empty() {
            return Ok(false);
        }
        run_invariant_suite(
            matches,
            input.path,
            suite,
            prover.as_ref(),
            "validity",
            None,
        )?;
        Ok(true)
    })
}

/// Proves each clocked property and reports any solver counterexample.
fn prove_quickchecks(
    matches: &ArgMatches,
    config: &Option<ToolchainConfig>,
    selected: &ProofSelection<'_>,
) -> Result<bool> {
    let prover = bx_prover(matches)?;
    with_bx_input(matches, config, |input| {
        let mut suite = prepare_quickcheck_proofs(
            &input.source,
            input.path,
            input.package,
            ResetBehavior {
                active_low: matches.get_flag("reset-active-low"),
                asynchronous: false,
            },
            &input.imports,
            input.warnings_as_errors,
        )
        .map_err(anyhow::Error::msg)?;
        for warning in suite.warnings {
            eprintln!("{}", warning.display_with_root(input.path));
        }
        selected.select(
            &mut suite.properties,
            |c| &c.name,
            |name| format!("no #[quickcheck] block named '{name}'"),
        )?;
        if suite.properties.is_empty() {
            return Ok(false);
        }
        let mut proved = 0;
        let mut disproved = 0;
        let mut inconclusive = 0;
        let mut errors = 0;
        for case in suite.properties {
            let property = match case.proof {
                Ok(property) => property,
                Err(diagnostic) => {
                    inconclusive += 1;
                    write_stdout_line(&format!("quickcheck {} ... INCONCLUSIVE", case.name));
                    eprintln!("{diagnostic}");
                    continue;
                }
            };
            let result = match property.package.get_top_fn() {
                Some(top) => {
                    prover.prove_ir_fn_quickcheck(&ProverFn::new(top, Some(&property.package)))
                }
                None => BoolPropertyResult::Error("proof package has no top function".into()),
            };
            let (status, diagnostic) = match result {
                BoolPropertyResult::Proved => {
                    proved += 1;
                    ("proved", None)
                }
                BoolPropertyResult::Disproved { inputs, .. } => {
                    let inputs: Vec<_> = inputs.into_iter().map(|input| input.value).collect();
                    match property.replay(&inputs) {
                        Ok(trace) => {
                            disproved += 1;
                            ("DISPROVED", Some(trace))
                        }
                        Err(error) => {
                            errors += 1;
                            (
                                "ERROR",
                                Some(format!("counterexample replay failed: {error}")),
                            )
                        }
                    }
                }
                BoolPropertyResult::Inconclusive(reason) => {
                    inconclusive += 1;
                    ("INCONCLUSIVE", Some(reason))
                }
                BoolPropertyResult::Error(error)
                | BoolPropertyResult::ToolchainDisproved(error) => {
                    errors += 1;
                    ("ERROR", Some(error))
                }
            };
            write_stdout_line(&format!("quickcheck {} ... {status}", case.name));
            if let Some(message) = diagnostic {
                eprintln!("{message}");
            }
        }
        write_stdout_line(&format!(
            "{proved} proved; {disproved} disproved; {inconclusive} inconclusive; {errors} errors"
        ));
        if disproved + inconclusive + errors != 0 {
            bail!("BX QuickCheck proof suite did not pass");
        }
        Ok(true)
    })
}

/// Check invariants or inline assertions and distinguish reachable failures
/// from induction steps that remain open.
fn prove_invariants(
    matches: &ArgMatches,
    config: &Option<ToolchainConfig>,
    selected: &ProofSelection<'_>,
) -> Result<bool> {
    // Only bx-prove-invariant accepts --top and its assertion labels.
    let (top, labels) = match matches.try_get_one::<String>("top") {
        Ok(Some(top)) => (Some(top.as_str()), matches.get_many::<String>("assertions")),
        _ => (None, None),
    };
    let invariant_name = match selected {
        ProofSelection::Names(names) if names.len() == 1 => names.first().copied(),
        _ => None,
    };
    let labels = labels.map(|values| {
        let mut seen = BTreeSet::new();
        values
            .map(|name| name.trim())
            .filter(|name| seen.insert(*name))
            .collect::<Vec<_>>()
    });
    let tactic = if matches!(selected, ProofSelection::Names(_))
        && let Some(path) = matches.get_one::<PathBuf>("tactic-json")
    {
        if invariant_name.is_none() {
            bail!("--tactic-json requires exactly one --invariant");
        }
        if invariant_mode(matches) == InvariantMode::Bmc {
            return Err(anyhow!("Induct requires --mode induction"));
        }
        let json = fs::read_to_string(path)
            .map_err(|e| anyhow!("could not read tactic file {}: {e}", path.display()))?;
        let tactic: InvariantTactic = serde_json::from_str(&json)
            .map_err(|e| anyhow!("invalid tactic in {}: {e}", path.display()))?;
        Some(tactic)
    } else {
        None
    };
    let prover = bx_prover(matches)?;
    with_bx_input(matches, config, |input| {
        let reset = ResetBehavior {
            active_low: matches.get_flag("reset-active-low"),
            asynchronous: false,
        };
        let run = |suite: xlsynth_bx::BxInvariantSuite, label| {
            if suite.properties.is_empty() {
                return Ok(());
            }
            run_invariant_suite(
                matches,
                input.path,
                suite,
                prover.as_ref(),
                label,
                labels.as_deref(),
            )
        };
        if let Some(top) = top {
            let suite = prepare_selected_block_assertion_proof(
                &input.source,
                input.path,
                input.package,
                reset,
                &input.imports,
                input.warnings_as_errors,
                xlsynth_bx::BlockAssertionSelection {
                    top,
                    labels: labels.as_deref(),
                },
            )
            .map_err(anyhow::Error::msg)?;
            if suite.properties.is_empty() {
                bail!("block '{top}' has no reachable inline assertions");
            }
            run(suite, "block assertions")?;
            return Ok(true);
        }
        let mut invariants = prepare_selected_invariant_proofs(
            &input.source,
            input.path,
            input.package.clone(),
            reset,
            &input.imports,
            input.warnings_as_errors,
            invariant_name.map(|name| InvariantSelection {
                name,
                tactic: tactic.as_ref(),
            }),
        )
        .map_err(anyhow::Error::msg)?;
        selected.select(
            &mut invariants.properties,
            |c| &c.name,
            |name| format!("no #[invariant] block named '{name}'"),
        )?;
        if matches!(selected, ProofSelection::Names(_)) {
            run(invariants, "invariant")?;
            return Ok(true);
        }
        let mut blocks = input.block_proofs(reset, BlockProofKind::Assertions, selected)?;
        if invariants.properties.is_empty() && blocks.properties.is_empty() {
            return Ok(false);
        }
        if !invariants.properties.is_empty() {
            blocks.warnings.clear();
        }
        run(invariants, "invariant").and(run(blocks, "block assertions"))?;
        Ok(true)
    })
}

fn invariant_mode(matches: &ArgMatches) -> InvariantMode {
    match matches.get_one::<String>("mode").map(String::as_str) {
        Some("bmc") => InvariantMode::Bmc,
        Some("induction") => InvariantMode::Induction,
        _ => unreachable!("clap validates the proof mode"),
    }
}

fn run_invariant_suite(
    matches: &ArgMatches,
    path: &Path,
    suite: xlsynth_bx::BxInvariantSuite,
    prover: &dyn xlsynth_prover::prover::Prover,
    kind: &str,
    labels: Option<&[&str]>,
) -> Result<()> {
    let mode = invariant_mode(matches);
    let depth = *matches
        .get_one::<NonZeroUsize>("max-depth")
        .expect("clap supplies a default depth");
    for warning in &suite.warnings {
        eprintln!("{}", warning.display_with_root(path));
    }
    let results = check_invariant_suite(suite, prover, mode, depth)
        .map_err(|reason| anyhow!("{reason} in {}", path.display()))?;
    let (mut proved, mut bounded, mut disproved, mut inconclusive, mut errors) = (0, 0, 0, 0, 0);
    let suffix = labels
        .as_ref()
        .map(|names| format!(" [{}]", names.join(",")))
        .unwrap_or_default();
    for case in results {
        let (status, diagnostic) = match case.result {
            Ok(InvariantResult::Proved { depth }) => {
                proved += 1;
                (format!("proved at k={depth}"), None)
            }
            Ok(InvariantResult::Bounded { cycles }) => {
                bounded += 1;
                (format!("passed {cycles} bounded cycles"), None)
            }
            Ok(InvariantResult::Disproved { trace }) => {
                disproved += 1;
                ("DISPROVED".into(), Some(trace))
            }
            Ok(InvariantResult::Inconclusive { reason }) => {
                inconclusive += 1;
                ("INCONCLUSIVE".into(), Some(reason))
            }
            Err(error) => {
                errors += 1;
                ("ERROR".into(), Some(error))
            }
        };
        write_stdout_line(&format!("{kind} {}{suffix} ... {status}", case.name));
        if let Some(message) = diagnostic {
            eprintln!("{message}");
        }
    }
    write_stdout_line(&format!(
        "{proved} proved; {bounded} bounded; {disproved} disproved; {inconclusive} inconclusive; {errors} errors"
    ));
    if disproved + inconclusive + errors != 0 {
        bail!("BX {kind} suite did not pass");
    }
    Ok(())
}

/// Emit the selected BX block's raw model, readable model, and correspondence
/// proof source.
///
/// The UTF-8 stem of the BX input path supplies its public module name.
/// For example, a block `stepper` in `chip.bx` is callable as
/// `XLS.chip.stepper` in the five-file leaf export. Shared projects use
/// independent per-block namespaces.
pub fn bx_to_lean(matches: &ArgMatches, config: &Option<ToolchainConfig>) -> Result<()> {
    let compiled = with_bx_input(matches, config, |input| {
        let bx_name = matches
            .get_one::<String>("bx-module")
            .map(String::as_str)
            .or_else(|| input.path.file_stem().and_then(|stem| stem.to_str()))
            .context("BX input requires a UTF-8 module name")?;
        let reset = ResetBehavior {
            active_low: matches.get_flag("reset-active-low"),
            asynchronous: matches.get_flag("reset-asynchronous"),
        };
        let compiled = if let Some(path) = matches.get_one::<String>("link-dslx") {
            let dslx_source = fs::read_to_string(path)
                .with_context(|| format!("reading linked DSLX module '{path}'"))?;
            let name = xlsynth::dslx_path_to_module_name(Path::new(path))?;
            let mut import_data = dslx::ImportData::new(
                input.imports.dslx_stdlib_path,
                &input.imports.additional_search_paths,
            );
            let module = dslx::parse_and_typecheck(&dslx_source, path, name, &mut import_data)
                .with_context(|| format!("checking linked DSLX module '{path}'"))?;
            block::compile_bx_with_dslx(bx_name, &input.source, module, reset, &input.imports)
        } else {
            block::compile_bx(bx_name, &input.source, input.package, reset, &input.imports)
        }
        .with_context(|| input.path.display().to_string())?;
        report_warnings(input.path, input.warnings_as_errors, compiled.warnings())?;
        Ok(compiled)
    })?;
    let top = matches.get_one::<String>("top").map(String::as_str);
    if let Some(root) = matches.get_one::<PathBuf>("project-dir") {
        let names = crate::ir_block_to_lean::project_names(matches)?;
        compiled
            .emit_readable_project_as(top, &names)?
            .write_shared(root)
    } else {
        let bundle = compiled.emit_readable(top)?;
        let directory = matches
            .get_one::<PathBuf>("output-dir")
            .expect("clap requires --output-dir or --project-dir");
        fs::create_dir(directory)
            .with_context(|| format!("creating new output directory '{}'", directory.display()))?;
        for (name, text) in bundle.files {
            let path = directory.join(name);
            fs::write(&path, text)
                .with_context(|| format!("writing generated Lean module '{}'", path.display()))?;
        }
        Ok(())
    }
}

/// Optimizes the selected BX block and maps its sequential design to the
/// requested cells.
pub fn bx2gv(matches: &ArgMatches, config: &Option<ToolchainConfig>) -> Result<()> {
    g8r2gv::map_design(matches, || {
        let compiled = compile_input(matches, config, None, None)?;
        let options = ir2gates::block_gatify_options(&CanonicalG8rOptions::default());
        optimize_and_lower_bx_block(&compiled.package, options).map_err(anyhow::Error::msg)
    })
}
