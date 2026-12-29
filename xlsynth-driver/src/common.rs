// SPDX-License-Identifier: Apache-2.0

use anyhow::Context;
use clap::{Arg, ArgMatches};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::process;
use std::process::Command;
use xlsynth_pir::ir::{IrFormat, MemberType, Package, PackageMember};
use xlsynth_pir::ir_emit::{GeneratedIr, format_generated_ir};
use xlsynth_pir::ir_parser;
use xlsynth_pir_opt::AugOptOptions;

// By default in the driver we treat warnings as errors.
pub const DEFAULT_WARNINGS_AS_ERRORS: bool = true;

/// Selects the declared block top or the only block when there is no block top.
pub fn select_block_top<'a>(
    package: &'a Package,
    explicit: Option<&'a String>,
) -> anyhow::Result<&'a str> {
    if let Some(name) = explicit {
        return Ok(name);
    }
    if let Some((name, MemberType::Block)) = &package.top {
        return Ok(name);
    }
    let mut blocks = package.members.iter().filter_map(|member| match member {
        PackageMember::Block(block) => Some(block.name.as_str()),
        PackageMember::Function(_) => None,
    });
    let first = blocks.next().context("package contains no blocks")?;
    if blocks.next().is_some() {
        anyhow::bail!("package has multiple blocks and no block top; specify --top");
    }
    Ok(first)
}

/// Shared by commands that write IR on stdout or as a file.
pub fn ir_output_args() -> [Arg; 2] {
    [
        Arg::new("ir-format")
            .long("ir-format")
            .value_parser(["xls-compatible", "pir"])
            .default_value("pir")
            .help("Preserve PIR extensions and metadata or emit IR for upstream XLS"),
        Arg::new("extension-lowering")
            .long("extension-lowering")
            .value_parser(["desugar", "as-ffi"])
            .help("Lower PIR extensions to ordinary nodes (default) or FFI helpers. Requires --ir-format=xls-compatible. Native XLS output passes through unchanged."),
    ]
}

/// Resolve the shared IR flags, including the implicit PIR default.
pub fn parse_ir_format(matches: &ArgMatches) -> IrFormat {
    let format = matches.get_one::<String>("ir-format").unwrap().as_str();
    let lowering = matches
        .get_one::<String>("extension-lowering")
        .map(String::as_str);
    match (format, lowering) {
        ("pir", None) => IrFormat::Pir,
        ("pir", Some(_)) => clap::Error::raw(
            clap::error::ErrorKind::ArgumentConflict,
            "--extension-lowering requires --ir-format=xls-compatible\n",
        )
        .exit(),
        ("xls-compatible", None | Some("desugar")) => IrFormat::XLS_COMPATIBLE,
        ("xls-compatible", Some("as-ffi")) => IrFormat::XLS_COMPATIBLE_WITH_FFI,
        _ => unreachable!("clap validates format and lowering spellings"),
    }
}

pub fn emit_ir(matches: &ArgMatches, package: Package) -> String {
    package
        .into_ir(parse_ir_format(matches))
        .unwrap_or_else(|e| ir_output_error(e))
}

pub fn emit_ir_text(input: GeneratedIr<'_>, format: IrFormat) -> Cow<'_, str> {
    format_generated_ir(input, format).unwrap_or_else(|e| ir_output_error(e))
}

/// Keep native XLS dumps byte-for-byte intact when exporting to upstream tools.
pub fn write_generated_ir(matches: &ArgMatches, input: GeneratedIr<'_>) {
    let format = parse_ir_format(matches);
    let text = emit_ir_text(input, format);
    if matches!(
        (input, format),
        (GeneratedIr::NativeXls(_), IrFormat::XlsCompatible { .. })
    ) {
        write_stdout(&text);
    } else {
        write_stdout_line(&text);
    }
}

pub fn ir_output_error(error: impl std::fmt::Display) -> ! {
    crate::report_cli_error::report_cli_error_and_exit(
        &format!("IR emission failed: {error}"),
        None,
        vec![],
    )
}

/// Defines the shared node budget for commands that expand maps and loops for
/// RTL.
pub fn max_rtl_expansion_nodes_arg(default: Option<usize>) -> Arg {
    let default = default.map_or_else(|| "unlimited".to_owned(), |nodes| nodes.to_string());
    Arg::new("max-rtl-expansion-nodes")
        .long("max-rtl-expansion-nodes")
        .value_name("COUNT")
        .value_parser(clap::value_parser!(usize))
        .help(format!(
            "Maximum additional IR nodes when expanding maps or counted loops for RTL (default {default})"
        ))
}

// Specification for a pipeline generation can be either stages-based or
// clock-period-based.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum PipelineSpec {
    Stages(u64),
    ClockPeriodPs(u64),
}

/// Parses a boolean command-line flag where clap has already constrained the
/// possible values to the strings "true" or "false".
pub fn parse_bool_flag(matches: &ArgMatches, flag_name: &str) -> Option<bool> {
    matches
        .get_one::<String>(flag_name)
        .map(|value| value == "true")
}

/// Parses a boolean flag, falling back to the provided default when it is not
/// present on the command line.
pub fn parse_bool_flag_or(matches: &ArgMatches, flag_name: &str, default_value: bool) -> bool {
    parse_bool_flag(matches, flag_name).unwrap_or(default_value)
}

/// All driver commands use the same synthesis cost model for aug-opt.
pub(crate) fn run_aug_opt(
    ir_text: &str,
    top: &str,
    options: AugOptOptions,
) -> Result<String, String> {
    xlsynth_pir_opt::run_aug_opt_over_ir_text(
        ir_text,
        Some(top),
        options,
        &mut xlsynth_g8r::ir_cost::GateBuilderCostEvaluator::default(),
    )
}

/// Reads shared aug-opt controls for optimization and code-generation commands.
pub fn parse_aug_opt_options(matches: &ArgMatches) -> AugOptOptions {
    let defaults = AugOptOptions::default();
    AugOptOptions {
        enable: parse_bool_flag_or(matches, "aug_opt", defaults.enable),
        rounds: matches
            .get_one::<usize>("aug_opt_rounds")
            .copied()
            .unwrap_or(defaults.rounds),
        fuse_priority_results: matches
            .get_one::<bool>("aug_opt_fuse_priority_results")
            .copied()
            .unwrap_or(defaults.fuse_priority_results),
        ..defaults
    }
}

/// Rejects codegen IR that still carries Verilog FFI declarations unless the
/// caller explicitly opted in to them.
pub fn enforce_extern_verilog_codegen_policy(
    ir_text: &str,
    allow_extern_verilog: bool,
) -> Result<(), String> {
    if allow_extern_verilog {
        return Ok(());
    }

    let mut parser = ir_parser::Parser::new(ir_text);
    let package = parser.parse_package_preserving_ffi_invokes().map_err(|err| {
        format!(
            "could not inspect IR for extern Verilog declarations while --allow_extern_verilog=false: {err}"
        )
    })?;

    let ffi_members = package
        .members
        .iter()
        .filter_map(|member| {
            let graph = member.graph();
            graph.ffi_proto().map(|_| graph.name.as_str())
        })
        .collect::<Vec<_>>();

    if ffi_members.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "IR contains Verilog FFI declaration(s) via #[ffi_proto(...)] on: {}. Pass --allow_extern_verilog=true to permit codegen of DSLX extern_verilog / Verilog FFI IR.",
            ffi_members.join(", ")
        ))
    }
}

pub fn extract_pipeline_spec(matches: &ArgMatches) -> PipelineSpec {
    if let Some(pipeline_stages) = matches.get_one::<String>("pipeline_stages") {
        PipelineSpec::Stages(pipeline_stages.parse().unwrap())
    } else if let Some(clock_period_ps) = matches.get_one::<String>("clock_period_ps") {
        PipelineSpec::ClockPeriodPs(clock_period_ps.parse().unwrap())
    } else {
        eprintln!("Must provide either --pipeline_stages or --clock_period_ps");
        process::exit(1)
    }
}

pub fn write_stdout_line(line: &str) {
    let mut out = std::io::stdout().lock();
    if let Err(e) = writeln!(out, "{}", line) {
        if e.kind() == std::io::ErrorKind::BrokenPipe {
            process::exit(0);
        }
        eprintln!("error: failed to write stdout: {e}");
        process::exit(1);
    }
}

/// Writes text to stdout while treating broken pipes as a clean exit.
pub fn write_stdout(text: &str) {
    let mut out = std::io::stdout().lock();
    if let Err(e) = write!(out, "{}", text) {
        if e.kind() == std::io::ErrorKind::BrokenPipe {
            process::exit(0);
        }
        eprintln!("error: failed to write stdout: {e}");
        process::exit(1);
    }
}

#[derive(Debug, Clone)]
pub struct CodegenFlags {
    pub input_valid_signal: Option<String>,
    pub output_valid_signal: Option<String>,
    pub use_system_verilog: Option<bool>,
    pub flop_inputs: Option<bool>,
    pub flop_outputs: Option<bool>,
    pub add_idle_output: Option<bool>,
    pub add_invariant_assertions: Option<bool>,
    pub module_name: Option<String>,
    pub array_index_bounds_checking: Option<bool>,
    pub separate_lines: Option<bool>,
    pub reset: Option<String>,
    pub reset_active_low: Option<bool>,
    pub reset_asynchronous: Option<bool>,
    pub reset_data_path: Option<bool>,
    pub gate_format: Option<String>,
    pub assert_format: Option<String>,
    pub output_schedule_path: Option<String>,
    pub output_verilog_line_map_path: Option<String>,
    pub output_block_ir_path: Option<String>,
    pub output_residual_data_path: Option<String>,
    pub reference_residual_data_path: Option<String>,
}

/// Extracts flags that we pass to the "codegen" step of the process (i.e.
/// generating lowered Verilog).
pub fn extract_codegen_flags(
    matches: &ArgMatches,
    toolchain_config: Option<&crate::toolchain_config::ToolchainConfig>,
) -> CodegenFlags {
    let (gate_format, assert_format) = if let Some(config) = toolchain_config {
        (
            config.codegen.as_ref().and_then(|c| c.gate_format.clone()),
            config
                .codegen
                .as_ref()
                .and_then(|c| c.assert_format.clone()),
        )
    } else {
        (None, None)
    };
    let mut flags = CodegenFlags {
        input_valid_signal: matches
            .get_one::<String>("input_valid_signal")
            .map(|s| s.to_string()),
        output_valid_signal: matches
            .get_one::<String>("output_valid_signal")
            .map(|s| s.to_string()),
        use_system_verilog: matches
            .get_one::<String>("use_system_verilog")
            .map(|s| s == "true")
            .or_else(|| toolchain_config.and_then(|c| c.codegen.as_ref()?.use_system_verilog)),
        flop_inputs: matches
            .get_one::<String>("flop_inputs")
            .map(|s| s == "true"),
        flop_outputs: matches
            .get_one::<String>("flop_outputs")
            .map(|s| s == "true"),
        add_idle_output: matches
            .get_one::<String>("add_idle_output")
            .map(|s| s == "true"),
        add_invariant_assertions: matches
            .get_one::<String>("add_invariant_assertions")
            .map(|s| s == "true")
            .or_else(|| {
                toolchain_config
                    .and_then(|c| c.codegen.as_ref())
                    .and_then(|cg| cg.add_invariant_assertions)
            }),
        module_name: matches
            .get_one::<String>("module_name")
            .map(|s| s.to_string()),
        array_index_bounds_checking: matches
            .get_one::<String>("array_index_bounds_checking")
            .map(|s| s == "true"),
        separate_lines: matches
            .get_one::<String>("separate_lines")
            .map(|s| s == "true"),
        reset: matches.get_one::<String>("reset").map(|s| s.to_string()),
        reset_active_low: matches
            .get_one::<String>("reset_active_low")
            .map(|s| s == "true"),
        reset_asynchronous: matches
            .get_one::<String>("reset_asynchronous")
            .map(|s| s == "true"),
        reset_data_path: matches
            .get_one::<String>("reset_data_path")
            .map(|s| s == "true"),
        gate_format,
        assert_format,
        output_schedule_path: matches
            .get_one::<String>("output_schedule_path")
            .map(|s| s.to_string()),
        output_verilog_line_map_path: matches
            .get_one::<String>("output_verilog_line_map_path")
            .map(|s| s.to_string()),
        output_block_ir_path: matches
            .get_one::<String>("output_block_ir_path")
            .map(|s| s.to_string()),
        output_residual_data_path: matches
            .get_one::<String>("output_residual_data_path")
            .map(|s| s.to_string()),
        reference_residual_data_path: matches
            .get_one::<String>("reference_residual_data_path")
            .map(|s| s.to_string()),
    };

    // Fill in library-consistent defaults when still unspecified.
    if flags.use_system_verilog.is_none() {
        flags.use_system_verilog = Some(crate::flag_defaults::CODEGEN_USE_SYSTEM_VERILOG);
    }
    if flags.flop_inputs.is_none() {
        flags.flop_inputs = Some(crate::flag_defaults::CODEGEN_FLOP_INPUTS);
    }
    if flags.flop_outputs.is_none() {
        flags.flop_outputs = Some(crate::flag_defaults::CODEGEN_FLOP_OUTPUTS);
    }
    if flags.add_idle_output.is_none() {
        flags.add_idle_output = Some(crate::flag_defaults::CODEGEN_ADD_IDLE_OUTPUT);
    }
    if flags.add_invariant_assertions.is_none() {
        flags.add_invariant_assertions =
            Some(crate::flag_defaults::CODEGEN_ADD_INVARIANT_ASSERTIONS);
    }
    if flags.array_index_bounds_checking.is_none() {
        flags.array_index_bounds_checking =
            Some(crate::flag_defaults::CODEGEN_ARRAY_INDEX_BOUNDS_CHECKING);
    }

    flags
}

pub fn codegen_flags_to_textproto(codegen_flags: &CodegenFlags) -> String {
    log::debug!(
        "codegen_flags_to_textproto; codegen_flags: {:?}",
        codegen_flags
    );
    let mut pieces = vec![];
    if let Some(input_valid_signal) = &codegen_flags.input_valid_signal {
        pieces.push(format!("input_valid_signal: \"{input_valid_signal}\""));
    }
    if let Some(output_valid_signal) = &codegen_flags.output_valid_signal {
        pieces.push(format!("output_valid_signal: \"{output_valid_signal}\""));
    }
    if let Some(use_system_verilog) = codegen_flags.use_system_verilog {
        pieces.push(format!("use_system_verilog: {use_system_verilog}"));
    }
    if let Some(flop_inputs) = codegen_flags.flop_inputs {
        pieces.push(format!("flop_inputs: {flop_inputs}"));
    }
    if let Some(flop_outputs) = codegen_flags.flop_outputs {
        pieces.push(format!("flop_outputs: {flop_outputs}"));
    }
    if let Some(add_idle_output) = codegen_flags.add_idle_output {
        pieces.push(format!("add_idle_output: {add_idle_output}"));
    }
    if let Some(add_invariant_assertions) = codegen_flags.add_invariant_assertions {
        pieces.push(format!(
            "add_invariant_assertions: {add_invariant_assertions}"
        ));
    }
    if let Some(module_name) = &codegen_flags.module_name {
        pieces.push(format!("module_name: \"{module_name}\""));
    }
    if let Some(array_index_bounds_checking) = codegen_flags.array_index_bounds_checking {
        pieces.push(format!(
            "array_index_bounds_checking: {array_index_bounds_checking}"
        ));
    }
    if let Some(separate_lines) = codegen_flags.separate_lines {
        pieces.push(format!("separate_lines: {separate_lines}"));
    }
    if let Some(reset) = &codegen_flags.reset {
        pieces.push(format!("reset: \"{reset}\""));
    }
    if let Some(reset_active_low) = codegen_flags.reset_active_low {
        pieces.push(format!("reset_active_low: {reset_active_low}"));
    }
    if let Some(reset_asynchronous) = codegen_flags.reset_asynchronous {
        pieces.push(format!("reset_asynchronous: {reset_asynchronous}"));
    }
    if let Some(reset_data_path) = codegen_flags.reset_data_path {
        pieces.push(format!("reset_data_path: {reset_data_path}"));
    }
    if let Some(gate_format) = &codegen_flags.gate_format {
        pieces.push(format!("gate_format: {gate_format:?}"));
    }
    if let Some(assert_format) = &codegen_flags.assert_format {
        pieces.push(format!("assert_format: {assert_format:?}"));
    }
    if let Some(output_schedule_path) = &codegen_flags.output_schedule_path {
        pieces.push(format!("output_schedule_path: \"{output_schedule_path}\""));
    }
    if let Some(output_verilog_line_map_path) = &codegen_flags.output_verilog_line_map_path {
        pieces.push(format!(
            "output_verilog_line_map_path: \"{output_verilog_line_map_path}\""
        ));
    }
    if let Some(output_block_ir_path) = &codegen_flags.output_block_ir_path {
        pieces.push(format!("output_block_ir_path: \"{output_block_ir_path}\""));
    }
    if let Some(output_residual_data_path) = &codegen_flags.output_residual_data_path {
        pieces.push(format!(
            "output_residual_data_path: \"{output_residual_data_path}\""
        ));
    }
    if let Some(reference_residual_data_path) = &codegen_flags.reference_residual_data_path {
        pieces.push(format!(
            "reference_residual_data_path: \"{reference_residual_data_path}\""
        ));
    }
    pieces.push(format!("assertion_macro_names: \"ASSERT_ON\""));
    pieces.join("\n")
}

/// Adds the given code-generation flags to the command in command-line-arg
/// form.
pub fn add_codegen_flags(command: &mut Command, codegen_flags: &CodegenFlags) {
    log::info!("add_codegen_flags");
    if let Some(use_system_verilog) = codegen_flags.use_system_verilog {
        command.arg(format!("--use_system_verilog={use_system_verilog}"));
    }
    if let Some(input_valid_signal) = &codegen_flags.input_valid_signal {
        command.arg("--input_valid_signal").arg(input_valid_signal);
    }
    if let Some(output_valid_signal) = &codegen_flags.output_valid_signal {
        command
            .arg("--output_valid_signal")
            .arg(output_valid_signal);
    }
    if let Some(flop_inputs) = codegen_flags.flop_inputs {
        command.arg(format!("--flop_inputs={flop_inputs}"));
    }
    if let Some(flop_outputs) = codegen_flags.flop_outputs {
        command.arg(format!("--flop_outputs={flop_outputs}"));
    }
    if let Some(add_idle_output) = codegen_flags.add_idle_output {
        command.arg(format!("--add_idle_output={add_idle_output}"));
    }
    if let Some(add_invariant_assertions) = codegen_flags.add_invariant_assertions {
        command.arg(format!(
            "--add_invariant_assertions={add_invariant_assertions}"
        ));
    }
    if let Some(module_name) = &codegen_flags.module_name {
        command.arg("--module_name").arg(module_name);
    }
    if let Some(array_index_bounds_checking) = codegen_flags.array_index_bounds_checking {
        command.arg(format!(
            "--array_index_bounds_checking={array_index_bounds_checking}"
        ));
    }
    if let Some(separate_lines) = codegen_flags.separate_lines {
        command.arg(format!("--separate_lines={separate_lines}"));
    }
    if let Some(reset) = &codegen_flags.reset {
        command.arg(format!("--reset={reset}"));
    }
    if let Some(reset_active_low) = codegen_flags.reset_active_low {
        command.arg(format!("--reset_active_low={reset_active_low}"));
    }
    if let Some(reset_asynchronous) = codegen_flags.reset_asynchronous {
        command.arg(format!("--reset_asynchronous={reset_asynchronous}"));
    }
    if let Some(reset_data_path) = codegen_flags.reset_data_path {
        command.arg(format!("--reset_data_path={reset_data_path}"));
    }
    if let Some(gate_format) = &codegen_flags.gate_format {
        command.arg(format!("--gate_format={gate_format}"));
    }
    if let Some(assert_format) = &codegen_flags.assert_format {
        command.arg(format!("--assert_format={assert_format}"));
    }
    if let Some(output_schedule_path) = &codegen_flags.output_schedule_path {
        command
            .arg("--output_schedule_path")
            .arg(output_schedule_path);
    }
    if let Some(output_verilog_line_map_path) = &codegen_flags.output_verilog_line_map_path {
        command
            .arg("--output_verilog_line_map_path")
            .arg(output_verilog_line_map_path);
    }
    if let Some(output_block_ir_path) = &codegen_flags.output_block_ir_path {
        command.arg(format!("--output_block_ir_path={output_block_ir_path}"));
    }
    if let Some(output_residual_data_path) = &codegen_flags.output_residual_data_path {
        command.arg(format!(
            "--output_residual_data_path={output_residual_data_path}"
        ));
    }
    if let Some(reference_residual_data_path) = &codegen_flags.reference_residual_data_path {
        command.arg(format!(
            "--reference_residual_data_path={reference_residual_data_path}"
        ));
    }
}

/// Builds the textproto string for `SchedulingOptionsProto` given the delay
/// model and pipeline specification.
pub fn scheduling_options_proto(delay_model: &str, pipeline_spec: &PipelineSpec) -> String {
    let mut lines = vec![format!("delay_model: \"{}\"", delay_model)];
    match pipeline_spec {
        PipelineSpec::Stages(stages) => lines.push(format!("pipeline_stages: {}", stages)),
        PipelineSpec::ClockPeriodPs(clock_period_ps) => {
            lines.push(format!("clock_period_ps: {}", clock_period_ps))
        }
    }
    lines.join("\n")
}

/// Builds the textproto string for `CodegenFlagsProto` used by pipeline
/// generation.
pub fn pipeline_codegen_flags_proto(codegen_flags: &CodegenFlags) -> String {
    format!(
        "register_merge_strategy: STRATEGY_IDENTITY_ONLY\ngenerator: GENERATOR_KIND_PIPELINE\n{}",
        codegen_flags_to_textproto(codegen_flags)
    )
}

/// Gathers additional DSLX module search paths from:
///   • the `--dslx_path` command-line flag (semi-colon separated)
///   • `[toolchain.dslx].dslx_path` array in the toolchain config.
/// Returns a vector of unique `PathBuf`s in the order first–seen.
pub fn collect_dslx_search_paths(
    matches: &ArgMatches,
    config: &Option<crate::toolchain_config::ToolchainConfig>,
) -> Vec<std::path::PathBuf> {
    let mut out: Vec<std::path::PathBuf> = Vec::new();

    // --dslx_path flag: semicolon-separated list like "dirA;dirB" (kept for
    // consistency with other subcommands).
    if let Some(flag_value) = matches.get_one::<String>("dslx_path") {
        for entry in flag_value.split(';').filter(|s| !s.is_empty()) {
            out.push(std::path::PathBuf::from(entry));
        }
    }

    // toolchain.toml paths: Vec<String>.
    if let Some(cfg) = config {
        if let Some(dslx_cfg) = &cfg.dslx {
            if let Some(vec) = &dslx_cfg.dslx_path {
                for p in vec {
                    if !p.is_empty() {
                        out.push(std::path::PathBuf::from(p));
                    }
                }
            }
        }
    }

    // Deduplicate preserving the first occurrence.
    let mut seen: HashSet<std::path::PathBuf> = HashSet::new();
    out.retain(|p| seen.insert(p.clone()));
    out
}

/// Holds resolved locations for DSLX support files.
pub struct DslxPaths {
    /// Optional alternative stdlib root.
    pub stdlib_path: Option<std::path::PathBuf>,
    /// Additional search directories beyond the source file’s dir.
    pub search_paths: Vec<std::path::PathBuf>,
}

impl DslxPaths {
    /// Returns the additional search paths as borrowed `&Path` slice for APIs
    /// like `ImportData::new` or `DslxConvertOptions`.
    pub fn search_path_views(&self) -> Vec<&std::path::Path> {
        self.search_paths.iter().map(|p| p.as_path()).collect()
    }
}

/// Builds the `DslxPaths` structure from CLI flags / toolchain configuration.
pub fn get_dslx_paths(
    matches: &ArgMatches,
    config: &Option<crate::toolchain_config::ToolchainConfig>,
) -> DslxPaths {
    use crate::toolchain_config::get_dslx_stdlib_path;

    let stdlib_path_opt =
        get_dslx_stdlib_path(matches, config).map(|s| std::path::PathBuf::from(s));

    let search_paths = collect_dslx_search_paths(matches, config);

    DslxPaths {
        stdlib_path: stdlib_path_opt,
        search_paths,
    }
}

/// Locates an executable in PATH and verifies it can actually be executed.
///
/// This function:
/// 1. Uses `which` to find the executable in PATH
/// 2. Verifies the file has executable permissions (on Unix systems)
/// 3. Returns the path if valid, or a descriptive error if not
pub fn find_and_verify_executable(
    name: &str,
    install_hint: &str,
) -> anyhow::Result<std::path::PathBuf> {
    // Find the executable in PATH
    let exe_path = which::which(name).map_err(|_| {
        anyhow::anyhow!("`{}` executable not found in PATH. {}", name, install_hint)
    })?;

    // Verify the binary is actually executable
    if let Ok(metadata) = std::fs::metadata(&exe_path) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = metadata.permissions();
            if perms.mode() & 0o111 == 0 {
                return Err(anyhow::anyhow!(
                    "{} binary at '{}' exists but is not executable (permissions: {:o})",
                    name,
                    exe_path.display(),
                    perms.mode()
                ));
            }
        }
    }

    Ok(exe_path)
}

/// Executes a command and provides a descriptive error message if execution
/// fails.
pub fn execute_command_with_context(
    mut cmd: std::process::Command,
    context: &str,
) -> anyhow::Result<std::process::Output> {
    log::debug!("execute_command_with_context: About to execute command");
    let result = cmd.output().map_err(|e| {
        anyhow::anyhow!(
            "{}: {}. This could indicate missing dynamic libraries or other execution issues.",
            context,
            e
        )
    });
    match &result {
        Ok(output) => log::debug!(
            "execute_command_with_context: Command completed with status: {}",
            output.status
        ),
        Err(e) => log::debug!("execute_command_with_context: Command failed: {}", e),
    }
    result
}

// -----------------------------------------------------------------------------
// DSLX helpers shared across subcommands
// -----------------------------------------------------------------------------

use xlsynth_prover::prover::types::ParamDomains;

pub fn get_enum_domain(
    tcm: &xlsynth::dslx::TypecheckedModule,
    enum_def: &xlsynth::dslx::EnumDef,
) -> Vec<xlsynth_pir::IrValue> {
    let mut values = Vec::new();
    for mi in 0..enum_def.get_member_count() {
        let m = enum_def.get_member(mi);
        let expr = m.get_value();
        let owner_module = expr.get_owner_module();
        let owner_type_info = tcm
            .get_type_info_for_module(&owner_module)
            .expect("imported type info");
        let interp = owner_type_info.get_const_expr(&expr).expect("constexpr");
        let ir_val = interp.convert_to_ir().expect("convert");
        let bits =
            xlsynth_pir::libxls_bridge::bits_from_libxls(&ir_val.to_bits().expect("enum bits"))
                .expect("canonical enum bits");
        let ir_val = xlsynth_pir::IrValue::from_bits(&bits);
        values.push(ir_val);
    }

    values
}

pub fn get_function_enum_param_domains(
    tcm: &xlsynth::dslx::TypecheckedModule,
    dslx_top: &str,
) -> Result<ParamDomains, String> {
    let module = tcm.get_module();
    let type_info = tcm.get_type_info();
    let mut domains: ParamDomains = std::collections::HashMap::new();
    let mut found = false;

    for i in 0..module.get_member_count() {
        if let Some(xlsynth::dslx::MatchableModuleMember::Function(f)) =
            module.get_member(i).to_matchable()
        {
            if f.get_identifier() == dslx_top {
                found = true;
                for pidx in 0..f.get_param_count() {
                    let p = f.get_param(pidx);
                    let name = p.get_name();
                    let ta = p.get_type_annotation();
                    let ty = type_info.get_type_for_type_annotation(&ta).unwrap();
                    if ty.is_enum() {
                        let enum_def = ty.get_enum_def().unwrap();
                        let values = get_enum_domain(tcm, &enum_def);
                        domains.insert(name, values);
                    }
                }
            }
        }
    }

    if found {
        Ok(domains)
    } else {
        Err(format!(
            "Function '{}' not found in module '{}': available members: {}",
            dslx_top,
            module.get_name(),
            (0..module.get_member_count())
                .filter_map(|idx| module.get_member(idx).to_matchable())
                .filter_map(|member| match member {
                    xlsynth::dslx::MatchableModuleMember::Function(func) =>
                        Some(func.get_identifier()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join(", ")
        ))
    }
}

/// Parses UF mappings while retaining the DSLX names used by proof obligations.
pub fn parse_dslx_uf_spec(
    matches: Option<clap::parser::ValuesRef<String>>,
) -> Result<HashMap<String, String>, String> {
    xlsynth_prover::dslx_utils::parse_dslx_uf_specs(
        matches.into_iter().flatten().map(String::as_str),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const IR_WITH_VERILOG_FFI: &str = r#"package extern_verilog_policy

#[ffi_proto("""code_template: "assign {return} = {x};"
""")]
fn verilog_passthrough(x: bits[8] id=1) -> bits[8] {
  ret x: bits[8] = param(name=x, id=1)
}

top fn main(x: bits[8] id=2) -> bits[8] {
  ret x: bits[8] = param(name=x, id=2)
}
"#;

    const IR_WITHOUT_VERILOG_FFI: &str = r#"package ordinary_codegen

top fn main(x: bits[8] id=1) -> bits[8] {
  ret x: bits[8] = param(name=x, id=1)
}
"#;

    #[test]
    fn extern_verilog_codegen_policy_accepts_ordinary_ir() {
        enforce_extern_verilog_codegen_policy(IR_WITHOUT_VERILOG_FFI, false)
            .expect("ordinary IR should pass policy check");
        let decoy = IR_WITHOUT_VERILOG_FFI.replace(
            "top fn main",
            "#[ // ffi_proto is mentioned only in this comment\nnon_synth]\ntop fn main",
        );
        enforce_extern_verilog_codegen_policy(&decoy, false)
            .expect("ordinary functions may mention FFI in comments");
    }

    #[test]
    fn extern_verilog_codegen_policy_rejects_ffi_ir_when_disabled() {
        let commented = IR_WITH_VERILOG_FFI.replace(
            "#[ffi_proto(",
            "#[ // Verilog implementation follows\nffi_proto (",
        );
        for ir in [IR_WITH_VERILOG_FFI, &commented] {
            let err = enforce_extern_verilog_codegen_policy(ir, false)
                .expect_err("Verilog FFI IR should require explicit opt-in");
            assert!(err.contains("verilog_passthrough"), "{err}");
            assert!(err.contains("--allow_extern_verilog=true"), "{err}");
        }
    }

    #[test]
    fn extern_verilog_codegen_policy_checks_extension_wrappers_before_lifting() {
        let ir = r#"package wrapped
#[ffi_proto("""code_template: "assign {return} = 4'hf; /* xlsynth_pir_ext=ext_clz;width=8;out_width=4;offset=0 */"
""")]
fn wrapped(x: bits[8] id=1) -> bits[4] {
  ret low: bits[4] = bit_slice(x, start=0, width=4, id=2)
}
top fn main(x: bits[8] id=3) -> bits[4] {
  ret result: bits[4] = invoke(x, to_apply=wrapped, id=4)
}
"#;
        let pkg = ir_parser::Parser::new(ir).parse_package().unwrap();
        assert!(pkg.get_fn("wrapped").is_none());
        let err = enforce_extern_verilog_codegen_policy(ir, false).unwrap_err();
        assert!(err.contains("on: wrapped."), "{err}");
        enforce_extern_verilog_codegen_policy(ir, true).unwrap();
    }

    #[test]
    fn extern_verilog_codegen_policy_accepts_ffi_ir_when_enabled() {
        enforce_extern_verilog_codegen_policy(IR_WITH_VERILOG_FFI, true)
            .expect("explicit opt-in should allow Verilog FFI IR");
    }

    #[test]
    fn test_get_function_enum_param_domains_cross_module() {
        use xlsynth::dslx;

        // Temp directory housing the modules.
        let tmpdir = xlsynth_test_helpers::make_test_tmpdir("xlsynth_driver_dslx_test");
        let dir = tmpdir.path();

        // imported.x defines an enum whose member uses a local const.
        let imported_path = dir.join("imported.x");
        let imported_dslx = r#"
            const K = u3:5;
            pub enum ImpE : u3 { Z = 0, P = K }
        "#;
        std::fs::write(&imported_path, imported_dslx).expect("write imported.x");

        // main.x imports `imported` and exposes a top that takes the imported
        // enum.
        let main_path = dir.join("main.x");
        let main_dslx = r#"
            import imported;
            pub fn top(x: imported::ImpE) -> u3 { u3:0 }
        "#;
        std::fs::write(&main_path, main_dslx).expect("write main.x");

        // Parse/typecheck the main module; imported will be resolved via search
        // path.
        let mut import_data = dslx::ImportData::new(None, &[dir]);
        let tcm = dslx::parse_and_typecheck(
            main_dslx,
            main_path.to_str().unwrap(),
            "main",
            &mut import_data,
        )
        .expect("parse_and_typecheck success");

        // Exercise the helper under test.
        let domains = get_function_enum_param_domains(&tcm, "top").expect("function exists");
        assert!(domains.contains_key("x"));
        let values = domains.get("x").unwrap();
        assert_eq!(values.len(), 2);
        assert!(values.contains(&xlsynth_pir::IrValue::make_ubits(3, 0).unwrap()));
        assert!(values.contains(&xlsynth_pir::IrValue::make_ubits(3, 5).unwrap()));
    }
}
