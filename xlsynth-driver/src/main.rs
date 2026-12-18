// SPDX-License-Identifier: Apache-2.0

//! This is a command line driver program that integrates various XLS
//! capabilities.
//!
//! It can either work via the runtime APIs or by invoking the XLS tools present
//! in a directory (e.g. as downloaded from a release).
//!
//! Commands are given like:
//!
//! ```text
//! xlsynth-driver <global-options> <command> <command-args-and-options>
//! ```
//!
//! Commands are:
//!
//! - dslx2pipeline: Converts a DSLX entry point to a SystemVerilog pipeline.
//! - dslx2ir: Converts a DSLX file to the XLS IR.
//! - ir-inline: Converts an XLS IR file to an inlined XLS IR file.
//! - ir2opt: Converts an XLS IR file to an optimized XLS IR file.
//! - dslx2sv-types: Convert type definitions in a DSLX file to SystemVerilog
//!   types.
//!
//! Sample usage:
//!
//! ```shell
//! $ cargo run -- --toolchain=$HOME/xlsynth-toolchain.toml \
//!     dslx2ir ../sample-usage/src/sample.x
//! $ cargo run -- --toolchain=$HOME/xlsynth-toolchain.toml \
//!     dslx2pipeline ../sample-usage/src/sample.x add1 \
//!     --delay_model=asap7 --pipeline_stages=2 \
//!     --input_valid_signal=input_valid \
//!     --output_valid_signal=output_valid
//! $ cargo run -- \
//!     dslx2sv-types ../xlsynth-codegen/tests/structure_zoo.x \
//!     --sv_enum_case_naming_policy=unqualified
//! ```

mod aig2ir;
mod aig2ugv;
mod aig_equiv;
mod aig_eval;
mod aig_ir_equiv;
mod aig_stats;
mod aig_tech_map;
mod aig_toggle_hotspots;
mod blif2g8r;
mod block2fn;
mod block2sv;
mod bx;
mod common;
mod dslx2ir;
mod dslx2pipeline;
mod dslx2pipeline_eco;
mod dslx2sv_types;
mod dslx_equiv;
mod dslx_fn_eval;
mod dslx_fn_prove_assertions;
mod dslx_g8r_stats;
mod dslx_list_fns;
mod dslx_show;
mod dslx_specialize;
mod dslx_stitch_g8r_pipeline;
mod dslx_stitch_pipeline;
mod flag_defaults;
mod fn_eval;
mod fn_type_arg;
mod g8r2blif;
mod g8r2gv;
mod g8r2ir_block;
mod g8r2ir_fn;
mod g8r2ugv;
mod g8r_cli;
mod g8r_equiv;
mod g8r_eval;
mod g8r_ir_equiv;
mod g8r_lean;
mod g8r_optimize;
mod g8r_stitch_pipeline;
mod g8r_table;
mod gate_ir_equiv;
mod gv2block;
mod gv2ir;
mod gv_area;
mod gv_dump_cone;
mod gv_eval;
mod gv_instance_csv;
mod gv_proto;
mod gv_read_stats;
mod gv_resize;
mod gv_sta;
mod gv_stats;
mod ir2combo;
mod ir2delayinfo;
mod ir2gates;
mod ir2opt;
mod ir2pipeline;
mod ir_aig_sharing;
mod ir_annotate_ranges;
mod ir_block_eval;
mod ir_block_to_lean;
mod ir_bool_cones;
mod ir_diverse_samples;
mod ir_equiv;
mod ir_equiv_blocks;
mod ir_fn_autocov;
mod ir_fn_cone_extract;
mod ir_fn_eval;
mod ir_fn_generate_inputs;
mod ir_fn_mffcs;
mod ir_fn_node_count;
mod ir_fn_node_count_corpus;
mod ir_fn_rm_asserts;
mod ir_fn_structural_hash;
mod ir_fn_to_block;
mod ir_fn_to_dslx;
mod ir_fn_to_json;
mod ir_fn_to_lean;
mod ir_fn_to_z3_smtlib;
mod ir_ged;
mod ir_hoist;
mod ir_inline;
mod ir_localized_eco;
mod ir_mcmc_minimize;
mod ir_mcmc_opt;
mod ir_op_histo;
mod ir_prove_operand_gate;
mod ir_query;
mod ir_query_corpus;
mod ir_rewrite;
mod ir_round_trip;
mod ir_strip_pos_data;
mod ir_structural_similarity;
mod ir_toggle_hotspots;
mod lib2proto;
mod lib_query;
mod liberty_proto_info;
mod mapped_netlist_output;
mod netlist2aig;
mod proofs;
mod prove_enum_in_bound;
mod prove_quickcheck;
mod prover;
mod prover_config;
mod report_cli_error;
mod run_verilog_pipeline;
mod sequential_eval_io;
mod stitch_check_vectors;
mod stitch_equiv;
mod toolchain_config;
mod tools;

use crate::toolchain_config::ToolchainConfig;
use clap;
use clap::{Arg, ArgAction};
use once_cell::sync::Lazy;
use report_cli_error::report_cli_error_and_exit;
use serde::Deserialize;
use xlsynth_codegen::sv_bridge_builder::{SvEnumCaseNamingPolicy, SvStructFieldOrderingPolicy};
use xlsynth_g8r::aig::cut_db_rewrite::CutDbRewriteMode;
use xlsynth_prover::prover::types::AssertionSemantics;
use xlsynth_prover::prover::types::QuickCheckAssertionSemantics;

static DEFAULT_ADDER_MAPPING: Lazy<String> =
    Lazy::new(|| xlsynth_g8r::ir2gate_utils::AdderMapping::default().to_string());

/// Builds the shared tuning flags for commands that run aug-opt.
fn aug_opt_tuning_args() -> [Arg; 2] {
    [
        Arg::new("aug_opt_rounds")
            .long("aug-opt-rounds")
            .value_name("N")
            .action(ArgAction::Set)
            .value_parser(clap::value_parser!(usize))
            .default_value("1")
            .help("Number of augmented optimizer rounds (default: 1)"),
        Arg::new("aug_opt_fuse_priority_results")
            .long("aug-opt-fuse-priority-results")
            .value_name("BOOL")
            .action(ArgAction::Set)
            .value_parser(clap::value_parser!(bool))
            .default_value("true")
            .help("Fuse decoded priority results and scalar predicates within aug-opt (default: true)"),
    ]
}

/// Builds the shared solver-selection argument used by formal subcommands.
fn solver_arg(help: &'static str) -> Arg {
    solver_arg_with_toolchain(help, true)
}

fn solver_arg_with_toolchain(help: &'static str, allow_toolchain: bool) -> Arg {
    let mut choices = vec![
        #[cfg(feature = "has-easy-smt")]
        "z3-binary",
        #[cfg(feature = "has-easy-smt")]
        "bitwuzla-binary",
        #[cfg(feature = "has-easy-smt")]
        "boolector-binary",
        "bitwuzla",
        #[cfg(feature = "has-boolector")]
        "boolector",
    ];
    if allow_toolchain {
        choices.push("toolchain");
    }
    Arg::new("solver")
        .long("solver")
        .value_name("SOLVER")
        .help(help)
        .value_parser(clap::builder::PossibleValuesParser::new(choices))
        .default_value("bitwuzla")
        .action(ArgAction::Set)
}

#[derive(Deserialize)]
struct XlsynthToolchain {
    toolchain: ToolchainConfig,
}

/// Loads an explicit toolchain or the optional default file in the working
/// directory.
fn read_toolchain_config(explicit_path: Option<&str>) -> Result<Option<ToolchainConfig>, String> {
    let path = explicit_path.unwrap_or("xlsynth-toolchain.toml");
    let source = match std::fs::read_to_string(path) {
        Ok(source) => source,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound && explicit_path.is_none() => {
            return Ok(None);
        }
        Err(error) => return Err(format!("failed to read toolchain config {path}: {error}")),
    };
    let config: XlsynthToolchain = toml::from_str(&source)
        .map_err(|error| format!("invalid toolchain config {path}: {error}"))?;
    Ok(Some(config.toolchain))
}

trait AppExt {
    fn add_delay_model_arg(self) -> Self;
    fn add_pipeline_args(self) -> Self;
    fn add_dslx_input_args(self, include_top: bool) -> Self;
    fn add_stitch_input_args(self, output_name_flag: &'static str) -> Self;
    fn add_codegen_args(self) -> Self;
    fn add_bool_arg(self, long: &'static str, help: &'static str) -> Self;
    fn add_ir_top_arg(self, required: bool) -> Self;
    fn add_g8r_lowering_flags(self) -> Self;
    fn add_g8r_optimization_flags(self) -> Self;
}

// TODO: Change flags from using strings to using clap::ValueEnum.
impl AppExt for clap::Command {
    fn add_delay_model_arg(self) -> Self {
        (self as clap::Command).arg(
            Arg::new("DELAY_MODEL")
                .long("delay_model")
                .value_name("DELAY_MODEL")
                .help("The delay model to use")
                .required(true)
                .action(ArgAction::Set),
        )
    }

    fn add_dslx_input_args(self, include_top: bool) -> Self {
        let mut command = (self as clap::Command).arg(
            Arg::new("dslx_input_file")
                .long("dslx_input_file")
                .value_name("DSLX_INPUT_FILE")
                .help("The input DSLX file")
                .required(true)
                .action(ArgAction::Set),
        );
        if include_top {
            command = command.arg(
                Arg::new("dslx_top")
                    .long("dslx_top")
                    .value_name("DSLX_TOP")
                    .help("The top-level entry point")
                    .required(true),
            )
        }
        command = command
            .arg(
                Arg::new("dslx_path")
                    .long("dslx_path")
                    .value_name("DSLX_PATH_SEMI_SEPARATED")
                    .help("Semi-separated paths for DSLX")
                    .action(ArgAction::Set),
            )
            .arg(
                Arg::new("dslx_stdlib_path")
                    .long("dslx_stdlib_path")
                    .value_name("DSLX_STDLIB_PATH")
                    .help("Path to the DSLX standard library")
                    .action(ArgAction::Set),
            );
        command.add_bool_arg("warnings_as_errors", "Treat warnings as errors")
    }

    /// Accepts either a complete stitch specification or the legacy source and
    /// boundary flags.
    fn add_stitch_input_args(self, output_name_flag: &'static str) -> Self {
        self.add_dslx_input_args(false)
            .mut_arg("dslx_input_file", |arg| {
                arg.required(false).required_unless_present("spec")
            })
            .arg(
                Arg::new("spec")
                    .long("spec")
                    .value_name("PATH")
                    .help("TOML stitch specification with paths relative to the specification file")
                    .conflicts_with_all([
                        "dslx_input_file",
                        "dslx_top",
                        "stages",
                        output_name_flag,
                        "dslx_path",
                        "dslx_stdlib_path",
                        "input_valid_signal",
                        "output_valid_signal",
                        "reset",
                        "reset_active_low",
                        "flop_inputs",
                        "flop_outputs",
                    ]),
            )
            .arg(
                Arg::new("dslx_top")
                    .long("dslx_top")
                    .value_name("DSLX_TOP")
                    .help("Pipeline prefix for implicit <top>_cycleN discovery")
                    .conflicts_with("stages")
                    .required_unless_present_any(["stages", "spec"]),
            )
            .arg(
                Arg::new("stages")
                    .long("stages")
                    .value_name("CSV")
                    .help("Comma-separated explicit stage names in pipeline order"),
            )
            .arg(
                Arg::new(output_name_flag)
                    .long(output_name_flag)
                    .value_name("NAME")
                    .help("Pipeline name; required with --stages, defaults to --dslx_top"),
            )
            .arg(
                Arg::new("input_valid_signal")
                    .long("input_valid_signal")
                    .value_name("NAME")
                    .help("Load enable signal for pipeline registers"),
            )
            .arg(
                Arg::new("output_valid_signal")
                    .long("output_valid_signal")
                    .value_name("NAME")
                    .help("Output port holding the pipelined valid signal"),
            )
            .arg(
                Arg::new("reset")
                    .long("reset")
                    .value_name("NAME")
                    .help("Synchronous reset signal for valid pipeline registers"),
            )
            .add_bool_arg("reset_active_low", "Reset is active low")
            .add_bool_arg(
                "flop_inputs",
                "Whether to insert input pipeline flops (default true)",
            )
            .add_bool_arg(
                "flop_outputs",
                "Whether to insert output pipeline flops (default true)",
            )
    }

    fn add_pipeline_args(self) -> Self {
        (self as clap::Command)
            .arg(
                Arg::new("pipeline_stages")
                    .long("pipeline_stages")
                    .value_name("PIPELINE_STAGES")
                    .help("Number of pipeline stages")
                    .action(ArgAction::Set),
            )
            .arg(
                Arg::new("clock_period_ps")
                    .long("clock_period_ps")
                    .value_name("CLOCK_PERIOD_PS")
                    .help("Clock period in picoseconds")
                    .action(ArgAction::Set),
            )
    }

    /// Adds a boolean argument to the command -- the helper ensures we have a
    /// uniform uniform style/handling for boolean arguments.
    fn add_bool_arg(self, long: &'static str, help: &'static str) -> Self {
        (self as clap::Command).arg(
            Arg::new(long)
                .long(long)
                .value_name("BOOL")
                .action(ArgAction::Set)
                .value_parser(["true", "false"])
                .num_args(1)
                .help(help),
        )
    }

    fn add_codegen_args(self) -> Self {
        let result = (self as clap::Command)
            .arg(
                Arg::new("module_name")
                    .long("module_name")
                    .value_name("MODULE_NAME")
                    .help("Name of the generated module"),
            )
            .arg(
                Arg::new("input_valid_signal")
                    .long("input_valid_signal")
                    .value_name("INPUT_VALID_SIGNAL")
                    .help("Load enable signal for pipeline registers"),
            )
            .arg(
                Arg::new("output_valid_signal")
                    .long("output_valid_signal")
                    .value_name("OUTPUT_VALID_SIGNAL")
                    .help("Output port holding pipelined valid signal"),
            );
        result
            .add_bool_arg(
                "flop_inputs",
                "Whether to flop input ports (vs leaving combinational delay into the I/Os)",
            )
            .add_bool_arg(
                "flop_outputs",
                "Whether to flop output ports (vs leaving combinational delay into the I/Os)",
            )
            .add_bool_arg("add_idle_output", "Add an idle output port")
            .add_bool_arg(
                "add_invariant_assertions",
                "Add assertions for invariants in generated code",
            )
            .add_bool_arg("array_index_bounds_checking", "Array index bounds checking")
            .add_bool_arg("separate_lines", "Separate lines in generated code")
            .add_bool_arg(
                "use_system_verilog",
                "Whether to emit System Verilog instead of Verilog",
            )
            .arg(
                Arg::new("reset")
                    .long("reset")
                    .value_name("RESET")
                    .help("Reset signal name"),
            )
            .add_bool_arg("reset_asynchronous", "Reset is asynchronous")
            .add_bool_arg("reset_active_low", "Reset is active low")
            .add_bool_arg(
                "reset_data_path",
                "Reset datapath registers as well as valid signals",
            )
            .arg(
                Arg::new("output_schedule_path")
                    .long("output_schedule_path")
                    .value_name("OUTPUT_SCHEDULE_PATH")
                    .help("Write schedule proto text to this path"),
            )
            .arg(
                Arg::new("output_verilog_line_map_path")
                    .long("output_verilog_line_map_path")
                    .value_name("OUTPUT_VERILOG_LINE_MAP_PATH")
                    .help("Write Verilog line map textproto to this path"),
            )
            .arg(
                Arg::new("output_block_ir_path")
                    .long("output_block_ir_path")
                    .value_name("OUTPUT_BLOCK_IR_PATH")
                    .help("Write block IR text to this path"),
            )
            .arg(
                Arg::new("output_residual_data_path")
                    .long("output_residual_data_path")
                    .value_name("OUTPUT_RESIDUAL_DATA_PATH")
                    .help("Write residual data to this path"),
            )
            .arg(
                Arg::new("reference_residual_data_path")
                    .long("reference_residual_data_path")
                    .value_name("REFERENCE_RESIDUAL_DATA_PATH")
                    .help("Path to reference residual data for comparison"),
            )
    }

    fn add_ir_top_arg(self, required: bool) -> Self {
        (self as clap::Command).arg(
            Arg::new("ir_top")
                .long("top")
                .value_name("TOP")
                .help("The top-level entry point to use for the IR")
                .required(required)
                .action(ArgAction::Set),
        )
    }

    fn add_g8r_optimization_flags(self) -> Self {
        (self as clap::Command)
            .add_bool_arg("fraig", "Run fraig optimization")
            .add_bool_arg(
                "reassociation",
                "Reassociate single-fanout AND supergates into balanced trees",
            )
            .arg(
                clap::Arg::new("max_fraig_sim_samples")
                    .long("max-fraig-sim-samples")
                    .alias("fraig-sim-samples")
                    .default_value("8192")
                    .value_name("N")
                    .help("Maximum number of random simulation samples to use for FRAIG candidate discovery")
                    .action(clap::ArgAction::Set),
            )
            .arg(
                clap::Arg::new("gate_formal_backend")
                    .long("gate-formal-backend")
                    .value_name("BACKEND")
                    .help("Formal backend for gate-level proof steps; FRAIG requires cadical (default: cadical)")
                    .value_parser(["cadical", "z3", "ir"])
                    .default_value("cadical")
                    .action(clap::ArgAction::Set),
            )
            .arg(
                clap::Arg::new("cadical_terminate_limit")
                    .long("cadical-terminate-limit")
                    .value_name("N")
                    .help(
                        "CaDiCaL internal termination-check budget per solve; 0 disables it (default: 1000)",
                    )
                    .default_value("1000")
                    .action(clap::ArgAction::Set),
            )
            .add_bool_arg("cut-db-rewrite", "Run cut-db rewrite optimization")
            .add_bool_arg(
                "cut-db-enable-large-cone-rewrite",
                "Run large-cone cut-db rewrite phases after the 4-input cut-db phases",
            )
            .add_bool_arg(
                "cut-db-enable-large-cone-bottom-up-rewrite",
                "Run bottom-up area recovery after top-down large-cone rewriting (default: true)",
            )
            .arg(
                clap::Arg::new("cut_db_rewrite_mode")
                    .long("cut-db-rewrite-mode")
                    .value_name("MODE")
                    .help(
                        "Cut-db rewrite mode: delay, balanced, or area (default delay)",
                    )
                    .default_value(CutDbRewriteMode::DEFAULT_CLI_VALUE)
                    .value_parser(clap::builder::PossibleValuesParser::new(
                        CutDbRewriteMode::CLI_VALUES,
                    ))
                    .action(clap::ArgAction::Set),
            )
    }

    fn add_g8r_lowering_flags(self) -> Self {
        (self as clap::Command)
            .add_bool_arg("fold", "Fold the gate representation")
            .add_bool_arg("hash", "Hash the gate representation")
            .add_bool_arg(
                "track-pir-node-ids",
                "Track and propagate PIR node provenance on AIG nodes",
            )
            .add_bool_arg(
                "enable-rewrite-carry-out",
                "Enable carry-out rewrite in prep_for_gatify (introduces ext_carry_out)",
            )
            .add_bool_arg(
                "enable-rewrite-prio-encode",
                "Enable prio-encode / CLZ rewrites in prep_for_gatify (introduces ext_prio_encode / ext_clz)",
            )
            .add_bool_arg(
                "enable-rewrite-nary-add",
                "Enable nary-add rewrites in prep_for_gatify (recovers gated inc/dec helpers and grows ext_nary_add to a fixed point)",
            )
            .add_bool_arg(
                "enable-rewrite-mask-low",
                "Enable mask-low rewrite in prep_for_gatify (introduces ext_mask_low)",
            )
            .add_bool_arg(
                "enable-rewrite-normalize-left",
                "Enable left-normalize rewrite in prep_for_gatify (introduces ext_normalize_left)",
            )
            .add_bool_arg(
                "enable-formal-array-alias-analysis",
                "Use Bitwuzla to prove and simplify array reads through update chains before gatification",
            )
            .add_bool_arg(
                "unsafe-gatify-gate-operation",
                "Opt into lowering XLS gate operations by masking the value with the predicate",
            )
            .arg(
                clap::Arg::new("adder_mapping")
                    .long("adder-mapping")
                    .value_name("ADDER_MAPPING")
                    .help("The adder mapping strategy to use (default: brent-kung).")
                    .value_parser(["ripple-carry", "brent-kung", "kogge-stone"])
                    .default_value(DEFAULT_ADDER_MAPPING.as_str())
                    .action(clap::ArgAction::Set),
            )
            .arg(
                clap::Arg::new("mul_adder_mapping")
                    .long("mul-adder-mapping")
                    .value_name("ADDER_MAPPING")
                    .help(
                        "Optional override for the adder mapping strategy used inside multipliers. If not set, inherits --adder-mapping.",
                    )
                    .value_parser(["ripple-carry", "brent-kung", "kogge-stone"])
                    .action(clap::ArgAction::Set),
            )
            .add_g8r_optimization_flags()
            .add_bool_arg(
                "compute_graph_logical_effort",
                "Compute the graph logical effort worst case delay",
            )
            .arg(
                clap::Arg::new("graph_logical_effort_beta1")
                    .long("graph-logical-effort-beta1")
                    .value_name("BETA1")
                    .help("Beta1 value for graph logical effort computation (default 1.0)")
                    .default_value("1.0")
                    .action(clap::ArgAction::Set),
            )
            .arg(
                clap::Arg::new("graph_logical_effort_beta2")
                    .long("graph-logical-effort-beta2")
                    .value_name("BETA2")
                    .help("Beta2 value for graph logical effort computation (default 0.0)")
                    .default_value("0.0")
                    .action(clap::ArgAction::Set),
            )
            .arg(
                Arg::new("toggle_sample_count")
                    .long("toggle-sample-count")
                    .value_name("N")
                    .help("If > 0, generate N random input samples and print toggle stats.")
                    .default_value("0")
                    .action(ArgAction::Set),
            )
            .arg(
                Arg::new("toggle_sample_seed")
                    .long("toggle-seed")
                    .value_name("SEED")
                    .help("Seed for random toggle stimulus (default 0)")
                    .default_value("0")
                    .action(ArgAction::Set),
            )
    }
}

/// Parse the driver's global and command-specific options and dispatch to the
/// selected handler.
fn main() {
    let _ = env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("error"))
        .format_timestamp(None)
        .try_init();

    log::info!(
        "xlsynth-driver starting; version: {}",
        env!("CARGO_PKG_VERSION")
    );

    let cmd = clap::Command::new("xlsynth-driver")
        .version(env!("CARGO_PKG_VERSION"))
        .about("Command line driver for XLS/xlsynth capabilities")
        .arg(
            Arg::new("toolchain")
                .long("toolchain")
                .global(true)
                .value_name("TOOLCHAIN")
                .help("Path to a xlsynth-toolchain.toml file")
                .action(ArgAction::Set),
        )
        .subcommand(clap::Command::new("version").about("Prints the version of the driver"))
        .subcommand(
            clap::Command::new("ir-diverse-samples")
                .about("Selects a diverse subset of IR samples from a corpus directory")
                .arg(
                    clap::Arg::new("corpus_dir")
                        .value_name("CORPUS_DIR")
                        .help("Root directory to search recursively for .ir files")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("signature_depth")
                        .long("signature-depth")
                        .value_name("N")
                        .help("Depth for structural signature hashing (default 2)")
                        .required(false)
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("make_symlink_dir")
                        .long("make-symlink-dir")
                        .value_name("DIR")
                        .help(
                            "If set, create DIR (must be empty if it exists) and populate it with symlinks to each selected sample",
                        )
                        .required(false)
                        .action(ArgAction::Set),
                )
                .add_bool_arg(
                    "log-skipped",
                    "Log skipped samples (read/parse/lower failures) to stderr via the logger",
                )
                .add_bool_arg(
                    "explain-new-hashes",
                    "Print the PIR node signatures that introduced new hashes for each selected sample",
                ),
        )
        .subcommand(
            clap::Command::new("dslx2pipeline")
                .args(common::ir_output_args())
                .about("Converts DSLX to SystemVerilog")
                .arg(
                    clap::Arg::new("output_unopt_ir")
                        .long("output_unopt_ir")
                        .value_name("PATH")
                        .help("Path to write the unoptimized IR (package) output")
                        .required(false)
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("output_opt_ir")
                        .long("output_opt_ir")
                        .value_name("PATH")
                        .help("Path to write the optimized IR (package) output")
                        .required(false)
                        .action(ArgAction::Set),
                )
                .add_delay_model_arg()
                .add_dslx_input_args(true)
                .add_pipeline_args()
                .add_codegen_args()
                .add_bool_arg(
                    "allow_extern_verilog",
                    "Allow codegen IR containing Verilog FFI declarations emitted from DSLX extern_verilog",
                )
                .add_bool_arg("keep_temps", "Keep temporary files"),
        )
        .subcommand(
            clap::Command::new("dslx-stitch-pipeline")
                .args(common::ir_output_args())
                .about("Stitches DSLX pipeline stages")
                .add_stitch_input_args("output_module_name")
                .arg(
                    Arg::new("output-format")
                        .long("output-format")
                        .value_name("FORMAT")
                        .value_parser(["rtl", "block-ir"])
                        .default_value("rtl")
                        .help("Emit stitched RTL or an XLS IR package with a top pipeline block"),
                )
                .arg(
                    Arg::new("gate_format")
                        .long("gate_format")
                        .value_name("TEMPLATE")
                        .help("Verilog template for gate! operations; overrides toolchain.codegen.gate_format"),
                )
                .add_bool_arg(
                    "use_system_verilog",
                    "Whether to emit SystemVerilog (default true; set to false for plain Verilog)",
                )
                .arg(
                    Arg::new("validate_no_constant_flops")
                        .long("validate-no-constant-flops")
                        .help("Prove every registered stage-output bit can vary over pipeline inputs; fail on constant bits (default false)")
                        .num_args(0..=1)
                        .require_equals(true)
                        .default_value("false")
                        .default_missing_value("true")
                        .value_parser(clap::value_parser!(bool))
                        .action(ArgAction::Set),
                )
                .add_bool_arg(
                    "array_index_bounds_checking",
                    "Whether to emit array index bounds checking",
                ),
        )
        .subcommand(
            clap::Command::new("dslx-stitch-g8r-pipeline")
                .about("Stitches DSLX pipeline stages into a native sequential .g8r design")
                .add_stitch_input_args("output_design_name")
                .arg(
                    Arg::new("clock_name").long("clock_name").value_name("NAME")
                        .help("Clock port name for inserted registers (default clk)")
                        .conflicts_with("spec"),
                )
                .add_g8r_lowering_flags()
                .arg(
                    Arg::new("bin_out")
                        .long("bin-out")
                        .value_name("PATH")
                        .help("Path to write the .g8rbin file")
                        .action(ArgAction::Set),
                ),
        )
        .subcommand(stitch_check_vectors::command())
        .subcommand(stitch_equiv::command())
        .subcommand(
            clap::Command::new("g8r-stitch-pipeline")
                .about("Stitches combinational .g8r stages into a native sequential .g8r design")
                .arg(
                    Arg::new("g8r_input_files")
                        .value_name("G8R_INPUT_FILE")
                        .help("Ordered combinational .g8r or .g8rbin pipeline stage file(s)")
                        .required(true)
                        .num_args(1..),
                )
                .arg(
                    Arg::new("output_design_name")
                        .long("output_design_name")
                        .value_name("NAME")
                        .help("Sequential g8r design name")
                        .required(true),
                )
                .arg(
                    Arg::new("clock_name")
                        .long("clock_name")
                        .value_name("NAME")
                        .help("Clock port name for inserted registers (default clk)")
                        .action(ArgAction::Set),
                )
                .add_bool_arg(
                    "flop_inputs",
                    "Whether to insert input pipeline flops (default true)",
                )
                .add_bool_arg(
                    "flop_outputs",
                    "Whether to insert output pipeline flops (default true)",
                )
                .arg(
                    Arg::new("input_valid_signal")
                        .long("input_valid_signal")
                        .value_name("INPUT_VALID_SIGNAL")
                        .help("Load enable signal for pipeline registers"),
                )
                .arg(
                    Arg::new("output_valid_signal")
                        .long("output_valid_signal")
                        .value_name("OUTPUT_VALID_SIGNAL")
                        .help("Output port holding pipelined valid signal"),
                )
                .arg(
                    Arg::new("reset")
                        .long("reset")
                        .value_name("RESET")
                        .help("Synchronous reset signal for valid pipeline registers"),
                )
                .add_bool_arg("reset_active_low", "Reset is active low")
                .arg(
                    Arg::new("bin_out")
                        .long("bin-out")
                        .value_name("PATH")
                        .help("Path to write the .g8rbin file")
                        .action(ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("dslx-fn-eval")
                .about("Evaluates a DSLX function for each tuple in an .irvals file; prints one output per line")
                .add_dslx_input_args(true)
                .arg(
                    clap::Arg::new("input_ir_path")
                        .long("input_ir_path")
                        .value_name("PATH")
                        .help("Path to an .irvals file with one positional tuple or named argument set per line")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("eval_mode")
                        .long("eval_mode")
                        .value_name("MODE")
                        .help("Evaluation backend: interp|jit|pir-interp (default interp)")
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("pir_dump_node_values")
                        .long("pir_dump_node_values")
                        .help(
                            "When using --eval_mode=pir-interp, dump all intermediate PIR node values to stdout",
                        )
                        .action(ArgAction::SetTrue),
                ),
        )
        .subcommand(
            clap::Command::new("dslx-fn-prove-assertions")
                .about("Prove that assertions reachable from a DSLX function cannot fail")
                .add_dslx_input_args(true)
                .arg(solver_arg("Select solver backend"))
                .arg(
                    clap::Arg::new("assert_label_filter")
                        .long("assert-label-filter")
                        .value_name("REGEX")
                        .help("Include only assertions whose label matches this regex (use `|` to combine labels)")
                        .action(clap::ArgAction::Set),
                )
                .add_bool_arg(
                    "assume-enum-in-bound",
                    "Constrain enum-typed top parameters to declared enum values (default true)",
                )
                .arg(
                    clap::Arg::new("uf")
                        .long("uf")
                        .value_name("func_name:uf_name")
                        .help("Treat DSLX function as uninterpreted: format <func_name>:<uf_name> (repeatable). Assertions inside mapped functions are ignored.")
                        .action(clap::ArgAction::Append),
                )
                .arg(
                    clap::Arg::new("output_json")
                        .long("output_json")
                        .value_name("PATH")
                        .help("Write the JSON result to PATH")
                        .action(clap::ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("dslx2ir")
                .args(common::ir_output_args())
                .about("Converts DSLX to IR")
                .add_dslx_input_args(false)
                .arg(
                    Arg::new("dslx_top")
                        .long("dslx_top")
                        .value_name("DSLX_TOP")
                        .help("The top-level entry point")
                        .required_if_eq("opt", "true"),
                )
                .arg(
                    Arg::new("opt")
                        .long("opt")
                        .value_name("BOOL")
                        .action(ArgAction::Set)
                        .value_parser(["true", "false"])
                        .num_args(1)
                        .help("Optimize the IR we emit as well")
                )
                .arg(
                    Arg::new("aug_opt")
                        .long("aug-opt")
                        .value_name("BOOL")
                        .action(ArgAction::Set)
                        .value_parser(["true", "false"])
                        .num_args(1)
                        .help("Use augmented optimizer sandwich when --opt=true (default: false)"),
                )
                .args(aug_opt_tuning_args())
                .add_bool_arg(
                    "convert_tests",
                    "Convert test procs/functions to IR",
                )
        )
        .subcommand(bx::export_bx_stdlib_command())
        .subcommand(bx::bx2ir_command())
        .subcommand(bx::bx_to_lean_command())
        .subcommand(bx::extern_to_lean_command())
        .subcommand(bx::verify_ir_command())
        .subcommand(bx::bx2gv_command())
        .subcommand(bx::bx_test_command())
        .subcommand(bx::bx_prove_quickcheck_command())
        .subcommand(bx::bx_prove_validity_command())
        .subcommand(bx::bx_analyze_resets_command())
        .subcommand(bx::bx_prove_invariant_command())
        // dslx2sv-types converts all the definitions in the .x file to SV types
        .subcommand(
            clap::Command::new("dslx-show")
                .about("Resolve and print a DSLX symbol definition (enums/structs/type aliases/constants/functions/quickchecks)")
                .arg(
                    clap::Arg::new("dslx_input_file")
                        .long("dslx_input_file")
                        .value_name("DSLX_INPUT_FILE")
                        .help("Optional input DSLX file - if omitted, symbol must be qualified like 'path.with.dots::Name'")
                        .required(false)
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("dslx_path")
                        .long("dslx_path")
                        .value_name("DSLX_PATH_SEMI_SEPARATED")
                        .help("Semi-separated paths for DSLX lookup (used for imported/library symbols)")
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("dslx_stdlib_path")
                        .long("dslx_stdlib_path")
                        .value_name("DSLX_STDLIB_PATH")
                        .help("Path to the DSLX standard library")
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("symbol")
                        .value_name("SYMBOL")
                        .help("Symbol to show; supports dotted module path + member like 'foo.bar.baz::Name', or just 'Name' with --dslx_input_file")
                        .required(true)
                        .index(1)
                        .action(ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("dslx-list-fns")
                .about("Lists DSLX functions with parametric/concrete metadata in structured form")
                .arg(
                    clap::Arg::new("dslx_input_file")
                        .long("dslx_input_file")
                        .value_name("DSLX_INPUT_FILE")
                        .help("Input DSLX file to inspect")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("dslx_path")
                        .long("dslx_path")
                        .value_name("DSLX_PATH_SEMI_SEPARATED")
                        .help("Semi-separated paths for DSLX lookup")
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("dslx_stdlib_path")
                        .long("dslx_stdlib_path")
                        .value_name("DSLX_STDLIB_PATH")
                        .help("Path to the DSLX standard library")
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("format")
                        .long("format")
                        .value_name("FORMAT")
                        .help("Output format: jsonl (default) or json")
                        .value_parser(["jsonl", "json"])
                        .default_value("jsonl")
                        .action(ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("dslx-specialize")
                .about(
                    "Specialize parametric DSLX functions reachable from a top function within the current module",
                )
                .add_dslx_input_args(true),
        )
        .subcommand(
            clap::Command::new("dslx2sv-types")
                .about("Converts DSLX type definitions to SystemVerilog")
                .add_dslx_input_args(false)
                // Intentionally no default: callers must opt into a naming
                // policy so generated SV enum symbol spelling is explicit.
                .arg(
                    Arg::new("sv_enum_case_naming_policy")
                        .long("sv_enum_case_naming_policy")
                        .value_name("POLICY")
                        .help(
                            "Enum case naming policy for generated SystemVerilog enum members",
                        )
                        .required(true)
                        .action(ArgAction::Set)
                        .value_parser(clap::builder::EnumValueParser::<
                            SvEnumCaseNamingPolicy,
                        >::new()),
                )
                .arg(
                    Arg::new("sv_struct_field_ordering")
                        .long("sv_struct_field_ordering")
                        .value_name("POLICY")
                        .help(
                            "Packed-struct layout policy for generated SystemVerilog packed structs; member order controls the packed bit layout",
                        )
                        .default_value("as_declared")
                        .action(ArgAction::Set)
                        .value_parser(clap::builder::EnumValueParser::<
                            SvStructFieldOrderingPolicy,
                        >::new()),
                ),
        )
        .subcommand(
            clap::Command::new("dslx-g8r-stats")
                .about("Emit gate-level summary stats for a DSLX entry point")
                .add_dslx_input_args(true)
                .add_g8r_lowering_flags(),
        )
        // ir2opt subcommand requires a top symbol
        .subcommand(
            clap::Command::new("ir-inline")
                .args(common::ir_output_args())
                .about("Converts IR to call-inlined IR")
                .arg(
                    Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .arg(
                    Arg::new("ir_top")
                        .long("top")
                        .value_name("TOP")
                        .help("The top-level entry point; defaults to the package top function when present, or the only function when unique, and is otherwise required")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("unroll")
                        .long("unroll")
                        .value_name("BOOL")
                        .action(ArgAction::Set)
                        .value_parser(["true", "false"])
                        .num_args(1)
                        .default_value("true")
                        .help("Also unroll counted_for nodes while inlining (default: true)"),
                ),
        )
        .subcommand(
            clap::Command::new("ir2opt")
                .args(common::ir_output_args())
                .about("Converts IR to optimized IR")
                .arg(
                    Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                // Top is given as a (non-positional) flag for symmetry but it is required.
                .arg(
                    Arg::new("ir_top")
                        .long("top")
                        .value_name("TOP")
                        .help("The top-level entry point")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("aug_opt")
                        .long("aug-opt")
                        .value_name("BOOL")
                        .action(ArgAction::Set)
                        .value_parser(["true", "false"])
                        .num_args(1)
                        .help("Enable the augmented optimizer sandwich (default: false)"),
                )
                .args(aug_opt_tuning_args())
                .arg(
                    Arg::new("aug_opt_recover_split_adders")
                        .long("aug-opt-recover-split-adders")
                        .value_name("BOOL")
                        .action(ArgAction::Set)
                        .value_parser(clap::value_parser!(bool))
                        .num_args(1)
                        .help("Recover split additions within aug-opt (default: true)"),
                ),
        )
        .subcommand(
            xlsynth_mcmc_pir::driver_cli::add_pir_mcmc_args(
                clap::Command::new("ir-mcmc-opt")
                    .args(common::ir_output_args())
                    .about("Optimizes PIR IR with MCMC and emits best artifacts"),
            )
            .arg(
                clap::Arg::new("verify_origin_alignment")
                    .long("verify-origin-alignment")
                    .help("Verify origin g8r metrics against the external ir2g8r -> postprocess -> aig-stats flow")
                    .action(clap::ArgAction::SetTrue),
            ),
        )
        .subcommand(
            xlsynth_mcmc_pir::driver_cli::add_pir_mcmc_minimize_args(
                clap::Command::new("ir-mcmc-minimize")
                    .args(common::ir_output_args())
                    .about("Minimizes a stored PIR MCMC winning lineage to an earlier prefix"),
            ),
        )
        // ir2pipeline subcommand
        // requires a delay model flag
        // takes either a --clock_period_ps or pipeline_stages flag
        .subcommand(
            clap::Command::new("ir2pipeline")
                .args(common::ir_output_args())
                .about("Converts IR to a pipeline")
                .arg(
                    Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .add_delay_model_arg()
                .add_ir_top_arg(false)
                .add_codegen_args()
                .add_pipeline_args()
                .add_bool_arg("opt", "Optimize the IR before scheduling pipeline")
                .add_bool_arg(
                    "allow_extern_verilog",
                    "Allow codegen IR containing Verilog FFI declarations emitted from DSLX extern_verilog",
                )
                .arg(
                    Arg::new("aug_opt")
                        .long("aug-opt")
                        .value_name("BOOL")
                        .action(ArgAction::Set)
                        .value_parser(["true", "false"])
                        .num_args(1)
                        .help("Use augmented optimizer sandwich when --opt=true (default: false)"),
                )
                .args(aug_opt_tuning_args())
                .add_bool_arg("keep_temps", "Keep temporary files"),
        )
        .subcommand(
            clap::Command::new("ir2combo")
                .args(common::ir_output_args())
                .about("Converts IR to combinational SystemVerilog")
                .arg(
                    Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .add_delay_model_arg()
                .add_ir_top_arg(false)
                .add_codegen_args()
                .add_bool_arg("opt", "Optimize the IR before codegen")
                .add_bool_arg(
                    "allow_extern_verilog",
                    "Allow codegen IR containing Verilog FFI declarations emitted from DSLX extern_verilog",
                )
                .arg(
                    Arg::new("aug_opt")
                        .long("aug-opt")
                        .value_name("BOOL")
                        .action(ArgAction::Set)
                        .value_parser(["true", "false"])
                        .num_args(1)
                        .help("Use augmented optimizer sandwich when --opt=true (default: false)"),
                )
                .args(aug_opt_tuning_args())
                .add_bool_arg("keep_temps", "Keep temporary files"),
        )
        .subcommand(
            clap::Command::new("ir-fn-to-block")
                .args(common::ir_output_args())
                .about("Converts an IR function to Block IR (requires external toolchain)")
                .arg(
                    clap::Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .add_ir_top_arg(true),
        )
        .subcommand(
            clap::Command::new("ir-fn-to-dslx")
                .about("Converts an IR function to DSLX function text")
                .arg(
                    clap::Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .add_ir_top_arg(true)
                .arg(
                    Arg::new("verify_roundtrip")
                        .long("verify-roundtrip")
                        .value_name("BOOL")
                        .action(ArgAction::Set)
                        .value_parser(["true", "false"])
                        .num_args(1)
                        .help(
                            "Convert emitted DSLX back to IR and prove equivalence against input IR",
                        ),
                ),
        )
        .subcommand(
            clap::Command::new("ir2delayinfo")
                .about("Converts IR entry point to delay info output")
                .add_delay_model_arg()
                .arg(
                    Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .arg(
                    Arg::new("ir_top")
                        .help("The top-level entry point")
                        .required(true)
                        .index(2),
                ),
        )
        .subcommand(
            clap::Command::new("ir-equiv")
                .about("Checks if two IRs are equivalent")
                .arg(
                    Arg::new("lhs_ir_file")
                        .help("The left-hand side IR file")
                        .required(true)
                        .index(1),
                )
                .arg(
                    Arg::new("rhs_ir_file")
                        .help("The right-hand side IR file")
                        .required(true)
                        .index(2),
                )
                .add_ir_top_arg(false)
                .arg(
                    Arg::new("lhs_ir_top")
                        .long("lhs_ir_top")
                        .help("The top-level entry point for the left-hand side IR"),
                )
                .arg(
                    Arg::new("rhs_ir_top")
                        .long("rhs_ir_top")
                        .help("The top-level entry point for the right-hand side IR"),
                )
                .arg(solver_arg(
                    "Use the specified solver for equivalence checking",
                ))
                .add_bool_arg(
                    "flatten_aggregates",
                    "Flatten tuple and array types to bits for equivalence checking",
                )
                .arg(
                    Arg::new("drop_params")
                        .long("drop_params")
                        .help("Comma-separated list of parameter names to drop from both functions before equivalence checking")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("parallelism_strategy")
                        .long("parallelism-strategy")
                        .value_name("STRATEGY")
                        .help("Parallelism strategy")
                        .value_parser(["single-threaded", "output-bits", "input-bit-split"])
                        .default_value("single-threaded")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("assertion_semantics")
                        .long("assertion-semantics")
                        .value_name("SEMANTICS")
                        .help("Assertion semantics")
                        .value_parser(clap::value_parser!(AssertionSemantics))
                        .default_value("ignore")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("assert_label_filter")
                        .long("assert-label-filter")
                        .value_name("REGEX")
                        .help("Include only assertions whose label matches this regex (use `|` to combine labels)")
                        .action(ArgAction::Set),
                )
                .add_bool_arg(
                    "lhs_fixed_implicit_activation",
                    "Fix the implicit activation bit to true for the LHS IR, useful when only LHS or RHS has implicit token",
                )
                .add_bool_arg(
                    "rhs_fixed_implicit_activation",
                    "Fix the implicit activation bit to true for the RHS IR, useful when only LHS or RHS has implicit token",
                )
                .arg(
                    clap::Arg::new("output_json")
                        .long("output_json")
                        .value_name("PATH")
                        .help("Write the JSON result to PATH")
                        .action(clap::ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("ir-equiv-blocks")
                .about("Checks if two IR blocks are equivalent")
                .arg(
                    Arg::new("lhs_ir_file")
                        .help("The left-hand side IR block file")
                        .required(true)
                        .index(1),
                )
                .arg(
                    Arg::new("rhs_ir_file")
                        .help("The right-hand side IR block file")
                        .required(true)
                        .index(2),
                )
                .arg(
                    Arg::new("lhs_top")
                        .long("lhs_top")
                        .help("Top-level block name for the left-hand side IR"),
                )
                .arg(
                    Arg::new("rhs_top")
                        .long("rhs_top")
                        .help("Top-level block name for the right-hand side IR"),
                )
                .arg(
                    Arg::new("top")
                        .long("top")
                        .help("Top-level block name for both IRs"),
                )
                .arg(solver_arg(
                    "Use the specified solver for equivalence checking",
                ))
                .add_bool_arg(
                    "flatten_aggregates",
                    "Flatten tuple and array types to bits for equivalence checking",
                )
                .arg(
                    Arg::new("drop_params")
                        .long("drop_params")
                        .help("Comma-separated list of parameter names to drop from both functions before equivalence checking")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("parallelism_strategy")
                        .long("parallelism-strategy")
                        .value_name("STRATEGY")
                        .help("Parallelism strategy")
                        .value_parser(["single-threaded", "output-bits", "input-bit-split"])
                        .default_value("single-threaded")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("assertion_semantics")
                        .long("assertion-semantics")
                        .value_name("SEMANTICS")
                        .help("Assertion semantics")
                        .value_parser(clap::value_parser!(AssertionSemantics))
                        .default_value("ignore")
                        .action(ArgAction::Set),
                )
                .add_bool_arg(
                    "lhs_fixed_implicit_activation",
                    "Fix the implicit activation bit to true for the LHS IR, useful when only LHS or RHS has implicit token",
                )
                .add_bool_arg(
                    "rhs_fixed_implicit_activation",
                    "Fix the implicit activation bit to true for the RHS IR, useful when only LHS or RHS has implicit token",
                )
                .arg(
                    clap::Arg::new("output_json")
                        .long("output_json")
                        .value_name("PATH")
                        .help("Write the JSON result to PATH")
                        .action(clap::ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("ir-prove-operand-gate")
                .about("Proves a conditional operand clamp preserves a function's return")
                .arg(Arg::new("ir_input_file").required(true).index(1).help("Package-form XLS IR file"))
                .arg(Arg::new("top").long("top").value_name("FUNCTION").help("Function to prove (overrides the package top)"))
                .arg(Arg::new("when").long("when").required(true).value_name("NODE").help("Original one-bit predicate node"))
                .arg(Arg::new("consumer").long("consumer").value_name("NODE").help("Consumer node for a single site"))
                .arg(Arg::new("operand").long("operand").value_parser(clap::value_parser!(usize)).value_name("INDEX").help("Zero-based operand slot"))
                .arg(Arg::new("start").long("start").value_parser(clap::value_parser!(usize)).value_name("BIT").help("Least significant bit of the selected slice"))
                .arg(Arg::new("width").long("width").value_parser(clap::value_parser!(usize)).value_name("BITS").help("Number of bits selected; omit with --start for the entire operand"))
                .arg(Arg::new("clamp").long("clamp").value_name("VALUE").help("Unsigned constant placed in selected bits"))
                .arg(Arg::new("sites_json").long("sites-json").value_name("PATH").help("JSON array of sites to clamp simultaneously"))
                .arg(Arg::new("time_limit_ms").long("time-limit-ms").value_parser(clap::value_parser!(u64)).value_name("MS").help("Optional solver time limit per check"))
                .arg(Arg::new("format").long("format").value_parser(["text", "json"]).default_value("text").help("Result format")),
        )
        .subcommand(
            clap::Command::new("ir-toggle-hotspots")
                .about("Ranks IR word switching on ordered stimulus")
                .arg(Arg::new("ir_input_file").required(true).index(1).help("Package-form XLS IR file"))
                .arg(Arg::new("input_irvals").long("input-irvals").required(true).value_name("PATH").help("Ordered named or positional .irvals samples (at least two)"))
                .arg(Arg::new("top").long("top").value_name("FUNCTION").help("Select a function, overriding the package top"))
                .arg(Arg::new("limit").long("limit").value_parser(clap::value_parser!(usize)).default_value("20").help("Maximum ranked words"))
                .arg(Arg::new("format").long("format").value_parser(["text", "json"]).default_value("text").help("Result format")),
        )
        .subcommand(
            clap::Command::new("aig-toggle-hotspots")
                .about("Ranks AND2 switching in an existing combinational AIG artifact")
                .arg(Arg::new("aig_file").required(true).index(1).help("AIGER (.aag/.aig) or native (.g8r/.g8rbin) artifact"))
                .arg(Arg::new("input_irvals").long("input-irvals").required(true).value_name("PATH").help("Ordered named or positional .irvals samples (at least two)"))
                .arg(Arg::new("source_ir").long("source-ir").value_name("PATH").help("Exact IR used for lowering, for parameter types and source ID labels"))
                .arg(Arg::new("top").long("top").requires("source_ir").value_name("FUNCTION").help("Select a function from --source-ir, overriding its package top"))
                .arg(Arg::new("fn_type").long("fn-type").value_name("FN_TYPE").help("Regroup the AIG interface with this function type; must match --source-ir if both given"))
                .arg(Arg::new("limit").long("limit").value_parser(clap::value_parser!(usize)).default_value("20").help("Maximum ranked gates"))
                .arg(Arg::new("format").long("format").value_parser(["text", "json"]).default_value("text").help("Result format")),
        )
        .subcommand(
            clap::Command::new("ir-ged")
                .about("Tells the Graph Edit Distance between two IR functions")
                .arg(
                    Arg::new("lhs_ir_file")
                        .help("The left-hand side IR file")
                        .required(true)
                        .index(1),
                )
                .arg(
                    Arg::new("rhs_ir_file")
                        .help("The right-hand side IR file")
                        .required(true)
                        .index(2),
                )
                .arg(
                    Arg::new("lhs_ir_top")
                        .long("lhs_ir_top")
                        .help("The top-level entry point for the left-hand side IR"),
                )
                .arg(
                    Arg::new("rhs_ir_top")
                        .long("rhs_ir_top")
                        .help("The top-level entry point for the right-hand side IR"),
                )
                .add_bool_arg("json", "Output in JSON format"),
        )
        .subcommand(
            clap::Command::new("ir-query")
                .about("Matches an IR query expression against a top function")
                .arg(
                    Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .arg(
                    Arg::new("query")
                        .help("The IR query expression")
                        .required(true)
                        .index(2),
                )
                .add_bool_arg(
                    "check_query",
                    "Validate the query and exit without reading/parsing IR (useful for preflight before corpus scans)",
                )
                .add_bool_arg(
                    "show-file",
                    "Prefix each match with the input file path as '<path>: <match>'",
                )
                .add_bool_arg(
                    "show-ret",
                    "Prefix matches that are return values with 'ret' (true by default)",
                )
                .arg(
                    Arg::new("ir_top")
                        .long("top")
                        .help("Top-level function name (overrides package top)"),
                ),
        )
        .subcommand(
            clap::Command::new("ir-rewrite")
                .args(common::ir_output_args())
                .about("Rewrites all IR nodes matching a query expression in a function")
                .arg(
                    Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .arg(
                    Arg::new("match")
                        .help("The IR query expression to match")
                        .required(true)
                        .index(2),
                )
                .arg(
                    Arg::new("replacement")
                        .help("The rewrite template to substitute for matches")
                        .required(true)
                        .index(3),
                )
                .arg(
                    Arg::new("target")
                        .long("target")
                        .help("Exact rewrite target as NODE_ID or NODE_ID:OPERAND (zero-based operand slot)")
                        .value_name("NODE_ID[:OPERAND]"),
                )
                .arg(
                    Arg::new("ir_top")
                        .long("top")
                        .help("Function name to rewrite (overrides package top)"),
                )
                .arg(
                    Arg::new("must-match")
                        .long("must-match")
                        .help("Exit with an error if no matches are found")
                        .action(ArgAction::SetTrue),
                ),
        )
        .subcommand(
            clap::Command::new("ir-query-corpus")
                .about("Runs `ir-query` over every .ir file in a corpus directory (with fast prefiltering)")
                .arg(
                    Arg::new("corpus_dir")
                        .help("Root corpus directory to scan recursively for .ir files")
                        .required(true)
                        .index(1),
                )
                .arg(
                    Arg::new("query")
                        .help("The IR query expression")
                        .required(true)
                        .index(2),
                )
                .arg(
                    Arg::new("ir_top")
                        .long("top")
                        .help("Top-level function name (overrides package top)"),
                )
                .add_bool_arg(
                    "show-ret",
                    "Prefix matches that are return values with 'ret' (true by default)",
                )
                // Note: in corpus mode, showing the file is always enabled to disambiguate matches.
                .add_bool_arg(
                    "prefilter",
                    "Use a fast textual prefilter (based on operator names in the query) before parsing IR (true by default)",
                )
                .add_bool_arg(
                    "ignore-parse-errors",
                    "Skip files that fail PIR parse/validate instead of erroring out (true by default)",
                )
                .arg(
                    Arg::new("max-files")
                        .long("max-files")
                        .value_name("N")
                        .help("Stop after scanning N files (default: unlimited)")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("max-matches")
                        .long("max-matches")
                        .value_name("N")
                        .help("Stop after emitting N matches (default: unlimited)")
                        .action(ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("ir-op-histo")
                .about("Computes an operation histogram for one IR file")
                .arg(
                    Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .arg(
                    Arg::new("ir_top")
                        .long("top")
                        .help("Top-level function name (overrides package top)"),
                )
                .add_bool_arg(
                    "include-types",
                    "Include operand/result types in histogram keys (true by default)",
                ),
        )
        .subcommand(
            clap::Command::new("ir-op-histo-corpus")
                .about("Computes per-file and total operation histograms for .ir files in a corpus")
                .arg(
                    Arg::new("corpus_dir")
                        .help("Root corpus directory to scan recursively for .ir files")
                        .required(true)
                        .index(1),
                )
                .arg(
                    Arg::new("ir_top")
                        .long("top")
                        .help("Top-level function name (overrides package top)"),
                )
                .add_bool_arg(
                    "ignore-parse-errors",
                    "Skip files that fail PIR parse/validate instead of erroring out (true by default)",
                )
                .add_bool_arg(
                    "include-types",
                    "Include operand/result types in histogram keys (true by default)",
                )
                .arg(
                    Arg::new("max-files")
                        .long("max-files")
                        .value_name("N")
                        .help("Stop after scanning N files (default: unlimited)")
                        .action(ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("ir-structural-similarity")
                .args(common::ir_output_args())
                .about("Computes a depth-to-discrepancy histogram between two IR functions")
                .arg(
                    Arg::new("lhs_ir_file")
                        .help("The left-hand side IR file")
                        .required(true)
                        .index(1),
                )
                .arg(
                    Arg::new("rhs_ir_file")
                        .help("The right-hand side IR file")
                        .required(true)
                        .index(2),
                )
                .arg(
                    Arg::new("lhs_ir_top")
                        .long("lhs_ir_top")
                        .help("The top-level entry point for the left-hand side IR"),
                )
                .arg(
                    Arg::new("rhs_ir_top")
                        .long("rhs_ir_top")
                        .help("The top-level entry point for the right-hand side IR"),
                )
                .arg(
                    Arg::new("output_dir")
                        .long("output-dir")
                        .value_name("DIR")
                        .help("Directory to write outputs (original IR copies). If omitted, a temp directory is created and printed."),
                )
                .arg(solver_arg(
                    "Use the specified solver for equivalence checking",
                ))
                .add_bool_arg(
                    "show_discrepancies",
                    "Show per-depth discrepancy signatures in verbose form",
                ),
        )
        .subcommand(
            clap::Command::new("ir-localized-eco")
                .args(common::ir_output_args())
                .about("Computes a localized ECO diff (old → new) and emits JSON edits and a summary")
                .arg(
                    Arg::new("old_ir_file")
                        .help("The old/original IR file")
                        .required(true)
                        .index(1),
                )
                .arg(
                    Arg::new("new_ir_file")
                        .help("The new/target IR file")
                        .required(true)
                        .index(2),
                )
                .arg(
                    Arg::new("old_ir_top")
                        .long("old_ir_top")
                        .help("Top-level entry point for the old IR"),
                )
                .arg(
                    Arg::new("new_ir_top")
                        .long("new_ir_top")
                        .help("Top-level entry point for the new IR"),
                )
                .arg(
                    Arg::new("json_out")
                        .long("json_out")
                        .value_name("PATH")
                        .help("Write the JSON report to PATH; if omitted a temp file is created and its path is printed"),
                )
                .arg(
                    Arg::new("output_dir")
                        .long("output_dir")
                        .value_name("DIR")
                        .help("Directory to write outputs (JSON, patched .ir). If omitted, a temp directory is created and printed."),
                )
                .arg(solver_arg(
                    "Use the specified solver for equivalence checking",
                ))
                .arg(
                    Arg::new("compute_text_diff")
                        .long("compute-text-diff")
                        .value_name("BOOL")
                        .help("Compute IR/RTL text diffs (expensive)")
                        .value_parser(["true", "false"]).num_args(1)
                        .default_value("false")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("sanity_samples")
                        .long("sanity-samples")
                        .value_name("N")
                        .help("If > 0, run N randomized interpreter samples (in addition to all-zeros and all-ones) to sanity-check patched(old) vs new.")
                        .default_value("0"),
                )
                .arg(
                    Arg::new("sanity_seed")
                        .long("sanity-seed")
                        .value_name("SEED")
                        .help("Seed for randomized interpreter samples (default 0)")
                        .default_value("0"),
                ),
        )
        .subcommand(
            clap::Command::new("ir-round-trip")
                .args(common::ir_output_args())
                .about("Parses an IR file and writes it back out to stdout")
                .arg(
                    clap::Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .arg(
                    clap::Arg::new("strip_pos_attrs")
                        .long("strip-pos-attrs")
                        .value_name("BOOL")
                        .action(ArgAction::Set)
                        .value_parser(["true", "false"])
                        .num_args(1)
                        .help("If true, strip file_number and (future) node pos attributes from output"),
                ),
        )
        .subcommand(
            clap::Command::new("ir-annotate-ranges")
                .args(common::ir_output_args())
                .about("Reads an IR package and emits it with per-node range/known-bits annotations")
                .arg(
                    clap::Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .add_ir_top_arg(false),
        )
        .subcommand(
            clap::Command::new("ir-prep-for-gates")
                .args(common::ir_output_args())
                .about("Runs prep_for_gatify on IR and emits the residual PIR to stdout")
                .arg(
                    clap::Arg::new("ir_input_file")
                        .value_name("IR_INPUT_FILE")
                        .help("The input IR file")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .add_ir_top_arg(false)
                .add_g8r_lowering_flags(),
        )
        .subcommand(
            clap::Command::new("ir2gates")
                .args(common::ir_output_args())
                .about("Converts IR to GateFn and emits it to stdout as JSON")
                .arg(
                    clap::Arg::new("ir_input_file")
                        .value_name("IR_INPUT_FILE")
                        .help("The input IR file")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .add_ir_top_arg(false)
                .add_bool_arg("quiet", "Quiet mode")
                .arg(
                    clap::Arg::new("output_json")
                        .long("output_json")
                        .value_name("PATH")
                        .help("Write the JSON summary to PATH")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("prepared_ir_out")
                        .long("prepared-ir-out")
                        .value_name("PATH")
                        .help("Write the residual PIR after prep_for_gatify to PATH")
                        .action(clap::ArgAction::Set),
                )
                .add_g8r_lowering_flags()
                .add_bool_arg(
                    "emit-independent-op-stats",
                    "Emit independent-op (per-node) GateFn stats; can be expensive",
                ),
        )
        .subcommand(
            clap::Command::new("ir2g8r")
                .about("Converts a selected IR function or block to a native SequentialGateFn in .g8r format on stdout; blocks preserve clock and register boundaries")
                .arg(
                    clap::Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .add_ir_top_arg(false)
                .add_g8r_lowering_flags()
                .arg(
                    clap::Arg::new("bin_out")
                        .long("bin-out")
                        .value_name("PATH")
                        .help("Path to write the .g8rbin file")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("aiger_out")
                        .long("aiger-out")
                        .value_name("PATH")
                        .help("Path to write a clockless, register-free result as AIGER; use .aag for ASCII or .aig for binary")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("stats_out")
                        .long("stats-out")
                        .value_name("PATH")
                        .help("Path to write JSON summary statistics when the selected member is a function")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("ugv_out")
                        .long("ugv-out")
                        .value_name("PATH")
                        .help("Path to write unmapped gate Verilog (UGV)")
                        .action(clap::ArgAction::Set),
                )
        )
        .subcommand(
            clap::Command::new("g8r-optimize")
                .about("Runs post-gatification optimizations on a clockless, register-free .g8r or .g8rbin design")
                .arg(
                    clap::Arg::new("g8r_input_file")
                        .help("The input .g8r or .g8rbin file")
                        .required(true)
                        .index(1),
                )
                .add_g8r_optimization_flags()
                .add_bool_arg("quiet", "Do not emit optimized text g8r to stdout")
                .arg(
                    clap::Arg::new("bin_out")
                        .long("bin-out")
                        .value_name("PATH")
                        .help("Path to write the optimized .g8rbin file")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("aiger_out")
                        .long("aiger-out")
                        .value_name("PATH")
                        .help("Path to write optimized AIGER; use .aag for ASCII or .aig for binary")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("stats_out")
                        .long("stats-out")
                        .value_name("PATH")
                        .help("Path to write deterministic input/output AIG metrics and FRAIG statistics as JSON")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("ugv_out")
                        .long("ugv-out")
                        .value_name("PATH")
                        .help("Path to write optimized unmapped gate Verilog (UGV)")
                        .action(clap::ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("dslx2pipeline-eco")
                .args(common::ir_output_args())
                .about("Produces Verilog with minimal edits from baseline_unopt_ir to current DSLX, using greedy GED edits; accepts dslx2pipeline args + --baseline_unopt_ir")
                .arg(
                    clap::Arg::new("output_unopt_ir")
                        .long("output_unopt_ir")
                        .value_name("PATH")
                        .help("Path to write the unoptimized IR (package) output")
                        .required(false)
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("output_opt_ir")
                        .long("output_opt_ir")
                        .value_name("PATH")
                        .help("Path to write the optimized IR (package) output")
                        .required(false)
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("baseline_unopt_ir")
                        .long("baseline_unopt_ir")
                        .value_name("PATH")
                        .help("Path to the baseline unoptimized IR (package) before the source change")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("output_baseline_verilog_path")
                        .long("output_baseline_verilog_path")
                        .value_name("PATH")
                        .help("If set, write the baseline (pre-ECO) Verilog/SystemVerilog to PATH")
                        .required(false)
                        .action(ArgAction::Set),
                )
                .add_delay_model_arg()
                .add_dslx_input_args(true)
                .add_pipeline_args()
                .add_codegen_args()
                .add_bool_arg("keep_temps", "Keep temporary files")
                .arg(
                    clap::Arg::new("edits_debug_out")
                        .long("edits_debug_out")
                        .value_name("PATH")
                        .help("Write the debug string of IrEdits to PATH (optional)")
                        .action(ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("lib2proto")
                .about("Converts Liberty file(s) to proto or textproto")
                .arg(
                    Arg::new("liberty_files")
                        .help("Liberty file(s)")
                        .required(true)
                        .num_args(1..)
                )
                .arg(
                    Arg::new("output")
                        .long("output")
                        .help("Output file (.proto or .textproto)")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("vt_group")
                        .long("vt-group")
                        .help("Fill missing Liberty VT groups with NAME:CLASS_INDEX:REGEX cell-name rules; may be repeated")
                        .action(ArgAction::Append),
                )
                .arg(
                    Arg::new("provenance")
                        .long("provenance")
                        .value_name("TEXT")
                        .help("Attach free-form source-collateral provenance to the output library")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("reference_buffer_cell")
                        .long("reference-buffer-cell")
                        .value_name("CELL")
                        .help("Select an ordinary buffer for default input driving; validated after cell filtering")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("default_output_load")
                        .long("default-output-load")
                        .value_name("CAPACITANCE")
                        .value_parser(clap::value_parser!(f64))
                        .allow_hyphen_values(true)
                        .help("Store a positive finite default output load in the library's capacitance units (default: unspecified)")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("cell_filter_policy")
                        .long("cell-filter-policy")
                        .value_name("PATH")
                        .help("Apply ordered include/exclude cell-name regex rules from PATH")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("include_timing")
                        .long("include-timing")
                        .help("Include timing arcs, evaluator timing tables, and timing LUT templates")
                        .action(ArgAction::SetTrue),
                )
                .arg(
                    Arg::new("include_power")
                        .long("include-power")
                        .help("Include nominal voltage, internal-power groups, and power LUT templates")
                        .action(ArgAction::SetTrue),
                ),
        )
        .subcommand(
            clap::Command::new("liberty-proto-info")
                .about("Reports metadata and structural counts for a Liberty proto")
                .arg(
                    Arg::new("liberty_proto")
                        .value_name("LIBERTY_PROTO")
                        .help("Input Liberty proto (.proto, .textproto, or either with .gz)")
                        .required(true)
                        .action(ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("lib-query")
                .about("Runs a rough XPath-like query over Liberty AST blocks and debug-prints matches")
                .arg(
                    Arg::new("liberty_file")
                        .help("Input Liberty file (.lib or .lib.gz)")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("query")
                        .help("Query string, e.g. //cell[qual0='NAND2']//timing or //cell[matches(qual0, '^(NAND2|NOR2)$')]//timing")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("max_matches")
                        .long("max-matches")
                        .help("Maximum number of matches to print")
                        .default_value("20")
                        .value_parser(clap::value_parser!(usize))
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("path_only")
                        .long("path-only")
                        .help("Only print matched paths, not full Debug block dumps")
                        .action(ArgAction::SetTrue),
                )
                .arg(
                    Arg::new("jsonl")
                        .long("jsonl")
                        .help("Emit each match as one JSON line with fields: path, block")
                        .action(ArgAction::SetTrue),
                ),
        )
        .subcommand(
            clap::Command::new("block2fn")
                .args(common::ir_output_args())
                .about("Inlines a block and converts it to a PIR function")
                .arg(
                    Arg::new("block_ir")
                        .long("block_ir")
                        .help("Input Block IR file")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("tie_input_ports")
                        .long("tie-input-ports")
                        .help("Comma-separated input ties (e.g., A=0,B=0b1011)")
                        .required(false)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("drop_output_ports")
                        .long("drop-output-ports")
                        .help("Comma-separated output port names to drop")
                        .required(false)
                        .action(ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("ir-block-to-lean")
                .about("Converts an XLS block IR package to Lean without invoking Lean")
                .arg(Arg::new("input_file").value_name("INPUT_FILE").required(true))
                .arg(
                    Arg::new("top")
                        .long("top")
                        .value_name("NAME")
                        .help("Select a block, overriding the package top"),
                )
                .arg(
                    Arg::new("output")
                        .long("output")
                        .value_name("FILE")
                        .help("Write a single leaf block to a file instead of stdout"),
                )
                .arg(
                    Arg::new("project-dir")
                        .long("project-dir")
                        .value_name("DIR")
                        .value_parser(clap::value_parser!(std::path::PathBuf))
                        .conflicts_with("output")
                        .help("Write importable models for the selected block and its children, reusing identical sources"),
                )
                .arg(ir_block_to_lean::block_name_arg()),
        )
        .subcommand(
            clap::Command::new("block2sv")
                .about("Converts an XLS block IR package to SystemVerilog")
                .arg(common::max_rtl_expansion_nodes_arg(None))
                .arg(
                    Arg::new("source-map-in")
                        .long("source-map-in")
                        .requires("source-map-out")
                        .help("Expression catalog written by bx2ir"),
                )
                .arg(
                    Arg::new("source-map-out")
                        .long("source-map-out")
                        .help("JSON mapping emitted SV expressions to XLS positions and optional BX ranges"),
                )
                .arg(
                    Arg::new("input_file")
                        .value_name("INPUT_FILE")
                        .help("Input package-form block IR file")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("top")
                        .long("top")
                        .value_name("BLOCK")
                        .help("Top block; overrides the package top")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("layout")
                        .long("layout")
                        .value_name("LAYOUT")
                        .help("SystemVerilog layout; does not change circuit behavior")
                        .value_parser(["none", "pipeline"])
                        .default_value("none")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("module_name")
                        .long("module_name")
                        .visible_alias("module-name")
                        .value_name("NAME")
                        .help("Override the generated top module name")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("array_index_bounds_checking")
                        .long("array_index_bounds_checking")
                        .visible_alias("array-index-bounds-checking")
                        .value_name("BOOL")
                        .help("Clamp out-of-range array indexes")
                        .value_parser(clap::value_parser!(bool))
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("separate_lines")
                        .long("separate_lines")
                        .visible_alias("separate-lines")
                        .value_name("BOOL")
                        .help("Emit combinational nodes as separate assignments")
                        .value_parser(clap::value_parser!(bool))
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("max_inline_depth")
                        .long("max_inline_depth")
                        .visible_alias("max-inline-depth")
                        .value_name("DEPTH")
                        .help("Maximum nested combinational expression depth")
                        .value_parser(clap::value_parser!(usize))
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("emit_sv_types")
                        .long("emit_sv_types")
                        .visible_alias("emit-sv-types")
                        .value_name("BOOL")
                        .help("Preserve SystemVerilog type annotations on ports")
                        .value_parser(clap::value_parser!(bool))
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("emit_asserts")
                        .long("emit_asserts")
                        .visible_alias("emit-asserts")
                        .value_name("BOOL")
                        .help("Emit assert operations present in the input block (default: true)")
                        .value_parser(clap::value_parser!(bool))
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("register_codegen_options")
                        .long("register_codegen_options")
                        .visible_alias("register-codegen-options")
                        .value_name("TOML")
                        .help("TOML file containing custom register-emission templates")
                        .action(ArgAction::Set),
                ),
        )
        .subcommands(gv_proto::commands())
        .subcommand(
            clap::Command::new("gv2block")
                .args(common::ir_output_args())
                .about("Converts a gate-level netlist and Liberty proto to block IR")
                .arg(
                    Arg::new("netlist")
                        .long("netlist")
                        .help("Input gate-level netlist (.gv, .v, or .gv.gz)")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("liberty_proto")
                        .long("liberty_proto")
                        .help("Input Liberty proto (.proto, .textproto, or either with .gz)")
                        .required(true)
                        .action(ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("gv2ir")
                .args(common::ir_output_args())
                .about("Converts a gate-level netlist and Liberty proto to XLS IR")
                .arg(
                    Arg::new("netlist")
                        .long("netlist")
                        .help("Input gate-level netlist (.gv)")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("liberty_proto")
                        .long("liberty_proto")
                        .help("Input Liberty proto (.proto, .textproto, or either with .gz)")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("module_name")
                        .long("module_name")
                        .help("Netlist module to convert. Required when the netlist contains multiple modules.")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("collapse_sequential")
                        .long("collapse_sequential")
                        .value_name("BOOL")
                        .default_value("true")
                        .value_parser(clap::value_parser!(bool))
                        .help("If true, collapse sequential state variables by substituting next_state.")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("output_function_name")
                        .long("output_function_name")
                        .value_name("NAME")
                        .help("Override the function name emitted in the XLS IR package. Required when the netlist module name is 'top'.")
                        .action(ArgAction::Set),
                )
        )
        .subcommand(netlist2aig::gv2aig_command())
        .subcommand(netlist2aig::gv2g8r_command())
        .subcommand(
            clap::Command::new("ugv2aig")
                .about("Converts combinational unmapped gate Verilog to AIGER")
                .arg(
                    Arg::new("netlist")
                        .long("netlist")
                        .help("Input UGV Boolean netlist (.ugv, .v, or gzip-compressed)")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("aiger_out")
                        .long("aiger-out")
                        .value_name("PATH")
                        .help("Path to write AIGER output; use .aag for ASCII or .aig for binary")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("module_name")
                        .long("module_name")
                        .value_name("MODULE")
                        .help("Optional module name to select when netlist contains multiple modules")
                        .action(ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("gv-eval")
                .about("Evaluates a combinational or sequential Liberty-backed gate-level netlist")
                .arg(
                    Arg::new("netlist")
                        .long("netlist")
                        .help("Input gate-level netlist (.gv, .v, or .gv.gz)")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("liberty_proto")
                        .long("liberty_proto")
                        .help("Input Liberty proto (.proto, .textproto, or either with .gz)")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("module_name")
                        .long("module_name")
                        .value_name("MODULE")
                        .help("Optional module name to select when the netlist contains multiple modules")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("sequential")
                        .long("sequential")
                        .help("Evaluate the netlist as one active clock edge per input record")
                        .action(ArgAction::SetTrue),
                )
                .arg(
                    Arg::new("clock_port_name")
                        .long("clock-port-name")
                        .value_name("PORT")
                        .help("Top-level clock port hint for sequential netlists whose FFs were optimized away")
                        .requires("sequential")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("arg_tuple")
                        .help("Tuple of typed IR values in module-input order; sequential mode omits the clock")
                        .index(1),
                )
                .arg(
                    Arg::new("input_irvals")
                        .long("input-irvals")
                        .value_name("IRVALS_PATH")
                        .help("Path to an .irvals file with one positional tuple or named argument set per sample or cycle")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("timed_stimulus_json")
                        .long("timed-stimulus-json")
                        .value_name("PATH")
                        .help("Combinational timed stimulus JSON with initial inputs, timestamped edges, and duration")
                        .requires("timed_output_json")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("timed_output_json")
                        .long("timed-output-json")
                        .value_name("PATH")
                        .help("Write timed transitions, dynamic energy, and average dynamic power over the stimulus window")
                        .requires("timed_stimulus_json")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("initial_state_all_zeros")
                        .long("initial-state-all-zeros")
                        .help("Initialize every mapped sequential register to all zeros")
                        .requires("sequential")
                        .action(ArgAction::SetTrue),
                )
                .arg(
                    Arg::new("initial_state_file")
                        .long("initial-state-file")
                        .value_name("IRVALS_PATH")
                        .help("Initialize mapped registers from exactly one positional or named .irvals record")
                        .requires("sequential")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("final_state_irvals")
                        .long("final-state-irvals")
                        .value_name("PATH")
                        .help("Write final mapped register values as one named .irvals record")
                        .requires("sequential")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("toggle_output_json")
                        .long("toggle-output-json")
                        .value_name("PATH")
                        .help("Write labeled toggle activity JSON; sequential mode also includes logic, interface, and register activity")
                        .requires("input_irvals")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("power_output_json")
                        .long("power-output-json")
                        .value_name("PATH")
                        .help("Write sample-driven dynamic-power JSON; sequential mode uses settled clock phases")
                        .requires("input_irvals")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("primary_input_transition")
                        .long("primary-input-transition")
                        .value_name("TIME")
                        .default_value("0.01")
                        .value_parser(clap::value_parser!(f64))
                        .help("Input rise/fall transition time used for primary inputs")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("clock_transition")
                        .long("clock-transition")
                        .value_name("TIME")
                        .value_parser(clap::value_parser!(f64))
                        .help("Sequential clock rise/fall transition time; defaults to --primary-input-transition")
                        .requires("sequential")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("module_output_load")
                        .long("module-output-load")
                        .value_name("CAPACITANCE")
                        .default_value("0")
                        .value_parser(clap::value_parser!(f64))
                        .help("External capacitive load added to every module-output bit")
                        .action(ArgAction::Set),
                )
                .arg(Arg::new("wire-capacitance-constant-ff").long("wire-capacitance-constant-ff").requires("gv_eval_power_report").default_value("0").value_parser(clap::value_parser!(f64)).help("Fixed wire capacitance per used cell-driven net, in fF (default: disabled)"))
                .arg(Arg::new("wire-capacitance-per-sink-ff").long("wire-capacitance-per-sink-ff").requires("gv_eval_power_report").default_value("0").value_parser(clap::value_parser!(f64)).help("Additional wire capacitance per sink pin, in fF; no empirical fanout cutoff"))
                .arg(
                    Arg::new("cycle_time")
                        .long("cycle-time")
                        .value_name("TIME")
                        .value_parser(clap::value_parser!(f64))
                        .help("Optional time per combinational sample transition or sequential cycle")
                        .action(ArgAction::Set),
                )
                .group(
                    clap::ArgGroup::new("gv_eval_input")
                        .args(["arg_tuple", "input_irvals", "timed_stimulus_json"])
                        .required(true)
                        .multiple(false),
                )
                .group(
                    clap::ArgGroup::new("gv_eval_power_report")
                        .args(["power_output_json", "timed_output_json"])
                        .multiple(false),
                )
                // Clap waives a requirement if the required argument conflicts
                // with a supplied one. Apply mode conflicts to both timed flags.
                .group(
                    clap::ArgGroup::new("gv_eval_timed")
                        .args(["timed_stimulus_json", "timed_output_json"])
                        .multiple(true)
                        .conflicts_with_all([
                            "arg_tuple",
                            "input_irvals",
                            "sequential",
                            "clock_port_name",
                            "initial_state_all_zeros",
                            "initial_state_file",
                            "final_state_irvals",
                            "toggle_output_json",
                            "power_output_json",
                            "primary_input_transition",
                            "clock_transition",
                            "cycle_time",
                        ]),
                )
                .group(
                    clap::ArgGroup::new("gv_eval_initial_state")
                        .args(["initial_state_all_zeros", "initial_state_file"])
                        .multiple(false),
                ),
        )
        .subcommand(
            clap::Command::new("aig-tech-map")
                .about("Maps an AIGER file to library cells using NAND2, area, or delay mapping")
                .arg(
                    clap::Arg::new("aig_input_file")
                        .help("Input AIGER file (.aag or .aig)")
                        .required(true)
                        .index(1),
                )
                .arg(
                    Arg::new("liberty_proto")
                        .long("liberty_proto")
                        .help("Liberty proto (.proto, .textproto, or either with .gz); nand2 requires INV/NAND2 functions; area requires cell functions and positive areas, plus timing and output load unless --fanout-opt=false")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(mapped_netlist_output::output_arg().visible_alias("netlist_out"))
                .arg(mapped_netlist_output::format_arg())
                .arg(
                    Arg::new("module_name")
                        .long("module_name")
                        .value_name("MODULE")
                        .help("Override mapped module name")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("cell_policy")
                        .long("cell_policy")
                        .value_name("POLICY")
                        .default_value("small-normal-vt")
                        .value_parser(["small-normal-vt", "max-speed"])
                        .help(
                            "Cell selection for --strategy nand2 only: small-normal-vt or max-speed",
                        )
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("strategy")
                        .long("strategy")
                        .value_name("STRATEGY")
                        .default_value("nand2")
                        .value_parser(["nand2", "area", "delay"])
                        .help("Mapping strategy: nand2 preserves structural lowering; area covers the fixed AIG using an area objective; delay is experimental fixed-slew/load arrival-first mapping")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("fanout_opt")
                        .long("fanout-opt")
                        .help("Optimize fanout before area recovery (default: true for area/delay, false for nand2); --fanout-opt=false disables it. Requires timing-enabled Liberty and output load")
                        .num_args(0..=1)
                        .require_equals(true)
                        .default_missing_value("true")
                        .value_parser(clap::value_parser!(bool))
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("primary_input_transition")
                        .long("primary-input-transition")
                        .visible_alias("primary_input_transition")
                        .help("Input transition in Liberty units; delay mode requires it as its frozen reference slew")
                        .value_parser(clap::value_parser!(f64)),
                )
                .arg(
                    Arg::new("module_output_load")
                        .long("module-output-load")
                        .visible_alias("module_output_load")
                        .help("Output capacitance; delay mode requires it as the frozen reference load for every cell")
                        .value_parser(clap::value_parser!(f64)),
                )
                .arg(
                    Arg::new("fanout_max_area_growth")
                        .long("fanout-max-area-growth")
                        .help("Maximum fractional area growth from fanout optimization (default: 0.05)")
                        .value_parser(clap::value_parser!(f64)),
                )
                .arg(Arg::new("area-recovery").long("area-recovery").num_args(0..=1)
                    .require_equals(true).default_missing_value("true")
                    .value_parser(clap::value_parser!(bool)).action(ArgAction::Set)
                    .help("Recover cell area without worsening boundary delay after optional fanout repair (default: true for delay, false otherwise); false disables recovery; also set --fanout-opt=false for raw delay mapping"))
                .arg(Arg::new("area-recovery-rounds").long("area-recovery-rounds")
                    .value_parser(clap::value_parser!(usize)).help("Area-recovery rounds (default: 2); zero disables search"))
                .arg(Arg::new("area-recovery-evaluation-budget").long("area-recovery-evaluation-budget")
                    .value_parser(clap::value_parser!(usize)).help("Propagation evaluations across all recovery rounds (default: max(100000, 8 * instance count)); zero allows no search work"))
                .arg(Arg::new("wire-capacitance-constant-ff").long("wire-capacitance-constant-ff")
                    .value_parser(clap::value_parser!(f64)).help("Fixed wire capacitance per used cell-driven net for fanout repair and recovery, in fF (default: 0)"))
                .arg(Arg::new("wire-capacitance-per-sink-ff").long("wire-capacitance-per-sink-ff")
                    .value_parser(clap::value_parser!(f64)).help("Wire capacitance per sink pin for fanout repair and recovery, in fF (default: 0)"))
                .arg(
                    Arg::new("json_out")
                        .long("json_out")
                        .value_name("PATH")
                        .help("Optional JSON mapping summary, including area/sharing statistics for --strategy area")
                        .action(ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("gv-sta")
                .about("Runs basic combinational max-arrival STA on a gate-level netlist")
                .arg(
                    Arg::new("netlist")
                        .long("netlist")
                        .help("Input gate-level netlist (.gv, .v, or .gv.gz)")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("liberty_proto")
                        .long("liberty_proto")
                        .help("Timing-enabled Liberty proto (.proto, .textproto, or either with .gz)")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("module_name")
                        .long("module_name")
                        .value_name("MODULE")
                        .help("Optional module name to select when netlist contains multiple modules")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("primary_input_transition")
                        .long("primary_input_transition")
                        .value_name("VALUE")
                        .default_value("0.01")
                        .value_parser(clap::value_parser!(f64))
                        .help("Transition applied at primary inputs")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("module_output_load")
                        .long("module_output_load")
                        .value_name("VALUE")
                        .default_value("0.0")
                        .value_parser(clap::value_parser!(f64))
                        .help("Additional load capacitance added to module outputs")
                        .action(ArgAction::Set),
                )
                .arg(Arg::new("wire-capacitance-constant-ff").long("wire-capacitance-constant-ff").default_value("0").value_parser(clap::value_parser!(f64)).help("Fixed wire capacitance per used cell-driven net, in fF (default: disabled)"))
                .arg(Arg::new("wire-capacitance-per-sink-ff").long("wire-capacitance-per-sink-ff").default_value("0").value_parser(clap::value_parser!(f64)).help("Additional wire capacitance per sink pin, in fF; no empirical fanout cutoff"))
                .arg(
                    Arg::new("json_out")
                        .long("json_out")
                        .value_name("PATH")
                        .help("Optional path to write a JSON STA summary")
                        .action(ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("gv-area")
                .about("Reports mapped standard-cell area for a gate-level netlist")
                .arg(
                    Arg::new("netlist")
                        .long("netlist")
                        .help("Input gate-level netlist (.gv, .v, or .gv.gz)")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("liberty_proto")
                        .long("liberty_proto")
                        .help("Liberty proto (.proto, .textproto, or either with .gz)")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("module_name")
                        .long("module_name")
                        .value_name("MODULE")
                        .help("Optional module name to select when netlist contains multiple modules")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("json_out")
                        .long("json_out")
                        .value_name("PATH")
                        .help("Optional path to write a JSON area summary")
                        .action(ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("gv-stats")
                .about("Reports mapped area and combinational/register-boundary timing for a gate-level netlist")
                .arg(
                    Arg::new("netlist")
                        .long("netlist")
                        .help("Input gate-level netlist (.gv, .v, or .gv.gz)")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("liberty_proto")
                        .long("liberty_proto")
                        .help("Timing-enabled Liberty proto (.proto, .textproto, or either with .gz)")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("module_name")
                        .long("module_name")
                        .value_name("MODULE")
                        .help("Optional module name to select when netlist contains multiple modules")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("primary_input_transition")
                        .long("primary_input_transition")
                        .value_name("VALUE")
                        .default_value("0.01")
                        .value_parser(clap::value_parser!(f64))
                        .help("Transition applied at primary inputs")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("module_output_load")
                        .long("module_output_load")
                        .value_name("VALUE")
                        .value_parser(clap::value_parser!(f64))
                        .help("Additional module-output load in library capacitance units; defaults to the Liberty proto's default_output_load (explicit 0 disables external load)")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("json_out")
                        .long("json_out")
                        .value_name("PATH")
                        .help("Optional path to write a JSON report")
                        .action(ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("gv-read-stats")
                .about("Reads a gate-level netlist and prints summary statistics")
                .arg(
                    clap::Arg::new("netlist")
                        .help("Input gate-level netlist (.gv or .gv.gz)")
                        .required(true)
                        .index(1),
                ),
        )
        .subcommand(
            clap::Command::new("gv-dump-cone")
                .about("Traverse the cone around a gate-level instance and emit CSV rows (instance_type,instance_name,traversal_pin,levels) to stdout")
                .arg(
                    clap::Arg::new("netlist")
                        .help("Input gate-level netlist (.gv or .gv.gz)")
                        .required(true)
                        .index(1),
                )
                .arg(
                    clap::Arg::new("liberty_proto")
                        .long("liberty_proto")
                        .value_name("LIBERTY_PROTO")
                        .help("Liberty proto (.proto, .textproto, or either with .gz) describing the cell library used by the netlist")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("module_name")
                        .long("module_name")
                        .value_name("MODULE")
                        .help("Optional module name to restrict the search; required when the netlist contains multiple modules"),
                )
                .arg(
                    clap::Arg::new("instance")
                        .long("instance")
                        .value_name("INSTANCE")
                        .help("Instance name at the cone center")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("start-pins")
                        .long("start-pins")
                        .value_name("CSV")
                        .help("Optional comma-separated list of starting pins on the instance; defaults to all input pins for --traverse=fanin and all output pins for --traverse=fanout")
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("traverse")
                        .long("traverse")
                        .value_name("DIRECTION")
                        .help("Traversal direction from the instance: fanin or fanout")
                        .required(true)
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("dff_cells")
                        .long("dff-cells")
                        .alias("dff_cells")
                        .value_name("CSV")
                        .help("Override the Liberty flip-flop boundaries for --stop-at-dff with a comma-separated list of cell names")
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("stop-at-levels")
                        .long("stop-at-levels")
                        .value_name("N")
                        .help("Stop traversal once instances beyond distance N from the start instance would be reached"),
                )
                .arg(
                    clap::Arg::new("stop-at-dff")
                        .long("stop-at-dff")
                        .help("Stop at flip-flops reached from the starting instance, using Liberty metadata by default")
                        .action(ArgAction::SetTrue),
                )
                .arg(
                    clap::Arg::new("stop-at-block-port")
                        .long("stop-at-block-port")
                        .help("Stop traversal at module ports; do not traverse beyond the block boundary")
                        .action(ArgAction::SetTrue),
                ),
        )
        .subcommand(g8r2gv::command())
        .subcommand(g8r_lean::prepare_command())
        .subcommand(ir_fn_to_lean::command())
        .subcommand(g8r_lean::check_command("g8r-lean-check"))
        .subcommand(ir_fn_to_lean::prepare_command())
        .subcommand(g8r_lean::check_command("ir-fn-lean-check"))
        .subcommand(gv_resize::command())
        .subcommand(
            clap::Command::new("g8r2ugv")
                .about("Converts a .g8r or .g8rbin sequential design to a .ugv netlist on stdout, emitting stored registers and optionally adding boundary registers.")
                .arg(
                    clap::Arg::new("g8r_input_file")
                        .help("The input .g8r or .g8rbin file")
                        .required(true)
                        .index(1),
                )
                .arg(
                    clap::Arg::new("add-clk-port")
                        .long("add-clk-port")
                        .value_name("NAME")
                        .help("Declare a clock port for a clockless design, or check the name of a stored clock. Required for boundary flops only when the input design has no clock.")
                        .required(false),
                )
                .arg(
                    clap::Arg::new("flop-inputs")
                        .long("flop-inputs")
                        .help("Add a layer of input boundary registers to the sequential design.")
                        .action(clap::ArgAction::SetTrue),
                )
                .arg(
                    clap::Arg::new("flop-outputs")
                        .long("flop-outputs")
                        .help("Add a layer of output boundary registers to the sequential design.")
                        .action(clap::ArgAction::SetTrue),
                )
                .arg(
                    clap::Arg::new("use-system-verilog")
                        .long("use-system-verilog")
                        .help("Emit SystemVerilog instead of Verilog.")
                        .action(clap::ArgAction::SetTrue),
                )
                .arg(
                    clap::Arg::new("module-name")
                        .long("module-name")
                        .value_name("MODULE_NAME")
                        .help("Name of the generated module"),
                )
        )
        .subcommand(
            clap::Command::new("g8r2blif")
                .about("Converts a .g8r or .g8rbin SequentialGateFn design to synchronous BLIF on stdout.")
                .arg(
                    clap::Arg::new("g8r_input_file")
                        .help("The input .g8r or .g8rbin file")
                        .required(true)
                        .index(1),
                )
        )
        .subcommand(
            clap::Command::new("blif2g8r")
                .about("Converts supported synchronous BLIF into a native SequentialGateFn in .g8r format on stdout.")
                .arg(
                    clap::Arg::new("blif_input_file")
                        .help("The input BLIF file")
                        .required(true)
                        .index(1),
                )
        )
        .subcommand(
            clap::Command::new("aig2ugv")
                .about("Converts an AIGER file to unmapped gate Verilog (UGV) on stdout, optionally adding a clocked wrapper.")
                .arg(
                    clap::Arg::new("aig_input_file")
                        .help("The input AIGER file (.aag or .aig)")
                        .required(true)
                        .index(1),
                )
                .arg(
                    clap::Arg::new("module-name")
                        .long("module-name")
                        .value_name("MODULE_NAME")
                        .help("Name of the generated module")
                        .required(true),
                )
                .arg(
                    clap::Arg::new("fn_type")
                        .long("fn-type")
                        .value_name("FN_TYPE")
                        .help("Optional explicit bits-only function type used to emit packed ports, e.g. '(bits[16], bits[16]) -> bits[16]'")
                        .required(false),
                )
                .arg(
                    clap::Arg::new("add-clk-port")
                        .long("add-clk-port")
                        .value_name("NAME")
                        .help("Name for the clock port. Mandatory if --flop-inputs or --flop-outputs is used. If specified without flopping, adds a clock port with this name.")
                        .required(false),
                )
                .arg(
                    clap::Arg::new("flop-inputs")
                        .long("flop-inputs")
                        .help("Add a layer of flops for all inputs.")
                        .action(clap::ArgAction::SetTrue),
                )
                .arg(
                    clap::Arg::new("flop-outputs")
                        .long("flop-outputs")
                        .help("Add a layer of flops for all outputs.")
                        .action(clap::ArgAction::SetTrue),
                )
                .arg(
                    clap::Arg::new("use-system-verilog")
                        .long("use-system-verilog")
                        .help("Emit SystemVerilog instead of Verilog.")
                        .action(clap::ArgAction::SetTrue),
                )
        )
        .subcommand(
            clap::Command::new("g8r-area-table")
                .about("Reports live AIG AND-node area attribution per PIR node id from a .g8rbin with provenance.")
                .arg(
                    clap::Arg::new("g8r_input_file")
                        .help("The input .g8rbin file")
                        .required(true)
                        .index(1),
                )
                .arg(
                    clap::Arg::new("ir_input_file")
                        .help("The input XLS IR file")
                        .required(true)
                        .index(2),
                )
                .arg(
                    clap::Arg::new("group_by_opcode")
                        .long("group-by-opcode")
                        .help("Group the attribution table by PIR opcode instead of PIR node id.")
                        .action(clap::ArgAction::SetTrue),
                )
                .add_ir_top_arg(false),
        )
        .subcommand(
            clap::Command::new("g8r-critical-path-table")
                .about("Reports PIR attribution for the live AIG AND nodes that lie on at least one max-level input-to-output path.")
                .arg(
                    clap::Arg::new("g8r_input_file")
                        .help("The input .g8rbin file")
                        .required(true)
                        .index(1),
                )
                .arg(
                    clap::Arg::new("ir_input_file")
                        .help("The input XLS IR file")
                        .required(true)
                        .index(2),
                )
                .arg(
                    clap::Arg::new("group_by_opcode")
                        .long("group-by-opcode")
                        .help("Group the attribution table by PIR opcode instead of PIR node id.")
                        .action(clap::ArgAction::SetTrue),
                )
                .add_ir_top_arg(false),
        )
        .subcommand(
            clap::Command::new("g8r2ir-block")
                .args(common::ir_output_args())
                .about("Converts a .g8r or .g8rbin SequentialGateFn design to an XLS block IR package on stdout.")
                .arg(
                    clap::Arg::new("g8r_input_file")
                        .help("The input .g8r or .g8rbin file")
                        .required(true)
                        .index(1),
                )
        )
        .subcommand(
            clap::Command::new("g8r2ir-fn")
                .args(common::ir_output_args())
                .about("Projects a clockless and register-free .g8r or .g8rbin SequentialGateFn design to an XLS function IR package on stdout.")
                .arg(
                    clap::Arg::new("g8r_input_file")
                        .help("The input .g8r or .g8rbin file")
                        .required(true)
                        .index(1),
                )
        )
        .subcommand(
            clap::Command::new("g8r-equiv")
                .about("Checks if two GateFns are equivalent by lifting them to IR")
                .arg(
                    clap::Arg::new("lhs_g8r_file")
                        .help("The left-hand side GateFn file (.g8r or .g8rbin)")
                        .required(true)
                        .index(1),
                )
                .arg(
                    clap::Arg::new("rhs_g8r_file")
                        .help("The right-hand side GateFn file (.g8r or .g8rbin)")
                        .required(true)
                        .index(2),
                )
                .arg(solver_arg(
                    "Use the specified solver for equivalence checking",
                ))
                .arg(
                    clap::Arg::new("output_json")
                        .long("output_json")
                        .value_name("PATH")
                        .help("Write the JSON result to PATH")
                        .action(clap::ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("g8r-ir-equiv")
                .about("Checks if a GateFn and an IR are equivalent by lifting GateFn into IR")
                .arg(
                    Arg::new("g8r_file")
                        .help("The GateFn file (.g8r or .g8rbin)")
                        .required(true)
                        .index(1),
                )
                .arg(
                    Arg::new("rhs_ir_file")
                        .help("The right-hand side IR file")
                        .required(true)
                        .index(2),
                )
                .add_ir_top_arg(false)
                .arg(solver_arg(
                    "Use the specified solver for equivalence checking",
                ))
                .add_bool_arg(
                    "flatten_aggregates",
                    "Flatten tuple and array types to bits for equivalence checking",
                )
                .arg(
                    Arg::new("drop_params")
                        .long("drop_params")
                        .help("Comma-separated list of parameter names to drop from both functions before equivalence checking")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("parallelism_strategy")
                        .long("parallelism-strategy")
                        .value_name("STRATEGY")
                        .help("Parallelism strategy")
                        .value_parser(["single-threaded", "output-bits", "input-bit-split"])
                        .default_value("single-threaded")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("assertion_semantics")
                        .long("assertion-semantics")
                        .value_name("SEMANTICS")
                        .help("Assertion semantics")
                        .value_parser(clap::value_parser!(AssertionSemantics))
                        .default_value("ignore")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("assert_label_filter")
                        .long("assert-label-filter")
                        .value_name("REGEX")
                        .help("Include only assertions whose label matches this regex (use `|` to combine labels)")
                        .action(ArgAction::Set),
                )
                .add_bool_arg(
                    "lhs_fixed_implicit_activation",
                    "Fix the implicit activation bit to true for the LHS GateFn-lifted IR",
                )
                .add_bool_arg(
                    "rhs_fixed_implicit_activation",
                    "Fix the implicit activation bit to true for the RHS IR, useful when only LHS or RHS has implicit token",
                )
                .arg(
                    clap::Arg::new("output_json")
                        .long("output_json")
                        .value_name("PATH")
                        .help("Write the JSON result to PATH")
                        .action(clap::ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("aig2ir")
                .args(common::ir_output_args())
                .about("Converts an AIGER file to an XLS IR package on stdout.")
                .arg(
                    clap::Arg::new("aig_input_file")
                        .help("The input AIGER file (.aag or .aig)")
                        .required(true)
                        .index(1),
                )
                .arg(
                    clap::Arg::new("fn_type")
                        .long("fn-type")
                        .value_name("FN_TYPE")
                        .help("Required explicit function type used to interpret the raw AIGER interface before lifting")
                        .action(clap::ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("g8r-eval")
                .about("Evaluates a combinational or sequential .g8r design over one or more cycles")
                .arg(
                    clap::Arg::new("g8r_file")
                        .help("The native G8R design (.g8r or .g8rbin)")
                        .required(true)
                        .index(1),
                )
                .arg(
                    clap::Arg::new("arg_tuple")
                        .help("Tuple of typed IR values for one cycle of external inputs")
                        .index(2),
                )
                .arg(
                    clap::Arg::new("input_irvals")
                        .long("input-irvals")
                        .value_name("IRVALS_PATH")
                        .help("Path to an .irvals file with one positional tuple or named external-input set per cycle")
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("initial_state_all_zeros")
                        .long("initial-state-all-zeros")
                        .help("Initialize every G8R register to all zeros")
                        .action(ArgAction::SetTrue),
                )
                .arg(
                    clap::Arg::new("initial_state_file")
                        .long("initial-state-file")
                        .value_name("IRVALS_PATH")
                        .help("Initialize registers from exactly one positional or named .irvals record")
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("final_state_irvals")
                        .long("final-state-irvals")
                        .value_name("PATH")
                        .help("Write final register values as one named .irvals record")
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("toggle_output_json")
                        .long("toggle-output-json")
                        .value_name("PATH")
                        .help("Write categorized logic, interface, and register toggle activity; requires --input-irvals")
                        .requires("input_irvals")
                        .action(ArgAction::Set),
                )
                .group(
                    clap::ArgGroup::new("g8r_eval_input")
                        .args(["arg_tuple", "input_irvals"])
                        .required(true)
                        .multiple(false),
                )
                .group(
                    clap::ArgGroup::new("g8r_eval_initial_state")
                        .args([
                            "initial_state_all_zeros",
                            "initial_state_file",
                        ])
                        .multiple(false),
                ),
        )
        .subcommand(
            clap::Command::new("aig-eval")
                .about("Evaluates an AIGER file with one tuple or tuples from an .irvals file")
                .arg(
                    clap::Arg::new("aig_file")
                        .help("The AIGER file (.aag or .aig)")
                        .required(true)
                        .index(1),
                )
                .arg(
                    clap::Arg::new("arg_tuple")
                        .help("Tuple of typed IR values for the function arguments")
                        .index(2),
                )
                .arg(
                    clap::Arg::new("input_irvals")
                        .long("input-irvals")
                        .value_name("IRVALS_PATH")
                        .help("Path to an .irvals file with one positional tuple or named argument set per line")
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("toggle_output_json")
                        .long("toggle-output-json")
                        .value_name("PATH")
                        .help("Write ordered-stimulus toggle activity JSON; requires --input-irvals")
                        .requires("input_irvals")
                        .action(ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("fn_type")
                        .long("fn-type")
                        .value_name("FN_TYPE")
                        .help("Optional superimposed function type, e.g. '(bits[32], bits[32]) -> bits[32]'")
                        .action(clap::ArgAction::Set),
                )
                .group(
                    clap::ArgGroup::new("aig_eval_input")
                        .args(["arg_tuple", "input_irvals"])
                        .required(true)
                        .multiple(false),
                ),
        )
        .subcommand(
            clap::Command::new("aig-equiv")
                .about("Checks if two AIGER files are equivalent by lifting them to IR")
                .arg(
                    clap::Arg::new("lhs_aig_file")
                        .help("The left-hand side AIGER file (.aag)")
                        .required(true)
                        .index(1),
                )
                .arg(
                    clap::Arg::new("rhs_aig_file")
                        .help("The right-hand side AIGER file (.aag)")
                        .required(true)
                        .index(2),
                )
                .arg(solver_arg(
                    "Use the specified solver for equivalence checking",
                ))
                .arg(
                    clap::Arg::new("output_json")
                        .long("output_json")
                        .value_name("PATH")
                        .help("Write the JSON result to PATH")
                        .action(clap::ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("aig-ir-equiv")
                .about("Checks if an AIGER and an IR are equivalent via RHS signature packing")
                .long_about(
                    r#"Checks if an AIGER and an IR are equivalent by lifting AIGER into IR.

The RHS IR function type determines how raw AIGER inputs and outputs are
interpreted before lift. See docs/bit_blasted_output_ordering.md, section
"Bit-Blasted Contract"."#,
                )
                .arg(
                    Arg::new("aig_file")
                        .help("The AIGER file (.aag or .aig)")
                        .required(true)
                        .index(1),
                )
                .arg(
                    Arg::new("rhs_ir_file")
                        .help("The right-hand side IR file")
                        .required(true)
                        .index(2),
                )
                .add_ir_top_arg(false)
                .arg(solver_arg(
                    "Use the specified solver for equivalence checking",
                ))
                .add_bool_arg(
                    "flatten_aggregates",
                    "Flatten tuple and array types to bits for equivalence checking",
                )
                .arg(
                    Arg::new("drop_params")
                        .long("drop_params")
                        .help("Comma-separated list of parameter names to drop from both functions before equivalence checking")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("parallelism_strategy")
                        .long("parallelism-strategy")
                        .value_name("STRATEGY")
                        .help("Parallelism strategy")
                        .value_parser(["single-threaded", "output-bits", "input-bit-split"])
                        .default_value("single-threaded")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("assertion_semantics")
                        .long("assertion-semantics")
                        .value_name("SEMANTICS")
                        .help("Assertion semantics")
                        .value_parser(clap::value_parser!(AssertionSemantics))
                        .default_value("ignore")
                        .action(ArgAction::Set),
                )
                .arg(
                    Arg::new("assert_label_filter")
                        .long("assert-label-filter")
                        .value_name("REGEX")
                        .help("Include only assertions whose label matches this regex (use `|` to combine labels)")
                        .action(ArgAction::Set),
                )
                .add_bool_arg(
                    "lhs_fixed_implicit_activation",
                    "Fix the implicit activation bit to true for the lifted AIGER LHS IR",
                )
                .add_bool_arg(
                    "rhs_fixed_implicit_activation",
                    "Fix the implicit activation bit to true for the RHS IR",
                )
                .arg(
                    clap::Arg::new("output_json")
                        .long("output_json")
                        .value_name("PATH")
                        .help("Write the JSON result to PATH")
                        .action(clap::ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("aig-stats")
                .about("Reads an AIGER file and reports structural + logical-effort statistics")
                .arg(
                    clap::Arg::new("aig_input_file")
                        .help("The input AIGER file (.aag or .aig)")
                        .required(true)
                        .index(1),
                )
                .arg(
                    clap::Arg::new("compute_graph_logical_effort")
                        .long("compute-graph-logical-effort")
                        .value_name("BOOL")
                        .action(clap::ArgAction::Set)
                        .value_parser(["true", "false"])
                        .num_args(1)
                        .help("Compute the graph logical effort worst case delay"),
                )
                .arg(
                    clap::Arg::new("graph_logical_effort_beta1")
                        .long("graph-logical-effort-beta1")
                        .value_name("BETA1")
                        .help("Beta1 value for graph logical effort computation (default 1.0)")
                        .value_parser(clap::value_parser!(f64))
                        .default_value("1.0")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("graph_logical_effort_beta2")
                        .long("graph-logical-effort-beta2")
                        .value_name("BETA2")
                        .help("Beta2 value for graph logical effort computation (default 0.0)")
                        .value_parser(clap::value_parser!(f64))
                        .default_value("0.0")
                        .action(clap::ArgAction::Set),
                )
                .add_bool_arg("quiet", "Quiet mode")
                .arg(
                    clap::Arg::new("output_json")
                        .long("output_json")
                        .value_name("PATH")
                        .help("Write the JSON summary to PATH")
                        .action(clap::ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("ir-aig-sharing")
                .about("Finds and proves PIR node bit correspondences to AIG node outputs")
                .arg(
                    clap::Arg::new("pir_ir_file")
                        .help("PIR/XLS IR package file to analyze")
                        .required(true)
                        .index(1),
                )
                .arg(
                    clap::Arg::new("aig_file")
                        .help("AIGER file (.aag or .aig) to compare against")
                        .required(true)
                        .index(2),
                )
                .add_ir_top_arg(false)
                .arg(
                    clap::Arg::new("sample_count")
                        .long("samples")
                        .value_name("N")
                        .help("Number of random samples for candidate discovery (default 256)")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("sample_seed")
                        .long("seed")
                        .value_name("U64")
                        .help("RNG seed for candidate discovery (default 0)")
                        .action(clap::ArgAction::Set),
                )
                .add_bool_arg(
                    "exclude_structural_pir_nodes",
                    "Exclude structural PIR nodes (default true)",
                )
                .arg(
                    clap::Arg::new("max_proofs")
                        .long("max-proofs")
                        .value_name("N")
                        .help("Limit number of candidates to prove (0 = no limit)")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("gate_formal_backend")
                        .long("gate-formal-backend")
                        .value_name("BACKEND")
                        .help("Formal backend for gate-level proof steps (default: cadical)")
                        .value_parser(["cadical", "z3", "ir"])
                        .default_value("cadical")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("print")
                        .long("print")
                        .value_name("N")
                        .help("Print the first N per-candidate proof results (default 0)")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("print_mappings")
                        .long("print-mappings")
                        .value_name("N")
                        .help("Print PIR nodes with proved bit mappings (default: no limit; 0 = no limit)")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("output_json")
                        .long("output-json")
                        .value_name("PATH")
                        .help("Write a JSON report with the proved correspondences to PATH")
                        .action(clap::ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("ir-fn-autocov")
                .about("Runs coverage-guided corpus growth for an IR function and writes interesting tuples to an .irvals file")
                .arg(
                    clap::Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .add_ir_top_arg(false)
                .arg(
                    clap::Arg::new("corpus_file")
                        .long("corpus-file")
                        .value_name("CORPUS_FILE")
                        .help("Newline-delimited positional or named .irvals corpus file to append to")
                        .required(true)
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("seed")
                        .long("seed")
                        .value_name("SEED")
                        .help("PRNG seed")
                        .value_parser(clap::value_parser!(u64))
                        .default_value("0")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("max_iters")
                        .long("max-iters")
                        .value_name("MAX_ITERS")
                        .help("Maximum number of candidates to evaluate (omit to run until interrupted)")
                        .value_parser(clap::value_parser!(u64))
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("max_corpus_len")
                        .long("max-corpus-len")
                        .value_name("MAX_CORPUS_LEN")
                        .help("Stop successfully once the replayed/seeded/discovered corpus reaches this size")
                        .value_parser(clap::value_parser!(usize))
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("progress_every")
                        .long("progress-every")
                        .value_name("N")
                        .help("Emit progress every N iterations (0 disables periodic progress lines)")
                        .value_parser(clap::value_parser!(u64))
                        .default_value("10000")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("threads")
                        .long("threads")
                        .value_name("THREADS")
                        .help("Number of worker threads to use for candidate evaluation")
                        .value_parser(clap::value_parser!(usize))
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("seed_two_hot_max_bits")
                        .long("seed-two-hot-max-bits")
                        .value_name("BITS")
                        .help("Upper bit-width bound for two-hot structured seeds")
                        .value_parser(clap::value_parser!(usize))
                        .default_value("4096")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("no_mux_space")
                        .long("no-mux-space")
                        .value_name("BOOL")
                        .help("Disable printing the full mux-space summary at startup")
                        .value_parser(["true", "false"])
                        .default_value("false")
                        .num_args(1)
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("seed_structured")
                        .long("seed-structured")
                        .value_name("BOOL")
                        .help("Seed with structured patterns (all-zeros/ones/one-hot/two-hot)")
                        .value_parser(["true", "false"])
                        .default_value("true")
                        .num_args(1)
                        .action(clap::ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("ir-fn-generate-inputs")
                .about("Generates typed input tuples for an IR function")
                .arg(
                    clap::Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .add_ir_top_arg(false)
                .arg(
                    clap::Arg::new("count")
                        .long("count")
                        .value_name("COUNT")
                        .help("Number of input tuples to generate")
                        .value_parser(clap::value_parser!(usize))
                        .default_value("1")
                        .num_args(1)
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("seed")
                        .long("seed")
                        .value_name("SEED")
                        .help("PRNG seed")
                        .value_parser(clap::value_parser!(u64))
                        .default_value("0")
                        .num_args(1)
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("float_param")
                        .long("float-param")
                        .value_name("PARAM=FORMAT:DISTRIBUTION")
                        .help("Override one top-level float parameter with a distribution, e.g. x=fp32:gaussian(mean=3.2,stddev=3.0)")
                        .num_args(1)
                        .action(clap::ArgAction::Append),
                ),
        )
        .subcommand(ir_hoist::command())
        .subcommand(ir_block_eval::command())
        .subcommand(
            clap::Command::new("ir-fn-eval")
                .about("Interprets an IR function with the provided argument tuple")
                .arg(
                    clap::Arg::new("ir_file")
                        .help("Path to the IR file")
                        .required(true)
                        .index(1),
                )
                .arg(
                    clap::Arg::new("entry_fn")
                        .help("Name of the function to invoke")
                        .required(true)
                        .index(2),
                )
                .arg(
                    clap::Arg::new("arg_tuple")
                        .help("Tuple of typed IR values for the function arguments")
                        .required(true)
                        .index(3),
                )
        )
        .subcommand(
            clap::Command::new("ir-fn-node-count")
                .about("Prints the node count for an IR function (excluding the reserved Nil node)")
                .arg(
                    clap::Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .add_ir_top_arg(false),
        )
        .subcommand(
            clap::Command::new("ir-fn-node-count-corpus")
                .about("Prints '<path>: <node-count>' for all .ir files under a corpus directory")
                .arg(
                    clap::Arg::new("corpus_dir")
                        .help("Root directory to recursively scan for .ir files")
                        .required(true)
                        .index(1),
                )
                .add_ir_top_arg(false)
                .add_bool_arg(
                    "ignore-parse-errors",
                    "Whether to skip IR files that fail to parse/validate/top-select (default true)",
                )
                .arg(
                    clap::Arg::new("max-files")
                        .long("max-files")
                        .value_name("N")
                        .help("Optional cap on number of .ir files to process after sorting (0 means no cap)")
                        .action(clap::ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("ir-fn-structural-hash")
                .about("Prints a rename-insensitive structural hash for an IR function")
                .arg(
                    clap::Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .add_ir_top_arg(false)
                .add_bool_arg("json", "Output in JSON format"),
        )
        .subcommand(
            clap::Command::new("ir-fn-to-json")
                .about("Emits the selected IR function as JSON (including PIR text)")
                .arg(
                    clap::Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .add_ir_top_arg(false),
        )
        .subcommand(
            clap::Command::new("xls-ir-fn-to-z3-smtlib")
                .about("Emits Z3 SMT-LIB text for a selected XLS IR function")
                .arg(
                    clap::Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .add_ir_top_arg(true),
        )
        .subcommand(
            clap::Command::new("ir-fn-cone-extract")
                .args(common::ir_output_args())
                .about("Extracts the backward cone feeding a selected node down to primary inputs (function parameters)")
                .arg(
                    clap::Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .arg(
                    clap::Arg::new("sink")
                        .help("Sink node selector: node name (e.g. 'my_node') or id/text_id (e.g. '123' or 'and.123')")
                        .required(true)
                        .index(2),
                )
                .add_ir_top_arg(false)
                .add_bool_arg(
                    "emit_pos_data",
                    "Whether to retain position metadata (pos=...) and file_number table in the extracted cone",
                ),
        )
        .subcommand(
            clap::Command::new("ir-fn-mffcs")
                .args(common::ir_output_args())
                .about("Extracts ranked MFFCs (maximal fanout-free cones) from an IR function and writes selected cones to an output directory")
                .arg(
                    clap::Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .add_ir_top_arg(false)
                .arg(
                    clap::Arg::new("output_dir")
                        .long("output_dir")
                        .value_name("DIR")
                        .help("Directory to write extracted MFFC packages as ${sha256}.ir")
                        .required(true)
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("max_mffcs")
                        .long("max_mffcs")
                        .value_name("N")
                        .help("Optional cap on emitted MFFCs after ranking (0 means no cap)")
                        .default_value("200")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("min_internal_non_literal")
                        .long("min_internal_non_literal")
                        .value_name("N")
                        .help("Minimum non-literal internal-node count required to keep a candidate")
                        .default_value("4")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("max_frontier_non_literal")
                        .long("max_frontier_non_literal")
                        .value_name("N")
                        .help("Optional cap on non-literal frontier size (0 means no cap)")
                        .default_value("0")
                        .action(clap::ArgAction::Set),
                )
                .add_bool_arg(
                    "emit_pos_data",
                    "Whether to retain position metadata (pos=...) and file_number table in emitted cones",
                )
                .arg(
                    clap::Arg::new("manifest_jsonl")
                        .long("manifest_jsonl")
                        .value_name("PATH")
                        .help("Optional path for JSONL manifest output (default: <output_dir>/manifest.jsonl)")
                        .action(clap::ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("ir-fn-rm-asserts")
                .args(common::ir_output_args())
                .about("Removes assert operations from one IR function and DCEs the result")
                .arg(
                    clap::Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .add_ir_top_arg(false),
        )
        .subcommand(
            clap::Command::new("ir-strip-pos-data")
                .args(common::ir_output_args())
                .about("Reads an .ir file and emits the same IR with all position data removed (file table and pos= attributes)")
                .arg(
                    clap::Arg::new("ir_file")
                        .help("Path to the IR file")
                        .required(true)
                        .index(1),
                ),
        )
        .subcommand(
            clap::Command::new("ir-bool-cones")
                .args(common::ir_output_args())
                .about("Extracts all k-feasible boolean cones (cuts with frontier <= K) feeding bits[1] nodes and writes them to an output directory")
                .arg(
                    clap::Arg::new("ir_input_file")
                        .help("The input IR file")
                        .required(true)
                        .index(1),
                )
                .add_ir_top_arg(false)
                .arg(
                    clap::Arg::new("k")
                        .long("k")
                        .value_name("N")
                        .help("Maximum frontier size (K) for cuts; literals do not count toward K; tuples/arrays count by shape (e.g. a 3-tuple leaf costs 3)")
                        .required(true)
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("output_dir")
                        .long("output_dir")
                        .value_name("DIR")
                        .help("Directory to write extracted cone packages as ${sha256}.ir")
                        .required(true)
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("max_cuts_per_node")
                        .long("max_cuts_per_node")
                        .value_name("N")
                        .help("Safety cap: maximum number of cuts retained per IR node during enumeration")
                        .default_value("2048")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("max_cones")
                        .long("max_cones")
                        .value_name("N")
                        .help("Optional cap: stop after emitting N cones (0 means no cap)")
                        .default_value("0")
                        .action(clap::ArgAction::Set),
                )
                .add_bool_arg(
                    "emit_pos_data",
                    "Whether to retain position metadata (pos=...) and file_number table in emitted cones",
                )
                .arg(
                    clap::Arg::new("manifest_jsonl")
                        .long("manifest_jsonl")
                        .value_name("PATH")
                        .help("Optional path for JSONL manifest output (default: <output_dir>/manifest.jsonl)")
                        .action(clap::ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("run-verilog-pipeline")
                .about("Runs a SystemVerilog pipeline via iverilog with a single input value")
                .long_about("Runs a SystemVerilog pipeline simulation using iverilog.\n\nUsage: xlsynth-driver run-verilog-pipeline <SV_PATH> [INPUT_VALUE]\n  SV_PATH: Path to SystemVerilog file (or '-' for stdin)\n  INPUT_VALUE: XLS IR typed value (e.g., 'bits[32]:5', 'tuple(bits[8]:1, bits[16]:2)')\n               If not provided, zero values will be used and displayed.")
                .arg(
                    Arg::new("input_valid_signal")
                        .long("input_valid_signal")
                        .value_name("NAME")
                        .help("Input-valid signal name"),
                )
                .arg(
                    Arg::new("output_valid_signal")
                        .long("output_valid_signal")
                        .value_name("NAME")
                        .help("Output-valid signal name"),
                )
                .arg(
                    Arg::new("reset")
                        .long("reset")
                        .value_name("NAME")
                        .help("Reset signal name"),
                )
                .add_bool_arg("reset_active_low", "Reset is active low")
                .arg(
                    Arg::new("clk")
                        .long("clk")
                        .value_name("NAME")
                        .help("Clock signal name for the DUT (default 'clk')"),
                )
                .arg(
                    Arg::new("latency")
                        .long("latency")
                        .value_name("CYCLES")
                        .help("Latency in cycles (required if output_valid_signal is not provided)"),
                )
                .arg(
                    Arg::new("waves")
                        .long("waves")
                        .value_name("PATH")
                        .help("Write VCD dump to PATH"),
                )
                .arg(
                    Arg::new("sv_path")
                        .help("Path to SystemVerilog pipeline source (use '-' for stdin)")
                        .required(true)
                        .index(1),
                )
                .arg(
                    Arg::new("input_value")
                        .help("XLS IR typed value used as input (e.g., 'bits[32]:5', 'tuple(bits[8]:1, bits[16]:2)'). If not provided, zero values will be used.")
                        .required(false)
                        .index(2),
                ),
        )
        .subcommand(
            clap::Command::new("prove-quickcheck")
                .about("Prove that DSLX #[quickcheck] functions always return true")
                .add_dslx_input_args(false)
                .arg(
                    clap::Arg::new("tactic_json")
                        .long("tactic_json")
                        .value_name("PATH")
                        .help("Path to a tactic script as a JSON array of steps. When present, uses the tactic-based prover instead of direct QuickCheck proving.")
                        .conflicts_with("tactic_jsonl"),
                )
                .arg(
                    clap::Arg::new("tactic_jsonl")
                        .long("tactic_jsonl")
                        .value_name("PATH")
                        .help("Path to a tactic script as JSONL (one JSON object per line). When present, uses the tactic-based prover instead of direct QuickCheck proving.")
                        .conflicts_with("tactic_json"),
                )
                .arg(
                    clap::Arg::new("test_filter")
                        .long("test_filter")
                        .value_name("FILTER")
                        .help("Regular expression; prove only quickcheck functions whose name fully matches the pattern"),
                )
                .arg(solver_arg("Select solver backend"))
                .arg(
                    clap::Arg::new("opt")
                        .long("opt")
                        .value_parser(clap::value_parser!(bool))
                        .default_value("true")
                        .action(clap::ArgAction::Set)
                        .conflicts_with_all(["tactic_json", "tactic_jsonl"])
                        .help("Run XLS IR optimization before direct proofs. Use --opt=false to disable (required with --uf); external toolchain proofs always optimize."),
                )
                .arg(
                    clap::Arg::new("assertion_semantics")
                        .long("assertion-semantics")
                        .value_name("SEM")
                        .help("Assertion semantics")
                        .value_parser(clap::value_parser!(QuickCheckAssertionSemantics))
                        .default_value("never")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("assert_label_filter")
                        .long("assert-label-filter")
                        .value_name("REGEX")
                        .help("Include only assertions whose label matches this regex (use `|` to combine labels)")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("output_json")
                        .long("output_json")
                        .value_name("PATH")
                        .help("Write the JSON result to PATH")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("uf")
                        .long("uf")
                        .value_name("func_name:uf_name")
                        .help("Treat DSLX function as uninterpreted: format <func_name>:<uf_name> (repeatable). Functions sharing the same uf_name are assumed equivalent; assertions inside them are ignored.")
                        .action(clap::ArgAction::Append),
                ),
        )
        .subcommand(
            clap::Command::new("prove-enum-in-bound")
                .about("Prove that target functions receive in-bound enum arguments when invoked from a DSLX top")
                .add_dslx_input_args(true)
                .arg(
                    clap::Arg::new("target")
                        .long("target")
                        .value_name("FUNCTION")
                        .help("Target function whose enum parameters must remain in-bound (repeatable)")
                        .required(true)
                        .action(clap::ArgAction::Append),
                )
                .arg(solver_arg("Select solver backend"))
                .arg(
                    clap::Arg::new("output_json")
                        .long("output_json")
                        .value_name("PATH")
                        .help("Write the JSON result to PATH")
                        .action(clap::ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("prover")
                .about("Run a prover plan with a process-based scheduler")
                .arg(
                    clap::Arg::new("cores")
                        .long("cores")
                        .value_name("N")
                        .help("Maximum concurrent processes to run")
                        .default_value("1")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("plan_json_file")
                        .long("plan_json_file")
                        .value_name("PATH_OR_-")
                        .help("Path to ProverPlan JSON file or '-' for stdin")
                        .required(true)
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("output_json")
                        .long("output_json")
                        .value_name("PATH")
                        .help("Write the overall result to PATH as JSON {\"success\": <bool>}")
                        .action(clap::ArgAction::Set),
                ),
        )
        .subcommand(
            clap::Command::new("dslx-equiv")
                .about("Checks if two DSLX functions are equivalent")
                .arg(
                    clap::Arg::new("lhs_dslx_file")
                        .help("The left-hand side DSLX file")
                        .required(true)
                        .index(1),
                )
                .arg(
                    clap::Arg::new("rhs_dslx_file")
                        .help("The right-hand side DSLX file")
                        .required(true)
                        .index(2),
                )
                .arg(
                    clap::Arg::new("tactic_json")
                        .long("tactic_json")
                        .value_name("PATH")
                        .help("Path to a tactic script as a JSON array of steps. When present, uses the tactic-based prover instead of direct equivalence.")
                        .conflicts_with("tactic_jsonl"),
                )
                .arg(
                    clap::Arg::new("tactic_jsonl")
                        .long("tactic_jsonl")
                        .value_name("PATH")
                        .help("Path to a tactic script as JSONL (one JSON object per line). When present, uses the tactic-based prover instead of direct equivalence.")
                        .conflicts_with("tactic_json"),
                )
                .arg(
                    clap::Arg::new("dslx_top")
                        .long("dslx_top")
                        .value_name("TOP")
                        .help("Shared top-level function name (applies to both LHS and RHS if provided)"),
                )
                .arg(
                    clap::Arg::new("lhs_dslx_top")
                        .long("lhs_dslx_top")
                        .value_name("LHS_TOP")
                        .help("Top-level function name for the LHS DSLX file"),
                )
                .arg(
                    clap::Arg::new("rhs_dslx_top")
                        .long("rhs_dslx_top")
                        .value_name("RHS_TOP")
                        .help("Top-level function name for the RHS DSLX file"),
                )
                .arg(
                    clap::Arg::new("dslx_path")
                        .long("dslx_path")
                        .value_name("DSLX_PATH_SEMI_SEPARATED")
                        .help("Semi-separated search paths for DSLX modules"),
                )
                .arg(
                    clap::Arg::new("dslx_stdlib_path")
                        .long("dslx_stdlib_path")
                        .value_name("DSLX_STDLIB_PATH")
                        .help("Path to the DSLX standard library"),
                )
                .arg(solver_arg(
                    "Use the specified solver for equivalence checking",
                ))
                .add_bool_arg(
                    "flatten_aggregates",
                    "Flatten tuple and array types to bits for equivalence checking",
                )
                .arg(
                    clap::Arg::new("drop_params")
                        .long("drop_params")
                        .value_name("CSV")
                        .help("Comma-separated list of parameter names to drop prior to equivalence checking"),
                )
                .arg(
                    clap::Arg::new("parallelism_strategy")
                        .long("parallelism-strategy")
                        .value_name("STRATEGY")
                        .help("Parallelism strategy")
                        .value_parser(["single-threaded", "output-bits", "input-bit-split"])
                        .default_value("single-threaded")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("assertion_semantics")
                        .long("assertion-semantics")
                        .value_name("SEMANTICS")
                        .help("Assertion semantics")
                        .value_parser(["ignore", "never", "same", "assume", "implies"])
                        .default_value("ignore")
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("assert_label_filter")
                        .long("assert-label-filter")
                        .value_name("REGEX")
                        .help("Include only assertions whose label matches this regex (use `|` to combine labels)")
                        .action(clap::ArgAction::Set),
                )
                .add_bool_arg(
                    "lhs_fixed_implicit_activation",
                    "Fix the implicit activation bit to true for the LHS IR, useful when only LHS or RHS has implicit token",
                )
                .add_bool_arg(
                    "rhs_fixed_implicit_activation",
                    "Fix the implicit activation bit to true for the RHS IR, useful when only LHS or RHS has implicit token",
                )
                .add_bool_arg(
                    "assume-enum-in-bound",
                    "Constrain enum-typed parameters to their defined values during equivalence proving",
                )
                .arg(
                    clap::Arg::new("lhs_uf")
                        .long("lhs_uf")
                        .value_name("func_name:uf_name")
                        .help("Treat LHS DSLX function as uninterpreted: format <func_name>:<uf_name> (repeatable). Mappings to the same uf_name across sides are assumed equivalent; assertions inside them are ignored.")
                        .action(clap::ArgAction::Append),
                )
                .arg(
                    clap::Arg::new("rhs_uf")
                        .long("rhs_uf")
                        .value_name("func_name:uf_name")
                        .help("Treat RHS DSLX function as uninterpreted: format <func_name>:<uf_name> (repeatable). Mappings to the same uf_name across sides are assumed equivalent; assertions inside them are ignored.")
                        .action(clap::ArgAction::Append),
                )
                .arg(
                    clap::Arg::new("output_json")
                        .long("output_json")
                        .value_name("PATH")
                        .help("Write the JSON result to PATH")
                        .action(clap::ArgAction::Set),
                )
        )
        .subcommand(
            clap::Command::new("gv-instance-csv")
                .about("Emit a .csv.gz file listing all instance_name,cell_type pairs in a gate-level netlist.")
                .arg(
                    clap::Arg::new("input")
                        .long("input")
                        .value_name("INPUT_NETLIST")
                        .help("Path to the input gate-level netlist (text)")
                        .required(true)
                        .action(clap::ArgAction::Set),
                )
                .arg(
                    clap::Arg::new("output")
                        .long("output")
                        .value_name("OUTPUT_CSV_GZ")
                        .help("Path to output .csv.gz file")
                        .required(true)
                        .action(clap::ArgAction::Set),
                )
        );

    let matches = cmd.get_matches();
    // Exporting bundled sources needs no project or toolchain configuration.
    if let Some(subm) = matches.subcommand_matches("export-bx-stdlib") {
        if let Err(error) = bx::export_bx_stdlib(subm) {
            report_cli_error_and_exit(&format!("{error:#}"), Some("export-bx-stdlib"), vec![]);
        }
        return;
    }

    // Validate even when no optional IR output was requested.
    if let Some((_, args)) = matches.subcommand()
        && args.try_contains_id("extension-lowering").unwrap_or(false)
    {
        common::parse_ir_format(args);
    }

    let start = std::time::Instant::now();
    let config = read_toolchain_config(matches.get_one::<String>("toolchain").map(String::as_str))
        .unwrap_or_else(|error| match matches.subcommand() {
            Some(("prover", args)) => prover::fail_and_exit(
                args.get_one::<String>("output_json").map(String::as_str),
                "toolchain",
                "Failed to load toolchain configuration",
                &error,
                &[],
            ),
            Some((command, args))
                if matches!(
                    command,
                    "ir-equiv" | "dslx-equiv" | "prove-quickcheck" | "dslx-fn-prove-assertions"
                ) =>
            {
                proofs::report_setup_error(
                    start,
                    args.get_one::<String>("output_json").map(String::as_str),
                    command,
                    &error,
                )
            }
            _ => report_cli_error_and_exit(&error, None, vec![]),
        });

    match matches.subcommand() {
        Some(("gv-instance-csv", subm)) => {
            if let Err(e) = gv_instance_csv::do_gv_instance_csv(subm) {
                eprintln!("error in gv-instance-csv: {e}");
                std::process::exit(1);
            }
        }
        Some(("dslx2pipeline", subm)) => {
            dslx2pipeline::handle_dslx2pipeline(subm, &config);
        }
        Some(("dslx-stitch-pipeline", subm)) => {
            dslx_stitch_pipeline::handle_dslx_stitch_pipeline(subm, &config);
        }
        Some(("dslx-stitch-g8r-pipeline", subm)) => {
            dslx_stitch_g8r_pipeline::handle_dslx_stitch_g8r_pipeline(subm, &config);
        }
        Some(("stitch-check-vectors", subm)) => {
            if let Err(error) = stitch_check_vectors::handle(subm) {
                report_cli_error_and_exit(
                    &format!("{error:#}"),
                    Some("stitch-check-vectors"),
                    vec![],
                );
            }
        }
        Some(("stitch-equiv", subm)) => {
            if let Err(error) = stitch_equiv::handle(subm) {
                report_cli_error_and_exit(&format!("{error:#}"), Some("stitch-equiv"), vec![]);
            }
        }
        Some(("g8r-stitch-pipeline", subm)) => {
            if let Err(e) = g8r_stitch_pipeline::handle_g8r_stitch_pipeline(subm) {
                report_cli_error::report_cli_error_and_exit(
                    &e,
                    Some("g8r-stitch-pipeline"),
                    vec![],
                );
            }
        }
        Some(("dslx2ir", subm)) => {
            dslx2ir::handle_dslx2ir(subm, &config);
        }
        Some(("bx2ir", subm)) => {
            if let Err(error) = bx::bx2ir(subm, &config) {
                report_cli_error_and_exit(&format!("{error:#}"), Some("bx2ir"), vec![]);
            }
        }
        Some(("bx-to-lean", subm)) => {
            if let Err(error) = bx::bx_to_lean(subm, &config) {
                report_cli_error_and_exit(&format!("{error:#}"), Some("bx-to-lean"), vec![]);
            }
        }
        Some(("bx-extern-to-lean", subm)) => {
            if let Err(error) = bx::extern_to_lean(subm, &config) {
                report_cli_error_and_exit(&format!("{error:#}"), Some("bx-extern-to-lean"), vec![]);
            }
        }
        Some(("bx-verify-ir", subm)) => {
            if let Err(error) = bx::verify_ir(subm, &config) {
                report_cli_error_and_exit(&format!("{error:#}"), Some("bx-verify-ir"), vec![]);
            }
        }
        Some(("ir-block-to-lean", subm)) => {
            if let Err(error) = ir_block_to_lean::handle(subm) {
                report_cli_error_and_exit(&format!("{error:#}"), Some("ir-block-to-lean"), vec![]);
            }
        }
        Some(("bx2gv", subm)) => {
            if let Err(error) = bx::bx2gv(subm, &config) {
                report_cli_error_and_exit(&format!("{error:#}"), Some("bx2gv"), vec![]);
            }
        }
        Some(("bx-test", subm)) => {
            if let Err(error) = bx::bx_test(subm, &config) {
                report_cli_error_and_exit(&format!("{error:#}"), Some("bx-test"), vec![]);
            }
        }
        Some(("bx-prove-invariant", subm)) => {
            if let Err(error) = bx::bx_prove_invariant(subm, &config) {
                report_cli_error_and_exit(
                    &format!("{error:#}"),
                    Some("bx-prove-invariant"),
                    vec![],
                );
            }
        }
        Some(("bx-prove-validity", subm)) => {
            if let Err(error) = bx::bx_prove_validity(subm, &config) {
                report_cli_error_and_exit(&format!("{error:#}"), Some("bx-prove-validity"), vec![]);
            }
        }
        Some(("bx-analyze-resets", subm)) => {
            if let Err(error) = bx::bx_analyze_resets(subm, &config) {
                report_cli_error_and_exit(&format!("{error:#}"), Some("bx-analyze-resets"), vec![]);
            }
        }
        Some(("bx-prove-quickcheck", subm)) => {
            if let Err(error) = bx::bx_prove_quickcheck(subm, &config) {
                report_cli_error_and_exit(
                    &format!("{error:#}"),
                    Some("bx-prove-quickcheck"),
                    vec![],
                );
            }
        }
        Some(("dslx-specialize", subm)) => {
            dslx_specialize::handle_dslx_specialize(subm, &config);
        }
        Some(("ir2opt", subm)) => {
            ir2opt::handle_ir2opt(subm, &config);
        }
        Some(("ir-inline", subm)) => {
            ir_inline::handle_ir_inline(subm, &config);
        }
        Some(("ir-mcmc-opt", subm)) => {
            ir_mcmc_opt::handle_ir_mcmc_opt(subm);
        }
        Some(("ir-mcmc-minimize", subm)) => {
            ir_mcmc_minimize::handle_ir_mcmc_minimize(subm);
        }
        Some(("ir2pipeline", subm)) => {
            ir2pipeline::handle_ir2pipeline(subm, &config);
        }
        Some(("dslx2sv-types", subm)) => {
            dslx2sv_types::handle_dslx2sv_types(subm, &config);
        }
        Some(("dslx-fn-eval", subm)) => {
            dslx_fn_eval::handle_dslx_fn_eval(subm, &config);
        }
        Some(("dslx-fn-prove-assertions", subm)) => {
            dslx_fn_prove_assertions::handle_dslx_fn_prove_assertions(subm, &config);
        }
        Some(("dslx-show", subm)) => {
            dslx_show::handle_dslx_show(subm, &config);
        }
        Some(("dslx-list-fns", subm)) => {
            dslx_list_fns::handle_dslx_list_fns(subm, &config);
        }
        Some(("dslx-g8r-stats", subm)) => {
            dslx_g8r_stats::handle_dslx_g8r_stats(subm, &config);
        }
        Some(("ir2delayinfo", subm)) => {
            ir2delayinfo::handle_ir2delayinfo(subm, &config);
        }
        Some(("ir-equiv", subm)) => {
            ir_equiv::handle_ir_equiv(subm, &config);
        }
        Some(("ir-equiv-blocks", subm)) => {
            ir_equiv_blocks::handle_ir_equiv_blocks(subm, &config);
        }
        Some(("ir-prove-operand-gate", subm)) => {
            ir_prove_operand_gate::handle_ir_prove_operand_gate(subm);
        }
        Some(("ir-toggle-hotspots", subm)) => {
            ir_toggle_hotspots::handle_ir_toggle_hotspots(subm);
        }
        Some(("aig-toggle-hotspots", subm)) => {
            aig_toggle_hotspots::handle_aig_toggle_hotspots(subm);
        }
        Some(("dslx-equiv", subm)) => {
            dslx_equiv::handle_dslx_equiv(subm, &config);
        }
        Some(("ir-ged", subm)) => {
            ir_ged::handle_ir_ged(subm, &config);
        }
        Some(("ir-fn-to-block", subm)) => {
            ir_fn_to_block::handle_ir_fn_to_block(subm, &config);
        }
        Some(("ir-fn-to-dslx", subm)) => {
            ir_fn_to_dslx::handle_ir_fn_to_dslx(subm, &config);
        }
        Some(("ir-structural-similarity", subm)) => {
            ir_structural_similarity::handle_ir_structural_similarity(subm, &config);
        }
        Some(("ir-localized-eco", subm)) => {
            ir_localized_eco::handle_ir_localized_eco(subm, &config);
        }
        Some(("ir-query", subm)) => {
            ir_query::handle_ir_query(subm, &config);
        }
        Some(("ir-rewrite", subm)) => {
            ir_rewrite::handle_ir_rewrite(subm, &config);
        }
        Some(("ir-query-corpus", subm)) => {
            ir_query_corpus::handle_ir_query_corpus(subm, &config);
        }
        Some(("ir-op-histo-corpus", subm)) => {
            ir_op_histo::handle_ir_op_histo_corpus(subm, &config);
        }
        Some(("ir-op-histo", subm)) => {
            ir_op_histo::handle_ir_op_histo(subm, &config);
        }
        Some(("ir-round-trip", subm)) => {
            ir_round_trip::handle_ir_round_trip(subm);
        }
        Some(("ir-annotate-ranges", subm)) => {
            ir_annotate_ranges::handle_ir_annotate_ranges(subm, &config);
        }
        Some(("ir-prep-for-gates", subm)) => {
            ir2gates::handle_ir_prep_for_gates(subm, &config);
        }
        Some(("ir2gates", subm)) => {
            ir2gates::handle_ir2gates(subm, &config);
        }
        Some(("ir2g8r", subm)) => {
            ir2gates::handle_ir2g8r(subm, &config);
        }
        Some(("g8r-optimize", subm)) => {
            if let Err(error) = g8r_optimize::handle_g8r_optimize(subm) {
                report_cli_error::report_cli_error_and_exit(&error, Some("g8r-optimize"), vec![]);
            }
        }
        Some(("dslx2pipeline-eco", subm)) => {
            dslx2pipeline_eco::handle_dslx2pipeline_eco(subm, &config);
        }
        Some(("lib2proto", subm)) => {
            if let Err(error) = lib2proto::handle_lib2proto(subm) {
                report_cli_error_and_exit(&error, Some("lib2proto"), vec![]);
            }
        }
        Some(("liberty-proto-info", subm)) => {
            if let Err(e) = liberty_proto_info::handle_liberty_proto_info(subm) {
                eprintln!("liberty-proto-info error: {e}");
                std::process::exit(1);
            }
        }
        Some(("lib-query", subm)) => {
            lib_query::handle_lib_query(subm, &config);
        }
        Some(("block2fn", subm)) => {
            block2fn::handle_block2fn(subm, &config);
        }
        Some(("ir-hoist", subm)) => {
            if let Err(error) = ir_hoist::run(subm) {
                report_cli_error_and_exit(&format!("{error:#}"), Some("ir-hoist"), vec![]);
            }
        }
        Some(("block2sv", subm)) => {
            if let Err(error) = block2sv::handle_block2sv(subm) {
                eprintln!("error: {error:#}");
                std::process::exit(1);
            }
        }
        Some(("gv2block", subm)) => {
            gv2block::handle_gv2block(subm);
        }
        Some(("gv2pb", subm)) => {
            if let Err(error) = gv_proto::handle_gv2pb(subm) {
                report_cli_error_and_exit(&format!("{error:#}"), Some("gv2pb"), vec![]);
            }
        }
        Some(("pb2gv", subm)) => {
            if let Err(error) = gv_proto::handle_pb2gv(subm) {
                report_cli_error_and_exit(&format!("{error:#}"), Some("pb2gv"), vec![]);
            }
        }
        Some(("gv2ir", subm)) => {
            gv2ir::handle_gv2ir(subm);
        }
        Some(("gv2aig", subm)) => {
            netlist2aig::handle_gv2aig(subm);
        }
        Some(("gv2g8r", subm)) => {
            if let Err(error) = netlist2aig::handle_gv2g8r(subm) {
                report_cli_error::report_cli_error_and_exit(&error, Some("gv2g8r"), vec![]);
            }
        }
        Some(("ugv2aig", subm)) => {
            netlist2aig::handle_ugv2aig(subm);
        }
        Some(("gv-eval", subm)) => {
            if let Err(e) = gv_eval::handle_gv_eval(subm) {
                eprintln!("gv-eval error: {e}");
                std::process::exit(1);
            }
        }
        Some(("aig-tech-map", subm)) => {
            aig_tech_map::handle_aig_tech_map(subm);
        }
        Some(("gv-sta", subm)) => {
            gv_sta::handle_gv_sta(subm);
        }
        Some(("gv-area", subm)) => {
            gv_area::handle_gv_area(subm);
        }
        Some(("gv-stats", subm)) => {
            gv_stats::handle_gv_stats(subm);
        }
        Some(("gv-read-stats", subm)) => {
            gv_read_stats::handle_gv_read_stats(subm);
        }
        Some(("gv-dump-cone", subm)) => {
            gv_dump_cone::handle_gv_dump_cone(subm);
        }
        Some(("g8r2gv", subm)) => {
            if let Err(e) = g8r2gv::handle(subm) {
                report_cli_error::report_cli_error_and_exit(&e, Some("g8r2gv"), vec![]);
            }
        }
        Some(("ir-fn-to-lean", subm)) => {
            if let Err(e) = ir_fn_to_lean::handle(subm) {
                report_cli_error::report_cli_error_and_exit(&e, Some("ir-fn-to-lean"), vec![]);
            }
        }
        Some(("g8r-lean-prepare", subm)) => {
            if let Err(e) = g8r_lean::handle_prepare(subm) {
                report_cli_error::report_cli_error_and_exit(&e, Some("g8r-lean-prepare"), vec![]);
            }
        }
        Some(("ir-fn-lean-prepare", subm)) => {
            if let Err(e) = ir_fn_to_lean::handle_prepare(subm) {
                report_cli_error::report_cli_error_and_exit(&e, Some("ir-fn-lean-prepare"), vec![]);
            }
        }
        Some((name @ ("g8r-lean-check" | "ir-fn-lean-check"), subm)) => {
            if let Err(e) = g8r_lean::handle_check(subm, name == "ir-fn-lean-check") {
                report_cli_error::report_cli_error_and_exit(&e, Some(name), vec![]);
            }
        }
        Some(("gv-resize", subm)) => {
            if let Err(e) = gv_resize::handle(subm) {
                report_cli_error::report_cli_error_and_exit(&e, Some("gv-resize"), vec![]);
            }
        }
        Some(("g8r2ugv", subm)) => {
            if let Err(e) = g8r2ugv::handle_g8r2ugv(subm) {
                report_cli_error::report_cli_error_and_exit(&e, None, vec![]);
            }
        }
        Some(("g8r2blif", subm)) => {
            if let Err(e) = g8r2blif::handle_g8r2blif(subm) {
                report_cli_error::report_cli_error_and_exit(&e, Some("g8r2blif"), vec![]);
            }
        }
        Some(("blif2g8r", subm)) => {
            if let Err(e) = blif2g8r::handle_blif2g8r(subm) {
                report_cli_error::report_cli_error_and_exit(&e, Some("blif2g8r"), vec![]);
            }
        }
        Some(("aig2ugv", subm)) => {
            if let Err(e) = aig2ugv::handle_aig2ugv(subm) {
                report_cli_error::report_cli_error_and_exit(&e, Some("aig2ugv"), vec![]);
            }
        }
        Some(("g8r2ir-block", subm)) => {
            if let Err(e) = g8r2ir_block::handle_g8r2ir_block(subm) {
                report_cli_error::report_cli_error_and_exit(&e, Some("g8r2ir-block"), vec![]);
            }
        }
        Some(("g8r2ir-fn", subm)) => {
            if let Err(e) = g8r2ir_fn::handle_g8r2ir_fn(subm) {
                report_cli_error::report_cli_error_and_exit(&e, Some("g8r2ir-fn"), vec![]);
            }
        }
        Some(("g8r-area-table", subm)) => {
            g8r_table::handle_g8r_area_table(subm, &config);
        }
        Some(("g8r-critical-path-table", subm)) => {
            g8r_table::handle_g8r_critical_path_table(subm, &config);
        }
        Some(("g8r-equiv", subm)) => {
            g8r_equiv::handle_g8r_equiv(subm, &config);
        }
        Some(("g8r-ir-equiv", subm)) => {
            g8r_ir_equiv::handle_g8r_ir_equiv(subm, &config);
        }
        Some(("g8r-eval", subm)) => {
            if let Err(e) = g8r_eval::handle_g8r_eval(subm) {
                eprintln!("g8r-eval error: {e}");
                std::process::exit(1);
            }
        }
        Some(("aig-equiv", subm)) => {
            aig_equiv::handle_aig_equiv(subm, &config);
        }
        Some(("aig2ir", subm)) => {
            aig2ir::handle_aig2ir(subm, &config);
        }
        Some(("aig-eval", subm)) => {
            aig_eval::handle_aig_eval(subm, &config);
        }
        Some(("aig-ir-equiv", subm)) => {
            aig_ir_equiv::handle_aig_ir_equiv(subm, &config);
        }
        Some(("aig-stats", subm)) => {
            aig_stats::handle_aig_stats(subm, &config);
        }
        Some(("ir-aig-sharing", subm)) => {
            ir_aig_sharing::handle_ir_aig_sharing(subm, &config);
        }
        Some(("run-verilog-pipeline", subm)) => {
            run_verilog_pipeline::handle_run_verilog_pipeline(subm);
        }
        Some(("ir-strip-pos-data", subm)) => {
            ir_strip_pos_data::handle_ir_strip_pos_data(subm, &config);
        }
        Some(("ir-bool-cones", subm)) => {
            ir_bool_cones::handle_ir_bool_cones(subm, &config);
        }
        Some(("ir-diverse-samples", subm)) => {
            if let Err(e) = ir_diverse_samples::handle_ir_diverse_samples(subm) {
                eprintln!("error in ir-diverse-samples: {e}");
                std::process::exit(1);
            }
        }
        Some(("ir-fn-autocov", subm)) => {
            ir_fn_autocov::handle_ir_fn_autocov(subm, &config);
        }
        Some(("ir-fn-generate-inputs", subm)) => {
            ir_fn_generate_inputs::handle_ir_fn_generate_inputs(subm, &config);
        }
        Some(("ir-block-eval", subm)) => {
            if let Err(error) = ir_block_eval::run(subm) {
                report_cli_error_and_exit(&format!("{error:#}"), Some("ir-block-eval"), vec![]);
            }
        }
        Some(("ir-fn-eval", subm)) => {
            ir_fn_eval::handle_ir_fn_eval(subm, &config);
        }
        Some(("ir-fn-node-count", subm)) => {
            ir_fn_node_count::handle_ir_fn_node_count(subm, &config);
        }
        Some(("ir-fn-node-count-corpus", subm)) => {
            ir_fn_node_count_corpus::handle_ir_fn_node_count_corpus(subm, &config);
        }
        Some(("ir-fn-structural-hash", subm)) => {
            ir_fn_structural_hash::handle_ir_fn_structural_hash(subm, &config);
        }
        Some(("ir-fn-to-json", subm)) => {
            ir_fn_to_json::handle_ir_fn_to_json(subm, &config);
        }
        Some(("xls-ir-fn-to-z3-smtlib", subm)) => {
            ir_fn_to_z3_smtlib::handle_ir_fn_to_z3_smtlib(subm, &config);
        }
        Some(("ir-fn-cone-extract", subm)) => {
            ir_fn_cone_extract::handle_ir_fn_cone_extract(subm, &config);
        }
        Some(("ir-fn-mffcs", subm)) => {
            ir_fn_mffcs::handle_ir_fn_mffcs(subm, &config);
        }
        Some(("ir-fn-rm-asserts", subm)) => {
            ir_fn_rm_asserts::handle_ir_fn_rm_asserts(subm, &config);
        }
        Some(("prove-quickcheck", subm)) => {
            prove_quickcheck::handle_prove_quickcheck(subm, &config);
        }
        Some(("prove-enum-in-bound", subm)) => {
            prove_enum_in_bound::handle_prove_enum_in_bound(subm, &config);
        }
        Some(("prover", subm)) => {
            prover::handle_prover(subm, &config);
        }
        Some(("ir2combo", subm)) => {
            ir2combo::handle_ir2combo(subm, &config);
        }
        Some(("version", _)) => {
            println!("{}", env!("CARGO_PKG_VERSION"));
        }
        _ => {
            report_cli_error_and_exit("No valid subcommand provided.", None, vec![]);
        }
    }
}
