// SPDX-License-Identifier: Apache-2.0

use crate::common::{get_dslx_paths, parse_ir_format, write_stdout, write_stdout_line};
use crate::report_cli_error::report_cli_error_and_exit;
use crate::toolchain_config::ToolchainConfig;
use clap::ArgMatches;
use std::path::Path;
use xlsynth::XlsynthError;
use xlsynth_g8r::dslx_stitch_pipeline::{
    ResolvedStitchPipeline, StitchPipelineOptions, StitchPipelineSpec, StitchRtlOptions,
    resolve_pipeline,
};
use xlsynth_g8r::prove_gate_fn_equiv_sat::GateFormalOptions;
use xlsynth_g8r::verilog_version::VerilogVersion;

/// Handles the `dslx-stitch-pipeline` subcommand.
pub fn handle_dslx_stitch_pipeline(matches: &ArgMatches, config: &Option<ToolchainConfig>) {
    let block_ir = matches
        .get_one::<String>("output-format")
        .expect("output format has a default")
        == "block-ir";
    if block_ir {
        for flag in ["use_system_verilog", "gate_format"] {
            if matches.contains_id(flag) {
                report_cli_error_and_exit(
                    &format!("--{flag} requires --output-format=rtl"),
                    None,
                    vec![],
                );
            }
        }
        if matches
            .get_one::<String>("array_index_bounds_checking")
            .is_some_and(|value| value == "false")
        {
            report_cli_error_and_exit(
                "--output-format=block-ir uses XLS array indexing semantics and requires --array_index_bounds_checking=true",
                None,
                vec![],
            );
        }
    }
    let codegen = config
        .as_ref()
        .and_then(|c| c.codegen.as_ref())
        .filter(|_| !block_ir);
    let use_system_verilog = matches
        .get_one::<String>("use_system_verilog")
        .map(|s| s == "true")
        .unwrap_or(crate::flag_defaults::CODEGEN_USE_SYSTEM_VERILOG);
    let verilog_version = if use_system_verilog {
        VerilogVersion::SystemVerilog
    } else {
        VerilogVersion::Verilog
    };

    let add_invariant_assertions = codegen
        .and_then(|cg| cg.add_invariant_assertions)
        .unwrap_or(crate::flag_defaults::CODEGEN_ADD_INVARIANT_ASSERTIONS);

    let array_index_bounds_checking = matches
        .get_one::<String>("array_index_bounds_checking")
        .map(|s| s == "true")
        .or_else(|| codegen.and_then(|cg| cg.array_index_bounds_checking))
        .unwrap_or(crate::flag_defaults::CODEGEN_ARRAY_INDEX_BOUNDS_CHECKING);

    let rtl_options = StitchRtlOptions {
        verilog_version,
        validate_no_constant_flops: *matches
            .get_one::<bool>("validate_no_constant_flops")
            .expect("flag has a default"),
        add_invariant_assertions,
        array_index_bounds_checking,
        gate_format: matches
            .get_one::<String>("gate_format")
            .map(String::as_str)
            .or_else(|| codegen?.gate_format.as_deref()),
    };
    let resolved = match matches.get_one::<String>("spec") {
        Some(path) => resolve_stitch_spec(Path::new(path), Default::default()),
        None => resolve_from_flags(matches, config, &rtl_options),
    };
    let output = resolved.and_then(|pipeline| {
        if block_ir {
            if rtl_options.validate_no_constant_flops {
                pipeline.validate_no_constant_flops()?;
            }
            pipeline
                .emit_block_ir()?
                .into_ir(parse_ir_format(matches))
                .map_err(|err| XlsynthError(err.to_string()))
        } else {
            pipeline.emit_rtl(&rtl_options)
        }
    });
    match output {
        Ok(text) if block_ir => write_stdout(&text),
        Ok(text) => write_stdout_line(&text),
        Err(e) => report_cli_error_and_exit("stitch error", Some(&e.0), vec![]),
    }
}

/// Anchors libxls's implicit import root while this single-command CLI compiles
/// the spec.
pub(crate) fn resolve_stitch_spec(
    path: &Path,
    bank_proof: GateFormalOptions,
) -> Result<ResolvedStitchPipeline, XlsynthError> {
    // Loading first makes every manifest path absolute. Change directory only
    // for DSLX compilation, before gate lowering or caller-relative file I/O.
    let spec = StitchPipelineSpec::load(path)?;
    let source_dir = spec.source_directory()?;
    let caller_dir = std::env::current_dir()
        .map_err(|error| XlsynthError(format!("could not read the working directory: {error}")))?;
    std::env::set_current_dir(&source_dir).map_err(|error| {
        XlsynthError(format!(
            "could not enter DSLX source directory {}: {error}",
            source_dir.display()
        ))
    })?;
    let result = spec.resolve_with_bank_proof_options(bank_proof);
    std::env::set_current_dir(&caller_dir).map_err(|error| {
        XlsynthError(format!(
            "could not restore working directory {}: {error}",
            caller_dir.display()
        ))
    })?;
    result
}

/// Resolves the original CLI's stage selection and pipeline interface.
fn resolve_from_flags(
    matches: &ArgMatches,
    config: &Option<ToolchainConfig>,
    rtl: &StitchRtlOptions<'_>,
) -> Result<ResolvedStitchPipeline, XlsynthError> {
    let paths = get_dslx_paths(matches, config);
    let path_refs = paths.search_path_views();

    let input = matches.get_one::<String>("dslx_input_file").unwrap();
    let dslx_top = matches.get_one::<String>("dslx_top");
    let dslx = std::fs::read_to_string(input).unwrap_or_else(|e| {
        report_cli_error_and_exit("could not read DSLX input", Some(&e.to_string()), vec![]);
    });
    let stage_list: Option<Vec<String>> = matches
        .get_one::<String>("stages")
        .map(|csv| csv.split(',').map(|s| s.trim().to_string()).collect());
    let output_module_name_opt = matches.get_one::<String>("output_module_name");

    // Enforce mutual exclusion and required combinations.
    if stage_list.is_some() && dslx_top.is_some() {
        report_cli_error_and_exit(
            "--dslx_top is mutually exclusive with --stages",
            None,
            vec![],
        );
    }
    if stage_list.is_some() && output_module_name_opt.is_none() {
        report_cli_error_and_exit(
            "--output_module_name is required when --stages is provided",
            None,
            vec![],
        );
    }
    if stage_list.is_none() && dslx_top.is_none() {
        report_cli_error_and_exit(
            "one of --dslx_top or --stages must be provided",
            None,
            vec![],
        );
    }
    let input_valid_signal_opt = matches
        .get_one::<String>("input_valid_signal")
        .map(|s| s.as_str());
    let output_valid_signal_opt = matches
        .get_one::<String>("output_valid_signal")
        .map(|s| s.as_str());
    let reset_opt = matches.get_one::<String>("reset").map(|s| s.as_str());
    let reset_active_low = matches
        .get_one::<String>("reset_active_low")
        .map(|s| s == "true")
        .unwrap_or(false);

    let flop_inputs = matches
        .get_one::<String>("flop_inputs")
        .map(|s| s == "true")
        .unwrap_or(crate::flag_defaults::CODEGEN_FLOP_INPUTS);
    let flop_outputs = matches
        .get_one::<String>("flop_outputs")
        .map(|s| s == "true")
        .unwrap_or(crate::flag_defaults::CODEGEN_FLOP_OUTPUTS);
    // Determine:
    //  * stage-discovery prefix: only used for implicit discovery of
    //    `<prefix>_cycleN` when `--stages` is not provided (from `--dslx_top`).
    //  * wrapper module name: the emitted outer module name (from
    //    `--output_module_name`, or defaults to `--dslx_top` when using
    //    implicit discovery).
    let stage_discovery_prefix_opt = dslx_top.as_deref();
    let wrapper_name = output_module_name_opt
        .as_deref()
        .or(stage_discovery_prefix_opt)
        .expect("validated combinations above");

    let options = StitchPipelineOptions {
        verilog_version: rtl.verilog_version,
        explicit_stages: stage_list,
        stdlib_path: paths.stdlib_path.as_deref(),
        search_paths: path_refs,
        flop_inputs,
        flop_outputs,
        validate_no_constant_flops: rtl.validate_no_constant_flops,
        input_valid_signal: input_valid_signal_opt,
        output_valid_signal: output_valid_signal_opt,
        reset_signal: reset_opt,
        reset_active_low,
        add_invariant_assertions: rtl.add_invariant_assertions,
        array_index_bounds_checking: rtl.array_index_bounds_checking,
        gate_format: rtl.gate_format,
        output_module_name: wrapper_name,
    };

    // Library `top` parameter is the implicit stage-discovery prefix; when
    // stages are provided explicitly, this value is unused by discovery but
    // we pass the wrapper name.
    let top_for_library = stage_discovery_prefix_opt.unwrap_or(wrapper_name);
    resolve_pipeline(&dslx, Path::new(input), top_for_library, &options)
}
