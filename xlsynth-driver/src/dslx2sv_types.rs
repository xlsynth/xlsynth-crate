// SPDX-License-Identifier: Apache-2.0

//! Execution path for the `xlsynth-driver dslx2sv-types` subcommand.
//!
//! This module parses the CLI-selected SV emission policies and routes them to
//! the shared `SvBridgeBuilder` so callers (for example Bazel rules) can
//! choose enum-member spelling and packed-struct bit layout.

use clap::ArgMatches;

use crate::common::get_dslx_paths;
use crate::toolchain_config::ToolchainConfig;
use xlsynth_codegen::sv_bridge_builder::{SvEnumCaseNamingPolicy, SvStructFieldOrderingPolicy};

/// Converts DSLX type definitions to SV type declarations and writes the result
/// to stdout.
///
/// This function is intentionally thin: it wires file contents, import search
/// paths, and the caller-selected SV emission policies into the shared bridge
/// implementation. Passing `Unqualified` for a module whose enums reuse case
/// names across types will surface as a generation-time collision error in the
/// builder. Choosing `Reversed` for `struct_field_ordering_policy` changes the
/// packed bit layout of emitted SV structs, not only their textual order.
pub fn dslx2sv_types(
    input_file: &std::path::Path,
    dslx_stdlib_path: Option<&std::path::Path>,
    search_paths: &[&std::path::Path],
    enum_case_naming_policy: SvEnumCaseNamingPolicy,
    struct_field_ordering_policy: SvStructFieldOrderingPolicy,
) -> Result<(), Box<dyn std::error::Error>> {
    log::info!("dslx2sv_types");
    let dslx = std::fs::read_to_string(input_file)?;

    let mut import_data = xlsynth::dslx::ImportData::new(dslx_stdlib_path, search_paths);
    let mut builder = xlsynth_codegen::sv_bridge_builder::SvBridgeBuilder::with_policies(
        enum_case_naming_policy,
        struct_field_ordering_policy,
    );
    xlsynth::dslx_bridge::convert_leaf_module(&mut import_data, &dslx, input_file, &mut builder)?;
    let sv = builder.build();
    println!("{}", sv);
    Ok(())
}

/// Handles the `dslx2sv-types` subcommand from the top-level Clap dispatch.
///
/// The CLI definition in `main.rs` requires and validates
/// `--sv_enum_case_naming_policy` and `--sv_struct_field_ordering` using
/// Clap's `ValueEnum` support on [`SvEnumCaseNamingPolicy`] and
/// [`SvStructFieldOrderingPolicy`], so this function can retrieve typed values
/// directly and then delegate to [`dslx2sv_types`]. Calling this with
/// `ArgMatches` from another subcommand would panic because the code unwraps
/// required `dslx2sv-types` arguments.
pub fn handle_dslx2sv_types(matches: &ArgMatches, config: &Option<ToolchainConfig>) {
    log::info!("handle_dslx2sv_types");
    let input_file = matches.get_one::<String>("dslx_input_file").unwrap();
    let input_path = std::path::Path::new(input_file);
    // Clap guarantees presence and allowed values for this flag in the
    // `dslx2sv-types` subcommand definition.
    let enum_case_naming_policy = *matches
        .get_one::<SvEnumCaseNamingPolicy>("sv_enum_case_naming_policy")
        .expect("clap should require sv_enum_case_naming_policy");
    let struct_field_ordering_policy = *matches
        .get_one::<SvStructFieldOrderingPolicy>("sv_struct_field_ordering")
        .expect("clap should default sv_struct_field_ordering");

    let paths = get_dslx_paths(matches, config);
    let dslx_stdlib_path = paths.stdlib_path.as_ref().map(|p| p.as_path());
    let search_views = paths.search_path_views();
    if let Err(err) = dslx2sv_types(
        input_path,
        dslx_stdlib_path,
        &search_views,
        enum_case_naming_policy,
        struct_field_ordering_policy,
    ) {
        eprintln!("error: {}: {err}", input_path.display());
        std::process::exit(1);
    }
}
