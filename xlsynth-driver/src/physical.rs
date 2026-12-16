// SPDX-License-Identifier: Apache-2.0

//! Shared physical inputs and optional sidecars for the mapping frontends
//! and the standalone gate resizer.

use crate::mapped_netlist_output::{output_paths_alias, path_aliases_stream};
use anyhow::{Context, Result, ensure};
use clap::{Arg, ArgAction, ArgMatches, Command};
use std::path::{Path, PathBuf};
use xlsynth_g8r::netlist::sta::physical::{PhysicalInputs, Placement};

type Renderer = fn(&Placement) -> Result<String>;

/// Validate and write the same set of optional outputs.
const EXPORTS: [(&str, Renderer); 2] = [
    ("output-spef", Placement::estimated_spef),
    ("output-def", |p| Ok(p.placement_def())),
];

/// The floorplan enables placement. The other inputs can be shared with stock
/// runs.
pub(crate) fn add_args(command: Command) -> Command {
    let path = |name: &'static str| {
        Arg::new(name)
            .long(name)
            .help_heading("Physical synthesis")
            .value_name("PATH")
            .value_parser(clap::value_parser!(PathBuf))
    };
    command
        .arg(path("floorplan-def")
            .requires_all(["tech-lef", "cell-lef", "physical-config"])
            .help("Enable placement with DEF or DEF.gz. Requires --tech-lef, --cell-lef and --physical-config. Keeps existing resize settings"))
        .arg(path("tech-lef").help("Technology LEF with placement sites and units"))
        .arg(path("cell-lef").action(ArgAction::Append)
            .help("Cell or macro LEF. Repeat in library load order"))
        .arg(path("physical-config")
            .help("JSON with a positive capacitance_ff_per_um for the selected corner"))
        .arg(path("output-def").requires("floorplan-def")
            .help("Write a placed-cell DEF overlay (requires --floorplan-def)"))
        .arg(path("output-spef").requires("floorplan-def")
            .help("Write a wire-only SPEF estimate (requires --floorplan-def)"))
}

/// Load geometry only for floorplan-driven runs. Check all destinations
/// before reading the floorplan or writing any output.
pub(crate) fn load(
    matches: &ArgMatches,
    output: &Path,
    other_outputs: &[&str],
    other_inputs: &[&str],
) -> Result<Option<PhysicalInputs>> {
    let Some(def) = matches.get_one::<PathBuf>("floorplan-def") else {
        return Ok(None);
    };
    let tech = matches.get_one::<PathBuf>("tech-lef").unwrap();
    let config = matches.get_one::<PathBuf>("physical-config").unwrap();
    let cells: Vec<_> = matches
        .get_many::<PathBuf>("cell-lef")
        .unwrap()
        .map(PathBuf::as_path)
        .collect();
    let mut inputs = vec![def.as_path(), tech.as_path(), config.as_path()];
    inputs.extend_from_slice(&cells);
    // The shared mapping frontend has different source arguments for
    // BX and G8R. Inspect their raw values so both PathBuf and String
    // arguments retain their original spelling and OS encoding.
    for &key in other_inputs {
        if let Ok(Some(values)) = matches.try_get_raw(key) {
            inputs.extend(values.map(Path::new));
        }
    }
    check_outputs(matches, output, other_outputs, &inputs)?;
    PhysicalInputs::load(def, tech, &cells, config).map(Some)
}

/// Keep inputs, named outputs and a netlist on stdout distinct, even when
/// different paths refer to the same file.
fn check_outputs(
    matches: &ArgMatches,
    output: &Path,
    other_outputs: &[&str],
    inputs: &[&Path],
) -> Result<()> {
    let mut paths = Vec::new();
    for &key in other_outputs {
        if let Some(name) = matches.get_one::<String>(key) {
            paths.push((key, Path::new(name)));
        }
    }
    for (key, _) in EXPORTS {
        if let Some(path) = matches.get_one::<PathBuf>(key) {
            ensure!(path.as_os_str() != "-", "--{key} requires a separate file");
            paths.push((key, path.as_path()));
        }
    }
    if output.as_os_str() == "-" {
        let stdout = same_file::Handle::stdout()?;
        let aliases_stdout =
            |p: &Path| path_aliases_stream(p, &stdout, &["/dev/stdout", "/dev/fd/1"]);
        for input in inputs {
            ensure!(
                !aliases_stdout(input)?,
                "netlist on stdout aliases input '{}'",
                input.display()
            );
        }
        for &(key, path) in &paths {
            ensure!(
                !aliases_stdout(path)?,
                "--{key} aliases the netlist on stdout"
            );
        }
    } else {
        paths.push(("output", output));
    }
    for (index, &(key, path)) in paths.iter().enumerate() {
        for &(other, p) in &paths[..index] {
            ensure!(
                !output_paths_alias(path, p)?,
                "--{key} and --{other} must name different destinations"
            );
        }
        for &p in inputs {
            ensure!(
                !output_paths_alias(path, p)?,
                "--{key} aliases input '{}'",
                p.display()
            );
        }
    }
    Ok(())
}

/// Report the verified placement through the driver's opt-in logger. The
/// netlist-only path never needs to serialize a DEF or SPEF.
pub(crate) fn export(
    matches: &ArgMatches,
    placement: &Placement,
    mut write: impl FnMut(&Path, &[u8], &str) -> Result<()>,
) -> Result<()> {
    if log::log_enabled!(log::Level::Info) {
        let report = placement.report();
        log::info!(
            "physical placement verified movable_cells={} fixed_cells={} io_bits={} \
             estimated_nets={} tree_um={:.3} wire_ff={:.3}",
            report.placed_instances,
            report.fixed_instances,
            report.port_bits,
            report.estimated_nets,
            report.tree_length_um,
            report.wire_capacitance_ff,
        );
    }
    for (key, render) in EXPORTS {
        if let Some(path) = matches.get_one::<PathBuf>(key) {
            let text = render(placement)?;
            write(path, text.as_bytes(), key)
                .with_context(|| format!("writing --{key} '{}'", path.display()))?;
        }
    }
    Ok(())
}
