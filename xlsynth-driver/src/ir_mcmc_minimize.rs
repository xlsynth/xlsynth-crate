// SPDX-License-Identifier: Apache-2.0

use clap::ArgMatches;

use crate::common::parse_ir_format;
use crate::report_cli_error::report_cli_error_and_exit;

pub fn handle_ir_mcmc_minimize(matches: &ArgMatches) {
    let cli = xlsynth_mcmc_pir::driver_cli::parse_pir_mcmc_minimize_args(matches);
    let format = parse_ir_format(matches);
    if let Err(e) = xlsynth_mcmc_pir::driver_cli::run_pir_mcmc_minimize_driver_with_ir_format(
        cli,
        format,
        |msg| eprintln!("{msg}"),
    ) {
        let message = e.to_string();
        report_cli_error_and_exit(&message, Some("ir-mcmc-minimize"), vec![]);
    }
}
