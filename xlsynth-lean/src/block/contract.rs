// SPDX-License-Identifier: Apache-2.0

//! Generate the public Lean interface of a clocked BX extern block.

use anyhow::{Context, Result, ensure};
use xlsynth_bx::{CheckedModule, check::output_ports};

use super::{library_notation, raw};

/// Observe the first cycle after a synchronous active-high reset edge.
pub const SYNC_HIGH_V1: &str = "sync_high_v1";

/// Emit the public data records from an extern declaration alone. Field order
/// follows BX, including the linker's rule for splitting the result into ports.
/// Clock, reset and implementation registers are outside the data records.
pub fn emit_extern_interface(module: &CheckedModule, name: &str) -> Result<String> {
    let mut matches = module.extern_blocks().iter().filter(|b| b.name == name);
    let decl = matches
        .next()
        .with_context(|| format!("no extern block '{name}'"))?;
    ensure!(matches.next().is_none(), "ambiguous extern block '{name}'");
    ensure!(
        decl.clock.is_some() && decl.reset.is_some(),
        "block proofs require a clock and synchronous active-high reset"
    );
    let outputs = output_ports(&decl.result, module.structs()).map_err(anyhow::Error::msg)?;
    let mut source = format!(
        "-- Public data pins in BX declaration order.\n\
         -- {SYNC_HIGH_V1}: observe after one synchronous high reset edge, then hold reset low.\n\n\
         namespace Interface\n\n",
    );
    for (record, params) in [("Input", &decl.params), ("Output", &outputs)] {
        let ports = module.port_types(params).map_err(anyhow::Error::msg)?;
        source.push_str(&raw::record_type(
            "Interface",
            record,
            ports.iter().map(|(name, ty)| (name.as_str(), ty)),
        )?);
    }
    source.push_str("end Interface\n");
    library_notation::add_to_module(&mut source);
    Ok(source)
}
