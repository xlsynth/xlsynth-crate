// SPDX-License-Identifier: Apache-2.0

//! Generate a Lean interface from a BX extern without an implementation.

mod interface;

use anyhow::{Context, Result, ensure};
use xlsynth_bx::{
    CheckedModule,
    ast::{ExternBlock, Module},
    check::output_ports,
};
use xlsynth_pir::ir_utils::is_valid_identifier_name;

use super::{library_notation, raw};

/// Observe the first cycle after a synchronous active-high reset edge.
pub const SYNC_HIGH_V1: &str = "sync_high_v1";

/// A checked declaration with its written annotations and explicit logical
/// module. A file stem cannot identify the owner of a nested module.
pub struct ExternContract<'a> {
    module: &'a CheckedModule,
    source: &'a Module,
    root: &'a str,
    decl: &'a ExternBlock,
}

impl<'a> ExternContract<'a> {
    /// Select the extern to expose from the contract owner's BX file.
    ///
    /// Supply the parsed source and checked module for the same BX file.
    /// The checker determines layout and nominal identity. The parsed
    /// annotations retain local aliases that checking can erase.
    pub fn new(
        module: &'a CheckedModule,
        source: &'a Module,
        root: &'a str,
        name: &str,
    ) -> Result<Self> {
        ensure!(
            root.split('.').all(is_valid_identifier_name),
            "invalid BX module name '{root}'"
        );
        let mut matches = module.extern_blocks().iter().filter(|b| b.name == name);
        let decl = matches
            .next()
            .with_context(|| format!("no extern block '{name}'"))?;
        ensure!(matches.next().is_none(), "ambiguous extern block '{name}'");
        ensure!(
            decl.clock.is_some() && decl.reset.is_some(),
            "block proofs require a clock and synchronous active-high reset"
        );
        Ok(Self {
            module,
            source,
            root,
            decl,
        })
    }

    /// Emit source declarations, physical input/output records and the
    /// conversions between them. The clock and reset are separate roles.
    pub fn emit_interface(&self) -> Result<String> {
        let (module, decl) = (self.module, self.decl);
        let outputs = output_ports(&decl.result, module.structs()).map_err(anyhow::Error::msg)?;
        let mut source = format!(
            "import Std\n\n\
             -- Public data pins in BX declaration order.\n\
             -- {SYNC_HIGH_V1}: observe after one synchronous high reset edge, then hold reset low.\n\n",
        );
        let interface = interface::Interface::collect(self, &outputs)?;
        let emitter = interface.emitter(self.root);
        emitter.write_types(&mut source, emitter.declarations)?;
        source.push_str("namespace Interface\n\nnamespace Raw\n\n");
        for (record, params) in [("Input", &decl.params), ("Output", &outputs)] {
            let ports = module.port_types(params).map_err(anyhow::Error::msg)?;
            source.push_str(&raw::record_type(
                "Interface.Raw",
                record,
                ports.iter().map(|(name, ty)| (name.as_str(), ty)),
            )?);
        }
        source.push_str("end Raw\n\n");
        interface.write(&mut source, self.root)?;
        source.push_str("end Interface\n");
        library_notation::add_to_module(&mut source);
        Ok(source)
    }
}
