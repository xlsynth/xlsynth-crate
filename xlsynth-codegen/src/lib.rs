// SPDX-License-Identifier: Apache-2.0

//! Deterministic, Rust-native SystemVerilog generation for XLS block IR and
//! DSLX types.

mod arithmetic;
mod block;
mod error;
mod hierarchy;
mod inout;
mod ops;
mod options;
mod priority;
mod slicing;
mod stages;
pub mod sv_bridge_builder;

pub use block::{
    DEFAULT_MAX_RTL_EXPANSION_NODES, flatten_block_for_codegen,
    flatten_block_for_codegen_with_limit, inline_invokes_for_codegen,
    inline_invokes_for_codegen_with_limit,
};
pub use error::BlockCodegenError;
pub use options::{
    BlockCodegenOptions, BlockCodegenOutput, BlockCodegenWithRegisterNames, Layout, SignalSource,
    SourceMap,
};

use xlsynth_pir::ir::Package;

/// Emits the selected block and its ordinary transitive dependencies.
/// Call [`inline_invokes_for_codegen`] first if any reachable blocks or models
/// contain invokes, maps, or counted loops.
pub fn emit_system_verilog(
    package: &Package,
    options: &BlockCodegenOptions,
) -> Result<BlockCodegenOutput, BlockCodegenError> {
    block::emit_package(package, options, None, None)
}

/// Emit RTL and map its expressions to standard XLS positions. An optional BX
/// catalog supplies full expression ranges in addition to those positions.
pub fn emit_system_verilog_with_sources(
    package: &Package,
    options: &BlockCodegenOptions,
    sources: Vec<xlsynth_pir::source_map::SourceRange>,
) -> Result<(BlockCodegenOutput, SourceMap), BlockCodegenError> {
    let mut map = SourceMap {
        file_numbers: package
            .file_table
            .id_to_path
            .iter()
            .map(|(&id, path)| (id, path.clone()))
            .collect(),
        sources,
        signals: Vec::new(),
    };
    let output = block::emit_package(package, options, None, Some(&mut map))?;
    Ok((output, map))
}

/// Emits the RTL and records the allocated signal name for each representable
/// register in the selected top block.
/// The same input requirements apply as for [`emit_system_verilog`].
pub fn emit_system_verilog_with_register_names(
    package: &Package,
    options: &BlockCodegenOptions,
) -> Result<BlockCodegenWithRegisterNames, BlockCodegenError> {
    let mut top_register_names = std::collections::BTreeMap::new();
    let rtl = block::emit_package(package, options, Some(&mut top_register_names), None)?;
    Ok(BlockCodegenWithRegisterNames {
        system_verilog: rtl.system_verilog,
        top_register_names,
    })
}
