// SPDX-License-Identifier: Apache-2.0

//! Bind the same ordered power-up state to each simulator, independently of
//! which instances the simulator keeps as calls.

use xlsynth_pir::block_inline::{extract_modeled_block_hierarchy, hierarchy_registers};
use xlsynth_pir::ir::{Package, Register, Type};
use xlsynth_pir_compiler::block::CompiledBlock;

use super::BxTestOptions;
use super::backends::BlockSimulationRunner;

/// One test's reachable definitions and the code shared across its trials.
pub(super) struct TrialHierarchy {
    pub(super) package: Package,
    pub(super) registers: Vec<Register>,
    compiled: Option<CompiledBlock>,
    options: BxTestOptions,
}

impl TrialHierarchy {
    /// Exclude unrelated declarations from validation and native layout checks.
    pub(super) fn prepare(
        package: &Package,
        top: &str,
        options: BxTestOptions,
    ) -> Result<Self, String> {
        let package = extract_modeled_block_hierarchy(package, top)?;
        let compiled = options.compile(&package, top)?;
        let registers = hierarchy_registers(&package)?;
        Ok(Self {
            package,
            registers,
            compiled,
            options,
        })
    }

    pub(super) fn circuit(&self) -> Result<BlockSimulationRunner<'_>, String> {
        BlockSimulationRunner::new(
            &self.package,
            &self.registers,
            self.compiled.as_ref(),
            self.options,
        )
    }
}

/// All backends enumerate registers in declaration order followed by child
/// instances in preorder. Bind by slot since the physical names can differ
/// from the names in BX witnesses.
pub(super) fn check_layout<'a>(
    registers: &[Register],
    physical_types: impl Iterator<Item = &'a Type>,
) -> Result<(), String> {
    if registers.iter().map(|r| &r.ty).ne(physical_types) {
        return Err("register layout does not match the test hierarchy".into());
    }
    Ok(())
}
