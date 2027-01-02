// SPDX-License-Identifier: Apache-2.0

//! Clock and sample a procedural BX test using a persistent Cranelift
//! continuation.

use std::collections::BTreeMap;

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::RegisterInit;
use xlsynth_pir::ir::{Block, Package, Register};
use xlsynth_pir_compiler::ExecutionOptions;
use xlsynth_pir_compiler::block::{BlockContinuation, CompiledBlock, CompiledBlockError};

use super::backends::{BlockDrives, BlockSimulationBackend};
use super::trial_hierarchy::check_layout;
use super::{BlockSimulation, ExecutionError, Observed};

/// Compile the selected test hierarchy, leaving unsupported PIR to the
/// interpreter. Invalid layouts, invalid programs and JIT failures remain
/// errors.
pub(super) fn compile(
    package: &Package,
    top: &str,
    allow_fallback: bool,
) -> Result<Option<CompiledBlock>, String> {
    for member in &package.members {
        for node in &member.graph().nodes {
            crate::typed::check_value_materialization(&node.ty)?;
        }
    }
    match CompiledBlock::compile(package, top) {
        Ok(compiled) => Ok(Some(compiled)),
        Err(CompiledBlockError::Compiler(error)) if allow_fallback && error.is_unsupported() => {
            Ok(None)
        }
        Err(error) => Err(error.to_string()),
    }
}

/// Test inputs persist across statements. A sample after a drive or edge
/// must settle the current circuit, since tick returns pre-edge outputs.
pub(super) struct BlockJitSimulation<'a> {
    compiled: &'a CompiledBlock,
    continuation: BlockContinuation<'a>,
    drives: BlockDrives,
    registers: &'a [Register],
    settled: bool,
}

impl<'a> BlockJitSimulation<'a> {
    pub(super) fn new(
        compiled: &'a CompiledBlock,
        block: &Block,
        registers: &'a [Register],
    ) -> Result<Self, String> {
        check_layout(registers, compiled.registers().iter().map(|r| &r.ty))?;
        let continuation = compiled
            .new_continuation_with_options(RegisterInit::AllZeros, ExecutionOptions::default())
            .map_err(|e| e.to_string())?;
        Ok(Self {
            compiled,
            continuation,
            drives: BlockDrives::new(block, compiled.inputs()),
            registers,
            settled: false,
        })
    }
}

impl BlockSimulationBackend for BlockJitSimulation<'_> {
    /// Reuse the JIT and native buffers, replacing every register and drive.
    fn reset_trial(&mut self, state: &BTreeMap<String, IrValue>) -> Result<(), String> {
        let values = self
            .registers
            .iter()
            .map(|reg| state[&reg.name].clone())
            .collect();
        self.continuation
            .reset(RegisterInit::Supplied(values))
            .map_err(|e| e.to_string())?;
        self.drives.reset(self.compiled.inputs());
        self.settled = false;
        Ok(())
    }

    fn name(&self) -> &'static str {
        "Cranelift"
    }

    fn registers(&self) -> Result<BTreeMap<String, IrValue>, String> {
        let state = self.continuation.snapshot().map_err(|e| e.to_string())?;
        Ok(self
            .registers
            .iter()
            .zip(state.values())
            .map(|(r, value)| (r.name.clone(), value.clone()))
            .collect())
    }
}

impl BlockSimulation for BlockJitSimulation<'_> {
    fn drive(&mut self, name: &str, value: &IrValue) -> Result<(), String> {
        if self.drives.drive(name, value)? {
            self.settled = false;
        }
        Ok(())
    }

    fn tick(&mut self) -> Result<(), ExecutionError> {
        self.settled = false;
        let edge = if self.drives.in_reset() {
            self.continuation
                .tick_without_assertions(&self.drives.values)
        } else {
            self.continuation.tick(&self.drives.values)
        };
        match edge {
            Ok(_) => Ok(()),
            Err(CompiledBlockError::Evaluation(error)) => Err(error.into()),
            Err(e) => Err(e.to_string().into()),
        }
    }

    fn sample(&mut self, index: usize) -> Result<Observed, ExecutionError> {
        if !self.settled {
            self.continuation
                .settle(&self.drives.values)
                .map_err(|e| e.to_string())?;
            self.settled = true;
        }
        self.continuation
            .output(index)
            .map(Observed::Known)
            .map_err(|e| e.to_string().into())
    }
}
