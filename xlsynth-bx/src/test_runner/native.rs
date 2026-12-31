// SPDX-License-Identifier: Apache-2.0

//! Clock and sample a procedural BX test using a persistent Cranelift
//! continuation.

use std::collections::{BTreeMap, HashMap};

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvalError, RegisterInit};
use xlsynth_pir::ir::{Block, Package, Register};
use xlsynth_pir::ir_value_utils::zero_ir_value_for_type;
use xlsynth_pir_compiler::ExecutionOptions;
use xlsynth_pir_compiler::block::{BlockContinuation, CompiledBlock, CompiledBlockError};

use super::backends::ConcreteCircuit;
use super::trial_hierarchy::check_layout;
use super::{ClockedHarness, Observed};
use super::{ExecutionError, ir_assertion_diagnostic};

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
pub(super) struct NativeSimulation<'a> {
    compiled: &'a CompiledBlock,
    continuation: BlockContinuation<'a>,
    ports: HashMap<&'a str, usize>,
    inputs: Vec<IrValue>,
    block: &'a Block,
    registers: &'a [Register],
    settled: bool,
}

impl<'a> NativeSimulation<'a> {
    pub(super) fn new(
        compiled: &'a CompiledBlock,
        block: &'a Block,
        registers: &'a [Register],
    ) -> Result<Self, String> {
        check_layout(registers, compiled.registers().iter().map(|r| &r.ty))?;
        let continuation = compiled
            .new_continuation_with_options(RegisterInit::AllZeros, ExecutionOptions::default())
            .map_err(|e| e.to_string())?;
        Ok(Self {
            compiled,
            continuation,
            ports: compiled
                .inputs()
                .iter()
                .enumerate()
                .map(|(i, p)| (p.name.as_str(), i))
                .collect(),
            inputs: compiled
                .inputs()
                .iter()
                .map(|p| zero_ir_value_for_type(&p.ty))
                .collect(),
            block,
            registers,
            settled: false,
        })
    }
}

impl ConcreteCircuit for NativeSimulation<'_> {
    /// Reuse the JIT and native buffers, replacing every register and drive.
    fn reset_trial(&mut self, state: &BTreeMap<String, IrValue>) -> Result<(), String> {
        let values = self
            .registers
            .iter()
            .map(|reg| state[&reg.name].clone())
            .collect();
        let state = self
            .compiled
            .initial_state(RegisterInit::Supplied(values))
            .map_err(|e| e.to_string())?;
        self.continuation
            .restore(&state)
            .map_err(|e| e.to_string())?;
        self.settled = false;
        for (drive, field) in self.inputs.iter_mut().zip(self.compiled.inputs()) {
            *drive = zero_ir_value_for_type(&field.ty);
        }
        if let Some(reset) = &self.block.reset {
            self.drive(
                self.block.port_name(reset.port),
                &IrValue::bool(reset.active_low),
            )?;
        }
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

impl ClockedHarness for NativeSimulation<'_> {
    fn drive(&mut self, name: &str, value: &IrValue) -> Result<(), String> {
        let &i = self
            .ports
            .get(name)
            .ok_or_else(|| format!("unknown test input '{name}'"))?;
        if value.type_() != self.compiled.inputs()[i].ty {
            return Err(format!("invalid value for test input '{name}'"));
        }
        if self.inputs[i] != *value {
            self.inputs[i] = value.clone();
            self.settled = false;
        }
        Ok(())
    }

    fn tick(&mut self) -> Result<(), ExecutionError> {
        self.settled = false;
        let in_reset = self.block.reset.as_ref().is_some_and(|r| {
            self.inputs[self.ports[self.block.port_name(r.port)]]
                .bits_equals_u64_value(u64::from(!r.active_low))
        });
        // BX masks hardware assertions for the entire reset edge, including
        // linked callees whose PIR assertions have no reset guard.
        let edge = if in_reset {
            self.continuation.tick_without_assertions(&self.inputs)
        } else {
            self.continuation.tick(&self.inputs)
        };
        match edge {
            Ok(_) => Ok(()),
            Err(CompiledBlockError::Evaluation(BlockEvalError::Runtime(failure)))
                if !failure.assertion_failures.is_empty() =>
            {
                let assertion = &failure.assertion_failures[0];
                Err(ExecutionError::Assertion(ir_assertion_diagnostic(
                    &assertion.label,
                    &assertion.message,
                )))
            }
            Err(e) => Err(e.to_string().into()),
        }
    }

    fn sample(&mut self, index: usize) -> Result<Observed, ExecutionError> {
        if !self.settled {
            self.continuation
                .settle(&self.inputs)
                .map_err(|e| e.to_string())?;
            self.settled = true;
        }
        self.continuation
            .output(index)
            .map(Observed::Known)
            .map_err(|e| e.to_string().into())
    }
}
