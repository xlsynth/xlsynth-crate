// SPDX-License-Identifier: Apache-2.0

//! Clock and sample a procedural BX test using a persistent Cranelift instance.

use std::collections::{BTreeMap, HashMap};

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvalError, RegisterInit};
use xlsynth_pir::ir::Package;
use xlsynth_pir::ir_value_utils::zero_ir_value_for_type;
use xlsynth_pir_compiler::ExecutionOptions;
use xlsynth_pir_compiler::block::{CompiledBlock, CompiledBlockError, PreparedBlockInstance};

use super::quickcheck::{ConcreteCircuit, PirCircuit, check_edge};
use super::simulation::Simulation;
use super::{ExecutionError, ir_assertion_diagnostic};

/// Compile a flattened test circuit, leaving unsupported PIR to the
/// interpreter. Invalid layouts, invalid programs and JIT failures remain
/// errors.
pub(super) fn compile(flat: &Package, top: &str) -> Result<Option<CompiledBlock>, String> {
    for member in &flat.members {
        for node in &member.graph().nodes {
            crate::typed::check_value_materialization(&node.ty)?;
        }
    }
    match CompiledBlock::compile(flat, top) {
        Ok(compiled) => Ok(Some(compiled)),
        Err(CompiledBlockError::Compiler(error)) if error.is_unsupported() => Ok(None),
        Err(error) => Err(error.to_string()),
    }
}

/// Start at zero with reset inactive. QuickChecks replace this state per trial.
pub(super) fn prepare<'a>(
    flat: &'a Package,
    compiled: Option<&'a CompiledBlock>,
    active_low: bool,
) -> Result<Box<dyn ConcreteCircuit + 'a>, String> {
    let mut circuit: Box<dyn ConcreteCircuit> = match compiled {
        Some(compiled) => Box::new(NativeSimulation::new(compiled, active_low)?),
        None => {
            let block = flat.get_top_block().ok_or("missing test block")?;
            Box::new(PirCircuit::new(flat, &block.name)?)
        }
    };
    circuit.drive("rst", &IrValue::bool(active_low))?;
    Ok(circuit)
}

/// Test inputs persist across statements. A sample after a drive or edge
/// must settle the current circuit, since tick returns pre-edge outputs.
struct NativeSimulation<'a> {
    compiled: &'a CompiledBlock,
    instance: PreparedBlockInstance<'a>,
    ports: HashMap<&'a str, usize>,
    inputs: Vec<IrValue>,
    active_low: bool,
    settled: bool,
}

impl<'a> NativeSimulation<'a> {
    fn new(compiled: &'a CompiledBlock, active_low: bool) -> Result<Self, String> {
        let instance = compiled
            .prepare_instance_with_options(RegisterInit::AllZeros, ExecutionOptions::default())
            .map_err(|e| e.to_string())?;
        Ok(Self {
            compiled,
            instance,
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
            active_low,
            settled: false,
        })
    }
}

impl ConcreteCircuit for NativeSimulation<'_> {
    /// Reuse the JIT and native buffers, replacing every register and drive.
    fn reset_trial(&mut self, state: &BTreeMap<String, IrValue>) -> Result<(), String> {
        let values = self
            .compiled
            .registers()
            .iter()
            .map(|reg| state[&reg.name].clone())
            .collect();
        let state = self
            .compiled
            .initial_state(RegisterInit::Supplied(values))
            .map_err(|e| e.to_string())?;
        self.instance.restore(&state).map_err(|e| e.to_string())?;
        self.settled = false;
        for (drive, field) in self.inputs.iter_mut().zip(self.compiled.inputs()) {
            *drive = zero_ir_value_for_type(&field.ty);
        }
        self.drive("rst", &IrValue::bool(self.active_low))
    }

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

    fn tick(&mut self, rtl: Option<&mut Simulation>) -> Result<(), ExecutionError> {
        self.settled = false;
        let in_reset =
            self.inputs[self.ports["rst"]].bits_equals_u64_value(u64::from(!self.active_low));
        // BX masks hardware assertions for the entire reset edge, including
        // linked callees whose PIR assertions have no reset guard.
        let edge = if in_reset {
            self.instance.tick_without_assertions(&self.inputs)
        } else {
            self.instance.tick(&self.inputs)
        };
        let result = match edge {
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
            Err(e) => return Err(e.to_string().into()),
        };
        check_edge(result, rtl)
    }

    fn sample(&mut self, index: usize) -> Result<IrValue, ExecutionError> {
        if !self.settled {
            self.instance
                .settle(&self.inputs)
                .map_err(|e| e.to_string())?;
            self.settled = true;
        }
        self.instance
            .output(index)
            .map_err(|e| e.to_string().into())
    }
}
