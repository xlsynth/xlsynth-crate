// SPDX-License-Identifier: Apache-2.0

//! Clocked execution using the PIR transition interpreter.

use std::collections::BTreeMap;

use xlsynth_pir::IrValue;
use xlsynth_pir::block_transition::{BlockTransition, lower_block_transition};
use xlsynth_pir::ir::Package;
use xlsynth_pir::ir_eval::{FnEvalFailure, FnEvalResult, eval_fn_in_package};
use xlsynth_pir::ir_value_utils::zero_ir_value_for_type;

use super::backends::ConcreteCircuit;
use super::{
    ClockedHarness, ExecutionError, Observed, check_evaluation_layouts, check_ir_assertions,
};

/// A prepared PIR transition evaluated with persistent drives and simultaneous
/// register updates.
pub(super) struct PirCircuit<'a> {
    package: &'a Package,
    transition: BlockTransition,
    inputs: BTreeMap<String, usize>,
    args: Vec<IrValue>,
    settled: Option<FnEvalResult>,
}

impl<'a> PirCircuit<'a> {
    pub(super) fn new(package: &'a Package, top: &str) -> Result<Self, String> {
        let transition = lower_block_transition(package, top)?;
        Self::from_transition(package, transition)
    }

    pub(super) fn from_transition(
        package: &'a Package,
        transition: BlockTransition,
    ) -> Result<Self, String> {
        // The transition parameters include the initial drives and register
        // state. Validate once before constructing values for any trial.
        check_evaluation_layouts(package, &transition.function)?;
        let inputs = transition
            .inputs
            .iter()
            .enumerate()
            .map(|(i, p)| (p.name.clone(), i))
            .collect();
        let args = transition
            .inputs
            .iter()
            .map(|p| &p.ty)
            .chain(transition.registers.iter().map(|r| &r.ty))
            .map(zero_ir_value_for_type)
            .collect();
        Ok(Self {
            package,
            transition,
            inputs,
            args,
            settled: None,
        })
    }

    fn settle(&mut self) -> &FnEvalResult {
        self.settled.get_or_insert_with(|| {
            eval_fn_in_package(self.package, &self.transition.function, &self.args)
        })
    }
}

impl ConcreteCircuit for PirCircuit<'_> {
    fn reset_trial(&mut self, state: &BTreeMap<String, IrValue>) -> Result<(), String> {
        self.args.clear();
        self.args.extend(
            self.transition
                .inputs
                .iter()
                .map(|p| zero_ir_value_for_type(&p.ty)),
        );
        if let Some(reset) = &self.transition.reset {
            self.args[self.inputs[&reset.name]] = IrValue::bool(reset.active_low);
        }
        self.args.extend(
            self.transition
                .registers
                .iter()
                .map(|r| state[&r.name].clone()),
        );
        self.settled = None;
        Ok(())
    }

    fn name(&self) -> &'static str {
        "PIR"
    }

    fn registers(&self) -> Result<BTreeMap<String, IrValue>, String> {
        Ok(self
            .transition
            .registers
            .iter()
            .zip(&self.args[self.transition.inputs.len()..])
            .map(|(r, value)| (r.name.clone(), value.clone()))
            .collect())
    }
}

impl PirCircuit<'_> {
    /// Sampling an output between edges does not check hardware assertions.
    fn read(&mut self, index: usize) -> Result<IrValue, ExecutionError> {
        let value = match self.settle() {
            FnEvalResult::Success(result) => &result.value,
            FnEvalResult::Failure(failure) => &failure.value,
        };
        value
            .get_element(index)
            .map_err(|e| ExecutionError::Runtime(e.to_string()))
    }
}

impl ClockedHarness for PirCircuit<'_> {
    fn sample(&mut self, index: usize) -> Result<Observed, ExecutionError> {
        self.read(index).map(Observed::Known)
    }
    fn drive(&mut self, name: &str, value: &IrValue) -> Result<(), String> {
        let index = *self
            .inputs
            .get(name)
            .ok_or_else(|| format!("unknown test input '{name}'"))?;
        if value.type_() != self.transition.inputs[index].ty {
            return Err(format!("invalid value for test input '{name}'"));
        }
        if &self.args[index] != value {
            self.args[index] = value.clone();
            self.settled = None;
        }
        Ok(())
    }

    fn tick(&mut self) -> Result<(), ExecutionError> {
        self.edge_failure().map_or(Ok(()), check_ir_assertions)?;
        self.advance_registers()
    }
}

impl PirCircuit<'_> {
    /// Return evaluation failures on edges that sample hardware assertions.
    fn edge_failure(&mut self) -> Option<&FnEvalFailure> {
        let in_reset = self.transition.reset.as_ref().is_some_and(|reset| {
            self.args[self.inputs[&reset.name]].bits_equals_u64_value(u64::from(!reset.active_low))
        });
        if !in_reset && let FnEvalResult::Failure(failure) = self.settle() {
            Some(failure)
        } else {
            None
        }
    }

    fn advance_registers(&mut self) -> Result<(), ExecutionError> {
        let first = self.transition.outputs.len();
        let count = self.transition.registers.len();
        let next = (first..first + count)
            .map(|i| self.read(i))
            .collect::<Result<Vec<_>, _>>()?;
        self.args.truncate(self.transition.inputs.len());
        self.args.extend(next);
        self.settled = None;
        Ok(())
    }
}
