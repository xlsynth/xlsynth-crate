// SPDX-License-Identifier: Apache-2.0

//! Drive a PIR cycle plan for concrete tests. Proof replay can instead supply
//! its exact transition, which may expose only selected observations.

use std::collections::BTreeMap;

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvalPlan, BlockRegisterSource};
use xlsynth_pir::block_transition::BlockTransition;
use xlsynth_pir::ir::{Block, Fn, Package, Register};
use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn_in_package};
use xlsynth_pir::ir_value_utils::zero_ir_value_for_type;

use super::backends::ConcreteCircuit;
use super::trial_hierarchy::check_layout;
use super::{
    ClockedHarness, ExecutionError, Observed, check_evaluation_layouts, check_ir_assertions,
};

/// Both projections take inputs followed by old state. Only proof transitions
/// have already resolved the register writes into next-state values.
enum Cycle<'a> {
    Block(Box<BlockEvalPlan>),
    Proof(&'a BlockTransition),
}

impl Cycle<'_> {
    fn function(&self) -> &Fn {
        match self {
            Self::Block(plan) => plan.function(),
            Self::Proof(transition) => &transition.function,
        }
    }
}

/// Persistent drives and register state, with at most one evaluation between
/// a drive and the edge that samples it.
pub(super) struct PirCircuit<'a> {
    package: &'a Package,
    cycle: Cycle<'a>,
    registers: &'a [Register],
    inputs: BTreeMap<String, usize>,
    reset: Option<(usize, bool)>,
    args: Vec<IrValue>,
    settled: Option<FnEvalResult>,
}

impl<'a> PirCircuit<'a> {
    pub(super) fn new(
        package: &'a Package,
        block: &Block,
        registers: &'a [Register],
    ) -> Result<Self, String> {
        let plan = BlockEvalPlan::prepare(package, &block.name).map_err(|e| e.to_string())?;
        check_layout(registers, plan.registers().iter().map(|r| &r.ty))?;
        let inputs = plan
            .inputs()
            .iter()
            .enumerate()
            .map(|(i, p)| (p.name.clone(), i))
            .collect::<BTreeMap<_, _>>();
        let reset = block
            .reset
            .as_ref()
            .map(|r| (inputs[block.port_name(r.port)], r.active_low));
        Self::prepare(
            package,
            Cycle::Block(Box::new(plan)),
            registers,
            inputs,
            reset,
        )
    }

    pub(super) fn from_transition(
        package: &'a Package,
        transition: &'a BlockTransition,
    ) -> Result<Self, String> {
        let inputs = transition
            .inputs
            .iter()
            .enumerate()
            .map(|(i, p)| (p.name.clone(), i))
            .collect::<BTreeMap<_, _>>();
        let reset = transition
            .reset
            .as_ref()
            .map(|r| (inputs[&r.name], r.active_low));
        Self::prepare(
            package,
            Cycle::Proof(transition),
            &transition.registers,
            inputs,
            reset,
        )
    }

    /// Check the projected function and reachable callees before allocating
    /// any of the test values.
    fn prepare(
        package: &'a Package,
        cycle: Cycle<'a>,
        registers: &'a [Register],
        inputs: BTreeMap<String, usize>,
        reset: Option<(usize, bool)>,
    ) -> Result<Self, String> {
        check_evaluation_layouts(package, cycle.function())?;
        let args = cycle
            .function()
            .param_nodes()
            .map(|p| zero_ir_value_for_type(&p.ty))
            .collect();
        Ok(Self {
            package,
            cycle,
            registers,
            inputs,
            reset,
            args,
            settled: None,
        })
    }

    fn settle(&mut self) -> &FnEvalResult {
        self.settled.get_or_insert_with(|| {
            eval_fn_in_package(self.package, self.cycle.function(), &self.args)
        })
    }
}

impl ConcreteCircuit for PirCircuit<'_> {
    fn reset_trial(&mut self, state: &BTreeMap<String, IrValue>) -> Result<(), String> {
        self.args.clear();
        self.args.extend(
            self.cycle
                .function()
                .param_nodes()
                .take(self.inputs.len())
                .map(|p| zero_ir_value_for_type(&p.ty)),
        );
        if let Some((index, active_low)) = self.reset {
            self.args[index] = IrValue::bool(active_low);
        }
        self.args
            .extend(self.registers.iter().map(|r| state[&r.name].clone()));
        self.settled = None;
        Ok(())
    }

    fn name(&self) -> &'static str {
        "PIR"
    }

    fn registers(&self) -> Result<BTreeMap<String, IrValue>, String> {
        Ok(self
            .registers
            .iter()
            .zip(&self.args[self.inputs.len()..])
            .map(|(r, value)| (r.name.clone(), value.clone()))
            .collect())
    }
}

impl ClockedHarness for PirCircuit<'_> {
    /// Sampling an output between edges does not check hardware assertions.
    fn sample(&mut self, index: usize) -> Result<Observed, ExecutionError> {
        let value = match self.settle() {
            FnEvalResult::Success(result) => &result.value,
            FnEvalResult::Failure(failure) => &failure.value,
        };
        value
            .get_element(index)
            .map(Observed::Known)
            .map_err(|e| ExecutionError::Runtime(e.to_string()))
    }

    fn drive(&mut self, name: &str, value: &IrValue) -> Result<(), String> {
        let index = *self
            .inputs
            .get(name)
            .ok_or_else(|| format!("unknown test input '{name}'"))?;
        if value.type_() != self.args[index].type_() {
            return Err(format!("invalid value for test input '{name}'"));
        }
        if &self.args[index] != value {
            self.args[index] = value.clone();
            self.settled = None;
        }
        Ok(())
    }

    fn tick(&mut self) -> Result<(), ExecutionError> {
        let in_reset = self.reset.is_some_and(|(index, active_low)| {
            self.args[index].bits_equals_u64_value(u64::from(!active_low))
        });
        let evaluation = self
            .settled
            .take()
            .unwrap_or_else(|| eval_fn_in_package(self.package, self.cycle.function(), &self.args));
        let samples = match evaluation {
            FnEvalResult::Success(result) => result.value,
            FnEvalResult::Failure(failure) => {
                if !in_reset {
                    check_ir_assertions(&failure)?;
                }
                failure.value
            }
        };
        let IrValue::Tuple(samples) = samples else {
            return Err("expected a tuple of cycle samples".to_string().into());
        };
        let state = &mut self.args[self.inputs.len()..];
        match &self.cycle {
            Cycle::Proof(transition) => {
                state.clone_from_slice(&samples[transition.outputs.len()..])
            }
            Cycle::Block(plan) => {
                // Stage updates so a write conflict leaves the old state
                // intact.
                let mut next = state.to_vec();
                plan.resolve_writes(
                    |slot| samples[slot].bits_equals_u64_value(1),
                    |index, source| match source {
                        BlockRegisterSource::Hold => { /* Already staged the old value. */ }
                        BlockRegisterSource::Reset(value) => next[index].clone_from(value),
                        BlockRegisterSource::Sample(slot) => next[index].clone_from(&samples[slot]),
                    },
                )
                .map_err(|e| e.to_string())?;
                state.swap_with_slice(&mut next);
            }
        }
        Ok(())
    }
}
