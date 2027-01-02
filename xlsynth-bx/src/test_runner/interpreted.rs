// SPDX-License-Identifier: Apache-2.0

//! Interpret a PIR block for concrete tests. Proof replay uses the exact
//! transition from the proof, which may expose only selected observations.

use std::collections::BTreeMap;

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvaluator, BlockSettleResult, BlockState, RegisterInit};
use xlsynth_pir::block_transition::BlockTransition;
use xlsynth_pir::ir::{Block, Package, Register};
use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn_in_package};
use xlsynth_pir::ir_value_utils::zero_ir_value_for_type;

use super::backends::{BlockDrives, BlockSimulationBackend};
use super::trial_hierarchy::check_layout;
use super::{
    BlockSimulation, ExecutionError, Observed, check_evaluation_layouts, check_ir_assertions,
};

/// Persistent drives and committed state. All observations between the last
/// drive and the active edge share one settled result, including pending
/// writes.
pub(super) struct BlockInterpreterSimulation<'a> {
    evaluator: BlockEvaluator<'a>,
    registers: &'a [Register],
    drives: BlockDrives,
    state: BlockState,
    settled: Option<BlockSettleResult>,
}

impl<'a> BlockInterpreterSimulation<'a> {
    pub(super) fn new(
        package: &'a Package,
        block: &Block,
        registers: &'a [Register],
    ) -> Result<Self, String> {
        let evaluator = BlockEvaluator::prepare(package, &block.name).map_err(|e| e.to_string())?;
        check_layout(registers, evaluator.registers().iter().map(|r| &r.ty))?;
        check_evaluation_layouts(package, evaluator.block())?;
        let state = evaluator
            .initial_state(RegisterInit::AllZeros)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            drives: BlockDrives::new(block, evaluator.inputs()),
            evaluator,
            registers,
            state,
            settled: None,
        })
    }
}

impl BlockSimulationBackend for BlockInterpreterSimulation<'_> {
    fn reset_trial(&mut self, state: &BTreeMap<String, IrValue>) -> Result<(), String> {
        let values = self
            .registers
            .iter()
            .map(|r| state[&r.name].clone())
            .collect();
        self.state = self
            .evaluator
            .initial_state(RegisterInit::Supplied(values))
            .map_err(|e| e.to_string())?;
        self.drives.reset(self.evaluator.inputs());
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
            .zip(self.state.values())
            .map(|(r, value)| (r.name.clone(), value.clone()))
            .collect())
    }
}

impl BlockSimulation for BlockInterpreterSimulation<'_> {
    /// Hardware assertions apply at the active edge, even if an earlier
    /// evaluation saw different inputs.
    fn sample(&mut self, index: usize) -> Result<Observed, ExecutionError> {
        let settled = match &self.settled {
            Some(settled) => settled,
            None => self
                .settled
                .insert(self.evaluator.settle(&self.state, &self.drives.values)?),
        };
        settled
            .outputs()
            .get(index)
            .cloned()
            .map(Observed::Known)
            .ok_or_else(|| format!("unknown test output {index}").into())
    }

    fn drive(&mut self, name: &str, value: &IrValue) -> Result<(), String> {
        if self.drives.drive(name, value)? {
            self.settled = None;
        }
        Ok(())
    }

    fn tick(&mut self) -> Result<(), ExecutionError> {
        let settled = match self.settled.take() {
            Some(settled) => settled,
            None => self.evaluator.settle(&self.state, &self.drives.values)?,
        };
        self.state = settled.commit(!self.drives.in_reset())?.next_state;
        Ok(())
    }
}

/// Replay the proof's transition function on the solver's initial registers.
/// The function takes inputs followed by state and returns outputs followed
/// by next state. All writes have already been resolved in the transition.
pub(super) struct TransitionReplay<'a> {
    package: &'a Package,
    transition: &'a BlockTransition,
    inputs: BTreeMap<String, usize>,
    reset: Option<(usize, bool)>,
    args: Vec<IrValue>,
    settled: Option<FnEvalResult>,
}

impl<'a> TransitionReplay<'a> {
    pub(super) fn new(
        package: &'a Package,
        transition: &'a BlockTransition,
        state: &BTreeMap<String, IrValue>,
    ) -> Result<Self, String> {
        check_evaluation_layouts(package, &transition.function)?;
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
        let mut args: Vec<_> = transition
            .inputs
            .iter()
            .map(|p| zero_ir_value_for_type(&p.ty))
            .collect();
        if let Some((index, active_low)) = reset {
            args[index] = IrValue::bool(active_low);
        }
        args.extend(transition.registers.iter().map(|r| state[&r.name].clone()));
        Ok(Self {
            package,
            transition,
            inputs,
            reset,
            args,
            settled: None,
        })
    }
}

impl BlockSimulation for TransitionReplay<'_> {
    fn sample(&mut self, index: usize) -> Result<Observed, ExecutionError> {
        let evaluation = self.settled.get_or_insert_with(|| {
            eval_fn_in_package(self.package, &self.transition.function, &self.args)
        });
        let value = match evaluation {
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
        let evaluation = self.settled.take().unwrap_or_else(|| {
            eval_fn_in_package(self.package, &self.transition.function, &self.args)
        });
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
            return Err("expected a tuple of transition results".to_string().into());
        };
        self.args[self.inputs.len()..].clone_from_slice(&samples[self.transition.outputs.len()..]);
        Ok(())
    }
}
