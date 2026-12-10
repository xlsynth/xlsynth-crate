// SPDX-License-Identifier: Apache-2.0

//! Cranelift execution for procedural BX block tests.

use std::collections::{BTreeMap, HashSet};

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvalError, RegisterInit};
use xlsynth_pir::ir::{Block, NodePayload, NodeRef, Package};
use xlsynth_pir::ir_utils::{get_topological, operands};
use xlsynth_pir::ir_value_utils::zero_ir_value_for_type;
use xlsynth_pir_compiler::ExecutionOptions;
use xlsynth_pir_compiler::block::{CompiledBlock, CompiledBlockError, PreparedBlockInstance};

use super::trial_hierarchy::flatten_for_trials;
use super::{
    BxTestOptions, ClockedHarness, Execution, ExecutionError, Failure, Harness, Observed,
    Simulation, TestProgram, check_evaluation_layouts, ir_assertion_diagnostic,
};

/// Runs the same procedural statements and preserves their source locations.
fn execute(
    program: &TestProgram,
    active_low: bool,
    sim: &mut dyn ClockedHarness,
) -> Result<(), Failure> {
    Execution {
        harness: Harness::Block(sim),
        tick: 0,
        active_low,
        trace: None,
    }
    .execute(&program.steps)
}

/// Compile once per unit test. Only requested cross-checks and observations
/// potentially depending on power-up state require RTL simulation.
pub(super) fn run(
    program: &TestProgram,
    package: &Package,
    active_low: bool,
    options: BxTestOptions,
) -> Result<(), Failure> {
    let error = |s| program.at_declaration(s);
    let top = &program.harness;
    let rtl_limit = options.max_rtl_expansion_nodes;
    let cross_check = options.quickcheck.cross_check_vastly;
    let flat = flatten_for_trials(package, top).map_err(error)?;
    let block = flat.get_block(top).expect("flattened test block");
    check_evaluation_layouts(&flat, block).map_err(error)?;
    let compiled = match CompiledBlock::compile(&flat, top) {
        Ok(compiled) => compiled,
        Err(CompiledBlockError::Compiler(e)) if e.is_unsupported() && !cross_check => {
            // Preserve support for RTL-only types without hiding compiler
            // errors or claiming a requested differential check took place.
            let mut rtl = Simulation::new(package, top, rtl_limit).map_err(error)?;
            return execute(program, active_low, &mut rtl);
        }
        Err(e) => return Err(error(format!("compiling BX test with Cranelift: {e}"))),
    };
    let instance = compiled
        .prepare_instance_with_options(RegisterInit::AllZeros, ExecutionOptions::NO_EVENTS)
        .map_err(|e| error(e.to_string()))?;
    let mut rtl = None;
    if cross_check {
        let mut sim = Simulation::from_flattened(&flat, top, rtl_limit).map_err(error)?;
        let state = block
            .registers
            .iter()
            .map(|r| (r.name.clone(), zero_ir_value_for_type(&r.ty)))
            .collect();
        sim.reset_trial(Some(&state)).map_err(error)?;
        rtl = Some(sim);
    }
    let mut circuit = Circuit {
        compiled: &compiled,
        instance,
        rtl,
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
        dirty: true,
        power_up: PowerUp::new(block),
    };
    if let Some(reset) = &block.reset {
        circuit
            .drive(
                block.port_name(reset.port),
                &IrValue::bool(reset.active_low),
            )
            .map_err(error)?;
    }
    let result = execute(program, active_low, &mut circuit);
    // A two-state value cannot establish that a sample is defined. Ask the
    // four-state simulator only when a power-up dependency reached the test.
    if circuit.power_up.replay
        && !matches!(
            &result,
            Err(Failure {
                error: ExecutionError::Runtime(_),
                ..
            })
        )
    {
        let mut rtl = match circuit.rtl {
            Some(rtl) => rtl,
            None => Simulation::from_flattened(&flat, top, rtl_limit).map_err(error)?,
        };
        rtl.reset_trial(None).map_err(error)?;
        return execute(program, active_low, &mut rtl);
    }
    result
}

/// A concrete native instance with an optional identically initialized RTL
/// peer.
struct Circuit<'a> {
    compiled: &'a CompiledBlock,
    instance: PreparedBlockInstance<'a>,
    ports: BTreeMap<&'a str, usize>,
    inputs: Vec<IrValue>,
    dirty: bool,
    rtl: Option<Simulation>,
    power_up: PowerUp<'a>,
}

fn execution_error(e: CompiledBlockError) -> ExecutionError {
    if let CompiledBlockError::Evaluation(BlockEvalError::Runtime(f)) = &e
        && let Some(a) = f.assertion_failures.first()
    {
        return ExecutionError::Assertion(ir_assertion_diagnostic(&a.label, &a.message));
    }
    ExecutionError::Runtime(e.to_string())
}

impl ClockedHarness for Circuit<'_> {
    fn drive(&mut self, name: &str, value: &IrValue) -> Result<(), String> {
        let &port = self
            .ports
            .get(name)
            .ok_or_else(|| format!("unknown input '{name}'"))?;
        if let Some(rtl) = &mut self.rtl {
            rtl.drive(name, value)?;
        }
        if self.inputs[port] != *value {
            self.inputs[port] = value.clone();
            self.dirty = true;
        }
        Ok(())
    }

    fn tick(&mut self) -> Result<(), ExecutionError> {
        let reset = self
            .power_up
            .block
            .reset
            .as_ref()
            .filter(|r| {
                self.inputs[self.ports[self.power_up.block.port_name(r.port)]]
                    .bits_equals_u64_value(1)
                    != r.active_low
            })
            .map(|r| r.port);
        let result = if reset.is_some() {
            self.instance.tick_with_assertions_masked(&self.inputs)
        } else {
            self.instance.tick(&self.inputs)
        }
        .map(|_| ())
        .map_err(execution_error);
        if let Some(rtl) = &mut self.rtl {
            let other = rtl.tick();
            if result != other {
                return Err(format!(
                    "Vastly cross-check mismatch at edge: Cranelift {result:?}, Vastly {other:?}"
                )
                .into());
            }
            if result.is_ok() {
                let state = self.instance.snapshot().map_err(execution_error)?;
                for (reg, value) in self.power_up.block.registers.iter().zip(state.values()) {
                    rtl.check_register(&reg.name, value)?;
                }
            }
        }
        // A failing edge predicate may itself depend on power-up state.
        if matches!(result, Err(ExecutionError::Assertion(_)))
            && !self.power_up.registers.is_empty()
        {
            self.power_up.replay = true;
        }
        result?;
        self.dirty = true;
        self.power_up.advance(reset);
        Ok(())
    }

    fn sample(&mut self, index: usize) -> Result<Observed, ExecutionError> {
        if self.dirty {
            self.instance
                .settle(&self.inputs)
                .map_err(execution_error)?;
            self.dirty = false;
        }
        let value = self
            .instance
            .settled_output(index)
            .map_err(execution_error)?;
        if let Some(rtl) = &mut self.rtl {
            match rtl.output_observed(index)? {
                Observed::Known(other) if other == value => {}
                Observed::Known(other) => {
                    return Err(format!(
                        "Vastly cross-check mismatch for '{}': Cranelift {value}, Vastly {other}",
                        self.compiled.outputs()[index].name
                    )
                    .into());
                }
                Observed::Unknown(msg) => {
                    return Err(format!("Vastly cross-check mismatch: {msg}").into());
                }
            }
        }
        if self.power_up.unknown[self.power_up.outputs[index].index] {
            self.power_up.replay = true;
        }
        Ok(Observed::Known(value))
    }
}

/// Conservatively tracks whole-register power-up dependencies. BX stimulus
/// starts at typed zero. Values masked by a mux or a partial write may still
/// be marked here, so Vastly decides whether a sample actually contains X.
struct PowerUp<'a> {
    block: &'a Block,
    order: Vec<NodeRef>,
    outputs: Vec<NodeRef>,
    unknown: Vec<bool>,
    registers: HashSet<&'a str>,
    stable: [bool; 2],
    replay: bool,
}

impl<'a> PowerUp<'a> {
    fn new(block: &'a Block) -> Self {
        let mut tracker = Self {
            block,
            order: get_topological(block),
            outputs: block.output_ports().collect(),
            unknown: vec![false; block.nodes.len()],
            registers: block
                .registers
                .iter()
                .filter(|r| r.ty.bit_count() != 0)
                .map(|r| r.name.as_str())
                .collect(),
            stable: [false; 2],
            replay: false,
        };
        tracker.propagate();
        tracker
    }

    /// Recompute only when the set of potentially unknown registers changes.
    fn propagate(&mut self) {
        for r in &self.order {
            let node = &self.block.nodes[r.index];
            self.unknown[r.index] = match &node.payload {
                NodePayload::RegisterRead { register } => {
                    self.registers.contains(register.as_str())
                }
                payload => operands(payload).iter().any(|v| self.unknown[v.index]),
            };
        }
    }

    fn advance(&mut self, reset: Option<NodeRef>) {
        // The transfer only distinguishes reset edges from ordinary edges.
        // Once stable, skip graph scans until another edge changes the set.
        let mode = usize::from(reset.is_some());
        if self.replay || self.registers.is_empty() || self.stable[mode] {
            return;
        }
        let mut next = self.registers.clone();
        let mut possibly_unknown = HashSet::new();
        for node in &self.block.nodes {
            if let NodePayload::RegisterWrite {
                register,
                arg,
                reset: wire,
                load_enable,
            } = &node.payload
            {
                if reset.is_some() && reset == *wire {
                    next.remove(register.as_str());
                } else if self.unknown[arg.index]
                    || load_enable.is_some_and(|r| self.unknown[r.index])
                    || wire.is_some_and(|r| self.unknown[r.index])
                {
                    possibly_unknown.insert(register.as_str());
                } else if load_enable.is_none() {
                    next.remove(register.as_str());
                }
            }
        }
        next.extend(possibly_unknown);
        if next == self.registers {
            self.stable[mode] = true;
        } else {
            self.stable = [false; 2];
            self.registers = next;
            self.propagate();
        }
    }
}
