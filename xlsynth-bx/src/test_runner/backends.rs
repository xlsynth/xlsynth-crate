// SPDX-License-Identifier: Apache-2.0

//! Simulator selection and lockstep execution for clocked BX tests.

use std::collections::BTreeMap;

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::BlockEvalField;
use xlsynth_pir::ir::{Block, Package, Register};
use xlsynth_pir::ir_value_utils::zero_ir_value_for_type;
use xlsynth_pir_compiler::block::CompiledBlock;

use super::interpreted::BlockInterpreterSimulation;
use super::trial_hierarchy::TrialHierarchy;
use super::{
    BlockBackend, BlockRtlSimulation, BlockSimulation, BxTestOptions, Execution, ExecutionError,
    Failure, Harness, Observed, TestProgram, native,
};

impl BxTestOptions {
    /// Normalize the legacy option once, preserving its property X reports.
    pub(super) fn validated(mut self) -> Result<Self, String> {
        if self.quickcheck.cross_check_vastly {
            if self.cross_check_backend.is_some() {
                return Err("choose either --cross-check-backend or --cross-check-vastly".into());
            }
            self.cross_check_backend = Some(BlockBackend::Vastly);
        }
        if self.cross_check_backend == Some(self.block_backend) {
            return Err("--cross-check-backend must differ from --block-backend".into());
        }
        Ok(self)
    }

    /// Whether to repeat each QuickCheck trial in Vastly's four-valued
    /// simulator with the same inputs and all DUT registers initially unknown.
    /// Enabled by `--block-backend vastly` or `--cross-check-vastly`.
    pub(super) fn should_run_four_valued_execution(self) -> bool {
        self.block_backend == BlockBackend::Vastly || self.quickcheck.cross_check_vastly
    }

    /// Invariants always have the interpreter as their primary simulator.
    /// If it was requested as the peer, compare with the selected primary.
    pub(super) fn for_invariant(mut self) -> Self {
        if self.cross_check_backend == Some(BlockBackend::Pir) {
            self.cross_check_backend = Some(self.block_backend);
        }
        self.block_backend = BlockBackend::Pir;
        self
    }

    /// Compile only when needed. Never silently substitute the interpreter
    /// for a requested Cranelift comparison.
    pub(super) fn compile(
        self,
        package: &Package,
        top: &str,
    ) -> Result<Option<CompiledBlock>, String> {
        if self.block_backend != BlockBackend::Cranelift
            && self.cross_check_backend != Some(BlockBackend::Cranelift)
        {
            return Ok(None);
        }
        native::compile(package, top, self.cross_check_backend.is_none())
    }
}

/// Persistent two-state drives in the port order of the interpreter or JIT.
pub(super) struct BlockDrives {
    ports: BTreeMap<String, usize>,
    reset: Option<(usize, bool)>,
    pub(super) values: Vec<IrValue>,
}

impl BlockDrives {
    pub(super) fn new(block: &Block, inputs: &[BlockEvalField]) -> Self {
        let ports = inputs
            .iter()
            .enumerate()
            .map(|(i, p)| (p.name.clone(), i))
            .collect::<BTreeMap<_, _>>();
        let reset = block
            .reset
            .as_ref()
            .map(|r| (ports[block.port_name(r.port)], r.active_low));
        let values = inputs
            .iter()
            .map(|p| zero_ir_value_for_type(&p.ty))
            .collect();
        Self {
            ports,
            reset,
            values,
        }
    }

    /// Clear all data drives and deassert the reset pin before each trial.
    pub(super) fn reset(&mut self, inputs: &[BlockEvalField]) {
        for (drive, field) in self.values.iter_mut().zip(inputs) {
            *drive = zero_ir_value_for_type(&field.ty);
        }
        if let Some((index, active_low)) = self.reset {
            self.values[index] = IrValue::bool(active_low);
        }
    }

    /// A changed drive invalidates any cached combinational sample.
    pub(super) fn drive(&mut self, name: &str, value: &IrValue) -> Result<bool, String> {
        let &index = self
            .ports
            .get(name)
            .ok_or_else(|| format!("unknown test input '{name}'"))?;
        let drive = &mut self.values[index];
        if drive == value {
            return Ok(false);
        }
        if drive.type_() != value.type_() {
            return Err(format!("invalid value for test input '{name}'"));
        }
        drive.clone_from(value);
        Ok(true)
    }

    /// Mask hardware assertions for the entire reset edge, including
    /// linked callees whose PIR assertions have no reset guard.
    pub(super) fn in_reset(&self) -> bool {
        self.reset.is_some_and(|(index, active_low)| {
            self.values[index].bits_equals_u64_value(u64::from(!active_low))
        })
    }
}

/// A simulator that can be restarted from concrete register values.
pub(super) trait BlockSimulationBackend: BlockSimulation {
    /// Return the backend name used in cross-check diagnostics.
    fn name(&self) -> &'static str;

    /// Start a trial by loading `state` without advancing the clock. Clear
    /// cached samples, zero the data inputs, and deassert hardware reset.
    /// `state` must contain exactly the hierarchy's registers, keyed by
    /// their BX witness names, with each value matching its register's declared
    /// type.
    fn reset_trial(&mut self, state: &BTreeMap<String, IrValue>) -> Result<(), String>;

    /// Snapshot committed register values by BX witness name for comparison
    /// after a successful tick. Return an error if any value is unknown.
    fn registers(&self) -> Result<BTreeMap<String, IrValue>, String>;

    /// Borrow the Vastly simulator for a separate trial with unknown initial
    /// register values. Other backends return `None`.
    fn rtl(&mut self) -> Option<&mut BlockRtlSimulation> {
        None
    }
}

/// Executes one simulator, optionally checking observations and edges against
/// another. Without a peer, no state snapshots are taken.
pub(super) struct BlockSimulationRunner<'a> {
    primary: Box<dyn BlockSimulationBackend + 'a>,
    peer: Option<Box<dyn BlockSimulationBackend + 'a>>,
}

impl<'a> BlockSimulationRunner<'a> {
    pub(super) fn new(
        package: &'a Package,
        registers: &'a [Register],
        compiled: Option<&'a CompiledBlock>,
        options: BxTestOptions,
    ) -> Result<Self, String> {
        let block = package
            .get_top_block()
            .ok_or("missing clocked test block")?;
        let make = |backend| -> Result<Box<dyn BlockSimulationBackend + 'a>, String> {
            match (backend, compiled) {
                (BlockBackend::Cranelift, Some(code)) => Ok(Box::new(
                    native::BlockJitSimulation::new(code, block, registers)?,
                )),
                (BlockBackend::Pir, _) | (BlockBackend::Cranelift, None) => Ok(Box::new(
                    BlockInterpreterSimulation::new(package, block, registers)?,
                )),
                (BlockBackend::Vastly, _) => Ok(Box::new(BlockRtlSimulation::for_trials(
                    package,
                    &block.name,
                    options.max_rtl_expansion_nodes,
                    registers,
                )?)),
            }
        };
        Ok(Self {
            primary: make(options.block_backend)?,
            peer: options.cross_check_backend.map(make).transpose()?,
        })
    }

    pub(super) fn reset_trial(&mut self, state: &BTreeMap<String, IrValue>) -> Result<(), String> {
        self.primary.reset_trial(state)?;
        if let Some(peer) = &mut self.peer {
            peer.reset_trial(state)?;
        }
        Ok(())
    }

    /// Reuse the compiled RTL fixture for the separate four-state trial.
    pub(super) fn rtl(&mut self) -> &mut BlockRtlSimulation {
        self.primary
            .rtl()
            .or_else(|| self.peer.as_mut()?.rtl())
            .expect("an X run requires a Vastly simulator")
    }
}

impl BlockSimulation for BlockSimulationRunner<'_> {
    fn drive(&mut self, name: &str, value: &IrValue) -> Result<(), String> {
        self.primary.drive(name, value)?;
        if let Some(peer) = &mut self.peer {
            peer.drive(name, value)?;
        }
        Ok(())
    }

    fn tick(&mut self) -> Result<(), ExecutionError> {
        let result = self.primary.tick();
        let Some(peer) = &mut self.peer else {
            return result;
        };
        let other = peer.tick();
        // RTL inlining can rename assertions and reorder independent probes.
        // Compare whether an assertion fired and keep the primary diagnostic.
        if matches!(
            (&result, &other),
            (
                Err(ExecutionError::Assertion(_)),
                Err(ExecutionError::Assertion(_))
            )
        ) {
            return result;
        }
        if result != other {
            return Err(format!(
                "cross-check mismatch at edge: {} {result:?}, {} {other:?}",
                self.primary.name(),
                peer.name()
            )
            .into());
        }
        result?;
        let expected = self.primary.registers()?;
        let actual = peer.registers()?;
        if expected.keys().ne(actual.keys()) {
            return Err("cross-check mismatch in register names".to_string().into());
        }
        for ((name, value), other) in expected.iter().zip(actual.values()) {
            if value != other {
                return Err(format!(
                    "cross-check mismatch for register '{name}': {} {value}, {} {other}",
                    self.primary.name(),
                    peer.name()
                )
                .into());
            }
        }
        Ok(())
    }

    fn sample(&mut self, index: usize) -> Result<Observed, ExecutionError> {
        let value = self.primary.sample(index)?;
        if let Some(peer) = &mut self.peer {
            let other = peer.sample(index)?;
            if value != other {
                let describe = |sample: &Observed| match sample {
                    Observed::Known(v) => v.to_string(),
                    Observed::Unknown(reason) => reason.clone(),
                };
                return Err(format!(
                    "cross-check mismatch at sample {index}: {} {}, {} {}",
                    self.primary.name(),
                    describe(&value),
                    peer.name(),
                    describe(&other)
                )
                .into());
            }
        }
        Ok(value)
    }
}

/// Ordinary tests compare from zero. Vastly as primary always checks the
/// test from unknown power-up state, independently of a concrete comparison.
pub(super) fn run_unit(
    program: &TestProgram,
    package: &Package,
    active_low: bool,
    options: BxTestOptions,
) -> Result<(), Failure> {
    let error = |e| program.at_declaration(e);
    let execute = |sim: &mut dyn BlockSimulation| {
        Execution {
            harness: Harness(sim),
            tick: 0,
            active_low,
            trace: None,
        }
        .execute(program.steps())
    };
    let top = &program.harness;
    let from_x = options.block_backend == BlockBackend::Vastly;
    if from_x && options.cross_check_backend.is_none() {
        let mut sim = BlockRtlSimulation::new(package, top, options.max_rtl_expansion_nodes)
            .map_err(error)?;
        sim.reset_trial(None).map_err(error)?;
        return execute(&mut sim);
    }
    let hierarchy = TrialHierarchy::prepare(package, top, options).map_err(error)?;
    let mut circuit = hierarchy.circuit().map_err(error)?;
    if options.cross_check_backend.is_some() {
        let registers = hierarchy
            .registers
            .iter()
            .map(|r| (r.name.clone(), zero_ir_value_for_type(&r.ty)))
            .collect();
        circuit.reset_trial(&registers).map_err(error)?;
    } else {
        // Both two-state engines already start at zero.
        circuit
            .drive("rst", &IrValue::bool(active_low))
            .map_err(error)?;
    }
    execute(&mut circuit)?;
    if from_x {
        let sim = circuit.rtl();
        sim.reset_trial(None).map_err(error)?;
        execute(sim)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ResetBehavior, compile, empty_package};
    use xlsynth_codegen::DEFAULT_MAX_RTL_EXPANSION_NODES;

    #[test]
    fn concrete_cross_check_detects_a_different_pre_edge_sample() -> Result<(), ExecutionError> {
        let package = compile(
            "pub block sample(clk, d: u8) -> u8 { reg q: u8; q := d; q }",
            empty_package("sample"),
            ResetBehavior::default(),
        )?;
        let block = package.get_block("sample").unwrap();
        let mut pir = BlockInterpreterSimulation::new(&package, block, &block.registers)?;
        let mut rtl = BlockRtlSimulation::new(&package, "sample", DEFAULT_MAX_RTL_EXPANSION_NODES)?;
        let zero = IrValue::make_ubits(8, 0).map_err(|e| e.to_string())?;
        let one = IrValue::make_ubits(8, 1).map_err(|e| e.to_string())?;
        pir.reset_trial(&BTreeMap::from([("q".to_owned(), zero)]))?;
        rtl.reset_trial(Some(&BTreeMap::from([("q".to_owned(), one)])))?;
        let mut circuit = BlockSimulationRunner {
            primary: Box::new(pir),
            peer: Some(Box::new(rtl)),
        };
        assert_eq!(
            circuit.sample(0).err(),
            Some(ExecutionError::Runtime(
                "cross-check mismatch at sample 0: PIR bits[8]:0, Vastly bits[8]:1".into()
            ))
        );
        circuit.tick()?;
        assert!(
            matches!(circuit.sample(0)?, Observed::Known(value) if value.bits_equals_u64_value(0))
        );
        // Disagree on a write even if the test never samples the output again.
        circuit
            .peer
            .as_mut()
            .unwrap()
            .drive("d", &IrValue::make_ubits(8, 9).unwrap())?;
        assert_eq!(
            circuit.tick().err(),
            Some(ExecutionError::Runtime(
                "cross-check mismatch for register 'q': PIR bits[8]:0, Vastly bits[8]:9".into()
            ))
        );
        Ok(())
    }
}
