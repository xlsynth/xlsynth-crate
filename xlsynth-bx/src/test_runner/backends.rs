// SPDX-License-Identifier: Apache-2.0

//! Simulator selection and lockstep execution for clocked BX tests.

use std::collections::BTreeMap;

use xlsynth_pir::IrValue;
use xlsynth_pir::ir::Package;
use xlsynth_pir::ir_value_utils::zero_ir_value_for_type;
use xlsynth_pir_compiler::block::CompiledBlock;

use super::interpreted::PirCircuit;
use super::native::UnitCompilation;
use super::trial_hierarchy::flatten_for_trials;
use super::{
    BlockBackend, BxTestOptions, ClockedHarness, Execution, ExecutionError, Failure, Harness,
    Observed, Simulation, TestProgram, native,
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
        flat: &Package,
        top: &str,
    ) -> Result<Option<CompiledBlock>, String> {
        if self.block_backend != BlockBackend::Cranelift
            && self.cross_check_backend != Some(BlockBackend::Cranelift)
        {
            return Ok(None);
        }
        native::compile(flat, top, self.cross_check_backend.is_none())
    }
}

/// A simulator that can be restarted from concrete register values.
pub(super) trait ConcreteCircuit: ClockedHarness {
    /// Return the backend name used in cross-check diagnostics.
    fn name(&self) -> &'static str;

    /// Start a trial by loading `state` without advancing the clock. Clear
    /// cached samples, zero the data inputs, and deassert hardware reset.
    /// `state` must contain exactly the flattened block's registers, keyed by
    /// PIR name, with each value matching its register's declared type.
    fn reset_trial(&mut self, state: &BTreeMap<String, IrValue>) -> Result<(), String>;

    /// Snapshot committed register values by flattened PIR name for comparison
    /// after a successful tick. Return an error if any value is unknown.
    fn registers(&self) -> Result<BTreeMap<String, IrValue>, String>;

    /// Borrow the Vastly simulator for a separate trial with unknown initial
    /// register values. Other backends return `None`.
    fn rtl(&mut self) -> Option<&mut Simulation> {
        None
    }
}

/// Executes one simulator, optionally checking observations and edges against
/// another. Without a peer, no state snapshots are taken.
pub(super) struct Concrete<'a> {
    primary: Box<dyn ConcreteCircuit + 'a>,
    peer: Option<Box<dyn ConcreteCircuit + 'a>>,
}

impl<'a> Concrete<'a> {
    pub(super) fn new(
        flat: &'a Package,
        compiled: Option<&'a CompiledBlock>,
        options: BxTestOptions,
    ) -> Result<Self, String> {
        let block = flat.get_top_block().ok_or("missing clocked test block")?;
        let make = |backend| -> Result<Box<dyn ConcreteCircuit + 'a>, String> {
            match (backend, compiled) {
                (BlockBackend::Cranelift, Some(code)) => {
                    Ok(Box::new(native::NativeSimulation::new(code, block)?))
                }
                (BlockBackend::Pir, _) | (BlockBackend::Cranelift, None) => {
                    Ok(Box::new(PirCircuit::new(flat, &block.name)?))
                }
                (BlockBackend::Vastly, _) => Ok(Box::new(Simulation::from_flattened(
                    flat,
                    &block.name,
                    options.max_rtl_expansion_nodes,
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
    pub(super) fn rtl(&mut self) -> &mut Simulation {
        self.primary
            .rtl()
            .or_else(|| self.peer.as_mut()?.rtl())
            .expect("an X run requires a Vastly simulator")
    }
}

impl ClockedHarness for Concrete<'_> {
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
    mut options: BxTestOptions,
) -> Result<(), Failure> {
    let error = |e| program.at_declaration(e);
    let execute = |sim: &mut dyn ClockedHarness| {
        Execution {
            harness: Harness::Block(sim),
            tick: 0,
            active_low,
            trace: None,
        }
        .execute(program.steps())
    };
    let top = &program.harness;
    let from_x = options.block_backend == BlockBackend::Vastly;
    if from_x && options.cross_check_backend.is_none() {
        let mut sim =
            Simulation::new(package, top, options.max_rtl_expansion_nodes).map_err(error)?;
        sim.reset_trial(None).map_err(error)?;
        return execute(&mut sim);
    }
    // QuickCheck and cross-checks require a flat register layout.
    if options.block_backend == BlockBackend::Cranelift && options.cross_check_backend.is_none() {
        match native::compile_unit(package, top).map_err(error)? {
            UnitCompilation::Compiled(compiled) => {
                let block = package.get_block(top).expect("compiled test block");
                let mut sim = native::NativeSimulation::new(&compiled, block).map_err(error)?;
                sim.drive("rst", &IrValue::bool(active_low))
                    .map_err(error)?;
                return execute(&mut sim);
            }
            UnitCompilation::RetryFlattened => {
                // Keep Cranelift for the flat circuit below.
            }
            UnitCompilation::UseInterpreter => options.block_backend = BlockBackend::Pir,
        }
    }
    let flat = flatten_for_trials(package, top).map_err(error)?;
    let compiled = options.compile(&flat, top).map_err(error)?;
    let mut circuit = Concrete::new(&flat, compiled.as_ref(), options).map_err(error)?;
    if options.cross_check_backend.is_some() {
        let registers = flat
            .get_top_block()
            .expect("prepared test block")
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
    use xlsynth_pir::block_inline::flatten_block_hierarchy;

    #[test]
    fn concrete_cross_check_detects_a_different_pre_edge_sample() -> Result<(), ExecutionError> {
        let package = compile(
            "pub block sample(clk, d: u8) -> u8 { reg q: u8; q := d; q }",
            empty_package("sample"),
            ResetBehavior::default(),
        )?;
        let flat = flatten_block_hierarchy(&package, "sample")?;
        let mut pir = PirCircuit::new(&flat, "sample")?;
        let mut rtl = Simulation::from_flattened(&flat, "sample", DEFAULT_MAX_RTL_EXPANSION_NODES)?;
        let zero = IrValue::make_ubits(8, 0).map_err(|e| e.to_string())?;
        let one = IrValue::make_ubits(8, 1).map_err(|e| e.to_string())?;
        pir.reset_trial(&BTreeMap::from([("q".to_owned(), zero)]))?;
        rtl.reset_trial(Some(&BTreeMap::from([("q".to_owned(), one)])))?;
        let mut circuit = Concrete {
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
