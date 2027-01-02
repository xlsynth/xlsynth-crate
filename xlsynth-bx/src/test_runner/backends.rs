// SPDX-License-Identifier: Apache-2.0

//! Simulator selection and lockstep execution for clocked BX tests.

use std::collections::BTreeMap;

use xlsynth_pir::IrValue;
use xlsynth_pir::ir::{Package, Register};
use xlsynth_pir::ir_value_utils::zero_ir_value_for_type;
use xlsynth_pir_compiler::block::CompiledBlock;

use super::interpreted::PirCircuit;
use super::trial_hierarchy::TrialHierarchy;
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

/// A simulator that can be restarted from concrete register values.
pub(super) trait ConcreteCircuit: ClockedHarness {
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
        package: &'a Package,
        registers: &'a [Register],
        compiled: Option<&'a CompiledBlock>,
        options: BxTestOptions,
    ) -> Result<Self, String> {
        let block = package
            .get_top_block()
            .ok_or("missing clocked test block")?;
        let make = |backend| -> Result<Box<dyn ConcreteCircuit + 'a>, String> {
            match (backend, compiled) {
                (BlockBackend::Cranelift, Some(code)) => Ok(Box::new(
                    native::NativeSimulation::new(code, block, registers)?,
                )),
                (BlockBackend::Pir, _) | (BlockBackend::Cranelift, None) => {
                    Ok(Box::new(PirCircuit::new(package, block, registers)?))
                }
                (BlockBackend::Vastly, _) => Ok(Box::new(Simulation::for_trials(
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
    options: BxTestOptions,
) -> Result<(), Failure> {
    let error = |e| program.at_declaration(e);
    let execute = |sim: &mut dyn ClockedHarness| {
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
        let mut sim =
            Simulation::new(package, top, options.max_rtl_expansion_nodes).map_err(error)?;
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
    use xlsynth_pir::ir_parser::parse_xls_ir_package;

    #[test]
    fn native_edges_consume_fresh_samples_once() -> Result<(), ExecutionError> {
        // Linked IR can contain assertions with no reset guard.
        let package = parse_xls_ir_package(
            r#"package edges
top block dut(clk: clock, rst_n: bits[1], good: bits[1], out: bits[1], fixed: bits[1]) {
  #![reset(port="rst_n", asynchronous=false, active_low=true)]
  reg q(bits[1], reset_value=1)
  rst_n: bits[1] = input_port(name=rst_n, id=1)
  good: bits[1] = input_port(name=good, id=2)
  old: bits[1] = register_read(register=q, id=3)
  d: bits[1] = not(old, id=4)
  w: () = register_write(d, register=q, reset=rst_n, id=5)
  t: token = after_all(id=6)
  check: token = assert(t, good, message="bad input", label="valid", id=7)
  out: () = output_port(old, name=out, id=8)
  one: bits[1] = literal(value=1, id=9)
  fixed: () = output_port(one, name=fixed, id=10)
}"#,
        )
        .map_err(|e| e.to_string())?;
        let options = BxTestOptions {
            cross_check_backend: Some(BlockBackend::Pir),
            ..Default::default()
        };
        let hierarchy = TrialHierarchy::prepare(&package, "dut", options)?;
        let mut circuit = hierarchy.circuit()?;
        let low = IrValue::bool(false);
        let high = IrValue::bool(true);
        circuit.drive("rst_n", &low)?;
        assert_eq!(circuit.sample(0)?, Observed::Known(low.clone()));
        circuit.tick()?;

        // Change the assertion predicate after sampling and before the edge.
        circuit.drive("rst_n", &high)?;
        assert_eq!(circuit.sample(0)?, Observed::Known(high.clone()));
        circuit.drive("good", &high)?;
        // A literal read must not revive the stale failing assertion.
        assert_eq!(circuit.sample(1)?, Observed::Known(high.clone()));
        circuit.tick()?;
        assert_eq!(circuit.sample(0)?, Observed::Known(low.clone()));
        circuit.tick()?;
        circuit.tick()?; // The previous edge already consumed the settle.

        // A failed commit must neither toggle q nor leave a reusable settle.
        circuit.drive("good", &low)?;
        assert_eq!(circuit.sample(0)?, Observed::Known(low.clone()));
        for _ in 0..2 {
            assert_eq!(
                circuit.tick(),
                Err(ExecutionError::Assertion(
                    "IR assertion 'valid' failed: bad input".into()
                ))
            );
            assert_eq!(circuit.primary.registers()?["q"], low);
        }
        assert_eq!(circuit.sample(0)?, Observed::Known(low));

        // A new trial replaces both the committed state and the drives.
        circuit.reset_trial(&BTreeMap::from([("q".to_string(), high.clone())]))?;
        assert_eq!(circuit.sample(0)?, Observed::Known(high));
        Ok(())
    }

    #[test]
    fn concrete_cross_check_detects_a_different_pre_edge_sample() -> Result<(), ExecutionError> {
        let package = compile(
            "pub block sample(clk, d: u8) -> u8 { reg q: u8; q := d; q }",
            empty_package("sample"),
            ResetBehavior::default(),
        )?;
        let block = package.get_block("sample").unwrap();
        let mut pir = PirCircuit::new(&package, block, &block.registers)?;
        let mut rtl = Simulation::new(&package, "sample", DEFAULT_MAX_RTL_EXPANSION_NODES)?;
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
