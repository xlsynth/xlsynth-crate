// SPDX-License-Identifier: Apache-2.0

//! Seeded concrete execution of clocked BX properties.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;
use xlsynth_pir::block_transition::{BlockTransition, lower_block_transition};
use xlsynth_pir::ir::{Package, Type as IrType};
use xlsynth_pir::ir_eval::{FnEvalFailure, FnEvalResult, eval_fn_in_package};
use xlsynth_pir::ir_value_utils::zero_ir_value_for_type;
use xlsynth_pir::random_inputs::generate_uniform_value_with_rng;
use xlsynth_pir::{IrBits, IrValue};

use super::native;
use super::simulation::{Observed, Simulation};
use super::trial_hierarchy::flatten_for_trials;
use super::{
    BlockBackend, BxTestOptions, BxTestResult, ClockedHarness, Execution, ExecutionError, Failure,
    FourValuedReport, Harness, QuickCheckReport, TestProgram, check_evaluation_layouts,
    check_ir_assertions, input_name,
};
use crate::ast::{Param, Type};
use crate::typed::CheckedModule;

/// Legal QuickCheck stimulus values, including enum members inside aggregates.
pub(super) enum Stimulus {
    Uniform(IrType),
    Enum(Vec<IrBits>),
    Tuple(Vec<Stimulus>),
    Array {
        size: usize,
        element_type: IrType,
        element: Box<Stimulus>,
    },
}

impl Stimulus {
    /// Resolve BX stimulus domains against the flattened harness input layout.
    pub(super) fn for_params<'a>(
        params: &[Param],
        inputs: impl Iterator<Item = (&'a str, &'a IrType)>,
        checked: &CheckedModule,
    ) -> Result<Vec<Self>, String> {
        let inputs: HashMap<_, _> = inputs.collect();
        params
            .iter()
            .enumerate()
            .map(|(i, param)| {
                let ty = inputs
                    .get(input_name(i).as_str())
                    .ok_or_else(|| format!("missing input for parameter '{}'", param.name))?;
                Self::new(&param.ty, ty, checked)
            })
            .collect()
    }

    pub(super) fn new(ty: &Type, ir: &IrType, module: &CheckedModule) -> Result<Self, String> {
        let tuple = |types: Vec<&Type>| -> Result<Self, String> {
            let IrType::Tuple(fields) = ir else {
                return Err(format!("expected tuple layout for {ty}"));
            };
            if fields.len() != types.len() {
                return Err(format!("invalid tuple layout for {ty}"));
            }
            Ok(Self::Tuple(
                types
                    .into_iter()
                    .zip(fields)
                    .map(|(t, f)| Self::new(t, f, module))
                    .collect::<Result<_, _>>()?,
            ))
        };
        match ty {
            Type::Bits { .. } | Type::Bool | Type::Array { size: 0, .. } => {
                Ok(Self::Uniform(ir.clone()))
            }
            Type::Enum { name, .. } => {
                let definition = module
                    .enums()
                    .get(name)
                    .ok_or_else(|| format!("missing enum '{name}'"))?;
                if definition.members.is_empty() {
                    return Err(format!("cannot generate a value of empty enum '{name}'"));
                }
                Ok(Self::Enum(definition.members.values().cloned().collect()))
            }
            Type::Tuple(fields) => tuple(fields.iter().collect()),
            Type::Named(name) => {
                let definition = module
                    .structs()
                    .iter()
                    .find(|s| &s.name == name)
                    .ok_or_else(|| format!("missing struct '{name}'"))?;
                tuple(definition.fields.iter().map(|f| &f.ty).collect())
            }
            Type::Array { element, size } => {
                let IrType::Array(layout) = ir else {
                    return Err(format!("expected array layout for {ty}"));
                };
                Ok(Self::Array {
                    size: *size,
                    element_type: (*layout.element_type).clone(),
                    element: Box::new(Self::new(element, &layout.element_type, module)?),
                })
            }
            _ => Err(format!("unresolved QuickCheck parameter type '{ty}'")),
        }
    }

    pub(super) fn draw(&self, rng: &mut Pcg64Mcg) -> Result<IrValue, String> {
        match self {
            Self::Uniform(ty) => Ok(generate_uniform_value_with_rng(rng, ty)),
            Self::Enum(values) => Ok(IrValue::Bits(
                values[rng.gen_range(0..values.len())].clone(),
            )),
            Self::Tuple(fields) => Ok(IrValue::make_tuple(
                &fields
                    .iter()
                    .map(|f| f.draw(rng))
                    .collect::<Result<Vec<_>, _>>()?,
            )),
            Self::Array {
                size,
                element_type,
                element,
            } => {
                let values = (0..*size)
                    .map(|_| element.draw(rng))
                    .collect::<Result<Vec<_>, _>>()?;
                IrValue::make_array_typed(element_type.clone(), &values).map_err(|e| e.to_string())
            }
        }
    }
}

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

/// A two-state engine with reproducible trial initialization and optional
/// comparison against the RTL simulation.
pub(super) trait ConcreteCircuit {
    fn reset_trial(&mut self, state: &BTreeMap<String, IrValue>) -> Result<(), String>;
    fn drive(&mut self, name: &str, value: &IrValue) -> Result<(), String>;
    fn tick(&mut self, rtl: Option<&mut Simulation>) -> Result<(), ExecutionError>;
    fn sample(&mut self, index: usize) -> Result<IrValue, ExecutionError>;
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

    /// Sampling an output between edges does not check hardware assertions.
    fn sample(&mut self, index: usize) -> Result<IrValue, ExecutionError> {
        let value = match self.settle() {
            FnEvalResult::Success(result) => &result.value,
            FnEvalResult::Failure(failure) => &failure.value,
        };
        value
            .get_element(index)
            .map_err(|e| ExecutionError::Runtime(e.to_string()))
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

    fn tick(&mut self, rtl: Option<&mut Simulation>) -> Result<(), ExecutionError> {
        let pir = self.edge_failure().map_or(Ok(()), check_ir_assertions);
        check_edge(pir, rtl)?;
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
            .map(|i| self.sample(i))
            .collect::<Result<Vec<_>, _>>()?;
        self.args.truncate(self.transition.inputs.len());
        self.args.extend(next);
        self.settled = None;
        Ok(())
    }
}

/// Compare whether a hardware assertion fired on this edge.
pub(super) fn check_edge(
    pir: Result<(), ExecutionError>,
    rtl: Option<&mut Simulation>,
) -> Result<(), ExecutionError> {
    if let Some(rtl) = rtl {
        match (&pir, rtl.tick()) {
            (Err(ExecutionError::Assertion(message)), Ok(())) => {
                return Err(format!(
                    "Vastly cross-check mismatch: PIR reported {message}, Vastly passed"
                )
                .into());
            }
            (Ok(()), Err(ExecutionError::Assertion(message))) => {
                return Err(format!(
                    "Vastly cross-check mismatch: PIR passed, Vastly reported {message}"
                )
                .into());
            }
            (_, Ok(())) | (Err(_), Err(ExecutionError::Assertion(_))) => {
                // Both backends agreed on whether an assertion fired.
            }
            (_, Err(error)) => return Err(error),
        }
    }
    pir
}

/// Drive the two concrete engines in lockstep and compare each sampled
/// expression.
pub(super) struct Concrete<'a> {
    pub(super) pir: &'a mut dyn ConcreteCircuit,
    pub(super) rtl: Option<&'a mut Simulation>,
}

impl ClockedHarness for Concrete<'_> {
    fn drive(&mut self, name: &str, value: &IrValue) -> Result<(), String> {
        self.pir.drive(name, value)?;
        if let Some(rtl) = &mut self.rtl {
            rtl.drive(name, value)?;
        }
        Ok(())
    }
    fn tick(&mut self) -> Result<(), ExecutionError> {
        self.pir.tick(self.rtl.as_deref_mut())
    }
    fn sample(&mut self, index: usize) -> Result<Observed, ExecutionError> {
        let value = self.pir.sample(index)?;
        if let Some(rtl) = &mut self.rtl {
            match rtl.output_observed(index)? {
                Observed::Known(other) if value != other => {
                    return Err(ExecutionError::Runtime(format!(
                        "Vastly cross-check mismatch: PIR {value}, Vastly {other}"
                    )));
                }
                Observed::Unknown(reason) => {
                    return Err(ExecutionError::Runtime(format!(
                        "Vastly cross-check mismatch: PIR {value}, Vastly {reason}"
                    )));
                }
                Observed::Known(_) => { /* Both concrete samples agree. */ }
            }
        }
        Ok(Observed::Known(value))
    }
}

/// Source stimulus assignments and active edges in execution order.
#[derive(Default)]
pub(super) struct TrialTrace(Vec<TraceEvent>);

enum TraceEvent {
    Drive(usize, IrValue),
    Tick(bool),
}

impl TrialTrace {
    pub(super) fn drive(&mut self, port: usize, value: &IrValue) {
        self.0.push(TraceEvent::Drive(port, value.clone()));
    }
    pub(super) fn tick(&mut self, reset: bool) {
        self.0.push(TraceEvent::Tick(reset));
    }
    fn describe(&self, names: &BTreeMap<usize, String>) -> String {
        self.0
            .iter()
            .map(|event| match event {
                TraceEvent::Drive(port, value) => format!("{} := {value}", names[port]),
                TraceEvent::Tick(true) => "tick!(rst: true)".to_owned(),
                TraceEvent::Tick(false) => "tick!()".to_owned(),
            })
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// One reproducible input sequence and starting DUT state.
pub(super) struct Trial<'a> {
    program: &'a TestProgram,
    params: &'a [Param],
    args: Vec<IrValue>,
    registers: BTreeMap<String, IrValue>,
    active_low: bool,
}

impl<'a> Trial<'a> {
    /// The caller validates the positional stimulus and register values against
    /// the proof signature and domains before constructing this trial.
    pub(super) fn from_model(
        program: &'a TestProgram,
        params: &'a [Param],
        args: &[IrValue],
        registers: BTreeMap<String, IrValue>,
        active_low: bool,
    ) -> Self {
        Self {
            program,
            params,
            args: args.to_vec(),
            registers,
            active_low,
        }
    }

    /// Replay an ordinary property failure to recover the source assertion
    /// and the exact stimulus trace through the failing action.
    pub(super) fn replay_counterexample(
        &self,
        hardware: &Package,
        path: &Path,
    ) -> Result<String, String> {
        let flat = flatten_for_trials(hardware, &self.program.harness)?;
        let mut pir = PirCircuit::new(&flat, &self.program.harness)?;
        let mut trace = TrialTrace::default();
        match self.execute_concrete(&mut pir, None, Some(&mut trace)) {
            Err(failure) if matches!(failure.error, ExecutionError::Assertion(_)) => Ok(format!(
                "{}\n{}",
                failure.diagnostic(path, self.program),
                self.describe_stimulus(false, &trace)
            )),
            Err(failure) => Err(failure.diagnostic(path, self.program)),
            Ok(()) => Err(format!(
                "solver counterexample passed concrete replay of '{}'",
                self.program.name
            )),
        }
    }

    fn execute(
        &self,
        circuit: &mut dyn ClockedHarness,
        trace: Option<&mut TrialTrace>,
    ) -> Result<(), Failure> {
        for (i, value) in self.args.iter().enumerate() {
            circuit
                .drive(&input_name(i), value)
                .map_err(|e| self.program.at_declaration(e))?;
        }
        Execution {
            harness: Harness::Block(circuit),
            tick: 0,
            active_low: self.active_low,
            trace: trace.map(|t| (&self.program.stimulus_names, t)),
        }
        .execute(&self.program.steps)
    }

    fn execute_concrete(
        &self,
        pir: &mut dyn ConcreteCircuit,
        rtl: Option<&mut Simulation>,
        trace: Option<&mut TrialTrace>,
    ) -> Result<(), Failure> {
        pir.reset_trial(&self.registers)
            .map_err(|e| self.program.at_declaration(e))?;
        let mut concrete = Concrete { pir, rtl };
        if let Some(sim) = &mut concrete.rtl {
            sim.reset_trial(Some(&self.registers))
                .map_err(|e| self.program.at_declaration(e))?;
        }
        self.execute(&mut concrete, trace)
    }

    fn execute_from_x(
        &self,
        sim: &mut Simulation,
        trace: Option<&mut TrialTrace>,
    ) -> Result<(), Failure> {
        sim.reset_trial(None)
            .map_err(|e| self.program.at_declaration(e))?;
        self.execute(sim, trace)
    }

    /// Replay only the first reportable failure, so passing trials need no
    /// trace storage.
    fn witness(
        &self,
        path: &Path,
        origin: (u64, usize),
        failure: &Failure,
        from_x: bool,
        replay: impl FnOnce(&mut TrialTrace) -> Result<(), Failure>,
    ) -> String {
        let mut trace = TrialTrace::default();
        let replayed = replay(&mut trace);
        let mut message = format!(
            "{}\n  seed {}, trial {}\n{}",
            failure.diagnostic(path, self.program),
            origin.0,
            origin.1,
            self.describe_stimulus(from_x, &trace)
        );
        if replayed.as_ref().err() != Some(failure) {
            message.push_str("\n  failure changed during trace replay");
        }
        message
    }

    /// Format the driven values and edges shared by random and solver
    /// witnesses.
    fn describe_stimulus(&self, from_x: bool, trace: &TrialTrace) -> String {
        format!(
            "{}\n  stimulus trace: [{}]",
            self.describe_inputs(from_x),
            trace.describe(&self.program.stimulus_names)
        )
    }

    /// Describe a trial's starting point without executing the circuit.
    pub(super) fn describe_inputs(&self, from_x: bool) -> String {
        let inputs = self
            .params
            .iter()
            .zip(&self.args)
            .map(|(p, v)| format!("{}={v}", p.name))
            .collect::<Vec<_>>()
            .join(", ");
        let initial = if from_x {
            "initial registers: X".to_owned()
        } else {
            let registers = self
                .registers
                .iter()
                .map(|(n, v)| format!("{n}={v}"))
                .collect::<Vec<_>>()
                .join(", ");
            format!("concrete initial registers: [{registers}]")
        };
        format!("  inputs: [{inputs}]\n  {initial}")
    }

    /// Accumulate the all-X outcomes independently of the concrete property.
    fn observe_from_x(
        &self,
        sim: &mut Simulation,
        path: &Path,
        origin: (u64, usize),
        report: &mut FourValuedReport,
    ) -> Option<String> {
        let Err(failure) = self.execute_from_x(sim, None) else {
            report.passed += 1;
            return None;
        };
        report.record_failure(&failure.error, || {
            self.witness(path, origin, &failure, true, |trace| {
                self.execute_from_x(sim, Some(trace))
            })
        })
    }
}

/// Generate trials and execute each property against its prepared transition.
pub(super) fn run(
    program: &TestProgram,
    params: &[Param],
    package: &Package,
    checked: &CheckedModule,
    path: &Path,
    active_low: bool,
    test_options: BxTestOptions,
) -> BxTestResult {
    let options = test_options.quickcheck;
    let mut report = QuickCheckReport {
        seed: options.seed,
        trials: 0,
        four_valued: options.cross_check_vastly.then(FourValuedReport::default),
    };
    let result = (|| -> Result<Option<String>, String> {
        let package = flatten_for_trials(package, &program.harness)?;
        let block = package.get_top_block().ok_or("missing QuickCheck block")?;
        let compiled = match test_options.block_backend {
            BlockBackend::Cranelift => native::compile(&package, &program.harness)?,
            // Compare the selected RTL backend with interpreted PIR.
            BlockBackend::Vastly => None,
        };
        let mut pir = native::prepare(&package, compiled.as_ref(), active_low)?;
        let mut rtl = (options.cross_check_vastly
            || test_options.block_backend == BlockBackend::Vastly)
            .then(|| {
                Simulation::from_flattened(
                    &package,
                    &program.harness,
                    test_options.max_rtl_expansion_nodes,
                )
            })
            .transpose()?;
        let stimuli = Stimulus::for_params(
            params,
            block
                .input_ports()
                .map(|p| (block.port_name(p), block.port_type(p))),
            checked,
        )?;
        let mut rng = Pcg64Mcg::seed_from_u64(options.seed);
        for number in 1..=options.trials.get() {
            let args = stimuli
                .iter()
                .map(|s| s.draw(&mut rng))
                .collect::<Result<Vec<_>, _>>()?;
            let registers = block
                .registers
                .iter()
                .map(|r| {
                    (
                        r.name.clone(),
                        generate_uniform_value_with_rng(&mut rng, &r.ty),
                    )
                })
                .collect();
            let trial = Trial {
                program,
                params,
                args,
                registers,
                active_low,
            };
            report.trials = number;
            let concrete = trial.execute_concrete(pir.as_mut(), rtl.as_mut(), None);
            let x_error = match (&mut rtl, &mut report.four_valued) {
                (Some(sim), Some(four)) => {
                    trial.observe_from_x(sim, path, (options.seed, number), four)
                }
                _ => None,
            };
            if let Err(failure) = concrete {
                let mut message =
                    trial.witness(path, (options.seed, number), &failure, false, |trace| {
                        trial.execute_concrete(pir.as_mut(), rtl.as_mut(), Some(trace))
                    });
                if let Some(error) = x_error {
                    message.push_str(&format!("\n  four-valued execution error: {error}"));
                }
                return Ok(Some(message));
            }
            if x_error.is_some() {
                return Ok(x_error);
            }
        }
        Ok(None)
    })();
    let failure =
        result.unwrap_or_else(|e| Some(program.at_declaration(e).diagnostic(path, program)));
    BxTestResult {
        name: program.name.clone(),
        failure,
        quickcheck: Some(report),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ImportOptions, QuickCheckOptions, ResetBehavior, compile, empty_package,
        run_tests_with_options, run_tests_with_quickcheck,
    };
    use xlsynth_codegen::DEFAULT_MAX_RTL_EXPANSION_NODES;
    use xlsynth_pir::block_inline::flatten_block_hierarchy;
    use xlsynth_pir::ir_parser::parse_xls_ir_package;

    #[test]
    fn linked_block_assertions_sample_only_on_unmasked_rising_edges() -> Result<(), String> {
        let ir = r#"package linked
block guarded(clk: clock, rst: bits[1], good: bits[1], out: bits[1]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  rst: bits[1] = input_port(name=rst, id=1)
  good: bits[1] = input_port(name=good, id=2)
  t: token = after_all(id=3)
  checked: token = assert(t, good, message="bad value", label="value_ok", id=4)
  out: () = output_port(good, name=out, id=5)
}
block resetless(clk: clock, good: bits[1], out: bits[1]) {
  good: bits[1] = input_port(name=good, id=6)
  t: token = after_all(id=7)
  checked: token = assert(t, good, message="resetless value", label="resetless_ok", id=8)
  out: () = output_port(good, name=out, id=9)
}"#;
        let source = r#"extern block guarded(clk, rst, good: bool) -> bool;
extern block resetless(clk, good: bool) -> bool;
#[quickcheck] block between_edges() -> bool {
    reg good: bool;
    let value = guarded(good);
    assert_eq(value, false);
    good := true;
    tick!();
    good := false;
    !value
}
#[quickcheck] block during_reset() -> bool {
    let a = guarded(false);
    let b = resetless(false);
    tick!(rst: true);
    !(a || b)
}
#[quickcheck] block after_reset() -> bool {
    let value = guarded(false);
    tick!(rst: true);
    tick!();
    value
}"#;
        for active_low in [false, true] {
            let ir = ir.replace("active_low=false", &format!("active_low={active_low}"));
            let package = parse_xls_ir_package(&ir).map_err(|e| e.to_string())?;
            let report = run_tests_with_quickcheck(
                source,
                Path::new("edges.bx"),
                package,
                ResetBehavior {
                    asynchronous: false,
                    active_low,
                },
                &ImportOptions::default(),
                true,
                QuickCheckOptions {
                    trials: std::num::NonZeroUsize::MIN,
                    ..Default::default()
                },
            )?;
            assert_eq!(report.tests[0].failure, None);
            assert_eq!(report.tests[1].failure, None);
            assert_eq!(
                report.tests[2]
                    .failure
                    .as_deref()
                    .and_then(|f| f.lines().next()),
                Some(
                    "edges.bx:21:5: test 'after_reset' at tick 1: IR assertion 'value_ok' failed: bad value"
                )
            );
        }
        Ok(())
    }

    #[test]
    fn clocked_hardware_assertions_use_clamped_reads() -> Result<(), String> {
        let package = parse_xls_ir_package(
            r#"package linked
fn lookup(xs: bits[8][2] id=1, i: bits[8] id=2) -> bits[8] {
  ret selected: bits[8] = array_index(xs, indices=[i], assumed_in_bounds=true, id=3)
}"#,
        )
        .map_err(|e| e.to_string())?;
        let source = r#"extern fn lookup(xs: u8[2], i: u8) -> u8;
const DATA: u8[2] = [u8:17, u8:29];
block monitor(clk, i: u8) -> bool {
    assert!(lookup(DATA, i) == u8:29);
    true
}
#[quickcheck] block clamped_predicate() -> bool {
    let ok = monitor(u8:2);
    tick!();
    ok
}
#[quickcheck] block masked() -> bool {
    let ok = monitor(u8:0);
    tick!(rst: true);
    ok
}"#;
        let report = run_tests_with_quickcheck(
            source,
            Path::new("predicates.bx"),
            package,
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
            QuickCheckOptions {
                trials: std::num::NonZeroUsize::MIN,
                cross_check_vastly: true,
                ..Default::default()
            },
        )?;
        assert_eq!(report.tests.len(), 2);
        for test in report.tests {
            assert_eq!(test.failure, None, "{}", test.name);
        }
        Ok(())
    }

    #[test]
    fn reset_masks_assertions_in_nested_linked_calls() -> Result<(), String> {
        let package = parse_xls_ir_package(
            r#"package linked
fn read(i: bits[8] id=1) -> bits[8] {
  xs: bits[8][2] = literal(value=[17, 29], id=2)
  ret selected: bits[8] = array_index(xs, indices=[i], assumed_in_bounds=true, id=3)
}
fn checked(i: bits[8] id=4) -> bits[8] {
  selected: bits[8] = invoke(i, to_apply=read, id=5)
  last: bits[8] = literal(value=29, id=6)
  good: bits[1] = eq(selected, last, id=7)
  start: token = after_all(id=8)
  checked: token = assert(start, good, message="bad word", label="word_ok", id=9)
  ret pass: bits[8] = literal(value=0, id=10)
}
fn body(j: bits[1] id=11, acc: bits[8] id=12, i: bits[8] id=13) -> bits[8] {
  indices: bits[8][1] = array(i, id=14)
  checks: bits[8][1] = map(indices, to_apply=checked, id=15)
  ret carry: bits[8] = identity(acc, id=16)
}
fn repeated(init: bits[8] id=17, i: bits[8] id=18) -> bits[8] {
  ret run: bits[8] = counted_for(init, trip_count=1, stride=1, body=body, invariant_args=[i], id=19)
}
block monitor(clk: clock, i: bits[8], later: bits[8], out: bits[1]) {
  i: bits[8] = input_port(name=i, id=20)
  later: bits[8] = input_port(name=later, id=21)
  init: bits[8] = literal(value=0, id=22)
  check: bits[8] = invoke(init, i, to_apply=repeated, id=23)
  unrelated: bits[8] = invoke(later, to_apply=read, id=24)
  empty: bits[8] = counted_for(unrelated, trip_count=0, stride=1, body=body, invariant_args=[later], id=25)
  yes: bits[1] = literal(value=1, id=26)
  out: () = output_port(yes, name=out, id=27)
}"#,
        )
        .map_err(|e| e.to_string())?;
        let source = r#"extern block monitor(clk, i: u8, later: u8) -> bool;
#[quickcheck] block clamped_index() -> bool {
    let ok = monitor(u8:2, u8:1);
    tick!();
    ok
}
#[quickcheck] block after_reset() -> bool {
    let ok = monitor(u8:0, u8:1);
    tick!(rst: true);
    tick!();
    ok
}
#[quickcheck] block unrelated() -> bool {
    let ok = monitor(u8:1, u8:0);
    tick!();
    ok
}"#;
        for block_backend in [BlockBackend::Cranelift, BlockBackend::Vastly] {
            for active_low in [false, true] {
                let report = run_tests_with_options(
                    source,
                    Path::new("linked.bx"),
                    package.clone(),
                    ResetBehavior {
                        active_low,
                        asynchronous: false,
                    },
                    &ImportOptions::default(),
                    true,
                    BxTestOptions {
                        block_backend,
                        quickcheck: QuickCheckOptions {
                            trials: std::num::NonZeroUsize::MIN,
                            cross_check_vastly: true,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                )?;
                assert_eq!(report.tests[0].failure, None);
                assert_eq!(
                    report.tests[1]
                        .failure
                        .as_deref()
                        .and_then(|f| f.lines().next()),
                    Some(
                        "linked.bx:10:5: test 'after_reset' at tick 1: IR assertion 'word_ok' failed: bad word"
                    )
                );
                assert_eq!(report.tests[2].failure, None);
            }
        }
        Ok(())
    }

    #[test]
    fn clamped_reads_are_available_between_edges_and_on_reset() -> Result<(), String> {
        let package = parse_xls_ir_package(
            r#"package linked
fn lookup(xs: bits[8][2] id=1, i: bits[8] id=2) -> bits[8] {
  t: token = after_all(id=3)
  bad: bits[1] = literal(value=0, id=4)
  checked: token = assert(t, bad, message="bad call", label="called", id=5)
  ret selected: bits[8] = array_index(xs, indices=[i], assumed_in_bounds=true, id=6)
}
block select_word(clk: clock, i: bits[8], out: bits[8]) {
  i: bits[8] = input_port(name=i, id=7)
  xs: bits[8][2] = literal(value=[17, 29], id=8)
  value: bits[8] = invoke(xs, i, to_apply=lookup, id=9)
  out: () = output_port(value, name=out, id=10)
}"#,
        )
        .map_err(|e| e.to_string())?;
        let source = r#"extern block select_word(clk, i: u8) -> u8;
block store(clk, i: u8) -> u8 { let d = select_word(i); reg q: u8; q := d; q }
#[quickcheck] block clamped_sample() -> bool {
    let first = select_word(u8:0);
    let clamped = select_word(u8:2);
    first == u8:17 && clamped == u8:29
}
#[quickcheck] block capture_on_reset() -> bool {
    let q = store(u8:2);
    tick!(rst: true);
    q == u8:29
}"#;
        let report = run_tests_with_quickcheck(
            source,
            Path::new("contracts.bx"),
            package,
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
            QuickCheckOptions {
                trials: std::num::NonZeroUsize::MIN,
                cross_check_vastly: true,
                ..Default::default()
            },
        )?;
        assert_eq!(report.tests.len(), 2);
        for test in report.tests {
            assert_eq!(test.failure, None, "{}", test.name);
        }
        Ok(())
    }

    #[test]
    fn clocked_samples_and_register_writes_ignore_bounds_assumptions() -> Result<(), String> {
        let package = parse_xls_ir_package(
            r#"package linked
fn lookup(a: bits[8][2] id=1, i: bits[8] id=2) -> bits[8] {
  updated: bits[8][2] = array_update(a, i, indices=[i], assumed_in_bounds=true, id=3)
  ret selected: bits[8] = array_index(updated, indices=[i], assumed_in_bounds=true, id=4)
}"#,
        )
        .map_err(|e| e.to_string())?;
        let source = r#"extern fn lookup(a: u8[2], i: u8) -> u8;
const DATA: u8[2] = [u8:17, u8:29];
enum Empty : u2 {}
block read(clk, idx: u8) -> u8 {
    reg q: u8;
    q := lookup(DATA, idx);
    q
}
#[quickcheck] block empty_stimulus(xs: Empty[0]) -> bool {
    xs == xs && lookup(DATA, u8:2) == u8:29
}
#[quickcheck] block writes() -> bool {
    reg idx: u8 = u8:2;
    let q = read(idx);
    tick!();
    assert_eq(q, u8:29);
    idx := u8:0;
    assert_eq(lookup(DATA, idx), u8:0);
    tick!();
    assert_eq(q, u8:0);
    idx := u8:2;
    assert_eq(lookup(DATA, idx), u8:29);
    tick!(rst: true);
    q == u8:29
}"#;
        let options = QuickCheckOptions {
            trials: std::num::NonZeroUsize::MIN,
            ..Default::default()
        };
        let report = run_tests_with_quickcheck(
            source,
            Path::new("bounds.bx"),
            package,
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
            options,
        )?;
        assert_eq!(report.tests.len(), 2);
        for test in report.tests {
            assert_eq!(test.failure, None, "{}", test.name);
        }
        Ok(())
    }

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
            pir: &mut pir,
            rtl: Some(&mut rtl),
        };
        assert_eq!(
            circuit.sample(0).err(),
            Some(ExecutionError::Runtime(
                "Vastly cross-check mismatch: PIR bits[8]:0, Vastly bits[8]:1".into()
            ))
        );
        circuit.tick()?;
        assert!(
            matches!(circuit.sample(0)?, Observed::Known(value) if value.bits_equals_u64_value(0))
        );
        Ok(())
    }
}
