// SPDX-License-Identifier: Apache-2.0

//! Randomized and exhaustive concrete execution of BX properties.

mod exhaustive;

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;
use xlsynth_pir::block_inline::extract_modeled_block_hierarchy;
use xlsynth_pir::ir::{Fn, Package, Register, Type as IrType};
use xlsynth_pir::random_inputs::generate_uniform_value_with_rng;
use xlsynth_pir::{IrBits, IrValue};

use super::backends::{BlockSimulationBackend, BlockSimulationRunner};
use super::interpreted::BlockInterpreterSimulation;
use super::simulation::BlockRtlSimulation;
use super::trial_hierarchy::TrialHierarchy;
use super::unit_function::PreparedFunction;
use super::{
    BlockSimulation, BxTestOptions, BxTestResult, Execution, ExecutionError, Failure,
    FourValuedReport, Harness, QuickCheckReport, TestProgram, input_name,
};
use crate::ast::{Param, QuickCheckCases, TestKind, Type};
use crate::lower::AssertionCatalog;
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
    /// Function inputs retain declaration order, but their IR names may
    /// have been escaped to avoid reserved symbols.
    pub(super) fn for_function(
        params: &[Param],
        function: &Fn,
        checked: &CheckedModule,
    ) -> Result<Vec<Self>, String> {
        if function.params.len() != params.len() {
            return Err(format!("argument count mismatch for '{}'", function.name));
        }
        params
            .iter()
            .zip(function.param_nodes())
            .map(|(param, input)| Self::new(&param.ty, &input.ty, checked))
            .collect()
    }

    /// Resolve BX stimulus domains against the harness input layout.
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
        package: &Package,
        path: &Path,
        assertions: &AssertionCatalog,
        registers: &[Register],
    ) -> Result<String, String> {
        let mut trace = TrialTrace::default();
        let replay = match self.program.kind {
            TestKind::Function => PreparedFunction::new(self.program, package, assertions)
                .and_then(|execution| execution.execute(&self.args)),
            TestKind::Block => {
                // Bind the proof's ordered state directly to the original
                // circuit so failures retain their instance paths.
                let hierarchy = extract_modeled_block_hierarchy(package, &self.program.harness)?;
                let block = hierarchy
                    .get_top_block()
                    .ok_or("missing QuickCheck block")?;
                let mut pir = BlockInterpreterSimulation::new(&hierarchy, block, registers)?;
                pir.reset_trial(&self.registers)?;
                self.execute(&mut pir, Some(&mut trace))
            }
        };
        match replay {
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
        circuit: &mut dyn BlockSimulation,
        trace: Option<&mut TrialTrace>,
    ) -> Result<(), Failure> {
        Execution {
            harness: Harness(circuit),
            tick: 0,
            active_low: self.active_low,
            trace: trace.map(|t| (&self.program.stimulus_names, t)),
        }
        .execute_trial(self.program, &self.args)
    }

    fn execute_concrete(
        &self,
        circuit: &mut BlockSimulationRunner<'_>,
        trace: Option<&mut TrialTrace>,
    ) -> Result<(), Failure> {
        circuit
            .reset_trial(&self.registers)
            .map_err(|e| self.program.at_declaration(e))?;
        self.execute(circuit, trace)
    }

    fn execute_from_x(
        &self,
        sim: &mut BlockRtlSimulation,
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
        let inputs = self.describe_inputs(from_x);
        if self.program.kind == TestKind::Function {
            return inputs;
        }
        format!(
            "{inputs}\n  stimulus trace: [{}]",
            trace.describe(&self.program.stimulus_names)
        )
    }

    /// Describe a trial's starting point without executing the circuit.
    pub(super) fn describe_inputs(&self, from_x: bool) -> String {
        let inputs = describe_arguments(self.params, &self.args);
        if self.program.kind == TestKind::Function {
            return inputs;
        }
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
        format!("{inputs}\n  {initial}")
    }

    /// Accumulate the all-X outcomes independently of the concrete property.
    fn observe_from_x(
        &self,
        sim: &mut BlockRtlSimulation,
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

/// Draw parameters in declaration order, before any hardware register values.
fn draw_arguments(stimuli: &[Stimulus], rng: &mut Pcg64Mcg) -> Result<Vec<IrValue>, String> {
    stimuli.iter().map(|s| s.draw(rng)).collect()
}

/// Format only source parameters, never the harness's loop or snapshot inputs.
fn describe_arguments(params: &[Param], args: &[IrValue]) -> String {
    let inputs = params
        .iter()
        .zip(args)
        .map(|(p, v)| format!("{}={v}", p.name))
        .collect::<Vec<_>>()
        .join(", ");
    format!("  inputs: [{inputs}]")
}

/// Generate and execute trials against one prepared function or circuit.
pub(super) fn run(
    program: &TestProgram,
    package: &Package,
    checked: &CheckedModule,
    assertions: &AssertionCatalog,
    path: &Path,
    active_low: bool,
    test_options: BxTestOptions,
) -> BxTestResult {
    let signature = program.quickcheck.as_ref().expect("a QuickCheck program");
    let options = test_options.quickcheck;
    let params = &signature.params;
    let trials = match signature.cases {
        QuickCheckCases::Counted(count) => count,
        QuickCheckCases::Default | QuickCheckCases::Exhaustive => options.trials,
    };
    let mut report = QuickCheckReport {
        seed: options.seed,
        exhaustive: signature.cases == QuickCheckCases::Exhaustive,
        trials: 0,
        four_valued: (program.kind == TestKind::Block
            && test_options.should_run_four_valued_execution())
        .then(FourValuedReport::default),
    };
    let result = (|| -> Result<Option<String>, String> {
        let mut rng = Pcg64Mcg::seed_from_u64(options.seed);
        if program.kind == TestKind::Function {
            let execution = match PreparedFunction::new(program, package, assertions) {
                Ok(execution) => execution,
                Err(failure) => return Ok(Some(failure.diagnostic(path, program))),
            };
            let stimuli = Stimulus::for_function(params, execution.function, checked)?;
            let arguments: Box<dyn Iterator<Item = _>> = if report.exhaustive {
                Box::new(exhaustive::arguments(stimuli)?)
            } else {
                Box::new((0..trials.get()).map(move |_| draw_arguments(&stimuli, &mut rng)))
            };
            for args in arguments {
                let args = args?;
                report.trials += 1;
                if let Err(failure) = execution.execute(&args) {
                    let case = if report.exhaustive {
                        format!("exhaustive case {}", report.trials)
                    } else {
                        format!("seed {}, trial {}", report.seed, report.trials)
                    };
                    return Ok(Some(format!(
                        "{}\n  {case}\n{}",
                        failure.diagnostic(path, program),
                        describe_arguments(params, &args),
                    )));
                }
            }
            return Ok(None);
        }
        let hierarchy = TrialHierarchy::prepare(package, &program.harness, test_options)?;
        let block = hierarchy
            .package
            .get_top_block()
            .ok_or("missing QuickCheck block")?;
        let mut circuit = hierarchy.circuit()?;
        let stimuli = Stimulus::for_params(
            params,
            block
                .input_ports()
                .map(|p| (block.port_name(p), block.port_type(p))),
            checked,
        )?;
        for number in 1..=trials.get() {
            let args = draw_arguments(&stimuli, &mut rng)?;
            let registers = hierarchy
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
            let concrete = trial.execute_concrete(&mut circuit, None);
            let x_error = report.four_valued.as_mut().and_then(|four| {
                trial.observe_from_x(circuit.rtl(), path, (options.seed, number), four)
            });
            if let Err(failure) = concrete {
                // A failed native tick invalidates its continuation. Reuse
                // the compiled hierarchy with fresh state for replay.
                drop(circuit);
                let mut message =
                    trial.witness(path, (options.seed, number), &failure, false, |trace| {
                        let mut replay =
                            hierarchy.circuit().map_err(|e| program.at_declaration(e))?;
                        trial.execute_concrete(&mut replay, Some(trace))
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
        BlockBackend, ImportOptions, QuickCheckOptions, ResetBehavior, empty_package, run_tests,
        run_tests_with_options, run_tests_with_quickcheck,
    };
    use xlsynth_pir::ir_parser::parse_xls_ir_package;

    #[test]
    fn function_trials_check_only_active_helpers_before_the_predicate() -> Result<(), String> {
        let source = r#"fn checked(x: bool) -> bool {
    assert_eq(x, false);
    false
}
#[quickcheck(exhaustive)] fn property(x: bool) -> bool {
    if x { checked(x) } else { true }
}
#[quickcheck(exhaustive)] fn inactive(x: bool) -> bool {
    if !x { !checked(x) } else { true }
}
#[quickcheck(exhaustive)] fn predicate(x: bool) -> bool {
    !x
}"#;
        let report = run_tests(
            source,
            Path::new("helpers.bx"),
            empty_package("helpers"),
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
        )?;
        for test in &report.tests {
            assert_eq!(test.quickcheck.as_ref().expect("QuickCheck").trials, 2);
        }
        let failures: Vec<_> = report.tests.iter().map(|t| t.failure.as_deref()).collect();
        assert_eq!(
            failures,
            [
                Some(
                    r#"helpers.bx:2:5: test 'property': assert_eq failed: actual bits[1]:1, expected bits[1]:0
  exhaustive case 2
  inputs: [x=bits[1]:1]"#
                ),
                None,
                Some(
                    r#"helpers.bx:12:5: test 'predicate': assertion failed: quickcheck property returned false
  exhaustive case 2
  inputs: [x=bits[1]:1]"#
                ),
            ]
        );
        Ok(())
    }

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
            let report = run_tests_with_options(
                source,
                Path::new("edges.bx"),
                package,
                ResetBehavior {
                    asynchronous: false,
                    active_low,
                },
                &ImportOptions::default(),
                true,
                BxTestOptions {
                    cross_check_backend: Some(BlockBackend::Pir),
                    quickcheck: QuickCheckOptions {
                        trials: std::num::NonZeroUsize::MIN,
                        seed: 0,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )?;
            assert_eq!(report.tests[0].failure, None);
            assert_eq!(report.tests[1].failure, None);
            // A native assertion invalidates its continuation. Witness replay
            // must still reach the failing edge and record both ticks.
            assert_eq!(
                report.tests[2].failure.as_deref(),
                Some(
                    r#"edges.bx:21:5: test 'after_reset' at tick 1: IR assertion 'bx_inst_0.value_ok' failed: bad value
  seed 0, trial 1
  inputs: []
  concrete initial registers: []
  stimulus trace: [tick!(rst: true), tick!()]"#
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
    assert!(lookup(DATA, i) == u8:29, "reads_last_element");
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
                        cross_check_backend: Some(if block_backend == BlockBackend::Vastly {
                            BlockBackend::Cranelift
                        } else {
                            BlockBackend::Vastly
                        }),
                        quickcheck: QuickCheckOptions {
                            trials: std::num::NonZeroUsize::MIN,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                )?;
                assert_eq!(report.tests[0].failure, None);
                let message = report.tests[1]
                    .failure
                    .as_deref()
                    .expect("failing edge")
                    .lines()
                    .next()
                    .unwrap();
                let label = message
                    .strip_prefix("linked.bx:10:5: test 'after_reset' at tick 1: IR assertion '")
                    .and_then(|s| s.strip_suffix("' failed: bad word"))
                    .unwrap_or_else(|| panic!("{message}"));
                if block_backend == BlockBackend::Vastly {
                    // RTL prefixes the label with a call ID that depends on
                    // the reset logic in the flattened hierarchy.
                    let id = label
                        .strip_prefix("invoke_")
                        .and_then(|s| s.strip_suffix("_word_ok"));
                    assert!(id.is_some_and(|n| n.parse::<u64>().is_ok()), "{message}");
                } else {
                    assert_eq!(label, "word_ok");
                }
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
}
