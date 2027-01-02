// SPDX-License-Identifier: Apache-2.0

//! Run function tests and properties in PIR and drive clocked testbenches.

mod backends;
mod interpreted;
pub(crate) mod invariant;
mod invariant_trials;
#[cfg(test)]
mod mixed_suite_tests;
mod native;
mod proof;
mod proof_bounds;
mod proof_domain;
mod prove;
mod quickcheck;
mod simulation;
mod trial_hierarchy;
mod unit_function;

pub use prove::{BxProofCase, BxProofSuite, BxQuickCheckProof, prepare_quickcheck_proofs};

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

use xlsynth_pir::block_eval::BlockEvalError;
use xlsynth_pir::ir::{Fn, NodeGraph, Package, PackageMember};
use xlsynth_pir::ir_eval::FnEvalFailure;
use xlsynth_pir::ir_utils::is_valid_package_name;
use xlsynth_pir::{IrBits, IrValue};

use crate::ast::{QuickCheckSignature, SourcePosition, TestKind};
use crate::lower::{LoweredModule, lower_with_imports};
use crate::{
    BxWarning, CheckedModule, ImportOptions, ResetBehavior, bx_import, check, set_root_path,
};
use simulation::{BlockRtlSimulation, Observed};

/// Concrete trials per property, reproducible from the same seed.
#[derive(Clone, Copy, Debug)]
pub struct QuickCheckOptions {
    /// Trials per randomized property unless it declares its own test count.
    pub trials: NonZeroUsize,
    /// Each property starts its own stream from this suite seed. The default
    /// draws a fresh seed; any explicit value, including zero, is replayable.
    pub seed: u64,
    /// Legacy Vastly comparison with an additional X run for properties.
    pub cross_check_vastly: bool,
}

impl QuickCheckOptions {
    /// Match the default number of randomized cases in DSLX.
    pub const DEFAULT_TRIALS: NonZeroUsize = NonZeroUsize::new(1_000).unwrap();
}

impl Default for QuickCheckOptions {
    fn default() -> Self {
        Self {
            trials: Self::DEFAULT_TRIALS,
            seed: rand::random(),
            cross_check_vastly: false,
        }
    }
}

/// Execution engine for `#[test] block` and `#[quickcheck] block` programs.
/// Concrete QuickCheck trials use seeded initial register values with every
/// backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlockBackend {
    /// Two-state PIR simulation. Unit tests start registers and data drives at
    /// zero. When running alone, unsupported operations or types use PIR.
    #[default]
    Cranelift,
    /// Two-state PIR interpreter.
    Pir,
    /// Four-state RTL simulation. As primary, checks unknown DUT power-up
    /// state.
    Vastly,
}

/// Concrete test settings, including how many cycles to sample in each
/// invariant trial.
#[derive(Clone, Copy, Debug)]
pub struct BxTestOptions {
    pub block_backend: BlockBackend,
    /// Optional peer for lockstep concrete execution.
    pub cross_check_backend: Option<BlockBackend>,
    pub quickcheck: QuickCheckOptions,
    pub invariant_cycles: NonZeroUsize,
    /// Maximum additional IR nodes when expanding maps and counted loops for
    /// RTL simulation.
    pub max_rtl_expansion_nodes: usize,
}

impl Default for BxTestOptions {
    fn default() -> Self {
        Self {
            block_backend: BlockBackend::default(),
            cross_check_backend: None,
            quickcheck: QuickCheckOptions::default(),
            invariant_cycles: NonZeroUsize::new(16).unwrap(),
            max_rtl_expansion_nodes: xlsynth_codegen::DEFAULT_MAX_RTL_EXPANSION_NODES,
        }
    }
}

/// Outcomes from starting the RTL at X, independent of the concrete trials.
#[derive(Clone, Debug, Default)]
pub struct FourValuedReport {
    pub passed: usize,
    pub failed: usize,
    pub indeterminate: usize,
    pub first_false: Option<String>,
    pub first_indeterminate: Option<String>,
}

impl FourValuedReport {
    /// Retain the first witness for each four-state outcome. A simulator error
    /// prevents classification and must be reported by the enclosing test.
    fn record_failure(
        &mut self,
        error: &ExecutionError,
        witness: impl FnOnce() -> String,
    ) -> Option<String> {
        let first = match error {
            ExecutionError::Assertion(_) => {
                self.failed += 1;
                &mut self.first_false
            }
            ExecutionError::Unknown(_) => {
                self.indeterminate += 1;
                &mut self.first_indeterminate
            }
            ExecutionError::Runtime(_) => return Some(witness()),
        };
        first.get_or_insert_with(witness);
        None
    }
}

/// Trial count and seed for one property, with optional four-valued outcomes.
#[derive(Clone, Debug)]
pub struct QuickCheckReport {
    /// The suite seed, unused when enumerating the entire input domain.
    pub seed: u64,
    pub exhaustive: bool,
    pub trials: usize,
    pub four_valued: Option<FourValuedReport>,
}

/// Outcome of a single test, in source declaration order.
#[derive(Clone, Debug)]
pub struct BxTestResult {
    pub name: String,
    pub failure: Option<String>,
    pub quickcheck: Option<QuickCheckReport>,
}

/// Results of running the tests declared in the requested BX file.
#[derive(Clone, Debug)]
pub struct BxTestReport {
    pub tests: Vec<BxTestResult>,
    pub warnings: Vec<BxWarning>,
}

/// Concrete test results and the names of persistent clocked invariants in this
/// run.
#[derive(Clone, Debug)]
pub struct BxTestRun {
    pub tests: Vec<BxTestResult>,
    pub warnings: Vec<BxWarning>,
    pub invariant_names: BTreeSet<String>,
}

impl BxTestRun {
    /// Require a nonempty run and report all concrete failures in declaration
    /// order. Separate four-valued observations do not affect this result.
    pub fn require_all_passed(&self) -> Result<(), String> {
        if self.tests.is_empty() {
            return Err("no BX tests found".into());
        }
        let mut failures = Vec::new();
        for test in &self.tests {
            if let Some(failure) = &test.failure {
                failures.push(format!("{}: {failure}", test.name));
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(failures.join("\n"))
        }
    }
}

/// Test-only IR names, source locations and sequenced instructions.
pub(crate) struct TestSuite {
    reserved: BTreeSet<String>,
    pub(crate) programs: Vec<TestProgram>,
    pub(crate) invariants: Vec<InvariantProgram>,
}

/// Checked input domains and named observations of a persistent invariant
/// harness.
#[derive(Clone)]
pub(crate) struct InvariantProgram {
    pub(crate) name: String,
    pub(crate) position: SourcePosition,
    pub(crate) harness: String,
    pub(crate) params: Vec<crate::ast::Param>,
    pub(crate) lemmas: Vec<crate::ast::InvariantLemma>,
}

impl TestSuite {
    /// A separate hardware lowering is needed only when a clocked harness
    /// reaches a helper whose discarded fields are observed by a pure test.
    /// The pure harnesses themselves can then be omitted from that lowering.
    fn pure_harnesses_for_clocked_lowering(
        &self,
        checked: &crate::CheckedModule,
    ) -> Option<BTreeSet<&str>> {
        let mut clocked = self
            .programs
            .iter()
            .filter(|p| p.kind == TestKind::Block)
            .map(|p| p.harness.clone())
            .chain(self.invariants.iter().map(|p| p.harness.clone()))
            .peekable();
        if checked.functions_with_test_discards.is_empty() || clocked.peek().is_none() {
            return None;
        }
        let pure_harnesses: BTreeSet<_> = self
            .programs
            .iter()
            .filter(|p| p.kind == TestKind::Function)
            .map(|p| p.harness.as_str())
            .collect();
        if checked
            .functions_with_test_discards
            .iter()
            .all(|name| pure_harnesses.contains(name.as_str()))
        {
            return None;
        }
        checked
            .blocks_reach_test_discards(clocked)
            .then_some(pure_harnesses)
    }

    pub(crate) fn reserve_names(&mut self, names: &BTreeSet<String>) {
        self.reserved.extend(names.iter().cloned());
    }

    /// Allocate a legal symbol disjoint from the source and linked IR names.
    pub(crate) fn harness_name(&mut self, test: &str) -> String {
        let mut name = format!(
            "bx_test_{}",
            test.replace(|c: char| !c.is_ascii_alphanumeric() && c != '_', "_")
        );
        while !self.reserved.insert(name.clone()) {
            name.push('_');
        }
        name
    }
}

/// Boolean checks use the same diagnostic in a unit function or a procedure.
pub(crate) fn assertion_message(label: &str) -> String {
    format!("assertion failed: {label}")
}

/// Only a clocked test needs a stimulus schedule. Function properties
/// keep the position of their final predicate for false-result diagnostics.
pub(crate) enum TestBody {
    Function { result: SourcePosition },
    Procedure(Vec<TestStep>),
}

/// The private test harness and the information needed to run it.
pub(crate) struct TestProgram {
    pub(crate) name: String,
    pub(crate) position: SourcePosition,
    pub(crate) kind: TestKind,
    pub(crate) harness: String,
    pub(crate) body: TestBody,
    pub(crate) quickcheck: Option<QuickCheckSignature>,
    pub(crate) stimulus_names: BTreeMap<usize, String>,
}

/// One located action in the imperative test program.
pub(crate) struct TestStep {
    pub(crate) position: SourcePosition,
    pub(crate) action: TestAction,
}

/// Runtime control over the inputs and outputs of a test harness.
pub(crate) enum TestAction {
    Evaluate(usize),
    Drive {
        port: usize,
        value: usize,
    },
    Tick(Option<usize>),
    Assert {
        predicate: usize,
        label: String,
    },
    AssertEq {
        actual: usize,
        expected: usize,
    },
    For {
        port: usize,
        iterable: TestIterable,
        count: usize,
        body: Vec<TestStep>,
    },
    If {
        condition: usize,
        then_body: Vec<TestStep>,
        else_body: Vec<TestStep>,
    },
}

pub(crate) enum TestIterable {
    Array(usize),
    Range(IrBits),
}

pub(crate) fn input_name(index: usize) -> String {
    format!("bx_test_input_{index}")
}

/// Run the root file's tests, QuickChecks and invariant trials with active-high
/// synchronous reset, no prelinked IR and warnings treated as errors. Append
/// the file's directory to the import paths unless already configured.
///
/// File errors are returned directly. Use [`BxTestRun::require_all_passed`]
/// to reject an empty suite or failed cases.
pub fn run_test_file(
    path: &Path,
    imports: &ImportOptions<'_>,
    options: BxTestOptions,
) -> Result<BxTestRun, String> {
    let source = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read BX file '{}': {e}", path.display()))?;
    let name = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|name| is_valid_package_name(name))
        .unwrap_or("design");
    run_tests_with_options(
        &source,
        path,
        crate::empty_package(name),
        ResetBehavior::default(),
        &imports.clone().with_source_parent(path),
        true,
        options,
    )
}

/// Check the file and its imports, then execute each root test independently.
/// A failed assertion is a test result. Parse, type and link errors are file
/// errors.
pub fn run_tests(
    source: &str,
    path: &Path,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
    warnings_as_errors: bool,
) -> Result<BxTestReport, String> {
    run_tests_with_quickcheck(
        source,
        path,
        package,
        reset,
        options,
        warnings_as_errors,
        QuickCheckOptions::default(),
    )
}

/// Execute unit tests and concrete QuickCheck trials with the selected seed and
/// backends.
pub fn run_tests_with_quickcheck(
    source: &str,
    path: &Path,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
    warnings_as_errors: bool,
    quickcheck_options: QuickCheckOptions,
) -> Result<BxTestReport, String> {
    let run = run_tests_with_options(
        source,
        path,
        package,
        reset,
        options,
        warnings_as_errors,
        BxTestOptions {
            quickcheck: quickcheck_options,
            ..Default::default()
        },
    )?;
    Ok(BxTestReport {
        tests: run.tests,
        warnings: run.warnings,
    })
}

/// Execute the root file's unit tests, QuickChecks, and invariant
/// properties.
pub fn run_tests_with_options(
    source: &str,
    path: &Path,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
    warnings_as_errors: bool,
    test_options: BxTestOptions,
) -> Result<BxTestRun, String> {
    let test_options = test_options.validated()?;
    let CompiledTests {
        suite,
        checked,
        package,
        clocked_package,
        warnings,
    } = compile_tests(source, path, package, reset, options, warnings_as_errors)?;
    let assertions = &package.assertions;
    let clocked = &clocked_package.as_ref().unwrap_or(&package).package;
    let mut tests: Vec<_> = suite
        .programs
        .into_iter()
        .map(|program| {
            let package = match program.kind {
                TestKind::Function => &package.package,
                TestKind::Block => clocked,
            };
            if program.quickcheck.is_some() {
                return (
                    program.position,
                    quickcheck::run(
                        &program,
                        package,
                        &checked,
                        assertions,
                        path,
                        reset.active_low,
                        test_options,
                    ),
                );
            }
            let result = match program.kind {
                TestKind::Function => unit_function::run(&program, package, assertions),
                TestKind::Block => {
                    backends::run_unit(&program, package, reset.active_low, test_options)
                }
            }
            .err()
            .map(|f| f.diagnostic(path, &program));
            (
                program.position,
                BxTestResult {
                    name: program.name,
                    failure: result,
                    quickcheck: None,
                },
            )
        })
        .collect();
    tests.extend(suite.invariants.iter().map(|program| {
        (
            program.position,
            invariant_trials::run(program, &checked, clocked, path, test_options),
        )
    }));
    tests.sort_by_key(|(position, _)| *position);
    Ok(BxTestRun {
        invariant_names: suite
            .invariants
            .into_iter()
            .map(|program| program.name)
            .collect(),
        tests: tests.into_iter().map(|(_, result)| result).collect(),
        warnings,
    })
}

/// Checked testbench actions and their combinational and clocked harnesses.
struct CompiledTests {
    suite: TestSuite,
    checked: CheckedModule,
    package: LoweredModule,
    clocked_package: Option<LoweredModule>,
    warnings: Vec<BxWarning>,
}

/// Lower the test harnesses and build a separate clocked package when a
/// reachable helper evaluates discarded expressions for pure tests.
fn compile_tests(
    source: &str,
    path: &Path,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
    warnings_as_errors: bool,
) -> Result<CompiledTests, String> {
    let mut suite = TestSuite {
        reserved: package
            .members
            .iter()
            .map(|m| m.graph().name.clone())
            .collect(),
        programs: Vec::new(),
        invariants: Vec::new(),
    };
    let at_file = |message: String| {
        // Parser and test-statement errors already begin with a line and
        // column.
        let space = if message.starts_with(|c: char| c.is_ascii_digit()) {
            ""
        } else {
            " "
        };
        format!("{}:{space}{message}", path.display())
    };
    let (root, imports) = bx_import::read_for_tests(source, options).map_err(at_file)?;
    let mut checked = check::check_sources_with_roots(
        &root,
        imports,
        options,
        check::CheckRoots::WithTests(&mut suite),
        |_| {},
        None,
    )
    .map_err(bx_import::diagnostic)
    .map_err(at_file)?;
    set_root_path(&mut checked, path);
    let clocked_seed = suite
        .pure_harnesses_for_clocked_lowering(&checked)
        .map(|pure_harnesses| (package.clone(), pure_harnesses));
    let package = lower_with_imports(&checked, package, reset, |_| {}).map_err(at_file)?;
    let warnings = take_warnings(&mut checked, path, warnings_as_errors)?;
    let clocked_package = if let Some((seed, pure_harnesses)) = clocked_seed {
        checked
            .functions
            .retain(|f| !pure_harnesses.contains(f.name.as_str()));
        checked.functions_with_test_discards.clear();
        Some(lower_with_imports(&checked, seed, reset, |_| {}).map_err(at_file)?)
    } else {
        None
    };
    Ok(CompiledTests {
        suite,
        checked,
        package,
        clocked_package,
        warnings,
    })
}

/// Apply the same warning policy to test harnesses and ordinary block proofs.
fn take_warnings(
    checked: &mut CheckedModule,
    path: &Path,
    warnings_as_errors: bool,
) -> Result<Vec<BxWarning>, String> {
    let warnings = std::mem::take(&mut checked.warnings);
    if warnings_as_errors && !warnings.is_empty() {
        let messages = warnings
            .iter()
            .map(|w| w.display_with_root(path).to_string())
            .collect::<Vec<_>>();
        return Err(format!(
            "{}\nBX warnings treated as errors",
            messages.join("\n")
        ));
    }
    Ok(warnings)
}

/// Reports the first linked IR assertion triggered in one evaluation.
fn check_ir_assertions(failure: &FnEvalFailure) -> Result<(), ExecutionError> {
    if let Some(assertion) = failure.assertion_failures.first() {
        return Err(ExecutionError::Assertion(ir_assertion_diagnostic(
            &assertion.label,
            &assertion.message,
        )));
    }
    Ok(())
}

fn ir_assertion_diagnostic(label: &str, message: &str) -> String {
    if label.is_empty() {
        format!("IR assertion failed: {message}")
    } else {
        format!("IR assertion '{label}' failed: {message}")
    }
}

/// Check the values PIR constructs in an evaluation, including intermediates
/// in invoked functions and bodies of nonempty maps and loops.
pub(crate) fn check_evaluation_layouts(package: &Package, graph: &NodeGraph) -> Result<(), String> {
    fn check_nodes<'a>(graph: &'a NodeGraph, callees: &mut Vec<&'a str>) -> Result<(), String> {
        for node in &graph.nodes {
            crate::typed::check_value_materialization(&node.ty)?;
            if let Some(name) = proof_bounds::executed_callee(node) {
                callees.push(name);
            }
        }
        Ok(())
    }
    let mut callees = Vec::new();
    check_nodes(graph, &mut callees)?;
    if callees.is_empty() {
        return Ok(());
    }
    let functions: HashMap<_, _> = package
        .members
        .iter()
        .filter_map(|m| match m {
            PackageMember::Function(f) => Some((f.name.as_str(), f)),
            _ => None,
        })
        .collect();
    let mut checked = HashSet::new();
    while let Some(name) = callees.pop() {
        if checked.insert(name) {
            let callee = functions
                .get(name)
                .ok_or_else(|| format!("missing callee '{name}'"))?;
            check_nodes(callee, &mut callees)?;
        }
    }
    Ok(())
}

/// The live circuit sampled by a clocked test or property.
struct Harness<'a>(&'a mut dyn BlockSimulation);

/// A clocked circuit driven and sampled by the procedural test interpreter.
trait BlockSimulation {
    fn drive(&mut self, name: &str, value: &IrValue) -> Result<(), String>;
    fn tick(&mut self) -> Result<(), ExecutionError>;
    fn sample(&mut self, index: usize) -> Result<Observed, ExecutionError>;
}

impl BlockSimulation for BlockRtlSimulation {
    fn drive(&mut self, name: &str, value: &IrValue) -> Result<(), String> {
        BlockRtlSimulation::drive(self, name, value)
    }
    fn tick(&mut self) -> Result<(), ExecutionError> {
        BlockRtlSimulation::tick(self)
    }
    fn sample(&mut self, index: usize) -> Result<Observed, ExecutionError> {
        self.output_observed(index).map_err(ExecutionError::Runtime)
    }
}

impl Harness<'_> {
    fn drive(&mut self, port: usize, value: IrValue) -> Result<(), String> {
        self.0.drive(&input_name(port), &value)
    }

    fn output(&mut self, index: usize) -> Result<IrValue, ExecutionError> {
        match self.0.sample(index)? {
            Observed::Known(value) => Ok(value),
            Observed::Unknown(message) => Err(ExecutionError::Unknown(message)),
        }
    }
}

/// Runtime errors retain the innermost statement and edge count.
#[derive(PartialEq)]
struct Failure {
    /// A helper can be declared in a different BX file from the test.
    source_path: Option<Arc<Path>>,
    position: SourcePosition,
    tick: u64,
    error: ExecutionError,
}

/// Distinguish property outcomes from simulator or linkage errors.
#[derive(Debug, PartialEq)]
enum ExecutionError {
    Runtime(String),
    Assertion(String),
    Unknown(String),
}

impl From<BlockEvalError> for ExecutionError {
    fn from(error: BlockEvalError) -> Self {
        if let BlockEvalError::Runtime(failure) = &error
            && let Some(assertion) = failure.assertion_failures.first()
        {
            return Self::Assertion(ir_assertion_diagnostic(
                &assertion.label,
                &assertion.message,
            ));
        }
        Self::Runtime(error.to_string())
    }
}

impl From<String> for ExecutionError {
    fn from(message: String) -> Self {
        Self::Runtime(message)
    }
}

impl TestProgram {
    fn steps(&self) -> &[TestStep] {
        let TestBody::Procedure(steps) = &self.body else {
            unreachable!("only clocked tests have test steps")
        };
        steps
    }

    fn function<'a>(&self, package: &'a Package) -> Result<&'a Fn, String> {
        package
            .get_fn(&self.harness)
            .ok_or_else(|| format!("missing test function '{}'", self.harness))
    }

    fn at_declaration(&self, message: String) -> Failure {
        Failure {
            source_path: None,
            position: self.position,
            tick: 0,
            error: ExecutionError::Runtime(message),
        }
    }
}

impl Failure {
    fn diagnostic(&self, path: &Path, program: &TestProgram) -> String {
        let message = match &self.error {
            ExecutionError::Runtime(m)
            | ExecutionError::Assertion(m)
            | ExecutionError::Unknown(m) => m,
        };
        let edge = if program.kind == TestKind::Block {
            format!(" at tick {}", self.tick)
        } else {
            String::new()
        };
        format!(
            "{}:{}:{}: test '{}'{edge}: {message}",
            self.source_path.as_deref().unwrap_or(path).display(),
            self.position.line,
            self.position.column,
            program.name
        )
    }
}

/// Program counter state shared by nested loops and conditionals.
struct Execution<'a> {
    harness: Harness<'a>,
    tick: u64,
    active_low: bool,
    trace: Option<(&'a BTreeMap<usize, String>, &'a mut quickcheck::TrialTrace)>,
}

impl<'a> Execution<'a> {
    /// Parameters occupy the first inputs. Loop variables are driven by their
    /// enclosing iterations before use, so no values leak between trials.
    fn execute_trial(&mut self, program: &TestProgram, args: &[IrValue]) -> Result<(), Failure> {
        for (i, value) in args.iter().enumerate() {
            self.harness
                .drive(i, value.clone())
                .map_err(|e| program.at_declaration(e))?;
        }
        self.execute(program.steps())
    }

    /// Evaluate only the selected test statements, keeping input drives across
    /// edges.
    fn execute(&mut self, steps: &[TestStep]) -> Result<(), Failure> {
        for step in steps {
            let at_step = |error| Failure {
                source_path: None,
                position: step.position,
                tick: self.tick,
                error,
            };
            let mut output = |index| self.harness.output(index).map_err(at_step);
            match &step.action {
                TestAction::Evaluate(index) => {
                    output(*index)?;
                }
                TestAction::Drive { port, value } => {
                    let value = output(*value)?;
                    if let Some((names, trace)) = &mut self.trace
                        && names.contains_key(port)
                    {
                        trace.drive(*port, &value);
                    }
                    self.harness
                        .drive(*port, value)
                        .map_err(|e| at_step(e.into()))?;
                }
                TestAction::Tick(reset) => {
                    let asserted = reset
                        .map(output)
                        .transpose()?
                        .is_some_and(|v| v.bits_equals_u64_value(1));
                    let sim = &mut self.harness.0;
                    sim.drive("rst", &IrValue::bool(asserted ^ self.active_low))
                        .map_err(|e| at_step(e.into()))?;
                    if let Some((_, trace)) = &mut self.trace {
                        trace.tick(asserted);
                    }
                    sim.tick().map_err(at_step)?;
                    if asserted {
                        sim.drive("rst", &IrValue::bool(self.active_low))
                            .map_err(|e| at_step(e.into()))?;
                    }
                    self.tick += 1;
                }
                TestAction::Assert { predicate, label } => {
                    if !output(*predicate)?.bits_equals_u64_value(1) {
                        let message = assertion_message(label);
                        return Err(at_step(ExecutionError::Assertion(message)));
                    }
                }
                TestAction::AssertEq { actual, expected } => {
                    let actual = output(*actual)?;
                    let expected = output(*expected)?;
                    if actual != expected {
                        return Err(at_step(ExecutionError::Assertion(format!(
                            "assert_eq failed: actual {actual}, expected {expected}"
                        ))));
                    }
                }
                TestAction::If {
                    condition,
                    then_body,
                    else_body,
                } => {
                    let condition = output(*condition)?;
                    self.execute(if condition.bits_equals_u64_value(1) {
                        then_body
                    } else {
                        else_body
                    })?;
                }
                TestAction::For {
                    port,
                    iterable,
                    count,
                    body,
                } => {
                    let array = match iterable {
                        TestIterable::Array(index) => Some(output(*index)?),
                        TestIterable::Range(_) => None,
                    };
                    for ordinal in 0..*count {
                        let at_iteration = |message| Failure {
                            source_path: None,
                            position: step.position,
                            tick: self.tick,
                            error: ExecutionError::Runtime(message),
                        };
                        let element = match iterable {
                            TestIterable::Array(_) => array
                                .as_ref()
                                .expect("array at loop entry")
                                .get_element(ordinal)
                                .map_err(|e| at_iteration(e.to_string()))?,
                            TestIterable::Range(start) => {
                                let offset =
                                    IrBits::make_ubits(start.get_bit_count(), ordinal as u64)
                                        .map_err(|e| at_iteration(e.to_string()))?;
                                IrValue::Bits(start.add(&offset))
                            }
                        };
                        self.harness.drive(*port, element).map_err(at_iteration)?;
                        self.execute(body)?;
                    }
                }
            }
        }
        Ok(())
    }
}
