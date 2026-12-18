// SPDX-License-Identifier: Apache-2.0

//! Checks the standalone converter's stdout against the independent reference.

use std::path::{Component, Path};
use std::process::{Command, Output};
use std::time::Duration;
use xlsynth::external_tool::{ToolFailureKind, run_with_timeout_detailed};
use xlsynth_dslx_fuzzer::audit_contracts::{AuditCase, DimensionDiagnostic};
use xlsynth_dslx_fuzzer::converter_contracts::ContractCase;
use xlsynth_dslx_fuzzer::{Grammar, PreparedSample, Sample, SourceModule};
use xlsynth_pir::ir::{NaryOp, NodePayload};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_prover::prover::types::AssertionSemantics;
use xlsynth_prover::prover::types::EquivResult;

use crate::{CheckFailure, classify_prepared, classify_with_assertions, native::NativeChecker};

/// Proves the standalone CLI output before running in-process native feedback.
pub fn check_cli(
    sample: &Sample,
    grammar: Grammar,
    converter: &Path,
    stdlib: &Path,
    profile: Option<&Path>,
    native: Option<&NativeChecker>,
) -> Result<EquivResult, String> {
    classify_cli(sample, grammar, converter, stdlib, profile, native)
        .map_err(CheckFailure::into_message)
}

/// Distinguishes production converter findings from checker and execution
/// errors.
pub fn classify_cli(
    sample: &Sample,
    grammar: Grammar,
    converter: &Path,
    stdlib: &Path,
    profile: Option<&Path>,
    native: Option<&NativeChecker>,
) -> Result<EquivResult, CheckFailure> {
    let directory = tempfile::tempdir().map_err(|error| error.to_string())?;
    let prepared = convert_modules(
        sample.sources()?,
        sample.expected_ir()?.to_string(),
        converter,
        stdlib,
        directory.path(),
        profile,
        false,
    )?;
    let verdict = classify_prepared(&prepared, grammar);
    // A successfully converted counterexample supplies useful mutation edges.
    // Preserve the primary CLI finding if secondary feedback also returns an
    // error.
    let feedback = native_feedback(&prepared, stdlib, directory.path(), native);
    let outcome = verdict?;
    feedback?;
    Ok(outcome)
}

/// Compares a focused program with its independent reference, including the
/// conditions for assertion failures and any case-specific IR size bound.
pub fn check_contract(
    case: ContractCase,
    converter: &Path,
    stdlib: &Path,
) -> Result<EquivResult, CheckFailure> {
    check_semantic_contract(case, converter, stdlib, &[])
}

/// Checks the observation associated with a focused audit case.
pub fn check_audit(
    case: AuditCase,
    converter: &Path,
    stdlib: &Path,
) -> Result<EquivResult, CheckFailure> {
    check_audit_with_optimizer(
        case,
        converter,
        &converter.with_file_name("opt_main"),
        stdlib,
    )
}

/// Checks a focused audit case with an explicitly selected optimizer.
pub fn check_audit_with_optimizer(
    case: AuditCase,
    converter: &Path,
    optimizer: &Path,
    stdlib: &Path,
) -> Result<EquivResult, CheckFailure> {
    match case {
        AuditCase::Semantic(case) => check_contract(case, converter, stdlib),
        AuditCase::Optimized(case) => check_optimized_contract(case, converter, optimizer, stdlib),
        AuditCase::Traces { case, expected } => check_semantic_contract(
            case,
            converter,
            stdlib,
            &[(true, TraceExpectation::Count(expected))],
        ),
        AuditCase::TraceMessages {
            case,
            expected: [when_false, when_true],
        } => check_semantic_contract(
            case,
            converter,
            stdlib,
            &[
                (false, TraceExpectation::Message(&when_false)),
                (true, TraceExpectation::Message(&when_true)),
            ],
        ),
        AuditCase::ConstexprFailure { modules } => {
            let directory = tempfile::tempdir().map_err(|error| error.to_string())?;
            let output = run_converter(&modules, converter, stdlib, directory.path(), None, true)?;
            if output.status.success() {
                return Err(CheckFailure::InvalidOutput(format!(
                    "Converter accepted a module constant containing a failing assertion\n{modules:#?}"
                )));
            }
            let stderr = String::from_utf8_lossy(&output.stderr);
            // A crash, a syntax error or an unrelated rejection cannot satisfy
            // the contract.
            let unresolved_block = stderr.contains("No constexpr value found for node")
                && stderr.contains("(StatementBlock)");
            let assertion_failure = stderr
                .lines()
                .any(|line| line.contains("FailureError") && line.contains("audit_const_assert"));
            if output.status.code() == Some(1) && (unresolved_block || assertion_failure) {
                Ok(EquivResult::Proved)
            } else {
                Err(rejection("ir_converter_main", &output, &modules))
            }
        }
        AuditCase::PatternAcceptance { modules } => {
            check_pattern_acceptance(&modules, converter, stdlib)
        }
        AuditCase::TupleLiteral {
            case,
            runtime_module,
        } => check_typechecked_contract(
            case,
            &[("Casted", &runtime_module)],
            None,
            converter,
            stdlib,
        ),
        AuditCase::LiteralRuntime { module, .. } => {
            check_literal_runtime(&module, "Original", converter, stdlib)?;
            Ok(EquivResult::Proved)
        }
        AuditCase::MixedLiteral {
            case,
            raw_runtime_module,
            runtime_module,
        } => check_typechecked_contract(
            case,
            &[("Uncast", &raw_runtime_module), ("Casted", &runtime_module)],
            None,
            converter,
            stdlib,
        ),
        AuditCase::BoundCall {
            case,
            runtime_module,
        } => match runtime_module {
            Some(module) => {
                check_typechecked_contract(case, &[("Original", &module)], None, converter, stdlib)
            }
            None => check_typechecked_contract(case, &[], None, converter, stdlib),
        },
        AuditCase::DimensionScope {
            case,
            allowed_rejection,
        } => check_typechecked_contract(case, &[], allowed_rejection, converter, stdlib),
        AuditCase::ParametricSplat(case) => check_parametric_splat(case, converter, stdlib),
        AuditCase::ExpectedTypeRejection { modules, .. } => {
            let directory = tempfile::tempdir().map_err(|error| error.to_string())?;
            let output = run_converter(&modules, converter, stdlib, directory.path(), None, true)?;
            if output.status.success() {
                return Err(CheckFailure::InvalidOutput(format!(
                    "Converter accepted a value outside its required type's range\n{modules:#?}\n{}",
                    String::from_utf8_lossy(&output.stdout)
                )));
            }
            let stderr = String::from_utf8_lossy(&output.stderr);
            // Only a clean source type error satisfies the range contract.
            // Crashes, syntax errors and internal errors remain findings.
            if output.status.code() == Some(1)
                && stderr
                    .lines()
                    .any(|line| line.contains("^ TypeInferenceError:"))
                && stderr
                    .lines()
                    .any(|line| line.starts_with("Error: INVALID_ARGUMENT: TypeInferenceError:"))
            {
                return Ok(EquivResult::Proved);
            }
            Err(rejection("ir_converter_main", &output, &modules))
        }
    }
}

/// Proves the emitted splat result without exposing the fuzzer to recursive
/// type inference in-process.
fn check_parametric_splat(
    case: ContractCase,
    converter: &Path,
    stdlib: &Path,
) -> Result<EquivResult, CheckFailure> {
    let directory = tempfile::tempdir().map_err(|error| error.to_string())?;
    let directory = directory.path();
    write_modules(&case.modules, directory)?;
    let tool = "ir_converter_main";
    let mut command =
        dslx_tool_command(converter, stdlib, directory, &["--emit_assert=true"], None);
    // These programs contain a single small struct and helper. Retain a
    // deadline miss as a converter finding and terminate the child.
    let timeout = Duration::from_secs(2);
    let output =
        run_with_timeout_detailed(&mut command, directory, tool, timeout).map_err(|error| {
            match error.kind {
                ToolFailureKind::Timeout => {
                    CheckFailure::ConverterRejected(format!("{error}\n{:#?}", case.modules))
                }
                _ => CheckFailure::Checker(error.to_string()),
            }
        })?;
    let prepared = prepare_converter_output(case.modules, case.expected_ir, output)?;
    parse_contract_ir(&prepared, "converter")?;
    classify_with_assertions(&prepared, AssertionSemantics::Same)
}

/// Runs native optimization in a child so an optimizer failure can be
/// retained with the source and unoptimized IR.
fn check_optimized_contract(
    case: ContractCase,
    converter: &Path,
    optimizer: &Path,
    stdlib: &Path,
) -> Result<EquivResult, CheckFailure> {
    let directory = tempfile::tempdir().map_err(|error| error.to_string())?;
    let directory = directory.path();
    let prepared = convert_modules(
        case.modules,
        case.expected_ir,
        converter,
        stdlib,
        directory,
        None,
        true,
    )?;
    let input = directory.join("unoptimized.ir");
    std::fs::write(&input, &prepared.converted_ir).map_err(|error| error.to_string())?;
    let output = Command::new(optimizer)
        .arg(format!("--top={}", prepared.converted_top))
        .arg(&input)
        .output()
        .map_err(|error| {
            CheckFailure::Checker(format!(
                "could not execute {}: {error}",
                optimizer.display()
            ))
        })?;
    if !output.status.success() {
        return Err(CheckFailure::ConverterRejected(format!(
            "opt_main failed ({}): {}\n{prepared:#?}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    let optimized_ir = String::from_utf8(output.stdout).map_err(|error| {
        CheckFailure::InvalidOutput(format!(
            "opt_main output is not UTF-8: {error}\n{prepared:#?}"
        ))
    })?;
    let optimized = PreparedSample {
        converted_ir: optimized_ir,
        ..prepared
    };
    parse_contract_ir(&optimized, "opt_main")?;
    let outcome = classify_with_assertions(&optimized, AssertionSemantics::Same)?;
    native_feedback(&optimized, stdlib, directory, None)?;
    Ok(outcome)
}

/// Recognizes a normal DSLX error with the named source diagnostic. Signals,
/// parse errors and internal failures remain distinguishable findings.
fn is_source_diagnostic(output: &Output, diagnostic: &str) -> bool {
    let stderr = String::from_utf8_lossy(&output.stderr);
    output.status.code() == Some(1)
        && stderr.lines().any(|line| line.contains(diagnostic))
        && stderr.lines().any(|line| {
            line == "Error: INVALID_ARGUMENT: An error occurred during parsing / typechecking."
        })
}

/// A pattern may be ill-typed. Once typecheck_main accepts it, the standalone
/// converter must produce valid IR for the declared Boolean main function.
fn check_pattern_acceptance(
    modules: &[SourceModule],
    converter: &Path,
    stdlib: &Path,
) -> Result<EquivResult, CheckFailure> {
    let directory = tempfile::tempdir().map_err(|error| error.to_string())?;
    let directory = directory.path();
    write_modules(modules, directory)?;
    let typecheck = run_typechecker(converter, stdlib, directory)?;
    if !typecheck.status.success() {
        // Independent pattern and value shapes intentionally include type
        // errors. Require the typechecker's source diagnostic and normal exit
        // so a syntax error, internal error, or crash remains a finding.
        if is_source_diagnostic(&typecheck, "^ TypeInferenceError:") {
            return Ok(EquivResult::Proved);
        }
        return Err(rejection("typecheck_main", &typecheck, modules));
    }

    let output = run_dslx_tool(converter, stdlib, directory, &["--emit_assert=true"], None)?;
    if !output.status.success() {
        return Err(rejection("ir_converter_main", &output, modules));
    }
    let invalid_output = |message: String| {
        CheckFailure::InvalidOutput(format!(
            "Invalid IR for typechecked pattern: {message}\n{modules:#?}"
        ))
    };
    let ir =
        std::str::from_utf8(&output.stdout).map_err(|error| invalid_output(error.to_string()))?;
    if ir.contains('\0') {
        return Err(invalid_output("IR contains a null byte".into()));
    }
    let package = xlsynth::IrPackage::parse_ir(ir, None)
        .map_err(|error| invalid_output(error.to_string()))?;
    let result = package
        .get_function("__sample__main")
        .and_then(|main| main.get_type())
        .map_err(|error| invalid_output(error.to_string()))?
        .return_type();
    if !package
        .types_eq(&result, &package.get_bits_type(1))
        .map_err(|error| error.to_string())?
    {
        return Err(invalid_output(format!(
            "main returns {result}, expected bits[1]"
        )));
    }
    Ok(EquivResult::Proved)
}

/// Checks source acceptance, then proves the original module and runs any
/// independent bytecode comparisons, preserving the primary IR finding.
fn check_typechecked_contract(
    case: ContractCase,
    runtime_modules: &[(&str, &SourceModule)],
    allowed_rejection: Option<DimensionDiagnostic>,
    converter: &Path,
    stdlib: &Path,
) -> Result<EquivResult, CheckFailure> {
    let directory = tempfile::tempdir().map_err(|error| error.to_string())?;
    let directory = directory.path();
    write_modules(&case.modules, directory)?;
    let typecheck = run_typechecker(converter, stdlib, directory)?;
    if !typecheck.status.success() {
        // Self-shadowing widths may receive a clean source diagnostic.
        // A signal or unrelated diagnostic still fails the contract.
        let expected = match allowed_rejection {
            None => false,
            Some(DimensionDiagnostic::Type) => {
                is_source_diagnostic(&typecheck, "^ TypeInferenceError:")
            }
            Some(DimensionDiagnostic::TypeOrNonconstant) => {
                is_source_diagnostic(&typecheck, "^ TypeInferenceError:")
                    || is_source_diagnostic(&typecheck, "^ NotConstantError:")
            }
        };
        if expected {
            return Ok(EquivResult::Proved);
        }
        return Err(rejection("typecheck_main", &typecheck, &case.modules));
    }

    // Run the cast control even if the raw bytecode comparison fails. Missing
    // tools or an unexecuted test invalidate the check.
    let mut runtime = Ok(());
    for &(label, module) in runtime_modules {
        let result = check_literal_runtime(module, label, converter, stdlib);
        if let Err(failure @ CheckFailure::Checker(_)) = result {
            return Err(failure);
        }
        runtime = runtime.and(result);
    }
    let prepared = convert_modules(
        case.modules,
        case.expected_ir,
        converter,
        stdlib,
        directory,
        None,
        true,
    )?;
    parse_contract_ir(&prepared, "converter")?;
    let verdict = classify_with_assertions(&prepared, AssertionSemantics::Same)?;
    // Prefer the standalone IR finding, then the first bytecode discrepancy.
    runtime?;
    // Only replay the original in-process after its standalone conversion and
    // proof succeed. A crashing helper call must stay in the child process.
    native_feedback(&prepared, stdlib, directory, None)?;
    Ok(verdict)
}

/// Executes a comparison in the DSLX bytecode interpreter and verifies that
/// its named unit test actually ran.
fn check_literal_runtime(
    module: &SourceModule,
    label: &str,
    converter: &Path,
    stdlib: &Path,
) -> Result<(), CheckFailure> {
    let directory = tempfile::tempdir().map_err(|error| error.to_string())?;
    let modules = std::slice::from_ref(module);
    write_modules(modules, directory.path())?;
    let output = run_dslx_tool(
        &converter.with_file_name("dslx_interpreter_main"),
        stdlib,
        directory.path(),
        &[
            "--evaluator=dslx-interpreter",
            "--compare=none",
            "--lower_to_ir=false",
            "--test_filter=literal_runtime",
        ],
        None,
    )?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    let ran = stderr
        .lines()
        .any(|line| line == "[ RUN UNITTEST  ] literal_runtime");
    if output.status.success() {
        if ran && stderr.lines().any(|line| line == "[            OK ]") {
            return Ok(());
        }
        return Err(CheckFailure::Checker(format!(
            "DSLX interpreter did not confirm the literal_runtime test ran: {stderr}\n{module:#?}"
        )));
    }
    if ran
        && output.status.code() == Some(1)
        && stderr.lines().any(|line| line.contains("^ FailureError:"))
    {
        return Err(CheckFailure::Disproved(format!(
            "{label} DSLX runtime comparison failed: {stderr}\n{module:#?}"
        )));
    }
    let mut failure = rejection("dslx_interpreter_main", &output, modules);
    if label == "Uncast"
        && let CheckFailure::ConverterRejected(message) = &mut failure
    {
        message.push_str("\nUncast DSLX runtime comparison");
    }
    Err(failure)
}

/// Typechecks the unmodified entry module before the converter is invoked.
fn run_typechecker(
    converter: &Path,
    stdlib: &Path,
    directory: &Path,
) -> Result<Output, CheckFailure> {
    run_dslx_tool(
        &converter.with_file_name("typecheck_main"),
        stdlib,
        directory,
        &["--fatal_on_internal_error=true", "--output_path=types.pb"],
        None,
    )
}

/// Validates the standalone tool's output before the equivalence proof.
fn parse_contract_ir(
    prepared: &PreparedSample,
    tool: &str,
) -> Result<xlsynth::IrPackage, CheckFailure> {
    xlsynth::IrPackage::parse_ir(&prepared.converted_ir, None).map_err(|error| {
        CheckFailure::InvalidOutput(format!(
            "C++ IR parser rejected {tool} output: {error}\n{prepared:#?}"
        ))
    })
}

/// The observable traces expected from a single execution of the converted top.
#[derive(Debug)]
enum TraceExpectation<'a> {
    Count(usize),
    Message(&'a str),
}

/// Proves the public interface and checks event observations on the CLI's IR.
fn check_semantic_contract(
    case: ContractCase,
    converter: &Path,
    stdlib: &Path,
    expected_traces: &[(bool, TraceExpectation)],
) -> Result<EquivResult, CheckFailure> {
    let directory = tempfile::tempdir().map_err(|error| error.to_string())?;
    let prepared = convert_modules(
        case.modules,
        case.expected_ir,
        converter,
        stdlib,
        directory.path(),
        None,
        true,
    )?;
    let package = parse_contract_ir(&prepared, "converter")?;
    let verdict = classify_with_assertions(&prepared, AssertionSemantics::Same);
    let feedback = native_feedback(&prepared, stdlib, directory.path(), None);
    let outcome = verdict?;
    if !expected_traces.is_empty() {
        let top = package
            .get_function(&prepared.converted_top)
            .map_err(|e| e.to_string())?;
        let jit = xlsynth::IrFunctionJit::new(&top).map_err(|e| e.to_string())?;
        for (x, expected) in expected_traces {
            let events = jit
                .run(&[xlsynth::XlsIrValue::bool(*x)])
                .map_err(|e| e.to_string())?;
            let matches = match expected {
                TraceExpectation::Count(n) => events.trace_messages.len() == *n,
                TraceExpectation::Message(text) => matches!(
                    events.trace_messages.as_slice(), [trace] if trace.message == *text
                ),
            };
            if !matches || !events.assert_messages.is_empty() {
                return Err(CheckFailure::Disproved(format!(
                    "At x={x} expected {expected:?} and no assertions. CLI IR produced traces {:?} and assertions {:?}\n{prepared:#?}",
                    events.trace_messages, events.assert_messages
                )));
            }
        }
    }
    if let (EquivResult::Proved, Some(limit)) = (&outcome, case.max_and_nodes) {
        let package = Parser::new(&prepared.converted_ir)
            .parse_package()
            .map_err(|error| error.to_string())?;
        let actual = package
            .members
            .iter()
            .flat_map(|member| &member.graph().nodes)
            .filter(|node| matches!(node.payload, NodePayload::Nary(NaryOp::And, _)))
            .count();
        if actual > limit {
            return Err(CheckFailure::StructuralGrowth(format!(
                "Value and assertion behavior proved equal, but emitted {actual} AND nodes with a limit of {limit}\n{prepared:#?}"
            )));
        }
    }
    feedback?;
    Ok(outcome)
}

fn convert_modules(
    modules: Vec<SourceModule>,
    expected_ir: String,
    converter: &Path,
    stdlib: &Path,
    directory: &Path,
    profile: Option<&Path>,
    emit_assert: bool,
) -> Result<PreparedSample, CheckFailure> {
    let output = run_converter(&modules, converter, stdlib, directory, profile, emit_assert)?;
    prepare_converter_output(modules, expected_ir, output)
}

/// Retains the generated sources with an unsuccessful converter exit.
fn prepare_converter_output(
    modules: Vec<SourceModule>,
    expected_ir: String,
    output: Output,
) -> Result<PreparedSample, CheckFailure> {
    if !output.status.success() {
        return Err(rejection("ir_converter_main", &output, &modules));
    }
    Ok(PreparedSample {
        modules,
        expected_ir,
        converted_ir: String::from_utf8(output.stdout).map_err(|error| error.to_string())?,
        converted_top: xlsynth::mangle_dslx_name("sample", "main")
            .map_err(|error| error.to_string())?,
    })
}

pub(super) fn rejection(tool: &str, output: &Output, modules: &[SourceModule]) -> CheckFailure {
    CheckFailure::ConverterRejected(format!(
        "{tool} failed ({}): {}\n{modules:#?}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    ))
}

/// Writes a sample into its own import directory and captures the standalone
/// DUT's verdict.
pub(super) fn run_converter(
    modules: &[SourceModule],
    converter: &Path,
    stdlib: &Path,
    directory: &Path,
    profile: Option<&Path>,
    emit_assert: bool,
) -> Result<Output, CheckFailure> {
    write_modules(modules, directory)?;
    let flags: &[&str] = if emit_assert {
        &["--emit_assert=true"]
    } else {
        &[]
    };
    run_dslx_tool(converter, stdlib, directory, flags, profile)
}

/// Creates the same entry module and import tree for each CLI stage.
pub(super) fn write_modules(
    modules: &[SourceModule],
    directory: &Path,
) -> Result<(), CheckFailure> {
    for module in modules {
        let stem = Path::new(&module.name);
        if !stem
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
            || stem.as_os_str().is_empty()
        {
            return Err(CheckFailure::Checker(format!(
                "invalid generated module name: {:?}",
                module.name
            )));
        }
        let file = directory.join(format!("{}.x", module.name));
        std::fs::create_dir_all(file.parent().expect("generated path has a parent"))
            .map_err(|error| error.to_string())?;
        std::fs::write(file, &module.text).map_err(|error| error.to_string())?;
    }
    Ok(())
}

/// Captures the child status and diagnostic, including termination by signal.
pub(super) fn run_dslx_tool(
    tool: &Path,
    stdlib: &Path,
    directory: &Path,
    flags: &[&str],
    profile: Option<&Path>,
) -> Result<Output, CheckFailure> {
    dslx_tool_command(tool, stdlib, directory, flags, profile)
        .output()
        .map_err(|error| {
            CheckFailure::Checker(format!("could not execute {}: {error}", tool.display()))
        })
}

/// Constructs the same tool invocation for ordinary and bounded checks.
fn dslx_tool_command(
    tool: &Path,
    stdlib: &Path,
    directory: &Path,
    flags: &[&str],
    profile: Option<&Path>,
) -> Command {
    let mut command = Command::new(tool);
    command
        .current_dir(directory)
        .arg(format!("--dslx_stdlib_path={}", stdlib.display()))
        .arg("--dslx_path=.")
        .arg("--warnings_as_errors=false")
        .args(flags)
        .arg("sample.x");
    if let Some(profile) = profile {
        command.env("LLVM_PROFILE_FILE", profile);
    }
    command
}

fn native_feedback(
    prepared: &PreparedSample,
    stdlib: &Path,
    directory: &Path,
    native: Option<&NativeChecker>,
) -> Result<(), CheckFailure> {
    // Run the same source through the DSO to supply in-process C++ counters.
    // The CLI's IR has already been checked, even if the DSO fails separately.
    let entry = prepared
        .modules
        .last()
        .ok_or_else(|| String::from("missing entry module"))?;
    let options = xlsynth::DslxConvertOptions {
        dslx_stdlib_path: Some(stdlib),
        additional_search_paths: vec![directory],
        ..Default::default()
    };
    xlsynth::convert_dslx_to_ir_text(&entry.text, Path::new("sample.x"), &options)
        .map_err(|error| format!("in-process conversion failed: {error}\n{prepared:#?}"))?;
    if let Some(native) = native {
        native
            .check(&prepared.modules)
            .map_err(|error| format!("native DSLX check failed: {error}\n{prepared:#?}"))?;
    }
    Ok(())
}
