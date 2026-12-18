// SPDX-License-Identifier: Apache-2.0

//! Compare bytecode, standalone converter output, and the generator's truth
//! table.

use crate::CheckFailure;
use crate::cli::{rejection, run_converter, run_dslx_tool, write_modules};
use std::path::Path;
use std::process::Output;
use xlsynth::{IrFunctionJit, IrPackage, XlsIrValue};
use xlsynth_dslx_fuzzer::traversal::{Expected, INPUTS, TraversalCase};
use xlsynth_prover::prover::types::EquivResult;

/// Missing results, assertions and a non-matching pattern have different
/// meanings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Returned(bool),
    Assertion,
    Unmatched,
}

/// Per-site counts avoid imposing a total order on independent IR tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Observation {
    outcome: Outcome,
    visits: [usize; 2],
}

/// Higher priority findings take precedence across the four input vectors.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Difference {
    Visits,
    Failure,
    BytecodeValue,
    SharedValue,
    IrValue,
}

/// Keep wrong results specific to conversion distinct from shared errors
/// upstream of lowering and from observable effects alone.
fn compare(expected: Expected, bytecode: Observation, ir: Observation) -> Option<Difference> {
    let outcome = expected.value.map_or(Outcome::Assertion, Outcome::Returned);
    if let (Outcome::Returned(want), Outcome::Returned(actual), Outcome::Returned(converted)) =
        (outcome, bytecode.outcome, ir.outcome)
    {
        match (actual != want, converted != want) {
            (false, true) => return Some(Difference::IrValue),
            (true, true) => return Some(Difference::SharedValue),
            (true, false) => return Some(Difference::BytecodeValue),
            (false, false) => {} // Successful results still have observable visits.
        }
    }
    if bytecode.outcome != outcome || ir.outcome != outcome {
        return Some(Difference::Failure);
    }
    // Bytecode stops at an assertion. IR can still report other activated
    // events.
    if matches!(outcome, Outcome::Returned(_))
        && (bytecode.visits != ir.visits || expected.visits.is_some_and(|v| v != ir.visits))
    {
        return Some(Difference::Visits);
    }
    None
}

/// One unit test per input lets the interpreter continue after failed
/// assertions. Only accept complete, uniquely named tests with a recognizable
/// result.
fn parse_tests(stderr: &str, status: Option<i32>) -> Option<[Observation; 4]> {
    let mut observations = [None; 4];
    let mut failed = false;
    let mut lines = stderr.lines();
    while let Some(line) = lines.next() {
        let Some(name) = line.strip_prefix("[ RUN UNITTEST  ] traversal_") else {
            continue;
        };
        let index = name.parse::<usize>().ok()?;
        let slot = observations.get_mut(index)?;
        if slot.is_some() {
            return None;
        }
        let mut visits = [0; 2];
        let mut outcome = None;
        loop {
            let line = lines.next()?;
            let event = match line {
                "visit_a" => {
                    visits[0] += 1;
                    continue;
                }
                "visit_b" => {
                    visits[1] += 1;
                    continue;
                }
                "result=0" => Outcome::Returned(false),
                "result=1" => Outcome::Returned(true),
                "[            OK ]" if matches!(outcome, Some(Outcome::Returned(_))) => break,
                _ if line.contains("^ FailureError:") && line.ends_with("traversal_assert") => {
                    Outcome::Assertion
                }
                _ if line.contains("^ FailureError:")
                    && line.contains("The value was not matched:") =>
                {
                    Outcome::Unmatched
                }
                _ if line.strip_prefix("[        FAILED ] traversal_") == Some(name)
                    && matches!(outcome, Some(Outcome::Assertion | Outcome::Unmatched)) =>
                {
                    failed = true;
                    break;
                }
                _ if line.starts_with('[') || line.contains("^ FailureError:") => return None,
                // The interpreter includes source excerpts and locations on failure.
                _ => continue,
            };
            if outcome.replace(event).is_some() {
                return None;
            }
        }
        *slot = Some(Observation {
            outcome: outcome?,
            visits,
        });
    }
    if status != Some(i32::from(failed)) {
        return None;
    }
    let [a, b, c, d] = observations;
    Some([a?, b?, c?, d?])
}

/// A typechecker may legitimately require a fallback for a runtime name.
fn nonexhaustive(output: &Output) -> bool {
    output.status.code() == Some(1)
        && String::from_utf8_lossy(&output.stderr).lines().any(|line| {
            line.contains("^ TypeInferenceError:")
                && line.contains("Match patterns are not exhaustive")
        })
}

/// Add per-input tests to the copy of the entry file used only for bytecode.
fn run_bytecode(
    case: &TraversalCase,
    converter: &Path,
    stdlib: &Path,
    directory: &Path,
) -> Result<Output, CheckFailure> {
    let mut entry = case.modules.last().expect("entry module").clone();
    for (i, (x, y)) in INPUTS.iter().enumerate() {
        entry.text.push_str(&format!(
            "#[test]\nfn traversal_{i}() {{ let v = main({x}, {y}); trace_fmt!(\"result={{:u}}\", v as u8); }}\n"
        ));
    }
    write_modules(&[entry], directory)?;
    run_dslx_tool(
        &converter.with_file_name("dslx_interpreter_main"),
        stdlib,
        directory,
        &[
            "--evaluator=dslx-interpreter",
            "--compare=none",
            "--lower_to_ir=false",
            "--logtostderr",
            "--stderrthreshold=0",
            "--log_prefix=false",
        ],
        None,
    )
}

/// Convert the original entry file before adding the bytecode tests.
fn execute(
    case: &TraversalCase,
    converter: &Path,
    stdlib: &Path,
) -> Result<Option<(Difference, String)>, CheckFailure> {
    let directory = tempfile::tempdir().map_err(|e| e.to_string())?;
    let directory = directory.path();
    let ir = run_converter(&case.modules, converter, stdlib, directory, None, true)?;
    let runtime = run_bytecode(case, converter, stdlib, directory)?;
    // Rejection agrees with equality semantics only when both tools diagnose
    // the deliberately missing fallback. Every accepted input must execute.
    if case.allow_nonexhaustive && nonexhaustive(&ir) && nonexhaustive(&runtime) {
        return Ok(None);
    }
    if !ir.status.success() {
        return Err(rejection("ir_converter_main", &ir, &case.modules));
    }
    let stderr = String::from_utf8_lossy(&runtime.stderr);
    let observations = parse_tests(&stderr, runtime.status.code()).ok_or_else(|| {
        if runtime.status.success() {
            CheckFailure::Checker(format!(
                "Missing traversal observations: {stderr}\n{case:#?}"
            ))
        } else {
            rejection("dslx_interpreter_main", &runtime, &case.modules)
        }
    })?;
    compare_ir(case, &ir.stdout, observations)
}

/// Execute the unoptimized standalone converter output on every input and
/// retain the highest-priority witness.
fn compare_ir(
    case: &TraversalCase,
    ir: &[u8],
    observations: [Observation; 4],
) -> Result<Option<(Difference, String)>, CheckFailure> {
    let invalid = |message: String| CheckFailure::InvalidOutput(format!("{message}\n{case:#?}"));
    let text = std::str::from_utf8(ir).map_err(|e| invalid(e.to_string()))?;
    if text.contains('\0') {
        return Err(invalid("IR contains a null byte".into()));
    }
    let package = IrPackage::parse_ir(text, None).map_err(|e| invalid(e.to_string()))?;
    let main = package
        .get_function("__sample__main")
        .map_err(|e| invalid(e.to_string()))?;
    let signature = main.get_type().map_err(|e| invalid(e.to_string()))?;
    let bit = package.get_bits_type(1);
    let invalid_signature = || invalid(format!("Unexpected traversal signature: {signature}"));
    if signature.param_count() != 2 {
        return Err(invalid_signature());
    }
    for ty in [
        signature
            .param_type(0)
            .map_err(|e| invalid(e.to_string()))?,
        signature
            .param_type(1)
            .map_err(|e| invalid(e.to_string()))?,
        signature.return_type(),
    ] {
        if !package
            .types_eq(&ty, &bit)
            .map_err(|e| invalid(e.to_string()))?
        {
            return Err(invalid_signature());
        }
    }
    let jit = IrFunctionJit::new(&main).map_err(|e| invalid(e.to_string()))?;
    let mut finding = None;
    for (index, (x, y)) in INPUTS.into_iter().enumerate() {
        let result = jit
            .run(&[XlsIrValue::bool(x), XlsIrValue::bool(y)])
            .map_err(|e| invalid(e.to_string()))?;
        let mut visits = [0; 2];
        for trace in result.trace_messages {
            match trace.message.as_str() {
                "visit_a" => visits[0] += 1,
                "visit_b" => visits[1] += 1,
                _ => return Err(invalid(format!("Unexpected IR trace: {trace:?}"))),
            }
        }
        let outcome = if result.assert_messages.is_empty() {
            Outcome::Returned(result.value.to_bool().map_err(|e| invalid(e.to_string()))?)
        } else {
            Outcome::Assertion
        };
        let converted = Observation { outcome, visits };
        let bytecode = observations[index];
        let expected = case.expected[index];
        if let Some(kind) = compare(expected, bytecode, converted)
            && finding.as_ref().is_none_or(|(prior, _)| kind > *prior)
        {
            let message = format!(
                "main({x}, {y}): expected {expected:?}, bytecode {bytecode:?}, IR {converted:?}"
            );
            finding = Some((kind, message));
        }
    }
    Ok(finding)
}

/// Separate trace discrepancies from failures and wrong values during
/// retention.
pub fn check(
    case: &TraversalCase,
    converter: &Path,
    stdlib: &Path,
) -> (String, Result<EquivResult, CheckFailure>) {
    match execute(case, converter, stdlib) {
        Ok(None) => (case.family.into(), Ok(EquivResult::Proved)),
        Ok(Some((kind, message))) => (
            format!("{}-{kind:?}", case.family),
            Err(CheckFailure::Disproved(format!(
                "{message}\n{:#?}",
                case.modules
            ))),
        ),
        Err(error) => (case.family.into(), Err(error)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_dslx_fuzzer::traversal::generate;

    const LOG: &str = r#"[ RUN UNITTEST  ] traversal_0
visit_b
result=0
[            OK ]
[ RUN UNITTEST  ] traversal_1
~~~^ FailureError: The program being interpreted failed! The value was not matched: value: 1
[        FAILED ] traversal_1
[ RUN UNITTEST  ] traversal_2
visit_a
~~~^ FailureError: The program being interpreted failed! traversal_assert
[        FAILED ] traversal_2
[ RUN UNITTEST  ] traversal_3
visit_b
visit_b
visit_a
result=1
[            OK ]
"#;

    #[test]
    fn parse_each_input_even_after_a_failure() {
        let observations = parse_tests(LOG, Some(1)).unwrap();
        assert_eq!(
            observations.map(|o| o.outcome),
            [
                Outcome::Returned(false),
                Outcome::Unmatched,
                Outcome::Assertion,
                Outcome::Returned(true)
            ]
        );
        assert_eq!(
            observations.map(|o| o.visits),
            [[0, 1], [0, 0], [1, 0], [1, 2]]
        );
    }

    #[test]
    fn incomplete_or_ambiguous_execution_cannot_pass() {
        assert!(parse_tests(LOG, None).is_none());
        assert!(parse_tests(LOG, Some(0)).is_none());
        for invalid in [
            LOG.replace("traversal_3", "traversal_0"),
            LOG.replace("traversal_assert", "unexpected"),
            LOG.replace("result=1", ""),
            LOG.replace("result=0", "result=0\nresult=1"),
            LOG.trim_end_matches("[            OK ]\n").to_string(),
        ] {
            assert!(parse_tests(&invalid, Some(1)).is_none());
        }
    }

    #[test]
    fn prioritize_returned_bits_over_trace_disagreements() {
        let expected = Expected {
            value: Some(false),
            visits: Some([0, 0]),
        };
        let correct = Observation {
            outcome: Outcome::Returned(false),
            visits: [0, 0],
        };
        let wrong = Observation {
            outcome: Outcome::Returned(true),
            visits: [1, 0],
        };
        let failed = Observation {
            outcome: Outcome::Assertion,
            ..correct
        };
        let repeated = Observation {
            visits: [2, 0],
            ..correct
        };
        assert_eq!(compare(expected, correct, wrong), Some(Difference::IrValue));
        assert_eq!(
            compare(expected, wrong, wrong),
            Some(Difference::SharedValue)
        );
        assert_eq!(
            compare(expected, wrong, correct),
            Some(Difference::BytecodeValue)
        );
        assert_eq!(
            compare(expected, failed, correct),
            Some(Difference::Failure)
        );
        assert_eq!(
            compare(expected, repeated, repeated),
            Some(Difference::Visits)
        );
        assert_eq!(compare(expected, correct, correct), None);
    }

    #[test]
    fn jit_checks_the_discriminating_inputs_and_the_declared_signature() {
        // This range case should select x. Returning y instead passes both
        // equal-input tests and fails on the two distinguishing inputs.
        let case = generate(&[0x0a, 0x08]);
        let bytecode = INPUTS.map(|(x, _)| Observation {
            outcome: Outcome::Returned(x),
            visits: [0, 0],
        });
        let ir = r#"package sample

fn __sample__main(x: bits[1] id=1, y: bits[1] id=2) -> bits[1] {
  ret result: bits[1] = identity(y, id=3)
}
"#;
        let finding = compare_ir(&case, ir.as_bytes(), bytecode).unwrap();
        assert!(matches!(finding, Some((Difference::IrValue, _))));
        let correct = ir.replace("identity(y,", "identity(x,");
        assert_eq!(
            compare_ir(&case, correct.as_bytes(), bytecode).unwrap(),
            None
        );
        let invalid = ir.replace("x: bits[1]", "x: bits[2]");
        assert!(matches!(
            compare_ir(&case, invalid.as_bytes(), bytecode),
            Err(CheckFailure::InvalidOutput(_))
        ));
    }
}
