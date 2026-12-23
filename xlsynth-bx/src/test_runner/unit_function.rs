// SPDX-License-Identifier: Apache-2.0

//! Run a parameterless BX test with the ordinary PIR JIT or interpreter.
//! Assertion labels identify source sites; a failure-only trace supplies
//! the concrete operands of a failed equality at the comparison site.

use std::collections::BTreeMap;

use super::{
    AssertionSite, ExecutionError, Failure, TestBody, TestProgram, assertion_message,
    check_evaluation_layouts,
};
use crate::typed::{CheckedBinding, TypedExprKind as K};
use xlsynth_pir::ir::{Fn, Package};
use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn_in_package};
use xlsynth_pir_compiler::{ExecutionOptions, PirFunctionCompiler};

/// Index only checks retained after elaboration, not discarded witnesses,
/// statically inactive branches or zero-trip loop bodies.
pub(crate) fn assertion_sites(bindings: &[CheckedBinding]) -> BTreeMap<String, AssertionSite> {
    let mut sites = BTreeMap::new();
    let mut pending = vec![bindings];
    while let Some(body) = pending.pop() {
        for binding in body {
            match &binding.value.kind {
                K::TestAssert(check) => {
                    sites.insert(
                        check.ir_label(),
                        AssertionSite {
                            position: check.effect.position,
                            message: check
                                .expected
                                .is_none()
                                .then(|| assertion_message(check.label.as_deref())),
                        },
                    );
                }
                K::For(fold) if fold.effect.is_some() => pending.push(&fold.bindings),
                K::Map(map) if map.effect.is_some() => pending.push(&map.bindings),
                _ => { /* Pure bindings emit no test events. */ }
            }
        }
    }
    sites
}

/// The first assertion reported by either backend, with its diagnostic trace
/// if it was an equality check.
struct AssertionEvent {
    label: String,
    trace: Option<String>,
}

/// Execute once, falling back to the interpreter for unsupported operations.
/// Bounds hints do not count as test assertions in either backend.
fn first_failure(package: &Package, f: &Fn) -> Result<Option<AssertionEvent>, String> {
    let (label, trace) = match PirFunctionCompiler::compile_package_function(package, &f.name) {
        Ok(compiled) => {
            let events = compiled
                .run_ir_values_with_events(&[], ExecutionOptions::new(Some(0), false))
                .map_err(|e| e.to_string())?
                .events;
            (
                events
                    .assertion_failures
                    .into_iter()
                    .next()
                    .map(|a| a.label),
                events.trace_messages.into_iter().next().map(|t| t.message),
            )
        }
        Err(error) if error.is_unsupported() => {
            let FnEvalResult::Failure(events) = eval_fn_in_package(package, f, &[]) else {
                return Ok(None);
            };
            (
                events
                    .assertion_failures
                    .into_iter()
                    .next()
                    .map(|a| a.label),
                events.trace_messages.into_iter().next().map(|t| t.message),
            )
        }
        Err(error) => return Err(error.to_string()),
    };
    Ok(label.map(|label| AssertionEvent { label, trace }))
}

/// Check the same layout limits as an ordinary function, then run it once.
pub(super) fn run(program: &TestProgram, package: &Package) -> Result<(), Failure> {
    let TestBody::UnitFunction(sites) = &program.body else {
        unreachable!("expected a unit-test function")
    };
    let f = program
        .function(package)
        .map_err(|e| program.at_declaration(e))?;
    check_evaluation_layouts(package, f).map_err(|message| Failure {
        position: sites
            .values()
            .next()
            .filter(|_| sites.len() == 1)
            .map_or(program.position, |site| site.position),
        tick: 0,
        error: ExecutionError::Runtime(message),
    })?;
    let Some(event) = first_failure(package, f).map_err(|e| program.at_declaration(e))? else {
        return Ok(());
    };
    let site = sites.get(&event.label).ok_or_else(|| {
        program.at_declaration(format!("unknown test assertion '{}'", event.label))
    })?;
    // Only failed equalities trace operands. If the first failure was an
    // equality, its diagnostic is therefore the first trace.
    let message = site
        .message
        .clone()
        .or(event.trace)
        .ok_or_else(|| Failure {
            position: site.position,
            tick: 0,
            error: ExecutionError::Runtime("missing trace for failed assert_eq".into()),
        })?;
    Err(Failure {
        position: site.position,
        tick: 0,
        error: ExecutionError::Assertion(message),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_runner::compile_tests;
    use crate::{ImportOptions, ResetBehavior, empty_package};
    use std::path::Path;
    use xlsynth_pir::ir::{NodePayload, Type};

    #[test]
    fn whole_unit_test_emits_assertions_in_the_counted_body() -> Result<(), String> {
        let source = r#"#[test] fn table() {
    for (a, b) in [(u8:0, u8:3), (u8:1, u8:2), (u8:2, u8:7)] {
        if a != 0 {
            let sum = for (i, acc) in u8:0..2 {
                match i {
                    0 => { assert!(a != 0); acc + a },
                    _ => { assert_eq(acc, b); acc + a },
                }
            }(u8:0);
            assert_eq(sum, a + a);
        }
    }
}"#;
        let compiled = compile_tests(
            source,
            Path::new("table.bx"),
            empty_package("table"),
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
        )?;
        let program = &compiled.suite.programs[0];
        let package = &compiled.package.package;
        let f = program.function(package)?;
        assert!(f.params.is_empty());
        assert_eq!(f.ret_ty, Type::Tuple(vec![]));
        let loop_body = |f: &Fn| {
            f.nodes.iter().find_map(|n| match &n.payload {
                NodePayload::CountedFor { body, .. } => package.get_fn(body),
                _ => None,
            })
        };
        let outer = loop_body(f).expect("table loop");
        let inner = loop_body(outer).expect("seeded loop");
        // The enclosing if activates the call. Only a and b are captured
        // after the index and carry, not a synthesized branch predicate.
        assert_eq!(inner.params.len(), 4);
        for (body, data) in [(outer, Type::Tuple(vec![])), (inner, Type::Bits(8))] {
            let carry = Type::Tuple(vec![
                Box::new(Type::Token),
                Box::new(Type::Bits(1)),
                Box::new(data),
            ]);
            assert_eq!(body.get_param(1).ty, carry);
            assert_eq!(body.ret_ty, carry);
        }
        let assertions = |f: &Fn| {
            f.nodes
                .iter()
                .filter(|n| matches!(n.payload, NodePayload::Assert { .. }))
                .count()
        };
        assert_eq!(
            [assertions(f), assertions(outer), assertions(inner)],
            [0, 1, 2]
        );

        // The first row is inactive. The other two fail in the default
        // match arm, but only the first failure emits a diagnostic.
        let FnEvalResult::Failure(result) = eval_fn_in_package(package, f, &[]) else {
            panic!("expected a PIR assertion failure")
        };
        let jit = PirFunctionCompiler::compile_package_function(package, &f.name)
            .map_err(|e| e.to_string())?;
        let native = jit
            .run_ir_values_with_events(&[], ExecutionOptions::collect_all())
            .map_err(|e| e.to_string())?;
        assert_eq!(native.value, result.value);
        assert_eq!(result.assertion_failures.len(), 1);
        assert_eq!(native.events.assertion_failures.len(), 1);
        let expected = ["assert_eq failed: actual bits[8]:1, expected bits[8]:2"];
        assert!(
            result
                .trace_messages
                .iter()
                .map(|t| t.message.as_str())
                .eq(expected)
        );
        assert!(
            native
                .events
                .trace_messages
                .iter()
                .map(|t| t.message.as_str())
                .eq(expected)
        );
        assert_eq!(
            run(program, package)
                .unwrap_err()
                .diagnostic(Path::new("table.bx"), program),
            "table.bx:7:28: test 'table': assert_eq failed: actual bits[8]:1, expected bits[8]:2"
        );
        Ok(())
    }
}
