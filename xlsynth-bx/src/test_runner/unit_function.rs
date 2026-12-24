// SPDX-License-Identifier: Apache-2.0

//! Run test and property functions through ordinary PIR evaluation, compiling
//! once per function and interpreting layouts or operations unsupported by JIT.

use super::{
    ExecutionError, Failure, TestBody, TestProgram, assertion_message, check_evaluation_layouts,
};
use crate::function_eval::FunctionError;
use crate::lower::AssertionCatalog;
use xlsynth_pir::IrValue;
use xlsynth_pir::ir::{Fn, Package};
use xlsynth_pir_compiler::PirFunctionCompiler;

/// A unit test makes a single call with no arguments.
pub(super) fn run(
    program: &TestProgram,
    package: &Package,
    assertions: &AssertionCatalog,
) -> Result<(), Failure> {
    PreparedFunction::new(program, package, assertions)?.execute(&[])
}

/// A test entry point reusable across generated inputs and concrete replay.
pub(super) struct PreparedFunction<'a> {
    program: &'a TestProgram,
    package: &'a Package,
    pub(super) function: &'a Fn,
    assertions: &'a AssertionCatalog,
    compiled: Option<PirFunctionCompiler>,
}

impl<'a> PreparedFunction<'a> {
    /// Apply the same layout limits and assertion diagnostics as bx-fn-eval.
    pub(super) fn new(
        program: &'a TestProgram,
        package: &'a Package,
        assertions: &'a AssertionCatalog,
    ) -> Result<Self, Failure> {
        let function = program
            .function(package)
            .map_err(|e| program.at_declaration(e))?;
        check_evaluation_layouts(package, function).map_err(|message| Failure {
            source_path: None,
            position: assertions
                .single_sites
                .get(&program.harness)
                .copied()
                .unwrap_or(program.position),
            tick: 0,
            error: ExecutionError::Runtime(message),
        })?;
        let compiled = match PirFunctionCompiler::compile_package_function(package, &function.name)
        {
            Ok(compiled) => Some(compiled),
            Err(error) if error.is_unsupported() => None,
            Err(error) => return Err(program.at_declaration(error.to_string())),
        };
        Ok(Self {
            program,
            package,
            function,
            assertions,
            compiled,
        })
    }

    /// An explicit assertion takes precedence over a false property result.
    pub(super) fn execute(&self, args: &[IrValue]) -> Result<(), Failure> {
        let TestBody::Function { result } = &self.program.body else {
            unreachable!("expected a function test")
        };
        let value = match &self.compiled {
            Some(compiled) => self.assertions.run_compiled(compiled, args),
            None => self.assertions.interpret(self.package, self.function, args),
        }
        .map_err(|error| match error {
            FunctionError::Runtime(message) => self.program.at_declaration(message),
            FunctionError::Assertion {
                path,
                position,
                message,
            } => Failure {
                source_path: Some(path),
                position,
                tick: 0,
                error: ExecutionError::Assertion(message),
            },
        })?;
        if self.program.quickcheck.is_some() && !value.bits_equals_u64_value(1) {
            return Err(Failure {
                source_path: None,
                position: *result,
                tick: 0,
                error: ExecutionError::Assertion(assertion_message(
                    "quickcheck property returned false",
                )),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_runner::compile_tests;
    use crate::{ImportOptions, ResetBehavior, empty_package};
    use std::path::Path;
    use xlsynth_pir::ir::{NodePayload, Type};
    use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn_in_package};
    use xlsynth_pir_compiler::ExecutionOptions;

    #[test]
    fn whole_unit_test_emits_assertions_in_the_counted_body() -> Result<(), String> {
        let source = r#"#[test] fn table() {
    for (a, b) in [(u8:0, u8:3), (u8:1, u8:2), (u8:2, u8:7)] {
        if a != 0 {
            let sum = for (i, acc) in u8:0..2 {
                match i {
                    0 => { assert!(a != 0, "nonzero_addend"); acc + a },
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
        let body = f
            .nodes
            .iter()
            .find_map(|n| n.payload.callee_name())
            .and_then(|name| package.get_fn(name))
            .expect("assertion implementation");
        let outer = loop_body(body).expect("table loop");
        let inner = loop_body(outer).expect("seeded loop");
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
            [assertions(body), assertions(outer), assertions(inner)],
            [0, 1, 2]
        );

        // Both active rows fail in the default arm. PIR emits both events;
        // the BX test diagnostic below reports only the first.
        let FnEvalResult::Failure(result) = eval_fn_in_package(package, f, &[]) else {
            panic!("expected a PIR assertion failure")
        };
        let jit = PirFunctionCompiler::compile_package_function(package, &f.name)
            .map_err(|e| e.to_string())?;
        let native = jit
            .run_ir_values_with_events(&[], ExecutionOptions::collect_all())
            .map_err(|e| e.to_string())?;
        assert_eq!(native.value, result.value);
        assert_eq!(result.assertion_failures.len(), 2);
        assert_eq!(native.events.assertion_failures.len(), 2);
        let expected = [
            "assert_eq failed: actual bits[8]:1, expected bits[8]:2",
            "assert_eq failed: actual bits[8]:2, expected bits[8]:7",
        ];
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
            run(program, package, &compiled.package.assertions)
                .unwrap_err()
                .diagnostic(Path::new("table.bx"), program),
            "table.bx:7:28: test 'table': assert_eq failed: actual bits[8]:1, expected bits[8]:2"
        );
        Ok(())
    }
}
