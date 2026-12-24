// SPDX-License-Identifier: Apache-2.0

//! Check test and property functions as ordinary BX functions. Only clocked
//! testbenches expose ports for stimulus, loop rows and snapshots.

use std::collections::BTreeMap;

use super::function_assertions::{SiteOrder, assertion_key, site_order};
use super::unroll::Shadowed;
use super::{
    BodyChecker, CheckedBlock, CheckedFunction, CheckedStmt, CheckedStmtKind, K, TypedExpr,
    TypedIterable,
};
use crate::ast::{
    BindingPattern, Param, QuickCheckSignature, TestDecl, TestKind, TestStmt, TestStmtKind, Type,
};
use crate::test_runner::{
    TestAction, TestBody, TestIterable, TestProgram, TestStep, TestSuite, input_name,
};
use xlsynth_pir::IrValue;

/// The synthetic harness interface and the source registers that can be driven.
struct TestPorts {
    inputs: Vec<Param>,
    outputs: Vec<TypedExpr>,
    drivers: BTreeMap<String, usize>,
    sampled_checks: BTreeMap<String, usize>,
    site_order: SiteOrder,
}

impl TestPorts {
    fn input(&mut self, ty: Type) -> (usize, TypedExpr) {
        let index = self.inputs.len();
        let name = input_name(index);
        self.inputs.push(Param {
            location: Default::default(),
            name: name.clone(),
            ty: ty.clone(),
        });
        (
            index,
            TypedExpr {
                ty,
                kind: K::Name(name),
            },
        )
    }

    fn output(&mut self, expr: TypedExpr) -> usize {
        let index = self.outputs.len();
        self.outputs.push(expr);
        index
    }

    /// A helper in a procedural expression runs when this step is reached,
    /// not on every clock edge. The block lowering connects each predicate
    /// port to the assertions in that binding's private token chain.
    fn sample_checks(
        &mut self,
        bindings: &mut [CheckedStmt],
        steps: &mut Vec<TestStep>,
        position: super::SourcePosition,
    ) {
        // Inference can open a later operand's scope first. Order the samples,
        // not the hardware bindings, which must stay in dependency order.
        let mut samples = Vec::new();
        for binding in bindings {
            let CheckedStmtKind::Let { name, value } = &mut binding.kind else {
                continue;
            };
            if let Some(key) = assertion_key(&mut value.kind, &self.site_order) {
                samples.push((key, name, &value.kind));
            }
        }
        samples.sort_by(|a, b| a.0.cmp(&b.0));
        for (_, name, kind) in samples {
            let predicate = self.output(TypedExpr {
                ty: Type::Bool,
                kind: K::Literal(IrValue::bool(true)),
            });
            self.sampled_checks.insert(name.clone(), predicate);
            let (position, label) = match kind {
                K::AssertCall(call) => (call.position, format!("call to '{}'", call.name)),
                K::Assert(check) => (
                    check.position,
                    check
                        .label
                        .clone()
                        .unwrap_or_else(|| "assert_eq".to_owned()),
                ),
                _ => (position, "loop body".to_owned()),
            };
            steps.push(TestStep {
                position,
                action: TestAction::Assert { predicate, label },
            });
        }
    }

    fn check_pattern(&self, pattern: &BindingPattern) -> Result<(), String> {
        let mut collision = None;
        pattern.visit_names(&mut |name| {
            if self.drivers.contains_key(name) {
                collision = Some(name.to_owned());
            }
        });
        if let Some(name) = collision {
            return Err(format!("cannot shadow test stimulus register '{name}'"));
        }
        Ok(())
    }
}

impl<'m> BodyChecker<'_, 'm> {
    /// Use normal BX type inference, specialization and block call elaboration
    /// for test code. Only clocked testbenches need a step schedule.
    pub(super) fn check_test(
        &mut self,
        test: &'m TestDecl,
        harness: String,
        suite: &mut TestSuite,
        functions: &mut Vec<CheckedFunction>,
        blocks: &mut Vec<CheckedBlock>,
    ) -> Result<(), String> {
        let mut ports = TestPorts {
            inputs: Vec::new(),
            outputs: Vec::new(),
            drivers: BTreeMap::new(),
            sampled_checks: BTreeMap::new(),
            site_order: SiteOrder::new(),
        };
        let quickcheck = test
            .quickcheck
            .as_ref()
            .map(|signature| self.check_quickcheck_signature(test.kind, signature, &mut ports))
            .transpose()
            .map_err(|message| {
                format!(
                    "{}:{}: quickcheck '{}': {message}",
                    test.position.line, test.position.column, test.name
                )
            })?;
        if let Some(function) = &test.function {
            let (params, result) = quickcheck
                .as_ref()
                .map_or((&function.params, &function.result), |signature| {
                    (&signature.params, &signature.result)
                });
            // Tests need no entry in the design's callable interface table.
            let mut checked = self
                .check_function_body(function, params, result, /* is_test= */ true)
                .map_err(|error| {
                    let message = format!("test '{}': {error}", test.name);
                    match (&function.source, self.origin) {
                        (Some((source, _)), Some(span)) => {
                            crate::parser::diagnostic(&source.text, span.start, &message)
                        }
                        _ => format!("{}: {message}", test.position.location(None)),
                    }
                })?;
            checked.name.clone_from(&harness);
            let result = function
                .source
                .as_ref()
                .filter(|_| quickcheck.is_some())
                .map_or(test.position, |(file, spans)| {
                    crate::parser::source_position(&file.text, spans.output.start)
                });
            functions.push(checked);
            suite.programs.push(TestProgram {
                name: test.name.clone(),
                position: test.position,
                kind: test.kind,
                quickcheck,
                stimulus_names: BTreeMap::new(),
                harness,
                body: TestBody::Function { result },
            });
            return Ok(());
        }
        if test.kind != TestKind::Block {
            return Err(format!("missing function body for test '{}'", test.name));
        }
        let roots = test.statements.iter().map(super::SourceNode::TestStatement);
        self.prepare_assertion_guards(roots.clone().collect());
        if self.assertion_guards.enabled() {
            ports.site_order = site_order(self, roots);
        }
        let body =
            TestBody::Procedure(self.test_steps(test, &test.statements, &mut ports, true)?);
        let result = Type::Tuple(
            ports
                .outputs
                .iter()
                .map(|output| output.ty.clone())
                .collect(),
        );
        let output = TypedExpr {
            ty: result.clone(),
            kind: K::Tuple(ports.outputs),
        };
        let statements = std::mem::take(&mut self.statements);
        blocks.push(CheckedBlock {
            param_origins: Vec::new(),
            output_origin: None,
            name: harness.clone(),
            source_name: test.name.clone(),
            source: None,
            public: false,
            clock: Some("clk".into()),
            reset: Some("rst".into()),
            params: ports.inputs,
            input_cycles: BTreeMap::new(),
            output_ports: super::output_ports(&result, &self.structs.definitions)?,
            result,
            output_cycles: None,
            validity: Vec::new(),
            timing_error: None,
            sampled_checks: ports.sampled_checks,
            statements,
            output,
        });
        suite.programs.push(TestProgram {
            name: test.name.clone(),
            position: test.position,
            kind: test.kind,
            quickcheck,
            stimulus_names: ports
                .drivers
                .into_iter()
                .map(|(name, port)| (port, name))
                .collect(),
            harness,
            body,
        });
        Ok(())
    }

    /// Resolve the stimulus domain and bind arguments by source name for
    /// functions or as the initial input ports of a clocked harness.
    fn check_quickcheck_signature(
        &mut self,
        kind: TestKind,
        signature: &QuickCheckSignature,
        ports: &mut TestPorts,
    ) -> Result<QuickCheckSignature, String> {
        let mut checked = Vec::with_capacity(signature.params.len());
        for param in &signature.params {
            super::declare(&mut self.names, &param.name)?;
            let ty = self.source_type(&param.ty)?;
            match kind {
                TestKind::Function => self.bind_data_parameter(&param.name, &ty),
                TestKind::Block => {
                    let (_, input) = ports.input(ty.clone());
                    self.function_values.insert(param.name.clone(), input);
                }
            }
            checked.push(Param {
                location: param.location.clone(),
                name: param.name.clone(),
                ty,
            });
        }
        let result = self.source_type(&signature.result)?;
        if !super::compatible(&result, &Type::Bool) {
            return Err(format!(
                "BX quickcheck {kind}s must return bool, got {result}"
            ));
        }
        Ok(QuickCheckSignature {
            cases: signature.cases,
            params: checked,
            result,
        })
    }

    /// A clocked test's initial declarations form a static circuit. Lets in
    /// the subsequent procedure sample their initializer when control reaches
    /// it.
    fn test_steps(
        &mut self,
        test: &TestDecl,
        statements: &[TestStmt],
        ports: &mut TestPorts,
        mut setup: bool,
    ) -> Result<Vec<TestStep>, String> {
        let mut saved = Vec::new();
        let mut steps = Vec::new();
        for stmt in statements {
            let at_stmt = |message: String| {
                format!(
                    "{}:{}: test '{}': {message}",
                    stmt.position.line, stmt.position.column, test.name
                )
            };
            setup &= matches!(stmt.kind, TestStmtKind::Let(_) | TestStmtKind::Reg { .. });
            let first_binding = self.statements.len();
            let mut sample = |checker: &mut Self, ports: &mut TestPorts| {
                ports.sample_checks(
                    &mut checker.statements[first_binding..],
                    &mut steps,
                    stmt.position,
                );
            };
            let action = match &stmt.kind {
                TestStmtKind::For {
                    pattern,
                    iterable,
                    body,
                } => {
                    ports.check_pattern(pattern).map_err(at_stmt)?;
                    self.validate_loop_pattern(pattern).map_err(at_stmt)?;
                    let iteration = self.counted_iteration(iterable, None).map_err(at_stmt)?;
                    let iterable = match iteration.iterable {
                        TypedIterable::Range { start } => TestIterable::Range(start),
                        TypedIterable::Array(array) => TestIterable::Array(ports.output(array)),
                    };
                    sample(self, ports);
                    let (port, element) = ports.input(iteration.ty);
                    let mut loop_scope = Vec::new();
                    self.bind_pattern(pattern, element, iteration.widths, &mut loop_scope)
                        .map_err(at_stmt)?;
                    let body = self.test_steps(test, body, ports, false)?;
                    self.leave_scope(loop_scope);
                    TestAction::For {
                        port,
                        iterable,
                        count: iteration.count,
                        body,
                    }
                }
                TestStmtKind::If {
                    condition,
                    then_body,
                    else_body,
                } => {
                    let condition =
                        ports.output(self.expr(condition, Some(&Type::Bool)).map_err(at_stmt)?);
                    sample(self, ports);
                    TestAction::If {
                        condition,
                        then_body: self.test_steps(test, then_body, ports, false)?,
                        else_body: self.test_steps(test, else_body, ports, false)?,
                    }
                }
                kind => {
                    let action = self
                        .test_action(kind, ports, setup, &mut saved)
                        .map_err(at_stmt)?;
                    // Initial lets are circuit wiring. Everything else,
                    // including a discarded helper result, is a sample.
                    if !matches!(kind, TestStmtKind::Let(_) if setup) {
                        sample(self, ports);
                    }
                    let Some(action) = action else {
                        continue;
                    };
                    action
                }
            };
            steps.push(TestStep {
                position: stmt.position,
                action,
            });
        }
        self.leave_scope(saved);
        Ok(steps)
    }

    fn test_action(
        &mut self,
        stmt: &TestStmtKind,
        ports: &mut TestPorts,
        setup: bool,
        saved: &mut Vec<Shadowed>,
    ) -> Result<Option<TestAction>, String> {
        Ok(Some(match stmt {
            TestStmtKind::Call(call) => {
                // Effectful calls have their own bindings. Do not observe
                // the discarded result (which may be unit or contain Xs).
                self.expr(call, None)?;
                return Ok(None);
            }
            TestStmtKind::Property(value) => TestAction::Assert {
                predicate: ports.output(self.expr(value, Some(&Type::Bool))?),
                label: "quickcheck property returned false".into(),
            },
            TestStmtKind::Reg { name, ty, init } => {
                if !setup {
                    return Err("declare stimulus registers in the initial block test setup".into());
                }
                if name == "_" || self.names.contains(name) {
                    return Err(format!("invalid or duplicate stimulus register '{name}'"));
                }
                let ty = self.source_type(ty)?;
                let initial = match init {
                    Some(expr) => self.expr(expr, Some(&ty))?,
                    None => TypedExpr {
                        kind: self.intrinsic_zero(&ty)?,
                        ty: ty.clone(),
                    },
                };
                let value = ports.output(initial);
                let (port, input) = ports.input(ty);
                ports.drivers.insert(name.clone(), port);
                self.bind_scoped_value(name, input, None, saved);
                TestAction::Drive { port, value }
            }
            TestStmtKind::Assign { name, value } => {
                let port = *ports
                    .drivers
                    .get(name)
                    .ok_or_else(|| format!("'{name}' is not a stimulus register"))?;
                let expr = self.expr(value, Some(&ports.inputs[port].ty))?;
                TestAction::Drive {
                    port,
                    value: ports.output(expr),
                }
            }
            TestStmtKind::Let(binding) => {
                ports.check_pattern(&binding.pattern)?;
                let mut init = self.pattern_initializer(binding, setup)?;
                if setup {
                    self.bind_pattern(&binding.pattern, init.value, init.widths, saved)?;
                    return Ok(None);
                }
                if init.value.has_constant_inputs(&self.constexpr_names) {
                    // Destructuring a constructor preserves the constexpr
                    // status of each field, even when another field varies.
                    let value = if binding.pattern.is_destructuring()
                        && matches!(&init.value.kind, K::Tuple(_))
                    {
                        init.value
                    } else {
                        self.share_scoped_value(init.value)
                    };
                    let output = ports.output(value.clone());
                    self.bind_pattern(&binding.pattern, value, init.widths, saved)?;
                    return Ok(Some(TestAction::Evaluate(output)));
                }
                let (port, input) = ports.input(init.value.ty.clone());
                let value = if binding.pattern.is_destructuring() {
                    self.snapshot_pattern_value(&mut init.value, input)
                } else {
                    input
                };
                self.bind_pattern(&binding.pattern, value, init.widths, saved)?;
                TestAction::Drive {
                    port,
                    value: ports.output(init.value),
                }
            }
            TestStmtKind::Tick { reset } => TestAction::Tick(
                reset
                    .as_ref()
                    .map(|r| self.expr(r, Some(&Type::Bool)).map(|e| ports.output(e)))
                    .transpose()?,
            ),
            TestStmtKind::Assert { predicate, label } => TestAction::Assert {
                predicate: ports.output(self.expr(predicate, Some(&Type::Bool))?),
                label: label.clone(),
            },
            TestStmtKind::AssertEq { actual, expected } => {
                let (a, b) = self.comparison_pair(actual, expected)?;
                TestAction::AssertEq {
                    actual: ports.output(a),
                    expected: ports.output(b),
                }
            }
            TestStmtKind::For { .. } | TestStmtKind::If { .. } => {
                unreachable!("nested statements have their own scopes")
            }
        }))
    }

    /// Keep constexpr fields of a destructured tuple and read its dynamic
    /// fields from the single snapshot taken at the let statement.
    fn snapshot_pattern_value(&mut self, source: &mut TypedExpr, snapshot: TypedExpr) -> TypedExpr {
        if let K::Tuple(fields) = &mut source.kind {
            let shared = self.share_scoped_value(snapshot);
            let K::Name(name) = shared.kind else {
                unreachable!("snapshot inputs and their shared projections are names");
            };
            let fields = fields
                .iter_mut()
                .enumerate()
                .map(|(index, field)| {
                    let projection = TypedExpr {
                        ty: field.ty.clone(),
                        kind: K::BindingTupleIndex {
                            name: name.clone(),
                            index,
                        },
                    };
                    self.snapshot_pattern_value(field, projection)
                })
                .collect();
            return TypedExpr {
                ty: source.ty.clone(),
                kind: K::Tuple(fields),
            };
        }
        if source.has_constant_inputs(&self.constexpr_names) {
            let value = self.share_scoped_value(std::mem::replace(source, snapshot));
            *source = value.clone();
            value
        } else {
            snapshot
        }
    }
}
