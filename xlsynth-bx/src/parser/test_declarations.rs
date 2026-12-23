// SPDX-License-Identifier: Apache-2.0

//! Parse source tests and their procedural control flow.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use super::{Braces, Parser, PatternSite, ValueContext, is_canonical_decimal, is_identifier};
use crate::ast::{
    Expr, QuickCheckCases, QuickCheckSignature, TestDecl, TestKind, TestStmt, TestStmtKind, Type,
};

impl Parser<'_> {
    /// Accept one DSLX case selector or leave the trial count to the runner.
    pub(super) fn quickcheck_cases(&mut self) -> Result<QuickCheckCases, String> {
        if !self.eat("(") {
            return Ok(QuickCheckCases::Default);
        }
        let cases = if self.eat("exhaustive") {
            QuickCheckCases::Exhaustive
        } else if self.eat("test_count") {
            self.expect("=")?;
            let text = self.peek(0);
            let count = text
                .parse::<NonZeroUsize>()
                .ok()
                .filter(|n| is_canonical_decimal(text) && i64::try_from(n.get()).is_ok())
                .ok_or_else(|| self.error("expected a positive decimal QuickCheck test count"))?;
            self.pos += 1;
            QuickCheckCases::Counted(count)
        } else {
            return Err(self.error("expected 'test_count' or 'exhaustive' in QuickCheck attribute"));
        };
        self.expect(")")?;
        Ok(cases)
    }

    /// Parse a test using its declaration's normal expression dialect.
    pub(super) fn test_declaration(
        &mut self,
        quickcheck: Option<QuickCheckCases>,
        keyword: usize,
    ) -> Result<TestDecl, String> {
        let kind = if self.eat("fn") {
            self.value_context = ValueContext::DslxItem;
            TestKind::Function
        } else if self.peek(0) == "block" && quickcheck == Some(QuickCheckCases::Exhaustive) {
            return Err(self.error("exhaustive QuickCheck requires a function"));
        } else if self.eat("block") {
            // A clocked test checks its input types and actions in block scope.
            self.forward_callables = true;
            TestKind::Block
        } else if quickcheck.is_some() {
            return Err(self.error("expected private fn or block after #[quickcheck]"));
        } else {
            return Err(self.error("expected private fn or block after #[test]"));
        };
        self.begin_item_at(self.pos - 1, self.pos, false, keyword);
        let position = self.position_at(self.tokens[self.pos].start);
        let name = self.ident()?;
        if self.peek(0) == "<" {
            return Err(self.error("BX tests cannot have parametric bindings"));
        }
        self.expect("(")?;
        let signature = if let Some(cases) = quickcheck {
            let params = match kind {
                TestKind::Function => self.list(")", Self::function_param)?,
                TestKind::Block => self.list(")", Self::local_param)?,
            };
            for param in &params {
                self.shadow_callable(&param.name);
            }
            self.expect("->")?;
            let result_offset = self.tokens[self.pos].start;
            let result = self.ty()?;
            if crate::typed::bits(&result) != Some((false, 1))
                && !matches!(result, Type::Named(_) | Type::ParametricBits { .. })
            {
                return Err(self.error_at(
                    result_offset,
                    &format!("BX quickcheck {kind}s must return bool, got {result}"),
                ));
            }
            Some(QuickCheckSignature {
                params,
                result,
                cases,
            })
        } else {
            if !self.eat(")") {
                return Err(self.error("BX tests take no arguments"));
            }
            if self.eat("->") && self.ty()? != Type::Tuple(Vec::new()) {
                return Err(self.error("BX tests must return unit"));
            }
            None
        };
        self.record_signature(None);
        self.expect("{")?;
        let statements = self.test_body(kind, quickcheck.is_some())?;
        self.value_context = ValueContext::Block;
        self.forward_callables = false;
        self.needs_block_source = false;
        Ok(TestDecl {
            location: self.item_location(),
            kind,
            name,
            position,
            quickcheck: signature,
            statements,
            overwritten_literal_types: std::mem::take(&mut self.overwritten_literal_types),
        })
    }

    /// Parse procedural statements and, at QuickCheck body scope, the final
    /// property in the same lexical scope as the preceding statements.
    fn test_body(
        &mut self,
        test: TestKind,
        property_required: bool,
    ) -> Result<Vec<TestStmt>, String> {
        let mut body = Vec::new();
        while self.peek(0) != "}" {
            if !property_required && self.peek(0) == "(" && self.peek(1) == ")" {
                self.pos += 2;
                self.eat(";");
                break;
            }
            let position = self.position_at(self.tokens[self.pos].start);
            if property_required {
                let property = match self.peek(0) {
                    "if" => self.try_trailing_property(),
                    "for" if self.starts_counted_for() => self.try_trailing_property(),
                    "assert_eq" if self.peek(1) == "(" => self.try_trailing_property(),
                    "for" if self.peek(1) == "(" || self.identifier_predicate()(self.peek(1)) => {
                        None
                    }
                    "reg" if is_identifier(self.peek(1)) => None,
                    "let" => None,
                    // Bang names can also be ordinary, visible DSLX helpers.
                    // A standalone statement still denotes the test action.
                    name @ ("tick!" | "assert!") if self.peek(1) == "(" => {
                        if self.is_visible_value(name) {
                            self.try_trailing_property()
                        } else {
                            None
                        }
                    }
                    _ if self.peek(1) == ":=" => None,
                    _ => Some(self.expr()?.value),
                };
                if let Some(value) = property {
                    self.expect("}")?;
                    body.push(TestStmt {
                        position,
                        kind: TestStmtKind::Property(value),
                    });
                    return Ok(body);
                }
            }
            let kind = self.test_statement(test)?;
            match kind {
                TestStmtKind::If { .. } | TestStmtKind::For { .. } => {
                    self.eat(";");
                }
                TestStmtKind::Tick { .. }
                | TestStmtKind::Assert { .. }
                | TestStmtKind::AssertEq { .. }
                    if self.peek(0) == "}" =>
                {
                    // The final unit-valued call can serve as the body's
                    // result.
                }
                _ => self.expect(";")?,
            }
            body.push(TestStmt { position, kind });
        }
        if property_required {
            return Err(self.error(&format!(
                "BX quickcheck {test} requires a final bool expression"
            )));
        }
        self.expect("}")?;
        Ok(body)
    }

    /// For syntax shared with a test statement, accept the expression grammar
    /// only when it consumes the whole tail of the QuickCheck body.
    fn try_trailing_property(&mut self) -> Option<Expr> {
        let start = self.pos;
        let position_cursor = self.position_cursor;
        let previous_types = std::mem::take(&mut self.overwritten_literal_types);
        self.saved_angle_tokens = Some(Vec::new());
        let parsed = self.with_name_scope(Self::expr);
        let saved_tokens = self.saved_angle_tokens.take().unwrap();
        if let Ok(expr) = parsed
            && self.peek(0) == "}"
        {
            self.overwritten_literal_types.extend(previous_types);
            return Some(expr.value);
        }
        self.pos = start;
        self.position_cursor = position_cursor;
        self.overwritten_literal_types = previous_types;
        for (index, token) in saved_tokens {
            self.tokens[index] = token;
        }
        None
    }

    /// Parse one test action, keeping loop binders and branch lets in their own
    /// scopes.
    fn test_statement(&mut self, test: TestKind) -> Result<TestStmtKind, String> {
        if test == TestKind::Function
            && (self.peek(0) == "tick!"
                || self.peek(1) == ":="
                || self.peek(0) == "reg" && self.peek(1) != "(")
        {
            return Err(self.error("clocked stimulus requires a #[test] or #[quickcheck] block"));
        }
        if self.eat("reg") {
            let id = self.pos;
            let param = self.param()?;
            let init = if self.eat("=") {
                Some(self.expr()?.value)
            } else {
                None
            };
            self.record_value_binding(id, param.ty.name_token);
            self.shadow_callable(&param.name);
            return Ok(TestStmtKind::Reg {
                name: param.name,
                ty: param.ty.value,
                init,
            });
        }
        if self.eat("let") {
            return Ok(TestStmtKind::Let(self.let_binding(true)?.0));
        }
        if self.peek(1) == ":=" {
            let name = self.ident()?;
            self.expect(":=")?;
            return Ok(TestStmtKind::Assign {
                name,
                value: self.expr()?.value,
            });
        }
        if self.eat("tick!") {
            self.expect("(")?;
            let reset = if self.eat("rst") {
                self.expect(":")?;
                Some(self.expr()?.value)
            } else {
                None
            };
            self.expect(")")?;
            return Ok(TestStmtKind::Tick { reset });
        }
        if self.eat("assert!") {
            let (predicate, label) = self.assert_arguments(None)?;
            return Ok(TestStmtKind::Assert { predicate, label });
        }
        if self.eat("assert_eq") {
            self.expect("(")?;
            let actual = self.expr()?.value;
            self.expect(",")?;
            let expected = self.expr()?.value;
            self.expect(")")?;
            return Ok(TestStmtKind::AssertEq { actual, expected });
        }
        if self.eat("for") {
            let mut names = BTreeMap::new();
            let pattern = self.binding_pattern(
                &mut names,
                self.identifier_predicate(),
                PatternSite::Binding,
            )?;
            self.expect("in")?;
            let iterable = self.for_iterable(Braces::Body)?.into_iterable().0;
            self.expect("{")?;
            let body = self.nested(|p| {
                p.with_name_scope(|p| {
                    p.bind_loop_names(names);
                    p.test_body(test, false)
                })
            })?;
            return Ok(TestStmtKind::For {
                pattern,
                iterable,
                body,
            });
        }
        if self.eat("if") {
            let condition = self.condition()?.value;
            let then_body = self.nested(|p| p.with_name_scope(|p| p.test_body(test, false)))?;
            let else_body = if !self.eat("else") {
                Vec::new()
            } else if self.peek(0) == "if" {
                let position = self.position_at(self.tokens[self.pos].start);
                let kind = self.nested(|p| p.test_statement(test))?;
                vec![TestStmt { position, kind }]
            } else {
                self.expect("{")?;
                self.nested(|p| p.with_name_scope(|p| p.test_body(test, false)))?
            };
            return Ok(TestStmtKind::If {
                condition,
                then_body,
                else_body,
            });
        }
        Err(self.error("expected a BX test statement"))
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use crate::ast::{
        BindingPattern, Expr, ForIterable, Param, QuickCheckCases, QuickCheckSignature,
        SourcePosition, TestKind, TestStmtKind, Type,
    };
    use crate::parse_module;

    #[test]
    fn tests_keep_procedural_order_and_original_locations() -> Result<(), String> {
        let module = parse_module(
            r#"#![require_define_before_use]
fn twice(x: u8) -> u8 { x + x }
#[test] fn pure() -> () {
    assert!(twice(u8:2) == u8:4, "two\x20twice")
}
#[test] block table() {
    reg drive: u8;
    let observed = dut(drive);
    for (stimulus, expected) in [(u8:1, u8:3)] {
        drive := stimulus;
        tick!(rst: false);
        if true { assert_eq(observed, expected); } else { tick!(); }
    }
    for _ in u8:1..=u8:2 { tick!(); }
    ()
}"#,
        )?;
        assert_eq!(module.declaration_order, ["twice", "pure", "table"]);
        assert_eq!(module.functions.len(), 1);
        assert!(module.blocks.is_empty());
        assert_eq!(module.tests[0].kind, TestKind::Function);
        assert!(
            matches!(&module.tests[0].statements[0].kind, TestStmtKind::Assert { label: Some(label), .. } if label == "two twice")
        );
        let block = &module.tests[1];
        assert_eq!(
            block.position,
            SourcePosition {
                line: 6,
                column: 15
            }
        );
        assert_eq!(block.kind, TestKind::Block);
        assert!(
            matches!(&block.statements[0].kind, TestStmtKind::Reg { name, init: None, .. } if name == "drive")
        );
        let TestStmtKind::For {
            pattern: BindingPattern::Tuple(fields),
            iterable: ForIterable::Array(_),
            body,
        } = &block.statements[2].kind
        else {
            panic!("expected a loop over table rows");
        };
        assert_eq!(fields.len(), 2);
        assert!(matches!(&body[0].kind, TestStmtKind::Assign { name, .. } if name == "drive"));
        assert!(matches!(
            &body[1].kind,
            TestStmtKind::Tick {
                reset: Some(Expr::Bool(false))
            }
        ));
        let TestStmtKind::If {
            then_body,
            else_body,
            ..
        } = &body[2].kind
        else {
            panic!("expected a conditional");
        };
        assert_eq!(
            then_body[0].position,
            SourcePosition {
                line: 12,
                column: 19
            }
        );
        assert!(matches!(then_body[0].kind, TestStmtKind::AssertEq { .. }));
        assert!(matches!(
            else_body[0].kind,
            TestStmtKind::Tick { reset: None }
        ));
        assert!(matches!(
            block.statements[3].kind,
            TestStmtKind::For {
                iterable: ForIterable::Range {
                    inclusive: true,
                    ..
                },
                ..
            }
        ));
        Ok(())
    }

    #[test]
    fn tests_require_private_parameterless_unit_declarations() {
        for source in [
            "#[test]",
            "#[test] const flag = true;",
            "#[test] pub fn t() {}",
            "#[test] fn t<N: u32>() {}",
            "#[test] fn t(x: u8) {}",
            "#[test] block t(clk) {}",
            "#[test] fn t() -> u8 {}",
            "#[test] fn t() { reg x: u8; }",
            "#[test] fn t() { tick!(); }",
            "#[test] fn t() { x := u8:3; }",
            "#[test] fn t() { u8:1 }",
            "#[test] block t() { tick!(true); }",
            "#[test] fn t() {} #[test] block t() {}",
            "#[test] fn t() {} fn t() {}",
        ] {
            assert!(parse_module(source).is_err(), "{source}");
        }
    }

    #[test]
    fn quickcheck_function_uses_function_syntax_and_stays_test_only() -> Result<(), String> {
        let module = parse_module(
            r#"#[quickcheck] fn p(x': (bool)) -> bool {
    let value = x'.0;
    for bit' in [value] { assert_eq(bit', value); }
    if value { true } else { !value }
}"#,
        )?;
        assert!(module.functions.is_empty());
        assert!(module.blocks.is_empty());
        let [test] = module.tests.as_slice() else {
            panic!("expected one QuickCheck");
        };
        assert_eq!(test.kind, TestKind::Function);
        assert_eq!(
            test.quickcheck,
            Some(QuickCheckSignature {
                params: vec![Param {
                    location: Default::default(),
                    name: "x'".into(),
                    ty: Type::Tuple(vec![Type::Bool]),
                }],
                result: Type::Bool,
                cases: QuickCheckCases::Default,
            })
        );
        assert!(matches!(test.statements[0].kind, TestStmtKind::Let(_)));
        assert!(matches!(test.statements[1].kind, TestStmtKind::For { .. }));
        assert!(matches!(
            test.statements[2].kind,
            TestStmtKind::Property(Expr::If { .. })
        ));
        Ok(())
    }

    #[test]
    fn quickcheck_function_distinguishes_bang_names_from_actions() -> Result<(), String> {
        for name in ["tick!", "assert!"] {
            let module = parse_module(&format!(
                "#[quickcheck] fn p({name}: bool) -> bool {{ {name} }}"
            ))?;
            assert_eq!(
                module.tests[0].statements[0].kind,
                TestStmtKind::Property(Expr::Name(name.into())),
            );
            let module = parse_module(&format!(
                r#"fn {name}(x: bool) -> bool {{ x }}
#[quickcheck] fn p(x: bool) -> bool {{
    assert!(true);
    {name}(x) || !x
}}"#
            ))?;
            assert!(matches!(
                module.tests[0].statements[0].kind,
                TestStmtKind::Assert { .. }
            ));
            assert!(matches!(
                module.tests[0].statements[1].kind,
                TestStmtKind::Property(Expr::Binary { .. })
            ));
        }
        Ok(())
    }

    #[test]
    fn quickcheck_case_selectors_are_per_property_and_do_not_bind_names() -> Result<(), String> {
        let module = parse_module(
            r#"#[quickcheck(test_count = 17)] fn map(x: bool) -> bool { x }
#[quickcheck(exhaustive)] fn all(x: bool) -> bool { x }
#[quickcheck(test_count=3)] block clocked(x: bool) -> bool { tick!(); x }
#[quickcheck] block ordinary(x: bool) -> bool { x }
block mapped(clk, xs: u8[2]) -> u8[2] { map(xs, |x| x + x) }"#,
        )?;
        let cases: Vec<_> = module
            .tests
            .iter()
            .map(|test| test.quickcheck.as_ref().unwrap().cases)
            .collect();
        assert_eq!(
            cases,
            [
                QuickCheckCases::Counted(NonZeroUsize::new(17).unwrap()),
                QuickCheckCases::Exhaustive,
                QuickCheckCases::Counted(NonZeroUsize::new(3).unwrap()),
                QuickCheckCases::Default,
            ]
        );
        assert!(matches!(module.blocks[0].output, Expr::Map(_)));
        Ok(())
    }

    #[test]
    fn quickcheck_rejects_invalid_or_combined_case_selectors() {
        for arguments in [
            "",
            "test_count",
            "test_count=0",
            "test_count=-1",
            "test_count=9223372036854775808",
            "test_count=0x10",
            "test_count=1+1",
            "test_count=N",
            "test_count=1,",
            "test_count=1, test_count=2",
            "exhaustive, test_count=1",
            "exhaustive=true",
            "trials=10",
        ] {
            let source = format!("#[quickcheck({arguments})] fn p() -> bool {{ true }}");
            assert!(parse_module(&source).is_err(), "{source}");
        }
        assert_eq!(
            parse_module("#[quickcheck(exhaustive)] block p() -> bool { true }").unwrap_err(),
            "1:27: exhaustive QuickCheck requires a function, found 'block'"
        );
    }

    #[test]
    fn quickcheck_requires_a_private_concrete_declaration_with_a_trailing_value() {
        for source in [
            "#[quickcheck] pub fn p(x: bool) -> bool { x }",
            "#[quickcheck] fn p<T>(x: T) -> bool { true }",
            "#[quickcheck] fn p(x: bool) { x }",
            "#[quickcheck] fn p(x: bool) -> bool { x; }",
            "#[quickcheck] fn p() -> bool { reg x: bool; true }",
            "#[quickcheck] fn p() -> bool { if false { tick!(); } true }",
            "#[quickcheck] fn p(x: bool) -> bool { x := true; x }",
            "#[quickcheck] pub block p(x: bool) -> bool { x }",
            "#[quickcheck] block p<T>(x: T) -> bool { true }",
            "#[quickcheck] block p(clk) -> bool { true }",
            "#[quickcheck] block p(x: bool) { x }",
            "#[quickcheck] block p(x: bool) -> () { () }",
            "#[quickcheck] block p() -> bool {}",
            "#[quickcheck] block p() -> bool { tick!(); }",
            "#[quickcheck] block p(x: bool) -> bool { x; }",
            "#[quickcheck] block p() -> bool { true } #[test] fn p() {}",
        ] {
            assert!(parse_module(source).is_err(), "{source}");
        }
        assert_eq!(
            parse_module("#[quickcheck] block p() -> u8 { true }").unwrap_err(),
            "1:28: BX quickcheck blocks must return bool, got u8"
        );
        assert_eq!(
            parse_module("#[quickcheck] fn p() -> u8 { true }").unwrap_err(),
            "1:25: BX quickcheck functions must return bool, got u8"
        );
        assert_eq!(
            parse_module("#[quickcheck] fn p() -> bool {}").unwrap_err(),
            "1:31: BX quickcheck function requires a final bool expression, found '}'"
        );
    }

    #[test]
    fn quickcheck_distinguishes_procedural_control_flow_from_result_expressions()
    -> Result<(), String> {
        let module = parse_module(
            r#"
#[quickcheck] block map(x: bool, xs: bool[2]) -> bool {
    if x { tick!(); } else { assert!(true); }
    for (v, want) in [(x, x)] { assert_eq(v, want); }
    if x { xs[u32:0] } else { x }
}
#[quickcheck] block fold(xs: bool[2]) -> bool {
    for (v, acc) in xs { v || acc }(false)
}
block mapped(clk, xs: u8[2]) -> u8[2] { map(xs, |x| x + x) }
"#,
        )?;
        let test = &module.tests[0];
        assert_eq!(test.quickcheck.as_ref().unwrap().params.len(), 2);
        assert!(matches!(test.statements[0].kind, TestStmtKind::If { .. }));
        assert!(matches!(test.statements[1].kind, TestStmtKind::For { .. }));
        assert!(matches!(
            test.statements[2].kind,
            TestStmtKind::Property(Expr::If { .. })
        ));
        assert!(matches!(
            module.tests[1].statements[0].kind,
            TestStmtKind::Property(Expr::For(_))
        ));
        assert!(matches!(module.blocks[0].output, Expr::Map(_)));
        Ok(())
    }

    #[test]
    fn test_names_do_not_shadow_hardware_builtins() -> Result<(), String> {
        let module = parse_module(
            "#[test] fn map() {} block demo(clk, xs: u8[2]) -> u8[2] { map(xs, |x| x + x) }",
        )?;
        assert!(matches!(module.blocks[0].output, Expr::Map(_)));
        Ok(())
    }

    #[test]
    fn quickcheck_distinguishes_assert_eq_property_calls_from_statements() -> Result<(), String> {
        let module = parse_module(
            r#"
fn assert_eq(a: u8, b: u8) -> bool { a == b }
#[quickcheck] block direct(x: u8) -> bool {
    assert_eq(x, x);
    if true { assert_eq(x, x) }
    assert_eq(x, x)
}
#[quickcheck] block grouped(x: u8) -> bool { (assert_eq(x, x)) }
#[test] block ordinary() { assert_eq(true, true) }
"#,
        )?;
        let direct = &module.tests[0].statements;
        assert!(matches!(direct[0].kind, TestStmtKind::AssertEq { .. }));
        let TestStmtKind::If { then_body, .. } = &direct[1].kind else {
            panic!("expected a procedural branch");
        };
        assert!(matches!(then_body[0].kind, TestStmtKind::AssertEq { .. }));
        assert_eq!(
            direct[2].kind,
            TestStmtKind::Property(Expr::Call {
                name: "assert_eq".into(),
                args: vec![Expr::Name("x".into()), Expr::Name("x".into())],
            })
        );
        assert_eq!(direct[2].kind, module.tests[1].statements[0].kind);
        assert!(matches!(
            module.tests[2].statements[0].kind,
            TestStmtKind::AssertEq { .. }
        ));
        Ok(())
    }

    #[test]
    fn procedural_if_reuses_split_angles_in_its_condition_and_lambda() -> Result<(), String> {
        let module = parse_module(
            r#"
struct Wrap<T: type> { v: T }
#[quickcheck] block property(xs: u8[1], assert_eq: bool) -> bool {
    if zero!<Wrap<u8>>().v == map(xs, |v| zero!<Wrap<u8>>().v + v)[u32:0] {
        tick!();
    }
    assert_eq
}
"#,
        )?;
        assert!(matches!(&module.tests[0].statements[1].kind,
            TestStmtKind::Property(Expr::Name(name)) if name == "assert_eq"));
        Ok(())
    }

    #[test]
    fn counted_for_in_assertions_retains_its_accumulator_and_seed() -> Result<(), String> {
        for kind in ["fn", "block"] {
            let module = parse_module(&format!(
                "#[test] {kind} fold_test() {{ assert_eq(for (i, acc) in u8:1..u8:4 {{ acc + i }}(u8:0), u8:6); }}"
            ))?;
            assert!(matches!(
                &module.tests[0].statements[0].kind,
                TestStmtKind::AssertEq { actual: Expr::For(fold), .. }
                    if fold.accumulator == BindingPattern::Name("acc".into())
                    && matches!(&fold.seed, Expr::Literal { text, .. } if text == "0")
            ));
        }
        Ok(())
    }
}
