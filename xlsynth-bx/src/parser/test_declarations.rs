// SPDX-License-Identifier: Apache-2.0

//! Parse function tests and properties as ordinary BX functions. Only clocked
//! tests need procedural statements for startup, stimulus and clock edges.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use super::{
    Braces, ParsedExpr, ParsedType, Parser, PatternSite, TestFunction, ValueContext,
    ValueScopeKind, is_canonical_decimal, is_identifier,
};
use crate::ast::{
    QuickCheckCases, QuickCheckSignature, TestDecl, TestKind, TestStmt, TestStmtKind, Type,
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

    /// A concrete predicate type must be one unsigned bit. Aliases and
    /// computed widths are resolved when checking the signature.
    pub(super) fn quickcheck_result(&mut self, kind: TestKind) -> Result<ParsedType, String> {
        self.expect("->")?;
        let offset = self.tokens[self.pos].start;
        let result = self.annotation()?;
        if crate::typed::bits(&result.value) != Some((false, 1))
            && !matches!(result.value, Type::Named(_) | Type::ParametricBits { .. })
        {
            return Err(self.error_at(
                offset,
                &format!(
                    "BX quickcheck {kind}s must return bool, got {}",
                    result.value
                ),
            ));
        }
        Ok(result)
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
        if kind == TestKind::Function {
            // Test diagnostics always need statement positions.
            let retain_sources = std::mem::replace(&mut self.retain_sources, true);
            self.test_function = Some(if quickcheck.is_some() {
                TestFunction::QuickCheck
            } else {
                TestFunction::Unit
            });
            let function = self.function(false, None)?;
            self.test_function = None;
            self.retain_sources = retain_sources;
            self.value_context = ValueContext::Block;
            if function.has_inferred_parametrics() || !function.callback_params.is_empty() {
                return Err(
                    self.error_at_position(position, "BX tests cannot have parametric bindings")
                );
            }
            if quickcheck.is_none() && !function.params.is_empty() {
                return Err(self.error_at_position(position, "BX tests take no arguments"));
            }
            if quickcheck.is_none() && function.result != Type::Tuple(Vec::new()) {
                return Err(self.error_at_position(position, "BX tests must return unit"));
            }
            return Ok(TestDecl {
                location: function.location.clone(),
                name: function.name.clone(),
                kind,
                position,
                quickcheck: quickcheck
                    .map(|cases| QuickCheckSignature::for_function(&function, cases)),
                function: Some(Box::new(function)),
                statements: Vec::new(),
                overwritten_literal_types: std::mem::take(&mut self.overwritten_literal_types),
            });
        }
        let name = self.ident()?;
        if self.peek(0) == "<" {
            return Err(self.error("BX tests cannot have parametric bindings"));
        }
        self.expect("(")?;
        let signature = if let Some(cases) = quickcheck {
            let params = self.list(")", Self::local_param)?;
            for param in &params {
                self.bind_local_value(&param.name);
            }
            let result = self.quickcheck_result(kind)?.value;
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
        self.assertion_labels.clear();
        let statements = self.test_body(quickcheck.is_some())?;
        self.value_context = ValueContext::Block;
        self.forward_callables = false;
        self.needs_body_source = false;
        Ok(TestDecl {
            location: self.item_location(),
            kind,
            name,
            position,
            quickcheck: signature,
            function: None,
            statements,
            overwritten_literal_types: std::mem::take(&mut self.overwritten_literal_types),
        })
    }

    /// Parse procedural statements and, at QuickCheck body scope, the final
    /// property in the same lexical scope as the preceding statements.
    fn test_body(&mut self, property_required: bool) -> Result<Vec<TestStmt>, String> {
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
                    _ => Some(self.expr()?),
                };
                if let Some(ParsedExpr { value, .. }) = property {
                    if value.call_site().is_some() && self.eat(";") {
                        body.push(TestStmt {
                            position,
                            kind: TestStmtKind::Call(value),
                        });
                        continue;
                    }
                    self.expect("}")?;
                    body.push(TestStmt {
                        position,
                        kind: TestStmtKind::Property(value),
                    });
                    return Ok(body);
                }
            }
            let kind = self.test_statement()?;
            match kind {
                TestStmtKind::If { .. } | TestStmtKind::For { .. } => {
                    self.eat(";");
                }
                TestStmtKind::Call(_)
                | TestStmtKind::Tick { .. }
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
            return Err(self.error("BX quickcheck block requires a final bool expression"));
        }
        self.expect("}")?;
        Ok(body)
    }

    /// For syntax shared with a test statement, accept the expression grammar
    /// only when it consumes the whole tail of the QuickCheck body.
    pub(super) fn try_trailing_property(&mut self) -> Option<ParsedExpr> {
        let start = self.pos;
        let position_cursor = self.position_cursor;
        // A failed lookahead must not leave duplicate bindings in the source
        // map. Reparse a successful tail only when collecting source locations.
        let locations = self.locations.take();
        let needs_body_source = self.needs_body_source;
        let previous_types = std::mem::take(&mut self.overwritten_literal_types);
        self.saved_angle_tokens = Some(Vec::new());
        let parsed = self.with_name_scope(Self::expr);
        let saved_tokens = self.saved_angle_tokens.take().unwrap();
        self.locations = locations;
        let trailing = parsed.is_ok() && self.peek(0) == "}";
        if trailing && self.locations.is_none() {
            self.overwritten_literal_types.extend(previous_types);
            return parsed.ok();
        }
        self.pos = start;
        self.position_cursor = position_cursor;
        self.needs_body_source = needs_body_source;
        self.overwritten_literal_types = previous_types;
        for (index, token) in saved_tokens {
            self.tokens[index] = token;
        }
        if trailing { self.expr().ok() } else { None }
    }

    /// In tests a standalone assertion takes precedence over a visible
    /// helper. Value positions still permit calls to that helper.
    pub(super) fn starts_function_assertion(&self, kind: ValueScopeKind) -> bool {
        if !matches!(self.peek(0), "assert!" | "assert_eq") || self.peek(1) != "(" {
            return false;
        }
        let visible = self.is_visible_value(self.peek(0));
        if visible && self.test_function.is_none() {
            return false;
        }
        let Some(end) = self.after_delimited(2, "(", ")") else {
            return false;
        };
        match self.peek(end) {
            ";" => true,
            "}" => !visible || kind == ValueScopeKind::StatementBody,
            _ => false,
        }
    }

    pub(super) fn assert_eq_arguments(&mut self) -> Result<(ParsedExpr, ParsedExpr), String> {
        self.expect("(")?;
        let call = self.ordinary_call("assert_eq".to_owned(), /* assertion_label= */ false)?;
        let [actual, expected] = call
            .args
            .try_into()
            .map_err(|_| self.error("assert_eq expects exactly two arguments"))?;
        Ok((actual.expr, expected.expr))
    }

    /// Only a block test or block property can drive a clock.
    pub(super) fn reject_clocked_stimulus(&self) -> Result<(), String> {
        // In a value scope these can also start an ordinary DSLX expression.
        let clocked = match self.peek(0) {
            "reg" => is_identifier(self.peek(1)),
            "tick!" => !self.is_visible_value("tick!"),
            _ => false,
        };
        if clocked || self.peek(1) == ":=" {
            return Err(self.error("clocked stimulus requires a #[test] or #[quickcheck] block"));
        }
        Ok(())
    }

    /// Parse one test action, keeping loop binders and branch lets in their own
    /// scopes.
    fn test_statement(&mut self) -> Result<TestStmtKind, String> {
        if self.eat("reg") {
            let id = self.pos;
            let param = self.param()?;
            let init = if self.eat("=") {
                Some(self.expr()?.value)
            } else {
                None
            };
            self.record_value_binding(id, param.ty.name_token);
            self.bind_local_value(&param.name);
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
            let (predicate, label) = self.assert_arguments(/* hardware= */ false)?;
            return Ok(TestStmtKind::Assert {
                predicate: predicate.value,
                label,
            });
        }
        if self.eat("assert_eq") {
            let (actual, expected) = self.assert_eq_arguments()?;
            return Ok(TestStmtKind::AssertEq {
                actual: actual.value,
                expected: expected.value,
            });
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
                    p.test_body(false)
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
            let then_body = self.nested(|p| p.with_name_scope(|p| p.test_body(false)))?;
            let else_body = if !self.eat("else") {
                Vec::new()
            } else if self.peek(0) == "if" {
                let position = self.position_at(self.tokens[self.pos].start);
                let kind = self.nested(Self::test_statement)?;
                vec![TestStmt { position, kind }]
            } else {
                self.expect("{")?;
                self.nested(|p| p.with_name_scope(|p| p.test_body(false)))?
            };
            return Ok(TestStmtKind::If {
                condition,
                then_body,
                else_body,
            });
        }
        let start = self.pos;
        let call = self.expr()?.value;
        if call.call_site().is_some() {
            return Ok(TestStmtKind::Call(call));
        }
        Err(self.error_at(self.tokens[start].start, "expected a BX test statement"))
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use crate::ast::{
        BindingPattern, Expr, ForIterable, ForSyntax, Param, QuickCheckCases, QuickCheckSignature,
        ScopeStatement, SourcePosition, TestKind, TestStmtKind, Type,
    };
    use crate::{parse_module, parse_module_with_locations};

    #[test]
    fn tests_keep_procedural_order_and_original_locations() -> Result<(), String> {
        let module = parse_module(
            r#"#![require_define_before_use]
fn twice(x: u8) -> u8 { x + x }
#[test] fn pure() -> () {
    assert!(twice(u8:2) == u8:4, "two\x5ftwice")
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
        let function = module.tests[0].function.as_ref().expect("test function");
        assert_eq!(function.result, Type::Tuple(vec![]));
        assert!(matches!(&function.body, Expr::Scope { statements, .. }
            if matches!(&statements[..], [ScopeStatement::Assert { label: Some(label), .. }] if label == "two_twice")));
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
            "#[test] block t() { tick!(true); }",
            "#[test] fn t() {} #[test] block t() {}",
            "#[test] fn t() {} fn t() {}",
        ] {
            assert!(parse_module(source).is_err(), "{source}");
        }
    }

    #[test]
    fn helper_and_test_bodies_share_runtime_assertion_syntax() -> Result<(), String> {
        let body = r#"{
    let x = u8:2;
    assert!(x != 0, "nonzero_input");
    if x == 2 { assert_eq(x, 2) }
    for (a, b) in [(x, x)] { assert_eq(a, b) }
    let y = match x { 0 => { assert!(false, "zero"); x }, _ => x };
    assert_eq(y, x)
}"#;
        let module = parse_module(&format!("fn check() {body}\nfn pure() {{}}"))?;
        let test = parse_module(&format!("#[test] fn check() {body}"))?;
        let function = test.tests[0].function.as_ref().expect("test function");
        assert_eq!(module.functions[0].body, function.body);
        assert!(module.functions[0].source.is_some());
        assert!(module.functions[1].source.is_none());
        for action in ["tick!()", "reg x: u8", "x := u8:0"] {
            assert!(parse_module(&format!("fn check() {{ {action}; }}")).is_err());
        }
        Ok(())
    }

    #[test]
    fn runtime_assertions_require_a_unique_identifier_label() -> Result<(), String> {
        for (declaration, result) in [
            ("fn check()", ""),
            ("#[test] fn check()", ""),
            ("#[test] block check()", ""),
            ("#[quickcheck] fn check() -> bool", "true"),
            ("#[quickcheck] block check() -> bool", "true"),
            ("block check(x: bool) -> bool", "x"),
        ] {
            let source = format!(
                r#"{declaration} {{
    assert!(true, "valid");
    {result}
}}"#
            );
            parse_module(&source)?;
            assert_eq!(
                parse_module(&source.replace(r#", "valid""#, "")).unwrap_err(),
                "2:17: assert! requires a predicate and a label"
            );
            for invalid in ["", "1abc", "two words", "a$b", r#"a\x20b"#] {
                let invalid = source.replace("valid", invalid);
                assert!(parse_module(&invalid).is_err(), "{invalid}");
            }
            let duplicate = source.replace(
                r#"assert!(true, "valid");"#,
                r#"if true { assert!(true, "valid"); }
    if false { assert!(false, "val\x69d"); }"#,
            );
            assert!(parse_module(&duplicate).is_err(), "{duplicate}");
        }
        Ok(())
    }

    #[test]
    fn helper_conditionals_and_seedless_loops_can_end_without_a_semicolon() -> Result<(), String> {
        let module = parse_module(
            r#"fn verify(x: bool) { if x { assert!(false, "disabled"); } }
fn run(x: bool) -> bool { if x { assert!(false, "disabled"); } x }
fn check(xs: u8[3]) { for x in xs { assert!(x != 0, "nonzero"); } }"#,
        )?;
        assert!(matches!(&module.functions[0].body, Expr::If { .. }));
        assert!(
            matches!(&module.functions[1].body, Expr::Scope { statements, result }
            if matches!(&statements[..], [ScopeStatement::Expression(Expr::If { .. })])
                && result.as_ref() == &Expr::Name("x".into()))
        );
        assert!(
            matches!(&module.functions[2].body, Expr::Scope { statements, result }
            if matches!(&statements[..], [ScopeStatement::Expression(Expr::For(fold))]
                if matches!(&fold.seed, Expr::Tuple(fields) if fields.is_empty()))
                && matches!(result.as_ref(), Expr::Tuple(fields) if fields.is_empty()))
        );
        Ok(())
    }

    #[test]
    fn ordinary_functions_keep_calls_to_visible_assertion_names() -> Result<(), String> {
        let module = parse_module(
            r#"fn assert!(x: bool) -> bool { x }
fn assert_eq(x: bool, y: bool) -> bool { x == y }
fn caller(x: bool) -> bool {
    assert!(x);
    assert_eq(x, x);
    if x { assert!(x) } else { assert_eq(x, x) }
}"#,
        )?;
        let Expr::Scope { statements, result } = &module.functions[2].body else {
            panic!("expected a caller scope");
        };
        assert!(matches!(&statements[..], [
            ScopeStatement::Expression(Expr::Call { name: first, .. }),
            ScopeStatement::Expression(Expr::Call { name: second, .. }),
        ] if first == "assert!" && second == "assert_eq"));
        assert!(
            matches!(result.as_ref(), Expr::If { then_value, else_value, .. }
            if matches!(then_value.as_ref(), Expr::Call { .. })
                && matches!(else_value.as_ref(), Expr::Call { .. }))
        );
        Ok(())
    }

    #[test]
    fn trailing_test_assertion_takes_precedence_over_visible_helper() -> Result<(), String> {
        let module = parse_module(
            r#"fn assert_eq(x: u8, y: u8) -> bool { x == y }
#[test] fn t() { assert_eq({ assert_eq(0, 0) }, false) }"#,
        )?;
        let function = module.tests[0].function.as_ref().expect("test function");
        let Expr::Scope { statements, .. } = &function.body else {
            panic!("expected a test assertion");
        };
        assert!(matches!(&statements[..], [ScopeStatement::Assert {
            actual: Expr::Call { name, .. }, expected: Some(Expr::Bool(false)), ..
        }] if name == "assert_eq"));
        Ok(())
    }

    #[test]
    fn table_and_conditional_tails_keep_test_assertions() -> Result<(), String> {
        let module = parse_module(
            r#"fn assert_eq(x: u8, y: u8) {}
#[test] fn t() {
    for x in [u8:1] { assert_eq(x, 2) }
    if true { assert_eq(u8:1, 2) } else { assert_eq(u8:3, 4) }
}"#,
        )?;
        let function = module.tests[0].function.as_ref().expect("test function");
        let Expr::Scope { statements, result } = &function.body else {
            panic!("expected a table and a conditional");
        };
        let ScopeStatement::Expression(Expr::For(table)) = &statements[0] else {
            panic!("expected a table");
        };
        let Expr::If {
            then_value,
            else_value,
            ..
        } = result.as_ref()
        else {
            panic!("expected a conditional");
        };
        for body in [&table.body, then_value.as_ref(), else_value.as_ref()] {
            assert!(matches!(body, Expr::Scope { statements, .. }
                if matches!(&statements[..], [ScopeStatement::Assert { .. }])));
        }
        Ok(())
    }

    #[test]
    fn quickcheck_if_distinguishes_assertion_and_value_tails() -> Result<(), String> {
        let source = r#"fn assert_eq(a: bool, b: bool) -> bool { a == b }
fn assert!(x: bool) -> bool { x }
#[quickcheck] fn prop(x: bool) -> bool {
    if x { let y = !x; assert_eq(y, x) } else { assert!(x, "set") }
    if x { assert_eq(x, x) } else { assert!(!x) }
}"#;
        let located = parse_module_with_locations(source)?;
        assert_eq!(located.value, parse_module(source)?);
        let map = located.locations;
        assert_eq!(
            map.scopes
                .iter()
                .filter(|s| map.word(source, s.name) == "y")
                .count(),
            1
        );
        let function = located.value.tests[0]
            .function
            .as_ref()
            .expect("QuickCheck");
        let Expr::Scope { statements, result } = &function.body else {
            panic!("expected a statement and predicate");
        };
        let [
            ScopeStatement::Expression(Expr::If {
                then_value,
                else_value,
                ..
            }),
        ] = statements.as_slice()
        else {
            panic!("expected an if statement");
        };
        for arm in [then_value, else_value] {
            assert!(matches!(arm.as_ref(), Expr::Scope { statements, .. }
                if matches!(statements.last(), Some(ScopeStatement::Assert { .. }))));
        }
        assert!(
            matches!(result.as_ref(), Expr::If { then_value, else_value, .. }
            if matches!(then_value.as_ref(), Expr::Call { .. })
                && matches!(else_value.as_ref(), Expr::Call { .. }))
        );
        Ok(())
    }

    #[test]
    fn test_loop_bodies_can_start_with_clocked_action_names() -> Result<(), String> {
        parse_module(
            r#"fn tick!(x: bool) -> bool { x }
#[test] fn names() {
    let reg = true;
    assert!(for (_, _) in u8:0..2 { reg }(false), "read_reg");
    assert!(for (_, a) in u8:0..2 { tick!(a) }(true), "tick_value");
}"#,
        )?;
        Ok(())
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
        assert!(test.statements.is_empty());
        let function = test.function.as_ref().expect("QuickCheck function");
        let Expr::Scope { statements, result } = &function.body else {
            panic!("expected a function body");
        };
        assert!(matches!(
            &statements[..],
            [
                ScopeStatement::Let(_),
                ScopeStatement::Expression(Expr::For(_)),
            ]
        ));
        assert!(matches!(result.as_ref(), Expr::If { .. }));
        Ok(())
    }

    #[test]
    fn quickcheck_function_distinguishes_bang_names_from_actions() -> Result<(), String> {
        for name in ["tick!", "assert!"] {
            let module = parse_module(&format!(
                "#[quickcheck] fn p({name}: bool) -> bool {{ {name} }}"
            ))?;
            let function = module.tests[0]
                .function
                .as_ref()
                .expect("QuickCheck function");
            assert_eq!(function.body, Expr::Name(name.into()));
            let module = parse_module(&format!(
                r#"fn {name}(x: bool) -> bool {{ x }}
#[quickcheck] fn p(x: bool) -> bool {{
    assert!(true, "reached");
    {name}(x) || !x
}}"#
            ))?;
            let function = module.tests[0]
                .function
                .as_ref()
                .expect("QuickCheck function");
            let Expr::Scope { statements, result } = &function.body else {
                panic!("expected an assertion and a result");
            };
            assert!(matches!(&statements[..], [ScopeStatement::Assert { .. }]));
            assert!(matches!(result.as_ref(), Expr::Binary { .. }));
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
    if x { tick!(); } else { assert!(true, "unticked"); }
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
    fn test_names_do_not_shadow_builtins() -> Result<(), String> {
        let module = parse_module(
            r#"#[test] fn map() {}
#[test] fn fold() { assert_eq(fold([u8:1], u8:0, |a, x| a + x), 1); }
block demo(clk, xs: u8[2]) -> u8[2] { map(xs, |x| x + x) }"#,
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
#[quickcheck] fn helper(x: u8) -> bool {
    assert_eq(x, x);
    assert_eq(x, x)
}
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
                site: Default::default(),
                name: "assert_eq".into(),
                args: vec![Expr::Name("x".into()), Expr::Name("x".into())],
            })
        );
        assert_eq!(direct[2].kind, module.tests[1].statements[0].kind);
        assert!(matches!(
            module.tests[2].statements[0].kind,
            TestStmtKind::AssertEq { .. }
        ));
        let function = module.tests[3]
            .function
            .as_ref()
            .expect("QuickCheck function");
        let Expr::Scope { statements, result } = &function.body else {
            panic!("expected a function body");
        };
        assert!(matches!(&statements[..], [ScopeStatement::Assert { .. }]));
        assert!(matches!(result.as_ref(), Expr::Call { name, .. } if name == "assert_eq"));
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
    fn assertions_accept_one_optional_trailing_comma() -> Result<(), String> {
        for kind in ["fn", "block"] {
            for (plain, trailing) in [
                ("assert_eq(u8:1, u8:1)", "assert_eq(u8:1, u8:1,)"),
                (r#"assert!(true, "ok")"#, r#"assert!(true, "ok",)"#),
                (r#"assert!(true, ("ok"))"#, r#"assert!(true, ("ok"),)"#),
            ] {
                let plain = parse_module(&format!("#[test] {kind} t() {{ {plain}; }}"))?;
                let trailing = parse_module(&format!("#[test] {kind} t() {{ {trailing}; }}"))?;
                if kind == "fn" {
                    assert_eq!(
                        plain.tests[0].function.as_ref().unwrap().body,
                        trailing.tests[0].function.as_ref().unwrap().body
                    );
                } else {
                    assert_eq!(
                        plain.tests[0].statements[0].kind,
                        trailing.tests[0].statements[0].kind
                    );
                }
            }
            for invalid in [
                "assert_eq(u8:1,)",
                "assert_eq(u8:1, u8:1,,)",
                "assert_eq(u8:1, u8:1, u8:1)",
                "assert!(,)",
                "assert!(true,)",
                r#"assert!(true, "",)"#,
                "assert!(true,,)",
                r#"assert!(true, "ok",,)"#,
                r#"assert!(true, "ok", "extra")"#,
            ] {
                let source = format!("#[test] {kind} t() {{ {invalid}; }}");
                assert!(parse_module(&source).is_err(), "{source}");
            }
        }
        Ok(())
    }

    #[test]
    fn counted_for_in_assertions_retains_its_accumulator_and_seed() -> Result<(), String> {
        for kind in ["fn", "block"] {
            let module = parse_module(&format!(
                "#[test] {kind} fold_test() {{ assert_eq(for (i, acc) in u8:1..u8:4 {{ acc + i }}(u8:0), u8:6); }}"
            ))?;
            let test = &module.tests[0];
            let actual = if let Some(f) = &test.function {
                let Expr::Scope { statements, .. } = &f.body else {
                    panic!("expected function body")
                };
                let ScopeStatement::Assert { actual, .. } = &statements[0] else {
                    panic!("expected assertion")
                };
                actual
            } else {
                let TestStmtKind::AssertEq { actual, .. } = &test.statements[0].kind else {
                    panic!("expected test action")
                };
                actual
            };
            assert!(matches!(actual, Expr::For(fold)
                    if fold.accumulator == BindingPattern::Name("acc".into())
                    && matches!(&fold.seed, Expr::Literal { text, .. } if text == "0")));
        }
        Ok(())
    }

    #[test]
    fn test_folds_and_procedural_table_loops_share_a_prefix() -> Result<(), String> {
        let module = parse_module(
            r#"#[test] fn checks() {
    for (i, a): (u8, u8) in 0..3 {
        assert!(i == a, "carry");
        a + 1
    }(0);
    for (x, y) in [(true, true)] { assert_eq(x, y); }
}"#,
        )?;
        let function = module.tests[0].function.as_ref().expect("test function");
        let Expr::Scope {
            statements: checks,
            result,
        } = &function.body
        else {
            panic!("expected function scope")
        };
        let ScopeStatement::Expression(Expr::For(fold)) = &checks[0] else {
            panic!("expected a discarded fold")
        };
        assert!(matches!(&fold.syntax, ForSyntax::Counted(Some(_))));
        let Expr::Scope { statements, .. } = &fold.body else {
            panic!("expected a value scope")
        };
        assert!(matches!(&statements[..], [ScopeStatement::Assert {
            position: SourcePosition { line: 3, column: 9 },
            expected: None,
            label: Some(label),
            ..
        }] if label == "carry"));
        assert!(matches!(result.as_ref(), Expr::Tuple(fields) if fields.is_empty()));
        assert!(
            matches!(&checks[1], ScopeStatement::Expression(Expr::For(table))
            if matches!(&table.element, BindingPattern::Tuple(fields) if fields.len()==2)
            && matches!(&table.seed, Expr::Tuple(fields) if fields.is_empty()))
        );
        Ok(())
    }

    #[test]
    fn table_and_fold_patterns_each_record_their_bindings_once() -> Result<(), String> {
        let source = r#"#[test] fn checks() {
    for (x, y) in [(true, true)] { assert_eq(x, y); }
    for (i, sum) in [u8:1] { sum + i }(u8:0);
}"#;
        let located = parse_module_with_locations(source)?;
        assert_eq!(located.value, parse_module(source)?);
        let map = located.locations;
        let mut names: Vec<_> = map
            .scopes
            .iter()
            .map(|s| map.word(source, s.name))
            .collect();
        names.sort_unstable();
        assert_eq!(names, ["i", "sum", "x", "y"]);
        Ok(())
    }
}
