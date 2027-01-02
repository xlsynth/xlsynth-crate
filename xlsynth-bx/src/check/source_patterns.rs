// SPDX-License-Identifier: Apache-2.0

//! Check lexical source rules before specialization and folding erase bindings.

use super::{
    CheckFailure, Declarations, MAX_ELABORATION_DEPTH, MAX_TYPE_SIZE, ModuleBinding, require_name,
};
use crate::ast::SourceNode::{Annotation, Expression, Statement, TestStatement};
use crate::ast::{
    BindingPattern, Block, CallParametricRef, Expr, Function, MatchArm, MatchPattern, Module,
    OutputCycles, Param, ParametricBinding, ScopeStatement, ScopedSourceNodes, SourceNode,
    StageAnnotation, Stmt, TestDecl, TestKind, Type,
};
use crate::warnings::BxWarningKind;
use std::collections::HashSet;

/// Check paths that are stored outside the expression and annotation trees.
fn validate_block_paths(block: &Block) -> Result<(), String> {
    for rule in &block.validity {
        for path in [&rule.data, &rule.guard] {
            require_name(&path.root)?;
            for field in &path.fields {
                require_name(field)?;
            }
        }
    }
    let stage = |annotation: &StageAnnotation| match annotation {
        StageAnnotation::Constant(name) => require_name(name),
        StageAnnotation::Literal(_) => Ok(()),
    };
    for (port, annotation) in &block.input_cycles {
        require_name(port)?;
        stage(annotation)?;
    }
    match &block.output_cycles {
        Some(OutputCycles::Uniform(annotation)) => stage(annotation)?,
        Some(OutputCycles::ByPort(ports)) => {
            for (port, annotation) in ports {
                require_name(port)?;
                stage(annotation)?;
            }
        }
        None => { /* No output stages to check. */ }
    }
    Ok(())
}

/// In `S { field: _ }` only the destination may be a discard.
fn validate_pattern_fields(pattern: &BindingPattern) -> Result<(), String> {
    if let BindingPattern::Struct { fields, .. } = pattern {
        for (field, _) in fields {
            require_name(field)?;
        }
    }
    Ok(())
}

/// Check the syntax invariants needed by the checker before linking an AST
/// supplied without the parser. The checker may never specialize a template.
pub(super) fn validate_source_ast(module: &Module) -> Result<(), String> {
    for name in module.overwritten_literal_types.values().flatten() {
        require_name(name)?;
    }
    for block in &module.blocks {
        validate_block_paths(block)?;
    }
    let mut pending = module_nodes(module, false);
    while let Some(node) = pending.pop() {
        match node {
            Statement(
                Stmt::Reg { name, .. } | Stmt::DriveWire { name, .. } | Stmt::Write { name, .. },
            ) => require_name(name)?,
            Statement(Stmt::Let { name, .. } | Stmt::Wire { name, .. }) => {
                require_name(&name.name)?
            }
            Statement(Stmt::LetPattern(binding)) => validate_pattern_fields(&binding.pattern)?,
            Expression(Expr::Scope { statements, .. }) => {
                for statement in statements {
                    match statement {
                        ScopeStatement::Const(def) => require_name(&def.name)?,
                        ScopeStatement::TypeAlias(def) => require_name(&def.name)?,
                        ScopeStatement::Let(binding) => validate_pattern_fields(&binding.pattern)?,
                        _ => { /* Assertions and expressions introduce no names. */ }
                    }
                }
            }
            Expression(Expr::Match { arms, .. } | Expr::ConstMatch { arms, .. }) => {
                validate_match_pattern_size(arms)?;
                validate_tuple_pattern_bindings(arms)?;
            }
            Expression(
                Expr::Name(name)
                | Expr::TypeBuiltin { name, .. }
                | Expr::Call { name, .. }
                | Expr::ParametricCall { name, .. }
                | Expr::MapBeforeUse { name, .. },
            ) => require_name(name)?,
            Expression(Expr::Field { name, .. } | Expr::MethodCall { name, .. }) => {
                require_name(&name.name)?;
            }
            Expression(Expr::NamedMap {
                target, callback, ..
            }) => {
                require_name(target)?;
                require_name(callback)?;
            }
            Expression(Expr::Map(map)) => require_name(&map.target)?,
            Expression(expr) if let Some(literal) = expr.struct_literal() => {
                require_name(literal.name)?;
                for (field, _) in literal.fields {
                    require_name(field)?;
                }
            }
            Annotation(Type::Enum { name, .. }) => require_name(name)?,
            Annotation(ty) if let Some(name) = ty.constructor_head() => require_name(name)?,
            _ => { /* Other references are in child nodes. */ }
        }
        node.push_children(&mut pending);
    }
    Ok(())
}

/// Check rest markers, lexical references and duplicate tuple spellings before
/// preparing the arm-local bindings.
pub(super) fn validate_tuple_pattern_bindings(arms: &[MatchArm]) -> Result<(), String> {
    let mut seen = HashSet::new();
    for arm in arms {
        for pattern in &arm.patterns {
            let mut bindings = HashSet::new();
            let mut contains_literal = false;
            for (depth, node) in pattern.nodes() {
                match node {
                    MatchPattern::Binding(name) => {
                        if arm.patterns.len() != 1 {
                            return Err(format!(
                                "cannot bind '{name}' in a match arm with multiple patterns"
                            ));
                        }
                        if !crate::parser::is_match_binding_name(name) {
                            return Err(format!("invalid match binding '{name}'"));
                        }
                        if !bindings.insert(name) {
                            return Err(format!("duplicate match binding '{name}'"));
                        }
                    }
                    MatchPattern::Tuple(fields) => {
                        if fields
                            .iter()
                            .filter(|f| matches!(f, MatchPattern::Rest))
                            .nth(1)
                            .is_some()
                        {
                            return Err("duplicate rest marker in tuple pattern".into());
                        }
                    }
                    MatchPattern::Rest if depth == 1 => {
                        return Err("rest marker requires a tuple pattern".into());
                    }
                    MatchPattern::Literal(_) | MatchPattern::Range { .. } => {
                        contains_literal = true
                    }
                    MatchPattern::Wildcard | MatchPattern::Rest => { /* No name at this node. */ }
                }
            }
            // Source AST literals omit spelling distinctions such as u8 vs
            // uN[8]. The parser checks exact spellings for tuples that contain
            // literals.
            if !contains_literal && !seen.insert(pattern) {
                return Err(if matches!(pattern, MatchPattern::Wildcard) {
                    "exact-duplicate wildcard match pattern".into()
                } else {
                    "exact-duplicate match pattern".into()
                });
            }
        }
    }
    Ok(())
}

/// Retain helper operands for declarations, assertions, ranges,
/// compile-time match subjects and static slice bounds.
pub(super) fn needs_constexpr_operands(module: &Module, include_tests: bool) -> bool {
    if !module.const_asserts.is_empty() {
        return true;
    }
    let mut pending = module_nodes(module, include_tests);
    while let Some(node) = pending.pop() {
        if matches!(
            node,
            Statement(Stmt::ConstAssert(_))
                | Expression(
                    Expr::Range { .. } | Expr::ConstMatch { .. } | Expr::StaticSlice { .. }
                )
        ) {
            return true;
        }
        if let Expression(Expr::Scope { statements, .. }) = node
            && statements.iter().any(|s| {
                matches!(
                    s,
                    ScopeStatement::ConstAssert(_)
                        | ScopeStatement::Const(_)
                        | ScopeStatement::TypeAlias(_)
                )
            })
        {
            return true;
        }
        node.push_children(&mut pending);
    }
    false
}

/// Functions and blocks can shadow builtins with their callback parameters;
/// other declarations only see the module namespace.
enum Owner<'a> {
    Function(&'a Function),
    Block(&'a Block),
    Test(&'a TestDecl),
    Item(&'static str, &'a str),
}

/// A signature sees only the callbacks already declared to its left.
enum Region<'a> {
    Signature(&'a HashSet<&'a str>),
    Body,
}

/// Check the defining scope once, including unused templates. An allowance
/// at a call site must not change the rules for its callee.
pub(super) fn check_source_allowances(
    module: &Module,
    include_tests: bool,
    decls: &Declarations<'_>,
) -> Result<(), CheckFailure> {
    visit_declarations(module, include_tests, |owner, region, roots| {
        let (kind, name, callbacks) = match owner {
            Owner::Block(b) => ("block", b.name.as_str(), b.callback_params.as_slice()),
            Owner::Function(f) => ("fn", f.name.as_str(), f.callback_params.as_slice()),
            Owner::Test(test) => ("test", test.name.as_str(), [].as_slice()),
            Owner::Item(kind, name) => (kind, name, [].as_slice()),
        };
        let allowances = module.declaration_allowances.get(name);
        let allowed = |rule| {
            matches!(owner, Owner::Block(b) if b.allowed_warnings.contains(&rule))
                || allowances.is_some_and(|a| a.contains(&rule))
        };
        let allow_let = allowed(BxWarningKind::LocalLetAsConst);
        let allow_slices = allowed(BxWarningKind::StaticSlices);
        if allow_let && allow_slices {
            return Ok(());
        }
        let position = decls.positions.get(name).copied();
        let (at, shadowed) = match region {
            Region::Signature(prefix) => (
                position.map(|p| p.saturating_sub(1)),
                prefix.contains("array_size"),
            ),
            Region::Body => {
                let forward = matches!(
                    owner,
                    Owner::Block(_)
                        | Owner::Test(TestDecl {
                            kind: TestKind::Block,
                            ..
                        })
                );
                (
                    if forward { None } else { position },
                    callbacks.iter().any(|c| c.name == "array_size"),
                )
            }
        };
        let builtin = |callee: &str| {
            if shadowed {
                return false;
            }
            match decls.module_binding(callee, at, position) {
                Some(ModuleBinding::Builtin("array_size")) => true,
                Some(ModuleBinding::Function | ModuleBinding::Import { .. }) => false,
                // If a non-callable declaration has this name, diagnose the
                // call itself before considering captures of its operand.
                _ => callee == "array_size",
            }
        };
        let mut nodes = ScopedSourceNodes::default();
        nodes.extend(roots.iter().rev().copied());
        while let Some(node) = nodes.next_with(&|expr| array_size_operand(expr, builtin)) {
            let reason = match node {
                Expression(Expr::StaticSlice { .. }) if !allow_slices => format!(
                    "static slices require #[allow({})]; prefer a width slice such as x[start+:u8]",
                    BxWarningKind::StaticSlices.name()
                ),
                Expression(Expr::Name(binding)) if !allow_let && nodes.is_captured_let(binding) => {
                    format!(
                        "compile-time expression captures let binding '{binding}'; use a const binding or #[allow({})]",
                        BxWarningKind::LocalLetAsConst.name()
                    )
                }
                _ => continue,
            };
            return Err(CheckFailure::declaration(
                name,
                format!("{kind} '{name}': {reason}"),
            ));
        }
        Ok(())
    })
}

/// Only the builtin reads an array's shape without reading the array value.
fn array_size_operand(expr: &Expr, builtin_visible: impl Fn(&str) -> bool) -> Option<&Expr> {
    let (callee, args) = match expr {
        Expr::Call { name, args, .. } => (name, args),
        Expr::ParametricCall {
            name,
            args,
            parametrics,
            ..
        } if parametrics.is_empty() => (name, args),
        _ => return None,
    };
    let [array] = args.as_slice() else {
        return None;
    };
    builtin_visible(callee).then_some(array)
}

/// Source roots for checking an AST, including procedural harnesses when
/// enabled.
fn module_nodes(module: &Module, include_tests: bool) -> Vec<SourceNode<'_>> {
    let mut pending = Vec::new();
    let Ok(()) = visit_declarations(module, include_tests, |_, _, roots| {
        pending.extend_from_slice(roots);
        Ok::<_, std::convert::Infallible>(())
    });
    pending
}

/// Present roots in lexical order so block statements and their output
/// share one scope, but subsequent declarations start fresh.
fn visit_declarations<'a, E>(
    module: &'a Module,
    include_tests: bool,
    mut visit: impl FnMut(Owner<'a>, Region<'_>, &[SourceNode<'a>]) -> Result<(), E>,
) -> Result<(), E> {
    let mut pending = Vec::new();
    for alias in &module.type_aliases {
        visit(
            Owner::Item("type", &alias.name),
            Region::Body,
            &[Annotation(&alias.ty)],
        )?;
    }
    for def in &module.structs {
        pending.extend(def.fields.iter().map(|p| Annotation(&p.ty)));
        pending.extend(parametrics(&def.value_parametrics));
        visit(Owner::Item("struct", &def.name), Region::Body, &pending)?;
        pending.clear();
    }
    for def in &module.enums {
        pending.extend(def.underlying.iter().map(Annotation));
        pending.extend(def.members.iter().map(|m| Expression(&m.value)));
        visit(Owner::Item("enum", &def.name), Region::Body, &pending)?;
        pending.clear();
    }
    for def in &module.constants {
        pending.extend(def.ty.iter().map(Annotation));
        pending.push(Expression(&def.value));
        visit(Owner::Item("const", &def.name), Region::Body, &pending)?;
        pending.clear();
    }
    for (label, assertion) in &module.const_asserts {
        visit(
            Owner::Item("const_assert!", label),
            Region::Body,
            &[Expression(&assertion.predicate)],
        )?;
    }
    let no_callbacks = HashSet::new();
    for f in &module.externs {
        pending.extend(signature(&f.params, &f.result));
        visit(
            Owner::Item("extern fn", &f.name),
            Region::Signature(&no_callbacks),
            &pending,
        )?;
        pending.clear();
    }
    for f in &module.functions {
        visit_signature(
            f.all_parametric_bindings(),
            &f.params,
            &f.result,
            |prefix, roots| visit(Owner::Function(f), Region::Signature(prefix), roots),
        )?;
        visit(Owner::Function(f), Region::Body, &[Expression(&f.body)])?;
    }
    for b in &module.extern_blocks {
        pending.extend(signature(&b.params, &b.result));
        visit(
            Owner::Item("extern block", &b.name),
            Region::Signature(&no_callbacks),
            &pending,
        )?;
        pending.clear();
    }
    if include_tests {
        for test in &module.tests {
            if let Some(q) = &test.quickcheck {
                pending.extend(signature(&q.params, &q.result));
            }
            if let Some(function) = &test.function {
                pending.push(Expression(&function.body));
            }
            pending.extend(test.statements.iter().map(TestStatement));
            visit(Owner::Test(test), Region::Body, &pending)?;
            pending.clear();
        }
    }
    for b in module.blocks.iter().chain(
        module
            .invariants
            .iter()
            .filter(|_| include_tests)
            .map(|i| &i.block),
    ) {
        visit_signature(
            b.all_parametric_bindings(),
            &b.params,
            &b.result,
            |prefix, roots| visit(Owner::Block(b), Region::Signature(prefix), roots),
        )?;
        pending.extend(b.statements.iter().map(Statement));
        pending.push(Expression(&b.output));
        visit(Owner::Block(b), Region::Body, &pending)?;
        pending.clear();
    }
    Ok(())
}

fn signature<'a>(params: &'a [Param], result: &'a Type) -> impl Iterator<Item = SourceNode<'a>> {
    params
        .iter()
        .map(|p| Annotation(&p.ty))
        .chain([Annotation(result)])
}

/// A callback enters scope after its own signature, before later defaults.
fn visit_signature<'a, E>(
    formals: impl Iterator<Item = CallParametricRef<'a>>,
    params: &'a [Param],
    result: &'a Type,
    mut visit: impl FnMut(&HashSet<&'a str>, &[SourceNode<'a>]) -> Result<(), E>,
) -> Result<(), E> {
    let mut prefix = HashSet::new();
    let mut roots = Vec::new();
    for formal in formals {
        match formal {
            CallParametricRef::Type(_, decl) => roots.extend(decl.default.iter().map(Annotation)),
            CallParametricRef::Value(value) => {
                roots.extend(parametrics(std::slice::from_ref(value)))
            }
            CallParametricRef::Callback(callback) => {
                roots.extend(
                    callback
                        .params
                        .iter()
                        .chain([&callback.result])
                        .map(Annotation),
                );
                visit(&prefix, &roots)?;
                roots.clear();
                prefix.insert(callback.name.as_str());
            }
        }
    }
    roots.extend(signature(params, result));
    visit(&prefix, &roots)
}

fn parametrics(formals: &[ParametricBinding]) -> impl Iterator<Item = SourceNode<'_>> {
    formals.iter().flat_map(|p| {
        [Annotation(&p.ty)]
            .into_iter()
            .chain(p.default.iter().map(Expression))
    })
}

/// Bound the depth and total node count across a match's alternatives.
pub(super) fn validate_match_pattern_size(arms: &[MatchArm]) -> Result<(), String> {
    for (index, (depth, _)) in arms
        .iter()
        .flat_map(|arm| &arm.patterns)
        .flat_map(MatchPattern::nodes)
        .enumerate()
    {
        if depth > MAX_ELABORATION_DEPTH || index >= MAX_TYPE_SIZE {
            return Err("match pattern exceeds the elaboration limit".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{needs_constexpr_operands, validate_source_ast, validate_tuple_pattern_bindings};
    use crate::ast::{Expr, MatchArm, MatchPattern, Type};
    use crate::{check_module, parse_module};

    #[test]
    fn rejects_malformed_programmatic_rest_and_match_bindings() {
        for (pattern, diagnostic) in [
            (MatchPattern::Rest, "rest marker requires a tuple pattern"),
            (
                MatchPattern::Tuple(vec![MatchPattern::Rest, MatchPattern::Rest]),
                "duplicate rest marker in tuple pattern",
            ),
            (
                MatchPattern::Tuple(vec![
                    MatchPattern::Binding("v".into()),
                    MatchPattern::Tuple(vec![MatchPattern::Binding("v".into())]),
                ]),
                "duplicate match binding 'v'",
            ),
        ] {
            let arm = MatchArm {
                patterns: vec![pattern],
                value: Expr::Bool(false),
            };
            assert_eq!(
                validate_tuple_pattern_bindings(&[arm]).unwrap_err(),
                diagnostic
            );
        }
    }

    #[test]
    fn checks_const_match_patterns_in_type_defaults() -> Result<(), String> {
        let declaration = r#"
KIND stage<FLAG: bool, T: type = uN[const match FLAG { true => u32:8, false => u32:4 }]>()
    -> bool { true }
"#;
        for kind in ["block", "fn"] {
            let mut module = parse_module(&declaration.replace("KIND", kind))?;
            assert!(needs_constexpr_operands(&module, false));
            validate_source_ast(&module)?;
            let params = if kind == "block" {
                &mut module.blocks[0].type_parametric_declarations
            } else {
                &mut module.functions[0].type_parametric_declarations
            };
            let Some(Type::ParametricBits { width, .. }) = &mut params[0].default else {
                panic!("expected a parametric bit type");
            };
            let Expr::ConstMatch { arms, .. } = width.as_mut() else {
                panic!("expected a constexpr width selected by a match");
            };
            arms[0].patterns[0] = MatchPattern::Rest;
            assert_eq!(
                validate_source_ast(&module),
                Err("rest marker requires a tuple pattern".into())
            );
        }
        Ok(())
    }

    /// Find the pattern inside a tuple that is cloned during scope capture.
    fn scoped_tuple_pattern(body: &mut Expr) -> Option<&mut MatchPattern> {
        let Expr::Call { args, .. } = body else {
            return None;
        };
        let Expr::Scope { result, .. } = args.first_mut()? else {
            return None;
        };
        let Expr::Tuple(fields) = result.as_mut() else {
            return None;
        };
        let (Expr::Match { arms, .. } | Expr::ConstMatch { arms, .. }) = fields.first_mut()? else {
            return None;
        };
        arms.first_mut()?.patterns.first_mut()
    }

    #[test]
    fn rejects_deep_programmatic_match_pattern_before_cloning_its_scope() {
        for (keyword, subject) in [("match", "y"), ("const match", "true")] {
            let source = format!(
                r#"
            fn project(x: (bool,)) -> bool {{ x.0 }}
            fn f(x: bool) -> bool {{
                project({{
                    let y = x;
                    ({keyword} ({subject},) {{ (_,) => y }},)
                }})
            }}
        "#
            );
            let mut module = parse_module(&source).unwrap();
            check_module(&module).unwrap();
            let oversized = (0..16_384).fold(MatchPattern::Wildcard, |field, _| {
                MatchPattern::Tuple(vec![field])
            });
            *scoped_tuple_pattern(&mut module.functions[1].body).unwrap() = oversized;
            let result = check_module(&module);
            // Dismantle the caller-owned malformed pattern without recursive
            // drop.
            let mut pattern = std::mem::replace(
                scoped_tuple_pattern(&mut module.functions[1].body).unwrap(),
                MatchPattern::Wildcard,
            );
            while let MatchPattern::Tuple(mut fields) = pattern {
                pattern = fields.pop().unwrap();
            }
            assert_eq!(
                result.unwrap_err(),
                "match pattern exceeds the elaboration limit"
            );
        }
    }
}
