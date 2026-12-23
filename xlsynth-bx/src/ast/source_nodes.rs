// SPDX-License-Identifier: Apache-2.0

//! Traverse source annotations and expressions with optional lexical scope
//! tracking.

use std::collections::{BTreeMap, BTreeSet};

use super::{
    BindingPattern, Expr, ForIterable, ForSyntax, Function, LetBinding, Module, ScopeStatement,
    SourcePosition, Stmt, StructArgument, TestStmt, TestStmtKind, Type, WidthSliceType,
};
use SourceNode::{Annotation, Expression, Iterable, Statement, TestStatement};

/// Nominal types available before elaboration for declaration order and
/// layout dependencies. Leave generic results to the ordinary type checker.
#[derive(Default)]
pub(crate) struct ReceiverTypes<'m> {
    records: BTreeMap<&'m str, &'m str>,
}

impl<'m> ReceiverTypes<'m> {
    pub(crate) fn new(module: &'m Module) -> Self {
        let mut types = Self::default();
        if !module.functions.iter().any(|f| f.receiver_type().is_some()) {
            return types;
        }
        for def in &module.structs {
            if !def.is_parametric() {
                types.records.insert(&def.name, &def.name);
            }
        }
        for alias in &module.type_aliases {
            if let Type::Named(name) = &alias.ty
                && let Some(record) = types.get(name)
            {
                types.records.insert(&alias.name, record);
            }
        }
        for f in &module.functions {
            if f.has_inferred_parametrics() {
                continue;
            }
            let record = match &f.result {
                Type::Named(name) if name == "Self" => f.receiver_type(),
                Type::Named(name) => types.get(name),
                _ => None,
            };
            if let Some(record) = record {
                types.records.insert(&f.name, record);
            }
        }
        for c in &module.constants {
            let record = match &c.ty {
                Some(Type::Named(name)) => types.get(name),
                Some(_) => None,
                None => types.receiver(&c.value, |name| types.get(name)),
            };
            if let Some(record) = record {
                types.records.insert(&c.name, record);
            }
        }
        types
    }

    pub(crate) fn get(&self, name: &str) -> Option<&'m str> {
        self.records.get(name).copied()
    }

    /// Resolve a bounded receiver chain using each method's declared result.
    pub(crate) fn receiver(
        &self,
        mut expr: &Expr,
        lookup: impl Fn(&str) -> Option<&'m str>,
    ) -> Option<&'m str> {
        let mut methods = Vec::new();
        while let Expr::MethodCall { name, args } = expr {
            methods.push(name);
            expr = args.first()?;
        }
        let mut record = match expr {
            Expr::Name(name)
            | Expr::Struct { name, .. }
            | Expr::Call { name, .. }
            | Expr::Zero(Type::Named(name)) => lookup(name),
            Expr::TypeBuiltin { name, types, .. }
                if matches!(name.as_str(), "from_bits" | "all_ones!") =>
            {
                lookup(types.first()?.constructor_head()?)
            }
            _ => None,
        }?;
        for method in methods.into_iter().rev() {
            record = self.get(&Function::method_name(record, method))?;
        }
        Some(record)
    }
}

/// A source node whose children can contain value expressions.
#[derive(Clone, Copy)]
pub(crate) enum SourceNode<'a> {
    Statement(&'a Stmt),
    TestStatement(&'a TestStmt),
    Expression(&'a Expr),
    Iterable(&'a ForIterable),
    Annotation(&'a Type),
}

impl<'a> SourceNode<'a> {
    /// Visit names used as values, annotations or constructors outside their
    /// nested lexical binders. A qualified name depends on its head.
    pub(crate) fn free_names(self) -> impl Iterator<Item = &'a str> {
        self.lookup_names(false)
    }

    /// Include callee and applied-type heads that an earlier formal shadows
    /// when evaluating a block default in declaration scope.
    pub(crate) fn free_lookup_names(self) -> impl Iterator<Item = &'a str> {
        self.lookup_names(true)
    }

    fn lookup_names(self, include_heads: bool) -> impl Iterator<Item = &'a str> {
        let mut nodes = ScopedSourceNodes::default();
        nodes.push(self);
        let mut second = None;
        std::iter::from_fn(move || {
            loop {
                let name = if let Some(name) = second.take() {
                    name
                } else {
                    match nodes.next()? {
                        Annotation(Type::Named(name)) | Expression(Expr::Name(name)) => {
                            name.as_str()
                        }
                        Expression(expr) if let Some(literal) = expr.struct_literal() => {
                            literal.name
                        }
                        Expression(
                            Expr::Call { name, .. }
                            | Expr::ParametricCall { name, .. }
                            | Expr::MapBeforeUse { name, .. },
                        ) if include_heads => name,
                        Expression(Expr::NamedMap {
                            target, callback, ..
                        }) if include_heads => {
                            second = Some(callback.as_str());
                            target
                        }
                        Annotation(ty)
                            if include_heads && let Some((name, _)) = ty.struct_application() =>
                        {
                            name
                        }
                        _ => continue,
                    }
                };
                if !nodes.is_local(name) {
                    return Some(name.split_once("::").map_or(name, |(head, _)| head));
                }
            }
        })
    }

    fn struct_argument(arg: &'a StructArgument) -> Self {
        match arg {
            StructArgument::Type(ty) => Annotation(ty),
            StructArgument::Value(value) => Expression(value),
        }
    }

    /// Queue a node's children for an iterative walk over source expressions.
    pub(crate) fn push_children(self, pending: &mut Vec<Self>) {
        self.queue_children(pending);
    }

    /// Visit each check after its operands, with one lexical ordinal per
    /// enclosing unroll and a final ordinal for the check itself.
    pub(crate) fn test_sites<T>(
        self,
        mut visit: impl FnMut(SourcePosition, &[usize]) -> T,
    ) -> impl Iterator<Item = T> {
        let mut pending = EffectQueue(vec![EffectStep::Visit(self)]);
        let mut path = Vec::new();
        let mut ordinal = 0;
        std::iter::from_fn(move || {
            loop {
                match pending.0.pop()? {
                    EffectStep::Visit(node) => node.queue_children(&mut pending),
                    EffectStep::BeginUnroll => path.push(ordinal),
                    EffectStep::EndUnroll => {
                        path.pop();
                    }
                    EffectStep::Assertion(position) => {
                        path.push(ordinal);
                        let site = visit(position, &path);
                        path.pop();
                        ordinal += 1;
                        return Some(site);
                    }
                }
            }
        })
    }

    fn queue_children(self, pending: &mut impl SourceQueue<'a>) {
        match self {
            TestStatement(stmt) => match &stmt.kind {
                TestStmtKind::Reg { ty, init, .. } => {
                    pending.push(Annotation(ty));
                    pending.extend(init.iter().map(Expression));
                }
                TestStmtKind::Let(binding) => pending.push_let(binding),
                TestStmtKind::Property(expr)
                | TestStmtKind::Assign { value: expr, .. }
                | TestStmtKind::Assert {
                    predicate: expr, ..
                } => pending.push(Expression(expr)),
                TestStmtKind::Tick { reset } => pending.extend(reset.iter().map(Expression)),
                TestStmtKind::AssertEq { actual, expected } => {
                    pending.extend([Expression(actual), Expression(expected)]);
                }
                TestStmtKind::For { iterable, body, .. } => {
                    pending.push(Iterable(iterable));
                    pending.extend(body.iter().map(TestStatement));
                }
                TestStmtKind::If {
                    condition,
                    then_body,
                    else_body,
                } => {
                    pending.push(Expression(condition));
                    pending.extend(then_body.iter().chain(else_body).map(TestStatement));
                }
            },
            Statement(stmt) => match stmt {
                Stmt::ConstAssert(assertion) => pending.push(Expression(&assertion.predicate)),
                Stmt::Assert { predicate, .. } => pending.push(Expression(predicate)),
                Stmt::Reg { name, ty, reset } => {
                    pending.extend(reset.iter().map(Expression));
                    pending.bind_name(name);
                    pending.push(Annotation(ty));
                }
                Stmt::Let {
                    name, value, ty, ..
                } => {
                    pending.bind_name(name);
                    pending.push(Expression(value));
                    pending.extend(ty.iter().map(Annotation));
                }
                Stmt::LetPattern(binding) => pending.push_let(binding),
                Stmt::Wire { name, ty } => {
                    pending.bind_name(name);
                    pending.push(Annotation(ty));
                }
                Stmt::Write { value, .. } | Stmt::DriveWire { value, .. } => {
                    pending.push(Expression(value));
                }
                Stmt::If { condition, body } => {
                    pending.leave_scope();
                    pending.extend(body.iter().rev().map(Statement));
                    pending.push(Expression(condition));
                }
            },
            Iterable(ForIterable::Array(expr)) => pending.push(Expression(expr)),
            Iterable(ForIterable::Range { start, limit, .. }) => {
                pending.extend([limit, start].map(Expression));
            }
            Annotation(ty) => match ty {
                Type::ParametricBits { signed, width } => {
                    pending.extend([signed.as_ref(), width.as_ref()].map(Expression));
                }
                Type::ParametricArray { element, size } => {
                    pending.push(Annotation(element));
                    pending.push(Expression(size));
                }
                Type::ParametricStruct { args, .. } => {
                    pending.extend(args.iter().map(Expression));
                }
                Type::TypeApplied { args, .. } => pending.extend(args.iter().map(Annotation)),
                Type::MixedApplied { args, .. } => {
                    pending.extend(args.iter().map(Self::struct_argument));
                }
                Type::Array { element, .. } => pending.push(Annotation(element)),
                Type::Tuple(fields) => pending.extend(fields.iter().map(Annotation)),
                Type::Bits { .. }
                | Type::Bool
                | Type::Named(_)
                | Type::Enum { .. }
                | Type::Applied { .. } => { /* These types contain no value expressions. */ }
            },
            Expression(expr) => match expr {
                Expr::Range { start, limit, .. } => {
                    pending.extend([limit.as_ref(), start.as_ref()].map(Expression));
                }
                Expr::Array(args)
                | Expr::Tuple(args)
                | Expr::Call { args, .. }
                | Expr::MethodCall { args, .. } => {
                    pending.operands(args.iter().map(Expression));
                }
                Expr::ArrayLiteral {
                    annotation,
                    members,
                    ..
                } => {
                    pending.extend(annotation.iter().map(Annotation));
                    pending.operands(members.iter().map(Expression));
                }
                Expr::MapBeforeUse {
                    args, builtin_args, ..
                } => {
                    pending.operands(
                        args.iter()
                            .chain(builtin_args.iter().flatten())
                            .map(Expression),
                    );
                }
                Expr::ParametricCall {
                    args, parametrics, ..
                } => {
                    pending.operands(args.iter().chain(parametrics).map(Expression));
                }
                Expr::SelectedOperand(value) | Expr::SelectedMatchArm(value) => {
                    pending.push(Expression(value));
                }
                Expr::UnrollFor(fold) => {
                    pending.leave_scope();
                    pending.end_unroll();
                    pending.push(Expression(&fold.result));
                    pending.extend(fold.body.iter().rev().map(Statement));
                    pending.begin_unroll();
                    pending.push_loop_inputs(
                        &fold.element,
                        &fold.accumulator,
                        &fold.annotation,
                        &fold.iterable,
                        &fold.seed,
                    );
                }
                Expr::UnrollMap(map) => {
                    pending.leave_scope();
                    pending.end_unroll();
                    pending.push(Expression(&map.result));
                    pending.extend(map.body.iter().rev().map(Statement));
                    pending.begin_unroll();
                    pending.bind_pattern(&map.element);
                    pending.push(Iterable(&map.iterable));
                }
                Expr::For(fold) => {
                    pending.leave_scope();
                    pending.push(Expression(&fold.body));
                    match &fold.syntax {
                        ForSyntax::Counted(annotation) => pending.push_loop_inputs(
                            &fold.element,
                            &fold.accumulator,
                            annotation,
                            &fold.iterable,
                            &fold.seed,
                        ),
                        ForSyntax::Callback(callback) => {
                            pending.extend(callback.result_type.iter().map(Annotation));
                            pending.bind_pattern(&fold.element);
                            pending.extend(callback.element_type.iter().map(Annotation));
                            pending.bind_pattern(&fold.accumulator);
                            pending.extend(callback.accumulator_type.iter().map(Annotation));
                            pending.push(Expression(&fold.seed));
                            pending.push(Iterable(&fold.iterable));
                        }
                    }
                }
                Expr::Map(map) => {
                    pending.leave_scope();
                    pending.push(Expression(&map.body));
                    pending.extend(map.result_type.iter().map(Annotation));
                    pending.bind_name(&map.parameter);
                    pending.extend(map.parameter_type.iter().map(Annotation));
                    pending.push(Iterable(&map.iterable));
                }
                Expr::NamedMap {
                    iterable,
                    parametrics,
                    ..
                } => {
                    pending.push(Iterable(iterable));
                    pending.extend(parametrics.iter().map(Expression));
                }
                Expr::Scope { statements, result } => {
                    pending.leave_scope();
                    pending.push(Expression(result));
                    for statement in statements.iter().rev() {
                        match statement {
                            ScopeStatement::Let(binding) => pending.push_let(binding),
                            ScopeStatement::Const(def) => {
                                pending.bind_name(&def.name);
                                pending.push(Expression(&def.value));
                                pending.extend(def.ty.iter().map(Annotation));
                            }
                            ScopeStatement::TypeAlias(alias) => {
                                pending.bind_name(&alias.name);
                                pending.push(Annotation(&alias.ty));
                            }
                            ScopeStatement::ConstAssert(assertion) => {
                                pending.push(Expression(&assertion.predicate));
                            }
                            ScopeStatement::TestAssert {
                                position,
                                actual,
                                expected,
                                ..
                            } => {
                                pending.assertion(*position);
                                pending.extend(expected.iter().map(Expression));
                                pending.push(Expression(actual));
                            }
                            ScopeStatement::Expression(expr) => pending.push(Expression(expr)),
                        }
                    }
                }
                Expr::If {
                    condition,
                    then_value,
                    else_value,
                }
                | Expr::ConstIf {
                    condition,
                    then_value,
                    else_value,
                } => {
                    pending.operands([condition.as_ref(), then_value, else_value].map(Expression));
                }
                Expr::Match { subject, arms } | Expr::ConstMatch { subject, arms } => {
                    for arm in arms.iter().rev() {
                        pending.leave_scope();
                        pending.push(Expression(&arm.value));
                        for name in arm.binding_names() {
                            pending.bind_name(name);
                        }
                        pending.extend(
                            arm.patterns
                                .iter()
                                .flat_map(|p| p.literals())
                                .map(Expression),
                        );
                    }
                    pending.push(Expression(subject));
                }
                Expr::Struct { fields, base, .. }
                | Expr::AppliedStruct { fields, base, .. }
                | Expr::ParametricStruct { fields, base, .. }
                | Expr::TypeAppliedStruct { fields, base, .. }
                | Expr::MixedAppliedStruct { fields, base, .. } => {
                    match expr {
                        Expr::ParametricStruct { args, .. } => {
                            pending.operands(args.iter().map(Expression));
                        }
                        Expr::TypeAppliedStruct { args, .. } => {
                            pending.extend(args.iter().map(Annotation));
                        }
                        Expr::MixedAppliedStruct { args, .. } => {
                            pending.extend(args.iter().map(Self::struct_argument));
                        }
                        _ => { /* This constructor has no source arguments to visit. */ }
                    }
                    pending.operands(
                        fields
                            .iter()
                            .map(|(_, value)| Expression(value))
                            .chain(base.as_deref().map(|splat| Expression(&splat.value))),
                    );
                }
                Expr::Field { value, .. } | Expr::Unary { value, .. } => {
                    pending.push(Expression(value));
                }
                Expr::Cast { value, ty } => {
                    pending.push(Expression(value));
                    pending.push(Annotation(ty));
                }
                Expr::TypeBuiltin { types, args, .. } => {
                    pending.extend(types.iter().map(Annotation));
                    pending.operands(args.iter().map(Expression));
                }
                Expr::Index { value, index }
                | Expr::Binary {
                    left: value,
                    right: index,
                    ..
                } => {
                    pending.operands([value.as_ref(), index.as_ref()].map(Expression));
                }
                Expr::WidthSlice {
                    value,
                    start,
                    width,
                } => {
                    pending.operands([value.as_ref(), start.as_ref()].map(Expression));
                    match width {
                        WidthSliceType::Bits { signed, bit_count } => {
                            pending.extend([signed.as_ref(), bit_count.as_ref()].map(Expression));
                        }
                        WidthSliceType::Concrete(ty) => pending.push(Annotation(ty)),
                    }
                }
                Expr::Zero(ty) | Expr::TypeArgument(ty) | Expr::Literal { ty: Some(ty), .. } => {
                    pending.push(Annotation(ty));
                }
                Expr::Name(_)
                | Expr::Bool(_)
                | Expr::ByteString(_)
                | Expr::Literal { ty: None, .. } => { /* Leaf values have no child expressions. */ }
            },
        }
    }
}

/// Traverse a type annotation or expression with its lexical binders in scope.
#[derive(Default)]
pub(crate) struct ScopedSourceNodes<'a> {
    pending: Vec<ScopeStep<'a>>,
    locals: BTreeSet<&'a str>,
    introduced: Vec<&'a str>,
}

/// Actions between source nodes introduce bindings after their initializers
/// and remove them on leaving a nested lexical scope.
enum ScopeStep<'a> {
    Visit(SourceNode<'a>),
    Bind(&'a str),
    BindPattern(&'a BindingPattern),
    Leave(usize),
}

impl<'a> ScopedSourceNodes<'a> {
    pub(crate) fn push(&mut self, node: SourceNode<'a>) {
        SourceQueue::push(self, node);
    }

    pub(crate) fn is_local(&self, name: &str) -> bool {
        self.locals
            .contains(name.split_once("::").map_or(name, |(head, _)| head))
    }

    fn bind(&mut self, name: &'a str) {
        if name != "_" && self.locals.insert(name) {
            self.introduced.push(name);
        }
    }

    /// Return the next node with only its preceding lexical binders visible.
    pub(crate) fn next(&mut self) -> Option<SourceNode<'a>> {
        while let Some(step) = self.pending.pop() {
            match step {
                ScopeStep::Visit(node) => {
                    node.queue_children(self);
                    return Some(node);
                }
                ScopeStep::Bind(name) => self.bind(name),
                ScopeStep::BindPattern(pattern) => {
                    pattern.visit_names(&mut |name| self.bind(name));
                }
                ScopeStep::Leave(start) => {
                    for name in self.introduced.drain(start..) {
                        self.locals.remove(name);
                    }
                }
            }
        }
        None
    }
}

/// Schedule children in stack order. Scope-aware consumers also receive the
/// binding after its initializer and the scope exit after its final child.
trait SourceQueue<'a>: Extend<SourceNode<'a>> {
    fn push(&mut self, node: SourceNode<'a>);

    /// Ordinary walks only need visibility. The effect walk also visits
    /// independent operands left to right, regardless of inference order.
    fn operands(
        &mut self,
        nodes: impl IntoIterator<Item = SourceNode<'a>, IntoIter: DoubleEndedIterator>,
    ) {
        self.extend(nodes);
    }

    // Only an effect walk needs the boundaries between structural copies
    // and the assertion itself after both its operands.
    fn begin_unroll(&mut self) {}
    fn end_unroll(&mut self) {}
    fn assertion(&mut self, _: SourcePosition) {}

    fn push_let(&mut self, binding: &'a LetBinding) {
        self.bind_pattern(&binding.pattern);
        self.push(Expression(&binding.value));
        self.extend(binding.ty.iter().map(Annotation));
        if let BindingPattern::Struct { ty, .. } = &binding.pattern {
            self.push(Annotation(ty));
        }
    }

    /// Visit the iterable and seed in the enclosing scope before binding the
    /// element and accumulator for the loop body.
    fn push_loop_inputs(
        &mut self,
        element: &'a BindingPattern,
        accumulator: &'a BindingPattern,
        annotation: &'a Option<(Type, Type)>,
        iterable: &'a ForIterable,
        seed: &'a Expr,
    ) {
        self.bind_pattern(accumulator);
        self.bind_pattern(element);
        self.push(Expression(seed));
        self.push(Iterable(iterable));
        if let Some((element, accumulator)) = annotation {
            self.extend([accumulator, element].map(Annotation));
        }
    }

    // Syntax-only visitors do not track lexical bindings.
    fn bind_name(&mut self, _: &'a str) {}
    fn bind_pattern(&mut self, _: &'a BindingPattern) {}
    fn leave_scope(&mut self) {}
}

impl<'a> SourceQueue<'a> for Vec<SourceNode<'a>> {
    fn push(&mut self, node: SourceNode<'a>) {
        Vec::push(self, node);
    }
}

impl<'a> Extend<SourceNode<'a>> for ScopedSourceNodes<'a> {
    fn extend<T: IntoIterator<Item = SourceNode<'a>>>(&mut self, nodes: T) {
        self.pending.extend(nodes.into_iter().map(ScopeStep::Visit));
    }
}

impl<'a> SourceQueue<'a> for ScopedSourceNodes<'a> {
    fn push(&mut self, node: SourceNode<'a>) {
        self.pending.push(ScopeStep::Visit(node));
    }

    fn bind_name(&mut self, name: &'a str) {
        self.pending.push(ScopeStep::Bind(name));
    }
    fn bind_pattern(&mut self, pattern: &'a BindingPattern) {
        self.pending.push(ScopeStep::BindPattern(pattern));
    }
    fn leave_scope(&mut self) {
        self.pending.push(ScopeStep::Leave(self.introduced.len()));
    }
}

/// The source walk used when inference needs lexical effect positions.
struct EffectQueue<'a>(Vec<EffectStep<'a>>);

enum EffectStep<'a> {
    Visit(SourceNode<'a>),
    BeginUnroll,
    EndUnroll,
    Assertion(SourcePosition),
}

impl<'a> Extend<SourceNode<'a>> for EffectQueue<'a> {
    fn extend<T: IntoIterator<Item = SourceNode<'a>>>(&mut self, nodes: T) {
        self.0.extend(nodes.into_iter().map(EffectStep::Visit));
    }
}

impl<'a> SourceQueue<'a> for EffectQueue<'a> {
    fn push(&mut self, node: SourceNode<'a>) {
        self.0.push(EffectStep::Visit(node));
    }

    fn begin_unroll(&mut self) {
        self.0.push(EffectStep::BeginUnroll);
    }

    fn end_unroll(&mut self) {
        self.0.push(EffectStep::EndUnroll);
    }

    fn assertion(&mut self, position: SourcePosition) {
        self.0.push(EffectStep::Assertion(position));
    }

    fn operands(
        &mut self,
        nodes: impl IntoIterator<Item = SourceNode<'a>, IntoIter: DoubleEndedIterator>,
    ) {
        self.extend(nodes.into_iter().rev());
    }
}
