// SPDX-License-Identifier: Apache-2.0

//! Collect expression constraints and bind lexical names for constexpr probes.

use super::conditions::TypedConstant;
use super::{BindingInference, InferredLiteral, LiteralSource, Member, StructUse, Term};
use crate::ast::{
    BinaryOp, BindingName, BindingPattern, ConstDef, Expr, ForIterable, ForLoop, ForSyntax,
    Function, LetBinding, MatchPattern, ScopeStatement, Stmt, Type, UnaryOp, WidthSliceType,
};
use crate::check::{CalleeBinding, ModuleBinding};
use crate::infer_literal::{can_forward_literal, decimal_literal, has_common_bit_type};
use crate::typed::bits;
use std::collections::BTreeMap;
use std::ops::Range;
use std::rc::Rc;
use xlsynth_pir::{IrValue, ir_value_utils::ir_bits_to_usize};

/// A fold's unified carry and the literal constraints contributed by its seed.
pub(super) struct CountedResult {
    pub(super) carry: Term,
    pub(super) seed_literals: Range<usize>,
}

/// The source of an unsized literal, shared by direct aliases. A type term
/// alone cannot identify the value: `x` and `!x` can share the same term.
pub(super) struct ProbeLiteral {
    pub(super) site: *const Expr,
    pub(super) text: String,
}

/// One lexical value and the constexpr evidence available at its declaration.
pub(super) struct Local {
    pub(super) ty: Term,
    /// Only unannotated lets in module assertions take per-use context.
    pub(super) independent_uses: bool,
    pub(super) boolean: Option<bool>,
    pub(super) dimension: Option<usize>,
    pub(super) constant: Option<Box<TypedConstant>>,
    pub(super) probe_literal: Option<Rc<ProbeLiteral>>,
}

impl Local {
    /// Preserve a compile-time projection at the type of its corresponding
    /// binding.
    fn from_constant(term: Term, ty: &Type, value: &IrValue) -> Self {
        Self {
            ty: term,
            independent_uses: false,
            boolean: value.to_bool().ok(),
            dimension: value.as_bits().ok().and_then(ir_bits_to_usize),
            constant: Some(Box::new(TypedConstant {
                ty: ty.clone(),
                value: value.clone(),
            })),
            probe_literal: None,
        }
    }
}

/// Entries restored when leaving a lexical expression, loop or match arm.
pub(super) enum Shadow {
    Value(String, Option<Local>),
    Alias(String, Option<Term>),
}

impl BindingInference<'_, '_> {
    fn scoped<T>(&mut self, visit: impl FnOnce(&mut Self) -> T) -> T {
        let start = self.shadows.len();
        let value = visit(self);
        while self.shadows.len() > start {
            match self.shadows.pop().unwrap() {
                Shadow::Value(name, prior) => {
                    if let Some(prior) = prior {
                        self.names.insert(name, prior);
                    } else {
                        self.names.remove(&name);
                    }
                }
                Shadow::Alias(name, prior) => {
                    self.aliases.remove(&name);
                    if let Some(v) = prior {
                        self.aliases.insert(name, v);
                    }
                }
            }
        }
        value
    }

    /// Fold known initializers, but defer interpreting an unsized literal
    /// until a probe reads the binding at its inferred type.
    fn lexical_local(&mut self, ty: Term, initializer: Option<(&Expr, Option<&Type>)>) -> Local {
        let source = initializer.map(|(expr, _)| expr);
        let mut local = Local {
            ty,
            independent_uses: false,
            constant: None,
            probe_literal: None,
            boolean: source.and_then(|e| self.bool_value(e)),
            dimension: source.and_then(|e| self.usize_value(e)),
        };
        if self.uses_scalar_context
            && let Some((expr, annotation)) = initializer
            && let Some(expr) = self.selected_const_if(expr)
        {
            match (expr, annotation) {
                (Expr::Literal { ty: None, text }, None) => {
                    local.probe_literal = Some(Rc::new(ProbeLiteral {
                        site: expr,
                        text: text.clone(),
                    }));
                }
                (Expr::Name(name), None) if let Some(alias) = self.names.get(name) => {
                    local.constant = alias.constant.clone();
                    local.probe_literal = alias.probe_literal.clone();
                }
                _ => local.constant = self.scalar_initializer(ty, expr, annotation).map(Box::new),
            }
        }
        local
    }

    fn bind(&mut self, name: &str, ty: Term, initializer: Option<(&Expr, Option<&Type>)>) {
        let local = self.lexical_local(ty, initializer);
        self.install_local(name, local);
    }

    fn install_local(&mut self, name: &str, local: Local) {
        let previous = self.names.insert(name.to_owned(), local);
        self.shadows.push(Shadow::Value(name.to_owned(), previous));
    }

    pub(super) fn usize_value(&self, expr: &Expr) -> Option<usize> {
        match expr {
            Expr::Literal { text, .. } => {
                let (digits, radix) = crate::parser::radix_digits(text);
                usize::from_str_radix(digits, radix).ok()
            }
            Expr::Name(name) => self.names.get(name).and_then(|v| v.dimension).or_else(|| {
                if self.names.contains_key(name) {
                    return None;
                }
                let IrValue::Bits(bits) = &self.decls.constants.get(name.as_str())?.value else {
                    return None;
                };
                ir_bits_to_usize(bits)
            }),
            _ => None,
        }
    }

    pub(super) fn bool_value(&self, expr: &Expr) -> Option<bool> {
        match expr {
            Expr::Bool(value) => Some(*value),
            Expr::Literal { ty, .. }
                if ty
                    .as_ref()
                    .is_none_or(|ty| crate::typed::bits(ty) == Some((false, 1))) =>
            {
                self.usize_value(expr).filter(|&v| v <= 1).map(|v| v == 1)
            }
            Expr::Name(name) => self.names.get(name).and_then(|v| v.boolean).or_else(|| {
                if self.names.contains_key(name) {
                    return None;
                }
                self.decls
                    .constants
                    .get(name.as_str())?
                    .value
                    .to_bool()
                    .ok()
            }),
            Expr::Unary {
                op: UnaryOp::Not,
                value,
            } => self.bool_value(value).map(|v| !v),
            _ => None,
        }
    }

    fn require(&mut self, value: Term, ty: &Type) {
        let annotation = self.concrete(ty);
        self.same(value, annotation);
    }

    /// Mark a group's literal sites for rewriting only when the element
    /// type is fixed. A minimum alone must not freeze its width.
    fn commit_array_sites(&mut self, first: usize) {
        for mut literal in self.initializer_literals.drain(first..) {
            literal.needs_exact_type = true;
            if self.uses_scalar_context {
                self.probe_literals.insert(literal.site, literal.term);
            }
            self.literals.push(literal);
        }
    }

    /// Count a range before its consumer supplies an element type. Decimal
    /// literals have the same value at every width that can hold them, so
    /// their rewrite sites need not block the initial length probe.
    fn range(&mut self, start: &Expr, limit: &Expr, inclusive: bool) -> (Term, Option<usize>) {
        let first = self.initializer_literals.len();
        let mut operand = |expr: &Expr| match expr {
            Expr::Literal { .. } | Expr::Name(_) => {
                self.expr(expr, self.infer_lets.then_some("range bound"))
            }
            _ => self.initializer(expr, Some("range bound")),
        };
        let lo = operand(start);
        let hi = operand(limit);
        self.same(lo, hi);
        let root = self.root(lo);
        let simple = [lo, hi]
            .iter()
            .all(|term| matches!(self.nodes[term.0].source, LiteralSource::Decimal));
        self.nodes[root.0].range_bound |= !simple;
        let count = self.range_length(start, limit, inclusive);
        let element = if simple {
            self.commit_array_sites(first);
            lo
        } else {
            self.initializer_literals.truncate(first);
            // Expose an independently fixed element type, but never feed a
            // conflicting result annotation back into a bound's constexpr
            // probe.
            match self.nodes[root.0].anchor {
                Some(i) => self.canonical(&self.anchors[i].1.clone()),
                None => self.fresh_bits(),
            }
        };
        (self.array(element, count), count)
    }

    /// Return the whole array type and whether its iteration count is known
    /// to be nonzero when the body is visited.
    fn iterable(&mut self, source: &ForIterable) -> (Term, Option<bool>) {
        match source {
            ForIterable::Array(value) => {
                let arr = self.expr(value, None);
                let root = self.root(arr);
                let nonempty = self.nodes[root.0].shape.array_size().map(|n| n != 0);
                (arr, nonempty)
            }
            ForIterable::Range {
                start,
                limit,
                inclusive,
            } => {
                let (array, count) = self.range(start, limit, *inclusive);
                let count = count.or_else(|| (start == limit).then_some(usize::from(*inclusive)));
                (array, count.map(|n| n != 0))
            }
        }
    }

    /// Preserve decimal sites across array transforms and projections.
    /// Inspect the solved shape, not the surface syntax: a block or an if
    /// can also produce an array. Bit patterns retain their original binding
    /// boundary because changing signedness can change their values.
    fn array_operand(&mut self, value: &Expr, binding: Option<&str>) -> Term {
        if !self.infer_lets {
            return self.expr(value, binding);
        }
        let first = self.initializer_literals.len();
        let outer = self.initializer_needs_result;
        let result = self.expr(value, binding.or(Some("array operand")));
        if binding.is_none() {
            self.initializer_needs_result = outer;
        }
        let root = self.root(result);
        if self.nodes[root.0].shape.is_array()
            && self.initializer_literals[first..]
                .iter()
                .all(|lit| matches!(self.nodes[lit.term.0].source, LiteralSource::Decimal))
        {
            self.commit_array_sites(first);
        } else if binding.is_none() {
            self.initializer_literals.truncate(first);
        }
        result
    }

    /// A map operand has its own inference sites, just as if it had been
    /// extracted into a let. A range already registers its bounds together.
    fn map_input(&mut self, source: &ForIterable) -> Term {
        match source {
            ForIterable::Array(array) => self.array_operand(array, None),
            ForIterable::Range { .. } => self.iterable(source).0,
        }
    }

    /// Map produces one output element per input, even when a later use
    /// supplies the array length.
    pub(super) fn mapped_array(&mut self, input: Term, element: Term) -> Term {
        let root = self.root(input);
        let output = self.array(element, self.nodes[root.0].shape.array_size());
        self.same_width.push((input, output));
        output
    }

    /// Resolve selected fields before installing any names. Explicit updates
    /// take precedence over the folded base, even when an update is runtime.
    fn struct_pattern(
        &mut self,
        fields: &[(String, BindingName)],
        ty: Term,
        source: Option<(&Expr, Option<&Type>)>,
    ) {
        let mut pending = BTreeMap::new();
        for (field, binding) in fields {
            if !binding.is_wildcard() {
                let term = self.member(ty, Member::Field(field.clone()));
                pending.insert(field, (&binding.name, term));
            }
        }
        let mut bindings = Vec::with_capacity(pending.len());
        // When the checker retains constexpr prerequisites, every
        // projection requires the entire initializer to be constant.
        let inherited = if let Some((expr, annotation)) = source
            && !self.decls.needs_constexpr_operands
            && let Some(literal) = expr.struct_literal()
        {
            let mut remaining = crate::check::MAX_TYPE_SIZE;
            for (field, value) in literal.fields {
                if let Some((name, term)) = pending.remove(field) {
                    // A member gives `!0` its width even inside a tuple.
                    let ty = if self.uses_scalar_context {
                        self.known_type(term, &mut remaining)
                    } else {
                        None
                    };
                    bindings.push((name, self.lexical_local(term, Some((value, ty.as_ref())))));
                }
            }
            literal.base.map(|base| (&base.value, annotation))
        } else {
            source
        };
        if !pending.is_empty()
            && self.uses_scalar_context
            && let Some(TypedConstant {
                ty: Type::Named(name),
                value: IrValue::Tuple(values),
            }) = self.lexical_local(ty, inherited).constant.as_deref()
            && let Some(def) = self
                .structs
                .definition(name)
                .ok()
                .or_else(|| self.type_probe.as_ref()?.structs.definition(name).ok())
        {
            for (member, value) in def.fields.iter().zip(values.iter()) {
                if let Some((name, term)) = pending.remove(&member.name) {
                    bindings.push((name, Local::from_constant(term, &member.ty, value)));
                }
            }
        }
        for (name, term) in pending.into_values() {
            self.bind(name, term, None);
        }
        for (name, local) in bindings {
            self.install_local(name, local);
        }
    }

    fn pattern(
        &mut self,
        pattern: &BindingPattern,
        ty: Term,
        source: Option<(&Expr, Option<&Type>)>,
    ) {
        if let BindingPattern::Name(binding) = pattern {
            if !binding.is_wildcard() {
                self.bind(&binding.name, ty, source);
            }
            return;
        }
        if let BindingPattern::Struct { fields, .. } = pattern {
            self.struct_pattern(fields, ty, source);
            return;
        }
        // Resolve every initializer in the enclosing scope before any name in
        // this pattern can shadow an operand of a sibling. A tuple constructor
        // also preserves constant fields alongside runtime fields.
        let constant = source.and_then(|(expr, annotation)| {
            if self.uses_scalar_context
                && (self.decls.needs_constexpr_operands || !matches!(expr, Expr::Tuple(_)))
            {
                self.lexical_local(ty, Some((expr, annotation))).constant
            } else {
                None
            }
        });
        let constant = constant.as_deref().map(|c| (&c.ty, &c.value));
        // When the ordinary checker retains constexpr prerequisites, each
        // projection must preserve the entire tuple initializer's eligibility.
        let source = source.filter(|_| !self.decls.needs_constexpr_operands);
        let mut pending = vec![(pattern, ty, source, constant)];
        let mut bindings = Vec::new();
        while let Some((pattern, ty, source, constant)) = pending.pop() {
            match pattern {
                BindingPattern::Name(binding) if !binding.is_wildcard() => {
                    let local = match constant {
                        Some((value_ty, value)) => Local::from_constant(ty, value_ty, value),
                        None => self.lexical_local(ty, source),
                    };
                    bindings.push((&binding.name, local));
                }
                BindingPattern::Tuple(fields) => {
                    let root = self.root(ty);
                    if self.nodes[root.0].shape.arity().is_none()
                        && !fields.contains(&BindingPattern::Rest)
                    {
                        let members: Vec<_> = fields.iter().map(|_| self.fresh()).collect();
                        let shape = self.tuple(&members);
                        self.same(ty, shape);
                    }
                    let root = self.root(ty);
                    let arity = self.nodes[root.0].shape.arity();
                    let mut rest = false;
                    for (i, field) in fields.iter().enumerate() {
                        if matches!(field, BindingPattern::Rest) {
                            rest = true;
                            continue;
                        }
                        let index = if rest {
                            arity.and_then(|n| n.checked_sub(fields.len() - i))
                        } else {
                            Some(i)
                        };
                        if let Some(index) = index {
                            let field_ty = self.value_member(ty, Member::Tuple(index));
                            let source = source.and_then(|(expr, ty)| {
                                let Expr::Tuple(values) = expr else {
                                    return None;
                                };
                                let annotation = match ty {
                                    Some(Type::Tuple(types)) => types.get(index),
                                    _ => None,
                                };
                                Some((values.get(index)?, annotation))
                            });
                            let constant = Self::tuple_constant_field(constant, index);
                            pending.push((field, field_ty, source, constant));
                        } else {
                            let field_ty = self.fresh();
                            pending.push((field, field_ty, None, None));
                        }
                    }
                }
                _ => { /* Rest and discard patterns do not bind a name. */ }
            }
        }
        for (name, local) in bindings {
            self.install_local(name, local);
        }
    }

    /// Link the seed and step to the element, using its elaborated type when
    /// available.
    pub(super) fn counted_result(
        &mut self,
        fold: &ForLoop,
        seed: &Expr,
        element: Option<Term>,
        binding: Option<&str>,
    ) -> CountedResult {
        let enclosing_bounds = self.bounds.len();
        let element = element.unwrap_or_else(|| {
            let (array, _) = self.iterable(&fold.iterable);
            self.member(array, Member::Element)
        });
        if self.fold_literal_defaults {
            if fold.callback().is_some() {
                self.fold_iterable_literals.extend(
                    self.bounds
                        .drain(enclosing_bounds..)
                        .map(|(term, text, _)| (term, text)),
                );
            } else {
                self.bounds.truncate(enclosing_bounds);
            }
        }
        let start = self.bounds.len();
        let carry = self.expr(seed, binding);
        let seed_literals = start..self.bounds.len();
        self.scoped(|this| {
            if let ForSyntax::Counted(Some((element_ty, carry_ty))) = &fold.syntax {
                this.require(element, element_ty);
                this.require(carry, carry_ty);
            }
            let callback = fold.callback();
            if let Some(ty) = callback.and_then(|c| c.accumulator_type.as_ref()) {
                this.require(carry, ty);
            }
            this.pattern(&fold.accumulator, carry, None);
            if let Some(ty) = callback.and_then(|c| c.element_type.as_ref()) {
                this.require(element, ty);
            }
            this.pattern(&fold.element, element, None);
            if let Some(ty) = callback.and_then(|c| c.result_type.as_ref()) {
                this.require(carry, ty);
            }
            let body = this.expr(&fold.body, binding);
            this.same(carry, body);
        });
        if self.fold_literal_defaults {
            self.bounds.truncate(seed_literals.end);
        }
        CountedResult {
            carry,
            seed_literals,
        }
    }

    /// A literal whose type is already fixed by its initializer has no open
    /// type variable for later uses to refine.
    fn initializer(&mut self, expr: &Expr, name: Option<&str>) -> Term {
        if !self.infer_lets {
            // Visit nested constants without retyping the let in either a
            // selector probe or the final expression.
            return self.expr(expr, None);
        }
        let outer = std::mem::take(&mut self.initializer_literals);
        let outer_factory = std::mem::take(&mut self.initializer_needs_result);
        let outer_origin = self.origin.replace(std::ptr::from_ref(expr));
        let result = self.expr(expr, name);
        self.origin = outer_origin;
        if std::mem::replace(&mut self.initializer_needs_result, outer_factory) {
            self.contextual_calls.push((expr, result));
            self.probe_bindings.insert(expr, result);
        }
        for literal in std::mem::replace(&mut self.initializer_literals, outer) {
            let root = self.root(literal.term);
            if self.nodes[root.0].anchor.is_none() {
                self.initial_classes.insert(literal.term.0, root);
                if self.uses_scalar_context {
                    self.probe_literals.insert(literal.site, literal.term);
                }
                self.literals.push(literal);
            }
        }
        result
    }

    /// Capture the type before any later uses or selector retries can supply
    /// evidence. A written type must resolve independently of the initializer.
    fn constant_binding(&mut self, decl: &ConstDef) {
        let (value, known) = if let Some(ty) = &decl.ty {
            let annotation = self.concrete(ty);
            let known = self.constant_type(annotation);
            let value = self.expr(&decl.value, None);
            self.same(value, annotation);
            (value, known)
        } else {
            let value = self.expr(&decl.value, None);
            (value, self.constant_type(value))
        };
        self.bind(
            &decl.name,
            value,
            Some((&decl.value, known.as_ref().or(decl.ty.as_ref()))),
        );
        let Some(ty) = known else {
            return;
        };
        let site = std::ptr::from_ref(&decl.value);
        if decl.ty.is_none() && self.uses_scalar_context {
            self.probe_bindings.insert(site, value);
        }
        if let Some(declarations) = &mut self.declarations {
            declarations.open_constants.remove(&site);
            if decl.ty.is_none() {
                declarations.bindings.insert(site, ty);
            }
        }
    }

    fn let_binding(&mut self, binding: &LetBinding) {
        let label = match &binding.pattern {
            BindingPattern::Name(local) => local.name.as_str(),
            BindingPattern::Struct { .. } => "struct pattern",
            _ => "tuple pattern",
        };
        let value = self.initializer(&binding.value, binding.ty.is_none().then_some(label));
        if let Some(ty) = &binding.ty {
            self.require(value, ty);
        }
        if let BindingPattern::Struct { ty, .. } = &binding.pattern {
            // The pattern constrains the whole initializer, including
            // earlier bindings used to construct fields that it discards.
            if let Some((name, args)) = ty.struct_application() {
                if let Some(prefix) = self.lexical_struct(name, args, StructUse::Pattern) {
                    self.same(value, prefix);
                }
            } else {
                self.require(value, ty);
            }
        }
        self.pattern(
            &binding.pattern,
            value,
            Some((&binding.value, binding.ty.as_ref())),
        );
        if !self.infer_lets && binding.ty.is_none() {
            binding.pattern.visit_names(&mut |name| {
                if let Some(local) = self.names.get_mut(name) {
                    local.independent_uses = true;
                }
            });
        }
    }

    pub(super) fn statements(&mut self, statements: &[Stmt]) {
        for stmt in statements {
            match stmt {
                Stmt::Let {
                    name: binding,
                    ty,
                    value,
                    ..
                } => {
                    let name = &binding.name;
                    let term = self.initializer(value, ty.is_none().then_some(name));
                    if let Some(ty) = ty {
                        self.require(term, ty);
                    }
                    let mut local = self.lexical_local(term, Some((value, ty.as_ref())));
                    local.independent_uses = !self.infer_lets && ty.is_none();
                    self.install_local(name, local);
                }
                Stmt::LetPattern(binding) => self.let_binding(binding),
                Stmt::Reg { name, ty, reset } => {
                    let term = self.concrete(ty);
                    // The register is already in scope in its reset expression.
                    self.bind(name, term, None);
                    if let Some(reset) = reset {
                        let initial = self.expr(reset, None);
                        self.same(term, initial);
                    }
                }
                Stmt::Wire { name: binding, ty } => {
                    let term = self.concrete(ty);
                    self.bind(&binding.name, term, None);
                }
                Stmt::Write { name, value } | Stmt::DriveWire { name, value } => {
                    let value = self.expr(value, None);
                    if let Some(local) = self.names.get(name) {
                        self.same(value, local.ty);
                    }
                }
                Stmt::If { condition, body } => {
                    let term = self.expr(condition, None);
                    self.require(term, &Type::Bool);
                    self.scoped(|this| this.statements(body));
                }
                Stmt::Assert { predicate, .. } => {
                    let term = self.expr(predicate, None);
                    self.require(term, &Type::Bool);
                }
                Stmt::ConstAssert(assertion) => {
                    let term = self.expr(&assertion.predicate, None);
                    self.require(term, &Type::Bool);
                }
            }
        }
    }

    /// Resolve a qualified constant such as an enum variant or bit type
    /// attribute.
    fn type_member_term(&mut self, name: &str) -> Option<Term> {
        let (prefix, _) = name.rsplit_once("::")?;
        let head = prefix.split("::").next()?;
        let mut remaining = crate::check::MAX_TYPE_SIZE;
        let alias = if let Some(&term) = self.aliases.get(prefix) {
            Some(self.known_type(term, &mut remaining)?)
        } else {
            if self.names.contains_key(head)
                || self.callbacks.contains_key(head)
                || self.types.is_some_and(|types| types.declares(head))
            {
                return None;
            }
            None
        };
        let mut checker = super::BodyChecker::new(
            self.decls,
            self.resolver,
            self.structs,
            crate::check::BodyKind::Function,
        );
        checker.function_position = self.function_position;
        checker.block_position = self.block_position;
        if let Some(ty) = alias {
            checker.locals.insert(
                prefix.to_owned(),
                crate::check::LocalBinding::alias(crate::check::scope::LocalTypeAlias {
                    ty,
                    can_construct: false,
                    constructor: None,
                }),
            );
        }
        let (ty, _) = checker.type_member(name).ok()??;
        Some(self.canonical(&ty))
    }

    /// Dimensions and parametric arguments can be probed after their data
    /// operands. That context cannot prove a nested constant's declaration
    /// type, so require an independent annotation there.
    pub(super) fn parametric_expr(&mut self, expr: &Expr) -> Term {
        let declarations = self.declarations.take();
        let term = self.expr(expr, None);
        self.declarations = declarations;
        term
    }

    /// Each DSLX operand gets its own open leaves. Preserve the known parts
    /// of a tuple or array even when another member is still unsized.
    fn assertion_operand(&mut self, term: Term, depth: usize) -> Term {
        if depth == 0 || self.remaining_constant_types == 0 {
            return self.fresh();
        }
        let root = self.root(term).0;
        if let Some(arity) = self.nodes[root].shape.arity() {
            if arity > self.remaining_constant_types {
                return self.fresh();
            }
            self.remaining_constant_types -= arity;
            let fields = (0..arity)
                .map(|i| {
                    let field = self.member(term, Member::Tuple(i));
                    self.assertion_operand(field, depth - 1)
                })
                .collect::<Vec<_>>();
            self.tuple(&fields)
        } else if self.nodes[root].shape.is_array() {
            self.remaining_constant_types -= 1;
            let size = self.nodes[root].shape.array_size();
            let element = self.member(term, Member::Element);
            let element = self.assertion_operand(element, depth - 1);
            self.array(element, size)
        } else if self.constant_type(term).is_some() {
            term
        } else {
            self.fresh()
        }
    }

    /// Do not reuse the provenance of an operand just because an operation
    /// (e.g. `!x`) returns the same type.
    fn computed_value(&mut self, value: Term) -> Term {
        if matches!(self.nodes[value.0].source, LiteralSource::Other) {
            return value;
        }
        let result = self.fresh();
        self.same(value, result);
        result
    }

    /// A unified tuple's canonical member could come from a different
    /// branch. Only a projection of the original value forwards a literal.
    fn value_member(&mut self, value: Term, member: Member) -> Term {
        if let LiteralSource::Members(fields) = &self.nodes[value.0].source {
            let index = match member {
                Member::Tuple(index) => Some(index),
                Member::Element if fields.len() == 1 => Some(0),
                _ => None,
            };
            if let Some(field) = index.and_then(|i| fields.get(i)) {
                return *field;
            }
        }
        let ty = self.member(value, member);
        self.computed_value(ty)
    }

    /// An operation may share an operand's type without forwarding its value.
    pub(super) fn expr(&mut self, expr: &Expr, binding: Option<&str>) -> Term {
        let result = self.expr_term(expr, binding);
        if can_forward_literal(expr) {
            result
        } else {
            self.computed_value(result)
        }
    }

    /// Visit value operands in source order so a later operand cannot supply
    /// evidence for an earlier declaration. Casts and indexes start fresh
    /// edges.
    fn expr_term(&mut self, expr: &Expr, binding: Option<&str>) -> Term {
        if let Some(literal) = expr.struct_literal() {
            let result = self
                .lexical_struct(literal.name, literal.args, StructUse::Constructor)
                .unwrap_or_else(|| self.concrete(&Type::Named(literal.name.into())));
            for (name, value) in literal.fields {
                let field = self.member(result, Member::Field(name.clone()));
                let term = self.expr(value, binding);
                self.same(field, term);
            }
            if let Some(base) = literal.base {
                let base = self.expr(&base.value, binding);
                self.same(base, result);
            }
            return result;
        }
        match expr {
            Expr::Literal { ty: Some(ty), .. } | Expr::Zero { ty, .. } | Expr::TypeArgument(ty) => {
                self.concrete(ty)
            }
            Expr::Literal { ty: None, text } => {
                let term = self.fresh_bits();
                if decimal_literal(text) {
                    self.nodes[term.0].source = LiteralSource::Decimal;
                }
                self.bounds.push((term, text.clone(), self.origin));
                if let Some(name) = binding {
                    self.initializer_literals.push(InferredLiteral {
                        site: expr,
                        term,
                        binding: name.into(),
                        needs_exact_type: false,
                    });
                }
                term
            }
            Expr::Bool(_) => self.concrete(&Type::Bool),
            Expr::ByteString(bytes) => crate::check::builtin_types::byte_string_type(bytes.len())
                .ok()
                .map(|ty| self.canonical(&ty))
                .unwrap_or_else(|| self.fresh()),
            Expr::Name(name) => {
                if let Some(local) = self.names.get(name) {
                    let term = local.ty;
                    return if local.independent_uses {
                        self.assertion_operand(term, crate::check::MAX_ELABORATION_DEPTH)
                    } else {
                        term
                    };
                }
                if let Some(constant) = self.decls.constants.get(name.as_str()) {
                    self.canonical(&constant.ty)
                } else {
                    self.imported_constant_type(name)
                        .or_else(|| self.type_member_term(name))
                        .unwrap_or_else(|| self.fresh())
                }
            }
            Expr::Scope { statements, result } => self.scoped(|this| {
                for statement in statements {
                    match statement {
                        ScopeStatement::Let(binding) => this.let_binding(binding),
                        ScopeStatement::Const(decl) => this.constant_binding(decl),
                        ScopeStatement::TypeAlias(alias) => {
                            let ty = this.concrete(&alias.ty);
                            let old = this.aliases.insert(alias.name.clone(), ty);
                            this.shadows.push(Shadow::Alias(alias.name.clone(), old));
                        }
                        ScopeStatement::ConstAssert(assertion) => {
                            let term = this.expr(&assertion.predicate, None);
                            this.require(term, &Type::Bool);
                        }
                        ScopeStatement::Assert {
                            actual, expected, ..
                        } => {
                            // An assertion can anchor an implicit seed through
                            // the accumulator. Preserve that result type: the
                            // loop checks its seed before entering the body.
                            this.initializer_needs_result |=
                                binding.is_some() && !this.initializer_literals.is_empty();
                            let actual = this.expr(actual, None);
                            if let Some(expected) = expected {
                                let expected = this.expr(expected, None);
                                this.same(actual, expected);
                            } else {
                                this.require(actual, &Type::Bool);
                            }
                        }
                        ScopeStatement::Expression(expr) => {
                            this.expr(expr, None);
                        }
                    }
                }
                this.expr(result, binding)
            }),
            Expr::Cast { value, ty } => {
                self.expr(value, None);
                self.concrete(ty)
            }
            Expr::Unary { value, .. }
            | Expr::SelectedOperand(value)
            | Expr::SelectedMatchArm(value) => self.expr(value, binding),
            Expr::Binary { op, left, right } => {
                let a = self.expr(
                    left,
                    binding.filter(|_| {
                        has_common_bit_type(*op) || matches!(op, BinaryOp::Shl | BinaryOp::Shr)
                    }),
                );
                let b = self.expr(right, binding.filter(|_| has_common_bit_type(*op)));
                if has_common_bit_type(*op) {
                    self.same(a, b);
                    a
                } else if op.is_comparison() {
                    self.same(a, b);
                    self.concrete(&Type::Bool)
                } else if matches!(op, BinaryOp::Shl | BinaryOp::Shr) {
                    a
                } else if matches!(op, BinaryOp::LogicalAnd | BinaryOp::LogicalOr) {
                    self.require(a, &Type::Bool);
                    self.require(b, &Type::Bool);
                    self.concrete(&Type::Bool)
                } else {
                    let mut remaining = crate::check::MAX_TYPE_SIZE;
                    let left = self.known_type(a, &mut remaining);
                    let right = self.known_type(b, &mut remaining);
                    left.zip(right)
                        .and_then(|(l, r)| crate::check::concat_type(&l, &r).ok())
                        .map(|ty| self.canonical(&ty))
                        .unwrap_or_else(|| self.fresh())
                }
            }
            Expr::Tuple(fields) => {
                let fields = fields
                    .iter()
                    .map(|e| self.array_operand(e, binding))
                    .collect::<Vec<_>>();
                let tuple = self.tuple(&fields);
                if fields
                    .iter()
                    .any(|t| !matches!(self.nodes[t.0].source, LiteralSource::Other))
                {
                    self.nodes[tuple.0].source = LiteralSource::Members(fields.into_boxed_slice());
                }
                tuple
            }
            Expr::Array(fields)
            | Expr::ArrayLiteral {
                members: fields, ..
            } => {
                let element = self.fresh();
                let mut sole_member = None;
                for field in fields {
                    let value = self.expr(field, binding);
                    self.same(element, value);
                    if fields.len() == 1 {
                        sole_member = Some(value);
                    }
                }
                let ellipsis = matches!(
                    expr,
                    Expr::ArrayLiteral {
                        has_ellipsis: true,
                        ..
                    }
                );
                let result = self.array(element, (!ellipsis).then_some(fields.len()));
                if let Some(value) = sole_member {
                    self.nodes[result.0].source = LiteralSource::Members(Box::new([value]));
                }
                if let Expr::ArrayLiteral {
                    annotation: Some(ty),
                    ..
                } = expr
                {
                    self.require(result, ty);
                }
                result
            }
            Expr::Index { value, index } => {
                let arr = self.array_operand(value, binding);
                self.expr(index, None);
                self.value_member(arr, Member::Element)
            }
            Expr::Field { value, name: field } => {
                let tuple = self.expr(value, binding);
                let field = field
                    .name
                    .parse()
                    .map(Member::Tuple)
                    .unwrap_or_else(|_| Member::Field(field.name.clone()));
                self.value_member(tuple, field)
            }
            Expr::MethodCall {
                name: method, args, ..
            } => {
                let terms = args
                    .iter()
                    .map(|arg| self.expr(arg, None))
                    .collect::<Vec<_>>();
                let Some(&receiver) = terms.first() else {
                    return self.fresh();
                };
                let root = self.root(receiver);
                let result = self.fresh();
                if let Some(Type::Named(record)) = self.nodes[root.0].shape.nominal() {
                    let callee = Function::method_name(record, &method.name);
                    self.call(
                        CalleeBinding::Declaration(&callee, ModuleBinding::Function),
                        &[],
                        &terms,
                        Some((expr, args)),
                        result,
                    );
                }
                result
            }
            Expr::Call { name, args, .. }
            | Expr::ParametricCall { name, args, .. }
            | Expr::MapBeforeUse { name, args, .. } => {
                let callee = self.callee_binding(name);
                let params = match expr {
                    Expr::ParametricCall { parametrics, .. } => parametrics.as_slice(),
                    _ => &[],
                };
                let builtin = callee.builtin();
                if params.is_empty() && builtin == Some("map") {
                    let args = match expr {
                        Expr::MapBeforeUse { builtin_args, .. } => {
                            builtin_args.as_deref().unwrap_or(&[])
                        }
                        _ => args,
                    };
                    let [array, Expr::Name(callback)] = args else {
                        return self.fresh();
                    };
                    let array = self.array_operand(array, None);
                    return self.named_map(callback, &[], array);
                }
                let module_binding = binding.filter(|_| callee.signature_name().is_some());
                self.initializer_needs_result |= match builtin {
                    Some("zero!") => binding.is_some(),
                    _ => {
                        module_binding.is_some()
                            && (self.decls.contextual_binding_call(expr)
                                || self
                                    .prior_probe_types
                                    .contains_key(&std::ptr::from_ref(expr)))
                    }
                };
                let generic_binding = module_binding.filter(|_| {
                    self.decls.templates.contains_key(name.as_str())
                        || self.decls.function_templates.contains_key(name.as_str())
                });
                let before = self.initializer_literals.len();
                let terms = if let [array] = args.as_slice()
                    && builtin == Some("array_rev")
                {
                    vec![self.array_operand(array, None)]
                } else {
                    args.iter()
                        .map(|e| self.expr(e, generic_binding))
                        .collect::<Vec<_>>()
                };
                for literal in &mut self.initializer_literals[before..] {
                    literal.needs_exact_type = true;
                }
                let result = self.fresh();
                self.call(callee, params, &terms, Some((expr, args)), result);
                result
            }
            Expr::NamedMap {
                target,
                iterable,
                callback,
                parametrics,
                ..
            } if self.callee_binding(target).builtin() == Some("map") => {
                let array = self.map_input(iterable);
                self.named_map(callback, parametrics, array)
            }
            Expr::If {
                condition,
                then_value,
                else_value,
            } => {
                let condition = self.expr(condition, None);
                self.require(condition, &Type::Bool);
                let then_value = self.expr(then_value, binding);
                let else_value = self.expr(else_value, binding);
                self.same(then_value, else_value);
                then_value
            }
            Expr::ConstIf {
                condition,
                then_value,
                else_value,
            } => {
                let condition_ty = self.expr(condition, None);
                self.require(condition_ty, &Type::Bool);
                match self.condition_value(condition) {
                    Some(true) => self.expr(then_value, binding),
                    Some(false) => self.expr(else_value, binding),
                    None => self.fresh(), /* An unevaluated compile-time arm cannot constrain a
                                           * definition. */
                }
            }
            Expr::ConstMatch { subject, arms } => {
                let subject_type = self.expr(subject, None);
                // The ordinary selector checks every pattern against the
                // subject, including alternatives whose result is never
                // instantiated.
                for pattern in arms.iter().flat_map(|arm| &arm.patterns) {
                    self.scoped(|this| this.match_pattern(pattern, subject_type, None));
                }
                let Some((selected, constant)) = self.selected_arm(subject, arms) else {
                    return self.fresh();
                };
                let arm = &arms[selected];
                self.scoped(|this| {
                    if arm.has_bindings() {
                        this.match_pattern(
                            &arm.patterns[0],
                            subject_type,
                            Some((&constant.ty, &constant.value)),
                        );
                    }
                    this.expr(&arm.value, binding)
                })
            }
            Expr::Match { subject, arms } => {
                let subject = self.expr(subject, None);
                let result = self.fresh();
                for arm in arms {
                    self.scoped(|this| {
                        for pat in &arm.patterns {
                            this.match_pattern(pat, subject, None);
                        }
                        let val = this.expr(&arm.value, binding);
                        this.same(val, result);
                    });
                }
                result
            }
            Expr::Range {
                start,
                limit,
                inclusive,
            } => self.range(start, limit, *inclusive).0,
            Expr::Map(map) => {
                let array = self.map_input(&map.iterable);
                let element = self.member(array, Member::Element);
                let result = self.scoped(|this| {
                    if map.parameter != "_" {
                        this.bind(&map.parameter, element, None);
                    }
                    if let Some(ty) = &map.parameter_type {
                        this.require(element, ty);
                    }
                    let value = this.expr(&map.body, None);
                    if let Some(ty) = &map.result_type {
                        this.require(value, ty);
                    }
                    value
                });
                self.mapped_array(array, result)
            }
            Expr::For(fold) => self.counted_result(fold, &fold.seed, None, binding).carry,
            Expr::UnrollFor(fold) => {
                let (array, nonempty) = self.iterable(&fold.iterable);
                let acc = self.expr(&fold.seed, binding);
                if nonempty != Some(true) {
                    // A structural iteration can constrain an outer binding
                    // only when its body is instantiated.
                    return acc;
                }
                let elem = self.member(array, Member::Element);
                self.scoped(|this| {
                    if let Some((elem_ty, acc_ty)) = &fold.annotation {
                        this.require(elem, elem_ty);
                        this.require(acc, acc_ty);
                    }
                    this.pattern(&fold.element, elem, None);
                    this.pattern(&fold.accumulator, acc, None);
                    this.statements(&fold.body);
                    let body = this.expr(&fold.result, binding);
                    this.same(acc, body);
                });
                acc
            }
            Expr::UnrollMap(map) => {
                let (array, nonempty) = self.iterable(&map.iterable);
                if nonempty != Some(true) {
                    let result = self.fresh();
                    return self.mapped_array(array, result);
                }
                let elem = self.member(array, Member::Element);
                let value = self.scoped(|this| {
                    this.pattern(&map.element, elem, None);
                    this.statements(&map.body);
                    this.expr(&map.result, binding)
                });
                self.mapped_array(array, value)
            }
            Expr::StaticSlice {
                value,
                start,
                limit,
            } => {
                let source = self.expr(value, None);
                let bounds = start.iter().chain(limit).map(Box::as_ref);
                // The scalar checker prepares the bounds, including any
                // arm-local lets. Unifying them here would resize stored
                // constants to a sibling arm's type before evaluation.
                // Negative and omitted endpoints, as well as clamping, depend
                // on the source width. Retry if a later use supplies it.
                let Some((false, width)) = self
                    .probe_type(value.as_ref(), source)
                    .as_ref()
                    .and_then(bits)
                else {
                    return self.fresh_bits();
                };
                match self.with_scalar_checker(bounds, |checker| {
                    checker.static_slice_bounds(width, start.as_deref(), limit.as_deref())
                }) {
                    Some(range) => self.canonical(&Type::unsigned(range.len())),
                    None => self.fresh_bits(),
                }
            }
            Expr::WidthSlice {
                value,
                start,
                width,
            } => {
                self.expr(value, None);
                self.expr(start, None);
                match width {
                    WidthSliceType::Concrete(ty) => self.concrete(ty),
                    WidthSliceType::Bits { signed, bit_count } => {
                        // Slice dimensions have their own operand-width rules.
                        // Visit them for local declarations that need
                        // refinement.
                        for dimension in [signed, bit_count] {
                            if super::rewrite::needs_binding_inference(&[], dimension, |expr| {
                                self.decls.needs_let_inference(expr)
                            })
                            .is_ok_and(|needs| needs.is_some())
                            {
                                self.expr(dimension, None);
                            }
                        }
                        match self.probe_pair(signed, bit_count, |checker, signed, count| {
                            checker.slice_bits_type(signed, count)
                        }) {
                            Some(ty) => self.canonical(&ty),
                            None => self.fresh_bits(),
                        }
                    }
                }
            }
            Expr::TypeBuiltin { name, types, args } => {
                let args = args
                    .iter()
                    .map(|arg| self.expr(arg, None))
                    .collect::<Vec<_>>();
                self.type_builtin_signature(name, types, &args)
            }
            _ => self.fresh(), /* Operations with independently determined signatures remain with
                                * the elaborator. */
        }
    }

    /// The matching type and value of one constexpr tuple projection.
    fn tuple_constant_field<'v>(
        constant: Option<(&'v Type, &'v IrValue)>,
        index: usize,
    ) -> Option<(&'v Type, &'v IrValue)> {
        let (Type::Tuple(types), IrValue::Tuple(values)) = constant? else {
            return None;
        };
        Some((types.get(index)?, values.get(index)?))
    }

    fn match_pattern(
        &mut self,
        pattern: &MatchPattern,
        subject: Term,
        constant: Option<(&Type, &IrValue)>,
    ) {
        match pattern {
            MatchPattern::Binding(name) => {
                if let Some((ty, value)) = constant {
                    self.install_local(name, Local::from_constant(subject, ty, value));
                } else {
                    self.bind(name, subject, None);
                }
            }
            MatchPattern::Literal(expr) => {
                let value = self.expr(expr, None);
                self.same(subject, value);
            }
            MatchPattern::Range { start, end, .. } => {
                for expr in [start, end] {
                    let value = self.expr(expr, None);
                    self.same(subject, value);
                }
            }
            MatchPattern::Tuple(fields) => {
                let root = self.root(subject);
                let arity = self.nodes[root.0].shape.arity();
                let mut rest = false;
                for (i, field) in fields.iter().enumerate() {
                    if matches!(field, MatchPattern::Rest) {
                        rest = true;
                        continue;
                    }
                    let index = if rest {
                        arity.and_then(|n| n.checked_sub(fields.len() - i))
                    } else {
                        Some(i)
                    };
                    if let Some(i) = index {
                        let t = self.member(subject, Member::Tuple(i));
                        let value = Self::tuple_constant_field(constant, i);
                        self.match_pattern(field, t, value);
                    }
                }
            }
            _ => { /* Wildcards and rest markers impose no type constraint. */ }
        }
    }
}
