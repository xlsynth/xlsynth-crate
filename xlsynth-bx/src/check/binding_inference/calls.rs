// SPDX-License-Identifier: Apache-2.0

//! Connect a call's argument and result variables through its declared
//! signature.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use super::conditions::ScalarConstant;
use super::dimensions::BuiltinWidthConstraint;
use super::expressions::Local;
use super::{BindingInference, Member, Term};
use crate::ast::{
    BlockParametricRef, CallbackParam, Expr, FunctionParametricRef, Param, ParametricBinding,
    SourceNode, StructArgumentRef, StructDef, StructLiteralArgs, StructParametricRef, Type,
    align_call_parametrics,
};
use crate::check::{
    BUILTIN_PREFIX, BlockTemplate,
    builtin_calls::BuiltinWidth,
    generic_blocks::Bindings,
    struct_parametrics::{BoundStructArgument, StructArguments},
    value_parametrics::{InferredBindings, dimension_type},
};
use crate::typed::{BoundParametricValue, TypedExpr, TypedExprKind};
use xlsynth_pir::IrValue;
use xlsynth_pir::ir_value_utils::ir_bits_to_usize;

/// Type variables and dimension values belonging to one callee specialization.
#[derive(Default)]
struct CallBindings<'s> {
    types: BTreeMap<&'s str, Term>,
    values: BTreeMap<&'s str, DimensionValue>,
    unavailable: BTreeSet<&'s str>,
    position: Option<usize>,
    zero_binding: String,
}

/// A field type in the scope of its record's actual type and value parameters.
pub(super) struct RecordField<'m> {
    ty: &'m Type,
    bindings: Rc<CallBindings<'m>>,
}

/// Fully bound arguments of a native record whose nominal type may be needed by
/// a factory.
pub(super) struct RecordApplication<'m> {
    declaration: &'m StructDef,
    arguments: Vec<BoundStructArgument>,
}

/// A fully bound imported record, retaining its declaration's DSLX module
/// identity.
pub(super) struct ImportedApplication {
    pub(super) alias: String,
    pub(super) subject: String,
    pub(super) member: String,
    pub(super) values: Vec<BoundParametricValue>,
}

/// The source signature shared by a function or block template.
struct TemplateSignature<'s> {
    block: Option<&'s BlockTemplate<'s>>,
    types: &'s [String],
    values: &'s [ParametricBinding],
    callbacks: &'s [CallbackParam],
    params: &'s [Param],
    result: &'s Type,
}

/// The Boolean or integer evidence available for a signature dimension.
#[derive(Clone)]
struct DimensionValue {
    operand: Option<Rc<BoundParametricValue>>,
    boolean: Option<bool>,
    integer: Option<usize>,
    witness: Term,
}

impl DimensionValue {
    fn with_operand(bound: BoundParametricValue, witness: Term) -> Self {
        Self {
            boolean: bound.value.to_bool().ok(),
            integer: bound.value.as_bits().ok().and_then(ir_bits_to_usize),
            operand: Some(Rc::new(bound)),
            witness,
        }
    }
}

impl<'m> BindingInference<'_, 'm> {
    fn require_bits(&mut self, term: Term, sign: Option<bool>, width: Option<usize>) {
        let root = self.root(term);
        if !self.nodes[root.0].is_bits {
            let scalar = self.fresh_bits();
            self.same(term, scalar);
        }
        self.partial_bits.push((term, sign, width));
    }

    /// A call links its operands within this invocation, across each occurrence
    /// of a template parameter. Separate invocations have separate variables.
    pub(super) fn call(
        &mut self,
        name: &str,
        parametrics: &[Expr],
        args: &[Term],
        sources: Option<(&Expr, &[Expr])>,
        out: Term,
    ) {
        if let Some(&callback) = self.callbacks.get(name) {
            self.fixed_signature(
                callback.params.iter().map(Some),
                Some(&callback.result),
                args,
                out,
            );
            return;
        }
        let decls = self.decls;
        let signature = if let Some(template) = decls.function_templates.get(name) {
            Some(TemplateSignature {
                block: None,
                types: &template.type_params,
                values: &template.value_parametrics,
                callbacks: &template.callback_params,
                params: &template.params,
                result: &template.result,
            })
        } else {
            decls.templates.get(name).map(|template| {
                let block = template.block;
                TemplateSignature {
                    block: Some(template),
                    types: &block.type_params,
                    values: &block.value_parametrics,
                    callbacks: &block.callback_params,
                    params: &block.params,
                    result: &block.result,
                }
            })
        };
        if let Some(TemplateSignature {
            block,
            types,
            values,
            callbacks,
            params,
            result,
        }) = signature
        {
            let mut bindings = CallBindings {
                zero_binding: decls.zero_binding(name),
                position: decls
                    .positions
                    .get(name)
                    .map(|position| position.saturating_sub(1)),
                ..Default::default()
            };
            let formals: Vec<_> = if let Some(template) = block {
                let block = template.block;
                let types = parametrics
                    .iter()
                    .map(|actual| {
                        self.decls.is_type_actual(
                            actual,
                            self.types,
                            self.structs,
                            self.resolver,
                            |name, head| {
                                if self.aliases.contains_key(name) {
                                    Some(true)
                                } else {
                                    self.names.contains_key(head).then_some(false)
                                }
                            },
                        )
                    })
                    .collect::<Vec<_>>();
                block
                    .all_parametric_bindings()
                    .zip(align_call_parametrics(
                        block
                            .all_parametric_bindings()
                            .map(BlockParametricRef::kind),
                        &types,
                    ))
                    .map(|(formal, (_, i))| (formal, i.and_then(|i| parametrics.get(i))))
                    .collect()
            } else {
                crate::ast::explicit_parametric_bindings(values, callbacks)
                    .enumerate()
                    .map(|(i, f)| {
                        let formal = match f {
                            FunctionParametricRef::Value(v) => BlockParametricRef::Value(v),
                            FunctionParametricRef::Callback(c) => BlockParametricRef::Callback(c),
                        };
                        (formal, parametrics.get(i))
                    })
                    .collect()
            };
            let explicit_count = formals
                .iter()
                .filter(|(formal, actual)| {
                    actual.is_some() && !matches!(formal, BlockParametricRef::Type(..))
                })
                .count();
            let mut inferred = InferredBindings::new(values, explicit_count);
            let mut known_types = Bindings::new(types);
            let mut remaining = crate::check::MAX_TYPE_SIZE;
            if !values.is_empty()
                || block.is_some_and(|b| {
                    b.block
                        .type_parametric_declarations
                        .iter()
                        .any(|d| d.default.is_some())
                })
            {
                // Match the expected result first, in the same order as
                // specialization. These types can establish N before a
                // default or another input such as uN[N + 1] needs its value.
                let result_site = sources.map(|(call, _)| std::ptr::from_ref(call));
                let mut pending_result = None;
                let witnesses = std::iter::once((result, out, result_site)).chain(
                    params.iter().zip(args).enumerate().map(|(i, (p, &arg))| {
                        (
                            &p.ty,
                            arg,
                            sources
                                .and_then(|(_, args)| args.get(i))
                                .map(std::ptr::from_ref),
                        )
                    }),
                );
                for (formal, term, site) in witnesses {
                    let needs_value = inferred.needs_witness(formal);
                    let needs_type = known_types.has_unbound_variable(formal);
                    if !(needs_value || needs_type) {
                        continue;
                    }
                    let ty = self.known_type(term, &mut remaining).or_else(|| {
                        let site = site?;
                        if term == out {
                            pending_result = Some(site);
                        } else {
                            self.exact_witness_probes.push((site, term));
                        }
                        self.prior_probe_types.get(&site).cloned()
                    });
                    if let Some(ty) = ty {
                        if needs_value
                            && inferred
                                .infer(formal, &ty, self.structs, self.resolver)
                                .is_ok()
                        {
                            inferred.finish_argument();
                        }
                        if needs_type {
                            // The normal call checker diagnoses incompatible
                            // witnesses.
                            let _ = known_types.infer_source_type(formal, &ty, self.structs, false);
                        }
                    }
                }
                if let Some(site) = pending_result
                    && (self.prior_probe_types.contains_key(&site)
                        || inferred.needs_witness(result)
                        || known_types.has_unbound_variable(result))
                {
                    self.exact_witness_probes.push((site, out));
                }
            }
            if block.is_none() {
                // Functions infer their type parameters separately from the
                // explicitly supplied value and callback arguments.
                for name in types {
                    let term = match known_types.get(name) {
                        Some(ty) => self.canonical(ty),
                        None => self.fresh(),
                    };
                    bindings.types.insert(name, term);
                }
            }
            let mut inferred_values = inferred.values.into_iter();
            for (binding, actual) in formals {
                let actual = actual.map(Expr::parametric_operand);
                match binding {
                    BlockParametricRef::Type(name, declaration) => {
                        let term = match actual {
                            Some(Expr::TypeArgument(ty)) => self.concrete(ty),
                            Some(Expr::Name(actual)) => self.concrete(&Type::Named(actual.clone())),
                            None if let Some((ty, _)) =
                                block.and_then(|b| b.fixed_type_defaults.get(name)) =>
                            {
                                self.canonical(ty)
                            }
                            _ => match (&declaration.default, known_types.get(name)) {
                                (Some(ty), _) => {
                                    // A type default can refer to its own
                                    // formal. An unbound occurrence hides any
                                    // module alias here.
                                    let current = self.fresh();
                                    bindings.types.insert(name, current);
                                    self.formal(ty, &bindings)
                                }
                                (None, Some(ty)) => self.canonical(ty),
                                (None, None) => self.fresh(),
                            },
                        };
                        bindings.types.insert(name, term);
                    }
                    BlockParametricRef::Value(parameter) => {
                        let formal_type = self.formal(&parameter.ty, &bindings);
                        let inferred = inferred_values.next().expect("one slot per value formal");
                        let dimension = if let Some(bound) = inferred {
                            DimensionValue::with_operand(bound, self.fresh())
                        } else if let Some(actual) = actual {
                            let actual_type = self.expr(actual, None);
                            self.same(actual_type, formal_type);
                            self.dimension(Some(actual), formal_type, None)
                        } else {
                            bindings.unavailable.insert(&parameter.name);
                            self.dimension(parameter.default.as_ref(), formal_type, Some(&bindings))
                        };
                        bindings.values.insert(&parameter.name, dimension);
                    }
                    BlockParametricRef::Callback(formal) => {
                        if let Some(Expr::Name(actual)) = actual
                            && let Some(callback) = decls.functions.get(actual.as_str())
                            && !decls.function_templates.contains_key(actual.as_str())
                        {
                            for (required, actual) in formal.params.iter().zip(&callback.params) {
                                let required = self.formal(required, &bindings);
                                let actual = self.canonical(&actual.ty);
                                self.same(required, actual);
                            }
                            let required = self.formal(&formal.result, &bindings);
                            let actual = self.canonical(&callback.result);
                            self.same(required, actual);
                        }
                        bindings.unavailable.insert(&formal.name);
                    }
                }
            }
            for (Param { name, ty }, &arg) in params.iter().zip(args) {
                bindings.unavailable.insert(name);
                let formal = self.formal(ty, &bindings);
                self.same(arg, formal);
            }
            let result = self.formal(result, &bindings);
            self.same(out, result);
        } else if let Some(function) = decls.functions.get(name) {
            self.fixed_signature(
                function.params.iter().map(|p| Some(&p.ty)),
                Some(&function.result),
                args,
                out,
            );
        } else if let Some(block) = decls.blocks.get(name) {
            self.fixed_signature(
                block.params.iter().map(|p| Some(&p.ty)),
                Some(&block.result),
                args,
                out,
            );
        } else if let Ok(Some((subject, member))) = self.resolver.lookup(name) {
            if !parametrics.is_empty()
                && self.resolver.function_has_parametrics(&subject, &member)
                && let Ok(formals) =
                    self.resolver
                        .explicit_parametric_types(&subject, &member, parametrics.len())
            {
                for (actual, formal) in parametrics.iter().zip(&formals) {
                    let value = self.expr(actual, None);
                    let required = self.canonical(formal);
                    self.same(value, required);
                }
            }
            if let Ok(Some(signature)) = self.resolver.fixed_function_signature(&subject, &member) {
                self.fixed_signature(
                    signature.params.iter().map(Option::as_ref),
                    signature.result.as_ref(),
                    args,
                    out,
                );
            }
        } else {
            self.builtin_signature(name.strip_prefix(BUILTIN_PREFIX).unwrap_or(name), args, out);
        }
    }

    fn fixed_signature<'t>(
        &mut self,
        params: impl Iterator<Item = Option<&'t Type>>,
        result: Option<&'t Type>,
        args: &[Term],
        out: Term,
    ) {
        for (ty, term) in params.zip(args.iter().copied()).chain([(result, out)]) {
            if let Some(ty) = ty {
                let formal = self.canonical(ty);
                self.same(term, formal);
            }
        }
    }

    /// Resolve the common unqualified builtin or its preserved library name.
    pub(super) fn visible_map(&self, name: &str) -> bool {
        name == crate::bx_import::BUILTIN_MAP
            || (name == "map"
                && self.unqualified_builtin_map
                && !self.names.contains_key(name)
                && !self.aliases.contains_key(name))
    }

    /// Each mapped element is checked against the same callback signature.
    pub(super) fn named_map(&mut self, callback: &str, parametrics: &[Expr], array: Term) -> Term {
        let result = self.fresh();
        let element = self.member(array, Member::Element);
        let head = callback.split_once("::").map_or(callback, |(name, _)| name);
        if !self.names.contains_key(head) && !self.aliases.contains_key(head) {
            self.call(callback, parametrics, &[element], None, result);
        }
        self.mapped_array(array, result)
    }

    /// Preserve the explicit source and result annotations of typed builtins.
    pub(super) fn type_builtin_signature(
        &mut self,
        name: &str,
        types: &[Type],
        args: &[Term],
    ) -> Term {
        match (name, types, args) {
            ("all_ones!", [ty], []) => self.concrete(ty),
            ("bit_count" | "element_count", [ty], []) => {
                self.concrete(ty);
                self.canonical(&Type::unsigned(32))
            }
            ("decode", [ty], [input]) => {
                self.require_bits(*input, Some(false), None);
                self.concrete(ty)
            }
            ("widening_cast" | "checked_cast", [dest, rest @ ..], [input]) => {
                if let [source] = rest {
                    let source = self.concrete(source);
                    self.same(*input, source);
                }
                self.concrete(dest)
            }
            _ => self.fresh(), // Derived to_bits obtains its width from the concrete receiver.
        }
    }

    /// Each value parameter owns one dimension variable. Forwarding it into a
    /// struct argument retains that variable and any known value.
    fn dimension(
        &mut self,
        expr: Option<&Expr>,
        formal: Term,
        scope: Option<&CallBindings>,
    ) -> DimensionValue {
        let mut remaining = crate::check::MAX_TYPE_SIZE;
        let ty = self.known_type(formal, &mut remaining);
        if let (Some(scope), Some(Expr::Name(name))) = (scope, expr)
            && let Some(value) = scope.values.get(name.as_str())
            && ty
                .as_ref()
                .zip(value.operand.as_deref())
                .is_none_or(|(required, bound)| crate::check::compatible(required, &bound.ty))
        {
            // Preserve a forwarded witness only if its value has the receiving
            // formal's type. Otherwise the ordinary checker must check the
            // argument.
            return value.clone();
        }
        let operand = expr.zip(ty).and_then(|(expr, ty)| {
            let value = if let Some(scope) = scope {
                self.definition_operand(expr, &ty, scope)?
            } else {
                self.scalar_operand(expr, &ty)?
            };
            Some(BoundParametricValue { ty, value })
        });
        let witness = self.fresh();
        if let Some(bound) = operand {
            return DimensionValue::with_operand(bound, witness);
        }
        // A type-generic formal may still await a data argument. A written
        // number already gives a width witness without assuming its final type.
        let number = expr.filter(|expr| matches!(expr, Expr::Bool(_) | Expr::Literal { .. }));
        DimensionValue {
            boolean: number.and_then(|expr| self.bool_value(expr)),
            integer: number.and_then(|expr| self.usize_value(expr)),
            operand: None,
            witness,
        }
    }

    /// Evaluate a declaration's width, sign, or default in the environment of
    /// its preceding constexpr formals. Caller-local names cannot shadow the
    /// module constants or helper functions referenced by the declaration.
    fn definition_operand(
        &mut self,
        expr: &Expr,
        expected: &Type,
        scope: &CallBindings,
    ) -> Option<IrValue> {
        let mut names = BTreeMap::new();
        let mut aliases = BTreeMap::new();
        for name in SourceNode::Expression(expr).free_lookup_names() {
            if let Some(dimension) = scope.values.get(name) {
                let operand = dimension.operand.as_deref()?;
                let ty = self.canonical(&operand.ty);
                names.insert(
                    name.to_owned(),
                    Local {
                        ty,
                        constant: Some(Box::new(ScalarConstant::Known(TypedExpr {
                            ty: operand.ty.clone(),
                            kind: TypedExprKind::Literal(operand.value.clone()),
                        }))),
                        boolean: dimension.boolean,
                        dimension: dimension.integer,
                    },
                );
            } else if let Some(&term) = scope.types.get(name) {
                aliases.insert(name.to_owned(), term);
            } else if scope.unavailable.contains(name) {
                return None;
            }
        }
        let caller_names = std::mem::replace(&mut self.names, names);
        let caller_aliases = std::mem::replace(&mut self.aliases, aliases);
        let caller_types = self.types.take();
        let caller_callbacks = std::mem::take(&mut self.callbacks);
        let caller_position = std::mem::replace(&mut self.function_position, scope.position);
        let caller_zero = std::mem::replace(&mut self.zero_binding, scope.zero_binding.clone());
        let block_position = self.block_position.take();
        let value = self.scalar_operand(expr, expected);
        self.block_position = block_position;
        self.function_position = caller_position;
        self.zero_binding = caller_zero;
        self.callbacks = caller_callbacks;
        self.types = caller_types;
        self.names = caller_names;
        self.aliases = caller_aliases;
        value
    }

    /// Build a constructor or annotated struct in the current lexical scope.
    pub(super) fn lexical_struct(
        &mut self,
        name: &str,
        args: StructLiteralArgs<'_>,
        is_annotation: bool,
    ) -> Option<Term> {
        if self.aliases.contains_key(name) || self.types.is_some_and(|types| types.declares(name)) {
            return None;
        }
        self.applied_struct(name, args, None, is_annotation)
    }

    /// Resolve an imported nominal type once its explicit constexpr arguments
    /// are known.
    fn imported_record(
        &mut self,
        name: &str,
        args: StructLiteralArgs<'_>,
        outer: Option<&CallBindings>,
        is_annotation: bool,
    ) -> Option<Term> {
        let (subject, member) = self.resolver.lookup(name).ok()??;
        let arity = self.resolver.struct_template_arity(&subject, &member)?;
        if args.len() != arity
            && !(is_annotation
                && self
                    .resolver
                    .has_struct_argument_defaults(&subject, &member, args.len()))
        {
            // A sibling or splat may determine omitted constructor arguments at
            // the actual use.
            return None;
        }
        // Optional type probes must never poison the ordinary DSLX import
        // graph.
        let mut formals = self.resolver.isolated_struct_formals();
        let mut values = Vec::with_capacity(args.len());
        for argument in args.iter() {
            let ty = formals
                .struct_parametric_type(&subject, &member, &values)
                .ok()?;
            let formal = self.canonical(&ty);
            let literal;
            let expr = match argument {
                StructArgumentRef::Integer(value) => {
                    literal = Expr::Literal {
                        ty: None,
                        text: value.to_string(),
                    };
                    &literal
                }
                StructArgumentRef::Value(expr) => {
                    if outer.is_none() {
                        let actual = self.expr(expr, None);
                        self.same(actual, formal);
                    }
                    expr
                }
                StructArgumentRef::Type(_) => return None,
            };
            let value = self.dimension(Some(expr), formal, outer).operand?;
            values.push((*value).clone());
        }
        if let Some(ty) = self
            .resolver
            .cached_struct_application(&subject, &member, &values)
        {
            return Some(self.canonical(&ty));
        }
        let record = self.fresh();
        self.imported_applications.insert(
            record.0,
            ImportedApplication {
                alias: format!("$inferred_import_{}", record.0),
                subject,
                member,
                values,
            },
        );
        Some(record)
    }

    fn applied_struct(
        &mut self,
        name: &str,
        args: StructLiteralArgs<'_>,
        outer: Option<&CallBindings>,
        is_annotation: bool,
    ) -> Option<Term> {
        let Some(declaration) = self.structs.template(name) else {
            return self.imported_record(name, args, outer, is_annotation);
        };
        let mut formals = CallBindings {
            zero_binding: self.decls.zero_binding(name),
            position: self
                .decls
                .positions
                .get(name)
                .map(|position| position.saturating_sub(1)),
            ..Default::default()
        };
        let record = self.fresh();
        let mut args = args.iter();
        for (index, parameter) in declaration.parametric_bindings().enumerate() {
            let arg = args.next();
            let argument = match parameter {
                StructParametricRef::Type(name) => {
                    let term = match (arg, outer) {
                        (Some(StructArgumentRef::Type(ty)), Some(scope)) => self.formal(ty, scope),
                        (Some(StructArgumentRef::Type(ty)), None) => self.concrete(ty),
                        _ => self.fresh(),
                    };
                    formals.types.insert(name, term);
                    term
                }
                StructParametricRef::Value(parameter) => {
                    let formal = self.formal(&parameter.ty, &formals);
                    let dimension = match arg {
                        Some(StructArgumentRef::Integer(v)) => self.dimension(
                            Some(&Expr::Literal {
                                ty: None,
                                text: v.to_string(),
                            }),
                            formal,
                            outer,
                        ),
                        Some(StructArgumentRef::Value(expr)) => {
                            if outer.is_none() {
                                let actual = self.expr(expr, None);
                                self.same(actual, formal);
                            }
                            self.dimension(Some(expr), formal, outer)
                        }
                        _ => self.dimension(parameter.default.as_ref(), formal, Some(&formals)),
                    };
                    self.partial_bits.push((
                        dimension.witness,
                        dimension.boolean,
                        dimension.integer,
                    ));
                    let witness = dimension.witness;
                    formals.values.insert(&parameter.name, dimension);
                    witness
                }
            };
            self.nodes[record.0]
                .members
                .insert(Member::RecordArgument(name.into(), index), argument);
        }
        self.record_work = self.record_work.saturating_add(declaration.fields.len());
        if self.record_work <= crate::check::MAX_TYPE_SIZE {
            let mut remaining = crate::check::MAX_TYPE_SIZE;
            let arguments = declaration
                .parametric_bindings()
                .map(|parameter| match parameter {
                    StructParametricRef::Type(name) => self
                        .known_type(formals.types[name], &mut remaining)
                        .map(BoundStructArgument::Type),
                    StructParametricRef::Value(value) => formals.values[value.name.as_str()]
                        .operand
                        .as_deref()
                        .cloned()
                        .map(BoundStructArgument::Value),
                })
                .collect::<Option<Vec<_>>>();
            if let Some(arguments) = arguments {
                self.record_applications.insert(
                    record.0,
                    RecordApplication {
                        declaration,
                        arguments,
                    },
                );
            }
            let bindings = Rc::new(formals);
            let fields = self.record_fields.entry(record.0).or_default();
            for field in &declaration.fields {
                fields.insert(
                    Member::Field(field.name.clone()),
                    vec![RecordField {
                        ty: &field.ty,
                        bindings: Rc::clone(&bindings),
                    }],
                );
            }
        }
        Some(record)
    }

    /// Intern a concrete record on demand using the normal specialization and
    /// layout checks.
    pub(super) fn materialize_record(&mut self, root: usize) -> Option<Type> {
        let application = self.record_applications.remove(&root)?;
        let mut checker = crate::check::BodyChecker::new(
            self.decls,
            self.resolver,
            self.structs,
            crate::check::BodyKind::Function,
        );
        checker.function_registry = self.functions.as_deref_mut();
        let ty = checker
            .specialize_struct(
                application.declaration,
                StructArguments {
                    explicit: &application.arguments,
                    ..Default::default()
                },
                crate::check::MAX_ELABORATION_DEPTH,
            )
            .ok()?;
        self.nodes[root].nominal = Some(ty.clone());
        Some(ty)
    }

    /// Expand the requested field for each declaration that supplied its type.
    /// Nested records acquire constraints as their own fields are observed.
    pub(super) fn constrain_record_field(
        &mut self,
        term: Term,
        declarations: Vec<RecordField<'m>>,
        pending: &mut Vec<(Term, Term)>,
    ) {
        for field in declarations {
            pending.push((term, self.formal(field.ty, &field.bindings)));
        }
    }

    fn formal_size(&mut self, size: &Expr, bindings: &CallBindings) -> Option<usize> {
        if let Expr::Name(name) = size
            && let Some(value) = bindings.values.get(name.as_str())
        {
            return value.integer;
        }
        let value = self.definition_operand(size, &dimension_type(), bindings)?;
        ir_bits_to_usize(value.as_bits().ok()?)
    }

    /// The same integer parametric may occur in a bit width or an array length.
    fn link_size(&mut self, term: Term, size: &Expr, bindings: &CallBindings) {
        if let Expr::Name(name) = size
            && let Some(value) = bindings.values.get(name.as_str())
        {
            self.same_width.push((term, value.witness));
        }
    }

    /// Build the type shape of a formal in the callee's own parametric scope.
    fn formal(&mut self, ty: &Type, bindings: &CallBindings) -> Term {
        if let Some((name, args)) = ty.struct_application() {
            return self
                .applied_struct(name, args, Some(bindings), /* is_annotation= */ true)
                .unwrap_or_else(|| self.fresh());
        }
        match ty {
            Type::Named(name) if bindings.types.contains_key(name.as_str()) => {
                bindings.types[name.as_str()]
            }
            Type::Tuple(fields) => {
                let fields = fields
                    .iter()
                    .map(|ty| self.formal(ty, bindings))
                    .collect::<Vec<_>>();
                self.tuple(&fields)
            }
            Type::Array { element, .. } | Type::ParametricArray { element, .. } => {
                let element = self.formal(element, bindings);
                let array = self.array(element);
                self.nodes[array.0].array_size = match ty {
                    Type::Array { size, .. } => Some(*size),
                    Type::ParametricArray { size, .. } => {
                        self.link_size(array, size, bindings);
                        self.formal_size(size, bindings)
                    }
                    _ => unreachable!(),
                };
                array
            }
            Type::ParametricBits { signed, width } => {
                let sign = match signed.as_ref() {
                    Expr::Bool(value) => Some(*value),
                    Expr::Name(name) if bindings.values.contains_key(name.as_str()) => {
                        bindings.values[name.as_str()].boolean
                    }
                    _ => self
                        .definition_operand(signed, &Type::Bool, bindings)
                        .and_then(|v| v.to_bool().ok()),
                };
                let size = self.formal_size(width, bindings);
                let term = if let (Some(signed), Some(width)) = (sign, size) {
                    self.canonical(&Type::Bits { signed, width })
                } else {
                    // Computed dimensions are checked once all constexpr inputs
                    // are available.
                    self.fresh_bits()
                };
                if sign.is_some() != size.is_some() {
                    self.require_bits(term, sign, size);
                }
                if let Expr::Name(n) = signed.as_ref()
                    && let Some(value) = bindings.values.get(n.as_str())
                {
                    self.same_sign.push((term, value.witness));
                }
                self.link_size(term, width, bindings);
                term
            }
            _ => self.canonical(ty),
        }
    }

    /// Record a builtin's unsigned operand and the width computed from it.
    fn computed_builtin_width(&mut self, input: Term, output: Term, builtin: BuiltinWidth) {
        self.require_bits(input, Some(false), None);
        self.require_bits(output, Some(false), None);
        self.builtin_widths.push(BuiltinWidthConstraint {
            input,
            output,
            builtin,
        });
    }

    /// Retain the type relationships declared by polymorphic builtins.
    fn builtin_signature(&mut self, name: &str, args: &[Term], out: Term) {
        match (name, args) {
            ("array_rev", [value]) | ("signex", [_, value]) => self.same(out, *value),
            ("rev" | "clz" | "ctz" | "ceillog2", [value]) => {
                self.same(out, *value);
                self.require_bits(*value, Some(false), None);
            }
            ("xor_reduce" | "and_reduce" | "or_reduce", [value]) => {
                self.require_bits(*value, Some(false), None);
                let boolean = self.canonical(&Type::Bool);
                self.same(boolean, out);
            }
            ("encode", [value]) => self.computed_builtin_width(*value, out, BuiltinWidth::Encode),
            ("one_hot", [value, priority]) => {
                self.computed_builtin_width(*value, out, BuiltinWidth::OneHot);
                let boolean = self.canonical(&Type::Bool);
                self.same(*priority, boolean);
            }
            ("umulp" | "smulp", [lhs, rhs]) => {
                self.same(*lhs, *rhs);
                self.require_bits(*lhs, Some(name == "smulp"), None);
                let product = self.fresh();
                self.require_bits(product, Some(false), None);
                self.same_width.push((product, *lhs));
                let pair = self.tuple(&[product, product]);
                self.same(out, pair);
            }
            ("bit_slice_update", [value, _, _]) => {
                self.same(out, *value);
                for &arg in args {
                    self.require_bits(arg, Some(false), None);
                }
            }
            ("configured_value_or", [label, default]) => {
                let byte = self.canonical(&Type::unsigned(8));
                let element = self.member(*label, Member::Element);
                self.same(element, byte);
                self.same(out, *default);
            }
            ("gate!", [predicate, value]) => {
                let boolean = self.canonical(&Type::Bool);
                self.same(boolean, *predicate);
                self.same(out, *value);
            }
            ("array_size", [_]) => {
                let width = self.canonical(&Type::unsigned(32));
                self.same(width, out);
            }
            ("update", [array, index, value]) => {
                self.same(out, *array);
                let id = self.root(*index);
                if let Some((element, replacement)) = self.update_edge(id, *array, *value) {
                    self.same(element, replacement);
                }
            }
            ("priority_sel" | "one_hot_sel", [selector, cases, defaults @ ..]) => {
                self.require_bits(*selector, Some(false), None);
                self.same_width.push((*selector, *cases));
                let element = self.member(*cases, Member::Element);
                if let [default] = defaults {
                    self.same(element, *default);
                }
                self.same(out, element);
            }
            ("zip", [a, b]) => {
                self.same_width.extend([(*a, *b), (*a, out)]);
                let a = self.member(*a, Member::Element);
                let b = self.member(*b, Member::Element);
                let pair = self.tuple(&[a, b]);
                let element = self.member(out, Member::Element);
                self.same(element, pair);
            }
            ("array_slice", [array, _, witness]) => {
                let element = self.member(*array, Member::Element);
                let other = self.member(*witness, Member::Element);
                self.same(element, other);
                self.same(out, *witness);
            }
            _ => { /* The remaining result widths are computed or unconstrained by their operands. */
            }
        }
    }
}
