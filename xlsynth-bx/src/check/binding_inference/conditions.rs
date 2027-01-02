// SPDX-License-Identifier: Apache-2.0

//! Evaluate constexpr probes using lexical constants and inferred operand
//! types.

use std::borrow::Cow;
use std::collections::BTreeMap;

use super::super::{
    BodyChecker, BodyKind, MAX_TYPE_SIZE, ModuleBinding, generic_blocks::Bindings,
    scope::LocalTypeAlias, value_parametrics::dimension_type,
};
use super::{
    BindingInference, Declarations, InferenceBinding, Refinements, Term,
    calls::{DeferredApplications, ImportedTypeLookup, RecordApplication, resolve_nominal_leaves},
    rewrite,
};
use crate::ast::{Expr, MatchArm, MatchPattern, ScopedSourceNodes, SourceNode, Type};
use crate::check::{FunctionSpecializations, ImportResolver, StructTable};
use crate::constexpr::ConstantUse;
use crate::infer_literal::minimum_type;
use crate::typed::{TypedExpr, TypedExprKind};
use xlsynth_pir::IrValue;
use xlsynth_pir::ir_value_utils::ir_bits_to_usize;

/// A folded value and the concrete BX type used to interpret it.
#[derive(Clone)]
pub(super) struct TypedConstant {
    pub(super) ty: Type,
    pub(super) value: IrValue,
}

/// Independent specialization and import registries for a type dimension
/// that requires checking a new native helper or reflecting an imported type.
pub(super) struct TypeProbe<'m> {
    functions: FunctionSpecializations<'m>,
    pub(super) structs: StructTable<'m>,
    pub(super) resolver: ImportResolver,
    /// Concrete nominal applications interned by this probe's checker.
    nominals: BTreeMap<String, Type>,
}

impl Drop for TypeProbe<'_> {
    fn drop(&mut self) {
        self.resolver.recycle_inference();
    }
}

impl<'m> TypeProbe<'m> {
    /// Keep BX records materialized since this probe's creation available to
    /// mixed operands.
    pub(super) fn include_live_record(
        &mut self,
        decls: &Declarations<'m>,
        application: &RecordApplication<'m>,
        ty: &Type,
    ) -> Result<(), String> {
        if let Type::Named(name) = ty
            && self.structs.indices.contains_key(name)
        {
            return Ok(());
        }
        let mut checker = BodyChecker::new(
            decls,
            &mut self.resolver,
            &mut self.structs,
            BodyKind::Function,
        );
        checker.function_registry = Some(&mut self.functions);
        decls
            .with_private_inference(|| application.resolve_in(&mut checker))
            .map(|_| ())
    }

    /// Share a private native resolver and specialization registry for this
    /// inference pass.
    fn get_or_insert<'p>(
        slot: &'p mut Option<Box<Self>>,
        functions: Option<&FunctionSpecializations<'m>>,
        resolver: &ImportResolver,
        structs: &StructTable<'m>,
    ) -> Option<&'p mut Self> {
        let functions = functions?;
        Some(slot.get_or_insert_with(|| {
            let mut structs = structs.clone();
            // Each resolver registers imported layouts in its own order.
            structs.imported_count = 0;
            structs.imported_enum_count = 0;
            Box::new(Self {
                functions: functions.for_inference_probe(),
                resolver: resolver.for_inference_probe(),
                structs,
                nominals: BTreeMap::new(),
            })
        }))
    }
}

impl<'m> BindingInference<'_, 'm> {
    pub(super) fn shadows_module(&self, name: &str) -> bool {
        let head = name.split_once("::").map_or(name, |(head, _)| head);
        self.bindings.contains_key(head)
    }

    /// Record the type used to interpret a lexical integer in this constexpr
    /// probe. The end-of-body solver can request a retry with later evidence.
    pub(super) fn probe_type(&mut self, site: *const Expr, term: Term) -> Option<Type> {
        let root = self.root(term);
        let ty = self.nodes[root.0]
            .anchor
            .map(|i| &self.anchors[i].1)
            .or_else(|| self.prior_probe_types.get(&site))
            .cloned();
        self.probe_inputs
            .entry(site)
            .or_insert_with(|| (term, ty.clone()));
        ty
    }

    /// Resolve outer names at the same definition site as the body checker.
    pub(super) fn module_binding(&self, name: &str) -> Option<ModuleBinding> {
        self.decls
            .module_binding(name, self.function_position, self.block_position)
    }

    /// Permit calls the ordinary checker can resolve without registering a
    /// DSLX import or instantiating a BX template. It still performs normal
    /// declaration-order and builtin resolution during evaluation.
    fn can_probe_call(&self, name: &str) -> bool {
        if self.shadows_module(name) {
            return false;
        }
        match self.module_binding(name) {
            Some(ModuleBinding::Builtin(name)) => name != "map",
            Some(ModuleBinding::Function) => {
                self.constant_functions.is_some()
                    && !self.decls.function_templates.contains_key(name)
                    && self.decls.functions.get(name).is_some_and(|f| f.local)
            }
            _ => false,
        }
    }

    /// Evaluate constexpr operands with the ordinary checker and
    /// already-checked native functions. Probes do not register callees or
    /// instantiate types.
    pub(super) fn with_scalar_checker<'e, T>(
        &mut self,
        expressions: impl IntoIterator<Item = &'e Expr>,
        check: impl FnOnce(&mut BodyChecker<'_, '_>) -> Result<T, String>,
    ) -> Option<T> {
        self.scalar_checker(
            expressions.into_iter().map(SourceNode::Expression),
            false,
            None,
            |checker, _| check(checker),
        )
    }

    /// Keep speculative native type checks independent of the resolver that
    /// will register the selected program's imports.
    pub(super) fn private_type_probe(&mut self) -> Option<&mut TypeProbe<'m>> {
        TypeProbe::get_or_insert(
            &mut self.type_probe,
            self.functions.as_deref(),
            self.resolver,
            self.structs,
        )
    }

    /// Reflect a native export whose name and constexpr arguments have already
    /// resolved.
    pub(super) fn probe_imported_type(&mut self, lookup: &ImportedTypeLookup) -> Option<Type> {
        let probe = self.private_type_probe()?;
        let result = lookup
            .resolve_in(&mut probe.resolver, &mut probe.structs)
            .and_then(|ty| {
                probe.structs.validate_type(&ty)?;
                Ok(ty)
            });
        if result.is_err() {
            self.type_probe = None;
        }
        result.ok()
    }

    /// Resolve an inferred nominal leaf in the same private context as its
    /// consumer.
    pub(super) fn probe_deferred_application(&mut self, root: usize) -> Option<Type> {
        let probe = TypeProbe::get_or_insert(
            &mut self.type_probe,
            self.functions.as_deref(),
            self.resolver,
            self.structs,
        )?;
        let mut checker = BodyChecker::new(
            self.decls,
            &mut probe.resolver,
            &mut probe.structs,
            BodyKind::Function,
        );
        checker.function_registry = Some(&mut probe.functions);
        let result = self.decls.with_private_inference(|| {
            self.deferred_applications[&root].resolve_in(
                &mut checker,
                &mut probe.nominals,
                crate::check::MAX_ELABORATION_DEPTH,
            )
        });
        if result.is_err() {
            self.type_probe = None;
        }
        result.ok()
    }

    /// Verify the entire candidate in the private registry before committing
    /// the selected result, including records containing imported fields.
    pub(super) fn probe_result_nominals(
        &mut self,
        ty: &Type,
        dependencies: &DeferredApplications,
    ) -> bool {
        let Some(probe) = TypeProbe::get_or_insert(
            &mut self.type_probe,
            self.functions.as_deref(),
            self.resolver,
            self.structs,
        ) else {
            return false;
        };
        let mut checker = BodyChecker::new(
            self.decls,
            &mut probe.resolver,
            &mut probe.structs,
            BodyKind::Function,
        );
        checker.function_registry = Some(&mut probe.functions);
        self.decls
            .with_private_inference(|| {
                resolve_nominal_leaves(
                    &mut ty.clone(),
                    dependencies,
                    &mut checker,
                    &mut probe.nominals,
                    crate::check::MAX_ELABORATION_DEPTH,
                )
            })
            .is_ok()
    }

    /// Only use nominal types already registered by the live checker.
    fn resolved_record(&self, name: &str) -> bool {
        !self.shadows_module(name) && self.structs.definition(name).is_ok()
    }

    /// Whether a scalar source node can be checked without reflecting a new
    /// native type or specializing a helper in the live registries.
    fn shared_scalar_node(&self, node: SourceNode<'_>) -> bool {
        match node {
            SourceNode::Expression(Expr::Name(name)) => {
                if let Some(binding) = self.bindings.get(name) {
                    return matches!(binding, InferenceBinding::Value(_));
                }
                self.decls.constants.contains_key(name.as_str())
                    || name.split_once("::").is_some_and(|(head, _)| {
                        !self.shadows_module(head) && self.structs.enums.contains_key(head)
                    })
            }
            SourceNode::Expression(Expr::Call { name, .. }) => self.can_probe_call(name),
            // Methods are concrete BX functions. The ordinary checker
            // resolves the receiver and checks visibility in this scope.
            SourceNode::Expression(Expr::MethodCall { .. }) => self.constant_functions.is_some(),
            // The annotation walk checks the type, including aliases like
            // Self. Only the intrinsic zero! avoids specializing a function.
            SourceNode::Expression(Expr::Zero {
                ty: Type::Named(_), ..
            }) => !matches!(
                self.module_binding(&self.zero_binding),
                Some(ModuleBinding::Function | ModuleBinding::Import { .. })
            ),
            SourceNode::Expression(Expr::Struct { name, .. }) => self.resolved_record(name),
            SourceNode::Expression(Expr::TypeBuiltin { name, .. }) => name != "to_bits",
            SourceNode::Annotation(Type::Named(name)) => {
                if let Some(binding) = self.bindings.get(name) {
                    return binding.is_type();
                }
                !self.shadows_module(name)
                    && (self.decls.type_aliases.contains_key(name.as_str())
                        || self.structs.declared_records.contains_key(name.as_str())
                        || self.structs.local_enum(name).is_some())
            }
            SourceNode::Expression(
                Expr::Bool(_)
                | Expr::Tuple(_)
                | Expr::Array(_)
                | Expr::Field { .. }
                | Expr::Index { .. }
                | Expr::StaticSlice { .. }
                | Expr::If { .. }
                | Expr::ConstIf { .. }
                | Expr::Match { .. }
                | Expr::ConstMatch { .. }
                | Expr::Scope { .. }
                | Expr::Literal { .. }
                | Expr::Cast { .. }
                | Expr::Unary { .. }
                | Expr::Binary { .. },
            )
            | SourceNode::Annotation(
                Type::Bool
                | Type::Bits { .. }
                | Type::Tuple(_)
                | Type::Array { .. }
                | Type::ParametricBits { .. }
                | Type::ParametricArray { .. },
            ) => true,
            _ => false,
        }
    }

    fn scalar_checker<'e, T>(
        &mut self,
        sources: impl IntoIterator<Item = SourceNode<'e>>,
        allow_private: bool,
        expected_record: Option<usize>,
        check: impl FnOnce(&mut BodyChecker<'_, 'm>, Option<&Type>) -> Result<T, String>,
    ) -> Option<T> {
        let mut names = BTreeMap::new();
        let mut aliases = BTreeMap::new();
        let mut types = Bindings::new(&[]);
        let mut remaining = MAX_TYPE_SIZE;
        let mut nodes = ScopedSourceNodes::default();
        let mut private = false;
        for source in sources {
            nodes.push(source);
            // Capture free values, annotations, and lookup heads in the same
            // lexical scope as the ordinary checker. A new specialization
            // can only use bindings whose values or types are available.
            for name in source.free_lookup_names() {
                let Some(binding) = self.bindings.get(name) else {
                    continue;
                };
                match binding {
                    InferenceBinding::Alias(term) => {
                        if !aliases.contains_key(name) {
                            aliases.insert(
                                name.to_owned(),
                                LocalTypeAlias {
                                    ty: self.scalar_probe_type(
                                        *term,
                                        &mut remaining,
                                        &mut private,
                                    )?,
                                    can_construct: false,
                                    constructor: None,
                                },
                            );
                        }
                    }
                    InferenceBinding::Value(local) => {
                        names.insert(name, local.ty);
                    }
                    InferenceBinding::TypeParameter(caller_types) => {
                        caller_types.get(name)?;
                        types.introduce_from(name, caller_types);
                    }
                    // Callback signatures alone cannot execute their targets.
                    InferenceBinding::Callback(_) | InferenceBinding::Unavailable => return None,
                }
            }
        }
        // The private context can specialize a record or elaborate a
        // dimension without registering its types in the live checker.
        while let Some(node) = nodes.next() {
            let lexical = match node {
                SourceNode::Expression(Expr::Name(name))
                | SourceNode::Annotation(Type::Named(name)) => nodes.is_local(name),
                _ => false,
            };
            if !lexical && !self.shared_scalar_node(node) {
                private = true;
                break;
            }
        }
        // Record every open input before returning. Later constraints for any
        // of them can make this same selector evaluable on the next pass.
        let mut integer_types = BTreeMap::new();
        let mut runtime_types = BTreeMap::new();
        for (name, term) in &names {
            let local = self.bindings.get(name)?.value()?;
            match local.constant.as_deref() {
                None if let Some(literal) = &local.probe_literal => {
                    integer_types.insert(*name, self.probe_type(literal.site, *term));
                }
                None => {
                    // An array's size can be constexpr even when its elements
                    // are runtime values. Install just the operand's type.
                    runtime_types.insert(
                        (*name).to_owned(),
                        self.scalar_probe_type(*term, &mut remaining, &mut private)?,
                    );
                }
                Some(value) => {
                    // A folded constructor may have a private specialization.
                    // Never install its nominal type in the live checker.
                    if let Type::Named(name) = &value.ty
                        && self.structs.definition(name).is_err()
                    {
                        self.type_probe.as_ref()?.structs.definition(name).ok()?;
                        private = true;
                    }
                }
            }
        }
        // A result-directed factory such as zero!() may need the complete
        // pattern specialization before it has an independently typed value.
        let application = expected_record
            .and_then(|root| self.record_applications.get(&root))
            .filter(|application| application.is_bound());
        private |= application.is_some();
        if private && !allow_private {
            return None;
        }
        let mut checker = if private {
            let probe = TypeProbe::get_or_insert(
                &mut self.type_probe,
                self.functions.as_deref(),
                self.resolver,
                self.structs,
            )?;
            let mut checker = BodyChecker::new(
                self.decls,
                &mut probe.resolver,
                &mut probe.structs,
                BodyKind::Function,
            );
            checker.function_registry = Some(&mut probe.functions);
            checker
        } else {
            BodyChecker::new(self.decls, self.resolver, self.structs, BodyKind::Function)
        };
        checker.function_position = self.function_position;
        checker.warning_owner = self.warning_owner;
        checker.zero_binding.clone_from(&self.zero_binding);
        checker.block_position = self.block_position;
        for (name, alias) in aliases {
            checker
                .locals
                .insert(name, crate::check::LocalBinding::alias(alias));
        }
        checker.function_type_bindings = Some(types);
        for name in names.keys().copied() {
            if let Some(ty) = runtime_types.remove(name) {
                checker
                    .locals
                    .insert(name.to_owned(), crate::check::LocalBinding::data(ty));
                continue;
            }
            let local = self.bindings.get(name)?.value()?;
            let value = match local.constant.as_deref() {
                Some(constant) => TypedExpr {
                    ty: constant.ty.clone(),
                    kind: TypedExprKind::Literal(constant.value.clone()),
                },
                None => {
                    let literal = local.probe_literal.as_ref()?;
                    let ty = integer_types[name].as_ref()?;
                    let (ty, kind) = checker.bit_literal(None, &literal.text, Some(ty)).ok()?;
                    TypedExpr { ty, kind }
                }
            };
            checker.constexpr_names.insert(name.to_owned());
            checker
                .locals
                .insert(name.to_owned(), crate::check::LocalBinding::constant(value));
        }
        if private {
            checker.enable_constant_functions();
        } else {
            checker.constant_functions = self.constant_functions.take();
        }
        checker.constant_budgets = std::mem::take(&mut self.constant_budgets);
        let result = if private {
            self.decls.with_private_inference(|| {
                let expected = application
                    .map(|application| application.resolve_in(&mut checker))
                    .transpose()?;
                check(&mut checker, expected.as_ref())
            })
        } else {
            check(&mut checker, None)
        };
        if !private {
            self.constant_functions = checker.constant_functions;
        }
        self.constant_budgets = checker.constant_budgets;
        if private && result.is_err() {
            self.type_probe = None;
        }
        result.ok()
    }

    /// Inspect only the active operand of an already decidable compile-time
    /// conditional. A discarded operand may contain a generic or imported
    /// callee.
    pub(super) fn selected_const_if<'e>(&mut self, mut expr: &'e Expr) -> Option<&'e Expr> {
        while let Expr::ConstIf {
            condition,
            then_value,
            else_value,
        } = expr
        {
            expr = if self.condition_value(condition)? {
                then_value
            } else {
                else_value
            };
        }
        Some(expr)
    }

    /// Replay lexical initializers with the same widths as the final checker.
    /// If any input is open, register all dependencies but visit no arm yet.
    fn probe_expression<'e>(&mut self, expr: &'e Expr) -> Option<Cow<'e, Expr>> {
        let mut types = Refinements::default();
        let mut ready = true;
        if !self.probe_literals.is_empty() || !self.probe_bindings.is_empty() {
            let mut remaining = MAX_TYPE_SIZE;
            let mut pending = vec![SourceNode::Expression(expr)];
            while let Some(node) = pending.pop() {
                node.push_children(&mut pending);
                let SourceNode::Expression(value) = node else {
                    continue;
                };
                let site = std::ptr::from_ref(value);
                if let Some(&term) = self.probe_literals.get(&site) {
                    if let Some(ty) = self.probe_type(site, term) {
                        types.literals.insert(site, ty);
                    } else {
                        ready = false;
                    }
                }
                // Only nested declarations can be rewritten here. The probe
                // caller supplies any context for the operand itself.
                if !std::ptr::eq(value, expr)
                    && let Some(&term) = self.probe_bindings.get(&site)
                {
                    let ty = self.known_type(term, &mut remaining).or_else(|| {
                        self.exact_witness_probes.push((site, term));
                        self.prior_probe_types.get(&site).cloned()
                    });
                    if let Some(ty) = ty {
                        types.bindings.insert(site, ty);
                    } else {
                        ready = false;
                    }
                }
            }
        }
        if !ready {
            return None;
        }
        Some(if types.is_empty() {
            Cow::Borrowed(expr)
        } else {
            Cow::Owned(rewrite::refine_expr(expr, &types))
        })
    }

    /// Keep a scalar binding for subsequent compile-time decisions only when
    /// its value is established independently of later width inference.
    pub(super) fn scalar_initializer(
        &mut self,
        ty: Term,
        expr: &Expr,
        annotation: Option<&Type>,
    ) -> Option<TypedConstant> {
        let root = self.root(ty).0;
        let nominal = self.nodes[root]
            .shape
            .nominal()
            .filter(|ty| matches!(ty, Type::Named(_)))
            .cloned();
        // The result term also identifies records returned from a scope or
        // conditional, where the initializer is not itself a constructor.
        let record = nominal.is_some()
            || self.record_applications.contains_key(&root)
            || expr.struct_literal().is_some();
        let record_annotation = match annotation {
            None | Some(Type::Bool | Type::Bits { .. } | Type::Tuple(_) | Type::Array { .. }) => {
                None
            }
            Some(Type::Named(name)) if self.resolved_record(name) => None,
            Some(ty) if record && ty.constructor_head().is_some() => Some(ty),
            _ => return None,
        };
        let refined = self.probe_expression(expr)?;
        if matches!(refined, Cow::Borrowed(_))
            && annotation.is_none()
            && minimum_type(expr).ok()?.is_some()
        {
            return None;
        }
        let expr = refined.as_ref();
        // Resolve aliases and applications in the same probe as the value.
        // An annotation such as Flags<N> can supply the constructor's only
        // width evidence, and N may be a lexical binding.
        let sources = std::iter::once(SourceNode::Expression(expr))
            .chain(record_annotation.map(SourceNode::Annotation));
        let context = annotation.or(nominal.as_ref());
        // A scope or conditional can pass the pattern's type on to a
        // result-directed call such as zero!() in its trailing expression.
        let expected_record = (record && context.is_none()).then_some(root);
        self.scalar_checker(sources, record, expected_record, |checker, expected| {
            let resolved = record_annotation
                .map(|ty| checker.source_type(ty))
                .transpose()?;
            let value = checker.expr(expr, resolved.as_ref().or(context).or(expected))?;
            // A runtime field is not a probe error. Keep the layouts of
            // earlier constants available for their later projections.
            let constant = checker.checked_constant_for(&value, ConstantUse::Declaration)?;
            Ok(constant.map(|constant| TypedConstant {
                ty: value.ty,
                value: constant,
            }))
        })?
    }

    pub(super) fn scalar_operand(&mut self, expr: &Expr, ty: &Type) -> Option<IrValue> {
        let refined = self.probe_expression(expr)?;
        let expr = refined.as_ref();
        self.scalar_checker([SourceNode::Expression(expr)], true, None, |checker, _| {
            checker.constexpr_operand_value(expr, ty, "type dimension")
        })
    }

    /// Collect constraints from the written dimension, including nested lets,
    /// before trying to fold it with its required scalar type.
    fn lexical_dimension(&mut self, expr: &Expr, ty: &Type) -> Option<IrValue> {
        let term = self.parametric_expr(expr);
        let expected = self.canonical(ty);
        self.same(term, expected);
        self.scalar_operand(expr, ty)
    }

    /// Evaluate dimensions using the ordinary type finalizer's operand types.
    pub(super) fn dimension_value(&mut self, expr: &Expr) -> Option<usize> {
        if matches!(expr, Expr::Literal { .. }) {
            return self.usize_value(expr);
        }
        let value = self.lexical_dimension(expr, &dimension_type())?;
        ir_bits_to_usize(value.as_bits().ok()?)
    }

    pub(super) fn signedness_value(&mut self, expr: &Expr) -> Option<bool> {
        if matches!(expr, Expr::Bool(_) | Expr::Literal { .. }) {
            return self.bool_value(expr);
        }
        self.lexical_dimension(expr, &Type::Bool)?.to_bool().ok()
    }

    /// Probe both inputs before deferring so either can trigger a retry.
    pub(super) fn probe_pair<T>(
        &mut self,
        left: &Expr,
        right: &Expr,
        check: impl FnOnce(&mut BodyChecker<'_, '_>, &Expr, &Expr) -> Result<T, String>,
    ) -> Option<T> {
        let (left, right) = self
            .probe_expression(left)
            .zip(self.probe_expression(right))?;
        self.with_scalar_checker([left.as_ref(), right.as_ref()], |checker| {
            check(checker, &left, &right)
        })
    }

    /// Count a structural range at the source width, including signed
    /// endpoints.
    pub(super) fn range_length(
        &mut self,
        start: &Expr,
        limit: &Expr,
        inclusive: bool,
    ) -> Option<usize> {
        self.probe_pair(start, limit, |checker, start, limit| {
            let range =
                checker.static_range(start, limit, None, inclusive, "for", ConstantUse::Bx)?;
            Ok(range.count)
        })
    }

    pub(super) fn condition_value(&mut self, condition: &Expr) -> Option<bool> {
        let condition = self.selected_const_if(condition)?;
        self.bool_value(condition).or_else(|| {
            let refined = self.probe_expression(condition)?;
            self.with_scalar_checker([refined.as_ref()], |checker| {
                checker.constant_predicate(&refined)
            })
        })
    }

    /// Use the same literal grouping, pattern order and inclusive-range rules
    /// as the production selector before visiting the selected result.
    pub(super) fn selected_arm(
        &mut self,
        subject: &Expr,
        arms: &[MatchArm],
    ) -> Option<(usize, TypedConstant)> {
        let refined = self.probe_expression(subject)?;
        let subject = refined.as_ref();
        let patterns = arms.iter().flat_map(|arm| &arm.patterns);
        let operands = std::iter::once(subject).chain(patterns.flat_map(MatchPattern::literals));
        let (index, init) = self.with_scalar_checker(operands, |checker| {
            checker.select_const_match(subject, arms)
        })?;
        let TypedExprKind::Literal(value) = init.value.kind else {
            return None;
        };
        Some((
            index,
            TypedConstant {
                ty: init.value.ty,
                value,
            },
        ))
    }
}
