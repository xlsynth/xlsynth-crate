// SPDX-License-Identifier: Apache-2.0

//! Connect a call's argument and result variables through its declared
//! signature.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use super::conditions::TypedConstant;
use super::dimensions::BuiltinWidthConstraint;
use super::expressions::Local;
use super::lattice::Shape;
use super::{
    BindingInference, BodyChecker, ImportResolver, InferenceBinding, Member, StructTable,
    StructUse, Term,
};
use crate::ast::{
    CallParametricRef, CallbackParam, Expr, Param, ParametricBinding, SourceNode,
    StructArgumentRef, StructDef, StructLiteralArgs, StructParametricRef, Type,
    TypeParametricDeclaration, align_call_parametrics, all_parametric_bindings,
};
use crate::check::{
    BlockTemplate, CalleeBinding, ModuleBinding,
    builtin_calls::BuiltinWidth,
    generic_blocks::Bindings,
    struct_parametrics::{BoundStructArgument, StructArguments},
    value_parametrics::{
        FunctionDefaultDependency, FunctionDefaultReferences, FunctionTypeDefaults,
        InferredBindings, dimension_type,
    },
};
use crate::dslx_import::{NativeParametricFormal, TypeWitness};
use crate::scoped_bindings::ScopedBindings;
use crate::typed::{BoundParametricArgument, BoundParametricValue};
use xlsynth_pir::IrValue;
use xlsynth_pir::ir_value_utils::ir_bits_to_usize;

/// A formal shadows the module even when its operand is not available for
/// constexpr inference (for example a callback or data parameter).
#[derive(Clone)]
enum FormalBinding {
    Type(Term),
    Value(DimensionValue),
    Unavailable,
}

/// The declaration scope of one callee specialization. Captured defaults
/// retain a subset of these formals, not the caller's lexical scope.
#[derive(Default)]
struct CallBindings<'s> {
    formals: BTreeMap<&'s str, FormalBinding>,
    position: Option<usize>,
    zero_binding: String,
}

impl<'s> CallBindings<'s> {
    fn value(&self, name: &str) -> Option<&DimensionValue> {
        match self.formals.get(name)? {
            FormalBinding::Value(value) => Some(value),
            _ => None,
        }
    }

    /// Limit a forward-evaluated annotation or default to its declaration
    /// scope.
    fn captured(&self, refs: &FunctionDefaultReferences<'s>, values: &[CallValue<'s, '_>]) -> Self {
        let mut formals = BTreeMap::new();
        for &name in &refs.types {
            formals.insert(name, self.formals[name].clone());
        }
        for &(name, slot) in &refs.values {
            let dimension = values[slot]
                .dimension
                .clone()
                .expect("resolved dimension dependency");
            formals.insert(name, FormalBinding::Value(dimension));
        }
        for &name in &refs.callbacks {
            formals.insert(name, FormalBinding::Unavailable);
        }
        Self {
            formals,
            position: self.position,
            zero_binding: self.zero_binding.clone(),
        }
    }
}

/// A call's value argument can supply a dimension before its declaration
/// becomes visible in the callee's lexical scope.
struct CallValue<'m, 's> {
    parameter: &'m ParametricBinding,
    actual: Option<&'s Expr>,
    dimension: Option<DimensionValue>,
}

/// A native invocation whose argument terms may acquire nominal types from
/// subsequent uses in the BX body.
pub(super) struct NativeCallProbe {
    site: *const Expr,
    subject: String,
    member: String,
    inputs: Vec<Term>,
    parametrics: Vec<BoundParametricArgument>,
    private_parametrics: bool,
    callback: bool,
}

/// A field type in the scope of its record's actual type and value parameters.
pub(super) struct RecordField<'m> {
    ty: &'m Type,
    bindings: Rc<CallBindings<'m>>,
}

/// The known argument prefix of a native record whose nominal type may be
/// needed by a factory or fold.
pub(super) struct RecordApplication<'m> {
    pub(super) declaration: &'m StructDef,
    pub(super) arguments: Vec<BoundStructArgument>,
    pub(super) argument_dependencies: DeferredApplications,
}

impl<'m> RecordApplication<'m> {
    pub(super) fn is_bound(&self) -> bool {
        self.arguments.len()
            == self.declaration.type_params.len() + self.declaration.value_parametrics.len()
    }

    /// Intern the fully bound BX record in the supplied checker's type table.
    pub(super) fn resolve_in(&self, checker: &mut BodyChecker<'_, 'm>) -> Result<Type, String> {
        checker.specialize_struct(
            self.declaration,
            StructArguments {
                explicit: &self.arguments,
                ..Default::default()
            },
            crate::check::MAX_ELABORATION_DEPTH,
        )
    }
}

/// A native type whose nominal identity must be materialized in the final
/// checker, including private records and enums nested in an exported alias.
struct ImportedApplication {
    lookup: Rc<ImportedTypeLookup>,
    path: Vec<Member>,
}

/// Nominal applications needed to specialize a record in another checking
/// context.
pub(super) type DeferredApplications = BTreeMap<String, Rc<DeferredApplication>>;

/// A closed record or enum whose concrete identity comes from the consuming
/// checker.
pub(super) struct DeferredApplication {
    pub(super) alias: String,
    source: NominalSource,
}

/// An exported DSLX member or a BX specialization containing such members.
enum NominalSource {
    Imported(ImportedApplication),
    Record {
        name: String,
        arguments: Vec<BoundStructArgument>,
        dependencies: DeferredApplications,
    },
    FoldRecord {
        fields: FoldRecordFields,
        dependencies: DeferredApplications,
    },
}

/// Solved field types that specialize a BX constructor in the fold's checker.
pub(super) struct FoldRecordFields {
    pub(super) name: String,
    pub(super) arguments: Vec<BoundStructArgument>,
    pub(super) fields: Vec<(usize, Type)>,
}

impl FoldRecordFields {
    pub(super) fn resolve_in(
        &self,
        checker: &mut BodyChecker<'_, '_>,
        dependencies: &DeferredApplications,
        resolved: &mut BTreeMap<String, Type>,
        depth: usize,
    ) -> Result<Type, String> {
        let template = checker
            .structs
            .template(&self.name)
            .ok_or_else(|| format!("unknown struct template '{}'", self.name))?;
        let mut types = Bindings::new(&template.type_params);
        let arguments =
            resolve_record_arguments(&self.arguments, dependencies, checker, resolved, depth)?;
        for (formal, actual) in template.parametric_bindings().zip(arguments.iter()) {
            if let (StructParametricRef::Type(name), BoundStructArgument::Type(ty)) =
                (formal, actual)
            {
                types.match_input(&Type::Named(name.into()), ty, checker.structs)?;
            }
        }
        let mut values =
            InferredBindings::for_struct(&template.value_parametrics, self.arguments.len());
        for (i, ty) in &self.fields {
            let mut ty = ty.clone();
            resolve_nominal_leaves(&mut ty, dependencies, checker, resolved, depth)?;
            let formal = &template.fields[*i].ty;
            types.infer_source_type(
                formal,
                &ty,
                checker.structs,
                /* contextual_projection= */ false,
            )?;
            values.infer(formal, &ty, checker.structs, checker.resolver)?;
            values.finish_argument();
        }
        checker.specialize_struct(
            template,
            StructArguments {
                explicit: &arguments,
                inferred_types: Some(&types),
                inferred_values: Some(&values),
            },
            depth,
        )
    }
}

/// Interpret the type arguments of a captured prefix in the same registry as
/// the record's field types.
fn resolve_record_arguments<'a>(
    arguments: &'a [BoundStructArgument],
    dependencies: &DeferredApplications,
    checker: &mut BodyChecker<'_, '_>,
    resolved: &mut BTreeMap<String, Type>,
    depth: usize,
) -> Result<Cow<'a, [BoundStructArgument]>, String> {
    if dependencies.is_empty() {
        return Ok(Cow::Borrowed(arguments));
    }
    let mut arguments = arguments.to_vec();
    for argument in &mut arguments {
        if let BoundStructArgument::Type(ty) = argument {
            resolve_nominal_leaves(ty, dependencies, checker, resolved, depth)?;
        }
    }
    Ok(Cow::Owned(arguments))
}

/// Replace captured nominal leaves with identities from the checker consuming
/// the complete inferred type.
pub(super) fn resolve_nominal_leaves(
    ty: &mut Type,
    dependencies: &DeferredApplications,
    checker: &mut BodyChecker<'_, '_>,
    resolved: &mut BTreeMap<String, Type>,
    depth: usize,
) -> Result<(), String> {
    let mut pending = vec![ty];
    while let Some(ty) = pending.pop() {
        match ty {
            Type::Named(name) if let Some(app) = dependencies.get(name) => {
                *ty = app.resolve_in(checker, resolved, depth)?;
            }
            Type::Array { element, .. } => pending.push(element),
            Type::Tuple(fields) => pending.extend(fields),
            _ => { /* Other leaves already have their concrete identity. */ }
        }
    }
    Ok(())
}

impl DeferredApplication {
    pub(super) fn fold_record(
        alias: String,
        fields: FoldRecordFields,
        dependencies: DeferredApplications,
    ) -> Self {
        Self {
            alias,
            source: NominalSource::FoldRecord {
                fields,
                dependencies,
            },
        }
    }

    /// Resolve dependencies once in the same checker that interns the
    /// containing record.
    pub(super) fn resolve_in(
        &self,
        checker: &mut BodyChecker<'_, '_>,
        resolved: &mut BTreeMap<String, Type>,
        depth: usize,
    ) -> Result<Type, String> {
        if let Some(ty) = resolved.get(&self.alias) {
            return Ok(ty.clone());
        }
        let remaining = depth.checked_sub(1).ok_or_else(|| {
            format!(
                "expanded struct nesting exceeds {} levels",
                crate::check::MAX_ELABORATION_DEPTH
            )
        })?;
        let ty = match &self.source {
            NominalSource::Imported(application) => {
                application.resolve_in(checker.resolver, checker.structs)?
            }
            NominalSource::FoldRecord {
                fields,
                dependencies,
            } => fields.resolve_in(checker, dependencies, resolved, remaining)?,
            NominalSource::Record {
                name,
                arguments,
                dependencies,
            } => {
                let arguments = resolve_record_arguments(
                    arguments,
                    dependencies,
                    checker,
                    resolved,
                    remaining,
                )?;
                let template = checker
                    .structs
                    .template(name)
                    .ok_or_else(|| format!("unknown struct template '{name}'"))?;
                checker.specialize_struct(
                    template,
                    StructArguments {
                        explicit: &arguments,
                        ..Default::default()
                    },
                    crate::check::MAX_ELABORATION_DEPTH,
                )?
            }
        };
        resolved.insert(self.alias.clone(), ty.clone());
        Ok(ty)
    }
}

/// The information needed to reproduce an imported type, struct application,
/// or callback result in another resolver over the same source snapshot.
#[derive(Eq, Hash, PartialEq)]
enum ImportedTypeArguments {
    Named,
    Constant(String),
    Applied(Vec<BoundParametricValue>),
    Call(TypeWitness),
}

/// A stable lookup of a type or callback result in any native resolver.
#[derive(Eq, Hash, PartialEq)]
pub(super) struct ImportedTypeLookup {
    subject: String,
    member: String,
    arguments: ImportedTypeArguments,
}

impl ImportedTypeLookup {
    pub(super) fn resolve_in(
        &self,
        resolver: &mut ImportResolver,
        structs: &mut StructTable<'_>,
    ) -> Result<Type, String> {
        let ty = match &self.arguments {
            ImportedTypeArguments::Named => {
                resolver.resolve_checked_spelling(&self.subject, &self.member)?
            }
            ImportedTypeArguments::Constant(name) => resolver
                .resolve_constant(name)?
                .ok_or_else(|| format!("unknown imported constant '{name}'"))?
                .ty
                .clone(),
            ImportedTypeArguments::Applied(values) => {
                resolver.resolve_applied(&self.subject, &self.member, values)?
            }
            ImportedTypeArguments::Call(witness) => {
                resolver.reflect_call_type(&self.subject, &self.member, witness)?
            }
        };
        structs.update_imports(resolver)?;
        Ok(ty)
    }
}

impl ImportedApplication {
    /// Recover this member's nominal identity in the supplied import context.
    pub(super) fn resolve_in(
        &self,
        resolver: &mut ImportResolver,
        structs: &mut StructTable<'_>,
    ) -> Result<Type, String> {
        let mut ty = self.lookup.resolve_in(resolver, structs)?;
        for step in &self.path {
            ty = match (step, ty) {
                (Member::Element, Type::Array { element, .. }) => *element,
                (Member::Tuple(i), Type::Tuple(mut fields)) if *i < fields.len() => {
                    fields.swap_remove(*i)
                }
                (Member::Field(field), Type::Named(record)) => structs
                    .definition(&record)?
                    .fields
                    .iter()
                    .find(|f| f.name == *field)
                    .ok_or_else(|| format!("unknown field '{field}' of '{record}'"))?
                    .ty
                    .clone(),
                _ => {
                    return Err(format!(
                        "inconsistent reflected type '{}::{}'",
                        self.lookup.subject, self.lookup.member
                    ));
                }
            };
        }
        Ok(ty)
    }
}

/// Member paths in one independently reflected export. The final resolver
/// can follow the same path even when it allocates different private names.
struct ReflectedImport {
    lookup: Rc<ImportedTypeLookup>,
    path: Vec<Member>,
    records: BTreeMap<String, Term>,
}

impl ReflectedImport {
    fn child(
        &mut self,
        inference: &mut BindingInference<'_, '_>,
        step: Member,
        ty: &Type,
    ) -> Option<Term> {
        self.path.push(step);
        let term = self.term(inference, ty);
        self.path.pop();
        term
    }

    /// Preserve exact bit widths in aggregates and defer each native nominal
    /// identity to the final resolver.
    fn term(&mut self, inference: &mut BindingInference<'_, '_>, ty: &Type) -> Option<Term> {
        match ty {
            Type::Tuple(fields) => {
                let members = fields
                    .iter()
                    .enumerate()
                    .map(|(i, ty)| self.child(inference, Member::Tuple(i), ty))
                    .collect::<Option<Vec<_>>>()?;
                Some(inference.tuple(&members))
            }
            Type::Array { element, size } => {
                let element = self.child(inference, Member::Element, element)?;
                Some(inference.array(element, Some(*size)))
            }
            Type::Named(name) | Type::Enum { name, .. } => {
                if let Some(&term) = self.records.get(name) {
                    return Some(term);
                }
                let term = inference.imported_nominal(self.lookup.clone(), self.path.clone());
                self.records.insert(name.clone(), term);
                if matches!(ty, Type::Named(_)) {
                    let fields = inference
                        .type_probe
                        .as_ref()?
                        .structs
                        .definition(name)
                        .ok()?
                        .fields
                        .clone();
                    for field in fields {
                        let key = Member::Field(field.name);
                        let ty = self.child(inference, key.clone(), &field.ty)?;
                        inference.nodes[term.0].members.insert(key, ty);
                    }
                }
                Some(term)
            }
            _ => Some(inference.canonical(ty)),
        }
    }
}

/// The source signature shared by a function or block template.
struct TemplateSignature<'s> {
    block: Option<&'s BlockTemplate<'s>>,
    types: &'s [String],
    type_declarations: &'s [TypeParametricDeclaration],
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

impl<'a, 'm> BindingInference<'a, 'm> {
    /// A constant can be the first use of a native record. Reflect its layout
    /// in the same private resolver as other imported result types.
    pub(super) fn imported_constant_type(&mut self, name: &str) -> Option<Term> {
        let (subject, member) = self.resolver.constant_binding(name)?;
        if self.shadows_module(name)
            || !self
                .decls
                .visible(name, self.function_position.or(self.block_position))
        {
            return None;
        }
        self.reflected_import(ImportedTypeLookup {
            subject: subject.to_owned(),
            member: member.to_owned(),
            arguments: ImportedTypeArguments::Constant(name.to_owned()),
        })
    }

    /// Look up a caller's imported type without publishing speculative layouts
    /// or native resolution errors.
    pub(super) fn imported_named_type(&mut self, name: &str) -> Option<Term> {
        if self.shadows_module(name) {
            return None;
        }
        self.imported_type_at(name, self.function_position)
    }

    /// Reflect a visible module type in the lexical scope of its annotation.
    fn imported_type_at(&mut self, name: &str, position: Option<usize>) -> Option<Term> {
        if !self.decls.visible(name, position) {
            return None;
        }
        let (subject, member) = self.resolver.lookup(name).ok()??;
        if !self.resolver.has_public_type(&subject, &member) {
            return None;
        }
        // A constructor can still get its arguments from context, but a bare
        // type witness has no such evidence. Leave diagnostics to checking.
        if self
            .resolver
            .struct_template_arity(&subject, &member)
            .is_some()
            && !self
                .resolver
                .has_struct_argument_defaults(&subject, &member, 0)
        {
            return None;
        }
        self.reflected_import(ImportedTypeLookup {
            subject,
            member,
            arguments: ImportedTypeArguments::Named,
        })
    }

    /// Reuse a checked export's member constraints across occurrences in this
    /// body.
    fn reflected_import(&mut self, lookup: ImportedTypeLookup) -> Option<Term> {
        if let Some(&term) = self.reflected_imports.get(&lookup) {
            return Some(term);
        }
        let lookup = Rc::new(lookup);
        let Some(ty) = self.probe_imported_type(&lookup) else {
            // A fully bound application still supplies a nominal witness. If it
            // is used, ordinary checking reports its native resolution error.
            return matches!(lookup.arguments, ImportedTypeArguments::Applied(_))
                .then(|| self.imported_nominal(lookup, Vec::new()));
        };
        let term = ReflectedImport {
            lookup: lookup.clone(),
            path: Vec::new(),
            records: BTreeMap::new(),
        }
        .term(self, &ty)?;
        self.reflected_imports.insert(lookup, term);
        Some(term)
    }

    /// Remember how the final resolver can recover a speculative nominal type.
    fn imported_nominal(&mut self, lookup: Rc<ImportedTypeLookup>, path: Vec<Member>) -> Term {
        let term = self.fresh();
        self.deferred_applications.insert(
            term.0,
            Rc::new(DeferredApplication {
                alias: format!("$inferred_import_{}", term.0),
                source: NominalSource::Imported(ImportedApplication { lookup, path }),
            }),
        );
        term
    }

    fn require_bits(&mut self, term: Term, sign: Option<bool>, width: Option<usize>) {
        let root = self.root(term);
        if !self.nodes[root.0].shape.is_bits() {
            let scalar = self.fresh_bits();
            self.same(term, scalar);
        }
        self.partial_bits.push((term, sign, width));
    }

    /// Resolve the name before collecting constraints from the operands.
    pub(super) fn callee_binding<'n>(&self, name: &'n str) -> CalleeBinding<'n, &'a CallbackParam> {
        let head = name.split_once("::").map_or(name, |(head, _)| head);
        if let Some(binding) = self.bindings.get(head) {
            return match *binding {
                InferenceBinding::Callback(callback) if head == name => {
                    CalleeBinding::Callback(callback)
                }
                InferenceBinding::TypeParameter(_) => CalleeBinding::TypeParameter(head),
                _ => CalleeBinding::Local(name),
            };
        }
        CalleeBinding::from_module(name, self.module_binding(name))
    }

    /// A call links its operands within this invocation, across each occurrence
    /// of a template parameter. Separate invocations have separate variables.
    pub(super) fn call(
        &mut self,
        binding: CalleeBinding<'_, &CallbackParam>,
        parametrics: &[Expr],
        args: &[Term],
        sources: Option<(&Expr, &[Expr])>,
        out: Term,
    ) {
        let Some(name) = binding.signature_name() else {
            match binding {
                CalleeBinding::Callback(callback) => self.fixed_signature(
                    callback.params.iter().map(Some),
                    Some(&callback.result),
                    args,
                    out,
                ),
                CalleeBinding::Declaration(_, ModuleBinding::Builtin(builtin)) => {
                    self.builtin_signature(builtin, args, out);
                }
                _ => { /* A hidden or invalid callee cannot constrain a literal. */ }
            }
            return;
        };
        let decls = self.decls;
        let signature = if let Some(template) = decls.function_templates.get(name) {
            Some(TemplateSignature {
                block: None,
                types: &template.type_params,
                type_declarations: &template.type_parametric_declarations,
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
                    type_declarations: &block.type_parametric_declarations,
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
            type_declarations,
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
            let type_actuals = parametrics
                .iter()
                .map(|actual| {
                    self.decls.is_type_actual(
                        actual,
                        None,
                        self.structs,
                        self.resolver,
                        |name, head| {
                            self.bindings
                                .get(head)
                                .map(|binding| name == head && binding.is_type())
                        },
                    )
                })
                .collect::<Vec<_>>();
            let declared = || all_parametric_bindings(types, type_declarations, values, callbacks);
            let positions =
                align_call_parametrics(declared().map(CallParametricRef::kind), &type_actuals);
            let formals: Vec<_> = declared()
                .zip(positions)
                .map(|(formal, (_, i))| (formal, i.map(|i| &parametrics[i])))
                .collect();
            let explicit_count = formals
                .iter()
                .filter(|(formal, actual)| {
                    actual.is_some() && !matches!(formal, CallParametricRef::Type(..))
                })
                .count();
            let mut inferred = InferredBindings::new(values, explicit_count);
            let mut known_types = Bindings::new(types);
            let mut remaining = crate::check::MAX_TYPE_SIZE;
            if !values.is_empty() || type_declarations.iter().any(|d| d.default.is_some()) {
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
            // Function value and callback annotations can use any type formal.
            // Keep their terms available even before their declaration; each
            // default itself is evaluated in its captured lexical scope.
            let defaults = decls.function_type_defaults.get(name);
            let mut pending = BTreeSet::new();
            if block.is_none() {
                for &(binding, actual) in &formals {
                    if let CallParametricRef::Type(name, decl) = binding {
                        let inferred = known_types.get(name).filter(|_| decl.default.is_none());
                        let term =
                            self.call_type_term(actual.map(Expr::parametric_operand), inferred);
                        bindings.formals.insert(name, FormalBinding::Type(term));
                        if actual.is_none() && decl.default.is_some() {
                            pending.insert(name);
                        }
                    }
                }
            }
            let mut values: Vec<_> = formals
                .iter()
                .filter_map(|(formal, actual)| match formal {
                    CallParametricRef::Value(parameter) => {
                        Some((*parameter, actual.map(Expr::parametric_operand)))
                    }
                    _ => None,
                })
                .zip(inferred.values)
                .map(|((parameter, actual), bound)| CallValue {
                    parameter,
                    actual,
                    dimension: bound.map(|value| DimensionValue::with_operand(value, self.fresh())),
                })
                .collect();
            let mut value_index = 0;
            for (binding, actual) in formals {
                let actual = actual.map(Expr::parametric_operand);
                match binding {
                    CallParametricRef::Type(name, declaration) => {
                        if let Some(block) = block {
                            let fixed = block.fixed_type_defaults.get(name).map(|(ty, _)| ty);
                            let inferred = known_types
                                .get(name)
                                .filter(|_| declaration.default.is_none());
                            let term = self.call_type_term(actual, fixed.or(inferred));
                            bindings.formals.insert(name, FormalBinding::Type(term));
                            if actual.is_none()
                                && fixed.is_none()
                                && let Some(default) = &declaration.default
                            {
                                let default = self.formal(default, &bindings);
                                self.same(term, default);
                            }
                        } else if pending.contains(name)
                            && let Some(defaults) = defaults
                        {
                            self.constrain_function_default(
                                name,
                                defaults,
                                &bindings,
                                &mut pending,
                                &mut values,
                            );
                        }
                    }
                    CallParametricRef::Value(parameter) => {
                        if !pending.is_empty()
                            && let Some(defaults) = defaults
                        {
                            for &name in &defaults
                                .value_references(value_index, actual.is_some())
                                .types
                            {
                                if pending.contains(name) {
                                    self.constrain_function_default(
                                        name,
                                        defaults,
                                        &bindings,
                                        &mut pending,
                                        &mut values,
                                    );
                                }
                            }
                        }
                        let value = &mut values[value_index];
                        let dimension = value.dimension.get_or_insert_with(|| {
                            self.call_value_dimension(parameter, actual, &mut bindings)
                        });
                        bindings
                            .formals
                            .insert(&parameter.name, FormalBinding::Value(dimension.clone()));
                        value_index += 1;
                    }
                    CallParametricRef::Callback(formal) => {
                        if let Some(site @ Expr::Name(actual)) = actual {
                            if let Some(defaults) = defaults {
                                for ty in &formal.params {
                                    for name in SourceNode::Annotation(ty).free_lookup_names() {
                                        if pending.contains(name) {
                                            self.constrain_function_default(
                                                name,
                                                defaults,
                                                &bindings,
                                                &mut pending,
                                                &mut values,
                                            );
                                        }
                                    }
                                }
                            }
                            self.constrain_callback(formal, actual, site, &bindings);
                        }
                        bindings
                            .formals
                            .insert(&formal.name, FormalBinding::Unavailable);
                    }
                }
            }
            for (Param { name, ty, .. }, &arg) in params.iter().zip(args) {
                bindings.formals.insert(name, FormalBinding::Unavailable);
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
            let arguments = self.native_parametric_arguments(&subject, &member, parametrics);
            if self.resolver.function_has_parametrics(&subject, &member)
                && let Some((arguments, _)) = &arguments
                && let Some(signature) = self.private_type_probe().and_then(|probe| {
                    probe
                        .resolver
                        .explicit_function_signature(&subject, &member, arguments.len(), |i| {
                            arguments.get(i)?.as_ref()
                        })
                        .ok()
                })
            {
                // Fixed portions can ground the data probe, including an
                // operand whose declared array size determines another width.
                self.constrain_native_signature(&signature, arguments, parametrics, args, out);
                if (signature.params.iter().any(Option::is_none) || signature.result.is_none())
                    && let Some(grounded) = self.native_signature_from_args(
                        &subject,
                        &member,
                        arguments,
                        args,
                        sources.map(|(_, args)| args),
                    )
                {
                    self.constrain_native_signature(&grounded, arguments, parametrics, args, out);
                }
            }
            if let Ok(Some(signature)) = self.resolver.fixed_function_signature(&subject, &member) {
                self.fixed_signature(
                    signature.params.iter().map(Option::as_ref),
                    signature.result.as_ref(),
                    args,
                    out,
                );
                if signature.result.is_some() {
                    return;
                }
            }
            if let Some((site, _)) = sources
                && let Some((arguments, private_parametrics)) = arguments
                && let Some(arguments) = arguments.into_iter().collect::<Option<Vec<_>>>()
            {
                self.constrain_native_result(
                    NativeCallProbe {
                        site,
                        subject,
                        member,
                        inputs: args.to_vec(),
                        parametrics: arguments,
                        private_parametrics,
                        callback: false,
                    },
                    out,
                );
            }
        }
    }

    /// Unify the known parts of an imported signature with caller terms.
    fn constrain_native_signature(
        &mut self,
        signature: &crate::dslx_import::FixedNativeSignature,
        arguments: &[Option<BoundParametricArgument>],
        actuals: &[Expr],
        args: &[Term],
        out: Term,
    ) {
        for (ty, term) in signature
            .params
            .iter()
            .zip(args.iter().copied())
            .chain([(&signature.result, out)])
        {
            if let Some(ty) = ty {
                let known = self.native_signature_term(ty, arguments, actuals);
                self.same(term, known);
            }
        }
    }

    /// Only concrete data types can supply additional bindings before the
    /// body's unconstrained integer literals receive their minimum widths.
    fn native_signature_from_args(
        &mut self,
        subject: &str,
        function: &str,
        arguments: &[Option<BoundParametricArgument>],
        terms: &[Term],
        sources: Option<&[Expr]>,
    ) -> Option<crate::dslx_import::FixedNativeSignature> {
        let mut remaining = crate::check::MAX_TYPE_SIZE;
        let mut private = false;
        let data = terms
            .iter()
            .enumerate()
            .map(|(i, &term)| {
                self.scalar_probe_type(term, &mut remaining, &mut private)
                    .or_else(|| {
                        let site = std::ptr::from_ref(sources?.get(i)?);
                        self.exact_witness_probes.push((site, term));
                        self.prior_probe_types.get(&site).cloned()
                    })
            })
            .collect::<Vec<_>>();
        if data.iter().all(Option::is_none) {
            return None;
        }
        self.private_type_probe()?
            .resolver
            .signature_from_known_data(subject, function, arguments.to_vec(), data)
    }

    /// Keep each available argument for independent signature constraints. A
    /// native invocation witness needs every explicit argument.
    fn native_parametric_arguments(
        &mut self,
        subject: &str,
        member: &str,
        actuals: &[Expr],
    ) -> Option<(Vec<Option<BoundParametricArgument>>, bool)> {
        let mut arguments = Vec::with_capacity(actuals.len());
        let mut private = false;
        let mut remaining = crate::check::MAX_TYPE_SIZE;
        for (i, actual) in actuals.iter().enumerate() {
            let resolver = &mut self.private_type_probe()?.resolver;
            let Ok(formal) = resolver.explicit_parametric_formal(subject, member, i, |j| {
                arguments.get(j).and_then(Option::as_ref)
            }) else {
                // Independent later formals can still constrain other local
                // literals.
                arguments.push(None);
                continue;
            };
            let bound = match formal {
                NativeParametricFormal::Type => {
                    let term = self.call_type_term(Some(actual), None);
                    self.scalar_probe_type(term, &mut remaining, &mut private)
                        .map(BoundParametricArgument::Type)
                }
                NativeParametricFormal::Value(ty) => {
                    let term = self.parametric_expr(actual);
                    let formal = self.native_signature_term(&ty, &arguments, actuals);
                    self.same(term, formal);
                    self.scalar_operand(actual.parametric_operand(), &ty)
                        .map(|value| {
                            BoundParametricArgument::Value(BoundParametricValue { ty, value })
                        })
                }
            };
            arguments.push(bound);
        }
        Some((arguments, private))
    }

    /// Preserve source identities for explicit types reflected in a private
    /// resolver, including when a native formal wraps them in an aggregate.
    fn native_signature_term(
        &mut self,
        ty: &Type,
        arguments: &[Option<BoundParametricArgument>],
        actuals: &[Expr],
    ) -> Term {
        if let Some(index) = arguments
            .iter()
            .position(|p| matches!(p, Some(BoundParametricArgument::Type(arg)) if arg == ty))
        {
            return self.call_type_term(Some(&actuals[index]), None);
        }
        match ty {
            Type::Tuple(fields) => {
                let fields = fields
                    .iter()
                    .map(|ty| self.native_signature_term(ty, arguments, actuals))
                    .collect::<Vec<_>>();
                self.tuple(&fields)
            }
            Type::Array { element, size } => {
                let element = self.native_signature_term(element, arguments, actuals);
                self.array(element, Some(*size))
            }
            Type::Named(_) | Type::Enum { .. } => {
                let lookup = self.type_probe.as_ref().and_then(|probe| {
                    let (subject, member) = probe.resolver.nominal_spelling(ty)?;
                    Some(ImportedTypeLookup {
                        subject: subject.to_owned(),
                        member: member.to_owned(),
                        arguments: ImportedTypeArguments::Named,
                    })
                });
                lookup
                    .and_then(|lookup| self.reflected_import(lookup))
                    .unwrap_or_else(|| self.fresh())
            }
            _ => self.canonical(ty),
        }
    }

    /// Connect a callback's inputs and result to its callee's generic bindings.
    fn constrain_callback(
        &mut self,
        formal: &CallbackParam,
        actual: &str,
        site: &Expr,
        bindings: &CallBindings,
    ) {
        if self.shadows_module(actual) || !self.decls.visible(actual, self.function_position) {
            return;
        }
        let inputs: Vec<_> = formal
            .params
            .iter()
            .map(|ty| self.formal(ty, bindings))
            .collect();
        let result = self.formal(&formal.result, bindings);
        if let Some(callback) = self.decls.functions.get(actual)
            && !self.decls.function_templates.contains_key(actual)
        {
            self.fixed_signature(
                callback.params.iter().map(|p| Some(&p.ty)),
                Some(&callback.result),
                &inputs,
                result,
            );
            return;
        }
        let Ok(Some((subject, member))) = self.resolver.lookup(actual) else {
            return;
        };
        if let Ok(Some(signature)) = self.resolver.fixed_function_signature(&subject, &member) {
            self.fixed_signature(
                signature.params.iter().map(Option::as_ref),
                signature.result.as_ref(),
                &inputs,
                result,
            );
            if signature.result.is_some() {
                return;
            }
        }
        self.constrain_native_result(
            NativeCallProbe {
                site,
                subject,
                member,
                inputs,
                parametrics: Vec::new(),
                private_parametrics: false,
                callback: true,
            },
            result,
        );
    }

    /// A native callback can depend on an ordinary data argument, even when
    /// that argument's nominal type is supplied by a later use in the body.
    fn constrain_native_result(&mut self, probe: NativeCallProbe, result: Term) {
        let immediate = probe
            .callback
            .then(|| self.native_witness(&probe))
            .flatten();
        let witness = immediate
            .as_ref()
            .or_else(|| self.prior_native_witnesses.get(&probe.site));
        if let Some(witness) = witness
            && let Some(actual) = self.reflected_import(ImportedTypeLookup {
                subject: probe.subject.clone(),
                member: probe.member.clone(),
                arguments: ImportedTypeArguments::Call(witness.clone()),
            })
        {
            self.same(result, actual);
        }
        if immediate.is_none() {
            self.native_probes.push(probe);
        }
    }

    /// Capture a native invocation with type spellings independent of the
    /// resolver that materialized its nominal inputs.
    fn native_witness(&mut self, probe: &NativeCallProbe) -> Option<TypeWitness> {
        let mut remaining = crate::check::MAX_TYPE_SIZE;
        let mut private = probe.private_parametrics;
        let types = probe
            .inputs
            .iter()
            .map(|&term| self.scalar_probe_type(term, &mut remaining, &mut private))
            .collect::<Option<Vec<_>>>()?;
        let resolver = if private {
            &self.type_probe.as_ref()?.resolver
        } else {
            &*self.resolver
        };
        resolver
            .call_type_witness(&probe.subject, &probe.member, &types, &probe.parametrics)
            .ok()
    }

    /// Replay declaration-order checks with the invocation types found in the
    /// complete body graph. Ordinary native results can supply callback inputs.
    pub(super) fn finish_native_probes(&mut self, solved: &mut super::Refinements) {
        let probes = std::mem::take(&mut self.native_probes);
        let needs_callback = probes.iter().any(|probe| probe.callback);
        for probe in probes {
            let prior = self.prior_native_witnesses.get(&probe.site);
            if needs_callback {
                let witness = self.native_witness(&probe);
                solved.retry_selectors |= witness.as_ref() != prior;
                if let Some(witness) = witness {
                    solved.native_witnesses.insert(probe.site, witness);
                }
            } else if let Some(witness) = prior {
                solved.native_witnesses.insert(probe.site, witness.clone());
            }
        }
    }

    /// Link an omitted type default after its required types and dimensions
    /// have been evaluated in their own lexical scopes.
    fn constrain_function_default<'s>(
        &mut self,
        name: &'s str,
        defaults: &FunctionTypeDefaults<'s>,
        bindings: &CallBindings<'s>,
        pending: &mut BTreeSet<&'s str>,
        values: &mut [CallValue<'s, '_>],
    ) {
        let Ok(dependencies) = defaults.prerequisites(
            name,
            |n| pending.contains(n),
            |slot| values[slot].dimension.is_none(),
            |slot| values[slot].actual.is_some(),
        ) else {
            // Ordinary specialization reports a cycle in the declarations.
            return;
        };
        for dependency in dependencies {
            match dependency {
                FunctionDefaultDependency::Type(name) => {
                    let default = defaults.get(name).expect("pending type default");
                    let scope = bindings.captured(&default.references, values);
                    let term = self.formal(default.annotation, &scope);
                    if let FormalBinding::Type(slot) = bindings.formals[name] {
                        self.same(slot, term);
                    }
                    pending.remove(name);
                }
                FunctionDefaultDependency::Value(slot) => {
                    let actual = values[slot].actual;
                    let refs = defaults.value_references(slot, actual.is_some());
                    let mut scope = bindings.captured(refs, values);
                    let dimension =
                        self.call_value_dimension(values[slot].parameter, actual, &mut scope);
                    if dimension.operand.is_none() {
                        // A later witness may supply the type at its
                        // declaration.
                        return;
                    }
                    values[slot].dimension = Some(dimension);
                }
            }
        }
    }

    /// Constrain an explicit actual in the caller or fold a default in its
    /// declaration scope.
    fn call_value_dimension<'s>(
        &mut self,
        parameter: &'s ParametricBinding,
        actual: Option<&Expr>,
        scope: &mut CallBindings<'s>,
    ) -> DimensionValue {
        let formal = self.formal(&parameter.ty, scope);
        if let Some(actual) = actual {
            let actual_type = self.parametric_expr(actual);
            self.same(actual_type, formal);
            self.dimension(Some(actual), formal, None)
        } else {
            scope
                .formals
                .insert(&parameter.name, FormalBinding::Unavailable);
            self.dimension(parameter.default.as_ref(), formal, Some(scope))
        }
    }

    /// Start a call's type parameter with an explicit argument or concrete
    /// evidence.
    fn call_type_term(&mut self, actual: Option<&Expr>, inferred: Option<&Type>) -> Term {
        match actual {
            Some(Expr::TypeArgument(ty)) => self.concrete(ty),
            Some(Expr::Name(name)) => self.concrete(&Type::Named(name.clone())),
            _ => match inferred {
                Some(ty) => self.canonical(ty),
                None => self.fresh(),
            },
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

    /// Each mapped element is checked against the same callback signature.
    pub(super) fn named_map(&mut self, callback: &str, parametrics: &[Expr], array: Term) -> Term {
        let result = self.fresh();
        let element = self.member(array, Member::Element);
        self.call(
            self.callee_binding(callback),
            parametrics,
            &[element],
            None,
            result,
        );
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
            ("from_bits", [target], [input]) => {
                let result = self.concrete(target);
                // A literal bound earlier in the function receives the same
                // width as a literal written directly in the decoder call.
                let mut remaining = crate::check::MAX_TYPE_SIZE;
                let mut private = false;
                let width = self
                    .scalar_probe_type(result, &mut remaining, &mut private)
                    .and_then(|ty| {
                        let Type::Named(name) = ty else { return None };
                        let structs = if private {
                            &self.type_probe.as_ref()?.structs
                        } else {
                            &*self.structs
                        };
                        Some(structs.named_shape(&name).ok()?.flat_bits)
                    });
                self.require_bits(*input, Some(false), width);
                result
            }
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
            ("to_bits", [], [receiver]) => {
                let root = self.root(*receiver);
                if let Some(Type::Named(name)) = self.nodes[root.0].shape.nominal()
                    && let Ok(shape) = self.structs.named_shape(name)
                {
                    return self.canonical(&Type::unsigned(shape.flat_bits));
                }
                self.fresh()
            }
            _ => self.fresh(), // Invalid builtin signatures are diagnosed by the checker.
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
            && let Some(value) = scope.value(name)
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
        let mut bindings = ScopedBindings::default();
        for name in SourceNode::Expression(expr).free_lookup_names() {
            let binding = match scope.formals.get(name) {
                Some(FormalBinding::Value(dimension)) => {
                    let operand = dimension.operand.as_deref()?;
                    let ty = self.canonical(&operand.ty);
                    InferenceBinding::Value(Local {
                        ty,
                        independent_uses: false,
                        constant: Some(Box::new(TypedConstant {
                            ty: operand.ty.clone(),
                            value: operand.value.clone(),
                        })),
                        probe_literal: None,
                        boolean: dimension.boolean,
                        dimension: dimension.integer,
                    })
                }
                Some(FormalBinding::Type(term)) => InferenceBinding::Alias(*term),
                Some(FormalBinding::Unavailable) => return None,
                None => continue,
            };
            bindings.insert(name.to_owned(), binding);
        }
        let caller_bindings = std::mem::replace(&mut self.bindings, bindings);
        let caller_position = std::mem::replace(&mut self.function_position, scope.position);
        let caller_zero = std::mem::replace(&mut self.zero_binding, scope.zero_binding.clone());
        let block_position = self.block_position.take();
        let value = self.scalar_operand(expr, expected);
        self.block_position = block_position;
        self.function_position = caller_position;
        self.zero_binding = caller_zero;
        self.bindings = caller_bindings;
        value
    }

    /// Build struct constraints in the current lexical scope.
    pub(super) fn lexical_struct(
        &mut self,
        name: &str,
        args: StructLiteralArgs<'_>,
        usage: StructUse,
    ) -> Option<Term> {
        if self.shadows_module(name) {
            return None;
        }
        self.applied_struct(name, args, None, usage)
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
                        let actual = self.parametric_expr(expr);
                        self.same(actual, formal);
                    }
                    expr
                }
                StructArgumentRef::Type(_) => return None,
            };
            let operand = self.dimension(Some(expr), formal, outer).operand?;
            // Use the formal's type for the native witness: a forwarded u1
            // is compatible with bool but has a different DSLX spelling.
            if !crate::check::compatible(&ty, &operand.ty) {
                return None;
            }
            values.push(BoundParametricValue {
                ty,
                value: operand.value.clone(),
            });
        }
        if let Some(ty) = self
            .resolver
            .cached_struct_application(&subject, &member, &values)
        {
            return Some(self.canonical(&ty));
        }
        self.reflected_import(ImportedTypeLookup {
            subject,
            member,
            arguments: ImportedTypeArguments::Applied(values),
        })
    }

    fn applied_struct(
        &mut self,
        name: &str,
        args: StructLiteralArgs<'_>,
        outer: Option<&CallBindings>,
        usage: StructUse,
    ) -> Option<Term> {
        let Some(declaration) = self.structs.template(name) else {
            return self.imported_record(name, args, outer, usage == StructUse::Annotation);
        };
        let mut scope = CallBindings {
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
                    scope.formals.insert(name, FormalBinding::Type(term));
                    term
                }
                StructParametricRef::Value(parameter) => {
                    let formal = self.formal(&parameter.ty, &scope);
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
                                let actual = self.parametric_expr(expr);
                                self.same(actual, formal);
                            }
                            self.dimension(Some(expr), formal, outer)
                        }
                        None if usage == StructUse::Pattern => {
                            self.dimension(None, formal, Some(&scope))
                        }
                        _ => self.dimension(parameter.default.as_ref(), formal, Some(&scope)),
                    };
                    self.partial_bits.push((
                        dimension.witness,
                        dimension.boolean,
                        dimension.integer,
                    ));
                    let witness = dimension.witness;
                    scope
                        .formals
                        .insert(&parameter.name, FormalBinding::Value(dimension));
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
            let mut dependencies = DeferredApplications::new();
            let arguments = declaration
                .parametric_bindings()
                .map_while(|parameter| match parameter {
                    StructParametricRef::Type(name) => {
                        let FormalBinding::Type(term) = scope.formals[name] else {
                            return None;
                        };
                        self.record_argument_type(term, &mut remaining, &mut dependencies)
                            .map(BoundStructArgument::Type)
                    }
                    StructParametricRef::Value(value) => scope
                        .value(&value.name)?
                        .operand
                        .as_deref()
                        .cloned()
                        .map(BoundStructArgument::Value),
                })
                .collect::<Vec<_>>();
            let application = RecordApplication {
                declaration,
                arguments,
                argument_dependencies: dependencies,
            };
            if application.argument_dependencies.is_empty() || !application.is_bound() {
                self.record_applications.insert(record.0, application);
            } else {
                self.deferred_applications.insert(
                    record.0,
                    Rc::new(DeferredApplication {
                        alias: format!("$inferred_record_{}", record.0),
                        source: NominalSource::Record {
                            name: declaration.name.clone(),
                            arguments: application.arguments,
                            dependencies: application.argument_dependencies,
                        },
                    }),
                );
            }
            let bindings = Rc::new(scope);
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
        if !self.record_applications.get(&root)?.is_bound() {
            return None;
        }
        let application = self.record_applications.remove(&root)?;
        let mut checker = crate::check::BodyChecker::new(
            self.decls,
            self.resolver,
            self.structs,
            crate::check::BodyKind::Function,
        );
        checker.function_registry = self.functions.as_deref_mut();
        let ty = application.resolve_in(&mut checker).ok()?;
        // A private probe created earlier in this body has its own snapshot.
        // Mixed constexpr operands can refer to the new BX layout and a DSLX
        // application resolved exclusively in that probe.
        if let Some(probe) = &mut self.type_probe
            && probe
                .include_live_record(self.decls, &application, &ty)
                .is_err()
        {
            self.type_probe = None;
        }
        self.nodes[root].shape.set_nominal(ty.clone());
        Some(ty)
    }

    /// Add an enclosing struct update's checked arguments to the carry class.
    /// A constructor in the seed or callback supplies its remaining fields.
    pub(super) fn constrain_record_prefix(
        &mut self,
        carry: Term,
        name: &str,
        arguments: &[BoundStructArgument],
    ) {
        let Some(declaration) = self.structs.template(name) else {
            // Imported constructors retain their resolver's nominal identity.
            return;
        };
        let record = self.fresh();
        for (index, argument) in arguments.iter().enumerate() {
            let term = self.member(record, Member::RecordArgument(name.into(), index));
            match argument {
                BoundStructArgument::Type(ty) => {
                    let ty = self.canonical(ty);
                    self.same(term, ty);
                }
                BoundStructArgument::Value(value) => self.partial_bits.push((
                    term,
                    value.value.to_bool().ok(),
                    value.value.as_bits().ok().and_then(ir_bits_to_usize),
                )),
            }
        }
        self.record_applications.insert(
            record.0,
            RecordApplication {
                declaration,
                arguments: arguments.to_vec(),
                argument_dependencies: DeferredApplications::new(),
            },
        );
        self.same(carry, record);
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
            && let Some(value) = bindings.value(name)
        {
            return value.integer;
        }
        let value = self.definition_operand(size, &dimension_type(), bindings)?;
        ir_bits_to_usize(value.as_bits().ok()?)
    }

    /// The same integer parametric may occur in a bit width or an array length.
    fn link_size(&mut self, term: Term, size: &Expr, bindings: &CallBindings) {
        if let Expr::Name(name) = size
            && let Some(value) = bindings.value(name)
        {
            self.same_width.push((term, value.witness));
        }
    }

    /// Build the type shape of a formal in the callee's own parametric scope.
    fn formal(&mut self, ty: &Type, bindings: &CallBindings) -> Term {
        if let Some(name) = ty.constructor_head() {
            let head = name.split_once("::").map_or(name, |(head, _)| head);
            if let Some(binding) = bindings.formals.get(head) {
                return match binding {
                    FormalBinding::Type(term) if name == head && matches!(ty, Type::Named(_)) => {
                        *term
                    }
                    // A formal cannot qualify a path or name a struct template.
                    _ => self.fresh(),
                };
            }
        }
        if let Some((name, args)) = ty.struct_application() {
            return self
                .applied_struct(name, args, Some(bindings), StructUse::Annotation)
                .unwrap_or_else(|| self.fresh());
        }
        match ty {
            Type::Named(name)
                if let Some(term) = self.imported_type_at(name, bindings.position) =>
            {
                term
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
                let array = self.array(element, None);
                let size = match ty {
                    Type::Array { size, .. } => Some(*size),
                    Type::ParametricArray { size, .. } => {
                        self.link_size(array, size, bindings);
                        self.formal_size(size, bindings)
                    }
                    _ => unreachable!(),
                };
                self.nodes[array.0].shape.constrain(Shape::Array(size));
                array
            }
            Type::ParametricBits { signed, width } => {
                let sign = match signed.as_ref() {
                    Expr::Bool(value) => Some(*value),
                    Expr::Name(name) if let Some(value) = bindings.value(name) => value.boolean,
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
                    && let Some(value) = bindings.value(n)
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
