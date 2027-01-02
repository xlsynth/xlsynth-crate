// SPDX-License-Identifier: Apache-2.0

//! Infer shared let constraints and capture concrete constant types before
//! later uses or selector retries can refine them.

use super::module_bindings::spelling;
use super::{
    Bindings, BodyChecker, CallbackParam, Declarations, ImportResolver, ResultContext, StructTable,
};
use crate::ast::{Block, Expr, ForLoop, NodeLocation, SourceNode, Stmt, Type};
use crate::constexpr::ConstantFunctions;
use crate::scoped_bindings::ScopedBindings;
use crate::typed::TypedExprKind;
use lattice::Shape;
use shape::ShapeEvidence;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;

mod calls;
mod conditions;
mod dimensions;
mod expressions;
mod lattice;
mod rewrite;
mod shape;

/// Array transforms can pass an element constraint back to their input.
/// Match syntactic candidates here; ordinary lookup still resolves the callee.
fn array_transform(expr: &Expr) -> bool {
    match expr {
        Expr::Map(_) | Expr::NamedMap { .. } | Expr::MapBeforeUse { .. } => true,
        Expr::Call { name, .. } => matches!(spelling(name), "map" | "array_rev"),
        _ => false,
    }
}

/// Patterns leave omitted arguments open even when the declaration has
/// defaults: the initializer may already have a different specialization.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StructUse {
    Annotation,
    Constructor,
    Pattern,
}

/// Module assertions use DSLX operand typing for lets. Only their local
/// constant declarations need annotations from the first inference pass.
#[derive(Clone, Copy)]
pub(super) enum BindingContext<'a> {
    Body(Option<&'a Type>),
    ModuleAssertion,
}

/// The source annotations needed to materialize this body's inferred types.
#[derive(Default)]
struct Refinements {
    literals: BTreeMap<*const Expr, Type>,
    bindings: BTreeMap<*const Expr, Type>,
    /// Written annotations still lacking first-pass evidence.
    open_constants: BTreeMap<*const Expr, NodeLocation>,
    /// Types needed to evaluate selectors whose lexical operands were open.
    probe_types: BTreeMap<*const Expr, Type>,
    /// Native result types whose inputs became known after visiting their
    /// calls.
    native_witnesses: BTreeMap<*const Expr, crate::dslx_import::TypeWitness>,
    retry_selectors: bool,
    /// Nominal applications to resolve when committing a factory's type.
    deferred_applications: calls::DeferredApplications,
}

impl Refinements {
    fn is_empty(&self) -> bool {
        self.literals.is_empty() && self.bindings.is_empty() && self.open_constants.is_empty()
    }

    /// A nominal result was resolved in its declaration scope. Preserve that
    /// identity even if the caller imports it under a different name.
    fn preserve_nominal_results(
        &mut self,
        checker: &mut BodyChecker<'_, '_>,
    ) -> Result<(), String> {
        let mut pending = self.bindings.values_mut().collect::<Vec<_>>();
        let mut aliases = BTreeMap::new();
        let mut selected = BTreeMap::new();
        while let Some(ty) = pending.pop() {
            match ty {
                Type::Named(nominal) => {
                    if let Some(application) = self.deferred_applications.get(nominal) {
                        selected.insert(nominal.clone(), application);
                    } else {
                        let name = format!("$inferred_result_{}", aliases.len());
                        let ty = std::mem::replace(ty, Type::Named(name.clone()));
                        aliases.insert(name, ty);
                    }
                }
                Type::Array { element, .. } => pending.push(element),
                Type::Tuple(fields) => pending.extend(fields),
                _ => { /* Builtin types and explicit enum identities need no alias. */ }
            }
        }
        // Commit selected nominal applications and their dependencies in
        // declaration scope.
        for application in selected.into_values() {
            application.resolve_in(checker, &mut aliases, super::MAX_ELABORATION_DEPTH)?;
        }
        for (name, ty) in aliases {
            checker.locals.insert(
                name,
                super::LocalBinding::alias(super::scope::LocalTypeAlias {
                    ty,
                    can_construct: false,
                    constructor: None,
                }),
            );
        }
        Ok(())
    }
}

impl Declarations<'_> {
    /// Classify a positional argument in its caller scope before aligning it
    /// with formals.
    pub(super) fn is_type_actual(
        &self,
        actual: &Expr,
        types: Option<&Bindings>,
        structs: &StructTable,
        resolver: &ImportResolver,
        local_kind: impl FnOnce(&str, &str) -> Option<bool>,
    ) -> bool {
        let Expr::Name(name) = actual else {
            return matches!(actual, Expr::TypeArgument(_));
        };
        let head = name
            .split_once("::")
            .map_or(name.as_str(), |(head, _)| head);
        if let Some(is_type) = local_kind(name, head) {
            return is_type;
        }
        types.is_some_and(|types| types.declares(name))
            || self.type_aliases.contains_key(name.as_str())
            || structs.declared_records.contains_key(name.as_str())
            || structs.template(name).is_some()
            || structs.local_enum(name).is_some()
            || resolver
                .lookup(name)
                .ok()
                .flatten()
                .is_some_and(|(module, member)| resolver.has_public_type(&module, &member))
    }

    fn needs_let_inference(&self, expr: &Expr) -> bool {
        matches!(expr, Expr::Literal { ty: None, .. }) || self.contextual_binding_call(expr)
    }

    fn contextual_binding_call(&self, expr: &Expr) -> bool {
        let (name, explicit) = match expr {
            Expr::Call { name, .. } => (name.as_str(), 0),
            Expr::ParametricCall {
                name, parametrics, ..
            } => {
                if let Some(template) = self.function_templates.get(name.as_str()) {
                    // Before entering the caller's lexical scope, a bare
                    // name might be a type alias or a value. Retain this
                    // inference candidate until its kind is known.
                    return self.result_context.contains_key(name.as_str())
                        && (!template.type_params.is_empty()
                            && parametrics.iter().any(|arg| matches!(arg, Expr::Name(_)))
                            || self.function_needs_result(name, parametrics, |arg| {
                                matches!(arg, Expr::TypeArgument(_))
                            }));
                }
                let may_take_types = self
                    .templates
                    .get(name.as_str())
                    .is_some_and(|template| !template.block.type_params.is_empty());
                // A separately parsed bare import may still denote a type.
                // Conservatively retain result inference until the caller's
                // lexical and import scopes classify it.
                let explicit = parametrics
                    .iter()
                    .filter(|arg| {
                        !matches!(arg, Expr::TypeArgument(_))
                            && !(may_take_types && matches!(arg, Expr::Name(_)))
                    })
                    .count();
                (name.as_str(), explicit)
            }
            _ => return false,
        };
        spelling(name) == "zero!"
            || self.result_context.contains_key(name)
            || match self
                .templates
                .get(name)
                .and_then(|template| template.result_context.as_ref())
            {
                Some(ResultContext::TypeParameter) => true,
                Some(ResultContext::ExplicitValues(n)) => explicit < *n,
                None => false,
            }
    }
}

/// Source operands of a block after its shared literal types have been
/// resolved.
pub(super) struct InferredBlock<'s> {
    pub(super) statements: Cow<'s, [Stmt]>,
    pub(super) output: Cow<'s, Expr>,
}

impl<'s> InferredBlock<'s> {
    fn borrowed(block: &'s Block) -> Self {
        Self {
            statements: Cow::Borrowed(&block.statements),
            output: Cow::Borrowed(&block.output),
        }
    }
}

/// A type variable shared by references when inferring a binding from its uses.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Term(usize);

/// Structural positions whose type variables must also unify when their parents
/// unify.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Member {
    Element,
    Tuple(usize),
    Field(String),
    /// Parameter position within a particular record declaration.
    RecordArgument(String, usize),
}

/// Literal evidence belongs to a value, not to its shared type class.
/// Aggregates retain the original terms only for unambiguous projections.
enum LiteralSource {
    Other,
    Decimal,
    Members(Box<[Term]>),
}

/// A union-find class, its outer shape, and the terms for observed members.
struct Node {
    parent: Term,
    size: usize,
    members: BTreeMap<Member, Term>,
    shape: ShapeEvidence,
    /// First exact bits type in this class, indexed into the anchor list.
    anchor: Option<usize>,
    /// Rewriting a bound at its minimum would invent a width for arithmetic.
    range_bound: bool,
    source: LiteralSource,
}

/// An integer initializer that can acquire a type from uses of its binding.
struct InferredLiteral {
    site: *const Expr,
    term: Term,
    binding: String,
    /// A generic call can consume a caller-supplied type for its argument.
    /// Its own unsized argument is insufficient to choose a specialization.
    needs_exact_type: bool,
}

/// The nearest binding controls both the meaning of a name and the evidence
/// inference may use. A type slot keeps its original specialization so probes
/// can share the cached layout, even when the type is not yet known.
enum InferenceBinding<'a> {
    Value(expressions::Local),
    Alias(Term),
    Callback(&'a CallbackParam),
    /// A reserved name cannot supply evidence or expose a module declaration.
    Unavailable,
    TypeParameter(&'a Bindings),
}

impl InferenceBinding<'_> {
    fn is_type(&self) -> bool {
        matches!(self, Self::Alias(_) | Self::TypeParameter(_))
    }

    fn value(&self) -> Option<&expressions::Local> {
        match self {
            Self::Value(local) => Some(local),
            _ => None,
        }
    }
}

/// Declaration-site and call-site constraints for one concrete BX body.
struct BindingInference<'a, 'm> {
    decls: &'a Declarations<'m>,
    structs: &'a mut StructTable<'m>,
    resolver: &'a mut ImportResolver,
    functions: Option<&'a mut super::FunctionSpecializations<'m>>,
    bindings: ScopedBindings<InferenceBinding<'a>>,
    nodes: Vec<Node>,
    /// Only the initial walk may establish a local constant's type.
    declarations: Option<&'a mut Refinements>,
    remaining_constant_types: usize,
    /// Whether later uses can refine let initializers, including in probes.
    infer_lets: bool,
    /// Updates whose index has yet to acquire a scalar or tuple shape.
    indexed_updates: BTreeMap<usize, Vec<(Term, Term)>>,
    anchors: Vec<(Term, Type)>,
    literals: Vec<InferredLiteral>,
    initializer_literals: Vec<InferredLiteral>,
    initializer_needs_result: bool,
    /// Independent inferred fields at declaration, before later expressions
    /// unite them.
    initial_classes: BTreeMap<usize, Term>,
    contextual_calls: Vec<(*const Expr, Term)>,
    bounds: Vec<(Term, String, Option<*const Expr>)>,
    /// Joint and late probes can use iterable literals and aggregate seed
    /// leaves after exact constraints have been collected.
    fold_literal_defaults: bool,
    /// A witness test checks native identities in the private resolver. Only a
    /// complete carry handed to elaboration needs identities in the live one.
    fold_import_probe_only: bool,
    /// Literals that determine a fold's iterable when no exact width is
    /// available. They can constrain even a scalar carry through the step.
    fold_iterable_literals: Vec<(Term, String)>,
    origin: Option<*const Expr>,
    partial_bits: Vec<(Term, Option<bool>, Option<usize>)>,
    same_width: Vec<(Term, Term)>,
    builtin_widths: Vec<dimensions::BuiltinWidthConstraint>,
    same_sign: Vec<(Term, Term)>,
    nominal_types: BTreeMap<String, Term>,
    /// DSLX exports and applications already reflected for this constraint
    /// graph.
    reflected_imports: HashMap<Rc<calls::ImportedTypeLookup>, Term>,
    native_probes: Vec<calls::NativeCallProbe>,
    prior_native_witnesses: &'a BTreeMap<*const Expr, crate::dslx_import::TypeWitness>,
    /// Unobserved record fields grouped by type class and source field name.
    record_fields: BTreeMap<usize, BTreeMap<Member, Vec<calls::RecordField<'m>>>>,
    /// Known record argument prefixes, extended by field evidence when a fold
    /// needs the nominal identity of an open constructor.
    record_applications: BTreeMap<usize, calls::RecordApplication<'m>>,
    /// Closed nominal applications with DSLX dependencies, resolved in the
    /// consumer's registry.
    deferred_applications: BTreeMap<usize, Rc<calls::DeferredApplication>>,
    record_work: usize,
    /// Scalar constexpr bindings available to type dimensions and selectors.
    uses_scalar_context: bool,
    prior_probe_types: &'a BTreeMap<*const Expr, Type>,
    /// Integer declarations read by a constexpr probe and the type used there.
    probe_inputs: BTreeMap<*const Expr, (Term, Option<Type>)>,
    /// Complete types supplied by later uses of data or results of a generic
    /// call.
    exact_witness_probes: Vec<(*const Expr, Term)>,
    /// Open literals in lexical initializers, including nested scopes replayed
    /// as part of an enclosing constexpr value.
    probe_literals: BTreeMap<*const Expr, Term>,
    /// Context-dependent lets and constants nested inside a probe operand.
    probe_bindings: BTreeMap<*const Expr, Term>,
    constant_functions: Option<ConstantFunctions>,
    type_probe: Option<Box<conditions::TypeProbe<'m>>>,
    constant_budgets: super::ConstantBudgets,
    function_position: Option<usize>,
    warning_owner: Option<&'m str>,
    zero_binding: String,
    block_position: Option<usize>,
}

impl BindingInference<'_, '_> {
    fn fresh(&mut self) -> Term {
        let id = Term(self.nodes.len());
        self.nodes.push(Node {
            parent: id,
            size: 1,
            members: BTreeMap::new(),
            shape: ShapeEvidence::default(),
            anchor: None,
            range_bound: false,
            source: LiteralSource::Other,
        });
        id
    }

    fn fresh_bits(&mut self) -> Term {
        let term = self.fresh();
        self.nodes[term.0].shape.constrain(Shape::Bits);
        term
    }

    /// Link the replacement to the element at the depth selected by its index.
    /// A scalar consumes one dimension and a tuple consumes its arity.
    fn update_edge(&mut self, index: Term, array: Term, value: Term) -> Option<(Term, Term)> {
        let Some(depth) = self.nodes[index.0].shape.index_depth() else {
            self.indexed_updates
                .entry(index.0)
                .or_default()
                .push((array, value));
            return None;
        };
        let element = (0..depth).fold(array, |t, _| self.member(t, Member::Element));
        Some((element, value))
    }

    fn root(&mut self, mut id: Term) -> Term {
        while self.nodes[id.0].parent != id {
            let parent = self.nodes[id.0].parent;
            let grandparent = self.nodes[parent.0].parent;
            self.nodes[id.0].parent = grandparent;
            id = grandparent;
        }
        id
    }

    fn same(&mut self, lhs: Term, rhs: Term) {
        let mut pending = vec![(lhs, rhs)];
        while let Some((a, b)) = pending.pop() {
            let mut a = self.root(a);
            let mut b = self.root(b);
            if a == b {
                continue;
            }
            if self.nodes[a.0].size < self.nodes[b.0].size {
                std::mem::swap(&mut a, &mut b);
            }
            self.nodes[b.0].parent = a;
            self.nodes[a.0].size += self.nodes[b.0].size;
            let shape = std::mem::take(&mut self.nodes[b.0].shape);
            self.nodes[a.0].shape.merge(shape);
            self.nodes[a.0].anchor = self.nodes[a.0].anchor.or(self.nodes[b.0].anchor);
            self.nodes[a.0].range_bound |= self.nodes[b.0].range_bound;
            if let Some(ty) = self.deferred_applications.remove(&b.0) {
                self.deferred_applications.entry(a.0).or_insert(ty);
            }
            if let Some(application) = self.record_applications.remove(&b.0)
                && self.record_applications.get(&a.0).is_none_or(|existing| {
                    (application.is_bound(), application.arguments.len())
                        > (existing.is_bound(), existing.arguments.len())
                })
            {
                self.record_applications.insert(a.0, application);
            }
            if let Some(fields) = self.record_fields.remove(&b.0) {
                for (member, declarations) in fields {
                    if let Some(&term) = self.nodes[a.0].members.get(&member) {
                        self.constrain_record_field(term, declarations, &mut pending);
                    } else {
                        self.record_fields
                            .entry(a.0)
                            .or_default()
                            .entry(member)
                            .or_default()
                            .extend(declarations);
                    }
                }
            }
            for (member, ty) in std::mem::take(&mut self.nodes[b.0].members) {
                if let Some(declarations) = self
                    .record_fields
                    .get_mut(&a.0)
                    .and_then(|fields| fields.remove(&member))
                {
                    self.constrain_record_field(ty, declarations, &mut pending);
                }
                match self.nodes[a.0].members.entry(member) {
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        entry.insert(ty);
                    }
                    std::collections::btree_map::Entry::Occupied(entry) => {
                        pending.push((*entry.get(), ty))
                    }
                }
            }
            if let Some(updates) = self.indexed_updates.remove(&b.0) {
                self.indexed_updates.entry(a.0).or_default().extend(updates);
            }
            if self.nodes[a.0].shape.index_depth().is_some()
                && let Some(updates) = self.indexed_updates.remove(&a.0)
            {
                for (array, value) in updates {
                    pending.extend(self.update_edge(a, array, value));
                }
            }
        }
    }

    fn member(&mut self, parent: Term, member: Member) -> Term {
        let parent = self.root(parent);
        if let Some(&ty) = self.nodes[parent.0].members.get(&member) {
            return ty;
        }
        let ty = self.fresh();
        let declarations = self
            .record_fields
            .get_mut(&parent.0)
            .and_then(|fields| fields.remove(&member));
        if member == Member::Element {
            self.nodes[parent.0].shape.constrain(Shape::Array(None));
        }
        self.nodes[parent.0].members.insert(member, ty);
        if let Some(declarations) = declarations {
            let mut edges = Vec::new();
            self.constrain_record_field(ty, declarations, &mut edges);
            for (a, b) in edges {
                self.same(a, b);
            }
        }
        ty
    }

    fn tuple(&mut self, fields: &[Term]) -> Term {
        let result = self.fresh();
        let node = &mut self.nodes[result.0];
        node.shape.constrain(Shape::Tuple(fields.len()));
        node.members.extend(
            fields
                .iter()
                .copied()
                .enumerate()
                .map(|(i, field)| (Member::Tuple(i), field)),
        );
        result
    }

    fn array(&mut self, element: Term, size: Option<usize>) -> Term {
        let result = self.fresh();
        self.nodes[result.0].shape.constrain(Shape::Array(size));
        self.nodes[result.0]
            .members
            .insert(Member::Element, element);
        result
    }

    /// Translate the known part of a source annotation into exact bit types and
    /// member constraints.
    fn concrete(&mut self, ty: &Type) -> Term {
        self.annotation(ty, true)
    }

    fn canonical(&mut self, ty: &Type) -> Term {
        self.annotation(ty, false)
    }

    fn annotation(&mut self, ty: &Type, lexical: bool) -> Term {
        if lexical
            && let Some((name, args)) = ty.struct_application()
            && let Some(term) = self.lexical_struct(name, args, StructUse::Annotation)
        {
            return term;
        }
        match ty {
            Type::Tuple(fields) => {
                let fields = fields
                    .iter()
                    .map(|ty| self.annotation(ty, lexical))
                    .collect::<Vec<_>>();
                self.tuple(&fields)
            }
            Type::Array { element, .. } | Type::ParametricArray { element, .. } => {
                let field = self.annotation(element, lexical);
                let result = self.array(field, None);
                let size = match ty {
                    Type::Array { size, .. } => Some(*size),
                    Type::ParametricArray { size, .. } if lexical => self.dimension_value(size),
                    _ => None,
                };
                self.nodes[result.0].shape.constrain(Shape::Array(size));
                result
            }
            Type::Named(name) => {
                if lexical && let Some(binding) = self.bindings.get(name) {
                    return match *binding {
                        InferenceBinding::Alias(term) => term,
                        InferenceBinding::TypeParameter(types) => match types.get(name) {
                            Some(ty) => self.canonical(ty),
                            None => self.fresh(),
                        },
                        // Invalid annotations must not borrow a hidden module
                        // type.
                        InferenceBinding::Value(_)
                        | InferenceBinding::Callback(_)
                        | InferenceBinding::Unavailable => self.fresh(),
                    };
                }
                if let Some(alias) = self.decls.type_aliases.get(name.as_str()) {
                    return self.canonical(&alias.ty);
                }
                if let Some(definition) = self.structs.local_enum(name) {
                    return self.canonical(&definition.ty());
                }
                if let Some(&term) = self.nominal_types.get(name) {
                    return term;
                }
                if let Ok(def) = self.structs.definition(name) {
                    let fields = def.fields.clone();
                    let term = self.fresh();
                    self.nominal_types.insert(name.clone(), term);
                    self.nodes[term.0]
                        .shape
                        .set_nominal(Type::Named(name.clone()));
                    for field in fields {
                        let ty = self.canonical(&field.ty);
                        self.nodes[term.0]
                            .members
                            .insert(Member::Field(field.name.clone()), ty);
                    }
                    return term;
                }
                if lexical && let Some(term) = self.imported_named_type(name) {
                    return term;
                }
                self.fresh()
            }
            Type::ParametricBits { signed, width } => {
                let term = self.fresh_bits();
                if lexical
                    && let (Some(signed), Some(width)) =
                        (self.signedness_value(signed), self.dimension_value(width))
                {
                    self.nodes[term.0].anchor = Some(self.anchors.len());
                    self.anchors.push((term, Type::Bits { signed, width }));
                }
                term
            }
            Type::Bool | Type::Bits { .. } => {
                let term = self.fresh_bits();
                self.nodes[term.0].anchor = Some(self.anchors.len());
                self.anchors.push((term, ty.clone()));
                term
            }
            Type::Enum { .. } => {
                let term = self.fresh();
                self.nodes[term.0].shape.set_nominal(ty.clone());
                term
            }
            _ => self.fresh(), // Other type applications are resolved during specialization.
        }
    }
}

impl<'a, 'm> BodyChecker<'a, 'm> {
    fn binding_inference<'s>(
        &'s mut self,
        uses_scalar_context: bool,
        prior: &'s Refinements,
        lookup_names: Option<BTreeSet<&str>>,
    ) -> BindingInference<'s, 'm> {
        let mut bindings = ScopedBindings::default();
        let types = self
            .function_type_bindings
            .as_ref()
            .or_else(|| self.specialization.map(|s| &s.bindings));
        // Borrow signatures before splitting off the mutable checker state.
        // Narrow fold/range probes visit only names used by their source.
        if let Some(names) = &lookup_names {
            for &name in names {
                let binding = if let Some(index) = self.callback_index(name) {
                    InferenceBinding::Callback(self.bound_formal(index).0)
                } else if let Some(types) = types.filter(|types| types.declares(name)) {
                    InferenceBinding::TypeParameter(types)
                } else {
                    continue;
                };
                bindings.insert(name.to_owned(), binding);
            }
        } else {
            if let Some(types) = types {
                for name in types.type_names() {
                    bindings.insert(name.to_owned(), InferenceBinding::TypeParameter(types));
                }
            }
            for (name, binding) in self.locals.iter() {
                if let Some(index) = binding.callback_index() {
                    bindings.insert(
                        name.clone(),
                        InferenceBinding::Callback(self.bound_formal(index).0),
                    );
                }
            }
        }
        let mut infer = BindingInference {
            bindings,
            decls: self.decls,
            structs: self.structs,
            resolver: self.resolver,
            functions: self.function_registry.as_deref_mut(),
            nodes: Vec::new(),
            declarations: None,
            remaining_constant_types: super::MAX_TYPE_SIZE,
            infer_lets: true,
            indexed_updates: BTreeMap::new(),
            anchors: Vec::new(),
            literals: Vec::new(),
            initializer_literals: Vec::new(),
            initializer_needs_result: false,
            initial_classes: BTreeMap::new(),
            contextual_calls: Vec::new(),
            bounds: Vec::new(),
            fold_literal_defaults: false,
            fold_import_probe_only: false,
            fold_iterable_literals: Vec::new(),
            origin: None,
            partial_bits: Vec::new(),
            same_width: Vec::new(),
            builtin_widths: Vec::new(),
            same_sign: Vec::new(),
            nominal_types: BTreeMap::new(),
            reflected_imports: HashMap::new(),
            native_probes: Vec::new(),
            prior_native_witnesses: &prior.native_witnesses,
            record_fields: BTreeMap::new(),
            record_applications: BTreeMap::new(),
            deferred_applications: BTreeMap::new(),
            record_work: 0,
            uses_scalar_context,
            prior_probe_types: &prior.probe_types,
            probe_inputs: BTreeMap::new(),
            exact_witness_probes: Vec::new(),
            probe_literals: BTreeMap::new(),
            probe_bindings: BTreeMap::new(),
            constant_functions: None,
            type_probe: None,
            constant_budgets: super::ConstantBudgets::default(),
            function_position: self.function_position,
            warning_owner: self.warning_owner,
            zero_binding: self.zero_binding.clone(),
            block_position: self.block_position,
        };
        let mut add_local = |name: &str, binding: &super::LocalBinding| {
            if binding.callback_index().is_some() {
                // The signature is already installed.
                return;
            }
            if let Some(alias) = binding.as_alias() {
                let term = infer.canonical(&alias.ty);
                infer
                    .bindings
                    .insert(name.to_owned(), InferenceBinding::Alias(term));
                return;
            }
            let value = binding.expression();
            let Some(ty) = value.map(|v| &v.ty).or_else(|| binding.data_type()) else {
                infer
                    .bindings
                    .insert(name.to_owned(), InferenceBinding::Unavailable);
                return;
            };
            let term = infer.canonical(ty);
            let literal = value.and_then(|typed| match &typed.kind {
                TypedExprKind::Literal(value) => Some((typed, value)),
                _ => None,
            });
            infer.bindings.insert(
                name.to_owned(),
                InferenceBinding::Value(expressions::Local {
                    ty: term,
                    independent_uses: false,
                    boolean: literal.and_then(|(_, value)| value.to_bool().ok()),
                    dimension: literal.and_then(|(_, value)| {
                        xlsynth_pir::ir_value_utils::ir_bits_to_usize(value.as_bits().ok()?)
                    }),
                    constant: literal
                        .filter(|_| uses_scalar_context)
                        .map(|(typed, value)| {
                            Box::new(conditions::TypedConstant {
                                ty: typed.ty.clone(),
                                value: value.clone(),
                            })
                        }),
                    probe_literal: None,
                }),
            );
        };
        if let Some(names) = lookup_names {
            for name in names {
                if let Some(binding) = self.locals.get(name) {
                    add_local(name, binding);
                }
            }
        } else {
            for (name, binding) in self.locals.iter() {
                add_local(name, binding);
            }
        }
        infer
    }

    /// Combine exact type evidence from the prepared seed, element and callback
    /// before elaborating an open accumulator.
    pub(super) fn fold_carry_type(
        &mut self,
        fold: &ForLoop,
        seed: &Expr,
        element: Option<&Type>,
        prefix: Option<(&str, &[super::struct_parametrics::BoundStructArgument])>,
    ) -> Result<Option<Type>, String> {
        let prior = Refinements::default();
        let annotations = fold.callback().into_iter().flat_map(|callback| {
            callback
                .element_type
                .iter()
                .chain(&callback.accumulator_type)
                .chain(&callback.result_type)
        });
        let names = [
            SourceNode::Expression(seed),
            SourceNode::Expression(&fold.body),
        ]
        .into_iter()
        .chain(
            element
                .is_none()
                .then_some(SourceNode::Iterable(&fold.iterable)),
        )
        .chain(annotations.map(SourceNode::Annotation))
        .flat_map(SourceNode::free_lookup_names)
        .collect();
        let mut infer = self.binding_inference(true, &prior, Some(names));
        let element = element.map(|ty| infer.canonical(ty));
        let result = infer.counted_result(fold, seed, element, None);
        if let Some((name, arguments)) = prefix {
            infer.constrain_record_prefix(result.carry, name, arguments);
        }
        infer.fold_type(result.carry, result.seed_literals)
    }

    /// Determine a module initializer's result without literal defaults or
    /// retrying open selectors. Earlier functions can decide a selector.
    pub(super) fn constant_result_type(&mut self, expr: &Expr) -> Result<Option<Type>, String> {
        let prior = Refinements::default();
        let mut infer = self.binding_inference(true, &prior, None);
        infer.constant_functions = infer
            .functions
            .as_ref()
            .map(|registry| ConstantFunctions::new(Rc::clone(&registry.available)));
        let result = infer.expr(expr, None);
        infer.exact_type(result)
    }

    /// A bound may need a type from its peer even if it appears first
    /// (e.g. `pass(4)..u8:5`). Never default literal widths in this probe.
    pub(super) fn range_bound_type(&mut self, bounds: &[&Expr]) -> Result<Option<Type>, String> {
        self.probe_result_type(
            bounds, None, /* include_defaults= */ false, /* probe_only= */ true,
        )
    }

    /// Combine exact result constraints from folds, their seeds and sibling
    /// operands, including complementary fields of a partially typed tuple.
    pub(super) fn fold_result_type(&mut self, items: &[&Expr]) -> Result<Option<Type>, String> {
        self.fold_result_type_with_prefix(items, None)
    }

    pub(super) fn fold_result_has_type(&mut self, expr: &Expr) -> Result<bool, String> {
        Ok(self
            .probe_result_type(
                &[expr],
                None,
                /* include_defaults= */ false,
                /* probe_only= */ true,
            )?
            .is_some())
    }

    /// Share an enclosing struct update's arguments with every sibling whose
    /// result contributes fields to the carry.
    pub(super) fn fold_result_type_with_prefix(
        &mut self,
        items: &[&Expr],
        prefix: Option<(&str, &[super::struct_parametrics::BoundStructArgument])>,
    ) -> Result<Option<Type>, String> {
        self.probe_result_type(items, prefix, items.len() > 1, /* probe_only= */ false)
    }

    /// Probe after exact sibling evidence is exhausted. Literal iterable
    /// elements and aggregate seed leaves can then provide their own widths.
    pub(super) fn default_fold_result_type(
        &mut self,
        items: &[&Expr],
    ) -> Result<Option<Type>, String> {
        self.probe_result_type(
            items, None, /* include_defaults= */ true, /* probe_only= */ false,
        )
    }

    fn probe_result_type(
        &mut self,
        items: &[&Expr],
        prefix: Option<(&str, &[super::struct_parametrics::BoundStructArgument])>,
        include_defaults: bool,
        probe_only: bool,
    ) -> Result<Option<Type>, String> {
        let prior = Refinements::default();
        let names = items
            .iter()
            .flat_map(|expr| SourceNode::Expression(expr).free_lookup_names())
            .collect();
        let mut infer = self.binding_inference(true, &prior, Some(names));
        infer.fold_import_probe_only = probe_only;
        let result = infer.fresh();
        infer.fold_literal_defaults = include_defaults;
        for expr in items {
            let operand = infer.expr(expr, None);
            infer.same(result, operand);
        }
        if let Some((name, arguments)) = prefix {
            infer.constrain_record_prefix(result, name, arguments);
        }
        if include_defaults {
            let minima = 0..infer.bounds.len();
            infer.fold_type(result, minima)
        } else {
            infer.exact_type(result)
        }
    }

    /// Retry constexpr selection when a later use determines a selector input's
    /// type. Each pass visits only the arm selected by its known operands.
    fn binding_refinements(
        &mut self,
        statements: &[Stmt],
        body: &Expr,
        context: BindingContext<'_>,
        needs: rewrite::InferenceNeeds,
    ) -> Result<Refinements, String> {
        let mut prior = Refinements::default();
        let mut constant_functions = self
            .function_registry
            .as_ref()
            .map(|registry| ConstantFunctions::new(Rc::clone(&registry.available)));
        let mut constant_budgets = super::ConstantBudgets::default();
        let mut remaining = super::MAX_TYPE_SIZE;
        let mut declarations = Refinements {
            open_constants: needs.open_constants,
            ..Default::default()
        };
        let mut first = Some(&mut declarations);
        loop {
            let mut infer = self.binding_inference(needs.uses_scalar_context, &prior, None);
            infer.infer_lets = matches!(context, BindingContext::Body(_));
            infer.declarations = first.take();
            infer.constant_functions = constant_functions.take();
            infer.constant_budgets = std::mem::take(&mut constant_budgets);
            infer.statements(statements);
            let result = infer.expr(body, None);
            if let BindingContext::Body(Some(ty)) = context {
                let expected = infer.canonical(ty);
                infer.same(result, expected);
            }
            constant_functions = infer.constant_functions.take();
            constant_budgets = std::mem::take(&mut infer.constant_budgets);
            let work = infer.nodes.len();
            let mut solved = infer.refinements()?;
            if !solved.retry_selectors {
                solved.bindings.extend(declarations.bindings);
                solved.open_constants = declarations.open_constants;
                for location in solved.open_constants.values() {
                    if let Some(site) = location.site() {
                        self.open_constant_types.insert(site, location.clone());
                    }
                }
                return Ok(solved);
            }
            remaining = remaining.checked_sub(work).ok_or_else(|| {
                format!(
                    "constexpr binding inference exceeds the work limit of {}",
                    super::MAX_TYPE_SIZE
                )
            })?;
            prior = solved;
        }
    }

    /// Refine lexical bindings before elaborating an expression root.
    pub(super) fn infer_expression_bindings<'s>(
        &mut self,
        body: &'s Expr,
        context: BindingContext<'_>,
    ) -> Result<Cow<'s, Expr>, String> {
        let Some(needs) = rewrite::needs_binding_inference(&[], body, |expr| {
            matches!(context, BindingContext::Body(_)) && self.decls.needs_let_inference(expr)
        })?
        else {
            return Ok(Cow::Borrowed(body));
        };
        let mut solved = self.binding_refinements(&[], body, context, needs)?;
        solved.preserve_nominal_results(self)?;
        Ok(if solved.is_empty() {
            Cow::Borrowed(body)
        } else {
            Cow::Owned(rewrite::refine_expr(body, &solved))
        })
    }

    pub(super) fn infer_block_bindings<'s>(
        &mut self,
        block: &'s Block,
        ty: &Type,
    ) -> Result<InferredBlock<'s>, String> {
        let Some(needs) =
            rewrite::needs_binding_inference(&block.statements, &block.output, |expr| {
                self.decls.needs_let_inference(expr)
            })?
        else {
            return Ok(InferredBlock::borrowed(block));
        };
        let mut solved = self.binding_refinements(
            &block.statements,
            &block.output,
            BindingContext::Body(Some(ty)),
            needs,
        )?;
        solved.preserve_nominal_results(self)?;
        if solved.is_empty() {
            return Ok(InferredBlock::borrowed(block));
        }
        Ok(InferredBlock {
            statements: Cow::Owned(rewrite::refine_statements(&block.statements, &solved)),
            output: Cow::Owned(rewrite::refine_expr(&block.output, &solved)),
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::ast::{Expr, Stmt};
    use crate::check::{BodyChecker, BodyKind, Declarations, StructTable};
    use crate::dslx_import::ImportResolver;
    use crate::{ImportOptions, parse_module_with_locations};

    #[test]
    fn refining_a_literal_preserves_the_let_name_token() -> Result<(), String> {
        let source = "block b(clk) -> u8 { let data = 1; data }";
        let parsed = parse_module_with_locations(source)?;
        let block = &parsed.value.blocks[0];
        let decls = Declarations::default();
        let mut resolver = ImportResolver::new(&[], &ImportOptions::default())?;
        let mut structs = StructTable::default();
        let mut checker = BodyChecker::new(&decls, &mut resolver, &mut structs, BodyKind::Block);
        let inferred = checker.infer_block_bindings(block, &block.result)?;
        let Stmt::Let { name, value, .. } = &inferred.statements[0] else {
            panic!("expected a named let");
        };
        assert!(matches!(value, Expr::Literal { ty: Some(ty), .. } if ty == &block.result));
        let site = name.location.as_ref().expect("written let");
        assert_eq!(site.name.start, source.find("data").unwrap());
        assert_eq!(parsed.locations.tokens[site.name_token], site.name);
        Ok(())
    }
}
