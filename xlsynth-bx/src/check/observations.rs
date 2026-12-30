// SPDX-License-Identifier: Apache-2.0

//! Keep source observations from committed checks separate from the private
//! elaborations used to answer inference questions.

use super::{BodyChecker, Declarations};
use crate::ast::{BindingName, BodySpans, EnumDef, NodeLocation, Param, StructDef, Type};
use crate::bx_import::{LinkedSources, library_subject};
use crate::editor::{EditorBindingTypes, EditorDefinition, EditorFieldSelection};
use crate::warnings::WarningCollector;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Inputs and outputs that belong to a single editor snapshot.
pub(super) struct EditorContext<'a> {
    pub(super) root: &'a Path,
    pub(super) body_spans: &'a BTreeMap<String, BodySpans>,
    pub(super) binding_types: &'a mut EditorBindingTypes,
}

/// Source facts shared by the bodies checked in one declaration graph.
#[derive(Default)]
pub(super) struct CheckObservations<'m> {
    pub(super) warnings: WarningCollector<'m>,
    bindings: Option<EditorObservations<'m>>,
}

/// Each module numbers its own tokens. A specialization may be cached by
/// a discarded attempt, then used later without checking its body again.
#[derive(Default)]
struct EditorObservations<'m> {
    modules: BTreeMap<Option<&'m str>, BindingTypes>,
    pending: BTreeMap<String, (&'m str, BindingTypes)>,
    signatures: Vec<BTreeSet<Dependency>>,
    /// Nested checkers inherit the active attempt, not the caller's locals.
    active: Option<BTreeSet<Dependency>>,
}

/// Calls made while resolving a cached function signature or struct layout.
#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct SignatureCalls(usize);

/// A speculative caller can reuse a signature without evaluating its
/// defaults, or a function without checking its body again.
#[derive(Eq, Ord, PartialEq, PartialOrd)]
enum Dependency {
    Function(String),
    Signature(SignatureCalls),
}

impl<'m> EditorObservations<'m> {
    /// Publish a body's own bindings and return the dependencies to visit.
    fn merge_body(&mut self, owner: &'m str, mut types: BindingTypes) -> BTreeSet<Dependency> {
        let calls = std::mem::take(&mut types.callees);
        self.modules
            .entry(library_subject(owner))
            .or_default()
            .merge(types);
        calls
    }

    /// Consume each shared signature and body once, on its first committed use.
    fn commit_calls(&mut self, calls: impl IntoIterator<Item = Dependency>) {
        let mut work = Vec::from_iter(calls);
        while let Some(call) = work.pop() {
            match call {
                Dependency::Signature(id) => {
                    work.extend(std::mem::take(&mut self.signatures[id.0]));
                }
                Dependency::Function(name) => {
                    if let Some((owner, types)) = self.pending.remove(&name) {
                        work.extend(self.merge_body(owner, types));
                    }
                }
            }
        }
    }
}

/// File-local observations and dependencies of a single check or attempt.
#[derive(Default)]
pub(super) struct BindingTypes {
    locals: BTreeMap<usize, Option<Type>>,
    fields: BTreeMap<usize, FieldObservation>,
    callees: BTreeSet<Dependency>,
}

/// Compare source declarations, not concrete receiver names. A reflected
/// DSLX field has no BX location but must still invalidate a competing BX one.
#[derive(PartialEq)]
enum FieldOrigin {
    Bx {
        subject: Option<String>,
        name_token: usize,
    },
    External,
}

/// Independent agreement across specializations and unrolled iterations.
struct FieldObservation {
    origin: Option<FieldOrigin>,
    ty: Option<Type>,
}

impl BindingTypes {
    pub(super) fn used_signature(&self, id: SignatureCalls) -> bool {
        self.callees.contains(&Dependency::Signature(id))
    }

    fn record(&mut self, location: &NodeLocation, ty: &Type) {
        let Some(site) = location.as_ref() else {
            return;
        };
        self.locals
            .entry(site.name_token)
            .and_modify(|prior| {
                if prior.as_ref() != Some(ty) {
                    *prior = None;
                }
            })
            .or_insert_with(|| Some(ty.clone()));
    }

    /// The receiver owns the field declaration, while the current body
    /// owns the selector. They need not be in the same module.
    pub(super) fn record_field(
        &mut self,
        location: &NodeLocation,
        owner: &str,
        declaration: &NodeLocation,
        ty: &Type,
    ) {
        let Some(site) = location.as_ref() else {
            return;
        };
        let origin = match declaration.as_ref() {
            Some(field) => FieldOrigin::Bx {
                subject: library_subject(owner).map(str::to_owned),
                name_token: field.name_token,
            },
            None => FieldOrigin::External,
        };
        self.merge_field(
            site.name_token,
            FieldObservation {
                origin: Some(origin),
                ty: Some(ty.clone()),
            },
        );
    }

    /// Once two concrete checks disagree, later observations cannot undo it.
    fn merge_field(&mut self, token: usize, field: FieldObservation) {
        self.fields
            .entry(token)
            .and_modify(|prior| {
                if prior.origin != field.origin {
                    prior.origin = None;
                }
                if prior.ty != field.ty {
                    prior.ty = None;
                }
            })
            .or_insert(field);
    }

    /// Merge the file-local bindings after separating out their call edges.
    fn merge(&mut self, other: Self) {
        debug_assert!(other.callees.is_empty());
        for (token, ty) in other.locals {
            self.locals
                .entry(token)
                .and_modify(|prior| {
                    if *prior != ty {
                        *prior = None;
                    }
                })
                .or_insert(ty);
        }
        for (token, field) in other.fields {
            self.merge_field(token, field);
        }
    }
}

impl CheckObservations<'_> {
    pub(super) fn new(collect_bindings: bool) -> Self {
        Self {
            bindings: collect_bindings.then(EditorObservations::default),
            ..Self::default()
        }
    }

    /// Associate file-local tokens with their original paths only after the
    /// entire check has succeeded.
    pub(super) fn publish(
        self,
        editor: EditorContext<'_>,
        linked: Option<&LinkedSources>,
        structs: &[StructDef],
        enums: &[EnumDef],
    ) {
        let Some(bindings) = self.bindings else {
            return;
        };
        let file = |subject: Option<&str>| match subject {
            None => editor.root,
            Some(name) => &linked.expect("qualified library").library_modules[name].path,
        };
        for (subject, types) in bindings.modules {
            let fields = types
                .fields
                .into_iter()
                .filter_map(|(token, field)| {
                    let definition = match field.origin {
                        Some(FieldOrigin::Bx {
                            subject,
                            name_token,
                        }) => Some(EditorDefinition {
                            file: file(subject.as_deref()).to_owned(),
                            name_token,
                        }),
                        Some(FieldOrigin::External) => return None,
                        None => None,
                    };
                    Some((
                        token,
                        EditorFieldSelection {
                            definition,
                            ty: field.ty,
                        },
                    ))
                })
                .collect();
            editor
                .binding_types
                .insert(file(subject), types.locals, fields);
        }
        // Concrete structs retain the template's location, even when the
        // checked name includes type or value arguments. Enums use their
        // linked declaration names directly.
        let definitions = structs
            .iter()
            .map(|d| (&d.name, &d.location))
            .chain(enums.iter().map(|d| (&d.name, &d.location)));
        for (name, location) in definitions {
            if let Some(site) = location.as_ref() {
                editor.binding_types.insert_definition(
                    name,
                    file(library_subject(name)),
                    site.name_token,
                );
            }
        }
    }
}

impl Declarations<'_> {
    /// A single attempt can enter fresh checkers for annotations, struct
    /// fields and defaults. Collect their calls in the same scope, restoring
    /// the outer attempt even if this one returns an error.
    fn capture_calls<T>(&self, check: impl FnOnce() -> T) -> (T, BTreeSet<Dependency>) {
        let replace_scope = |scope| {
            let mut observations = self.observations.borrow_mut();
            std::mem::replace(&mut observations.bindings.as_mut()?.active, scope)
        };
        let outer = replace_scope(Some(BTreeSet::new()));
        let result = check();
        (result, replace_scope(outer).unwrap_or_default())
    }

    /// Only calls cross a definition boundary. Its local token numbers
    /// may refer to an entirely different file.
    pub(super) fn with_definition_calls<T>(
        &self,
        resolve: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        let (result, calls) = self.capture_calls(resolve);
        let value = result?;
        self.record_calls(calls);
        Ok(value)
    }

    /// Replace the definition's calls with one shared edge. The first
    /// caller and cache hits both use it, even if the first call is discarded.
    pub(super) fn share_signature_calls(&self) -> Option<SignatureCalls> {
        let mut observations = self.observations.borrow_mut();
        let bindings = observations.bindings.as_mut()?;
        let active = bindings.active.as_mut()?;
        if active.is_empty() {
            return None;
        }
        let id = SignatureCalls(bindings.signatures.len());
        bindings.signatures.push(std::mem::take(active));
        active.insert(Dependency::Signature(id));
        Some(id)
    }

    /// A cache hit skips the definition scope that recorded these calls.
    pub(super) fn record_signature_use(&self, calls: Option<SignatureCalls>) {
        if let Some(id) = calls {
            self.record_calls([Dependency::Signature(id)]);
        }
    }

    /// Outside a tentative scope (e.g. a module constant), calls can
    /// contribute binding types immediately.
    fn record_calls(&self, calls: impl IntoIterator<Item = Dependency>) {
        if let Some(bindings) = &mut self.observations.borrow_mut().bindings {
            if let Some(active) = &mut bindings.active {
                active.extend(calls);
            } else {
                bindings.commit_calls(calls);
            }
        }
    }

    /// Give private inference its own observations, but start its work
    /// counters at the caller's current limits. Nested probes restore the
    /// immediately enclosing pass, including when the probe returns an error.
    pub(super) fn with_private_inference<T>(&self, check: impl FnOnce() -> T) -> T {
        let observations = self.observations.take();
        let constexpr_callee = self.constexpr_instantiated_callee.get();
        let test_discards = self.has_test_discards.get();
        let alias_work = self.alias_copy_work.get();
        let result = check();
        self.observations.replace(observations);
        self.constexpr_instantiated_callee.set(constexpr_callee);
        self.has_test_discards.set(test_discards);
        self.alias_copy_work.set(alias_work);
        result
    }
}

impl<'m> BodyChecker<'_, 'm> {
    /// Track nominal witnesses only when collecting editor observations.
    pub(super) fn observes_bindings(&self) -> bool {
        self.decls.observations.borrow().bindings.is_some()
    }

    /// Keep a function's calls with its bindings. An abstract callback
    /// body has no concrete bindings, so its calls are discarded as well.
    pub(super) fn with_body_calls<T>(&mut self, check: impl FnOnce(&mut Self) -> T) -> T {
        let (result, calls) = self.decls.capture_calls(|| check(self));
        if let Some(types) = &mut self.binding_types {
            types.callees = calls;
        }
        result
    }

    /// Record resolved data parameters with the body, not during signature
    /// inference, so they are committed or discarded with the local bindings.
    pub(super) fn begin_binding_types(&mut self, params: &[Param]) {
        if self.observes_bindings() {
            let mut types = BindingTypes::default();
            for param in params {
                types.record(&param.location, &param.ty);
            }
            self.binding_types = Some(types);
        }
    }

    /// Stage local types alongside a result that may be deferred or discarded.
    pub(super) fn capture_binding_types<T>(
        &mut self,
        check: impl FnOnce(&mut Self) -> T,
    ) -> (T, Option<BindingTypes>) {
        // Even a module constant with no tracked locals can tentatively
        // instantiate a function whose body has tracked locals.
        if !self.observes_bindings() {
            return (check(self), None);
        }
        let outer = self.binding_types.replace(BindingTypes::default());
        let result = self.with_body_calls(check);
        let captured = std::mem::replace(&mut self.binding_types, outer);
        (result, captured)
    }

    /// Keep the bindings when the checker consumes their result.
    pub(super) fn commit_binding_types(&mut self, captured: Option<BindingTypes>) {
        let Some(mut captured) = captured else {
            return;
        };
        self.decls
            .record_calls(std::mem::take(&mut captured.callees));
        if let Some(types) = &mut self.binding_types {
            types.merge(captured);
        }
    }

    /// A constructor witness may be discarded and rechecked with more
    /// context. Keep its local types only if the caller keeps its result.
    pub(super) fn with_tentative_bindings<T>(
        &mut self,
        check: impl FnOnce(&mut Self) -> T,
        keep: impl FnOnce(&T) -> bool,
    ) -> T {
        let (result, captured) = self.capture_binding_types(check);
        if keep(&result) {
            self.commit_binding_types(captured);
        }
        result
    }

    /// Observe the installed value, before lowering can erase or rename it.
    pub(super) fn record_binding(&mut self, binding: &BindingName, ty: &Type) {
        if let Some(types) = &mut self.binding_types {
            types.record(&binding.location, ty);
        }
    }

    pub(super) fn record_specialization_use(&mut self, name: &str) {
        if self.observes_bindings() {
            self.decls
                .record_calls([Dependency::Function(name.to_owned())]);
        }
    }

    /// A specialized function's caller determines whether its types count.
    pub(super) fn finish_binding_types(&mut self, owner: &'m str) {
        if let Some(types) = self.binding_types.take()
            && let Some(bindings) = &mut self.decls.observations.borrow_mut().bindings
        {
            if let Some(spec) = self.function_spec {
                bindings.pending.insert(spec.name.clone(), (owner, types));
            } else {
                let calls = bindings.merge_body(owner, types);
                bindings.commit_calls(calls);
            }
        }
    }
}
