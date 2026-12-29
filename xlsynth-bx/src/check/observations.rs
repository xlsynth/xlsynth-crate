// SPDX-License-Identifier: Apache-2.0

//! Keep source observations from committed checks separate from the private
//! elaborations used to answer inference questions.

use super::{BodyChecker, Declarations};
use crate::ast::{BindingName, BodySpans, EnumDef, StructDef, Type};
use crate::bx_import::{LinkedSources, library_subject};
use crate::editor::EditorBindingTypes;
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
}

impl<'m> EditorObservations<'m> {
    /// Consume each specialization once, on its first committed use.
    fn commit(&mut self, owner: &'m str, body: BindingTypes) {
        let mut work = vec![(owner, body)];
        while let Some((owner, mut types)) = work.pop() {
            for name in std::mem::take(&mut types.callees) {
                if let Some(callee) = self.pending.remove(&name) {
                    work.push(callee);
                }
            }
            self.modules
                .entry(library_subject(owner))
                .or_default()
                .merge(types);
        }
    }
}

/// A name can be checked repeatedly in different specializations or lanes.
/// Once the types disagree, no subsequent observation can disambiguate it.
#[derive(Default)]
pub(super) struct BindingTypes {
    locals: BTreeMap<usize, Option<Type>>,
    callees: BTreeSet<String>,
}

impl BindingTypes {
    fn record(&mut self, token: usize, ty: &Type) {
        self.locals
            .entry(token)
            .and_modify(|prior| {
                if prior.as_ref() != Some(ty) {
                    *prior = None;
                }
            })
            .or_insert_with(|| Some(ty.clone()));
    }

    /// Merge a completed body without copying its types.
    fn merge(&mut self, other: Self) {
        self.callees.extend(other.callees);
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
            editor.binding_types.insert(file(subject), types.locals);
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
    /// Only the actual body pass opts in. Fresh checkers created for scalar
    /// probes, signature resolution and abstract callbacks do not collect.
    pub(super) fn begin_binding_types(&mut self) {
        if self.decls.observations.borrow().bindings.is_some() {
            self.binding_types = Some(BindingTypes::default());
        }
    }

    /// Stage local types alongside a result that may be deferred or discarded.
    pub(super) fn capture_binding_types<T>(
        &mut self,
        check: impl FnOnce(&mut Self) -> T,
    ) -> (T, Option<BindingTypes>) {
        // Even a module constant with no tracked locals can tentatively
        // instantiate a function whose body has tracked locals.
        if self.decls.observations.borrow().bindings.is_none() {
            return (check(self), None);
        }
        let outer = self.binding_types.replace(BindingTypes::default());
        let result = check(self);
        let captured = std::mem::replace(&mut self.binding_types, outer);
        (result, captured)
    }

    /// Keep the bindings when the checker consumes their result.
    pub(super) fn commit_binding_types(&mut self, captured: Option<BindingTypes>) {
        let Some(captured) = captured else {
            return;
        };
        if let Some(types) = &mut self.binding_types {
            types.merge(captured);
        } else {
            for name in captured.callees {
                self.record_specialization_use(&name);
            }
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
        if let Some(types) = &mut self.binding_types
            && let Some(site) = binding.location.as_ref()
        {
            types.record(site.name_token, ty);
        }
    }

    /// Record cache hits as well as new specializations. Calls outside a body
    /// (e.g. a module constant) have no enclosing attempt to wait for.
    pub(super) fn record_specialization_use(&mut self, name: &str) {
        if let Some(types) = &mut self.binding_types {
            types.callees.insert(name.to_owned());
        } else if let Some(bindings) = &mut self.decls.observations.borrow_mut().bindings
            && let Some((owner, types)) = bindings.pending.remove(name)
        {
            bindings.commit(owner, types);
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
                bindings.commit(owner, types);
            }
        }
    }
}
