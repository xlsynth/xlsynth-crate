// SPDX-License-Identifier: Apache-2.0

//! Solve the independent signedness and width constraints of inferred bit
//! types.

use std::collections::BTreeMap;
use std::ops::Range;
use std::rc::Rc;

use super::calls::{
    DeferredApplication, DeferredApplications, FoldRecordFields, resolve_nominal_leaves,
};
use super::{BindingInference, InferredLiteral, Member, Refinements, Term, minima::Minima};
use crate::ast::{Expr, Type};
use crate::check::{BodyChecker, BodyKind, builtin_calls::BuiltinWidth};
use crate::infer_literal::LiteralWidth;
use crate::typed::bits;

/// The width of a builtin result after its input acquires an exact width.
pub(super) struct BuiltinWidthConstraint {
    pub(super) input: Term,
    pub(super) output: Term,
    pub(super) builtin: BuiltinWidth,
}

/// Equality classes for one component of a bit type, with exact and minimum
/// evidence.
struct Dimension<T> {
    parents: Vec<usize>,
    fixed: BTreeMap<usize, (T, Option<T>)>,
    minima: BTreeMap<usize, T>,
}

impl<T: Copy + Ord + std::fmt::Display> Dimension<T> {
    fn new(count: usize) -> Self {
        Self {
            parents: (0..count).collect(),
            fixed: BTreeMap::new(),
            minima: BTreeMap::new(),
        }
    }

    fn root(&mut self, mut i: usize) -> usize {
        while self.parents[i] != i {
            self.parents[i] = self.parents[self.parents[i]];
            i = self.parents[i];
        }
        i
    }

    fn join(&mut self, a: usize, b: usize) {
        let a = self.root(a);
        let b = self.root(b);
        self.parents[a.max(b)] = a.min(b);
    }

    fn fix(&mut self, i: usize, value: T) {
        let root = self.root(i);
        let (first, conflict) = self.fixed.entry(root).or_insert((value, None));
        if *first != value {
            conflict.get_or_insert(value);
        }
    }

    fn require(&mut self, i: usize, value: T) {
        let root = self.root(i);
        self.minima
            .entry(root)
            .and_modify(|v| *v = (*v).max(value))
            .or_insert(value);
    }

    fn value(&mut self, i: usize) -> Option<T> {
        let root = self.root(i);
        self.fixed
            .get(&root)
            .map(|(v, _)| *v)
            .or_else(|| self.minima.get(&root).copied())
    }

    fn check(&mut self, i: usize, name: &str, component: &str) -> Result<(), String> {
        let root = self.root(i);
        if let Some((a, Some(b))) = self.fixed.get(&root) {
            return Err(format!(
                "conflicting {component} for inferred binding '{name}': {a} and {b}"
            ));
        }
        Ok(())
    }
}

/// The literal minima from one full type class and whether a separate
/// expression contributed to those minima. An isolated initializer keeps
/// ordinary BX defaulting.
struct Bounds {
    minima: Minima,
    first_owner: (Option<*const Expr>, Option<Term>),
    separate: bool,
    first_minimum: (bool, usize),
    different_minima: bool,
}

/// Choose the resolver whose nominal identities may appear in a recovered type.
enum NominalTypeUse<'a> {
    Live,
    /// Recover a fold's carry, including an open record whose fields have
    /// acquired their types from the callback.
    Fold(&'a mut DeferredApplications),
    SourceAnnotation,
    ScalarProbe(&'a mut bool),
    Capture(&'a mut super::calls::DeferredApplications),
}

/// Set lower bounds on signedness before deriving the matching width for each
/// literal class. Exact dimensions retain precedence over these defaults.
fn apply_literal_minima<'a>(
    sign: &mut Dimension<bool>,
    width: &mut Dimension<usize>,
    classes: impl Iterator<Item = (usize, &'a Minima)> + Clone,
) {
    for (root, minima) in classes.clone() {
        sign.require(root, minima.requires_signed());
    }
    for (root, minima) in classes {
        let signed = sign.value(root).unwrap_or(false);
        width.require(root, minima.width_for(signed));
    }
}

impl BindingInference<'_, '_> {
    /// Propagate available input widths through builtin calls after all uses
    /// have unified. Each dependent call is visited once, including nested
    /// calls.
    fn propagate_builtin_widths(&mut self, width: &mut Dimension<usize>) -> Result<(), String> {
        let mut dependents: BTreeMap<usize, Vec<(usize, BuiltinWidth)>> = BTreeMap::new();
        for constraint in std::mem::take(&mut self.builtin_widths) {
            let input = width.root(self.root(constraint.input).0);
            let output = width.root(self.root(constraint.output).0);
            dependents
                .entry(input)
                .or_default()
                .push((output, constraint.builtin));
        }
        let mut pending: Vec<_> = dependents
            .keys()
            .filter_map(|&input| width.value(input).map(|size| (input, size)))
            .collect();
        while let Some((input, size)) = pending.pop() {
            for (output, builtin) in dependents.remove(&input).unwrap_or_default() {
                let computed = builtin.result_width(size)?;
                if !width.fixed.contains_key(&output) && dependents.contains_key(&output) {
                    pending.push((output, computed));
                }
                width.fix(output, computed);
            }
        }
        Ok(())
    }

    /// Materialize the known type of a data argument before elaborating its
    /// callee's constexpr defaults and dependent annotations.
    pub(super) fn known_type(&mut self, term: Term, remaining: &mut usize) -> Option<Type> {
        self.term_type(
            term,
            &mut None,
            &mut NominalTypeUse::Live,
            crate::check::MAX_ELABORATION_DEPTH,
            remaining,
        )
    }

    /// Recover a captured type in the resolver used to check a constexpr
    /// operand.
    pub(super) fn scalar_probe_type(
        &mut self,
        term: Term,
        remaining: &mut usize,
        private: &mut bool,
    ) -> Option<Type> {
        self.term_type(
            term,
            &mut None,
            &mut NominalTypeUse::ScalarProbe(private),
            crate::check::MAX_ELABORATION_DEPTH,
            remaining,
        )
    }

    /// Capture bound record arguments while retaining any nominal imports for
    /// the consuming checker.
    pub(super) fn record_argument_type(
        &mut self,
        term: Term,
        remaining: &mut usize,
        dependencies: &mut super::calls::DeferredApplications,
    ) -> Option<Type> {
        self.term_type(
            term,
            &mut None,
            &mut NominalTypeUse::Capture(dependencies),
            crate::check::MAX_ELABORATION_DEPTH,
            remaining,
        )
    }

    /// Reconstruct a complete type from concrete anchors or the solved
    /// dimensions of a context-dependent result.
    fn term_type(
        &mut self,
        term: Term,
        solved: &mut Option<(&mut Dimension<bool>, &mut Dimension<usize>)>,
        imports: &mut NominalTypeUse<'_>,
        depth: usize,
        remaining: &mut usize,
    ) -> Option<Type> {
        if depth == 0 || *remaining == 0 {
            return None;
        }
        *remaining -= 1;
        let root = self.root(term).0;
        if let Some(ty) = &self.nodes[root].nominal {
            return Some(ty.clone());
        }
        if let Some(ty) = self.materialize_record(root) {
            return Some(ty);
        }
        if let Some(application) = self.deferred_applications.get(&root) {
            match imports {
                NominalTypeUse::Fold(dependencies) | NominalTypeUse::Capture(dependencies) => {
                    dependencies.insert(application.alias.clone(), application.clone());
                    return Some(Type::Named(application.alias.clone()));
                }
                NominalTypeUse::SourceAnnotation => {
                    return Some(Type::Named(application.alias.clone()));
                }
                NominalTypeUse::ScalarProbe(private) => {
                    **private = true;
                    return self.probe_deferred_application(root);
                }
                NominalTypeUse::Live => {
                    // Speculative imports have no nominal identity in the live
                    // resolver.
                }
            }
        }
        if let NominalTypeUse::Fold(dependencies) = imports
            && self.record_applications.contains_key(&root)
        {
            return self.fold_record_type(root, solved, dependencies, depth, remaining);
        }
        if let Some(arity) = self.nodes[root].arity {
            if arity > *remaining {
                return None;
            }
            let mut fields = Vec::with_capacity(arity);
            for index in 0..arity {
                let term = *self.nodes[root].members.get(&Member::Tuple(index))?;
                fields.push(self.term_type(term, solved, imports, depth - 1, remaining)?);
            }
            return Some(Type::Tuple(fields));
        }
        if let Some(&term) = self.nodes[root].members.get(&Member::Element) {
            let size = match solved {
                Some((_, width)) => width.value(root)?,
                None => self.nodes[root].array_size?,
            };
            let element = self.term_type(term, solved, imports, depth - 1, remaining)?;
            return Some(Type::Array {
                size,
                element: Box::new(element),
            });
        }
        match solved {
            Some(_)
                if matches!(imports, NominalTypeUse::Fold(_))
                    && let Some(anchor) = self.nodes[root].anchor =>
            {
                // Preserve bool inside a nominal argument such as Box<bool>.
                Some(self.anchors[anchor].1.clone())
            }
            Some((sign, width)) => Some(Type::Bits {
                signed: sign.value(root)?,
                width: width.value(root)?,
            }),
            None => Some(self.anchors[self.nodes[root].anchor?].1.clone()),
        }
    }

    /// Specialize an open constructor from the field types established across
    /// the seed and callback, using the ordinary struct parameter binding
    /// rules.
    fn fold_record_type(
        &mut self,
        root: usize,
        solved: &mut Option<(&mut Dimension<bool>, &mut Dimension<usize>)>,
        dependencies: &mut DeferredApplications,
        depth: usize,
        remaining: &mut usize,
    ) -> Option<Type> {
        // Remove the pending application while traversing its fields so a
        // cyclic constraint cannot recursively request the same application.
        let application = self.record_applications.remove(&root)?;
        let template = application.declaration;
        let mut record_dependencies = application.argument_dependencies;
        let mut fields = Vec::new();
        for (index, field) in template.fields.iter().enumerate() {
            let member = Member::Field(field.name.clone());
            if let Some(&term) = self.nodes[root].members.get(&member)
                && let Some(ty) = self.term_type(
                    term,
                    solved,
                    &mut NominalTypeUse::Fold(&mut record_dependencies),
                    depth - 1,
                    remaining,
                )
            {
                fields.push((index, ty));
            }
        }
        let fields = FoldRecordFields {
            name: template.name.clone(),
            arguments: application.arguments,
            fields,
        };
        // With a private nominal in this graph, nested BX records must also
        // be reproducible in whichever resolver checks the complete result.
        if !self.deferred_applications.is_empty() {
            let alias = format!("$inferred_fold_record_{root}");
            let application = Rc::new(DeferredApplication::fold_record(
                alias.clone(),
                fields,
                record_dependencies,
            ));
            self.deferred_applications
                .insert(root, Rc::clone(&application));
            dependencies.insert(alias.clone(), application);
            return Some(Type::Named(alias));
        }
        let mut checker =
            BodyChecker::new(self.decls, self.resolver, self.structs, BodyKind::Function);
        checker.function_registry = self.functions.as_deref_mut();
        let ty = fields
            .resolve_in(
                &mut checker,
                &record_dependencies,
                &mut BTreeMap::new(),
                depth,
            )
            .ok()?;
        self.nodes[root].nominal = Some(ty.clone());
        Some(ty)
    }

    /// Solve exact width and signedness evidence before applying literal
    /// defaults.
    fn exact_dimensions(&mut self) -> (Dimension<bool>, Dimension<usize>) {
        let mut sign = Dimension::new(self.nodes.len());
        let mut width = Dimension::new(self.nodes.len());
        for (a, b) in std::mem::take(&mut self.same_width) {
            width.join(self.root(a).0, self.root(b).0);
        }
        for (a, b) in std::mem::take(&mut self.same_sign) {
            sign.join(self.root(a).0, self.root(b).0);
        }
        for (i, node) in self.nodes.iter().enumerate() {
            if node.parent == Term(i)
                && let Some(length) = node.array_size
            {
                width.fix(i, length);
            }
        }
        for index in 0..self.anchors.len() {
            let (term, ref ty) = self.anchors[index];
            if let Some((s, w)) = bits(ty) {
                let root = self.root(term).0;
                sign.fix(root, s);
                width.fix(root, w);
            }
        }
        for (term, s, w) in std::mem::take(&mut self.partial_bits) {
            let root = self.root(term).0;
            if let Some(s) = s {
                sign.fix(root, s);
            }
            if let Some(w) = w {
                width.fix(root, w);
            }
        }

        (sign, width)
    }

    /// Recover the type of an open fold accumulator from exact callback
    /// constraints.
    pub(super) fn exact_type(self, term: Term) -> Result<Option<Type>, String> {
        self.fold_type(term, 0..0)
    }

    /// Default unconstrained literal leaves only while materializing an
    /// aggregate seed, after the callback has supplied its exact constraints.
    pub(super) fn fold_type(
        mut self,
        term: Term,
        seed_literals: Range<usize>,
    ) -> Result<Option<Type>, String> {
        let (mut sign, mut width) = self.exact_dimensions();
        let root = self.root(term).0;
        let mut minima = BTreeMap::<usize, Minima>::new();
        for (leaf, text) in std::mem::take(&mut self.fold_iterable_literals) {
            minima
                .entry(self.root(leaf).0)
                .or_default()
                .include(&LiteralWidth::parse(&text)?);
        }
        if self.nodes[root].arity.is_some()
            || self.nodes[root].members.contains_key(&Member::Element)
            || self.record_applications.contains_key(&root)
        {
            for index in seed_literals {
                let (leaf, ref text, _) = self.bounds[index];
                let literal = LiteralWidth::parse(text)?;
                minima
                    .entry(self.root(leaf).0)
                    .or_default()
                    .include(&literal);
            }
        }
        apply_literal_minima(
            &mut sign,
            &mut width,
            minima.iter().map(|(&root, m)| (root, m)),
        );
        self.propagate_builtin_widths(&mut width)?;
        let mut remaining = crate::check::MAX_TYPE_SIZE;
        let mut dependencies = DeferredApplications::new();
        let Some(mut ty) = self.term_type(
            term,
            &mut Some((&mut sign, &mut width)),
            &mut NominalTypeUse::Fold(&mut dependencies),
            crate::check::MAX_ELABORATION_DEPTH,
            &mut remaining,
        ) else {
            return Ok(None);
        };
        if !dependencies.is_empty() {
            if !self.probe_fold_nominals(&ty, &dependencies) {
                return Ok(None);
            }
            if !self.fold_import_probe_only {
                let mut checker =
                    BodyChecker::new(self.decls, self.resolver, self.structs, BodyKind::Function);
                checker.function_registry = self.functions.as_deref_mut();
                resolve_nominal_leaves(
                    &mut ty,
                    &dependencies,
                    &mut checker,
                    &mut BTreeMap::new(),
                    crate::check::MAX_ELABORATION_DEPTH,
                )?;
            }
        }
        Ok(Some(ty))
    }

    pub(super) fn refinements(mut self) -> Result<Refinements, String> {
        if self.record_work > crate::check::MAX_TYPE_SIZE {
            return Err(format!(
                "record field inference exceeds the expansion limit of {}",
                crate::check::MAX_TYPE_SIZE
            ));
        }
        let mut solved = Refinements::default();
        if self.literals.is_empty() && self.contextual_calls.is_empty() {
            return Ok(solved);
        }
        self.finish_native_probes(&mut solved);
        let (mut sign, mut width) = self.exact_dimensions();
        self.propagate_builtin_widths(&mut width)?;

        // A generic call may need a later argument or result use to
        // supply its full type. Finish these probes before inserting
        // literal minima, which alone cannot choose the specialization.
        let mut remaining = crate::check::MAX_TYPE_SIZE;
        for (site, term) in std::mem::take(&mut self.exact_witness_probes) {
            if solved.probe_types.contains_key(&site) {
                // A nested call's result can also witness its enclosing call's
                // input.
                continue;
            }
            if let Some(ty) = self.term_type(
                term,
                &mut Some((&mut sign, &mut width)),
                &mut NominalTypeUse::Live,
                crate::check::MAX_ELABORATION_DEPTH,
                &mut remaining,
            ) {
                solved.retry_selectors |= self.prior_probe_types.get(&site) != Some(&ty);
                solved.probe_types.insert(site, ty);
            }
        }

        let mut classes = BTreeMap::new();
        for (term, text, origin) in std::mem::take(&mut self.bounds) {
            let root = self.root(term).0;
            let origin = (origin, self.initial_classes.get(&term.0).copied());
            let literal = LiteralWidth::parse(&text)?;
            let minimum = (literal.negative, literal.width);
            let bounds = classes.entry(root).or_insert_with(|| Bounds {
                minima: Minima::default(),
                first_owner: origin,
                separate: false,
                first_minimum: minimum,
                different_minima: false,
            });
            bounds.separate |= origin != bounds.first_owner;
            bounds.different_minima |= minimum != bounds.first_minimum;
            bounds.minima.include(&literal);
        }
        apply_literal_minima(
            &mut sign,
            &mut width,
            classes.iter().map(|(&root, b)| (root, &b.minima)),
        );
        // Propagate exact evidence before falling back to literal minima. A
        // newly selected arm may determine another guard's operand type.
        let mut defaults = BTreeMap::new();
        for (site, (term, observed)) in std::mem::take(&mut self.probe_inputs) {
            let root = self.root(term).0;
            if let (Some(s), Some(w)) = (sign.value(root), width.value(root)) {
                let ty = Type::Bits {
                    signed: s,
                    width: w,
                };
                let sign_root = sign.root(root);
                let width_root = width.root(root);
                if observed.as_ref().and_then(bits) == Some((s, w)) {
                    solved.probe_types.insert(site, ty);
                } else if sign.fixed.contains_key(&sign_root)
                    && width.fixed.contains_key(&width_root)
                {
                    solved.probe_types.insert(site, ty);
                    solved.retry_selectors = true;
                } else {
                    defaults.insert(site, ty);
                }
            }
        }
        if !solved.retry_selectors && !defaults.is_empty() {
            solved.probe_types.extend(defaults);
            solved.retry_selectors = true;
        }
        if solved.retry_selectors {
            // A guard checked with a provisional type can select a different
            // arm on the next pass. Diagnose conflicts in the final selection.
            return Ok(solved);
        }
        for InferredLiteral {
            site,
            term,
            binding: name,
            needs_exact_type,
        } in std::mem::take(&mut self.literals)
        {
            let root = self.root(term).0;
            let width_root = width.root(root);
            let sign_root = sign.root(root);
            if needs_exact_type
                && !(width.fixed.contains_key(&width_root) && sign.fixed.contains_key(&sign_root))
            {
                continue;
            }
            sign.check(root, &name, "signedness")?;
            width.check(root, &name, "widths")?;
            let bounds = &classes[&root];
            let s = sign.value(root).unwrap();
            let w = width.value(root).unwrap();
            let ty = Type::Bits {
                signed: s,
                width: w,
            };
            if !bounds.minima.fits(&ty) {
                return Err(format!(
                    "integer literal in inferred binding '{name}' does not fit in {ty}"
                ));
            }
            if (bounds.separate && bounds.different_minima)
                || width.fixed.contains_key(&width_root)
                || sign.fixed.contains_key(&sign_root)
                || w != bounds.minima.width_for(s)
                || s != bounds.minima.requires_signed()
            {
                solved.literals.insert(site, ty);
            }
        }
        for (initializer, term) in std::mem::take(&mut self.contextual_calls) {
            if let Some(ty) = self.term_type(
                term,
                &mut Some((&mut sign, &mut width)),
                &mut NominalTypeUse::SourceAnnotation,
                crate::check::MAX_ELABORATION_DEPTH,
                &mut remaining,
            ) {
                solved.bindings.insert(initializer, ty);
            }
        }
        solved.deferred_applications = self
            .deferred_applications
            .into_values()
            .map(|application| (application.alias.clone(), application))
            .collect();
        Ok(solved)
    }
}
