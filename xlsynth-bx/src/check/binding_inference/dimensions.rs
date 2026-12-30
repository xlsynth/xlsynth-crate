// SPDX-License-Identifier: Apache-2.0

//! Solve the independent signedness and width constraints of inferred bit
//! types.

use std::collections::BTreeMap;
use std::ops::Range;
use std::rc::Rc;

use super::calls::{
    DeferredApplication, DeferredApplications, FoldRecordFields, resolve_nominal_leaves,
};
use super::lattice::{BitConstraints, Constraint};
use super::{BindingInference, InferredLiteral, Member, Refinements, Term};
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

/// The meet is order-independent. Keep the first distinct exact witnesses
/// separately for provisional branch selection and ordered diagnostics.
#[derive(Default)]
struct Evidence<T> {
    fact: Constraint<T>,
    first: Option<T>,
    conflict: Option<T>,
}

/// Equality classes for one component of a type. All joins precede evidence
/// collection; width classes can include array lengths as well as bit widths.
struct Dimension<T> {
    parents: Vec<usize>,
    evidence: BTreeMap<usize, Evidence<T>>,
}

impl<T: Copy + Ord + Default + std::fmt::Display> Dimension<T> {
    fn new(count: usize) -> Self {
        Self {
            parents: (0..count).collect(),
            evidence: BTreeMap::new(),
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

    fn constrain(&mut self, i: usize, fact: Constraint<T>) {
        let root = self.root(i);
        let evidence = self.evidence.entry(root).or_default();
        evidence.fact = evidence.fact.meet(fact);
        if let Constraint::Exact(value) = fact
            && *evidence.first.get_or_insert(value) != value
        {
            evidence.conflict.get_or_insert(value);
        }
    }

    fn fix(&mut self, i: usize, value: T) {
        self.constrain(i, Constraint::Exact(value));
    }

    /// A retry may discard the arm that caused a conflict. Continue probing
    /// with its first witness until the selected constraints have stabilized.
    fn provisional(&mut self, i: usize) -> Constraint<T> {
        let root = self.root(i);
        let Some(evidence) = self.evidence.get(&root) else {
            return Constraint::Top;
        };
        match (evidence.fact, evidence.first) {
            (Constraint::Bottom, Some(first)) => Constraint::Exact(first),
            (fact, _) => fact,
        }
    }

    fn check(&mut self, i: usize, name: &str, component: &str) -> Result<(), String> {
        let root = self.root(i);
        if let Some(Evidence {
            first: Some(a),
            conflict: Some(b),
            ..
        }) = self.evidence.get(&root)
        {
            return Err(format!(
                "conflicting {component} for inferred binding '{name}': {a} and {b}"
            ));
        }
        Ok(())
    }
}

/// Sharing a width does not imply sharing signedness (e.g. smulp returns
/// unsigned partial products at the width of its signed inputs).
struct Dimensions {
    sign: Dimension<bool>,
    width: Dimension<usize>,
}

impl Dimensions {
    fn provisional_bits(&mut self, root: usize) -> BitConstraints {
        BitConstraints::from_dimensions(self.sign.provisional(root), self.width.provisional(root))
    }

    /// Collect all sign requirements before choosing the width bound each
    /// literal contributes to its independently shared width class.
    fn constrain_literals(
        &mut self,
        classes: impl Iterator<Item = (usize, BitConstraints)> + Clone,
    ) {
        for (root, bits) in classes.clone() {
            self.sign.constrain(root, bits.signed);
        }
        for (root, bits) in classes {
            let signed = self.sign.provisional(root).default_value().unwrap_or(false);
            self.width.constrain(root, bits.width(signed));
        }
    }
}

/// The literal minima from one full type class and whether a separate
/// expression contributed to those minima. An isolated initializer keeps
/// ordinary BX defaulting.
struct Bounds {
    literals: BitConstraints,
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
            .filter_map(|&input| {
                width
                    .provisional(input)
                    .default_value()
                    .map(|size| (input, size))
            })
            .collect();
        while let Some((input, size)) = pending.pop() {
            for (output, builtin) in dependents.remove(&input).unwrap_or_default() {
                let computed = builtin.result_width(size)?;
                if !width.provisional(output).is_exact() && dependents.contains_key(&output) {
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
        solved: &mut Option<&mut Dimensions>,
        imports: &mut NominalTypeUse<'_>,
        depth: usize,
        remaining: &mut usize,
    ) -> Option<Type> {
        if depth == 0 || *remaining == 0 {
            return None;
        }
        *remaining -= 1;
        let root = self.root(term).0;
        if let Some(ty) = self.nodes[root].shape.nominal() {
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
        if let Some(arity) = self.nodes[root].shape.arity() {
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
                Some(dims) => dims.width.provisional(root).default_value()?,
                None => self.nodes[root].shape.array_size()?,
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
            Some(dims) => dims.provisional_bits(root).default_type(),
            None => Some(self.anchors[self.nodes[root].anchor?].1.clone()),
        }
    }

    /// Specialize an open constructor from the field types established across
    /// the seed and callback, using the ordinary struct parameter binding
    /// rules.
    fn fold_record_type(
        &mut self,
        root: usize,
        solved: &mut Option<&mut Dimensions>,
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
        self.nodes[root].shape.set_nominal(ty.clone());
        Some(ty)
    }

    /// Solve exact width and signedness evidence before applying literal
    /// defaults.
    fn exact_dimensions(&mut self) -> Dimensions {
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
                && let Some(length) = node.shape.array_size()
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

        Dimensions { sign, width }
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
        let mut dims = self.exact_dimensions();
        let root = self.root(term).0;
        let mut minima = BTreeMap::<usize, BitConstraints>::new();
        for (leaf, text) in std::mem::take(&mut self.fold_iterable_literals) {
            let facts = minima.entry(self.root(leaf).0).or_default();
            *facts = facts.meet(BitConstraints::literal(&LiteralWidth::parse(&text)?));
        }
        if self.nodes[root].shape.arity().is_some()
            || self.nodes[root].shape.is_array()
            || self.record_applications.contains_key(&root)
        {
            for index in seed_literals {
                let (leaf, ref text, _) = self.bounds[index];
                let literal = LiteralWidth::parse(text)?;
                let facts = minima.entry(self.root(leaf).0).or_default();
                *facts = facts.meet(BitConstraints::literal(&literal));
            }
        }
        dims.constrain_literals(minima.iter().map(|(&root, &bits)| (root, bits)));
        self.propagate_builtin_widths(&mut dims.width)?;
        let mut remaining = crate::check::MAX_TYPE_SIZE;
        let mut dependencies = DeferredApplications::new();
        let Some(ty) = self.term_type(
            term,
            &mut Some(&mut dims),
            &mut NominalTypeUse::Fold(&mut dependencies),
            crate::check::MAX_ELABORATION_DEPTH,
            &mut remaining,
        ) else {
            return Ok(None);
        };
        self.resolve_result_type(ty, &dependencies)
    }

    /// Capture only established types, including fully bound imports whose
    /// nominal identity has not yet been registered in the live checker.
    pub(super) fn constant_type(&mut self, term: Term) -> Option<Type> {
        let mut remaining = self.remaining_constant_types;
        let mut dependencies = DeferredApplications::new();
        let ty = if self.declarations.is_some() {
            self.record_argument_type(term, &mut remaining, &mut dependencies)
        } else {
            self.known_type(term, &mut remaining)
        };
        self.remaining_constant_types = remaining;
        self.resolve_result_type(ty?, &dependencies).ok().flatten()
    }

    /// Validate the entire result privately before committing nominal types.
    fn resolve_result_type(
        &mut self,
        mut ty: Type,
        dependencies: &DeferredApplications,
    ) -> Result<Option<Type>, String> {
        if !dependencies.is_empty() {
            if !self.probe_result_nominals(&ty, dependencies) {
                return Ok(None);
            }
            if !self.fold_import_probe_only {
                let mut checker =
                    BodyChecker::new(self.decls, self.resolver, self.structs, BodyKind::Function);
                checker.function_registry = self.functions.as_deref_mut();
                resolve_nominal_leaves(
                    &mut ty,
                    dependencies,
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
        let mut dims = self.exact_dimensions();
        self.propagate_builtin_widths(&mut dims.width)?;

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
                &mut Some(&mut dims),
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
                literals: BitConstraints::default(),
                first_owner: origin,
                separate: false,
                first_minimum: minimum,
                different_minima: false,
            });
            bounds.separate |= origin != bounds.first_owner;
            bounds.different_minima |= minimum != bounds.first_minimum;
            bounds.literals = bounds.literals.meet(BitConstraints::literal(&literal));
        }
        dims.constrain_literals(classes.iter().map(|(&root, b)| (root, b.literals)));
        // Propagate exact evidence before falling back to literal minima. A
        // newly selected arm may determine another guard's operand type.
        let mut defaults = BTreeMap::new();
        for (site, (term, observed)) in std::mem::take(&mut self.probe_inputs) {
            let root = self.root(term).0;
            let facts = dims.provisional_bits(root);
            if let Some(ty) = facts.default_type() {
                if observed.as_ref().and_then(bits) == bits(&ty) {
                    solved.probe_types.insert(site, ty);
                } else if facts.concrete_type().is_some() {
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
            let facts = dims.provisional_bits(root);
            if (needs_exact_type || self.nodes[root].range_bound) && facts.concrete_type().is_none()
            {
                continue;
            }
            dims.sign.check(root, &name, "signedness")?;
            dims.width.check(root, &name, "widths")?;
            let bounds = &classes[&root];
            let ty = facts
                .default_type()
                .expect("literal supplies both dimensions");
            if !bounds.literals.fits(&ty) {
                return Err(format!(
                    "integer literal in inferred binding '{name}' does not fit in {ty}"
                ));
            }
            if (bounds.separate && bounds.different_minima)
                || facts.has_exact_dimension()
                || bounds.literals.default_type().as_ref() != Some(&ty)
            {
                solved.literals.insert(site, ty);
            }
        }
        for (initializer, term) in std::mem::take(&mut self.contextual_calls) {
            if let Some(ty) = self.term_type(
                term,
                &mut Some(&mut dims),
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

#[cfg(test)]
mod tests {
    use super::{Dimension, Dimensions};
    use crate::ast::Type;
    use crate::check::binding_inference::lattice::{BitConstraints, Constraint};
    use crate::infer_literal::LiteralWidth;

    #[test]
    fn signedness_can_raise_another_width_minimum() -> Result<(), String> {
        // The decimal shares signedness with -1, but width with an unsigned
        // operand. Both widths must include the decimal's extra sign bit.
        let literals = [
            (0, BitConstraints::literal(&LiteralWidth::parse("255")?)),
            (1, BitConstraints::literal(&LiteralWidth::parse("-1")?)),
            (2, BitConstraints::literal(&LiteralWidth::parse("0xff")?)),
        ];
        for order in [literals, [literals[2], literals[1], literals[0]]] {
            let mut dims = Dimensions {
                sign: Dimension::new(3),
                width: Dimension::new(3),
            };
            dims.sign.join(0, 1);
            dims.width.join(0, 2);
            dims.sign.fix(2, false);
            dims.constrain_literals(order.into_iter());
            assert_eq!(
                dims.provisional_bits(0).default_type(),
                Some(Type::Bits {
                    signed: true,
                    width: 9
                })
            );
            let other = dims.provisional_bits(2);
            assert_eq!(other.concrete_type(), None);
            assert_eq!(other.default_type(), Some(Type::unsigned(9)));
        }
        Ok(())
    }

    #[test]
    fn conflicts_keep_diagnostic_order_without_changing_the_meet() {
        let mut width = Dimension::new(1);
        width.fix(0, 16);
        width.constrain(0, Constraint::AtLeast(17));
        assert_eq!(width.provisional(0), Constraint::Exact(16));
        width.fix(0, 8);
        width.fix(0, 32);
        assert_eq!(width.evidence[&0].fact, Constraint::Bottom);
        assert_eq!(width.provisional(0), Constraint::Exact(16));
        assert_eq!(
            width.check(0, "x", "widths").unwrap_err(),
            "conflicting widths for inferred binding 'x': 16 and 8"
        );
    }
}
