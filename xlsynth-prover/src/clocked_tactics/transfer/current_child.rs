// SPDX-License-Identifier: Apache-2.0

//! Read an indexed history family at the watched and consumer-selected
//! indices of a single parent sample.

use std::collections::BTreeMap;

use xlsynth_pir::ir::Type;
use xlsynth_pir::ir_builder::{BValue, FnBuilder};

use super::{FrameBudget, Simulation, Symbols, build_error, typed_value};
use crate::clocked_tactics::index_domain::validity;
use crate::clocked_tactics::rules::CurrentChild;
use crate::clocked_tactics::terms::{Bindings, ProofExpr};

/// A terminal UseCurrentChild leaf reads at most two histories on one trace.
/// It reuses the watched history when the indices agree. At a different index,
/// the history is arbitrary subject to that index's established match.
pub(super) struct SelectedHistory {
    watched_index: BValue,
    other: Bindings,
}

impl SelectedHistory {
    /// Declare the additional history before the builder emits body nodes.
    /// Sibling leaves quantify these parameters independently.
    pub(super) fn declare(
        builder: &mut FnBuilder,
        symbols: &Symbols,
        types: &BTreeMap<String, Type>,
        budget: &mut usize,
    ) -> Result<Self, String> {
        *budget = budget
            .checked_sub(types.len())
            .ok_or("indexed history exceeds symbolic work limit")?;
        let mut other = Bindings::new();
        for (slot, (name, ty)) in types.iter().enumerate() {
            let value = builder
                .param(&format!("selected_history_{slot}"), ty.clone())
                .map_err(build_error)?;
            other.insert(format!("history.{name}"), value);
        }
        let watched_index = builder
            .tuple(&symbols.indices.values().copied().collect::<Vec<_>>())
            .map_err(build_error)?;
        Ok(Self {
            watched_index,
            other,
        })
    }

    /// Bind every history slot at the consumer's index tuple.
    fn bind(
        &self,
        builder: &mut FnBuilder,
        indices: &Bindings,
        bindings: &mut Bindings,
        budget: &mut usize,
    ) -> Result<(), String> {
        *budget = budget
            .checked_sub(self.other.len().saturating_add(2))
            .ok_or("indexed history exceeds symbolic work limit")?;
        let key = builder
            .tuple(&indices.values().copied().collect::<Vec<_>>())
            .map_err(build_error)?;
        let same = builder.eq(key, self.watched_index).map_err(build_error)?;
        for (name, &other) in &self.other {
            let value = bindings
                .get_mut(name)
                .ok_or_else(|| format!("missing watched {name}"))?;
            *value = builder
                .select(same, &[other, *value], None)
                .map_err(build_error)?;
        }
        Ok(())
    }
}

/// Terms available to a selected child on the watched child's current edge.
/// The physical reset pin is shared even when mapped data inputs differ.
pub(super) struct SelectionScope<'a> {
    pub selectors: &'a Bindings,
    pub current: &'a Bindings,
    pub reset: Option<BValue>,
    pub history: Option<&'a SelectedHistory>,
}

impl Simulation<'_> {
    /// Instantiate the joint induction hypothesis at an index selected on
    /// this parent sample. Rule compilation checks the domain and input
    /// admissibility before using the independently proved child observation.
    pub(super) fn instantiate_current_child(
        &self,
        builder: &mut FnBuilder,
        operands: &BTreeMap<String, ProofExpr>,
        scope: &SelectionScope<'_>,
        budget: &mut FrameBudget,
    ) -> Result<CurrentChild, String> {
        let formals = &self.plan.indices;
        if formals.is_empty() {
            return Err("UseCurrentChild requires an indexed transfer".into());
        }
        if !formals.keys().eq(operands.keys()) {
            return Err(format!(
                "expected indices {:?}, got {:?}",
                formals.keys().collect::<Vec<_>>(),
                operands.keys().collect::<Vec<_>>()
            ));
        }
        let mut indices = Bindings::new();
        for (name, expr) in operands {
            let key = format!("index.{name}");
            // The watched formal and its selected actual have the same IR type.
            let ty = builder
                .get_type(scope.current[&key])
                .map_err(build_error)?
                .clone();
            indices.insert(
                key.clone(),
                typed_value(
                    expr,
                    &ty,
                    builder,
                    self.parent.hardware(),
                    scope.selectors,
                    &key,
                )?,
            );
        }
        let valid = validity(builder, self.parent.hardware(), formals, &indices)?;
        let mut mapped = scope.current.clone();
        if !self.plan.history.is_empty() {
            scope.history.ok_or("missing selected history")?.bind(
                builder,
                &indices,
                &mut mapped,
                &mut budget.remaining,
            )?;
        }
        mapped.extend(indices);
        let matched = self.matches(builder, &mapped)?;
        let child = self.child_sample(builder, &mapped, scope.reset, false, budget)?;
        Ok(CurrentChild {
            valid,
            matched,
            legal: child.legal,
            observation: child.property,
        })
    }
}
