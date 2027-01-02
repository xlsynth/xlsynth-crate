// SPDX-License-Identifier: Apache-2.0

//! The binding selected by a source name during elaboration. Hardware and
//! constexpr stores describe emitted producers, not additional lexical scopes.

use super::observations::SignatureCalls;
use super::scope::LocalTypeAlias;
use super::{BodyChecker, Type, TypedExpr};
use crate::infer_literal::BindingWidths;
use crate::scoped_bindings::{ScopeMark, ScopedBindings};
use std::ops::Deref;

/// The visible environment and the count used by block literal inference.
/// Keep mutation private so entering a scope never scans all outer names.
#[derive(Default)]
pub(crate) struct LocalBindings {
    bindings: ScopedBindings<LocalBinding>,
    values: usize,
}

impl Deref for LocalBindings {
    type Target = ScopedBindings<LocalBinding>;

    fn deref(&self) -> &Self::Target {
        &self.bindings
    }
}

/// The identity and facts hidden together by the next declaration.
#[derive(Default)]
pub(crate) struct LocalBinding {
    kind: LocalKind,
    pub(super) widths: Option<BindingWidths>,
    pub(super) constant_pattern: bool,
    pub(super) default_calls: Option<SignatureCalls>,
}

/// A declaration can shadow an outer name before its own type is known.
#[derive(Default)]
enum LocalKind {
    #[default]
    Declared,
    /// A function-typed parameter. While checking a default, the name
    /// can be in scope before its signature slot is assigned.
    FunctionParameter(Option<usize>),
    Data(Type),
    Value {
        expr: TypedExpr,
        in_loop: bool,
    },
    Alias(LocalTypeAlias),
}

impl LocalBinding {
    pub(super) fn callback(slot: Option<usize>) -> Self {
        Self {
            kind: LocalKind::FunctionParameter(slot),
            ..Self::default()
        }
    }

    pub(super) fn is_callback(&self) -> bool {
        matches!(self.kind, LocalKind::FunctionParameter(_))
    }

    pub(super) fn callback_index(&self) -> Option<usize> {
        match self.kind {
            LocalKind::FunctionParameter(slot) => slot,
            _ => None,
        }
    }

    pub(super) fn data(ty: Type) -> Self {
        Self {
            kind: LocalKind::Data(ty),
            ..Self::default()
        }
    }

    pub(super) fn value(expr: TypedExpr, in_loop: bool) -> Self {
        Self {
            kind: LocalKind::Value { expr, in_loop },
            ..Self::default()
        }
    }

    pub(super) fn constant(expr: TypedExpr) -> Self {
        Self {
            constant_pattern: true,
            ..Self::value(expr, false)
        }
    }

    pub(super) fn alias(alias: LocalTypeAlias) -> Self {
        Self {
            kind: LocalKind::Alias(alias),
            ..Self::default()
        }
    }

    pub(super) fn expression(&self) -> Option<&TypedExpr> {
        match &self.kind {
            LocalKind::Value { expr, .. } => Some(expr),
            _ => None,
        }
    }

    pub(super) fn as_alias(&self) -> Option<&LocalTypeAlias> {
        match &self.kind {
            LocalKind::Alias(alias) => Some(alias),
            _ => None,
        }
    }

    pub(super) fn data_type(&self) -> Option<&Type> {
        match &self.kind {
            LocalKind::Data(ty) => Some(ty),
            _ => None,
        }
    }
}

impl LocalBindings {
    /// Only materialized values enable scoped literal widening in a block.
    pub(super) fn has_values(&self) -> bool {
        self.values != 0
    }

    fn replaced(count: &mut usize, old: Option<&LocalBinding>, new: Option<&LocalBinding>) {
        *count -= usize::from(old.is_some_and(|b| b.expression().is_some()));
        *count += usize::from(new.is_some_and(|b| b.expression().is_some()));
    }

    pub(super) fn insert(&mut self, name: String, binding: LocalBinding) {
        Self::replaced(&mut self.values, self.bindings.get(&name), Some(&binding));
        self.bindings.insert(name, binding);
    }

    pub(super) fn bind(&mut self, name: String, binding: LocalBinding) {
        Self::replaced(&mut self.values, self.bindings.get(&name), Some(&binding));
        self.bindings.bind(name, binding);
    }

    pub(super) fn remove(&mut self, name: &str) -> Option<LocalBinding> {
        let removed = self.bindings.remove(name);
        Self::replaced(&mut self.values, removed.as_ref(), None);
        removed
    }

    pub(super) fn restore(&mut self, mark: ScopeMark) {
        self.bindings
            .restore_with(mark, |old, new| Self::replaced(&mut self.values, old, new));
    }

    pub(super) fn commit(&mut self, mark: ScopeMark) {
        self.bindings.commit(mark);
    }

    pub(super) fn get_mut(&mut self, name: &str) -> Option<&mut LocalBinding> {
        self.bindings.get_mut(name)
    }

    /// Reserve a name whose annotation or signature is still being checked.
    pub(super) fn reserve(&mut self, name: &str) {
        self.insert(name.to_owned(), LocalBinding::default());
    }

    /// Introduce an earlier formal while replaying a signature or default.
    pub(super) fn reserve_callback(&mut self, name: &str) {
        self.insert(name.to_owned(), LocalBinding::callback(None));
    }

    /// Require a new declaration, rather than a lexical rebinding.
    pub(super) fn declare(&mut self, name: &str) -> Result<(), String> {
        super::require_name(name)?;
        // A register or wire in the block may shadow a callback formal.
        if self.get(name).is_some_and(|b| !b.is_callback()) {
            return Err(format!("duplicate name '{name}'"));
        }
        self.reserve(name);
        Ok(())
    }

    pub(super) fn alias(&self, name: &str) -> Option<&LocalTypeAlias> {
        self.get(name)?.as_alias()
    }

    pub(super) fn is_constant(&self, name: &str) -> bool {
        self.get(name).is_some_and(|b| b.constant_pattern)
    }

    pub(crate) fn is_loop_value(&self, name: &str) -> bool {
        matches!(
            self.get(name).map(|b| &b.kind),
            Some(LocalKind::Value { in_loop: true, .. })
        )
    }

    pub(super) fn function_value(&self, name: &str) -> Option<&TypedExpr> {
        match &self.get(name)?.kind {
            LocalKind::Value {
                expr,
                in_loop: false,
            } => Some(expr),
            _ => None,
        }
    }

    pub(crate) fn widths(&self, name: &str) -> Option<&BindingWidths> {
        self.get(name)?.widths.as_ref()
    }
}

impl BodyChecker<'_, '_> {
    /// Attach literal minima to the binding that owns them, not its spelling.
    pub(super) fn scoped_value(
        &self,
        value: TypedExpr,
        mut widths: Option<BindingWidths>,
    ) -> LocalBinding {
        if let Some(widths) = &mut widths {
            widths.bind_in_scope(self.width_scope());
        }
        LocalBinding {
            widths,
            ..LocalBinding::value(value, self.in_loop_scope())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{LocalBinding, LocalBindings, Type, TypedExpr};
    use crate::typed::TypedExprKind;

    #[test]
    fn scoped_widths_follow_visible_values_including_captures() {
        let mut locals = LocalBindings::default();
        locals.reserve("x");
        assert!(!locals.has_values());
        let outer = locals.mark();
        let value = TypedExpr {
            ty: Type::Bool,
            kind: TypedExprKind::Name("input".into()),
        };
        locals.bind("x".into(), LocalBinding::value(value, true));
        assert!(locals.has_values());
        let inner = locals.mark();
        locals.bind("x".into(), LocalBinding::data(Type::Bool));
        assert!(!locals.has_values());
        locals.restore(inner);
        assert!(locals.has_values());
        let captured = locals.remove("x").unwrap();
        locals.insert("$scope_0".into(), captured);
        locals.restore(outer);
        assert!(locals.has_values());
        locals.remove("$scope_0");
        assert!(!locals.has_values());
    }
}
