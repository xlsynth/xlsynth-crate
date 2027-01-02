// SPDX-License-Identifier: Apache-2.0

//! The shared outer scopes for BX bodies. Forward declarations enter the
//! module scope up front; non-recursive types enter after their definitions.

use super::{BUILTIN_PREFIX, BodyChecker, Declarations, ImportResolver, library_item};
use crate::scoped_bindings::ScopedBindings;
use std::sync::LazyLock;

/// The declaration selected by a module lookup. Checked signatures, layouts
/// and constant values are payloads indexed by the same declaration name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ModuleBinding {
    Builtin(&'static str),
    Function,
    Block { clocked: bool },
    Constant,
    Enum,
    Alias,
    Struct { parametric: bool },
    Import { value_ordered: bool },
}

/// The prelude is shared across modules, not copied into each local scope.
static PRELUDE: LazyLock<ScopedBindings<ModuleBinding>> = LazyLock::new(|| {
    let mut names = ScopedBindings::default();
    for name in [
        "rev",
        "clz",
        "ctz",
        "and_reduce",
        "or_reduce",
        "xor_reduce",
        "encode",
        "one_hot",
        "one_hot_sel",
        "priority_sel",
        "gate!",
        "bit_slice_update",
        "signex",
        "umulp",
        "smulp",
        "ceillog2",
        "configured_value_or",
        "array_rev",
        "array_size",
        "array_slice",
        "zip",
        "update",
        "zero!",
        "map",
    ] {
        names.insert(name.to_owned(), ModuleBinding::Builtin(name));
    }
    names
});

/// Ordinary builtin calls, excluding the separate higher-order map syntax.
pub(crate) fn is_call_builtin(name: &str) -> bool {
    name != "map" && PRELUDE.contains_key(name)
}

/// Recover the written name for diagnostics without losing the linked key.
pub(super) fn spelling(name: &str) -> &str {
    name.strip_prefix(BUILTIN_PREFIX)
        .or_else(|| library_item(name).map(|(_, item)| item))
        .unwrap_or(name)
}

impl ModuleBinding {
    /// Classify a native use once, before any function or block is checked.
    pub(super) fn import(name: &str, resolver: &ImportResolver) -> Result<Self, String> {
        let name_in_source = spelling(name);
        let value_ordered = PRELUDE.contains_key(name_in_source)
            && resolver
                .lookup_enum_prefix(name)?
                .is_some_and(|(module, member)| {
                    if name_in_source == "map" {
                        resolver.is_enum_or_alias(&module, &member)
                    } else {
                        resolver.has_public_type(&module, &member)
                    }
                });
        Ok(Self::Import { value_ordered })
    }

    /// Block bodies can call forward functions and blocks. A later type or
    /// constant leaves the prelude in scope. For map, a concrete record
    /// already reserves constructor syntax, unlike an alias or template.
    fn value_ordered(self, name: &str) -> bool {
        match self {
            Self::Constant | Self::Enum | Self::Alias => true,
            Self::Struct { parametric } => parametric || spelling(name) != "map",
            Self::Import { value_ordered } => value_ordered,
            Self::Function | Self::Block { .. } | Self::Builtin(_) => false,
        }
    }
}

impl Declarations<'_> {
    /// Signatures and non-recursive initializers precede their own names.
    pub(super) fn before_declaration(&self, owner: &str) -> Option<usize> {
        self.positions.get(owner).map(|p| p.saturating_sub(1))
    }

    /// Look up a module name at its use site, not its specialization site.
    /// Full extern names take precedence over a path through a use binding.
    pub(super) fn module_binding(
        &self,
        name: &str,
        function_position: Option<usize>,
        block_position: Option<usize>,
    ) -> Option<ModuleBinding> {
        if let Some(builtin) = name.strip_prefix(BUILTIN_PREFIX) {
            return PRELUDE.get(builtin).copied();
        }
        let declaration = self.bindings.get(name).or_else(|| {
            let (head, _) = name.split_once("::")?;
            self.bindings
                .get(head)
                .filter(|b| matches!(b, ModuleBinding::Import { .. }))
        });
        if let Some(&binding) = declaration {
            let at = if binding.value_ordered(name) {
                function_position.or(block_position)
            } else {
                function_position
            };
            if self.visible(name, at) {
                return Some(binding);
            }
            // A linked native type may hide a builtin only after its use.
            // Other linked names must never fall through to the importer's
            // declarations or prelude by their unqualified spelling.
            if matches!(
                binding,
                ModuleBinding::Import {
                    value_ordered: true
                }
            ) {
                return PRELUDE.get(spelling(name)).copied();
            }
        }
        PRELUDE.get(name).copied()
    }

    pub(super) fn is_block(&self, name: &str) -> bool {
        matches!(self.bindings.get(name), Some(ModuleBinding::Block { .. }))
    }

    pub(super) fn declares_function(&self, name: &str) -> bool {
        matches!(self.bindings.get(name), Some(ModuleBinding::Function))
    }
}

impl BodyChecker<'_, '_> {
    /// Select the outer binding in the scope in which this body was written.
    pub(super) fn module_binding(&self, name: &str) -> Option<ModuleBinding> {
        self.decls
            .module_binding(name, self.function_position, self.block_position)
    }
}
