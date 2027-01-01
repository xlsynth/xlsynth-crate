// SPDX-License-Identifier: Apache-2.0

//! Lexical bindings shared by BX frontend passes. Each pass chooses the facts
//! it knows about a name; shadowing always replaces the entire binding.

use std::collections::BTreeMap;

/// Position in one environment's undo log, valid until its scope is left.
#[derive(Clone, Copy)]
pub(crate) struct ScopeMark(usize);

/// A flat visible environment with rollback proportional to the declarations
/// introduced since a mark, regardless of the number of enclosing names.
pub(crate) struct ScopedBindings<V> {
    visible: BTreeMap<String, V>,
    undo: Vec<(String, Option<V>)>,
}

impl<V> Default for ScopedBindings<V> {
    fn default() -> Self {
        Self {
            visible: BTreeMap::new(),
            undo: Vec::new(),
        }
    }
}

impl<V> ScopedBindings<V> {
    pub(crate) fn get(&self, name: &str) -> Option<&V> {
        self.visible.get(name)
    }

    pub(crate) fn get_mut(&mut self, name: &str) -> Option<&mut V> {
        self.visible.get_mut(name)
    }

    pub(crate) fn contains_key(&self, name: &str) -> bool {
        self.visible.contains_key(name)
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (&String, &V)> {
        self.visible.iter()
    }

    /// Install a root binding or a generated name that outlives this scope.
    pub(crate) fn insert(&mut self, name: String, value: V) -> Option<V> {
        self.visible.insert(name, value)
    }

    /// Take the visible binding without changing which name a restore reveals.
    pub(crate) fn remove(&mut self, name: &str) -> Option<V> {
        self.visible.remove(name)
    }

    pub(crate) fn mark(&self) -> ScopeMark {
        ScopeMark(self.undo.len())
    }

    /// Introduce a binding after checking its initializer in the previous
    /// scope.
    pub(crate) fn bind(&mut self, name: String, value: V) {
        let previous = self.visible.insert(name.clone(), value);
        self.undo.push((name, previous));
    }

    /// Names in declaration order, including repeated shadows of the same name.
    pub(crate) fn names_since(&self, mark: ScopeMark) -> impl Iterator<Item = &str> {
        self.undo[mark.0..].iter().map(|(name, _)| name.as_str())
    }

    /// Undo even repeated declarations of the same name in reverse order.
    #[cfg(test)]
    pub(crate) fn restore(&mut self, mark: ScopeMark) {
        self.restore_with(mark, |_, _| {
            // This pass keeps no aggregate facts about the visible bindings.
        });
    }

    /// Report each replacement to clients that maintain aggregate scope facts.
    pub(crate) fn restore_with(
        &mut self,
        mark: ScopeMark,
        mut replaced: impl FnMut(Option<&V>, Option<&V>),
    ) {
        for (name, previous) in self.undo.drain(mark.0..).rev() {
            replaced(self.visible.get(&name), previous.as_ref());
            if let Some(value) = previous {
                self.visible.insert(name, value);
            } else {
                self.visible.remove(&name);
            }
        }
    }

    /// Keep top-level declarations visible without retaining their old values.
    pub(crate) fn commit(&mut self, mark: ScopeMark) {
        self.undo.truncate(mark.0);
    }
}

#[cfg(test)]
mod tests {
    use super::ScopedBindings;

    #[test]
    fn nested_rebindings_restore_the_whole_binding() {
        let mut names = ScopedBindings::default();
        names.insert("f".into(), "callback");
        let outer = names.mark();
        names.bind("f".into(), "constant");
        let inner = names.mark();
        names.bind("f".into(), "type");
        names.bind("x".into(), "constant");
        names.bind("f".into(), "value");
        assert_eq!(names.get("f"), Some(&"value"));
        assert_eq!(
            names.names_since(inner).collect::<Vec<_>>(),
            ["f", "x", "f"]
        );
        names.restore(inner);
        assert_eq!(names.get("f"), Some(&"constant"));
        assert!(!names.contains_key("x"));
        names.restore(outer);
        assert_eq!(names.get("f"), Some(&"callback"));
    }

    #[test]
    fn a_captured_name_outlives_the_scope_it_came_from() {
        let mut names = ScopedBindings::default();
        let root = names.mark();
        names.bind("a".into(), 1);
        names.commit(root);
        let child = names.mark();
        names.bind("a".into(), 2);
        let captured = names.remove("a").unwrap();
        names.insert("$scope_0".into(), captured);
        names.restore(child);
        assert_eq!(names.get("a"), Some(&1));
        assert_eq!(names.get("$scope_0"), Some(&2));
    }
}
