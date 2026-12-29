// SPDX-License-Identifier: Apache-2.0

//! Emit a tree of Lean definitions and the balanced products passed between
//! them.

use anyhow::Result;
use xlsynth_pir::ir::NodeRef;

/// Half-open range of consecutive leaves evaluated by one Lean definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Stage {
    pub(crate) start: usize,
    pub(crate) end: usize,
}

impl Stage {
    /// Name the stage by the half-open range of leaves it evaluates.
    pub(crate) fn name(self) -> String {
        format!("xls_segment_{}_{}", self.start, self.end)
    }

    /// Split a non-leaf stage at the middle cut, which connects the two
    /// children.
    pub(crate) fn children(self) -> Option<(Self, Self)> {
        let mid = self.start + (self.end - self.start) / 2;
        (mid != self.start).then_some((
            Self {
                start: self.start,
                end: mid,
            },
            Self {
                start: mid,
                end: self.end,
            },
        ))
    }

    /// Visit children before their parent so each emitted reference resolves in
    /// Lean.
    pub(crate) fn postorder(self) -> Vec<Stage> {
        fn visit(stage: Stage, ordered: &mut Vec<Stage>) {
            if let Some((left, right)) = stage.children() {
                visit(left, ordered);
                visit(right, ordered);
            }
            ordered.push(stage);
        }
        let mut ordered = Vec::with_capacity(2 * (self.end - self.start) - 1);
        visit(self, &mut ordered);
        ordered
    }
}

/// Render the balanced product of crossing wires, leaving each wire's XLS shape
/// intact.
pub(crate) fn bundle(
    fields: &[NodeRef],
    empty: &str,
    separator: &str,
    render: &impl Fn(NodeRef) -> Result<String>,
) -> Result<String> {
    bundle_reusing(fields, empty, separator, render, &|_| None)
}

/// Render a bundle, letting the caller supply a whole product for any matching
/// subtree.
pub(crate) fn bundle_reusing(
    fields: &[NodeRef],
    empty: &str,
    separator: &str,
    render: &impl Fn(NodeRef) -> Result<String>,
    subtree: &impl Fn(&[NodeRef]) -> Option<String>,
) -> Result<String> {
    match fields {
        [] => Ok(empty.to_string()),
        [field] => render(*field),
        _ => {
            if let Some(existing) = subtree(fields) {
                return Ok(existing);
            }
            let (left, right) = fields.split_at(fields.len() / 2);
            Ok(format!(
                "({}{}{})",
                bundle_reusing(left, empty, separator, render, subtree)?,
                separator,
                bundle_reusing(right, empty, separator, render, subtree)?
            ))
        }
    }
}

/// Pack wires in the same order and nesting as their balanced product type.
///
/// An empty cut is unit and a singleton is the wire itself.
pub(crate) fn bundle_value(
    fields: &[NodeRef],
    render: impl Fn(NodeRef) -> Result<String>,
) -> Result<String> {
    bundle(fields, "()", ", ", &render)
}
