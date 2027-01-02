// SPDX-License-Identifier: Apache-2.0

use super::{BlockEvalError, BlockEvaluator};
use crate::IrValue;
use crate::block_inline::{NodeOrigin, qualified};
use crate::corners::{CornerEvent, FailureEvent};
use crate::ir::NodeRef;
use crate::ir_eval::{BoolNodeEvent, EvalObserver, SelectEvent};

/// Translates flattened events to original node identities in one block
/// instance.
pub(super) struct BlockObserver<'a> {
    instance: &'a str,
    evaluator: &'a BlockEvaluator<'a>,
    inner: &'a mut dyn EvalObserver,
}

impl<'a> BlockObserver<'a> {
    /// Resolve the original instance, including children with no operations.
    pub(super) fn new(
        evaluator: &'a BlockEvaluator<'a>,
        instance: &'a str,
        inner: &'a mut dyn EvalObserver,
    ) -> Result<Self, BlockEvalError> {
        let mut source = evaluator
            .package
            .get_block(&evaluator.block.name)
            .expect("verified top");
        if !instance.is_empty() {
            for part in instance.split('.') {
                source = source
                    .instantiations
                    .iter()
                    .find(|inst| qualified("", &inst.name) == part)
                    .and_then(|inst| inst.referenced_block())
                    .and_then(|name| evaluator.package.get_block(name))
                    .ok_or_else(|| BlockEvalError::UnknownInstance(instance.to_owned()))?;
            }
        }
        // Block observers see every original node, including the reserved
        // unit at index zero. Inlining shares a single sentinel.
        inner.on_node_value(
            NodeRef { index: 0 },
            source.nodes[0].text_id,
            &IrValue::make_tuple(&[]),
        );
        Ok(Self {
            instance,
            evaluator,
            inner,
        })
    }

    /// Nested function callbacks use local refs and package IDs. Only flattened
    /// refs match both.
    fn origin(&self, node: NodeRef, text_id: usize) -> Option<&NodeOrigin> {
        let graph = &self.evaluator.block;
        if graph.nodes.get(node.index)?.text_id != text_id {
            return None;
        }
        self.evaluator.origins[node.index]
            .as_ref()
            .filter(|o| o.instance_path.as_ref() == self.instance)
    }
}

impl EvalObserver for BlockObserver<'_> {
    fn on_select(&mut self, ev: SelectEvent) {
        if let Some(o) = self.origin(ev.node_ref, ev.node_text_id) {
            self.inner.on_select(SelectEvent {
                node_ref: o.node,
                node_text_id: o.text_id,
                ..ev
            });
        }
    }

    fn on_bool_node(&mut self, ev: BoolNodeEvent) {
        if let Some(o) = self.origin(ev.node_ref, ev.node_text_id) {
            self.inner.on_bool_node(BoolNodeEvent {
                node_ref: o.node,
                node_text_id: o.text_id,
                ..ev
            });
        }
    }

    fn on_node_value(&mut self, nr: NodeRef, id: usize, value: &IrValue) {
        if let Some(o) = self.origin(nr, id) {
            self.inner.on_node_value(o.node, o.text_id, value);
        }
    }

    fn on_corner_event(&mut self, ev: CornerEvent) {
        if let Some(o) = self.origin(ev.node_ref, ev.node_text_id) {
            self.inner.on_corner_event(CornerEvent {
                node_ref: o.node,
                node_text_id: o.text_id,
                ..ev
            });
        }
    }

    fn on_failure_event(&mut self, ev: FailureEvent) {
        if let Some(o) = self.origin(ev.node_ref, ev.node_text_id) {
            self.inner.on_failure_event(FailureEvent {
                node_ref: o.node,
                node_text_id: o.text_id,
                ..ev
            });
        }
    }
}
