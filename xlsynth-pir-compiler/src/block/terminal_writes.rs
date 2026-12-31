// SPDX-License-Identifier: Apache-2.0

//! Plan indexed register writes before optimization and emit them after
//! every observation of the old state. Only the operands of the writes
//! participate in ordinary evaluation. No update is returned to the host.

use std::collections::{HashMap, HashSet};

use cranelift_codegen::ir::{InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvalGraph, RegisterUpdate};
use xlsynth_pir::ir::{NodeGraph, NodePayload as P, NodeRef, Type, Unop};

use crate::{
    CompilerError, ComputedValue, LiteralPool, NativeValueLayout, PirModule, address_value_for,
    array_element_pointer_from_address_index, bounded_array_index, combine_optional_conditions,
    computed_value_for, materialize_scalar, pointer_at_offset, reserve_scratch_region,
    store_nonoverlapping_value_to_storage,
};

/// A terminal update. Indices into the roots survive optimization even when
/// the optimizer folds or renumbers the original operands.
enum Write {
    Hold,
    Ports(Vec<Write>),
    Literal(IrValue),
    Replace(usize),
    Select {
        selector: usize,
        arms: Box<[Write; 2]>,
    },
    Update {
        base: Box<Write>,
        indices: Vec<usize>,
        data: usize,
    },
}

impl Write {
    /// Extend a write with a guard, preserving the old value on the other arm.
    fn select(selector: usize, when: bool, value: Write, other: Write) -> Self {
        let arms = if when { [other, value] } else { [value, other] };
        Self::Select {
            selector,
            arms: Box::new(arms),
        }
    }
}

/// A slot for each register, populated only when at least one port writes a
/// row.
pub(super) struct Projection {
    writes: Vec<Option<Write>>,
    start: usize,
}

/// Project write expressions into a suffix of independent optimization roots.
/// Leave incompatible registers on the ordinary next-state path.
pub(super) fn project(cycle: &mut BlockEvalGraph, updates: &[RegisterUpdate]) -> Projection {
    let start = cycle.results.len();
    let mut writes = Vec::with_capacity(updates.len());
    let registers = &cycle.params[cycle.params.len() - updates.len()..];
    for (&old, update) in registers.iter().zip(updates) {
        if !matches!(cycle.graph.get_node_ty(old), Type::Array(_)) {
            writes.push(None);
            continue;
        }
        let mut matcher = Matcher {
            f: &cycle.graph,
            old,
            roots: &mut cycle.results,
            start,
            remaining: 0,
            updated: false,
        };
        let first_operand = matcher.roots.len();
        let mut ports = Vec::new();
        let mut has_update = false;
        for w in &update.writes {
            let saved = matcher.roots.len();
            let original = matcher.roots[w.data];
            matcher.updated = false;
            matcher.remaining = 64;
            let write = if let Some(write) = matcher.visit(original) {
                has_update |= matcher.updated;
                write
            } else {
                matcher.roots.truncate(saved);
                Write::Replace(matcher.capture(original))
            };
            if !matches!(write, Write::Hold) {
                ports.push(if let Some(enable) = w.enable {
                    Write::select(
                        matcher.capture(matcher.roots[enable]),
                        true,
                        write,
                        Write::Hold,
                    )
                } else {
                    write
                });
            }
        }
        if !has_update {
            matcher.roots.truncate(first_operand);
            writes.push(None);
            continue;
        }
        // Private data slots are no longer results. Other uses of the same
        // expressions remain independent roots in the graph.
        for w in &update.writes {
            matcher.roots[w.data] = old;
        }
        let mut value = Write::Ports(ports);
        if let Some((slot, low, reset)) = &update.reset {
            value = Write::select(
                matcher.capture(matcher.roots[*slot]),
                !low,
                Write::Literal(reset.clone()),
                value,
            );
        }
        writes.push(Some(value));
    }
    Projection { writes, start }
}

/// Match a bounded tree of updates. Cap expansion when both arms share a base.
struct Matcher<'a> {
    f: &'a NodeGraph,
    old: NodeRef,
    roots: &'a mut Vec<NodeRef>,
    start: usize,
    remaining: usize,
    updated: bool,
}

impl Matcher<'_> {
    fn capture(&mut self, n: NodeRef) -> usize {
        let index = self.roots.len() - self.start;
        self.roots.push(n);
        index
    }

    /// Trace updates back to the old register or a replacement literal.
    fn visit(&mut self, n: NodeRef) -> Option<Write> {
        self.remaining = self.remaining.checked_sub(1)?;
        if n == self.old {
            return Some(Write::Hold);
        }
        match &self.f.get_node(n).payload {
            P::Unop(Unop::Identity, arg) => self.visit(*arg),
            P::Literal(v) => Some(Write::Literal(v.clone())),
            P::Sel {
                selector,
                cases,
                default: None,
            } if cases.len() == 2 && self.f.get_node_ty(*selector) == &Type::Bits(1) => {
                let first = self.visit(cases[0])?;
                let second = self.visit(cases[1])?;
                Some(Write::select(self.capture(*selector), true, second, first))
            }
            // The emitted store checks each index regardless of
            // assumed_in_bounds.
            P::ArrayUpdate {
                array,
                value,
                indices,
                ..
            } if !indices.is_empty() => {
                self.updated = true;
                let base = self.visit(*array)?;
                Some(Write::Update {
                    base: Box::new(base),
                    indices: indices.iter().map(|&n| self.capture(n)).collect(),
                    data: self.capture(*value),
                })
            }
            _ => None,
        }
    }
}

/// Terminal operations with concrete graph operands. Only needed during
/// codegen.
#[derive(Default)]
pub(crate) struct Writes {
    operands: Vec<NodeRef>,
    roots: Vec<NodeRef>,
    stores: Vec<(NodeRef, Write)>,
}

impl Projection {
    /// Resolve optimized roots before removing private operands from the graph.
    pub(super) fn bind(self, graph: &mut BlockEvalGraph, in_place: &mut [bool]) -> Writes {
        if self.writes.is_empty() {
            return Writes::default();
        }
        let registers = &graph.params[graph.params.len() - self.writes.len()..];
        let mut stores = Vec::new();
        for (i, write) in self.writes.into_iter().enumerate() {
            if let Some(write) = write {
                in_place[i] = true;
                stores.push((registers[i], write));
            }
        }
        let operands = graph.results.split_off(self.start);
        let roots = operands
            .iter()
            .copied()
            .chain(stores.iter().map(|&(old, _)| old))
            .collect();
        Writes {
            operands,
            roots,
            stores,
        }
    }
}

/// Capture scalar loads as SSA values. Preserve aggregate rows which can alias
/// a destination or use recyclable scratch in a private scratch region.
#[derive(Debug, Default)]
pub(crate) struct Captures(HashMap<NodeRef, Option<usize>>);

impl Captures {
    /// Assign storage once per distinct operand, in first-use order.
    pub(crate) fn plan(
        block: &super::LoweredBlock,
        bytes: &mut usize,
        alignment: &mut usize,
    ) -> Result<Self, CompilerError> {
        let mut captures = HashMap::new();
        if block.terminal.operands.is_empty() {
            return Ok(Self::default());
        }
        // Ports remain immutable throughout the call and cannot alias state.
        // A wide input row can therefore be stored without a scratch copy.
        let inputs: HashSet<_> = block.graph.params[..block.input_count]
            .iter()
            .copied()
            .collect();
        for &n in &block.terminal.operands {
            if inputs.contains(&n) || captures.contains_key(&n) {
                continue;
            }
            let node = block.graph.get_node(n);
            let layout = NativeValueLayout::from_type(&node.ty)?;
            if layout.byte_count() == 0 || matches!(node.payload, P::Literal(_)) {
                continue;
            }
            let offset = if layout.as_scalar().is_some() {
                None
            } else {
                Some(reserve_scratch_region(
                    bytes,
                    alignment,
                    layout.byte_count(),
                    layout.alignment(),
                    "terminal write operand overflow",
                )?)
            };
            captures.insert(n, offset);
        }
        Ok(Self(captures))
    }

    pub(crate) fn rebase(
        &mut self,
        mut rebase: impl FnMut(&mut usize) -> Result<(), CompilerError>,
    ) -> Result<(), CompilerError> {
        for offset in self.0.values_mut().flatten() {
            rebase(offset)?;
        }
        Ok(())
    }

    /// Freeze any borrowed operand while its original storage is still live.
    pub(crate) fn capture(
        &self,
        builder: &mut FunctionBuilder<'_>,
        scratch: Value,
        n: NodeRef,
        value: &ComputedValue,
        layout: &NativeValueLayout,
    ) -> Result<Option<ComputedValue>, CompilerError> {
        let Some(offset) = self.0.get(&n) else {
            return Ok(None);
        };
        Ok(Some(if let Some(offset) = *offset {
            let dest = pointer_at_offset(builder, scratch, offset);
            store_nonoverlapping_value_to_storage(builder, dest, value.clone(), layout)?;
            ComputedValue::Address(dest)
        } else {
            ComputedValue::Scalar(materialize_scalar(builder, value.clone())?)
        }))
    }
}

impl Writes {
    pub(crate) fn roots(&self) -> std::iter::Copied<std::slice::Iter<'_, NodeRef>> {
        self.roots.iter().copied()
    }
    /// Lower guarded stores after old-state reads, outputs, and write checks.
    pub(crate) fn emit(
        &self,
        builder: &mut FunctionBuilder<'_>,
        graph: &BlockEvalGraph,
        values: &[Option<ComputedValue>],
        saved: &HashMap<NodeRef, ComputedValue>,
        module: &mut dyn PirModule,
        literals: &mut LiteralPool,
    ) -> Result<(), CompilerError> {
        let mut lowering = Lowering {
            graph,
            values,
            saved,
            operands: &self.operands,
            module,
            literals,
        };
        for (old, write) in &self.stores {
            let layout = NativeValueLayout::from_type(graph.get_node_ty(*old))?;
            if layout.byte_count() != 0 {
                lowering.emit_write(builder, write, address_value_for(values, *old)?, &layout)?;
            }
        }
        Ok(())
    }
}

/// The operands of every write have been evaluated before the first mutation.
struct Lowering<'a> {
    graph: &'a BlockEvalGraph,
    values: &'a [Option<ComputedValue>],
    saved: &'a HashMap<NodeRef, ComputedValue>,
    operands: &'a [NodeRef],
    module: &'a mut dyn PirModule,
    literals: &'a mut LiteralPool,
}

impl Lowering<'_> {
    fn operand(&self, index: usize) -> Result<ComputedValue, CompilerError> {
        let n = self.operands[index];
        match self.saved.get(&n) {
            Some(value) => Ok(value.clone()),
            None => computed_value_for(self.values, n),
        }
    }

    /// Emit the base first so the final enabled write wins for equal indices.
    fn emit_write(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        write: &Write,
        dest: Value,
        layout: &NativeValueLayout,
    ) -> Result<(), CompilerError> {
        match write {
            Write::Hold => { /* The committed image is already in place. */ }
            Write::Ports(ports) => {
                // At most one port fires on a successful edge. Keep the
                // control flow flat even for registers with many writers.
                for port in ports {
                    self.emit_write(builder, port, dest, layout)?;
                }
            }
            Write::Literal(value) => {
                let image = self.literals.address(self.module, builder, layout, value)?;
                store_nonoverlapping_value_to_storage(
                    builder,
                    dest,
                    ComputedValue::Address(image),
                    layout,
                )?;
            }
            Write::Replace(slot) => {
                store_nonoverlapping_value_to_storage(builder, dest, self.operand(*slot)?, layout)?;
            }
            Write::Select { selector, arms } => {
                let condition = materialize_scalar(builder, self.operand(*selector)?)?;
                let high = builder.create_block();
                let low = builder.create_block();
                let done = builder.create_block();
                builder.ins().brif(condition, high, &[], low, &[]);
                for (block, arm) in [low, high].into_iter().zip(arms.iter()) {
                    builder.switch_to_block(block);
                    builder.seal_block(block);
                    self.emit_write(builder, arm, dest, layout)?;
                    builder.ins().jump(done, &[]);
                }
                builder.switch_to_block(done);
                builder.seal_block(done);
            }
            Write::Update {
                base,
                indices,
                data,
            } => {
                self.emit_write(builder, base, dest, layout)?;
                let mut target = dest;
                let mut element = layout;
                let mut valid = None;
                for &index in indices {
                    let NativeValueLayout::Array {
                        element: inner,
                        element_count,
                    } = element
                    else {
                        unreachable!("verified array update");
                    };
                    if *element_count == 0 {
                        return Ok(());
                    }
                    let index_layout =
                        NativeValueLayout::from_type(self.graph.get_node_ty(self.operands[index]))?;
                    let bounded = bounded_array_index(
                        builder,
                        self.operand(index)?,
                        &index_layout,
                        *element_count,
                        self.module.target_config().pointer_type(),
                        false,
                    )?;
                    valid = combine_optional_conditions(builder, valid, bounded.in_bounds);
                    target = array_element_pointer_from_address_index(
                        builder,
                        target,
                        bounded.address_index,
                        inner.byte_count(),
                    );
                    element = inner;
                }
                if let Some(valid) = valid {
                    let store = builder.create_block();
                    let done = builder.create_block();
                    builder.ins().brif(valid, store, &[], done, &[]);
                    builder.switch_to_block(store);
                    builder.seal_block(store);
                    store_nonoverlapping_value_to_storage(
                        builder,
                        target,
                        self.operand(*data)?,
                        element,
                    )?;
                    builder.ins().jump(done, &[]);
                    builder.switch_to_block(done);
                    builder.seal_block(done);
                } else {
                    store_nonoverlapping_value_to_storage(
                        builder,
                        target,
                        self.operand(*data)?,
                        element,
                    )?;
                }
            }
        }
        Ok(())
    }
}
