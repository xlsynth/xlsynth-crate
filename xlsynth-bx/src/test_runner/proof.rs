// SPDX-License-Identifier: Apache-2.0

//! Word-level symbolic execution of pure and clocked QuickCheck programs.

use std::collections::HashMap;

use petgraph::algo::toposort;
use petgraph::graphmap::DiGraphMap;
use xlsynth_pir::block_inline::reject_reachable_opaque_extern_blocks;
use xlsynth_pir::block_transition::BlockTransition;
use xlsynth_pir::ir::{Fn, NodePayload, Package, PackageMember, Register, Type};
use xlsynth_pir::ir_builder::{BValue, BuilderError, FnBuilder, InvokeSignature};
use xlsynth_pir::ir_value_utils::zero_ir_value_for_type;
use xlsynth_pir::{IrBits, IrValue};

use super::proof_bounds::{Choice, TransitionChecks};
use super::quickcheck::Stimulus;
use super::{TestAction, TestBody, TestIterable, TestProgram, TestStep, input_name};
use crate::ast::SourcePosition;

// Bound hierarchy flattening, then charge every unrolled step and iteration
// plus the interface and transitively expanded body of each transition call.
pub(super) const MAX_PROOF_WORK: usize = 1 << 20;

/// Check the nodes and registers that the selected hierarchy would copy before
/// the transition builder flattens any block instances.
pub(super) fn check_block_expansion(package: &Package, entry: &str) -> Result<(), String> {
    reject_reachable_opaque_extern_blocks(package, Some(entry))?;
    let blocks: HashMap<_, _> = package
        .members
        .iter()
        .filter_map(|member| match member {
            PackageMember::Block(block) => Some((block.name.as_str(), block)),
            PackageMember::Function(_) => None,
        })
        .collect();
    let mut costs = ExpansionCosts::default();
    let mut pending = vec![entry];
    while let Some(name) = pending.pop() {
        if costs.local.contains_key(name) {
            continue;
        }
        let block = blocks
            .get(name)
            .ok_or_else(|| format!("missing block '{name}'"))?;
        costs.local.insert(
            name,
            block.nodes.len().saturating_add(block.registers.len()),
        );
        for instance in &block.instantiations {
            let child = instance
                .referenced_block()
                .ok_or_else(|| format!("cannot inline external instance '{}'", instance.name))?;
            costs.add_use(child, name, 1);
            pending.push(child);
        }
    }
    if costs.total(entry)? > MAX_PROOF_WORK {
        return Err(format!(
            "block hierarchy exceeds the symbolic unrolling limit of {MAX_PROOF_WORK} work units before flattening"
        ));
    }
    Ok(())
}

/// Describe solver assignments in frame and call-site order. An assignment
/// only affects execution if the corresponding marked access is out of range.
pub(super) fn describe_choices(choices: &[Choice], values: &[IrValue]) -> String {
    let assignments = values
        .iter()
        .enumerate()
        .map(|(i, value)| {
            let frame = i / choices.len();
            let id = choices[i % choices.len()].node_id;
            format!("frame {frame} node {id}={value}")
        })
        .collect::<Vec<_>>();
    format!("arbitrary values: [{}]", assignments.join(", "))
}

/// Tag failing models so ordinary failures take precedence over bounds
/// violations. For any failing assignment, exactly one tag falsifies the
/// query. Universally quantifying the tag therefore preserves validity.
pub(super) fn tag_counterexample(
    builder: &mut FnBuilder,
    holds: BValue,
    ordinary: BValue,
) -> Result<BValue, BuilderError> {
    let bounds_only = builder.append_param("bounds_only", Type::Bits(1))?;
    let wrong_tag = builder.ne(ordinary, bounds_only)?;
    builder.or(holds, wrong_tag)
}

/// Keep generated proof functions distinct from the harness and its callees.
pub(super) fn proof_function_name(package: &Package, mut name: String) -> String {
    while package.members.iter().any(|m| m.graph().name == name) {
        name.push('_');
    }
    name
}

/// Original harness inputs before bounds instrumentation adds choice arguments.
/// Only clocked tests have a reset and register state.
pub(super) struct HarnessLayout<'a> {
    pub(super) inputs: Vec<(&'a str, &'a Type)>,
    pub(super) clocked: Option<&'a BlockTransition>,
}

impl HarnessLayout<'_> {
    pub(super) fn registers(&self) -> &[Register] {
        self.clocked.map_or(&[], |t| &t.registers)
    }
}

/// Build a property over stimulus, any initial registers and fresh choices.
pub(super) fn lower_property(
    program: &TestProgram,
    layout: &HarnessLayout<'_>,
    domains: &[Stimulus],
    harness_package: &Package,
    checks: &TransitionChecks,
) -> Result<Fn, String> {
    let mut work_left = MAX_PROOF_WORK;
    if let TestBody::Procedure(steps) = &program.body {
        check_schedule(steps, 1, false, &mut work_left).map_err(|e| e.to_string())?;
    }
    let name = proof_function_name(harness_package, format!("bx_prove_{}", program.harness));
    let mut builder = FnBuilder::new(&name);
    let params = &program
        .quickcheck
        .as_ref()
        .ok_or("expected a QuickCheck")?
        .params;
    let input_indices: HashMap<_, _> = layout
        .inputs
        .iter()
        .enumerate()
        .map(|(i, &(name, _))| (name, i))
        .collect();
    // Test-port numbers (including snapshot and loop bindings) are contiguous.
    // Their declaration order in a flattened hardware interface is independent.
    let port_count = layout
        .inputs
        .len()
        .checked_sub(usize::from(layout.clocked.is_some()))
        .ok_or("missing reset input")?;
    let port_indices = (0..port_count)
        .map(|i| {
            if layout.clocked.is_none() {
                // Function parameters are already in source signature order.
                return Ok(i);
            }
            let name = input_name(i);
            input_indices
                .get(name.as_str())
                .copied()
                .ok_or_else(|| format!("missing harness port '{name}'"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let formal_values = params
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let port = port_indices.get(i).ok_or_else(|| {
                BuilderError::InvalidOperation("missing QuickCheck parameter port".into())
            })?;
            builder.param(&format!("bx_qc_arg_{i}"), layout.inputs[*port].1.clone())
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    let registers = layout
        .registers()
        .iter()
        .enumerate()
        .map(|(i, reg)| builder.param(&format!("bx_qc_state_{i}"), reg.ty.clone()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    let mut domain_budget = crate::check::MAX_TYPE_SIZE;
    let legal = super::proof_domain::legal_stimulus(
        &mut builder,
        params,
        &formal_values,
        domains,
        &mut domain_budget,
    )?;
    let mut drives = vec![None; layout.inputs.len()];
    let clock = if let Some(transition) = layout.clocked {
        let reset = transition
            .reset
            .as_ref()
            .ok_or("missing test harness reset")?;
        let reset_index = *input_indices
            .get(reset.name.as_str())
            .ok_or("missing reset input")?;
        let inactive_reset = builder
            .literal(IrValue::bool(reset.active_low))
            .map_err(|e| e.to_string())?;
        drives[reset_index] = Some(inactive_reset);
        Some(Clock {
            reset_index,
            inactive_reset,
            active_low: reset.active_low,
            input_count: layout.inputs.len(),
            output_count: transition.outputs.len(),
        })
    } else {
        None
    };
    for (index, value) in port_indices.iter().zip(formal_values) {
        drives[*index] = Some(value);
    }
    let mut frame = drives
        .into_iter()
        .zip(&layout.inputs)
        .map(|(value, &(_, ty))| match value {
            Some(value) => Ok(value),
            None => {
                crate::typed::check_value_materialization(ty)
                    .map_err(BuilderError::InvalidOperation)?;
                builder.literal(zero_ir_value_for_type(ty))
            }
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    frame.extend(registers);
    let harness = harness_package
        .get_top_fn()
        .ok_or("missing proof harness function")?;
    let Type::Tuple(fields) = &harness.ret_ty else {
        return Err("expected a harness result tuple".into());
    };
    let mut transition_work = expanded_node_visits(harness_package, &harness.name)?
        .saturating_add(harness.params.len())
        .saturating_add(fields.len());
    if !checks.choices.is_empty() {
        transition_work = transition_work
            .saturating_mul(2)
            .saturating_add(checks.choice_work());
    }
    let mut execution = SymbolicExecution {
        builder,
        frame,
        frame_number: 0,
        port_indices,
        clock,
        checks,
        signature: InvokeSignature::from_function(harness).map_err(|e| e.to_string())?,
        settled: None,
        predicates: Vec::new(),
        comparisons: Vec::new(),
        transition_work,
        work_left,
    };
    if let TestBody::Procedure(steps) = &program.body {
        execution.execute(steps, None).map_err(|e| e.to_string())?;
    } else {
        // A function has one observation, not a testbench schedule. Check
        // both its return bit and all active assertions from the same call.
        for index in std::iter::once(0).chain(checks.assertion_index) {
            let holds = execution
                .operand(index, None, program.position)
                .map_err(|e| e.to_string())?;
            execution.predicates.push(holds);
        }
    }
    execution
        .finish(legal, harness_package)
        .map_err(|e| e.to_string())
}

/// Count solver visits to each function once, including repeated visits through
/// invokes, maps, and counted loops. The package contains the transition and
/// its reachable callees, in arbitrary declaration order.
pub(super) fn expanded_node_visits(package: &Package, entry: &str) -> Result<usize, String> {
    let mut costs = ExpansionCosts::default();
    for member in &package.members {
        let PackageMember::Function(f) = member else {
            return Err("expected a function-only transition package".into());
        };
        let caller = f.name.as_str();
        costs.local.insert(caller, f.nodes.len());
        for node in &f.nodes {
            let (callee, count) = match &node.payload {
                NodePayload::Invoke { to_apply, .. } => (to_apply, 1),
                NodePayload::CountedFor {
                    body, trip_count, ..
                } => (body, *trip_count),
                NodePayload::Map { array, to_apply } => {
                    let Type::Array(ty) = f.get_node_ty(*array) else {
                        return Err(format!("expected array operand for map in '{caller}'"));
                    };
                    (to_apply, ty.element_count)
                }
                _ => continue,
            };
            costs.add_use(callee, caller, count);
        }
    }
    costs.total(entry)
}

/// Expansion work per definition, with edge weights counting how often a
/// parent instantiates a child block or invokes a child function.
#[derive(Default)]
struct ExpansionCosts<'a> {
    parents: DiGraphMap<&'a str, usize>,
    local: HashMap<&'a str, usize>,
}

impl<'a> ExpansionCosts<'a> {
    fn add_use(&mut self, child: &'a str, parent: &'a str, count: usize) {
        if let Some(total) = self.parents.edge_weight_mut(child, parent) {
            *total = total.saturating_add(count);
        } else {
            self.parents.add_edge(child, parent, count);
        }
    }

    /// Fold children into parents once in dependency order, even when the
    /// expanded hierarchy contains exponentially many copies.
    fn total(mut self, entry: &str) -> Result<usize, String> {
        let order = toposort(&self.parents, None)
            .map_err(|e| format!("recursive proof dependency '{}'", e.node_id()))?;
        for child in order {
            let cost = *self
                .local
                .get(child)
                .ok_or_else(|| format!("missing proof dependency '{child}'"))?;
            for (_, parent, count) in self.parents.edges(child) {
                let total = self
                    .local
                    .get_mut(parent)
                    .expect("edge target is a declared parent");
                *total = total.saturating_add(count.saturating_mul(cost));
            }
        }
        self.local
            .get(entry)
            .copied()
            .ok_or_else(|| format!("missing proof entry '{entry}'"))
    }
}

/// Check the fixed schedule and bound nested loop expansion before building IR.
fn check_schedule(
    steps: &[TestStep],
    executions: usize,
    conditional: bool,
    work_left: &mut usize,
) -> Result<(), BuilderError> {
    for step in steps {
        charge(work_left, executions, step.position)?;
        match &step.action {
            TestAction::Tick(_) if conditional => {
                return Err(BuilderError::InvalidOperation(format!(
                    "{}:{}: conditional tick! in a block QuickCheck proof; place tick! outside the if and condition the values driven into the block",
                    step.position.line, step.position.column
                )));
            }
            TestAction::If {
                then_body,
                else_body,
                ..
            } => {
                check_schedule(then_body, executions, true, work_left)?;
                check_schedule(else_body, executions, true, work_left)?;
            }
            TestAction::For { count, body, .. } => {
                let iterations = executions.saturating_mul(*count);
                charge(work_left, iterations, step.position)?;
                check_schedule(body, iterations, conditional, work_left)?;
            }
            _ => { /* Other actions do not change the number of clock edges. */ }
        }
    }
    Ok(())
}

fn charge(
    work_left: &mut usize,
    units: usize,
    position: SourcePosition,
) -> Result<(), BuilderError> {
    *work_left = work_left.checked_sub(units).ok_or_else(|| {
        BuilderError::InvalidOperation(format!(
            "{}:{}: QuickCheck proof exceeds the symbolic unrolling limit of {MAX_PROOF_WORK} work units",
            position.line, position.column
        ))
    })?;
    Ok(())
}

/// Pre-edge outputs and next registers from the two transition calls.
#[derive(Clone, Copy)]
pub(super) struct Settled {
    pub(super) normal: BValue,
    pub(super) arbitrary: Option<BValue>,
}

/// Invoke the transition with shared inputs and state. Fresh choices for
/// this frame are enabled only in the second call. Without choices, one
/// call suffices.
pub(super) fn invoke_pair(
    builder: &mut FnBuilder,
    signature: &InvokeSignature,
    frame: &[BValue],
    choices: &[Choice],
    frame_number: usize,
) -> Result<Settled, BuilderError> {
    if choices.is_empty() {
        return Ok(Settled {
            normal: builder.invoke_with_signature(signature, frame)?,
            arbitrary: None,
        });
    }
    let mut args = Vec::with_capacity(frame.len() + 1 + choices.len());
    args.extend_from_slice(frame);
    args.push(builder.literal(IrValue::bool(false))?);
    for (index, choice) in choices.iter().enumerate() {
        let name = format!("bx_choice_{frame_number}_{index}");
        args.push(builder.append_param(&name, choice.ty.clone())?);
    }
    let normal = builder.invoke_with_signature(signature, &args)?;
    args[frame.len()] = builder.literal(IrValue::bool(true))?;
    let arbitrary = builder.invoke_with_signature(signature, &args)?;
    Ok(Settled {
        normal,
        arbitrary: Some(arbitrary),
    })
}

/// Reset control and the boundaries between data and state in a block call.
#[derive(Clone, Copy)]
struct Clock {
    inactive_reset: BValue,
    reset_index: usize,
    active_low: bool,
    input_count: usize,
    output_count: usize,
}

/// Both executions share the drives and current registers. Each sampled
/// value and every register committed on an edge must agree, so the same
/// frame represents both executions up to their first difference.
struct SymbolicExecution<'a> {
    builder: FnBuilder,
    frame: Vec<BValue>,
    frame_number: usize,
    port_indices: Vec<usize>,
    clock: Option<Clock>,
    checks: &'a TransitionChecks,
    signature: InvokeSignature,
    settled: Option<Settled>,
    predicates: Vec<BValue>,
    comparisons: Vec<BValue>,
    transition_work: usize,
    work_left: usize,
}

impl SymbolicExecution<'_> {
    /// Reuse the same observation for all samples of an unchanged frame.
    fn settle(&mut self, position: SourcePosition) -> Result<Settled, BuilderError> {
        if let Some(value) = self.settled {
            return Ok(value);
        }
        charge(&mut self.work_left, self.transition_work, position)?;
        let value = invoke_pair(
            &mut self.builder,
            &self.signature,
            &self.frame,
            &self.checks.choices,
            self.frame_number,
        )?;
        self.frame_number += 1;
        self.settled = Some(value);
        Ok(value)
    }

    /// Require identical observations only on paths that execute this step.
    /// Until the first divergence all drives and branch decisions agree, so
    /// the normal value can drive the shared testbench for both executions.
    fn compare(
        &mut self,
        normal: BValue,
        arbitrary: BValue,
        guard: Option<BValue>,
        position: SourcePosition,
    ) -> Result<(), BuilderError> {
        // Zero-bit fields have only one value. In particular, PIR does not
        // permit an Eq between tokens.
        if self.builder.get_type(normal)?.checked_bit_count() == Some(0) {
            return Ok(());
        }
        charge(&mut self.work_left, 1, position)?;
        let equal = self.builder.eq(normal, arbitrary)?;
        let agrees = self.guarded(equal, guard)?;
        self.comparisons.push(agrees);
        Ok(())
    }

    /// Sample an output and check that arbitrary choices cannot change it.
    fn operand(
        &mut self,
        index: usize,
        guard: Option<BValue>,
        position: SourcePosition,
    ) -> Result<BValue, BuilderError> {
        let settled = self.settle(position)?;
        let normal = self.builder.tuple_index(settled.normal, index)?;
        if let Some(tuple) = settled.arbitrary {
            let arbitrary = self.builder.tuple_index(tuple, index)?;
            self.compare(normal, arbitrary, guard, position)?;
        }
        Ok(normal)
    }

    fn set(&mut self, index: usize, value: BValue) {
        if self.frame[index] != value {
            self.frame[index] = value;
            self.settled = None;
        }
    }

    /// A procedural drive persists on exactly the paths that execute it.
    fn drive(
        &mut self,
        port: usize,
        value: BValue,
        guard: Option<BValue>,
    ) -> Result<(), BuilderError> {
        let index = self.port_indices[port];
        let old = self.frame[index];
        if value != old {
            let new = match guard {
                Some(guard) => self.builder.select(guard, &[old, value], None)?,
                None => value,
            };
            self.set(index, new);
        }
        Ok(())
    }

    /// Pulse physical reset for this edge and capture every register
    /// simultaneously.
    fn tick(
        &mut self,
        asserted: Option<BValue>,
        position: SourcePosition,
    ) -> Result<(), BuilderError> {
        let clock = self
            .clock
            .ok_or_else(|| BuilderError::InvalidOperation("tick! requires a block test".into()))?;
        let reset = match asserted {
            Some(value) if clock.active_low => self.builder.not(value)?,
            Some(value) => value,
            None => clock.inactive_reset,
        };
        self.set(clock.reset_index, reset);
        let sampled = self.settle(position)?;
        if let Some(holds) =
            self.checks
                .edge_assertion(&mut self.builder, sampled.normal, asserted)?
        {
            charge(&mut self.work_left, 1, position)?;
            self.predicates.push(holds);
            if let Some(tuple) = sampled.arbitrary {
                let arbitrary = self
                    .checks
                    .edge_assertion(&mut self.builder, tuple, asserted)?
                    .expect("both transition calls have the same assertion predicate");
                self.compare(holds, arbitrary, None, position)?;
            }
        }
        for index in clock.input_count..self.frame.len() {
            let field = clock.output_count + (index - clock.input_count);
            let next = self.builder.tuple_index(sampled.normal, field)?;
            self.set(index, next);
            if let Some(tuple) = sampled.arbitrary {
                let arbitrary = self.builder.tuple_index(tuple, field)?;
                self.compare(next, arbitrary, None, position)?;
            }
        }
        if sampled.arbitrary.is_some() {
            // The next cycle gets fresh choices even in a register-free DUT.
            self.settled = None;
        }
        self.set(clock.reset_index, clock.inactive_reset);
        Ok(())
    }

    fn guarded(
        &mut self,
        condition: BValue,
        guard: Option<BValue>,
    ) -> Result<BValue, BuilderError> {
        match guard {
            Some(guard) => {
                let skipped = self.builder.not(guard)?;
                self.builder.or(skipped, condition)
            }
            None => Ok(condition),
        }
    }

    /// Both arms use complementary guards derived before either arm changes the
    /// frame.
    fn execute(&mut self, steps: &[TestStep], guard: Option<BValue>) -> Result<(), BuilderError> {
        for step in steps {
            let pos = step.position;
            let mut operand = |index| self.operand(index, guard, pos);
            match &step.action {
                TestAction::Evaluate(index) => {
                    operand(*index)?;
                }
                TestAction::Drive { port, value } => {
                    let value = operand(*value)?;
                    self.drive(*port, value, guard)?;
                }
                TestAction::Tick(reset) => {
                    let reset = reset.map(operand).transpose()?;
                    self.tick(reset, pos)?;
                }
                TestAction::Assert { predicate, .. } => {
                    let holds = operand(*predicate)?;
                    let holds = self.guarded(holds, guard)?;
                    self.predicates.push(holds);
                }
                TestAction::AssertEq { actual, expected } => {
                    let actual = operand(*actual)?;
                    let expected = operand(*expected)?;
                    let equal = self.builder.eq(actual, expected)?;
                    let holds = self.guarded(equal, guard)?;
                    self.predicates.push(holds);
                }
                TestAction::If {
                    condition,
                    then_body,
                    else_body,
                } => {
                    let condition = operand(*condition)?;
                    let mut then_guard = condition;
                    let mut else_guard = self.builder.not(condition)?;
                    if let Some(parent) = guard {
                        then_guard = self.builder.and(parent, then_guard)?;
                        else_guard = self.builder.and(parent, else_guard)?;
                    }
                    self.execute(then_body, Some(then_guard))?;
                    self.execute(else_body, Some(else_guard))?;
                }
                TestAction::For {
                    port,
                    iterable,
                    count,
                    body,
                } => match iterable {
                    TestIterable::Array(index) => {
                        let array = operand(*index)?;
                        for ordinal in 0..*count {
                            let i = self.builder.literal(IrValue::u32(ordinal as u32))?;
                            let element = self.builder.array_index(array, i)?;
                            self.drive(*port, element, guard)?;
                            self.execute(body, guard)?;
                        }
                    }
                    TestIterable::Range(start) => {
                        for ordinal in 0..*count {
                            let offset = IrBits::make_ubits(start.get_bit_count(), ordinal as u64)
                                .map_err(|e| BuilderError::InvalidOperation(e.to_string()))?;
                            let element =
                                self.builder.literal(IrValue::Bits(start.add(&offset)))?;
                            self.drive(*port, element, guard)?;
                            self.execute(body, guard)?;
                        }
                    }
                },
            }
        }
        Ok(())
    }

    /// Combine reference predicates and guarded observation comparisons.
    fn finish(mut self, legal: BValue, package: &Package) -> Result<Fn, BuilderError> {
        if self.predicates.is_empty() {
            return Err(BuilderError::InvalidOperation(
                "QuickCheck is missing its final property".into(),
            ));
        }
        let ordinary = conjunction(&mut self.builder, self.predicates)?;
        let holds = if self.comparisons.is_empty() {
            ordinary
        } else {
            let equivalent = conjunction(&mut self.builder, self.comparisons)?;
            self.builder.and(ordinary, equivalent)?
        };
        let outside_domain = self.builder.not(legal)?;
        let result = self.builder.or(outside_domain, holds)?;
        let result = if self.checks.choices.is_empty() {
            result
        } else {
            tag_counterexample(&mut self.builder, result, ordinary)?
        };
        self.builder.build_in_package(result, package)
    }
}

/// Reduce a nonempty conjunction with logarithmic expression depth.
fn conjunction(builder: &mut FnBuilder, mut terms: Vec<BValue>) -> Result<BValue, BuilderError> {
    while terms.len() > 1 {
        terms = terms
            .chunks(2)
            .map(|pair| match pair {
                [a, b] => builder.and(*a, *b),
                [a] => Ok(*a),
                _ => unreachable!("chunks are nonempty"),
            })
            .collect::<Result<_, _>>()?;
    }
    Ok(terms[0])
}

#[cfg(test)]
mod tests {
    use super::expanded_node_visits;
    use xlsynth_pir::ir_parser::Parser;

    #[test]
    fn counts_shared_callees_once_per_invoke_and_array_element() {
        let mut package = Parser::new(
            r#"package p
fn element(x: bits[8] id=1) -> bits[8] {
  ret inverted: bits[8] = not(x, id=2)
}
fn twice(x: bits[8] id=3) -> bits[8] {
  first: bits[8] = invoke(x, to_apply=element, id=4)
  ret second: bits[8] = invoke(first, to_apply=element, id=5)
}
top fn lanes(xs: bits[8][3] id=6) -> bits[8][3] {
  ret mapped: bits[8][3] = map(xs, to_apply=twice, id=7)
}
"#,
        )
        .parse_and_validate_package()
        .unwrap();
        package.members.reverse();
        let element = package.get_fn("element").unwrap().nodes.len();
        let twice = package.get_fn("twice").unwrap().nodes.len() + 2 * element;
        let lanes = package.get_fn("lanes").unwrap().nodes.len() + 3 * twice;
        assert_eq!(expanded_node_visits(&package, "lanes").unwrap(), lanes);
    }
}
