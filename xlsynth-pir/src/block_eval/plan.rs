// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};
use std::ops::Deref;
use std::sync::Arc;

use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;

use super::block_eval_graph_builder::{self, CycleBody, NodeOrigin, Prepared};
use super::{
    BlockAssumptionFailure, BlockCoverCount, BlockCycleResult, BlockEvalError, BlockEvalField,
    BlockEvalGraph, BlockEvalSite, BlockEventLayout, BlockRuntimeFailure, BlockState,
    BlockValueKind, RegisterInit, RegisterUpdate, RegisterWrite,
};
use crate::IrValue;
use crate::block_inline::reject_reachable_opaque_extern_blocks;
use crate::ir::{Fn, NodeGraph, NodePayload, NodeRef, Package, Type};
use crate::ir_eval::{AssertionFailure, AssumptionFailure, CoverCount, TraceMessage};
use crate::ir_value_utils::zero_ir_value_for_type;
use crate::ir_verify::verify_package;
use crate::random_inputs::generate_uniform_value_with_rng;

/// A scheduled cycle and its ordered interface and update rules. The
/// interpreter uses a function. Native backends can request a `BlockEvalGraph`
/// with independent outputs and write operands. Each preparation owns its
/// own register states.
pub struct BlockEvalPlan<G = Fn> {
    body: G,
    metadata: BlockMetadata,
    updates: Vec<RegisterUpdate>,
    pub(super) origins: Vec<Option<NodeOrigin>>,
    event_layouts: HashMap<String, BlockEventLayout>,
    callee_updates: HashMap<String, Vec<RegisterUpdate>>,
}

/// Logical interface, state identity and diagnostic sites shared by all
/// executions of one block. A compiled block can retain this without keeping
/// the scheduled graph, its per-node origins or its register update rules.
pub struct BlockMetadata {
    inputs: Vec<BlockEvalField>,
    outputs: Vec<BlockEvalField>,
    registers: Vec<BlockEvalField>,
    owner: Arc<()>,
    event_sites: HashMap<usize, BlockEvalSite>,
}

/// Observations collected during one successful clock evaluation.
#[derive(Debug, Clone, Default)]
pub struct BlockCycleEvents {
    pub trace_messages: Vec<TraceMessage>,
    pub cover_counts: Vec<BlockCoverCount>,
}

/// Source of a register's next value after applying reset and checking write
/// enables.
#[derive(Debug, Clone, Copy)]
pub enum BlockRegisterSource<'a> {
    /// Retain the old register.
    Hold,
    /// Use the indicated field of the evaluated function's result tuple.
    Sample(usize),
    /// Use the register's declared reset constant.
    Reset(&'a IrValue),
}

impl BlockEvalPlan {
    /// Validate the package and prepare the selected block and its block
    /// instances.
    pub fn prepare(package: &Package, top: &str) -> Result<Self, BlockEvalError> {
        Self::prepare_cycle(package, top)
    }

    /// Projected function with data inputs followed by old registers as
    /// arguments. Its result begins with pre-edge outputs, followed by
    /// sampled register-write operands.
    pub fn function(&self) -> &Fn {
        &self.body
    }

    /// Pair each register's old-value parameter with each of its write-data
    /// fields in the cycle result. Independent ports have distinct fields.
    pub fn register_write_samples(&self) -> impl Iterator<Item = (NodeRef, usize)> + '_ {
        self.write_samples(&self.body.params)
    }

    /// Resolve a typed result of the projected function against the original
    /// state.
    pub fn resolve_cycle_result(
        &self,
        state: &BlockState,
        samples: IrValue,
        events: BlockCycleEvents,
    ) -> Result<BlockCycleResult, BlockEvalError> {
        self.validate_state(state)?;
        let expected = &self.function().ret_ty;
        let results = match &samples {
            IrValue::Tuple(results) if value_matches_type(&samples, expected) => results,
            _ => {
                return Err(BlockEvalError::CycleResultType {
                    expected: expected.clone(),
                    actual: samples.type_(),
                });
            }
        };
        let mut values = state.values.clone();
        self.resolve_writes(
            |sample| {
                results[sample]
                    .to_bool()
                    .expect("checked one-bit cycle sample")
            },
            |register, source| match source {
                BlockRegisterSource::Hold => { /* The staged value already holds the old state. */ }
                BlockRegisterSource::Reset(value) => values[register].clone_from(value),
                BlockRegisterSource::Sample(sample) => {
                    values[register].clone_from(&results[sample])
                }
            },
        )?;
        Ok(BlockCycleResult {
            outputs: results[..self.outputs().len()].to_vec(),
            next_state: BlockState {
                owner: self.metadata.owner.clone(),
                values,
            },
            trace_messages: events.trace_messages,
            cover_counts: events.cover_counts,
        })
    }
}

impl BlockEvalPlan<BlockEvalGraph> {
    /// Validate and schedule the graph without constructing a PIR function.
    pub fn prepare_graph(package: &Package, top: &str) -> Result<Self, BlockEvalError> {
        Self::prepare_cycle(package, top)
    }

    /// Native source nodes and the roots of all port and register computations.
    pub fn graph(&self) -> &BlockEvalGraph {
        &self.body
    }

    /// Prepare the top graph and its retained child graphs in definition order.
    /// The policy receives the verified, reachable hierarchy and returns the
    /// names of child blocks to keep as calls. Preparation may still inline
    /// instances to break call-induced cycles. Independent events within
    /// a cycle may be observed in any order.
    /// Ordinary function callees remain in the source package.
    pub fn prepare_program(
        package: &Package,
        top: &str,
        plan_block_inlining: impl FnOnce(&Package) -> HashSet<&str>,
    ) -> Result<(Self, Vec<BlockEvalGraph>), BlockEvalError> {
        Self::validate_package(package, top)?;
        let (prepared, callees) =
            block_eval_graph_builder::prepare_program(package, top, plan_block_inlining)
                .map_err(BlockEvalError::Preparation)?;
        Ok((Self::new(prepared), callees))
    }

    /// Get the event layout for the top graph or one of its retained
    /// definitions. Only block-local sites require instance-specific slots.
    /// Ordinary functions retain their package-wide identities.
    pub fn event_layout(&self, name: &str) -> BlockEventLayout {
        self.event_layouts.get(name).cloned().unwrap_or_default()
    }

    /// Update indices relative to a retained child's graph results.
    pub fn callee_register_updates(&self, name: &str) -> Option<&[RegisterUpdate]> {
        self.callee_updates.get(name).map(Vec::as_slice)
    }

    /// Pair each register's old-value parameter with each of its write-data
    /// fields in the cycle result. Independent ports have distinct fields.
    pub fn register_write_samples(&self) -> impl Iterator<Item = (NodeRef, usize)> + '_ {
        self.write_samples(&self.body.params)
    }
}

impl<G: Deref<Target = NodeGraph>> BlockEvalPlan<G> {
    fn prepare_cycle(package: &Package, top: &str) -> Result<Self, BlockEvalError>
    where
        G: CycleBody,
    {
        Self::validate_package(package, top)?;
        let prepared =
            block_eval_graph_builder::prepare(package, top).map_err(BlockEvalError::Preparation)?;
        Ok(Self::new(prepared))
    }

    fn validate_package(package: &Package, top: &str) -> Result<(), BlockEvalError> {
        reject_reachable_opaque_extern_blocks(package, Some(top))
            .map_err(BlockEvalError::Preparation)?;
        verify_package(package).map_err(|err| BlockEvalError::InvalidPackage(Box::new(err)))?;
        Ok(())
    }

    /// Bind state to this plan and index only the sites that need translation
    /// from projected event IDs to original block instances at runtime.
    fn new(prepared: Prepared<G>) -> Self {
        let mut event_sites = prepared.retained_covers;
        for (node, origin) in prepared.body.nodes.iter().zip(&prepared.origins) {
            if matches!(
                node.payload,
                NodePayload::Cover { .. }
                    | NodePayload::ArrayIndex {
                        assumed_in_bounds: true,
                        ..
                    }
                    | NodePayload::ArrayUpdate {
                        assumed_in_bounds: true,
                        ..
                    }
            ) && let Some(origin) = origin
            {
                event_sites.insert(
                    node.text_id,
                    BlockEvalSite {
                        instance: origin.instance.to_string(),
                        node_text_id: origin.text_id,
                    },
                );
            }
        }
        Self {
            body: prepared.body,
            metadata: BlockMetadata {
                inputs: prepared.inputs,
                outputs: prepared.outputs,
                registers: prepared.registers,
                owner: Arc::new(()),
                event_sites,
            },
            updates: prepared.updates,
            origins: prepared.origins,
            event_layouts: prepared.event_layouts,
            callee_updates: prepared.callee_updates,
        }
    }

    /// Drop the graph and compilation data, preserving compatibility with
    /// register snapshots created before compilation.
    pub fn into_metadata(self) -> BlockMetadata {
        self.metadata
    }

    /// Data inputs in port order, including reset pins. The clock is implicit.
    pub fn inputs(&self) -> &[BlockEvalField] {
        self.metadata.inputs()
    }

    /// Outputs in port order.
    pub fn outputs(&self) -> &[BlockEvalField] {
        self.metadata.outputs()
    }

    /// Register layout in declaration order, followed by child instances in
    /// preorder.
    pub fn registers(&self) -> &[BlockEvalField] {
        self.metadata.registers()
    }

    /// Initialize register state independently of synchronous reset values.
    pub fn initial_state(&self, init: RegisterInit) -> Result<BlockState, BlockEvalError> {
        self.metadata.initial_state(init)
    }

    /// One update for each register in public snapshot order. Reset, enable
    /// and data indices refer to the corresponding cycle results.
    pub fn register_updates(&self) -> &[RegisterUpdate] {
        &self.updates
    }

    /// Reject register state originating from another preparation.
    pub fn validate_state(&self, state: &BlockState) -> Result<(), BlockEvalError> {
        self.metadata.validate_state(state)
    }

    /// Check input count, widths and aggregate shapes in port order.
    pub fn validate_inputs(&self, inputs: &[IrValue]) -> Result<(), BlockEvalError> {
        self.metadata.validate_inputs(inputs)
    }

    /// Wired reset constants in register order, suitable for preparing native
    /// reset images.
    pub fn reset_values(&self) -> impl Iterator<Item = Option<&IrValue>> {
        self.updates
            .iter()
            .map(|update| update.reset.as_ref().map(|(_, _, value)| value))
    }

    /// Map cycle events to source sites and report any runtime failures before
    /// writes.
    pub fn check_events(
        &self,
        assertion_failures: Vec<AssertionFailure>,
        assumption_failures: Vec<AssumptionFailure>,
        trace_messages: Vec<TraceMessage>,
        cover_counts: Vec<CoverCount>,
    ) -> Result<BlockCycleEvents, BlockEvalError> {
        self.metadata.check_events(
            assertion_failures,
            assumption_failures,
            trace_messages,
            cover_counts,
        )
    }

    /// Precompute write selection when no control bit can change it.
    /// Multiple writes always go through the ordinary conflict checks.
    pub fn fixed_write_sources(&self) -> Option<Vec<BlockRegisterSource<'static>>> {
        self.updates
            .iter()
            .map(|update| match (&update.reset, update.writes.as_slice()) {
                (None, []) => Some(BlockRegisterSource::Hold),
                (None, [write]) if write.enable.is_none() => {
                    Some(BlockRegisterSource::Sample(write.data))
                }
                _ => None,
            })
            .collect()
    }

    fn write_samples<'a>(
        &'a self,
        params: &'a [NodeRef],
    ) -> impl Iterator<Item = (NodeRef, usize)> + 'a {
        params[self.inputs().len()..]
            .iter()
            .zip(&self.updates)
            .flat_map(|(&old, update)| update.writes.iter().map(move |write| (old, write.data)))
    }

    /// Resolve all writes using reset and enable bits from the projected
    /// result.
    ///
    /// The selection callback may run for early registers before a later
    /// register reports a conflict. Write only into staged state and commit
    /// it on success.
    pub fn resolve_writes<'a>(
        &'a self,
        mut sample_bit: impl FnMut(usize) -> bool,
        mut select: impl FnMut(usize, BlockRegisterSource<'a>),
    ) -> Result<(), BlockEvalError> {
        for index in 0..self.updates.len() {
            select(index, self.resolve_write(index, &mut sample_bit)?);
        }
        Ok(())
    }

    /// Resolve one register's reset and enables from its sampled operands.
    ///
    /// The index must come from this plan's register list.
    pub fn resolve_write(
        &self,
        index: usize,
        mut sample_bit: impl FnMut(usize) -> bool,
    ) -> Result<BlockRegisterSource<'_>, BlockEvalError> {
        let update = &self.updates[index];
        if let Some((sample, active_low, value)) = &update.reset
            && sample_bit(*sample) != *active_low
        {
            return Ok(BlockRegisterSource::Reset(value));
        }
        let mut enabled: Option<&RegisterWrite> = None;
        for write in &update.writes {
            if write.enable.is_none_or(&mut sample_bit) {
                if let Some(first) = enabled {
                    return Err(BlockEvalError::ConflictingWrites {
                        register: self.registers()[index].name.clone(),
                        first: first.node_id,
                        second: write.node_id,
                    });
                }
                enabled = Some(write);
            }
        }
        Ok(enabled.map_or(BlockRegisterSource::Hold, |write| {
            BlockRegisterSource::Sample(write.data)
        }))
    }
}

impl BlockMetadata {
    /// Data inputs in port order, including reset pins. The clock is implicit.
    pub fn inputs(&self) -> &[BlockEvalField] {
        &self.inputs
    }

    /// Outputs in port order.
    pub fn outputs(&self) -> &[BlockEvalField] {
        &self.outputs
    }

    /// Register layout in declaration order, followed by child instances in
    /// preorder.
    pub fn registers(&self) -> &[BlockEvalField] {
        &self.registers
    }

    /// Create register state independent of each register's synchronous reset
    /// value.
    pub fn initial_state(&self, init: RegisterInit) -> Result<BlockState, BlockEvalError> {
        let values = match init {
            RegisterInit::AllZeros => self
                .registers()
                .iter()
                .map(|r| zero_ir_value_for_type(&r.ty))
                .collect(),
            RegisterInit::Random { seed } => {
                let mut rng = Pcg64Mcg::seed_from_u64(seed);
                self.registers()
                    .iter()
                    .map(|r| generate_uniform_value_with_rng(&mut rng, &r.ty))
                    .collect()
            }
            RegisterInit::Supplied(values) => {
                validate_values(BlockValueKind::Register, self.registers(), &values)?;
                values
            }
        };
        Ok(BlockState {
            owner: self.owner.clone(),
            values,
        })
    }

    /// Reject register state originating from another preparation.
    pub fn validate_state(&self, state: &BlockState) -> Result<(), BlockEvalError> {
        if Arc::ptr_eq(&self.owner, &state.owner) {
            Ok(())
        } else {
            Err(BlockEvalError::ForeignState)
        }
    }

    /// Check input count, widths and aggregate shapes in port order.
    pub fn validate_inputs(&self, inputs: &[IrValue]) -> Result<(), BlockEvalError> {
        validate_values(BlockValueKind::Input, self.inputs(), inputs)
    }

    /// Map cycle events to source sites and report any runtime failures before
    /// writes.
    pub fn check_events(
        &self,
        assertion_failures: Vec<AssertionFailure>,
        assumption_failures: Vec<AssumptionFailure>,
        trace_messages: Vec<TraceMessage>,
        cover_counts: Vec<CoverCount>,
    ) -> Result<BlockCycleEvents, BlockEvalError> {
        let cover_counts = self.cover_counts(cover_counts);
        if assertion_failures.is_empty() && assumption_failures.is_empty() {
            Ok(BlockCycleEvents {
                trace_messages,
                cover_counts,
            })
        } else {
            Err(BlockEvalError::Runtime(Box::new(BlockRuntimeFailure {
                assertion_failures,
                assumption_failures: assumption_failures
                    .into_iter()
                    .map(|a| BlockAssumptionFailure {
                        site: self.site(a.node_text_id),
                        kind: a.kind,
                    })
                    .collect(),
                trace_messages,
                cover_counts,
            })))
        }
    }

    /// Called functions retain their original package IDs.
    fn site(&self, id: usize) -> BlockEvalSite {
        self.event_sites
            .get(&id)
            .cloned()
            .unwrap_or_else(|| BlockEvalSite {
                instance: String::new(),
                node_text_id: id,
            })
    }

    fn cover_counts(&self, counts: Vec<CoverCount>) -> Vec<BlockCoverCount> {
        counts
            .into_iter()
            .map(|c| BlockCoverCount {
                site: self.site(c.node_text_id),
                label: c.label,
                count: c.count,
            })
            .collect()
    }
}

/// Check both arity and exact structural type at the public boundary.
fn validate_values(
    kind: BlockValueKind,
    fields: &[BlockEvalField],
    values: &[IrValue],
) -> Result<(), BlockEvalError> {
    if fields.len() != values.len() {
        return Err(BlockEvalError::ValueCount {
            kind,
            expected: fields.len(),
            actual: values.len(),
        });
    }
    for (field, value) in fields.iter().zip(values) {
        field.validate(kind, value)?;
    }
    Ok(())
}

impl BlockEvalField {
    /// Validate one bound port or register without allocating its type on
    /// success.
    pub fn validate(&self, kind: BlockValueKind, value: &IrValue) -> Result<(), BlockEvalError> {
        if value_matches_type(value, &self.ty) {
            Ok(())
        } else {
            Err(BlockEvalError::ValueType {
                kind,
                name: self.name.clone(),
                expected: self.ty.clone(),
                actual: value.type_(),
            })
        }
    }
}

/// Compare the structural type without allocating a temporary type tree.
fn value_matches_type(value: &IrValue, ty: &Type) -> bool {
    match (value, ty) {
        (IrValue::Bits(bits), Type::Bits(width)) => bits.get_bit_count() == *width,
        (IrValue::Tuple(values), Type::Tuple(fields)) => {
            values.len() == fields.len()
                && values
                    .iter()
                    .zip(fields)
                    .all(|(v, ty)| value_matches_type(v, ty))
        }
        (IrValue::Array(values), Type::Array(array)) => {
            // IrArray enforces this element type at construction, including for
            // empty arrays.
            values.elements().len() == array.element_count
                && values.element_type() == array.element_type.as_ref()
        }
        (IrValue::Token, Type::Token) => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_eval::test_fixtures::{
        CALLED_COVER, CHILD_BOUNDS, MODELED_EXTERNAL, SIBLING_STATE,
    };
    use crate::ir_eval::AssumptionFailureKind;
    use crate::ir_parser::Parser;

    #[test]
    fn metadata_keeps_snapshot_identity_and_child_sites_after_dropping_graph()
    -> Result<(), Box<dyn std::error::Error>> {
        let package = Parser::new(CHILD_BOUNDS)
            .parse_package()
            .map_err(|e| e.to_string())?;
        let plan = BlockEvalPlan::prepare_graph(&package, "parent")?;
        let state = plan.initial_state(RegisterInit::AllZeros)?;
        let projected_id = plan
            .graph()
            .nodes
            .iter()
            .find(|n| matches!(n.payload, NodePayload::ArrayIndex { .. }))
            .expect("fixture contains one indexed read")
            .text_id;
        let other = BlockEvalPlan::prepare_graph(&package, "parent")?.into_metadata();
        let metadata = plan.into_metadata();
        drop(package);

        metadata.validate_state(&state)?;
        assert_eq!(
            other.validate_state(&state),
            Err(BlockEvalError::ForeignState)
        );
        assert_eq!(metadata.inputs()[1].name, "which");
        assert_eq!(metadata.outputs()[0].name, "result");
        assert_eq!(metadata.registers()[0].name, "child.r");
        let err = metadata
            .check_events(
                vec![],
                vec![AssumptionFailure {
                    node_text_id: projected_id,
                    kind: AssumptionFailureKind::ArrayIndexOutOfBounds,
                }],
                vec![],
                vec![],
            )
            .unwrap_err();
        let BlockEvalError::Runtime(failure) = err else {
            panic!("expected a failed bounds assumption");
        };
        assert_eq!(
            failure.assumption_failures[0].site,
            BlockEvalSite {
                instance: "child".into(),
                node_text_id: 3,
            }
        );
        Ok(())
    }

    /// A policy can request calls even for tiny blocks. Only feedback
    /// should force their expansion.
    #[test]
    fn retain_calls_when_scheduling_allows() -> Result<(), Box<dyn std::error::Error>> {
        for (ir, top, child, expected) in [
            (MODELED_EXTERNAL, "top", "delay_model", Some("delay_model")),
            (CALLED_COVER, "pair", "leaf", Some("leaf")),
            (SIBLING_STATE, "pair", "leaf", None),
        ] {
            let package = Parser::new(ir).parse_package().map_err(|e| e.to_string())?;
            let (_, callees) =
                BlockEvalPlan::prepare_program(&package, top, |_| HashSet::from([child]))?;
            assert_eq!(
                callees
                    .iter()
                    .map(|graph| graph.name.as_str())
                    .collect::<Vec<_>>(),
                expected.as_slice(),
                "{ir}"
            );
        }
        Ok(())
    }

    /// Scheduling must remap both the data input and the later register
    /// read while preserving the two independent roots.
    #[test]
    fn native_cycle_keeps_separate_port_and_write_roots() -> Result<(), Box<dyn std::error::Error>>
    {
        let ir = r#"package test
top block delay(clk: clock, x: bits[8], y: bits[8]) {
  reg q(bits[8])
  x: bits[8] = input_port(name=x, id=1)
  old: bits[8] = register_read(register=q, id=2)
  w: () = register_write(x, register=q, id=3)
  y: () = output_port(old, name=y, id=4)
}"#;
        let pkg = Parser::new(ir)
            .parse_and_validate_package()
            .map_err(|e| e.to_string())?;
        let plan = BlockEvalPlan::prepare_graph(&pkg, "delay")?;
        let cycle = plan.graph();
        let [x, q] = cycle.params[..] else {
            panic!("expected input port and register read")
        };
        assert!(matches!(
            cycle.get_node(x).payload,
            NodePayload::InputPort { .. }
        ));
        assert!(matches!(
            cycle.get_node(q).payload,
            NodePayload::RegisterRead { .. }
        ));
        assert!(
            !cycle
                .nodes
                .iter()
                .any(|n| matches!(&n.payload, NodePayload::Param)
                    || matches!(&n.payload, NodePayload::Tuple(args) if !args.is_empty()))
        );
        // The projected port and register read refer to the original sources
        // through identity nodes until the caller simplifies the wiring.
        assert_eq!(cycle.results.len(), 2);
        for (&result, source) in cycle.results.iter().zip([q, x]) {
            assert_eq!(
                cycle.get_node(result).payload,
                NodePayload::Unop(crate::ir::Unop::Identity, source)
            );
        }
        assert_eq!(plan.register_write_samples().collect::<Vec<_>>(), [(q, 1)]);
        Ok(())
    }

    #[test]
    fn resolve_cycle_result_checks_state_and_backend_result_shape_before_selecting_writes() {
        let ir = r#"package test
top block sink(clk: clock, x: bits[1]) {
  reg q(bits[1])
  x: bits[1] = input_port(name=x, id=1)
  old: bits[1] = register_read(register=q, id=3)
  w: () = register_write(x, register=q, id=2)
}"#;
        let pkg = Parser::new(ir).parse_and_validate_package().unwrap();
        let plan = BlockEvalPlan::prepare(&pkg, "sink").unwrap();
        let state = plan.initial_state(RegisterInit::AllZeros).unwrap();
        let other = BlockEvalPlan::prepare(&pkg, "sink").unwrap();
        let valid = IrValue::make_tuple(&[IrValue::bool(true)]);
        assert!(matches!(
            other.resolve_cycle_result(&state, valid.clone(), BlockCycleEvents::default()),
            Err(BlockEvalError::ForeignState)
        ));

        let expected = Type::Tuple(vec![Box::new(Type::Bits(1))]);
        for malformed in [
            IrValue::bool(true),
            IrValue::make_tuple(&[]),
            IrValue::make_tuple(&[IrValue::make_ubits(2, 1).unwrap()]),
        ] {
            let malformed_ty = malformed.type_();
            let error = plan
                .resolve_cycle_result(&state, malformed, BlockCycleEvents::default())
                .unwrap_err();
            assert!(
                matches!(error, BlockEvalError::CycleResultType { expected: e, actual } if e == expected && actual == malformed_ty)
            );
        }
        let next = plan
            .resolve_cycle_result(&state, valid, BlockCycleEvents::default())
            .unwrap()
            .next_state;
        assert_eq!(state.values(), &[IrValue::bool(false)]);
        assert_eq!(next.values(), &[IrValue::bool(true)]);
    }

    #[test]
    fn bound_field_checks_element_type_even_in_nested_empty_arrays() {
        let expected = Type::Tuple(vec![Box::new(Type::new_array(Type::Bits(65), 0))]);
        let field = BlockEvalField {
            name: "a".to_owned(),
            ty: expected.clone(),
        };
        let value = IrValue::make_tuple(&[IrValue::make_array_typed(Type::Bits(65), &[]).unwrap()]);
        field.validate(BlockValueKind::Input, &value).unwrap();
        let invalid =
            IrValue::make_tuple(&[IrValue::make_array_typed(Type::Bits(64), &[]).unwrap()]);
        let error = field.validate(BlockValueKind::Input, &invalid).unwrap_err();
        assert!(
            matches!(error, BlockEvalError::ValueType { kind: BlockValueKind::Input, name, expected: e, actual }
            if name == "a" && e == expected && actual == invalid.type_())
        );
    }
}
