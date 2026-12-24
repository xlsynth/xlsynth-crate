// SPDX-License-Identifier: Apache-2.0

//! Model PIR assertions and arbitrary out-of-range results in BX proof IR.

use std::collections::{HashMap, HashSet};

use xlsynth_pir::block_invoke_inline::{BlockInvokeInliner, expand_iterations};
use xlsynth_pir::call_graph::{
    package_with_reachable_callees, reachable_functions_in_dependency_order,
};
use xlsynth_pir::ir::{
    Binop, Fn, NaryOp, Node, NodePayload, NodeRef, Package, PackageMember, Type, Unop,
};
use xlsynth_pir::ir_builder::{BValue, BuilderError, FnBuilder};
use xlsynth_pir::ir_rebase_ids::package_max_emitted_node_id;
use xlsynth_pir::ir_utils::{compact_and_toposort_in_place, get_topological};
use xlsynth_pir::{IrBits, IrValue};
use xlsynth_pir_opt::passes::dce::{get_dead_nodes, remove_dead_nodes};
use xlsynth_pir_opt::passes::ir_fn_rm_asserts::bypass_asserts_in_place;

use super::proof::MAX_PROOF_WORK;
use crate::lower::block_assertions::bypass_assertion_traces;

/// Expose just the assertion-bearing calls in a function property. The PIR
/// activation inputs already encode branch guards and iteration order. Keep
/// pure calls shared, including the node IDs used for bounds diagnostics.
pub(super) fn function_property(
    package: &Package,
    entry: &Fn,
    asserting: &HashSet<String>,
) -> Result<Package, String> {
    let mut proof = package_with_reachable_callees(package, entry)?;
    if asserting.contains(entry.name.as_str()) {
        let expanded = BlockInvokeInliner::new(&proof)?.inline_function_where(
            &entry.name,
            MAX_PROOF_WORK,
            |name| asserting.contains(name),
        )?;
        proof = package_with_reachable_callees(&proof, &expanded)?;
    }
    let mut allocation = ProofAllocation {
        last_id: package_max_emitted_node_id(&proof),
        remaining: MAX_PROOF_WORK,
    };
    let top = proof.get_top_fn_mut().ok_or("missing function property")?;
    if top.ret_ty != Type::Bits(1) {
        return Err("expected a Boolean function property".into());
    }
    // Equality failure traces carry diagnostics for concrete replay only.
    bypass_assertion_traces(top);
    // Match the transition's data-output layout so both forms use the same
    // assertion lifting, marked-access instrumentation and model tagging.
    let result = top.ret_node_ref.ok_or("missing function property result")?;
    let ty = Type::Tuple(vec![Box::new(Type::Bits(1))]);
    top.ret_node_ref =
        Some(allocation.append(top, ty.clone(), NodePayload::Tuple(vec![result]))?);
    top.ret_ty = ty;
    Ok(proof)
}

/// One arbitrary result for a potentially out-of-bounds marked access.
/// Multiple calls to the same site share its node ID but have distinct slots.
#[derive(Debug, Clone)]
pub(super) struct Choice {
    pub(super) ty: Type,
    pub(super) node_id: usize,
}

/// The transition returns outputs, next state and an optional assertion bit.
/// When choices exist, its additional inputs are one enable bit followed by
/// the arbitrary results in signature order.
#[derive(Clone)]
pub(super) struct TransitionChecks {
    pub(super) choices: Vec<Choice>,
    pub(super) assertion_index: Option<usize>,
}

impl TransitionChecks {
    /// Materialization cost of the arbitrary inputs for one evaluation.
    pub(super) fn choice_work(&self) -> usize {
        self.choices
            .iter()
            .map(|choice| crate::typed::value_layout_work(&choice.ty))
            .fold(0, usize::saturating_add)
    }

    /// Include the hardware assertion cone before rewriting marked accesses.
    pub(super) fn prepare(package: &mut Package) -> Result<Self, String> {
        let top = package.get_top_fn().ok_or("missing proof transition")?;
        let Type::Tuple(fields) = &top.ret_ty else {
            return Err("expected a transition result tuple".into());
        };
        let field_count = fields.len();
        let mut predicates = Vec::new();
        for member in &package.members {
            let graph = member.graph();
            for node in &graph.nodes {
                let reason = match &node.payload {
                    NodePayload::Assert { activate, .. } if graph.name == top.name => {
                        predicates.push(*activate);
                        continue;
                    }
                    // Assertions in linked function bodies need per-call
                    // sampling. Never silently discard them.
                    NodePayload::Assert { label, message, .. } if label.is_empty() => {
                        format!("hardware assertion with message {message:?}")
                    }
                    NodePayload::Assert { label, .. } => format!("hardware assertion '{label}'"),
                    NodePayload::Binop(Binop::Umulp | Binop::Smulp, ..) => {
                        "partial-product multiply".to_owned()
                    }
                    _ => continue,
                };
                return Err(format!(
                    "bounded proof does not yet support reachable {reason} in '{}'",
                    graph.name
                ));
            }
        }
        let assertion_index = if predicates.is_empty() {
            None
        } else {
            let mut allocation = ProofAllocation {
                last_id: package_max_emitted_node_id(package),
                remaining: MAX_PROOF_WORK,
            };
            let top = package.get_top_fn_mut().ok_or("missing proof transition")?;
            let holds = allocation
                .conjunction(top, predicates)?
                .ok_or("missing assertion predicates")?;
            expose_assertions(top, &[holds])?;
            Some(field_count)
        };
        Ok(Self {
            assertion_index,
            choices: instrument(package)?,
        })
    }

    /// Match concrete tick sampling, including the physical reset mask.
    pub(super) fn edge_assertion(
        &self,
        builder: &mut FnBuilder,
        sampled: BValue,
        asserted_reset: Option<BValue>,
    ) -> Result<Option<BValue>, BuilderError> {
        let Some(index) = self.assertion_index else {
            return Ok(None);
        };
        let mut holds = builder.tuple_index(sampled, index)?;
        if let Some(reset) = asserted_reset {
            holds = builder.or(reset, holds)?;
        }
        Ok(Some(holds))
    }
}

/// Keep each assertion distinct when moving it from a callee to its caller.
/// The normal proof pass combines them only after replay has kept the labels.
pub(super) struct CalleeAssertion {
    pub index: usize,
    pub label: String,
    pub message: String,
}

pub(super) fn lift_assertions(package: &mut Package) -> Result<Vec<CalleeAssertion>, String> {
    let top = package.get_top_fn_mut().ok_or("missing proof transition")?;
    let Type::Tuple(fields) = &top.ret_ty else {
        return Err("expected a transition result tuple".into());
    };
    let mut assertions = Vec::new();
    let mut predicates = Vec::new();
    for node in &top.nodes {
        if let NodePayload::Assert {
            activate,
            label,
            message,
            ..
        } = &node.payload
        {
            assertions.push(CalleeAssertion {
                index: fields.len() + predicates.len(),
                label: label.clone(),
                message: message.clone(),
            });
            predicates.push(*activate);
        }
    }
    if !predicates.is_empty() {
        expose_assertions(top, &predicates)?;
    }
    Ok(assertions)
}

fn expose_assertions(top: &mut Fn, predicates: &[NodeRef]) -> Result<(), String> {
    let ret = top.ret_node_ref.ok_or("missing proof transition result")?;
    let NodePayload::Tuple(fields) = &mut top.get_node_mut(ret).payload else {
        return Err("expected a transition result tuple".into());
    };
    fields.extend_from_slice(predicates);
    let Type::Tuple(types) = &mut top.ret_ty else {
        return Err("expected a transition result tuple type".into());
    };
    types.extend(predicates.iter().map(|_| Box::new(Type::Bits(1))));
    top.get_node_mut(ret).ty = top.ret_ty.clone();
    bypass_asserts_in_place(top);
    *top = remove_dead_nodes(top);
    Ok(())
}

/// An instrumented callee with extra arguments at each executed call site.
struct Callee<'a> {
    source: &'a Fn,
    choices: Vec<Choice>,
}

/// Rewrite bottom-up so each caller can pass fresh parameters to each
/// invocation while the callee definition and its result type stay shared.
fn instrument(package: &mut Package) -> Result<Vec<Choice>, String> {
    if !package
        .members
        .iter()
        .any(|m| m.graph().nodes.iter().any(|n| marked(&n.payload)))
    {
        return Ok(Vec::new());
    }
    let top = package.get_top_fn().ok_or("missing proof transition")?;
    let mut allocation = ProofAllocation {
        last_id: package_max_emitted_node_id(package),
        remaining: MAX_PROOF_WORK,
    };
    let ordered = reachable_functions_in_dependency_order(package, &[&top.name])?;
    // A zero-trip body can itself contain a huge loop. Only its caller's
    // operands are evaluated, so exclude this edge before rewriting callees.
    let mut executed = HashSet::from([top.name.as_str()]);
    for source in ordered.iter().rev() {
        if executed.contains(source.name.as_str()) {
            executed.extend(source.nodes.iter().filter_map(executed_callee));
        }
    }
    let mut callees = HashMap::new();
    let mut edits = HashMap::new();
    for source in ordered {
        if !executed.contains(source.name.as_str()) {
            edits.insert(source.name.clone(), None);
        } else if source.nodes.iter().any(|node| {
            marked(&node.payload)
                || empty_iteration_result(node).is_some()
                || executed_callee(node).is_some_and(|name| callees.contains_key(name))
        }) {
            let mut rewrite = Rewrite::new(source, &mut allocation);
            rewrite.instrument(source, &callees)?;
            if !rewrite.choices.is_empty() {
                callees.insert(
                    source.name.as_str(),
                    Callee {
                        source,
                        choices: rewrite.choices,
                    },
                );
            }
            edits.insert(source.name.clone(), Some(rewrite.f));
        }
    }
    let choices = callees
        .remove(top.name.as_str())
        .map(|top| top.choices)
        .unwrap_or_default();
    // Apply every edit together so an unsuccessful rewrite leaves the
    // original package intact.
    package
        .members
        .retain_mut(|member| match edits.remove(&member.graph().name) {
            Some(Some(f)) => {
                *member = PackageMember::Function(f);
                true
            }
            Some(None) => false,
            None => true,
        });
    Ok(choices)
}

pub(super) fn marked(payload: &NodePayload) -> bool {
    matches!(
        payload,
        NodePayload::ArrayIndex {
            assumed_in_bounds: true,
            ..
        } | NodePayload::ArrayUpdate {
            assumed_in_bounds: true,
            ..
        }
    )
}

/// The value of a statically empty iteration has no callee dependency.
fn empty_iteration_result(node: &Node) -> Option<NodePayload> {
    match &node.payload {
        NodePayload::CountedFor {
            init,
            trip_count: 0,
            ..
        } => Some(NodePayload::Unop(Unop::Identity, *init)),
        NodePayload::Map { .. } if matches!(&node.ty, Type::Array(a) if a.element_count == 0) => {
            Some(NodePayload::Array(vec![]))
        }
        _ => None,
    }
}

/// Identifies calls whose body is evaluated at least once.
pub(super) fn executed_callee(node: &Node) -> Option<&str> {
    if empty_iteration_result(node).is_some() {
        return None;
    }
    node.payload.callee_name()
}

/// Allocates unique package IDs and bounds additional IR materialized before
/// the symbolic schedule's own expansion accounting runs.
struct ProofAllocation {
    last_id: usize,
    remaining: usize,
}

impl ProofAllocation {
    fn charge(&mut self, count: usize) -> Result<(), String> {
        self.remaining = self.remaining.checked_sub(count).ok_or_else(|| {
            format!("bounds instrumentation exceeds the symbolic unrolling limit of {MAX_PROOF_WORK} work units")
        })?;
        Ok(())
    }

    fn append(&mut self, f: &mut Fn, ty: Type, payload: NodePayload) -> Result<NodeRef, String> {
        self.charge(1)?;
        self.last_id = self
            .last_id
            .checked_add(1)
            .ok_or("proof node IDs overflow usize")?;
        let index = f.nodes.len();
        f.nodes.push(Node {
            text_id: self.last_id,
            name: None,
            ty,
            payload,
            pos: None,
        });
        Ok(NodeRef { index })
    }

    /// An empty conjunction needs no predicate node.
    fn conjunction(
        &mut self,
        f: &mut Fn,
        mut checks: Vec<NodeRef>,
    ) -> Result<Option<NodeRef>, String> {
        checks.sort_unstable_by_key(|r| r.index);
        checks.dedup();
        match checks.as_slice() {
            [] => Ok(None),
            [only] => Ok(Some(*only)),
            _ => self
                .append(f, Type::Bits(1), NodePayload::Nary(NaryOp::And, checks))
                .map(Some),
        }
    }

    /// Records the unsigned check at each indexed dimension using the full
    /// index width. A dimension of four already covers every two-bit index.
    fn check_indices(
        &mut self,
        f: &mut Fn,
        source: &Fn,
        array: NodeRef,
        indices: &[NodeRef],
    ) -> Result<Option<NodeRef>, String> {
        let mut checks = Vec::new();
        let mut ty = source.get_node_ty(array);
        for &index in indices {
            let Type::Array(dim) = ty else {
                return Err("expected an indexed array dimension".into());
            };
            let Type::Bits(width) = *source.get_node_ty(index) else {
                return Err("expected a bits index".into());
            };
            ty = &dim.element_type;
            let count = dim.element_count;
            if count == 0 {
                checks.push(self.append(
                    f,
                    Type::Bits(1),
                    NodePayload::Literal(IrValue::bool(false)),
                )?);
            } else if width >= (usize::BITS - count.leading_zeros()) as usize {
                let limit =
                    IrBits::make_ubits(width, u64::try_from(count).map_err(|e| e.to_string())?)
                        .map_err(|e| e.to_string())?;
                if let NodePayload::Literal(IrValue::Bits(value)) = &source.get_node(index).payload
                    && value.ult(&limit)
                {
                    continue;
                }
                let limit = self.append(
                    f,
                    Type::Bits(width),
                    NodePayload::Literal(IrValue::Bits(limit)),
                )?;
                checks.push(self.append(
                    f,
                    Type::Bits(1),
                    NodePayload::Binop(Binop::Ult, index, limit),
                )?);
            }
        }
        self.conjunction(f, checks)
    }
}

/// A single rewritten graph. All uses of a marked node see the same result.
/// Only a separate execution of that node introduces another choice.
struct Rewrite<'a> {
    f: Fn,
    allocation: &'a mut ProofAllocation,
    reserved: HashSet<&'a str>,
    enabled: Option<NodeRef>,
    choices: Vec<Choice>,
}

impl<'a> Rewrite<'a> {
    fn new(source: &'a Fn, allocation: &'a mut ProofAllocation) -> Self {
        let mut f = source.clone();
        for node in &mut f.nodes {
            if let Some(result) = empty_iteration_result(node) {
                replace_operation(node, result);
            }
        }
        Self {
            f,
            allocation,
            reserved: source
                .nodes
                .iter()
                .filter_map(|n| n.name.as_deref())
                .collect(),
            enabled: None,
            choices: Vec::new(),
        }
    }

    /// Append in signature order. The allocated text ID distinguishes the
    /// generated names from each other, even when callee node IDs repeat.
    fn param(&mut self, ty: Type) -> Result<NodeRef, String> {
        let param = self
            .allocation
            .append(&mut self.f, ty, NodePayload::Param)?;
        let node = self.f.get_node_mut(param);
        let mut name = format!("bx_choice_{}", node.text_id);
        while self.reserved.contains(name.as_str()) {
            name.push('_');
        }
        node.name = Some(name);
        self.f.params.push(param);
        Ok(param)
    }

    /// Ordinary calls retain their signature when no choice is needed.
    fn enabled(&mut self) -> Result<NodeRef, String> {
        if let Some(enabled) = self.enabled {
            return Ok(enabled);
        }
        let enabled = self.param(Type::Bits(1))?;
        self.enabled = Some(enabled);
        Ok(enabled)
    }

    fn choice(&mut self, choice: &Choice) -> Result<NodeRef, String> {
        self.allocation
            .charge(crate::typed::value_layout_work(&choice.ty))?;
        let param = self.param(choice.ty.clone())?;
        self.choices.push(choice.clone());
        Ok(param)
    }

    /// Use the ordinary unmarked operation unless arbitrary results are
    /// enabled and some dimension is out of range. For an update the choice
    /// covers the entire resulting array.
    fn access(&mut self, source: &Fn, site: NodeRef, dead: bool) -> Result<(), String> {
        let node = source.get_node(site);
        let (array, indices) = match &mut self.f.get_node_mut(site).payload {
            NodePayload::ArrayIndex {
                array,
                indices,
                assumed_in_bounds,
            }
            | NodePayload::ArrayUpdate {
                array,
                indices,
                assumed_in_bounds,
                ..
            } => {
                *assumed_in_bounds = false;
                (*array, indices.clone())
            }
            _ => unreachable!("marked array operation"),
        };
        if dead || node.ty.checked_bit_count() == Some(0) {
            return Ok(());
        }
        let Some(valid) = self
            .allocation
            .check_indices(&mut self.f, source, array, &indices)?
        else {
            // Literal values or index widths guarantee that every index fits.
            return Ok(());
        };
        let enabled = self.enabled()?;
        let arbitrary = self.choice(&Choice {
            ty: node.ty.clone(),
            node_id: node.text_id,
        })?;
        let invalid = self.allocation.append(
            &mut self.f,
            Type::Bits(1),
            NodePayload::Unop(Unop::Not, valid),
        )?;
        let selector = self.allocation.append(
            &mut self.f,
            Type::Bits(1),
            NodePayload::Nary(NaryOp::And, vec![enabled, invalid]),
        )?;
        let payload = self.f.get_node(site).payload.clone();
        let ordinary = self
            .allocation
            .append(&mut self.f, node.ty.clone(), payload)?;
        replace_operation(
            self.f.get_node_mut(site),
            NodePayload::Sel {
                selector,
                cases: vec![ordinary, arbitrary],
                default: None,
            },
        );
        Ok(())
    }

    /// Share the enable bit but give each call its own independent choices.
    fn invoke(&mut self, site: NodeRef, callee: &Callee<'_>) -> Result<(), String> {
        let enabled = self.enabled()?;
        let start = self.f.params.len();
        for choice in &callee.choices {
            self.choice(choice)?;
        }
        let NodePayload::Invoke { operands, .. } = &mut self.f.graph.nodes[site.index].payload
        else {
            unreachable!("expected an invoke");
        };
        operands.push(enabled);
        operands.extend_from_slice(&self.f.params[start..]);
        Ok(())
    }

    /// Expand only maps and loops whose bodies require extra parameters.
    fn iterations(
        &mut self,
        source: &Node,
        site: NodeRef,
        callee: &Callee<'_>,
    ) -> Result<(), String> {
        let unroll_work = match &source.payload {
            NodePayload::Map { .. } => {
                let Type::Array(dim) = &source.ty else {
                    return Err("expected array map result".into());
                };
                let lane = 1usize
                    .saturating_add(crate::typed::ir_type_nodes(&callee.source.get_param(0).ty))
                    .saturating_add(crate::typed::ir_type_nodes(&callee.source.ret_ty));
                dim.element_count.saturating_mul(lane)
            }
            NodePayload::CountedFor {
                trip_count,
                invariant_args,
                ..
            } => {
                // Each generated call also copies every loop-invariant operand.
                let iteration = 1usize
                    .saturating_add(crate::typed::ir_type_nodes(&callee.source.ret_ty))
                    .saturating_add(invariant_args.len());
                trip_count.saturating_mul(iteration)
            }
            _ => unreachable!("unrolling only maps and counted loops"),
        };
        self.allocation.charge(unroll_work)?;
        let first = self.f.nodes.len();
        let result = expand_iterations(
            source,
            callee.source,
            &mut self.f.nodes,
            &mut self.allocation.last_id,
        )?;
        replace_operation(self.f.get_node_mut(site), result);
        for index in first..self.f.nodes.len() {
            match &mut self.f.nodes[index].payload {
                NodePayload::Invoke { .. } => self.invoke(NodeRef { index }, callee)?,
                NodePayload::ArrayIndex {
                    assumed_in_bounds, ..
                } => {
                    // The map unroller created this read at a literal lane in
                    // 0..count.
                    *assumed_in_bounds = false;
                }
                _ => { /* Induction and array index literals have no contracts. */ }
            }
        }
        Ok(())
    }

    /// Analyze liveness once after replacing empty iterations. Rewrites
    /// preserve original site references and only add edges to new nodes.
    fn instrument(
        &mut self,
        source: &Fn,
        callees: &HashMap<&str, Callee<'_>>,
    ) -> Result<(), String> {
        let dead: HashSet<_> = get_dead_nodes(&self.f).into_iter().collect();
        for site in get_topological(source) {
            let node = source.get_node(site);
            if marked(&node.payload) {
                self.access(source, site, dead.contains(&site))?;
            } else if let Some(callee) = executed_callee(node).and_then(|name| callees.get(name)) {
                if matches!(node.payload, NodePayload::Invoke { .. }) {
                    self.invoke(site, callee)?;
                } else {
                    self.iterations(node, site, callee)?;
                }
            }
        }
        compact_and_toposort_in_place(&mut self.f)
    }
}

/// Dotted default names must follow the new operator on serialization.
fn replace_operation(node: &mut Node, payload: NodePayload) {
    if node.name.as_deref().is_some_and(|name| name.contains('.')) {
        node.name = None;
    }
    node.payload = payload;
}

#[cfg(test)]
mod tests {
    use super::instrument;
    use xlsynth_pir::IrValue;
    use xlsynth_pir::call_graph::package_with_reachable_callees;
    use xlsynth_pir::ir::Type;
    use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn_in_package};
    use xlsynth_pir::ir_parser::Parser;
    use xlsynth_pir::ir_value_utils::zero_ir_value_for_type;
    use xlsynth_pir::ir_verify::verify_package;

    #[test]
    fn failed_transition_rewrite_preserves_prepared_callees() {
        let mut package = Parser::new(
            r#"package overflow
fn read(i: bits[2] id=1) -> bits[1] {
  table: bits[1][2] = literal(value=[0, 1], id=2)
  ret bit: bits[1] = array_index(table, indices=[i], assumed_in_bounds=true, id=3)
}
top fn step(i: bits[2] id=4) -> (bits[1]) {
  bit: bits[1] = invoke(i, to_apply=read, id=5)
  ret result: (bits[1]) = tuple(bit, id=6)
}
"#,
        )
        .parse_and_validate_package()
        .unwrap();
        let top = package.get_top_fn_mut().unwrap();
        let ret = top.ret_node_ref.unwrap();
        // The callee needs seven IDs. The caller then needs two more
        // parameters, but only one ID remains.
        top.get_node_mut(ret).text_id = usize::MAX - 8;
        let before = package.to_string();
        assert_eq!(
            instrument(&mut package).unwrap_err(),
            "proof node IDs overflow usize"
        );
        assert_eq!(package.to_string(), before);
    }

    #[test]
    fn empty_iterations_need_no_choices_or_body_expansion() {
        let original = Parser::new(r#"package skipped
fn leaf(i: bits[24] id=1, acc: bits[1] id=2) -> bits[1] {
  table: bits[1][1] = literal(value=[0], id=3)
  ret read: bits[1] = array_index(table, indices=[i], assumed_in_bounds=true, id=4)
}
fn outer_body(i: bits[1] id=5, acc: bits[1] id=6, arg: bits[1] id=7) -> bits[1] {
  ret result: bits[1] = counted_for(acc, trip_count=2000000, stride=1, body=leaf, id=8)
}
fn map_body(arg: bits[1] id=9) -> bits[2] {
  result: bits[1] = counted_for(arg, trip_count=2000000, stride=1, body=leaf, id=10)
  ret wide: bits[2] = zero_ext(result, new_bit_count=2, id=11)
}
fn empty_loop(x: bits[1] id=12) -> bits[1] {
  ret result: bits[1] = counted_for(x, trip_count=0, stride=1, body=outer_body, invariant_args=[x], id=13)
}
top fn transition(loop_i: bits[1] id=14, map_i: bits[1] id=15) -> (bits[1], bits[2][0], bits[1]) {
  table: bits[1][1] = literal(value=[1], id=16)
  arg: bits[1] = array_index(table, indices=[loop_i], assumed_in_bounds=true, id=17)
  zero: bits[1] = literal(value=0, id=18)
  result: bits[1] = counted_for(zero, trip_count=0, stride=1, body=outer_body, invariant_args=[arg], id=19)
  empty: bits[1][0] = array(id=20)
  rows: bits[1][0][1] = array(empty, id=21)
  input: bits[1][0] = array_index(rows, indices=[map_i], assumed_in_bounds=true, id=22)
  mapped: bits[2][0] = map(input, to_apply=map_body, id=23)
  x: bits[1] = invoke(zero, to_apply=empty_loop, id=24)
  ret fields: (bits[1], bits[2][0], bits[1]) = tuple(result, mapped, x, id=25)
}
"#).parse_and_validate_package().unwrap();
        // Executing the same body exceeds the budget before unrolling.
        let mut huge =
            package_with_reachable_callees(&original, original.get_fn("outer_body").unwrap())
                .unwrap();
        assert_eq!(
            instrument(&mut huge).unwrap_err(),
            format!(
                "bounds instrumentation exceeds the symbolic unrolling limit of {} work units",
                super::MAX_PROOF_WORK
            )
        );
        let mut bounds_free =
            package_with_reachable_callees(&original, original.get_fn("empty_loop").unwrap())
                .unwrap();
        assert!(instrument(&mut bounds_free).unwrap().is_empty());
        verify_package(&bounds_free).unwrap();
        assert_eq!(bounds_free.members.len(), 1);
        assert_eq!(bounds_free.get_top_fn().unwrap().ret_ty, Type::Bits(1));

        let mut checked = original;
        assert!(instrument(&mut checked).unwrap().is_empty());
        verify_package(&checked).unwrap();
        assert_eq!(checked.members.len(), 2);
        let transition = checked.get_top_fn().unwrap();
        let args = [IrValue::bool(true), IrValue::bool(true)];
        let FnEvalResult::Success(result) = eval_fn_in_package(&checked, transition, &args) else {
            panic!("empty iterations should not require extra arguments");
        };
        assert_eq!(
            result.value,
            IrValue::make_tuple(&[
                IrValue::bool(false),
                IrValue::make_array_typed(Type::Bits(2), &[]).unwrap(),
                IrValue::bool(false),
            ])
        );
    }

    #[test]
    fn invalid_update_can_replace_the_whole_array_when_enabled() {
        let mut checked = Parser::new(r#"package bounds
top fn transition(row: bits[2] id=1, col: bits[80] id=2) -> (bits[1][3][2]) {
  table: bits[1][3][2] = literal(value=[[0, 0, 0], [0, 0, 0]], id=3)
  bit: bits[1] = literal(value=1, id=4)
  updated: bits[1][3][2] = array_update(table, bit, indices=[row, col], assumed_in_bounds=true, id=5)
  ret fields: (bits[1][3][2]) = tuple(updated, id=6)
}
"#).parse_and_validate_package().unwrap();
        let choices = instrument(&mut checked).unwrap();
        verify_package(&checked).unwrap();
        let transition = checked.get_top_fn().unwrap();
        let arbitrary = IrValue::parse_typed(
            "[[bits[1]:1, bits[1]:0, bits[1]:0], [bits[1]:0, bits[1]:1, bits[1]:0]]",
        )
        .unwrap();
        let valid = IrValue::parse_typed(
            "[[bits[1]:0, bits[1]:0, bits[1]:0], [bits[1]:0, bits[1]:0, bits[1]:1]]",
        )
        .unwrap();
        let original = zero_ir_value_for_type(&arbitrary.type_());
        assert!(
            matches!(choices.as_slice(), [choice] if choice.node_id == 5 && choice.ty == arbitrary.type_())
        );
        for (row, col, enabled, expected) in [
            (1, "bits[80]:2", true, &valid),
            (2, "bits[80]:2", true, &arbitrary),
            (1, "bits[80]:0x10000000000000000", true, &arbitrary),
            (2, "bits[80]:2", false, &original),
        ] {
            let args = [
                IrValue::make_ubits(2, row).unwrap(),
                IrValue::parse_typed(col).unwrap(),
                IrValue::bool(enabled),
                arbitrary.clone(),
            ];
            let FnEvalResult::Success(result) = eval_fn_in_package(&checked, transition, &args)
            else {
                panic!("instrumented transition failed");
            };
            assert_eq!(&result.value.get_element(0).unwrap(), expected);
        }
    }

    #[test]
    fn calls_lanes_and_iterations_have_independent_choices_but_fanout_shares_one() {
        let mut checked = Parser::new(r#"package bounds
fn read(i: bits[1] id=1) -> bits[1] {
  table: bits[1][1] = literal(value=[0], id=2)
  ret read_bit: bits[1] = array_index(table, indices=[i], assumed_in_bounds=true, id=3)
}
fn body(i: bits[1] id=4, acc: bits[1] id=5, idx: bits[1] id=6) -> bits[1] {
  bit: bits[1] = invoke(idx, to_apply=read, id=7)
  ret next_bit: bits[1] = xor(acc, bit, id=8)
}
top fn transition(idx: bits[1] id=9) -> (bits[1], bits[1], bits[1][2], bits[1]) {
  shared: bits[1] = invoke(idx, to_apply=read, id=10)
  lanes: bits[1][2] = array(idx, idx, id=11)
  mapped: bits[1][2] = map(lanes, to_apply=read, id=12)
  init: bits[1] = literal(value=0, id=13)
  loop_result: bits[1] = counted_for(init, trip_count=2, stride=1, body=body, invariant_args=[idx], id=14)
  ret fields: (bits[1], bits[1], bits[1][2], bits[1]) = tuple(shared, shared, mapped, loop_result, id=15)
}
"#).parse_and_validate_package().unwrap();
        let choices = instrument(&mut checked).unwrap();
        verify_package(&checked).unwrap();
        assert_eq!(choices.len(), 5);
        assert!(
            choices
                .iter()
                .all(|c| c.node_id == 3 && c.ty == Type::Bits(1))
        );
        let transition = checked.get_top_fn().unwrap();
        for (invalid, enabled) in [(true, true), (false, true), (true, false)] {
            let args = [invalid, enabled, true, false, true, true, false].map(IrValue::bool);
            let FnEvalResult::Success(result) = eval_fn_in_package(&checked, transition, &args)
            else {
                panic!("instrumented transition failed");
            };
            let bit = IrValue::bool(invalid && enabled);
            assert_eq!(
                result.value,
                IrValue::make_tuple(&[
                    bit.clone(),
                    bit.clone(),
                    IrValue::make_array(&[IrValue::bool(false), bit.clone()]).unwrap(),
                    bit,
                ])
            );
        }
    }
}
