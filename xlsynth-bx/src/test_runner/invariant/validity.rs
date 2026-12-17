// SPDX-License-Identifier: Apache-2.0

//! Two-copy validity checking with the ordinary BX invariant runner.

use super::super::proof_bounds::{CalleeAssertion, lift_assertions};
use super::super::quickcheck::Stimulus;
use super::{
    BxInvariantCase, BxInvariantProof, BxInvariantSuite, InputDomain, InvariantHarness,
    MAX_PROOF_WORK, PreparedBlock, conjunction, prepare_block_program, prepare_block_transition,
    proof_function_name,
};
use crate::ast::{InvariantLemma, Param};
use crate::{CheckedModule, ImportOptions, ResetBehavior};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_transition::{BlockTransition, TransitionPort};
use xlsynth_pir::ir::{Package, Register, Type};
use xlsynth_pir::ir_builder::{BValue, BuilderError, FnBuilder, FunctionBatch, InvokeSignature};
use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn};
use xlsynth_pir::ir_inline::package_with_reachable_callees;
use xlsynth_pir::validity::{self, SignalKind, SignalPath, ValidityRule};

const COPIES: [&str; 2] = ["left", "right"];

/// Use the same copy ordering for parameters, ports, registers and replay.
fn paired_names(name: &str) -> [String; 2] {
    COPIES.map(|side| format!("{side}_{name}"))
}

/// Project the same tuple member in both copies of the transition.
fn paired_field(
    b: &mut FnBuilder,
    [left, right]: [BValue; 2],
    index: usize,
) -> Result<[BValue; 2], BuilderError> {
    Ok([b.tuple_index(left, index)?, b.tuple_index(right, index)?])
}

/// A shared signal path with `values` ordered by block copy: `[left, right]`.
struct Pair {
    path: SignalPath,
    values: [BValue; 2],
}

impl Pair {
    fn new(kind: SignalKind, name: &str, values: [BValue; 2]) -> Self {
        Self {
            path: SignalPath {
                kind,
                name: name.into(),
                indices: vec![],
            },
            values,
        }
    }

    /// Both copies receive a separate value, except for the shared reset.
    fn parameters(
        builder: &mut FnBuilder,
        kind: SignalKind,
        name: &str,
        ty: &Type,
    ) -> Result<Self, BuilderError> {
        let [left, right] = paired_names(name);
        let values = [
            builder.param(&left, ty.clone())?,
            builder.param(&right, ty.clone())?,
        ];
        Ok(Self::new(kind, name, values))
    }

    fn field(&self, b: &mut FnBuilder, index: usize) -> Result<Self, BuilderError> {
        let mut path = self.path.clone();
        path.indices.push(index);
        Ok(Self {
            path,
            values: paired_field(b, self.values, index)?,
        })
    }
}

/// A pure input predicate shared by all proof frames and counterexample replay.
pub(super) struct InputContract {
    name: String,
    signature: InvokeSignature,
    work: usize,
}

impl InputContract {
    /// Bind input pairs in program order, independent of physical port order.
    fn compile(
        proof: &mut BxInvariantProof,
        checked: &CheckedModule,
        params: &[Param],
        guards: &GuardIndex<'_>,
    ) -> Result<Self, BuilderError> {
        let h = &proof.harness;
        let mut batch = FunctionBatch::new(&mut proof.transition_package)?;
        let name = proof_function_name(batch.package(), "validity_inputs".into());
        let mut builder = FnBuilder::new(&name);
        let mut ports = Vec::with_capacity(params.len());
        for (param, &index) in params.iter().zip(h.input_indices.iter().step_by(2)) {
            let ty = &h.transition.inputs[index].ty;
            let pair = Pair::parameters(&mut builder, SignalKind::Input, &param.name, ty)?;
            let domain =
                Stimulus::new(&param.ty, ty, checked).map_err(BuilderError::InvalidOperation)?;
            ports.push((pair, domain));
        }
        let inputs = ports.iter().map(|(pair, domain)| (pair, Some(domain)));
        let result = guards.agreement(&mut builder, inputs, &[])?;
        batch.append(builder, result)?;
        let function = batch
            .package()
            .get_fn(&name)
            .expect("appended validity predicate");
        Ok(Self {
            name,
            signature: InvokeSignature::from_function(function)?,
            work: function.nodes.len() + 1,
        })
    }

    /// Charge the expanded body even though this frame only needs a call.
    pub(super) fn apply(
        &self,
        builder: &mut FnBuilder,
        values: &[BValue],
        budget: &mut usize,
    ) -> Result<BValue, String> {
        *budget = budget
            .checked_sub(self.work)
            .ok_or("validity predicate exceeds the symbolic unrolling limit")?;
        builder
            .invoke_with_signature(&self.signature, values)
            .map_err(|e| e.to_string())
    }
}

impl BxInvariantProof {
    /// Never replay an illegal input pair as a reachable failure. Evaluate
    /// the same predicate used by the solver, including on the reset edge.
    pub(in crate::test_runner) fn validate_input_pairs<'a>(
        &self,
        drives: impl Iterator<Item = &'a [IrValue]>,
    ) -> Result<(), String> {
        let Some(contract) = &self.validity else {
            return Ok(());
        };
        let inputs = self
            .transition_package
            .get_fn(&contract.name)
            .ok_or("missing validity input predicate")?;
        for drive in drives {
            let data = &drive[..self.harness.input_indices.len()];
            let FnEvalResult::Success(result) = eval_fn(inputs, data) else {
                return Err("could not evaluate the validity input contract".into());
            };
            if !result.value.bits_equals_u64_value(1) {
                return Err("counterexample violates the validity input contract".into());
            }
        }
        Ok(())
    }
}

/// Index port guards and their tuple prefixes once for both copies.
struct GuardIndex<'a> {
    by_payload: HashMap<&'a SignalPath, &'a SignalPath>,
    tuples: HashSet<(SignalKind, &'a str, &'a [usize])>,
}

impl<'a> GuardIndex<'a> {
    fn new(rules: &'a [ValidityRule]) -> Self {
        let mut by_payload = HashMap::new();
        let mut tuples = HashSet::new();
        for rule in rules.iter().filter(|r| r.data.kind != SignalKind::Register) {
            let data = &rule.data;
            by_payload.insert(data, &rule.guard);
            for i in 0..data.indices.len() {
                tuples.insert((data.kind, data.name.as_str(), &data.indices[..i]));
            }
        }
        Self { by_payload, tuples }
    }

    /// Observable inputs agree and satisfy their declared domains. Outputs
    /// have no domain assumption, but may also use inputs as guards.
    fn agreement<'p>(
        &self,
        b: &mut FnBuilder,
        ports: impl Iterator<Item = (&'p Pair, Option<&'p Stimulus>)> + Clone,
        input_guards: &'p [Pair],
    ) -> Result<BValue, BuilderError> {
        let roots = ports
            .clone()
            .map(|(p, _)| p)
            .chain(input_guards)
            .map(|p| ((p.path.kind, p.path.name.as_str()), p.values[0]))
            .collect();
        let mut budget = MAX_PROOF_WORK;
        let terms = ports
            .map(|(pair, domain)| self.agrees(b, pair, &roots, domain, &mut budget))
            .collect::<Result<Vec<_>, _>>()?;
        conjunction(b, &terms)
    }

    /// Split only tuples with guarded descendants. Unguarded siblings,
    /// including the valid bits themselves, must still compare equal.
    fn agrees(
        &self,
        b: &mut FnBuilder,
        pair: &Pair,
        roots: &HashMap<(SignalKind, &str), BValue>,
        domain: Option<&Stimulus>,
        budget: &mut usize,
    ) -> Result<BValue, BuilderError> {
        let [left, right] = pair.values;
        let path = &pair.path;
        if self
            .tuples
            .contains(&(path.kind, path.name.as_str(), path.indices.as_slice()))
        {
            let Type::Tuple(fields) = b.get_type(left)? else {
                return Err(BuilderError::InvalidOperation(
                    "expected tuple payload".into(),
                ));
            };
            let count = fields.len();
            let domains = match domain {
                Some(Stimulus::Tuple(fields)) if fields.len() == count => Some(fields),
                Some(_) => {
                    return Err(BuilderError::InvalidOperation(
                        "expected tuple stimulus".into(),
                    ));
                }
                None => None,
            };
            let mut terms = Vec::with_capacity(count);
            for i in 0..count {
                let field = pair.field(b, i)?;
                let field_domain = domains.map(|fields| &fields[i]);
                terms.push(self.agrees(b, &field, roots, field_domain, budget)?);
            }
            return conjunction(b, &terms);
        }
        // Observable inputs agree, so checking the left value establishes
        // membership for both. A low guard releases both constraints together.
        let equal = b.eq(left, right)?;
        let required = match domain {
            None | Some(Stimulus::Uniform(_)) => equal,
            Some(domain) => {
                let mut terms = vec![equal];
                domain.emit_membership(b, &[left], &mut terms, budget)?;
                conjunction(b, &terms)?
            }
        };
        let Some(guard) = self.by_payload.get(path) else {
            return Ok(required);
        };
        let mut valid = *roots
            .get(&(guard.kind, guard.name.as_str()))
            .ok_or_else(|| {
                BuilderError::InvalidOperation(format!("missing guard '{}'", guard.name))
            })?;
        for &i in &guard.indices {
            valid = b.tuple_index(valid, i)?;
        }
        let invalid = b.not(valid)?;
        b.or(invalid, required)
    }
}

/// Prepare a normal invariant suite over two copies of a synchronous block.
/// Both copies start with independent power-up bits and take the same
/// initialization edge if the block has reset. No register equality is
/// assumed. Outputs are observed unless explicitly masked by a port rule.
pub fn prepare_validity_proof(
    source: &str,
    path: &Path,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
    warnings_as_errors: bool,
    requested: Option<&str>,
) -> Result<BxInvariantSuite, String> {
    let PreparedBlock {
        checked,
        hardware,
        program,
        warnings,
        validity,
    } = prepare_block_program(
        source,
        path,
        package,
        reset,
        options,
        warnings_as_errors,
        requested,
    )?;
    let case = validity_case(&checked, &hardware, program, &validity, path)?;
    Ok(BxInvariantSuite {
        warnings,
        properties: vec![case],
    })
}

/// Build one paired transition without modifying the shared clocked package.
pub(super) fn validity_case(
    checked: &CheckedModule,
    hardware: &super::LoweredModule,
    mut program: super::InvariantProgram,
    validity: &[crate::ast::ValidityRule],
    path: &Path,
) -> Result<BxInvariantCase, String> {
    let name = program.name.clone();
    let package = &hardware.package;
    if validity.is_empty() {
        return Err(format!("block '{name}' has no prove_validity! rules"));
    }
    // Only this block's explicit state rules are proof obligations. Take
    // their physical paths before flattening imports any child metadata.
    let declared: Vec<_> = package
        .get_block(&name)
        .ok_or_else(|| format!("missing validity block '{name}'"))?
        .validity
        .iter()
        .filter(|rule| rule.data.kind == SignalKind::Register)
        .collect();
    // Replay uses the original BX names and positions in declaration order.
    program.lemmas = validity
        .iter()
        .filter(|rule| rule.kind == SignalKind::Register)
        .map(|rule| InvariantLemma {
            name: format!("state {} when {}", rule.data, rule.guard),
            position: rule.position,
        })
        .collect();
    let (flat, step) = prepare_block_transition(package, &name)?;
    let block = flat
        .get_top_block()
        .ok_or("missing flattened validity block")?;
    let rules = &block.validity;
    validity::resolve(block, rules)?;
    for rule in rules {
        if rule.data.kind != SignalKind::Output && rule.guard.kind != rule.data.kind {
            return Err(format!(
                "'{}' requires a guard of the same signal kind for validity checking",
                rule.data.name
            ));
        }
    }
    let mut callees = package_with_reachable_callees(&flat, &step.function)?;
    let assertions = lift_assertions(&mut callees)?;
    let guards = GuardIndex::new(rules);
    let transition = paired_transition(&step, &guards, &declared, &callees, &assertions)
        .map_err(|e| e.to_string())?;
    let params = std::mem::take(&mut program.params);
    program.params = params
        .iter()
        .flat_map(|p| {
            paired_names(&p.name).map(|name| Param {
                name,
                ty: p.ty.clone(),
            })
        })
        .collect();
    let harness = InvariantHarness::from_transition(
        &program,
        checked,
        transition,
        path,
        InputDomain::ValidityPair,
    )?;
    harness.check_invariants(&program)?;
    let hardware = hardware.with_replay_package(callees);
    let proof = BxInvariantProof::new(harness, Arc::new(hardware), None).and_then(|mut proof| {
        let contract = InputContract::compile(&mut proof, checked, &params, &guards)
            .map_err(|e| e.to_string())?;
        proof.validity = Some(Box::new(contract));
        Ok(proof)
    });
    Ok(BxInvariantCase { name, proof })
}

/// Sample the same transition twice and expose the property followed by
/// the declared lemma observations, as for an ordinary BX invariant.
fn paired_transition(
    step: &BlockTransition,
    guards: &GuardIndex<'_>,
    declared: &[&ValidityRule],
    callees: &Package,
    assertions: &[CalleeAssertion],
) -> Result<BlockTransition, BuilderError> {
    let name = proof_function_name(callees, "check_validity".into());
    let mut b = FnBuilder::new(&name);
    let current = paired_parameters(&mut b, step)?;
    let samples = invoke_both_copies(&mut b, callees, &current)?;
    let mut outputs = Vec::with_capacity(step.outputs.len());
    for (i, port) in step.outputs.iter().enumerate() {
        let values = paired_field(&mut b, samples, i)?;
        outputs.push(Pair::new(SignalKind::Output, &port.name, values));
    }

    let (inputs, state) = current.split_at(step.inputs.len());
    let property = guards.agreement(&mut b, outputs.iter().map(|p| (p, None)), inputs)?;
    let mut predicates = vec![property];
    if !declared.is_empty() {
        let state: HashMap<_, _> = state
            .iter()
            .map(|p| (p.path.name.as_str(), p.values))
            .collect();
        for rule in declared {
            predicates.push(state_lemma(&mut b, rule, &state)?);
        }
    }
    include_assertions(&mut b, assertions, samples)?;
    build_transition(b, step, callees, predicates, samples)
}

/// A state lemma requires the guards to agree, and equal payloads when
/// valid. It says nothing about other registers or the initial state.
fn state_lemma(
    b: &mut FnBuilder,
    rule: &ValidityRule,
    state: &HashMap<&str, [BValue; 2]>,
) -> Result<BValue, BuilderError> {
    let mut field = |path: &SignalPath| {
        let mut pair = *state.get(path.name.as_str()).ok_or_else(|| {
            BuilderError::InvalidOperation(format!("missing validity register '{}'", path.name))
        })?;
        for &index in &path.indices {
            pair = paired_field(b, pair, index)?;
        }
        Ok::<_, BuilderError>(pair)
    };
    let [valid, other] = field(&rule.guard)?;
    let [left, right] = field(&rule.data)?;
    let guards_agree = b.eq(valid, other)?;
    let invalid = b.not(valid)?;
    let equal = b.eq(left, right)?;
    let payload_agrees = b.or(invalid, equal)?;
    b.and(guards_agree, payload_agrees)
}

/// Preserve the transition's input-then-state order. Only reset is shared.
fn paired_parameters(b: &mut FnBuilder, step: &BlockTransition) -> Result<Vec<Pair>, BuilderError> {
    let mut current = Vec::with_capacity(step.inputs.len() + step.registers.len());
    for p in &step.inputs {
        let pair = if step.reset.as_ref().is_some_and(|r| r.name == p.name) {
            let reset = b.param(&p.name, p.ty.clone())?;
            Pair::new(SignalKind::Input, &p.name, [reset; 2])
        } else {
            Pair::parameters(b, SignalKind::Input, &p.name, &p.ty)?
        };
        current.push(pair);
    }
    for r in &step.registers {
        current.push(Pair::parameters(b, SignalKind::Register, &r.name, &r.ty)?);
    }
    Ok(current)
}

/// Invoke the same lowered transition with each copy's parameter values.
fn invoke_both_copies(
    b: &mut FnBuilder,
    callees: &Package,
    current: &[Pair],
) -> Result<[BValue; 2], BuilderError> {
    let entry = callees
        .get_top_fn()
        .ok_or_else(|| BuilderError::InvalidOperation("missing validity transition".into()))?;
    let mut invoke = |side: usize| {
        let args = current
            .iter()
            .map(|pair| pair.values[side])
            .collect::<Vec<_>>();
        b.invoke(entry, &args)
    };
    Ok([invoke(0)?, invoke(1)?])
}

/// Retain the copy name on each hardware assertion for counterexample replay.
fn include_assertions(
    b: &mut FnBuilder,
    assertions: &[CalleeAssertion],
    samples: [BValue; 2],
) -> Result<(), BuilderError> {
    if assertions.is_empty() {
        return Ok(());
    }
    // Both sides share the physical reset. The invariant runner already
    // handles its polarity and masks assertions on reset edges.
    let mut token = b.after_all(&[])?;
    for (side, sampled) in COPIES.into_iter().zip(samples) {
        for assertion in assertions {
            let holds = b.tuple_index(sampled, assertion.index)?;
            let label = format!("{side}_{}", assertion.label);
            token = b.assert(token, holds, &assertion.message, &label)?;
        }
    }
    Ok(())
}

/// Return predicate outputs followed by committed state in parameter order.
fn build_transition(
    mut b: FnBuilder,
    step: &BlockTransition,
    callees: &Package,
    mut fields: Vec<BValue>,
    samples: [BValue; 2],
) -> Result<BlockTransition, BuilderError> {
    let outputs = (0..fields.len())
        .map(|index| TransitionPort {
            name: if index == 0 {
                "validity".into()
            } else {
                InvariantLemma::observation_name(index - 1)
            },
            ty: Type::Bits(1),
        })
        .collect();
    // The original transition returns data outputs before its register writes.
    for i in 0..step.registers.len() {
        fields.extend(paired_field(&mut b, samples, step.outputs.len() + i)?);
    }
    let result = b.tuple(&fields)?;
    let function = b.build_in_package(result, callees)?;
    let mut inputs = Vec::new();
    for p in &step.inputs {
        if step.reset.as_ref().is_some_and(|r| r.name == p.name) {
            inputs.push(p.clone());
        } else {
            inputs.extend(paired_names(&p.name).map(|name| TransitionPort {
                name,
                ty: p.ty.clone(),
            }));
        }
    }
    let registers = step
        .registers
        .iter()
        .flat_map(|r| {
            paired_names(&r.name).map(|name| Register {
                name,
                ty: r.ty.clone(),
                reset_value: r.reset_value.clone(),
            })
        })
        .collect();
    Ok(BlockTransition {
        function,
        inputs,
        outputs,
        registers,
        reset: step.reset.clone(),
    })
}
