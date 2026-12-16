// SPDX-License-Identifier: Apache-2.0

//! Two-copy validity checking with the ordinary BX invariant runner.

use super::super::proof_bounds::{CalleeAssertion, lift_assertions};
use super::{
    BxInvariantCase, BxInvariantProof, BxInvariantSuite, InputDomain, InvariantHarness,
    PreparedBlock, conjunction, prepare_block_program, prepare_block_transition,
};
use crate::ast::{InvariantLemma, Param};
use crate::{ImportOptions, ResetBehavior};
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
        Ok(Self::new(
            kind,
            name,
            [
                builder.param(&format!("left_{name}"), ty.clone())?,
                builder.param(&format!("right_{name}"), ty.clone())?,
            ],
        ))
    }

    fn field(&self, b: &mut FnBuilder, index: usize) -> Result<Self, BuilderError> {
        let mut path = self.path.clone();
        path.indices.push(index);
        Ok(Self {
            path,
            values: [
                b.tuple_index(self.values[0], index)?,
                b.tuple_index(self.values[1], index)?,
            ],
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
        params: &[Param],
        guards: &GuardIndex<'_>,
    ) -> Result<Self, BuilderError> {
        let h = &proof.harness;
        let inputs = params
            .iter()
            .zip(h.input_indices.iter().step_by(2))
            .map(|(p, &index)| (p.name.as_str(), &h.transition.inputs[index].ty));
        let mut batch = FunctionBatch::new(&mut proof.transition_package)?;
        let mut name = "validity_inputs".to_string();
        while batch.package().get_fn(&name).is_some() {
            name.push('_');
        }
        let mut builder = FnBuilder::new(&name);
        let mut pairs = Vec::new();
        for (name, ty) in inputs {
            let pair = Pair::parameters(&mut builder, SignalKind::Input, name, ty)?;
            pairs.push(pair);
        }
        let result = agreement(&mut builder, &pairs, pairs.iter(), guards)?;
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
}

/// Split only tuples with guarded descendants. Unguarded siblings,
/// including the valid bits themselves, must still compare equal.
fn agrees(
    b: &mut FnBuilder,
    pair: &Pair,
    roots: &HashMap<(SignalKind, &str), BValue>,
    guards: &GuardIndex<'_>,
) -> Result<BValue, BuilderError> {
    let [left, right] = pair.values;
    let path = &pair.path;
    if let Some(guard) = guards.by_payload.get(path) {
        let mut valid = *roots
            .get(&(guard.kind, guard.name.as_str()))
            .ok_or_else(|| {
                BuilderError::InvalidOperation(format!("missing guard '{}'", guard.name))
            })?;
        for &i in &guard.indices {
            valid = b.tuple_index(valid, i)?;
        }
        let invalid = b.not(valid)?;
        let equal = b.eq(left, right)?;
        return b.or(invalid, equal);
    }
    if guards
        .tuples
        .contains(&(path.kind, path.name.as_str(), path.indices.as_slice()))
    {
        let Type::Tuple(fields) = b.get_type(left)? else {
            return Err(BuilderError::InvalidOperation(
                "expected tuple payload".into(),
            ));
        };
        let count = fields.len();
        let mut terms = Vec::with_capacity(count);
        for i in 0..count {
            let field = pair.field(b, i)?;
            terms.push(agrees(b, &field, roots, guards)?);
        }
        return conjunction(b, &terms);
    }
    b.eq(left, right)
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
        mut hardware,
        mut program,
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
            ["left", "right"].map(|side| Param {
                name: format!("{side}_{}", p.name),
                ty: p.ty.clone(),
            })
        })
        .collect();
    let harness = InvariantHarness::from_transition(
        &program,
        &checked,
        transition,
        path,
        InputDomain::AllBits,
    )?;
    harness.check_invariants(&program)?;
    hardware.package = callees;
    let proof = BxInvariantProof::new(harness, Arc::new(hardware), None).and_then(|mut proof| {
        let contract =
            InputContract::compile(&mut proof, &params, &guards).map_err(|e| e.to_string())?;
        proof.validity = Some(Box::new(contract));
        Ok(proof)
    });
    Ok(BxInvariantSuite {
        warnings,
        properties: vec![BxInvariantCase { name, proof }],
    })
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
    let mut name = "check_validity".to_string();
    while callees.get_fn(&name).is_some() {
        name.push('_');
    }
    let mut b = FnBuilder::new(&name);
    let current = paired_parameters(&mut b, step)?;
    let samples = invoke_both_copies(&mut b, callees, &current)?;
    let next = paired_results(&mut b, step, samples)?;
    let (outputs, registers) = next.split_at(step.outputs.len());

    let (inputs, state) = current.split_at(step.inputs.len());
    let property = agreement(&mut b, outputs, inputs.iter().chain(outputs), guards)?;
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
    build_transition(b, step, callees, predicates, registers)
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
            for value in &mut pair {
                *value = b.tuple_index(*value, index)?;
            }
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

fn paired_parameters(b: &mut FnBuilder, step: &BlockTransition) -> Result<Vec<Pair>, BuilderError> {
    let mut current = Vec::new();
    for (kind, name, ty) in step
        .inputs
        .iter()
        .map(|p| (SignalKind::Input, &p.name, &p.ty))
        .chain(
            step.registers
                .iter()
                .map(|r| (SignalKind::Register, &r.name, &r.ty)),
        )
    {
        let pair =
            if kind == SignalKind::Input && step.reset.as_ref().is_some_and(|r| r.name == *name) {
                Pair::new(kind, name, [b.param(name, ty.clone())?; 2])
            } else {
                Pair::parameters(b, kind, name, ty)?
            };
        current.push(pair);
    }
    Ok(current)
}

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

fn paired_results(
    b: &mut FnBuilder,
    step: &BlockTransition,
    [left, right]: [BValue; 2],
) -> Result<Vec<Pair>, BuilderError> {
    let mut next = Vec::new();
    for (i, (kind, name)) in step
        .outputs
        .iter()
        .map(|p| (SignalKind::Output, &p.name))
        .chain(
            step.registers
                .iter()
                .map(|r| (SignalKind::Register, &r.name)),
        )
        .enumerate()
    {
        next.push(Pair::new(
            kind,
            name,
            [b.tuple_index(left, i)?, b.tuple_index(right, i)?],
        ));
    }
    Ok(next)
}

fn agreement<'a>(
    b: &mut FnBuilder,
    pairs: &[Pair],
    roots: impl Iterator<Item = &'a Pair>,
    guards: &GuardIndex<'_>,
) -> Result<BValue, BuilderError> {
    let roots = roots
        .map(|p| ((p.path.kind, p.path.name.as_str()), p.values[0]))
        .collect();
    let terms = pairs
        .iter()
        .map(|pair| agrees(b, pair, &roots, guards))
        .collect::<Result<Vec<_>, _>>()?;
    conjunction(b, &terms)
}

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
    for (side, sampled) in samples.into_iter().enumerate() {
        for assertion in assertions {
            let holds = b.tuple_index(sampled, assertion.index)?;
            let label = format!("{}_{}", ["left", "right"][side], assertion.label);
            token = b.assert(token, holds, &assertion.message, &label)?;
        }
    }
    Ok(())
}

fn build_transition(
    mut b: FnBuilder,
    step: &BlockTransition,
    callees: &Package,
    mut fields: Vec<BValue>,
    next: &[Pair],
) -> Result<BlockTransition, BuilderError> {
    // The invariant runner expects predicate outputs followed by committed
    // state in the same order as the register parameters.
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
    fields.extend(next.iter().flat_map(|pair| pair.values));
    let result = b.tuple(&fields)?;
    let function = b.build_in_package(result, callees)?;
    let mut inputs = Vec::new();
    for p in &step.inputs {
        if step.reset.as_ref().is_some_and(|r| r.name == p.name) {
            inputs.push(p.clone());
        } else {
            inputs.extend(["left", "right"].map(|side| TransitionPort {
                name: format!("{side}_{}", p.name),
                ty: p.ty.clone(),
            }));
        }
    }
    let registers = step
        .registers
        .iter()
        .flat_map(|r| {
            ["left", "right"].map(|side| Register {
                name: format!("{side}_{}", r.name),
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
