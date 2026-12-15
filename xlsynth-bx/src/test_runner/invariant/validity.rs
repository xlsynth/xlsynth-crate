// SPDX-License-Identifier: Apache-2.0

//! Single-step, two-copy validity checking for synchronous BX blocks.

use super::super::proof_bounds::{CalleeAssertion, lift_assertions};
use super::{
    BxInvariantCase, BxInvariantProof, BxInvariantSuite, InvariantHarness, ProofScope,
    prepare_block_program, prepare_block_transition,
};
use crate::ast::Param;
use crate::{ImportOptions, ResetBehavior};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_transition::{BlockTransition, TransitionPort};
use xlsynth_pir::ir::{Package, Register, Type};
use xlsynth_pir::ir_builder::{BValue, BuilderError, FnBuilder};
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

/// Index the relation once. A pipeline can have one inferred rule per
/// register field, so scanning all rules at every comparison is quadratic.
struct Relation<'a> {
    guards: HashMap<&'a SignalPath, &'a SignalPath>,
    tuples: HashSet<(SignalKind, &'a str, &'a [usize])>,
}

impl<'a> Relation<'a> {
    fn new(rules: &'a [ValidityRule]) -> Self {
        let mut guards = HashMap::new();
        let mut tuples = HashSet::new();
        for rule in rules {
            let data = &rule.data;
            guards.insert(data, &rule.guard);
            for i in 0..data.indices.len() {
                tuples.insert((data.kind, data.name.as_str(), &data.indices[..i]));
            }
        }
        Self { guards, tuples }
    }
}

/// Split only tuples with guarded descendants. Unguarded siblings,
/// including the valid bits themselves, must still compare equal.
fn agrees(
    b: &mut FnBuilder,
    pair: &Pair,
    roots: &HashMap<(SignalKind, &str), BValue>,
    relation: &Relation<'_>,
) -> Result<BValue, BuilderError> {
    let [left, right] = pair.values;
    let path = &pair.path;
    if let Some(guard) = relation.guards.get(path) {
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
    if relation
        .tuples
        .contains(&(path.kind, path.name.as_str(), path.indices.as_slice()))
    {
        let Type::Tuple(fields) = b.get_type(left)? else {
            return Err(BuilderError::InvalidOperation(
                "expected tuple payload".into(),
            ));
        };
        let count = fields.len();
        let mut equal = b.literal(IrValue::bool(true))?;
        for i in 0..count {
            let field = pair.field(b, i)?;
            let same = agrees(b, &field, roots, relation)?;
            equal = b.and(equal, same)?;
        }
        return Ok(equal);
    }
    b.eq(left, right)
}

/// Prepare a normal invariant suite over two copies of a synchronous block.
/// Every pair of states is possible at power-up. The observation requires
/// each related pair with matching observable inputs to produce matching
/// observable outputs and related successors, including on reset edges.
pub fn prepare_validity_proof(
    source: &str,
    path: &Path,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
    warnings_as_errors: bool,
    requested: Option<&str>,
) -> Result<BxInvariantSuite, String> {
    let (checked, mut hardware, mut program, warnings) = prepare_block_program(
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
    let block = package
        .get_block(&name)
        .ok_or_else(|| format!("unknown block '{name}'"))?;
    if !block
        .validity
        .iter()
        .any(|rule| rule.data.kind != SignalKind::Register)
    {
        return Err(format!("block '{name}' has no prove_validity! rules"));
    }
    // Require a contract on the selected block before importing child state.
    // Resolve guards and lower the transition in the same instance namespace.
    let (flat, step) = prepare_block_transition(package, &name)?;
    let block = flat
        .get_top_block()
        .ok_or("missing flattened validity block")?;
    let rules = &block.validity;
    validity::check_output_coverage(&flat, block)?;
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
    let transition =
        paired_transition(&step, rules, &callees, &assertions).map_err(|e| e.to_string())?;
    // Reset is an ordinary paired stimulus. Forcing an initialization edge
    // here would exclude pairs of states covered by the validity contract.
    if let Some(reset) = &step.reset {
        program.params.push(Param {
            name: reset.name.clone(),
            ty: crate::ast::Type::Bool,
        });
    }
    program.params = program
        .params
        .into_iter()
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
        ProofScope::UniversalTransition,
    )?;
    harness.check_invariants(&program)?;
    hardware.package = callees;
    let proof = BxInvariantProof::new(harness, Arc::new(hardware), None);
    Ok(BxInvariantSuite {
        warnings,
        properties: vec![BxInvariantCase { name, proof }],
    })
}

fn paired_transition(
    step: &BlockTransition,
    rules: &[ValidityRule],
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

    let relation = Relation::new(rules);
    let premise = agreement(&mut b, &current, current.iter(), &relation)?;
    // Outputs see pre-edge inputs and registers. Successors use their next
    // guards.
    let outputs_agree = agreement(&mut b, outputs, current.iter().chain(outputs), &relation)?;
    let state_agrees = agreement(&mut b, registers, registers.iter(), &relation)?;
    let conclusion = b.and(outputs_agree, state_agrees)?;
    let outside = b.not(premise)?;
    let property = b.or(outside, conclusion)?;
    include_assertions(&mut b, assertions, step, &current, samples)?;
    build_transition(b, step, callees, property, registers)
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
        current.push(Pair::new(
            kind,
            name,
            [
                b.param(&format!("left_{name}"), ty.clone())?,
                b.param(&format!("right_{name}"), ty.clone())?,
            ],
        ));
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
    relation: &Relation<'_>,
) -> Result<BValue, BuilderError> {
    let roots = roots
        .map(|p| ((p.path.kind, p.path.name.as_str()), p.values[0]))
        .collect();
    let mut result = b.literal(IrValue::bool(true))?;
    for pair in pairs {
        let same = agrees(b, pair, &roots, relation)?;
        result = b.and(result, same)?;
    }
    Ok(result)
}

fn include_assertions(
    b: &mut FnBuilder,
    assertions: &[CalleeAssertion],
    step: &BlockTransition,
    current: &[Pair],
    samples: [BValue; 2],
) -> Result<(), BuilderError> {
    if assertions.is_empty() {
        return Ok(());
    }
    // Assertions remain independent obligations even outside the premise.
    // Mask each with its own physical reset before the paired edge is sampled.
    let mut token = b.after_all(&[])?;
    for (side, sampled) in samples.into_iter().enumerate() {
        let reset = if let Some(info) = &step.reset {
            let port = current
                .iter()
                .find(|p| p.path.kind == SignalKind::Input && p.path.name == info.name)
                .ok_or_else(|| BuilderError::InvalidOperation("missing reset port".into()))?;
            let raw = port.values[side];
            Some(if info.active_low { b.not(raw)? } else { raw })
        } else {
            None
        };
        for assertion in assertions {
            let mut holds = b.tuple_index(sampled, assertion.index)?;
            if let Some(reset) = reset {
                holds = b.or(reset, holds)?;
            }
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
    result: BValue,
    next: &[Pair],
) -> Result<BlockTransition, BuilderError> {
    // The invariant runner expects predicate outputs followed by committed
    // state in the same order as the register parameters.
    let mut fields = vec![result];
    fields.extend(next.iter().flat_map(|pair| pair.values));
    let outputs = b.tuple(&fields)?;
    let function = b.build_in_package(outputs, callees)?;
    let inputs = step
        .inputs
        .iter()
        .flat_map(|p| {
            ["left", "right"].map(|side| TransitionPort {
                name: format!("{side}_{}", p.name),
                ty: p.ty.clone(),
            })
        })
        .collect();
    let registers = step
        .registers
        .iter()
        .flat_map(|r| {
            ["left", "right"].map(|side| Register {
                name: format!("{side}_{}", r.name),
                ty: r.ty.clone(),
                reset_value: None,
            })
        })
        .collect();
    Ok(BlockTransition {
        function,
        inputs,
        outputs: vec![TransitionPort {
            name: "validity".into(),
            ty: Type::Bits(1),
        }],
        registers,
        reset: None,
    })
}
