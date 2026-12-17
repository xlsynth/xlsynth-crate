// SPDX-License-Identifier: Apache-2.0

//! Word-level base and induction obligations for BX invariants and inline
//! block assertions, including paired validity checks.

pub(crate) mod clocked_model;
mod validity;
pub use validity::prepare_validity_proof;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_transition::{BlockTransition, lower_block_transition};
use xlsynth_pir::dce::remove_dead_nodes_in_package;
use xlsynth_pir::ir::{MemberType, NodePayload, Package, Type};
use xlsynth_pir::ir_builder::{BValue, BuilderError, FnBuilder, InvokeSignature};
use xlsynth_pir::ir_inline::package_with_reachable_callees;
use xlsynth_pir::ir_utils::operands;
pub(crate) use xlsynth_prover::clocked_tactics::InductionObligation as BxInvariantObligation;

use super::proof::{
    MAX_PROOF_WORK, check_block_expansion, expanded_node_visits, invoke_pair, proof_function_name,
    tag_counterexample,
};
use super::proof_bounds::{TransitionChecks, executed_callee, marked};
use super::proof_domain::{conjunction, legal_stimulus};
use super::quickcheck::Stimulus;
use super::trial_hierarchy::flatten_for_trials;
use super::{InvariantProgram, compile_tests};
use crate::invariant_prover::{InvariantSelection, InvariantTactic};
use crate::lower::LoweredModule;
use crate::{BxWarning, CheckedModule, ImportOptions, ResetBehavior};

/// The proof family of a named root-module target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BxProofKind {
    Invariant,
    Assertions,
    Validity,
    QuickCheck,
}

/// Proof obligations in the root module, sharing one checked and lowered
/// design.
pub struct BxProofTargets {
    pub warnings: Vec<BxWarning>,
    pub invariants: Vec<BxInvariantCase>,
    pub assertions: Vec<BxInvariantCase>,
    pub validity: Vec<BxInvariantCase>,
    pub quickchecks: Vec<super::BxProofCase>,
}

/// Propagate potential checks through calls and instances before flattening.
/// The assertion harness subsequently filters unobservable marked operations.
fn assertion_candidates(package: &Package) -> BTreeSet<&str> {
    let mut callers: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut pending = Vec::new();
    for member in &package.members {
        let graph = member.graph();
        let name = graph.name.as_str();
        for node in &graph.nodes {
            if matches!(node.payload, NodePayload::Assert { .. }) || marked(&node.payload) {
                pending.push(name);
            }
            if let Some(child) = executed_callee(node) {
                callers.entry(child).or_default().push(name);
            }
        }
        if let xlsynth_pir::ir::PackageMember::Block(block) = member {
            for child in block
                .instantiations
                .iter()
                .filter_map(|i| i.referenced_block())
            {
                callers.entry(child).or_default().push(name);
            }
        }
    }
    let mut candidates = BTreeSet::new();
    while let Some(name) = pending.pop() {
        if candidates.insert(name) {
            pending.extend(callers.remove(name).unwrap_or_default());
        }
    }
    candidates
}

/// Select root-file proofs by kind and source name before building harnesses.
/// Treat each concrete block as an independent entry point, not just the
/// package top. Imports contribute through calls.
pub fn prepare_proof_targets(
    source: &str,
    path: &Path,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
    warnings_as_errors: bool,
    select: impl Fn(BxProofKind, &str) -> bool,
) -> Result<BxProofTargets, String> {
    let mut compiled = compile_tests(source, path, package, reset, options, warnings_as_errors)?;
    let hardware = Arc::new(compiled.clocked_package.unwrap_or(compiled.package));
    let checked = &compiled.checked;
    compiled
        .suite
        .invariants
        .retain(|p| select(BxProofKind::Invariant, &p.name));
    compiled
        .suite
        .programs
        .retain(|p| p.quickcheck_params.is_some() && select(BxProofKind::QuickCheck, &p.name));
    let invariants = invariant_cases(&compiled.suite.invariants, checked, &hardware, path, None)?;
    let quickchecks = super::prove::quickcheck_cases(
        compiled.suite.programs,
        checked,
        &hardware,
        path,
        reset.active_low,
    );
    let mut candidates = None;
    let mut assertions = Vec::new();
    let mut validity = Vec::new();
    for block in compiled.blocks {
        let contract = !block.validity.is_empty() && select(BxProofKind::Validity, &block.name);
        if block.is_parametric() {
            if contract {
                validity.push(BxInvariantCase {
                    name: block.name,
                    proof: Err("declare the validity contract on a concrete wrapper".into()),
                });
            }
            continue;
        }
        if select(BxProofKind::Assertions, &block.name)
            && candidates
                .get_or_insert_with(|| assertion_candidates(&hardware.package))
                .contains(block.name.as_str())
        {
            let case = block_program(checked, &block)
                .and_then(|program| assertion_case(&program, checked, &hardware, path, None));
            if let Some(case) = case.transpose() {
                assertions.push(case.unwrap_or_else(|reason| BxInvariantCase {
                    name: block.name.clone(),
                    proof: Err(reason),
                }));
            }
        }
        if contract {
            let case = block_program(checked, &block).and_then(|program| {
                validity::validity_case(checked, &hardware, program, &block.validity, path)
            });
            validity.push(case.unwrap_or_else(|reason| BxInvariantCase {
                name: block.name,
                proof: Err(reason),
            }));
        }
    }
    Ok(BxProofTargets {
        warnings: compiled.warnings,
        invariants,
        assertions,
        validity,
        quickchecks,
    })
}

/// The root file's declared invariants in source order, or a single joint
/// proof of a selected block's inline assertions or validity contract.
pub struct BxInvariantSuite {
    pub warnings: Vec<BxWarning>,
    pub properties: Vec<BxInvariantCase>,
}

/// A named proof and the result of preparing its transition system.
pub struct BxInvariantCase {
    pub name: String,
    pub proof: Result<BxInvariantProof, String>,
}

/// Which input values the solver may choose each cycle.
pub(super) enum InputDomain {
    /// Restrict each input to values allowed by its BX type. For example,
    /// an enum input can only take values listed in its definition.
    Declared,
    /// Both copies receive the same legal inputs, except that invalid
    /// payloads may differ and contain any bit pattern.
    ValidityPair,
}

/// The original transition, source observations, and stimulus domains shared
/// by concrete invariant trials and symbolic queries.
pub(super) struct InvariantHarness {
    pub(super) program: InvariantProgram,
    pub(super) transition: BlockTransition,
    /// Invariant outputs are predicates. A directly selected block instead
    /// exposes data ports whose values must agree across executions.
    pub(super) output_predicates: bool,
    pub(super) domains: Vec<Stimulus>,
    pub(super) input_indices: Vec<usize>,
    pub(super) reset_index: Option<usize>,
    pub(super) path: PathBuf,
}

/// The prepared transition queried at each proof depth, with the original
/// hardware shared across the suite for concrete counterexample replay.
pub struct BxInvariantProof {
    pub(super) harness: InvariantHarness,
    pub(crate) tactic: Option<InvariantTactic>,
    /// Original hardware and BX symbols used by concrete replay and proof
    /// terms.
    pub(super) replay_hardware: Arc<LoweredModule>,
    transition_package: Package,
    /// Only the input contract constrains the two copies. Explicit state
    /// lemmas are observations on the transition, not input assumptions.
    validity: Option<Box<validity::InputContract>>,
    pub(super) checks: TransitionChecks,
    frame_work: usize,
    /// Independent child harnesses referenced by this plan.
    children: BTreeMap<String, BxInvariantProof>,
}

/// Compile each invariant's circuit once for all requested proof depths.
pub fn prepare_invariant_proofs(
    source: &str,
    path: &Path,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
    warnings_as_errors: bool,
) -> Result<BxInvariantSuite, String> {
    prepare_selected_invariant_proofs(
        source,
        path,
        package,
        reset,
        options,
        warnings_as_errors,
        None,
    )
}

/// Prepare one named invariant with its selected observations, or all root
/// invariants in declaration order when no selection is supplied.
pub fn prepare_selected_invariant_proofs(
    source: &str,
    path: &Path,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
    warnings_as_errors: bool,
    selection: Option<InvariantSelection<'_>>,
) -> Result<BxInvariantSuite, String> {
    let compiled = compile_tests(source, path, package, reset, options, warnings_as_errors)?;
    let hardware = Arc::new(compiled.clocked_package.unwrap_or(compiled.package));
    let properties = invariant_cases(
        &compiled.suite.invariants,
        &compiled.checked,
        &hardware,
        path,
        selection,
    )?;
    Ok(BxInvariantSuite {
        properties,
        warnings: compiled.warnings,
    })
}

/// Prepare the selected declarations against shared clocked hardware.
fn invariant_cases(
    invariants: &[InvariantProgram],
    checked: &CheckedModule,
    hardware: &Arc<LoweredModule>,
    path: &Path,
    selection: Option<InvariantSelection<'_>>,
) -> Result<Vec<BxInvariantCase>, String> {
    let package = &hardware.package;
    let (selected, lemma_outputs) = match selection {
        Some(InvariantSelection { name, tactic }) => {
            let invariant = invariants
                .iter()
                .find(|program| program.name == name)
                .ok_or_else(|| {
                    format!("{}: no #[invariant] block named '{name}'", path.display())
                })?;
            let outputs = match tactic {
                Some(InvariantTactic::Induct { lemmas, .. }) => {
                    Some(invariant.lemma_outputs(lemmas)?)
                }
                None => None,
            };
            (std::slice::from_ref(invariant), outputs)
        }
        None => (invariants, None),
    };
    let properties = selected
        .iter()
        .map(|program| {
            let proof = InvariantHarness::prepare(program, checked, package, path)
                .and_then(|mut harness| {
                    if let Some(outputs) = &lemma_outputs {
                        harness.retain_lemmas(outputs, package)?;
                    }
                    let tactic = selection.and_then(|s| s.tactic);
                    let mut proof = BxInvariantProof::new(harness, Arc::clone(hardware), tactic)?;
                    if let Some(InvariantTactic::Induct { transfers, .. }) = tactic {
                        for transfer in transfers.values() {
                            let child = &transfer.child;
                            if child == &program.name {
                                return Err(format!(
                                    "UseInvariant cannot use its own invariant '{child}'"
                                ));
                            }
                            if proof.children.contains_key(child) {
                                continue;
                            }
                            let decl = invariants
                                .iter()
                                .find(|p| &p.name == child)
                                .ok_or_else(|| format!("unknown child invariant '{child}'"))?;
                            let harness = InvariantHarness::prepare(decl, checked, package, path)?;
                            proof.children.insert(
                                child.clone(),
                                BxInvariantProof::new(harness, Arc::clone(hardware), None)?,
                            );
                        }
                    }
                    Ok(proof)
                })
                .map_err(|e| {
                    format!(
                        "{}:{}:{}: invariant '{}': {e}",
                        path.display(),
                        program.position.line,
                        program.position.column,
                        program.name
                    )
                });
            BxInvariantCase {
                name: program.name.clone(),
                proof,
            }
        })
        .collect();
    Ok(properties)
}

/// Prove a concrete block's inline assertions, including those in children,
/// and check that marked out-of-range operations cannot change sampled data
/// outputs or committed registers. The suite uses the same typed input
/// domains, reset initialization and replay as a declared invariant.
pub fn prepare_block_assertion_proof(
    source: &str,
    path: &Path,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
    warnings_as_errors: bool,
    top: &str,
) -> Result<BxInvariantSuite, String> {
    prepare_selected_block_assertion_proof(
        source,
        path,
        package,
        reset,
        options,
        warnings_as_errors,
        BlockAssertionSelection { top, labels: None },
    )
}

/// Exact labels select every matching instance in the flattened block.
pub struct BlockAssertionSelection<'a> {
    pub top: &'a str,
    /// None checks all assertions, including unlabeled ones.
    pub labels: Option<&'a [&'a str]>,
}

/// Restrict the joint proof to the selected assertion labels while retaining
/// the checks on sampled outputs and committed register values.
pub fn prepare_selected_block_assertion_proof(
    source: &str,
    path: &Path,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
    warnings_as_errors: bool,
    selection: BlockAssertionSelection<'_>,
) -> Result<BxInvariantSuite, String> {
    let BlockAssertionSelection { top, labels } = selection;
    let PreparedBlock {
        checked,
        hardware,
        program,
        warnings,
        ..
    } = prepare_block_program(
        source,
        path,
        package,
        reset,
        options,
        warnings_as_errors,
        Some(top),
    )?;
    let case = assertion_case(&program, &checked, &Arc::new(hardware), path, labels)?
        .unwrap_or_else(|| BxInvariantCase {
            name: top.to_owned(),
            proof: Err(format!("block '{top}' has no reachable inline assertions")),
        });
    Ok(BxInvariantSuite {
        warnings,
        properties: vec![case],
    })
}

/// None means there is no observable assertion or marked-access obligation.
fn assertion_case(
    program: &InvariantProgram,
    checked: &CheckedModule,
    hardware: &Arc<LoweredModule>,
    path: &Path,
    labels: Option<&[&str]>,
) -> Result<Option<BxInvariantCase>, String> {
    let top = program.name.as_str();
    // Match source labels before flattening uniquifies repeated child labels.
    // Only blocks reachable from this top can satisfy a requested label.
    let mut hierarchy;
    let package = if let Some(labels) = labels {
        let selected: BTreeSet<_> = labels.iter().copied().collect();
        if selected.is_empty() || selected.contains("") {
            return Err("expected a nonempty assertion label".into());
        }
        let mut missing = selected.clone();
        hierarchy =
            xlsynth_pir::block_inline::extract_modeled_block_hierarchy(&hardware.package, top)?;
        for member in &mut hierarchy.members {
            if let xlsynth_pir::ir::PackageMember::Block(block) = member {
                xlsynth_pir::ir_fn_rm_asserts::bypass_asserts_matching(&mut block.graph, |label| {
                    missing.remove(label);
                    !selected.contains(label)
                });
            }
        }
        if let Some(label) = missing.first() {
            return Err(format!(
                "unknown assertion label '{label}' in block '{top}'"
            ));
        }
        &hierarchy
    } else {
        &hardware.package
    };
    let mut harness = InvariantHarness::from_block(program, checked, package, path)?;
    harness.output_predicates = false;
    let has_marked = has_marked_result(&harness.transition, package)?;
    if !has_marked {
        // Unmarked data outputs agree by construction. Exclude unrelated
        // output logic the assertion prover may not support.
        harness.retain_outputs(&[], package)?;
    }
    let proof = BxInvariantProof::new(harness, Arc::clone(hardware), None);
    if !has_marked
        && proof
            .as_ref()
            .is_ok_and(|p| p.checks.assertion_index.is_none())
    {
        return Ok(None);
    }
    Ok(Some(BxInvariantCase {
        name: top.to_owned(),
        proof,
    }))
}

/// The selected block and source declarations used to label proof failures.
struct PreparedBlock {
    checked: CheckedModule,
    hardware: LoweredModule,
    program: InvariantProgram,
    warnings: Vec<BxWarning>,
    validity: Vec<crate::ast::ValidityRule>,
}

/// Resolve a concrete block once for inline assertions or validity.
fn prepare_block_program(
    source: &str,
    path: &Path,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
    warnings_as_errors: bool,
    requested: Option<&str>,
) -> Result<PreparedBlock, String> {
    let (root, imports) = crate::bx_import::read(source, options, false)?;
    let mut checked = crate::check::check_sources(&root, imports, options)
        .map_err(crate::bx_import::diagnostic)?;
    crate::set_root_path(&mut checked, path);
    let hardware = crate::lower::lower_with_imports(&checked, package, reset, |_| {})?;
    let warnings = super::take_warnings(&mut checked, path, warnings_as_errors)?;
    // BX lowering selects a sole block or the unique public block. PIR's
    // get_top_block() would fall back to the first block on ambiguity.
    let top = match (requested, &hardware.package.top) {
        (Some(name), _) => name,
        (None, Some((name, MemberType::Block))) => name.as_str(),
        (None, _) => return Err("no unique top block; specify --top".into()),
    };
    let declaration = root
        .blocks
        .into_iter()
        .find(|b| b.name == top)
        .ok_or_else(|| format!("{}: no block named '{top}'", path.display()))?;
    let program = block_program(&checked, &declaration)?;
    Ok(PreparedBlock {
        checked,
        hardware,
        program,
        warnings,
        validity: declaration.validity,
    })
}

fn block_program(
    checked: &CheckedModule,
    declaration: &crate::ast::Block,
) -> Result<InvariantProgram, String> {
    let top = declaration.name.as_str();
    let position = declaration
        .name_position
        .ok_or("missing block declaration position")?;
    let block = checked.blocks().iter().find(|b| b.name == top).ok_or_else(|| {
        format!("block '{top}' needs a concrete instantiation. Select a wrapper with concrete arguments")
    })?;
    let program = InvariantProgram {
        name: top.to_owned(),
        position,
        harness: top.to_owned(),
        params: block.params.clone(),
        lemmas: Vec::new(),
    };
    Ok(program)
}

/// Check whether a marked operation contributes to a data output or register
/// update, including through linked functions. Even a statically safe index
/// is a legitimate target when checking a block without inline assertions.
fn has_marked_result(transition: &BlockTransition, hardware: &Package) -> Result<bool, String> {
    let mut functions = vec![&transition.function];
    let mut visited = BTreeSet::new();
    while let Some(function) = functions.pop() {
        let mut seen = vec![false; function.nodes.len()];
        let mut pending = vec![
            function
                .ret_node_ref
                .ok_or("missing proof function result")?,
        ];
        while let Some(r) = pending.pop() {
            if std::mem::replace(&mut seen[r.index], true) {
                continue;
            }
            let node = function.get_node(r);
            if marked(&node.payload) {
                return Ok(true);
            }
            if let Some(name) = executed_callee(node)
                && visited.insert(name)
            {
                functions.push(
                    hardware
                        .get_fn(name)
                        .ok_or_else(|| format!("missing callee '{name}'"))?,
                );
            }
            pending.extend(operands(&node.payload));
        }
    }
    Ok(false)
}

impl InvariantProgram {
    /// Resolve lemma names to this invariant's one-based transition output
    /// fields.
    fn lemma_outputs(&self, names: &[String]) -> Result<Vec<usize>, String> {
        let fields: HashMap<_, _> = self
            .lemmas
            .iter()
            .enumerate()
            .map(|(i, lemma)| (lemma.name.as_str(), i + 1))
            .collect();
        let mut selected = BTreeSet::new();
        for name in names {
            let field = fields
                .get(name.as_str())
                .ok_or_else(|| format!("unknown lemma '{name}' in invariant '{}'", self.name))?;
            if !selected.insert(*field) {
                return Err(format!("duplicate lemma '{name}' in Induct tactic"));
            }
        }
        Ok(selected.into_iter().collect())
    }
}

/// Keep flattened metadata and transition signals in the same instance
/// namespace.
pub(super) fn prepare_block_transition(
    hardware: &Package,
    top: &str,
) -> Result<(Package, BlockTransition), String> {
    check_block_expansion(hardware, top)?;
    let flat = flatten_for_trials(hardware, top)?;
    let transition = lower_block_transition(&flat, top)?;
    Ok((flat, transition))
}

impl InvariantHarness {
    /// Resolve source-order input and observation names against the flattened
    /// block interface.
    pub(super) fn prepare(
        program: &InvariantProgram,
        checked: &CheckedModule,
        hardware: &Package,
        path: &Path,
    ) -> Result<Self, String> {
        let harness = Self::from_block(program, checked, hardware, path)?;
        harness.check_invariants(program)?;
        Ok(harness)
    }

    fn check_invariants(&self, program: &InvariantProgram) -> Result<(), String> {
        let outputs = &self.transition.outputs;
        if outputs.len() != program.lemmas.len() + 1
            || outputs.iter().any(|p| p.ty != Type::Bits(1))
        {
            return Err("invalid invariant observation interface".into());
        }
        Ok(())
    }

    /// Resolve the input ports of either a design block or an invariant.
    fn from_block(
        program: &InvariantProgram,
        checked: &CheckedModule,
        hardware: &Package,
        path: &Path,
    ) -> Result<Self, String> {
        let (_, transition) = prepare_block_transition(hardware, &program.harness)?;
        Self::from_transition(program, checked, transition, path, InputDomain::Declared)
    }

    /// Binds stimulus domains and observations to an already lowered
    /// transition.
    pub(super) fn from_transition(
        program: &InvariantProgram,
        checked: &CheckedModule,
        transition: BlockTransition,
        path: &Path,
        domain: InputDomain,
    ) -> Result<Self, String> {
        let ports: HashMap<_, _> = transition
            .inputs
            .iter()
            .enumerate()
            .map(|(i, p)| (p.name.as_str(), i))
            .collect();
        let port_index = |name: &str| {
            ports
                .get(name)
                .copied()
                .ok_or_else(|| format!("missing invariant input port '{name}'"))
        };
        let reset_index = transition
            .reset
            .as_ref()
            .map(|reset| port_index(&reset.name))
            .transpose()?;
        let input_indices = program
            .params
            .iter()
            .map(|p| port_index(&p.name))
            .collect::<Result<Vec<_>, _>>()?;
        if input_indices.len() + usize::from(reset_index.is_some()) != transition.inputs.len() {
            return Err("invalid invariant input interface".into());
        }
        let domains = program
            .params
            .iter()
            .zip(&input_indices)
            .map(|(p, i)| {
                let ty = &transition.inputs[*i].ty;
                match domain {
                    InputDomain::Declared => Stimulus::new(&p.ty, ty, checked),
                    InputDomain::ValidityPair => Ok(Stimulus::Uniform(ty.clone())),
                }
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            program: program.clone(),
            transition,
            output_predicates: true,
            domains,
            input_indices,
            reset_index,
            path: path.to_owned(),
        })
    }

    /// Project the transition onto the original property, selected observations
    /// in source order, and every next-register value before checking
    /// contracts.
    fn retain_lemmas(&mut self, outputs: &[usize], hardware: &Package) -> Result<(), String> {
        let kept = std::iter::once(0)
            .chain(outputs.iter().copied())
            .collect::<Vec<_>>();
        self.retain_outputs(&kept, hardware)?;
        self.program.lemmas = outputs
            .iter()
            .map(|i| self.program.lemmas[i - 1].clone())
            .collect();
        Ok(())
    }

    /// Keep the same observations for replay and symbolic execution.
    fn retain_outputs(&mut self, outputs: &[usize], hardware: &Package) -> Result<(), String> {
        let transition = &mut self.transition;
        let output_count = transition.outputs.len();
        let function = &mut transition.function;
        let ret = function
            .ret_node_ref
            .ok_or("missing invariant transition result")?;
        let NodePayload::Tuple(fields) = &function.get_node(ret).payload else {
            return Err("expected invariant transition to return an explicit tuple".into());
        };
        let kept_outputs = outputs.iter().copied();
        let projected: Vec<_> = kept_outputs
            .clone()
            .chain(output_count..fields.len())
            .map(|i| fields[i])
            .collect();
        let ty = Type::Tuple(
            projected
                .iter()
                .map(|&r| Box::new(function.get_node_ty(r).clone()))
                .collect(),
        );
        let result = function.get_node_mut(ret);
        result.payload = NodePayload::Tuple(projected);
        result.ty = ty.clone();
        function.ret_ty = ty;
        // Drop calls confined to discarded observations when their callees are
        // effect-free. Hardware assertions and their calling sites stay live.
        transition.function = remove_dead_nodes_in_package(hardware, function)?;
        transition.outputs = kept_outputs
            .map(|i| transition.outputs[i].clone())
            .collect();
        Ok(())
    }
}

impl BxInvariantProof {
    /// Instrument the solver transition while preserving the original for
    /// replay.
    fn new(
        harness: InvariantHarness,
        hardware: Arc<LoweredModule>,
        tactic: Option<&InvariantTactic>,
    ) -> Result<Self, String> {
        let mut package =
            package_with_reachable_callees(&hardware.package, &harness.transition.function)?;
        let checks = TransitionChecks::prepare(&mut package)?;
        let frame_work = frame_work(&harness.transition, &package, &checks)?;
        Ok(Self {
            harness,
            tactic: tactic.cloned(),
            replay_hardware: hardware,
            transition_package: package,
            validity: None,
            checks,
            frame_work,
            children: BTreeMap::new(),
        })
    }

    pub(crate) fn has_lemmas(&self) -> bool {
        !self.harness.program.lemmas.is_empty()
    }

    /// Constrain every stimulus, including the inputs on the cold reset edge.
    fn legal_inputs(
        &self,
        builder: &mut FnBuilder,
        data: &[BValue],
        budget: &mut usize,
    ) -> Result<BValue, String> {
        if let Some(contract) = &self.validity {
            return contract.apply(builder, data, budget);
        }
        let h = &self.harness;
        legal_stimulus(builder, &h.program.params, data, &h.domains, budget)
    }

    /// Construct a Boolean function over arbitrary power-up bits and fresh
    /// inputs at each edge. Only the base starts by applying a reset edge.
    pub(crate) fn query(
        &self,
        obligation: BxInvariantObligation,
        depth: usize,
    ) -> Result<Package, String> {
        if depth == 0 {
            return Err("invariant proof depth must be positive".into());
        }
        if obligation == BxInvariantObligation::LemmaStep && !self.has_lemmas() {
            return Err("expected a nonempty invariant lemma group".into());
        }
        self.query_observations(
            obligation,
            depth,
            obligation != BxInvariantObligation::LemmaStep,
        )
    }

    /// Establish and preserve the selected relation, then check it implies the
    /// original property at a single arbitrary sample.
    pub(crate) fn induct_query(
        &self,
        obligation: BxInvariantObligation,
    ) -> Result<Package, String> {
        let implication = obligation == BxInvariantObligation::PropertyStep;
        // A step query has `depth` transitions before its final observation.
        // The implication has zero, so it assumes no previous property value.
        self.query_observations(obligation, usize::from(!implication), implication)
    }

    /// Unroll the transition and attach only the requested Boolean
    /// observations.
    fn query_observations(
        &self,
        obligation: BxInvariantObligation,
        depth: usize,
        include_property: bool,
    ) -> Result<Package, String> {
        let harness = &self.harness;
        let base = obligation == BxInvariantObligation::Base;
        let starts_with_reset = base && harness.reset_index.is_some();
        let frame_count = depth.saturating_add(usize::from(!base || starts_with_reset));
        // A shortest counterexample cannot repeat a paired state: delete the
        // loop and reuse the remaining legal drives. Restrict only the
        // induction hypothesis, never initialization or a bounded trace.
        let simple_path = self.validity.is_some() && !base && depth > 1;
        let mut work = frame_count.saturating_mul(self.frame_work);
        if simple_path {
            let comparisons = depth.saturating_mul(depth - 1) / 2;
            let fields = harness.transition.registers.len().max(1);
            work = work
                .saturating_add(depth)
                .saturating_add(comparisons.saturating_mul(fields));
        }
        let mut budget = MAX_PROOF_WORK.checked_sub(work).ok_or_else(|| format!(
            "invariant depth {depth} exceeds the symbolic unrolling limit of {MAX_PROOF_WORK} work units"
        ))?;
        let package = &self.transition_package;
        let name = proof_function_name(package, format!("bx_prove_{}", harness.program.harness));
        let mut builder = FnBuilder::new(&name);
        let build = |error: BuilderError| error.to_string();
        let mut state = harness
            .transition
            .registers
            .iter()
            .enumerate()
            .map(|(i, r)| builder.param(&format!("state_{i}"), r.ty.clone()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(build)?;
        // Place power-up state and frame inputs before the symbolic choices.
        let mut frames = Vec::with_capacity(frame_count);
        for t in 0..frame_count {
            let data = harness
                .input_indices
                .iter()
                .enumerate()
                .map(|(i, index)| {
                    builder.param(
                        &format!("frame_{t}_input_{i}"),
                        harness.transition.inputs[*index].ty.clone(),
                    )
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(build)?;
            let reset = if harness.reset_index.is_some() && !(starts_with_reset && t == 0) {
                Some(
                    builder
                        .param(&format!("frame_{t}_reset"), Type::Bits(1))
                        .map_err(build)?,
                )
            } else {
                None
            };
            frames.push((data, reset));
        }
        let entry = package.get_top_fn().ok_or("missing invariant transition")?;
        let signature = InvokeSignature::from_function(entry).map_err(build)?;
        let output_count = harness.transition.outputs.len();
        // Declared invariants return their property followed by the retained
        // lemmas. Direct block proofs check agreement on the data outputs.
        let first_output = if include_property { 0 } else { 1 };
        let mut assumptions = Vec::new();
        let mut checks = Vec::new();
        let mut prior_states = Vec::new();
        // Only initialized base counterexamples are reported. Track ordinary
        // failures across the entire prefix, even after an earlier divergence.
        let tagged = base && include_property && !self.checks.choices.is_empty();
        let mut ordinary = Vec::new();
        for (t, (data, reset)) in frames.into_iter().enumerate() {
            let legal = self.legal_inputs(&mut builder, &data, &mut budget)?;
            assumptions.push(legal);
            let mut args = vec![None; harness.transition.inputs.len()];
            for (i, value) in harness.input_indices.iter().zip(data) {
                args[*i] = Some(value);
            }
            if let (Some(i), Some(info)) = (harness.reset_index, &harness.transition.reset) {
                args[i] = Some(match reset {
                    Some(raw) => raw,
                    None => builder
                        .literal(IrValue::bool(!info.active_low))
                        .map_err(build)?,
                });
            }
            let mut args: Vec<_> = args
                .into_iter()
                .collect::<Option<_>>()
                .ok_or("missing invariant input")?;
            args.extend_from_slice(&state);
            let sampled = invoke_pair(&mut builder, &signature, &args, &self.checks.choices, t)
                .map_err(build)?;
            let last = t + 1 == frame_count;
            let initial_reset = starts_with_reset && t == 0;
            if simple_path && !last {
                let current = builder.tuple(&state).map_err(build)?;
                for &previous in &prior_states {
                    assumptions.push(builder.ne(current, previous).map_err(build)?);
                }
                prior_states.push(current);
            }
            let edge = if base || last {
                &mut checks
            } else {
                &mut assumptions
            };
            // Every committed register is observable, even on initialization
            // and the final edge. Until the first violation both runs share
            // the reference state. Prove lemmas on the reference trajectory
            // without assuming register agreement or hardware assertions.
            let check_registers = initial_reset || include_property;
            for (i, q) in state.iter_mut().enumerate() {
                let field = output_count + i;
                // Zero-bit values always agree, and PIR disallows token
                // equality.
                let compare = sampled.arbitrary.filter(|_| {
                    check_registers
                        && harness.transition.registers[i].ty.checked_bit_count() != Some(0)
                });
                if !last || compare.is_some() {
                    *q = builder.tuple_index(sampled.normal, field).map_err(build)?;
                    if let Some(alternate) = compare {
                        let other = builder.tuple_index(alternate, field).map_err(build)?;
                        edge.push(builder.eq(*q, other).map_err(build)?);
                    }
                }
            }
            if initial_reset {
                continue;
            }
            if include_property && self.checks.assertion_index.is_some() {
                let asserted_reset = match (reset, &harness.transition.reset) {
                    (Some(raw), Some(info)) if info.active_low => {
                        Some(builder.not(raw).map_err(build)?)
                    }
                    _ => reset,
                };
                for result in std::iter::once(sampled.normal).chain(sampled.arbitrary) {
                    let holds = self
                        .checks
                        .edge_assertion(&mut builder, result, asserted_reset)
                        .map_err(build)?;
                    if tagged && result == sampled.normal {
                        ordinary.extend(holds);
                    }
                    edge.extend(holds);
                }
            }
            if !harness.output_predicates {
                if let Some(alternate) = sampled.arbitrary {
                    for (i, output) in harness.transition.outputs.iter().enumerate() {
                        if output.ty.checked_bit_count() == Some(0) {
                            continue;
                        }
                        let normal = builder.tuple_index(sampled.normal, i).map_err(build)?;
                        let other = builder.tuple_index(alternate, i).map_err(build)?;
                        edge.push(builder.eq(normal, other).map_err(build)?);
                    }
                }
                continue;
            }
            // Both Boolean predicates must pass, which also establishes
            // agreement. The main step can use already proved lemmas.
            for i in first_output..output_count {
                let target = match (obligation, i, last) {
                    (BxInvariantObligation::Base, ..) => &mut checks,
                    (BxInvariantObligation::LemmaStep, _, true)
                    | (BxInvariantObligation::PropertyStep, 0, true) => &mut checks,
                    _ => &mut assumptions,
                };
                for result in std::iter::once(sampled.normal).chain(sampled.arbitrary) {
                    let holds = builder.tuple_index(result, i).map_err(build)?;
                    if tagged && result == sampled.normal {
                        ordinary.push(holds);
                    }
                    target.push(holds);
                }
            }
        }
        let premise = conjunction(&mut builder, &assumptions).map_err(build)?;
        let conclusion = conjunction(&mut builder, &checks).map_err(build)?;
        let skipped = builder.not(premise).map_err(build)?;
        let mut pred = builder.or(skipped, conclusion).map_err(build)?;
        if tagged {
            let ordinary = conjunction(&mut builder, &ordinary).map_err(build)?;
            pred = tag_counterexample(&mut builder, pred, ordinary).map_err(build)?;
        }
        let function = builder.build_in_package(pred, package).map_err(build)?;
        package_with_reachable_callees(package, &function)
    }
}

/// Count shared input and choice parameters plus the transition work for
/// each execution.
fn frame_work(
    transition: &BlockTransition,
    package: &Package,
    checks: &TransitionChecks,
) -> Result<usize, String> {
    let runs = 1 + usize::from(!checks.choices.is_empty());
    let fields = transition
        .outputs
        .len()
        .saturating_add(transition.registers.len())
        .saturating_add(usize::from(checks.assertion_index.is_some()));
    Ok(expanded_node_visits(package, &transition.function.name)?
        .saturating_add(fields)
        .saturating_add(runs) // invoke and, for paired executions, an enable bit
        .saturating_mul(runs)
        .saturating_add(if runs == 2 { fields } else { 0 })
        .saturating_add(transition.inputs.len())
        .saturating_add(checks.choice_work()))
}

#[cfg(test)]
mod tests {
    use super::BxInvariantObligation::{Base, LemmaStep, PropertyStep};
    use super::*;
    use crate::empty_package;
    use crate::invariant_prover::{
        InvariantMode, InvariantQueryResult, InvariantResult, ProofExpr, Rule, Subgoals,
        check_invariant,
    };
    use std::num::NonZeroUsize;
    use xlsynth_pir::IrBits;
    use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn_in_package};
    use xlsynth_pir::ir_parser::parse_xls_ir_package;

    const LOOKUP: &str = r#"package linked
fn lookup(a: bits[1][1] id=1, i: bits[1] id=2) -> bits[1] {
    ret selected: bits[1] = array_index(a, indices=[i], assumed_in_bounds=true, id=3)
}"#;

    /// Three independent calls feed a register, a lemma and the property.
    fn bounds_proof(tactic: Option<&InvariantTactic>) -> Result<BxInvariantProof, String> {
        let linked = parse_xls_ir_package(LOOKUP).map_err(|e| e.to_string())?;
        let source = r#"extern fn lookup(a: bool[1], i: bool) -> bool;
#[invariant]
block sampled(clk, rst, edge_idx: bool, lemma_idx: bool, prop_idx: bool) -> bool {
    reg q: bool;
    q := lookup([true], edge_idx);
    #[lemma] let valid = lookup([true], lemma_idx);
    q == lookup([true], prop_idx)
}"#;
        let suite = prepare_selected_invariant_proofs(
            source,
            Path::new("bounds.bx"),
            linked,
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
            Some(InvariantSelection {
                name: "sampled",
                tactic,
            }),
        )?;
        suite.properties.into_iter().next().unwrap().proof
    }

    /// Evaluate the Boolean query directly so coverage is solver-independent.
    fn holds(query: &Package, args: &[IrValue]) -> Result<bool, String> {
        let top = query.get_top_fn().ok_or("missing query")?;
        let FnEvalResult::Success(result) = eval_fn_in_package(query, top, args) else {
            return Err("instrumented query did not evaluate".into());
        };
        Ok(result.value == IrValue::bool(true))
    }

    #[test]
    fn bounds_induction_query_truth_table() -> Result<(), String> {
        const EDGE: u8 = 1;
        const LEMMA: u8 = 2;
        const PROPERTY: u8 = 4;
        let induct = |lemmas| InvariantTactic::Induct {
            spdx: None,
            lemmas,
            subgoals: Default::default(),
            theorems: BTreeMap::new(),
            transfers: BTreeMap::new(),
        };
        let select_none = induct(Vec::new());
        let select_valid = induct(vec!["valid".into()]);
        for tactic in [None, Some(&select_none), Some(&select_valid)] {
            let mut proof = bounds_proof(tactic)?;
            assert_eq!(
                proof.checks.choices.len(),
                2 + usize::from(proof.has_lemmas())
            );
            // Capture every solver query for a Have cut on true. Their
            // conjunction must preserve each direct Induct truth table.
            let mut leaves = Vec::new();
            if let Some(InvariantTactic::Induct { subgoals, .. }) = &mut proof.tactic {
                let cut = Rule::Have {
                    fact: ProofExpr::Literal {
                        literal: "bits[1]:1".into(),
                    },
                    proof: Default::default(),
                    then: Default::default(),
                };
                *subgoals = Subgoals {
                    initialization: cut.clone(),
                    preservation: cut.clone(),
                    property: cut,
                };
                let result = check_invariant(
                    &proof,
                    InvariantMode::Induction,
                    NonZeroUsize::MIN,
                    |query| {
                        leaves.push(query.clone());
                        Ok(InvariantQueryResult::Proved)
                    },
                )?;
                assert_eq!(result, InvariantResult::Proved { depth: 1 });
                assert_eq!(leaves.len(), 7);
            }
            // Each cut adds two queries. Base also checks the cold reset edge.
            for (kind, range) in [(Base, 0..3), (LemmaStep, 3..5), (PropertyStep, 5..7)] {
                let cut_leaves = tactic.map(|_| &leaves[range]);
                let query = if tactic.is_some() {
                    proof.induct_query(kind)?
                } else {
                    proof.query(kind, 1)?
                };
                let implication = tactic.is_some() && kind == PropertyStep;
                let frame_count = if implication { 1 } else { 2 };
                let first_masks = if implication { 0..1 } else { 0..8 };
                for first in first_masks {
                    for last in 0..8 {
                        // Clamped reads return true. An arbitrary choice
                        // changes a read precisely when out of range and false.
                        for choice in [false, true] {
                            let lemma = |mask| choice || !proof.has_lemmas() || mask & LEMMA == 0;
                            let edge = |mask| choice || mask & EDGE == 0;
                            let prop = |mask| edge(mask) && (choice || mask & PROPERTY == 0);
                            let expected = match kind {
                                Base => {
                                    edge(first) && lemma(last) && (tactic.is_some() || prop(last))
                                }
                                LemmaStep => !lemma(first) || lemma(last),
                                PropertyStep if implication => !lemma(last) || prop(last),
                                PropertyStep => {
                                    !(lemma(first) && prop(first) && lemma(last)) || prop(last)
                                }
                            };
                            let mut args = vec![IrValue::bool(true)];
                            let mut frame = |mask, has_free_reset| {
                                for bit in [EDGE, LEMMA, PROPERTY] {
                                    args.push(IrValue::bool(mask & bit != 0));
                                }
                                if has_free_reset {
                                    args.push(IrValue::bool(false));
                                }
                            };
                            if !implication {
                                frame(first, kind != Base);
                            }
                            frame(last, true);
                            args.extend(vec![
                                IrValue::bool(choice);
                                frame_count * proof.checks.choices.len()
                            ]);
                            if kind == Base && tactic.is_none() {
                                args.push(IrValue::bool(true));
                            }
                            assert_eq!(
                                holds(&query, &args)?,
                                expected,
                                "{kind:?}, {tactic:?}, choice={choice}, masks {first}, {last}"
                            );
                            if let Some(cut_leaves) = cut_leaves {
                                let mut proved = true;
                                for leaf in cut_leaves {
                                    proved &= holds(leaf, &args)?;
                                }
                                assert_eq!(
                                    proved, expected,
                                    "Have {kind:?}, {tactic:?}, choice={choice}, masks {first}, {last}"
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn inline_proof_checks_the_final_committed_state_after_reset_selection() -> Result<(), String> {
        let source = r#"extern fn lookup(a: bool[1], i: bool) -> bool;
block monitor(clk, i: bool) -> bool {
    reg q: bool = true;
    q := lookup([true], i);
    assert!(q, "prior_read");
    q
}"#;
        for active_low in [false, true] {
            let suite = prepare_block_assertion_proof(
                source,
                Path::new("assertions.bx"),
                parse_xls_ir_package(LOOKUP).map_err(|e| e.to_string())?,
                ResetBehavior {
                    asynchronous: false,
                    active_low,
                },
                &ImportOptions::default(),
                true,
                "monitor",
            )?;
            let proof = suite.properties.into_iter().next().unwrap().proof?;
            assert_eq!(proof.checks.choices.len(), 1);
            let query = proof.query(Base, 1)?;
            // Both reads are out of range. Initialization overrides the
            // first write. The second is observable unless reset overrides
            // it, even though q still looks valid at the final sample.
            for reset in [false, true] {
                let args =
                    [false, true, true, reset ^ active_low, false, false, true].map(IrValue::bool);
                assert_eq!(holds(&query, &args)?, reset);
            }
        }
        Ok(())
    }

    #[test]
    fn inline_proof_checks_data_outputs_even_without_an_assertion() -> Result<(), String> {
        let source = r#"extern fn lookup(a: bool[1], i: bool) -> bool;
block read(clk, i: bool) -> bool {
    lookup([false], i)
}"#;
        let suite = prepare_block_assertion_proof(
            source,
            Path::new("data.bx"),
            parse_xls_ir_package(LOOKUP).map_err(|e| e.to_string())?,
            ResetBehavior::default(),
            &ImportOptions::default(),
            /* warnings_as_errors= */ false,
            "read",
        )?;
        let proof = suite.properties.into_iter().next().unwrap().proof?;
        let query = proof.query(Base, 1)?;
        // A false data bit is a valid result. Only a changed output fails.
        for (i, choice, expected) in [
            (false, true, true),
            (true, false, true),
            (true, true, false),
        ] {
            let args = [i, choice, true].map(IrValue::bool);
            assert_eq!(holds(&query, &args)?, expected);
        }
        Ok(())
    }

    #[test]
    fn later_inline_failure_takes_priority_unless_reset_masks_it() -> Result<(), String> {
        let source = r#"extern fn lookup(a: bool[1], i: bool) -> bool;
block monitor(clk, i: bool, ok: bool) -> bool {
    reg q: bool = true;
    q := lookup([true], i);
    assert!(ok, "ready");
    q
}"#;
        let suite = prepare_block_assertion_proof(
            source,
            Path::new("monitor.bx"),
            parse_xls_ir_package(LOOKUP).map_err(|e| e.to_string())?,
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
            "monitor",
        )?;
        let mut proof = suite.properties.into_iter().next().unwrap().proof?;
        let query = proof.query(Base, 2)?;
        let model = |reset| {
            [
                false, // q
                true, false, // initial reset: i, ok
                true, true, false, // cycle 0: observing the write can fail
                false, false, reset, // cycle 1: the reference assertion can fail
                false, false, false, // arbitrary values
                reset, // bounds-only if reset masks the failing assertion
            ]
            .map(IrValue::bool)
        };
        for reset in [false, true] {
            let mut wrong_tag = model(reset);
            *wrong_tag.last_mut().unwrap() = IrValue::bool(!reset);
            assert!(holds(&query, &wrong_tag)?);
        }
        let mixed = model(false);
        assert!(!holds(&query, &mixed)?);
        let trace = proof.replay(2, &mixed)?;
        assert!(
            trace.contains("at cycle 1: IR assertion 'ready' failed"),
            "{trace}"
        );

        // Reporting the model requires neither the transition nor the circuit.
        proof.transition_package = empty_package("no_transition");
        Arc::get_mut(&mut proof.replay_hardware).unwrap().package = empty_package("no_original");
        let masked = model(true);
        assert!(!holds(&query, &masked)?);
        let trace = proof.replay(2, &masked)?;
        assert!(
            trace.contains("observable assumed_in_bounds violation")
                && trace.contains("cycle 1:")
                && trace.contains("frame 2 node"),
            "{trace}"
        );
        Ok(())
    }

    #[test]
    fn ordinary_lemma_failure_precedes_property_and_bounds_diagnostics() -> Result<(), String> {
        let source = r#"extern fn lookup(a: bool[1], i: bool) -> bool;
#[invariant]
block check(clk, i: bool, ok: bool) -> bool {
    #[lemma] let ready = ok;
    lookup([true], i) && ok
}"#;
        let suite = prepare_invariant_proofs(
            source,
            Path::new("check.bx"),
            parse_xls_ir_package(LOOKUP).map_err(|e| e.to_string())?,
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
        )?;
        let proof = suite.properties.into_iter().next().unwrap().proof?;
        // The cycle-0 property differs. In cycle 1 both ordinary predicates
        // are false, so report the original lemma's location.
        let model = [true, true, false, false, false, false, false].map(IrValue::bool);
        assert!(!holds(&proof.query(Base, 2)?, &model)?);
        let trace = proof.replay(2, &model)?;
        assert!(
            trace.contains("at cycle 1: lemma 'ready' is false"),
            "{trace}"
        );
        Ok(())
    }

    #[test]
    fn obligation_truth_tables_match_the_state_machine() -> Result<(), String> {
        let source = r#"
enum Op : u2 { Clear = 1, Set = 2 }
#[invariant]
block check_op(clk, rst, op: Op) -> bool {
    reg q: Op;
    if rst { q := op; }
    #[lemma] let ready = q == Op::Clear || op == Op::Set;
    q == op || op == Op::Clear
}
"#;
        for active_low in [false, true] {
            let suite = prepare_invariant_proofs(
                source,
                Path::new("enum.bx"),
                empty_package("enum_proof"),
                ResetBehavior {
                    asynchronous: false,
                    active_low,
                },
                &ImportOptions::default(),
                true,
            )?;
            let proof = suite.properties.into_iter().next().unwrap().proof?;
            for (kind, k) in [(Base, 2), (LemmaStep, 1), (PropertyStep, 1)] {
                let query = proof.query(kind, k)?;
                let top = query.get_top_fn().unwrap();
                let bits = |n| IrValue::Bits(IrBits::make_ubits(2, n).unwrap());
                let legal = |op| (1..=2).contains(&op);
                // q has no reset initializer. On any asserted reset edge it
                // loads that edge's data input through an ordinary enable.
                for power_up in 0..4 {
                    for reset_op in 0..(if kind == Base { 4 } else { 1 }) {
                        for op0 in 0..4 {
                            for op1 in 0..4 {
                                for raw_reset in [false, true] {
                                    let q0 = if kind == Base { reset_op } else { power_up };
                                    let q1 = if raw_reset != active_low { op0 } else { q0 };
                                    let h0 = q0 == 1 || op0 == 2;
                                    let h1 = q1 == 1 || op1 == 2;
                                    let p0 = q0 == op0 || op0 == 1;
                                    let p1 = q1 == op1 || op1 == 1;
                                    let holds = match kind {
                                        Base => h0 && p0 && h1 && p1,
                                        LemmaStep => !h0 || h1,
                                        PropertyStep => !(h0 && p0 && h1) || p1,
                                    };
                                    let in_domain = legal(op0)
                                        && legal(op1)
                                        && (kind != Base || legal(reset_op));
                                    let mut args = vec![bits(power_up)];
                                    if kind == Base {
                                        args.push(bits(reset_op));
                                    }
                                    args.extend([
                                        bits(op0),
                                        IrValue::bool(raw_reset),
                                        bits(op1),
                                        IrValue::bool(active_low),
                                    ]);
                                    let FnEvalResult::Success(result) =
                                        eval_fn_in_package(&query, top, &args)
                                    else {
                                        return Err("invariant obligation did not evaluate".into());
                                    };
                                    assert_eq!(
                                        result.value,
                                        IrValue::bool(!in_domain || holds),
                                        "{kind:?} {args:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
