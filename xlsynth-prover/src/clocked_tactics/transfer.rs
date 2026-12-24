// SPDX-License-Identifier: Apache-2.0

//! Prove a forward simulation from an initialized parent trace to a child
//! trace, then transport the child's proved observation to a parent sample.

mod current_child;

use std::collections::BTreeMap;

use serde::Deserialize;
use xlsynth_pir::IrValue;
use xlsynth_pir::call_graph::package_with_reachable_callees;
use xlsynth_pir::ir::{Fn, Package, Type};
use xlsynth_pir::ir_builder::{BValue, BuilderError, FnBuilder};

use super::index_domain::validity;
use super::rules::{CertifiedFact, Rule, RuleContext};
use super::terms::{Bindings, ProofExpr, parse_type, predicate};
use super::{ClockedModel, Frame, FrameBudget, ProofEnvironment, conjunction, query_name};
use crate::ir_tactics::{CheckedTheorems, Obligations, implication};
use current_child::{SelectedHistory, SelectionScope};

/// One simulation and the parent fact justified by the child's observation.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Transfer {
    pub child: String,
    pub state: BTreeMap<String, ProofExpr>,
    pub inputs: BTreeMap<String, ProofExpr>,
    #[serde(default)]
    pub history: BTreeMap<String, History>,
    #[serde(default)]
    pub indices: BTreeMap<String, FixedIndex>,
    #[serde(default, rename = "match")]
    pub matching: Option<ProofExpr>,
    #[serde(default)]
    pub edge_correspondence: EdgeCorrespondence,
    pub fact: ProofExpr,
}

/// Proofs for groups of generated child next-state equalities.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EdgeCorrespondence {
    pub groups: Vec<RegisterGroup>,
}

/// Child registers whose mapped and computed next values are proved equal
/// together.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RegisterGroup {
    pub registers: Vec<String>,
    pub proof: Rule,
}

/// A deterministic history variable initialized at power-up and updated from
/// the current frame on every edge, including the first asserted reset edge.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct History {
    pub initial: ProofExpr,
    pub next: ProofExpr,
}

/// A universally quantified trace parameter and its sample-local substitution.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct FixedIndex {
    #[serde(rename = "type")]
    pub ty: String,
    pub actual: ProofExpr,
    /// Optional domain predicate over the fixed index tuple.
    #[serde(default)]
    pub valid: Option<ProofExpr>,
}

fn build_error(error: BuilderError) -> String {
    error.to_string()
}

/// Compile an expression in the indicated scope and check its exact IR type.
fn typed_value(
    expr: &ProofExpr,
    ty: &Type,
    builder: &mut FnBuilder,
    hardware: &dyn ProofEnvironment,
    bindings: &Bindings,
    name: &str,
) -> Result<BValue, String> {
    let value = expr
        .build(builder, hardware, bindings)
        .map_err(|e| format!("{name}: {e}"))?;
    let actual = builder.get_type(value).map_err(build_error)?;
    if actual != ty {
        return Err(format!("{name}: expected {ty}, got {actual}"));
    }
    Ok(value)
}

/// Substitute the consumer's current index expressions into the universally
/// certified fact. Neither an actual nor the resulting fact sees ghost state.
pub(super) fn consumer_fact(
    builder: &mut FnBuilder,
    hardware: &dyn ProofEnvironment,
    bindings: &Bindings,
    transfer: &Transfer,
) -> Result<CertifiedFact, String> {
    let mut instantiated = bindings.clone();
    for (name, index) in &transfer.indices {
        let key = format!("index.{name}");
        let ty = parse_type(&index.ty, hardware)?;
        let actual = typed_value(&index.actual, &ty, builder, hardware, bindings, &key)?;
        instantiated.insert(key, actual);
    }
    Ok(CertifiedFact {
        fact: predicate(&transfer.fact, builder, hardware, &instantiated)?,
        valid: validity(builder, hardware, &transfer.indices, &instantiated)?,
    })
}

/// Shared transition definitions and the exact child mapping to certify.
struct Simulation<'a> {
    parent: &'a dyn ClockedModel,
    child: &'a dyn ClockedModel,
    parent_entry: &'a Fn,
    child_entry: &'a Fn,
    plan: &'a Transfer,
    theorems: &'a CheckedTheorems<'a>,
}

/// Parent inputs sampled together at one clock edge.
struct Drives {
    data: Vec<BValue>,
    reset: Option<BValue>,
}

/// All formal parameters are allocated before building any IR operations.
struct Symbols {
    state: Vec<BValue>,
    current: Drives,
    next: Option<Drives>,
    indices: Bindings,
    history: Bindings,
}

/// Initialization supplies the inferred types of the history carried between
/// frames in the remaining proof obligations.
struct Initialization {
    query: Package,
    history_types: BTreeMap<String, Type>,
}

/// Obligations at an arbitrary frame after establishing the initial match.
#[derive(Clone, Copy)]
enum StepCheck {
    InputAdmissibility,
    EdgeCorrespondence,
    ObservationImplication,
}

impl StepCheck {
    fn label(self) -> &'static str {
        match self {
            Self::InputAdmissibility => "input admissibility",
            Self::EdgeCorrespondence => "edge correspondence",
            Self::ObservationImplication => "observation implication",
        }
    }
}

/// Generate independent universal queries. A child observation is licensed
/// only at a frame whose initialization or preceding edges already match.
pub(super) fn transfer_queries<'p>(
    parent: &'p dyn ClockedModel,
    child: &'p dyn ClockedModel,
    theorems: &'p CheckedTheorems<'p>,
    parent_entry: &str,
    child_entry: &str,
    transfer: &'p Transfer,
) -> Result<impl IntoIterator<Item = Result<(String, Package), String>> + use<'p>, String> {
    let package = theorems.package();
    let sim = Simulation {
        parent,
        child,
        parent_entry: package
            .get_fn(parent_entry)
            .ok_or("missing parent transition")?,
        child_entry: package
            .get_fn(child_entry)
            .ok_or("missing child transition")?,
        plan: transfer,
        theorems,
    };
    let init = sim
        .initialization()
        .map_err(|e| format!("initialization: {e}"))?;
    let mut steps = Vec::new();
    for check in [
        StepCheck::InputAdmissibility,
        StepCheck::EdgeCorrespondence,
        StepCheck::ObservationImplication,
    ] {
        let label = check.label();
        let queries = sim
            .step_queries(check, &init.history_types)
            .map_err(|e| format!("{label}: {e}"))?;
        steps.push(queries);
    }
    Ok(
        std::iter::once(Ok(("initialization".to_owned(), init.query)))
            .chain(steps.into_iter().flatten()),
    )
}

impl<'p> Simulation<'p> {
    fn current_drives(&self, builder: &mut FnBuilder, t: usize) -> Result<Drives, String> {
        let parent = self.parent;
        let data = parent
            .input_indices()
            .iter()
            .enumerate()
            .map(|(j, &port)| {
                builder.param(
                    &format!("drive_{t}_{j}"),
                    parent.transition().inputs[port].ty.clone(),
                )
            })
            .collect::<Result<_, _>>()
            .map_err(build_error)?;
        let reset = parent
            .transition()
            .reset
            .as_ref()
            .map(|_| builder.param(&format!("reset_{t}"), Type::Bits(1)))
            .transpose()
            .map_err(build_error)?;
        Ok(Drives { data, reset })
    }

    /// A single symbolic index assignment is shared by both frames. Data
    /// and physical reset levels vary independently on consecutive edges.
    fn symbols(
        &self,
        builder: &mut FnBuilder,
        needs_next: bool,
        history_types: &BTreeMap<String, Type>,
    ) -> Result<Symbols, String> {
        let state = self
            .parent
            .transition()
            .registers
            .iter()
            .enumerate()
            .map(|(i, reg)| builder.param(&format!("state_{i}"), reg.ty.clone()))
            .collect::<Result<_, _>>()
            .map_err(build_error)?;
        let current = self.current_drives(builder, 0)?;
        let next = needs_next
            .then(|| self.current_drives(builder, 1))
            .transpose()?;
        let mut indices = Bindings::new();
        for (i, (name, spec)) in self.plan.indices.iter().enumerate() {
            let ty = parse_type(&spec.ty, self.parent.hardware())
                .map_err(|e| format!("index '{name}': {e}"))?;
            indices.insert(
                format!("index.{name}"),
                builder
                    .param(&format!("index_{i}"), ty)
                    .map_err(build_error)?,
            );
        }
        let mut history = Bindings::new();
        for (i, (name, ty)) in history_types.iter().enumerate() {
            history.insert(
                format!("history.{name}"),
                builder
                    .param(&format!("history_{i}"), ty.clone())
                    .map_err(build_error)?,
            );
        }
        Ok(Symbols {
            state,
            current,
            next,
            indices,
            history,
        })
    }

    fn parent_sample(
        &self,
        builder: &mut FnBuilder,
        state: &[BValue],
        drives: &Drives,
        indices: &Bindings,
        budget: &mut FrameBudget,
    ) -> Result<Frame, String> {
        let mut result = self.parent.sample(
            self.parent_entry,
            builder,
            state,
            &drives.data,
            drives.reset,
            budget,
        )?;
        result.bindings.extend(indices.clone());
        Ok(result)
    }

    fn matches(&self, builder: &mut FnBuilder, bindings: &Bindings) -> Result<BValue, String> {
        match &self.plan.matching {
            Some(expr) => predicate(expr, builder, self.parent.hardware(), bindings),
            None => builder.literal(IrValue::bool(true)).map_err(build_error),
        }
    }

    /// Advance all ghost registers simultaneously using the current sample.
    fn next_history(
        &self,
        builder: &mut FnBuilder,
        current: &Bindings,
        types: &BTreeMap<String, Type>,
    ) -> Result<Bindings, String> {
        self.plan
            .history
            .iter()
            .map(|(name, history)| {
                let key = format!("history.{name}");
                let value = typed_value(
                    &history.next,
                    &types[name],
                    builder,
                    self.parent.hardware(),
                    current,
                    &key,
                )?;
                Ok((key, value))
            })
            .collect()
    }

    /// Bind child interface fields by exact name and preserve hardware order.
    fn map_fields<'a>(
        &self,
        builder: &mut FnBuilder,
        bindings: &Bindings,
        mapping: &BTreeMap<String, ProofExpr>,
        fields: impl ExactSizeIterator<Item = (&'a str, &'a Type)>,
        kind: &str,
    ) -> Result<Vec<BValue>, String> {
        if mapping.len() != fields.len() {
            let expected: Vec<_> = fields.map(|(name, _)| name).collect();
            let supplied: Vec<_> = mapping.keys().collect();
            return Err(format!(
                "expected child {kind} mappings for {expected:?}, got {supplied:?}"
            ));
        }
        fields
            .map(|(name, ty)| {
                let expr = mapping
                    .get(name)
                    .ok_or_else(|| format!("missing child {kind} mapping for '{name}'"))?;
                typed_value(
                    expr,
                    ty,
                    builder,
                    self.parent.hardware(),
                    bindings,
                    &format!("child {kind} '{name}'"),
                )
            })
            .collect()
    }

    fn child_state(
        &self,
        builder: &mut FnBuilder,
        bindings: &Bindings,
    ) -> Result<Vec<BValue>, String> {
        let regs = self.child.transition().registers.iter();
        self.map_fields(
            builder,
            bindings,
            &self.plan.state,
            regs.map(|r| (r.name.as_str(), &r.ty)),
            "state",
        )
    }

    /// A child reset edge has the same assertion event as the parent edge,
    /// translated to the child's physical polarity. Cold reset is forced.
    fn child_sample(
        &self,
        builder: &mut FnBuilder,
        bindings: &Bindings,
        parent_reset: Option<BValue>,
        cold: bool,
        budget: &mut FrameBudget,
    ) -> Result<Frame, String> {
        let child = self.child;
        let state = self.child_state(builder, bindings)?;
        let ports = child
            .input_indices()
            .iter()
            .map(|&i| &child.transition().inputs[i]);
        let data = self.map_fields(
            builder,
            bindings,
            &self.plan.inputs,
            ports.map(|p| (p.name.as_str(), &p.ty)),
            "input",
        )?;
        let reset = match &child.transition().reset {
            None => None,
            Some(reset) if cold => Some(
                builder
                    .literal(IrValue::bool(!reset.active_low))
                    .map_err(build_error)?,
            ),
            Some(reset) => match (&self.parent.transition().reset, parent_reset) {
                (Some(parent), Some(level)) if parent.active_low == reset.active_low => Some(level),
                (Some(_), Some(level)) => Some(builder.not(level).map_err(build_error)?),
                (None, None) => Some(
                    builder
                        .literal(IrValue::bool(reset.active_low))
                        .map_err(build_error)?,
                ),
                _ => return Err("inconsistent parent reset interface".into()),
            },
        };
        child.sample(self.child_entry, builder, &state, &data, reset, budget)
    }

    /// Build the modeled successor of the parent and update its ghost history.
    fn successor(
        &self,
        builder: &mut FnBuilder,
        current: &Frame,
        symbols: &Symbols,
        history_types: &BTreeMap<String, Type>,
        budget: &mut FrameBudget,
    ) -> Result<Frame, String> {
        let drives = symbols
            .next
            .as_ref()
            .ok_or("missing successor-frame inputs")?;
        let mut next = self.parent_sample(
            builder,
            &current.next_state,
            drives,
            &symbols.indices,
            budget,
        )?;
        next.bindings
            .extend(self.next_history(builder, &current.bindings, history_types)?);
        Ok(next)
    }

    /// Compare the complete typed register values written by the child with
    /// the map of the successor frame, including aggregate register contents.
    fn correspondence(
        &self,
        builder: &mut FnBuilder,
        child_next: &[BValue],
        parent_next: &Bindings,
    ) -> Result<Vec<BValue>, String> {
        let mapped = self.child_state(builder, parent_next)?;
        if child_next.len() != mapped.len() {
            return Err("child successor state has the wrong arity".into());
        }
        mapped
            .into_iter()
            .zip(child_next)
            .zip(&self.child.transition().registers)
            .map(|((mapped, &actual), reg)| {
                builder.eq(mapped, actual).map_err(|e| {
                    format!(
                        "child register '{}' ({}) correspondence: {e}",
                        reg.name, reg.ty
                    )
                })
            })
            .collect()
    }

    /// Construct a witness for the child's initial state. Its power-up state
    /// and reset-edge drives are the maps of the parent's power-up frame. A
    /// clock-only child can start in any mapped state.
    fn initialization(&self) -> Result<Initialization, String> {
        let mut builder = FnBuilder::new(&query_name(self.theorems.package(), "bx_transfer_init"));
        let parent_reset = self.parent.transition().reset.as_ref();
        let symbols = self.symbols(&mut builder, parent_reset.is_some(), &BTreeMap::new())?;
        let mut budget = FrameBudget::new(self.parent.work_limit());
        let mut initial = self.parent_sample(
            &mut builder,
            &symbols.state,
            &symbols.current,
            &symbols.indices,
            &mut budget,
        )?;
        let mut types = BTreeMap::new();
        let mut values = Bindings::new();
        for (name, history) in &self.plan.history {
            // Initializers can read the parent and fixed index. All history
            // values come into existence together, so none is in scope yet.
            let value = history
                .initial
                .build(&mut builder, self.parent.hardware(), &initial.bindings)
                .map_err(|e| format!("history.{name} initial: {e}"))?;
            types.insert(
                name.clone(),
                builder.get_type(value).map_err(build_error)?.clone(),
            );
            values.insert(format!("history.{name}"), value);
        }
        initial.bindings.extend(values);
        let mut assumptions = vec![initial.legal];
        assumptions.extend(validity(
            &mut builder,
            self.parent.hardware(),
            &self.plan.indices,
            &symbols.indices,
        )?);
        if let (Some(level), Some(reset)) = (symbols.current.reset, parent_reset) {
            assumptions.push(if reset.active_low {
                builder.not(level).map_err(build_error)?
            } else {
                level
            });
        }
        let child_reset = self
            .child
            .transition()
            .reset
            .is_some()
            .then(|| {
                self.child_sample(
                    &mut builder,
                    &initial.bindings,
                    symbols.current.reset,
                    true,
                    &mut budget,
                )
            })
            .transpose()?;
        let first = if parent_reset.is_some() {
            self.successor(&mut builder, &initial, &symbols, &types, &mut budget)?
        } else {
            initial
        };
        assumptions.push(first.legal);
        let mut checks = vec![self.matches(&mut builder, &first.bindings)?];
        if let Some(reset_sample) = child_reset {
            // The independently proved child guarantee is available only
            // after establishing this initialized child frame.
            checks.extend([reset_sample.legal, reset_sample.edge_ok]);
            checks.extend(self.correspondence(
                &mut builder,
                &reset_sample.next_state,
                &first.bindings,
            )?);
        }
        Ok(Initialization {
            query: self.finish(builder, &assumptions, &checks)?,
            history_types: types,
        })
    }

    /// Current-match plus legal input licenses the child guarantee. That fact
    /// may establish the next match. No successor observation is assumed.
    fn step_queries(
        &self,
        goal: StepCheck,
        types: &BTreeMap<String, Type>,
    ) -> Result<impl IntoIterator<Item = Result<(String, Package), String>> + use<'p>, String> {
        let mut builder = FnBuilder::new(&query_name(self.theorems.package(), "bx_transfer_step"));
        let symbols = self.symbols(
            &mut builder,
            matches!(goal, StepCheck::EdgeCorrespondence),
            types,
        )?;
        let mut budget = FrameBudget::new(self.parent.work_limit());
        let needs_history = !types.is_empty()
            && matches!(goal, StepCheck::EdgeCorrespondence)
            && self
                .plan
                .edge_correspondence
                .groups
                .iter()
                .any(|group| group.proof.uses_current_child());
        let history = needs_history
            .then(|| SelectedHistory::declare(&mut builder, &symbols, types, &mut budget.remaining))
            .transpose()?;
        let mut current = self.parent_sample(
            &mut builder,
            &symbols.state,
            &symbols.current,
            &symbols.indices,
            &mut budget,
        )?;
        // Save observable parent data and the fixed index as the fact's
        // environment before introducing any auxiliary history.
        let observations = current.bindings.clone();
        current.bindings.extend(symbols.history.clone());
        let mut assumptions = vec![
            current.legal,
            self.matches(&mut builder, &current.bindings)?,
        ];
        assumptions.extend(validity(
            &mut builder,
            self.parent.hardware(),
            &self.plan.indices,
            &symbols.indices,
        )?);
        let child = self.child_sample(
            &mut builder,
            &current.bindings,
            symbols.current.reset,
            false,
            &mut budget,
        )?;
        let checks = match goal {
            StepCheck::InputAdmissibility => vec![child.legal],
            StepCheck::EdgeCorrespondence => {
                assumptions.extend([child.legal, child.property]);
                let next = self.successor(&mut builder, &current, &symbols, types, &mut budget)?;
                assumptions.push(next.legal);
                let mut checks =
                    self.correspondence(&mut builder, &child.next_state, &next.bindings)?;
                let next_match = self.matches(&mut builder, &next.bindings)?;
                if !self.plan.edge_correspondence.groups.is_empty() {
                    let mut bindings = next.bindings.clone();
                    for (point, observed) in [("current", &current), ("next", &next)] {
                        for (name, &value) in &observed.bindings {
                            bindings.insert(format!("{point}.{name}"), value);
                        }
                    }
                    bindings.insert("current.child.property".into(), child.property);
                    // Selectors can only read the current sample and fixed
                    // indices.
                    let selectors = bindings
                        .iter()
                        .filter(|(name, _)| {
                            name.starts_with("current.") || name.starts_with("index.")
                        })
                        .map(|(name, &value)| (name.clone(), value))
                        .collect();
                    let scope = SelectionScope {
                        selectors: &selectors,
                        current: &current.bindings,
                        reset: symbols.current.reset,
                        history: history.as_ref(),
                    };
                    let mut current_child =
                        |builder: &mut FnBuilder, indices: &BTreeMap<String, ProofExpr>| {
                            // Each terminal leaf uses only its own selected
                            // child. Restore the work allowance while keeping
                            // sample IDs distinct for arbitrary choices in the
                            // shared builder.
                            let remaining = budget.remaining;
                            let selected = self.instantiate_current_child(
                                builder,
                                indices,
                                &scope,
                                &mut budget,
                            );
                            budget.remaining = remaining;
                            selected
                        };
                    let obligations = self.grouped_edge_obligations(
                        &mut builder,
                        &bindings,
                        &assumptions,
                        checks,
                        next_match,
                        &mut current_child,
                    )?;
                    return obligations.queries(builder);
                }
                checks.push(next_match);
                checks
            }
            StepCheck::ObservationImplication => {
                assumptions.extend([child.legal, child.property]);
                vec![predicate(
                    &self.plan.fact,
                    &mut builder,
                    self.parent.hardware(),
                    &observations,
                )?]
            }
        };
        let conclusion = conjunction(&mut builder, &checks).map_err(build_error)?;
        let predicate = implication(&mut builder, &assumptions, conclusion)?;
        let mut obligations = Obligations::new(self.theorems);
        obligations.require(goal.label().into(), predicate);
        obligations.queries(builder)
    }

    /// Partition the generated equalities. Each group starts with the same
    /// edge premises. Selected child observations use the joint hypothesis
    /// through the current sample. Every successor equality is a goal.
    fn grouped_edge_obligations(
        &self,
        builder: &mut FnBuilder,
        bindings: &Bindings,
        assumptions: &[BValue],
        equalities: Vec<BValue>,
        next_match: BValue,
        current_child: &mut super::rules::CurrentChildLookup<'_>,
    ) -> Result<Obligations<'p, 'p>, String> {
        let mut remaining: BTreeMap<_, _> = self
            .child
            .transition()
            .registers
            .iter()
            .map(|reg| reg.name.as_str())
            .zip(equalities)
            .collect();
        let mut obligations = Obligations::new(self.theorems);
        for group in &self.plan.edge_correspondence.groups {
            if group.registers.is_empty() {
                return Err("empty register group".into());
            }
            let mut checks = Vec::with_capacity(group.registers.len());
            for name in &group.registers {
                let value = remaining.remove(name.as_str()).ok_or_else(|| {
                    if self.plan.state.contains_key(name) {
                        format!("duplicate child register '{name}' in edge groups")
                    } else {
                        format!("unknown child register '{name}' in edge group")
                    }
                })?;
                checks.push(value);
            }
            let goal = conjunction(builder, &checks).map_err(build_error)?;
            let label = format!("edge correspondence registers {:?}", group.registers);
            let rule = group.proof.lower(
                builder,
                self.parent.hardware(),
                bindings,
                &mut RuleContext::Edge(current_child),
                &format!("{label} goal"),
            )?;
            obligations.prove(&label, &rule, builder, assumptions, goal)?;
        }
        if !remaining.is_empty() {
            let (names, checks): (Vec<_>, Vec<_>) = remaining.into_iter().unzip();
            let goal = conjunction(builder, &checks).map_err(build_error)?;
            obligations.require(
                format!("edge correspondence ungrouped registers {names:?}"),
                implication(builder, assumptions, goal)?,
            );
        }
        if self.plan.matching.is_some() {
            obligations.require(
                "edge correspondence match preservation".into(),
                implication(builder, assumptions, next_match)?,
            );
        }
        Ok(obligations)
    }

    fn finish(
        &self,
        mut builder: FnBuilder,
        assumptions: &[BValue],
        checks: &[BValue],
    ) -> Result<Package, String> {
        let conclusion = conjunction(&mut builder, checks).map_err(build_error)?;
        let goal = implication(&mut builder, assumptions, conclusion)?;
        let function = builder
            .build_in_package(goal, self.theorems.package())
            .map_err(build_error)?;
        package_with_reachable_callees(self.theorems.package(), &function)
    }
}
