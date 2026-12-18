// SPDX-License-Identifier: Apache-2.0

//! Check scripted induction and simulation between clocked IR models.
//! The frontend selects the original property and lemmas, lowers hardware
//! samples, and supplies a Boolean solver. This module checks the children
//! independently before certifying any transfer of their observations.

mod check;
mod index_domain;
mod induct;
mod rules;
mod terms;
mod transfer;

use std::collections::BTreeMap;

use serde::Deserialize;
use xlsynth_pir::block_transition::BlockTransition;
use xlsynth_pir::ir::{Fn, Package};
use xlsynth_pir::ir_builder::{BValue, FnBuilder};

use crate::ir_tactics::conjunction;
pub use check::{
    InvariantMode, InvariantQueryResult, InvariantResult, check_invariant, solve_query,
};
use induct::query_name;
pub use rules::{Rule, Sample, Theorem};
pub use terms::{Bindings, ProofEnvironment, ProofExpr};
pub use transfer::{EdgeCorrespondence, FixedIndex, History, RegisterGroup, Transfer};

/// A proof strategy for the original Boolean result of one clocked invariant.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(tag = "tactic", deny_unknown_fields)]
pub enum InvariantTactic {
    /// The conjunction of the named `#[lemma]` observations is inductive and
    /// implies the property. An empty conjunction is true.
    Induct {
        /// Optional license header for a checked-in tactic file.
        #[serde(rename = "_spdx", default)]
        spdx: Option<String>,
        lemmas: Vec<String>,
        #[serde(default)]
        subgoals: Subgoals,
        #[serde(default)]
        theorems: BTreeMap<String, Theorem>,
        #[serde(default)]
        transfers: BTreeMap<String, Transfer>,
    },
}

/// Proofs of the three induction obligations. Each defaults to a solver query.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Subgoals {
    #[serde(default)]
    pub initialization: Rule,
    #[serde(default)]
    pub preservation: Rule,
    #[serde(default)]
    pub property: Rule,
}

/// Initialized base, preservation of the selected lemmas, or the property step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InductionObligation {
    Base,
    LemmaStep,
    PropertyStep,
}

/// Trusted hardware semantics for a clocked invariant. The transition package
/// must have the instrumented transition as its top function. Direct queries
/// and samples must describe the same property, reset, legal inputs, and edge
/// safety checks. Input indices address data ports in declaration order.
pub trait ClockedModel {
    /// The model binds the original property and selected lemma outputs
    /// before any query is constructed.
    fn tactic(&self) -> Option<&InvariantTactic>;
    fn children(&self) -> &BTreeMap<String, Self>
    where
        Self: Sized;
    fn has_lemmas(&self) -> bool;
    /// True only when the depth-one base checks the complete property over
    /// every current state and legal input, without initialization constraints.
    fn base_covers_all_states(&self) -> bool {
        false
    }
    /// Build a depth-specific query for direct induction or bounded checking.
    fn query(&self, kind: InductionObligation, depth: usize) -> Result<Package, String>;
    /// Build a one-step query for an unadorned Induct plan.
    fn induct_query(&self, kind: InductionObligation) -> Result<Package, String>;
    fn replay(&self, depth: usize, values: &[xlsynth_pir::IrValue]) -> Result<String, String>;
    /// Apply the frontend's resource policy to a projected Boolean query.
    fn check_work(&self, query: &Package) -> Result<(), String>;

    fn transition(&self) -> &BlockTransition;
    fn input_indices(&self) -> &[usize];

    fn transition_package(&self) -> &Package;
    fn hardware(&self) -> &dyn ProofEnvironment;
    fn work_limit(&self) -> usize;

    /// Evaluate the transition under the supplied state, legal or arbitrary
    /// drives, and physical reset level. Report input legality separately.
    fn sample(
        &self,
        entry: &Fn,
        builder: &mut FnBuilder,
        state: &[BValue],
        data: &[BValue],
        reset: Option<BValue>,
        budget: &mut FrameBudget,
    ) -> Result<Frame, String>;
}

/// Signals at one sample and register values after its edge.
pub struct Frame {
    pub bindings: Bindings,
    pub next_state: Vec<BValue>,
    pub legal: BValue,
    pub edge_ok: BValue,
    /// The original observation, including all instrumented executions.
    pub property: BValue,
    /// The conjunction of the selected lemmas.
    pub relation: BValue,
}

/// Per-query unrolling allowance and distinct IDs for symbolic choices.
pub struct FrameBudget {
    pub remaining: usize,
    samples: usize,
}

impl FrameBudget {
    fn new(remaining: usize) -> Self {
        Self {
            remaining,
            samples: 0,
        }
    }

    /// Reserve a distinct set of arbitrary choices in the shared IR builder.
    pub fn next_sample(&mut self) -> usize {
        let id = self.samples;
        self.samples += 1;
        id
    }
}
