// SPDX-License-Identifier: Apache-2.0

//! Resolve clocked tactic expressions and sampled facts into typed IR proof
//! rules.

use std::collections::BTreeMap;

use serde::Deserialize;
use xlsynth_pir::ir::Package;
use xlsynth_pir::ir_builder::{BValue, FnBuilder};

use super::terms::{Bindings, ProofEnvironment, ProofExpr, parse_type, predicate};
use crate::ir_tactics::{ContextStep, Rule as IrRule, TheoremDefinition};

/// A universally quantified implication over named, typed parameters.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Theorem {
    pub parameters: BTreeMap<String, String>,
    #[serde(default)]
    pub premises: Vec<ProofExpr>,
    pub conclusion: ProofExpr,
}

/// The parent observation at which a separately checked transfer can be used.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Sample {
    Current,
    Next,
}

impl Sample {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Current => "current",
            Self::Next => "next",
        }
    }
}

/// A checked proof of one goal under its inherited assumptions.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(tag = "rule", deny_unknown_fields)]
pub enum Rule {
    Solve {},
    Have {
        fact: ProofExpr,
        #[serde(default)]
        proof: Box<Rule>,
        #[serde(default)]
        then: Box<Rule>,
    },
    UseTheorem {
        theorem: String,
        arguments: BTreeMap<String, ProofExpr>,
        /// An omitted list uses Solve for every instantiated premise.
        premises: Option<Vec<Rule>>,
    },
    UseInvariant {
        transfer: String,
        sample: Sample,
    },
}

impl Default for Rule {
    fn default() -> Self {
        Self::Solve {}
    }
}

impl Theorem {
    /// Resolve function aliases and formal parameters once. The universal query
    /// and every application invoke this exact tuple of premises and
    /// conclusion.
    pub(super) fn lower(
        &self,
        hardware: &dyn ProofEnvironment,
        package: &mut Package,
        function: String,
    ) -> Result<TheoremDefinition, String> {
        let mut builder = FnBuilder::new(&function);
        let mut bindings = Bindings::new();
        for (i, (name, ty)) in self.parameters.iter().enumerate() {
            let ty = parse_type(ty, hardware).map_err(|e| format!("parameter '{name}': {e}"))?;
            let value = builder
                .param(&format!("arg_{i}"), ty)
                .map_err(|e| e.to_string())?;
            bindings.insert(format!("param.{name}"), value);
        }
        let fields = self
            .premises
            .iter()
            .chain([&self.conclusion])
            .map(|expr| predicate(expr, &mut builder, hardware, &bindings))
            .collect::<Result<Vec<_>, _>>()?;
        let tuple = builder.tuple(&fields).map_err(|e| e.to_string())?;
        builder
            .build_into_package(tuple, package)
            .map_err(|e| e.to_string())?;
        Ok(TheoremDefinition {
            function,
            parameters: self.parameters.keys().cloned().collect(),
        })
    }
}

impl Rule {
    /// Resolve operands in this symbolic frame. Only completed transfers at
    /// the requested sample can provide a contextual fact.
    pub(super) fn lower(
        &self,
        builder: &mut FnBuilder,
        hardware: &dyn ProofEnvironment,
        bindings: &Bindings,
        transfers: &BTreeMap<(String, String), BValue>,
        path: &str,
    ) -> Result<IrRule, String> {
        Ok(match self {
            Self::Solve {} => IrRule::Solve,
            Self::Have { fact, proof, then } => IrRule::Have {
                fact: predicate(fact, builder, hardware, bindings)
                    .map_err(|e| format!("{path}/Have fact: {e}"))?,
                proof: Box::new(proof.lower(
                    builder,
                    hardware,
                    bindings,
                    transfers,
                    &format!("{path}/Have fact"),
                )?),
                then: Box::new(then.lower(
                    builder,
                    hardware,
                    bindings,
                    transfers,
                    &format!("{path}/Have continuation"),
                )?),
            },
            Self::UseTheorem {
                theorem,
                arguments,
                premises,
            } => {
                let path = format!("{path}/UseTheorem '{theorem}'");
                let arguments = arguments
                    .iter()
                    .map(|(name, expr)| {
                        let value = expr
                            .build(builder, hardware, bindings)
                            .map_err(|e| format!("{path} argument '{name}': {e}"))?;
                        Ok((name.clone(), value))
                    })
                    .collect::<Result<_, String>>()?;
                let premises = premises
                    .as_ref()
                    .map(|rules| {
                        rules
                            .iter()
                            .enumerate()
                            .map(|(i, r)| {
                                r.lower(
                                    builder,
                                    hardware,
                                    bindings,
                                    transfers,
                                    &format!("{path}/premise {}", i + 1),
                                )
                            })
                            .collect::<Result<_, _>>()
                    })
                    .transpose()?;
                IrRule::UseTheorem {
                    theorem: theorem.clone(),
                    arguments,
                    premises,
                }
            }
            Self::UseInvariant { transfer, sample } => {
                let point = sample.name();
                let label = format!("UseInvariant '{transfer}' at {point}");
                let fact = transfers
                    .get(&(transfer.clone(), point.to_owned()))
                    .ok_or_else(|| {
                        format!("{path}/{label}: transfer fact unavailable at this sample")
                    })?;
                IrRule::Context {
                    label,
                    steps: vec![ContextStep::Known(*fact)],
                }
            }
        })
    }
}
