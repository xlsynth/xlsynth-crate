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
    /// Instantiate the current child observation at these index operands.
    UseCurrentChild {
        indices: BTreeMap<String, ProofExpr>,
    },
}

impl Default for Rule {
    fn default() -> Self {
        Self::Solve {}
    }
}

/// A certified transfer fact and the domain check for the consumer's indices.
#[derive(Clone, Copy)]
pub(super) struct CertifiedFact {
    pub fact: BValue,
    pub valid: Option<BValue>,
}

/// Current-sample terms for one instance of the joint child induction
/// hypothesis.
pub(super) struct CurrentChild {
    pub valid: Option<BValue>,
    pub matched: BValue,
    pub legal: BValue,
    pub observation: BValue,
}

pub(super) type CurrentChildLookup<'a> =
    dyn FnMut(&mut FnBuilder, &BTreeMap<String, ProofExpr>) -> Result<CurrentChild, String> + 'a;

/// An outer proof consumes completed certificates. An edge proof can
/// instantiate its own family's induction hypothesis at the current frame.
pub(super) enum RuleContext<'a> {
    Induct(&'a BTreeMap<(String, String), CertifiedFact>),
    Edge(&'a mut CurrentChildLookup<'a>),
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
    /// Does this tree need a consumer-selected child sample?
    pub(super) fn uses_current_child(&self) -> bool {
        match self {
            Self::UseCurrentChild { .. } => true,
            Self::Have { proof, then, .. } => {
                proof.uses_current_child() || then.uses_current_child()
            }
            Self::UseTheorem { premises, .. } => {
                premises.iter().flatten().any(Rule::uses_current_child)
            }
            Self::Solve {} | Self::UseInvariant { .. } => false,
        }
    }

    /// Resolve operands and scoped facts for an induction or correspondence
    /// goal.
    pub(super) fn lower(
        &self,
        builder: &mut FnBuilder,
        hardware: &dyn ProofEnvironment,
        bindings: &Bindings,
        context: &mut RuleContext<'_>,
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
                    context,
                    &format!("{path}/Have fact"),
                )?),
                then: Box::new(then.lower(
                    builder,
                    hardware,
                    bindings,
                    context,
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
                                    context,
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
                let unavailable =
                    || format!("{path}/{label}: transfer fact unavailable at this sample");
                let RuleContext::Induct(transfers) = context else {
                    return Err(unavailable());
                };
                let transfer = transfers
                    .get(&(transfer.clone(), point.to_owned()))
                    .ok_or_else(unavailable)?;
                let mut steps = index_validity(transfer.valid);
                steps.push(ContextStep::Known(transfer.fact));
                IrRule::Context { label, steps }
            }
            Self::UseCurrentChild { indices } => {
                let label = "UseCurrentChild".to_owned();
                let RuleContext::Edge(lookup) = context else {
                    return Err(format!(
                        "{path}/{label}: requires an edge correspondence group"
                    ));
                };
                let child = lookup(builder, indices).map_err(|e| format!("{path}/{label}: {e}"))?;
                // The preceding edges matched for every valid index on this
                // parent trace. Check this sample's drive before using its
                // observation.
                let mut steps = index_validity(child.valid);
                steps.extend([
                    ContextStep::Known(child.matched),
                    ContextStep::Require {
                        label: "input admissibility".into(),
                        predicate: child.legal,
                    },
                    ContextStep::Known(child.observation),
                ]);
                IrRule::Context { label, steps }
            }
        })
    }
}

/// Require membership in the index domain before assuming any sampled facts.
fn index_validity(valid: Option<BValue>) -> Vec<ContextStep> {
    match valid {
        Some(predicate) => vec![ContextStep::Require {
            label: "index validity".into(),
            predicate,
        }],
        None => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clocked_tactics::terms::tests::TestEnvironment;
    use crate::ir_tactics::{CheckedTheorems, Obligations};
    use xlsynth_pir::IrValue;
    use xlsynth_pir::ir::Type;
    use xlsynth_pir::ir_eval::eval_fn_in_package_value;
    use xlsynth_pir::ir_parser::Parser;

    #[test]
    fn selected_index_and_drive_are_checked_before_using_the_observation() {
        let hardware = TestEnvironment(Parser::new("package selected").parse_package().unwrap());
        let mut builder = FnBuilder::new("obligations");
        let valid = builder.param("valid", Type::Bits(1)).unwrap();
        let matched = builder.param("matched", Type::Bits(1)).unwrap();
        let legal = builder.param("legal", Type::Bits(1)).unwrap();
        let observation = builder.param("observation", Type::Bits(1)).unwrap();
        let goal = builder.param("goal", Type::Bits(1)).unwrap();
        let rule = Rule::UseCurrentChild {
            indices: BTreeMap::from([(
                "i".into(),
                ProofExpr::Literal {
                    literal: "bits[1]:0".into(),
                },
            )]),
        }
        .lower(
            &mut builder,
            &hardware,
            &Bindings::new(),
            &mut RuleContext::Edge(&mut |_, _| {
                Ok(CurrentChild {
                    valid: Some(valid),
                    matched,
                    legal,
                    observation,
                })
            }),
            "goal",
        )
        .unwrap();
        let theorems = CheckedTheorems::empty(hardware.package());
        let mut obligations = Obligations::new(&theorems);
        obligations
            .prove("", &rule, &mut builder, &[], goal)
            .unwrap();
        let queries = obligations
            .queries(builder)
            .unwrap()
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(
            queries
                .iter()
                .map(|(label, _)| label.as_str())
                .collect::<Vec<_>>(),
            [
                "goal/UseCurrentChild/index validity",
                "goal/UseCurrentChild/input admissibility",
                "goal/UseCurrentChild",
            ],
        );
        for assignment in 0u32..32 {
            let [valid, matched, legal, observation, goal] =
                [1, 2, 4, 8, 16].map(|bit| assignment & bit != 0);
            let inputs = [valid, matched, legal, observation, goal].map(IrValue::bool);
            let expected = [
                valid,
                !(valid && matched) || legal,
                !(valid && matched && legal && observation) || goal,
            ];
            for ((label, query), value) in queries.iter().zip(expected) {
                let result = eval_fn_in_package_value(query, query.get_top_fn().unwrap(), &inputs);
                assert_eq!(result, IrValue::bool(value), "{label} at {assignment}");
            }
        }
    }
}
