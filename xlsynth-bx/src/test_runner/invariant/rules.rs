// SPDX-License-Identifier: Apache-2.0

//! Compositional proof rules for the Boolean subgoals of BX induction.

use std::collections::BTreeMap;

use serde::Deserialize;
use xlsynth_pir::ir::Package;
use xlsynth_pir::ir_builder::{BValue, FnBuilder};
use xlsynth_pir::ir_inline::package_with_reachable_callees;

use super::conjunction;
use super::terms::{Bindings, ProofExpr, parse_type, predicate};
use crate::lower::LoweredModule;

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

/// One Boolean leaf that the solver must close before accepting the plan.
pub(crate) struct RuleLeaf {
    pub label: String,
    pub predicate: BValue,
}

/// Build each theorem's universal proof with fresh parameters and its own
/// premises.
pub(crate) fn theorem_queries<'a>(
    theorems: &'a BTreeMap<String, Theorem>,
    hardware: &'a LoweredModule,
) -> impl Iterator<Item = Result<(String, Package), String>> + 'a {
    let package = &hardware.package;
    let mut entry_name = "bx_prove_theorem".to_owned();
    while package.get_fn(&entry_name).is_some() || package.get_block(&entry_name).is_some() {
        entry_name.push('_');
    }
    theorems.iter().map(move |(name, theorem)| {
        theorem_query(theorem, &entry_name, hardware)
            .map(|query| (name.clone(), query))
            .map_err(|e| format!("theorem '{name}': {e}"))
    })
}

/// The only assumptions in a universal theorem query are its declared premises.
fn theorem_query(
    theorem: &Theorem,
    entry: &str,
    hardware: &LoweredModule,
) -> Result<Package, String> {
    let mut builder = FnBuilder::new(entry);
    let mut bindings = Bindings::new();
    for (i, (name, ty)) in theorem.parameters.iter().enumerate() {
        let ty = parse_type(ty).map_err(|e| format!("parameter '{name}': {e}"))?;
        let value = builder
            .param(&format!("arg_{i}"), ty)
            .map_err(|e| e.to_string())?;
        bindings.insert(format!("param.{name}"), value);
    }
    let assumptions = theorem
        .premises
        .iter()
        .map(|p| predicate(p, &mut builder, hardware, &bindings))
        .collect::<Result<Vec<_>, _>>()?;
    let goal = predicate(&theorem.conclusion, &mut builder, hardware, &bindings)?;
    let proof = implication(&mut builder, &assumptions, goal)?;
    let function = builder
        .build_in_package(proof, &hardware.package)
        .map_err(|e| e.to_string())?;
    package_with_reachable_callees(&hardware.package, &function)
}

/// Build one leaf of the rule tree as the implication Γ => G.
pub(super) fn implication(
    builder: &mut FnBuilder,
    assumptions: &[BValue],
    goal: BValue,
) -> Result<BValue, String> {
    if assumptions.is_empty() {
        return Ok(goal);
    }
    let premise = conjunction(builder, assumptions).map_err(|e| e.to_string())?;
    let skipped = builder.not(premise).map_err(|e| e.to_string())?;
    builder.or(skipped, goal).map_err(|e| e.to_string())
}

/// Elaborate a subgoal against the proven theorems and the transfer facts
/// available at its sampling points. Every returned leaf is mandatory.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_rule(
    rule: &Rule,
    builder: &mut FnBuilder,
    hardware: &LoweredModule,
    bindings: &Bindings,
    assumptions: &[BValue],
    goal: BValue,
    theorems: &BTreeMap<String, Theorem>,
    transfers: &BTreeMap<(String, String), BValue>,
) -> Result<Vec<RuleLeaf>, String> {
    let mut compiler = RuleCompiler {
        builder,
        hardware,
        bindings,
        theorems,
        transfers,
        leaves: Vec::new(),
    };
    compiler.prove(rule, &mut assumptions.to_vec(), goal, "goal")?;
    Ok(compiler.leaves)
}

/// Compiles a rule tree inside the same symbolic frame as its enclosing
/// subgoal.
struct RuleCompiler<'a> {
    builder: &'a mut FnBuilder,
    hardware: &'a LoweredModule,
    bindings: &'a Bindings,
    theorems: &'a BTreeMap<String, Theorem>,
    transfers: &'a BTreeMap<(String, String), BValue>,
    leaves: Vec<RuleLeaf>,
}

impl RuleCompiler<'_> {
    /// The first Have branch sees Γ; the continuation sees Γ and the proved
    /// fact.
    fn prove(
        &mut self,
        rule: &Rule,
        assumptions: &mut Vec<BValue>,
        goal: BValue,
        path: &str,
    ) -> Result<(), String> {
        match rule {
            Rule::Solve {} => self.leaf(assumptions, goal, path),
            Rule::Have { fact, proof, then } => {
                let a = predicate(fact, self.builder, self.hardware, self.bindings)
                    .map_err(|e| format!("{path}/Have fact: {e}"))?;
                self.prove(proof, assumptions, a, &format!("{path}/Have fact"))?;
                assumptions.push(a);
                self.prove(
                    then,
                    assumptions,
                    goal,
                    &format!("{path}/Have continuation"),
                )?;
                assumptions.pop();
                Ok(())
            }
            Rule::UseTheorem {
                theorem,
                arguments,
                premises,
            } => {
                let path = format!("{path}/UseTheorem '{theorem}'");
                let declaration = self
                    .theorems
                    .get(theorem)
                    .ok_or_else(|| format!("{path}: unknown theorem"))?;
                let actuals = self
                    .instantiate(declaration, arguments)
                    .map_err(|e| format!("{path}: {e}"))?;
                if let Some(proofs) = premises
                    && proofs.len() != declaration.premises.len()
                {
                    return Err(format!(
                        "{path}: expected {} premise proofs, got {}",
                        declaration.premises.len(),
                        proofs.len()
                    ));
                }
                // Prove each instantiated premise independently before using
                // this instance's conclusion. Siblings cannot assume it.
                for (i, premise) in declaration.premises.iter().enumerate() {
                    let premise_path = format!("{path}/premise {}", i + 1);
                    let value = predicate(premise, self.builder, self.hardware, &actuals)
                        .map_err(|e| format!("{premise_path}: {e}"))?;
                    let rule = premises.as_ref().map_or(&Rule::Solve {}, |rules| &rules[i]);
                    self.prove(rule, assumptions, value, &premise_path)?;
                }
                let conclusion = predicate(
                    &declaration.conclusion,
                    self.builder,
                    self.hardware,
                    &actuals,
                )
                .map_err(|e| format!("{path}/conclusion: {e}"))?;
                assumptions.push(conclusion);
                self.leaf(assumptions, goal, &format!("{path}/conclusion"))?;
                assumptions.pop();
                Ok(())
            }
            Rule::UseInvariant { transfer, sample } => {
                let sample = sample.name();
                let path = format!("{path}/UseInvariant '{transfer}' at {sample}");
                let key = (transfer.clone(), sample.to_owned());
                let fact = self
                    .transfers
                    .get(&key)
                    .ok_or_else(|| format!("{path}: transfer fact unavailable at this sample"))?;
                assumptions.push(*fact);
                self.leaf(assumptions, goal, &path)?;
                assumptions.pop();
                Ok(())
            }
        }
    }

    /// Substitute typed actuals from the caller into a fresh theorem scope.
    fn instantiate(
        &mut self,
        theorem: &Theorem,
        arguments: &BTreeMap<String, ProofExpr>,
    ) -> Result<Bindings, String> {
        for name in arguments.keys() {
            if !theorem.parameters.contains_key(name) {
                return Err(format!("unknown argument '{name}'"));
            }
        }
        let mut actuals = Bindings::new();
        for (name, ty) in &theorem.parameters {
            let actual = arguments
                .get(name)
                .ok_or_else(|| format!("missing argument '{name}'"))?;
            let value = actual.build(self.builder, self.hardware, self.bindings)?;
            let actual_ty = self.builder.get_type(value).map_err(|e| e.to_string())?;
            let formal_ty = parse_type(ty)?;
            if *actual_ty != formal_ty {
                return Err(format!(
                    "argument '{name}' expects {formal_ty}, got {actual_ty}"
                ));
            }
            actuals.insert(format!("param.{name}"), value);
        }
        Ok(actuals)
    }

    fn leaf(&mut self, assumptions: &[BValue], goal: BValue, path: &str) -> Result<(), String> {
        let predicate = implication(self.builder, assumptions, goal)?;
        self.leaves.push(RuleLeaf {
            label: path.to_owned(),
            predicate,
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::empty_package;
    use xlsynth_pir::IrValue;
    use xlsynth_pir::ir::Type;
    use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn_in_package};

    #[test]
    fn have_fact_is_available_only_in_the_continuation() {
        let hardware = crate::lower::lower_with_imports(
            &crate::check_module(&crate::ast::Module::default()).unwrap(),
            empty_package("cuts"),
            crate::ResetBehavior::default(),
            |_| {},
        )
        .unwrap();
        let mut builder = FnBuilder::new("cut");
        let a = builder.param("a", Type::Bits(1)).unwrap();
        let bindings = Bindings::from([("a".to_owned(), a)]);
        let have = Rule::Have {
            fact: ProofExpr::Ref {
                name: "a".to_owned(),
            },
            proof: Box::default(),
            then: Box::default(),
        };
        let leaves = compile_rule(
            &have,
            &mut builder,
            &hardware,
            &bindings,
            &[],
            a,
            &BTreeMap::new(),
            &BTreeMap::new(),
        )
        .unwrap();
        let tuple = builder
            .tuple(&leaves.iter().map(|leaf| leaf.predicate).collect::<Vec<_>>())
            .unwrap();
        let query = builder.build(tuple).unwrap();
        let FnEvalResult::Success(result) =
            eval_fn_in_package(&hardware.package, &query, &[IrValue::bool(false)])
        else {
            panic!("cut query did not evaluate");
        };
        assert_eq!(
            result.value,
            IrValue::make_tuple(&[IrValue::bool(false), IrValue::bool(true)])
        );
    }
}
