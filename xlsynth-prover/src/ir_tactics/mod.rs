// SPDX-License-Identifier: Apache-2.0

//! Turn a Boolean IR goal under explicit assumptions into named obligations.
//! Frontends resolve operands and justify context-specific facts. Each rule
//! scopes these facts to its own branch, and every generated leaf must pass.

mod theorem;

use std::collections::BTreeMap;

use xlsynth_pir::call_graph::package_with_reachable_callees;
use xlsynth_pir::ir::{NodePayload, Package, Type};
use xlsynth_pir::ir_builder::{BValue, BuilderError, FnBuilder};
use xlsynth_pir_opt::passes::dce::remove_dead_nodes_in_package;

use crate::prover::types::BoolPropertyResult;
pub use theorem::{CheckedTheorems, TheoremDefinition, check_proof_function};

/// A resolved rule tree. All operands belong to the enclosing goal's builder.
#[derive(Debug)]
pub enum Rule {
    Solve,
    Have {
        fact: BValue,
        proof: Box<Rule>,
        then: Box<Rule>,
    },
    UseTheorem {
        theorem: String,
        arguments: BTreeMap<String, BValue>,
        /// An omitted list uses Solve for every instantiated premise.
        premises: Option<Vec<Rule>>,
    },
    /// A terminal rule supplied by the trusted frontend.
    Context {
        label: String,
        steps: Vec<ContextStep>,
    },
}

/// Ordered prerequisites and facts for one frontend-specific rule. A frontend
/// must justify each Known fact under the inherited and preceding assumptions.
#[derive(Debug)]
pub enum ContextStep {
    /// Emit an obligation before making the predicate available to later steps.
    Require { label: String, predicate: BValue },
    /// A fact already established in this scope by the frontend.
    Known(BValue),
}

/// A Boolean implication that must hold for every valuation of the inputs.
struct RuleLeaf {
    label: String,
    predicate: BValue,
}

fn check_boolean(builder: &FnBuilder, value: BValue) -> Result<(), String> {
    let ty = builder.get_type(value).map_err(|e| e.to_string())?;
    if *ty != Type::Bits(1) {
        return Err(format!("proof predicate requires bits[1], got {ty}"));
    }
    Ok(())
}

/// Conjoin Boolean terms, treating an empty set of checks as true.
pub(crate) fn conjunction(
    builder: &mut FnBuilder,
    terms: &[BValue],
) -> Result<BValue, BuilderError> {
    match terms {
        [] => builder.literal(xlsynth_pir::IrValue::bool(true)),
        [one] => Ok(*one),
        many => builder
            .concat(many)
            .and_then(|bits| builder.and_reduce(bits)),
    }
}

/// Build the implication from a conjunction of Boolean assumptions to a goal.
pub fn implication(
    builder: &mut FnBuilder,
    assumptions: &[BValue],
    goal: BValue,
) -> Result<BValue, String> {
    check_boolean(builder, goal)?;
    for &value in assumptions {
        check_boolean(builder, value)?;
    }
    if assumptions.is_empty() {
        return Ok(goal);
    }
    let premise = conjunction(builder, assumptions).map_err(|e| e.to_string())?;
    let skipped = builder.not(premise).map_err(|e| e.to_string())?;
    builder.or(skipped, goal).map_err(|e| e.to_string())
}

/// Mandatory leaves of one symbolic frame. Projection and theorem
/// certification share the same immutable package and helper definitions.
pub struct Obligations<'s, 'p> {
    theorems: &'s CheckedTheorems<'p>,
    leaves: Vec<RuleLeaf>,
}

impl<'s, 'p> Obligations<'s, 'p> {
    pub fn new(theorems: &'s CheckedTheorems<'p>) -> Self {
        Self {
            theorems,
            leaves: Vec::new(),
        }
    }

    /// Add an independent check to the frame.
    pub fn require(&mut self, label: String, predicate: BValue) {
        self.leaves.push(RuleLeaf { label, predicate });
    }

    /// Append the complete set of obligations for one rule tree.
    pub fn prove(
        &mut self,
        label_prefix: &str,
        rule: &Rule,
        builder: &mut FnBuilder,
        assumptions: &[BValue],
        goal: BValue,
    ) -> Result<(), String> {
        let path = if label_prefix.is_empty() {
            "goal".to_owned()
        } else {
            format!("{label_prefix} goal")
        };
        let mut branch = Self::new(self.theorems);
        branch.prove_branch(builder, rule, &mut assumptions.to_vec(), goal, &path)?;
        self.leaves.extend(branch.leaves);
        Ok(())
    }

    /// Branches restore the caller's assumptions before visiting a sibling.
    fn prove_branch(
        &mut self,
        builder: &mut FnBuilder,
        rule: &Rule,
        assumptions: &mut Vec<BValue>,
        goal: BValue,
        path: &str,
    ) -> Result<(), String> {
        let inherited = assumptions.len();
        match rule {
            Rule::Solve => self.leaf(builder, assumptions, goal, path)?,
            Rule::Have { fact, proof, then } => {
                self.prove_branch(
                    builder,
                    proof,
                    assumptions,
                    *fact,
                    &format!("{path}/Have fact"),
                )?;
                assumptions.push(*fact);
                self.prove_branch(
                    builder,
                    then,
                    assumptions,
                    goal,
                    &format!("{path}/Have continuation"),
                )?;
            }
            Rule::UseTheorem {
                theorem,
                arguments,
                premises,
            } => {
                let path = format!("{path}/UseTheorem '{theorem}'");
                let (values, conclusion) = self
                    .theorems
                    .instantiate(builder, theorem, arguments)
                    .map_err(|e| format!("{path}: {e}"))?;
                if let Some(proofs) = premises
                    && proofs.len() != values.len()
                {
                    return Err(format!(
                        "{path}: expected {} premise proofs, got {}",
                        values.len(),
                        proofs.len()
                    ));
                }
                for (i, value) in values.into_iter().enumerate() {
                    let rule = premises.as_ref().map_or(&Rule::Solve, |rules| &rules[i]);
                    self.prove_branch(
                        builder,
                        rule,
                        assumptions,
                        value,
                        &format!("{path}/premise {}", i + 1),
                    )?;
                }
                assumptions.push(conclusion);
                self.leaf(builder, assumptions, goal, &format!("{path}/conclusion"))?;
            }
            Rule::Context { label, steps } => {
                let path = format!("{path}/{label}");
                for step in steps {
                    match step {
                        ContextStep::Require { label, predicate } => {
                            self.leaf(
                                builder,
                                assumptions,
                                *predicate,
                                &format!("{path}/{label}"),
                            )?;
                            assumptions.push(*predicate);
                        }
                        ContextStep::Known(fact) => assumptions.push(*fact),
                    }
                }
                self.leaf(builder, assumptions, goal, &path)?;
            }
        }
        assumptions.truncate(inherited);
        Ok(())
    }

    fn leaf(
        &mut self,
        builder: &mut FnBuilder,
        assumptions: &[BValue],
        goal: BValue,
        path: &str,
    ) -> Result<(), String> {
        let predicate =
            implication(builder, assumptions, goal).map_err(|e| format!("{path}: {e}"))?;
        self.require(path.to_owned(), predicate);
        Ok(())
    }

    /// Project each leaf lazily, preserving the shared frame's input order.
    pub fn queries(
        self,
        mut builder: FnBuilder,
    ) -> Result<impl IntoIterator<Item = Result<(String, Package), String>> + use<'p>, String> {
        let package = self.theorems.package();
        let leaves = self.leaves;
        if leaves.is_empty() {
            return Err("missing proof leaves".into());
        }
        let mut fields = Vec::with_capacity(leaves.len());
        for leaf in &leaves {
            check_boolean(&builder, leaf.predicate).map_err(|e| format!("{}: {e}", leaf.label))?;
            fields.push(leaf.predicate);
        }
        let tuple = builder.tuple(&fields).map_err(|e| e.to_string())?;
        let mut function = builder
            .build_in_package(tuple, package)
            .map_err(|e| e.to_string())?;
        let ret = function.ret_node_ref.ok_or("missing proof leaves")?;
        let NodePayload::Tuple(fields) = &function.get_node(ret).payload else {
            return Err("expected a tuple of proof leaves".into());
        };
        let fields = fields.clone();
        function.ret_ty = Type::Bits(1);
        Ok(leaves.into_iter().zip(fields).map(move |(leaf, field)| {
            function.ret_node_ref = Some(field);
            let projected = remove_dead_nodes_in_package(package, &function)?;
            Ok((
                leaf.label,
                package_with_reachable_callees(package, &projected)?,
            ))
        }))
    }
}

/// Require every query to close. A counterexample may only refute an
/// intermediate claim, so the original goal remains open. Return None on
/// success, the first open leaf's reason, or an execution error.
///
/// Pass the complete, unconsumed iterator to certify a goal. This function
/// cannot detect skipped leaves, and a continuation can rely on a fact
/// whose proof is a separate leaf.
pub fn discharge(
    label: &str,
    queries: impl IntoIterator<Item = Result<(String, Package), String>>,
    solve: &mut impl FnMut(&Package) -> BoolPropertyResult,
) -> Result<Option<String>, String> {
    let mut queries = queries.into_iter().peekable();
    if queries.peek().is_none() {
        return Err(format!("{label}: missing proof obligations"));
    }
    for query in queries {
        let (leaf, query) = query?;
        let reason = match solve(&query) {
            BoolPropertyResult::Proved => continue,
            BoolPropertyResult::Disproved { .. } => "obligation remains open".to_owned(),
            BoolPropertyResult::Inconclusive(reason) => reason,
            BoolPropertyResult::Error(error) | BoolPropertyResult::ToolchainDisproved(error) => {
                return Err(format!("{label} {leaf}: {error}"));
            }
        };
        return Ok(Some(format!("{label} {leaf}: {reason}")));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::IrValue;
    use xlsynth_pir::ir_eval::eval_fn_in_package_value;
    use xlsynth_pir::ir_parser::Parser;

    #[test]
    fn context_prerequisites_are_ordered_and_scoped_to_their_branch() {
        let package = Parser::new("package scopes").parse_package().unwrap();
        let theorems = CheckedTheorems::empty(&package);
        let mut builder = FnBuilder::new("scoped");
        let no = builder.literal(IrValue::bool(false)).unwrap();
        let yes = builder.literal(IrValue::bool(true)).unwrap();
        let rule = Rule::Have {
            fact: yes,
            proof: Box::new(Rule::Context {
                label: "local".into(),
                steps: vec![
                    ContextStep::Require {
                        label: "first".into(),
                        predicate: no,
                    },
                    ContextStep::Require {
                        label: "second".into(),
                        predicate: no,
                    },
                    ContextStep::Known(no),
                ],
            }),
            then: Box::new(Rule::Solve),
        };
        let mut obligations = Obligations::new(&theorems);
        obligations.prove("", &rule, &mut builder, &[], no).unwrap();
        let results: Vec<_> = obligations
            .queries(builder)
            .unwrap()
            .into_iter()
            .map(|query| {
                let (label, query) = query.unwrap();
                let result = eval_fn_in_package_value(&query, query.get_top_fn().unwrap(), &[]);
                (label, result)
            })
            .collect();
        // Only the second requirement can assume the first. The sibling
        // inherits the true Have fact, so its false goal must remain open.
        assert_eq!(
            results,
            [
                ("goal/Have fact/local/first".into(), IrValue::bool(false)),
                ("goal/Have fact/local/second".into(), IrValue::bool(true)),
                ("goal/Have fact/local".into(), IrValue::bool(true)),
                ("goal/Have continuation".into(), IrValue::bool(false)),
            ]
        );
    }

    #[test]
    fn have_fact_is_available_only_in_the_continuation() {
        let package = Parser::new("package cuts").parse_package().unwrap();
        let theorems = CheckedTheorems::empty(&package);
        let mut builder = FnBuilder::new("cut");
        let a = builder.param("a", Type::Bits(1)).unwrap();
        let have = Rule::Have {
            fact: a,
            proof: Box::new(Rule::Solve),
            then: Box::new(Rule::Solve),
        };
        let mut obligations = Obligations::new(&theorems);
        obligations.prove("", &have, &mut builder, &[], a).unwrap();
        let results: Vec<_> = obligations
            .queries(builder)
            .unwrap()
            .into_iter()
            .map(|query| {
                let (label, query) = query.unwrap();
                let result = eval_fn_in_package_value(
                    &query,
                    query.get_top_fn().unwrap(),
                    &[IrValue::bool(false)],
                );
                (label, result)
            })
            .collect();
        assert_eq!(
            results,
            [
                ("goal/Have fact".to_owned(), IrValue::bool(false)),
                ("goal/Have continuation".to_owned(), IrValue::bool(true)),
            ]
        );
    }
}
