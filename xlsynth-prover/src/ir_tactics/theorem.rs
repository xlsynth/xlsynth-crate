// SPDX-License-Identifier: Apache-2.0

//! Prove and instantiate universal implications in one immutable IR package.
//! Each application calls the predicate function used by the universal proof.

use std::collections::{BTreeMap, BTreeSet};

use xlsynth_pir::ir::{Binop, Fn, NodePayload, Package, Type};
use xlsynth_pir::ir_builder::{BValue, FnBuilder, InvokeSignature};
use xlsynth_pir::ir_inline::{
    package_with_reachable_callees, reachable_functions_in_dependency_order,
};

use super::{discharge, implication};
use crate::prover::types::BoolPropertyResult;

/// A predicate function returning a tuple of premise bits followed by one
/// conclusion bit. Parameter labels correspond to the function's input order.
pub struct TheoremDefinition {
    pub function: String,
    pub parameters: Vec<String>,
}

/// Theorems proved against the same immutable set of IR function definitions.
pub struct CheckedTheorems<'p> {
    package: &'p Package,
    definitions: BTreeMap<String, PredicateFunction<'p>>,
}

/// A checked signature shared by the universal query and its substitutions.
struct PredicateFunction<'p> {
    signature: InvokeSignature,
    parameters: Vec<(String, &'p Type)>,
    premise_count: usize,
}

/// Require one function in a proof expression to be pure and total. Callers
/// apply this to every reachable function, with `name` identifying the root.
pub fn check_proof_function(function: &Fn, name: &str) -> Result<(), String> {
    if function.ffi_proto().is_some() {
        return Err(format!(
            "proof function '{name}' reaches a foreign implementation in '{}'",
            function.name
        ));
    }
    for node in &function.nodes {
        if matches!(
            node.payload,
            NodePayload::Assert { .. }
                | NodePayload::Trace { .. }
                | NodePayload::Cover { .. }
                | NodePayload::Binop(Binop::Smulp | Binop::Umulp, ..)
                | NodePayload::ArrayIndex {
                    assumed_in_bounds: true,
                    ..
                }
                | NodePayload::ArrayUpdate {
                    assumed_in_bounds: true,
                    ..
                }
        ) {
            return Err(format!(
                "proof function '{name}' reaches {} in '{}'; proof helpers must be pure and total",
                node.payload.get_operator(),
                function.name
            ));
        }
        if node.ty.contains_token() {
            return Err(format!(
                "proof operands must be data values, got {}",
                node.ty
            ));
        }
    }
    Ok(())
}

impl<'p> PredicateFunction<'p> {
    fn resolve(package: &'p Package, definition: TheoremDefinition) -> Result<Self, String> {
        let function = package
            .get_fn(&definition.function)
            .ok_or_else(|| format!("missing predicate function '{}'", definition.function))?;
        let signature = InvokeSignature::from_function(function).map_err(|e| e.to_string())?;
        if definition.parameters.len() != function.params.len() {
            return Err(format!(
                "expected {} parameter labels, got {}",
                function.params.len(),
                definition.parameters.len()
            ));
        }
        let mut seen = BTreeSet::new();
        for label in &definition.parameters {
            if !seen.insert(label) {
                return Err(format!("duplicate parameter '{label}'"));
            }
        }
        let Type::Tuple(fields) = &function.ret_ty else {
            return Err("expected a tuple of Boolean premises and a conclusion".into());
        };
        if fields.is_empty() || fields.iter().any(|ty| **ty != Type::Bits(1)) {
            return Err("expected a tuple of Boolean premises and a conclusion".into());
        }
        for callee in reachable_functions_in_dependency_order(package, &[&function.name])? {
            check_proof_function(callee, &function.name)?;
        }
        let parameters = definition
            .parameters
            .into_iter()
            .zip(function.param_nodes().map(|param| &param.ty))
            .collect();
        Ok(Self {
            signature,
            parameters,
            premise_count: fields.len() - 1,
        })
    }

    /// Evaluate the same predicate tuple on fresh formals or typed actuals.
    fn invoke(
        &self,
        builder: &mut FnBuilder,
        args: &[BValue],
    ) -> Result<(Vec<BValue>, BValue), String> {
        let predicates = builder
            .invoke_with_signature(&self.signature, args)
            .map_err(|e| e.to_string())?;
        let premises = (0..self.premise_count)
            .map(|i| {
                builder
                    .tuple_index(predicates, i)
                    .map_err(|e| e.to_string())
            })
            .collect::<Result<_, _>>()?;
        let conclusion = builder
            .tuple_index(predicates, self.premise_count)
            .map_err(|e| e.to_string())?;
        Ok((premises, conclusion))
    }

    /// Universal proof under the predicate's own premises, with fresh inputs.
    fn query(&self, package: &Package) -> Result<Package, String> {
        let mut entry = "prove_theorem".to_owned();
        while package.get_fn(&entry).is_some() || package.get_block(&entry).is_some() {
            entry.push('_');
        }
        let mut builder = FnBuilder::new(&entry);
        let mut args = Vec::with_capacity(self.parameters.len());
        for (i, (_, ty)) in self.parameters.iter().enumerate() {
            args.push(
                builder
                    .param(&format!("arg_{i}"), (*ty).clone())
                    .map_err(|e| e.to_string())?,
            );
        }
        let (premises, conclusion) = self.invoke(&mut builder, &args)?;
        let goal = implication(&mut builder, &premises, conclusion)?;
        let function = builder
            .build_in_package(goal, package)
            .map_err(|e| e.to_string())?;
        package_with_reachable_callees(package, &function)
    }
}

impl<'p> CheckedTheorems<'p> {
    pub fn empty(package: &'p Package) -> Self {
        Self {
            package,
            definitions: BTreeMap::new(),
        }
    }

    pub fn package(&self) -> &'p Package {
        self.package
    }

    /// Register a theorem only when the solver proves the universal query.
    /// An open obligation returns its diagnostic and leaves the registry alone.
    pub fn check(
        &mut self,
        name: &str,
        definition: TheoremDefinition,
        solve: &mut impl FnMut(&Package) -> BoolPropertyResult,
    ) -> Result<Option<String>, String> {
        if self.definitions.contains_key(name) {
            return Err(format!("theorem '{name}' already proved"));
        }
        let predicate = PredicateFunction::resolve(self.package, definition)
            .map_err(|e| format!("theorem '{name}': {e}"))?;
        let query = predicate
            .query(self.package)
            .map_err(|e| format!("theorem '{name}': {e}"))?;
        let open = discharge(
            "theorem",
            std::iter::once(Ok((name.to_owned(), query))),
            solve,
        )?;
        if open.is_none() {
            self.definitions.insert(name.to_owned(), predicate);
        }
        Ok(open)
    }

    /// Substitute actuals in the declared order. The rule compiler must prove
    /// each returned premise under the caller's assumptions.
    pub(super) fn instantiate(
        &self,
        builder: &mut FnBuilder,
        name: &str,
        actuals: &BTreeMap<String, BValue>,
    ) -> Result<(Vec<BValue>, BValue), String> {
        let predicate = self.definitions.get(name).ok_or("unknown theorem")?;
        let mut args = Vec::with_capacity(predicate.parameters.len());
        for (label, ty) in &predicate.parameters {
            let &value = actuals
                .get(label)
                .ok_or_else(|| format!("missing argument '{label}'"))?;
            let actual = builder.get_type(value).map_err(|e| e.to_string())?;
            if actual != *ty {
                return Err(format!("argument '{label}' expects {ty}, got {actual}"));
            }
            args.push(value);
        }
        if actuals.len() != args.len() {
            let labels: BTreeSet<_> = predicate
                .parameters
                .iter()
                .map(|(label, _)| label)
                .collect();
            if let Some(unknown) = actuals.keys().find(|label| !labels.contains(label)) {
                return Err(format!("unknown argument '{unknown}'"));
            }
        }
        predicate.invoke(builder, &args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::IrValue;
    use xlsynth_pir::ir_eval::eval_fn_in_package_value;
    use xlsynth_pir::ir_parser::Parser;

    #[test]
    fn only_proved_definitions_can_be_instantiated_and_parameter_order_is_preserved() {
        let package = Parser::new(
            r#"package booleans
fn implies_or(x: bits[1] id=1, y: bits[1] id=2) -> (bits[1], bits[1]) {
  either: bits[1] = or(x, y, id=3)
  ret pair: (bits[1], bits[1]) = tuple(x, either, id=4)
}"#,
        )
        .parse_and_validate_package()
        .unwrap();
        let definition = || TheoremDefinition {
            function: "implies_or".into(),
            parameters: vec!["z".into(), "a".into()],
        };
        let mut checked = CheckedTheorems::empty(&package);
        let mut builder = FnBuilder::new("apply");
        let no = builder.literal(IrValue::bool(false)).unwrap();
        let yes = builder.literal(IrValue::bool(true)).unwrap();
        let actuals = BTreeMap::from([("a".into(), yes), ("z".into(), no)]);
        assert_eq!(
            checked
                .check("either", definition(), &mut |_| {
                    BoolPropertyResult::Inconclusive("timeout".into())
                })
                .unwrap(),
            Some("theorem either: timeout".into())
        );
        assert_eq!(
            checked
                .instantiate(&mut builder, "either", &actuals)
                .unwrap_err(),
            "unknown theorem"
        );

        let open = checked
            .check("either", definition(), &mut |query| {
                for x in [false, true] {
                    for y in [false, true] {
                        let args = [IrValue::bool(x), IrValue::bool(y)];
                        assert_eq!(
                            eval_fn_in_package_value(query, query.get_top_fn().unwrap(), &args),
                            IrValue::bool(true)
                        );
                    }
                }
                BoolPropertyResult::Proved
            })
            .unwrap();
        assert_eq!(open, None);
        let (premises, conclusion) = checked
            .instantiate(&mut builder, "either", &actuals)
            .unwrap();
        let result = builder.tuple(&[premises[0], conclusion]).unwrap();
        let application = builder.build_in_package(result, checked.package()).unwrap();
        assert_eq!(
            eval_fn_in_package_value(checked.package(), &application, &[]),
            IrValue::make_tuple(&[IrValue::bool(false), IrValue::bool(true)])
        );
    }
}
