// SPDX-License-Identifier: Apache-2.0

//! Typed, combinational XLS IR expressions shared by proof rules and transfers.

use std::collections::BTreeMap;

use serde::Deserialize;
use xlsynth_pir::IrValue;
use xlsynth_pir::call_graph::reachable_functions_in_dependency_order;
use xlsynth_pir::ir::{Package, Type};
use xlsynth_pir::ir_builder::{BValue, FnBuilder};
use xlsynth_pir::ir_parser::Parser;

/// Provides the linked design and resource limits for lowering a proof.
pub trait ProofEnvironment {
    /// The package containing the design and its proof helpers.
    fn package(&self) -> &Package;

    /// Resolve a source name or alias to a function in `self.package()`.
    fn resolve_function(&self, name: &str) -> Option<&xlsynth_pir::ir::Fn>;

    /// Maximum nesting depth when parsing proof types and literals.
    fn max_depth(&self) -> usize;

    /// Maximum length in bytes of type and literal text and in bits of data.
    fn max_size(&self) -> usize;

    /// Bound the storage needed for a value, including aggregate overhead.
    fn check_materialization(&self, ty: &Type) -> Result<(), String>;
}

/// Names visible in a particular proof, sample, or theorem substitution.
pub type Bindings = BTreeMap<String, BValue>;

/// A typed proof operand resolves a name, constructs a literal, or invokes
/// a pure IR function using explicitly supplied operands.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(untagged, deny_unknown_fields)]
pub enum ProofExpr {
    Ref {
        #[serde(rename = "ref")]
        name: String,
    },
    Literal {
        literal: String,
    },
    Call {
        call: String,
        args: Vec<ProofExpr>,
    },
}

impl ProofExpr {
    /// Lower the expression under exactly the caller's in-scope bindings.
    pub(crate) fn build(
        &self,
        builder: &mut FnBuilder,
        hardware: &dyn ProofEnvironment,
        bindings: &Bindings,
    ) -> Result<BValue, String> {
        match self {
            Self::Ref { name } => {
                let value = bindings
                    .get(name)
                    .copied()
                    .ok_or_else(|| format!("unknown proof reference '{name}'"))?;
                check_data_type(
                    builder.get_type(value).map_err(|e| e.to_string())?,
                    hardware,
                )?;
                Ok(value)
            }
            Self::Literal { literal } => {
                check_text_size(literal, hardware.max_size())?;
                let value = IrValue::parse_typed_with_limits(
                    literal,
                    None,
                    hardware.max_depth(),
                    hardware.max_size(),
                )
                .map_err(|e| format!("invalid proof literal: {e}"))?;
                check_data_type(&value.type_(), hardware)?;
                builder.literal(value).map_err(|e| e.to_string())
            }
            Self::Call { call, args } => {
                let callee = hardware
                    .resolve_function(call)
                    .ok_or_else(|| format!("unknown proof function '{call}'"))?;
                check_helper(hardware, &callee.name, call)?;
                let args = args
                    .iter()
                    .map(|arg| arg.build(builder, hardware, bindings))
                    .collect::<Result<Vec<_>, _>>()?;
                builder.invoke(callee, &args).map_err(|e| e.to_string())
            }
        }
    }
}

/// Produce a Boolean solver predicate, checking the expression's result type.
pub(crate) fn predicate(
    expr: &ProofExpr,
    builder: &mut FnBuilder,
    hardware: &dyn ProofEnvironment,
    bindings: &Bindings,
) -> Result<BValue, String> {
    let value = expr.build(builder, hardware, bindings)?;
    let ty = builder.get_type(value).map_err(|e| e.to_string())?;
    if *ty != Type::Bits(1) {
        return Err(format!("proof predicate requires bits[1], got {ty}"));
    }
    Ok(value)
}

/// Parse a complete concrete XLS IR type used for universal or history values.
pub(crate) fn parse_type(text: &str, hardware: &dyn ProofEnvironment) -> Result<Type, String> {
    check_text_size(text, hardware.max_size())?;
    let ty = Parser::parse_complete_type(text, hardware.max_depth()).map_err(|e| e.to_string())?;
    check_data_type(&ty, hardware)?;
    Ok(ty)
}

fn check_text_size(text: &str, limit: usize) -> Result<(), String> {
    if text.len() > limit {
        return Err(format!("proof type or literal exceeds {limit} bytes"));
    }
    Ok(())
}

fn check_data_type(ty: &Type, hardware: &dyn ProofEnvironment) -> Result<(), String> {
    if ty.contains_token() {
        return Err(format!("proof operands must be data values, got {ty}"));
    }
    hardware.check_materialization(ty)?;
    let limit = hardware.max_size();
    if ty.checked_bit_count().is_none_or(|bits| bits > limit) {
        return Err(format!("proof type {ty} exceeds the limit of {limit} bits"));
    }
    Ok(())
}

/// A helper denotes a total, deterministic value for every allowed operand.
/// Validate all of its reachable callees before using it in an assumption.
fn check_helper(hardware: &dyn ProofEnvironment, ir_name: &str, name: &str) -> Result<(), String> {
    for function in reachable_functions_in_dependency_order(hardware.package(), &[ir_name])? {
        crate::ir_tactics::check_proof_function(function, name)?;
        for node in &function.nodes {
            check_data_type(&node.ty, hardware)
                .map_err(|e| format!("proof function '{}': {e}", function.name))?;
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use xlsynth_pir::ir_parser::parse_xls_ir_package;

    /// Exercises proof checks with a small linked package and local limits.
    pub struct TestEnvironment(pub Package);

    impl ProofEnvironment for TestEnvironment {
        fn package(&self) -> &Package {
            &self.0
        }

        fn resolve_function(&self, name: &str) -> Option<&xlsynth_pir::ir::Fn> {
            self.0.get_fn(name)
        }

        fn max_depth(&self) -> usize {
            8
        }

        fn max_size(&self) -> usize {
            1024
        }

        fn check_materialization(&self, ty: &Type) -> Result<(), String> {
            if matches!(ty, Type::Array(array) if array.element_count > self.max_size()) {
                return Err("too many array elements".to_owned());
            }
            Ok(())
        }
    }

    #[test]
    fn proof_operands_check_the_complete_type_and_bound_literal_allocation() {
        let hardware = TestEnvironment(Parser::new("package test").parse_package().unwrap());
        assert_eq!(
            parse_type("(bits[129], bits[4][3])", &hardware)
                .unwrap()
                .to_string(),
            "(bits[129], bits[4][3])"
        );
        for invalid in [
            "bits[8] trailing",
            "(token, bits[1])",
            "bits[1048576][1048576]",
            "bits[1025]",
        ] {
            assert!(parse_type(invalid, &hardware).is_err(), "{invalid}");
        }
        assert_eq!(
            parse_type("()[1025]", &hardware).unwrap_err(),
            "too many array elements"
        );
        let deep = format!("bits[1]{}", "[1]".repeat(hardware.max_depth() + 1));
        assert!(parse_type(&deep, &hardware).is_err());
        let literal = ProofExpr::Literal {
            literal: "(bits[1]:1, bits[999999999999]:0)".to_owned(),
        };
        let mut builder = FnBuilder::new("proof");
        let error = literal
            .build(&mut builder, &hardware, &Bindings::new())
            .unwrap_err();
        assert_eq!(
            error,
            "invalid proof literal: typed value exceeds the bit storage limit"
        );
    }

    #[test]
    fn proof_functions_check_partial_operations_in_reachable_callees() {
        let package = parse_xls_ir_package(
            r#"package predicates
fn inner(a: bits[1][1] id=1, i: bits[1] id=2) -> bits[1] {
  ret read: bits[1] = array_index(a, indices=[i], assumed_in_bounds=true, id=3)
}
fn outer(a: bits[1][1] id=4, i: bits[1] id=5) -> bits[1] {
  ret result: bits[1] = invoke(a, i, to_apply=inner, id=6)
}
fn pure(i: bits[1] id=7) -> bits[1] {
  ret result: bits[1] = not(i, id=8)
}"#,
        )
        .unwrap();
        let hardware = TestEnvironment(package);
        check_helper(&hardware, "pure", "pure").unwrap();
        assert_eq!(
            check_helper(&hardware, "outer", "outer").unwrap_err(),
            "proof function 'outer' reaches array_index in 'inner'; proof helpers must be pure and total"
        );
    }
}
