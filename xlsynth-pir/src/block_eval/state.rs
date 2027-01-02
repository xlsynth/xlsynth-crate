// SPDX-License-Identifier: Apache-2.0

//! Ordered interface values shared by interpreted and compiled blocks.

use std::fmt;

use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;

use super::BlockEvalError;
use crate::IrValue;
use crate::ir::{Block, NodeRef, Type};
use crate::ir_value_utils::zero_ir_value_for_type;
use crate::random_inputs::generate_uniform_value_with_rng;

/// A data port or qualified register in the evaluator's ordered interface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockEvalField {
    pub name: String,
    pub ty: Type,
}

/// Selects the value of every register before the first clock edge.
#[derive(Debug, Clone)]
pub enum RegisterInit {
    AllZeros,
    /// Generate uniformly random bits in register layout order.
    Random {
        seed: u64,
    },
    /// Provide one exactly typed value per entry in
    /// `BlockEvaluator::registers`.
    Supplied(Vec<IrValue>),
}

/// A snapshot in logical register order. Clone to fork a run. A snapshot
/// can be used across backends with the same layout. Callers must preserve
/// register order, including among registers of the same type.
#[derive(Debug, Clone)]
pub struct BlockState {
    pub(super) values: Vec<IrValue>,
}

impl BlockState {
    /// Initialize registers independently of their hardware reset values.
    pub fn new(registers: &[BlockEvalField], init: RegisterInit) -> Result<Self, BlockEvalError> {
        let values = match init {
            RegisterInit::AllZeros => registers
                .iter()
                .map(|r| zero_ir_value_for_type(&r.ty))
                .collect(),
            RegisterInit::Random { seed } => {
                let mut rng = Pcg64Mcg::seed_from_u64(seed);
                registers
                    .iter()
                    .map(|r| generate_uniform_value_with_rng(&mut rng, &r.ty))
                    .collect()
            }
            RegisterInit::Supplied(values) => {
                validate_values(BlockValueKind::Register, registers, &values)?;
                values
            }
        };
        Ok(Self { values })
    }

    /// Check register count, widths and exact aggregate shape before use.
    pub fn validate(&self, registers: &[BlockEvalField]) -> Result<(), BlockEvalError> {
        validate_values(BlockValueKind::Register, registers, &self.values)
    }

    /// Values in the evaluator's register order, suitable for checkpointing.
    pub fn values(&self) -> &[IrValue] {
        &self.values
    }
}

/// Identifies the ordered values supplied at the public API boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockValueKind {
    Input,
    Register,
}

impl fmt::Display for BlockValueKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Input => "input",
            Self::Register => "register",
        })
    }
}

/// Check both arity and exact structural type at the public boundary.
pub fn validate_values(
    kind: BlockValueKind,
    fields: &[BlockEvalField],
    values: &[IrValue],
) -> Result<(), BlockEvalError> {
    if fields.len() != values.len() {
        return Err(BlockEvalError::ValueCount {
            kind,
            expected: fields.len(),
            actual: values.len(),
        });
    }
    for (field, value) in fields.iter().zip(values) {
        field.validate(kind, value)?;
    }
    Ok(())
}

impl BlockEvalField {
    /// Name and data type of a block input or output in its declared interface.
    pub fn port(block: &Block, port: NodeRef) -> Self {
        Self {
            name: block.port_name(port).to_owned(),
            ty: block.port_type(port).clone(),
        }
    }

    /// Validate one port or register without allocating its type on
    /// success.
    pub fn validate(&self, kind: BlockValueKind, value: &IrValue) -> Result<(), BlockEvalError> {
        if value_matches_type(value, &self.ty) {
            Ok(())
        } else {
            Err(BlockEvalError::ValueType {
                kind,
                name: self.name.clone(),
                expected: self.ty.clone(),
                actual: value.type_(),
            })
        }
    }
}

/// Compare the structural type without allocating a temporary type tree.
fn value_matches_type(value: &IrValue, ty: &Type) -> bool {
    match (value, ty) {
        (IrValue::Bits(bits), Type::Bits(width)) => bits.get_bit_count() == *width,
        (IrValue::Tuple(values), Type::Tuple(fields)) => {
            values.len() == fields.len()
                && values
                    .iter()
                    .zip(fields)
                    .all(|(v, ty)| value_matches_type(v, ty))
        }
        (IrValue::Array(values), Type::Array(array)) => {
            // IrArray enforces this element type at construction, including for
            // empty arrays.
            values.elements().len() == array.element_count
                && values.element_type() == array.element_type.as_ref()
        }
        (IrValue::Token, Type::Token) => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_checks_element_type_even_in_nested_empty_arrays() {
        let expected = Type::Tuple(vec![Box::new(Type::new_array(Type::Bits(65), 0))]);
        let field = BlockEvalField {
            name: "a".to_owned(),
            ty: expected.clone(),
        };
        let value = IrValue::make_tuple(&[IrValue::make_array_typed(Type::Bits(65), &[]).unwrap()]);
        field.validate(BlockValueKind::Input, &value).unwrap();
        let invalid =
            IrValue::make_tuple(&[IrValue::make_array_typed(Type::Bits(64), &[]).unwrap()]);
        let error = field.validate(BlockValueKind::Input, &invalid).unwrap_err();
        assert!(
            matches!(error, BlockEvalError::ValueType { kind: BlockValueKind::Input, name, expected: e, actual }
            if name == "a" && e == expected && actual == invalid.type_())
        );
    }
}
