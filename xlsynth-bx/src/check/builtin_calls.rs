// SPDX-License-Identifier: Apache-2.0

//! Typecheck builtin calls with inferred value parameters.

use super::scope::sequence;
use super::{
    BodyChecker, CheckedStmtKind, K, MAX_ELABORATION_DEPTH, TypedExpr, bits, minimum_type,
};
use crate::ast::{Expr, SourcePosition, Type};
use crate::builtin::BuiltinOp;
use xlsynth_pir::IrValue;

/// Internal spelling keeps a builtin in a BX library from binding to a
/// declaration with the same name in its importer.
pub(crate) const BUILTIN_PREFIX: &str = "$builtin$";

/// Builtins whose unsigned result width is determined by their operand width.
#[derive(Clone, Copy)]
pub(super) enum BuiltinWidth {
    Encode,
    OneHot,
}

impl BuiltinWidth {
    pub(super) fn result_width(self, input: usize) -> Result<usize, String> {
        match self {
            Self::Encode => Ok((usize::BITS - input.saturating_sub(1).leading_zeros()) as usize),
            Self::OneHot => input
                .checked_add(1)
                .ok_or_else(|| "'one_hot' width overflow".into()),
        }
    }
}

/// An imported BX library qualifies builtins before linking its body.
pub(super) fn is_fail(name: &str) -> bool {
    name.strip_prefix(BUILTIN_PREFIX).unwrap_or(name) == "fail!"
}

/// Recognize a builtin that can be called without explicit type arguments.
pub(crate) fn is_call_builtin(name: &str) -> bool {
    matches!(
        name,
        "rev"
            | "clz"
            | "ctz"
            | "and_reduce"
            | "or_reduce"
            | "xor_reduce"
            | "encode"
            | "one_hot"
            | "one_hot_sel"
            | "priority_sel"
            | "fail!"
            | "gate!"
            | "bit_slice_update"
            | "signex"
            | "umulp"
            | "smulp"
            | "ceillog2"
            | "configured_value_or"
            | "array_rev"
            | "array_size"
            | "array_slice"
            | "zip"
            | "update"
            | "zero!"
    )
}

impl BodyChecker<'_, '_> {
    /// Keep a value erased by a builtin available for DSLX assertion evaluation
    /// through a later let or helper call.
    pub(super) fn builtin_with_assert_operand(
        &self,
        ty: Type,
        kind: K,
        operand: TypedExpr,
    ) -> (Type, K) {
        if !self.preserve_assert_inputs || matches!(operand.kind, K::Literal(_)) {
            return (ty, kind);
        }
        let result = sequence(vec![operand], TypedExpr { ty, kind });
        (result.ty, result.kind)
    }

    /// An independent parametric needs a type from its argument.
    pub(super) fn builtin_operand(&mut self, name: &str, arg: &Expr) -> Result<TypedExpr, String> {
        if minimum_type(arg)?.is_some() {
            return Err(format!("cannot infer the type of an argument to '{name}'"));
        }
        self.expr(arg, None)
    }

    /// Resolve the builtin's type from its operands or the expected result.
    pub(super) fn builtin_call(
        &mut self,
        name: &str,
        args: &[Expr],
        expected: Option<&Type>,
        site: Option<SourcePosition>,
    ) -> Result<(Type, K), String> {
        let arity = match name {
            "array_rev" | "array_size" | "array_slice" | "zip" => {
                return self.array_builtin(name, args);
            }
            "update" => return self.builtin_array_update(args),
            "zero!" => 0,
            "one_hot"
            | "one_hot_sel"
            | "fail!"
            | "gate!"
            | "signex"
            | "umulp"
            | "smulp"
            | "configured_value_or" => 2,
            "priority_sel" | "bit_slice_update" => 3,
            _ => 1,
        };
        if args.len() != arity {
            return Err(format!(
                "'{name}' expects {arity} arguments, got {}",
                args.len()
            ));
        }
        let (ty, op, operands) = match name {
            "zero!" => {
                let ty = expected.ok_or("cannot infer the result type of 'zero!()'; provide a type annotation or use zero!<T>()")?;
                return Ok((ty.clone(), self.intrinsic_zero(ty)?));
            }
            "ceillog2" => {
                return self.without_runtime_assertions(|checker| checker.ceillog2(&args[0]));
            }
            "configured_value_or" => {
                return self.without_runtime_assertions(|checker| {
                    checker.configured_value_or(&args[0], &args[1])
                });
            }
            "fail!" => {
                let Expr::ByteString(bytes) = &args[0] else {
                    return Err("fail! requires a string literal label".into());
                };
                let label = std::str::from_utf8(bytes).map_err(|_| "invalid fail! label")?;
                let position = site.ok_or("missing call site for fail!")?;
                // Bind the fallback once before the check. Even a literal
                // fallback must not make a reference to fail! constexpr.
                let value = self.builtin_operand(name, &args[1])?;
                let ty = value.ty.clone();
                let name = format!("$fallback_{}", self.statements.len());
                self.push_statement(CheckedStmtKind::Let {
                    name: name.clone(),
                    value,
                });
                self.check_runtime_assertion(position, &Expr::Bool(false), None, Some(label))?;
                return Ok((ty, K::Name(name)));
            }
            "gate!" => {
                let condition = self.dslx_argument(&args[0], &Type::Bool)?;
                let value = self.builtin_operand(name, &args[1])?;
                (value.ty.clone(), BuiltinOp::Gate, vec![condition, value])
            }
            "one_hot_sel" | "priority_sel" => return self.builtin_selector(name, args),
            "signex" => {
                let value = self.builtin_operand(name, &args[0])?;
                require_bits(name, &value.ty, None)?;
                let witness = self.builtin_operand(name, &args[1])?;
                let width = require_bits(name, &witness.ty, None)?;
                self.structs.validate_type(&witness.ty)?;
                return Ok(self.builtin_with_assert_operand(
                    witness.ty.clone(),
                    K::Builtin {
                        op: BuiltinOp::Signex { width },
                        args: vec![value],
                    },
                    witness,
                ));
            }
            "umulp" | "smulp" => {
                let signed = name == "smulp";
                let (left, right) = if minimum_type(&args[0])?.is_some() {
                    let right = self.builtin_operand(name, &args[1])?;
                    let left = self.dslx_argument(&args[0], &right.ty)?;
                    (left, right)
                } else {
                    let left = self.builtin_operand(name, &args[0])?;
                    let right = self.dslx_argument(&args[1], &left.ty)?;
                    (left, right)
                };
                let width = require_bits(name, &left.ty, Some(signed))?;
                let op = if signed {
                    BuiltinOp::Smulp { width }
                } else {
                    BuiltinOp::Umulp { width }
                };
                let unsigned = Type::unsigned(width);
                (
                    Type::Tuple(vec![unsigned.clone(), unsigned]),
                    op,
                    vec![left, right],
                )
            }
            "bit_slice_update" => {
                let operands = args
                    .iter()
                    .map(|arg| {
                        let value = self.builtin_operand(name, arg)?;
                        require_bits(name, &value.ty, Some(false))?;
                        Ok(value)
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                (operands[0].ty.clone(), BuiltinOp::BitSliceUpdate, operands)
            }
            _ => {
                let value = self.builtin_operand(name, &args[0])?;
                let width = require_bits(name, &value.ty, Some(false))?;
                let (ty, op) = match name {
                    "rev" => (value.ty.clone(), BuiltinOp::Rev),
                    "clz" => (value.ty.clone(), BuiltinOp::Clz),
                    "ctz" => (value.ty.clone(), BuiltinOp::Ctz),
                    "and_reduce" => (Type::Bool, BuiltinOp::AndReduce),
                    "or_reduce" => (Type::Bool, BuiltinOp::OrReduce),
                    "xor_reduce" => (Type::Bool, BuiltinOp::XorReduce),
                    "encode" => {
                        let width = BuiltinWidth::Encode.result_width(width)?;
                        (Type::unsigned(width), BuiltinOp::Encode)
                    }
                    "one_hot" => {
                        let (priority, operand) = self
                            .constexpr_value_and_operand(
                                &args[1],
                                &Type::Bool,
                                self.preserve_assert_inputs,
                                "priority operand",
                            )
                            .map_err(|e| format!("'one_hot' priority: {e}"))?;
                        let lsb_priority = priority == IrValue::bool(true);
                        let width = BuiltinWidth::OneHot.result_width(width)?;
                        let ty = Type::unsigned(width);
                        self.structs.validate_type(&ty)?;
                        let kind = K::Builtin {
                            op: BuiltinOp::OneHot { lsb_priority },
                            args: vec![value],
                        };
                        return Ok(self.builtin_with_assert_operand(ty, kind, operand));
                    }
                    _ => return Err(format!("unknown builtin '{name}'")),
                };
                (ty, op, vec![value])
            }
        };
        self.structs.validate_type(&ty)?;
        Ok((ty, K::Builtin { op, args: operands }))
    }

    /// Selectors consume an unsigned mask and a same-length array of bit
    /// values. Priority selection also takes a default of the element type.
    fn builtin_selector(&mut self, name: &str, args: &[Expr]) -> Result<(Type, K), String> {
        let cases = self.builtin_operand(name, &args[1])?;
        let Type::Array { element, size } = &cases.ty else {
            return Err(format!(
                "'{name}' requires an array of cases, got {}",
                cases.ty
            ));
        };
        require_bits(name, element, None)?;
        super::validate_bit_width(*size)?;
        let selector_type = Type::unsigned(*size);
        let selector = self
            .dslx_argument(&args[0], &selector_type)
            .map_err(|e| format!("'{name}' selector: {e}"))?;
        let work = size.saturating_mul(2).saturating_add(1);
        self.charge_expansion("builtin selection", work)?;
        let ty = element.as_ref().clone();
        let mut args_out = vec![selector, cases];
        let op = if name == "priority_sel" {
            let default = self.dslx_argument(&args[2], &ty)?;
            args_out.push(default);
            BuiltinOp::PrioritySel
        } else {
            BuiltinOp::OneHotSel
        };
        Ok((ty, K::Builtin { op, args: args_out }))
    }

    /// Evaluate the constexpr logarithm at its declared unsigned width.
    fn ceillog2(&mut self, arg: &Expr) -> Result<(Type, K), String> {
        let arg = self.builtin_operand("ceillog2", arg)?;
        let width = require_bits("ceillog2", &arg.ty, Some(false))?;
        self.enable_constant_functions();
        let value = self
            .checked_constant_for(&arg, self.dslx_constant_use)?
            .ok_or("'ceillog2' requires a compile-time argument")?;
        Ok(self.builtin_with_assert_operand(
            arg.ty.clone(),
            K::Literal(ceillog2_value(&value, width)?),
            arg,
        ))
    }

    /// A map of the constexpr callback requires all input elements up front.
    pub(super) fn map_ceillog2(
        &mut self,
        array: TypedExpr,
        element: &Type,
        size: usize,
    ) -> Result<(Type, K), String> {
        let width = require_bits("ceillog2", element, Some(false))?;
        let shape = self.structs.type_shape(&array.ty, MAX_ELABORATION_DEPTH)?;
        self.charge_expansion("map ceillog2", shape.scalar_array_expansion_work(size))?;
        self.enable_constant_functions();
        let array_value = self
            .checked_constant_for(&array, self.dslx_constant_use)?
            .ok_or("map callback 'ceillog2' requires a compile-time array")?;
        let values = array_value
            .as_elements()
            .map_err(|e| e.to_string())?
            .iter()
            .map(|value| ceillog2_value(value, width))
            .collect::<Result<Vec<_>, _>>()?;
        let result = IrValue::make_array(&values).map_err(|e| e.to_string())?;
        Ok(self.builtin_with_assert_operand(array.ty.clone(), K::Literal(result), array))
    }

    /// BX has no conversion-time overrides, so evaluate the declared default.
    fn configured_value_or(&mut self, label: &Expr, default: &Expr) -> Result<(Type, K), String> {
        let label = self.expr(label, None)?;
        if !matches!(&label.ty, Type::Array { element, .. } if bits(element) == Some((false, 8))) {
            return Err("'configured_value_or' label requires a byte array".into());
        }
        self.enable_constant_functions();
        let default = self.builtin_operand("configured_value_or", default)?;
        let value = self
            .checked_constant_for(&default, self.dslx_constant_use)?
            .ok_or("'configured_value_or' requires a compile-time default")?;
        Ok(self.builtin_with_assert_operand(default.ty.clone(), K::Literal(value), default))
    }
}

/// Compute the rounded-up logarithm without narrowing the input bits.
fn ceillog2_value(value: &IrValue, width: usize) -> Result<IrValue, String> {
    let bits = value.as_bits().map_err(|e| e.to_string())?;
    let result = (0..width)
        .rfind(|&i| bits.get_bit(i).expect("input bit"))
        .map_or(0, |msb| {
            msb + usize::from((0..msb).any(|i| bits.get_bit(i).expect("input bit")))
        });
    IrValue::make_ubits(width, result as u64).map_err(|e| e.to_string())
}

/// Require a bit vector with the specified signedness, when the signature
/// constrains it.
fn require_bits(name: &str, ty: &Type, signed: Option<bool>) -> Result<usize, String> {
    match bits(ty) {
        Some((actual_signed, width)) if signed.is_none_or(|signed| signed == actual_signed) => {
            Ok(width)
        }
        _ => {
            let required = match signed {
                None => "bits",
                Some(false) => "unsigned bits",
                Some(true) => "signed bits",
            };
            Err(format!("'{name}' requires {required}, got {ty}"))
        }
    }
}
