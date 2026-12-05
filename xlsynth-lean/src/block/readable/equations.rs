// SPDX-License-Identifier: Apache-2.0

//! Render checked helper equations with named operands and field projections.

use super::{
    BLOCK_NAMESPACE, Presentation, SourceType, TypeDecl, identifier, lean, product_element,
    product_value, resolve_aliases, tuple_element,
};
use crate::local_expr::{LeanOperand, LocalRenderer, balanced};
use anyhow::{Context, Result};
use std::fmt::Write;
use xlsynth_pir::ir::{Binop, NaryOp, NodePayload, NodeRef, Type, Unop};

/// Shared Lean lookup binding whose space keeps it distinct from source
/// identifiers.
const ARRAY_LOCAL: &str = "«indexed array»";

/// Read the nonempty vector already bound to `ARRAY_LOCAL`, clamping to its
/// last element.
fn read_bound_array(index: &str) -> String {
    format!(
        "(L.Vector.getD {ARRAY_LOCAL} (L.BitVec.toNat ({index})) (L.Vector.back {ARRAY_LOCAL}))"
    )
}

/// Emit a clamped read with a single occurrence of the rendered array
/// expression.
///
/// Each nested read can use the preceding expression as its operand without
/// duplicating it in the fallback.
fn array_read(array: &str, index: &str) -> String {
    format!(
        "(let {ARRAY_LOCAL} := {array}; {})",
        read_bound_array(index)
    )
}

/// Emit an update along an outermost-first index path.
///
/// An empty path replaces the whole value. An out-of-bounds index at any
/// dimension leaves the whole array unchanged.
fn array_write(array: &str, indices: &[String], value: &str) -> String {
    match indices {
        [] => value.to_owned(),
        [index] => {
            format!("(L.Vector.setIfInBounds ({array}) (L.BitVec.toNat ({index})) ({value}))")
        }
        [index, remaining @ ..] => {
            let item = array_write(&read_bound_array(index), remaining, value);
            format!(
                "(let {ARRAY_LOCAL} := {array}; L.Vector.setIfInBounds {ARRAY_LOCAL} (L.BitVec.toNat ({index})) ({item}))"
            )
        }
    }
}

impl Presentation<'_> {
    /// Convert between annotations through their common physical
    /// representation.
    ///
    /// Callers supply contexts for the same graph value, so their shapes agree.
    /// Aliases of the same Lean type need no conversion, even inside tuples
    /// and arrays. Distinct named records with the same shape still use codecs.
    fn coerce(
        &self,
        from: Option<&SourceType>,
        to: Option<&SourceType>,
        value: &str,
    ) -> Result<String> {
        let same_type = match (from, to) {
            (Some(from), Some(to)) => {
                from == to
                    || resolve_aliases(from, self.declarations)?
                        == resolve_aliases(to, self.declarations)?
            }
            (None, None) => true,
            _ => false,
        };
        if same_type {
            Ok(value.into())
        } else {
            self.convert(to, &self.convert(from, value, true)?, false)
        }
    }

    /// Read a local in its use site's type, or its physical type for a raw
    /// operation.
    pub(super) fn typed_operand(
        &self,
        reference: NodeRef,
        target: Option<&SourceType>,
    ) -> Result<String> {
        self.coerce(
            self.node_types[reference.index].as_ref(),
            target,
            &self.names[reference.index],
        )
    }

    /// Recognize only the physical encodings used by supported two-bit enums.
    fn literal_number(&self, reference: NodeRef) -> Option<u64> {
        if let NodePayload::Literal(value) = &self.graph.get_node(reference).payload {
            (0..4).find(|encoding| value.bits_equals_u64_value(*encoding))
        } else {
            None
        }
    }

    /// Recover a match when every bit in the priority selector tests the
    /// same enum. The least significant set bit wins, including on repeats.
    fn enum_match(
        &self,
        selector: NodeRef,
        cases: &[NodeRef],
        default: NodeRef,
        target: Option<&SourceType>,
    ) -> Result<Option<String>> {
        let NodePayload::Nary(NaryOp::Concat, args) = &self.graph.get_node(selector).payload else {
            return Ok(None);
        };
        let mut comparisons = Vec::new();
        for arg in args.iter().rev() {
            let NodePayload::Binop(Binop::Eq, left, right) = self.graph.get_node(*arg).payload
            else {
                return Ok(None);
            };
            if let Some(value) = self.literal_number(left) {
                comparisons.push((right, value));
            } else if let Some(value) = self.literal_number(right) {
                comparisons.push((left, value));
            } else {
                return Ok(None);
            }
        }
        let Some(&(subject, _)) = comparisons.first() else {
            return Ok(None);
        };
        if comparisons.iter().any(|(other, _)| *other != subject) {
            return Ok(None);
        }
        if let Some(ty) = &self.node_types[subject.index]
            && let SourceType::Enum { name } = self.unalias(ty)?
        {
            let mut out = format!("(match {} with", self.names[subject.index]);
            for (member, encoding) in self.enum_cases(name)? {
                let arm = comparisons
                    .iter()
                    .position(|(_, n)| *n == encoding)
                    .map_or(default, |index| cases[index]);
                write!(
                    out,
                    "\n    | .{} => {}",
                    identifier(&member)?,
                    self.typed_operand(arm, target)?
                )?;
            }
            out.push(')');
            return Ok(Some(out));
        }
        Ok(None)
    }

    /// Pass loop captures and direct arguments at their declared types.
    /// Other equations reuse the physical translation with explicit codecs.
    pub(super) fn expression(&self, reference: NodeRef) -> Result<String> {
        let node = self.graph.get_node(reference);
        let target = self.node_types[reference.index].as_ref();
        let operand = |r| self.typed_operand(r, target);
        let boolean = |r| self.typed_operand(r, Some(&SourceType::Bool));
        match &node.payload {
            NodePayload::CountedFor {
                init,
                trip_count,
                stride,
                body,
                invariant_args,
            } if let Some(signature) = self.interface.helpers.get(body) => {
                let mut step = self.helper_path(body)?;
                if !invariant_args.is_empty() {
                    step.push_str(" · ·");
                    for (arg, (_, ty)) in invariant_args.iter().zip(&signature.params[2..]) {
                        write!(step, " ({})", self.typed_operand(*arg, Some(ty))?)?;
                    }
                }
                let init = self.typed_operand(*init, Some(&signature.result))?;
                let call =
                    format!("(_root_.XlsBlock.countedFor {trip_count} {stride} ({step}) ({init}))");
                self.coerce(Some(&signature.result), target, &call)
            }
            NodePayload::Invoke { to_apply, operands }
                if self.interface.helpers.contains_key(to_apply) =>
            {
                let signature = &self.interface.helpers[to_apply];
                let mut call = self.helper_path(to_apply)?;
                for (arg, (_, ty)) in operands.iter().zip(&signature.params) {
                    write!(call, " ({})", self.typed_operand(*arg, Some(ty))?)?;
                }
                self.coerce(Some(&signature.result), target, &format!("({call})"))
            }
            NodePayload::Array(args) if let Some(ty) = target => {
                let element = self.indexed_type(ty, 1)?;
                let values = args
                    .iter()
                    .map(|arg| self.typed_operand(*arg, Some(element)))
                    .collect::<Result<Vec<_>>>()?;
                Ok(LocalRenderer::Block.vector_literal(&values))
            }
            NodePayload::ArrayIndex { array, indices, .. }
                if let Some(ty) = &self.node_types[array.index] =>
            {
                let expr =
                    indices
                        .iter()
                        .try_fold(self.names[array.index].clone(), |items, index| {
                            Ok::<_, anyhow::Error>(array_read(
                                &items,
                                &self.typed_operand(*index, None)?,
                            ))
                        })?;
                self.coerce(Some(self.indexed_type(ty, indices.len())?), target, &expr)
            }
            NodePayload::ArrayUpdate {
                array,
                value,
                indices,
                ..
            } if let Some(ty) = target => {
                let element = self.indexed_type(ty, indices.len())?;
                let indices = indices
                    .iter()
                    .map(|index| self.typed_operand(*index, None))
                    .collect::<Result<Vec<_>>>()?;
                Ok(array_write(
                    &self.typed_operand(*array, Some(ty))?,
                    &indices,
                    &self.typed_operand(*value, Some(element))?,
                ))
            }
            NodePayload::TupleIndex { tuple, index } => {
                if let Some(field) = self.struct_field(*tuple, *index)? {
                    self.coerce(
                        Some(&field.source_type),
                        target,
                        &format!("({}).{}", self.names[tuple.index], identifier(&field.name)?),
                    )
                } else if let Some(ty) = &self.node_types[tuple.index]
                    && let SourceType::Tuple { members } = self.unalias(ty)?
                {
                    self.coerce(
                        Some(&members[*index]),
                        target,
                        &product_element(&self.names[tuple.index], *index, members.len(), true),
                    )
                } else {
                    let physical = self.typed_operand(*tuple, None)?;
                    self.convert(target, &tuple_element(&physical, *index), false)
                }
            }
            NodePayload::Tuple(args) if target.is_some() => {
                if let SourceType::Struct { name } = self.unalias(target.unwrap())? {
                    let TypeDecl::Struct { fields, .. } = self.declaration(name)? else {
                        unreachable!()
                    };
                    let values = fields
                        .iter()
                        .zip(args)
                        .map(|(field, arg)| {
                            Ok((
                                identifier(&field.name)?,
                                self.typed_operand(*arg, Some(&field.source_type))?,
                            ))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Ok(lean::source_record_value(&values))
                } else if let SourceType::Tuple { members } = self.unalias(target.unwrap())? {
                    let values = args
                        .iter()
                        .zip(members)
                        .map(|(arg, ty)| self.typed_operand(*arg, Some(ty)))
                        .collect::<Result<Vec<_>>>()?;
                    Ok(product_value(&values, true))
                } else {
                    self.raw_expression(reference)
                }
            }
            NodePayload::Literal(_) if target.is_some() => {
                if let SourceType::Enum { name } = self.unalias(target.unwrap())? {
                    let value = self
                        .literal_number(reference)
                        .context("two-bit enum literal")?;
                    let cases = self.enum_cases(name)?;
                    let (member, _) = cases
                        .iter()
                        .find(|(_, encoding)| *encoding == value)
                        .context("physical enum encoding")?;
                    Ok(format!(
                        "{}.{}",
                        self.source_type(&SourceType::Enum { name: name.clone() })?,
                        identifier(member)?
                    ))
                } else {
                    self.raw_expression(reference)
                }
            }
            NodePayload::Unop(Unop::Not, arg) if node.ty == Type::Bits(1) => {
                Ok(format!("(!{})", boolean(*arg)?))
            }
            NodePayload::Nary(op @ (NaryOp::And | NaryOp::Or | NaryOp::Nor), args)
                if node.ty == Type::Bits(1) =>
            {
                let values = args
                    .iter()
                    .map(|r| boolean(*r))
                    .collect::<Result<Vec<_>>>()?;
                let symbol = if *op == NaryOp::And { " && " } else { " || " };
                let expression = balanced(&values, "", symbol);
                if *op == NaryOp::Nor {
                    Ok(format!("(!{expression})"))
                } else {
                    Ok(expression)
                }
            }
            NodePayload::Sel {
                selector,
                cases,
                default: None,
            } if self.graph.get_node(*selector).ty == Type::Bits(1) && cases.len() == 2 => {
                Ok(format!(
                    "(if {} then {} else {})",
                    boolean(*selector)?,
                    operand(cases[1])?,
                    operand(cases[0])?
                ))
            }
            NodePayload::PrioritySel {
                selector,
                cases,
                default: Some(default),
            } => {
                if let Some(expression) = self.enum_match(*selector, cases, *default, target)? {
                    Ok(expression)
                } else {
                    self.raw_expression(reference)
                }
            }
            _ => self.raw_expression(reference),
        }
    }

    /// Render one physical operation with encoded operands and decode its
    /// result.
    fn raw_expression(&self, reference: NodeRef) -> Result<String> {
        let calls = lean::CallTargets {
            namespace: BLOCK_NAMESPACE,
            checked: Some(self),
        };
        let expression = lean::node_expression(calls, self.graph, reference, |operand| {
            self.typed_operand(operand, None)
                .map(LeanOperand::Expression)
        })?;
        self.convert(
            self.node_types[reference.index].as_ref(),
            &expression,
            false,
        )
    }
}
