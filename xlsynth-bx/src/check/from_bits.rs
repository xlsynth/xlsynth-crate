// SPDX-License-Identifier: Apache-2.0

//! Check the nominal requirements of a derived decoder before lowering its
//! fields to the structural IR layout shared by evaluation and code generation.

use std::collections::BTreeSet;
use std::sync::Arc;

use super::{BodyChecker, BuiltinOp, K, StructTable, validate_bit_width};
use crate::ast::{Expr, StructDef, Type};
use crate::layout::Layouts;

/// Generating a decoder checks enum coverage. Calling it also requires the
/// nested decoders for the values it constructs.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum DecoderUse {
    CoverageOnly,
    Decode,
}

impl StructDef {
    /// Check the associated name only on specializations that need a decoder.
    fn require_from_bits(&self) -> Result<(), String> {
        if !self.derives_from_bits {
            return Err(format!("struct '{}' does not derive FromBits", self.name));
        }
        if self.fields.iter().any(|f| f.name == "from_bits") {
            return Err(format!(
                "field '{}.from_bits' conflicts with the derived from_bits() function",
                self.name
            ));
        }
        Ok(())
    }
}

impl StructTable<'_> {
    /// DSLX generates both traits together, checking enum coverage even if
    /// only the encoder is called. Only a call to the decoder needs to resolve
    /// its nested calls. Share visited types across all generated methods.
    pub(super) fn check_from_bits<'a>(
        &'a self,
        roots: impl IntoIterator<Item = &'a StructDef>,
        usage: DecoderUse,
    ) -> Result<(), String> {
        let mut seen = BTreeSet::new();
        let mut pending = Vec::new();
        for root in roots {
            let root_name = &root.name;
            if !seen.insert((root_name, usage)) {
                continue;
            }
            if usage == DecoderUse::Decode {
                root.require_from_bits()?;
            }
            for field in &root.fields {
                // An empty array constructs no elements, so it needs no nested
                // decoder. DSLX still checks enum coverage in its element type.
                pending.push((&field.ty, usage));
                while let Some((ty, usage)) = pending.pop() {
                    match ty {
                        Type::Bool | Type::Bits { .. } => {
                            // Every bit pattern represents a value.
                        }
                        Type::Enum {
                            name: en, width, ..
                        } => {
                            if !self.enums.get(en).is_some_and(|e| e.covers_all_patterns()) {
                                return Err(format!(
                                    "cannot derive FromBits for '{root_name}': enum '{en}' in field '{}' does not cover all {width}-bit patterns",
                                    field.name
                                ));
                            }
                        }
                        Type::Array { element, size: 0 } => {
                            pending.push((element, DecoderUse::CoverageOnly))
                        }
                        Type::Array { element, .. } => pending.push((element, usage)),
                        Type::Tuple(fields) => {
                            pending.extend(fields.iter().rev().map(|t| (t, usage)))
                        }
                        Type::Named(child) => {
                            if !seen.insert((child, usage)) {
                                continue;
                            }
                            let def = self.definition(child)?;
                            if usage == DecoderUse::Decode {
                                def.require_from_bits()?;
                            }
                            pending.extend(def.fields.iter().rev().map(|f| (&f.ty, usage)));
                        }
                        _ => {
                            return Err(format!(
                                "cannot unpack unresolved type '{ty}' with FromBits"
                            ));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl BodyChecker<'_, '_> {
    /// Resolve the receiver specialization before inferring the input width.
    pub(super) fn derived_from_bits(
        &mut self,
        target: &Type,
        input: &Expr,
    ) -> Result<(Type, K), String> {
        let (ty, shape) = self.source_type_with_shape(target)?;
        let Type::Named(name) = &ty else {
            return Err(format!("from_bits() requires a struct type, got {ty}"));
        };
        validate_bit_width(shape.flat_bits)?;
        let work = shape.ir_nodes.saturating_add(shape.constructor_work);
        self.charge_expansion("from_bits()", work)?;
        self.structs
            .check_from_bits([self.structs.definition(name)?], DecoderUse::Decode)?;
        let value = self.dslx_argument(input, &Type::unsigned(shape.flat_bits))?;
        // Retain just the final layout. Caching each nested struct would
        // also copy subtrees for absent elements of empty arrays.
        let layout = Layouts::lower_with(&ty, &|name| self.structs.definition(name).ok(), None)
            .map_err(|e| e.to_string())?;
        Ok((
            ty,
            K::Builtin {
                op: BuiltinOp::FromBits {
                    layout: Arc::new(layout),
                    work,
                    value_work: shape.value_work,
                },
                args: vec![value],
            },
        ))
    }
}
