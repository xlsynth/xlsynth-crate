// SPDX-License-Identifier: Apache-2.0

//! Adapt the shared source types and codecs to the extern's physical data pins.

use std::{collections::BTreeSet, fmt::Write};

use anyhow::{Context, Result, bail, ensure};
use xlsynth_bx::ast::{Param, Type};

use super::ExternContract;
use crate::block::{
    raw::{self, identifier},
    source_type_emission::{
        SourceTypeEmitter,
        names::{check_type_namespaces, declaring_name},
    },
    source_types::{EnumMember, SourceType, StructField, TypeDecl},
};

/// Reachable source declarations and the ordered data pins they describe.
pub(super) struct Interface {
    declarations: Vec<TypeDecl>,
    inputs: Vec<StructField>,
    outputs: Vec<StructField>,
    result: Option<SourceType>,
}

impl Interface {
    /// Recover source types before flattening a struct or tuple result.
    pub(super) fn collect(contract: &ExternContract<'_>, outputs: &[Param]) -> Result<Self> {
        let mut types = Types {
            contract,
            declarations: Vec::new(),
        };
        let decl = contract.decl;
        let written = contract
            .source
            .extern_blocks
            .iter()
            .find(|b| b.name == decl.name);
        let inputs = types.fields(&decl.params, written.map(|b| b.params.as_slice()))?;
        let result = types.ty(&decl.result, written.map(|b| &b.result))?;
        // BX exposes a result struct's fields as individual pins. Keep its
        // nominal type even when the result also occurs inside another record.
        let emitter = SourceTypeEmitter {
            declarations: &types.declarations,
            bx_namespace: contract.root,
        };
        let (outputs, result) = match emitter.unalias(&result)? {
            SourceType::Struct { name } => {
                let TypeDecl::Struct { fields, .. } = emitter.declaration(name)? else {
                    bail!("missing result fields for '{name}'")
                };
                (fields.clone(), Some(result))
            }
            SourceType::Tuple { members } => {
                // The checked ports supply out_0, out_1, ... . The written
                // result still knows the aliases used by each element.
                ensure!(
                    outputs.len() == members.len(),
                    "result tuple arity mismatch"
                );
                let fields = outputs
                    .iter()
                    .zip(members)
                    .map(|(port, ty)| StructField {
                        name: port.name.clone(),
                        source_type: ty.clone(),
                    })
                    .collect();
                (fields, None)
            }
            _ => (
                vec![StructField {
                    name: outputs[0].name.clone(),
                    source_type: result,
                }],
                None,
            ),
        };
        let declarations = types.declarations;
        let mut identities = BTreeSet::new();
        for decl in &declarations {
            let (owner, local) = declaring_name(contract.root, decl.name());
            ensure!(
                identities.insert((owner, local)),
                "ambiguous source type '{owner}::{local}'"
            );
        }
        check_type_namespaces(contract.root, &declarations, [])?;
        Ok(Self {
            declarations,
            inputs,
            outputs,
            result,
        })
    }

    /// Share the declarations used by both the pin types and their codecs.
    pub(super) fn emitter<'a>(&'a self, root: &'a str) -> SourceTypeEmitter<'a> {
        SourceTypeEmitter {
            declarations: &self.declarations,
            bx_namespace: root,
        }
    }

    /// Write the typed view and its conversions after the raw pin records.
    pub(super) fn write(&self, out: &mut String, root: &str) -> Result<()> {
        let emitter = self.emitter(root);
        out.push_str("attribute [local simp] L.Function.comp_def\n\n");
        for (name, fields, result) in [
            ("Input", &self.inputs, None),
            ("Output", &self.outputs, self.result.as_ref()),
        ] {
            if let Some(ty) = result {
                writeln!(out, "abbrev Output := {}\n", emitter.source_type(ty)?)?;
            } else {
                let fields = fields
                    .iter()
                    .map(|field| {
                        Ok((
                            identifier(&field.name)?,
                            emitter.source_type_with_shadowing(&field.source_type, &|_| true)?,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                out.push_str(&raw::record_declaration(
                    "Interface",
                    name,
                    &fields,
                    Some("L.Repr"),
                    &[],
                )?);
            }
            let convert = |encode| -> Result<String> {
                let fields = fields
                    .iter()
                    .map(|field| {
                        let name = identifier(&field.name)?;
                        let value = emitter.convert(
                            Some(&field.source_type),
                            &format!("x.{name}"),
                            encode,
                        )?;
                        Ok((name, value))
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(raw::source_record_value(&fields))
            };
            codecs(
                out,
                name,
                name,
                &format!("Raw.{name}"),
                &convert(true)?,
                &convert(false)?,
            )?;
        }
        out.push_str(
            r#"-- Adapt an existing tuple-based property to the named trace.
def onRaw (run : (L.Nat → Input) → L.Nat → Output)
    (xs : L.Nat → Raw.Input) (t : L.Nat) : Raw.Output :=
  encodeOutput (run (fun i => decodeInput (xs i)) t)

"#,
        );
        Ok(())
    }
}

/// Pair the owner's written annotations with the checker's concrete layouts.
struct Types<'a> {
    contract: &'a ExternContract<'a>,
    declarations: Vec<TypeDecl>,
}

impl Types<'_> {
    /// Pair annotations by name and preserve the checker's field order.
    fn fields(&mut self, checked: &[Param], written: Option<&[Param]>) -> Result<Vec<StructField>> {
        checked
            .iter()
            .map(|field| {
                let annotation =
                    written.and_then(|fields| fields.iter().find(|f| f.name == field.name));
                Ok(StructField {
                    name: field.name.clone(),
                    source_type: self.ty(&field.ty, annotation.map(|f| &f.ty))?,
                })
            })
            .collect()
    }

    fn contains(&self, key: &str) -> bool {
        self.declarations.iter().any(|decl| decl.name() == key)
    }

    /// Collect each dependency before a declaration that refers to it.
    fn ty(&mut self, checked: &Type, written: Option<&Type>) -> Result<SourceType> {
        let module = self.contract.module;
        let source = self.contract.source;
        if let Some(Type::Named(name)) = written
            && let Some(alias) = source.type_aliases.iter().find(|a| a.name == *name)
        {
            if !self.contains(name) {
                let target = self.ty(checked, Some(&alias.ty))?;
                self.declarations.push(TypeDecl::Alias {
                    name: name.clone(),
                    target,
                });
            }
            return Ok(SourceType::Alias { name: name.clone() });
        }
        Ok(match checked {
            // The contract API uses single-bit pins even for BX booleans.
            Type::Bool => SourceType::Bits { width: 1 },
            Type::Bits { width, .. } => SourceType::Bits { width: *width },
            Type::Tuple(items) => {
                let members = items
                    .iter()
                    .enumerate()
                    .map(|(index, item)| {
                        self.ty(
                            item,
                            match written {
                                Some(Type::Tuple(annotations)) => annotations.get(index),
                                _ => None,
                            },
                        )
                    })
                    .collect::<Result<_>>()?;
                SourceType::Tuple { members }
            }
            Type::Array { element, size } => {
                let annotation = match written {
                    Some(Type::Array { element, .. } | Type::ParametricArray { element, .. }) => {
                        Some(element.as_ref())
                    }
                    _ => None,
                };
                SourceType::Array {
                    element: Box::new(self.ty(element, annotation)?),
                    size: *size,
                }
            }
            Type::Named(name) => {
                if !self.contains(name) {
                    let decl = module
                        .structs()
                        .iter()
                        .find(|s| s.name == *name)
                        .with_context(|| format!("missing checked struct '{name}'"))?;
                    let written = source.structs.iter().find(|s| s.name == *name);
                    let fields = self.fields(&decl.fields, written.map(|s| s.fields.as_slice()))?;
                    self.declarations.push(TypeDecl::Struct {
                        name: name.clone(),
                        fields,
                    });
                }
                SourceType::Struct { name: name.clone() }
            }
            Type::Enum { name, width, .. } => {
                if !self.contains(name) {
                    let decl = module
                        .enums()
                        .get(name)
                        .with_context(|| format!("missing checked enum '{name}'"))?;
                    let members = decl
                        .members
                        .iter()
                        .map(|(member, bits)| EnumMember {
                            name: member.clone(),
                            value: bits.clone(),
                        })
                        .collect();
                    self.declarations.push(TypeDecl::Enum {
                        name: name.clone(),
                        width: *width,
                        members,
                    });
                }
                SourceType::Enum { name: name.clone() }
            }
            _ => bail!("unresolved BX extern type {checked:?}"),
        })
    }
}

/// Relate the public record to physical pins in both directions.
fn codecs(
    out: &mut String,
    suffix: &str,
    typed: &str,
    raw: &str,
    encode: &str,
    decode: &str,
) -> Result<()> {
    writeln!(
        out,
        "def encode{suffix} (x : {typed}) : {raw} :=\n  {encode}\n"
    )?;
    writeln!(
        out,
        "def decode{suffix} (x : {raw}) : {typed} :=\n  {decode}\n"
    )?;
    for (a, b, ty) in [("decode", "encode", typed), ("encode", "decode", raw)] {
        writeln!(
            out,
            "@[simp] theorem {a}_{b}{suffix} (x : {ty}) : {a}{suffix} ({b}{suffix} x) = x := by\n  simp [decode{suffix}, encode{suffix}]\n"
        )?;
    }
    Ok(())
}
