// SPDX-License-Identifier: Apache-2.0

//! Adapt the shared source types and codecs to the extern's physical data pins.

use std::{collections::BTreeSet, fmt::Write};

use anyhow::{Result, bail, ensure};
use xlsynth_bx::ast::{ExternBlock, Param};

use super::ExternContract;
use crate::block::{
    bx::BxTypes,
    raw::{self, identifier},
    source_type_emission::{
        SourceTypeEmitter,
        names::{check_type_namespaces, declaring_name},
    },
    source_types::{SourceType, StructField, TypeDecl, TypeUse},
};

/// Reachable source declarations and the ordered data pins they describe.
pub(super) struct Interface {
    declarations: Vec<TypeDecl>,
    inputs: Vec<StructField>,
    outputs: Vec<StructField>,
    result: Option<SourceType>,
}

/// Collect one signature in isolation. Different pins in that signature
/// may share a struct specialization and need to agree on its field types.
fn collect_signature(
    types: &BxTypes<'_>,
    checked: &ExternBlock,
    written: Option<&ExternBlock>,
    declarations: &mut Vec<TypeDecl>,
) -> Result<(Vec<StructField>, SourceType)> {
    let inputs = checked
        .params
        .iter()
        .map(|param| {
            let annotation = written.and_then(|b| b.params.iter().find(|p| p.name == param.name));
            Ok(StructField {
                name: param.name.clone(),
                source_type: types.collect(&param.ty, annotation.map(|p| &p.ty), declarations)?,
            })
        })
        .collect::<Result<_>>()?;
    let result = types.collect(&checked.result, written.map(|b| &b.result), declarations)?;
    Ok((inputs, result))
}

impl Interface {
    /// Recover source types before flattening a struct or tuple result.
    pub(super) fn collect(contract: &ExternContract<'_>, outputs: &[Param]) -> Result<Self> {
        let types = BxTypes {
            source: contract.source,
            checked: contract.module,
            imports: contract.imported_types,
            type_use: TypeUse::Contract,
        };
        let decl = contract.decl;
        let mut written = contract.written.iter().copied();
        let mut declarations = Vec::new();
        let (inputs, result) = collect_signature(&types, decl, written.next(), &mut declarations)?;
        // Other declarations contribute names in dependency order. Keep the
        // first signature's spelling even inside a shared result struct.
        for other in written {
            let mut additional = Vec::new();
            collect_signature(&types, decl, Some(other), &mut additional)?;
            for ty in additional {
                if !declarations.iter().any(|d| d.name() == ty.name()) {
                    declarations.push(ty);
                }
            }
        }
        // BX exposes a result struct's fields as individual pins. Keep its
        // nominal type even when the result also occurs inside another record.
        let emitter = SourceTypeEmitter {
            declarations: &declarations,
            bx_namespace: contract.root,
            project: false,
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
            project: false,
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
