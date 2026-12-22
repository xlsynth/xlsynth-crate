// SPDX-License-Identifier: Apache-2.0

//! Preserve the names and array boundaries in a checked BX block signature.
//! IR alone cannot tell a testbench which tuple member is a valid mask.

use std::collections::BTreeMap;

use xlsynth_pir_compiler::aot::{PirAotSignedness, scalar_runtime_type};

use crate::ast::{Param, StructDef, Type};
use crate::parser::is_identifier_word;
use crate::{CheckedModule, library_item};

/// Generate Rust input and output records and a `Simulation` alias for
/// one checked block. Include the result in its own Rust module.
///
/// The clock is implicit in `tick_native`. The physical reset, if present,
/// precedes the data inputs just as it does in the lowered block.
pub fn emit_rust_bindings(module: &CheckedModule, block_name: &str) -> Result<String, String> {
    let block = module
        .blocks()
        .iter()
        .find(|b| b.name == block_name)
        .ok_or_else(|| format!("unknown BX block '{block_name}'"))?;
    let mut inputs = Vec::new();
    if let Some(name) = &block.reset {
        inputs.push(Param {
            name: name.clone(),
            ty: Type::Bool,
        });
    }
    inputs.extend_from_slice(&block.params);
    let mut bindings = Bindings {
        definitions: module
            .structs()
            .iter()
            .map(|d| (d.name.as_str(), d))
            .collect(),
        emitted: BTreeMap::new(),
        source: String::from(
            "use ::xlsynth_pir_compiler::block::{NativeField, NativeRecord, NativeType};\n\n\
             pub type Simulation<'a> = ::xlsynth_pir_compiler::block::NativeBlock<'a, BlockInputs, BlockOutputs>;\n",
        ),
    };
    bindings.record("BlockInputs", &inputs)?;
    bindings.record("BlockOutputs", &block.output_ports)?;
    Ok(bindings.source)
}

struct Bindings<'a> {
    definitions: BTreeMap<&'a str, &'a StructDef>,
    emitted: BTreeMap<String, String>,
    source: String,
}

impl Bindings<'_> {
    fn record(&mut self, name: &str, params: &[Param]) -> Result<(), String> {
        let mut members = String::new();
        let mut defaults = String::new();
        let mut fields = String::new();
        for param in params {
            let id = rust_ident(&param.name)?;
            let (ty, shape) = self
                .field_type(&param.ty)
                .map_err(|error| format!("{name}.{id}: {error}"))?;
            members.push_str(&format!("    pub {id}: {ty},\n"));
            defaults.push_str(&format!(
                "            {id}: ::xlsynth_pir_compiler_runtime::AllZeros::all_zeros(),\n"
            ));
            fields.push_str(&format!(
                "        NativeField {{ name: {:?}, offset: ::core::mem::offset_of!(Self, {id}), ty: {shape} }},\n",
                param.name,
            ));
        }
        self.source.push_str(&format!(
            r#"
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct {name} {{
{members}}}

impl ::core::default::Default for {name} {{
    fn default() -> Self {{
        Self {{
{defaults}        }}
    }}
}}

impl ::xlsynth_pir_compiler_runtime::AllZeros for {name} {{
    fn all_zeros() -> Self {{ ::core::default::Default::default() }}
}}

// SAFETY: fields and layout come from the same checked types. Leaves
// use native AOT carriers and Rust supplies the actual C offsets.
unsafe impl NativeRecord for {name} {{
    const FIELDS: &'static [NativeField] = &[
{fields}    ];
}}
"#
        ));
        Ok(())
    }

    /// Return the Rust type and its layout check together. Arrays stay
    /// arrays even when their element type is itself a named record.
    fn field_type(&mut self, ty: &Type) -> Result<(String, String), String> {
        let (signed, width) = match ty {
            Type::Bool => (false, 1),
            Type::Bits { signed, width } if *width > 0 => (*signed, *width),
            Type::Array { element, size } if *size > 0 => {
                let (ty, shape) = self.field_type(element)?;
                return Ok((
                    format!("[{ty}; {size}]"),
                    format!("NativeType::Array(&{shape}, {size})"),
                ));
            }
            Type::Named(key) => {
                let def = self
                    .definitions
                    .get(key.as_str())
                    .copied()
                    .ok_or_else(|| format!("unknown struct '{key}'"))?;
                let name = rust_ident(library_item(key).map_or(key.as_str(), |(_, item)| item))?;
                // Imported BX declarations can have the same short name.
                // A generated Rust module has just one type namespace.
                if matches!(
                    name.as_str(),
                    "BlockInputs"
                        | "BlockOutputs"
                        | "Simulation"
                        | "NativeField"
                        | "NativeRecord"
                        | "NativeType"
                ) {
                    return Err(format!("'{name}' conflicts with a generated binding"));
                }
                if let Some(other) = self.emitted.get(&name) {
                    if other != key {
                        return Err(format!("'{key}' and '{other}' both generate '{name}'"));
                    }
                } else {
                    self.emitted.insert(name.clone(), key.clone());
                    self.record(&name, &def.fields)?;
                }
                return Ok((name.clone(), format!("NativeType::Record({name}::FIELDS)")));
            }
            _ => return Err(format!("unsupported BX port type '{ty}'")),
        };
        let sign = if signed {
            PirAotSignedness::Signed
        } else {
            PirAotSignedness::Unsigned
        };
        Ok((
            format!("::{}", scalar_runtime_type(sign, width)),
            format!("NativeType::Bits({width})"),
        ))
    }
}

/// Avoid silently renaming fields or emitting invalid Rust.
fn rust_ident(name: &str) -> Result<String, String> {
    if !is_identifier_word(name) || matches!(name, "_" | "self" | "Self" | "crate" | "super") {
        return Err(format!("'{name}' cannot be a Rust identifier"));
    }
    // Raw identifiers preserve keyword spellings (e.g. a BX field named
    // `match`). Ordinary names remain readable in generated source.
    const KEYWORDS: &[&str] = &[
        "abstract", "as", "async", "await", "become", "box", "break", "const", "continue", "do",
        "dyn", "else", "enum", "extern", "false", "final", "fn", "for", "gen", "if", "impl", "in",
        "let", "loop", "macro", "match", "mod", "move", "mut", "override", "priv", "pub", "ref",
        "return", "static", "struct", "trait", "true", "try", "type", "typeof", "union", "unsafe",
        "unsized", "use", "virtual", "where", "while", "yield",
    ];
    if KEYWORDS.contains(&name) {
        Ok(format!("r#{name}"))
    } else {
        Ok(name.to_owned())
    }
}
