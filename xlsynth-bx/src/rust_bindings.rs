// SPDX-License-Identifier: Apache-2.0

//! Rust bindings for records crossing a BX simulation boundary.
//!
//! A struct port is a PIR tuple, but a packed bus exposes only its total
//! width. Generate from the checked declaration, before that distinction and
//! the field names disappear. The caller chooses which record a bus carries.

use xlsynth_pir_compiler::aot::{PirAotSignedness, scalar_runtime_type};

use crate::ast::{StructDef, Type};
use crate::library_item;
use crate::parser::is_identifier_word;

/// Emit a Rust record for one concrete BX struct of bits and booleans.
///
/// The fields use the same checked scalar and wide carriers as typed AOT
/// functions. Tuple ports use the native C layout. Packed lanes use BX
/// `to_bits` order with no padding and lane zero at the low end.
///
/// Include the generated file in a crate with `xlsynth-pir-compiler` and
/// `xlsynth-pir-compiler-runtime`. Put imports with the same source name
/// in distinct Rust modules.
pub fn emit_rust_struct(def: &StructDef) -> Result<String, String> {
    let name = library_item(&def.name).map_or(def.name.as_str(), |(_, item)| item);
    if def.is_parametric() || def.fields.is_empty() {
        return Err(format!(
            "expected a nonempty concrete BX struct, got '{name}'"
        ));
    }
    let ident = rust_ident(name)?;
    let mut members = String::new();
    let mut fields = String::new();
    for field in &def.fields {
        let id = rust_ident(&field.name)?;
        let (width, signed) = match field.ty {
            Type::Bool => (1, false),
            Type::Bits { width, signed } if width > 0 => (width, signed),
            _ => {
                return Err(format!(
                    "unsupported field '{name}.{id}': expected bool or nonzero bits, got {}",
                    field.ty
                ));
            }
        };
        let signedness = if signed {
            PirAotSignedness::Signed
        } else {
            PirAotSignedness::Unsigned
        };
        let ty = scalar_runtime_type(signedness, width);
        members.push_str(&format!("    pub {id}: ::{ty},\n"));
        fields.push_str(&format!(
            "        (::core::mem::offset_of!(Self, {id}), {width}),\n"
        ));
    }
    Ok(format!(
        r#"#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct {ident} {{
{members}}}

// SAFETY: each field is the native AOT carrier for its declared width.
// The compiler supplies byte offsets, including any C padding.
unsafe impl ::xlsynth_pir_compiler::block::NativeTuple for {ident} {{
    const FIELDS: &'static [(usize, usize)] = &[
{fields}    ];
}}
"#
    ))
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
