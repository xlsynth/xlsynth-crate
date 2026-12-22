// SPDX-License-Identifier: Apache-2.0

//! Rust bindings for records crossing a BX simulation boundary.
//!
//! A struct port is a PIR tuple, but a packed bus exposes only its total
//! width. Generate from the checked declaration, before that distinction and
//! the field names disappear. The caller chooses which record a bus carries.

use crate::ast::{StructDef, Type};
use crate::library_item;
use crate::parser::is_identifier_word;

/// Render one checked BX struct as Rust source for use with `include!`.
///
/// The generated code depends only on `xlsynth-pir`. It converts between
/// named Rust fields and either a tuple-valued port or a packed bus of
/// records, with lane zero at the least significant end. A record's first
/// field is its most significant field, as in BX `to_bits`.
///
/// Fields must be booleans or concrete bit vectors. Integers through 64 bits
/// use `u64` or `i64` with checked conversions; wider fields use `IrBits`.
/// Imported records use their source names. Emit them in distinct Rust
/// modules if their names collide.
pub fn emit_rust_struct(def: &StructDef) -> Result<String, String> {
    let name = library_item(&def.name).map_or(def.name.as_str(), |(_, item)| item);
    if def.is_parametric() {
        return Err(format!("expected a concrete BX struct, got '{name}'"));
    }
    let ident = rust_ident(name)?;
    let mut members = String::new();
    let mut encode = String::new();
    let mut decode = String::new();
    let mut widths = Vec::new();
    for (index, field) in def.fields.iter().enumerate() {
        let id = rust_ident(&field.name)?;
        let (width, ty, write, read) = match field.ty {
            Type::Bool => (
                1,
                "bool",
                format!("IrValue::bool(self.{id})"),
                format!("fields[{index}].to_bool()?"),
            ),
            Type::Bits { width, signed } if width <= 64 => {
                let (ty, constructor) = if signed {
                    ("i64", "make_sbits")
                } else {
                    ("u64", "make_ubits")
                };
                (
                    width,
                    ty,
                    format!("IrValue::{constructor}({width}, self.{id})?"),
                    format!("fields[{index}].to_{ty}()?"),
                )
            }
            Type::Bits { width, .. } => (
                width,
                "::xlsynth_pir::IrBits",
                format!("IrValue::from_bits(&self.{id})"),
                format!("fields[{index}].to_bits()?"),
            ),
            _ => {
                return Err(format!(
                    "unsupported field '{name}.{id}': expected bool or bits, got {}",
                    field.ty
                ));
            }
        };
        widths.push(width);
        members.push_str(&format!("    pub {id}: {ty},\n"));
        encode.push_str(&format!("            ::xlsynth_pir::{write},\n"));
        decode.push_str(&format!("            {id}: {read},\n"));
    }
    let width = widths
        .iter()
        .try_fold(0usize, |sum, &w| sum.checked_add(w))
        .ok_or_else(|| format!("packed width of '{name}' overflows usize"))?;
    if width == 0 {
        return Err(format!("'{name}' has no bits to distinguish packed lanes"));
    }
    Ok(format!(
        r#"#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {ident} {{
{members}}}

impl {ident} {{
    pub const BIT_COUNT: usize = {width};
    const WIDTHS: [usize; {count}] = {widths:?};

    fn check_fields(
        fields: &[::xlsynth_pir::IrValue],
    ) -> ::core::result::Result<(), ::xlsynth_pir::ValueError> {{
        if fields.len() != Self::WIDTHS.len() {{
            return Err(::xlsynth_pir::ValueError("wrong field count for {name}".into()));
        }}
        for (i, (field, width)) in fields.iter().zip(Self::WIDTHS).enumerate() {{
            if field.bit_count()? != width {{
                return Err(::xlsynth_pir::ValueError(format!(
                    "{name} field {{i}}: expected {{width}} bits"
                )));
            }}
        }}
        Ok(())
    }}

    /// Encode the tuple expected by a struct-valued input port.
    pub fn to_ir_value(
        &self,
    ) -> ::core::result::Result<::xlsynth_pir::IrValue, ::xlsynth_pir::ValueError> {{
        let fields = [
{encode}        ];
        Self::check_fields(&fields)?;
        Ok(::xlsynth_pir::IrValue::Tuple(fields.into()))
    }}

    /// Decode a tuple-valued output, checking every field width.
    pub fn from_ir_value(
        value: &::xlsynth_pir::IrValue,
    ) -> ::core::result::Result<Self, ::xlsynth_pir::ValueError> {{
        let ::xlsynth_pir::IrValue::Tuple(fields) = value else {{
            return Err(::xlsynth_pir::ValueError("expected a tuple for {name}".into()));
        }};
        Self::check_fields(fields)?;
        Ok(Self {{
{decode}        }})
    }}

    /// Pack lane zero at the least significant end of the bus.
    pub fn pack_lanes(
        lanes: &[Self],
    ) -> ::core::result::Result<::xlsynth_pir::IrBits, ::xlsynth_pir::ValueError> {{
        let mut bits = ::std::vec::Vec::new();
        for lane in lanes {{
            let value = lane.to_ir_value()?;
            ::xlsynth_pir::ir_value_utils::flatten_ir_value_to_lsb0_bits_for_type(
                &value, &value.type_(), &mut bits,
            ).map_err(::xlsynth_pir::ValueError)?;
        }}
        Ok(::xlsynth_pir::IrBits::from_lsb_is_0(&bits))
    }}

    /// Read one lane without decoding the other records on the bus.
    pub fn unpack_lane(
        bus: &::xlsynth_pir::IrBits,
        lane: usize,
    ) -> ::core::result::Result<Self, ::xlsynth_pir::ValueError> {{
        let width = bus.get_bit_count();
        if !width.is_multiple_of(Self::BIT_COUNT) || lane >= width / Self::BIT_COUNT {{
            return Err(::xlsynth_pir::ValueError(format!(
                "invalid {name} lane {{lane}} on a {{width}}-bit bus"
            )));
        }}
        let mut end = (lane + 1) * Self::BIT_COUNT;
        let fields = Self::WIDTHS.map(|width| {{
            end -= width;
            ::xlsynth_pir::IrValue::Bits(bus.width_slice(end as i64, width as i64))
        }});
        Self::from_ir_value(&::xlsynth_pir::IrValue::Tuple(fields.into()))
    }}
}}
"#,
        count = widths.len()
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
