// SPDX-License-Identifier: Apache-2.0

//! Compare whole DSLX alias graphs and the layouts BX imports from them.

use std::fmt::Write;

use crate::eval::expr_eval::{bx_source, dslx_source};
use crate::imported_type_graph::TypeGraph;

/// Vary literal radices and annotations without changing the dimension value.
fn dimension(value: u8, encoding: u8) -> String {
    match encoding % 4 {
        0 => value.to_string(),
        1 => format!("0x0_{value:x}"),
        2 => format!("0b{value:b}"),
        _ => format!("u32:{value}"),
    }
}

impl TypeGraph {
    /// Construct nested types using local alias chains and a qualified
    /// re-export.
    fn aliases(data: &[u8]) -> Self {
        let byte = |i| data.get(i).copied().unwrap_or(0);
        let variant = byte(0) % 22;
        let flags = byte(1);
        let signed = flags & 1 != 0;
        let width = byte(2) % 130;
        let sign = if signed { 's' } else { 'u' };
        let literal = dimension(width, byte(3));
        let (word, width, signed) = match (flags >> 1) % 5 {
            0 => (format!("{sign}N[{literal}]"), width, signed),
            1 => {
                let width = 1 + width % 64;
                (format!("{sign}{width}"), width, signed)
            }
            2 => ("bool".into(), 1, false),
            3 => (format!("bits[{literal}]"), width, false),
            _ => (format!("xN[{signed}][{literal}]"), width, signed),
        };
        let opposite = if signed { 'u' } else { 's' };
        let mut leaf = format!(
            "type Word = {word}; pub type Lane = Word; pub type Other = {opposite}N[{width}];\n"
        );
        let mut previous = "Lane".to_owned();
        for i in 0..usize::from(byte(4) % 6) {
            let step = byte(5 + i);
            let length = (step >> 3) % 5;
            let size = dimension(length, step >> 6);
            let ty = match step % 8 {
                0 => previous.clone(),
                1 => "()".into(),
                2 => format!("({previous},)"),
                3 => format!("{previous}[{size}]"),
                4 => format!("({previous}, Other)"),
                5 => format!("(Lane, {previous}[{size}], ())"),
                6 => format!("({previous},)[{size}]"),
                _ => {
                    // Keep each level to at most four copies of its child so
                    // five alias levels plus the facade fit BX's type-size
                    // limit.
                    let outer = if length <= 2 { 2 } else { 1 };
                    format!("{previous}[{size}][{outer}]")
                }
            };
            previous = format!("Level{i}");
            writeln!(leaf, "type {previous} = {ty};").unwrap();
        }
        writeln!(leaf, "pub type Payload = {previous};").unwrap();

        let mut relay = if flags & 32 == 0 {
            "import alias_shapes; pub type Relay = alias_shapes::Payload;\n".to_owned()
        } else {
            format!("type Word = {opposite}N[{width}]; pub type Relay = (Word, u3);\n")
        };
        let mut facade = String::from(
            r#"import alias_shapes as source;
import alias_relay as relay;
type Word = u7;
pub type Lane = source::Lane;
pub type Other = source::Other;
"#,
        );
        let payload = if flags & 64 == 0 {
            "source::Payload"
        } else {
            "relay::Relay"
        };
        writeln!(facade, "type Hidden = {payload};").unwrap();
        let facade_type = match byte(10) % 4 {
            0 => "Hidden".to_owned(),
            1 => "(Hidden,)".to_owned(),
            2 => format!("Hidden[{}]", dimension(byte(11) % 5, byte(12))),
            _ => "(Word, Hidden, source::Lane)".to_owned(),
        };
        writeln!(facade, "pub type Export = {facade_type};").unwrap();
        match variant {
            9 => facade.push_str("fn incompatible(x: u8) -> u16 { x }\n"),
            10 => leaf.push_str("type Malformed = Lane[MISSING_DIMENSION];\n"),
            12 => relay.push_str("type Unused = (Relay, Missing);\n"),
            13 => relay.push_str("type Unused = alias_shapes::Word;\n"),
            14 => leaf.push_str("type Early = Later; type Later = Lane;\n"),
            15 => leaf.push_str("type Duplicate = Lane; type Duplicate = Other;\n"),
            16 => relay.push_str("type Unused = absent::Relay;\n"),
            17 => leaf.push_str("import alias_facade;\n"),
            18 => relay.push_str("import alias_absent;\n"),
            19 => facade.push_str("type Unused = Unused;\n"),
            20 => leaf.push_str("type Unused = Payload\n"),
            21 => relay.push_str("type Unused Relay;\n"),
            _ => { /* Other variants exercise the exported layouts in the consumer. */ }
        }

        let input = match variant {
            8 => "Hidden",
            11 => "Missing",
            _ => "Export",
        };
        let direct = flags & 16 != 0;
        let consumer = |prefix: &str, source: fn(&str, &str, &str) -> String| {
            let (result, body) = match variant {
                6 => (format!("{prefix}Other"), "lane"),
                7 => (format!("({prefix}Export,)"), "x"),
                _ => (format!("{prefix}Export"), "x"),
            };
            source(
                &format!("x: {prefix}{input}, lane: {prefix}Lane"),
                &result,
                body,
            )
        };
        let (imports, prefix) = if direct {
            // Insert the possibly missing/private input once when it differs
            // from the public result type.
            let extra = if input == "Export" {
                String::new()
            } else {
                format!(", {input}")
            };
            (
                format!("use alias_facade::{{Export, Lane, Other{extra}}};"),
                "",
            )
        } else {
            ("use alias_facade;".into(), "alias_facade::")
        };
        let bx = format!("{imports}\n{}", consumer(prefix, bx_source));
        let dslx = format!(
            "import alias_facade;\n{}",
            consumer("alias_facade::", dslx_source)
        );
        Self {
            modules: [
                ("alias_shapes", leaf),
                ("alias_relay", relay),
                ("alias_facade", facade),
            ],
            bx,
            dslx,
            valid: variant < 6,
            // These samples also check the fallback for functions or constexpr
            // array dimensions in otherwise structural graphs.
            require_rust: !matches!(variant, 9 | 10),
            public_structs: Vec::new(),
        }
    }
}

/// Check shared source acceptance and complete input and result layouts.
pub fn check_imported_alias_layouts(data: &[u8]) -> Result<(), String> {
    TypeGraph::aliases(data).check()
}

#[cfg(test)]
mod tests {
    use super::check_imported_alias_layouts;

    #[test]
    fn compare_imported_alias_ports() -> Result<(), String> {
        // Variants 0 through 5 weight the same valid program in the fuzzer.
        for variant in std::iter::once(0).chain(6..22) {
            for flags in [0, 3, 4, 6, 9, 17, 64, 81, 96, 113] {
                check_imported_alias_layouts(&[variant, flags, 129, 1, 5, 1, 2, 6, 31, 5, 3])?;
            }
        }
        for width in [0, 1, 64, 65] {
            for radix in 0..4 {
                check_imported_alias_layouts(&[0, 1, width, radix, 3, 0, 2, 3, 0, 0, 2, 3, radix])?;
            }
        }
        Ok(())
    }

    #[test]
    fn largest_array_layers_fit_the_bx_type_size_limit() -> Result<(), String> {
        check_imported_alias_layouts(&[0, 0, 129, 0, 5, 39, 39, 39, 39, 39])?;
        // Five double-array layers around a 129-bit word, with an additional
        // four-element facade array. The tuple variant also adds a word and
        // a unit at every layer.
        for step in [39, 37] {
            check_imported_alias_layouts(&[0, 0, 129, 0, 5, step, step, step, step, step, 2, 4])?;
        }
        Ok(())
    }
}
