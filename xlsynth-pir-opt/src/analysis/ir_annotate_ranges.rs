// SPDX-License-Identifier: Apache-2.0

use std::cmp::Ordering;

use xlsynth::IrAnalysis;
use xlsynth_pir::{IrBits, IrFormatPreference};

use crate::analysis::ir_range_info::{Interval, IrRangeInfo};
use crate::analysis::known_bits::KnownBits;
use xlsynth_pir::ir;
use xlsynth_pir::ir_parser;

fn format_known_bits_binary(k: &KnownBits) -> String {
    let w = k.bit_count();
    let mut s = String::with_capacity(2 + w);
    s.push_str("0b");
    for i in (0..w).rev() {
        let known = k.mask().get_bit(i).unwrap_or(false);
        if !known {
            s.push('X');
            continue;
        }
        let bit = k.value().get_bit(i).unwrap_or(false);
        s.push(if bit { '1' } else { '0' });
    }
    s
}

fn format_irbits_unsigned_decimal(bits: &IrBits) -> String {
    bits.to_string_fmt(
        IrFormatPreference::UnsignedDecimal,
        /* include_bit_count= */ false,
    )
}

fn cmp_irbits_unsigned(a: &IrBits, b: &IrBits) -> Ordering {
    if a.ult(b) {
        Ordering::Less
    } else if b.ult(a) {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

fn format_intervals(intervals: &[Interval]) -> String {
    // Ensure deterministic output ordering regardless of libxls enumeration
    // order.
    let mut idxs: Vec<usize> = (0..intervals.len()).collect();
    idxs.sort_by(|&a, &b| {
        let lo_cmp = cmp_irbits_unsigned(&intervals[a].lo, &intervals[b].lo);
        if lo_cmp != Ordering::Equal {
            return lo_cmp;
        }
        cmp_irbits_unsigned(&intervals[a].hi, &intervals[b].hi)
    });

    let parts: Vec<String> = idxs
        .into_iter()
        .map(|i| {
            let it = &intervals[i];
            let lo = format_irbits_unsigned_decimal(&it.lo);
            let hi = format_irbits_unsigned_decimal(&it.hi);
            format!("({}, {})", lo, hi)
        })
        .collect();
    format!("[{}]", parts.join(", "))
}

fn make_node_comment(range_info: &IrRangeInfo, node: &ir::Node) -> Option<String> {
    let info = range_info.get(node.text_id)?;
    let intervals = info.intervals.as_ref()?;
    let known_bits = info.known_bits.as_ref()?;
    let range_str = format_intervals(intervals);
    let known_bits_str = format_known_bits_binary(known_bits);
    Some(format!(
        "range: {} known_bits: {}",
        range_str, known_bits_str
    ))
}

/// Reads an XLS IR *package* text and emits the same package, but with per-node
/// end-of-line comments for the designated top function showing interval ranges
/// and known-bits information from libxls analysis.
pub fn annotate_ranges_in_package_ir_text(
    ir_text: &str,
    top: Option<&str>,
) -> Result<String, String> {
    annotate_ranges_in_package_ir_text_with_format(ir_text, top, ir::IrFormat::XLS_COMPATIBLE)
}

/// Compute ranges on ordinary XLS nodes and annotate the requested output
/// using the original text IDs preserved by both extension lowerings.
pub fn annotate_ranges_in_package_ir_text_with_format(
    ir_text: &str,
    top: Option<&str>,
    format: ir::IrFormat,
) -> Result<String, String> {
    // Parse with PIR for formatting and to get stable node `text_id`s.
    let mut parser = ir_parser::Parser::new(ir_text);
    let mut output = parser
        .parse_and_validate_package()
        .map_err(|e| format!("PIR parse/validate failed: {e}"))?;

    let top_fn_name: String = match top {
        Some(name) => name.to_string(),
        None => {
            let pir_top = output.get_top_fn().ok_or_else(|| {
                "PIR package has no top function (top may be a block)".to_string()
            })?;
            pir_top.name.clone()
        }
    };

    // The default output already has the graph libxls needs. Otherwise,
    // analyze only the functions so unrelated PIR blocks remain intact.
    let mut analysis_package = (format != ir::IrFormat::XLS_COMPATIBLE).then(|| output.clone());
    output
        .prepare_for_emission(format)
        .map_err(|e| e.to_string())?;
    if let Some(package) = &mut analysis_package {
        package
            .members
            .retain(|m| matches!(m, ir::PackageMember::Function(_)));
        package.set_top_fn(&top_fn_name)?;
        package
            .prepare_for_emission(ir::IrFormat::XLS_COMPATIBLE)
            .map_err(|e| format!("preparing IR for libxls failed: {e}"))?;
    }
    let pir_package = analysis_package.as_ref().unwrap_or(&output);
    let pir_fn = pir_package
        .get_fn(&top_fn_name)
        .ok_or_else(|| format!("PIR package has no function named '{top_fn_name}'"))?;

    // Parse with xlsynth for libxls analysis.
    let lowered_ir_text = pir_package.to_string();
    let mut xlsynth_package = xlsynth::IrPackage::parse_ir(&lowered_ir_text, None)
        .map_err(|e| format!("xlsynth parse_ir failed: {e}"))?;
    xlsynth_package
        .set_top_by_name(&top_fn_name)
        .map_err(|e| format!("xlsynth set_top_by_name('{top_fn_name}') failed: {e}"))?;
    let analysis: IrAnalysis = xlsynth_package
        .create_ir_analysis()
        .map_err(|e| format!("xlsynth create_ir_analysis failed: {e}"))?;

    let range_info = IrRangeInfo::build_from_analysis(&analysis, pir_fn)
        .map_err(|e| format!("building IrRangeInfo failed: {e}"))?;

    Ok(ir::emit_package_with_fn_override(&output, |f, is_top| {
        if f.name != top_fn_name {
            return None;
        }
        Some(ir::emit_fn_with_node_comments_full(
            f,
            is_top,
            |func, nr| {
                let node = func.get_node(nr);
                make_node_comment(&range_info, node)
            },
        ))
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::ir::IrFormat;

    #[test]
    fn range_annotations_follow_the_original_result_in_each_format() {
        let source = r#"package arithmetic

top fn carry(x: bits[8] id=1, y: bits[8] id=2, cin: bits[1] id=3) -> bits[1] {
  ret r: bits[1] = ext_carry_out(x, y, cin, id=4)
}
"#;
        let default = annotate_ranges_in_package_ir_text(source, None).unwrap();
        let comment = |text: &str| {
            text.lines()
                .find(|line| line.starts_with("  ret r:"))
                .unwrap()
                .split_once("// range: ")
                .unwrap()
                .1
                .to_owned()
        };
        let package = ir_parser::Parser::new(source)
            .parse_and_verify_package()
            .unwrap();
        for format in [
            IrFormat::Pir,
            IrFormat::XLS_COMPATIBLE,
            IrFormat::XLS_COMPATIBLE_WITH_FFI,
        ] {
            let result =
                annotate_ranges_in_package_ir_text_with_format(source, None, format).unwrap();
            assert_eq!(comment(&result), comment(&default));
            let ir = ir_parser::Parser::new(&result)
                .parse_package_preserving_ffi_invokes()
                .unwrap();
            assert_eq!(ir.to_string(), package.emit_ir(format).unwrap());
        }
    }
}
