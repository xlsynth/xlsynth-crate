// SPDX-License-Identifier: Apache-2.0

//! Parser and emitter for XLS IR functions and blocks.

use std::collections::{BTreeMap, BTreeSet};

use crate::ffi_proto::parse_foreign_function_data;
use crate::ir::{
    self, ArrayTypeData, Block, BlockPort, BlockReset, FileTable, MemberType, PackageMember,
    operator_to_nary_op,
};
use crate::ir_node_env::{IrNodeEnv, NameOrId};
use crate::ir_utils::is_valid_package_name;
use crate::ir_verify;
use crate::math::ceil_log2;

/// Parses a single complete outer attribute for programmatic IR construction.
pub(crate) fn parse_outer_attribute(source: &str) -> Result<ir::OuterAttribute, ParseError> {
    let mut parser = Parser::new(source);
    let (kind, source) = parser.parse_attribute(AttributePosition::Outer)?;
    if !parser.at_eof() {
        return Err(ParseError::new(
            "unexpected text after outer attribute".to_string(),
        ));
    }
    Ok(ir::OuterAttribute::new(kind, source))
}

/// Decode the last inner provenance attribute, which XLS treats as the block's
/// origin.
///
/// Read the stored attribute text so package verification sees programmatic
/// edits to the attributes as well as origins parsed from source.
pub(crate) fn block_provenance(block: &Block) -> Result<Option<ir::BlockProvenance>, ParseError> {
    for source in block.inner_attrs.iter().rev() {
        let mut parser = Parser::new(source);
        if parser.pop_attribute_name(AttributePosition::Inner)? == "provenance" {
            let provenance = parser.parse_provenance_attribute()?;
            parser.drop_or_error("]")?;
            if !parser.at_eof() {
                return Err(ParseError::new(
                    "unexpected text after provenance attribute".into(),
                ));
            }
            return Ok(Some(provenance));
        }
    }
    Ok(None)
}

/// Remove all provenance attributes so an earlier origin cannot take effect.
pub(crate) fn strip_block_provenance(block: &mut Block) -> Result<(), ParseError> {
    for source in std::mem::take(&mut block.inner_attrs) {
        if Parser::new(&source).pop_attribute_name(AttributePosition::Inner)? != "provenance" {
            block.inner_attrs.push(source);
        }
    }
    Ok(())
}

pub fn parse_path_to_package(path: &std::path::Path) -> Result<ir::Package, ParseError> {
    let file_content = std::fs::read_to_string(path)
        .map_err(|e| ParseError::new(format!("failed to read file: {}", e)))?;
    let mut parser = Parser::new(&file_content);
    parser.parse_package()
}

/// Parses external XLS source or a native package dump into PIR, preserving FFI
/// invokes. Libxls resolves source syntax such as implicit node IDs.
pub fn parse_xls_ir_package(source: &str) -> Result<ir::Package, ParseError> {
    let (package, dump_files) = match xlsynth::IrPackage::parse_ir(source, None) {
        Ok(package) => (package, None),
        Err(error) => {
            // DumpIr can emit unescaped quotes in source filenames. Requote
            // its leading file table, keeping the member text for libxls to
            // parse and validate just as it would for ordinary source.
            let source_error = || ParseError::new(error.to_string());
            let mut dump = Parser::new(source);
            let header = dump
                .parse_xls_package_header()
                .map_err(|_| source_error())?;
            if header.file_table.id_to_path.is_empty() {
                return Err(source_error());
            }
            let mut quoted = header.to_string();
            quoted.extend(&dump.chars[dump.offset..]);
            let package =
                xlsynth::IrPackage::parse_ir(&quoted, None).map_err(|_| source_error())?;
            (package, Some(header.file_table))
        }
    };
    let mut package = Parser::new(&package.to_string()).parse_xls_package()?;
    if let Some(files) = dump_files {
        package.file_table = files;
    }
    Ok(package)
}

/// Parses a package from `path` and verifies the resulting IR.
pub fn parse_and_verify_path_to_package(
    path: &std::path::Path,
) -> Result<ir::Package, ParseOrValidateError> {
    let pkg = parse_path_to_package(path)?;
    ir_verify::verify_package(&pkg)?;
    Ok(pkg)
}

/// Compatibility name for [`parse_and_verify_path_to_package`].
pub fn parse_and_validate_path_to_package(
    path: &std::path::Path,
) -> Result<ir::Package, ParseOrValidateError> {
    parse_and_verify_path_to_package(path)
}

#[derive(Debug)]
pub struct ParseError {
    msg: String,
}

impl ParseError {
    fn new(msg: String) -> Self {
        Self { msg }
    }
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ParseError: {}", self.msg)
    }
}

/// Record a keyword argument and fail the node parse if the keyword was already
/// supplied.
fn set_node_attribute<T>(
    slot: &mut Option<T>,
    value: T,
    operator: &str,
    name: &str,
) -> Result<(), ParseError> {
    if slot.replace(value).is_some() {
        return Err(ParseError::new(format!(
            "duplicate {operator} {name} attribute"
        )));
    }
    Ok(())
}

/// Unified error for parse-and-validate helpers.
#[derive(Debug)]
pub enum ParseOrValidateError {
    Parse(ParseError),
    Validate(ir_verify::VerifyError),
}

impl std::fmt::Display for ParseOrValidateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ParseOrValidateError::Parse(e) => write!(f, "{}", e),
            ParseOrValidateError::Validate(e) => write!(f, "ValidationError: {}", e),
        }
    }
}

impl std::error::Error for ParseOrValidateError {}

impl From<ParseError> for ParseOrValidateError {
    fn from(e: ParseError) -> Self {
        ParseOrValidateError::Parse(e)
    }
}

impl From<ir_verify::VerifyError> for ParseOrValidateError {
    fn from(e: ir_verify::VerifyError) -> Self {
        ParseOrValidateError::Validate(e)
    }
}

impl FileTable {
    fn add(&mut self, id: usize, path: String) -> Result<(), ParseError> {
        match self.id_to_path.try_insert(id, path) {
            Err(std::collections::hash_map::OccupiedError { .. }) => Err(ParseError::new(format!(
                "file number {} already exists",
                id
            ))),
            Ok(_) => Ok(()),
        }
    }
}

pub struct Parser {
    chars: Vec<char>,
    offset: usize,
    options: ParseOptions,
}

/// Some XLS productions consume a quoted token verbatim, others C-unescape it.
enum StringEscapes {
    Verbatim,
    Decode,
    /// Ordinary PIR file path strings historically C-unescape with octal
    /// values taken modulo 256. Triple-quoted paths use XLS's verbatim syntax.
    FilePath,
}

/// Native dumps frame raw filenames with quotes and a newline, while PIR
/// text uses quoted string tokens.
#[derive(Clone, Copy)]
enum FilePathSyntax {
    XlsDump,
    Pir,
}

#[derive(Clone, Copy, Debug)]
pub struct ParseOptions {
    pub retain_pos_data: bool,
}

/// Inner attributes include a bang between the hash and the opening bracket.
#[derive(Clone, Copy)]
enum AttributePosition {
    Inner,
    Outer,
}

impl Default for ParseOptions {
    fn default() -> Self {
        Self {
            retain_pos_data: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum WrappedExtensionSpec {
    ExtCarryOut {
        width: usize,
    },
    ExtClz {
        input_width: usize,
        output_width: usize,
        offset: usize,
    },
    ExtNormalizeLeft {
        input_width: usize,
        normalized_bit_count: usize,
        shift_offset: usize,
        clz_bit_count: Option<usize>,
    },
    ExtMaskLow {
        output_width: usize,
        count_width: usize,
    },
    ExtNaryAdd {
        output_width: usize,
        operand_widths: Vec<usize>,
        operand_signed: Vec<bool>,
        operand_negated: Vec<bool>,
        arch: Option<ir::ExtNaryAddArchitecture>,
    },
    ExtPrioEncode {
        input_width: usize,
        lsb_prio: bool,
    },
}

pub(crate) const PIR_EXTENSION_MARKER: &str = "xlsynth_pir_ext=";

fn parse_wrapped_extension_spec_from_template(
    template: &str,
) -> Result<Option<WrappedExtensionSpec>, ParseError> {
    let Some(marker_start) = template.find(PIR_EXTENSION_MARKER) else {
        return Ok(None);
    };
    let metadata_end = template[marker_start..]
        .find("*/")
        .map(|offset| marker_start + offset)
        .ok_or_else(|| {
            ParseError::new("unterminated xlsynth_pir_ext metadata comment".to_string())
        })?;
    let metadata = &template[marker_start..metadata_end];

    let mut fields: BTreeMap<&str, &str> = BTreeMap::new();
    for part in metadata.split(';') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (key, value) = trimmed.split_once('=').ok_or_else(|| {
            ParseError::new(format!(
                "malformed xlsynth_pir_ext metadata field {:?} in template {:?}",
                trimmed, template
            ))
        })?;
        fields.insert(key.trim(), value.trim());
    }

    let op = fields
        .get("xlsynth_pir_ext")
        .copied()
        .ok_or_else(|| ParseError::new("missing xlsynth_pir_ext op kind".to_string()))?;
    match op {
        "ext_carry_out" => {
            let width = fields.get("width").copied().ok_or_else(|| {
                ParseError::new("missing width for ext_carry_out metadata".to_string())
            })?;
            let width = parse_wrapped_extension_usize_field(width, "ext_carry_out", "width")?;
            Ok(Some(WrappedExtensionSpec::ExtCarryOut { width }))
        }
        "ext_nary_add" => {
            let output_width = fields.get("out_width").copied().ok_or_else(|| {
                ParseError::new("missing out_width for ext_nary_add metadata".to_string())
            })?;
            let output_width =
                parse_wrapped_extension_usize_field(output_width, "ext_nary_add", "out_width")?;
            let operand_widths = match fields.get("operand_widths").copied() {
                Some(operand_widths_text) if !operand_widths_text.is_empty() => operand_widths_text
                    .split(',')
                    .map(|width| {
                        parse_wrapped_extension_usize_field(width, "ext_nary_add", "operand width")
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                Some(_) | None => Vec::new(),
            };
            let operand_signed = parse_bool_list_field(
                fields.get("operand_signed").copied().ok_or_else(|| {
                    ParseError::new("missing operand_signed for ext_nary_add metadata".to_string())
                })?,
                "operand_signed",
            )?;
            let operand_negated = parse_bool_list_field(
                fields.get("operand_negated").copied().ok_or_else(|| {
                    ParseError::new("missing operand_negated for ext_nary_add metadata".to_string())
                })?,
                "operand_negated",
            )?;
            let arch = fields
                .get("arch")
                .copied()
                .map(|value| {
                    ir::ExtNaryAddArchitecture::from_ir_identifier(value).map_err(ParseError::new)
                })
                .transpose()?;
            Ok(Some(WrappedExtensionSpec::ExtNaryAdd {
                output_width,
                operand_widths,
                operand_signed,
                operand_negated,
                arch,
            }))
        }
        "ext_clz" => {
            let input_width = fields
                .get("width")
                .copied()
                .ok_or_else(|| ParseError::new("missing width for ext_clz metadata".to_string()))?;
            let input_width = parse_wrapped_extension_usize_field(input_width, "ext_clz", "width")?;
            let output_width = fields.get("out_width").copied().ok_or_else(|| {
                ParseError::new("missing out_width for ext_clz metadata".to_string())
            })?;
            let output_width =
                parse_wrapped_extension_usize_field(output_width, "ext_clz", "out_width")?;
            let offset = fields.get("offset").copied().ok_or_else(|| {
                ParseError::new("missing offset for ext_clz metadata".to_string())
            })?;
            let offset = parse_wrapped_extension_usize_field(offset, "ext_clz", "offset")?;
            Ok(Some(WrappedExtensionSpec::ExtClz {
                input_width,
                output_width,
                offset,
            }))
        }
        "ext_normalize_left" => {
            let input_width = fields.get("width").copied().ok_or_else(|| {
                ParseError::new("missing width for ext_normalize_left metadata".to_string())
            })?;
            let input_width =
                parse_wrapped_extension_usize_field(input_width, "ext_normalize_left", "width")?;
            let normalized_bit_count =
                fields.get("normalized_width").copied().ok_or_else(|| {
                    ParseError::new(
                        "missing normalized_width for ext_normalize_left metadata".to_string(),
                    )
                })?;
            let normalized_bit_count = parse_wrapped_extension_usize_field(
                normalized_bit_count,
                "ext_normalize_left",
                "normalized_width",
            )?;
            let shift_offset = fields.get("shift_offset").copied().ok_or_else(|| {
                ParseError::new("missing shift_offset for ext_normalize_left metadata".to_string())
            })?;
            let shift_offset = parse_wrapped_extension_usize_field(
                shift_offset,
                "ext_normalize_left",
                "shift_offset",
            )?;
            let clz_bit_count = fields
                .get("clz_width")
                .copied()
                .map(|clz_bit_count| {
                    parse_wrapped_extension_usize_field(
                        clz_bit_count,
                        "ext_normalize_left",
                        "clz_width",
                    )
                })
                .transpose()?;
            Ok(Some(WrappedExtensionSpec::ExtNormalizeLeft {
                input_width,
                normalized_bit_count,
                shift_offset,
                clz_bit_count,
            }))
        }
        "ext_mask_low" => {
            let output_width = fields.get("out_width").copied().ok_or_else(|| {
                ParseError::new("missing out_width for ext_mask_low metadata".to_string())
            })?;
            let output_width =
                parse_wrapped_extension_usize_field(output_width, "ext_mask_low", "out_width")?;
            let count_width = fields.get("count_width").copied().ok_or_else(|| {
                ParseError::new("missing count_width for ext_mask_low metadata".to_string())
            })?;
            let count_width =
                parse_wrapped_extension_usize_field(count_width, "ext_mask_low", "count_width")?;
            Ok(Some(WrappedExtensionSpec::ExtMaskLow {
                output_width,
                count_width,
            }))
        }
        "ext_prio_encode" => {
            let input_width = fields.get("width").copied().ok_or_else(|| {
                ParseError::new("missing width for ext_prio_encode metadata".to_string())
            })?;
            let input_width =
                parse_wrapped_extension_usize_field(input_width, "ext_prio_encode", "width")?;
            let lsb_prio =
                Parser::parse_bool_literal(fields.get("lsb_prio").copied().ok_or_else(|| {
                    ParseError::new("missing lsb_prio for ext_prio_encode metadata".to_string())
                })?)?;
            Ok(Some(WrappedExtensionSpec::ExtPrioEncode {
                input_width,
                lsb_prio,
            }))
        }
        other => Err(ParseError::new(format!(
            "unsupported xlsynth_pir_ext op kind {:?}",
            other
        ))),
    }
}

/// Parses extension op metadata width fields emitted by DSLX `extern_verilog`.
///
/// Extension ops may be serialized into XLS IR as verilog FFI function
/// wrappers. The metadata on these functions may include numbers in verilog
/// format. This function handles such formats.
fn parse_wrapped_extension_usize_field(
    text: &str,
    op_name: &str,
    field_name: &str,
) -> Result<usize, ParseError> {
    if let Ok(value) = text.parse::<usize>() {
        return Ok(value);
    }

    let Some((width_text, base_and_digits)) = text.split_once('\'') else {
        return Err(ParseError::new(format!(
            "invalid {op_name} {field_name}: {text:?}"
        )));
    };
    let width_text = width_text.strip_suffix('\\').unwrap_or(width_text);
    let _literal_width = width_text.parse::<usize>().map_err(|e| {
        ParseError::new(format!("invalid {op_name} {field_name} literal width: {e}"))
    })?;

    let base_and_digits = base_and_digits
        .strip_prefix(['s', 'S'])
        .unwrap_or(base_and_digits);
    let mut chars = base_and_digits.chars();
    let Some(base_char) = chars.next() else {
        return Err(ParseError::new(format!(
            "invalid {op_name} {field_name}: {text:?}"
        )));
    };
    let radix = match base_char {
        'b' | 'B' => 2,
        'o' | 'O' => 8,
        'd' | 'D' => 10,
        'h' | 'H' => 16,
        _ => {
            return Err(ParseError::new(format!(
                "invalid {op_name} {field_name} literal base: {text:?}"
            )));
        }
    };
    let normalized_digits = chars.as_str().replace('_', "");
    usize::from_str_radix(&normalized_digits, radix)
        .map_err(|e| ParseError::new(format!("invalid {op_name} {field_name}: {e}")))
}

fn parse_bool_list_field(value: &str, field_name: &str) -> Result<Vec<bool>, ParseError> {
    if value.is_empty() {
        return Ok(Vec::new());
    }
    value
        .split(',')
        .map(Parser::parse_bool_literal)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| ParseError::new(format!("invalid {} entry: {}", field_name, e.msg)))
}

fn canonicalize_wrapped_extension_helper_spec(
    f: &ir::Fn,
    spec: WrappedExtensionSpec,
) -> Result<WrappedExtensionSpec, ParseError> {
    match spec {
        WrappedExtensionSpec::ExtCarryOut { width } => {
            if f.params.len() != 3
                || f.get_param(0).ty != ir::Type::Bits(width)
                || f.get_param(1).ty != ir::Type::Bits(width)
                || f.get_param(2).ty != ir::Type::Bits(1)
                || f.ret_ty != ir::Type::Bits(1)
            {
                return Err(ParseError::new(format!(
                    "ffi wrapper helper '{}' does not match ext_carry_out signature for width {}",
                    f.name, width
                )));
            }
            Ok(WrappedExtensionSpec::ExtCarryOut { width })
        }
        WrappedExtensionSpec::ExtNaryAdd {
            output_width,
            operand_widths,
            operand_signed,
            operand_negated,
            arch,
        } => {
            let helper_operand_widths = f.param_nodes()
                .map(|param| match param.ty {
                    ir::Type::Bits(width) => Ok(width),
                    ref other => Err(ParseError::new(format!(
                        "ffi wrapper helper '{}' ext_nary_add operand '{}' must be bits-typed, got {}",
                        f.name, param.param_name(), other
                    ))),
                })
                .collect::<Result<Vec<_>, _>>()?;
            if f.ret_ty != ir::Type::Bits(output_width) {
                return Err(ParseError::new(format!(
                    "ffi wrapper helper '{}' does not match ext_nary_add result width {}",
                    f.name, output_width
                )));
            }
            if !operand_widths.is_empty() && operand_widths != helper_operand_widths {
                return Err(ParseError::new(format!(
                    "ffi wrapper helper '{}' does not match ext_nary_add signature for output width {} and operand widths {:?}",
                    f.name, output_width, operand_widths
                )));
            }
            let operand_signed = if operand_signed.len() == helper_operand_widths.len() {
                operand_signed
            } else {
                return Err(ParseError::new(format!(
                    "ffi wrapper helper '{}' ext_nary_add operand_signed length {} did not match operand count {}",
                    f.name,
                    operand_signed.len(),
                    helper_operand_widths.len()
                )));
            };
            let operand_negated = if operand_negated.len() == helper_operand_widths.len() {
                operand_negated
            } else {
                return Err(ParseError::new(format!(
                    "ffi wrapper helper '{}' ext_nary_add operand_negated length {} did not match operand count {}",
                    f.name,
                    operand_negated.len(),
                    helper_operand_widths.len()
                )));
            };
            Ok(WrappedExtensionSpec::ExtNaryAdd {
                output_width,
                operand_widths: helper_operand_widths,
                operand_signed,
                operand_negated,
                arch,
            })
        }
        WrappedExtensionSpec::ExtClz {
            input_width,
            output_width,
            offset,
        } => {
            let expected_ret_ty = ir::Type::Bits(output_width);
            if f.params.len() != 1
                || f.get_param(0).ty != ir::Type::Bits(input_width)
                || f.ret_ty != expected_ret_ty
            {
                return Err(ParseError::new(format!(
                    "ffi wrapper helper '{}' does not match ext_clz signature for width {}, out_width {}, offset {}",
                    f.name, input_width, output_width, offset
                )));
            }
            Ok(WrappedExtensionSpec::ExtClz {
                input_width,
                output_width,
                offset,
            })
        }
        WrappedExtensionSpec::ExtNormalizeLeft {
            input_width,
            normalized_bit_count,
            shift_offset,
            clz_bit_count,
        } => {
            let expected_ret_ty =
                ir::ext_normalize_left_result_type(normalized_bit_count, clz_bit_count);
            if f.params.len() != 1
                || f.get_param(0).ty != ir::Type::Bits(input_width)
                || f.ret_ty != expected_ret_ty
            {
                return Err(ParseError::new(format!(
                    "ffi wrapper helper '{}' does not match ext_normalize_left signature for width {}, normalized width {}, shift offset {}, clz width {:?}",
                    f.name, input_width, normalized_bit_count, shift_offset, clz_bit_count
                )));
            }
            Ok(WrappedExtensionSpec::ExtNormalizeLeft {
                input_width,
                normalized_bit_count,
                shift_offset,
                clz_bit_count,
            })
        }
        WrappedExtensionSpec::ExtMaskLow {
            output_width,
            count_width,
        } => {
            if f.params.len() != 1
                || f.get_param(0).ty != ir::Type::Bits(count_width)
                || f.ret_ty != ir::Type::Bits(output_width)
            {
                return Err(ParseError::new(format!(
                    "ffi wrapper helper '{}' does not match ext_mask_low signature for output width {} and count width {}",
                    f.name, output_width, count_width
                )));
            }
            Ok(WrappedExtensionSpec::ExtMaskLow {
                output_width,
                count_width,
            })
        }
        WrappedExtensionSpec::ExtPrioEncode {
            input_width,
            lsb_prio,
        } => {
            let expected_ret_ty = ir::Type::Bits(ceil_log2(input_width.saturating_add(1)));
            if f.params.len() != 1
                || f.get_param(0).ty != ir::Type::Bits(input_width)
                || f.ret_ty != expected_ret_ty
            {
                return Err(ParseError::new(format!(
                    "ffi wrapper helper '{}' does not match ext_prio_encode signature for width {}",
                    f.name, input_width
                )));
            }
            Ok(WrappedExtensionSpec::ExtPrioEncode {
                input_width,
                lsb_prio,
            })
        }
    }
}

fn convert_ffi_invokes_to_extension_ops_in_graph(
    f: &mut ir::NodeGraph,
    wrappers: &BTreeMap<String, WrappedExtensionSpec>,
) -> Result<(), ParseError> {
    for idx in 0..f.nodes.len() {
        let payload = f.nodes[idx].payload.clone();
        let ir::NodePayload::Invoke { to_apply, operands } = payload else {
            continue;
        };
        let Some(spec) = wrappers.get(&to_apply).cloned() else {
            continue;
        };
        let operand_tys: Vec<ir::Type> = operands
            .iter()
            .map(|operand| f.get_node_ty(*operand).clone())
            .collect();
        match spec {
            WrappedExtensionSpec::ExtCarryOut { width } => {
                if operands.len() != 3 {
                    return Err(ParseError::new(format!(
                        "invoke of wrapped ext_carry_out helper '{}' expected 3 operands, got {}",
                        to_apply,
                        operands.len()
                    )));
                }
                let expected_ty = ir::Type::Bits(1);
                if f.nodes[idx].ty != expected_ty {
                    return Err(ParseError::new(format!(
                        "invoke of wrapped ext_carry_out helper '{}' had type {}, expected {}",
                        to_apply, f.nodes[idx].ty, expected_ty
                    )));
                }
                let expected_operand_tys = [
                    ir::Type::Bits(width),
                    ir::Type::Bits(width),
                    ir::Type::Bits(1),
                ];
                for (operand_idx, (got_ty, expected_operand_ty)) in operand_tys
                    .iter()
                    .zip(expected_operand_tys.iter())
                    .enumerate()
                {
                    if got_ty != expected_operand_ty {
                        return Err(ParseError::new(format!(
                            "invoke of wrapped ext_carry_out helper '{}' operand {} had type {}, expected {}",
                            to_apply, operand_idx, got_ty, expected_operand_ty
                        )));
                    }
                }
                f.nodes[idx].payload = ir::NodePayload::ExtCarryOut {
                    lhs: operands[0],
                    rhs: operands[1],
                    c_in: operands[2],
                };
            }
            WrappedExtensionSpec::ExtClz {
                input_width,
                output_width,
                offset,
            } => {
                if operands.len() != 1 {
                    return Err(ParseError::new(format!(
                        "invoke of wrapped ext_clz helper '{}' expected 1 operand, got {}",
                        to_apply,
                        operands.len()
                    )));
                }
                let expected_ty = ir::Type::Bits(output_width);
                if f.nodes[idx].ty != expected_ty {
                    return Err(ParseError::new(format!(
                        "invoke of wrapped ext_clz helper '{}' had type {}, expected {}",
                        to_apply, f.nodes[idx].ty, expected_ty
                    )));
                }
                let expected_operand_ty = ir::Type::Bits(input_width);
                if operand_tys[0] != expected_operand_ty {
                    return Err(ParseError::new(format!(
                        "invoke of wrapped ext_clz helper '{}' operand 0 had type {}, expected {}",
                        to_apply, operand_tys[0], expected_operand_ty
                    )));
                }
                f.nodes[idx].payload = ir::NodePayload::ExtClz {
                    arg: operands[0],
                    offset,
                    new_bit_count: output_width,
                };
            }
            WrappedExtensionSpec::ExtNormalizeLeft {
                input_width,
                normalized_bit_count,
                shift_offset,
                clz_bit_count,
            } => {
                if operands.len() != 1 {
                    return Err(ParseError::new(format!(
                        "invoke of wrapped ext_normalize_left helper '{}' expected 1 operand, got {}",
                        to_apply,
                        operands.len()
                    )));
                }
                let expected_ty =
                    ir::ext_normalize_left_result_type(normalized_bit_count, clz_bit_count);
                if f.nodes[idx].ty != expected_ty {
                    return Err(ParseError::new(format!(
                        "invoke of wrapped ext_normalize_left helper '{}' had type {}, expected {}",
                        to_apply, f.nodes[idx].ty, expected_ty
                    )));
                }
                let expected_operand_ty = ir::Type::Bits(input_width);
                if operand_tys[0] != expected_operand_ty {
                    return Err(ParseError::new(format!(
                        "invoke of wrapped ext_normalize_left helper '{}' operand 0 had type {}, expected {}",
                        to_apply, operand_tys[0], expected_operand_ty
                    )));
                }
                f.nodes[idx].payload = ir::NodePayload::ExtNormalizeLeft {
                    arg: operands[0],
                    shift_offset,
                    normalized_bit_count,
                    clz_bit_count,
                };
            }
            WrappedExtensionSpec::ExtMaskLow {
                output_width,
                count_width,
            } => {
                if operands.len() != 1 {
                    return Err(ParseError::new(format!(
                        "invoke of wrapped ext_mask_low helper '{}' expected 1 operand, got {}",
                        to_apply,
                        operands.len()
                    )));
                }
                let expected_ty = ir::Type::Bits(output_width);
                if f.nodes[idx].ty != expected_ty {
                    return Err(ParseError::new(format!(
                        "invoke of wrapped ext_mask_low helper '{}' had type {}, expected {}",
                        to_apply, f.nodes[idx].ty, expected_ty
                    )));
                }
                let expected_operand_ty = ir::Type::Bits(count_width);
                if operand_tys[0] != expected_operand_ty {
                    return Err(ParseError::new(format!(
                        "invoke of wrapped ext_mask_low helper '{}' operand 0 had type {}, expected {}",
                        to_apply, operand_tys[0], expected_operand_ty
                    )));
                }
                f.nodes[idx].payload = ir::NodePayload::ExtMaskLow { count: operands[0] };
            }
            WrappedExtensionSpec::ExtNaryAdd {
                output_width,
                operand_widths,
                operand_signed,
                operand_negated,
                arch,
            } => {
                if operands.len() != operand_widths.len() {
                    return Err(ParseError::new(format!(
                        "invoke of wrapped ext_nary_add helper '{}' expected {} operands, got {}",
                        to_apply,
                        operand_widths.len(),
                        operands.len()
                    )));
                }
                let expected_ty = ir::Type::Bits(output_width);
                if f.nodes[idx].ty != expected_ty {
                    return Err(ParseError::new(format!(
                        "invoke of wrapped ext_nary_add helper '{}' had type {}, expected {}",
                        to_apply, f.nodes[idx].ty, expected_ty
                    )));
                }
                for (operand_idx, (got_ty, expected_width)) in
                    operand_tys.iter().zip(operand_widths.iter()).enumerate()
                {
                    let expected_operand_ty = ir::Type::Bits(*expected_width);
                    if *got_ty != expected_operand_ty {
                        return Err(ParseError::new(format!(
                            "invoke of wrapped ext_nary_add helper '{}' operand {} had type {}, expected {}",
                            to_apply, operand_idx, got_ty, expected_operand_ty
                        )));
                    }
                }
                let terms = operands
                    .into_iter()
                    .zip(operand_signed.into_iter())
                    .zip(operand_negated.into_iter())
                    .map(|((operand, signed), negated)| ir::ExtNaryAddTerm {
                        operand,
                        signed,
                        negated,
                    })
                    .collect();
                f.nodes[idx].payload = ir::NodePayload::ExtNaryAdd { terms, arch };
            }
            WrappedExtensionSpec::ExtPrioEncode {
                input_width,
                lsb_prio,
            } => {
                if operands.len() != 1 {
                    return Err(ParseError::new(format!(
                        "invoke of wrapped ext_prio_encode helper '{}' expected 1 operand, got {}",
                        to_apply,
                        operands.len()
                    )));
                }
                let expected_ty = ir::Type::Bits(ceil_log2(input_width.saturating_add(1)));
                if f.nodes[idx].ty != expected_ty {
                    return Err(ParseError::new(format!(
                        "invoke of wrapped ext_prio_encode helper '{}' had type {}, expected {}",
                        to_apply, f.nodes[idx].ty, expected_ty
                    )));
                }
                let expected_operand_ty = ir::Type::Bits(input_width);
                if operand_tys[0] != expected_operand_ty {
                    return Err(ParseError::new(format!(
                        "invoke of wrapped ext_prio_encode helper '{}' operand 0 had type {}, expected {}",
                        to_apply, operand_tys[0], expected_operand_ty
                    )));
                }
                f.nodes[idx].payload = ir::NodePayload::ExtPrioEncode {
                    arg: operands[0],
                    lsb_prio,
                };
            }
        }
    }
    for node in &f.nodes {
        if let ir::NodePayload::CountedFor { body, .. } = &node.payload {
            if wrappers.contains_key(body) {
                let node_name = node
                    .name
                    .clone()
                    .unwrap_or_else(|| format!("counted_for.{}", node.text_id));
                return Err(ParseError::new(format!(
                    "wrapped extension helper '{}' is referenced from counted_for body by node '{}' in '{}'",
                    body, node_name, f.name
                )));
            }
        }
    }
    Ok(())
}

/// Lift generated extension helpers after parsing either PIR or an XLS dump.
pub(crate) fn convert_ffi_invokes_to_extension_ops(
    pkg: &mut ir::Package,
) -> Result<(), ParseError> {
    let mut wrappers: BTreeMap<String, WrappedExtensionSpec> = BTreeMap::new();
    for member in &pkg.members {
        let PackageMember::Function(f) = member else {
            continue;
        };
        let Some(template) = f.ffi_proto().and_then(|ffi| ffi.code_template.as_deref()) else {
            continue;
        };
        let Ok(template) = std::str::from_utf8(template) else {
            // PIR extension helpers have textual templates. Preserve a binary
            // template and its invocations as an ordinary foreign function.
            continue;
        };
        let Some(spec) = parse_wrapped_extension_spec_from_template(template)? else {
            continue;
        };
        let spec = canonicalize_wrapped_extension_helper_spec(f, spec)?;
        wrappers.insert(f.name.clone(), spec);
    }
    if wrappers.is_empty() {
        return Ok(());
    }

    for member in &mut pkg.members {
        convert_ffi_invokes_to_extension_ops_in_graph(member.graph_mut(), &wrappers)?;
    }

    if let Some((top_name, MemberType::Function)) = &pkg.top {
        if wrappers.contains_key(top_name) {
            return Err(ParseError::new(format!(
                "top function '{}' is a wrapped extension helper and cannot be lifted away",
                top_name
            )));
        }
    }

    remove_unreferenced_wrappers(pkg, &wrappers);
    Ok(())
}

/// Drops lifted wrappers unless a surviving map or extern instance needs their
/// declaration.
fn remove_unreferenced_wrappers(
    pkg: &mut ir::Package,
    wrappers: &BTreeMap<String, WrappedExtensionSpec>,
) {
    let mut unreferenced = BTreeMap::new();
    let mut worklist = Vec::new();
    for (index, member) in pkg.members.iter().enumerate() {
        match member {
            PackageMember::Function(f) if wrappers.contains_key(&f.name) => {
                unreferenced.insert(f.name.clone(), index);
            }
            _ => worklist.push(index),
        }
    }

    // Maps and external instances still need the original declaration. A
    // retained wrapper's fallback graph can in turn map another wrapper.
    while let Some(index) = worklist.pop() {
        let member = &pkg.members[index];
        let mut retain_target = |name: &str| {
            if let Some(target) = unreferenced.remove(name) {
                worklist.push(target);
            }
        };
        for node in &member.graph().nodes {
            if let ir::NodePayload::Map { to_apply, .. } = &node.payload {
                retain_target(to_apply);
            }
        }
        if let PackageMember::Block(block) = member {
            for inst in &block.instantiations {
                if inst.kind == ir::InstantiationKind::Extern {
                    retain_target(&inst.block);
                }
            }
        }
    }
    pkg.members.retain(|member| match member {
        PackageMember::Function(f) => !unreferenced.contains_key(&f.name),
        PackageMember::Block(_) => true,
    });
}

impl Parser {
    pub fn new(input: &str) -> Self {
        Self::new_with_options(input, ParseOptions::default())
    }

    pub fn new_with_options(input: &str, options: ParseOptions) -> Self {
        Self {
            chars: input.chars().collect(),
            offset: 0,
            options,
        }
    }

    fn rest(&self) -> String {
        self.chars[self.offset..].iter().collect::<String>()
    }

    fn rest_of_line(&self) -> String {
        let rest = self.rest();
        if let Some(pos) = rest.find('\n') {
            rest[..pos].to_string()
        } else {
            rest
        }
    }

    fn current_line(&self) -> String {
        let mut start = 0;
        for i in (0..self.offset).rev() {
            if self.chars[i] == '\n' {
                start = i + 1;
                break;
            }
        }
        let mut end = self.chars.len();
        for i in self.offset..self.chars.len() {
            if self.chars[i] == '\n' {
                end = i;
                break;
            }
        }
        self.chars[start..end].iter().collect::<String>()
    }

    fn at_eof(&mut self) -> bool {
        self.drop_whitespace_and_comments();
        self.offset >= self.chars.len()
    }

    /// Drops a "//" style comment if one is present at the current
    /// offset. Returns `true` if a comment was found and removed, `false`
    /// otherwise.
    fn drop_comment(&mut self) -> bool {
        if self.peek_is("//") {
            // Consume the two '/' characters.
            self.dropc().unwrap();
            self.dropc().unwrap();
            // Skip until end of line or EOF.
            while let Some(c) = self.peekc() {
                self.dropc().unwrap();
                if c == '\n' {
                    break;
                }
            }
            true
        } else {
            false
        }
    }

    /// Repeatedly removes whitespace and "//" comments so that parsing can
    /// resume at the next significant token.
    fn drop_whitespace_and_comments(&mut self) {
        loop {
            // First remove any leading whitespace.
            self.drop_whitespace();
            // Then, if a comment follows, remove it and iterate to drop any
            // whitespace that may come after the comment's terminating newline.
            if !self.drop_comment() {
                break;
            }
        }
    }

    fn drop_whitespace(&mut self) {
        // Consume only ASCII whitespace characters: space, tab, CR, LF.
        while let Some(c) = self.peekc() {
            if c == ' ' || c == '\t' || c == '\r' || c == '\n' {
                self.dropc().unwrap();
            } else {
                break;
            }
        }
    }

    fn peekc(&self) -> Option<char> {
        self.chars.get(self.offset).copied()
    }

    fn popc(&mut self) -> Option<char> {
        let c = self.peekc();
        self.offset += 1;
        c
    }

    fn dropc(&mut self) -> Result<(), ParseError> {
        if let Some(_c) = self.popc() {
            Ok(())
        } else {
            Err(ParseError::new("expected character".to_string()))
        }
    }

    fn pop_identifier_or_error(&mut self, ctx: &str) -> Result<String, ParseError> {
        self.drop_whitespace_and_comments();
        let mut identifier = String::new();
        while let Some(c) = self.peekc() {
            if identifier.is_empty() {
                let is_valid_start = Self::is_ident_start(c);
                if !is_valid_start {
                    return Err(ParseError::new(format!(
                        "in {} expected identifier, got {:?}; rest_of_line: {:?}",
                        ctx,
                        c,
                        self.rest_of_line()
                    )));
                }
                self.dropc()?;
                identifier.push(c);
            } else {
                let is_valid_rest = Self::is_ident_rest(c);
                if !is_valid_rest {
                    return Ok(identifier);
                }
                self.dropc()?;
                identifier.push(c);
            }
        }
        if identifier.is_empty() {
            return Err(ParseError::new(format!(
                "in {} expected identifier, got EOF",
                ctx
            )));
        }
        Ok(identifier)
    }

    fn pop_string_or_error(&mut self) -> Result<String, ParseError> {
        self.pop_quoted_string(StringEscapes::Decode)
    }

    fn pop_quoted_string(&mut self, escapes: StringEscapes) -> Result<String, ParseError> {
        String::from_utf8(self.pop_quoted_bytes(escapes)?)
            .map_err(|_| ParseError::new("quoted string is not valid UTF-8".to_string()))
    }

    /// Consumes one quoted token, including escaped delimiters and multiline
    /// triple quotes.
    fn pop_quoted_bytes(&mut self, escapes: StringEscapes) -> Result<Vec<u8>, ParseError> {
        let delimiter = if self.try_drop("\"\"\"") {
            "\"\"\""
        } else {
            self.drop_or_error("\"")?;
            "\""
        };
        let mut bytes = Vec::new();
        while !self.peek_is(delimiter) {
            let c = self
                .popc()
                .ok_or_else(|| ParseError::new("unterminated quoted string".into()))?;
            if delimiter == "\"" && c == '\n' {
                return Err(ParseError::new("unterminated quoted string".to_string()));
            }
            let literal = if c == '\\' {
                match escapes {
                    StringEscapes::Decode | StringEscapes::FilePath => {
                        let truncate_octal = matches!(escapes, StringEscapes::FilePath);
                        bytes.extend(self.pop_c_escape_bytes_or_error(truncate_octal)?);
                        continue;
                    }
                    StringEscapes::Verbatim => {
                        bytes.push(b'\\');
                        self.popc().ok_or_else(|| {
                            ParseError::new("unterminated quoted string escape".into())
                        })?
                    }
                }
            } else {
                c
            };
            let mut utf8 = [0; 4];
            bytes.extend_from_slice(literal.encode_utf8(&mut utf8).as_bytes());
        }
        self.offset += delimiter.len();
        Ok(bytes)
    }

    /// Decodes one C-style string escape into bytes.
    fn pop_c_escape_bytes_or_error(&mut self, truncate_octal: bool) -> Result<Vec<u8>, ParseError> {
        let c = self
            .popc()
            .ok_or_else(|| ParseError::new("unterminated quoted string escape".to_string()))?;
        let bytes = match c {
            'a' => vec![b'\x07'],
            'b' => vec![b'\x08'],
            'f' => vec![b'\x0c'],
            'n' => vec![b'\n'],
            'r' => vec![b'\r'],
            't' => vec![b'\t'],
            'v' => vec![b'\x0b'],
            '\\' => vec![b'\\'],
            '\'' => vec![b'\''],
            '"' => vec![b'"'],
            '?' => vec![b'?'],
            '0'..='7' => {
                let mut value = c.to_digit(8).unwrap();
                for _ in 0..2 {
                    let Some(next) = self.peekc() else {
                        break;
                    };
                    let Some(digit) = next.to_digit(8) else {
                        break;
                    };
                    self.dropc()?;
                    value = value * 8 + digit;
                }
                if value > u8::MAX as u32 && !truncate_octal {
                    return Err(ParseError::new(
                        "octal quoted string escape exceeds one byte".into(),
                    ));
                }
                vec![value as u8]
            }
            'x' | 'X' => vec![self.pop_hex_escape_byte_or_error()?],
            'u' => self.pop_unicode_escape_bytes_or_error(4)?,
            'U' => self.pop_unicode_escape_bytes_or_error(8)?,
            _ => {
                return Err(ParseError::new(format!(
                    "invalid quoted string escape: \\{c}"
                )));
            }
        };
        Ok(bytes)
    }

    /// Pops a greedy hexadecimal byte escape such as `\x41`.
    fn pop_hex_escape_byte_or_error(&mut self) -> Result<u8, ParseError> {
        let mut value = 0u32;
        let mut saw_digit = false;
        while let Some(c) = self.peekc() {
            let Some(digit) = c.to_digit(16) else {
                break;
            };
            self.dropc()?;
            saw_digit = true;
            value = value
                .checked_mul(16)
                .and_then(|v| v.checked_add(digit))
                .filter(|v| *v <= u8::MAX as u32)
                .ok_or_else(|| {
                    ParseError::new("hex quoted string escape exceeds one byte".to_string())
                })?;
        }
        if !saw_digit {
            return Err(ParseError::new(
                "hex quoted string escape requires at least one digit".to_string(),
            ));
        }
        Ok(value as u8)
    }

    /// Pops an exact-width Unicode escape and returns the encoded code point.
    fn pop_unicode_escape_bytes_or_error(
        &mut self,
        digit_count: usize,
    ) -> Result<Vec<u8>, ParseError> {
        let mut value = 0u32;
        for _ in 0..digit_count {
            let c = self.popc().ok_or_else(|| {
                ParseError::new("unterminated Unicode quoted string escape".to_string())
            })?;
            let digit = c.to_digit(16).ok_or_else(|| {
                ParseError::new(
                    "Unicode quoted string escape requires hexadecimal digits".to_string(),
                )
            })?;
            value = value * 16 + digit;
        }
        let c = char::from_u32(value).ok_or_else(|| {
            ParseError::new("Unicode quoted string escape is not a valid code point".to_string())
        })?;
        let mut utf8 = [0; 4];
        Ok(c.encode_utf8(&mut utf8).as_bytes().to_vec())
    }

    /// Checks for the first token of an attribute after whitespace and
    /// comments.
    fn at_attribute(&mut self) -> bool {
        self.drop_whitespace_and_comments();
        self.peek_is("#")
    }

    /// Consume the attribute opener and name, leaving its arguments and closing
    /// bracket unread.
    fn pop_attribute_name(&mut self, position: AttributePosition) -> Result<String, ParseError> {
        self.drop_or_error("#")?;
        if matches!(position, AttributePosition::Inner) {
            self.drop_or_error("!")?;
        }
        self.drop_or_error("[")?;
        self.pop_identifier_or_error("attribute name")
    }

    /// Parses one attribute production, retaining its original spelling.
    fn parse_attribute(
        &mut self,
        position: AttributePosition,
    ) -> Result<(ir::OuterAttributeKind, String), ParseError> {
        self.drop_whitespace_and_comments();
        let start = self.offset;
        let name = self.pop_attribute_name(position)?;
        let kind = match name.as_str() {
            "non_synth" => ir::OuterAttributeKind::NonSynth,
            "source_block" if matches!(position, AttributePosition::Outer) => {
                self.drop_or_error("(")?;
                let source = self.pop_string_or_error()?;
                self.drop_or_error(")")?;
                let (file, name) = source.split_once(':').ok_or_else(|| {
                    ParseError::new("expected source_block in the form 'file.bx:Block'".into())
                })?;
                ir::OuterAttributeKind::source_block(file, name).map_err(ParseError::new)?
            }
            "initiation_interval" => {
                self.drop_or_error("(")?;
                let interval = self.pop_number_i64_or_error("initiation_interval")?;
                self.drop_or_error(")")?;
                ir::OuterAttributeKind::InitiationInterval(interval)
            }
            "ffi_proto" | "signature" => {
                self.drop_or_error("(")?;
                let kind = if name == "ffi_proto" {
                    // XLS passes this token directly to protobuf TextFormat.
                    let text = self.pop_quoted_string(StringEscapes::Verbatim)?;
                    let data = parse_foreign_function_data(&text)
                        .map_err(|error| ParseError::new(format!("invalid ffi_proto: {error}")))?;
                    ir::OuterAttributeKind::FfiProto(data)
                } else {
                    ir::OuterAttributeKind::Signature(self.pop_quoted_bytes(StringEscapes::Decode)?)
                };
                self.drop_or_error(")")?;
                kind
            }
            "fuzz_test" => {
                self.validate_fuzz_test_attribute()?;
                ir::OuterAttributeKind::FuzzTest
            }
            "channel_ports" => {
                self.validate_channel_ports_attribute()?;
                ir::OuterAttributeKind::ChannelPorts
            }
            "reset" => ir::OuterAttributeKind::Reset(self.parse_reset_attribute()?),
            "provenance" => {
                self.parse_provenance_attribute()?;
                ir::OuterAttributeKind::Provenance
            }
            _ => return Err(ParseError::new(format!("unknown attribute: {name}"))),
        };
        if !self.try_drop("]") {
            return Err(ParseError::new(format!(
                "unexpected trailing text in {name} attribute: expected closing bracket, got {:?}",
                self.rest_of_line()
            )));
        }
        Ok((kind, self.chars[start..self.offset].iter().collect()))
    }

    /// Parses adjacent outer attributes before a function or block.
    fn parse_outer_attributes(&mut self) -> Result<Vec<ir::OuterAttribute>, ParseError> {
        let mut attributes = Vec::new();
        while self.at_attribute() {
            let (kind, source) = self.parse_attribute(AttributePosition::Outer)?;
            attributes.push(ir::OuterAttribute::new(kind, source));
        }
        Ok(attributes)
    }

    /// Pops an XLS IR backticked attribute string without interpreting its
    /// contents.
    fn pop_attribute_backticked_string_or_error(&mut self, ctx: &str) -> Result<(), ParseError> {
        self.drop_whitespace_and_comments();
        self.drop_or_error("`")?;
        let mut escaped = false;
        while let Some(c) = self.popc() {
            if escaped {
                escaped = false;
                continue;
            }
            if c == '\\' {
                escaped = true;
                continue;
            }
            if c == '`' {
                return Ok(());
            }
            if c == '\n' || c == '\r' {
                return Err(ParseError::new(format!(
                    "unterminated backticked string in {}",
                    ctx
                )));
            }
        }
        Err(ParseError::new(format!(
            "unterminated backticked string in {}",
            ctx
        )))
    }

    /// Validates a keyword-argument list using an attribute-specific value
    /// parser.
    fn validate_attribute_keyword_args(
        &mut self,
        attr_name: &str,
        mandatory_keys: &[&str],
        mut parse_value: impl FnMut(&str, &mut Self) -> Result<(), ParseError>,
    ) -> Result<(), ParseError> {
        self.drop_or_error("(")?;
        let mut seen = BTreeSet::new();
        loop {
            if self.try_drop(")") {
                break;
            }
            let key = self.pop_identifier_or_error(&format!("{} attribute key", attr_name))?;
            if !seen.insert(key.clone()) {
                return Err(ParseError::new(format!(
                    "duplicate {} attribute key: {}",
                    attr_name, key
                )));
            }
            self.drop_or_error("=")?;
            parse_value(&key, self)?;
            if self.try_drop(",") {
                continue;
            }
            self.drop_or_error(")")?;
            break;
        }
        for key in mandatory_keys {
            if !seen.contains(*key) {
                return Err(ParseError::new(format!(
                    "{} attribute missing {}",
                    attr_name, key
                )));
            }
        }
        Ok(())
    }

    /// Validates a preserved `fuzz_test` attribute.
    fn validate_fuzz_test_attribute(&mut self) -> Result<(), ParseError> {
        self.drop_whitespace_and_comments();
        if self.peek_is("]") {
            return Ok(());
        }
        self.validate_attribute_keyword_args("fuzz_test", &[], |key, parser| match key {
            "domains" => parser.pop_attribute_backticked_string_or_error("fuzz_test domains"),
            _ => Err(ParseError::new(format!(
                "unknown fuzz_test attribute key: {}",
                key
            ))),
        })
    }

    /// Validates a preserved `channel_ports` attribute.
    fn validate_channel_ports_attribute(&mut self) -> Result<(), ParseError> {
        self.validate_attribute_keyword_args(
            "channel_ports",
            &["name", "type", "direction", "kind"],
            |key, parser| match key {
                "name" | "data_port" | "ready_port" | "valid_port" => {
                    parser.pop_identifier_or_error(&format!("channel_ports {}", key))?;
                    Ok(())
                }
                "type" => {
                    parser.parse_type()?;
                    Ok(())
                }
                "direction" => {
                    let value =
                        parser.pop_identifier_or_error("channel_ports direction attribute")?;
                    match value.as_str() {
                        "receive" | "send" => Ok(()),
                        _ => Err(ParseError::new(format!(
                            "invalid channel_ports direction: {}",
                            value
                        ))),
                    }
                }
                "kind" => {
                    let value = parser.pop_identifier_or_error("channel_ports kind attribute")?;
                    match value.as_str() {
                        "streaming" | "single_value" => Ok(()),
                        _ => Err(ParseError::new(format!(
                            "invalid channel_ports kind: {}",
                            value
                        ))),
                    }
                }
                "flop" => {
                    let value = parser.pop_identifier_or_error("channel_ports flop attribute")?;
                    match value.as_str() {
                        "none" | "flop" | "skid" | "zero_latency" => Ok(()),
                        _ => Err(ParseError::new(format!(
                            "invalid channel_ports flop: {}",
                            value
                        ))),
                    }
                }
                "stage" => {
                    parser.pop_number_i64_or_error("channel_ports stage")?;
                    Ok(())
                }
                _ => Err(ParseError::new(format!(
                    "unknown channel_ports attribute key: {}",
                    key
                ))),
            },
        )
    }

    /// Parses the reset port name and its behavior before block ports are
    /// resolved.
    fn parse_reset_attribute(&mut self) -> Result<ir::ResetAttribute, ParseError> {
        let mut reset = ir::ResetAttribute {
            port_name: String::new(),
            asynchronous: false,
            active_low: false,
        };
        self.validate_attribute_keyword_args(
            "reset",
            &["port", "asynchronous", "active_low"],
            |key, parser| {
                match key {
                    "port" => reset.port_name = parser.pop_string_or_error()?,
                    "asynchronous" => {
                        reset.asynchronous =
                            parser.pop_bool_literal_or_error("reset asynchronous")?
                    }
                    "active_low" => {
                        reset.active_low = parser.pop_bool_literal_or_error("reset active_low")?
                    }
                    _ => {
                        return Err(ParseError::new(format!(
                            "unknown reset attribute key: {key}"
                        )));
                    }
                }
                Ok(())
            },
        )?;
        Ok(reset)
    }

    /// Decode the source name and kind, requiring each key once in either
    /// order.
    fn parse_provenance_attribute(&mut self) -> Result<ir::BlockProvenance, ParseError> {
        let mut provenance = ir::BlockProvenance {
            name: String::new(),
            kind: ir::BlockProvenanceKind::Function,
        };
        self.validate_attribute_keyword_args("provenance", &["name", "kind"], |key, parser| {
            match key {
                "name" => {
                    provenance.name = parser.pop_string_or_error()?;
                    Ok(())
                }
                "kind" => {
                    let value = parser.pop_string_or_error()?;
                    provenance.kind = match value.as_str() {
                        "proc" => ir::BlockProvenanceKind::Proc,
                        "function" => ir::BlockProvenanceKind::Function,
                        _ => {
                            return Err(ParseError::new(format!(
                                "invalid provenance kind: {value}"
                            )));
                        }
                    };
                    Ok(())
                }
                _ => Err(ParseError::new(format!(
                    "unknown provenance attribute key: {}",
                    key
                ))),
            }
        })?;
        Ok(provenance)
    }

    fn pop_number_string_or_error(&mut self, ctx: &str) -> Result<String, ParseError> {
        self.drop_whitespace_and_comments();
        let mut number = String::new();

        // Handle radix prefixes.
        if self.peek_is("0x") || self.peek_is("0X") {
            number.push(self.popc().unwrap());
            number.push(self.popc().unwrap());
            number.push_str(&self.pop_digits_with_internal_underscores(
                ctx,
                "hexadecimal",
                |c| c.is_ascii_hexdigit(),
            )?);
        } else if self.peek_is("0b") || self.peek_is("0B") {
            number.push(self.popc().unwrap());
            number.push(self.popc().unwrap());
            number.push_str(
                &self.pop_digits_with_internal_underscores(ctx, "binary", |c| {
                    c == '0' || c == '1'
                })?,
            );
        } else {
            number.push_str(
                &self
                    .pop_digits_with_internal_underscores(ctx, "decimal", |c| c.is_ascii_digit())?,
            );
            if number.len() > 1 && number.starts_with('0') {
                return Err(ParseError::new(format!(
                    "invalid leading-zero decimal number {:?} in {}; use 0b or 0x for radix-prefixed values",
                    number, ctx
                )));
            }
        }

        if number.is_empty() {
            Err(ParseError::new(format!(
                "expected number in {}; rest_of_line: {:?}",
                ctx,
                self.rest_of_line()
            )))
        } else {
            Ok(number)
        }
    }

    /// Pops digits while allowing underscores only between digits.
    fn pop_digits_with_internal_underscores(
        &mut self,
        ctx: &str,
        radix_name: &str,
        is_digit: impl Fn(char) -> bool,
    ) -> Result<String, ParseError> {
        let mut digits = String::new();
        let mut saw_digit = false;
        let mut last_was_underscore = false;
        while let Some(c) = self.peekc() {
            if is_digit(c) {
                digits.push(c);
                saw_digit = true;
                last_was_underscore = false;
                self.popc();
            } else if c == '_' {
                if !saw_digit || last_was_underscore {
                    return Err(ParseError::new(format!(
                        "invalid underscore placement in {radix_name} number in {ctx}"
                    )));
                }
                last_was_underscore = true;
                self.popc();
            } else {
                break;
            }
        }
        if !saw_digit {
            return Err(ParseError::new(format!(
                "expected {radix_name} number in {}; rest_of_line: {:?}",
                ctx,
                self.rest_of_line()
            )));
        }
        if last_was_underscore {
            return Err(ParseError::new(format!(
                "invalid trailing underscore in {radix_name} number in {ctx}"
            )));
        }
        Ok(digits)
    }

    fn pop_number_usize_or_error(&mut self, ctx: &str) -> Result<usize, ParseError> {
        let number = self.pop_number_string_or_error(ctx)?;
        match number.parse::<usize>() {
            Ok(v) => Ok(v),
            Err(e) => Err(ParseError::new(format!(
                "in {} expected unsigned integer, got {:?}: {}",
                ctx, number, e
            ))),
        }
    }

    fn pop_number_i64_or_error(&mut self, ctx: &str) -> Result<i64, ParseError> {
        self.drop_whitespace_and_comments();
        let negative = self.try_drop("-");
        let magnitude = self.pop_number_string_or_error(ctx)?;
        let number = if negative {
            format!("-{}", magnitude)
        } else {
            magnitude
        };
        number.parse::<i64>().map_err(|e| {
            ParseError::new(format!(
                "in {} expected signed integer, got {:?}: {}",
                ctx, number, e
            ))
        })
    }

    fn pop_bool_literal_or_error(&mut self, ctx: &str) -> Result<bool, ParseError> {
        let value = self.pop_identifier_or_error(ctx)?;
        match value.as_str() {
            "true" => Ok(true),
            "false" => Ok(false),
            _ => Err(ParseError::new(format!(
                "expected boolean literal in {}, got {:?}",
                ctx, value
            ))),
        }
    }

    fn pop_bits_value_or_error(
        &mut self,
        ty: &ir::Type,
        ctx: &str,
    ) -> Result<crate::IrValue, ParseError> {
        let value = self.pop_number_string_or_error(ctx)?;
        crate::IrValue::parse_typed(&format!("{}:{}", ty, value))
            .map_err(|error| ParseError::new(format!("invalid literal value: {error}")))
    }

    fn peek_is(&self, s: &str) -> bool {
        for (i, c) in s.chars().enumerate() {
            let char_index = self.offset + i;
            if char_index >= self.chars.len() {
                return false;
            }
            if self.chars[char_index] != c {
                return false;
            }
        }
        true
    }

    fn is_ident_start(c: char) -> bool {
        (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'
    }

    fn is_ident_rest(c: char) -> bool {
        Self::is_ident_start(c) || (c >= '0' && c <= '9')
    }

    fn peek_keyword_is(&self, kw: &str) -> bool {
        if !self.peek_is(kw) {
            return false;
        }
        let next_index = self.offset + kw.len();
        if next_index >= self.chars.len() {
            return true;
        }
        let next_c = self.chars[next_index];
        !Self::is_ident_rest(next_c)
    }

    fn try_drop_keyword(&mut self, kw: &str) -> bool {
        self.drop_whitespace_and_comments();
        if self.peek_keyword_is(kw) {
            self.offset += kw.len();
            true
        } else {
            false
        }
    }

    fn drop_keyword_or_error(&mut self, kw: &str, ctx: &str) -> Result<(), ParseError> {
        self.drop_whitespace_and_comments();
        if self.try_drop_keyword(kw) {
            Ok(())
        } else {
            Err(ParseError::new(format!(
                "expected keyword {:?} in {}; line: {:?}",
                kw,
                ctx,
                self.current_line()
            )))
        }
    }

    fn try_drop(&mut self, s: &str) -> bool {
        self.drop_whitespace_and_comments();
        if self.peek_is(s) {
            self.offset += s.len();
            true
        } else {
            false
        }
    }

    fn drop_or_error_with_ctx(&mut self, s: &str, ctx: &str) -> Result<(), ParseError> {
        self.drop_whitespace_and_comments();
        if self.try_drop(s) {
            Ok(())
        } else {
            Err(ParseError::new(format!(
                "expected {:?} in {}; line: {:?}",
                s,
                ctx,
                self.current_line()
            )))
        }
    }

    fn drop_or_error(&mut self, s: &str) -> Result<(), ParseError> {
        self.drop_whitespace_and_comments();
        if self.try_drop(s) {
            Ok(())
        } else {
            Err(ParseError::new(format!(
                "expected {:?}; line: {:?}",
                s,
                self.current_line()
            )))
        }
    }

    /// Parse one complete type, limiting nested tuple and array layers.
    pub fn parse_complete_type(text: &str, max_depth: usize) -> Result<ir::Type, ParseError> {
        let mut parser = Self::new(text);
        let (ty, _) = parser.parse_type_with_depth(max_depth)?;
        if !parser.at_eof() {
            return Err(ParseError::new(format!(
                "unexpected trailing text in type: {:?}",
                parser.rest_of_line()
            )));
        }
        Ok(ty)
    }

    pub fn parse_type(&mut self) -> Result<ir::Type, ParseError> {
        self.parse_type_with_depth(usize::MAX).map(|(ty, _)| ty)
    }

    /// Return the subtree depth so that trailing array dimensions share the
    /// same nesting budget as the tuple fields they enclose.
    fn parse_type_with_depth(&mut self, max_depth: usize) -> Result<(ir::Type, usize), ParseError> {
        self.drop_whitespace_and_comments();
        // First, parse the *base* type which may be a tuple, bits, or token.
        // Afterwards, we iteratively wrap the base type in `Array` layers for
        // each `[N]` dimension that follows. This mirrors the textual syntax
        // used by XLS IR where multidimensional array types are expressed as a
        // series of bracket-delimited sizes (e.g. `bits[8][4][2]`).

        let depth_error = || ParseError::new("IR type exceeds the nesting limit".to_owned());
        let mut depth = 0;
        let mut ty: ir::Type = if self.try_drop("(") {
            let field_limit = max_depth.checked_sub(1).ok_or_else(depth_error)?;
            depth = 1;
            let mut members = Vec::new();
            while !self.try_drop(")") {
                let (member, field_depth) = self.parse_type_with_depth(field_limit)?;
                depth = depth.max(field_depth + 1);
                members.push(Box::new(member));
                if !self.try_drop(",") {
                    self.drop_or_error(")")?;
                    break;
                }
            }
            ir::Type::Tuple(members)
        } else if self.try_drop("bits") {
            self.drop_or_error("[")?;
            let count = self.pop_number_usize_or_error("bit count")?;
            self.drop_or_error("]")?;
            ir::Type::Bits(count)
        } else if self.try_drop("token") {
            ir::Type::Token
        } else {
            return Err(ParseError::new(format!(
                "unexpected start of type; rest_of_line: {:?}",
                self.rest_of_line()
            )));
        };

        while self.try_drop("[") {
            if depth >= max_depth {
                return Err(depth_error());
            }
            depth += 1;
            let count = self.pop_number_usize_or_error("array type size")?;
            self.drop_or_error("]")?;
            ty = ir::Type::Array(ArrayTypeData {
                element_type: Box::new(ty),
                element_count: count,
            });
        }

        Ok((ty, depth))
    }

    fn parse_param(&mut self, default_id: usize) -> Result<ir::Node, ParseError> {
        let name = self.pop_identifier_or_error("parameter")?;
        self.drop_or_error(":")?;
        let ty = self.parse_type()?;
        self.drop_whitespace_and_comments();
        let raw_id: usize = if self.peek_is("id=") {
            self.parse_id_attribute()?
        } else {
            default_id
        };
        if raw_id == 0 {
            return Err(ParseError::new(format!(
                "parameter id must be greater than zero, got 0; rest_of_line: {:?}",
                self.rest_of_line()
            )));
        }
        Ok(ir::Node {
            name: Some(name),
            ty,
            text_id: raw_id,
            payload: ir::NodePayload::Param,
            pos: None,
        })
    }

    pub fn parse_params(&mut self) -> Result<Vec<ir::Node>, ParseError> {
        let mut params = Vec::new();
        self.drop_or_error("(")?;
        loop {
            if self.try_drop(")") {
                break;
            }
            let param = self.parse_param(params.len() + 1)?;
            params.push(param);
            if !self.try_drop(",") {
                self.drop_or_error(")")?;
                break;
            }
        }
        Ok(params)
    }

    fn pop_node_name_or_error_with_dotted(
        &mut self,
        ctx: &str,
    ) -> Result<(NameOrId, Option<String>), ParseError> {
        let name: String = self.pop_identifier_or_error(ctx)?;
        if self.try_drop(".") {
            let id = self.pop_number_usize_or_error(ctx)?;
            Ok((NameOrId::Id(id), Some(name)))
        } else {
            Ok((NameOrId::Name(name), None))
        }
    }

    fn pop_node_name_or_error(&mut self, ctx: &str) -> Result<NameOrId, ParseError> {
        let (name_or_id, _dot) = self.pop_node_name_or_error_with_dotted(ctx)?;
        Ok(name_or_id)
    }

    fn parse_node_ref(
        &mut self,
        node_env: &IrNodeEnv,
        ctx: &str,
    ) -> Result<ir::NodeRef, ParseError> {
        let name_or_id = self.pop_node_name_or_error(ctx)?;
        let maybe_node_ref = node_env.name_id_to_ref(&name_or_id);
        match maybe_node_ref {
            Some(node_ref) => Ok(*node_ref),
            None => Err(ParseError::new(format!(
                "could not resolve node name_or_id in {}: {:?}; rest_of_line: {:?}; available: {:?}",
                ctx,
                name_or_id,
                self.rest_of_line(),
                node_env.keys(),
            ))),
        }
    }

    fn parse_file_number(
        &mut self,
        file_table: &mut FileTable,
        syntax: FilePathSyntax,
    ) -> Result<(), ParseError> {
        self.drop_or_error("file_number")?;
        let id = self.pop_number_usize_or_error("file_number")?;
        if id > i32::MAX as usize {
            return Err(ParseError::new(format!(
                "file number {id} exceeds the XLS maximum of {}",
                i32::MAX
            )));
        }
        self.drop_whitespace_and_comments();
        let path = match syntax {
            FilePathSyntax::XlsDump => self.pop_xls_dumped_file_path()?,
            FilePathSyntax::Pir if self.peek_is("\"\"\"") => {
                self.pop_quoted_string(StringEscapes::Verbatim)?
            }
            FilePathSyntax::Pir => self.pop_quoted_string(StringEscapes::FilePath)?,
        };
        file_table.add(id, path)
    }

    /// Reads the filename that DumpIr prints directly between a quote and
    /// the closing quote at the end of its declaration.
    fn pop_xls_dumped_file_path(&mut self) -> Result<String, ParseError> {
        self.drop_or_error("\"")?;
        let start = self.offset;
        while self.peekc().is_some() {
            let end = self.offset;
            if !self.peek_is("\"\n") {
                self.offset += 1;
                continue;
            }
            self.offset += 2;
            // DumpIr writes consecutive file declarations, then a blank
            // line before the first member. Other text still belongs to a
            // filename containing a quote immediately before a newline.
            if self.peekc().is_none() || self.peek_is("file_number ") {
                return Ok(self.chars[start..end].iter().collect());
            }
            if self.peek_is("\n") {
                self.offset += 1;
                if self.peekc().is_none()
                    || [
                        "#[",
                        "top ",
                        "fn ",
                        "proc ",
                        "block ",
                        "chan ",
                        "scheduled_fn ",
                        "scheduled_proc ",
                        "scheduled_block ",
                    ]
                    .iter()
                    .any(|prefix| self.peek_is(prefix))
                {
                    return Ok(self.chars[start..end].iter().collect());
                }
            }
        }
        Err(ParseError::new(
            "unterminated file_number path in XLS dump".into(),
        ))
    }

    fn parse_id_attribute(&mut self) -> Result<usize, ParseError> {
        self.drop_or_error("id=")?;
        let id = self.pop_number_usize_or_error("id attribute")?;
        Ok(id)
    }

    fn parse_string_attribute(&mut self, attr_name: &str) -> Result<String, ParseError> {
        self.drop_whitespace_and_comments();
        self.drop_or_error(attr_name)?;
        self.drop_or_error("=")?;
        self.pop_string_or_error()
    }

    fn parse_identifier_attribute(&mut self, attr_name: &str) -> Result<String, ParseError> {
        self.drop_whitespace_and_comments();
        self.drop_or_error(attr_name)?;
        self.drop_or_error("=")?;
        self.pop_identifier_or_error(&format!("{} attribute", attr_name))
    }

    /// Parses passive connections. Pieces in braces run from MSB to LSB.
    fn parse_inout_binding(&mut self) -> Result<ir::InoutBinding, ParseError> {
        self.drop_or_error("net=")?;
        let concat = self.try_drop("{");
        let mut pieces = Vec::new();
        loop {
            let net = self.pop_identifier_or_error("inout net")?;
            let piece = if self.try_drop("[") {
                let hi = self.pop_number_usize_or_error("inout select")?;
                let lo = if self.try_drop(":") {
                    self.pop_number_usize_or_error("inout select")?
                } else {
                    hi
                };
                self.drop_or_error("]")?;
                ir::InoutPiece::Select { net, hi, lo }
            } else {
                ir::InoutPiece::Whole(net)
            };
            if !concat {
                return Ok(ir::InoutBinding::Piece(piece));
            }
            pieces.push(piece);
            if self.try_drop("}") {
                return Ok(ir::InoutBinding::Concat(pieces));
            }
            self.drop_or_error(",")?;
        }
    }

    /// Parses a port identifier with optional numeric tuple-component suffixes.
    fn parse_dotted_identifier_attribute(&mut self, attr_name: &str) -> Result<String, ParseError> {
        let mut identifier = self.parse_identifier_attribute(attr_name)?;
        while self.peekc() == Some('.') {
            self.dropc()?;
            identifier.push('.');
            let mut found_digit = false;
            while let Some(c) = self.peekc() {
                if !c.is_ascii_digit() {
                    break;
                }
                self.dropc()?;
                identifier.push(c);
                found_digit = true;
            }
            if !found_digit {
                return Err(ParseError::new(format!(
                    "expected numeric tuple component in {} attribute; rest_of_line: {:?}",
                    attr_name,
                    self.rest_of_line()
                )));
            }
        }
        Ok(identifier)
    }

    fn parse_node_ref_attribute(
        &mut self,
        attr_name: &str,
        node_env: &IrNodeEnv,
        ctx: &str,
    ) -> Result<ir::NodeRef, ParseError> {
        self.drop_whitespace_and_comments();
        self.drop_or_error(attr_name)?;
        self.drop_or_error("=")?;
        self.parse_node_ref(node_env, ctx)
    }

    /// Parses a block-local electrical net declaration.
    fn parse_inout_net(&mut self) -> Result<ir::InoutNet, ParseError> {
        let name = self.pop_identifier_or_error("inout net name")?;
        self.drop_or_error("(")?;
        let ty = self.parse_type()?;
        self.drop_or_error(")")?;
        Ok(ir::InoutNet { name, ty })
    }

    fn parse_register_decl(
        &mut self,
        block_name: &str,
        register_names: &mut std::collections::HashSet<String>,
    ) -> Result<ir::Register, ParseError> {
        let reg_name = self.pop_identifier_or_error("register name")?;
        if !register_names.insert(reg_name.clone()) {
            return Err(ParseError::new(format!(
                "duplicate register '{}' in block '{}'",
                reg_name, block_name
            )));
        }
        self.drop_or_error("(")?;
        let reg_ty = self.parse_type()?;
        let mut reset_value: Option<crate::IrValue> = None;
        if self.try_drop(",") {
            self.drop_whitespace_and_comments();
            if self.peek_is("reset_value=") {
                self.drop_or_error("reset_value=")?;
                reset_value = Some(self.parse_value_with_ty(&reg_ty, "register reset_value")?);
            } else {
                return Err(ParseError::new(format!(
                    "unexpected register attribute; rest_of_line: {:?}",
                    self.rest_of_line()
                )));
            }
        }
        self.drop_or_error(")")?;
        Ok(ir::Register {
            name: reg_name,
            ty: reg_ty,
            reset_value,
        })
    }

    /// Parses named, quoted SystemVerilog text on an external instance.
    fn parse_instantiation_string_map(
        &mut self,
        entry_kind: &str,
    ) -> Result<BTreeMap<String, String>, ParseError> {
        self.drop_or_error("=")?;
        self.drop_or_error("{")?;
        let mut entries = BTreeMap::new();
        let key_context = format!("instantiation {entry_kind} name");
        while !self.try_drop("}") {
            let name = self.pop_identifier_or_error(&key_context)?;
            self.drop_or_error(":")?;
            let value = self.pop_string_or_error()?;
            if entries.insert(name.clone(), value).is_some() {
                return Err(ParseError::new(format!(
                    "duplicate instantiation {entry_kind} '{name}'"
                )));
            }
            if !self.try_drop(",") {
                self.drop_or_error("}")?;
                break;
            }
        }
        Ok(entries)
    }

    /// Parses an ordered, inline SystemVerilog interface for an opaque
    /// instance.
    fn parse_opaque_extern_ports(&mut self) -> Result<Vec<ir::OpaqueExternPort>, ParseError> {
        self.drop_or_error("=")?;
        self.drop_or_error("{")?;
        let mut ports = Vec::new();
        let mut names = BTreeSet::new();
        let mut has_clock = false;
        while !self.try_drop("}") {
            let name = self.pop_identifier_or_error("opaque extern port name")?;
            if !names.insert(name.clone()) {
                return Err(ParseError::new(format!(
                    "duplicate opaque extern port '{name}'"
                )));
            }
            self.drop_or_error(":")?;
            let direction = self.pop_identifier_or_error("opaque extern port direction")?;
            let kind = match direction.as_str() {
                "clock" => {
                    if has_clock {
                        return Err(ParseError::new(
                            "opaque extern instance can have only one clock port".to_string(),
                        ));
                    }
                    has_clock = true;
                    ir::OpaqueExternPortKind::Clock
                }
                "input" => ir::OpaqueExternPortKind::Input(self.parse_type()?),
                "output" => ir::OpaqueExternPortKind::Output(self.parse_type()?),
                "inout" => ir::OpaqueExternPortKind::Inout(self.parse_type()?),
                _ => {
                    return Err(ParseError::new(format!(
                        "invalid direction '{direction}' for opaque extern port '{name}'"
                    )));
                }
            };
            ports.push(ir::OpaqueExternPort { name, kind });
            if !self.try_drop(",") {
                self.drop_or_error("}")?;
                break;
            }
        }
        Ok(ports)
    }

    fn parse_instantiation_decl(
        &mut self,
        block_name: &str,
        instantiation_names: &mut std::collections::HashSet<String>,
    ) -> Result<ir::Instantiation, ParseError> {
        let inst_name = self.pop_identifier_or_error("instantiation name")?;
        if !instantiation_names.insert(inst_name.clone()) {
            return Err(ParseError::new(format!(
                "duplicate instantiation '{}' in block '{}'",
                inst_name, block_name
            )));
        }
        self.drop_or_error("(")?;
        let mut block_ref: Option<String> = None;
        let mut source_name = None;
        let mut source_replica_index = None;
        let mut foreign_function: Option<String> = None;
        let mut module_name: Option<String> = None;
        let mut ports = None;
        let mut parameters = None;
        let mut input_casts = None;
        let mut kind: Option<String> = None;
        loop {
            self.drop_whitespace_and_comments();
            if self.try_drop(")") {
                break;
            }
            if self.peek_is("block=") {
                if block_ref.is_some() {
                    return Err(ParseError::new(
                        "duplicate instantiation block attribute".to_string(),
                    ));
                }
                block_ref = Some(self.parse_identifier_attribute("block")?);
            } else if self.peek_is("source_name=") {
                if source_name.is_some() {
                    return Err(ParseError::new(
                        "duplicate instantiation source_name attribute".to_string(),
                    ));
                }
                source_name = Some(self.parse_identifier_attribute("source_name")?);
            } else if self.try_drop_keyword("source_replica_index") {
                if source_replica_index.is_some() {
                    return Err(ParseError::new(
                        "duplicate instantiation source_replica_index attribute".to_string(),
                    ));
                }
                self.drop_or_error("=")?;
                self.drop_or_error("[")?;
                let mut index = Vec::new();
                while !self.try_drop("]") {
                    index.push(self.pop_number_usize_or_error("source_replica_index")?);
                    if !self.try_drop(",") {
                        self.drop_or_error("]")?;
                        break;
                    }
                }
                source_replica_index = Some(index);
            } else if self.peek_is("foreign_function=") {
                if foreign_function.is_some() {
                    return Err(ParseError::new(
                        "duplicate instantiation foreign_function attribute".to_string(),
                    ));
                }
                foreign_function = Some(self.parse_identifier_attribute("foreign_function")?);
            } else if self.peek_is("module_name=") {
                if module_name.is_some() {
                    return Err(ParseError::new(
                        "duplicate instantiation module_name attribute".to_string(),
                    ));
                }
                module_name = Some(self.parse_identifier_attribute("module_name")?);
            } else if self.try_drop_keyword("ports") {
                if ports.is_some() {
                    return Err(ParseError::new(
                        "duplicate instantiation ports attribute".to_string(),
                    ));
                }
                ports = Some(self.parse_opaque_extern_ports()?);
            } else if self.try_drop_keyword("parameters") {
                if parameters.is_some() {
                    return Err(ParseError::new(
                        "duplicate instantiation parameters attribute".to_string(),
                    ));
                }
                parameters = Some(self.parse_instantiation_string_map("parameter")?);
            } else if self.try_drop_keyword("input_casts") {
                if input_casts.is_some() {
                    return Err(ParseError::new(
                        "duplicate instantiation input_casts attribute".to_string(),
                    ));
                }
                input_casts = Some(self.parse_instantiation_string_map("input cast")?);
            } else if self.peek_is("kind=") {
                if kind.is_some() {
                    return Err(ParseError::new(
                        "duplicate instantiation kind attribute".to_string(),
                    ));
                }
                kind = Some(self.parse_identifier_attribute("kind")?);
            } else {
                return Err(ParseError::new(format!(
                    "unexpected instantiation attribute; rest_of_line: {:?}",
                    self.rest_of_line()
                )));
            }
            if !self.try_drop(",") {
                self.drop_or_error(")")?;
                break;
            }
        }
        let kind = kind
            .ok_or_else(|| ParseError::new("instantiation missing kind attribute".to_string()))?;
        if !matches!(
            kind.as_str(),
            "behavioral_extern_block" | "opaque_extern_block"
        ) {
            for (attribute, present) in [
                ("a module_name", module_name.is_some()),
                ("a parameters", parameters.is_some()),
                ("an input_casts", input_casts.is_some()),
            ] {
                if present {
                    return Err(ParseError::new(format!(
                        "{kind} instantiation cannot have {attribute} attribute"
                    )));
                }
            }
        }
        if ports.is_some() && kind != "opaque_extern_block" {
            return Err(ParseError::new(format!(
                "{kind} instantiation cannot have a ports attribute"
            )));
        }
        let (block, kind) = match kind.as_str() {
            "block" | "behavioral_extern_block" => {
                if foreign_function.is_some() {
                    return Err(ParseError::new(format!(
                        "{kind} instantiation cannot have a foreign_function attribute"
                    )));
                }
                let block = block_ref.ok_or_else(|| {
                    ParseError::new("instantiation missing block attribute".to_string())
                })?;
                let kind = if kind == "behavioral_extern_block" {
                    ir::InstantiationKind::BehavioralExternBlock {
                        module_name: module_name.unwrap_or_else(|| block.clone()),
                        parameters: parameters.unwrap_or_default(),
                        input_casts: input_casts.unwrap_or_default(),
                    }
                } else {
                    ir::InstantiationKind::Block
                };
                (block, kind)
            }
            "opaque_extern_block" => {
                if block_ref.is_some() || foreign_function.is_some() {
                    return Err(ParseError::new(
                        "opaque_extern_block instantiation uses module_name in place of block or foreign_function"
                            .to_string(),
                    ));
                }
                let module_name = module_name.ok_or_else(|| {
                    ParseError::new(
                        "opaque_extern_block instantiation missing module_name attribute"
                            .to_string(),
                    )
                })?;
                let ports = ports.ok_or_else(|| {
                    ParseError::new(
                        "opaque_extern_block instantiation missing ports attribute".to_string(),
                    )
                })?;
                (
                    module_name,
                    ir::InstantiationKind::OpaqueExternBlock {
                        ports,
                        parameters: parameters.unwrap_or_default(),
                        input_casts: input_casts.unwrap_or_default(),
                    },
                )
            }
            "extern" => {
                if block_ref.is_some() {
                    return Err(ParseError::new(
                        "external instantiation cannot have a block attribute".to_string(),
                    ));
                }
                let function = foreign_function.ok_or_else(|| {
                    ParseError::new(
                        "external instantiation missing foreign_function attribute".to_string(),
                    )
                })?;
                (function, ir::InstantiationKind::Extern)
            }
            _ => {
                return Err(ParseError::new(format!(
                    "unsupported instantiation kind '{}'",
                    kind
                )));
            }
        };
        let instance = ir::Instantiation {
            name: inst_name,
            source_name,
            source_replica_index,
            block,
            kind,
        };
        instance.validate_source_site().map_err(ParseError::new)?;
        Ok(instance)
    }

    fn parse_node_ref_array_attribute(
        &mut self,
        attr_name: &str,
        node_env: &IrNodeEnv,
        ctx: &str,
    ) -> Result<Vec<ir::NodeRef>, ParseError> {
        self.drop_or_error(attr_name)?;
        self.drop_or_error("=")?;
        self.drop_or_error("[")?;
        let mut indices = Vec::new();
        while !self.try_drop("]") {
            let index = self.parse_node_ref(&node_env, ctx)?;
            indices.push(index);
            if !self.try_drop(",") {
                self.drop_or_error("]")?;
                break;
            }
        }
        Ok(indices)
    }

    fn maybe_drop_pos_attribute(
        &mut self,
    ) -> Result<Option<Vec<(usize, usize, usize)>>, ParseError> {
        self.drop_whitespace_and_comments();
        // Accept optional leading comma and whitespace before pos=
        let _ = self.try_drop(",");
        self.drop_whitespace_and_comments();
        if !self.try_drop("pos=") {
            return Ok(None);
        }
        let mut pos_attr = Vec::new();
        self.drop_or_error("[")?;
        while !self.try_drop("]") {
            self.drop_or_error("(")?;
            let fileno = self.pop_number_usize_or_error("pos fileno")?;
            self.drop_or_error(",")?;
            let lineno = self.pop_number_usize_or_error("pos lineno")?;
            self.drop_or_error(",")?;
            let colno = self.pop_number_usize_or_error("pos colno")?;
            self.drop_or_error(")")?;
            pos_attr.push((fileno, lineno, colno));
            if !self.try_drop(",") {
                self.drop_or_error("]")?;
                break;
            }
        }
        Ok(Some(pos_attr))
    }

    fn parse_usize_attribute(&mut self, attr_name: &str) -> Result<usize, ParseError> {
        self.drop_or_error(attr_name)?;
        self.drop_or_error("=")?;
        self.pop_number_usize_or_error(&format!("usize attribute: {}", attr_name))
    }

    fn parse_i64_attribute(&mut self, attr_name: &str) -> Result<i64, ParseError> {
        self.drop_or_error(attr_name)?;
        self.drop_or_error("=")?;
        self.pop_number_i64_or_error(&format!("i64 attribute: {}", attr_name))
    }

    fn parse_bool_attribute(&mut self, attr_name: &str) -> Result<bool, ParseError> {
        self.drop_or_error(attr_name)?;
        self.drop_or_error("=")?;
        let value = self.pop_identifier_or_error(&format!("bool attribute: {}", attr_name))?;
        if value == "true" {
            Ok(true)
        } else if value == "false" {
            Ok(false)
        } else {
            Err(ParseError::new(format!(
                "expected `true` or `false` for bool attribute {:?}; got {:?}; rest_of_line: {:?}",
                attr_name,
                value,
                self.rest_of_line()
            )))
        }
    }

    fn parse_bool_list_attribute(&mut self, attr_name: &str) -> Result<Vec<bool>, ParseError> {
        self.drop_or_error(attr_name)?;
        self.drop_or_error("=")?;
        self.drop_whitespace_and_comments();
        self.drop_or_error("[")?;
        let mut values = Vec::new();
        loop {
            self.drop_whitespace_and_comments();
            if self.peek_is("]") {
                self.drop_or_error("]")?;
                break;
            }
            let raw = self
                .pop_identifier_or_error(&format!("bool list attribute element: {}", attr_name))?;
            values.push(Self::parse_bool_literal(&raw)?);
            self.drop_whitespace_and_comments();
            if self.peek_is("]") {
                self.drop_or_error("]")?;
                break;
            }
            self.drop_or_error(",")?;
        }
        Ok(values)
    }

    fn parse_value_with_ty(
        &mut self,
        ty: &ir::Type,
        ctx: &str,
    ) -> Result<crate::IrValue, ParseError> {
        match ty {
            ir::Type::Bits(_width) => self.pop_bits_value_or_error(&ty, ctx),
            ir::Type::Array(ArrayTypeData { element_type, .. }) => {
                self.drop_or_error_with_ctx("[", "start of array literal")?;
                let mut values = Vec::new();
                while !self.try_drop("]") {
                    let value: crate::IrValue = self.parse_value_with_ty(element_type, ctx)?;
                    values.push(value);
                    if !self.try_drop(",") {
                        self.drop_or_error("]")?;
                        break;
                    }
                }
                crate::IrValue::make_array_typed((**element_type).clone(), &values)
                    .map_err(|error| ParseError::new(format!("invalid array literal: {error}")))
            }
            ir::Type::Tuple(element_tys) => {
                self.drop_or_error("(")?;
                let mut values = Vec::new();
                for (i, element_ty) in element_tys.iter().enumerate() {
                    if i > 0 {
                        self.drop_or_error(",")?;
                    }
                    let element = self.parse_value_with_ty(element_ty, ctx)?;
                    values.push(element);
                }
                self.drop_or_error(")")?;
                Ok(crate::IrValue::make_tuple(&values))
            }
            ir::Type::Token => {
                // Expect the keyword `token` for token literals.
                let ident = self.pop_identifier_or_error("token literal")?;
                if ident != "token" {
                    return Err(ParseError::new(format!(
                        "expected token literal keyword `token`, got {:?} in {}; rest: {:?}",
                        ident,
                        ctx,
                        self.rest()
                    )));
                }
                Ok(crate::IrValue::make_token())
            }
        }
    }

    fn parse_variadic_op(
        &mut self,
        node_env: &IrNodeEnv,
        maybe_id: &mut Option<usize>,
        ctx: &str,
    ) -> Result<Vec<ir::NodeRef>, ParseError> {
        let mut members = Vec::new();
        loop {
            self.drop_whitespace_and_comments();
            if self.peek_is("id=") {
                break;
            }
            if self.peek_is(")") {
                break;
            }
            let member = self.parse_node_ref(&node_env, &format!("variadic op {:?} arg", ctx))?;
            members.push(member);
            if !self.try_drop(",") {
                break;
            }
        }
        if self.peek_is("id=") {
            *maybe_id = Some(self.parse_id_attribute()?);
        }
        if maybe_id.is_none() {
            return Err(ParseError::new(format!(
                "expected id for tuple; rest: {:?}",
                self.rest()
            )));
        }
        Ok(members)
    }

    /// Pair each operand with its sign and negation flags, requiring one flag
    /// of each kind per term.
    ///
    /// A dotted node name can supply the ID. Only an actual `id=` keyword
    /// counts toward the limit of one explicit ID per node.
    fn parse_ext_nary_add_op(
        &mut self,
        node_env: &IrNodeEnv,
        maybe_id: &mut Option<usize>,
    ) -> Result<(Vec<ir::ExtNaryAddTerm>, Option<ir::ExtNaryAddArchitecture>), ParseError> {
        let mut operands = Vec::new();
        let mut arch = None;
        let mut signed = None;
        let mut negated = None;
        let mut saw_arch = false;
        let mut saw_signed = false;
        let mut saw_negated = false;
        let mut explicit_id = None;

        loop {
            self.drop_whitespace_and_comments();
            if self.peek_is(")") {
                break;
            }
            if self.peek_is("pos=") {
                // `pos=` is generic trailing node metadata handled by
                // `parse_node()` after the operator-specific
                // parser returns.
                break;
            }

            if self.peek_is("id=") {
                let value = self.parse_id_attribute()?;
                set_node_attribute(&mut explicit_id, value, "ext_nary_add", "id")?;
            } else if self.peek_is("arch=") {
                if saw_arch {
                    return Err(ParseError::new(
                        "duplicate arch for ext_nary_add".to_string(),
                    ));
                }
                let raw = self.parse_identifier_attribute("arch")?;
                arch = Some(
                    ir::ExtNaryAddArchitecture::from_ir_identifier(&raw)
                        .map_err(ParseError::new)?,
                );
                saw_arch = true;
            } else if self.peek_is("signed=") {
                if saw_signed {
                    return Err(ParseError::new(
                        "duplicate signed for ext_nary_add".to_string(),
                    ));
                }
                signed = Some(self.parse_bool_list_attribute("signed")?);
                saw_signed = true;
            } else if self.peek_is("negated=") {
                if saw_negated {
                    return Err(ParseError::new(
                        "duplicate negated for ext_nary_add".to_string(),
                    ));
                }
                negated = Some(self.parse_bool_list_attribute("negated")?);
                saw_negated = true;
            } else {
                operands.push(self.parse_node_ref(node_env, "ext_nary_add operand")?);
            }

            self.drop_whitespace_and_comments();
            if self.peek_is(")") {
                break;
            }
            if !self.try_drop(",") {
                break;
            }
        }

        *maybe_id = explicit_id.or(*maybe_id);
        if maybe_id.is_none() {
            return Err(ParseError::new(format!(
                "expected id for ext_nary_add; rest: {:?}",
                self.rest()
            )));
        }
        let signed = signed.ok_or_else(|| {
            ParseError::new("missing signed attribute for ext_nary_add".to_string())
        })?;
        if signed.len() != operands.len() {
            return Err(ParseError::new(format!(
                "signed attribute for ext_nary_add had {} entries; expected {}",
                signed.len(),
                operands.len()
            )));
        }
        let negated = negated.ok_or_else(|| {
            ParseError::new("missing negated attribute for ext_nary_add".to_string())
        })?;
        if negated.len() != operands.len() {
            return Err(ParseError::new(format!(
                "negated attribute for ext_nary_add had {} entries; expected {}",
                negated.len(),
                operands.len()
            )));
        }
        let terms = operands
            .into_iter()
            .zip(signed)
            .zip(negated)
            .map(|((operand, signed), negated)| ir::ExtNaryAddTerm {
                operand,
                signed,
                negated,
            })
            .collect();
        Ok((terms, arch))
    }

    /// Parse one node, resolving operand references against the supplied graph
    /// environment.
    ///
    /// A dotted name such as `register_write.3` must agree with the operation
    /// and any explicit ID. The suffix and one matching `id=3` may coexist.
    fn parse_node(&mut self, node_env: &mut IrNodeEnv) -> Result<ir::Node, ParseError> {
        self.parse_node_with_block_header(node_env, None)
    }

    /// Resolves the physical type of an inout port from its block header.
    fn parse_node_with_block_header(
        &mut self,
        node_env: &mut IrNodeEnv,
        header_ports: Option<&BTreeMap<String, ir::Type>>,
    ) -> Result<ir::Node, ParseError> {
        log::debug!("parse_node");
        let (name_or_id, dotted_prefix_opt) =
            self.pop_node_name_or_error_with_dotted("node name")?;
        let mut maybe_id = match name_or_id {
            NameOrId::Id(id) => Some(id),
            NameOrId::Name(_) => None,
        };
        log::debug!("parse_node; name_or_id: {:?}", name_or_id);
        self.drop_or_error(":")?;
        let node_ty = self.parse_type()?;
        self.drop_or_error("=")?;
        let operator = self.pop_identifier_or_error("node operator")?;
        self.drop_or_error("(")?;

        let mut port_pos = None;
        let (payload, id) = match operator.as_str() {
            "input_port" | "output_port" | "ext_inout_port" | "ext_inout_read" | "ext_inout_drive" => {
                let has_drive = operator == "ext_inout_drive";
                let key = if matches!(operator.as_str(), "ext_inout_read" | "ext_inout_drive") { "net" } else { "name" };
                let drive = if has_drive {
                    let drive = self.parse_node_ref(node_env, "inout drive")?;
                    self.drop_or_error(",")?;
                    Some(drive)
                } else {
                    None
                };
                let arg = if has_drive || operator == "output_port" {
                    let role = if has_drive { "inout output enable" } else { "output_port value" };
                    let arg = self.parse_node_ref(node_env, role)?;
                    self.drop_or_error(",")?;
                    Some(arg)
                } else {
                    None
                };
                let mut bound_net = None;
                let mut name = None;
                let mut sv_type = None;
                let mut saw_id = false;
                loop {
                    self.drop_whitespace_and_comments();
                    if (key == "net" && self.peek_is("net=")) || (key == "name" && self.peek_is("name=")) {
                        if name.is_some() {
                            return Err(ParseError::new(format!("duplicate {operator} {key} attribute")));
                        }
                        name = Some(self.parse_identifier_attribute(key)?);
                    } else if operator == "ext_inout_port" && self.peek_is("net=") {
                        if bound_net.is_some() {
                            return Err(ParseError::new(
                                "duplicate ext_inout_port net attribute".to_string(),
                            ));
                        }
                        bound_net = Some(self.parse_inout_binding()?);
                    } else if self.peek_is("id=") {
                        if saw_id {
                            return Err(ParseError::new(format!("duplicate {operator} id attribute")));
                        }
                        maybe_id = Some(self.parse_id_attribute()?);
                        saw_id = true;
                    } else if self.peek_is("sv_type=")
                        && matches!(operator.as_str(), "input_port" | "output_port" | "ext_inout_port")
                    {
                        if sv_type.is_some() {
                            return Err(ParseError::new(format!("duplicate {operator} sv_type attribute")));
                        }
                        sv_type = Some(self.parse_string_attribute("sv_type")?);
                    } else if self.peek_is("pos=") {
                        if port_pos.is_some() {
                            return Err(ParseError::new(format!("duplicate {operator} pos attribute")));
                        }
                        port_pos = self.maybe_drop_pos_attribute()?;
                    } else {
                        return Err(ParseError::new(format!("unexpected {operator} attribute; rest: {:?}", self.rest_of_line())));
                    }
                    if !self.try_drop(",") {
                        break;
                    }
                }
                let name = name.ok_or_else(|| ParseError::new(format!("{operator} missing {key} attribute")))?;
                let id = maybe_id.ok_or_else(|| ParseError::new(format!("{operator} missing id attribute")))?;
                if id == 0 {
                    return Err(ParseError::new(format!("{operator} id must be greater than zero")));
                }
                let payload = match (operator.as_str(), drive, arg) {
                    ("ext_inout_drive", Some(drive), Some(output_enable)) => ir::NodePayload::ExtInoutDrive { net: name, drive, output_enable },
                    ("ext_inout_port", None, None) => {
                        if node_ty != ir::Type::nil() {
                            return Err(ParseError::new(format!(
                                "ext_inout_port '{name}' must have () node type, got {node_ty}"
                            )));
                        }
                        let header_ports = header_ports.ok_or_else(|| {
                            ParseError::new("ext_inout_port requires a block header".to_string())
                        })?;
                        let port_type = header_ports.get(&name).ok_or_else(|| {
                            ParseError::new(format!("port '{name}' not found in block header ports"))
                        })?;
                        ir::NodePayload::ExtInoutPort {
                            name,
                            port_type: port_type.clone(),
                            net: bound_net.ok_or_else(|| ParseError::new(
                                "ext_inout_port requires a net attribute".to_string()
                            ))?,
                            sv_type,
                        }
                    }
                    ("ext_inout_read", None, None) => ir::NodePayload::ExtInoutRead { net: name },
                    ("output_port", None, Some(arg)) => ir::NodePayload::OutputPort { name, arg, sv_type },
                    ("input_port", None, None) => ir::NodePayload::InputPort { name, sv_type },
                    _ => unreachable!("port arity is selected by its operator"),
                };
                (payload, id)
            }
            "tuple" => {
                let members = self.parse_variadic_op(&node_env, &mut maybe_id, "tuple")?;
                (ir::NodePayload::Tuple(members), maybe_id.unwrap())
            }
            "array" => {
                let members = self.parse_variadic_op(&node_env, &mut maybe_id, "array")?;
                (ir::NodePayload::Array(members), maybe_id.unwrap())
            }
            "array_slice" => {
                let array = self.parse_node_ref(&node_env, "array_slice array")?;
                self.drop_or_error(",")?;
                let start = self.parse_node_ref(&node_env, "array_slice start")?;
                self.drop_or_error(",")?;
                let width = self.parse_usize_attribute("width")?;
                if self.peek_is(",") {
                    self.dropc()?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for array_slice; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }
                (
                    ir::NodePayload::ArraySlice { array, start, width },
                    maybe_id.unwrap(),
                )
            }
            "array_update" => {
                let array = self.parse_node_ref(&node_env, "array_update array")?;
                self.drop_or_error(",")?;
                let value = self.parse_node_ref(&node_env, "array_update value")?;
                self.drop_or_error(",")?;
                let indices = self.parse_node_ref_array_attribute(
                    "indices",
                    &node_env,
                    "array_update indices",
                )?;
                let mut assumed_in_bounds = false;
                if self.try_drop(",") {
                    self.drop_whitespace_and_comments();
                    if self.peek_is("assumed_in_bounds=") {
                        assumed_in_bounds =
                            self.parse_bool_attribute("assumed_in_bounds")?;
                        if self.try_drop(",") {
                            let id_attr = self.parse_id_attribute()?;
                            maybe_id = Some(id_attr);
                        }
                    } else {
                        let id_attr = self.parse_id_attribute()?;
                        maybe_id = Some(id_attr);
                    }
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for array_update; rest: {:?}",
                        self.rest()
                    )));
                }                (
                    ir::NodePayload::ArrayUpdate {
                        array,
                        value,
                        indices,
                        assumed_in_bounds,
                    },
                    maybe_id.unwrap(),
                )
            }
            "dynamic_bit_slice" => {
                let arg_node = self.parse_node_ref(&node_env, "dynamic_bit_slice arg")?;
                self.drop_or_error(",")?;
                let start_node = self.parse_node_ref(&node_env, "dynamic_bit_slice start")?;
                self.drop_or_error(",")?;
                let width = self.parse_usize_attribute("width")?;
                if self.peek_is(",") {
                    self.dropc()?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for dynamic_bit_slice; rest: {:?}",
                        self.rest()
                    )));
                }                (
                    ir::NodePayload::DynamicBitSlice {
                        arg: arg_node,
                        start: start_node,
                        width,
                    },
                    maybe_id.unwrap(),
                )
            }
            "array_index" => {
                let array = self.parse_node_ref(&node_env, "array_index array")?;
                self.drop_or_error(",")?;
                let indices = self.parse_node_ref_array_attribute(
                    "indices",
                    &node_env,
                    "array_index indices",
                )?;
                let mut assumed_in_bounds = false;
                if self.try_drop(",") {
                    self.drop_whitespace_and_comments();
                    if self.peek_is("assumed_in_bounds=") {
                        assumed_in_bounds =
                            self.parse_bool_attribute("assumed_in_bounds")?;
                        if self.try_drop(",") {
                            let id_attr = self.parse_id_attribute()?;
                            maybe_id = Some(id_attr);
                        }
                    } else {
                        let id_attr = self.parse_id_attribute()?;
                        maybe_id = Some(id_attr);
                    }
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for array_index; rest: {:?}",
                        self.rest()
                    )));
                }                (
                    ir::NodePayload::ArrayIndex {
                        array,
                        indices,
                        assumed_in_bounds,
                    },
                    maybe_id.unwrap(),
                )
            }
            "tuple_index" => {
                let tuple = self.parse_node_ref(&node_env, "tuple_index tuple")?;
                self.drop_or_error(",")?;
                let index = self.parse_usize_attribute("index")?;
                if self.peek_is(",") {
                    self.dropc()?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for tuple_index; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }                (
                    ir::NodePayload::TupleIndex { tuple, index },
                    maybe_id.unwrap(),
                )
            }
            "sign_ext" => {
                let arg = self.parse_node_ref(&node_env, "sign_ext arg")?;
                self.drop_or_error(",")?;
                let new_bit_count = self.parse_usize_attribute("new_bit_count")?;
                if self.peek_is(",") {
                    self.dropc()?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for sign_ext; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }                (
                    ir::NodePayload::SignExt { arg, new_bit_count },
                    maybe_id.unwrap(),
                )
            }
            "zero_ext" => {
                let arg = self.parse_node_ref(&node_env, "zero_ext arg")?;
                self.drop_or_error(",")?;
                let new_bit_count = self.parse_usize_attribute("new_bit_count")?;
                if self.peek_is(",") {
                    self.dropc()?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for zero_ext; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }
                (
                    ir::NodePayload::ZeroExt { arg, new_bit_count },
                    maybe_id.unwrap(),
                )
            }
            "bit_slice" => {
                let arg = self.parse_node_ref(&node_env, "bit_slice arg")?;
                self.drop_or_error(",")?;
                let start = self.parse_usize_attribute("start")?;
                self.drop_or_error(",")?;
                let width = self.parse_usize_attribute("width")?;
                if self.peek_is(",") {
                    self.dropc()?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for bit_slice; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }                (
                    ir::NodePayload::BitSlice { arg, start, width },
                    maybe_id.unwrap(),
                )
            }
            "bit_slice_update" => {
                let arg = self.parse_node_ref(&node_env, "bit_slice_update arg")?;
                self.drop_or_error(",")?;
                let start = self.parse_node_ref(&node_env, "bit_slice_update start")?;
                self.drop_or_error(",")?;
                let update_value =
                    self.parse_node_ref(&node_env, "bit_slice_update update_value")?;
                if self.peek_is(",") {
                    self.dropc()?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for bit_slice_update; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }                (
                    ir::NodePayload::BitSliceUpdate {
                        arg,
                        start,
                        update_value,
                    },
                    maybe_id.unwrap(),
                )
            }
            "ext_carry_out" => {
                let lhs = self.parse_node_ref(&node_env, "ext_carry_out lhs")?;
                self.drop_or_error(",")?;
                let rhs = self.parse_node_ref(&node_env, "ext_carry_out rhs")?;
                self.drop_or_error(",")?;
                let c_in = self.parse_node_ref(&node_env, "ext_carry_out c_in")?;
                if self.peek_is(",") {
                    self.dropc()?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for ext_carry_out; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }
                (
                    ir::NodePayload::ExtCarryOut { lhs, rhs, c_in },
                    maybe_id.unwrap(),
                )
            }
            "ext_prio_encode" => {
                let arg = self.parse_node_ref(&node_env, "ext_prio_encode arg")?;
                let mut lsb_prio: Option<bool> = None;
                while self.try_drop(",") {
                    self.drop_whitespace_and_comments();
                    if self.peek_is("id=") {
                        let id_attr = self.parse_id_attribute()?;
                        maybe_id = Some(id_attr);
                        break;
                    } else if self.peek_is("lsb_prio=") {
                        let value = self.parse_bool_attribute("lsb_prio")?;
                        set_node_attribute(&mut lsb_prio, value, &operator, "lsb_prio")?;
                    } else {
                        return Err(ParseError::new(format!(
                            "unexpected ext_prio_encode attribute; rest_of_line: {:?}",
                            self.rest_of_line()
                        )));
                    }
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for ext_prio_encode; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }
                let lsb_prio = lsb_prio.ok_or_else(|| {
                    ParseError::new(format!(
                        "expected lsb_prio for ext_prio_encode; rest_of_line: {:?}",
                        self.rest_of_line()
                    ))
                })?;
                (
                    ir::NodePayload::ExtPrioEncode {
                        arg,
                        lsb_prio,
                    },
                    maybe_id.unwrap(),
                )
            }
            "ext_clz" => {
                let arg = self.parse_node_ref(&node_env, "ext_clz arg")?;
                let mut offset: Option<usize> = None;
                let mut new_bit_count: Option<usize> = None;
                if self.peek_is(",") {
                    self.dropc()?;
                    offset = Some(self.parse_usize_attribute("offset")?);
                }
                if self.peek_is(",") {
                    self.dropc()?;
                    new_bit_count = Some(self.parse_usize_attribute("new_bit_count")?);
                }
                if self.peek_is(",") {
                    self.dropc()?;
                    maybe_id = Some(self.parse_id_attribute()?);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for ext_clz; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }
                let offset = offset.ok_or_else(|| {
                    ParseError::new(format!(
                        "expected offset for ext_clz; rest_of_line: {:?}",
                        self.rest_of_line()
                    ))
                })?;
                let new_bit_count = new_bit_count.ok_or_else(|| {
                    ParseError::new(format!(
                        "expected new_bit_count for ext_clz; rest_of_line: {:?}",
                        self.rest_of_line()
                    ))
                })?;
                (
                    ir::NodePayload::ExtClz {
                        arg,
                        offset,
                        new_bit_count,
                    },
                    maybe_id.unwrap(),
                )
            }
            "ext_normalize_left" => {
                let arg = self.parse_node_ref(&node_env, "ext_normalize_left arg")?;
                let mut shift_offset: Option<usize> = None;
                let mut normalized_bit_count: Option<usize> = None;
                let mut clz_bit_count: Option<usize> = None;
                if self.peek_is(",") {
                    self.dropc()?;
                    shift_offset = Some(self.parse_usize_attribute("shift_offset")?);
                }
                if self.peek_is(",") {
                    self.dropc()?;
                    normalized_bit_count = Some(self.parse_usize_attribute("normalized_bit_count")?);
                }
                if self.peek_is(",") {
                    self.dropc()?;
                    self.drop_whitespace_and_comments();
                    if self.peek_is("clz_bit_count") {
                        clz_bit_count = Some(self.parse_usize_attribute("clz_bit_count")?);
                        if self.peek_is(",") {
                            self.dropc()?;
                        }
                    }
                    maybe_id = Some(self.parse_id_attribute()?);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for ext_normalize_left; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }
                let shift_offset = shift_offset.ok_or_else(|| {
                    ParseError::new(format!(
                        "expected shift_offset for ext_normalize_left; rest_of_line: {:?}",
                        self.rest_of_line()
                    ))
                })?;
                let normalized_bit_count = normalized_bit_count.ok_or_else(|| {
                    ParseError::new(format!(
                        "expected normalized_bit_count for ext_normalize_left; rest_of_line: {:?}",
                        self.rest_of_line()
                    ))
                })?;
                (
                    ir::NodePayload::ExtNormalizeLeft {
                        arg,
                        shift_offset,
                        normalized_bit_count,
                        clz_bit_count,
                    },
                    maybe_id.unwrap(),
                )
            }
            "ext_mask_low" => {
                let count = self.parse_node_ref(&node_env, "ext_mask_low count")?;
                if self.peek_is(",") {
                    self.dropc()?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for ext_mask_low; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }
                (
                    ir::NodePayload::ExtMaskLow { count },
                    maybe_id.unwrap(),
                )
            }
            "ext_nary_add" => {
                let (terms, arch) = self.parse_ext_nary_add_op(&node_env, &mut maybe_id)?;
                (
                    ir::NodePayload::ExtNaryAdd { terms, arch },
                    maybe_id.unwrap(),
                )
            }
            "assert" => {
                let token = self.parse_node_ref(&node_env, "assert token")?;
                self.drop_or_error(",")?;
                let activate = self.parse_node_ref(&node_env, "assert activate")?;
                self.drop_or_error(",")?;
                let message = self.parse_string_attribute("message")?;
                let mut label = String::new();
                if self.try_drop(",") {
                    self.drop_whitespace_and_comments();
                    if self.peek_is("label=") {
                        label = self.parse_string_attribute("label")?;
                        if self.try_drop(",") {
                            maybe_id = Some(self.parse_id_attribute()?);
                        }
                    } else {
                        maybe_id = Some(self.parse_id_attribute()?);
                    }
                }
                let id = maybe_id.ok_or_else(|| {
                    ParseError::new(format!(
                        "expected id for assert; rest_of_line: {:?}",
                        self.rest_of_line()
                    ))
                })?;
                (
                    ir::NodePayload::Assert {
                        token,
                        activate,
                        message,
                        label,
                    },
                    id,
                )
            }
            "cover" => {
                let predicate = self.parse_node_ref(&node_env, "cover predicate")?;
                self.drop_or_error(",")?;
                let label = self.parse_string_attribute("label")?;
                if self.peek_is(",") {
                    self.dropc()?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for cover; rest_of_line: {:?}",
                        self.rest()
                    )));
                }                (
                    ir::NodePayload::Cover { predicate, label },
                    maybe_id.unwrap(),
                )
            }
            "trace" => {
                let token = self.parse_node_ref(&node_env, "trace token")?;
                self.drop_or_error(",")?;
                let activated = self.parse_node_ref(&node_env, "trace activated")?;
                let mut format: Option<String> = None;
                let mut operands: Option<Vec<ir::NodeRef>> = None;
                let mut verbosity: Option<i64> = None;
                loop {
                    self.drop_or_error(",")?;
                    self.drop_whitespace_and_comments();
                    if self.peek_is("format=") {
                        if format.is_some() {
                            return Err(ParseError::new(format!(
                                "duplicate trace format attribute; rest_of_line: {:?}",
                                self.rest_of_line()
                            )));
                        }
                        format = Some(self.parse_string_attribute("format")?);
                    } else if self.peek_is("data_operands=") {
                        if operands.is_some() {
                            return Err(ParseError::new(format!(
                                "duplicate trace data_operands attribute; rest_of_line: {:?}",
                                self.rest_of_line()
                            )));
                        }
                        operands = Some(self.parse_node_ref_array_attribute(
                            "data_operands",
                            &node_env,
                            "trace data_operands",
                        )?);
                    } else if self.peek_is("verbosity=") {
                        if verbosity.is_some() {
                            return Err(ParseError::new(format!(
                                "duplicate trace verbosity attribute; rest_of_line: {:?}",
                                self.rest_of_line()
                            )));
                        }
                        verbosity = Some(self.parse_i64_attribute("verbosity")?);
                    } else if self.peek_is("id=") {
                        let id_attr = self.parse_id_attribute()?;
                        maybe_id = Some(id_attr);
                        break;
                    } else {
                        return Err(ParseError::new(format!(
                            "unexpected trace attribute; rest_of_line: {:?}",
                            self.rest_of_line()
                        )));
                    }
                    self.drop_whitespace_and_comments();
                    if !self.peek_is(",") {
                        break;
                    }
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for trace; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }
                (
                    ir::NodePayload::Trace {
                        token,
                        activated,
                        format: format.ok_or_else(|| {
                            ParseError::new(format!(
                                "trace missing format attribute; rest_of_line: {:?}",
                                self.rest_of_line()
                            ))
                        })?,
                        verbosity: verbosity.unwrap_or(0),
                        operands: operands.ok_or_else(|| {
                            ParseError::new(format!(
                                "trace missing data_operands attribute; rest_of_line: {:?}",
                                self.rest_of_line()
                            ))
                        })?,
                    },
                    maybe_id.unwrap(),
                )
            }
            "register_read" => {
                let register = self.parse_identifier_attribute("register")?;
                if self.peek_is(",") {
                    self.dropc()?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for register_read; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }
                (
                    ir::NodePayload::RegisterRead { register },
                    maybe_id.unwrap(),
                )
            }
            "register_write" => {
                let arg = self.parse_node_ref(&node_env, "register_write arg")?;
                let mut register: Option<String> = None;
                let mut load_enable: Option<ir::NodeRef> = None;
                let mut reset: Option<ir::NodeRef> = None;
                let mut explicit_id = None;
                while self.try_drop(",") {
                    self.drop_whitespace_and_comments();
                    if self.peek_is("register") {
                        let value = self.parse_identifier_attribute("register")?;
                        set_node_attribute(&mut register, value, &operator, "register")?;
                    } else if self.peek_is("load_enable") {
                        let value = self.parse_node_ref_attribute(
                            "load_enable",
                            node_env,
                            "register_write load_enable",
                        )?;
                        set_node_attribute(&mut load_enable, value, &operator, "load_enable")?;
                    } else if self.peek_is("reset") {
                        let value = self.parse_node_ref_attribute(
                            "reset", node_env, "register_write reset",
                        )?;
                        set_node_attribute(&mut reset, value, &operator, "reset")?;
                    } else if self.peek_is("id=") {
                        let value = self.parse_id_attribute()?;
                        set_node_attribute(&mut explicit_id, value, &operator, "id")?;
                    } else {
                        break;
                    }
                }
                let register = register.ok_or_else(|| {
                    ParseError::new("register_write missing register attribute".to_string())
                })?;
                let id = explicit_id.or(maybe_id).ok_or_else(|| {
                    ParseError::new(format!(
                        "expected id for register_write; rest_of_line: {:?}",
                        self.rest_of_line()
                    ))
                })?;
                (
                    ir::NodePayload::RegisterWrite {
                        arg,
                        register,
                        load_enable,
                        reset,
                    },
                    id,
                )
            }
            "instantiation_input" | "instantiation_output" => {
                let arg = if operator == "instantiation_input" {
                    let value = self.parse_node_ref(node_env, "instantiation_input arg")?;
                    self.drop_or_error(",")?;
                    Some(value)
                } else {
                    None
                };
                let mut instantiation = None;
                let mut port_name = None;
                let mut explicit_id = None;
                loop {
                    self.drop_whitespace_and_comments();
                    if self.peek_is("instantiation") {
                        let value = self.parse_identifier_attribute("instantiation")?;
                        set_node_attribute(&mut instantiation, value, &operator, "instantiation")?;
                    } else if self.peek_is("port_name") {
                        let value = self.parse_dotted_identifier_attribute("port_name")?;
                        set_node_attribute(&mut port_name, value, &operator, "port_name")?;
                    } else if self.peek_is("id=") {
                        let value = self.parse_id_attribute()?;
                        set_node_attribute(&mut explicit_id, value, &operator, "id")?;
                    } else {
                        break;
                    }
                    if !self.try_drop(",") {
                        break;
                    }
                }
                let instantiation = instantiation.ok_or_else(|| {
                    ParseError::new(format!("{operator} missing instantiation attribute"))
                })?;
                let port_name = port_name.ok_or_else(|| {
                    ParseError::new(format!("{operator} missing port_name attribute"))
                })?;
                let id = explicit_id.or(maybe_id).ok_or_else(|| {
                    ParseError::new(format!(
                        "expected id for {operator}; rest_of_line: {:?}",
                        self.rest_of_line()
                    ))
                })?;
                let payload = match arg {
                    Some(arg) => ir::NodePayload::InstantiationInput {
                        instantiation,
                        port_name,
                        arg,
                    },
                    None => ir::NodePayload::InstantiationOutput {
                        instantiation,
                        port_name,
                    },
                };
                (payload, id)
            }
            "ext_instantiation_inout" => {
                let mut instantiation = None;
                let mut port_name = None;
                let mut net = None;
                let mut saw_id = false;
                loop {
                    self.drop_whitespace_and_comments();
                    if self.peek_is("instantiation=") && instantiation.is_none() {
                        instantiation = Some(self.parse_identifier_attribute("instantiation")?);
                    } else if self.peek_is("port_name=") && port_name.is_none() {
                        port_name = Some(self.parse_identifier_attribute("port_name")?);
                    } else if self.peek_is("net=") && net.is_none() {
                        net = Some(self.parse_inout_binding()?);
                    } else if self.peek_is("id=") && !saw_id {
                        maybe_id = Some(self.parse_id_attribute()?);
                        saw_id = true;
                    } else if self.peek_is("pos=") && port_pos.is_none() {
                        port_pos = self.maybe_drop_pos_attribute()?;
                    } else {
                        return Err(ParseError::new(format!("unknown or duplicate {operator} attribute")));
                    }
                    if !self.try_drop(",") {
                        break;
                    }
                }
                let required = |field| ParseError::new(format!("{operator} missing {field}"));
                let id = maybe_id.ok_or_else(|| required("id"))?;
                if id == 0 {
                    return Err(ParseError::new(format!("{operator} id must be greater than zero")));
                }
                let instantiation = instantiation.ok_or_else(|| required("instantiation"))?;
                let port_name = port_name.ok_or_else(|| required("port_name"))?;
                let payload = ir::NodePayload::ExtInstantiationInout {
                    instantiation, port_name, net: net.ok_or_else(|| required("net"))?,
                };
                (payload, id)
            }
            "after_all" => {
                // This is a variadic operation that puts the variadic node refs at the top
                // level instead of in an attribute.
                let mut operands = Vec::new();
                loop {
                    self.drop_whitespace_and_comments();
                    if self.peek_is(")") || self.peek_is("id=") {
                        break;
                    }
                    let operand = self.parse_node_ref(&node_env, "after_all operand")?;
                    operands.push(operand);
                    if !self.try_drop(",") {
                        break;
                    }
                }
                if self.peek_is("id=") {
                    maybe_id = Some(self.parse_id_attribute()?);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for after_all; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }                (ir::NodePayload::AfterAll(operands), maybe_id.unwrap())
            }
            "invoke" | "map" => {
                // Both calls place their operands before the to_apply attribute.
                let mut operands = Vec::new();
                loop {
                    self.drop_whitespace_and_comments();
                    if self.peek_is(")") || self.peek_is("to_apply=") {
                        break;
                    }
                    let operand = self.parse_node_ref(&node_env, "call operand")?;
                    operands.push(operand);
                    if !self.try_drop(",") {
                        break;
                    }
                }
                self.drop_or_error("to_apply=")?;
                let to_apply = self.pop_identifier_or_error("call to_apply")?;
                if self.peek_is(",") {
                    self.dropc()?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for {operator}; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }
                let payload = if operator == "map" {
                    let [array] = operands.as_slice() else {
                        return Err(ParseError::new("map requires exactly one array operand".to_string()));
                    };
                    ir::NodePayload::Map { array: *array, to_apply }
                } else {
                    ir::NodePayload::Invoke { to_apply, operands }
                };
                (payload, maybe_id.unwrap())
            }
            "concat" => {
                let operands =
                    self.parse_variadic_op(&node_env, &mut maybe_id, operator.as_str())?;
                (
                    ir::NodePayload::Nary(ir::NaryOp::Concat, operands),
                    maybe_id.unwrap(),
                )
            }
            "array_concat" => {
                let operands =
                    self.parse_variadic_op(&node_env, &mut maybe_id, operator.as_str())?;
                (ir::NodePayload::ArrayConcat(operands), maybe_id.unwrap())
            }
            "and" | "nor" | "or" | "xor" | "nand" => {
                let operands =
                    self.parse_variadic_op(&node_env, &mut maybe_id, operator.as_str())?;
                (
                    ir::NodePayload::Nary(
                        operator_to_nary_op(operator.as_str()).unwrap(),
                        operands,
                    ),
                    maybe_id.unwrap(),
                )
            }
            "literal" => {
                self.drop_or_error("value=")?;
                let value = self.parse_value_with_ty(&node_ty, "literal value")?;
                if self.peek_is(",") {
                    self.dropc()?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for literal; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }                (ir::NodePayload::Literal(value), maybe_id.unwrap())
            }
            "shll" | "shrl" | "shra"
            // weak arithmetic ops
            | "add" | "sub"
            // partial-product ops
            | "smulp" | "umulp"
            // strong arithmetic ops
            | "umul" | "smul" | "sdiv" | "udiv" | "umod" | "smod"
            // comparison ops
            | "eq" | "ne" | "ugt" | "ult" | "uge" | "ule" | "sgt"
            | "slt" | "sge" | "sle"
            // gate op
            | "gate" => {
                let binop = ir::operator_to_binop(operator.as_str())
                    .expect(format!("operator {:?} should be known binop", operator).as_str());
                let lhs = self.parse_node_ref(&node_env, "binop lhs")?;
                self.drop_or_error(",")?;
                let rhs = self.parse_node_ref(&node_env, "binop rhs")?;
                if self.peek_is(",") {
                    self.dropc()?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for binop; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }                (ir::NodePayload::Binop(binop, lhs, rhs), maybe_id.unwrap())
            }
            "not" | "neg" | "identity" | "reverse" | "or_reduce" | "and_reduce" | "xor_reduce" => {
                let operand = self.parse_node_ref(&node_env, "unop operand")?;
                if self.peek_is(",") {
                    self.dropc()?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for not; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }                let unop = ir::operator_to_unop(operator.as_str()).unwrap();
                (ir::NodePayload::Unop(unop, operand), maybe_id.unwrap())
            }
            "decode" => {
                let arg = self.parse_node_ref(&node_env, "decode arg")?;
                self.drop_or_error(",")?;
                let width = self.parse_usize_attribute("width")?;
                if self.peek_is(",") {
                    self.dropc()?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for decode; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }                (ir::NodePayload::Decode { arg, width }, maybe_id.unwrap())
            }
            "counted_for" => {
                // counted_for(init, trip_count=..., stride=..., body=..., invariant_args=[...])
                let init = self.parse_node_ref(&node_env, "counted_for init")?;
                self.drop_or_error(",")?;
                self.drop_or_error("trip_count=")?;
                let trip_count = self.pop_number_usize_or_error("trip_count")?;
                self.drop_or_error(",")?;
                self.drop_or_error("stride=")?;
                let stride = self.pop_number_usize_or_error("stride")?;
                self.drop_or_error(",")?;
                self.drop_or_error("body=")?;
                let body = self.pop_identifier_or_error("counted_for body")?;

                // Optional attributes: invariant_args=[...] and id=...
                let mut invariant_args: Vec<ir::NodeRef> = Vec::new();
                if self.try_drop(",") {
                    self.drop_whitespace_and_comments();
                    if self.peek_is("invariant_args=") {
                        let inv = self.parse_node_ref_array_attribute(
                            "invariant_args",
                            &node_env,
                            "counted_for invariant_args",
                        )?;
                        invariant_args = inv;
                        if self.try_drop(",") {
                            let id_attr = self.parse_id_attribute()?;
                            maybe_id = Some(id_attr);
                        }
                    } else {
                        let id_attr = self.parse_id_attribute()?;
                        maybe_id = Some(id_attr);
                    }
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for counted_for; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }
                (
                    ir::NodePayload::CountedFor {
                        init,
                        trip_count,
                        stride,
                        body,
                        invariant_args,
                    },
                    maybe_id.unwrap(),
                )
            }
            "encode" => {
                let arg = self.parse_node_ref(&node_env, "encode arg")?;
                if self.peek_is(",") {
                    self.dropc()?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for encode; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }                (ir::NodePayload::Encode { arg }, maybe_id.unwrap())
            }
            "one_hot" => {
                let arg = self.parse_node_ref(&node_env, "one_hot arg")?;
                self.drop_or_error(",")?;
                let lsb_prio = self.parse_bool_attribute("lsb_prio")?;
                if self.peek_is(",") {
                    self.dropc()?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for one_hot; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }                (ir::NodePayload::OneHot { arg, lsb_prio }, maybe_id.unwrap())
            }
            "sel" => {
                let selector = self.parse_node_ref(&node_env, "sel selector")?;
                self.drop_or_error(",")?;
                let cases = self.parse_node_ref_array_attribute("cases", &node_env, "sel cases")?;
                let mut default = None;
                if self.try_drop(", default=") {
                    default = Some(self.parse_node_ref(&node_env, "sel default node ref")?);
                }
                self.drop_whitespace_and_comments();
                if self.peek_is(", id=") {
                    self.drop_or_error(",")?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }

                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for sel; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }                (
                    ir::NodePayload::Sel {
                        selector,
                        cases,
                        default,
                    },
                    maybe_id.unwrap(),
                )
            }
            "priority_sel" => {
                let selector = self.parse_node_ref(&node_env, "priority_sel selector")?;
                self.drop_or_error(",")?;
                let cases =
                    self.parse_node_ref_array_attribute("cases", &node_env, "priority_sel cases")?;
                self.drop_or_error(",")?;
                self.drop_whitespace_and_comments();
                let default = if self.peek_is("default=") {
                    self.drop_or_error("default=")?;
                    Some(self.parse_node_ref(&node_env, "priority_sel default")?)
                } else {
                    None
                };
                if self.peek_is(",") {
                    self.dropc()?;
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for priority_sel; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }                (
                    ir::NodePayload::PrioritySel {
                        selector,
                        cases,
                        default,
                    },
                    maybe_id.unwrap(),
                )
            }
            "one_hot_sel" => {
                let selector = self.parse_node_ref(&node_env, "one_hot_sel selector")?;
                self.drop_or_error(",")?;
                let cases =
                    self.parse_node_ref_array_attribute("cases", &node_env, "one_hot_sel cases")?;
                if self.try_drop(",") {
                    let id_attr = self.parse_id_attribute()?;
                    maybe_id = Some(id_attr);
                }
                if maybe_id.is_none() {
                    return Err(ParseError::new(format!(
                        "expected id for one_hot_sel; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }                (
                    ir::NodePayload::OneHotSel { selector, cases },
                    maybe_id.unwrap(),
                )
            }
            "param" => {
                self.drop_or_error("name=")?;
                let name_attr = self.pop_identifier_or_error("param name")?;
                self.drop_or_error(",")?;
                let raw_id = self.parse_id_attribute()?;
                if raw_id == 0 {
                    return Err(ParseError::new(format!(
                        "param id must be greater than zero, got 0; rest_of_line: {:?}",
                        self.rest_of_line()
                    )));
                }
                // If either the provided name or id refer to an existing parameter
                // (from the function signature), require that they refer to the same
                // node. This prevents mismatches like name=x but id=2 when x is id=1.
                // If neither refer to an existing parameter, this is an unknown
                // parameter name/id reference and should be rejected.
                let by_name = node_env.name_id_to_ref(&NameOrId::Name(name_attr.clone()));
                let by_id = node_env.name_id_to_ref(&NameOrId::Id(raw_id));
                if by_name.is_some() || by_id.is_some() {
                    match (by_name, by_id) {
                        (Some(nr_name), Some(nr_id)) if nr_name == nr_id => {}
                        _ => {
                            return Err(ParseError::new(format!(
                                "param name/id mismatch: name={} id={}",
                                name_attr, raw_id
                            )));
                        }
                    }
                } else {
                    return Err(ParseError::new(format!(
                        "unknown parameter name in param node: {}",
                        name_attr
                    )));
                }
                (ir::NodePayload::Param, raw_id)
            }
            _ => {
                return Err(ParseError::new(format!(
                    "unexpected operator {:?}; rest_of_line: {:?}",
                    operator,
                    self.rest_of_line()
                )));
            }
        };

        let pos_attr = port_pos.or(self.maybe_drop_pos_attribute()?);
        self.drop_or_error_with_ctx(
            ")",
            &format!("end of node: {:?} operator: {:?}", name_or_id, operator),
        )?;

        let pos_data = if self.options.retain_pos_data {
            pos_attr.map(|p| {
                p.into_iter()
                    .map(|(f, l, c)| ir::Pos {
                        fileno: f,
                        lineno: l,
                        colno: c,
                    })
                    .collect()
            })
        } else {
            None
        };

        // Enforce dotted LHS consistency: '<prefix>.<digits>' must match
        // operator and id.
        if let Some(lhs_prefix) = dotted_prefix_opt.as_ref() {
            let expected_op = operator.as_str();
            if lhs_prefix != expected_op {
                return Err(ParseError::new(format!(
                    "node name dotted prefix '{}' does not match operator '{}'",
                    lhs_prefix, expected_op
                )));
            }
            if let NameOrId::Id(lhs_id) = name_or_id {
                if lhs_id != id {
                    return Err(ParseError::new(format!(
                        "node name id suffix {} does not match id attribute {}",
                        lhs_id, id
                    )));
                }
            }
        }

        Ok(ir::Node {
            text_id: id,
            name: match name_or_id {
                NameOrId::Id(..) => None,
                NameOrId::Name(name) => Some(name),
            },
            ty: node_ty,
            payload,
            pos: pos_data,
        })
    }

    fn add_param_node(
        &mut self,
        node: ir::Node,
        node_env: &mut IrNodeEnv,
        nodes: &mut Vec<ir::Node>,
    ) -> Result<ir::NodeRef, ParseError> {
        assert!(!nodes.is_empty(), "nodes should not be empty");
        let node_ref = ir::NodeRef { index: nodes.len() };
        node_env
            .add(node.name.clone(), node.text_id, node_ref)
            .map_err(ParseError::new)?;
        nodes.push(node);
        Ok(node_ref)
    }

    /// Parses inner attributes at the current position (`#![...]`).
    pub fn parse_inner_attributes(&mut self) -> Result<Vec<String>, ParseError> {
        let mut attrs: Vec<String> = Vec::new();
        while self.at_attribute() {
            let (_, source) = self.parse_attribute(AttributePosition::Inner)?;
            attrs.push(source);
        }
        Ok(attrs)
    }

    fn parse_bool_literal(value: &str) -> Result<bool, ParseError> {
        match value {
            "true" => Ok(true),
            "false" => Ok(false),
            _ => Err(ParseError::new(format!(
                "expected boolean literal, got {:?}",
                value
            ))),
        }
    }

    /// Like parse_fn but with pre-scanned outer attributes supplied by caller.
    pub fn parse_fn_with_outer(&mut self, outer_attrs: Vec<String>) -> Result<ir::Fn, ParseError> {
        let attrs = outer_attrs
            .iter()
            .map(|attr| parse_outer_attribute(attr))
            .collect::<Result<_, _>>()?;
        self.parse_fn_with_attributes(attrs)
    }

    /// Parses a function body after the attributes preceding its declaration.
    fn parse_fn_with_attributes(
        &mut self,
        outer_attrs: Vec<ir::OuterAttribute>,
    ) -> Result<ir::Fn, ParseError> {
        if outer_attrs
            .iter()
            .any(|attr| attr.as_source_block().is_some())
        {
            return Err(ParseError::new(
                "source_block may only annotate a block".into(),
            ));
        }
        self.drop_or_error("fn")?;
        let fn_name = self.pop_identifier_or_error("fn name")?;

        // Parse the parameter text -- these are of the form `name: type id=n`
        let parameter_nodes = self.parse_params()?;

        self.drop_or_error("->")?;
        let ret_ty = self.parse_type()?;
        self.drop_or_error("{")?;

        // Collect inner attributes immediately after the signature.
        let inner_attrs: Vec<String> = self.parse_inner_attributes()?;

        let mut nodes = vec![ir::Node {
            text_id: 0,
            name: Some("reserved_zero_node".to_string()),
            ty: ir::Type::nil(),
            payload: ir::NodePayload::Nil,
            pos: None,
        }];

        let mut node_env = IrNodeEnv::new();

        // For each of the params add it as a node.
        let params = parameter_nodes
            .into_iter()
            .map(|node| self.add_param_node(node, &mut node_env, &mut nodes))
            .collect::<Result<Vec<_>, _>>()?;

        let mut ret_node_ref: Option<ir::NodeRef> = None;
        while !self.try_drop("}") {
            let is_ret = self.try_drop("ret ");
            let node = self.parse_node(&mut node_env)?;
            let node_ref = if matches!(node.payload, ir::NodePayload::Param) {
                // A body param(...) refers to an existing signature node;
                // parse_node has already checked that its name and ID agree.
                let existing = node_env
                    .name_id_to_ref(&crate::ir_node_env::NameOrId::Id(node.text_id))
                    .copied()
                    .ok_or_else(|| {
                        ParseError::new(format!(
                            "param id={} does not reference a signature parameter",
                            node.text_id
                        ))
                    })?;
                let existing_node = &mut nodes[existing.index];
                if !matches!(existing_node.payload, ir::NodePayload::Param) {
                    return Err(ParseError::new(format!(
                        "param id={} does not reference a signature parameter",
                        node.text_id
                    )));
                }
                if existing_node.ty != node.ty {
                    return Err(ParseError::new(format!(
                        "param id={} type mismatch: header {} vs node {}",
                        node.text_id, existing_node.ty, node.ty
                    )));
                }
                // libxls v0.63.0 emits positions on returned parameters during
                // DSLX conversion, then drops them on an IR text round trip.
                // PIR keeps those positions on the signature node.
                if node.pos.is_some() {
                    existing_node.pos = node.pos;
                }
                existing
            } else {
                let node_ref = ir::NodeRef { index: nodes.len() };
                node_env
                    .add(node.name.clone(), node.text_id, node_ref)
                    .map_err(ParseError::new)?;
                nodes.push(node);
                node_ref
            };
            if is_ret {
                ret_node_ref = Some(node_ref);
            }
        }
        // If the return type is not the same type as the return node, then we
        // flag a validation error.
        if let Some(ret_nr) = ret_node_ref {
            let ret_node = &nodes[ret_nr.index];
            if ret_node.ty != ret_ty {
                return Err(ParseError::new(format!(
                    "return type mismatch; expected: {}, got: {} from node: {}",
                    ret_ty, ret_node.ty, ret_node.text_id
                )));
            }
        }

        Ok(ir::Fn {
            graph: ir::NodeGraph {
                name: fn_name,
                nodes,
                outer_attrs,
                inner_attrs,
            },
            params,
            ret_ty,
            ret_node_ref,
        })
    }

    pub fn parse_fn(&mut self) -> Result<ir::Fn, ParseError> {
        let attrs = self.parse_outer_attributes()?;
        self.parse_fn_with_attributes(attrs)
    }

    /// Parses a complete XLS function declaration, preserving attributes,
    /// invokes and the function body as printed by libxls.
    pub fn parse_function_declaration(&mut self) -> Result<ir::Fn, ParseError> {
        let attrs = self.parse_outer_attributes()?;
        // The top marker belongs to the enclosing package.
        self.try_drop_keyword("top");
        let f = self.parse_fn_with_attributes(attrs)?;
        if !self.at_eof() {
            return Err(ParseError::new(format!(
                "unexpected text after function '{}'",
                f.name
            )));
        }
        Ok(f)
    }

    /// Parses a block, retaining ports as ordinary graph nodes.
    pub fn parse_block(&mut self) -> Result<Block, ParseError> {
        let attrs = self.parse_outer_attributes()?;
        self.parse_block_with_attributes(attrs)
    }

    /// Parse a standalone block, retaining its optional `top` marker.
    pub fn parse_block_with_top(&mut self) -> Result<(Block, bool), ParseError> {
        let attrs = self.parse_outer_attributes()?;
        let is_top = self.try_drop_keyword("top");
        self.drop_whitespace_and_comments();
        let block = self.parse_block_with_attributes(attrs)?;
        if !self.at_eof() {
            return Err(ParseError::new(
                "unexpected text after standalone block".into(),
            ));
        }
        Ok((block, is_top))
    }

    /// Parses a block and attaches attributes preceding its declaration.
    pub fn parse_block_with_outer(
        &mut self,
        outer_attrs: Vec<String>,
    ) -> Result<Block, ParseError> {
        let attrs = outer_attrs
            .iter()
            .map(|attr| parse_outer_attribute(attr))
            .collect::<Result<_, _>>()?;
        self.parse_block_with_attributes(attrs)
    }

    /// Parses a block body after the attributes preceding its declaration.
    fn parse_block_with_attributes(
        &mut self,
        outer_attrs: Vec<ir::OuterAttribute>,
    ) -> Result<Block, ParseError> {
        self.drop_or_error("block")?;
        let block_name = self.pop_identifier_or_error("block name")?;
        let mut clock_port_name = None;
        let mut header_ports = BTreeMap::new();
        let mut port_order = Vec::new();
        let mut header_port_names = BTreeSet::new();
        self.drop_or_error("(")?;
        while !self.try_drop(")") {
            let name = self.pop_identifier_or_error("block port name")?;
            if !header_port_names.insert(name.clone()) {
                return Err(ParseError::new(format!(
                    "duplicate port '{}' in block '{}'",
                    name, block_name
                )));
            }
            port_order.push(name.clone());
            self.drop_or_error(":")?;
            if self.try_drop("clock") {
                if clock_port_name.replace(name).is_some() {
                    return Err(ParseError::new(format!(
                        "block '{}' has multiple clock ports",
                        block_name
                    )));
                }
            } else {
                header_ports.insert(name, self.parse_type()?);
            }
            if !self.try_drop(",") {
                self.drop_or_error(")")?;
                break;
            }
        }
        self.drop_or_error("{")?;
        let mut block = Block::new(&block_name);
        block.outer_attrs = outer_attrs;
        let mut parsed_reset = None;
        while self.at_attribute() {
            let (kind, source) = self.parse_attribute(AttributePosition::Inner)?;
            if let ir::OuterAttributeKind::Reset(reset) = kind {
                if parsed_reset.replace(reset).is_some() {
                    return Err(ParseError::new(
                        "multiple reset attributes in block".to_string(),
                    ));
                }
            } else {
                block.inner_attrs.push(source);
            }
        }
        let mut net_names = BTreeSet::new();
        let mut node_env = IrNodeEnv::new();
        let mut port_nodes = BTreeMap::new();
        let mut add_port = |name: &str, ty: &ir::Type, port: BlockPort| -> Result<(), ParseError> {
            let declared_ty = header_ports.get(name).ok_or_else(|| {
                ParseError::new(format!("port '{}' not found in block header ports", name))
            })?;
            if declared_ty != ty {
                return Err(ParseError::new(format!(
                    "port '{}' type mismatch: header declares {}, node has {}",
                    name, declared_ty, ty
                )));
            }
            if port_nodes.insert(name.to_owned(), port).is_some() {
                return Err(ParseError::new(format!(
                    "duplicate port node '{}' in block '{}'",
                    name, block_name
                )));
            }
            Ok(())
        };
        let mut register_names = std::collections::HashSet::new();
        let mut instantiation_names = std::collections::HashSet::new();
        while !self.try_drop("}") {
            self.drop_whitespace_and_comments();
            let start = self.offset;
            if self.try_drop_keyword("ext_inout_net") {
                self.drop_whitespace_and_comments();
                if !self.peek_is(":") {
                    let net = self.parse_inout_net()?;
                    if !net_names.insert(net.name.clone()) {
                        return Err(ParseError::new(format!(
                            "duplicate inout net '{}' in block '{block_name}'",
                            net.name
                        )));
                    }
                    block.inout_nets.push(net);
                    continue;
                }
                // A declaration keyword can also be an ordinary SSA node name.
                self.offset = start;
            }
            if self.try_drop_keyword("reg") {
                block
                    .registers
                    .push(self.parse_register_decl(&block_name, &mut register_names)?);
                continue;
            }
            if self.try_drop_keyword("instantiation") {
                block
                    .instantiations
                    .push(self.parse_instantiation_decl(&block_name, &mut instantiation_names)?);
                continue;
            }
            let node = self.parse_node_with_block_header(&mut node_env, Some(&header_ports))?;
            let node_ref = ir::NodeRef {
                index: block.nodes.len(),
            };
            // The environment replaces existing bindings, so reject collisions
            // before inserting any block node, including actual output ports.
            if node_env
                .name_id_to_ref(&NameOrId::Id(node.text_id))
                .is_some()
            {
                return Err(ParseError::new(format!(
                    "duplicate node id {} in block '{}'",
                    node.text_id, block_name
                )));
            }
            if let Some(name) = &node.name {
                if node_env
                    .name_id_to_ref(&NameOrId::Name(name.clone()))
                    .is_some()
                {
                    return Err(ParseError::new(format!(
                        "duplicate node name '{}' in block '{}'",
                        name, block_name
                    )));
                }
            }
            let port = match &node.payload {
                ir::NodePayload::InputPort { name, .. } => {
                    Some((name, &node.ty, BlockPort::Input(node_ref)))
                }
                ir::NodePayload::ExtInoutPort {
                    name, port_type, ..
                } => Some((name, port_type, BlockPort::Inout(node_ref))),
                ir::NodePayload::OutputPort { name, arg, .. } => {
                    if node.ty != ir::Type::nil() {
                        return Err(ParseError::new(format!(
                            "output_port '{}' must have () node type, got {}",
                            name, node.ty
                        )));
                    }
                    Some((name, block.get_node_ty(*arg), BlockPort::Output(node_ref)))
                }
                _ => None,
            };
            if let Some((name, ty, port)) = port {
                add_port(name, ty, port)?;
            }
            node_env
                .add(node.name.clone(), node.text_id, node_ref)
                .map_err(ParseError::new)?;
            block.nodes.push(node);
        }
        for name in port_order {
            let port = if clock_port_name.as_ref() == Some(&name) {
                BlockPort::Clock(name)
            } else {
                port_nodes.remove(&name).ok_or_else(|| {
                    ParseError::new(format!("no port node for header-declared port '{}'", name))
                })?
            };
            block.ports.push(port);
        }
        if let Some(reset) = parsed_reset {
            let port = block.get_input_port(&reset.port_name).ok_or_else(|| {
                ParseError::new(format!(
                    "reset port '{}' must name an input port",
                    reset.port_name
                ))
            })?;
            if block.port_type(port) != &ir::Type::Bits(1) {
                return Err(ParseError::new(format!(
                    "reset port '{}' must have bits[1] type",
                    reset.port_name
                )));
            }
            block.reset = Some(BlockReset {
                port,
                asynchronous: reset.asynchronous,
                active_low: reset.active_low,
            });
        }
        Ok(block)
    }

    /// Distinguish a package from standalone IR after leading comments.
    pub fn starts_with_package(&mut self) -> bool {
        self.drop_whitespace_and_comments();
        self.peek_keyword_is("package")
    }

    /// Parses a package, recovering native PIR extension ops from their FFI
    /// wrappers.
    pub fn parse_package(&mut self) -> Result<ir::Package, ParseError> {
        let mut pkg = self.parse_package_preserving_ffi_invokes()?;
        convert_ffi_invokes_to_extension_ops(&mut pkg)?;
        Ok(pkg)
    }

    /// Reads a libxls package dump's name and verbatim source paths, leaving
    /// the parser at the first member. DumpIr writes filenames unescaped, so
    /// a literal newline that mimics a declaration boundary in a filename is
    /// indistinguishable from the boundary between separate declarations.
    pub fn parse_xls_package_header(&mut self) -> Result<ir::Package, ParseError> {
        self.parse_package_header_with_file_paths(FilePathSyntax::XlsDump)
    }

    /// Parses functions and blocks from a libxls package dump, reading source
    /// paths verbatim and preserving FFI declarations and invokes as written.
    pub fn parse_xls_package(&mut self) -> Result<ir::Package, ParseError> {
        let package = self.parse_xls_package_header()?;
        self.parse_package_members(package, FilePathSyntax::XlsDump)
    }

    fn parse_package_header_with_file_paths(
        &mut self,
        syntax: FilePathSyntax,
    ) -> Result<ir::Package, ParseError> {
        self.drop_keyword_or_error("package", "package header")?;
        self.drop_whitespace_and_comments();
        let start = self.offset;
        while let Some(c) = self.peekc() {
            // Comments and member attributes can directly follow the name.
            if matches!(c, ' ' | '\t' | '\n' | '\r' | '#') || self.peek_is("//") {
                break;
            }
            self.offset += 1;
        }
        let name: String = self.chars[start..self.offset].iter().collect();
        if !is_valid_package_name(&name) {
            return Err(ParseError::new(format!(
                "expected identifier for package name, got {name:?}"
            )));
        }
        let mut file_table = FileTable::new();
        self.drop_whitespace_and_comments();
        while self.peek_keyword_is("file_number") {
            self.parse_file_number(&mut file_table, syntax)?;
            self.drop_whitespace_and_comments();
        }
        Ok(ir::Package {
            name,
            file_table,
            members: Vec::new(),
            top: None,
        })
    }

    /// Parses declarations and invokes as written so callers can inspect FFI
    /// before lifting.
    pub fn parse_package_preserving_ffi_invokes(&mut self) -> Result<ir::Package, ParseError> {
        let package = self.parse_package_header_with_file_paths(FilePathSyntax::Pir)?;
        self.parse_package_members(package, FilePathSyntax::Pir)
    }

    /// Reads the declarations following a previously parsed package header.
    fn parse_package_members(
        &mut self,
        mut package: ir::Package,
        file_path_syntax: FilePathSyntax,
    ) -> Result<ir::Package, ParseError> {
        log::debug!("parse_package: {}", package.name);
        while !self.at_eof() {
            let outer_attrs = self.parse_outer_attributes()?;
            if self.try_drop_keyword("top") {
                if package.top.is_some() {
                    return Err(ParseError::new("top declared more than once".to_string()));
                }
                // Allow whitespace/comments between `top` and the next keyword.
                self.drop_whitespace_and_comments();
                if self.peek_keyword_is("fn") {
                    let f = self.parse_fn_with_attributes(outer_attrs)?;
                    package.top = Some((f.name.clone(), MemberType::Function));
                    package.members.push(PackageMember::Function(f));
                } else if self.peek_keyword_is("block") {
                    // Allow top block (even if not present in inputs yet).
                    let block = self.parse_block_with_attributes(outer_attrs)?;
                    package.top = Some((block.name.clone(), MemberType::Block));
                    package.members.push(PackageMember::Block(block));
                } else {
                    return Err(ParseError::new(format!(
                        "expected fn or block after top; rest: {:?}",
                        self.rest()
                    )));
                }
            } else if self.peek_keyword_is("fn") {
                let f = self.parse_fn_with_attributes(outer_attrs)?;
                package.members.push(PackageMember::Function(f));
            } else if self.peek_keyword_is("block") {
                let block = self.parse_block_with_attributes(outer_attrs)?;
                package.members.push(PackageMember::Block(block));
            } else if self.peek_keyword_is("proc") {
                return Err(ParseError::new(format!(
                    "only functions are supported, got proc; rest: {:?}",
                    self.rest()
                )));
            } else if self.peek_keyword_is("chan") {
                return Err(ParseError::new(format!(
                    "only functions are supported, got chan; rest: {:?}",
                    self.rest()
                )));
            } else if self.peek_keyword_is("file_number") {
                if !outer_attrs.is_empty() {
                    return Err(ParseError::new(
                        "attributes are not supported on file_number declarations".to_string(),
                    ));
                }
                self.parse_file_number(&mut package.file_table, file_path_syntax)?;
            } else {
                return Err(ParseError::new(format!(
                    "expected top, fn, block, or file_number, got {:?}; rest: {:?}",
                    self.peekc(),
                    self.rest()
                )));
            }
        }
        Ok(package)
    }
}

fn block_instantiation_attributes(inst: &ir::Instantiation) -> Vec<String> {
    let mut attributes = vec![format!("block={}", inst.block)];
    if let Some(name) = &inst.source_name {
        attributes.push(format!("source_name={name}"));
    }
    if let Some(index) = &inst.source_replica_index {
        attributes.push(format!("source_replica_index={index:?}"));
    }
    attributes
}

/// Adds external instantiation maps in canonical attribute order.
fn append_extern_block_map_attributes(
    attributes: &mut Vec<String>,
    parameters: &BTreeMap<String, String>,
    input_casts: &BTreeMap<String, String>,
) {
    for (attribute, entries) in [("parameters", parameters), ("input_casts", input_casts)] {
        if !entries.is_empty() {
            attributes.push(format!(
                "{attribute}={}",
                ir::format_extern_block_string_map(entries)
            ));
        }
    }
}

/// Emits a block with its declared port order and ordinary graph-node IDs.
pub fn emit_block(block: &Block, is_top: bool) -> String {
    let header_parts: Vec<String> = block
        .ports
        .iter()
        .map(|port| match port {
            BlockPort::Input(nr) | BlockPort::Output(nr) | BlockPort::Inout(nr) => {
                format!("{}: {}", block.port_name(*nr), block.port_type(*nr))
            }
            BlockPort::Clock(name) => format!("{}: clock", name),
        })
        .collect();
    let mut lines: Vec<String> = block
        .inner_attrs
        .iter()
        .map(|attr| format!("  {}", attr))
        .collect();
    if let Some(reset) = &block.reset {
        lines.push(format!(
            "  #![reset(port=\"{}\", asynchronous={}, active_low={})]",
            ir::escape_xls_ir_string(block.port_name(reset.port)),
            reset.asynchronous,
            reset.active_low,
        ));
    }
    for net in &block.inout_nets {
        lines.push(format!("  ext_inout_net {}({})", net.name, net.ty));
    }
    for reg in &block.registers {
        if let Some(reset_value) = &reg.reset_value {
            lines.push(format!(
                "  reg {}({}, reset_value={})",
                reg.name,
                reg.ty,
                reset_value.to_string_fmt_no_prefix(crate::IrFormatPreference::Default),
            ));
        } else {
            lines.push(format!("  reg {}({})", reg.name, reg.ty));
        }
    }
    for inst in &block.instantiations {
        lines.push(match &inst.kind {
            ir::InstantiationKind::Block => format!(
                "  instantiation {}({}, kind=block)",
                inst.name,
                block_instantiation_attributes(inst).join(", ")
            ),
            ir::InstantiationKind::Extern => format!(
                "  instantiation {}(foreign_function={}, kind=extern)",
                inst.name, inst.block
            ),
            ir::InstantiationKind::BehavioralExternBlock {
                module_name,
                parameters,
                input_casts,
            } => {
                let mut attributes = block_instantiation_attributes(inst);
                if module_name != &inst.block {
                    attributes.push(format!("module_name={module_name}"));
                }
                append_extern_block_map_attributes(&mut attributes, parameters, input_casts);
                attributes.push("kind=behavioral_extern_block".to_string());
                format!("  instantiation {}({})", inst.name, attributes.join(", "))
            }
            ir::InstantiationKind::OpaqueExternBlock {
                ports,
                parameters,
                input_casts,
            } => {
                let ports = ports
                    .iter()
                    .map(|port| {
                        let name = &port.name;
                        match &port.kind {
                            ir::OpaqueExternPortKind::Clock => format!("{name}:clock"),
                            ir::OpaqueExternPortKind::Input(ty) => format!("{name}:input {ty}"),
                            ir::OpaqueExternPortKind::Output(ty) => format!("{name}:output {ty}"),
                            ir::OpaqueExternPortKind::Inout(ty) => format!("{name}:inout {ty}"),
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                let mut attributes = vec![
                    format!("module_name={}", inst.block),
                    format!("ports={{{ports}}}"),
                ];
                append_extern_block_map_attributes(&mut attributes, parameters, input_casts);
                attributes.push("kind=opaque_extern_block".to_string());
                format!("  instantiation {}({})", inst.name, attributes.join(", "))
            }
        });
    }
    for node in &block.nodes {
        if let Some(line) = node.to_string(&block.graph) {
            lines.push(format!("  {}", line));
        }
    }
    let mut out = String::new();
    for attr in &block.outer_attrs {
        out.push_str(attr.as_str());
        out.push('\n');
    }
    if is_top {
        out.push_str("top ");
    }
    out.push_str(&format!(
        "block {}({}) {{\n",
        block.name,
        header_parts.join(", ")
    ));
    if !lines.is_empty() {
        out.push_str(&lines.join("\n"));
        out.push('\n');
    }
    out.push('}');
    out
}

impl Parser {
    /// Parses a package from the input and verifies the resulting IR.
    pub fn parse_and_verify_package(&mut self) -> Result<ir::Package, ParseOrValidateError> {
        let pkg = self.parse_package()?;
        ir_verify::verify_package(&pkg)?;
        Ok(pkg)
    }

    /// Compatibility name for [`Self::parse_and_verify_package`].
    pub fn parse_and_validate_package(&mut self) -> Result<ir::Package, ParseOrValidateError> {
        self.parse_and_verify_package()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::IrFormatPreference;

    #[test]
    fn test_parse_simple_fn() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = "package simple_fn

top fn main() -> bits[32] {
  ret literal.1: bits[32] = literal(value=1, id=1)
}\n";
        let mut parser = Parser::new(input);
        let package = parser.parse_package().unwrap();
        assert_eq!(package.to_string(), input);
    }

    #[test]
    fn test_parse_sample_package() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = "package shll_folding_overlarge

top fn candidate_main() -> bits[11] {
  literal.1305: bits[11] = literal(value=0, id=1305)
  literal.1302: bits[11] = literal(value=1024, id=1302)
  shll.1303: bits[11] = shll(literal.1305, literal.1302, id=1303)
  ret shll.1304: bits[11] = shll(shll.1303, literal.1302, id=1304)
}\n";
        let mut parser = Parser::new(input);
        let package = parser.parse_package().unwrap();
        assert_eq!(package.to_string(), input);
    }

    #[test]
    fn test_parse_package_two_fns() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = "package two_functions

fn foo(x: bits[8] id=1) -> bits[8] {
  ret neg.2: bits[8] = neg(x, id=2)
}

fn bar(x: bits[8] id=3) -> bits[8] {
  ret not.4: bits[8] = not(x, id=4)
}\n";
        let mut parser = Parser::new(input);
        let package = parser.parse_package().unwrap();
        assert_eq!(package.to_string(), input);
    }

    #[test]
    fn test_parse_file_number() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = "file_number 1 \"foo.x\"";
        let mut parser = Parser::new(input);
        let file_table = parser
            .parse_file_number(&mut FileTable::new(), FilePathSyntax::Pir)
            .unwrap();
        println!("{:?}", file_table);
    }

    #[test]
    fn test_parse_file_number_rejects_leading_zero_decimal() {
        let mut parser = Parser::new("file_number 00 \"foo.x\"");
        let err = parser
            .parse_file_number(&mut FileTable::new(), FilePathSyntax::Pir)
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("invalid leading-zero decimal number \"00\"")
        );
    }

    #[test]
    fn test_parse_id_attribute_rejects_leading_zero_decimal() {
        let mut parser = Parser::new("literal.1: bits[32] = literal(value=1, id=01)");
        let err = parser.parse_node(&mut IrNodeEnv::new()).unwrap_err();
        assert!(
            err.to_string()
                .contains("invalid leading-zero decimal number \"01\"")
        );
    }

    #[test]
    fn test_parse_file_number_rejects_leading_underscore() {
        let mut parser = Parser::new("file_number ___2_ \"foo.x\"");
        let err = parser
            .parse_file_number(&mut FileTable::new(), FilePathSyntax::Pir)
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("invalid underscore placement in decimal number")
        );
    }

    #[test]
    fn test_parse_file_number_rejects_trailing_underscore() {
        let mut parser = Parser::new("file_number 2_ \"foo.x\"");
        let err = parser
            .parse_file_number(&mut FileTable::new(), FilePathSyntax::Pir)
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("invalid trailing underscore in decimal number")
        );
    }

    #[test]
    fn test_parse_file_number_rejects_repeated_underscores() {
        let mut parser = Parser::new("file_number 2__3 \"foo.x\"");
        let err = parser
            .parse_file_number(&mut FileTable::new(), FilePathSyntax::Pir)
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("invalid underscore placement in decimal number")
        );
    }

    #[test]
    fn test_parse_file_number_rejects_i32_overflow() {
        let mut parser = Parser::new("file_number 2147483648 \"foo.x\"");
        let err = parser
            .parse_file_number(&mut FileTable::new(), FilePathSyntax::Pir)
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("file number 2147483648 exceeds the XLS maximum of 2147483647")
        );
    }

    #[test]
    fn test_parse_file_number_decodes_c_escapes() {
        let mut parser = Parser::new(r#"file_number 2 "a\"b\\c\n\141\u03bb""#);
        let mut file_table = FileTable::new();
        parser
            .parse_file_number(&mut file_table, FilePathSyntax::Pir)
            .unwrap();
        assert_eq!(file_table.id_to_path[&2], "a\"b\\c\na\u{03bb}");
    }

    #[test]
    fn file_number_decodes_the_low_byte_of_an_octal_escape() {
        let source = r#"package p
file_number 1 "source\501test.x"
"#;
        xlsynth::IrPackage::parse_ir(source, None).unwrap();
        let pkg = Parser::new(source).parse_package().unwrap();
        assert_eq!(pkg.file_table.id_to_path[&1], "sourceAtest.x");
    }

    #[test]
    fn test_parse_package_rejects_outer_attribute_on_file_number() {
        let mut parser = Parser::new(
            r#"package p
#[non_synth]
file_number 2 "foo.x"
"#,
        );
        let err = parser.parse_package().unwrap_err();
        assert!(
            err.to_string()
                .contains("attributes are not supported on file_number declarations")
        );
    }

    #[test]
    fn test_parse_package_rejects_multiple_top_declarations() {
        let input = r#"package test

top block first() {
}

top block second() {
}
"#;
        let err = Parser::new(input).parse_package().unwrap_err();
        assert_eq!(err.msg, "top declared more than once");
    }

    #[test]
    fn test_parse_package_rejects_newline_after_escaped_quote() {
        let mut parser = Parser::new("package l\nfile_number 1 \"act\\\"\nfile_number 2 \"d'\"\n");
        let err = parser.parse_package().unwrap_err();
        assert!(err.to_string().contains("unterminated quoted string"));
    }

    #[test]
    fn test_package_file_number_c_escapes_round_trip() {
        let mut parser = Parser::new(
            r#"package p
file_number 2 "a\"b\\c\n\141\u03bb"
"#,
        );
        let pkg = parser.parse_package().unwrap();
        let emitted = pkg.to_string();
        assert_eq!(
            emitted,
            r#"package p

file_number 2 """a"b\c
aλ"""

"#
        );
        let reparsed = Parser::new(&emitted).parse_package().unwrap();
        assert_eq!(reparsed.file_table.id_to_path, pkg.file_table.id_to_path);
        let xls = xlsynth::IrPackage::parse_ir(&emitted, None).unwrap();
        assert_eq!(
            xls.to_string(),
            format!(
                "package p\n\nfile_number 2 \"{}\"\n",
                pkg.file_table.id_to_path[&2]
            )
        );
    }

    #[test]
    fn libxls_header_paths_round_trip_verbatim_through_both_parsers() {
        let source = r#"package p

file_number 0 """a"b.x"""
file_number 1 """a"

more.x"""
file_number 2 "C:\tmp\a\z\foo.x"

fn f() -> bits[1] {
  ret x: bits[1] = literal(value=0, id=1)
}
"#;
        let dump = xlsynth::IrPackage::parse_ir(source, None)
            .unwrap()
            .to_string();
        let mut parser = Parser::new(&dump);
        let mut pkg = parser.parse_xls_package_header().unwrap();
        assert_eq!(pkg.file_table.id_to_path[&0], "a\"b.x");
        assert_eq!(pkg.file_table.id_to_path[&1], "a\"\n\nmore.x");
        assert_eq!(pkg.file_table.id_to_path[&2], r"C:\tmp\a\z\foo.x");
        let function = parser.parse_function_declaration().unwrap();
        pkg.members.push(PackageMember::Function(function));
        let emitted = pkg.to_string();
        let complete = Parser::new(&dump).parse_xls_package().unwrap();
        assert_eq!(complete.to_string(), emitted);
        for input in [source, dump.as_str(), emitted.as_str()] {
            let package = parse_xls_ir_package(input).unwrap();
            assert_eq!(package.to_string(), emitted);
        }
        let pir = Parser::new(&emitted).parse_package().unwrap();
        assert_eq!(pir.file_table.id_to_path, pkg.file_table.id_to_path);
        let reparsed = xlsynth::IrPackage::parse_ir(&emitted, None).unwrap();
        assert_eq!(reparsed.to_string(), dump);
    }

    #[test]
    fn native_header_rejects_a_truncated_file_declaration() {
        let dump = "package p\n\nfile_number 0 \"a\"b.x\n\nfn f() -> bits[1] {}\n";
        let err = Parser::new(dump).parse_xls_package_header().unwrap_err();
        assert_eq!(err.msg, "unterminated file_number path in XLS dump");
        assert!(parse_xls_ir_package(dump).is_err());
    }

    #[test]
    fn external_xls_ir_preserves_member_errors_after_the_file_table() {
        let source = r#"package p

file_number 0 "C:\tmp\foo.x"

top block broken(clk: clock) { not_an_ir_node }
"#;
        let expected = xlsynth::IrPackage::parse_ir(source, None)
            .err()
            .expect("malformed block must fail to parse");
        let actual = parse_xls_ir_package(source).unwrap_err();
        assert_eq!(actual.msg, expected.to_string());
    }

    #[test]
    fn native_file_table_can_precede_channels_and_procs() {
        let proc = "proc counter(state: bits[32], init={0}) { next (state) }";
        let channel_and_proc = r#"chan c(bits[32], id=1, kind=streaming, flow_control=none, ops=receive_only)
proc consume(t: token, init={token}) {
  r: (token, bits[32]) = receive(t, channel=c)
  next (t)
}"#;
        for (declarations, first_member) in [(proc, "proc"), (channel_and_proc, "chan")] {
            let source = format!("package p\nfile_number 0 \"pipeline.x\"\n{declarations}");
            let dump = xlsynth::IrPackage::parse_ir(&source, None)
                .unwrap()
                .to_string();
            let mut parser = Parser::new(&dump);
            let pkg = parser.parse_xls_package_header().unwrap();
            assert_eq!(pkg.file_table.id_to_path[&0], "pipeline.x");
            assert!(parser.peek_keyword_is(first_member));
        }
    }

    #[test]
    fn file_paths_without_a_verbatim_spelling_round_trip_through_pir() {
        let mut pkg = Parser::new("package p").parse_package().unwrap();
        for (id, path) in ["trailing\\", "trailing\"", "a\"\"\"b", "a\0b"]
            .iter()
            .enumerate()
        {
            pkg.file_table.add(id, path.to_string()).unwrap();
        }
        let emitted = pkg.to_string();
        let reparsed = Parser::new(&emitted).parse_package().unwrap();
        assert_eq!(reparsed.file_table.id_to_path, pkg.file_table.id_to_path);
    }

    #[test]
    fn test_parse_literal_node_with_id() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = "literal.1: bits[32] = literal(value=1, id=1)";
        let mut parser = Parser::new(input);
        let node = parser.parse_node(&mut IrNodeEnv::new()).unwrap();
        println!("{:?}", node);
    }

    #[test]
    fn test_parse_hex_literal_node() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = "literal.1: bits[8] = literal(value=0x2a, id=1)";
        let mut parser = Parser::new(input);
        let node = parser.parse_node(&mut IrNodeEnv::new()).unwrap();
        if let ir::NodePayload::Literal(value) = node.payload {
            assert_eq!(value.to_string_fmt(IrFormatPreference::Hex), "bits[8]:0x2a");
        } else {
            panic!("expected literal node");
        }
    }

    #[test]
    fn test_parse_hex_literal_with_underscores() {
        let _ = env_logger::builder().is_test(true).try_init();
        let ir = r#"package underscore

fn foo() -> bits[65] {
  ret literal.1: bits[65] = literal(value=0x1_ffff_ffff_ffff_fffe, id=1)
}
"#;

        // Verify the C++ parser accepts this IR.
        let _pkg = xlsynth::IrPackage::parse_ir(ir, None).unwrap();

        // Verify the Rust parser accepts the same IR and parses the literal
        // correctly.
        let mut parser = Parser::new(ir);
        let pkg = parser.parse_package().unwrap();
        let f = pkg.get_fn("foo").unwrap();
        if let ir::NodePayload::Literal(v) = &f.nodes[1].payload {
            assert_eq!(
                v.to_string_fmt(IrFormatPreference::Hex),
                "bits[65]:0x1_ffff_ffff_ffff_fffe"
            );
        } else {
            panic!("expected literal node");
        }
    }

    #[test]
    fn test_roundtrip_via_xls_parser() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = r#"package t

fn foo() -> (bits[8], bits[8], bits[8]) {
  literal.1: bits[8] = literal(value=0x2a, id=1)
  literal.2: bits[8] = literal(value=0b1100, id=2)
  literal.3: bits[8] = literal(value=5, id=3)
  ret tuple.4: (bits[8], bits[8], bits[8]) = tuple(literal.1, literal.2, literal.3, id=4)
}
"#;

        let cxx_pkg = xlsynth::IrPackage::parse_ir(input, None).unwrap();
        let formatted = cxx_pkg.to_string();

        let mut parser = Parser::new(&formatted);
        let pkg = parser.parse_package().unwrap();

        let f = pkg.get_fn("foo").unwrap();
        if let ir::NodePayload::Literal(v) = &f.nodes[1].payload {
            assert_eq!(v.to_string_fmt(IrFormatPreference::Hex), "bits[8]:0x2a");
        } else {
            panic!("expected literal");
        }
        if let ir::NodePayload::Literal(v) = &f.nodes[2].payload {
            assert_eq!(
                v.to_string_fmt(IrFormatPreference::Binary),
                "bits[8]:0b1100"
            );
        } else {
            panic!("expected literal");
        }
        if let ir::NodePayload::Literal(v) = &f.nodes[3].payload {
            assert_eq!(v.to_string_fmt(IrFormatPreference::Default), "bits[8]:5");
        } else {
            panic!("expected literal");
        }
    }

    #[test]
    fn test_parse_outer_ffi_proto_attribute_with_triple_quotes() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = r#"package ffi_attr

#[ffi_proto("""code_template: "verilog_module {fn} (.a({x}), .out({return})); /* keep [7:0] */"
""")]
fn ffi_callee(x: bits[8] id=1) -> bits[8] {
  ret add.2: bits[8] = add(x, x, id=2)
}
"#;

        let mut parser = Parser::new(input);
        let package = parser.parse_package().unwrap();
        let f = package.get_fn("ffi_callee").expect("ffi_callee present");
        assert_eq!(f.outer_attrs.len(), 1);
        assert_eq!(
            f.outer_attrs[0].kind(),
            &ir::OuterAttributeKind::FfiProto(ir::ForeignFunctionData {
                code_template: Some(
                    b"verilog_module {fn} (.a({x}), .out({return})); /* keep [7:0] */".to_vec()
                ),
                delay_ps: None,
            })
        );
        assert_eq!(package.to_string(), input);
    }

    #[test]
    fn proto_attributes_match_xls_escaping_for_both_quote_styles() {
        let ffi_text = r#"code_template: 'left\nright\"' delay_ps: 0"#;
        let signature_token = r#"module_name: \X22m\""#;
        for quotes in ["\"", "\"\"\""] {
            let ffi_attr = format!("#[ffi_proto({quotes}{ffi_text}{quotes})]");
            let signature_attr = format!("#[signature({quotes}{signature_token}{quotes})]");
            let source = format!(
                r#"package proto_escapes
{ffi_attr}
fn f(x: bits[1] id=1) -> bits[1] {{
  ret identity.2: bits[1] = identity(x, id=2)
}}
{signature_attr}
top block m() {{}}
"#
            );
            xlsynth::IrPackage::parse_ir(&source, None).expect("stock XLS accepts the two protos");
            let pkg = Parser::new(&source).parse_package().unwrap();
            let ffi = &pkg.get_fn("f").unwrap().outer_attrs[0];
            assert_eq!(
                ffi.kind(),
                &ir::OuterAttributeKind::FfiProto(ir::ForeignFunctionData {
                    code_template: Some(b"left\nright\"".to_vec()),
                    delay_ps: Some(0),
                })
            );
            assert_eq!(ffi.as_str(), ffi_attr);
            let signature = &pkg.get_block("m").unwrap().outer_attrs[0];
            assert_eq!(
                signature.kind(),
                &ir::OuterAttributeKind::Signature(br#"module_name: "m""#.to_vec())
            );
            assert_eq!(signature.as_str(), signature_attr);
        }
    }

    #[test]
    fn ffi_templates_preserve_stock_escaped_bytes_and_ir_delimiters() {
        let cases: &[(&str, &[u8])] = &[
            (r"code_template: '\uD83D\uDE00\501'", "😀A".as_bytes()),
            (
                r"code_template: '\501' # \uD83D\uDE00 code_template: 'decoy'",
                b"A",
            ),
            (r"code_template: '\U0000D83D\uDE00'", "😀".as_bytes()),
            (
                r"code_template: '\uD83D\U0000DE00'",
                b"\xed\xa0\xbd\xed\xb8\x80",
            ),
            (
                r"code_template: '\uD83D' '\uDE00'",
                b"\xed\xa0\xbd\xed\xb8\x80",
            ),
            (
                r"code_template: '\U00110000\U001FFFFF\400'",
                b"\\U00110000\\U001fffff\0",
            ),
            (
                r"code_template: '\\uD83D\\uDE00\\501\501'",
                br"\uD83D\uDE00\501A",
            ),
            (
                r#"code_template: '[(\"\"\")] #[ffi_proto(\"delay_ps: 7\")] \501'"#,
                br#"[(""")] #[ffi_proto("delay_ps: 7")] A"#,
            ),
            (
                r"code_template: '/* xlsynth_pir_ext=unknown */\777'",
                b"/* xlsynth_pir_ext=unknown */\xff",
            ),
        ];
        for (text, expected) in cases {
            for quotes in ["\"", "\"\"\""] {
                let attribute = format!("#[ffi_proto({quotes}{text}{quotes})]");
                let source = format!(
                    r#"package ffi_bytes

{attribute}
fn f(x: bits[1] id=1) -> bits[1] {{
  ret x: bits[1] = param(name=x, id=1)
}}

top fn main(x: bits[1] id=2) -> bits[1] {{
  ret result: bits[1] = invoke(x, to_apply=f, id=3)
}}
"#
                );
                xlsynth::IrPackage::parse_ir(&source, None).unwrap();
                let pkg = Parser::new(&source).parse_package().unwrap();
                assert_eq!(pkg.to_string(), source);
                assert_eq!(
                    pkg.get_fn("f")
                        .unwrap()
                        .ffi_proto()
                        .unwrap()
                        .code_template
                        .as_deref(),
                    Some(*expected)
                );
            }
        }
        assert!(parse_outer_attribute("#[ffi_proto(\"code_template: '\\501\0'\")]").is_err());
    }

    #[test]
    fn xls_escape_compatibility_preserves_textproto_errors() {
        for text in [
            r"code_template: '\uD83D\uDE00\q'",
            r"code_template: '\501\U00200000'",
            r"code_template: '\501\u+abc'",
            r"code_template: '\501' unknown_field: 1",
            r"code_template: '\501' code_template: 'duplicate'",
            r"delay_ps: \501",
        ] {
            let attr = format!("#[ffi_proto(\"{text}\")]");
            assert!(parse_outer_attribute(&attr).is_err(), "{text}");
        }
    }

    #[test]
    fn malformed_ffi_proto_is_rejected_even_when_superseded() {
        let source = r#"package bad_ffi
#[ffi_proto("delay_ps: 'invalid'")]
#[ffi_proto("code_template: 'assign {return} = {x};'")]
fn f(x: bits[1] id=1) -> bits[1] {
  ret x: bits[1] = param(name=x, id=1)
}
"#;
        assert!(xlsynth::IrPackage::parse_ir(source, None).is_err());
        assert!(Parser::new(source).parse_package().is_err());
        assert!(parse_outer_attribute(r#"#[ffi_proto("delay_ps: 'invalid'")]"#).is_err());
    }

    #[test]
    fn signature_rejects_invalid_escapes_for_both_quote_styles() {
        for quotes in ["\"", "\"\"\""] {
            for invalid in [r"\q", r"\777"] {
                let attr = format!("#[signature({quotes}module_name: '{invalid}'{quotes})]");
                let source = format!("package p\n{attr}\ntop block m() {{}}\n");
                assert!(xlsynth::IrPackage::parse_ir(&source, None).is_err());
                assert!(parse_outer_attribute(&attr).is_err());
            }
        }
    }

    #[test]
    fn signature_preserves_non_utf8_bytes_in_original_and_xls_emitted_ir() {
        for quotes in ["\"", "\"\"\""] {
            let source = format!(
                r#"package p

#[signature({quotes}module_name: '\377'{quotes})]
top block m() {{
}}
"#
            );
            let canonical = xlsynth::IrPackage::parse_ir(&source, None)
                .unwrap()
                .to_string();
            for (input, expected) in [
                (&source, b"module_name: '\xff'".as_slice()),
                (&canonical, b"module_name: \"\xff\" ".as_slice()),
            ] {
                let pkg = Parser::new(input).parse_package().unwrap();
                assert_eq!(
                    pkg.get_block("m").unwrap().outer_attrs[0].kind(),
                    &ir::OuterAttributeKind::Signature(expected.to_vec())
                );
                assert_eq!(pkg.to_string(), *input);
            }
        }
    }

    #[test]
    fn test_parse_outer_fuzz_test_attributes_round_trip() {
        let input = r#"package fuzz_attr

#[fuzz_test]
fn bare(x: bits[32] id=1) -> bits[32] {
  ret x: bits[32] = param(name=x, id=1)
}

#[fuzz_test(domains = `parameter_domains { arbitrary: true }`)]
fn with_domains(x: bits[32] id=2) -> bits[32] {
  ret x: bits[32] = param(name=x, id=2)
}
"#;

        xlsynth::IrPackage::parse_ir(input, None).expect("xls parse");
        let mut parser = Parser::new(input);
        let package = parser.parse_package().expect("pir parse");
        assert_eq!(
            package.get_fn("bare").unwrap().outer_attrs[0].kind(),
            &ir::OuterAttributeKind::FuzzTest
        );
        assert_eq!(
            package.get_fn("with_domains").unwrap().outer_attrs[0].kind(),
            &ir::OuterAttributeKind::FuzzTest
        );
        assert_eq!(package.to_string(), input);
    }

    #[test]
    fn outer_attribute_delimiters_follow_the_argument_grammar() {
        let input = r#"package attributes

#[ // ] in a comment cannot close the attribute
  signature("xlsynth_pir_ext=not_metadata;\nquoted \"value]\"") // [ " `
]
#[fuzz_test(domains=`brackets ] and escaped \` backtick`)]
fn f() -> bits[1] {
  ret literal.1: bits[1] = literal(value=1, id=1)
}
"#;
        let pkg = Parser::new(input).parse_package().unwrap();
        let attrs = &pkg.get_fn("f").unwrap().outer_attrs;
        assert_eq!(attrs.len(), 2);
        assert_eq!(
            attrs[0].kind(),
            &ir::OuterAttributeKind::Signature(
                b"xlsynth_pir_ext=not_metadata;\nquoted \"value]\"".to_vec()
            )
        );
        assert_eq!(attrs[1].kind(), &ir::OuterAttributeKind::FuzzTest);
        assert_eq!(pkg.to_string(), input);
    }

    #[test]
    fn standalone_outer_attribute_requires_exactly_one_complete_production() {
        let attr = parse_outer_attribute("  #[ non_synth ] // trailing comment\n").unwrap();
        assert_eq!(attr.kind(), &ir::OuterAttributeKind::NonSynth);
        assert_eq!(attr.as_str(), "#[ non_synth ]");
        for source in ["#[non_synth", "#[non_synth] #[non_synth]", "#![non_synth]"] {
            assert!(parse_outer_attribute(source).is_err(), "{source}");
        }
    }

    #[test]
    fn attribute_opening_tokens_accept_comments_and_preserve_source() {
        let input = r#"package trivia

# // attribute follows
[ffi_proto("""code_template: "module {fn} (.x({x}), .out({return}));" """)]
fn f(x: bits[1] id=1) -> bits[1] {
  ret identity.2: bits[1] = identity(x, id=2)
}

top block b() {
  # // inner attribute
  ! // opening bracket follows
  [provenance(name="f", kind="function")]
}
"#;
        xlsynth::IrPackage::parse_ir(input, None).unwrap();
        let package = Parser::new(input).parse_package().unwrap();
        assert_eq!(package.to_string(), input);
    }

    #[test]
    fn attribute_opening_tokens_reject_incomplete_or_misplaced_punctuation() {
        for source in [
            "package p\n# // no bracket",
            "package p\n# [non_synth]",
            "package p\n# ! [non_synth]\nblock b() {}",
            "package p\nblock b() { # // no bang",
            "package p\nblock b() { # ! // no bracket",
            "package p\nblock b() { # [non_synth] }",
        ] {
            assert!(Parser::new(source).parse_package().is_err(), "{source}");
        }
    }

    #[test]
    fn test_parse_package_rejects_quoted_fuzz_test_domains() {
        let mut parser = Parser::new(
            "package p\n#[fuzz_test(domains = \"u32:0..100\")]\nfn f() -> bits[1] {\n  ret literal.1: bits[1] = literal(value=0, id=1)\n}\n",
        );
        let err = parser.parse_package().unwrap_err();
        assert!(
            err.msg.contains("expected \"`\""),
            "unexpected error: {:?}",
            err
        );
    }

    #[test]
    fn test_parse_package_rejects_empty_outer_attribute() {
        let mut parser = Parser::new("package p\n#[]\nblock b() {}\n");
        let err = parser.parse_package().unwrap_err();
        assert!(
            err.msg.contains("expected identifier"),
            "unexpected error: {:?}",
            err
        );
    }

    #[test]
    fn test_parse_package_rejects_unknown_outer_attribute() {
        let mut parser = Parser::new("package p\n#[unknown]\nblock b() {}\n");
        let err = parser.parse_package().unwrap_err();
        assert!(
            err.msg.contains("unknown attribute: unknown"),
            "unexpected error: {:?}",
            err
        );
    }

    #[test]
    fn test_parse_package_rejects_unknown_inner_attribute() {
        let mut parser = Parser::new("package p\nblock b() {\n#![unknown]\n}\n");
        let err = parser.parse_package().unwrap_err();
        assert!(
            err.msg.contains("unknown attribute: unknown"),
            "unexpected error: {:?}",
            err
        );
    }

    #[test]
    fn test_parse_package_rejects_payload_on_non_synth_attribute() {
        let mut parser = Parser::new("package p\n#[non_synth(12)]\nblock b() {}\n");
        let err = parser.parse_package().unwrap_err();
        assert!(
            err.msg
                .contains("unexpected trailing text in non_synth attribute"),
            "unexpected error: {:?}",
            err
        );
    }

    #[test]
    fn test_parse_package_rejects_missing_initiation_interval_payload() {
        let mut parser = Parser::new("package p\n#[initiation_interval]\nblock b() {}\n");
        let err = parser.parse_package().unwrap_err();
        assert!(
            err.msg.contains("expected \"(\""),
            "unexpected error: {:?}",
            err
        );
    }

    #[test]
    fn test_parse_package_rejects_incomplete_reset_attribute() {
        let mut parser =
            Parser::new("package p\nblock b() {\n#![reset(port=\"rst\", asynchronous=true)]\n}\n");
        let err = parser.parse_package().unwrap_err();
        assert!(
            err.msg.contains("reset attribute missing active_low"),
            "unexpected error: {:?}",
            err
        );
    }

    #[test]
    fn test_param_with_id() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = "fn foo(x: bits[8] id=1) -> bits[8] {
  ret neg.1: bits[8] = neg(x)
}";
        let mut parser = Parser::new(input);
        let f = parser.parse_fn().unwrap();
        println!("{:?}", f);
    }

    #[test]
    fn test_parse_tuple_node() {
        let _ = env_logger::builder().is_test(true).try_init();
        let mut node_env = IrNodeEnv::new();
        let _ = node_env.add(Some("x".to_string()), 1, ir::NodeRef { index: 1 });
        let _ = node_env.add(Some("y".to_string()), 2, ir::NodeRef { index: 2 });
        let input = "tuple.7: (token, bits[32]) = tuple(x, y, id=7)";
        let mut parser = Parser::new(input);
        let node = parser.parse_node(&mut node_env).unwrap();
        match node.payload {
            ir::NodePayload::Tuple(elems) => {
                assert_eq!(elems.len(), 2);
                assert_eq!(elems[0], ir::NodeRef { index: 1 });
                assert_eq!(elems[1], ir::NodeRef { index: 2 });
            }
            other => panic!("expected tuple node, got {:?}", other),
        }
    }

    #[test]
    fn test_parse_token_literal_node_value() {
        let _ = env_logger::builder().is_test(true).try_init();
        let mut node_env = IrNodeEnv::new();
        let input = "literal.7: token = literal(value=token, id=7)";
        let mut parser = Parser::new(input);
        let node = parser.parse_node(&mut node_env).unwrap();
        match node.payload {
            ir::NodePayload::Literal(v) => {
                assert_eq!(v.to_string(), "token");
            }
            other => panic!("expected literal node, got {:?}", other),
        }
    }

    #[test]
    fn test_parse_array_literal_node() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = "literal.4: bits[8][5] = literal(value=[119, 111, 114, 108, 100], id=4)";
        let mut parser = Parser::new(input);
        let node = parser.parse_node(&mut IrNodeEnv::new()).unwrap();
        if let ir::NodePayload::Literal(v) = node.payload {
            assert_eq!(
                v.to_string(),
                "[bits[8]:119, bits[8]:111, bits[8]:114, bits[8]:108, bits[8]:100]"
            );
            assert_eq!(v.get_element_count().unwrap(), 5);
        } else {
            panic!("expected literal node");
        }
    }

    #[test]
    fn test_parse_after_all_node() {
        let _ = env_logger::builder().is_test(true).try_init();
        let mut node_env = IrNodeEnv::new();
        let _ = node_env.add(Some("trace".to_string()), 17, ir::NodeRef { index: 17 });
        let input = "after_all.19: token = after_all(trace.17, id=19)";
        let mut parser = Parser::new(input);
        let node = parser.parse_node(&mut node_env).unwrap();
        assert_eq!(
            node.payload,
            ir::NodePayload::AfterAll(vec![ir::NodeRef { index: 17 }])
        );
    }

    #[test]
    fn test_parse_after_all_node_with_pos() {
        let _ = env_logger::builder().is_test(true).try_init();
        let mut node_env = IrNodeEnv::new();
        let _ = node_env.add(Some("trace".to_string()), 17, ir::NodeRef { index: 17 });
        let input = "after_all.19: token = after_all(trace.17, id=19, pos=[(1,1,1)])";
        let mut parser = Parser::new(input);
        let node = parser.parse_node(&mut node_env).unwrap();
        assert_eq!(
            node.payload,
            ir::NodePayload::AfterAll(vec![ir::NodeRef { index: 17 }])
        );
    }

    #[test]
    fn test_parse_after_all_node_nullary() {
        let _ = env_logger::builder().is_test(true).try_init();
        let mut node_env = IrNodeEnv::new();
        let input = "after_all.19: token = after_all(id=19)";
        let mut parser = Parser::new(input);
        let node = parser.parse_node(&mut node_env).unwrap();
        assert_eq!(node.payload, ir::NodePayload::AfterAll(Vec::new()));
    }

    #[test]
    fn test_round_trip_fn_with_nullary_after_all() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = "fn f() -> token {\n  ret after_all.19: token = after_all(id=19)\n}\n";
        let mut parser = Parser::new(input);
        let f = parser.parse_fn().unwrap();
        assert_eq!(f.to_string(), input.trim_end());
    }

    #[test]
    fn test_parse_bit_slice_node() {
        let _ = env_logger::builder().is_test(true).try_init();
        let mut node_env = IrNodeEnv::new();
        let _ = node_env.add(Some("x".to_string()), 1, ir::NodeRef { index: 1 });
        let input = "bit_slice.6: bits[2] = bit_slice(x, start=0, width=2, id=6)";
        let mut parser = Parser::new(input);
        let node = parser.parse_node(&mut node_env).unwrap();
        match node.payload {
            ir::NodePayload::BitSlice { arg, start, width } => {
                assert_eq!(arg, ir::NodeRef { index: 1 });
                assert_eq!(start, 0);
                assert_eq!(width, 2);
            }
            other => panic!("expected bit_slice node, got {:?}", other),
        }
    }

    #[test]
    fn test_parse_priority_sel() {
        let mut node_env = IrNodeEnv::new();
        let _ = node_env.add(Some("selector".to_string()), 1, ir::NodeRef { index: 1 });
        let _ = node_env.add(Some("one_case".to_string()), 2, ir::NodeRef { index: 2 });
        let _ = node_env.add(Some("my_default".to_string()), 3, ir::NodeRef { index: 3 });
        let input = "priority_sel.8: bits[2] = priority_sel(selector, cases=[one_case], default=my_default, id=8)";
        let mut parser = Parser::new(input);
        let node = parser.parse_node(&mut node_env).unwrap();
        match node.payload {
            ir::NodePayload::PrioritySel {
                selector,
                cases,
                default,
            } => {
                assert_eq!(selector, ir::NodeRef { index: 1 });
                assert_eq!(cases, vec![ir::NodeRef { index: 2 }]);
                assert_eq!(default, Some(ir::NodeRef { index: 3 }));
            }
            other => panic!("expected priority_sel node, got {:?}", other),
        }
    }

    #[test]
    fn test_parse_explicit_param_node() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = "x: bits[2][1] = param(name=x, id=1)";
        let mut parser = Parser::new(input);
        let mut env = IrNodeEnv::new();
        // Seed environment to simulate presence of header param x id=1
        let _ = env.add(Some("x".to_string()), 1, ir::NodeRef { index: 1 });
        let node = parser.parse_node(&mut env).unwrap();
        println!("{:?}", node);
    }

    #[test]
    fn test_parse_cover_node() {
        let _ = env_logger::builder().is_test(true).try_init();
        let mut node_env = IrNodeEnv::new();
        let _ = node_env.add(Some("and".to_string()), 7, ir::NodeRef { index: 7 });
        let input = "cover.8: () = cover(and.7, label=\"x_less_than_0\", id=8)";
        let mut parser = Parser::new(input);
        let node = parser.parse_node(&mut node_env).unwrap();
        println!("{:?}", node);
    }

    #[test]
    fn test_parse_cover_node_with_pos() {
        let _ = env_logger::builder().is_test(true).try_init();
        let mut node_env = IrNodeEnv::new();
        let _ = node_env.add(Some("and".to_string()), 7, ir::NodeRef { index: 7 });
        let input = "cover.8: () = cover(and.7, label=\"x_less_than_0\", id=8, pos=[(2,42,30)])";
        let mut parser = Parser::new(input);
        let node = parser.parse_node(&mut node_env).unwrap();
        assert_eq!(
            node.payload,
            ir::NodePayload::Cover {
                predicate: ir::NodeRef { index: 7 },
                label: "x_less_than_0".to_string(),
            }
        );
    }

    #[test]
    fn test_parse_nested_tuple_type() {
        let input = "((bits[1], (bits[6], bits[1]), bits[3])[3], bits[3], bits[1])";
        let mut parser = Parser::new(input);
        let ty = parser.parse_type().unwrap();
        println!("{:?}", ty);
    }

    #[test]
    fn test_parse_multidim_array_type() {
        let input = "bits[32][4][5][6]";
        let mut parser = Parser::new(input);
        let ty = parser.parse_type().unwrap();
        let element_type = ir::Type::Bits(32);
        let element_type = ir::Type::new_array(element_type, 4);
        let element_type = ir::Type::new_array(element_type, 5);
        let element_type = ir::Type::new_array(element_type, 6);
        assert_eq!(ty, element_type);
    }

    #[test]
    fn test_parse_nil_tuple_with_id_and_pos() {
        let input = "tuple.31: () = tuple(id=31, pos=[(0,0,13)])";
        let mut parser = Parser::new(input);
        let node = parser.parse_node(&mut IrNodeEnv::new()).unwrap();
        println!("{:?}", node);
    }

    #[test]
    fn test_parse_sel_fn() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = "fn __sel__do_sel(s: bits[1] id=1, on_true: bits[1] id=2, on_false: bits[1] id=3) -> bits[1] {
    ret sel.4: bits[1] = sel(s, cases=[on_false, on_true], id=4, pos=[(0,0,54)])
}";
        let mut parser = Parser::new(input);
        let f = parser.parse_fn().unwrap();
        let ret_node = f.get_node(f.ret_node_ref.unwrap());
        assert_eq!(
            ret_node.payload,
            ir::NodePayload::Sel {
                selector: ir::NodeRef { index: 1 },
                cases: vec![ir::NodeRef { index: 3 }, ir::NodeRef { index: 2 }],
                default: None,
            }
        );
        println!("{:?}", ret_node);
    }

    #[test]
    fn test_parse_pos_attr_with_spaces() {
        let _ = env_logger::builder().is_test(true).try_init();
        let mut node_env = IrNodeEnv::new();
        let _ = node_env.add(Some("y".to_string()), 1, ir::NodeRef { index: 1 });
        let input =
            "  y_bexp__2: bits[8] = tuple_index(y, index=1, id=91812, pos=[(6,22,72), (6,58,17)])";
        let mut parser = Parser::new(input);
        let node = parser.parse_node(&mut node_env).unwrap();
        println!("{:?}", node);
    }

    #[test]
    fn test_parse_not_node() {
        let _ = env_logger::builder().is_test(true).try_init();
        let mut node_env = IrNodeEnv::new();
        let _ = node_env.add(Some("ugt".to_string()), 92055, ir::NodeRef { index: 92055 });
        let input =
            "not.92066: bits[1] = not(ugt.92055, id=92066, pos=[(3,39,68), (5,31,32), (5,58,17)])";
        let mut parser = Parser::new(input);
        let node = parser.parse_node(&mut node_env).unwrap();
        println!("{:?}", node);
    }

    /// Tests the case where one of the arguments has no id suffix.
    #[test]
    fn test_parse_nor_with_name_only_arg() {
        let _ = env_logger::builder().is_test(true).try_init();
        let mut node_env = IrNodeEnv::new();
        let _ = node_env.add(
            Some("which_path".to_string()),
            92029,
            ir::NodeRef { index: 92029 },
        );
        let _ = node_env.add(Some("eq".to_string()), 92056, ir::NodeRef { index: 92056 });
        let _ = node_env.add(Some("not".to_string()), 92066, ir::NodeRef { index: 92066 });
        let input = "  nor.92075: bits[1] = nor(which_path, eq.92056, not.92066, id=92075, pos=[(3,39,68), (5,31,32), (5,58,17)])";
        let mut parser = Parser::new(input);
        let node = parser.parse_node(&mut node_env).unwrap();
        println!("{:?}", node);
    }

    #[test]
    fn test_parse_function_with_named_tuple_index_node() {
        let _ = env_logger::builder().is_test(true).try_init();
        let dslx_text = "fn f(x: (u2, u4)) -> u4 { let my_element = x.1; my_element + u4:1 }";
        let fake_path = std::path::Path::new("test.x");
        let dslx_to_ir_result = xlsynth::convert_dslx_to_ir(
            dslx_text,
            fake_path,
            &xlsynth::DslxConvertOptions::default(),
        )
        .unwrap();
        let xlsynth_package_str = dslx_to_ir_result.ir.to_string();
        log::info!("xlsynth package str:\n{}", xlsynth_package_str);
        let mut parser = Parser::new(xlsynth_package_str.as_str());
        let parsed_package = parser.parse_package().unwrap();
        assert_eq!(parsed_package.to_string(), xlsynth_package_str);
    }

    #[test]
    fn test_parse_sel_with_default() {
        let _ = env_logger::builder().is_test(true).try_init();
        let mut node_env = IrNodeEnv::new();
        let _ = node_env.add(Some("input".to_string()), 1, ir::NodeRef { index: 1 });
        let input = "sel.2: bits[8] = sel(input, cases=[input], default=input, id=2)";
        let mut parser = Parser::new(input);
        let node = parser.parse_node(&mut node_env).unwrap();
        println!("{:?}", node);
    }

    #[test]
    fn test_round_trip_assert_ir_node() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = "package sample_package

top fn main(t: token id=1) -> token {
  literal.2: bits[1] = literal(value=1, id=2)
  ret assert.3: token = assert(t, literal.2, message=\"Assertion failure via assert! @ far_path.x:24:12-24:65\", label=\"far_path_x_exp_must_be_ge_y_exp\", id=3)
}
";
        let mut parser = Parser::new(input);
        let package = parser.parse_package().unwrap();
        assert_eq!(package.to_string(), input);
    }

    #[test]
    fn test_round_trip_assert_without_optional_label() {
        let input = r#"package public_assert

fn check(tkn: token id=1, condition: bits[1] id=2) -> token {
  ret checked: token = assert(tkn, condition, message="condition failed", id=3)
}
"#;
        xlsynth::IrPackage::parse_ir(input, None).expect("upstream accepts an unlabeled assert");
        let package = Parser::new(input)
            .parse_and_verify_package()
            .expect("PIR accepts an unlabeled assert");
        let function = package.get_fn("check").expect("function exists");
        let node = function.get_node(function.ret_node_ref.expect("return node exists"));
        match &node.payload {
            ir::NodePayload::Assert { label, .. } => assert!(label.is_empty()),
            payload => panic!("expected assert node, got {payload:?}"),
        }
        assert_eq!(package.to_string(), input);
        Parser::new(&package.to_string())
            .parse_and_verify_package()
            .expect("unlabeled assert round-trips");
    }

    #[test]
    fn test_assert_supports_optional_labels_and_implicit_or_explicit_ids() {
        for labeled in [false, true] {
            for explicit_id in [false, true] {
                let node_name = if explicit_id { "checked" } else { "assert.3" };
                let label = if labeled {
                    ", label=\"condition_check\""
                } else {
                    ""
                };
                let id = if explicit_id { ", id=3" } else { "" };
                let input = format!(
                    r#"package public_assert

fn check(tkn: token id=1, condition: bits[1] id=2) -> token {{
  ret {node_name}: token = assert(tkn, condition, message="condition failed"{label}{id})
}}
"#
                );
                xlsynth::IrPackage::parse_ir(&input, None).unwrap_or_else(|error| {
                    panic!(
                        "upstream rejected labeled={labeled}, explicit_id={explicit_id}: {error}"
                    )
                });
                let package = Parser::new(&input)
                    .parse_and_verify_package()
                    .unwrap_or_else(|error| {
                        panic!("PIR rejected labeled={labeled}, explicit_id={explicit_id}: {error}")
                    });
                let function = package.get_fn("check").unwrap();
                let node = function.get_node(function.ret_node_ref.unwrap());
                assert_eq!(node.text_id, 3);
                match &node.payload {
                    ir::NodePayload::Assert { label, .. } => {
                        assert_eq!(label.is_empty(), !labeled);
                    }
                    payload => panic!("expected assert node, got {payload:?}"),
                }
                let emitted = package.to_string();
                Parser::new(&emitted)
                    .parse_and_verify_package()
                    .expect("assert variant round-trips");
            }
        }
    }

    #[test]
    fn test_round_trip_or_nary_ir_node() {
        let _ = env_logger::builder().is_test(true).try_init();
        // Build a small node environment for the n-ary OR node we want to
        // parse.
        let mut node_env = IrNodeEnv::new();
        let _ = node_env.add(
            Some("is_result_nan".to_string()),
            1,
            ir::NodeRef { index: 1 },
        );
        let _ = node_env.add(
            Some("is_operand_inf".to_string()),
            2,
            ir::NodeRef { index: 2 },
        );
        let _ = node_env.add(
            Some("bit_slice".to_string()),
            90408,
            ir::NodeRef { index: 90408 },
        );
        let _ = node_env.add(
            Some("and_reduce".to_string()),
            90409,
            ir::NodeRef { index: 90409 },
        );

        // Input string containing an n-ary OR with four operands and a pos
        // attribute.
        let input = "or.91095: bits[1] = or(is_result_nan, is_operand_inf, bit_slice.90408, and_reduce.90409, id=91095, pos=[(0,2144,26), (2,312,48), (3,2,51)])";
        let mut parser = Parser::new(input);
        let node = parser
            .parse_node(&mut node_env)
            .expect("parse nary or node");

        // The node should be an Nary op with operator OR and four operands.
        if let ir::NodePayload::Nary(op, operands) = &node.payload {
            assert_eq!(*op, ir::NaryOp::Or);
            assert_eq!(operands.len(), 4);
            assert_eq!(operands[0].index, 1);
            assert_eq!(operands[1].index, 2);
            assert_eq!(operands[2].index, 90408);
            assert_eq!(operands[3].index, 90409);
        } else {
            panic!("expected nary or node");
        }
    }

    #[test]
    fn test_roundtrip_via_xls_parser_with_trace_and_cover() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = r#"package test

fn f(x: bits[1]) -> bits[1] {
  literal.1: bits[1] = literal(value=1, id=1)
  after_all.2: token = after_all(id=2)
  trace.3: token = trace(after_all.2, x, format="x={}", data_operands=[x], verbosity=0, id=3)
  cover.4: () = cover(x, label="x_is_one", id=4)
  ret literal.5: bits[1] = literal(value=1, id=5)
}
"#;

        // Let the upstream (C++) parser+formatter canonicalize (param ids, node
        // ordering, etc).
        let cxx_pkg = xlsynth::IrPackage::parse_ir(input, None).expect("xls parse");
        let formatted = cxx_pkg.to_string();

        // Now ensure our parser accepts the canonical form and our formatter
        // restores explicit trace verbosity even with older libxls formatters
        // that omit it.
        let mut parser = Parser::new(&formatted);
        let pkg = parser.parse_package().expect("pir parse");
        let emitted = pkg.to_string();
        assert!(emitted.contains("verbosity=0"));
        let reparsed = Parser::new(&emitted).parse_package().expect("pir parse");
        assert_eq!(reparsed.to_string(), emitted);
    }

    #[test]
    fn test_event_metadata_c_escapes_round_trip() {
        let input = r#"package test

fn f(x: bits[1] id=1) -> token {
  after_all.2: token = after_all(id=2)
  trace.3: token = trace(after_all.2, x, format="line\nquote=\" slash=\\ bell=\a apostrophe=' question=?", data_operands=[], verbosity=0, id=3)
  cover.4: () = cover(x, label="cover\a\"\\", id=4)
  ret assert.5: token = assert(trace.3, x, message="assert\a\"\\", label="label\a\"\\", id=5)
}
"#;

        let mut parser = Parser::new(input);
        let pkg = parser.parse_package().unwrap();
        let emitted = pkg.to_string();
        assert_eq!(emitted, input);
        let mut emitted_parser = Parser::new(&emitted);
        emitted_parser.parse_package().unwrap();
        xlsynth::IrPackage::parse_ir(&emitted, None).unwrap();
    }

    #[test]
    fn test_parse_counted_for_node() {
        let _ = env_logger::builder().is_test(true).try_init();
        let mut node_env = IrNodeEnv::new();
        // Provide a mapping for the init literal referenced as `literal.5` in
        // the input string.
        let _ = node_env.add(Some("literal".to_string()), 5, ir::NodeRef { index: 5 });
        let input = "counted_for.6: bits[11] = counted_for(literal.5, trip_count=7, stride=1, body=body1, id=6)";
        let mut parser = Parser::new(input);
        let node = parser
            .parse_node(&mut node_env)
            .expect("parse counted_for node");
        match node.payload {
            ir::NodePayload::CountedFor {
                init,
                trip_count,
                stride,
                body,
                invariant_args,
            } => {
                assert_eq!(init.index, 5);
                assert_eq!(trip_count, 7);
                assert_eq!(stride, 1);
                assert_eq!(body, "body1");
                assert_eq!(invariant_args.len(), 0);
            }
            _ => panic!("expected counted_for payload"),
        }
    }

    #[test]
    fn test_parse_counted_for_node_with_invariant_args() {
        let _ = env_logger::builder().is_test(true).try_init();
        let mut node_env = IrNodeEnv::new();
        let _ = node_env.add(Some("init_lit".to_string()), 5, ir::NodeRef { index: 5 });
        let _ = node_env.add(Some("x".to_string()), 7, ir::NodeRef { index: 7 });
        let _ = node_env.add(Some("y".to_string()), 8, ir::NodeRef { index: 8 });
        let input = "counted_for.6: bits[11] = counted_for(init_lit.5, trip_count=4, stride=2, body=body2, invariant_args=[x, y], id=6)";
        let mut parser = Parser::new(input);
        let node = parser
            .parse_node(&mut node_env)
            .expect("parse counted_for node with invariant_args");
        match node.payload {
            ir::NodePayload::CountedFor {
                init,
                trip_count,
                stride,
                body,
                invariant_args,
            } => {
                assert_eq!(init.index, 5);
                assert_eq!(trip_count, 4);
                assert_eq!(stride, 2);
                assert_eq!(body, "body2");
                assert_eq!(invariant_args.len(), 2);
                assert_eq!(invariant_args[0].index, 7);
                assert_eq!(invariant_args[1].index, 8);
            }
            _ => panic!("expected counted_for payload"),
        }
    }

    #[test]
    fn test_array_index_assumed_in_bounds() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = "array_index.2: bits[32] = array_index(x, indices=[literal.1], assumed_in_bounds=true, id=2)";
        let mut parser = Parser::new(input);
        let mut node_env = IrNodeEnv::new();
        let _ = node_env.add(Some("x".to_string()), 1, ir::NodeRef { index: 1 });
        let _ = node_env.add(Some("literal.1".to_string()), 2, ir::NodeRef { index: 2 });
        let node = parser.parse_node(&mut node_env).unwrap();
        assert!(matches!(
            node.payload,
            ir::NodePayload::ArrayIndex {
                assumed_in_bounds: true,
                ..
            }
        ));
    }

    #[test]
    fn test_array_index_assumed_in_bounds_no_space() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = "array_index.2: bits[32] = array_index(x, indices=[literal.1],assumed_in_bounds=true, id=2)";
        let mut parser = Parser::new(input);
        let mut node_env = IrNodeEnv::new();
        let _ = node_env.add(Some("x".to_string()), 1, ir::NodeRef { index: 1 });
        let _ = node_env.add(Some("literal.1".to_string()), 2, ir::NodeRef { index: 2 });
        let node = parser.parse_node(&mut node_env).unwrap();
        assert!(matches!(
            node.payload,
            ir::NodePayload::ArrayIndex {
                assumed_in_bounds: true,
                ..
            }
        ));
    }

    #[test]
    fn test_array_update_assumed_in_bounds() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = "array_update.2: bits[32][1] = array_update(x, y, indices=[literal.1], assumed_in_bounds=true, id=2)";
        let mut parser = Parser::new(input);
        let mut node_env = IrNodeEnv::new();
        let _ = node_env.add(Some("x".to_string()), 1, ir::NodeRef { index: 1 });
        let _ = node_env.add(Some("y".to_string()), 2, ir::NodeRef { index: 2 });
        let _ = node_env.add(Some("literal.1".to_string()), 3, ir::NodeRef { index: 3 });
        let node = parser.parse_node(&mut node_env).unwrap();
        assert!(matches!(
            node.payload,
            ir::NodePayload::ArrayUpdate {
                assumed_in_bounds: true,
                ..
            }
        ));
    }

    #[test]
    fn test_array_update_assumed_in_bounds_no_space() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = "array_update.2: bits[32][1] = array_update(x, y, indices=[literal.1],assumed_in_bounds=true, id=2)";
        let mut parser = Parser::new(input);
        let mut node_env = IrNodeEnv::new();
        let _ = node_env.add(Some("x".to_string()), 1, ir::NodeRef { index: 1 });
        let _ = node_env.add(Some("y".to_string()), 2, ir::NodeRef { index: 2 });
        let _ = node_env.add(Some("literal.1".to_string()), 3, ir::NodeRef { index: 3 });
        let node = parser.parse_node(&mut node_env).unwrap();
        assert!(matches!(
            node.payload,
            ir::NodePayload::ArrayUpdate {
                assumed_in_bounds: true,
                ..
            }
        ));
    }

    #[test]
    fn test_dynamic_bit_slice() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = " dynamic_bit_slice.1: bits[14] = dynamic_bit_slice(x, y, width=14, id=1)";
        let mut parser = Parser::new(input);
        let mut node_env = IrNodeEnv::new();
        let _ = node_env.add(Some("x".to_string()), 1, ir::NodeRef { index: 1 });
        let _ = node_env.add(Some("y".to_string()), 2, ir::NodeRef { index: 2 });
        let node = parser.parse_node(&mut node_env).unwrap();
        assert!(matches!(
            node.payload,
            ir::NodePayload::DynamicBitSlice { width: 14, .. }
        ));
        println!("{:?}", node);
    }

    #[test]
    fn test_binary_and_with_pos_attr() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = "my_name: bits[1] = and(x, y, id=3, pos=[(0,0,13), (0,0,14)])";
        let mut parser = Parser::new(input);
        let mut node_env = IrNodeEnv::new();
        let x_node_ref = ir::NodeRef { index: 1 };
        let y_node_ref = ir::NodeRef { index: 2 };
        let _ = node_env.add(Some("x".to_string()), 1, x_node_ref);
        let _ = node_env.add(Some("y".to_string()), 2, y_node_ref);
        let node = parser.parse_node(&mut node_env).unwrap();
        let want = ir::NodePayload::Nary(ir::NaryOp::And, vec![x_node_ref, y_node_ref]);
        assert_eq!(node.payload, want);
    }

    #[test]
    fn test_node_name_starts_with_ret() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = "  retained_is_odd: bits[1] = bit_slice(x, start=12, width=1, id=905, pos=[(1,327,31), (1,353,27), (1,371,25), (2,12,51)])";
        let mut parser = Parser::new(input);
        let mut node_env = IrNodeEnv::new();
        let x_node_ref = ir::NodeRef { index: 1 };
        let _ = node_env.add(Some("x".to_string()), 1, x_node_ref);
        let node = parser.parse_node(&mut node_env).unwrap();
        assert_eq!(
            node.payload,
            ir::NodePayload::BitSlice {
                arg: x_node_ref,
                start: 12,
                width: 1,
            }
        );
    }

    #[test]
    fn test_parse_identity_fn() {
        let input = "fn __f__f(x: bits[8] id=29) -> bits[8] {\n  ret x: bits[8] = param(name=x, id=29)\n}\n";
        let mut parser = Parser::new(input);
        let f = parser.parse_fn().unwrap();
        let ret_node = f.get_node(f.ret_node_ref.unwrap());
        if let ir::NodePayload::Param = &ret_node.payload {
            assert_eq!(ret_node.text_id, 29);
        } else {
            panic!("Expected Param node payload");
        }

        // Ensure printing retains a non-empty body with the param return.
        let printed = format!("{}\n", f.to_string());
        assert_eq!(printed, input);
    }

    #[test]
    fn test_package_pos_retention() {
        let ir = r#"package alu.pipe// package source locations
file_number 0 "a.x"
file_number 1 "b.x"

top fn main() -> bits[32] {
  ret literal.1: bits[32] = literal(value=1, id=1, pos=[(0,0,0), (1,1,1)])
}
"#;
        let mut parser = Parser::new(ir);
        let pkg = parser.parse_package().unwrap();
        assert_eq!(pkg.name, "alu.pipe");
        let main_fn = pkg.get_top_fn().unwrap();
        let data = main_fn.nodes[1].pos.as_ref().unwrap();
        assert_eq!(data.len(), 2);
        assert_eq!(
            data[0].to_human_string(&pkg.file_table).as_deref(),
            Some("a.x:1:1")
        );
        assert_eq!(
            data[1].to_human_string(&pkg.file_table).as_deref(),
            Some("b.x:2:2")
        );
        let original = xlsynth::IrPackage::parse_ir(ir, None).unwrap();
        let emitted = xlsynth::IrPackage::parse_ir(&pkg.to_string(), None).unwrap();
        assert_eq!(emitted.to_string(), original.to_string());
    }

    #[test]
    fn package_header_rejects_invalid_name_tokens() {
        for name in [".a", "a$b", "a-b", "true", "false", "1a"] {
            let input = format!("package {name}\nfile_number 0 \"a.x\"");
            assert!(
                Parser::new(&input).parse_xls_package_header().is_err(),
                "{name}"
            );
        }
    }

    #[test]
    fn test_package_collects_pos() {
        let ir = "package nopos\n\nfn main() -> bits[1] {\n  ret literal.1: bits[1] = literal(value=0, id=1, pos=[(0,0,0)])\n}\n";
        let mut parser = Parser::new(ir);
        let pkg = parser.parse_package().unwrap();
        let main_fn = pkg.get_top_fn().unwrap();
        assert!(main_fn.nodes[1].pos.is_some());
    }

    #[test]
    fn package_named_top_parses_ok() {
        let ir = r#"package top

fn id(x: bits[1] id=1) -> bits[1] {
  ret x: bits[1] = param(name=x, id=1)
}
"#;
        let mut parser = Parser::new(ir);
        let pkg = parser.parse_package().expect("parse package named 'top'");
        assert_eq!(pkg.name, "top");
    }

    #[test]
    fn test_parse_block_preserves_provenance() {
        let _ = env_logger::builder().is_test(true).try_init();
        let input = r#"block my_main(x: bits[8], out: bits[8]) {
  #![provenance(name="my_main", kind="function")]
  x: bits[8] = input_port(name=x, id=5)
  one: bits[8] = literal(value=1, id=6)
  add.7: bits[8] = add(x, one, id=7)
  out: () = output_port(add.7, name=out, id=8)
}"#;
        let mut parser = Parser::new(input);
        let block = parser.parse_block().unwrap();
        assert_eq!(block.to_string(), input);
    }

    #[test]
    fn block_reset_uses_parsed_fields_across_comments() {
        let canonical = r#"package reset_attr

top block b(rst: bits[1]) {
  #![reset(port="rst", asynchronous=true, active_low=true)]
  rst: bits[1] = input_port(name=rst, id=1)
}
"#;
        let input = canonical.replace(
            r#"#![reset(port="rst", asynchronous=true, active_low=true)]"#,
            r#"#![ // ] in a comment
    reset(active_low=true, // commas, brackets ], and equals =
          port="\x72st", asynchronous=true) ]"#,
        );
        let xls = xlsynth::IrPackage::parse_ir(&input, None).unwrap();
        let package = Parser::new(&input).parse_package().unwrap();
        let block = package.get_block("b").unwrap();
        assert_eq!(
            block.reset,
            Some(BlockReset {
                port: block.get_input_port("rst").unwrap(),
                asynchronous: true,
                active_low: true,
            })
        );
        assert!(block.inner_attrs.is_empty());
        let emitted = package.to_string();
        assert_eq!(emitted, canonical);
        assert_eq!(
            xlsynth::IrPackage::parse_ir(&emitted, None)
                .unwrap()
                .to_string(),
            xls.to_string()
        );
    }

    // -- Test constants for round-trip
    const BLK_ADD_TWO_INPUTS_ONE_OUTPUT: &str = r#"block my_block(a: bits[32], b: bits[32], out: bits[32]) {
  a: bits[32] = input_port(name=a, id=1)
  b: bits[32] = input_port(name=b, id=2)
  add.3: bits[32] = add(a, b, id=3)
  out: () = output_port(add.3, name=out, id=4)
}"#;

    const BLK_TWO_INPUTS_TWO_OUTPUTS_RT: &str = r#"block my_block(a: bits[32], b: bits[32], a_out: bits[32], b_out: bits[32]) {
  a: bits[32] = input_port(name=a, id=1)
  b: bits[32] = input_port(name=b, id=3)
  a_out: () = output_port(a, name=a_out, id=5)
  b_out: () = output_port(b, name=b_out, id=6)
}"#;

    const BLK_INPUT_WITH_NO_OUTPUTS: &str = r#"block sink(x: bits[1]) {
  x: bits[1] = input_port(name=x, id=1)
}"#;

    const BLK_WITH_NO_PORTS: &str = r#"block sink() {
}"#;

    const BLK_REG_LOAD_ENABLE: &str = r#"block my_block(clk: clock, in: bits[32], le: bits[1], out: bits[32]) {
  reg foo(bits[32])
  in: bits[32] = input_port(name=in, id=1)
  le: bits[1] = input_port(name=le, id=2)
  foo_d: () = register_write(in, register=foo, load_enable=le, id=4)
  foo_q: bits[32] = register_read(register=foo, id=3)
  out: () = output_port(foo_q, name=out, id=5)
}"#;

    const BLK_REG_RESET: &str = r#"block my_block(clk: clock, rst: bits[1], in: bits[32], out: bits[32]) {
  #![reset(port="rst", asynchronous=true, active_low=false)]
  reg foo(bits[32], reset_value=42)
  rst: bits[1] = input_port(name=rst, id=1)
  in: bits[32] = input_port(name=in, id=2)
  foo_d: () = register_write(in, register=foo, reset=rst, id=4)
  foo_q: bits[32] = register_read(register=foo, id=3)
  out: () = output_port(foo_q, name=out, id=5)
}"#;

    const BLK_REG_RESET_AND_LOAD_ENABLE: &str = r#"block my_block(clk: clock, rst: bits[1], in: bits[32], le: bits[1], out: bits[32]) {
  #![reset(port="rst", asynchronous=false, active_low=true)]
  reg foo(bits[32], reset_value=7)
  rst: bits[1] = input_port(name=rst, id=1)
  in: bits[32] = input_port(name=in, id=2)
  le: bits[1] = input_port(name=le, id=3)
  foo_d: () = register_write(in, register=foo, load_enable=le, reset=rst, id=5)
  foo_q: bits[32] = register_read(register=foo, id=4)
  out: () = output_port(foo_q, name=out, id=6)
}"#;

    const BLK_WITH_INSTANTIATION: &str = r#"block my_block(in0: bits[32], in1: bits[32], out0: bits[32], out1: bits[32]) {
  instantiation inst_add(block=add_block, kind=block)
  in0: bits[32] = input_port(name=in0, id=15)
  in1: bits[32] = input_port(name=in1, id=16)
  instantiation_input.23: () = instantiation_input(in0, instantiation=inst_add, port_name=a, id=23)
  instantiation_input.24: () = instantiation_input(in1, instantiation=inst_add, port_name=b, id=24)
  instantiation_output.25: bits[32] = instantiation_output(instantiation=inst_add, port_name=x, id=25)
  instantiation_output.26: bits[32] = instantiation_output(instantiation=inst_add, port_name=y, id=26)
  out0: () = output_port(instantiation_output.25, name=out0, id=21)
  out1: () = output_port(instantiation_output.26, name=out1, id=22)
}"#;

    const BLK_INTERLEAVED_PORTS_AND_TYPES: &str = r#"block typed_register(in: bits[8], out: bits[8], clk: clock, enable: bits[1]) {
  reg value(bits[8])
  in: bits[8] = input_port(name=in, sv_type="types::input_t", id=1)
  enable: bits[1] = input_port(name=enable, id=2)
  value_d: () = register_write(in, register=value, load_enable=enable, id=3)
  value_q: bits[8] = register_read(register=value, id=4)
  out: () = output_port(value_q, name=out, sv_type="types::output_t", id=5)
}"#;

    const PKG_EXTERNAL_TUPLE_INSTANTIATION: &str = r#"package public_external

#[ffi_proto("""code_template: "external_pair {fn} (.low({pair.0}), .high({pair.1.0}), .result({return.1.0}));"
""")]
fn external_pair(pair: (bits[8], (bits[16])) id=1) -> (bits[8], (bits[16])) {
  ret pair: (bits[8], (bits[16])) = param(name=pair, id=1)
}

top block wrapper(low: bits[8], high: bits[16], result: bits[16]) {
  instantiation external_instance(foreign_function=external_pair, kind=extern)
  low: bits[8] = input_port(name=low, id=2)
  high: bits[16] = input_port(name=high, id=3)
  instantiation_input.4: () = instantiation_input(low, instantiation=external_instance, port_name=pair.0, id=4)
  instantiation_input.5: () = instantiation_input(high, instantiation=external_instance, port_name=pair.1.0, id=5)
  instantiation_output.6: bits[16] = instantiation_output(instantiation=external_instance, port_name=return.1.0, id=6)
  result: () = output_port(instantiation_output.6, name=result, id=7)
}
"#;

    #[test]
    fn inout_ports_roundtrip_with_private_nets_public_ties_and_open_pins() {
        let source = r#"package pins

block leaf(pin: bits[3], observed: bits[3]) {
  ext_inout_net pad(bits[3])
  physical_pin: () = ext_inout_port(name=pin, net=pad, id=1)
  sample: bits[3] = ext_inout_read(net=pad, id=2)
  observed: () = output_port(sample, name=observed, id=3)
}

top block top_pins(pad_a: (bits[2], bits[4][3]), oe: bits[1], pad_b: (bits[2], bits[4][3]), open_pin: bits[15], seen: bits[3]) {
  ext_inout_net bus((bits[2], bits[4][3]))
  ext_inout_net internal(bits[3])
  ext_inout_net spare(bits[15])
  instantiation child(block=leaf, kind=block)
  pad_b: () = ext_inout_port(name=pad_b, net=bus, id=4)
  oe: bits[1] = input_port(name=oe, id=5)
  typed: () = ext_inout_port(name=pad_a, net=bus, sv_type="pkg::bus_t", id=6)
  ext_inout_port.7: () = ext_inout_port(name=open_pin, net=spare, sv_type="pkg::spare_t", id=7, pos=[(0,3,1)])
  data: bits[3] = literal(value=3, id=8)
  drive: () = ext_inout_drive(data, oe, net=internal, id=9)
  bind_pin: () = ext_instantiation_inout(instantiation=child, port_name=pin, net=internal, id=10)
  observed: bits[3] = instantiation_output(instantiation=child, port_name=observed, id=11)
  seen: () = output_port(observed, name=seen, id=12)
}
"#;
        let package = Parser::new(source).parse_and_validate_package().unwrap();
        assert_eq!(package.to_string(), source);
    }

    #[test]
    fn port_only_net_roundtrips_and_marks_the_package_as_extended() {
        let source = r#"package pins

top block pads(io: bits[129]) {
  ext_inout_net pin(bits[129])
  exposed: () = ext_inout_port(name=io, net=pin, id=1)
}
"#;
        let package = Parser::new(source).parse_and_validate_package().unwrap();
        let block = package.get_block("pads").unwrap();
        let pin = block.get_inout_port("io").unwrap();
        assert_eq!(block.get_node_ty(pin), &ir::Type::nil());
        assert_eq!(block.port_type(pin), &ir::Type::Bits(129));
        assert_eq!(block.port_name(pin), "io");
        assert!(package.uses_pir_extensions());
        assert_eq!(package.to_string(), source);
    }

    #[test]
    fn public_inout_requires_an_explicit_net_even_if_a_net_matches_its_name() {
        let source = r#"block pins(pad: bits[8]) {
  ext_inout_net pad(bits[8])
  pad: () = ext_inout_port(name=pad, id=1)
}"#;
        let error = Parser::new(source).parse_block().unwrap_err();
        assert!(
            error
                .to_string()
                .contains("ext_inout_port requires a net attribute"),
            "{error}"
        );
    }

    #[test]
    fn obsolete_inout_syntax_is_rejected() {
        let prefix = "block dut(d: bits[1], pin: bits[1]) { d: bits[1] = input_port(name=d, id=1)";
        for declaration in [
            "ext_inout pin(bits[1])",
            "ext_inout_net bus(bits[1], ports=[pin])",
            "s: bits[1] = ext_inout_port(d, d, name=pin, id=2)",
        ] {
            let source = format!("{prefix} {declaration} }}");
            assert!(Parser::new(&source).parse_block().is_err(), "{source}");
        }

        for attribute in ["ports=[]", r#"sv_type="legacy::net_t""#] {
            let source = format!("block dut() {{ ext_inout_net bus(bits[1], {attribute}) }}");
            assert!(Parser::new(&source).parse_block().is_err(), "{source}");
        }

        for access in [
            "s: bits[1] = ext_inout_port_input(name=pin, id=2)",
            "w: () = ext_inout_port_output(d, d, name=pin, id=2)",
            "w: () = ext_instantiation_inout_input(d, d, instantiation=u, port_name=p, id=2)",
            "s: bits[1] = ext_instantiation_inout_output(instantiation=u, port_name=p, id=2)",
            "b: () = ext_instantiation_inout(instantiation=u, port_name=p, parent_port=pin, id=2)",
        ] {
            let source = format!(
                "{prefix} ext_inout_net bus(bits[1]) instantiation u(block=leaf, kind=block) pin: () = ext_inout_port(name=pin, net=bus, id=3) {access} }}"
            );
            assert!(Parser::new(&source).parse_block().is_err(), "{source}");
        }
    }

    #[test]
    fn inout_declaration_keywords_are_still_valid_node_names() {
        for name in ["ext_inout", "ext_inout_net"] {
            let input = format!(
                "block ordinary({name}: bits[1]) {{\n  {name}: bits[1] = input_port(name={name}, id=1)\n}}"
            );
            let parsed = Parser::new(&input).parse_block().unwrap();
            assert_eq!(emit_block(&parsed, false), input);
        }
    }

    #[test]
    fn inout_port_requires_a_unique_matching_header_and_well_formed_attributes() {
        for body in [
            "a: () = ext_inout_port(name=other, net=bus, id=1)",
            "a: () = ext_inout_port(name=pin, net=bus, id=1) b: () = ext_inout_port(name=pin, net=bus, id=2)",
            "a: () = ext_inout_port(name=pin, net=bus, id=1) b: bits[1] = input_port(name=pin, id=2)",
            "a: bits[1] = ext_inout_port(name=pin, net=bus, id=1)",
            "a: () = ext_inout_port(net=bus, id=1)",
            "a: () = ext_inout_port(name=pin, net=bus, port_type=bits[1], id=1)",
            "a: () = ext_inout_port(name=pin, net=bus, net=other, id=1)",
            r#"a: () = ext_inout_port(name=pin, net=bus, sv_type="A", sv_type="B", id=1)"#,
            "a: () = ext_inout_port(name=pin, net=bus, id=1) x: bits[1] = ext_inout_read(name=pin, id=2)",
            r#"a: () = ext_inout_port(name=pin, net=bus, id=1) x: bits[1] = ext_inout_read(net=pin, sv_type="A", id=2)"#,
            "ext_inout_net bus(bits[1]) a: () = ext_inout_port(name=pin, net=bus, id=1)",
        ] {
            let block =
                format!("block example(pin: bits[1]) {{ ext_inout_net bus(bits[1]) {body} }}");
            assert!(Parser::new(&block).parse_block().is_err(), "{block}");
        }
        let function =
            "fn f(x: bits[1] id=1) -> () { ret a: () = ext_inout_port(name=x, net=bus, id=2) }";
        assert!(Parser::new(function).parse_fn().is_err());
    }

    #[test]
    fn test_roundtrip_block_preserves_interleaved_ports_and_systemverilog_types() {
        let block = Parser::new(BLK_INTERLEAVED_PORTS_AND_TYPES)
            .parse_block()
            .unwrap();
        let names: Vec<&str> = block
            .ports
            .iter()
            .map(|port| match port {
                BlockPort::Input(nr) | BlockPort::Output(nr) | BlockPort::Inout(nr) => {
                    block.port_name(*nr)
                }
                BlockPort::Clock(name) => name,
            })
            .collect();
        assert_eq!(names, ["in", "out", "clk", "enable"]);
        assert_eq!(block.clock_port_name(), Some("clk"));
        let input = block.get_node(block.get_input_port("in").unwrap());
        let output = block.get_node(block.get_output_port("out").unwrap());
        assert!(
            matches!(&input.payload, ir::NodePayload::InputPort { sv_type: Some(ty), .. } if ty == "types::input_t")
        );
        assert!(
            matches!(&output.payload, ir::NodePayload::OutputPort { sv_type: Some(ty), .. } if ty == "types::output_t")
        );
        assert_eq!(emit_block(&block, false), BLK_INTERLEAVED_PORTS_AND_TYPES);
    }

    #[test]
    fn test_roundtrip_external_instantiation_with_nested_tuple_ports() {
        let package = Parser::new(PKG_EXTERNAL_TUPLE_INSTANTIATION)
            .parse_and_validate_package()
            .unwrap();
        let block = package.get_top_block().unwrap();
        assert_eq!(block.instantiations.len(), 1);
        assert_eq!(block.instantiations[0].name, "external_instance");
        assert_eq!(block.instantiations[0].block, "external_pair");
        assert_eq!(block.instantiations[0].kind, ir::InstantiationKind::Extern);
        assert_eq!(package.to_string(), PKG_EXTERNAL_TUPLE_INSTANTIATION);
    }

    #[test]
    fn test_block_rejects_multiple_clock_ports() {
        let error = Parser::new("block invalid(clk0: clock, clk1: clock) {} ")
            .parse_block()
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "ParseError: block 'invalid' has multiple clock ports"
        );
    }

    #[test]
    fn test_block_rejects_duplicate_port_names() {
        let error = Parser::new("block invalid(value: bits[8], value: bits[8]) {} ")
            .parse_block()
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "ParseError: duplicate port 'value' in block 'invalid'"
        );
    }

    #[test]
    fn test_external_instantiation_requires_foreign_function_attribute() {
        let input = r#"block invalid() {
  instantiation external_instance(kind=extern)
}"#;
        let error = Parser::new(input).parse_block().unwrap_err();
        assert_eq!(
            error.to_string(),
            "ParseError: external instantiation missing foreign_function attribute"
        );
    }

    #[test]
    fn test_block_instantiation_rejects_foreign_function_attribute() {
        let input = r#"block invalid() {
  instantiation instance(block=child, foreign_function=external, kind=block)
}"#;
        let error = Parser::new(input).parse_block().unwrap_err();
        assert_eq!(
            error.to_string(),
            "ParseError: block instantiation cannot have a foreign_function attribute"
        );
    }

    #[test]
    fn block_origins_roundtrip_only_in_pir() -> Result<(), Box<dyn std::error::Error>> {
        let source = r#"package demo

#[source_block("ip/delay.bx:Pipe")]
block Pipe__0() {
}

#[source_block("ip/delay.bx:Pipe")]
top block Pipe__1() {
}
"#;
        let package = Parser::new(source).parse_and_verify_package()?;
        assert_eq!(package.to_string(), source);
        assert!(package.uses_pir_extensions());
        for name in ["Pipe__0", "Pipe__1"] {
            assert_eq!(
                package.get_block(name).unwrap().source_block(),
                Some(("ip/delay.bx", "Pipe"))
            );
        }
        for format in [
            ir::IrFormat::XLS_COMPATIBLE,
            ir::IrFormat::XLS_COMPATIBLE_WITH_FFI,
        ] {
            let exported = package.emit_ir(format)?;
            let reparsed = Parser::new(&exported).parse_and_verify_package()?;
            assert!(!reparsed.uses_pir_extensions());
            assert!(reparsed.get_top_block().unwrap().source_block().is_none());
            xlsynth::IrPackage::parse_ir(&exported, None)?;
        }
        Ok(())
    }

    #[test]
    fn block_origins_require_a_single_relative_source_declaration() {
        let attr = r#"#[source_block("a.bx:Leaf")]"#;
        for member in [
            format!("{attr} {attr} block leaf() {{}}"),
            format!("{attr} fn f(x: bits[1]) -> bits[1] {{ ret y: bits[1] = identity(x) }}"),
            r#"block leaf() { #![source_block("a.bx:Leaf")] }"#.into(),
            r#"#[source_block("a.bx")] block leaf() {}"#.into(),
            r#"#[source_block("/a.bx:Leaf")] block leaf() {}"#.into(),
            r#"#[source_block("../a.bx:Leaf")] block leaf() {}"#.into(),
            r#"#[source_block("a.bx:bad.name")] block leaf() {}"#.into(),
        ] {
            let error = Parser::new(&format!("package p\n{member}"))
                .parse_and_verify_package()
                .unwrap_err();
            assert!(error.to_string().contains("source_block"), "{error}");
        }
    }

    #[test]
    fn source_names_roundtrip_independently_of_concrete_names() {
        let source = r#"package pipeline

block leaf() {
}

top block wrapper() {
  instantiation lane_0(block=leaf, source_name=lane, source_replica_index=[0, 1], kind=block)
  instantiation lane_1(block=leaf, source_name=lane, source_replica_index=[0, 0], kind=block)
  instantiation other(block=leaf, kind=block)
}
"#;
        let mut package = Parser::new(source).parse_and_verify_package().unwrap();
        assert!(package.uses_pir_extensions());
        assert_eq!(package.to_string(), source);
        for format in [
            ir::IrFormat::XLS_COMPATIBLE,
            ir::IrFormat::XLS_COMPATIBLE_WITH_FFI,
        ] {
            let exported = package.emit_ir(format).unwrap();
            let reparsed = Parser::new(&exported).parse_and_verify_package().unwrap();
            assert!(!reparsed.uses_pir_extensions());
        }
        let instances = &mut package.get_top_block_mut().unwrap().instantiations;
        assert_eq!(
            instances[0].source_replica_index.as_deref(),
            Some([0, 1].as_slice())
        );
        assert_eq!(instances[0].source_name.as_deref(), Some("lane"));
        assert_eq!(instances[1].source_name.as_deref(), Some("lane"));
        assert_eq!(instances[2].source_name, None);
        instances[0].source_name = Some("bad.name".into());
        assert!(ir_verify::verify_package(&package).is_err());
    }

    #[test]
    fn source_name_requires_a_single_identifier_and_a_block_model() {
        for attributes in [
            "block=leaf, source_name=lane, source_name=lane, kind=block",
            "block=leaf, source_replica_index=[0], kind=block",
            "block=leaf, source_name=lane, source_replica_index=[], kind=block",
            "block=leaf, source_name=lane, source_replica_index=[-1], kind=block",
            "block=leaf, source_name=lane, source_replica_index=[0], source_replica_index=[0], kind=block",
            "block=leaf, source_name=, kind=block",
            "block=leaf, source_name=lane.0, kind=block",
            "block=leaf, source_name=reg, kind=block",
            "foreign_function=func, source_name=lane, kind=extern",
            "module_name=rtl, ports={}, source_name=lane, kind=opaque_extern_block",
        ] {
            let text = format!("block wrapper() {{ instantiation u({attributes}) }}");
            assert!(Parser::new(&text).parse_block().is_err(), "{text}");
        }
    }

    #[test]
    fn replica_coordinates_must_cover_one_rectangular_shape_per_site() {
        let first = "source_replica_index=[0],";
        let pair = "source_replica_index=[0, 0],";
        for (a, b, reason) in [
            (first, first, "duplicate instance"),
            (first, pair, "inconsistent source_replica_index rank"),
            (first, "source_replica_index=[2],", "incomplete replicas"),
            (pair, "source_replica_index=[1, 1],", "incomplete replicas"),
            ("", first, "inconsistent source_replica_index rank"),
            ("", "", "duplicate instance"),
            (
                first,
                &format!("source_replica_index=[{}],", usize::MAX),
                "overflows",
            ),
            (
                pair,
                &format!("source_replica_index=[{}, 1],", usize::MAX - 1),
                "overflows",
            ),
        ] {
            let invalid = format!(
                r#"package p
block leaf() {{}}
top block wrapper() {{
  instantiation a(block=leaf, source_name=lane, {a} kind=block)
  instantiation b(block=leaf, source_name=lane, {b} kind=block)
}}
"#
            );
            let error = Parser::new(&invalid)
                .parse_and_verify_package()
                .unwrap_err();
            assert!(error.to_string().contains(reason), "{error}");
        }
    }

    #[test]
    fn test_external_block_instantiation_attributes() {
        for (attributes, expected_error) in [
            (
                "block=model, module_name=rtl, module_name=other, kind=behavioral_extern_block",
                "duplicate instantiation module_name attribute",
            ),
            (
                "module_name=rtl, kind=behavioral_extern_block",
                "instantiation missing block attribute",
            ),
            (
                "block=model, foreign_function=f, module_name=rtl, kind=behavioral_extern_block",
                "behavioral_extern_block instantiation cannot have a foreign_function attribute",
            ),
            (
                "block=model, module_name=rtl, kind=block",
                "block instantiation cannot have a module_name attribute",
            ),
            (
                "foreign_function=f, module_name=rtl, kind=extern",
                "extern instantiation cannot have a module_name attribute",
            ),
            (
                "block=model, parameters={}, parameters={}, kind=behavioral_extern_block",
                "duplicate instantiation parameters attribute",
            ),
            (
                r#"block=model, parameters={WIDTH:"1", WIDTH:"1"}, kind=behavioral_extern_block"#,
                "duplicate instantiation parameter 'WIDTH'",
            ),
            (
                "block=model, parameters={}, kind=block",
                "block instantiation cannot have a parameters attribute",
            ),
            (
                "foreign_function=f, parameters={}, kind=extern",
                "extern instantiation cannot have a parameters attribute",
            ),
            (
                "block=model, input_casts={}, input_casts={}, kind=behavioral_extern_block",
                "duplicate instantiation input_casts attribute",
            ),
            (
                r#"module_name=rtl, ports={mode:input bits[2]}, input_casts={mode:"mode_t", mode:"other_t"}, kind=opaque_extern_block"#,
                "duplicate instantiation input cast 'mode'",
            ),
            (
                "block=model, input_casts={}, kind=block",
                "block instantiation cannot have an input_casts attribute",
            ),
            (
                "foreign_function=f, input_casts={}, kind=extern",
                "extern instantiation cannot have an input_casts attribute",
            ),
        ] {
            let text = format!("block invalid() {{ instantiation u({attributes}) }}");
            let error = Parser::new(&text).parse_block().unwrap_err();
            assert_eq!(error.to_string(), format!("ParseError: {expected_error}"));
        }
    }

    #[test]
    fn test_external_block_instantiation_parameters_roundtrip() {
        let source = r#"block wrapper() {
  instantiation u(kind=behavioral_extern_block, parameters = {WIDTH:"42", MODE:"\"C:\\\\test,FAST\"", BAR:"0", INIT:"{2{4'hf}}"}, module_name=rtl, block=model)
  instantiation empty(block=model, parameters={}, kind=behavioral_extern_block)
  instantiation slot_1(source_replica_index=[0], source_name=slot, block=model, kind=behavioral_extern_block)
}"#;
        let canonical = r#"block wrapper() {
  instantiation u(block=model, module_name=rtl, parameters={BAR:"0", INIT:"{2{4'hf}}", MODE:"\"C:\\\\test,FAST\"", WIDTH:"42"}, kind=behavioral_extern_block)
  instantiation empty(block=model, kind=behavioral_extern_block)
  instantiation slot_1(block=model, source_name=slot, source_replica_index=[0], kind=behavioral_extern_block)
}"#;
        for source in [source, canonical] {
            let block = Parser::new(source).parse_block().unwrap();
            let ir::InstantiationKind::BehavioralExternBlock { parameters, .. } =
                &block.instantiations[0].kind
            else {
                panic!("expected an external block");
            };
            assert_eq!(parameters["MODE"], r#""C:\\test,FAST""#);
            assert_eq!(emit_block(&block, false), canonical);
        }
    }

    #[test]
    fn test_external_block_instantiation_rejects_malformed_parameters() {
        for parameters in [r#"{WIDTH:42}"#, r#"{9WIDTH:"42"}"#, r#"{WIDTH="42"}"#] {
            let text = format!(
                "block wrapper() {{ instantiation u(block=model, parameters={parameters}, kind=behavioral_extern_block) }}"
            );
            assert!(Parser::new(&text).parse_block().is_err(), "{text}");
        }
    }

    #[test]
    fn external_block_instantiation_input_casts_roundtrip() {
        let source = r#"block wrapper() {
  instantiation behavioral(input_casts = {mode:"pkg::mode_t", enable:"enable_t"}, kind=behavioral_extern_block, parameters={WIDTH:"2"}, block=model)
  instantiation opaque(module_name=rtl, input_casts={mode:"pkg::mode_t"}, ports={mode:input bits[2]}, kind=opaque_extern_block)
  instantiation empty(module_name=empty, ports={}, input_casts={}, kind=opaque_extern_block)
}"#;
        let canonical = r#"block wrapper() {
  instantiation behavioral(block=model, parameters={WIDTH:"2"}, input_casts={enable:"enable_t", mode:"pkg::mode_t"}, kind=behavioral_extern_block)
  instantiation opaque(module_name=rtl, ports={mode:input bits[2]}, input_casts={mode:"pkg::mode_t"}, kind=opaque_extern_block)
  instantiation empty(module_name=empty, ports={}, kind=opaque_extern_block)
}"#;
        for source in [source, canonical] {
            let block = Parser::new(source).parse_block().unwrap();
            assert_eq!(emit_block(&block, false), canonical);
        }
    }

    #[test]
    fn opaque_extern_ports_roundtrip_in_declaration_order() {
        let source = r#"block wrapper() {
  instantiation u(
    kind=opaque_extern_block,
    ports = {z:output (bits[8], bits[1]), clk:clock, a:input bits[8][2], pad:inout bits[1],},
    module_name=vendor_cell,
    parameters={WIDTH:"8", FLAG:"1"}
  )
  instantiation empty(module_name=vendor_empty, ports={}, kind=opaque_extern_block)
}"#;
        let canonical = r#"block wrapper() {
  instantiation u(module_name=vendor_cell, ports={z:output (bits[8], bits[1]), clk:clock, a:input bits[8][2], pad:inout bits[1]}, parameters={FLAG:"1", WIDTH:"8"}, kind=opaque_extern_block)
  instantiation empty(module_name=vendor_empty, ports={}, kind=opaque_extern_block)
}"#;
        for source in [source, canonical] {
            let block = Parser::new(source).parse_block().unwrap();
            assert_eq!(emit_block(&block, false), canonical);
        }
    }

    #[test]
    fn opaque_extern_parser_rejects_invalid_attributes() {
        for (attributes, reason) in [
            (
                "ports={}, kind=opaque_extern_block",
                "opaque_extern_block instantiation missing module_name attribute",
            ),
            (
                "module_name=cell, kind=opaque_extern_block",
                "opaque_extern_block instantiation missing ports attribute",
            ),
            (
                "module_name=cell, ports={}, ports={}, kind=opaque_extern_block",
                "duplicate instantiation ports attribute",
            ),
            (
                "module_name=cell, ports={a:input bits[1], a:output bits[1]}, kind=opaque_extern_block",
                "duplicate opaque extern port 'a'",
            ),
            (
                "module_name=cell, ports={clk:clock, clk2:clock}, kind=opaque_extern_block",
                "opaque extern instance can have only one clock port",
            ),
            (
                "module_name=cell, ports={a:wire bits[1]}, kind=opaque_extern_block",
                "invalid direction 'wire' for opaque extern port 'a'",
            ),
            (
                "module_name=cell, block=child, ports={}, kind=opaque_extern_block",
                "opaque_extern_block instantiation uses module_name in place of block or foreign_function",
            ),
            (
                "block=model, ports={}, kind=behavioral_extern_block",
                "behavioral_extern_block instantiation cannot have a ports attribute",
            ),
        ] {
            let text = format!("block wrapper() {{ instantiation u({attributes}) }}");
            let error = Parser::new(&text).parse_block().unwrap_err();
            assert_eq!(error.to_string(), format!("ParseError: {reason}"));
        }
    }

    #[test]
    fn opaque_extern_uses_pir_extensions_without_inouts() {
        let ir = r#"package opaque
top block wrapper() {
  instantiation u(module_name=vendor_cell, ports={}, kind=opaque_extern_block)
}
"#;
        let package = Parser::new(ir).parse_and_verify_package().unwrap();
        assert!(package.uses_pir_extensions());
    }

    #[test]
    fn test_roundtrip_blocks_preserve_real_nodes() {
        for source in [
            BLK_ADD_TWO_INPUTS_ONE_OUTPUT,
            BLK_TWO_INPUTS_TWO_OUTPUTS_RT,
            BLK_INPUT_WITH_NO_OUTPUTS,
            BLK_WITH_NO_PORTS,
            BLK_REG_LOAD_ENABLE,
            BLK_REG_RESET,
            BLK_REG_RESET_AND_LOAD_ENABLE,
            BLK_WITH_INSTANTIATION,
        ] {
            let block = Parser::new(source).parse_block().unwrap();
            assert_eq!(emit_block(&block, false), source);
            assert!(
                !block
                    .nodes
                    .iter()
                    .any(|node| matches!(node.payload, ir::NodePayload::Param))
            );
        }
    }

    #[test]
    fn test_blocks_without_outputs_have_no_synthetic_return() {
        for (source, node_count) in [(BLK_INPUT_WITH_NO_OUTPUTS, 2), (BLK_WITH_NO_PORTS, 1)] {
            let block = Parser::new(source).parse_block().unwrap();
            assert_eq!(block.nodes.len(), node_count);
            assert_eq!(block.output_ports().count(), 0);
            let package_text = format!("package test\n\n{}\n", source);
            let package = Parser::new(&package_text)
                .parse_and_validate_package()
                .unwrap();
            assert_eq!(package.to_string(), package_text);
        }
    }

    #[test]
    fn test_multiple_outputs_are_sinks_not_a_synthetic_tuple() {
        let block = Parser::new(BLK_TWO_INPUTS_TWO_OUTPUTS_RT)
            .parse_block()
            .unwrap();
        assert_eq!(block.nodes.len(), 5);
        let outputs: Vec<_> = block.output_ports().collect();
        assert_eq!(outputs.len(), 2);
        assert_eq!(block.get_node(outputs[0]).text_id, 5);
        assert_eq!(block.get_node(outputs[1]).text_id, 6);
        assert!(
            !block
                .nodes
                .iter()
                .any(|node| matches!(node.payload, ir::NodePayload::Tuple(_)))
        );
    }

    #[test]
    fn test_tuple_typed_output_is_not_split() {
        let source = r#"block aggregate(data: (bits[8], bits[3]), result: (bits[8], bits[3])) {
  data: (bits[8], bits[3]) = input_port(name=data, id=1)
  result: () = output_port(data, name=result, id=2)
}"#;
        let block = Parser::new(source).parse_block().unwrap();
        assert_eq!(block.nodes.len(), 3);
        assert_eq!(block.output_ports().count(), 1);
        assert_eq!(emit_block(&block, false), source);
    }

    #[test]
    fn test_port_positions_and_alias_names_roundtrip() {
        let source = r#"block aliases(data: bits[8], result: bits[8]) {
  input_port.3: bits[8] = input_port(name=data, id=3, pos=[(0,1,2)])
  output_port.8: () = output_port(input_port.3, name=result, id=8, pos=[(0,2,3)])
}"#;
        let block = Parser::new(source).parse_block().unwrap();
        assert_eq!(
            block
                .get_node(block.get_input_port("data").unwrap())
                .pos
                .as_ref()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            block
                .get_node(block.get_output_port("result").unwrap())
                .pos
                .as_ref()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(emit_block(&block, false), source);
    }

    #[test]
    fn test_block_port_positions_obey_parser_options() {
        let source = r#"block passthrough(data: bits[8], result: bits[8]) {
  data: bits[8] = input_port(name=data, id=1, pos=[(0,1,2)])
  result: () = output_port(data, name=result, id=2, pos=[(0,2,3)])
}"#;
        let block = Parser::new_with_options(
            source,
            ParseOptions {
                retain_pos_data: false,
            },
        )
        .parse_block()
        .unwrap();
        assert!(block.nodes.iter().all(|node| node.pos.is_none()));
        assert_eq!(
            emit_block(&block, false),
            r#"block passthrough(data: bits[8], result: bits[8]) {
  data: bits[8] = input_port(name=data, id=1)
  result: () = output_port(data, name=result, id=2)
}"#
        );
    }

    #[test]
    fn test_block_rejects_port_type_mismatch_or_missing_definition() {
        for source in [
            "block bad(x: bits[8]) { x: bits[7] = input_port(name=x, id=1) }",
            "block bad(x: bits[8], y: bits[7]) { x: bits[8] = input_port(name=x, id=1) y: () = output_port(x, name=y, id=2) }",
            "block bad(x: bits[8], y: bits[8]) { x: bits[8] = input_port(name=x, id=1) y: bits[8] = output_port(x, name=y, id=2) }",
            "block bad(x: bits[8]) {}",
            "block bad(x: bits[8], y: bits[8]) { x: bits[8] = input_port(name=x, id=1) y: () = output_port(x, name=y, id=1) }",
            "block bad(x: bits[8]) { x: bits[8] = input_port(name=x, id=1) alias: bits[8] = input_port(name=x, id=2) }",
        ] {
            assert!(
                Parser::new(source).parse_block().is_err(),
                "accepted {source}"
            );
        }
    }

    #[test]
    fn test_block_rejects_node_ids_and_aliases_that_would_shadow_ports() {
        for source in [
            "block bad(x: bits[8], y: bits[8]) { x: bits[8] = input_port(name=x, id=1) y: () = output_port(x, name=y, id=2) literal.2: bits[8] = literal(value=0, id=2) }",
            "block bad(x: bits[8], y: bits[8]) { x: bits[8] = input_port(name=x, id=1) x: () = output_port(x, name=y, id=2) }",
            "block bad(x: bits[8]) { x: bits[8] = input_port(name=x, id=1) x: bits[8] = literal(value=0, id=2) }",
        ] {
            assert!(
                Parser::new(source).parse_block().is_err(),
                "accepted {source}"
            );
        }
    }

    #[test]
    fn test_parse_with_line_comments() {
        let _ = env_logger::builder().is_test(true).try_init();
        let ir = "package cmt_pkg // package comment\n\nfn main() -> bits[8] { // function comment\n  // This literal should be parsed correctly.\n  ret literal.1: bits[8] = literal(value=42, id=1) // trailing comment\n}\n";
        let mut parser = Parser::new(ir);
        let pkg = parser.parse_package().unwrap();
        assert_eq!(pkg.name, "cmt_pkg");
        let main_fn = pkg.get_fn("main").unwrap();
        assert_eq!(main_fn.ret_ty.to_string(), "bits[8]");
    }

    // Regression test for parsing multidimensional array types whose element
    // type is *itself* a tuple. Prior to the fix for issue #<none>, the parser
    // accepted only a single `[N]` suffix after a tuple, failing on inputs like
    // `((bits[2][2][2], bits[2])[7][2]`. This test ensures such inputs are now
    // handled correctly.
    #[test]
    fn test_parse_tuple_multidim_array_type() {
        let input = "(bits[2], bits[3])[7][2]";
        let mut parser = Parser::new(input);
        let parsed_ty = parser.parse_type().unwrap();

        // Manually construct the expected type: a 2-tuple of bits[2] values,
        // wrapped in a 7-element array, then wrapped in a 2-element array.
        let inner_tuple = ir::Type::Tuple(vec![
            Box::new(ir::Type::Bits(2)),
            Box::new(ir::Type::Bits(3)),
        ]);
        let array_7 = ir::Type::new_array(inner_tuple, 7);
        let want = ir::Type::new_array(array_7, 2);

        assert_eq!(parsed_ty, want);
    }
}
