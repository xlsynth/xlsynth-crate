// SPDX-License-Identifier: Apache-2.0

//! Emit packages, standalone blocks and backend output in the selected IR
//! format.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use crate::call_graph::reachable_functions_in_dependency_order;
use crate::desugar_extensions::{
    DesugarError, desugar_extensions_in_package, normalize_member, wrap_extensions_in_package,
};
use crate::ir::{Block, ExtensionLowering, FileTable, IrFormat, Package, PackageMember};
use crate::ir_parser::{
    PIR_EXTENSION_MARKER, Parser, convert_ffi_invokes_to_extension_ops, emit_block,
};

/// Emitted package text and the hexadecimal SHA-256 digest of its exact bytes.
#[derive(Debug, PartialEq, Eq)]
pub struct HashedIr {
    pub text: String,
    pub sha256: String,
}

impl Package {
    /// Emit a copy, leaving this package and its node references intact.
    pub fn emit_ir(&self, format: IrFormat) -> Result<String, DesugarError> {
        self.clone().into_ir(format)
    }

    /// Consume a package for emission, avoiding a copy of the source graph.
    pub fn into_ir(mut self, format: IrFormat) -> Result<String, DesugarError> {
        self.prepare_for_emission(format)?;
        Ok(self.to_string())
    }

    /// Hash the final bytes of an exported cone or MFFC for its manifest.
    pub fn into_hashed_ir(self, format: IrFormat) -> Result<HashedIr, DesugarError> {
        let text = self.into_ir(format)?;
        let sha256 = crate::ir_utils::ir_text_sha256(&text);
        Ok(HashedIr { text, sha256 })
    }

    /// Prepare the exact emitted graph for consumers such as range analysis.
    pub fn prepare_for_emission(&mut self, format: IrFormat) -> Result<(), DesugarError> {
        prepare_members(self, format)?;
        if matches!(format, IrFormat::XlsCompatible { .. }) {
            order_xls_members(self)?;
        }
        Ok(())
    }
}

/// Apply the same node ordering and lowering to packages and standalone blocks.
fn prepare_members(package: &mut Package, format: IrFormat) -> Result<(), DesugarError> {
    let IrFormat::XlsCompatible { extension_lowering } = format else {
        return package.members.iter_mut().try_for_each(normalize_member);
    };
    for member in &mut package.members {
        let PackageMember::Block(block) = member else {
            continue;
        };
        block
            .outer_attrs
            .retain(|attr| attr.as_source_block().is_none());
        for inst in &mut block.instantiations {
            if inst.kind.is_external_block() {
                return Err(DesugarError::new(format!(
                    "external block instance '{}.{}' cannot be emitted as XLS-compatible IR",
                    block.graph.name, inst.name
                )));
            }
            inst.source_name = None;
            inst.source_replica_index = None;
        }
    }
    match extension_lowering {
        ExtensionLowering::Desugar => desugar_extensions_in_package(package),
        ExtensionLowering::AsFfi => wrap_extensions_in_package(package),
    }
}

/// Orders functions before their callers and places all functions before
/// blocks, preserving the relative order of blocks.
///
/// The XLS IR parser requires callees and instantiated blocks to be
/// declared before use. PIR permits forward function references, so
/// functions must be topologically sorted for XLS emission. Blocks are
/// already in topological order (children before parents), as enforced
/// by the PIR verifier.
fn order_xls_members(package: &mut Package) -> Result<(), DesugarError> {
    let mut roots = Vec::new();
    let mut blocks = HashSet::new();
    for member in &package.members {
        match member {
            // Include even functions unreachable from the package top.
            PackageMember::Function(f) => roots.push(f.name.as_str()),
            PackageMember::Block(block) => {
                for inst in &block.instantiations {
                    if let Some(child) = inst.referenced_block()
                        && !blocks.contains(child)
                    {
                        return Err(DesugarError::new(format!(
                            "block instance '{}.{}' requires block '{child}' to be declared earlier",
                            block.name, inst.name
                        )));
                    }
                }
                blocks.insert(block.name.as_str());
            }
        }
    }
    if roots.is_empty() {
        return Ok(());
    }
    let ranks: HashMap<_, _> = reachable_functions_in_dependency_order(package, &roots)
        .map_err(DesugarError::new)?
        .into_iter()
        .enumerate()
        .map(|(i, f)| (f.name.clone(), i))
        .collect();
    // Stable sorting keeps every block in its original relative order.
    package.members.sort_by_cached_key(|member| match member {
        PackageMember::Function(f) => ranks[&f.name],
        PackageMember::Block(_) => usize::MAX,
    });
    Ok(())
}

impl Block {
    /// Emit one standalone block. FFI helper definitions need a containing
    /// package.
    pub fn emit_ir(&self, format: IrFormat, is_top: bool) -> Result<String, DesugarError> {
        let mut package = Package {
            name: self.name.clone(),
            file_table: FileTable::new(),
            members: vec![PackageMember::Block(self.clone())],
            top: None,
        };
        // The caller supplies any referenced children outside this fragment.
        prepare_members(&mut package, format)?;
        let [PackageMember::Block(block)] = package.members.as_slice() else {
            return Err(DesugarError::new(format!(
                "FFI helpers for standalone block '{}' require a package. Emit a package or use desugaring.",
                self.name
            )));
        };
        Ok(emit_block(block, is_top))
    }
}

/// The producer determines the filename syntax and whether lowering is needed.
#[derive(Debug, Clone, Copy)]
pub enum GeneratedIr<'a> {
    /// A native XLS dump, including any verbatim file paths and FFI
    /// declarations.
    NativeXls(&'a str),
    /// PIR source, which can include extension operations and escaped paths.
    Pir(&'a str),
}

/// Preserve already formatted text. Lift generated extension helpers only
/// when converting a native dump to PIR.
pub fn format_generated_ir(
    input: GeneratedIr<'_>,
    format: IrFormat,
) -> Result<Cow<'_, str>, String> {
    match (input, format) {
        (GeneratedIr::Pir(text), IrFormat::XlsCompatible { .. }) => {
            format_ir_text(text, format).map(Cow::Owned)
        }
        (GeneratedIr::NativeXls(text), IrFormat::Pir) if text.contains(PIR_EXTENSION_MARKER) => {
            let mut package = Parser::new(text)
                .parse_xls_package()
                .map_err(|e| e.to_string())?;
            convert_ffi_invokes_to_extension_ops(&mut package).map_err(|e| e.to_string())?;
            package
                .into_ir(format)
                .map(Cow::Owned)
                .map_err(|e| e.to_string())
        }
        (GeneratedIr::Pir(text) | GeneratedIr::NativeXls(text), _) => Ok(Cow::Borrowed(text)),
    }
}

/// Parse and re-emit PIR source, including packages with generated FFI helpers
/// and standalone blocks with optional top markers.
pub fn format_ir_text(text: &str, format: IrFormat) -> Result<String, String> {
    let mut parser = Parser::new(text);
    if parser.starts_with_package() {
        let package = parser.parse_package().map_err(|e| e.to_string())?;
        package.into_ir(format)
    } else {
        let (block, is_top) = parser.parse_block_with_top().map_err(|e| e.to_string())?;
        block.emit_ir(format, is_top)
    }
    .map_err(|e| e.to_string())
}
