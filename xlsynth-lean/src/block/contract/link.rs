// SPDX-License-Identifier: Apache-2.0

//! Compare a verified extern with the declarations used by the actual BX link.
//! The build supplies the same candidate package to both actions. This file
//! describes the source-level meaning of its pins, which IR alone cannot tell
//! us.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use xlsynth_bx::{
    CheckedModule, CompiledModule,
    ast::{ExternBlock, Type},
};
use xlsynth_pir::{IrFormatPreference, ir::InstantiationKind, ir_utils::is_valid_identifier_name};

use super::SYNC_HIGH_V1;
use crate::block::{select_block, source_type_emission::names::declaring_name};

/// The reachable, checked interface of one named child. Data pins bind by
/// name. Within a pin, field and tuple order determine the physical layout.
#[derive(Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ResolvedContract {
    child: String,
    clock_reset: String,
    inputs: BTreeMap<String, PinType>,
    result: PinType,
    declarations: BTreeMap<String, Declaration>,
}

/// Checked pin meaning, including distinctions lost when lowering to IR.
#[derive(Debug, Eq, PartialEq, Serialize, Deserialize)]
enum PinType {
    Bits { signed: bool, width: usize },
    Bool,
    Tuple(Vec<PinType>),
    Array { element: Box<PinType>, size: usize },
    Named(String),
}

/// Struct order determines layout. Enum order is irrelevant to its encodings.
#[derive(Debug, Eq, PartialEq, Serialize, Deserialize)]
enum Declaration {
    Struct(Vec<(String, PinType)>),
    Enum {
        signed: bool,
        width: usize,
        members: BTreeMap<String, String>,
    },
}

/// Collect just the nominal types reachable from the selected declaration.
struct Catalogue<'a> {
    module: &'a CheckedModule,
    root: &'a str,
    // Distinct compiler keys must never silently coalesce under a caller's
    // chosen root and an imported module with the same name.
    keys: BTreeMap<String, String>,
    declarations: BTreeMap<String, Declaration>,
}

impl Catalogue<'_> {
    /// Give the same source identity to imports and their defining module.
    fn name(&mut self, key: &str) -> Result<String> {
        let (owner, local) = declaring_name(self.root, key);
        let name = format!("{owner}::{local}");
        let source = self
            .keys
            .entry(name.clone())
            .or_insert_with(|| key.to_owned());
        ensure!(source == key, "ambiguous source type '{name}'");
        Ok(name)
    }

    /// Resolve nested types from checked declarations while preserving layout.
    fn pin(&mut self, ty: &Type) -> Result<PinType> {
        Ok(match ty {
            Type::Bits { signed, width } => PinType::Bits {
                signed: *signed,
                width: *width,
            },
            Type::Bool => PinType::Bool,
            Type::Tuple(items) => PinType::Tuple(
                items
                    .iter()
                    .map(|item| self.pin(item))
                    .collect::<Result<_>>()?,
            ),
            Type::Array { element, size } => PinType::Array {
                element: Box::new(self.pin(element)?),
                size: *size,
            },
            Type::Named(key) => {
                let name = self.name(key)?;
                if !self.declarations.contains_key(&name) {
                    let decl = self
                        .module
                        .structs()
                        .iter()
                        .find(|s| s.name == *key)
                        .with_context(|| format!("missing checked struct '{key}'"))?;
                    let fields = decl
                        .fields
                        .iter()
                        .map(|field| Ok((field.name.clone(), self.pin(&field.ty)?)))
                        .collect::<Result<_>>()?;
                    self.declarations
                        .insert(name.clone(), Declaration::Struct(fields));
                }
                PinType::Named(name)
            }
            Type::Enum {
                name: key,
                signed,
                width,
            } => {
                let name = self.name(key)?;
                if !self.declarations.contains_key(&name) {
                    let decl = self
                        .module
                        .enums()
                        .get(key)
                        .with_context(|| format!("missing checked enum '{key}'"))?;
                    let members = decl
                        .members
                        .iter()
                        .map(|(member, bits)| {
                            (
                                member.clone(),
                                bits.to_string_fmt(IrFormatPreference::UnsignedDecimal, false),
                            )
                        })
                        .collect();
                    self.declarations.insert(
                        name.clone(),
                        Declaration::Enum {
                            signed: *signed,
                            width: *width,
                            members,
                        },
                    );
                }
                PinType::Named(name)
            }
            _ => bail!("unresolved BX extern type {ty:?}"),
        })
    }
}

impl ResolvedContract {
    /// Normalize a single declaration for comparison across compilations.
    pub(super) fn new(module: &CheckedModule, root: &str, decl: &ExternBlock) -> Result<Self> {
        ensure!(
            root.split('.').all(is_valid_identifier_name),
            "invalid BX module name '{root}'"
        );
        ensure!(
            decl.clock.is_some() && decl.reset.is_some(),
            "block proofs require a clock and synchronous active-high reset"
        );
        let mut types = Catalogue {
            module,
            root,
            keys: BTreeMap::new(),
            declarations: BTreeMap::new(),
        };
        Ok(Self {
            child: decl.name.clone(),
            clock_reset: SYNC_HIGH_V1.to_owned(),
            inputs: decl
                .params
                .iter()
                .map(|pin| Ok((pin.name.clone(), types.pin(&pin.ty)?)))
                .collect::<Result<_>>()?,
            result: types.pin(&decl.result)?,
            declarations: types.declarations,
        })
    }

    /// Check every retained signature. Imported wrappers can independently
    /// declare the same external symbol, and lowering erases their provenance.
    pub fn check_link(&self, linked: &CompiledModule, root: &str) -> Result<()> {
        let module = &linked.checked;
        let mut declarations = module
            .extern_blocks()
            .iter()
            .filter(|b| b.name == self.child)
            .peekable();
        ensure!(
            declarations.peek().is_some(),
            "no extern block '{}'",
            self.child
        );
        for decl in declarations {
            ensure!(
                Self::new(module, root, decl)? == *self,
                "extern block '{}' does not match the verified contract",
                self.child
            );
        }

        // Follow real instance edges, including through imported BX wrappers.
        // A same-named block elsewhere in the candidate is not evidence of use.
        let bx_blocks: BTreeSet<_> = module
            .blocks()
            .iter()
            .map(|b| linked.block_symbols.ir_name(&b.name))
            .collect();
        let top = select_block(&linked.package, None)?;
        ensure!(
            bx_blocks.contains(top.name.as_str()),
            "expected a BX caller as the linked top"
        );
        let mut pending = vec![top];
        let mut seen = BTreeSet::new();
        while let Some(block) = pending.pop() {
            if !seen.insert(&block.name) {
                continue;
            }
            for edge in &block.instantiations {
                if !matches!(edge.kind, InstantiationKind::Block) {
                    continue;
                }
                if edge.block == self.child {
                    return Ok(());
                }
                if bx_blocks.contains(edge.block.as_str()) {
                    pending.push(select_block(&linked.package, Some(&edge.block))?);
                }
            }
        }
        bail!(
            "BX top '{}' must instantiate '{}' directly or through a BX block",
            top.name,
            self.child
        )
    }
}
