// SPDX-License-Identifier: Apache-2.0

//! Nominal source types and their physical block shapes.
//!
//! BX interface validation uses [`source_shape`] to check widths and tuple
//! positions against block IR. The readable emitter keeps the declarations
//! themselves so it can turn the same positions back into named fields.
use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;
use xlsynth_pir::{IrBits, ir};

/// A readable model treats unsigned one-bit values as booleans. A typed
/// extern contract keeps checked booleans distinct from numeric bit vectors.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TypeUse {
    Readable,
    Contract,
}

/// Split a DSLX declaration at its module boundary. A local BX specialization
/// such as `Wrap<ops::Packet>` only mentions a module inside its arguments.
pub(super) fn split_dslx_name(name: &str) -> Option<(&str, &str)> {
    name.split_once("::")
        .filter(|(module, _)| !module.contains('<'))
}

/// A source type declaration used by the executable equations and codecs.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum TypeDecl {
    /// An enum retains its physical width even when it has no named values.
    Enum {
        name: String,
        width: usize,
        members: Vec<EnumMember>,
    },
    /// A nonempty struct whose ordered fields determine its physical tuple
    /// shape.
    Struct {
        name: String,
        fields: Vec<StructField>,
    },
    /// A named reference to a supported type, retaining alias-chain identity.
    Alias { name: String, target: SourceType },
}

impl TypeDecl {
    /// The declared source type name.
    pub(super) fn name(&self) -> &str {
        match self {
            Self::Enum { name, .. } | Self::Struct { name, .. } | Self::Alias { name, .. } => name,
        }
    }
}

/// One named, native-evaluated enum encoding.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct EnumMember {
    /// DSLX constructor name.
    pub(super) name: String,
    /// The full bit pattern, including the sign bit of a signed encoding.
    /// Several names may denote the same pattern.
    pub(super) value: IrBits,
}

/// A source field in declaration order and its nominal or primitive type.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct StructField {
    /// Field name from the struct declaration.
    pub(super) name: String,
    /// Field type before erasing nominal names to its physical shape.
    pub(super) source_type: SourceType,
}

/// A primitive type or nominal reference retained in the source catalogue.
///
/// Nominal references remain distinct even when their hardware widths coincide.
/// A BX contract distinguishes a checked Boolean from a numeric one-bit value.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum SourceType {
    /// An unsigned one-bit value rendered as Lean `Bool`.
    Bool,
    /// A numeric value rendered as a Lean bit vector of the given width.
    Bits { width: usize },
    /// Positional source tuple; its members retain their written types.
    Tuple { members: Vec<SourceType> },
    /// Fixed-length array whose elements retain their checked source type.
    Array {
        element: Box<SourceType>,
        size: usize,
    },
    /// A reference to an enum declaration in the same catalogue.
    Enum { name: String },
    /// A reference to a struct declaration in the same catalogue.
    Struct { name: String },
    /// A reference to an alias declaration in the same catalogue.
    Alias { name: String },
}

/// Carries the checked BX port and register types into the readable Lean model.
///
/// Interface validation matches BX declarations to IR names and physical types.
/// The readable evaluator and its codecs look up inputs and registers by name.
/// They pair each entry in `outputs` with the IR output port at the same index
/// when constructing the result or converting it between readable and raw Lean.
pub(super) struct StatefulInterface {
    /// Root BX module for unqualified source declarations.
    pub(super) bx_module: String,
    /// Written BX block name, qualified by the linker for a library
    /// declaration.
    pub(super) block_name: String,
    /// Physical IR function names mapped to the source signatures available for
    /// readable calls.
    pub(super) helpers: BTreeMap<String, HelperSignature>,
    pub(super) inputs: BTreeMap<String, SourceType>,
    /// Physical register name to the BX field exposed in typed state.
    pub(super) registers: BTreeMap<String, StructField>,
    pub(super) outputs: Vec<SourceType>,
}

impl StatefulInterface {
    /// Update nominal references consistently in declarations, ports, state
    /// and any typed helpers. Declarations themselves are named separately.
    pub(super) fn visit_nominal_types<'a>(
        &mut self,
        declarations: impl IntoIterator<Item = &'a mut TypeDecl>,
        update: impl Fn(&mut SourceType),
    ) {
        fn visit(ty: &mut SourceType, update: &impl Fn(&mut SourceType)) {
            match ty {
                SourceType::Tuple { members } => {
                    for ty in members {
                        visit(ty, update);
                    }
                }
                SourceType::Array { element, .. } => visit(element, update),
                SourceType::Struct { .. } | SourceType::Alias { .. } | SourceType::Enum { .. } => {
                    update(ty)
                }
                SourceType::Bits { .. } | SourceType::Bool => { /* No named type. */ }
            }
        }
        for decl in declarations {
            match decl {
                TypeDecl::Struct { fields, .. } => {
                    for field in fields {
                        visit(&mut field.source_type, &update);
                    }
                }
                TypeDecl::Alias { target, .. } => visit(target, &update),
                TypeDecl::Enum { .. } => { /* Members have no type references. */ }
            }
        }
        for ty in self
            .inputs
            .values_mut()
            .chain(self.registers.values_mut().map(|r| &mut r.source_type))
            .chain(&mut self.outputs)
        {
            visit(ty, &update);
        }
        for sig in self.helpers.values_mut() {
            for (_, ty) in &mut sig.params {
                visit(ty, &update);
            }
            visit(&mut sig.result, &update);
        }
    }
}

/// Source names and types used to render a linked IR function in readable Lean.
pub(super) struct HelperSignature {
    /// Public declaring module and local name, including specialization
    /// arguments. Linked copies of the same specialization share this name.
    pub(super) source_name: (String, String),
    pub(super) params: Vec<(String, SourceType)>,
    pub(super) result: SourceType,
    /// Alternative local name with module-qualified enum type arguments.
    pub(super) qualified_local: String,
}

/// Resolve a name within the collected leaf declarations, rejecting unknowns.
fn declaration<'a>(declarations: &'a [TypeDecl], name: &str) -> Result<&'a TypeDecl> {
    declarations
        .iter()
        .find(|declaration| declaration.name() == name)
        .with_context(|| format!("unknown supported source type {name}"))
}

/// Expand transparent aliases while preserving named struct and enum
/// identities.
///
/// Two arrays or tuples can agree even when their elements use different
/// aliases. Compare their resolved types before inferring a shared element
/// type.
pub(super) fn resolve_aliases(ty: &SourceType, declarations: &[TypeDecl]) -> Result<SourceType> {
    match ty {
        SourceType::Alias { name } => {
            let TypeDecl::Alias { target, .. } = declaration(declarations, name)? else {
                bail!("source type {name} is not an alias")
            };
            resolve_aliases(target, declarations)
        }
        SourceType::Tuple { members } => Ok(SourceType::Tuple {
            members: members
                .iter()
                .map(|ty| resolve_aliases(ty, declarations))
                .collect::<Result<_>>()?,
        }),
        SourceType::Array { element, size } => Ok(SourceType::Array {
            element: Box::new(resolve_aliases(element, declarations)?),
            size: *size,
        }),
        nominal_or_primitive => Ok(nominal_or_primitive.clone()),
    }
}

/// Erase nominal types to the physical shapes used by block IR.
///
/// Array lengths survive erasure even when a named element becomes a tuple or
/// bits.
pub(super) fn source_shape(
    source_type: &SourceType,
    declarations: &[TypeDecl],
) -> Result<ir::Type> {
    match source_type {
        SourceType::Bool => Ok(ir::Type::Bits(1)),
        SourceType::Bits { width } => Ok(ir::Type::Bits(*width)),
        SourceType::Array { element, size } => Ok(ir::Type::new_array(
            source_shape(element, declarations)?,
            *size,
        )),
        SourceType::Tuple { members } => Ok(ir::Type::Tuple(
            members
                .iter()
                .map(|ty| source_shape(ty, declarations).map(Box::new))
                .collect::<Result<_>>()?,
        )),
        SourceType::Enum { name } => match declaration(declarations, name)? {
            TypeDecl::Enum { width, .. } => Ok(ir::Type::Bits(*width)),
            _ => bail!("source type {name} is not an enum"),
        },
        SourceType::Struct { name } => match declaration(declarations, name)? {
            TypeDecl::Struct { fields, .. } => Ok(ir::Type::Tuple(
                fields
                    .iter()
                    .map(|field| source_shape(&field.source_type, declarations).map(Box::new))
                    .collect::<Result<_>>()?,
            )),
            _ => bail!("source type {name} is not a struct"),
        },
        SourceType::Alias { name } => match declaration(declarations, name)? {
            TypeDecl::Alias { target, .. } => source_shape(target, declarations),
            _ => bail!("source type {name} is not an alias"),
        },
    }
}
