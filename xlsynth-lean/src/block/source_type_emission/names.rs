// SPDX-License-Identifier: Apache-2.0

//! Resolve source declarations and field types in their emitted Lean
//! namespaces.

use anyhow::{Result, bail, ensure};
use std::{collections::BTreeSet, fmt::Write};

use super::{SourceType, identifier, lean, product_type};
use crate::block::source_types::{StructField, TypeDecl, split_dslx_name};

/// Resolve a BX library key or qualified DSLX name to its declaring module and
/// local spelling.
///
/// An unqualified root declaration belongs to `bx_namespace`.
pub(in crate::block) fn declaring_name<'a>(
    bx_namespace: &'a str,
    name: &'a str,
) -> (&'a str, &'a str) {
    xlsynth_bx::library_item(name)
        .or_else(|| split_dslx_name(name))
        .unwrap_or((bx_namespace, name))
}

/// A type owns the namespace for its projections, constructors and other Lean
/// declarations. Check the source modules and any additional modules that
/// will emit declarations alongside these types.
pub(in crate::block) fn check_type_namespaces<'a>(
    bx_namespace: &'a str,
    declarations: &'a [TypeDecl],
    other_modules: impl IntoIterator<Item = &'a str>,
) -> Result<()> {
    let types: BTreeSet<_> = declarations
        .iter()
        .map(|decl| declaring_name(bx_namespace, decl.name()))
        .collect();
    let owners: BTreeSet<_> = types
        .iter()
        .map(|&(owner, _)| owner)
        .chain(other_modules)
        .collect();
    for owner in owners {
        let mut prefix = owner;
        while let Some((module, local)) = prefix.rsplit_once('.') {
            if types.contains(&(module, local)) {
                bail!(
                    "source module '{owner}' would emit declarations under the Lean namespace of source type '{module}::{local}' (XLS.{prefix}); rename the type or module"
                );
            }
            prefix = module;
        }
    }
    Ok(())
}

/// Quote each component of a dotted logical module name beneath Lean's `XLS`
/// namespace.
pub(in crate::block) fn module_identifier(module: &str) -> Result<String> {
    let mut namespace = String::from("XLS");
    for component in module.split('.') {
        write!(namespace, ".{}", identifier(component)?)?;
    }
    Ok(namespace)
}

/// Quote a source name for an explicit Lean declaration.
///
/// Lean reserves `_root_` even when quoted. Report the source module and
/// declaration role so callers can identify the name that needs to change.
pub(in crate::block) fn declaration_identifier(
    module: &str,
    name: &str,
    role: &str,
) -> Result<String> {
    ensure!(
        name != "_root_",
        "cannot emit {role} '{module}::{name}': Lean reserves '_root_' as a declaration name"
    );
    identifier(name)
}

/// Choose a Lean type reference that resolves to the original source
/// declaration.
///
/// `current` identifies the source module around the declaration, if any.
/// `shadowed` reports names hidden by fields or local binders at this use site.
fn nominal_reference(
    bx_namespace: &str,
    name: &str,
    current: Option<(&str, &[TypeDecl])>,
    shadowed: &impl Fn(&str) -> bool,
) -> Result<String> {
    let (owner, local) = declaring_name(bx_namespace, name);
    let local_name = identifier(local)?;
    if current.is_some_and(|(module, _)| module == owner) && !shadowed(local) {
        return Ok(local_name);
    }
    // Source namespaces may themselves contain a declaration or submodule
    // named XLS. In the generated evaluator only local binders can hide XLS.
    let nested_xls = current.is_some_and(|(_, decls)| {
        decls.iter().any(|decl| {
            let (module, local) = declaring_name(bx_namespace, decl.name());
            local == "XLS" || module.split('.').any(|component| component == "XLS")
        })
    });
    let root = if nested_xls || shadowed("XLS") {
        "_root_."
    } else {
        ""
    };
    Ok(format!("{root}{}.{local_name}", module_identifier(owner)?))
}

/// Render primitive types through the file's library aliases and resolve
/// nominal types in the caller's source namespace.
pub(super) fn source_type_in(
    bx_namespace: &str,
    ty: &SourceType,
    current: Option<(&str, &[TypeDecl])>,
    shadowed: &impl Fn(&str) -> bool,
) -> Result<String> {
    match ty {
        SourceType::Bool => Ok("L.Bool".into()),
        SourceType::Bits { width } => Ok(format!("L.BitVec {width}")),
        SourceType::Array { element, size } => Ok(format!(
            "L.Vector ({}) {size}",
            source_type_in(bx_namespace, element, current, shadowed)?
        )),
        SourceType::Tuple { members } => Ok(product_type(
            &members
                .iter()
                .map(|ty| source_type_in(bx_namespace, ty, current, shadowed))
                .collect::<Result<Vec<_>>>()?,
            true,
        )),
        SourceType::Enum { name } | SourceType::Struct { name } | SourceType::Alias { name } => {
            nominal_reference(bx_namespace, name, current, shadowed)
        }
    }
}

/// Emit a source struct and return the name used to derive its instances.
///
/// Earlier fields can shadow names used in later field types. A field that
/// conflicts with a Lean-generated member also requires a separate underlying
/// structure, whose name is returned relative to the module.
pub(super) fn write_struct(
    out: &mut String,
    bx_namespace: &str,
    module: &str,
    local: &str,
    fields: &[StructField],
    declarations: Option<&[TypeDecl]>,
) -> Result<String> {
    let names = fields.iter().map(|f| f.name.as_str()).collect::<Vec<_>>();
    writeln!(
        out,
        "-- Source struct {}::{} {{ {} }}",
        lean::comment(module),
        lean::comment(local),
        lean::comment(&names.join(", "))
    )?;
    let rendered = fields
        .iter()
        .enumerate()
        .map(|(index, field)| {
            Ok((
                identifier(&field.name)?,
                source_type_in(
                    bx_namespace,
                    &field.source_type,
                    declarations.map(|decls| (module, decls)),
                    &|n| declarations.is_none() || names[..index].contains(&n),
                )?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let name = identifier(local)?;
    out.push_str(&lean::record_declaration(
        &module_identifier(module)?,
        &name,
        &rendered,
        None,
        &[],
    )?);
    Ok(lean::record_backing_name(&name, &rendered))
}
