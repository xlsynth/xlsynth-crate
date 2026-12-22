// SPDX-License-Identifier: Apache-2.0

//! Export the reachable concrete definitions of a block as Lean modules.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::io::{ErrorKind, Write as _};
use std::path::{Component, Path};

use anyhow::{Context, Result, ensure};
use tempfile::NamedTempFile;
use xlsynth_pir::block_cycles::block_output_dependencies;
use xlsynth_pir::ir::{self, PackageMember};

use super::{LeanBlockBundle, raw};
use crate::support::IR_SUPPORT;

/// Keep names like Reg readable and distinct even on case-insensitive file
/// systems. A double underscore marks a name without an initial capital.
/// Within the name, an underscore introduces a capital or a three-digit byte.
pub(super) fn module_component(name: &str) -> String {
    let mut component = String::new();
    if !name.as_bytes().first().is_some_and(u8::is_ascii_uppercase) {
        component.push_str("B__");
    }
    for (index, byte) in name.bytes().enumerate() {
        if byte.is_ascii_alphanumeric() {
            if index != 0 && byte.is_ascii_uppercase() {
                component.push('_');
            }
            component.push(char::from(byte));
        } else {
            write!(component, "_{byte:03}").unwrap();
        }
    }
    component
}

/// The Lean module and namespace for a concrete physical block model.
pub fn raw_module(block: &str) -> String {
    format!("XlsRaw.{}", module_component(block))
}

/// The Lean module and namespace for a checked BX block model.
pub fn typed_module(block: &str) -> String {
    format!("XlsTyped.{}", module_component(block))
}

pub(super) fn module_path(module: &str) -> String {
    format!("{}.lean", module.replace('.', "/"))
}

/// Emit one importable physical model per reachable block, children first.
/// No model imports its parents or any handwritten proofs.
pub fn emit_project(package: &ir::Package, block: &ir::Block) -> Result<LeanBlockBundle> {
    emit_project_as(package, block, &BTreeMap::new())
}

/// Like [`emit_project`], using shared names for selected linked IR symbols.
///
/// For example, mapping `linked_reg` to `Reg` names its model `XlsRaw.Reg`.
/// Unmapped symbols keep their names. Each name must be nonempty and unique
/// within this hierarchy. [`LeanBlockBundle::write_shared`] compares the
/// linked definition with the source at that name before reusing it.
pub fn emit_project_as(
    package: &ir::Package,
    block: &ir::Block,
    names: &BTreeMap<String, String>,
) -> Result<LeanBlockBundle> {
    let models = emit_raw_models(package, block, names)?;
    models.check_names(names, block)?;
    Ok(models.bundle)
}

/// The same block identities and ordering drive both physical and typed export.
pub(super) struct RawModels<'a> {
    pub(super) bundle: LeanBlockBundle,
    pub(super) blocks: Vec<&'a ir::Block>,
    pub(super) names: BTreeMap<String, String>,
}

impl RawModels<'_> {
    pub(super) fn check_names(
        &self,
        requested: &BTreeMap<String, String>,
        block: &ir::Block,
    ) -> Result<()> {
        for symbol in requested.keys() {
            ensure!(
                self.names.contains_key(symbol),
                "no block named '{symbol}' in the hierarchy of '{}'",
                block.name
            );
        }
        Ok(())
    }
}

/// Select names only for this hierarchy. Checked BX may supply names for
/// additional blocks in the same source file.
pub(super) fn emit_raw_models<'a>(
    package: &'a ir::Package,
    block: &'a ir::Block,
    shared_names: &BTreeMap<String, String>,
) -> Result<RawModels<'a>> {
    ensure!(
        package
            .get_block(&block.name)
            .is_some_and(|member| std::ptr::eq(member, block)),
        "block {} does not belong to package {}",
        block.name,
        package.name
    );
    let deps = block_output_dependencies(package, &block.name)
        .with_context(|| format!("verifying hierarchy of block {}", block.name))?;
    // PIR verifies that block definitions precede their instances.
    let blocks: Vec<_> = package
        .members
        .iter()
        .filter_map(|member| match member {
            PackageMember::Block(block) if deps.contains_key(&block.name) => Some(block),
            _ => None,
        })
        .collect();
    let mut names = BTreeMap::new();
    let mut symbols = BTreeMap::new();
    for graph in &blocks {
        let name = shared_names.get(&graph.name).unwrap_or(&graph.name);
        ensure!(
            !name.is_empty(),
            "empty shared name for block {}",
            graph.name
        );
        if let Some(other) = symbols.insert(name, &graph.name) {
            anyhow::bail!(
                "blocks '{other}' and '{}' share the name '{name}'",
                graph.name
            );
        }
        names.insert(graph.name.clone(), name.clone());
    }
    let callees = xlsynth_pir::block_invoke_inline::BlockInvokeInliner::new(package)
        .map_err(anyhow::Error::msg)?;
    let files = blocks
        .iter()
        .map(|graph| {
            let module = raw_module(&names[&graph.name]);
            let source = raw::emit_model(package, graph, &deps, &names, &callees)
                .with_context(|| format!("emitting {module}"))?;
            Ok((module_path(&module), source))
        })
        .collect::<Result<_>>()?;
    Ok(RawModels {
        bundle: LeanBlockBundle { files },
        blocks,
        names,
    })
}

impl LeanBlockBundle {
    /// Add sources, IR support and the Lean toolchain pin to a shared project.
    ///
    /// Compare every existing file byte for byte before creating any files.
    /// Matching files are left untouched. An I/O error during publication
    /// can leave complete new files in place, so the operation can be retried.
    /// This checks source identity only. Rebuild the modules and proofs with
    /// Lean to check them.
    pub fn write_shared(&self, root: &Path) -> Result<()> {
        let sources = self
            .files
            .iter()
            .map(|(name, source)| (Path::new(name), source.as_bytes()));
        let support = IR_SUPPORT
            .files()
            .map(|(name, source)| (Path::new(name), source));
        let mut seen = BTreeSet::new();
        let mut missing = Vec::new();
        for (relative, bytes) in support.chain(sources) {
            ensure!(
                !relative.as_os_str().is_empty()
                    && relative
                        .components()
                        .all(|c| matches!(c, Component::Normal(_))),
                "invalid shared Lean project path '{}'",
                relative.display()
            );
            ensure!(
                seen.insert(relative),
                "duplicate shared Lean project file '{}'",
                relative.display()
            );
            let path = root.join(relative);
            match fs::read(&path) {
                Ok(existing) => ensure!(
                    existing == bytes,
                    "conflicting Lean project file '{}': existing source differs",
                    path.display()
                ),
                Err(error) if error.kind() == ErrorKind::NotFound => missing.push((path, bytes)),
                Err(error) => {
                    return Err(error).with_context(|| format!("reading {}", path.display()));
                }
            }
        }
        for (path, bytes) in missing {
            let parent = path.parent().context("missing Lean project directory")?;
            fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
            let mut file = NamedTempFile::new_in(parent)
                .with_context(|| format!("creating file for {}", path.display()))?;
            file.write_all(bytes)
                .with_context(|| format!("writing {}", path.display()))?;
            file.persist_noclobber(&path)
                .with_context(|| format!("publishing {}", path.display()))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Case and escape-like specializations must remain distinct when a
    /// project moves between case-sensitive and case-insensitive file systems.
    #[test]
    fn concrete_names_have_distinct_portable_paths() {
        let mut seen = BTreeSet::new();
        for name in [
            "Reg",
            "reg",
            "REG",
            "R_E_G",
            "reg<2>",
            "reg_0602_062",
            "a.b",
            "a/b",
        ] {
            let module = raw_module(name);
            assert_eq!(module.split('.').count(), 2);
            assert!(crate::LeanModuleName::new(&module).is_ok());
            assert!(seen.insert(module_path(&module).to_ascii_lowercase()));
        }
    }
}
