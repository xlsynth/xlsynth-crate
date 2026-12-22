// SPDX-License-Identifier: Apache-2.0

//! Emit Lean from XLS block IR or a checked BX block with a named interface.

use anyhow::{Context, Result, bail, ensure};
use std::borrow::Cow;
use xlsynth_pir::call_graph::reachable_functions_in_dependency_order;
use xlsynth_pir::desugar_extensions::desugar_extensions_in_graph;
use xlsynth_pir::ir::{self, MemberType, PackageMember};
use xlsynth_pir::ir_utils::direct_function_references;

mod bx;
mod contract;
mod helper_types;
pub(crate) mod library_notation;
mod project;
mod raw;
mod readable;
mod runs;
mod segments;
mod source_type_emission;
mod source_types;
pub use bx::{CompiledBx, compile_bx, compile_bx_with_dslx};
pub use contract::{
    BlockProof, ExternContract, ResolvedContract, SYNC_HIGH_V1, VerifiedImplementation,
};

pub use project::{emit_project, emit_project_as, raw_module, typed_module};
pub use raw::{LeanBlockBundle, emit, write_to};
pub(crate) use raw::{assertion_field, identifier, instance_fields, source_record_value};

/// The block and its package-level context used during emission.
pub(crate) struct BlockContext<'a> {
    pub(crate) package_name: &'a str,
    pub(crate) file_table: &'a ir::FileTable,
    pub(crate) graph: Cow<'a, ir::Block>,
    source_block: &'a ir::Block,
    /// Reachable functions, each listed once after its callees.
    pub(crate) helpers: Vec<&'a ir::Fn>,
}

impl<'a> BlockContext<'a> {
    /// Lower block extensions and resolve calls in the package that owns the
    /// block.
    pub(crate) fn new(package: &'a ir::Package, graph: &'a ir::Block) -> Result<Self> {
        ensure!(
            package
                .get_block(&graph.name)
                .is_some_and(|member| std::ptr::eq(member, graph)),
            "block {} does not belong to package {}",
            graph.name,
            package.name
        );
        let roots: Vec<_> = direct_function_references(graph).into_iter().collect();
        let helpers = reachable_functions_in_dependency_order(package, &roots)
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("resolving helpers of block {}", graph.name))?;
        Self::with_helpers(package, graph, helpers)
    }

    /// Project export resolves helpers against one index for the entire
    /// verified package. Typed wrappers call the physical model directly.
    fn with_helpers(
        package: &'a ir::Package,
        graph: &'a ir::Block,
        helpers: Vec<&'a ir::Fn>,
    ) -> Result<Self> {
        graph
            .reject_inouts("Lean block emission")
            .map_err(anyhow::Error::msg)?;
        let normalized = if graph
            .nodes
            .iter()
            .any(|node| node.payload.is_extension_op())
        {
            let mut lowered = graph.clone();
            desugar_extensions_in_graph(&mut lowered.graph)
                .with_context(|| format!("lowering extensions in block {}", graph.name))?;
            Cow::Owned(lowered)
        } else {
            Cow::Borrowed(graph)
        };
        Ok(Self {
            package_name: &package.name,
            file_table: &package.file_table,
            graph: normalized,
            source_block: graph,
            helpers,
        })
    }

    /// Original nodes keep their indices during lowering. Appended helper
    /// nodes have fresh text IDs and belong only to the lowered graph.
    fn source_graph(&self, reference: ir::NodeRef) -> &ir::NodeGraph {
        if reference.index < self.source_block.nodes.len() {
            &self.source_block.graph
        } else {
            &self.graph.graph
        }
    }
}

/// Select a block from a typed package.
///
/// `name` selects an explicit block. With no name, the declared top is
/// selected, or the sole block when there is no top. A function top, missing
/// block, or ambiguous selection returns an error.
pub fn select_block<'a>(package: &'a ir::Package, name: Option<&str>) -> Result<&'a ir::Block> {
    let selected_name = match (name, &package.top) {
        (Some(name), _) => Some(name),
        (None, Some((name, MemberType::Block))) => Some(name.as_str()),
        (None, Some((_, MemberType::Function))) => {
            bail!("package top is a function; supply a block name")
        }
        (None, None) => None,
    };
    let mut blocks = package.members.iter().filter_map(|member| match member {
        PackageMember::Block(block) if selected_name.is_none_or(|name| name == block.name) => {
            Some(block)
        }
        _ => None,
    });
    let graph = blocks.next().with_context(|| {
        format!(
            "no matching block for {}",
            selected_name.unwrap_or("<sole block>")
        )
    })?;
    ensure!(
        blocks.next().is_none(),
        "multiple blocks; supply a block name"
    );
    Ok(graph)
}
