// SPDX-License-Identifier: Apache-2.0

//! Write each source-typed function once, including compiler-outlined loops.

use super::{BLOCK_NAMESPACE, Presentation, SourceType, identifier, lean, lean_type};
use crate::block::source_types::HelperSignature;
use anyhow::{Context, Result, ensure};
use std::{collections::BTreeSet, fmt::Write};
use xlsynth_pir::{
    ir::{self, NodePayload, NodeRef},
    ir_utils,
};

impl Presentation<'_> {
    pub(super) fn helper_path(&self, physical: &str) -> Result<String> {
        match &self.interface.helpers[physical].source_name {
            Some(name) => Ok(self.callables.helpers[name].clone()),
            None => lean::helper_path(BLOCK_NAMESPACE, physical),
        }
    }

    /// Reserve the parameters before naming temporaries. Lean resolves a
    /// local before a qualified declaration, even for `_root_`.
    pub(super) fn binding_names(
        function: &ir::Fn,
        signature: &HelperSignature,
    ) -> Result<(Vec<String>, BTreeSet<String>)> {
        let mut names = vec![String::new(); function.nodes.len()];
        let mut used = BTreeSet::from(["XlsCodec".to_owned(), "_root_".to_owned()]);
        for (param, (name, _)) in function.params.iter().zip(&signature.params) {
            names[param.index] = if used.insert(name.clone()) {
                identifier(name)?
            } else {
                format!("«xls argument {name}»")
            };
        }
        let preferred: Vec<_> = function
            .nodes
            .iter()
            .map(|node| {
                signature
                    .node_bindings
                    .get(&node.text_id)
                    .map(|(name, _)| name)
                    .or(node.name.as_ref())
            })
            .collect();
        let reserved: BTreeSet<_> = preferred
            .iter()
            .flatten()
            .map(|name| name.as_str())
            .collect();
        for (index, preferred) in preferred.into_iter().enumerate() {
            if !names[index].is_empty() {
                continue;
            }
            let name = if let Some(name) = preferred
                && !used.contains(name)
            {
                name.clone()
            } else {
                let mut fallback = format!("xls_node_{index}");
                while reserved.contains(fallback.as_str()) || used.contains(&fallback) {
                    fallback.push('_');
                }
                fallback
            };
            names[index] = identifier(&name)?;
            used.insert(name);
        }
        Ok((names, used))
    }
}

impl lean::CheckedCalls for Presentation<'_> {
    fn block_projection(
        &self,
        tuple: NodeRef,
        index: usize,
        value: &str,
    ) -> Result<Option<String>> {
        let Some(field) = self.struct_field(tuple, index)? else {
            return Ok(None);
        };
        let record = self.convert(self.node_types[tuple.index].as_ref(), value, false)?;
        let projection = format!("({record}).{}", identifier(&field.name)?);
        Ok(Some(self.convert(
            Some(&field.source_type),
            &projection,
            true,
        )?))
    }

    fn call(&self, physical: &str, args: &[String]) -> Result<Option<String>> {
        let Some(signature) = self.interface.helpers.get(physical) else {
            return Ok(None);
        };
        let mut call = self.helper_path(physical)?;
        for ((_, ty), arg) in signature.params.iter().zip(args) {
            write!(call, " ({})", self.convert(Some(ty), arg, false)?)?;
        }
        // Tuple encoding projects individual fields. Bind the call once so
        // every projection reads the same result, even for nested products.
        let result = if matches!(signature.result, SourceType::Tuple { .. }) {
            let encoded = self.convert(Some(&signature.result), "result", true)?;
            format!("(let result := {call}; {encoded})")
        } else {
            self.convert(Some(&signature.result), &call, true)?
        };
        Ok(Some(result))
    }

    fn write_helper(&self, out: &mut String, function: &ir::Fn) -> Result<bool> {
        let Some(signature) = self.interface.helpers.get(&function.name) else {
            return Ok(false);
        };
        let model = Presentation::new(
            self.block,
            self.declarations,
            self.interface,
            self.bx_namespace,
            self.callables,
            Some(function),
        )?;
        let path = self.helper_path(&function.name)?;
        // Lean treats a quoted _root_ component specially in a rooted
        // declaration. Declare this source path directly from the top level.
        let top_level = path.contains(".«_root_».");
        if top_level {
            write!(
                out,
                "end {BLOCK_NAMESPACE}\n\ndef {}",
                path.trim_start_matches("_root_.")
            )?;
        } else {
            write!(out, "def {path}")?;
        }
        for (param, (_, ty)) in function.params.iter().zip(&signature.params) {
            write!(
                out,
                " ({} : {})",
                model.names[param.index],
                model.source_type(ty)?
            )?;
        }
        writeln!(out, " : {} :=", model.source_type(&signature.result)?)?;
        for reference in ir_utils::get_topological_nodes(&function.nodes) {
            let node = function.get_node(reference);
            if matches!(node.payload, NodePayload::Nil | NodePayload::Param) {
                continue;
            }
            ensure!(
                !matches!(node.payload, NodePayload::Assert { .. }),
                "assertion in helper {} is unsupported",
                function.name
            );
            let ty = if let Some(ty) = &model.node_types[reference.index] {
                model.source_type(ty)?
            } else {
                lean_type(&node.ty)?
            };
            let expression = model
                .expression(reference)
                .with_context(|| format!("function {}, node {}", function.name, node.text_id))?;
            writeln!(
                out,
                "  -- {} [id={}]\n  let {} : {ty} := {expression}",
                lean::comment(&ir::node_textual_id(function, reference)),
                node.text_id,
                model.names[reference.index],
            )?;
        }
        let result = function.ret_node_ref.context("helper has no return node")?;
        writeln!(
            out,
            "  {}\n",
            model.typed_operand(result, Some(&signature.result))?
        )?;
        if top_level {
            writeln!(out, "namespace {BLOCK_NAMESPACE}\n")?;
        }
        Ok(true)
    }
}
