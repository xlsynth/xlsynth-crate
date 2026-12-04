// SPDX-License-Identifier: Apache-2.0

//! Independently elaborated fragments of the same typed local-let evaluator.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use serde::Serialize;
use xlsynth_pir::ir::{Fn, NodePayload, NodeRef, Package};
use xlsynth_pir::ir_utils::{external_function_references, operands};

use super::{
    emit_entry, emit_function, export_with_mode, function_name, node_rhs, prepare_entry, qualifier,
    single_module,
};
use crate::local_expr::{LocalRenderer, write_elaboration_limits};
use crate::support::write_file;
use crate::{LeanError, LeanModuleName};

/// Selects the maximum fragment size and whether Lean should generate
/// executable code.
#[derive(Clone, Copy, Debug, Default)]
pub struct LeanFunctionExportOptions {
    pub partition_size: Option<NonZeroUsize>,
    pub proof_only: bool,
}

/// Modules within a group may compile concurrently. Groups are ordered by
/// dependency.
#[derive(Serialize)]
struct BuildGroups {
    schema_version: u32,
    groups: Vec<Vec<String>>,
}

/// Writes the typed evaluator to a Lean project. Partitioned exports
/// additionally write the generated imports and a build-groups.json next to
/// those imports.
pub fn write_ir_function_modules(
    package: &Package,
    top: Option<&str>,
    module: &LeanModuleName,
    root: &Path,
    options: LeanFunctionExportOptions,
) -> Result<(), LeanError> {
    let Some(size) = options.partition_size else {
        export_with_mode(package, top, module, options.proof_only)?.write_to(root)?;
        return Ok(());
    };
    let (functions, entry) = prepare_entry(package, top)?;
    let mut files = Vec::new();
    let mut groups = BuildGroups {
        schema_version: 1,
        groups: vec![],
    };
    if functions.iter().all(|f| {
        f.nodes
            .iter()
            .filter(|n| !matches!(n.payload, NodePayload::Param | NodePayload::Nil))
            .count()
            <= size.get()
    }) {
        let flat = single_module(&functions, entry, module, options.proof_only)?;
        files.push((module.source_path(), flat.source));
        groups.groups.push(vec![module.as_str().to_owned()]);
    } else {
        files.push((
            PathBuf::from("XlsynthLean/IRPartition.lean"),
            include_str!("../../lean/XlsynthLean/IRPartition.lean").to_owned(),
        ));
        groups.groups.push(vec!["XlsynthLean.IRPartition".into()]);
        let mut published = HashMap::<&str, LeanModuleName>::new();
        for (ordinal, f) in functions.iter().enumerate() {
            let deps = external_function_references(f);
            let mut imports: Vec<_> = deps
                .iter()
                .map(|name| &published[name.as_str()])
                .cloned()
                .collect();
            let nodes: Vec<_> = f
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| !matches!(n.payload, NodePayload::Param | NodePayload::Nil))
                .map(|(index, _)| NodeRef { index })
                .collect();
            let mut limits = String::new();
            write_elaboration_limits(&mut limits, [&f.graph]);
            let mut body = String::new();
            if nodes.len() <= size.get() {
                body.push_str(qualifier(options.proof_only));
                emit_function(&mut body, f, &|name| Ok(function_name(name)))?;
            } else {
                let chunks: Vec<_> = nodes.chunks(size.get()).collect();
                let (inputs, live) = live_boundaries(f, &chunks);
                let prefix = format!("part{ordinal}_");
                let mut siblings = Vec::new();
                // Amortize Lean startup for small adjacent fragments while
                // leaving larger bodies parallel.
                for start in (0..chunks.len()).step_by(4) {
                    let part = LeanModuleName::new(format!(
                        "{}.F{ordinal}P{}",
                        module.as_str(),
                        start / 4
                    ))?;
                    let mut declarations = String::new();
                    for i in start..(start + 4).min(chunks.len()) {
                        emit_fragment(
                            &mut declarations,
                            f,
                            &format!("{prefix}{i}"),
                            chunks[i],
                            &inputs[i],
                            &live,
                        )?;
                    }
                    files.push((
                        part.source_path(),
                        module_source(module, &imports, &limits, false, &declarations),
                    ));
                    siblings.push(part);
                }
                groups
                    .groups
                    .push(siblings.iter().map(|m| m.as_str().to_owned()).collect());
                imports.extend(siblings);
                body = stitched_body(f, &prefix, chunks.len(), options.proof_only);
            }
            let name = LeanModuleName::new(format!("{}.F{ordinal}", module.as_str()))?;
            files.push((
                name.source_path(),
                module_source(module, &imports, &limits, nodes.len() > size.get(), &body),
            ));
            groups.groups.push(vec![name.as_str().to_owned()]);
            published.insert(&f.name, name);
        }
        let mut aliases = String::new();
        emit_entry(&mut aliases, entry, options.proof_only)?;
        let mut limits = String::new();
        write_elaboration_limits(&mut limits, [&entry.graph]);
        files.push((
            module.source_path(),
            module_source(
                module,
                &[published[entry.name.as_str()].clone()],
                &limits,
                false,
                &aliases,
            ),
        ));
        groups.groups.push(vec![module.as_str().to_owned()]);
    }
    // Rendering must succeed for all callees before replacing any generated
    // source.
    for (path, source) in files {
        write_file(root, &path, source.as_bytes())?;
    }
    let manifest = module
        .source_path()
        .with_extension("")
        .join("build-groups.json");
    write_file(root, &manifest, &serde_json::to_vec_pretty(&groups)?)
}

/// Find external uses in stable first-use order and mark the results that
/// escape each fragment.
fn live_boundaries(f: &Fn, chunks: &[&[NodeRef]]) -> (Vec<Vec<NodeRef>>, HashSet<NodeRef>) {
    let mut owner = vec![None; f.nodes.len()];
    for (i, chunk) in chunks.iter().enumerate() {
        for r in *chunk {
            owner[r.index] = Some(i);
        }
    }
    // Topological order fixes fragment membership. Keep each external operand
    // once, in first-use order, and export only values live across boundaries.
    let mut live = HashSet::from([f.ret_node_ref.expect("verified return")]);
    let mut inputs = Vec::with_capacity(chunks.len());
    for (i, chunk) in chunks.iter().enumerate() {
        let mut seen = HashSet::new();
        let external: Vec<_> = chunk
            .iter()
            .flat_map(|&r| operands(&f.get_node(r).payload))
            .filter(|r| owner[r.index] != Some(i) && seen.insert(*r))
            .collect();
        live.extend(external.iter().copied());
        inputs.push(external);
    }
    (inputs, live)
}

/// Reconstruct the public function at its original (possibly aggregate)
/// signature.
fn stitched_body(f: &Fn, prefix: &str, count: usize, proof_only: bool) -> String {
    let params: Vec<_> = f.param_nodes().collect();
    let binders: String = params
        .iter()
        .map(|p| {
            format!(
                " (n{} : {})",
                p.text_id,
                LocalRenderer::Function.lean_type(&p.ty)
            )
        })
        .collect();
    let names = params
        .iter()
        .map(|n| format!("n{}", n.text_id))
        .collect::<Vec<_>>()
        .join(", ");
    let result = f.get_node(f.ret_node_ref.expect("verified return"));
    format!(
        "{}def {}{binders} : {} :=\n  xlsynth_stitch {prefix} {} [{names}] n{}",
        qualifier(proof_only),
        function_name(&f.name),
        LocalRenderer::Function.lean_type(&f.ret_ty),
        count,
        result.text_id
    )
}

/// Render a typed continuation fragment. The stitcher reads the elaborated lets
/// and restores them in topological order, preserving sharing and the original
/// normal form.
fn emit_fragment(
    out: &mut String,
    f: &Fn,
    name: &str,
    nodes: &[NodeRef],
    inputs: &[NodeRef],
    live: &HashSet<NodeRef>,
) -> Result<(), LeanError> {
    let renderer = LocalRenderer::Function;
    write!(out, "noncomputable def {name}").unwrap();
    for &r in inputs {
        let n = f.get_node(r);
        write!(out, " (n{} : {})", n.text_id, renderer.lean_type(&n.ty)).unwrap();
    }
    let exports: Vec<_> = nodes
        .iter()
        .filter(|r| live.contains(r))
        .map(|&r| f.get_node(r))
        .collect();
    write!(out, " (yieldValues : ").unwrap();
    for n in &exports {
        write!(out, "{} → ", renderer.lean_type(&n.ty)).unwrap();
    }
    writeln!(out, "Unit) : Unit :=").unwrap();
    for &r in nodes {
        let n = f.get_node(r);
        let rhs = node_rhs(f, r, &|name| Ok(function_name(name)))?;
        writeln!(
            out,
            "  let n{} : {} := {rhs}",
            n.text_id,
            renderer.lean_type(&n.ty)
        )
        .unwrap();
    }
    write!(out, "  yieldValues").unwrap();
    for n in exports {
        write!(out, " n{}", n.text_id).unwrap();
    }
    writeln!(out, "\n").unwrap();
    Ok(())
}

/// Put definitions in their original namespace even when they live in different
/// files.
fn module_source(
    namespace: &LeanModuleName,
    imports: &[LeanModuleName],
    limits: &str,
    stitch: bool,
    body: &str,
) -> String {
    let mut src = String::from("-- SPDX-License-Identifier: Apache-2.0\nimport XlsynthLean.IR\n");
    if stitch {
        writeln!(src, "import XlsynthLean.IRPartition").unwrap();
    }
    for module in imports {
        writeln!(src, "import {}", module.lean_identifier()).unwrap();
    }
    let ns = namespace.lean_identifier();
    writeln!(
        src,
        "\nnamespace {ns}\nset_option linter.unusedVariables false\n"
    )
    .unwrap();
    writeln!(src, "{limits}{body}\nend {ns}").unwrap();
    src
}
