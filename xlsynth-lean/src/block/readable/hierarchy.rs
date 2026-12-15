// SPDX-License-Identifier: Apache-2.0

//! Import each checked child and source declaration under a stable name.
//! The typed wires are conversions of the physical wires. The instance proofs
//! use the checked physical equations and the child's conversion laws.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use anyhow::{Context, Result, ensure};
use xlsynth_pir::ir;

use super::{
    BlockContext, LeanBlockBundle, Presentation, SourceType, TypeDecl, bx_namespace,
    correspondence, identifier, lean, representation,
};
use crate::block::{
    CompiledBx, library_notation,
    project::{RawModels, module_component, module_path, raw_module, typed_module},
    runs,
    source_type_emission::{BOOL_REPRESENTATION, names::declaring_name},
    source_types::split_dslx_name,
};

/// One occurrence of an imported block, with independently projected state.
pub(super) struct Child {
    name: String,
    pub(super) field: String,
    pub(super) module: String,
}

/// Names shared between the executable interface and its local proofs.
pub(super) struct NamedModel {
    pub(super) typed: String,
    pub(super) raw: String,
    pub(super) children: Vec<Child>,
}

impl NamedModel {
    fn new(graph: &ir::Block, names: &BTreeMap<String, String>) -> Result<Self> {
        let name = &names[&graph.name];
        let children = graph
            .instantiations
            .iter()
            .zip(lean::instance_fields(graph)?)
            .map(|(child, field)| {
                Ok(Child {
                    name: identifier(&child.name)?,
                    field,
                    module: typed_module(&names[&child.block]),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            typed: typed_module(name),
            raw: raw_module(name),
            children,
        })
    }
}

/// Collect just the nominal dependencies of a declaration. A parent using
/// additional types must not change the source or imports of a shared child.
fn references<'a>(ty: &'a SourceType, names: &mut BTreeSet<&'a str>) {
    match ty {
        SourceType::Bool | SourceType::Bits { .. } => { /* Primitive types need no import. */ }
        SourceType::Array { element, .. } => references(element, names),
        SourceType::Tuple { members } => {
            for member in members {
                references(member, names);
            }
        }
        SourceType::Enum { name } | SourceType::Struct { name } | SourceType::Alias { name } => {
            names.insert(name);
        }
    }
}

fn type_module(bx: &str, key: &str) -> String {
    let (owner, local) = declaring_name(bx, key);
    format!(
        "XlsTypes.{}.{}",
        module_component(owner),
        module_component(local)
    )
}

fn push(bundle: &mut LeanBlockBundle, module: &str, mut source: String) {
    library_notation::add_to_module(&mut source);
    bundle.files.push((module_path(module), source));
}

impl Presentation<'_> {
    /// Emit one independently reusable source declaration, its codec and
    /// both round-trip theorems together.
    fn type_source(&self, declaration: &TypeDecl) -> Result<String> {
        let mut dependencies = BTreeSet::new();
        match declaration {
            TypeDecl::Enum { .. } => { /* Enum cases have no nominal dependencies. */ }
            TypeDecl::Struct { fields, .. } => {
                for field in fields {
                    references(&field.source_type, &mut dependencies);
                }
            }
            TypeDecl::Alias { target, .. } => references(target, &mut dependencies),
        }
        let imports: BTreeSet<_> = dependencies
            .into_iter()
            .map(|dep| type_module(self.types.bx_namespace, dep))
            .collect();
        let mut out = String::from("import XlsTypes\n");
        for import in imports {
            writeln!(out, "import {import}")?;
        }
        let language = if split_dslx_name(declaration.name()).is_some() {
            "DSLX"
        } else {
            "BX"
        };
        writeln!(out, "\n-- {language} declaration\n")?;
        self.types
            .write_types(&mut out, std::slice::from_ref(declaration))?;
        Ok(out)
    }
}

/// Extend the physical dependency closure with its checked BX interfaces.
pub(in crate::block) fn emit_project(
    compiled: &CompiledBx,
    models: RawModels<'_>,
) -> Result<LeanBlockBundle> {
    let RawModels {
        mut bundle,
        names,
        blocks,
    } = models;
    push(
        &mut bundle,
        "XlsTypes",
        format!("import Std\n\nnamespace XlsCodec\n\n{BOOL_REPRESENTATION}end XlsCodec\n"),
    );
    let mut emitted = BTreeMap::new();
    for graph in blocks {
        let block = BlockContext::with_helpers(compiled.package(), graph, Vec::new())?;
        let (declarations, interface) = compiled
            .project_interface(&block)
            .with_context(|| format!("checking BX model {}", graph.name))?;
        let bx = bx_namespace(&interface.bx_module);
        let model = NamedModel::new(graph, &names)?;
        let presentation = Presentation::new(&block, &declarations, &interface, &bx, Some(&model))?;
        let mut imports = BTreeSet::from([model.raw.clone(), "XlsTypes".to_owned()]);
        imports.extend(model.children.iter().map(|child| child.module.clone()));
        for declaration in &declarations {
            let path = type_module(&bx, declaration.name());
            if let Some(previous) = emitted.get(&path) {
                ensure!(
                    declaration == previous,
                    "conflicting checked declarations at {path}"
                );
            } else {
                push(&mut bundle, &path, presentation.type_source(declaration)?);
                emitted.insert(path.clone(), declaration.clone());
            }
            imports.insert(path);
        }
        let mut out = String::new();
        for import in imports {
            writeln!(out, "import {import}")?;
        }
        out.push('\n');
        presentation.write_executable(&mut out)?;
        out.push_str(&representation(&model.typed, &model.raw));
        out.push_str(&correspondence(&model.typed, &model.raw));
        for child in &model.children {
            write_instance(&mut out, &model, child)?;
        }
        push(&mut bundle, &model.typed, out);
    }
    Ok(bundle)
}

/// Identify the actual typed wires with the imported child's observations,
/// without unfolding either circuit or evaluating a second copy of the child.
fn write_instance(out: &mut String, model: &NamedModel, child: &Child) -> Result<()> {
    let typed = &model.typed;
    let raw = format!("_root_.{}", model.raw);
    let instance = format!("Instances.{}", child.name);
    let wires = format!("{raw}.{instance}");
    let field = &child.field;
    let child = format!("_root_.{}", child.module);
    write!(
        out,
        r#"
namespace {typed}
namespace {instance}

theorem encoded_state (q : State) :
    (encodeState q).{field} = {child}.encodeState q.{field} := rfl
theorem decoded_state (q : {raw}.State) :
    (decodeState q).{field} = {child}.decodeState q.{field} := rfl
theorem encoded_checks (a : Assertions) :
    (encodeAssertions a).{field} = {child}.encodeAssertions a.{field} := rfl
theorem decoded_checks (a : {raw}.Assertions) :
    (decodeAssertions a).{field} = {child}.decodeAssertions a.{field} := rfl

def input (q : State) (x : Input) : {child}.Input :=
  {child}.decodeInput ({wires}.input (encodeState q) (encodeInput x))
def output (q : State) (x : Input) : {child}.Output :=
  {child}.decodeOutput ({wires}.output (encodeState q) (encodeInput x))

theorem encoded_input (q : State) (x : Input) :
    {child}.encodeInput (input q x) = {wires}.input (encodeState q) (encodeInput x) := by
  simp only [input, {child}.encode_decode_input]
theorem decoded_input (q : {raw}.State) (x : {raw}.Input) :
    {child}.decodeInput ({wires}.input q x) = input (decodeState q) (decodeInput x) := by
  simp only [input, encode_decode_state, encode_decode_input]
theorem encoded_output (q : State) (x : Input) :
    {child}.encodeOutput (output q x) = {wires}.output (encodeState q) (encodeInput x) := by
  simp only [output, {child}.encode_decode_output]
theorem decoded_output (q : {raw}.State) (x : {raw}.Input) :
    {child}.decodeOutput ({wires}.output q x) = output (decodeState q) (decodeInput x) := by
  simp only [output, encode_decode_state, encode_decode_input]

theorem output_eq (q : State) (x : Input) :
    output q x = {child}.observe q.{field} (input q x) := by
  simp only [output, {wires}.output_eq, {child}.decoded_observe,
    encoded_state, {child}.decode_encode_state, input]

theorem step_eq (q : State) (x : Input) :
    (step q x).{field} = {child}.step q.{field} (input q x) := by
  calc
    _ = {child}.decodeState (({raw}.step (encodeState q) (encodeInput x)).{field}) := by
      rw [← encoded_step, encoded_state, {child}.decode_encode_state]
    _ = _ := by
      simp only [{wires}.step_eq, {child}.decoded_step,
        encoded_state, {child}.decode_encode_state, input]

theorem assertions_eq (q : State) (x : Input) :
    (assertions q x).{field} = {child}.assertions q.{field} (input q x) := by
  calc
    _ = {child}.decodeAssertions (({raw}.assertions (encodeState q) (encodeInput x)).{field}) := by
      simp only [← encoded_assertions, encoded_checks, {child}.decodeAssertions, {child}.encodeAssertions]
    _ = _ := by
      simp only [{wires}.assertions_eq, {child}.decoded_assertions,
        encoded_state, {child}.decode_encode_state, input]

"#
    )?;
    runs::write_instance_run(out, &child, field);
    writeln!(out, "end {instance}\nend {typed}")?;
    Ok(())
}
