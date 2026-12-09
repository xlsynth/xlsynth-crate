// SPDX-License-Identifier: Apache-2.0

//! Keep BX declarations paired with the package produced by lowering them.
//!
//! The written annotations distinguish aliases that share a physical layout.
//! The checked BX module supplies concrete dimensions, and the linked graph
//! fixes the port order and the equations used for both Lean models.

use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};
use xlsynth_bx::{
    CheckedModule, ImportOptions, LinkedStructs, LinkedTypes, ResetBehavior,
    ast::{Module, Stmt, StructArgument, StructDef, Type},
    check::CheckedStmtKind,
};
use xlsynth_pir::ir;

use super::source_types::{
    EnumMember, SourceType, StatefulInterface, StructField, TypeDecl, TypeUse, resolve_aliases,
    source_shape, split_dslx_name,
};
use super::{BlockContext, LeanBlockBundle, project, readable, select_block};

/// A checked BX module and its linked block IR, from the same compilation.
///
/// Retains the written BX annotations and checked DSLX imports so readable
/// emission can recover names without reopening the source files.
pub struct CompiledBx {
    checked: CheckedModule,
    block_symbols: xlsynth_bx::BlockSymbols,
    module_name: String,
    imported_modules: BTreeSet<String>,
    imported_structs: LinkedStructs,
    source: Module,
    pub(super) package: ir::Package,
    dslx: Option<super::helper_types::DslxLink>,
    imports: Vec<super::helper_types::DslxLink>,
}

/// Check BX source with its import paths and lower it into the supplied IR
/// package.
///
/// The package may already contain functions or blocks used by BX externs.
///
/// `module_name` selects the Lean namespace for root BX declarations. For
/// example, passing `"design"` puts `Packet` at `XLS.design.Packet`, even
/// when the supplied IR package has a different name.
pub fn compile_bx(
    module_name: &str,
    source: &str,
    package: ir::Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
) -> Result<CompiledBx> {
    let xlsynth_bx::CompiledModule {
        checked,
        block_symbols,
        source,
        package,
        imports,
        imported_structs,
        imported_modules,
        ..
    } = xlsynth_bx::compile_with_source(source, package, reset, options)
        .map_err(anyhow::Error::msg)?;
    Ok(CompiledBx {
        checked,
        block_symbols,
        module_name: module_name.to_owned(),
        imported_modules,
        imported_structs,
        source,
        package,
        dslx: None,
        imports: imports
            .into_iter()
            .map(super::helper_types::DslxLink::from_import)
            .collect(),
    })
}

/// Link the IR produced from this checked DSLX module and retain its source
/// types for calls from the BX block.
///
/// `module_name` names the BX source. The checked DSLX module supplies its own
/// logical name. When the two inputs independently import the same DSLX
/// subject, [`CompiledBx::emit_readable`] reports the overlapping subject.
pub fn compile_bx_with_dslx(
    module_name: &str,
    source: &str,
    module: xlsynth::dslx::TypecheckedModule,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
) -> Result<CompiledBx> {
    let (package, link) = super::helper_types::DslxLink::compile(module)?;
    let compiled = compile_bx(module_name, source, package, reset, options)?;
    Ok(CompiledBx {
        dslx: Some(link),
        ..compiled
    })
}

fn independent_import(owner: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "DSLX module '{owner}' was checked independently by the supplied DSLX module and BX imports; use one source for '{owner}' (remove the redundant BX use and call the supplied helper via extern, or omit the separate DSLX input)"
    )
}

/// A written annotation and the struct application that binds its type
/// parameters.
#[derive(Clone, Copy)]
struct WrittenType<'a> {
    ty: &'a Type,
    scope: Option<&'a WrittenFields<'a>>,
}

impl<'a> WrittenType<'a> {
    fn new(ty: &'a Type) -> Self {
        Self { ty, scope: None }
    }
}

struct WrittenFields<'a> {
    definition: &'a StructDef,
    application: WrittenType<'a>,
}

impl<'a> WrittenFields<'a> {
    fn field(&self, index: usize) -> WrittenType<'_> {
        WrittenType {
            ty: &self.definition.fields[index].ty,
            scope: Some(self),
        }
    }

    /// A field's T refers to the argument as written in the caller's scope.
    fn argument(&self, name: &str) -> Option<WrittenType<'a>> {
        let i = self.definition.type_params.iter().position(|p| p == name)?;
        let ty = match self.application.ty {
            Type::TypeApplied { args, .. } => args.get(i)?,
            Type::MixedApplied { args, .. } => args
                .iter()
                .filter_map(|a| match a {
                    StructArgument::Type(ty) => Some(ty),
                    StructArgument::Value(_) => None,
                })
                .nth(i)?,
            _ => return None,
        };
        Some(WrittenType {
            ty,
            ..self.application
        })
    }
}

/// Pair the written annotation at each use with its concrete checked type.
/// The same lookup and specialization rules apply before and after lowering.
pub(super) struct BxTypes<'a> {
    pub(super) checked: &'a CheckedModule,
    pub(super) source: &'a Module,
    pub(super) imports: Option<&'a LinkedTypes>,
    pub(super) type_use: TypeUse,
}

impl BxTypes<'_> {
    pub(super) fn collect(
        &self,
        checked: &Type,
        written: Option<&Type>,
        declarations: &mut Vec<TypeDecl>,
    ) -> Result<SourceType> {
        bx_type(
            checked,
            written.map(WrittenType::new),
            self,
            declarations,
            false,
        )
    }

    /// Follow transparent BX aliases back to the spelling used at their
    /// declaration. Distinct DSLX aliases can share one checked BX layout.
    fn written_type<'a>(&'a self, mut written: WrittenType<'a>) -> WrittenType<'a> {
        while let Type::Named(name) = written.ty {
            if let Some(argument) = written.scope.and_then(|scope| scope.argument(name)) {
                written = argument;
            } else if self.type_use == TypeUse::Readable
                && let Some(alias) = self.source.type_aliases.iter().find(|a| a.name == *name)
            {
                written = WrittenType::new(&alias.ty);
            } else {
                break;
            }
        }
        written
    }
}

impl CompiledBx {
    /// Borrow the warnings from checking the BX source that produced this
    /// package.
    ///
    /// Callers that treat warnings as errors can inspect them before emitting
    /// or writing the model.
    pub fn warnings(&self) -> &[xlsynth_bx::BxWarning] {
        self.checked.warnings()
    }

    /// The exact lowered package used for both raw and readable equations.
    pub fn package(&self) -> &ir::Package {
        &self.package
    }

    /// Select a block by its exact IR name in [`Self::package`] and emit
    /// readable Lean. With `None`, select the package's top or sole block.
    ///
    /// The selected block and its reachable source types and functions keep
    /// their declaring modules. Emission rejects competing declarations at
    /// the same Lean path and independently checked copies of a DSLX
    /// module. Multiple BX imports from a shared checked graph may refer to
    /// the same declaration.
    ///
    /// This interface emits five files for one leaf. To import individual
    /// models for connected blocks, use [`Self::emit_readable_project`].
    pub fn emit_readable(&self, block_name: Option<&str>) -> Result<LeanBlockBundle> {
        let graph = select_block(&self.package, block_name)?;
        ensure!(
            graph.instantiations.is_empty(),
            "block instances require a Lean project; use emit_readable_project or --project-dir"
        );
        let mut block = BlockContext::new(&self.package, graph)?;
        let (mut declarations, mut interface) = self.readable_interface(&block, false)?;
        let (bx_imports, mut external) = self.check_imports(&declarations)?;
        if let Some(link) = &self.dslx {
            link.add_signatures(&block, &mut declarations, &mut interface, |owner| {
                if bx_imports.contains(owner) {
                    return Err(independent_import(owner));
                }
                external.insert(owner.to_owned());
                Ok(())
            })?;
        }
        for link in &self.imports {
            link.add_signatures(&block, &mut declarations, &mut interface, |owner| {
                if external.contains(owner) {
                    return Err(independent_import(owner));
                }
                Ok(())
            })?;
        }
        super::helper_types::qualify_ambiguous_helpers(&mut interface.helpers);
        self.check_declarations(&declarations, &interface)?;
        // Imports can link the same specialization under several IR symbols.
        // Emit its first body in dependency order; every symbol still has
        // its checked signature and resolves to that same source definition.
        let mut definitions = BTreeSet::new();
        block.helpers.retain(|function| {
            interface
                .helpers
                .get(&function.name)
                .is_none_or(|signature| definitions.insert(&signature.source_name))
        });
        readable::emit(&block, &declarations, &interface)
    }

    /// Exclude independently checked copies of a DSLX source, including
    /// imports reached through a named interface field.
    fn check_imports(
        &self,
        declarations: &[TypeDecl],
    ) -> Result<(BTreeSet<String>, BTreeSet<String>)> {
        let mut external = BTreeSet::new();
        let mut bx_imports = BTreeSet::new();
        if let Some(link) = &self.dslx {
            bx_imports.clone_from(&self.imported_modules);
            bx_imports.extend(declarations.iter().filter_map(|decl| {
                split_dslx_name(decl.name()).map(|(owner, _)| owner.to_owned())
            }));
            link.module.collect_import_subjects(&mut external);
            external.insert(link.module.get_module().get_name());
            if let Some(owner) = bx_imports.intersection(&external).next() {
                return Err(independent_import(owner));
            }
        }
        Ok((bx_imports, external))
    }

    /// Restrict a project to checked interface declarations. Internal helper
    /// calls remain physical and do not introduce source declarations.
    pub(super) fn project_interface(
        &self,
        block: &BlockContext<'_>,
    ) -> Result<(Vec<TypeDecl>, StatefulInterface)> {
        let (mut declarations, mut interface) = self.readable_interface(block, true)?;
        // The concrete symbol's numeric suffix depends on which parent was
        // compiled first. Retain the owner and template as source identity.
        let template = self
            .checked
            .blocks()
            .iter()
            .find(|b| b.name == interface.block_name)
            .context("missing checked block specialization")?;
        interface.block_name.clone_from(&template.source_name);
        self.check_imports(&declarations)?;
        self.name_shared_types(&mut declarations, &mut interface)?;
        self.check_declarations(&declarations, &interface)?;
        Ok((declarations, interface))
    }

    /// Resolve fields, aliases and physical shapes using the checked keys
    /// first. Only then switch declarations and references to shared names.
    fn name_shared_types(
        &self,
        declarations: &mut [TypeDecl],
        interface: &mut StatefulInterface,
    ) -> Result<()> {
        let mut names = BTreeMap::new();
        for decl in declarations.iter_mut() {
            if let TypeDecl::Struct { name, .. } = decl
                && let Some(shared) = self
                    .imported_structs
                    .bx_specialization_name(name, &self.module_name)
                    .map_err(anyhow::Error::msg)?
                && shared != *name
            {
                names.insert(std::mem::replace(name, shared.clone()), shared);
            }
        }
        if !names.is_empty() {
            interface.visit_nominal_types(declarations, |ty| {
                if let SourceType::Struct { name } = ty
                    && let Some(shared) = names.get(name)
                {
                    name.clone_from(shared);
                }
            });
        }
        Ok(())
    }

    fn check_declarations(
        &self,
        declarations: &[TypeDecl],
        interface: &StatefulInterface,
    ) -> Result<()> {
        // Root and library BX keys are distinct from qualified DSLX keys,
        // but both languages can declare the same name in the same Lean
        // namespace.
        let mut bx_names = BTreeSet::new();
        for (owner, local) in declarations
            .iter()
            .map(TypeDecl::name)
            .chain([interface.block_name.as_str()])
            .filter(|name| split_dslx_name(name).is_none())
            .map(|name| xlsynth_bx::library_item(name).unwrap_or((&self.module_name, name)))
        {
            ensure!(
                bx_names.insert((owner, local)),
                "duplicate BX source declaration '{owner}::{local}' in the root and an imported library"
            );
        }
        for (owner, local) in declarations
            .iter()
            .map(TypeDecl::name)
            .filter_map(split_dslx_name)
            .chain(
                interface
                    .helpers
                    .values()
                    .map(|helper| (helper.source_name.0.as_str(), helper.source_name.1.as_str())),
            )
        {
            ensure!(
                !bx_names.contains(&(owner, local)),
                "duplicate source declaration '{owner}::{local}' in BX '{owner}.bx' and DSLX '{owner}.x'; rename one declaration"
            );
        }
        Ok(())
    }

    /// Emit importable physical and typed models for a checked block and all
    /// its concrete descendants, including when the selected block is a leaf.
    ///
    /// The selected name is an IR symbol, as in [`Self::emit_readable`].
    /// Model names use the local BX specialization so a library block can
    /// also be compiled on its own. Conflicting names or missing checked
    /// child declarations are errors. Internal calls use physical helpers.
    pub fn emit_readable_project(&self, block_name: Option<&str>) -> Result<LeanBlockBundle> {
        self.emit_readable_project_as(block_name, &BTreeMap::new())
    }

    /// Override the shared name of selected linked IR symbols. For example,
    /// two compilations can choose different local suffixes for the same
    /// generic specialization. Both can be mapped to `Delay8`. Sharing
    /// still requires equal physical and typed declarations and dependencies.
    pub fn emit_readable_project_as(
        &self,
        block_name: Option<&str>,
        shared_names: &BTreeMap<String, String>,
    ) -> Result<LeanBlockBundle> {
        let graph = select_block(&self.package, block_name)?;
        let mut names: BTreeMap<_, _> = self
            .checked
            .blocks()
            .iter()
            .map(|block| {
                let local = xlsynth_bx::library_item(&block.name)
                    .map_or(block.name.as_str(), |(_, local)| local);
                (
                    self.block_symbols.ir_name(&block.name).to_owned(),
                    local.to_owned(),
                )
            })
            .collect();
        names.extend(shared_names.clone());
        let models = project::emit_raw_models(&self.package, graph, &names)?;
        models.check_names(shared_names, graph)?;
        readable::emit_project(self, models)
    }

    /// Match written BX types to checked ports and registers in physical
    /// declaration order.
    ///
    /// Port names distinguish equal-width fields whose order affects the Lean
    /// result.
    fn readable_interface(
        &self,
        block: &BlockContext<'_>,
        shared: bool,
    ) -> Result<(Vec<TypeDecl>, StatefulInterface)> {
        let graph = &block.graph;
        let checked = self
            .checked
            .blocks()
            .iter()
            .find(|block| self.block_symbols.ir_name(&block.name) == graph.name)
            .with_context(|| format!("block {} has no checked BX declaration", graph.name))?;
        let source = self
            .source
            .blocks
            .iter()
            .find(|block| block.name == checked.source_name)
            .with_context(|| format!("block {} has no checked BX declaration", graph.name))?;
        ensure!(
            source.clock.as_deref() == graph.clock_port_name(),
            "BX clock differs from block {}",
            graph.name
        );
        let reset = graph.reset.as_ref().map(|r| graph.port_name(r.port));
        ensure!(
            source
                .reset
                .as_deref()
                .is_none_or(|declared| Some(declared) == reset),
            "BX reset differs from block {}",
            graph.name
        );

        let mut declarations = Vec::new();
        let check = |kind: &str,
                     expected: Vec<(String, SourceType)>,
                     physical: Vec<(&str, &ir::Type)>,
                     declarations: &[TypeDecl]|
         -> Result<Vec<(String, SourceType)>> {
            ensure!(
                expected.len() == physical.len(),
                "BX {kind} count differs from block {}",
                graph.name
            );
            expected
                .into_iter()
                .zip(physical)
                .map(|((name, ty), (actual, shape))| {
                    ensure!(name == actual, "expected BX {kind} {name}, found {actual}");
                    ensure!(
                        &source_shape(&ty, declarations)? == shape,
                        "BX {kind} {name} has type {ty:?} but block has {shape}"
                    );
                    Ok((name, ty))
                })
                .collect()
        };
        let ports = |port| (graph.port_name(port), graph.port_type(port));
        let types = BxTypes {
            checked: &self.checked,
            source: &self.source,
            imports: Some(&self.imported_structs),
            type_use: TypeUse::Readable,
        };
        let read_type = |kind: &str,
                         name: &str,
                         ty: &Type,
                         written: Option<WrittenType<'_>>,
                         decls: &mut Vec<TypeDecl>| {
            Ok((
                name.to_owned(),
                bx_type(ty, written, &types, decls, shared)
                    .with_context(|| format!("BX {kind} {name}"))?,
            ))
        };
        let inputs = check(
            "input",
            reset
                .into_iter()
                .map(|name| (name, &Type::Bool, &Type::Bool))
                .chain(
                    checked
                        .params
                        .iter()
                        .zip(&source.params)
                        .map(|(p, w)| (p.name.as_str(), &p.ty, &w.ty)),
                )
                .map(|(name, ty, written)| {
                    read_type(
                        "input",
                        name,
                        ty,
                        Some(WrittenType::new(written)),
                        &mut declarations,
                    )
                })
                .collect::<Result<_>>()?,
            graph.input_ports().map(ports).collect(),
            &declarations,
        )?
        .into_iter()
        .collect();
        let written_registers: BTreeMap<_, _> = source
            .statements
            .iter()
            .filter_map(|s| match s {
                Stmt::Reg { name, ty, .. } => Some((name, ty)),
                _ => None,
            })
            .collect();
        let checked_registers = checked.statements.iter().filter_map(|s| match &s.kind {
            CheckedStmtKind::Reg {
                name, ir_name, ty, ..
            } => Some((name, ir_name.as_deref().unwrap_or(name), ty)),
            _ => None,
        });
        let registers = check(
            "register",
            checked_registers
                .clone()
                .map(|(name, ir_name, ty)| {
                    read_type(
                        "register",
                        ir_name,
                        ty,
                        written_registers.get(name).map(|ty| WrittenType::new(ty)),
                        &mut declarations,
                    )
                })
                .collect::<Result<_>>()?,
            graph
                .registers
                .iter()
                .map(|r| (r.name.as_str(), &r.ty))
                .collect(),
            &declarations,
        )?
        .into_iter()
        .zip(checked_registers)
        .map(|((ir_name, source_type), (name, _, _))| {
            (
                ir_name,
                StructField {
                    name: name.clone(),
                    source_type,
                },
            )
        })
        .collect();
        let written_result = types.written_type(WrittenType::new(&source.result));
        let outputs = if let Some(ty) = types.import_type(
            Some(written_result.ty),
            &checked.result,
            &mut declarations,
            shared,
        )? {
            let SourceType::Struct { name } = resolve_aliases(&ty, &declarations)? else {
                bail!("expected imported BX result struct {}", source.result);
            };
            let fields = declarations
                .iter()
                .find_map(|d| match d {
                    TypeDecl::Struct { name: n, fields } if *n == name => Some(fields),
                    _ => None,
                })
                .with_context(|| format!("missing imported BX result struct {name}"))?;
            fields
                .iter()
                .map(|f| (f.name.clone(), f.source_type.clone()))
                .collect()
        } else {
            let fields = types.written_fields(written_result);
            checked
                .output_ports
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let written = match (written_result.ty, &fields) {
                        (Type::Tuple(items), _) => WrittenType::new(&items[i]),
                        (_, Some(fields)) => fields.field(i),
                        _ => written_result,
                    };
                    read_type("output", &p.name, &p.ty, Some(written), &mut declarations)
                })
                .collect::<Result<_>>()?
        };
        let outputs = check(
            "output",
            outputs,
            graph.output_ports().map(ports).collect(),
            &declarations,
        )?
        .into_iter()
        .map(|(_, ty)| ty)
        .collect();
        Ok((
            declarations,
            StatefulInterface {
                bx_module: self.module_name.clone(),
                block_name: checked.name.clone(),
                inputs,
                registers,
                outputs,
                helpers: Default::default(),
            },
        ))
    }
}

impl BxTypes<'_> {
    /// Use the written annotation where available. A specialization can
    /// instead bind a parameter to a checked native struct. Resolve it
    /// before splitting a struct result into its individual output ports.
    fn import_type(
        &self,
        written: Option<&Type>,
        ty: &Type,
        declarations: &mut Vec<TypeDecl>,
        shared: bool,
    ) -> Result<Option<SourceType>> {
        let Some(imports) = self.imports else {
            return Ok(None);
        };
        if let Some(import) = written.and_then(|w| imports.get(w, ty)) {
            return super::helper_types::imported_type(import, self.type_use, declarations)
                .map(Some);
        }
        if shared && let Some(import) = imports.instance_witness(ty) {
            return super::helper_types::imported_instance(import, declarations).map(Some);
        }
        Ok(None)
    }

    /// Find a BX struct's written fields in declaration order, including for
    /// templates.
    fn written_fields<'a>(&'a self, application: WrittenType<'a>) -> Option<WrittenFields<'a>> {
        let name = match application.ty {
            Type::Named(name)
            | Type::Applied { name, .. }
            | Type::ParametricStruct { name, .. }
            | Type::MixedApplied { name, .. }
            | Type::TypeApplied { name, .. } => name,
            _ => return None,
        };
        self.source
            .structs
            .iter()
            .find(|s| s.name == *name)
            .map(|definition| WrittenFields {
                definition,
                application,
            })
    }
}

/// The checked type supplies concrete dimensions and specialized BX layouts.
///
/// Follow the written annotation alongside it to retain the DSLX declaration
/// at each imported field, tuple member, or array element.
fn bx_type(
    ty: &Type,
    written: Option<WrittenType<'_>>,
    module: &BxTypes<'_>,
    declarations: &mut Vec<TypeDecl>,
    shared: bool,
) -> Result<SourceType> {
    // A checked field may bear an alias chosen from the current import
    // graph. In a shared model only an actual annotation selects an alias.
    let written = written
        .or_else(|| (!shared).then(|| WrittenType::new(ty)))
        .map(|w| module.written_type(w));
    if let Some(ty) = module.import_type(written.map(|w| w.ty), ty, declarations, shared)? {
        return Ok(ty);
    }
    if module.type_use == TypeUse::Contract
        && let Some(Type::Named(name)) = written.map(|w| w.ty)
        && let Some(alias) = module.source.type_aliases.iter().find(|a| a.name == *name)
    {
        if !declarations.iter().any(|decl| decl.name() == name) {
            let target = bx_type(
                ty,
                Some(WrittenType::new(&alias.ty)),
                module,
                declarations,
                shared,
            )?;
            declarations.push(TypeDecl::Alias {
                name: name.clone(),
                target,
            });
        }
        return Ok(SourceType::Alias { name: name.clone() });
    }
    Ok(match ty {
        Type::Bits { width, .. } if module.type_use == TypeUse::Contract => {
            SourceType::Bits { width: *width }
        }
        Type::Enum { name, width, .. } if module.type_use == TypeUse::Contract => {
            if !declarations.iter().any(|decl| decl.name() == name) {
                let decl = module
                    .checked
                    .enums()
                    .get(name)
                    .with_context(|| format!("missing checked enum '{name}'"))?;
                let members = decl
                    .members
                    .iter()
                    .map(|(member, bits)| EnumMember {
                        name: member.clone(),
                        value: bits.clone(),
                    })
                    .collect();
                declarations.push(TypeDecl::Enum {
                    name: name.clone(),
                    width: *width,
                    members,
                });
            }
            SourceType::Enum { name: name.clone() }
        }
        Type::Bool
        | Type::Bits {
            signed: false,
            width: 1,
        } => SourceType::Bool,
        Type::Bits {
            signed: false,
            width,
        } => SourceType::Bits { width: *width },
        Type::Bits { signed: true, .. } => {
            bail!("signed BX type {ty} is unsupported by readable Lean")
        }
        Type::Enum { .. } => bail!("BX numeric enum {ty} is unsupported by readable Lean"),
        Type::Applied { .. } => bail!("BX type application {ty} is unsupported by readable Lean"),
        Type::Tuple(items) => SourceType::Tuple {
            members: items
                .iter()
                .enumerate()
                .map(|(i, item)| {
                    let annotation = written.and_then(|w| match w.ty {
                        Type::Tuple(items) => Some(WrittenType { ty: &items[i], ..w }),
                        _ => None,
                    });
                    bx_type(item, annotation, module, declarations, shared)
                })
                .collect::<Result<_>>()?,
        },
        Type::ParametricBits { .. }
        | Type::ParametricArray { .. }
        | Type::ParametricStruct { .. }
        | Type::MixedApplied { .. }
        | Type::TypeApplied { .. } => bail!("BX type {ty} is unsupported by readable Lean"),
        Type::Array { element, size } => {
            let annotation = written.and_then(|w| match w.ty {
                Type::Array { element, .. } | Type::ParametricArray { element, .. } => {
                    Some(WrittenType { ty: element, ..w })
                }
                _ => None,
            });
            SourceType::Array {
                element: Box::new(bx_type(element, annotation, module, declarations, shared)?),
                size: *size,
            }
        }
        Type::Named(key) => {
            let existing = declarations.iter().position(|d| d.name() == key);
            let written_fields = written.and_then(|w| module.written_fields(w));
            // A shared specialization can be reached with several spellings
            // of its type arguments. Visit each to collect all the DSLX
            // aliases.
            if existing.is_none()
                || written_fields
                    .as_ref()
                    .is_some_and(|f| !f.definition.type_params.is_empty())
            {
                let def = module
                    .checked
                    .structs()
                    .iter()
                    .find(|s| s.name == *key)
                    .with_context(|| format!("unknown BX struct {key}"))?;
                let mut fields: Vec<StructField> = def
                    .fields
                    .iter()
                    .enumerate()
                    .map(|(i, field)| {
                        Ok(StructField {
                            name: field.name.clone(),
                            source_type: bx_type(
                                &field.ty,
                                written_fields.as_ref().map(|fields| fields.field(i)),
                                module,
                                declarations,
                                shared,
                            )
                            .with_context(|| format!("field {key}.{}", field.name))?,
                        })
                    })
                    .collect::<Result<_>>()?;
                // Independent callers can supply different transparent aliases
                // for one specialization. Keep the alias declarations, but
                // give the common record the checked target field types.
                if shared && key.contains('<') {
                    for field in &mut fields {
                        field.source_type = resolve_aliases(&field.source_type, declarations)?;
                    }
                }
                if let Some(index) = existing {
                    let TypeDecl::Struct {
                        fields: previous, ..
                    } = &declarations[index]
                    else {
                        bail!("expected BX struct {key}");
                    };
                    for (field, prior) in fields.iter_mut().zip(previous) {
                        reconcile_spelling(
                            &mut field.source_type,
                            &prior.source_type,
                            declarations,
                        )?;
                    }
                    declarations[index] = TypeDecl::Struct {
                        name: key.clone(),
                        fields,
                    };
                } else {
                    declarations.push(TypeDecl::Struct {
                        name: key.clone(),
                        fields,
                    });
                }
            }
            SourceType::Struct { name: key.clone() }
        }
    })
}

/// One checked BX struct has one Lean declaration. Keep aliases where its
/// callers agree and use their common target wherever the spellings differ.
fn reconcile_spelling(
    ty: &mut SourceType,
    prior: &SourceType,
    declarations: &[TypeDecl],
) -> Result<()> {
    if ty == prior {
        return Ok(());
    }
    match (ty, prior) {
        (SourceType::Tuple { members }, SourceType::Tuple { members: previous }) => {
            for (member, old) in members.iter_mut().zip(previous) {
                reconcile_spelling(member, old, declarations)?;
            }
        }
        (SourceType::Array { element, .. }, SourceType::Array { element: old, .. }) => {
            reconcile_spelling(element, old, declarations)?
        }
        (current, old) => {
            let target = resolve_aliases(current, declarations)?;
            ensure!(
                target == resolve_aliases(old, declarations)?,
                "inconsistent types for a shared BX field: {current:?} and {old:?}"
            );
            *current = target;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Verifies: Lean resolves BX aliases, constant widths and nested instances.
    // Catches: Taking port or register types from unresolved annotations.
    #[test]
    fn readable_interface_uses_concrete_bx_types() -> Result<()> {
        let compiled = compile_bx(
            "example",
            r#"
type Byte = u8;
const WIDTH = u32:8;
struct Packet<N: u32> { data: uN[N] }
struct Wrap<T> { item: T }
struct Tagged<T, N: u32> { items: T[N] }
block scalar(clk, x: Byte) -> Byte { x }
block sized(clk, x: uN[WIDTH]) -> uN[WIDTH] { x }
block packet(clk, x: Packet<8>) -> Packet<8> { x }
block tagged(clk, x: Tagged<Byte, 2>) -> Tagged<Byte, 2> { x }
block nested(clk, x: Wrap<Byte>) -> (Byte, Wrap<Byte>) {
    reg stored: Wrap<Byte>;
    stored := x;
    (x.item, stored)
}
"#,
            xlsynth_bx::empty_package("example"),
            Default::default(),
            &Default::default(),
        )?;
        for block in ["scalar", "sized", "packet", "tagged", "nested"] {
            compiled.emit_readable(Some(block)).with_context(|| block)?;
        }
        Ok(())
    }

    // Verifies: Nested arrays and output ports retain each written DSLX alias.
    // Catches: collapsing two aliases because their checked BX layouts match.
    #[test]
    fn checked_bx_layout_preserves_each_written_dslx_alias() -> Result<()> {
        let dir = tempfile::tempdir()?;
        std::fs::write(
            dir.path().join("ops.x"),
            "pub struct Packet { data: u8 } pub type First = Packet; pub type Second = Packet;",
        )?;
        let compiled = compile_bx(
            "example",
            r#"
use ops;
const COUNT = u32:2;
type Pair = (ops::First, ops::Second);
struct Envelope { items: Pair[COUNT] }
block demo(clk, p: Envelope) -> Pair { p.items[u32:0] }
"#,
            xlsynth_bx::empty_package("example"),
            Default::default(),
            &ImportOptions {
                additional_search_paths: vec![dir.path()],
                ..Default::default()
            },
        )?;
        let graph = select_block(compiled.package(), Some("demo"))?;
        let (declarations, interface) =
            compiled.readable_interface(&BlockContext::new(compiled.package(), graph)?, false)?;
        let aliases =
            ["ops::First", "ops::Second"].map(|name| SourceType::Alias { name: name.into() });
        assert_eq!(interface.outputs, aliases);
        let envelope = declarations
            .iter()
            .find(|d| d.name() == "Envelope")
            .unwrap();
        let TypeDecl::Struct { fields, .. } = envelope else {
            panic!("expected Envelope struct");
        };
        assert_eq!(
            fields[0].source_type,
            SourceType::Array {
                element: Box::new(SourceType::Tuple {
                    members: aliases.to_vec()
                }),
                size: 2,
            }
        );
        compiled.emit_readable(Some("demo"))?;
        Ok(())
    }

    // Verifies: The T in Wrap<T> refers back to Batch's written type argument.
    // Catches: losing the DSLX name across nested scopes or mixed arguments.
    #[test]
    fn nested_type_arguments_retain_the_written_import() -> Result<()> {
        let dir = tempfile::tempdir()?;
        std::fs::write(
            dir.path().join("ops.x"),
            "pub struct Packet<N: u32> { data: uN[N] }",
        )?;
        let compiled = compile_bx(
            "example",
            r#"
use ops;
struct Wrap<T> { item: T }
struct Batch<N: u32, T: type> { entries: Wrap<T>[N] }
block demo(clk, x: Batch<2, ops::Packet<{4 + 4}>>) -> u8 { x.entries[u32:0].item.data }
"#,
            xlsynth_bx::empty_package("example"),
            Default::default(),
            &ImportOptions {
                additional_search_paths: vec![dir.path()],
                ..Default::default()
            },
        )?;
        let graph = select_block(compiled.package(), Some("demo"))?;
        let (declarations, _) =
            compiled.readable_interface(&BlockContext::new(compiled.package(), graph)?, false)?;
        assert!(declarations.iter().any(|d| d.name() == "ops::Packet<8>"));
        Ok(())
    }

    // Negative test: Swapped BX outputs must report both mismatched port names.
    #[test]
    fn equal_width_output_reordering_is_rejected() {
        let mut compiled = compile_bx(
            "example",
            "struct Ports { zebra: u8, apple: u8 } block pair(clk, x: u8) -> Ports { Ports { apple: u8:42, zebra: x } }",
            xlsynth_bx::empty_package("example"),
            Default::default(),
            &Default::default(),
        ).unwrap();
        // Mutate only the physical declaration order. Both port shapes still
        // match, and both output equations still have their original names.
        let graph = compiled.package.get_block_mut("pair").unwrap();
        let end = graph.ports.len();
        graph.ports.swap(end - 2, end - 1);
        let error = compiled.emit_readable(None).err().unwrap();
        assert!(
            error
                .to_string()
                .contains("expected BX output zebra, found apple"),
            "{error:#}"
        );
    }
}
