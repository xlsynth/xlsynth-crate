// SPDX-License-Identifier: Apache-2.0

//! Bridge Rust's DSLX declaration identities to concrete types in libxls.

mod binding_types;
mod constants;
mod effect_source;
mod enums;
mod outline_graph;
mod runfiles;
mod specialization;

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
#[cfg(test)]
use std::path::Path;
use std::rc::Rc;

use xlsynth::dslx::{self, ImportData, MatchableModuleMember};

use crate::ast::{Param, StructDef, Type, UsePath};
use crate::check::MAX_ELABORATION_DEPTH;
use crate::dslx_import::TypeWitness;
use crate::parser::outline::ToBitsDerive;
use crate::parser::parse_value_type;
use crate::typed::{BoundParametricArgument, BoundParametricValue, CheckedEnum};
pub(crate) use binding_types::{
    FunctionAnnotation, FunctionAnnotationCache, FunctionAnnotationPlan,
};
pub(crate) use effect_source::{EffectFunctionSource, EffectSources, is_token_builtin};
use outline_graph::{DeclId, ImportFeatures, NativeSourceFiles, OutlineGraph, ResolvedShape};
pub(crate) use outline_graph::{DslxSourceLoader, SourceCache, UseBinding};

/// The Rust declaration and BX layout associated with a checked native type.
#[derive(Default)]
struct StructBinding {
    declaration: Option<DeclId>,
    public_name: Option<String>,
    /// Ordered value bindings distinguish instances even when all fields
    /// coincide.
    layouts: HashMap<Rc<[BoundParametricValue]>, usize>,
}

/// The template and concrete bindings of a reflected DSLX layout.
struct ImportedStructInstance {
    template: DeclId,
    values: Rc<[BoundParametricValue]>,
}

/// A projection from a public DSLX aggregate to a type containing private
/// nominal declarations.
struct AggregateProjection {
    alias: Rc<str>,
    suffix: String,
}

/// Maps names from a frozen native DSLX import graph back to the source.
///
/// Clones share its source snapshot, including filename mappings for
/// generated functions.
#[derive(Clone)]
pub struct ImportNames(Rc<NativeSourceFiles>);

impl ImportNames {
    /// Return the module's original dotted name, or `native` if it has no
    /// mapping.
    pub fn source_module_name<'a>(&'a self, native: &'a str) -> &'a str {
        self.0.original_subject(native).unwrap_or(native)
    }

    /// The IR spelling before BX allocates symbols in the destination package.
    ///
    /// Look up this spelling in the corresponding [`crate::LinkedImport`]'s
    /// `symbols` map to obtain a callable name in the linked package.
    pub fn restore_ir_name(&self, native: &str) -> String {
        self.0.restore_ir_names(native)
    }
}

/// Source identities retained after checking BX against its DSLX imports.
#[derive(Default)]
pub(crate) struct CapturedSources {
    pub(crate) types: LinkedTypes,
    pub(crate) names: Option<ImportNames>,
    pub(crate) modules: BTreeSet<String>,
}

/// Which imported annotations to retain when checking BX source.
#[derive(Clone, Copy)]
pub(crate) enum TypeCapture {
    Structs,
    All,
}

/// Source information for one concrete BX type in a frozen DSLX import graph.
#[derive(Default)]
struct LinkedInstance {
    written: HashMap<Type, crate::LinkedType>,
    record: Option<(dslx::Type, ImportNames)>,
}

/// Imported DSLX types indexed by their concrete BX instances.
///
/// One spelling (such as `words::Word<N>`) can have several concrete instances.
/// Conversely, distinct aliases can name the same concrete type.
#[derive(Default)]
pub struct LinkedTypes {
    by_instance: HashMap<Type, LinkedInstance>,
    pub(crate) specializations: BTreeMap<String, BxSpecialization>,
    /// A DSLX record or enum can be exposed under an alias from another
    /// module. Keep the declaring name when the checked key differs.
    pub(crate) declaring_names: BTreeMap<String, String>,
}

/// Bindings include defaults and parameters that appear in no field.
pub(crate) struct BxSpecialization {
    pub(crate) template: String,
    pub(crate) arguments: Vec<BoundParametricArgument>,
}

impl LinkedTypes {
    fn record_declaration(&mut self, key: &str, subject: &str, identifier: &str) {
        let declaration = format!("{subject}::{identifier}");
        if key != declaration {
            self.declaring_names.insert(key.to_owned(), declaration);
        }
    }

    /// Look up a written reference to a DSLX type and its checked BX instance.
    ///
    /// Both keys use structural equality, even when two types print alike.
    pub fn get(&self, written: &Type, checked: &Type) -> Option<&crate::LinkedType> {
        self.by_instance.get(checked)?.written.get(written)
    }

    /// Recover an imported struct and its source module names by checked BX
    /// type.
    ///
    /// The struct carries its evaluated arguments even when BX named only an
    /// enclosing array or tuple. This lookup does not select a written alias.
    pub fn checked_struct(&self, checked: &Type) -> Option<(&dslx::Type, &ImportNames)> {
        if !matches!(checked, Type::Named(_)) {
            return None;
        }
        let (ty, names) = self.by_instance.get(checked)?.record.as_ref()?;
        Some((ty, names))
    }
}

/// A frozen module graph and its concrete struct types. Ordinary DSLX imports
/// check dependencies with the same rules as native DSLX callers.
pub(crate) struct ImportedStructs {
    graph: Rc<OutlineGraph>,
    /// Native source locations for this import graph's frozen modules.
    pub(crate) files: Option<Rc<NativeSourceFiles>>,
    bindings: HashMap<dslx::StructDef, StructBinding>,
    declarations: BTreeMap<DeclId, dslx::StructDef>,
    struct_formal_types: BTreeMap<(DeclId, usize), specialization::StructFormalTypes>,
    data_signature_plans: BTreeMap<(DeclId, usize), Rc<binding_types::DataSignaturePlan>>,
    struct_default_values: BTreeMap<(DeclId, usize), specialization::StructDefaultValues>,
    explicit_types: BTreeMap<String, dslx::Type>,
    /// Concrete non-record exports already resolved in this source snapshot.
    reflected_aliases: BTreeMap<String, Type>,
    /// Public DSLX names for whole aggregates, including private nominal
    /// leaves.
    aggregate_spellings: HashMap<Type, String>,
    /// Snapshot constructor or cast names for reflected private nominal values.
    value_spellings: HashMap<String, String>,
    aggregate_projections: HashMap<Type, AggregateProjection>,
    /// A native type display narrows the public alias witnesses to reflect.
    /// The canonical BX type, including declaration identities, selects the
    /// spelling.
    aggregate_candidates: HashMap<String, Vec<DeclId>>,
    pub(crate) capture: Option<TypeCapture>,
    linked_types: LinkedTypes,
    named_layouts: BTreeMap<String, usize>,
    /// Concrete receivers whose trait lists require native validation on first
    /// use.
    pending_to_bits: BTreeMap<String, TypeWitness>,
    parametric_instances: BTreeMap<usize, ImportedStructInstance>,
    /// Reflected layouts that contain a concrete parametric struct, including
    /// through fields of another struct.
    instance_layouts: BTreeSet<usize>,
    exports_bound: bool,
    probes: ProbeCache,
    inference_scope: Option<usize>,
    #[cfg(test)]
    type_witnesses: usize,
    definitions: Vec<StructDef>,
    enums: enums::ImportedEnums,
    constants: constants::ImportedConstants,
    probe_index: usize,
}

/// Selects a typechecker for the complete reachable DSLX import graph.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImportBackend {
    Automatic,
    RustOnly,
    Native,
}

/// Types and, for graphs checked by DSLX, their native checking context.
pub(crate) struct CheckedImports {
    pub(crate) structs: ImportedStructs,
    pub(crate) native: Option<ImportData>,
}

/// The native frontend and the private search roots it was created with.
struct NativeContext {
    files: Rc<NativeSourceFiles>,
    data: ImportData,
    probes: ProbeCache,
}

/// Retain only native artifacts across passes. The BX registry rebuilds
/// its own bindings, even when replaying a checked declaration witness.
#[derive(Default)]
struct ProbeCache {
    concrete: Option<ConcreteContext>,
    export_witness: Option<ExportWitness>,
    idle: Rc<Cell<Option<InferenceContext>>>,
}

/// A conversion-only context. Never populated by inference or signature probes.
pub(crate) struct ConcreteContext {
    pub(crate) data: ImportData,
    batches: usize,
    graph: Rc<OutlineGraph>,
}

impl ConcreteContext {
    pub(crate) fn is_reused(&self) -> bool {
        self.batches > 1
    }
}

/// A successful declaration probe can be replayed only for the same ordered
/// exports in the same native context.
struct ExportWitness {
    source: String,
    checked: dslx::TypecheckedModule,
}

/// A private native context between independent binding-inference passes.
struct InferenceContext {
    data: ImportData,
    export_witness: Option<ExportWitness>,
    next_scope: usize,
}

/// Move the context into each native check. Errors drop it automatically,
/// leaving the immutable source snapshot available for a clean retry.
#[derive(Default)]
pub(crate) struct NativeSession {
    ready: Option<NativeContext>,
    pub(crate) stats: Rc<Cell<crate::ImportStats>>,
}

impl NativeSession {
    pub(crate) fn save(&mut self, structs: &mut ImportedStructs, data: ImportData) {
        let files = structs.files.as_ref().expect("native import snapshot");
        self.ready = Some(NativeContext {
            files: Rc::clone(files),
            data,
            probes: std::mem::take(&mut structs.probes),
        });
    }
}

/// Give libxls room to traverse deep parametric calls on the owning thread.
///
/// Both typechecking and IR conversion can exhaust a 2 MiB worker stack.
/// Native recursion cannot request more space from stacker once inside libxls.
pub(crate) fn with_native_dslx_stack<T>(run: impl FnOnce() -> T) -> T {
    const NATIVE_STACK: usize = 32 * 1024 * 1024;
    stacker::maybe_grow(NATIVE_STACK, NATIVE_STACK, run)
}

impl NativeContext {
    /// Install only new dependencies when the previous relocation is
    /// compatible.
    fn prepare(graph: &OutlineGraph, session: Option<&mut NativeSession>) -> Result<Self, String> {
        if let Some(mut context) = session.and_then(|s| s.ready.take())
            && let Some(files) = Rc::get_mut(&mut context.files)
            && files.extend(graph)?
        {
            return Ok(context);
        }
        let files = Rc::new(graph.native_source_files()?);
        let data = files.import_data();
        Ok(Self {
            files,
            data,
            probes: ProbeCache::default(),
        })
    }
}

impl ImportedStructs {
    /// Capture the reachable sources and validate the requested BX uses with
    /// native dependency-import semantics.
    #[cfg(test)]
    pub(crate) fn load(
        uses: &[UsePath],
        stdlib: &Path,
        paths: &[&Path],
    ) -> Result<(Self, Option<ImportData>), String> {
        let checked = Self::from_sources(
            uses,
            DslxSourceLoader::new(stdlib, paths),
            ImportBackend::Automatic,
            None,
            |_, error| error,
        )?
        .expect("native fallback allowed");
        Ok((checked.structs, checked.native))
    }

    /// Select the checker for the complete graph before creating native
    /// files or handles. Attribute import failures to the requesting BX use.
    pub(crate) fn from_sources<E: From<String>>(
        uses: &[UsePath],
        loader: DslxSourceLoader<'_>,
        backend: ImportBackend,
        session: Option<&mut NativeSession>,
        use_failure: impl Fn(usize, String) -> E,
    ) -> Result<Option<CheckedImports>, E> {
        let mut graph = loader
            .finish(uses)
            .map_err(|(index, error)| use_failure(index, error))?;
        // An empty graph has no DSLX annotations or declarations to retain.
        if (graph.roots.is_empty() || backend != ImportBackend::Native)
            && let Some(result) = graph.check_type_graph()
        {
            result.map_err(|(index, error)| use_failure(index, error))?;
            return Ok(Some(CheckedImports {
                structs: Self::for_snapshot(Rc::new(graph), None),
                native: None,
            }));
        }
        if backend == ImportBackend::RustOnly {
            return Ok(None);
        }
        graph.index_aggregate_aliases();
        if let Some(session) = &session {
            graph.stats = Rc::clone(&session.stats);
        }
        let NativeContext {
            files,
            mut data,
            probes,
        } = NativeContext::prepare(&graph, session)?;
        let mut registry = Self::for_snapshot(Rc::new(graph), Some(files));
        registry.probes = probes;
        for (index, binding) in registry.root_bindings().iter().enumerate() {
            let source = match binding {
                UseBinding::Module(subject) => format!("import {subject} as bx_module;"),
                UseBinding::Member(_) => format!("#![feature(use_syntax)]\nuse {binding};"),
            };
            registry
                .check_probe(&source, &format!("0bx_use_{index}"), &mut data)
                .map_err(|e| {
                    use_failure(
                        index,
                        format!("checking use '{binding}': {}", registry.remap_diagnostic(e)),
                    )
                })?;
        }
        Ok(Some(CheckedImports {
            structs: registry,
            native: Some(data),
        }))
    }

    /// Pair the frozen declaration graph with the native handles of one
    /// snapshot.
    fn for_snapshot(graph: Rc<OutlineGraph>, files: Option<Rc<NativeSourceFiles>>) -> Self {
        Self {
            graph,
            files,
            bindings: HashMap::new(),
            declarations: BTreeMap::new(),
            struct_formal_types: BTreeMap::new(),
            data_signature_plans: BTreeMap::new(),
            struct_default_values: BTreeMap::new(),
            explicit_types: BTreeMap::new(),
            capture: None,
            linked_types: LinkedTypes::default(),
            reflected_aliases: BTreeMap::new(),
            aggregate_spellings: HashMap::new(),
            value_spellings: HashMap::new(),
            aggregate_projections: HashMap::new(),
            aggregate_candidates: HashMap::new(),
            named_layouts: BTreeMap::new(),
            pending_to_bits: BTreeMap::new(),
            parametric_instances: BTreeMap::new(),
            instance_layouts: BTreeSet::new(),
            exports_bound: false,
            probes: ProbeCache::default(),
            inference_scope: None,
            #[cfg(test)]
            type_witnesses: 0,
            definitions: Vec::new(),
            enums: Default::default(),
            constants: Default::default(),
            probe_index: 0,
        }
    }

    /// A fully written annotation may omit a trailing sequence of declared
    /// defaults.
    pub(crate) fn has_struct_argument_defaults(
        &self,
        subject: &str,
        member: &str,
        supplied: usize,
    ) -> bool {
        self.graph
            .struct_template(subject, member)
            .and_then(|template| template.formals.get(supplied..))
            .is_some_and(|rest| rest.iter().all(|formal| formal.default_expr.is_some()))
    }

    /// Check formal argument annotations against the frozen graph without
    /// touching live import state.
    pub(crate) fn isolated_formal_types(&self) -> Self {
        Self::for_snapshot(Rc::clone(&self.graph), None)
    }

    /// Borrow the idle speculative context exclusively. Nested passes get
    /// their own context so an error can invalidate only one resolver.
    pub(crate) fn for_inference_probe(&self) -> CheckedImports {
        let mut structs = Self::for_snapshot(Rc::clone(&self.graph), self.files.clone());
        let native = self.files.as_ref().map(|files| {
            let mut stats = self.graph.stats.get();
            stats.inference_probes += 1;
            self.graph.stats.set(stats);
            structs.probes.idle = Rc::clone(&self.probes.idle);
            if let Some(context) = self.probes.idle.take() {
                structs.inference_scope = Some(context.next_scope);
                structs.probes.export_witness = context.export_witness;
                context.data
            } else {
                structs.inference_scope = Some(0);
                files.import_data()
            }
        });
        CheckedImports { structs, native }
    }

    /// Keep at most one healthy speculative context per snapshot. All
    /// reflected layouts and bindings stay with the outgoing registry.
    pub(crate) fn recycle_inference(&mut self, data: ImportData) {
        let scope = self
            .inference_scope
            .expect("only inference resolvers are recycled");
        self.probes.idle.set(Some(InferenceContext {
            data,
            export_witness: self.probes.export_witness.take(),
            next_scope: scope + 1,
        }));
    }

    /// Reuse a record specialization that ordinary checking has already
    /// reflected.
    pub(crate) fn cached_application(
        &self,
        subject: &str,
        member: &str,
        values: &[BoundParametricValue],
    ) -> Option<Type> {
        let spelling = instance_spelling(member, values).ok()?;
        let index = self.named_layouts.get(&format!("{subject}::{spelling}"))?;
        Some(Type::Named(self.definitions[*index].name.clone()))
    }

    /// Check the generated signature once per context while the ordered list
    /// of exports stays the same. A different root can change that list even
    /// when the underlying dependencies are shared.
    fn check_exports(
        &mut self,
        source: String,
        data: &mut ImportData,
    ) -> Result<dslx::TypecheckedModule, String> {
        if let Some(witness) = &self.probes.export_witness
            && witness.source == source
        {
            return Ok(witness.checked.clone());
        }
        #[cfg(test)]
        {
            self.type_witnesses += 1;
        }
        let mut stats = self.graph.stats.get();
        stats.declaration_checks += 1;
        self.graph.stats.set(stats);
        let checked = self.check_probe(&source, "0bx_declarations", data)?;
        self.probes.export_witness = Some(ExportWitness {
            source,
            checked: checked.clone(),
        });
        Ok(checked)
    }

    /// Pair public, concrete structs and enums, including aliases, with their
    /// native DSLX declaration handles.
    fn bind_exports(&mut self, data: &mut ImportData) -> Result<(), String> {
        if self.exports_bound {
            return Ok(());
        }
        let exports: Vec<_> = self
            .graph
            .nominal_exports()
            .map(|(name, id)| (name.clone(), Some(id.clone())))
            .chain(
                self.graph
                    .unresolved_aliases()
                    .cloned()
                    .map(|name| (name, None)),
            )
            .chain(
                self.graph
                    .private_aggregate_exports
                    .iter()
                    .cloned()
                    .map(|name| (name, None)),
            )
            .collect();
        if exports.is_empty() {
            self.exports_bound = true;
            return Ok(());
        }
        let mut modules = BTreeMap::new();
        let mut params = Vec::with_capacity(exports.len());
        for (index, (export, _)) in exports.iter().enumerate() {
            let next = modules.len();
            let qualifier = modules.entry(&export.subject).or_insert(next);
            params.push(format!(
                "arg_{index}: bx_module_{qualifier}::{}",
                export.name
            ));
        }
        let mut source = String::new();
        for (subject, index) in modules {
            source.push_str(&format!("import {subject} as bx_module_{index};\n"));
        }
        source.push_str(&format!("fn exported_types({}) {{}}", params.join(", ")));
        let checked = self.check_exports(source, data)?;
        let function = probe_function(&checked)?;
        let info = checked.get_type_info();
        for (index, (export, target)) in exports.into_iter().enumerate() {
            let ty = info
                .get_type_for_type_annotation(&function.get_param(index).get_type_annotation())
                .ok_or_else(|| {
                    format!(
                        "missing concrete DSLX type for '{}::{}'",
                        export.subject, export.name
                    )
                })?;
            if ty.is_enum() {
                let path = format!("{}::{}", export.subject, export.name);
                let def = ty.get_enum_def().map_err(|e| e.to_string())?;
                let canonical = target
                    .as_ref()
                    .and_then(|id| self.graph.public_path(id))
                    .unwrap_or(&path);
                if target.is_none() {
                    self.enums
                        .native_member_names
                        .entry(def.clone())
                        .or_insert_with(|| {
                            (0..def.get_member_count())
                                .map(|i| def.get_member(i).get_name())
                                .collect()
                        });
                }
                self.enums
                    .exports
                    .entry(def)
                    .or_insert_with(|| canonical.to_owned());
                self.explicit_types.insert(path, ty);
                continue;
            }
            let Some(target) = target else {
                // This declared alias needs DSLX evaluation (e.g. an
                // associated type). Record any resulting public struct name.
                if let Ok(def) = ty.get_struct_def() {
                    let name = format!("{}::{}", export.subject, export.name);
                    if !def.is_parametric() {
                        self.bindings
                            .entry(def)
                            .or_default()
                            .public_name
                            .get_or_insert_with(|| name.clone());
                    }
                    self.explicit_types.insert(name, ty);
                } else {
                    let display = ty.to_string().map_err(|e| e.to_string())?;
                    if ty.is_array() || display.starts_with('(') {
                        self.explicit_types
                            .insert(format!("{}::{}", export.subject, export.name), ty);
                        self.aggregate_candidates
                            .entry(display)
                            .or_default()
                            .push(export);
                    }
                }
                continue;
            };
            let def = ty.get_struct_def().map_err(|e| e.to_string())?;
            self.bind_declaration(&def, &target)?;
            let binding = self.bindings.get_mut(&def).expect("registered declaration");
            binding.public_name = self.graph.public_path(&target).map(str::to_owned);
            self.explicit_types
                .insert(format!("{}::{}", export.subject, export.name), ty);
        }
        self.exports_bound = true;
        Ok(())
    }

    /// Pair an outlined declaration with its native handle in both directions.
    fn bind_declaration(&mut self, def: &dslx::StructDef, id: &DeclId) -> Result<(), String> {
        let binding = self.bindings.entry(def.clone()).or_default();
        if def.get_identifier() != id.name
            || binding
                .declaration
                .as_ref()
                .is_some_and(|known| known != id)
            || self.declarations.get(id).is_some_and(|known| known != def)
        {
            return Err(format!(
                "Rust and DSLX disagree on the struct declaration for '{}::{}'",
                id.subject, id.name
            ));
        }
        binding.declaration.get_or_insert_with(|| id.clone());
        self.declarations
            .entry(id.clone())
            .or_insert_with(|| def.clone());
        Ok(())
    }

    pub(crate) fn remap_diagnostic(&self, error: String) -> String {
        match &self.files {
            Some(files) => files.remap_diagnostic(error),
            None => error,
        }
    }

    /// Allocate a unique index for a probe module in this native import
    /// context.
    pub(crate) fn next_probe_index(&mut self) -> usize {
        let index = self.probe_index;
        self.probe_index += 1;
        index
    }

    /// Check a generated signature or call using only snapshot-qualified
    /// imports.
    pub(crate) fn check_probe(
        &self,
        source: &str,
        name: &str,
        data: &mut ImportData,
    ) -> Result<dslx::TypecheckedModule, String> {
        let files = self.source_files();
        let source = files.native_source(source);
        // ImportData keys modules by name. Keep the diagnostic filename stable
        // since libxls also encodes its length in binary status payloads.
        let module = match self.inference_scope {
            Some(scope) => files.probe_name(&format!("0bx_infer_{scope}_{name}")),
            None => files.probe_name(name),
        };
        with_native_dslx_stack(|| {
            dslx::parse_and_typecheck(&source, &format!("{name}.x"), &module, data)
        })
        .map_err(|e| self.remap_diagnostic(e.to_string()))
    }

    /// Require fixed dispatch at each imported call site. Derived methods,
    /// type arguments and compile-time control flow can make the native
    /// call graph or conversion depend on earlier specializations.
    pub(crate) fn can_reuse_concrete(&self) -> bool {
        self.graph.can_reuse_concrete()
    }

    /// Check out the dedicated context, rotating before native probe modules
    /// accumulate indefinitely. Disjoint graphs have nothing worth retaining.
    pub(crate) fn concrete_context(&mut self, reuse: bool) -> ConcreteContext {
        const MAX_BATCHES: usize = 8;
        if reuse
            && let Some(mut context) = self.probes.concrete.take()
            && context.batches < MAX_BATCHES
            && (Rc::ptr_eq(&context.graph, &self.graph)
                || self
                    .graph
                    .sources()
                    .any(|m| context.graph.has_module(&m.subject)))
        {
            context.batches += 1;
            context.graph = Rc::clone(&self.graph);
            return context;
        }
        ConcreteContext {
            data: self.source_files().import_data(),
            batches: 1,
            graph: Rc::clone(&self.graph),
        }
    }

    /// Retained only if the enclosing check subsequently publishes its
    /// snapshot.
    pub(crate) fn recycle_concrete(&mut self, context: ConcreteContext) {
        self.probes.concrete = Some(context);
    }

    pub(crate) fn source_files(&self) -> &NativeSourceFiles {
        self.files
            .as_deref()
            .expect("DSLX imports have a source snapshot")
    }

    pub(crate) fn root_bindings(&self) -> &[UseBinding] {
        &self.graph.roots
    }

    pub(crate) fn import_features(&self, subject: &str) -> ImportFeatures {
        self.graph.features(subject)
    }

    pub(crate) fn has_public_member(&self, subject: &str, member: &str) -> bool {
        self.graph.has_public_member(subject, member)
    }

    pub(crate) fn has_public_function(&self, subject: &str, member: &str) -> bool {
        self.graph.has_public_function(subject, member)
    }

    pub(crate) fn function_has_parametrics(&self, subject: &str, member: &str) -> bool {
        self.graph
            .module_reference(subject, &[])
            .is_some_and(|module| module.outline.function_parametrics.contains_key(member))
    }

    /// Check the native declaration without evaluating defaults or
    /// instantiating a call.
    pub(crate) fn function_has_type_parametrics(&self, subject: &str, member: &str) -> bool {
        self.graph
            .module_reference(subject, &[])
            .and_then(|module| module.outline.function_parametrics.get(member))
            .is_some_and(|formals| formals.iter().any(|f| f.ty.syntax == "type"))
    }

    pub(crate) fn has_public_type(&self, subject: &str, member: &str) -> bool {
        self.graph.has_public_type(subject, member)
    }

    /// A public alias keeps its declaration kind even when it names a struct.
    pub(crate) fn is_public_alias(&self, subject: &str, member: &str) -> bool {
        self.graph
            .module_reference(subject, &[])
            .and_then(|module| module.outline.declarations.get(member))
            .is_some_and(|decl| {
                decl.has_public_spelling(member)
                    && matches!(decl.kind, crate::OutlineKind::Alias(_))
            })
    }

    pub(crate) fn public_struct_template_arity(
        &self,
        subject: &str,
        member: &str,
    ) -> Option<usize> {
        self.graph.public_struct_template_arity(subject, member)
    }

    pub(crate) fn has_enum_member(&self, subject: &str, member: &str, variant: &str) -> bool {
        self.graph.has_enum_member(subject, member, variant)
            || self
                .explicit_types
                .get(&format!("{subject}::{member}"))
                .and_then(|ty| ty.get_enum_def().ok())
                .and_then(|def| self.enums.native_member_names.get(&def))
                .is_some_and(|names| names.contains(variant))
    }

    /// Identify enum declarations and aliases without elaborating a skipped
    /// expression.
    pub(crate) fn is_enum_type(&self, subject: &str, member: &str) -> bool {
        matches!(
            self.graph.named(subject, member),
            Some(ResolvedShape::Enum(_))
        ) || self
            .explicit_types
            .get(&format!("{subject}::{member}"))
            .is_some_and(dslx::Type::is_enum)
    }

    /// Identify a struct declaration or alias without elaborating a call.
    pub(crate) fn is_struct_type(&self, subject: &str, member: &str) -> bool {
        matches!(
            self.graph.named(subject, member),
            Some(ResolvedShape::Struct(_))
        ) || self
            .explicit_types
            .get(&format!("{subject}::{member}"))
            .is_some_and(dslx::Type::is_struct)
    }

    /// Field names from the imported declaration, including through aliases,
    /// without instantiating a parametric layout.
    pub(crate) fn struct_field_names(
        &self,
        subject: &str,
        member: &str,
    ) -> Option<impl Iterator<Item = &str>> {
        let ResolvedShape::Struct(id) = self.graph.named(subject, member)? else {
            return None;
        };
        Some(
            self.graph
                .fields(&id)?
                .iter()
                .map(|(name, _)| name.as_str()),
        )
    }

    #[cfg(test)]
    pub(crate) fn type_witnesses(&self) -> usize {
        self.type_witnesses
    }

    pub(crate) fn definitions(&self) -> &[StructDef] {
        &self.definitions
    }

    /// Whether a concrete layout still needs its native trait resolution
    /// checked.
    pub(crate) fn needs_to_bits_probe(&self, name: &str) -> bool {
        self.pending_to_bits.contains_key(name)
    }

    /// Typecheck the exact receiver and unsigned result width. A local ToBits
    /// trait can give the generated conversion a specialization-dependent
    /// signature.
    pub(crate) fn check_to_bits_derive(
        &mut self,
        name: &str,
        width: usize,
        data: &mut ImportData,
    ) -> Result<(), String> {
        let witness = &self.pending_to_bits[name];
        let source = format!(
            r#"#![feature(generics)]
{}
fn probe(_bx_array_index: u32, {}) -> uN[{width}] {{ ({}).to_bits() }}"#,
            witness.imports, witness.params, witness.expr,
        );
        let probe = format!("0bx_to_bits_{}", self.named_layouts[name]);
        self.check_probe(&source, &probe, data)
            .map_err(|e| format!("checking ToBits on DSLX struct '{name}': {e}"))?;
        self.pending_to_bits.remove(name);
        Ok(())
    }

    pub(crate) fn definition(&self, name: &str) -> Option<&StructDef> {
        self.named_layouts.get(name).map(|&i| &self.definitions[i])
    }

    pub(crate) fn enum_definitions(&self) -> &[CheckedEnum] {
        &self.enums.definitions
    }

    pub(crate) fn aggregate_spelling(&self, ty: &Type) -> Option<&str> {
        self.aggregate_spellings.get(ty).map(String::as_str)
    }

    pub(crate) fn value_spelling(&self, ty: &Type) -> Option<&str> {
        match ty {
            Type::Named(name) | Type::Enum { name, .. } => {
                self.value_spellings.get(name).map(String::as_str)
            }
            _ => None,
        }
    }

    /// Supply a typed expression for a probe operand that has no public name.
    pub(crate) fn aggregate_projection(&self, ty: &Type) -> Option<(&str, &str)> {
        let member = self.aggregate_projections.get(ty)?;
        Some((&member.alias, &member.suffix))
    }

    /// Index projections for private members without a snapshot spelling.
    /// A chain of array aliases can exceed the outline traversal limit while
    /// its concrete native layout still fits the BX type-depth limit.
    fn index_aggregate_members(
        &mut self,
        ty: &Type,
        alias: &Rc<str>,
        suffix: &mut String,
        reachable: bool,
    ) -> bool {
        let start = suffix.len();
        let private = match ty {
            Type::Named(name) | Type::Enum { name, .. } => {
                self.value_spelling(ty).is_none()
                    && name
                        .split_once("::")
                        .is_some_and(|(subject, _)| !self.graph.has_module(subject))
            }
            Type::Array { element, size } => {
                suffix.push_str("[u32:0]");
                let private =
                    self.index_aggregate_members(element, alias, suffix, reachable && *size > 0);
                suffix.truncate(start);
                private
            }
            Type::Tuple(fields) => {
                let mut private = false;
                for (i, field) in fields.iter().enumerate() {
                    suffix.push_str(&format!(".{i}"));
                    private |= self.index_aggregate_members(field, alias, suffix, reachable);
                    suffix.truncate(start);
                }
                private
            }
            _ => false,
        };
        if private && reachable && start != 0 && !self.aggregate_projections.contains_key(ty) {
            self.aggregate_projections.insert(
                ty.clone(),
                AggregateProjection {
                    alias: Rc::clone(alias),
                    suffix: suffix.clone(),
                },
            );
        }
        private
    }

    pub(crate) fn contains_parametric_instance(&self, ty: &Type) -> bool {
        match ty {
            Type::Named(name) => self
                .named_layouts
                .get(name)
                .is_some_and(|i| self.instance_layouts.contains(i)),
            Type::Array { element, .. } | Type::ParametricArray { element, .. } => {
                self.contains_parametric_instance(element)
            }
            Type::Tuple(members) => members.iter().any(|m| self.contains_parametric_instance(m)),
            Type::Applied { .. } => true,
            Type::Bits { .. }
            | Type::ParametricBits { .. }
            | Type::ParametricStruct { .. }
            | Type::TypeApplied { .. }
            | Type::MixedApplied { .. }
            | Type::Bool
            | Type::Enum { .. } => false,
        }
    }

    /// Names of public layouts are valid directly in a generated parameter.
    pub(crate) fn public_spelling<'a>(&'a self, name: &'a str) -> Result<&'a str, String> {
        if let Some((subject, member)) = name.split_once("::") {
            if subject.starts_with("0bx_private_") {
                // An explicitly requested generated/opaque type can expose a
                // previously unnamed layout without changing its BX identity.
                if let Some(index) = self.named_layouts.get(name)
                    && let Some(path) = self
                        .bindings
                        .values()
                        .find(|binding| binding.layouts.get(&[][..]) == Some(index))
                        .and_then(|binding| binding.public_name.as_deref())
                {
                    return Ok(path);
                }
                return Err(format!(
                    "cannot pass DSLX struct '{member}' to an imported function without a public type name"
                ));
            }
            if self.named_layouts.contains_key(name)
                || self.explicit_types.contains_key(name)
                || matches!(
                    self.graph.named(subject, member),
                    Some(ResolvedShape::Struct(_))
                )
            {
                return Ok(name);
            }
        }
        Err(format!(
            "unsupported nominal type '{name}' in imported function signature"
        ))
    }

    /// Public declaration spelling for a reflected struct or enum, including
    /// every concrete parametric binding selected by DSLX.
    pub(crate) fn nominal_spelling<'a>(
        &'a self,
        ty: &'a Type,
    ) -> Result<(&'a str, &'a str), String> {
        let name = match ty {
            Type::Named(name) => self.public_spelling(name)?,
            Type::Enum { name, .. }
                if self
                    .enum_definitions()
                    .iter()
                    .any(|def| def.name == *name && def.public) =>
            {
                name
            }
            _ => {
                return Err(format!(
                    "unsupported nominal type '{ty}' in imported function signature"
                ));
            }
        };
        name.split_once("::")
            .ok_or_else(|| format!("missing DSLX module for nominal type '{name}'"))
    }

    /// Move the written type annotations out and snapshot the logical subjects
    /// of all imports.
    pub(crate) fn take_sources(&mut self) -> CapturedSources {
        CapturedSources {
            types: std::mem::take(&mut self.linked_types),
            names: self.files.clone().map(ImportNames),
            modules: self.graph.sources().map(|s| s.subject.clone()).collect(),
        }
    }

    /// Capture the written annotation before BX erases transparent aliases.
    /// The witness shares the same frozen files and native import context.
    pub(crate) fn record_written_type(
        &mut self,
        written: &Type,
        instance: &Type,
        subject: &str,
        member: &str,
        values: Option<&[BoundParametricValue]>,
        data: &mut ImportData,
    ) -> Result<(), String> {
        if self.linked_types.get(written, instance).is_some() {
            return Ok(());
        }
        let spelling = match values {
            Some(args) => instance_spelling(member, args)?,
            None => member.to_owned(),
        };
        let source = format!(
            "import {subject} as bx_module;\nfn inspect(value: bx_module::{spelling}) {{}}"
        );
        let name = format!("0bx_written_{}", self.probe_index);
        self.probe_index += 1;
        let module = self.check_probe(&source, &name, data)?;
        let annotation = probe_function(&module)?.get_param(0).get_type_annotation();
        self.linked_types
            .by_instance
            .entry(instance.clone())
            .or_default()
            .written
            .insert(
                written.clone(),
                crate::LinkedType {
                    module,
                    annotation,
                    module_names: ImportNames(
                        self.files.as_ref().expect("DSLX source snapshot").clone(),
                    ),
                },
            );
        Ok(())
    }

    pub(crate) fn resolve_exported_type(
        &mut self,
        subject: &str,
        spelling: &str,
        data: &mut ImportData,
    ) -> Result<Type, String> {
        let member = spelling.split_once('<').map_or(spelling, |(base, _)| base);
        if member.starts_with("BXConstexprType")
            && self
                .graph
                .value_aliases
                .get(subject)
                .is_some_and(|aliases| aliases.values().any(|alias| alias == member))
        {
            return Err(format!("unknown DSLX type '{subject}::{member}'"));
        }
        if self.graph.has_public_member(subject, member)
            && self.graph.is_sum(subject, &[member.to_owned()])
        {
            return Err(format!(
                "BX supports numeric enums and '{subject}::{member}' is a DSLX sum enum"
            ));
        }
        self.reflect_spelling(subject, member, spelling, data)
    }

    /// Resolve a public type and include the record definitions its BX users
    /// need, in field dependency order.
    pub(crate) fn resolve_rust_type(
        &mut self,
        subject: &str,
        member: &str,
    ) -> Result<Type, String> {
        let ty = self
            .graph
            .checked_type(subject, member)
            .cloned()
            .ok_or_else(|| format!("unknown or private DSLX type '{subject}::{member}'"))?;
        self.include_checked_structs(&ty);
        Ok(ty)
    }

    /// Register each reachable nominal definition once. The Rust graph
    /// checker has already bounded the expanded depth and checked its fields.
    fn include_checked_structs(&mut self, ty: &Type) {
        match ty {
            Type::Named(name) if !self.named_layouts.contains_key(name) => {
                let def = self
                    .graph
                    .checked_struct(name)
                    .expect("checked struct declaration")
                    .clone();
                for field in &def.fields {
                    self.include_checked_structs(&field.ty);
                }
                self.named_layouts
                    .insert(name.clone(), self.definitions.len());
                self.definitions.push(def);
            }
            Type::Tuple(fields) => {
                for field in fields {
                    self.include_checked_structs(field);
                }
            }
            Type::Array { element, .. } => self.include_checked_structs(element),
            _ => { /* Scalars and previously included records need no definitions. */ }
        }
    }

    #[cfg(test)]
    fn resolve_named(
        &mut self,
        subject: &str,
        member: &str,
        data: &mut ImportData,
    ) -> Result<String, String> {
        self.resolve_spelling(subject, member, member, data)
    }

    /// Supply typed literals so DSLX checks supplied bindings and
    /// evaluates defaults in the template's declaration context.
    pub(crate) fn resolve_applied(
        &mut self,
        subject: &str,
        member: &str,
        args: &[BoundParametricValue],
        data: &mut ImportData,
    ) -> Result<String, String> {
        let spelling = instance_spelling(member, args)?;
        self.resolve_spelling(subject, member, &spelling, data)
            .map_err(|e| format!("{subject}::{spelling}: {}", self.remap_diagnostic(e)))
    }

    /// Get the concrete bindings when a layout belongs to the named template.
    pub(crate) fn struct_parametric_values(
        &self,
        canonical: &str,
        subject: &str,
        member: &str,
    ) -> Option<&[BoundParametricValue]> {
        let index = self.named_layouts.get(canonical)?;
        let instance = self.parametric_instances.get(index)?;
        (instance.template.subject == subject && instance.template.name == member)
            .then_some(instance.values.as_ref())
    }

    /// Reflect a named struct or a concrete application. The base declaration
    /// identifies the template, while DSLX evaluates the written arguments.
    fn resolve_spelling(
        &mut self,
        subject: &str,
        member: &str,
        spelling: &str,
        data: &mut ImportData,
    ) -> Result<String, String> {
        match self.reflect_spelling(subject, member, spelling, data)? {
            Type::Named(name) => Ok(name),
            _ => Err(format!("DSLX type '{subject}::{spelling}' is not a struct")),
        }
    }

    /// Reflect a publicly accessible type, preserving the identity of any
    /// structs and enums nested inside a transparent alias.
    fn reflect_spelling(
        &mut self,
        subject: &str,
        member: &str,
        spelling: &str,
        data: &mut ImportData,
    ) -> Result<Type, String> {
        let path = format!("{subject}::{spelling}");
        if let Some(&index) = self.named_layouts.get(&path) {
            return Ok(Type::Named(self.definitions[index].name.clone()));
        }
        if let Some(ty) = self.reflected_aliases.get(&path) {
            return Ok(ty.clone());
        }
        let reflected = self.reflect_native_spelling(subject, member, spelling, &path, data)?;
        if let Type::Named(canonical) = &reflected {
            let index = self.named_layouts[canonical];
            self.named_layouts.insert(path, index);
        } else {
            if matches!(reflected, Type::Tuple(_) | Type::Array { .. })
                && !self.aggregate_spellings.contains_key(&reflected)
            {
                self.index_aggregate_members(
                    &reflected,
                    &Rc::from(path.as_str()),
                    &mut String::new(),
                    true,
                );
                self.aggregate_spellings
                    .insert(reflected.clone(), path.clone());
            }
            self.reflected_aliases.insert(path, reflected.clone());
        }
        Ok(reflected)
    }

    /// Obtain a nominal or computed type from its native declaration witness.
    fn reflect_native_spelling(
        &mut self,
        subject: &str,
        member: &str,
        spelling: &str,
        path: &str,
        data: &mut ImportData,
    ) -> Result<Type, String> {
        self.bind_exports(data)?;
        let witness = TypeWitness {
            imports: format!("import {subject} as bx_module;\n"),
            params: format!("value: bx_module::{spelling}"),
            expr: "value".into(),
        };
        let ty = if let Some(ty) = self.explicit_types.get(path) {
            ty.clone()
        } else {
            // Resolve the exact requested alias or generated declaration. Its
            // target may have value bindings that require native evaluation.
            let source = format!("{}fn inspect({}) {{}}", witness.imports, witness.params);
            let probe = format!("0bx_named_{}", self.probe_index);
            self.probe_index += 1;
            #[cfg(test)]
            {
                self.type_witnesses += 1;
            }
            let checked = self.check_probe(&source, &probe, data)?;
            let function = probe_function(&checked)?;
            let ty = checked
                .get_type_info()
                .get_type_for_type_annotation(&function.get_param(0).get_type_annotation())
                .ok_or_else(|| format!("could not resolve DSLX type '{path}'"))?;
            if let Ok(def) = ty.get_struct_def()
                && !def.is_parametric()
            {
                self.bindings
                    .entry(def)
                    .or_default()
                    .public_name
                    .get_or_insert_with(|| path.to_owned());
            }
            ty
        };
        let written = self.graph.named(subject, member);
        self.reflect_at(&ty, data, Some(&witness), written.as_ref(), false, 0)
    }

    pub(crate) fn reflect_result(
        &mut self,
        subject: &str,
        function: &str,
        ty: &dslx::Type,
        data: &mut ImportData,
        witness: &TypeWitness,
    ) -> Result<Type, String> {
        let written = self.graph.return_type(subject, function);
        self.reflect_at(ty, data, Some(witness), written.as_ref(), false, 0)
    }

    /// Walk the checked value type together with its written nominal leaves.
    fn reflect_at(
        &mut self,
        ty: &dslx::Type,
        data: &mut ImportData,
        witness: Option<&TypeWitness>,
        written: Option<&ResolvedShape>,
        constant: bool,
        depth: usize,
    ) -> Result<Type, String> {
        if depth > MAX_ELABORATION_DEPTH {
            return Err(format!(
                "DSLX import type nesting exceeds {MAX_ELABORATION_DEPTH} levels"
            ));
        }
        if ty.is_enum() || ty.is_struct() {
            let (reflected, id) = if ty.is_enum() {
                self.bind_exports(data)?;
                let id = match written {
                    Some(ResolvedShape::Enum(id)) => Some(id),
                    _ => None,
                };
                (self.reflect_enum(ty, data, id)?, id)
            } else {
                let id = match written {
                    Some(ResolvedShape::Struct(id)) => Some(id),
                    _ => None,
                };
                (
                    Type::Named(self.reflect_struct(ty, data, witness, id, constant, depth)?),
                    id,
                )
            };
            if let Some(id) = id
                && let Some(alias) = self
                    .graph
                    .value_aliases
                    .get(&id.subject)
                    .and_then(|aliases| aliases.get(&id.name))
                && let Type::Named(name) | Type::Enum { name, .. } = &reflected
            {
                self.value_spellings
                    .entry(name.clone())
                    .or_insert_with(|| format!("{}::{alias}", id.subject));
            }
            return Ok(reflected);
        }
        if let Some((signed, width)) = ty.is_bits_like() {
            return Ok(Type::Bits { signed, width });
        }
        if ty.is_array() {
            let size = ty.get_array_size();
            let index = if size == 0 {
                "[_bx_array_index]"
            } else {
                "[u32:0]"
            };
            let element = match written {
                Some(ResolvedShape::Array(element)) => Some(element.as_ref()),
                _ => None,
            };
            let result = Type::array(
                self.reflect_at(
                    &ty.get_array_element_type(),
                    data,
                    witness.map(|w| w.project(index)).as_ref(),
                    element,
                    constant,
                    depth + 1,
                )?,
                size,
            );
            self.bind_matching_aggregates(ty, data)?;
            return Ok(result);
        }
        let text = ty.to_string().map_err(|e| e.to_string())?;
        match parse_value_type(&text) {
            Ok(ty) => Ok(ty),
            Err(_) if text.starts_with('(') => {
                let items = ty.tuple_members().ok_or("expected native tuple")?;
                crate::check::validate_ir_type_nodes(items.len().saturating_add(1))?;
                let mut members = Vec::with_capacity(items.len());
                for (index, item) in items.enumerate() {
                    let field = match written {
                        Some(ResolvedShape::Tuple(fields)) => fields.get(index),
                        _ => None,
                    };
                    members.push(self.reflect_at(
                        &item,
                        data,
                        witness.map(|w| w.project(&format!(".{index}"))).as_ref(),
                        field,
                        constant,
                        depth + 1,
                    )?);
                }
                self.bind_matching_aggregates(ty, data)?;
                Ok(Type::Tuple(members))
            }
            Err(e) => Err(format!("unsupported result type '{text}': {e}")),
        }
    }

    /// Resolve matching public aliases against their own native declarations.
    /// Equal type displays from different modules can contain distinct private
    /// records or enums, so the display never supplies a BX type identity.
    fn bind_matching_aggregates(
        &mut self,
        native: &dslx::Type,
        data: &mut ImportData,
    ) -> Result<(), String> {
        if !self.aggregate_candidates.is_empty() {
            let display = native.to_string().map_err(|e| e.to_string())?;
            self.bind_aggregate_display(&display, data)?;
        }
        Ok(())
    }

    /// Consume candidates before reflecting them, since walking an alias can
    /// encounter the same native aggregate.
    pub(crate) fn bind_aggregate_display(
        &mut self,
        display: &str,
        data: &mut ImportData,
    ) -> Result<(), String> {
        if let Some(exports) = self.aggregate_candidates.remove(display) {
            for export in exports {
                self.resolve_exported_type(&export.subject, &export.name, data)?;
            }
        }
        Ok(())
    }

    /// Use the Rust declaration's field order with DSLX's concrete field types.
    fn reflect_struct(
        &mut self,
        ty: &dslx::Type,
        data: &mut ImportData,
        witness: Option<&TypeWitness>,
        written: Option<&DeclId>,
        constant: bool,
        depth: usize,
    ) -> Result<String, String> {
        self.bind_exports(data)?;
        let def = ty.get_struct_def().map_err(|e| e.to_string())?;
        let identifier = def.get_identifier();
        self.bindings.entry(def.clone()).or_default();
        let (template, actuals) = if def.is_parametric() {
            if constant && written.is_none() && self.bindings[&def].declaration.is_none() {
                self.index_template_owners(&def, data)?;
            }
            let id = written.or(self.bindings[&def].declaration.as_ref())
                .filter(|id| self.public_struct_template_arity(&id.subject, &id.name).is_some())
                .cloned().ok_or_else(|| format!(
                    "cannot identify a public DSLX struct template for '{identifier}'; name the concrete struct or a public alias in the DSLX type annotation"
                ))?;
            let values = self.read_struct_bindings(&id, &def, ty)?;
            self.bind_declaration(&def, &id)?;
            (Some(id), values)
        } else {
            if let Some(id) = written {
                self.bind_declaration(&def, id)?;
            }
            (None, Vec::new())
        };
        let binding = &self.bindings[&def];
        if let Some(&index) = binding.layouts.get(actuals.as_slice()) {
            return Ok(self.definitions[index].name.clone());
        }
        let path = if let Some(id) = &template {
            Some(format!(
                "{}::{}",
                id.subject,
                instance_spelling(&id.name, &actuals)?
            ))
        } else {
            binding.public_name.clone()
        };
        let label = path.as_deref().unwrap_or(&identifier);
        let members = if let Some(id) = &binding.declaration
            && let Some(fields) = self.graph.fields(id)
        {
            if fields.len() != ty.get_struct_member_count() {
                return Err(format!(
                    "Rust and DSLX disagree on the number of fields in '{label}'"
                ));
            }
            fields
                .iter()
                .map(|(name, annotation)| {
                    (
                        name.clone(),
                        self.graph.resolve_type(&id.subject, annotation),
                    )
                })
                .collect::<Vec<_>>()
        } else {
            // A specialization can return a private or generated struct with
            // no written type reference. Its checked handle still identifies
            // the layout for projection and keeps it distinct from other types.
            (0..ty.get_struct_member_count())
                .map(|i| (def.get_member(i).get_name(), ResolvedShape::Other))
                .collect()
        };
        let mut fields = Vec::with_capacity(members.len());
        for (index, (name, shape)) in members.into_iter().enumerate() {
            if name != def.get_member(index).get_name() {
                return Err(format!(
                    "Rust and DSLX disagree on field {index} of '{label}'"
                ));
            }
            let ty = self
                .reflect_at(
                    &ty.get_struct_member_type(index),
                    data,
                    witness.map(|w| w.project(&format!(".{name}"))).as_ref(),
                    Some(&shape),
                    constant,
                    depth + 1,
                )
                .map_err(|e| format!("DSLX struct field '{label}.{name}': {e}"))?;
            fields.push(Param {
                location: Default::default(),
                name,
                ty,
            });
        }
        let index = self.definitions.len();
        let public = path.is_some();
        let owner = def.get_owner_module().get_name();
        let subject = self
            .files
            .as_ref()
            .and_then(|files| files.original_subject(&owner));
        // The live checker and an independent inference probe may encounter
        // private records in different orders. Both need the declaration's
        // identity when their layouts are available to the same expression.
        let name = path.unwrap_or_else(|| {
            format!(
                "0bx_private_struct_{}::{identifier}",
                subject.unwrap_or(&owner)
            )
        });
        if template.is_none() && self.capture.is_some() {
            self.linked_types
                .record_declaration(&name, subject.unwrap_or(&owner), &identifier);
        }
        let actuals: Rc<[BoundParametricValue]> = actuals.into();
        if let Some(template) = template {
            self.parametric_instances.insert(
                index,
                ImportedStructInstance {
                    template,
                    values: Rc::clone(&actuals),
                },
            );
        }
        self.bindings
            .get_mut(&def)
            .expect("registered native declaration")
            .layouts
            .insert(actuals, index);
        self.named_layouts.insert(name.clone(), index);
        if self.capture.is_some() {
            let names = ImportNames(self.files.as_ref().expect("DSLX source snapshot").clone());
            self.linked_types
                .by_instance
                .entry(Type::Named(name.clone()))
                .or_default()
                .record = Some((ty.clone(), names));
        }
        if def.is_parametric()
            || fields
                .iter()
                .any(|f| self.contains_parametric_instance(&f.ty))
        {
            self.instance_layouts.insert(index);
        }
        // The pinned struct API omits derive attributes from its display.
        // Use the defining module's frozen outline for this exact declaration,
        // including private structs returned through aliases or projections.
        let derives = subject
            .and_then(|subject| self.graph.bit_derives(subject, &identifier))
            .unwrap_or_default();
        if derives.to_bits == Some(ToBitsDerive::CheckNative)
            && let Some(witness) = witness
        {
            self.pending_to_bits.insert(name.clone(), witness.clone());
        }
        self.definitions.push(StructDef {
            location: Default::default(),
            type_params: Vec::new(),
            name: name.clone(),
            public,
            derives_to_bits: derives.to_bits.is_some(),
            derives_from_bits: derives.from_bits,
            value_parametrics: Vec::new(),
            fields,
        });
        Ok(name)
    }
}

/// Render value arguments in the type spelling used for native witnesses and
/// canonical BX struct identities.
fn instance_spelling(member: &str, values: &[BoundParametricValue]) -> Result<String, String> {
    let values = values
        .iter()
        .map(scalar_argument_spelling)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(format!("{member}<{}>", values.join(", ")))
}

/// Render a supported DSLX struct parameter as a typed constant expression.
fn scalar_argument_spelling(bound: &BoundParametricValue) -> Result<String, String> {
    match &bound.ty {
        Type::Bool => bound
            .value
            .to_bool()
            .map(|b| b.to_string())
            .map_err(|e| e.to_string()),
        Type::Bits {
            signed: false,
            width: 32,
        } => bound
            .value
            .to_u32()
            .map(|n| format!("u32:{n}"))
            .map_err(|e| e.to_string()),
        ty => Err(format!(
            "unsupported DSLX struct value parametric type '{ty}'"
        )),
    }
}

/// The declaration/explicit-type witnesses each contain one function.
pub(crate) fn probe_function(checked: &dslx::TypecheckedModule) -> Result<dslx::Function, String> {
    let module = checked.get_module();
    (0..module.get_member_count())
        .find_map(|i| match module.get_member(i).to_matchable() {
            Some(MatchableModuleMember::Function(f)) => Some(f),
            _ => None,
        })
        .ok_or_else(|| "missing DSLX type witness".to_owned())
}

/// Find the named callee and its concrete type information for an invocation
/// in a single-function probe module.
pub(crate) fn probe_callee(
    checked: &dslx::TypecheckedModule,
    function: &str,
) -> Result<(dslx::Function, dslx::TypeInfo), String> {
    let root = checked.get_type_info();
    let probe = probe_function(checked)?;
    let graph = root
        .build_function_call_graph(&checked.get_module())
        .map_err(|e| e.to_string())?;
    let callee = (0..graph.callee_count(&probe))
        .filter_map(|i| graph.get_callee(&probe, i))
        .find(|f| f.get_identifier() == function)
        .ok_or("missing native invocation target")?;
    let info = if callee.is_parametric() {
        let sites = root
            .get_all_invocation_callee_data(&callee)
            .ok_or("missing native call sites")?;
        (0..sites.len())
            .rev()
            .filter_map(|i| sites.get(i))
            .find_map(|site| {
                let caller = root
                    .get_root_invocation_data(&site.invocation()?)?
                    .caller()?;
                (caller == probe)
                    .then(|| site.derived_type_info())
                    .flatten()
            })
            .ok_or("missing type information for specialized native call")?
    } else {
        checked
            .get_type_info_for_module(&callee.get_body().get_owner_module())
            .ok_or("missing type information for native function")?
    };
    Ok((callee, info))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::tempdir;
    use xlsynth_pir::{IrValue, ir};

    fn load(uses: &str, paths: &[&Path]) -> Result<(ImportedStructs, ImportData), String> {
        let module = crate::parse_module(uses)?;
        let loader = DslxSourceLoader::new(xlsynth::default_dslx_stdlib_path(), paths);
        let checked = ImportedStructs::from_sources(
            &module.uses,
            loader,
            ImportBackend::Native,
            None,
            |_, e| e,
        )?
        .expect("native backend selected");
        Ok((
            checked.structs,
            checked.native.ok_or("expected imported modules")?,
        ))
    }

    #[test]
    fn mixed_graphs_resolve_structural_and_nominal_aliases_natively()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempdir()?;
        fs::write(
            root.path().join("sizes.x"),
            r#"type Hidden = xN[true][129];
pub type Wide = (Hidden);
pub type Empty = bits[0][2];
pub enum u84 : u8 { Z = 0 }"#,
        )?;
        fs::write(
            root.path().join("frame.x"),
            r#"import sizes as fmt;
type Row = (fmt::Wide, fmt::Empty, bool, s6);
pub type Frame = Row[0x2];
const WIDTH = u32:3;
pub type Computed = uN[WIDTH];
pub type Nominal = (fmt::u84, u8);"#,
        )?;
        let (mut registry, mut data) = load("use frame;", &[root.path()])?;
        let expected = Type::array(
            Type::Tuple(vec![
                Type::Tuple(vec![Type::Bits {
                    signed: true,
                    width: 129,
                }]),
                Type::array(Type::unsigned(0), 2),
                Type::unsigned(1),
                Type::Bits {
                    signed: true,
                    width: 6,
                },
            ]),
            2,
        );
        assert_eq!(
            registry.resolve_exported_type("frame", "Frame", &mut data)?,
            expected
        );
        let witnesses = registry.type_witnesses();
        assert!(witnesses > 0);
        assert_eq!(
            registry.resolve_exported_type("frame", "Frame", &mut data)?,
            expected
        );
        assert_eq!(registry.type_witnesses(), witnesses);
        assert_eq!(registry.aggregate_spelling(&expected), Some("frame::Frame"));
        assert_eq!(
            registry.resolve_exported_type("frame", "Computed", &mut data)?,
            Type::unsigned(3)
        );
        assert_eq!(
            registry.resolve_exported_type("frame", "Nominal", &mut data)?,
            Type::Tuple(vec![
                Type::Enum {
                    name: "sizes::u84".into(),
                    signed: false,
                    width: 8
                },
                Type::unsigned(8)
            ])
        );
        assert!(
            registry
                .resolve_exported_type("frame", "Row", &mut data)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn only_alias_graphs_check_transitive_private_declarations_without_native_data()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempdir()?;
        let options = crate::ImportOptions {
            additional_search_paths: vec![root.path()],
            ..Default::default()
        };
        let bx = "use frame; block inspect(clk, x: frame::Frame) -> (s7, u8)[2] { x }";
        let uses = crate::parse_module("use frame;")?.uses;
        let formats = root.path().join("formats.x");
        fs::write(&formats, "type Hidden = s7; pub type Pair = (Hidden, u8);")?;
        fs::write(
            root.path().join("frame.x"),
            "import formats as f; pub type Frame = f::Pair[2];",
        )?;
        let (_, native) =
            ImportedStructs::load(&uses, xlsynth::default_dslx_stdlib_path(), &[root.path()])?;
        assert!(native.is_none());
        let strict =
            crate::check_source_with_rust_imports(bx, &options)?.expect("alias-only import graph");
        let automatic = crate::check_source_with_options(bx, &options)?;
        assert_eq!(
            strict.blocks()[0].params[0].ty,
            automatic.blocks()[0].result
        );
        for source in [
            "use formats::Hidden; block inspect(clk, x: Hidden) -> s7 { x }",
            "use frame; block inspect(clk, x: frame::Missing) -> u8 { x }",
            "use frame; block inspect(clk, x: u8) -> u8 { frame::Frame(x) }",
        ] {
            assert!(
                crate::check_source_with_rust_imports(source, &options).is_err(),
                "{source}"
            );
        }

        fs::write(&formats, "pub type Pair = (s7, u8); type Unused = Missing;")?;
        assert!(crate::check_source_with_rust_imports(bx, &options).is_err());
        assert!(crate::check_source_with_options(bx, &options).is_err());
        Ok(())
    }

    #[test]
    fn an_inference_probe_keeps_native_free_aliases_from_the_original_snapshot()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempdir()?;
        let source = root.path().join("wire.x");
        fs::write(&source, "type Hidden = u8; pub type Row = Hidden[3];")?;
        let options = crate::ImportOptions {
            additional_search_paths: vec![root.path()],
            ..Default::default()
        };
        let uses = crate::parse_module("use wire;")?.uses;
        let mut resolver = crate::dslx_import::ImportResolver::new(&uses, &options)?;
        let row = resolver.resolve_named("wire", "Row")?;
        assert_eq!(row, Type::array(Type::unsigned(8), 3));
        fs::remove_file(source)?;
        assert_eq!(
            resolver
                .for_inference_probe()
                .resolve_named("wire", "Row")?,
            row
        );
        Ok(())
    }

    #[test]
    fn an_inference_probe_keeps_native_free_struct_definitions_after_source_removal()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempdir()?;
        let dep = root.path().join("protocol.x");
        fs::write(&dep, "struct Tag { x: u8 } pub struct Packet { tag: Tag }")?;
        let wire = root.path().join("wire.x");
        fs::write(&wire, "import protocol; pub type Frame = protocol::Packet;")?;
        let options = crate::ImportOptions {
            additional_search_paths: vec![root.path()],
            ..Default::default()
        };
        let uses = crate::parse_module("use wire;")?.uses;
        let (registry, native) =
            ImportedStructs::load(&uses, xlsynth::default_dslx_stdlib_path(), &[root.path()])?;
        assert!(native.is_none());
        assert!(registry.files.is_none());
        let mut resolver = crate::dslx_import::ImportResolver::new(&uses, &options)?;
        let frame = resolver.resolve_named("wire", "Frame")?;
        fs::remove_file(dep)?;
        fs::remove_file(wire)?;
        let mut probe = resolver.for_inference_probe();
        assert_eq!(probe.resolve_named("wire", "Frame")?, frame);
        assert_eq!(probe.struct_defs(), resolver.struct_defs());
        assert_eq!(probe.struct_defs().len(), 2);
        Ok(())
    }

    #[test]
    fn an_unused_function_in_a_transitive_dependency_selects_native_checking()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempdir()?;
        let options = crate::ImportOptions {
            additional_search_paths: vec![root.path()],
            ..Default::default()
        };
        fs::write(
            root.path().join("frame_types.x"),
            "import formats; pub type Frame = formats::Byte;",
        )?;
        let bx = "use frame_types::Frame; block inspect(clk, x: Frame) -> u8 { x }";
        for (body, valid) in [("u8:1", true), ("u7:1", false)] {
            fs::write(
                root.path().join("formats.x"),
                format!("pub type Byte = u8; fn unused() -> u8 {{ {body} }}"),
            )?;
            assert!(crate::check_source_with_rust_imports(bx, &options)?.is_none());
            let checked = crate::check_source_with_options(bx, &options);
            if valid {
                checked?;
            } else {
                assert!(
                    checked.is_err(),
                    "expected DSLX to reject the unused function"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn imported_aliases_resolve_names_visible_at_the_declaration()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempdir()?;
        let options = crate::ImportOptions {
            additional_search_paths: vec![root.path()],
            ..Default::default()
        };
        let bx = "use io_types; block sample(clk, x: io_types::Native) -> u8 { x }";
        let file = root.path().join("io_types.x");
        fs::write(&file, "type Source = u8; pub type Native = Source;")?;
        assert!(crate::check_source_with_rust_imports(bx, &options)?.is_some());

        fs::write(root.path().join("wire.x"), "pub type Source = u8;")?;
        for binding in ["type Source = u8;", "use wire::Source;"] {
            let features = "#![feature(io_objects)]\n#![feature(use_syntax)]\n";
            let alias = "pub type Native = Source;";
            fs::write(&file, format!("{features}{alias}\n{binding}"))?;
            assert!(
                crate::check_source_with_options(bx, &options).is_err(),
                "{binding}"
            );
        }
        for source in [
            "#![feature(io_objects)]\ntype Source = u8; pub type Native = Source;",
            "import wire as src; pub type Native = src::Source;",
        ] {
            fs::write(&file, source)?;
            crate::check_source_with_options(bx, &options)?;
        }
        Ok(())
    }

    #[test]
    fn constant_values_share_the_snapshot_and_preserve_typed_empty_arrays()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempdir()?;
        let file = dir.path().join("config.x");
        fs::write(
            &file,
            r#"
pub struct Item { empty: sN[129][0], flag: bool }
const ON = Item { empty: [], flag: true };
const OFF = Item { empty: [], flag: false };
pub const VALUES = ([ON, OFF], sN[129]:-2);
pub const EMPTY: u16[0] = [];
"#,
        )?;
        let (mut registry, mut data) = load("use config;", &[dir.path()])?;
        fs::remove_file(file)?;
        let values = registry.resolve_constant("config", "VALUES", &mut data)?;
        assert!(Rc::ptr_eq(
            &values,
            &registry.resolve_constant("config", "VALUES", &mut data)?
        ));
        let empty = IrValue::make_array_typed(ir::Type::Bits(129), &[])?;
        let records =
            [true, false].map(|flag| IrValue::make_tuple(&[empty.clone(), IrValue::bool(flag)]));
        let expected = IrValue::make_tuple(&[
            IrValue::make_array(&records)?,
            IrValue::make_sbits(129, -2)?,
        ]);
        assert_eq!(values.value, expected);
        assert_eq!(
            values.ty,
            Type::Tuple(vec![
                Type::array(Type::Named("config::Item".into()), 2),
                Type::Bits {
                    signed: true,
                    width: 129
                },
            ])
        );
        assert_eq!(
            registry
                .resolve_constant("config", "EMPTY", &mut data)?
                .value,
            IrValue::make_array_typed(ir::Type::Bits(16), &[])?
        );
        Ok(())
    }

    #[test]
    fn concrete_alias_reuses_its_layout_and_inferred_defaults()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempdir()?;
        fs::write(
            root.path().join("wire.x"),
            r#"pub struct Tagged<A: u32, B: u32 = {A + A}> { tag: u8 }
pub type Short = Tagged<u32:3>;
pub type Full = Tagged<u32:3, u32:6>;"#,
        )?;
        let (mut registry, mut data) = load("use wire;", &[root.path()])?;
        let expected = "wire::Tagged<u32:3, u32:6>";
        for alias in ["Short", "Full"] {
            assert_eq!(registry.resolve_named("wire", alias, &mut data)?, expected);
        }
        let witnesses = registry.type_witnesses();
        for alias in ["Short", "Full"] {
            assert_eq!(registry.resolve_named("wire", alias, &mut data)?, expected);
        }
        assert_eq!(registry.type_witnesses(), witnesses);
        assert_eq!(registry.definitions().len(), 1);
        Ok(())
    }

    #[test]
    fn unsupported_templates_only_affect_references_to_their_instances()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempdir()?;
        fs::write(
            root.path().join("formats.x"),
            r#"pub struct Format<N: u32> { value: uN[N] }
pub type Byte = Format<8>;
pub struct Small<N: u8> { value: u8 }
pub type NarrowBinding = Small<u8:2>;
struct Hidden<N: u32> { value: u8 }
pub type HiddenBinding = Hidden<2>;"#,
        )?;
        for unsupported in ["NarrowBinding", "HiddenBinding"] {
            let (mut registry, mut data) = load("use formats;", &[root.path()])?;
            assert_eq!(
                registry.resolve_named("formats", "Byte", &mut data)?,
                "formats::Format<u32:8>"
            );
            assert!(
                registry
                    .resolve_named("formats", unsupported, &mut data)
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn attributed_struct_visibility_comes_from_dslx() -> Result<(), Box<dyn std::error::Error>> {
        let root = tempdir()?;
        let source = r#"#[sv_type("hidden\npub struct Decoy")]
struct Hidden { tag: u8 }
#[sv_type("pkg::visible_t")]
pub struct Visible { tag: u8 }
pub struct Frame { hidden: Hidden, visible: Visible }"#;
        let path = root.path().join("wire.x");
        fs::write(&path, source)?;
        let paths = [root.path()];
        let (mut registry, mut data) = load("use wire;", &paths)?;
        registry.resolve_named("wire", "Frame", &mut data)?;
        let [hidden, visible, _frame] = registry.definitions() else {
            panic!("expected two nested structs and their frame")
        };
        assert!(registry.public_spelling(&hidden.name).is_err());
        assert_eq!(registry.public_spelling(&visible.name)?, "wire::Visible");
        Ok(())
    }

    #[test]
    fn snapshot_declaration_precedes_aliases_added_on_disk()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempdir()?;
        let noise = root.path().join("a_noise.x");
        let wire = root.path().join("wire.x");
        let noise_source = "struct Leaf { x: u8 }";
        let wire_source = "pub struct Leaf { x: u8 } pub struct Frame { leaf: Leaf }";
        fs::write(&noise, noise_source)?;
        fs::write(&wire, wire_source)?;
        let paths = [root.path()];
        let (mut registry, mut data) = load("use a_noise; use wire;", &paths)?;
        fs::write(noise, format!("{noise_source} pub type A = Leaf;"))?;
        fs::write(wire, format!("{wire_source} pub type A = Leaf;"))?;
        registry.resolve_named("wire", "Frame", &mut data)?;
        let [leaf, _frame] = registry.definitions() else {
            panic!("expected a nested leaf and its frame")
        };
        assert_eq!(registry.public_spelling(&leaf.name)?, "wire::Leaf");
        Ok(())
    }

    #[test]
    fn nested_snapshot_struct_keeps_its_name_when_the_export_becomes_a_different_type()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempdir()?;
        let wire = root.path().join("wire.x");
        let paths = [root.path()];
        for replacement in [
            "pub enum Leaf : u8 { ZERO = 0 }",
            "pub type Leaf = u32;",
            "pub enum Leaf { None, Some(u8), }",
        ] {
            fs::write(
                &wire,
                "pub struct Leaf { x: u8 } pub struct Frame { leaf: Leaf }",
            )?;
            let (mut registry, mut data) = load("use wire;", &paths)?;
            fs::write(&wire, replacement)?;

            registry.resolve_named("wire", "Frame", &mut data)?;
            let [leaf, _frame] = registry.definitions() else {
                panic!("expected the original Leaf and Frame layouts")
            };
            let leaf_name = leaf.name.clone();
            assert_eq!(
                registry.public_spelling(&leaf_name)?,
                "wire::Leaf",
                "{replacement}"
            );
        }
        Ok(())
    }

    #[test]
    fn multiple_named_structs_use_the_same_source_snapshot()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempdir()?;
        let path = root.path().join("wire.x");
        fs::write(
            &path,
            "pub struct First { x: u8 } pub struct Second { x: u8 }",
        )?;
        let paths = [root.path()];
        let (mut registry, mut data) = load("use wire;", &paths)?;
        fs::remove_file(path)?;
        let first = registry.resolve_named("wire", "First", &mut data)?;
        let second = registry.resolve_named("wire", "Second", &mut data)?;
        assert_ne!(first, second);
        Ok(())
    }

    #[test]
    fn a_public_alias_keeps_a_projected_structs_identity_after_source_removal()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempdir()?;
        let source = root.path().join("wire.x");
        fs::write(
            &source,
            "struct Internal { x: u8 } pub struct Outer { inner: Internal } pub type Payload = Internal;",
        )?;
        let paths = [root.path()];
        let (mut registry, mut data) = load("use wire;", &paths)?;
        fs::remove_file(source)?;
        registry.resolve_named("wire", "Outer", &mut data)?;
        let Type::Named(inner) = registry.definitions()[1].fields[0].ty.clone() else {
            panic!("expected a nominal field");
        };
        assert_eq!(registry.public_spelling(&inner)?, "wire::Payload");
        assert_eq!(registry.resolve_named("wire", "Payload", &mut data)?, inner);
        assert_eq!(registry.public_spelling(&inner)?, "wire::Payload");
        assert!(
            registry
                .resolve_named("wire", "Internal", &mut data)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn discovery_uses_dslxs_stripped_path_for_a_single_component_import()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempdir()?;
        fs::write(
            root.path().join(".x"),
            "pub struct Leaf { tag: u8 } pub struct Frame { leaf: Leaf }",
        )?;
        let paths = [root.path()];
        let (mut registry, mut data) = load("use wire;", &paths)?;
        registry.resolve_named("wire", "Frame", &mut data)?;
        let [leaf, _frame] = registry.definitions() else {
            panic!("expected a nested leaf and its frame")
        };
        assert_eq!(registry.public_spelling(&leaf.name)?, "wire::Leaf");
        Ok(())
    }

    #[test]
    fn type_only_reexport_keeps_its_nested_structs_defining_module()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempdir()?;
        let shadow = tempdir()?;
        fs::write(
            shadow.path().join("facade.x"),
            "pub struct Header { wrong: u32 }",
        )?;
        fs::write(
            root.path().join("fields.x"),
            "pub struct Leaf { x: u8 } pub struct Outer { nested: Leaf, empty: (Leaf, bool)[0] }",
        )?;
        fs::write(
            root.path().join("wire.x"),
            r#"#![feature(type_inference_v1)]
#![feature(use_syntax)]
use fields::Outer;
pub type Header = Outer;"#,
        )?;
        fs::write(
            root.path().join("facade.x"),
            "import wire; pub type Header = wire::Header;",
        )?;
        let paths = [root.path(), shadow.path()];
        let (mut registry, mut data) = load("use facade;", &paths)?;
        registry.resolve_named("facade", "Header", &mut data)?;
        let [leaf, outer] = registry.definitions() else {
            panic!("expected nested and outer struct declarations")
        };
        assert_eq!(leaf.name, "fields::Leaf");
        assert_eq!(
            outer.fields,
            [
                Param {
                    location: Default::default(),
                    name: "nested".into(),
                    ty: Type::Named(leaf.name.clone())
                },
                Param {
                    location: Default::default(),
                    name: "empty".into(),
                    ty: Type::Array {
                        element: Box::new(Type::Tuple(vec![
                            Type::Named(leaf.name.clone()),
                            Type::Bits {
                                signed: false,
                                width: 1
                            }
                        ])),
                        size: 0,
                    },
                },
            ]
        );
        Ok(())
    }
    #[test]
    fn a_tuple_field_preserves_an_enums_identity_even_if_its_name_looks_like_bits()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = tempdir()?;
        fs::write(
            root.path().join("ambig.x"),
            "pub enum u84 : u8 { Z = 0 } pub struct Envelope { item: (u84, u8) }",
        )?;
        let paths = [root.path()];
        let (mut registry, mut data) = load("use ambig;", &paths)?;
        registry.resolve_named("ambig", "Envelope", &mut data)?;
        assert_eq!(
            registry.definitions()[0].fields[0].ty,
            Type::Tuple(vec![
                Type::Enum {
                    name: "ambig::u84".into(),
                    signed: false,
                    width: 8
                },
                Type::Bits {
                    signed: false,
                    width: 8
                }
            ])
        );
        Ok(())
    }

    #[test]
    fn enum_aliases_use_the_owner_module_values_and_nominal_identity()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempdir()?;
        fs::create_dir(dir.path().join("pkg"))?;
        fs::write(
            dir.path().join("pkg/flags.x"),
            r#"
const HIGH = sN[129]:-2;
enum Hidden : sN[129] { Clear = 0, Set = HIGH }
pub type Mode = Hidden;
pub enum Empty : sN[33] {}
"#,
        )?;
        fs::write(
            dir.path().join("forward.x"),
            "import pkg.flags; pub type Forward = flags::Mode;",
        )?;
        let (mut registry, mut data) = load("use forward; use pkg::flags;", &[dir.path()])?;
        let first = registry.resolve_exported_type("forward", "Forward", &mut data)?;
        let second = registry.resolve_exported_type("pkg.flags", "Mode", &mut data)?;
        assert_eq!(first, second);
        let def = &registry.enum_definitions()[0];
        assert!(def.signed);
        assert_eq!(def.width, 129);
        assert_eq!(
            def.members["Set"].to_le_bytes(),
            [vec![254], vec![255; 15], vec![1]].concat()
        );
        assert_eq!(
            registry.resolve_exported_type("pkg.flags", "Empty", &mut data)?,
            Type::Enum {
                name: "pkg.flags::Empty".into(),
                signed: true,
                width: 33
            }
        );
        Ok(())
    }
}
