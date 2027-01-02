// SPDX-License-Identifier: Apache-2.0

//! Load BX libraries in dependency order and resolve names in their declaring
//! module.

mod declaration_order;
mod lookup;
mod names;
mod reachable;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use crate::ImportOptions;
use crate::analysis::{
    AnalysisFiles, ImportSpec, ImportedSource, ResolvedImport, SourceResolver, disk_path,
};
use crate::ast::{
    CallParametricKind, CallParametricRef, Located, LocationError, Module, ReceiverTypes,
    StructParametricKind, TestKind, UsePath,
};
use crate::check::MAX_ELABORATION_DEPTH;
use crate::import_structs::{DslxSourceLoader, NativeSession, SourceCache};
use crate::parser;
use declaration_order::DeclarationOrder;
use lookup::{BxUse, ResolvedUse, UseLookup};

pub(crate) use lookup::validate_use_path;
pub(crate) use names::{UnlinkedBlockScope, local_callee_name, mark_local_callee};

/// Resolve a use without linking or checking imported bodies.
pub(crate) fn resolve_import(
    import: &ImportSpec,
    options: &ImportOptions<'_>,
    resolver: &SourceResolver<'_>,
) -> Option<ResolvedImport> {
    let mut lookup = UseLookup::new(options);
    lookup.native.set_source_lookup(resolver);
    let (path, member) = match import {
        ImportSpec::DslxModule(subject) => (lookup.native.dslx_file(subject)?.to_owned(), None),
        ImportSpec::DslxUse(components) => lookup.native.dslx_use_file(components)?,
        ImportSpec::Bx { path, .. } => match lookup.resolve(path).ok()?? {
            ResolvedUse::Dslx { path, member } => (path, member),
            ResolvedUse::Bx(bx) => {
                let path = resolver
                    .overlay(&bx.path)
                    .map_or_else(|| disk_path(&bx.path), |file| file.path.to_owned());
                (path, bx.member)
            }
        },
    };
    Some(ResolvedImport { path, member })
}

/// Return the dotted module name and local item name encoded by the BX linker.
///
/// Root declarations and ordinary source spellings have no linker prefix and
/// return `None`. Keep using the linked name as the key for declaration lookup.
pub fn library_item(name: &str) -> Option<(&str, &str)> {
    name.strip_prefix("$bx$")?.split_once('$')
}

/// The module that owns a linked declaration, or None for the root.
pub(crate) fn library_subject(name: &str) -> Option<&str> {
    library_item(name).map(|(subject, _)| subject)
}

fn qualified(subject: Option<&str>, name: &str) -> String {
    subject.map_or_else(|| name.to_owned(), |s| format!("$bx${s}${name}"))
}

pub(crate) fn zero_binding(owner: &str) -> String {
    qualified(library_subject(owner), "zero!")
}

pub(crate) const BUILTIN_MAP: &str = "$builtin$map";

/// A public declaration and the information required to parse its call syntax.
#[derive(Clone)]
struct Export {
    name: String,
    parametrics: Vec<CallParametricKind>,
    can_qualify_member: bool,
    is_struct: bool,
    overrides_zero_builtin: bool,
    struct_params: Vec<StructParametricKind>,
}

impl Export {
    /// Determine how the parser reads type and value arguments to this export.
    fn call_grammar(&self) -> parser::CallArgumentGrammar {
        parser::CallArgumentGrammar::from_formals(
            self.parametrics
                .iter()
                .map(|k| *k == CallParametricKind::Type),
        )
    }

    /// Qualify members of enums and aliases, and defer struct member lookup in
    /// compile-time branches.
    fn reference(&self, member: Option<&str>, in_const_arm: bool) -> Option<String> {
        match member {
            None => Some(self.name.clone()),
            Some(member) if self.can_qualify_member || in_const_arm && self.is_struct => {
                Some(format!("{}::{member}", self.name))
            }
            Some(_) => None,
        }
    }
}

/// Public members of one physical BX file, shared by all incoming imports.
struct Library {
    subject: String,
    exports: BTreeMap<String, Export>,
    /// Longest BX import path starting here, including this library.
    depth: usize,
}

enum Binding {
    Module(Rc<Library>),
    Member(Export),
    Dslx(String),
}

/// The callable that can shadow a typed zero in this source file.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ZeroBinding {
    Intrinsic,
    BxFunction,
    ExternOrDslx,
}

/// Syntax that distinguishes enum values, named callees, and builtin fallbacks.
#[derive(Clone, Copy)]
enum ReferenceKind<'a> {
    Name,
    Value,
    Builtin(&'a str),
}

/// Bindings available in one file before its declarations are linked together.
struct Names<'m> {
    subject: Option<String>,
    order: Option<DeclarationOrder>,
    receivers: ReceiverTypes<'m>,
    /// The unlinked checker handles ordinary binding errors on the original
    /// AST.
    verification_only: bool,
    zero_binding: ZeroBinding,
    definitions: BTreeSet<String>,
    /// The checker resolves alias members against the underlying enum or bit
    /// type.
    enums_or_aliases: BTreeSet<String>,
    structs: BTreeSet<String>,
    /// Native type names needed to disambiguate calls in an AST parsed without
    /// access to its import graph.
    native_type_names: BTreeSet<String>,
    type_structs: BTreeMap<String, Vec<StructParametricKind>>,
    templates: BTreeMap<String, Vec<CallParametricKind>>,
    uses: BTreeMap<String, Binding>,
    positions: BTreeMap<String, usize>,
}

impl<'m> Names<'m> {
    fn new(
        module: &Module,
        subject: Option<&str>,
        uses: BTreeMap<String, Binding>,
    ) -> Result<Self, String> {
        let mut definitions = BTreeSet::new();
        for name in module
            .structs
            .iter()
            .map(|d| &d.name)
            .chain(module.enums.iter().map(|d| &d.name))
            .chain(module.type_aliases.iter().map(|d| &d.name))
            .chain(module.functions.iter().map(|d| &d.name))
            .chain(module.constants.iter().map(|d| &d.name))
            .chain(module.blocks.iter().map(|d| &d.name))
            .chain(module.externs.iter().map(|d| &d.name))
            .chain(module.extern_blocks.iter().map(|d| &d.name))
        {
            if name.contains('$') {
                return Err(format!("invalid source declaration name '{name}'"));
            }
            if uses.contains_key(name) || !definitions.insert(name.clone()) {
                return Err(format!("duplicate name '{name}'"));
            }
        }
        for f in &module.externs {
            if let Some((head, _)) = f.name.split_once("::")
                && uses.contains_key(head)
            {
                return Err(format!(
                    "extern fn '{}' conflicts with use binding '{head}'",
                    f.name
                ));
            }
        }
        let mut templates = BTreeMap::new();
        for f in &module.functions {
            if f.has_inferred_parametrics() || !f.callback_params.is_empty() {
                templates.insert(
                    f.name.clone(),
                    f.all_parametric_bindings()
                        .map(CallParametricRef::kind)
                        .collect(),
                );
            }
        }
        for b in &module.blocks {
            if !b.type_params.is_empty()
                || !b.value_parametrics.is_empty()
                || !b.callback_params.is_empty()
            {
                templates.insert(
                    b.name.clone(),
                    b.all_parametric_bindings()
                        .map(CallParametricRef::kind)
                        .collect(),
                );
            }
        }
        let positions: BTreeMap<_, _> = module
            .declaration_order
            .iter()
            .enumerate()
            .map(|(i, name)| (name.clone(), i))
            .collect();

        let zero_binding = if module.functions.iter().any(|f| f.name == "zero!")
            || matches!(uses.get("zero!"), Some(Binding::Member(export)) if export.overrides_zero_builtin)
        {
            ZeroBinding::BxFunction
        } else if module.externs.iter().any(|f| f.name == "zero!")
            || matches!(uses.get("zero!"), Some(Binding::Dslx(_)))
        {
            ZeroBinding::ExternOrDslx
        } else {
            ZeroBinding::Intrinsic
        };
        Ok(Self {
            subject: subject.map(str::to_owned),
            order: None,
            receivers: ReceiverTypes::default(),
            verification_only: false,
            zero_binding,
            definitions,
            enums_or_aliases: module
                .enums
                .iter()
                .map(|d| d.name.clone())
                .chain(module.type_aliases.iter().map(|d| d.name.clone()))
                .collect(),
            structs: module.structs.iter().map(|d| d.name.clone()).collect(),
            native_type_names: BTreeSet::new(),
            type_structs: module
                .structs
                .iter()
                .filter(|d| !d.type_params.is_empty())
                .map(|d| {
                    (
                        d.name.clone(),
                        d.parametric_bindings().map(|p| p.kind()).collect(),
                    )
                })
                .collect(),
            templates,
            uses,
            positions,
        })
    }

    /// Enable source-reference collection only for the initial pass over an
    /// opted-in file. Subsequent elaboration uses the ordinary namespace.
    fn for_source(
        module: &'m Module,
        library: Option<&BxUse>,
        uses: BTreeMap<String, Binding>,
    ) -> Result<Self, String> {
        let mut names = Self::new(module, library.map(|lib| lib.subject.as_str()), uses)?;
        if module.require_define_before_use {
            names.order = Some(DeclarationOrder::new(module, &names, library)?);
            names.receivers = ReceiverTypes::new(module);
        }
        Ok(names)
    }

    fn declared(&self, name: &str) -> String {
        qualified(self.subject.as_deref(), name)
    }

    /// Look up the formals under the spelling used in this source file.
    fn parametrics(&self, name: &str) -> &[CallParametricKind] {
        if let Some((head, member)) = name.split_once("::")
            && let Some(Binding::Module(library)) = self.uses.get(head)
            && let Some(export) = library.exports.get(member)
        {
            &export.parametrics
        } else if let Some(Binding::Member(export)) = self.uses.get(name) {
            &export.parametrics
        } else {
            self.templates.get(name).map(Vec::as_slice).unwrap_or(&[])
        }
    }

    /// Record a use only after ordinary resolution selects a declaration or
    /// import from this file. Builtins and lexical binders have no position.
    fn record_reference(
        &self,
        owner: Option<&str>,
        binding: &str,
        spelling: &str,
        native_builtin: Option<&str>,
    ) {
        if let (Some(order), Some(owner)) = (&self.order, owner) {
            let owner_position = self.positions[owner];
            if owner_position < self.positions[binding] {
                order.record(owner_position, owner, spelling, native_builtin);
            }
        }
    }

    /// An unresolved name has no declaration-order edge. During a standalone
    /// verification walk, leave its ordinary diagnostic to the checker, which
    /// may defer checking a template body until instantiation.
    fn unresolved(&self, name: &str, diagnostic: String) -> Result<String, String> {
        if self.verification_only {
            Ok(name.to_owned())
        } else {
            Err(diagnostic)
        }
    }

    /// Resolve one free reference in the original source namespace. The
    /// owner identifies the declaration being verified and does not affect
    /// visibility at the lookup site.
    fn resolve(
        &self,
        name: &str,
        at: Option<usize>,
        owner: Option<&str>,
        kind: ReferenceKind<'_>,
        in_const_arm: bool,
    ) -> Result<String, String> {
        if name.contains('$') {
            return self.unresolved(name, format!("invalid source reference '{name}'"));
        }
        let (head, member) = name
            .split_once("::")
            .map_or((name, None), |(h, m)| (h, Some(m)));
        let visible = at
            .zip(self.positions.get(head))
            .is_none_or(|(at, &pos)| pos <= at);
        let builtin = name == "map" || crate::check::is_call_builtin(name);
        if let Some(binding) = self.uses.get(head) {
            if !visible {
                // A later use does not hide an earlier builtin reference.
                if builtin {
                    return Ok(format!("{}{name}", crate::check::BUILTIN_PREFIX));
                }
                self.record_reference(owner, head, name, None);
                return self.unresolved(
                    name,
                    format!("use binding '{head}' is declared later in the module"),
                );
            }
            let native_builtin = match (kind, binding) {
                (ReferenceKind::Builtin(_), Binding::Dslx(alias)) => Some(alias.as_str()),
                _ => None,
            };
            self.record_reference(owner, head, name, native_builtin);
            return match (binding, member) {
                (Binding::Module(lib), Some(m)) => {
                    let (name, member) = m
                        .split_once("::")
                        .map_or((m, None), |(name, member)| (name, Some(member)));
                    lib.exports
                        .get(name)
                        .and_then(|e| e.reference(member, in_const_arm))
                        .ok_or_else(|| {
                            format!("unknown or private BX member '{}::{m}'", lib.subject)
                        })
                }
                (Binding::Module(_), None) => Err(format!(
                    "use binding '{head}' names a BX module and requires a member"
                )),
                (Binding::Member(e), member) => {
                    e.reference(member, in_const_arm).ok_or_else(|| {
                        format!("use binding '{head}' is a BX member and cannot qualify '{name}'")
                    })
                }
                (Binding::Dslx(alias), Some(m)) => Ok(format!("{alias}::{m}")),
                (Binding::Dslx(alias), None) => Ok(alias.clone()),
            };
        }
        if self.definitions.contains(name) && (visible || !builtin) {
            // A qualified extern and an enum member may have the same
            // spelling. A value expression resolves to the enum member.
            let binding = if matches!(kind, ReferenceKind::Value)
                && member.is_some()
                && self.enums_or_aliases.contains(head)
            {
                head
            } else {
                name
            };
            self.record_reference(owner, binding, name, None);
            return Ok(self.declared(name));
        }
        if let Some(member) = member
            && (self.enums_or_aliases.contains(head) || in_const_arm && self.structs.contains(head))
        {
            self.record_reference(owner, head, name, None);
            return Ok(format!("{}::{member}", self.declared(head)));
        }
        if let Some(subject) = &self.subject {
            if builtin {
                return Ok(format!("{}{name}", crate::check::BUILTIN_PREFIX));
            }
            if name == "zero!" {
                return Ok(self.declared(name));
            }
            return Err(format!("unknown name '{name}' in BX module '{subject}'"));
        }
        Ok(match kind {
            ReferenceKind::Builtin(fallback) => fallback,
            ReferenceKind::Name | ReferenceKind::Value => name,
        }
        .to_owned())
    }
}

/// Source location and file-wide attributes of one BX library in the linked
/// graph.
pub(crate) struct LibraryModuleInfo {
    pub path: PathBuf,
    pub allow_block_reset_signal: bool,
    pub require_block_timing: bool,
    pub require_define_before_use: bool,
}

/// The checked frontend consumes a single declaration graph. Each DSLX use
/// retains its original path as well as its binding in that graph.
#[derive(Default)]
pub(crate) struct LinkedSources {
    pub module: Module,
    pub dslx_bindings: Vec<String>,
    /// Source information for diagnostics, keyed by the logical module name.
    pub library_modules: BTreeMap<String, LibraryModuleInfo>,
    /// Direct BX member imports that shadow the zero intrinsic at a
    /// declaration.
    pub zero_uses: BTreeMap<String, String>,
}

/// BX declarations and the DSLX source snapshot used to parse their calls.
pub(crate) struct SourceImports<'a> {
    pub(crate) declaration_orders: Vec<DeclarationOrder>,
    pub libraries: Option<LinkedSources>,
    pub native: DslxSourceLoader<'a>,
    pub native_session: Option<&'a mut NativeSession>,
}

/// An imported file awaiting resolution of its uses before its body is parsed.
struct LibrarySource {
    target: BxUse,
    canonical_path: PathBuf,
    binding: String,
    text: String,
    uses: Vec<UsePath>,
}

/// The remaining uses and completed bindings of one active module. The root
/// has no incoming import or file identity.
struct PendingModule {
    source: Option<LibrarySource>,
    uses: std::vec::IntoIter<UsePath>,
    bindings: BTreeMap<String, Binding>,
    depth: usize,
}

impl PendingModule {
    fn new(source: Option<LibrarySource>, uses: Vec<UsePath>) -> Self {
        Self {
            source,
            uses: uses.into_iter(),
            bindings: BTreeMap::new(),
            depth: 1,
        }
    }

    /// Bind a completed child and include its entire subtree in the depth.
    fn bind_library(
        &mut self,
        leaf: String,
        target: &BxUse,
        library: Rc<Library>,
    ) -> Result<(), String> {
        self.depth = self.depth.max(1 + library.depth);
        let binding = if let Some(member) = &target.member {
            let export = library.exports.get(member).ok_or_else(|| {
                format!(
                    "unknown or private BX member '{}::{member}'",
                    target.subject
                )
            })?;
            Binding::Member(export.clone())
        } else {
            Binding::Module(library)
        };
        self.bindings.insert(leaf, binding);
        Ok(())
    }
}

impl BxUse {
    fn context(&self, error: String) -> String {
        format!(
            "BX import '{}' ({}): {error}",
            self.subject,
            self.path.display()
        )
    }
}

/// A source snapshot and traversal state for one check or compilation.
struct Graph<'a> {
    retain_sources: bool,
    lookup: UseLookup<'a>,
    analysis: Option<&'a AnalysisFiles<'a>>,
    loaded: BTreeMap<PathBuf, Rc<Library>>,
    linked: LinkedSources,
    declaration_orders: Vec<DeclarationOrder>,
}

impl<'a> Graph<'a> {
    fn new(options: &'a ImportOptions<'a>, analysis: Option<&'a AnalysisFiles<'a>>) -> Self {
        let mut lookup = UseLookup::new(options);
        if let Some(analysis) = analysis {
            lookup.native.set_source_lookup(analysis);
        }
        Self {
            lookup,
            analysis,
            retain_sources: false,
            loaded: BTreeMap::new(),
            linked: LinkedSources::default(),
            declaration_orders: Vec::new(),
        }
    }

    /// Load each library after its dependencies, in source use order.
    fn bindings(&mut self, uses: Vec<UsePath>) -> Result<BTreeMap<String, Binding>, String> {
        let mut pending = vec![PendingModule::new(None, uses)];
        self.walk_imports(&mut pending).map_err(|error| {
            if let Some(analysis) = self.analysis
                && let Some(source) = pending.last().and_then(|m| m.source.as_ref())
            {
                analysis.record_error(&source.target.path, &error);
            }
            pending
                .iter()
                .rev()
                .filter_map(|m| m.source.as_ref())
                .fold(error, |e, source| source.target.context(e))
        })
    }

    /// Keep suspended importers on the heap while parsing each dependency.
    fn walk_imports(
        &mut self,
        pending: &mut Vec<PendingModule>,
    ) -> Result<BTreeMap<String, Binding>, String> {
        loop {
            let active_depth = pending.len() - 1;
            let current = pending.last_mut().expect("root is pending");
            let Some(path) = current.uses.next() else {
                let done = pending.pop().expect("current module");
                let Some(source) = done.source else {
                    return Ok(done.bindings);
                };
                let library = self
                    .finish_library(
                        &source.target,
                        source.text,
                        &source.uses,
                        done.bindings,
                        done.depth,
                    )
                    .map_err(|e| {
                        if let Some(analysis) = self.analysis {
                            analysis.record_error(&source.target.path, &e);
                        }
                        source.target.context(e)
                    })?;
                let library = Rc::new(library);
                self.loaded
                    .insert(source.canonical_path, Rc::clone(&library));
                pending.last_mut().expect("library importer").bind_library(
                    source.binding,
                    &source.target,
                    library,
                )?;
                continue;
            };
            let target = self.lookup.resolve(&path)?;
            let leaf = path.binding().expect("validated use").to_owned();
            if current.bindings.contains_key(&leaf) {
                return Err(format!("duplicate use binding '{leaf}'"));
            }
            let Some(ResolvedUse::Bx(mut target)) = target else {
                let subject = current.source.as_ref().map(|s| s.target.subject.as_str());
                let alias = qualified(subject, &leaf);
                current.bindings.insert(leaf, Binding::Dslx(alias));
                continue;
            };
            let overlay = self
                .analysis
                .and_then(|analysis| analysis.resolver.overlay(&target.path));
            let canonical_path = if let Some(file) = &overlay {
                target.path = file.path.to_owned();
                file.identity.to_owned()
            } else {
                if self.analysis.is_some() {
                    target.path = disk_path(&target.path);
                }
                fs::canonicalize(&target.path)
                    .map_err(|e| format!("BX import '{}': {e}", target.path.display()))?
            };
            let cached = self.loaded.get(&canonical_path);
            if cached.is_none()
                && let Some(start) = pending.iter().position(|m| {
                    m.source
                        .as_ref()
                        .is_some_and(|s| s.canonical_path == canonical_path)
                })
            {
                let cycle = pending[start..]
                    .iter()
                    .filter_map(|m| m.source.as_ref())
                    .map(|s| s.target.subject.as_str())
                    .chain([target.subject.as_str()])
                    .collect::<Vec<_>>()
                    .join(" -> ");
                return Err(format!("cyclic BX import: {cycle}"));
            }
            if active_depth + cached.map_or(1, |lib| lib.depth) > MAX_ELABORATION_DEPTH {
                return Err(format!(
                    "BX import depth exceeds {MAX_ELABORATION_DEPTH} at '{}'",
                    target.subject
                ));
            }
            if let Some(library) = cached {
                pending.last_mut().expect("library importer").bind_library(
                    leaf,
                    &target,
                    Rc::clone(library),
                )?;
                continue;
            }
            let text = match overlay {
                Some(file) => file.text.to_owned(),
                None => fs::read_to_string(&canonical_path)
                    .map_err(|e| target.context(e.to_string()))?,
            };
            let uses = match parser::module_uses(&text) {
                Ok(uses) => uses,
                Err(error) => {
                    let message = self.syntax_error(error, Some(&target.path));
                    if let Some(analysis) = self.analysis {
                        // The use scan failed before finish_library could
                        // capture the diagnostic text. Recover the prefix
                        // without assuming any imported signatures.
                        let parsed = parser::parse_module_with_locations(&text);
                        analysis.remember_source(&target.path, ImportedSource { text, parsed });
                    }
                    return Err(target.context(message));
                }
            };
            pending.push(PendingModule::new(
                Some(LibrarySource {
                    target,
                    canonical_path,
                    binding: leaf,
                    text,
                    uses: uses.clone(),
                }),
                uses,
            ));
        }
    }

    /// Parse and link a file after all its imported template signatures exist.
    fn finish_library(
        &mut self,
        target: &BxUse,
        text: String,
        uses: &[UsePath],
        bindings: BTreeMap<String, Binding>,
        depth: usize,
    ) -> Result<Library, String> {
        let grammar = self.import_grammar(&text, uses, &bindings)?;
        if let Some(analysis) = self.analysis {
            let mut parsed = parse_located_module(&text, analysis, Some(target), |_| Some(grammar));
            let result = match &mut parsed {
                Ok(tree) => self.link_library(&mut tree.value, target, bindings, depth),
                Err(error) => Err(error.message.clone()),
            };
            analysis.remember_source(&target.path, ImportedSource { text, parsed });
            result
        } else {
            let mut module = parser::parse_with_grammar(&text, grammar, self.retain_sources)?;
            self.link_library(&mut module, target, bindings, depth)
        }
    }

    /// Link a copy of the declarations, preserving the original spellings for
    /// source queries in the importing root's namespace.
    fn link_library(
        &mut self,
        module: &mut Module,
        target: &BxUse,
        bindings: BTreeMap<String, Binding>,
        depth: usize,
    ) -> Result<Library, String> {
        for function in &mut module.functions {
            if let Some((file, _)) = &mut function.source {
                file.path = Some(target.path.clone());
            }
        }
        for block in &mut module.blocks {
            if let Some(block_source) = &mut block.source {
                block_source.file.path = Some(target.path.clone());
            }
        }
        let names = Names::for_source(module, Some(target), bindings)?;
        let exports = module
            .structs
            .iter()
            .map(|d| (&d.name, d.public))
            .chain(module.enums.iter().map(|d| (&d.name, d.public)))
            .chain(module.type_aliases.iter().map(|d| {
                // DSLX permits a declaration named self, but a qualified
                // type reference requires an identifier after the separator.
                (&d.name, d.public && parser::is_use_identifier(&d.name))
            }))
            .chain(module.constants.iter().map(|d| (&d.name, d.public)))
            .chain(module.functions.iter().map(|d| (&d.name, d.public)))
            .chain(module.blocks.iter().map(|d| (&d.name, d.public)))
            .filter(|(_, public)| *public)
            .map(|(name, _)| {
                (
                    name.clone(),
                    Export {
                        name: names.declared(name),
                        parametrics: names.parametrics(name).to_vec(),
                        can_qualify_member: names.enums_or_aliases.contains(name),
                        is_struct: names.structs.contains(name),
                        overrides_zero_builtin: name == "zero!"
                            && names.zero_binding == ZeroBinding::BxFunction,
                        struct_params: names.type_structs.get(name).cloned().unwrap_or_default(),
                    },
                )
            })
            .collect();
        self.append(module, &names)?;
        self.declaration_orders.extend(names.order);
        self.linked.library_modules.insert(
            target.subject.clone(),
            LibraryModuleInfo {
                path: target.path.clone(),
                allow_block_reset_signal: module.allow_block_reset_signal,
                require_block_timing: module.require_block_timing,
                require_define_before_use: module.require_define_before_use,
            },
        );
        Ok(Library {
            subject: target.subject.clone(),
            exports,
            depth,
        })
    }

    /// Append definitions in dependency order while preserving order within a
    /// file.
    fn append(&mut self, source: &Module, names: &Names) -> Result<(), String> {
        let mut m = names::qualify(source, names)?;
        if let Some(Binding::Member(export)) = names.uses.get("zero!") {
            let use_pos = names.positions.get("zero!").copied();
            for (owner, block) in source
                .functions
                .iter()
                .map(|d| (&d.name, false))
                .chain(source.constants.iter().map(|d| (&d.name, false)))
                .chain(source.const_asserts.keys().map(|label| (label, false)))
                .chain(source.enums.iter().map(|d| (&d.name, false)))
                .chain(source.structs.iter().map(|d| (&d.name, false)))
                .chain(source.type_aliases.iter().map(|d| (&d.name, false)))
                .chain(source.externs.iter().map(|d| (&d.name, false)))
                .chain(source.extern_blocks.iter().map(|d| (&d.name, false)))
                .chain(source.blocks.iter().map(|d| (&d.name, true)))
                .chain(
                    source
                        .invariants
                        .iter()
                        .filter(|_| names.subject.is_none())
                        .map(|i| (&i.block.name, true)),
                )
                .chain(
                    source
                        .tests
                        .iter()
                        .filter(|_| names.subject.is_none())
                        .map(|t| (&t.name, t.kind == TestKind::Block)),
                )
            {
                if block && !export.can_qualify_member
                    || use_pos
                        .zip(names.positions.get(owner))
                        .is_none_or(|(u, &d)| u <= d)
                {
                    self.linked
                        .zero_uses
                        .insert(names.declared(owner), export.name.clone());
                }
            }
        }
        let linked = &mut self.linked.module;
        linked.declaration_allowances.extend(
            source
                .declaration_allowances
                .iter()
                .map(|(name, allowances)| (names.declared(name), allowances.clone())),
        );
        for path in &source.uses {
            if let Some(Binding::Dslx(alias)) =
                names.uses.get(path.binding().expect("validated use"))
            {
                linked.uses.push(path.clone());
                self.linked.dslx_bindings.push(alias.clone());
            }
        }
        for name in &source.declaration_order {
            match names.uses.get(name) {
                Some(Binding::Dslx(alias)) => linked.declaration_order.push(alias.clone()),
                Some(_) => { /* BX use visibility was checked in its source module. */ }
                None if names.subject.is_none()
                    || names.definitions.contains(name)
                    || source.const_asserts.contains_key(name) =>
                {
                    linked.declaration_order.push(names.declared(name));
                }
                None => { /* Imported test declarations do not enter the linked module. */ }
            }
        }
        if source.declaration_order.is_empty() {
            linked.declaration_order.extend(
                m.enums
                    .iter()
                    .map(|d| d.name.clone())
                    .chain(m.externs.iter().map(|d| d.name.clone()))
                    .chain(m.constants.iter().map(|d| d.name.clone()))
                    .chain(m.structs.iter().map(|d| d.name.clone()))
                    .chain(m.type_aliases.iter().map(|d| d.name.clone()))
                    .chain(m.functions.iter().map(|d| d.name.clone())),
            );
            linked
                .declaration_order
                .extend(m.const_asserts.keys().cloned());
        }
        linked.structs.append(&mut m.structs);
        linked
            .overwritten_literal_types
            .append(&mut m.overwritten_literal_types);
        linked.type_aliases.append(&mut m.type_aliases);
        linked.enums.append(&mut m.enums);
        linked.constants.append(&mut m.constants);
        linked.const_asserts.append(&mut m.const_asserts);
        linked.externs.append(&mut m.externs);
        linked.functions.append(&mut m.functions);
        linked.extern_blocks.append(&mut m.extern_blocks);
        linked.blocks.append(&mut m.blocks);
        Ok(())
    }

    /// Imported declarations distinguish calls from comparisons, type arguments
    /// from values, and a slice bound from a literal annotation in `x[A:4]`.
    fn import_grammar(
        &mut self,
        source: &str,
        uses: &[UsePath],
        bindings: &BTreeMap<String, Binding>,
    ) -> Result<parser::ImportGrammar, String> {
        let mut names = BTreeMap::new();
        let mut bx_member_templates = BTreeSet::new();
        let mut type_structs = BTreeMap::new();
        let mut unresolved = BTreeSet::new();
        if source.contains('<')
            || source.contains('[')
            || (source.contains("to_bits") || source.contains("from_bits")) && source.contains("::")
        {
            for path in uses {
                let head = path.binding().expect("validated use");
                match &bindings[head] {
                    Binding::Member(e) => {
                        if !e.parametrics.is_empty() {
                            bx_member_templates.insert(head.to_owned());
                            names.insert(head.to_owned(), e.call_grammar());
                        }
                        if e.is_struct || e.can_qualify_member {
                            type_structs.insert(head.to_owned(), e.struct_params.clone());
                        }
                    }
                    Binding::Module(lib) => {
                        for (member, export) in &lib.exports {
                            if !export.parametrics.is_empty() {
                                names.insert(format!("{head}::{member}"), export.call_grammar());
                            }
                            if export.is_struct || export.can_qualify_member {
                                type_structs.insert(
                                    format!("{head}::{member}"),
                                    export.struct_params.clone(),
                                );
                            }
                        }
                    }
                    Binding::Dslx(_) => {
                        let found = self.lookup.native.parser_bindings(
                            path,
                            &mut names,
                            &mut type_structs,
                        )?;
                        if !found && self.analysis.is_some() {
                            unresolved.insert(head.to_owned());
                        }
                    }
                }
            }
        }
        Ok(parser::ImportGrammar {
            templates: names,
            bx_member_templates,
            type_structs,
            unresolved,
            native_map_import: matches!(bindings.get("map"), Some(Binding::Dslx(_))),
        })
    }

    fn syntax_error(&self, error: parser::SyntaxError, file: Option<&Path>) -> String {
        if let Some(analysis) = self.analysis {
            analysis.record_diagnostic(error.source_diagnostic(file.unwrap_or(analysis.root)));
        }
        error.into()
    }

    /// Collect source references before BX imports lose their local spellings.
    fn finish(
        mut self,
        root: &Module,
        bindings: BTreeMap<String, Binding>,
        include_tests: bool,
        native_type_names: BTreeSet<String>,
    ) -> Result<SourceImports<'a>, String> {
        let linked = !self.loaded.is_empty();
        if linked || root.require_define_before_use {
            let mut names = Names::for_source(root, None, bindings)?;
            names.native_type_names = native_type_names;
            if linked {
                self.append(root, &names)?;
            } else {
                // Verify the unlinked root using the same lexical walk. The
                // checker consumes the original AST exactly as it normally
                // does.
                names.verification_only = true;
                names::qualify(root, &names)?;
            }
            if include_tests {
                let tests = names::qualify_tests(root, &names)?;
                let invariants = names::qualify_invariants(root, &names)?;
                if linked {
                    self.linked.module.tests = tests;
                    self.linked.module.invariants = invariants;
                }
            }
            self.declaration_orders.extend(names.order);
        }
        Ok(SourceImports {
            libraries: linked.then_some(self.linked),
            native: self.lookup.native,
            native_session: None,
            declaration_orders: self.declaration_orders,
        })
    }
}

/// Resolve a parsed module's BX libraries, leaving pure DSLX import graphs on
/// the existing checker path.
pub(crate) fn link<'a>(
    module: &Module,
    options: &'a ImportOptions<'a>,
) -> Result<SourceImports<'a>, String> {
    let mut graph = Graph::new(options, None);
    let bindings = graph.bindings(module.uses.clone())?;
    // parse_module has no import snapshot. A bare native type can still be
    // an Expr::Name when this AST reaches the qualification pass.
    let mut native_types = BTreeMap::new();
    if !graph.loaded.is_empty() || module.require_define_before_use {
        for path in &module.uses {
            if matches!(
                bindings.get(path.binding().expect("validated use")),
                Some(Binding::Dslx(_))
            ) {
                graph.lookup.native.parser_bindings(
                    path,
                    &mut BTreeMap::new(),
                    &mut native_types,
                )?;
            }
        }
    }
    graph.finish(
        module,
        bindings,
        /* include_tests= */ false,
        native_types.into_keys().collect(),
    )
}

impl Graph<'_> {
    /// Parse the caller using the template signatures from this import
    /// snapshot.
    fn parse_root(&mut self, source: &str) -> Result<(Module, BTreeMap<String, Binding>), String> {
        if !source.contains("use") {
            let module = parser::parse_module_tracking(source, self.retain_sources)?;
            return Ok((module, BTreeMap::new()));
        }
        let uses = parser::module_uses(source).map_err(|e| self.syntax_error(e, None))?;
        let bindings = self.bindings(uses.clone())?;
        let grammar = self.import_grammar(source, &uses, &bindings)?;
        let module = parser::parse_with_grammar(source, grammar, self.retain_sources)?;
        Ok((module, bindings))
    }
}

/// Resolve imported template signatures before parsing the caller's
/// expressions.
pub(crate) fn parse_source(source: &str, options: &ImportOptions<'_>) -> Result<Module, String> {
    Graph::new(options, None)
        .parse_root(source)
        .map(|(module, _)| module)
}

/// Parse and resolve the caller against the same BX library snapshot.
pub(crate) fn read<'a>(
    source: &str,
    options: &'a ImportOptions<'a>,
    retain_sources: bool,
) -> Result<(Module, SourceImports<'a>), String> {
    let mut graph = Graph::new(options, None);
    graph.retain_sources = retain_sources;
    read_root(source, graph, false)
}

/// Attach the snapshot before resolving BX vs DSLX uses or parsing any
/// imported template arguments.
pub(crate) fn read_in_session<'a>(
    source: &str,
    options: &'a ImportOptions<'a>,
    sources: &'a mut SourceCache,
    native: &'a mut NativeSession,
) -> Result<(Module, SourceImports<'a>), String> {
    let mut graph = Graph::new(options, None);
    graph.lookup.native.set_source_cache(sources);
    let (module, mut imports) = read_root(source, graph, false)?;
    imports.native_session = Some(native);
    Ok((module, imports))
}

/// Keep statement spans under the qualified names used by checking, while
/// the source locations and AST retain their local spellings.
fn parse_located_module(
    source: &str,
    analysis: &AnalysisFiles<'_>,
    target: Option<&BxUse>,
    resolve: impl FnOnce(&[UsePath]) -> Option<parser::ImportGrammar>,
) -> Result<Located<Module>, LocationError> {
    let path = target.map_or(analysis.root, |t| t.path.as_path());
    let tree = parser::parse_module_diagnostic(source, resolve, |error| {
        analysis.record_diagnostic(error.source_diagnostic(path));
    })?;
    let subject = target.map(|t| t.subject.as_str());
    analysis.body_spans.borrow_mut().extend(
        tree.value
            .body_spans
            .into_iter()
            .map(|(owner, spans)| (qualified(subject, &owner), spans)),
    );
    Ok(Located {
        value: tree.value.module,
        locations: tree.locations,
    })
}

/// Linking may fail independently of parsing the root source.
pub(crate) struct ParsedRoot<'a> {
    pub(crate) parsed: Located<Module>,
    pub(crate) imports: Result<SourceImports<'a>, String>,
}

/// Resolve imports during the root parser's binding scan. Even when a
/// dependency is broken, parse the root once with provisional syntax.
pub(crate) fn read_for_analysis<'a>(
    source: &str,
    options: &'a ImportOptions<'a>,
    analysis: &'a AnalysisFiles<'a>,
) -> Result<ParsedRoot<'a>, LocationError> {
    let mut graph = Graph::new(options, Some(analysis));
    let mut bindings = Ok(BTreeMap::new());
    let parsed = parse_located_module(source, analysis, None, |uses| {
        let mut grammar = None;
        bindings = graph.bindings(uses.to_vec()).and_then(|resolved| {
            analysis.mark_uses_scanned();
            grammar = Some(graph.import_grammar(source, uses, &resolved)?);
            Ok(resolved)
        });
        if let Err(error) = &bindings {
            // Give the import failure precedence over any provisional syntax
            // error.
            analysis.record_error(analysis.root, error);
        }
        grammar
    })?;
    let imports =
        bindings.and_then(|bindings| graph.finish(&parsed.value, bindings, false, BTreeSet::new()));
    Ok(ParsedRoot { parsed, imports })
}

/// Resolve the root's test bodies in their original import and declaration
/// scope.
pub(crate) fn read_for_tests<'a>(
    source: &str,
    options: &'a ImportOptions<'a>,
) -> Result<(Module, SourceImports<'a>), String> {
    read_root(source, Graph::new(options, None), true)
}

/// Parse and link one source snapshot for compilation or test execution.
fn read_root<'a>(
    source: &str,
    mut graph: Graph<'a>,
    include_tests: bool,
) -> Result<(Module, SourceImports<'a>), String> {
    let (mut module, bindings) = graph.parse_root(source)?;
    if include_tests {
        for (name, types) in module
            .tests
            .iter()
            .map(|t| (&t.name, &t.overwritten_literal_types))
            .chain(
                module
                    .invariants
                    .iter()
                    .map(|i| (&i.block.name, &i.overwritten_literal_types)),
            )
        {
            if !types.is_empty() {
                module
                    .overwritten_literal_types
                    .insert(name.clone(), types.clone());
            }
        }
    }
    let imports = graph.finish(&module, bindings, include_tests, BTreeSet::new())?;
    Ok((module, imports))
}

/// Render internal module-qualified symbols using BX source spelling.
pub(crate) fn diagnostic(message: String) -> String {
    diagnostic_in_module(message, None)
}

/// A diagnostic shown on its own file uses local spellings for declarations
/// from that module. Keep qualifications for declarations from other modules.
pub(crate) fn diagnostic_in_module(message: String, current: Option<&str>) -> String {
    if !message.contains("$bx$") {
        return message;
    }
    let mut parts = message.split("$bx$");
    let mut out = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        if let Some((subject, rest)) = part.split_once('$') {
            if current != Some(subject) {
                out.push_str(&subject.replace('.', "::"));
                out.push_str("::");
            }
            out.push_str(rest);
        } else {
            out.push_str("$bx$");
            out.push_str(part);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::fs;
    use std::thread;

    use tempfile::tempdir;

    use super::{
        ImportOptions, MAX_ELABORATION_DEPTH, Names, names, parse_source, read, read_for_tests,
    };
    use crate::ast::{BinaryOp, BindingPattern, Expr, ScopeStatement, Stmt, TestStmtKind, Type};

    #[test]
    fn qualification_preserves_library_let_name_tokens() -> Result<(), String> {
        let source = r#"
pub fn copy(x: u8) -> u8 { let y = x; y }
pub block relay(clk, x: u8) -> u8 { let y = copy(x); y }
"#;
        let parsed = crate::parse_module_with_locations(source)?;
        let names = Names::new(&parsed.value, Some("lib"), Default::default())?;
        let linked = names::qualify(&parsed.value, &names)?;
        let Expr::Scope { statements, .. } = &linked.functions[0].body else {
            panic!("expected a function scope");
        };
        let ScopeStatement::Let(binding) = &statements[0] else {
            panic!("expected a function let");
        };
        let BindingPattern::Name(local) = &binding.pattern else {
            panic!("expected a named binding");
        };
        let Stmt::Let {
            name: block_local,
            value: Expr::Call { name, .. },
            ..
        } = &linked.blocks[0].statements[0]
        else {
            panic!("expected a block let calling copy");
        };
        assert_eq!(super::library_item(name), Some(("lib", "copy")));
        let declarations: Vec<_> = parsed
            .locations
            .declarations
            .keys()
            .copied()
            .filter(|&id| parsed.locations.word(source, id) == "y")
            .collect();
        assert_eq!(
            declarations,
            [
                local.location.as_ref().unwrap().name_token,
                block_local.location.as_ref().unwrap().name_token,
            ]
        );
        Ok(())
    }

    #[test]
    fn test_runs_check_forward_references_without_compiling_test_bodies() -> Result<(), String> {
        let source = r#"#![require_define_before_use]
#[test] block earlier() { assert_eq(later(u8:0), u8:0); }
fn later(x: u8) -> u8 { x }
"#;
        let options = ImportOptions::default();
        crate::check_source_with_options(source, &options)?;
        let (module, imports) = read_for_tests(source, &options)?;
        let error = crate::check::check_sources(&module, imports, &options)
            .expect_err("test uses a later declaration");
        assert_eq!(
            error,
            "in 'earlier': 'later' is declared later in the module"
        );
        Ok(())
    }

    #[test]
    fn quickcheck_signatures_and_predicates_observe_define_before_use() -> Result<(), String> {
        let options = ImportOptions::default();
        for (test, declaration, later) in [
            (
                "block p(x: Word) -> bool { true }",
                "type Word = u8;",
                "Word",
            ),
            (
                "block p() -> bool { holds() }",
                "fn holds() -> bool { true }",
                "holds",
            ),
            ("block p() -> Pred { true }", "type Pred = bool;", "Pred"),
        ] {
            let source =
                format!("#![require_define_before_use]\n#[quickcheck] {test}\n{declaration}");
            crate::check_source_with_options(&source, &options)?;
            let (module, imports) = read_for_tests(&source, &options)?;
            let error = crate::check::check_sources(&module, imports, &options).unwrap_err();
            assert_eq!(
                error,
                format!("in 'p': '{later}' is declared later in the module")
            );
        }
        Ok(())
    }

    #[test]
    fn test_linking_uses_root_imports_and_preserves_inner_bindings() -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("lib.bx"),
            r#"
pub type Word = u8;
pub type Pred = bool;
pub const VALUE = u8:4;
pub fn double(x: Word) -> Word { x + x }
#[test] fn private_test() { assert!(false, "private_test_ran"); }
#[quickcheck] block private_property(x: bool) -> bool { x }
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let source = r#"
#![require_define_before_use]
use lib::{Word, Pred, VALUE, double};
#[test] block local_test() {
    reg drive: Word = VALUE;
    for VALUE in [VALUE] {
        drive := double(VALUE);
        tick!();
    }
    assert_eq(drive, VALUE);
}
#[quickcheck] block property(VALUE: Word) -> Pred {
    let expected = double(VALUE);
    VALUE + VALUE == expected
}
"#;
        let (_, imports) = read(source, &options, false)?;
        assert!(imports.libraries.unwrap().module.tests.is_empty());
        let (_, imports) = read_for_tests(source, &options)?;
        let module = imports.libraries.unwrap().module;
        assert_eq!(module.tests.len(), 2);
        let statements = &module.tests[0].statements;
        assert!(
            matches!(&statements[0].kind, TestStmtKind::Reg { ty: Type::Named(name), init: Some(Expr::Name(value)), .. } if name == "$bx$lib$Word" && value == "$bx$lib$VALUE")
        );
        let TestStmtKind::For { body, .. } = &statements[1].kind else {
            panic!("expected a loop")
        };
        assert!(
            matches!(&body[0].kind, TestStmtKind::Assign { value: Expr::Call { name, args, .. }, .. } if name == "$bx$lib$double" && args == &[Expr::Name("VALUE".into())])
        );
        assert!(
            matches!(&statements[2].kind, TestStmtKind::AssertEq { expected: Expr::Name(name), .. } if name == "$bx$lib$VALUE")
        );
        assert!(read_for_tests("use lib::private_test;", &options).is_err());
        let property = &module.tests[1];
        let signature = property.quickcheck.as_ref().unwrap();
        assert_eq!(signature.params[0].ty, Type::Named("$bx$lib$Word".into()));
        assert_eq!(signature.result, Type::Named("$bx$lib$Pred".into()));
        assert!(matches!(&property.statements[0].kind,
            TestStmtKind::Let(binding) if matches!(&binding.value, Expr::Call { name, args, .. }
                if name == "$bx$lib$double" && args == &[Expr::Name("VALUE".into())])));
        assert!(matches!(&property.statements[1].kind,
            TestStmtKind::Property(Expr::Binary { left, .. })
                if matches!(left.as_ref(), Expr::Binary { left, right, .. }
                    if **left == Expr::Name("VALUE".into()) && **right == Expr::Name("VALUE".into()))));
        assert!(read_for_tests("use lib::private_property;", &options).is_err());
        let shadowed = "use lib; #[quickcheck] block p(lib: bool) -> lib::Pred { true }";
        assert_eq!(
            read_for_tests(shadowed, &options).err().unwrap(),
            "'lib' names a local value here"
        );
        Ok(())
    }

    #[test]
    fn linked_type_dimensions_follow_their_declaring_modules() -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(dir.path().join("sizes.bx"), "pub const N = u32:3;")?;
        fs::write(
            dir.path().join("lib.bx"),
            r#"
use sizes::N;
const W = u32:8;
pub struct Bus { lanes: uN[W][N] }
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let (_, imports) = read(
            "use lib; use sizes; block b(clk, x: lib::Bus) -> u8[sizes::N] { x.lanes }",
            &options,
            false,
        )?;
        let linked = imports.libraries.expect("two BX library imports").module;
        let Type::ParametricArray { element, size } = &linked.structs[0].fields[0].ty else {
            panic!("expected the library array dimension");
        };
        let Type::ParametricBits { width, .. } = &**element else {
            panic!("expected the library element width");
        };
        assert_eq!(width.as_ref(), &Expr::Name("$bx$lib$W".into()));
        assert_eq!(size.as_ref(), &Expr::Name("$bx$sizes$N".into()));
        let Type::ParametricArray {
            size: root_size, ..
        } = &linked.blocks[0].result
        else {
            panic!("expected the root result dimension");
        };
        assert_eq!(root_size, size);
        let error = read(
            "struct Bus { lanes: u8[sizes::N] } use sizes;",
            &options,
            false,
        )
        .err()
        .expect("the later import is out of scope");
        assert!(
            error.contains("use binding 'sizes' is declared later"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn library_function_type_formals_shadow_declarations_and_align_explicit_arguments()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("lib.bx"),
            r#"
struct T { field: u8 }
pub fn apply<F: fn(T) -> T, T: type, N: u32>(xs: T[N]) -> T {
    let x: T = xs[u32:0];
    F(x)
}
pub fn identity<T>(x: T) -> T { x }
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let (_, imports) = read(
            r#"
use lib;
use lib::apply;
fn id(x:u8)->u8{x}
fn root(x:u8)->(u8,u8,u8,u8,u8) {
    (lib::apply<id,1>([x]), apply<id,1>([x]), lib::identity(x),
     apply::<id,u8,1>([x]), lib::identity<u8>(x))
}
"#,
            &options,
            false,
        )?;
        let linked = imports.libraries.expect("BX library import").module;
        let apply = &linked.functions[0];
        let t = Type::Named("T".into());
        assert_eq!(apply.type_params, ["T"]);
        assert_eq!(apply.type_parametric_declarations[0].index, 1);
        assert_eq!(apply.result, t);
        assert_eq!(
            apply.callback_params[0].params.as_slice(),
            std::slice::from_ref(&t)
        );
        assert_eq!(apply.callback_params[0].result, t);
        assert_eq!(apply.value_parametrics[0].index, 1);
        let Expr::Scope { statements, .. } = &apply.body else {
            panic!("expected local let");
        };
        let ScopeStatement::Let(binding) = &statements[0] else {
            panic!("expected local let");
        };
        assert_eq!(binding.ty.as_ref(), Some(&t));
        let Expr::Tuple(calls) = &linked.functions[3].body else {
            panic!("expected root calls");
        };
        assert_eq!(calls[0], calls[1]);
        assert!(
            matches!(&calls[0], Expr::ParametricCall { name, parametrics, .. } if name == "$bx$lib$apply" && matches!(&parametrics[..], [Expr::Name(callback), Expr::Literal { .. }] if callback == "id"))
        );
        assert!(matches!(&calls[2], Expr::Call { name, .. } if name == "$bx$lib$identity"));
        assert!(
            matches!(&calls[3], Expr::ParametricCall { name, parametrics, .. }
            if name == "$bx$lib$apply" && matches!(&parametrics[..], [
                Expr::Name(callback), Expr::TypeArgument(Type::Bits { width: 8, .. }), Expr::Literal { .. }
            ] if callback == "id"))
        );
        assert!(
            matches!(&calls[4], Expr::ParametricCall { name, parametrics, .. }
            if name == "$bx$lib$identity" && matches!(&parametrics[..], [
                Expr::TypeArgument(Type::Bits { width: 8, .. })
            ]))
        );
        Ok(())
    }

    #[test]
    fn linking_syntax_only_zero_calls_recovers_the_imported_function_arguments()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("lib.bx"),
            "pub fn zero!<T>() -> u32 { bit_count<T>() }",
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let source = r#"
fn before() -> u8 { zero!<u8>() }
use lib::zero!;
fn size<T>() -> u32 { zero!<T>() }
type Word = u16;
fn word_size() -> u32 { zero!<Word>() }
"#;
        let (_, imports) = read(source, &options, false)?;
        let parsed = crate::parse_module(source)?;
        assert!(matches!(parsed.functions[1].body, Expr::Zero { .. }));
        let linked = super::link(&parsed, &options)?.libraries.unwrap().module;
        assert_eq!(
            linked.functions,
            imports.libraries.unwrap().module.functions
        );
        Ok(())
    }

    #[test]
    fn native_function_hints_distinguish_calls_and_comparisons() -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("math.x"),
            r#"
pub fn resize<W: u32, N: u32>(x: uN[W]) -> uN[N] { x as uN[N] }
pub fn first<A: (u8, bool)[2]>() -> u8 { A[u32:0].0 }
pub const LIMIT = u8:7;
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let module = parse_source(
            r#"
use math;
use math::{resize, LIMIT};
fn direct(x:u8)->u12 { resize<8,12>(x) }
fn qualified(xs:u8[1])->u12[1] { map(xs, math::resize<8,12>) }
fn array_actual()->u8 { math::first<(u8, bool)[2]:[(u8:7, true), ...]>() }
fn compare(x:u8, y:u8)->(bool,bool) { (math::LIMIT<x, y>(x)) }
fn compare_direct(x:u8, y:u8)->(bool,bool) { (LIMIT<x, y>(x)) }
fn shadow(resize:u8, x:u8, y:u8)->(bool,bool) { (resize<x, y>(x)) }
"#,
            &options,
        )?;
        assert!(
            matches!(&module.functions[0].body, Expr::ParametricCall { name, parametrics, .. } if name == "resize" && parametrics.len() == 2)
        );
        assert!(
            matches!(&module.functions[1].body, Expr::NamedMap { callback, parametrics, .. } if callback == "math::resize" && parametrics.len() == 2)
        );
        assert!(
            matches!(&module.functions[2].body, Expr::ParametricCall { parametrics, .. }
            if matches!(&parametrics[..], [Expr::ArrayLiteral { annotation: Some(Type::Array { size: 2, .. }), .. }]))
        );
        for function in &module.functions[3..] {
            assert!(
                matches!(&function.body, Expr::Tuple(pair) if matches!(&pair[..], [
                    Expr::Binary { op: BinaryOp::Lt, .. },
                    Expr::Binary { op: BinaryOp::Gt, .. }
                ])),
                "{}",
                function.name
            );
        }
        Ok(())
    }

    #[test]
    fn native_parametrics_in_bx_libraries_use_one_source_snapshot() -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        let math = dir.path().join("math.x");
        fs::write(
            &math,
            "pub fn resize<W: u32, N: u32>(x: uN[W]) -> uN[N] { x as uN[N] }",
        )?;
        fs::write(
            dir.path().join("lib.bx"),
            r#"
use math::resize;
use math;
const W = u32:8;
const N = u32:12;
pub fn apply(x:u8)->(u12,u12[1]) { (resize<W,N>(x), map([x], math::resize<W,N>)) }
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let (module, imports) = read(
            "use lib; fn f(x:u8)->(u12,u12[1]) { lib::apply(x) }",
            &options,
            false,
        )?;
        fs::remove_file(math)?;
        let checked = crate::check::check_sources(&module, imports, &options)?;
        let package = crate::lower_module(
            &checked,
            crate::empty_package("circuit"),
            crate::ResetBehavior::default(),
        )?;
        xlsynth::IrPackage::parse_ir(&package.to_string(), None)?;
        Ok(())
    }

    #[test]
    fn import_depth_limit_includes_cached_dependencies_on_a_worker_stack()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        for i in 0..=MAX_ELABORATION_DEPTH {
            let mut source = String::new();
            if i < MAX_ELABORATION_DEPTH {
                source = format!("use lib{}; ", i + 1);
            }
            source.push_str("pub fn f(x: u8) -> u8 { x }");
            fs::write(dir.path().join(format!("lib{i}.bx")), source)?;
        }
        thread::Builder::new()
            .stack_size(2 * 1024 * 1024)
            .spawn(move || -> Result<(), String> {
                let options = ImportOptions {
                    additional_search_paths: vec![dir.path()],
                    ..Default::default()
                };
                let (_, linked) = read("use lib1;", &options, false)?;
                assert_eq!(
                    linked
                        .libraries
                        .expect("loaded libraries")
                        .module
                        .functions
                        .len(),
                    MAX_ELABORATION_DEPTH
                );
                for (source, failing_import) in [
                    ("use lib0;", format!("lib{MAX_ELABORATION_DEPTH}")),
                    ("use lib1; use lib0;", "lib1".to_owned()),
                ] {
                    let error = read(source, &options, false)
                        .err()
                        .expect("one extra import level");
                    assert!(
                        error.ends_with(&format!(
                            "BX import depth exceeds {MAX_ELABORATION_DEPTH} at '{failing_import}'"
                        )),
                        "{error}"
                    );
                }
                Ok(())
            })?
            .join()
            .expect("BX import worker")?;
        Ok(())
    }
}
