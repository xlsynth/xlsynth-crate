// SPDX-License-Identifier: Apache-2.0

//! Resolve DSLX imports and preserve the concrete IR functions selected by BX.

mod conversion_guard;
mod effect;
mod value_parametrics;

use crate::typed::{BoundParametricArgument, BoundParametricValue};
pub(crate) use value_parametrics::{NativeDataArg, SignatureInputs};

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use xlsynth::dslx::{self, ImportData, MatchableModuleMember, TypecheckedModule};
use xlsynth_pir::IrValue;
use xlsynth_pir::ir::{NodePayload, Package};
use xlsynth_pir::ir_parser;

use crate::ImportOptions;
use crate::ast::{StructDef, Type, UsePath};
use crate::check::{CheckFailure, MAX_SPECIALIZATIONS, MAX_TYPE_SIZE, source_type_nodes};
use crate::import_structs::{
    DslxSourceLoader, FunctionAnnotation, FunctionAnnotationCache, ImportBackend, ImportedStructs,
    NativeSession, TypeCapture, UseBinding, with_native_dslx_stack,
};
use crate::parser::{is_dslx_member_name, is_identifier_word};
use crate::typed::{CheckedConstant, CheckedEnum};

/// An imported DSLX function specialized for concrete data types and explicit
/// parametric bindings.
#[derive(Clone, Debug)]
pub struct ImportedCall {
    /// Full dotted DSLX module name, independent of the BX use spelling.
    pub module: String,
    /// Unqualified DSLX function name in the imported module.
    pub function: String,
    /// Concrete argument types in call order.
    pub args: Vec<Type>,
    /// Explicit constexpr value arguments in declaration order.
    pub parametrics: Vec<BoundParametricValue>,
    /// Explicit type arguments paired with their zero-based position among
    /// all parametric arguments, in declaration order.
    pub type_parametrics: Vec<(usize, Type)>,
    /// Concrete result type inferred by DSLX.
    pub result: Type,
}

impl ImportedCall {
    /// Reconstruct the interleaved argument list for native probes without
    /// copying any constexpr aggregate values.
    fn parametric_arguments(&self) -> impl Iterator<Item = (&Type, Option<&IrValue>)> {
        let mut types = self.type_parametrics.iter().peekable();
        let mut values = self.parametrics.iter();
        (0..self.type_parametrics.len() + self.parametrics.len()).map(move |index| {
            if let Some((_, ty)) = types.next_if(|(position, _)| *position == index) {
                (ty, None)
            } else {
                let binding = values.next().expect("explicit value argument position");
                (&binding.ty, Some(&binding.value))
            }
        })
    }
}

/// Concrete native annotations available to BX before checking call operands.
#[derive(Clone)]
pub(crate) struct FixedNativeSignature {
    pub(crate) params: Vec<Option<Type>>,
    pub(crate) result: Option<Type>,
}

/// The compile-time argument kind and its concrete value type at one call site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum NativeParametricFormal {
    Type,
    Value(Type),
}

/// Concrete signatures and IR bodies captured from the same DSLX import graph.
#[derive(Clone, Debug, Default)]
pub(crate) struct ResolvedImports {
    pub(crate) calls: Vec<ImportedCall>,
    pub(crate) batches: Vec<ImportBatch>,
    #[cfg(test)]
    type_witnesses: usize,
}

/// Reachable IR functions from one canonical DSLX module. Each root symbol
/// corresponds to a call ID in the same position.
#[derive(Clone, Debug)]
pub(crate) struct ImportBatch {
    pub(crate) package: Package,
    pub(crate) roots: Vec<String>,
    pub(crate) call_ids: Vec<usize>,
}

/// Inputs selecting a native function invocation before DSLX supplies defaults.
#[derive(Eq, Hash, PartialEq)]
struct CallInputs {
    module: String,
    function: String,
    args: Vec<Type>,
    parametrics: Vec<BoundParametricArgument>,
}

/// One pure specialization invoked with concrete data arguments during BX
/// checking.
#[derive(Eq, Hash, PartialEq)]
struct ConstantCall {
    id: usize,
    args: Vec<IrValue>,
}

/// Per-check import graph and memoized concrete function signatures.
pub(crate) struct ImportResolver {
    /// Remapped BX names index the ordered uses in the shared source snapshot.
    bindings: BTreeMap<String, usize>,
    subjects: BTreeSet<String>,
    stdlib_path: PathBuf,
    /// libxls v0.61 can leave ImportData invalid after a failed typecheck.
    /// Subsequent native operations report the original resolution error.
    imports: Result<Option<ImportData>, String>,
    structs: ImportedStructs,
    ids: HashMap<CallInputs, usize>,
    binding_types: BTreeMap<(String, String, FunctionAnnotation), FunctionAnnotationCache>,
    context_types: HashMap<value_parametrics::ContextInputs, Vec<Type>>,
    data_signatures: HashMap<value_parametrics::SignatureInputs, FixedNativeSignature>,
    data_signature_probes: usize,
    calls: Vec<ImportedCall>,
    constant_calls: HashMap<ConstantCall, IrValue>,
    constant_work: usize,
    explicit_count: usize,
    explicit_work: usize,
}

impl ImportResolver {
    /// Typecheck every import up front, including unused modules, so all calls
    /// in this BX module use a single snapshot of the DSLX sources.
    #[cfg(test)]
    pub(crate) fn new(
        declarations: &[UsePath],
        options: &ImportOptions<'_>,
    ) -> Result<Self, String> {
        let stdlib = options
            .dslx_stdlib_path
            .unwrap_or(xlsynth::default_dslx_stdlib_path());
        let native = DslxSourceLoader::new(stdlib, &options.additional_search_paths);
        Self::with_bindings(
            declarations,
            options,
            None,
            native,
            ImportBackend::Automatic,
            None,
        )
        .map(|resolver| resolver.expect("native fallback allowed"))
        .map_err(|failure| failure.message)
    }

    /// Source paths remain intact for native typechecking. Each BX file can
    /// bind the same leaf to a different native module or member.
    pub(crate) fn with_bindings(
        declarations: &[UsePath],
        options: &ImportOptions<'_>,
        aliases: Option<&[String]>,
        native: DslxSourceLoader<'_>,
        backend: ImportBackend,
        session: Option<&mut NativeSession>,
    ) -> Result<Option<Self>, CheckFailure> {
        let stdlib_path = options
            .dslx_stdlib_path
            .unwrap_or(xlsynth::default_dslx_stdlib_path());
        for path in
            std::iter::once(stdlib_path).chain(options.additional_search_paths.iter().copied())
        {
            let text = path
                .to_str()
                .ok_or_else(|| format!("DSLX import path must be UTF-8: {path:?}"))?;
            if text.as_bytes().contains(&0) {
                return Err(format!("DSLX import path contains a NUL byte: {path:?}").into());
            }
        }
        let use_failure = |index: usize, message: String| match aliases {
            Some(aliases) => CheckFailure::declaration(&aliases[index], message),
            None => message.into(),
        };
        let mut bindings = BTreeMap::new();
        for (i, declaration) in declarations.iter().enumerate() {
            crate::bx_import::validate_use_path(declaration).map_err(|e| use_failure(i, e))?;
            let leaf = declaration.binding().expect("validated use");
            let binding = aliases.map_or(leaf, |a| a[i].as_str());
            if bindings.insert(binding.to_owned(), i).is_some() {
                return Err(use_failure(i, format!("duplicate use binding '{binding}'")));
            }
        }
        let Some(checked) =
            ImportedStructs::from_sources(declarations, native, backend, session, use_failure)?
        else {
            return Ok(None);
        };
        let structs = checked.structs;
        let subjects = structs
            .root_bindings()
            .iter()
            .map(|binding| binding.subject().to_owned())
            .collect();
        Ok(Some(Self {
            bindings,
            structs,
            subjects,
            stdlib_path: stdlib_path.to_owned(),
            imports: Ok(checked.native),
            ids: HashMap::new(),
            binding_types: BTreeMap::new(),
            context_types: HashMap::new(),
            data_signatures: HashMap::new(),
            data_signature_probes: 0,
            calls: Vec::new(),
            constant_calls: HashMap::new(),
            constant_work: 0,
            explicit_count: 0,
            explicit_work: 0,
        }))
    }

    pub(crate) fn call_count(&self) -> usize {
        self.calls.len()
    }

    /// Preserve source bindings and call IDs referenced by already-checked BX
    /// helpers, while putting new native typechecks and calls in a private
    /// context.
    pub(crate) fn for_inference_probe(&self) -> Self {
        let checked = self.structs.for_inference_probe();
        Self {
            bindings: self.bindings.clone(),
            subjects: self.subjects.clone(),
            stdlib_path: self.stdlib_path.clone(),
            imports: Ok(checked.native),
            structs: checked.structs,
            ids: HashMap::new(),
            binding_types: BTreeMap::new(),
            context_types: HashMap::new(),
            data_signatures: HashMap::new(),
            data_signature_probes: 0,
            calls: self.calls.clone(),
            constant_calls: HashMap::new(),
            constant_work: 0,
            explicit_count: 0,
            explicit_work: 0,
        }
    }

    /// A failed native resolution has already discarded its import data.
    pub(crate) fn recycle_inference(&mut self) {
        if let Ok(data) = &mut self.imports
            && let Some(data) = data.take()
        {
            self.structs.recycle_inference(data);
        }
    }

    /// Evaluate a pure call under DSLX constexpr semantics in the checked
    /// source snapshot.
    pub(crate) fn evaluate_constant_call(
        &mut self,
        id: usize,
        args: Vec<IrValue>,
    ) -> Result<IrValue, String> {
        let key = ConstantCall { id, args };
        if let Some(value) = self.constant_calls.get(&key) {
            return Ok(value.clone());
        }
        if self.constant_calls.len() >= MAX_SPECIALIZATIONS {
            return Err(format!(
                "native DSLX constexpr call limit of {MAX_SPECIALIZATIONS} exceeded"
            ));
        }
        let call = &self.calls[id];
        let mut imports = ProbeImports::default();
        let name = imports.specialized_name(
            &call.module,
            &call.function,
            call.parametric_arguments(),
            &self.structs,
        )?;
        let args = call
            .args
            .iter()
            .zip(&key.args)
            .map(|(ty, value)| imports.render_value(ty, value, &self.structs, false))
            .collect::<Result<Vec<_>, _>>()?;
        let witness = TypeWitness {
            imports: imports.declarations(),
            params: String::new(),
            expr: format!("{name}({})", args.join(", ")),
        };
        // Each distinct call retains its probe in the native context, its
        // concrete arguments in the cache key, and its decoded result.
        let input_work = key
            .args
            .iter()
            .fold(witness.expr.len() + witness.imports.len(), |total, arg| {
                total.saturating_add(crate::typed::constant_work(arg))
            });
        let result_ty = call.result.clone();
        let callee = format!("{}::{}", call.module, call.function);
        let diagnostic = |structs: &ImportedStructs, error| {
            format!(
                "constexpr call to '{callee}': {}",
                structs.remap_diagnostic(error)
            )
        };
        // Inference inherits call IDs but not result layouts. A missing
        // layout is retryable and hasn't touched the native context.
        self.imports.as_ref().map_err(Clone::clone)?;
        let layout = self
            .structs
            .constant_layout(&result_ty)
            .map_err(|e| diagnostic(&self.structs, e))?;
        self.reserve_constant_work(input_work)?;
        let value = self.with_imports(|structs, data| {
            structs
                .evaluate_constant_call(&result_ty, &layout, &witness, data)
                .map_err(|e| diagnostic(structs, e))
        })?;
        self.reserve_constant_work(crate::typed::constant_work(&value))?;
        self.constant_calls.insert(key, value.clone());
        Ok(value)
    }

    /// Bound retained native constexpr probes and concrete arguments across the
    /// import graph.
    fn reserve_constant_work(&mut self, work: usize) -> Result<(), String> {
        self.constant_work = self.constant_work.saturating_add(work);
        if self.constant_work > MAX_TYPE_SIZE {
            return Err(format!(
                "native DSLX constexpr calls exceed the work limit of {MAX_TYPE_SIZE}"
            ));
        }
        Ok(())
    }

    pub(crate) fn has_imports(&self) -> bool {
        !self.subjects.is_empty()
    }

    fn binding(&self, name: &str) -> Option<&UseBinding> {
        self.bindings
            .get(name)
            .map(|&index| &self.structs.root_bindings()[index])
    }

    /// Map a qualified module use or an unqualified member use to its DSLX
    /// module and member. Other names belong to BX declarations.
    pub(crate) fn lookup(&self, source_name: &str) -> Result<Option<(String, String)>, String> {
        if let Some((head, member)) = source_name.split_once("::") {
            return match self.binding(head) {
                Some(UseBinding::Module(subject)) => Ok(Some((subject.clone(), member.to_owned()))),
                Some(UseBinding::Member(_)) => Err(format!(
                    "use binding '{head}' is a DSLX member and cannot qualify '{source_name}'"
                )),
                None => Ok(None),
            };
        }
        match self.binding(source_name) {
            Some(UseBinding::Member(id)) => Ok(Some((id.subject.clone(), id.name.clone()))),
            Some(UseBinding::Module(_)) => Err(format!(
                "use binding '{source_name}' names a DSLX module and requires a member"
            )),
            None => Ok(None),
        }
    }

    /// A bare module prefix qualifies an ordinary member, not an enum variant.
    pub(crate) fn lookup_enum_prefix(
        &self,
        prefix: &str,
    ) -> Result<Option<(String, String)>, String> {
        if matches!(self.binding(prefix), Some(UseBinding::Module(_))) {
            return Ok(None);
        }
        self.lookup(prefix)
    }

    /// Find a public constant through either a module or a member use.
    /// Enum variants and qualified names under member uses have their own
    /// lookup.
    pub(crate) fn constant_binding<'a>(&'a self, name: &'a str) -> Option<(&'a str, &'a str)> {
        let (head, suffix) = name
            .split_once("::")
            .map_or((name, None), |(h, m)| (h, Some(m)));
        let (subject, member) = match (self.binding(head)?, suffix) {
            (UseBinding::Module(subject), Some(member)) => (subject, member),
            (UseBinding::Member(id), None) => (&id.subject, id.name.as_str()),
            _ => return None,
        };
        self.structs
            .has_public_constant(subject, member)
            .then_some((subject, member))
    }

    /// Read the typed value from the same snapshot used for native calls.
    pub(crate) fn resolve_constant(
        &mut self,
        name: &str,
    ) -> Result<Option<Rc<CheckedConstant>>, String> {
        let Some((subject, member)) = self.constant_binding(name) else {
            return Ok(None);
        };
        let (subject, member) = (subject.to_owned(), member.to_owned());
        crate::parser::validate_dslx_value_path(name)?;
        self.with_imports(|structs, data| {
            structs
                .resolve_constant(&subject, &member, data)
                .map(Some)
                .map_err(|e| {
                    format!(
                        "DSLX constant '{subject}::{member}': {}",
                        structs.remap_diagnostic(e)
                    )
                })
        })
    }

    /// Resolve a written enum variant during lexical checking of an
    /// unelaborated body.
    pub(crate) fn check_enum_member_name(
        &self,
        subject: &str,
        member: &str,
        variant: &str,
    ) -> Result<(), String> {
        if self.subjects.contains(subject) && self.structs.has_enum_member(subject, member, variant)
        {
            Ok(())
        } else {
            Err(format!(
                "unknown DSLX enum member '{subject}::{member}::{variant}'"
            ))
        }
    }

    /// Check visibility without typechecking an invocation in an empty fold.
    pub(crate) fn check_member_name(&self, subject: &str, member: &str) -> Result<(), String> {
        if self.structs.has_public_member(subject, member) {
            Ok(())
        } else {
            Err(format!(
                "unknown or private DSLX member '{subject}::{member}'"
            ))
        }
    }

    pub(crate) fn is_enum_type(&self, subject: &str, member: &str) -> bool {
        self.structs.is_enum_type(subject, member)
    }

    /// Enum and alias declarations hide a builtin once their use is in scope.
    pub(crate) fn is_enum_or_alias(&self, subject: &str, member: &str) -> bool {
        self.structs.is_enum_type(subject, member) || self.structs.is_public_alias(subject, member)
    }

    pub(crate) fn has_public_type(&self, subject: &str, member: &str) -> bool {
        self.structs.has_public_type(subject, member)
    }

    pub(crate) fn function_has_parametrics(&self, subject: &str, member: &str) -> bool {
        self.structs.function_has_parametrics(subject, member)
    }

    pub(crate) fn function_has_type_parametrics(&self, subject: &str, member: &str) -> bool {
        self.structs.function_has_type_parametrics(subject, member)
    }

    /// Expose declared types without constructing or specializing an
    /// invocation.
    pub(crate) fn fixed_function_signature(
        &mut self,
        subject: &str,
        member: &str,
    ) -> Result<Option<Rc<FixedNativeSignature>>, String> {
        if !self.structs.has_public_function(subject, member)
            || self.function_has_parametrics(subject, member)
        {
            return Ok(None);
        }
        self.with_imports(|structs, data| structs.fixed_function_signature(subject, member, data))
    }

    pub(crate) fn is_struct_type(&self, subject: &str, member: &str) -> bool {
        self.structs.is_struct_type(subject, member)
    }

    /// Borrow declared field names when validating an inactive constructor.
    pub(crate) fn struct_field_names(
        &self,
        subject: &str,
        member: &str,
    ) -> Option<impl Iterator<Item = &str>> {
        self.structs.struct_field_names(subject, member)
    }

    /// Check a static callback's declaration even when an empty structural
    /// loop skips invocation and signature resolution.
    pub(crate) fn check_function_name(&self, subject: &str, member: &str) -> Result<(), String> {
        if self.structs.has_public_function(subject, member) {
            Ok(())
        } else {
            Err(format!(
                "callback '{subject}::{member}' requires a public DSLX function declaration"
            ))
        }
    }

    /// Return the declared arity without instantiating an imported template.
    pub(crate) fn struct_template_arity(&self, subject: &str, member: &str) -> Option<usize> {
        if self.subjects.contains(subject) {
            self.structs.public_struct_template_arity(subject, member)
        } else {
            None
        }
    }

    /// Check the base declaration before generating a concrete DSLX type
    /// witness.
    pub(crate) fn check_struct_template_name(
        &self,
        subject: &str,
        member: &str,
    ) -> Result<usize, String> {
        self.struct_template_arity(subject, member).ok_or_else(|| format!(
                "type application '{subject}::{member}' requires a public parametric DSLX struct declaration"
        ))
    }

    /// Use the shared native context until the first failed resolution.
    fn with_imports<T>(
        &mut self,
        probe: impl FnOnce(&mut ImportedStructs, &mut ImportData) -> Result<T, String>,
    ) -> Result<T, String> {
        let imports = self
            .imports
            .as_mut()
            .map_err(|error| error.clone())?
            .as_mut()
            .ok_or("DSLX import graph contains only type declarations")?;
        let result = probe(&mut self.structs, imports);
        if let Err(error) = &result {
            self.imports = Err(error.clone());
        }
        result
    }

    /// Select which imported annotations to retain while checking BX.
    pub(crate) fn capture_written_types(&mut self, capture: TypeCapture) {
        self.structs.capture = Some(capture);
    }

    /// Move the recorded annotations out before consuming the resolver to build
    /// IR.
    pub(crate) fn take_sources(&mut self) -> crate::import_structs::CapturedSources {
        self.structs.take_sources()
    }

    /// Resolve a written import and retain its DSLX annotation once the
    /// concrete type and the explicit argument values are known.
    pub(crate) fn resolve_written_type(
        &mut self,
        written: &Type,
        subject: &str,
        member: &str,
        values: Option<&[BoundParametricValue]>,
    ) -> Result<Type, String> {
        let resolved = match values {
            Some(args) => self.resolve_applied(subject, member, args)?,
            None => self.resolve_named(subject, member)?,
        };
        let retain = match self.structs.capture {
            None => false,
            Some(TypeCapture::Structs) => matches!(resolved, Type::Named(_)),
            Some(TypeCapture::All) => true,
        };
        if retain {
            self.with_imports(|structs, data| {
                structs.record_written_type(written, &resolved, subject, member, values, data)
            })?;
        }
        Ok(resolved)
    }

    /// Resolve a source-level type reference using the declared import graph.
    pub(crate) fn resolve_named(&mut self, subject: &str, member: &str) -> Result<Type, String> {
        if !self.subjects.contains(subject) || !is_dslx_member_name(member) {
            return Err(format!(
                "invalid imported type reference '{subject}::{member}'"
            ));
        }
        self.resolve_checked_spelling(subject, member)
    }

    /// Recover a checked type by its native public spelling. A signature can
    /// refer to a transitive module or a fully specialized record.
    pub(crate) fn resolve_checked_spelling(
        &mut self,
        subject: &str,
        member: &str,
    ) -> Result<Type, String> {
        if self.structs.files.is_none() {
            return self.structs.resolve_rust_type(subject, member);
        }
        self.with_imports(|structs, imports| {
            structs
                .resolve_exported_type(subject, member, imports)
                .map_err(|e| structs.remap_diagnostic(e))
        })
    }

    /// The declaration and specialization shared by resolvers over this graph.
    pub(crate) fn nominal_spelling<'a>(&'a self, ty: &'a Type) -> Option<(&'a str, &'a str)> {
        self.structs.nominal_spelling(ty).ok()
    }

    /// Resolve an explicitly applied public struct template in the same native
    /// context as concrete aliases and inferred call results.
    pub(crate) fn resolve_applied(
        &mut self,
        subject: &str,
        member: &str,
        args: &[BoundParametricValue],
    ) -> Result<Type, String> {
        self.check_struct_template_name(subject, member)?;
        self.with_imports(|structs, imports| {
            structs
                .resolve_applied(subject, member, args, imports)
                .map(Type::Named)
        })
    }

    /// Check for a complete trailing default sequence without instantiating the
    /// record.
    pub(crate) fn has_struct_argument_defaults(
        &self,
        subject: &str,
        member: &str,
        supplied: usize,
    ) -> bool {
        self.structs
            .has_struct_argument_defaults(subject, member, supplied)
    }

    /// Obtain independent formal-type metadata for inference probes over this
    /// import graph.
    pub(crate) fn isolated_struct_formals(&self) -> ImportedStructs {
        self.structs.isolated_formal_types()
    }

    /// Read a reflected nominal identity without instantiating another record.
    pub(crate) fn cached_struct_application(
        &self,
        subject: &str,
        member: &str,
        values: &[BoundParametricValue],
    ) -> Option<Type> {
        self.structs.cached_application(subject, member, values)
    }

    /// Return the next BX scalar formal type under the supplied prefix.
    pub(crate) fn struct_parametric_type(
        &mut self,
        subject: &str,
        member: &str,
        previous: &[BoundParametricValue],
    ) -> Result<Type, String> {
        self.with_imports(|structs, _| structs.struct_parametric_type(subject, member, previous))
    }

    /// Check omitted arguments before a generic block has concrete bindings.
    pub(crate) fn check_struct_defaults(
        &mut self,
        subject: &str,
        member: &str,
        previous: Vec<Option<BoundParametricValue>>,
    ) -> Result<(), String> {
        self.with_imports(|structs, data| {
            structs.check_struct_defaults(subject, member, previous, data)
        })
    }

    /// Return the next formal type if its dependencies have known values.
    pub(crate) fn partial_struct_parametric_type(
        &mut self,
        subject: &str,
        member: &str,
        previous: &[Option<BoundParametricValue>],
    ) -> Result<Option<Type>, String> {
        self.with_imports(|structs, _| {
            structs.struct_parametric_type_at(subject, member, previous.len(), |i| {
                previous[i].as_ref()
            })
        })
    }

    /// Struct layouts discovered through named references and inferred call
    /// results.
    pub(crate) fn struct_defs(&self) -> &[StructDef] {
        self.structs.definitions()
    }

    /// Validate nontrivial trait resolution only when BX uses the concrete
    /// layout. An unrelated import can legally contain a failing lazy derive.
    pub(crate) fn check_to_bits_derive(&mut self, name: &str, width: usize) -> Result<(), String> {
        if !self.structs.needs_to_bits_probe(name) {
            return Ok(());
        }
        self.with_imports(|structs, data| structs.check_to_bits_derive(name, width, data))
    }

    /// Read the bindings of a concrete instance through its source use name.
    pub(crate) fn struct_parametric_values(
        &self,
        template: &str,
        canonical: &str,
    ) -> Result<Option<&[BoundParametricValue]>, String> {
        let Some((subject, member)) = self.lookup(template)? else {
            return Ok(None);
        };
        Ok(self
            .structs
            .struct_parametric_values(canonical, &subject, &member))
    }

    pub(crate) fn enum_definitions(&self) -> &[CheckedEnum] {
        self.structs.enum_definitions()
    }

    /// Ask the DSLX typechecker to specialize the function from concrete data
    /// arguments. The checked call supplies its inferred and default bindings.
    pub(crate) fn resolve(
        &mut self,
        module: &str,
        function: &str,
        args: Vec<Type>,
    ) -> Result<(usize, Type), String> {
        self.resolve_with_new_inputs(module, function, args, || Ok(()))
    }

    /// Reserve any caller-specific cost for a new concrete signature before
    /// asking DSLX to construct its probe. Canonical cache hits reuse that IR.
    pub(crate) fn resolve_with_new_inputs(
        &mut self,
        module: &str,
        function: &str,
        args: Vec<Type>,
        on_new_inputs: impl FnOnce() -> Result<(), String>,
    ) -> Result<(usize, Type), String> {
        self.resolve_inputs(module, function, args, Vec::new(), on_new_inputs)
    }

    /// Resolve an invocation with an explicit prefix of positional bindings.
    pub(crate) fn resolve_explicit(
        &mut self,
        module: &str,
        function: &str,
        args: Vec<Type>,
        parametrics: Vec<BoundParametricArgument>,
    ) -> Result<(usize, Type), String> {
        self.resolve_inputs(module, function, args, parametrics, || Ok(()))
    }

    fn resolve_inputs(
        &mut self,
        module: &str,
        function: &str,
        mut args: Vec<Type>,
        mut parametrics: Vec<BoundParametricArgument>,
        on_new_inputs: impl FnOnce() -> Result<(), String>,
    ) -> Result<(usize, Type), String> {
        if !self.subjects.contains(module) {
            return Err(format!("undeclared DSLX import {module:?}"));
        }
        if !is_identifier_word(function) || !module.split('.').all(is_identifier_word) {
            return Err(format!(
                "cannot link '{module}::{function}': XLS IR function symbols require module and function names made of letters, digits, and underscores"
            ));
        }
        for arg in args
            .iter_mut()
            .chain(parametrics.iter_mut().map(|binding| match binding {
                BoundParametricArgument::Type(ty) => ty,
                BoundParametricArgument::Value(value) => &mut value.ty,
            }))
        {
            normalize_import_type(arg, self.struct_defs(), self.enum_definitions())
                .map_err(|e| format!("{module}::{function}: {e}"))?;
        }
        let key = CallInputs {
            module: module.to_owned(),
            function: function.to_owned(),
            args,
            parametrics,
        };
        if let Some(&id) = self.ids.get(&key) {
            return Ok((id, self.calls[id].result.clone()));
        }
        on_new_inputs()?;
        if !key.parametrics.is_empty() {
            let work = key
                .args
                .iter()
                .fold(0usize, |sum, ty| sum.saturating_add(source_type_nodes(ty)));
            // The call table and cache key each retain the input types and
            // bindings.
            self.explicit_work =
                self.explicit_probe_work(self.explicit_count, &key.parametrics, work, 2)?;
            self.explicit_count += 1;
        }
        let id = self.calls.len();
        let witness = self.call_type_witness(module, function, &key.args, &key.parametrics)?;
        let result = self.reflect_call_type(module, function, &witness)?;
        let mut parametrics = Vec::new();
        let mut type_parametrics = Vec::new();
        for (position, binding) in key.parametrics.iter().enumerate() {
            match binding {
                BoundParametricArgument::Value(value) => parametrics.push(value.clone()),
                BoundParametricArgument::Type(ty) => type_parametrics.push((position, ty.clone())),
            }
        }
        self.calls.push(ImportedCall {
            module: key.module.clone(),
            function: key.function.clone(),
            args: key.args.clone(),
            parametrics,
            type_parametrics,
            result: result.clone(),
        });
        self.ids.insert(key, id);
        Ok((id, result))
    }

    /// Capture a native call's result using type spellings valid in any
    /// resolver over the same import snapshot.
    pub(crate) fn call_type_witness(
        &self,
        module: &str,
        function: &str,
        args: &[Type],
        parametrics: &[BoundParametricArgument],
    ) -> Result<TypeWitness, String> {
        let mut imports = ProbeImports::default();
        let (params, expr) = probe_call(
            &mut imports,
            &self.structs,
            module,
            function,
            args,
            parametrics
                .iter()
                .map(BoundParametricArgument::type_and_value),
        )?;
        Ok(TypeWitness {
            imports: imports.declarations(),
            params,
            expr,
        })
    }

    /// Reflect a witnessed result without registering a call in this resolver.
    pub(crate) fn reflect_call_type(
        &mut self,
        module: &str,
        function: &str,
        witness: &TypeWitness,
    ) -> Result<Type, String> {
        let id = self.structs.next_probe_index();
        let source = format!(
            r#"#![feature(generics)]
{}
fn capture<T: type>(_value: T) {{}}
fn probe_{id}({}) {{ capture({}) }}
"#,
            witness.imports, witness.params, witness.expr,
        );
        self.with_imports(|structs, data| {
            structs
                .check_probe(&source, &format!("0bx_signature_{id}"), data)
                .and_then(|checked| {
                    let capture = ProbeCapture::new(&checked, |probe| {
                        effect::diagnose(&checked, probe, structs, module, function)
                    })?;
                    let ty = capture.param_type(0)?;
                    structs.reflect_result(module, function, &ty, data, witness)
                })
                .map_err(|e| format!("{module}::{function}: {}", structs.remap_diagnostic(e)))
        })
    }

    /// Check the expansion limit before rendering native source. Commit the
    /// returned total only for probes we actually run or retain.
    fn explicit_probe_work(
        &self,
        count: usize,
        parametrics: &[BoundParametricArgument],
        data_work: usize,
        copies: usize,
    ) -> Result<usize, String> {
        if count >= MAX_SPECIALIZATIONS {
            return Err(format!(
                "native DSLX function specialization limit of {MAX_SPECIALIZATIONS} exceeded"
            ));
        }
        let work = parametrics
            .iter()
            .fold(data_work, |sum, arg| sum.saturating_add(arg.storage_work()))
            .saturating_mul(copies);
        let total = self.explicit_work.saturating_add(work);
        if total > MAX_TYPE_SIZE {
            return Err(format!(
                "native DSLX parametric bindings exceed the function specialization expansion limit of {MAX_TYPE_SIZE}"
            ));
        }
        Ok(total)
    }

    /// Compile each imported module's requested specializations together.
    /// Separate packages keep DSLX names such as `a.b` and `a_b` distinct
    /// until BX links their generated IR symbols into the destination.
    #[cfg(test)]
    pub(crate) fn finish(self) -> Result<ResolvedImports, String> {
        self.finish_with_calls(None, |_| {}, None)
    }

    /// Compile the selected calls and pass each batch's checked module to the
    /// caller.
    ///
    /// `None` selects all requested calls. The callback order matches the
    /// returned batch order so lowering can pair declarations with linked
    /// symbols.
    pub(crate) fn finish_with_calls(
        mut self,
        used: Option<&BTreeSet<usize>>,
        mut on_import: impl FnMut(TypecheckedModule),
        session: Option<&mut NativeSession>,
    ) -> Result<ResolvedImports, String> {
        let mut batches = Vec::new();
        if let Some(mut data) = self.imports? {
            let mut groups = BTreeMap::<(&str, bool), Vec<usize>>::new();
            for (id, call) in self.calls.iter().enumerate() {
                if used.is_some_and(|used| !used.contains(&id)) {
                    continue;
                }
                let concrete = call
                    .args
                    .iter()
                    .chain([&call.result])
                    .chain(call.parametric_arguments().map(|(ty, _)| ty))
                    .any(|ty| self.structs.contains_parametric_instance(ty));
                groups.entry((&call.module, concrete)).or_default().push(id);
            }
            let reuse = session.is_some()
                && groups.keys().any(|(_, concrete)| *concrete)
                && self.structs.can_reuse_concrete();
            for (index, ((subject, concrete), ids)) in groups.into_iter().enumerate() {
                let (batch, checked) = compile_batch(
                    BatchRoots {
                        subject,
                        call_ids: ids,
                        has_instances: concrete,
                        reuse,
                    },
                    index,
                    &self.calls,
                    &mut data,
                    &self.stdlib_path,
                    &mut self.structs,
                )
                .map_err(|e| {
                    format!(
                        "compiling DSLX import '{subject}': {}",
                        self.structs.remap_diagnostic(e)
                    )
                })?;
                batches.push(batch);
                on_import(checked);
            }
            // Only publish a context after every probe and conversion
            // succeeded. A failed native typecheck can leave dangling inference
            // state.
            if let Some(session) = session {
                session.save(&mut self.structs, data);
            }
        }
        Ok(ResolvedImports {
            calls: self.calls,
            batches,
            #[cfg(test)]
            type_witnesses: self.structs.type_witnesses(),
        })
    }
}

fn normalize_import_type(
    ty: &mut Type,
    structs: &[StructDef],
    enums: &[CheckedEnum],
) -> Result<(), String> {
    match ty {
        Type::Bool => *ty = Type::unsigned(1),
        Type::Tuple(items) => items
            .iter_mut()
            .try_for_each(|item| normalize_import_type(item, structs, enums))?,
        Type::Array { element, .. } => normalize_import_type(element, structs, enums)?,
        Type::Enum {
            name,
            signed,
            width,
        } if !enums
            .iter()
            .any(|def| def.name == *name && def.signed == *signed && def.width == *width) =>
        {
            return Err(format!(
                "unsupported nominal type '{name}' in imported function signature"
            ));
        }
        Type::Named(name) if !structs.iter().any(|s| s.name == *name) => {
            return Err(format!(
                "unsupported nominal type '{name}' in imported function signature"
            ));
        }
        Type::Applied { name, .. }
        | Type::ParametricStruct { name, .. }
        | Type::TypeApplied { name, .. }
        | Type::MixedApplied { name, .. } => {
            return Err(format!("unresolved struct application '{name}'"));
        }
        Type::ParametricBits { .. } | Type::ParametricArray { .. } => {
            return Err(format!(
                "unresolved dimensions in imported function signature '{ty}'"
            ));
        }
        Type::Bits { .. } | Type::Named(_) | Type::Enum { .. } => {
            // Bits and resolved DSLX nominal types already have their canonical
            // type.
        }
    }
    Ok(())
}

/// Module aliases shared by every qualified type and call in a generated DSLX
/// probe.
#[derive(Default)]
struct ProbeImports {
    aliases: BTreeMap<String, usize>,
}

impl ProbeImports {
    fn qualify(&mut self, subject: &str, member: &str) -> String {
        let next = self.aliases.len();
        let index = self.aliases.entry(subject.to_owned()).or_insert(next);
        format!("bx_module_{index}::{member}")
    }

    fn declarations(&self) -> String {
        self.aliases
            .iter()
            .map(|(subject, index)| format!("import {subject} as bx_module_{index};\n"))
            .collect()
    }

    /// Render nominal arguments using aliases valid in the generated module.
    fn render_type(&mut self, ty: &Type, structs: &ImportedStructs) -> Result<String, String> {
        self.render_probe_type(ty, structs, false)
    }

    /// Private nominal spellings can reproduce an aggregate's constexpr
    /// contents or supply a typed leaf for native argument inference.
    fn render_probe_type(
        &mut self,
        ty: &Type,
        structs: &ImportedStructs,
        aggregate_value: bool,
    ) -> Result<String, String> {
        if aggregate_value
            && let Some((subject, member)) = structs
                .value_spelling(ty)
                .and_then(|name| name.split_once("::"))
        {
            return Ok(self.qualify(subject, member));
        }
        if matches!(ty, Type::Array { .. } | Type::Tuple(_))
            && let Some((subject, member)) = structs
                .aggregate_spelling(ty)
                .and_then(|p| p.split_once("::"))
        {
            return Ok(self.qualify(subject, member));
        }
        match ty {
            Type::Named(_) | Type::Enum { .. } => {
                let (subject, member) = structs.nominal_spelling(ty)?;
                Ok(self.qualify(subject, member))
            }
            Type::Tuple(items) => {
                let members = items
                    .iter()
                    .map(|t| self.render_probe_type(t, structs, aggregate_value))
                    .collect::<Result<Vec<_>, _>>()?;
                let trailing = if members.len() == 1 { "," } else { "" };
                Ok(format!("({}{trailing})", members.join(", ")))
            }
            Type::Array { element, size } => Ok(format!(
                "{}[{size}]",
                self.render_probe_type(element, structs, aggregate_value)?
            )),
            Type::Bits { .. } | Type::Bool => Ok(ty.to_string()),
            Type::Applied { name, .. }
            | Type::ParametricStruct { name, .. }
            | Type::TypeApplied { name, .. }
            | Type::MixedApplied { name, .. } => {
                Err(format!("unresolved struct application '{name}'"))
            }
            Type::ParametricBits { .. } | Type::ParametricArray { .. } => Err(format!(
                "unresolved dimensions in imported function signature '{ty}'"
            )),
        }
    }
}

/// Build parameter declarations and a call expression usable in a DSLX probe.
fn probe_call<'a>(
    imports: &mut ProbeImports,
    structs: &ImportedStructs,
    subject: &str,
    function: &str,
    args: &[Type],
    parametrics: impl Iterator<Item = (&'a Type, Option<&'a IrValue>)>,
) -> Result<(String, String), String> {
    let function = imports.specialized_name(subject, function, parametrics, structs)?;
    let mut params = Vec::with_capacity(args.len());
    let mut arguments = Vec::with_capacity(args.len());
    for (i, ty) in args.iter().enumerate() {
        let name = format!("arg_{i}");
        params.push(format!("{name}: {}", imports.render_type(ty, structs)?));
        arguments.push(name);
    }
    Ok((
        params.join(", "),
        format!("{function}({})", arguments.join(", ")),
    ))
}

/// A DSLX expression whose resolved type is being reflected into BX.
#[derive(Clone, Eq, Hash, PartialEq)]
pub(crate) struct TypeWitness {
    pub(crate) imports: String,
    pub(crate) params: String,
    pub(crate) expr: String,
}

impl TypeWitness {
    pub(crate) fn project(&self, suffix: &str) -> Self {
        Self {
            imports: self.imports.clone(),
            params: self.params.clone(),
            expr: format!("({}){suffix}", self.expr),
        }
    }
}

/// The specialization of the generic capture call in a generated DSLX probe.
pub(crate) struct ProbeCapture {
    capture: dslx::Function,
    context: dslx::TypeInfo,
}

impl ProbeCapture {
    pub(crate) fn new(
        checked: &TypecheckedModule,
        effect_diagnostic: impl FnOnce(&dslx::Function) -> Option<String>,
    ) -> Result<Self, String> {
        let module = checked.get_module();
        let mut functions = (0..module.get_member_count()).filter_map(|i| {
            match module.get_member(i).to_matchable() {
                Some(MatchableModuleMember::Function(f)) => Some(f),
                _ => None,
            }
        });
        let capture = functions.next().ok_or("missing DSLX capture function")?;
        let probe = functions.next().ok_or("missing DSLX signature probe")?;
        let root = checked.get_type_info();
        if root
            .requires_implicit_token(&probe)
            .map_err(|e| e.to_string())?
        {
            return Err(effect_diagnostic(&probe).unwrap_or_else(|| {
                "function requires an implicit token and cannot be lifted into BX".into()
            }));
        }
        let invocation = root
            .get_unique_invocation_callee_data(&capture)
            .and_then(|entries| entries.get(0))
            .ok_or("missing DSLX capture invocation")?;
        let context = invocation
            .derived_type_info()
            .ok_or("missing DSLX type information for the capture invocation")?;
        Ok(Self { capture, context })
    }

    pub(crate) fn param_type(&self, index: usize) -> Result<dslx::Type, String> {
        self.context
            .get_type_for_type_annotation(&self.capture.get_param(index).get_type_annotation())
            .ok_or_else(|| "could not resolve the captured DSLX type".to_string())
    }
}

/// Calls checked together with one native conversion context.
struct BatchRoots<'a> {
    subject: &'a str,
    call_ids: Vec<usize>,
    has_instances: bool,
    reuse: bool,
}

/// Recover each specialization's exact IR symbol from its generated probe.
///
/// Return the checked probe alongside the reachable IR so consumers can look
/// up the original DSLX declarations and concrete invocation bindings.
fn compile_batch(
    roots: BatchRoots<'_>,
    index: usize,
    calls: &[ImportedCall],
    imports: &mut ImportData,
    stdlib_path: &Path,
    structs: &mut ImportedStructs,
) -> Result<(ImportBatch, TypecheckedModule), String> {
    let BatchRoots {
        subject,
        call_ids,
        has_instances,
        reuse,
    } = roots;
    let mut probe_imports = ProbeImports::default();
    let mut probes = String::new();
    for &id in &call_ids {
        let call = &calls[id];
        let (params, expr) = probe_call(
            &mut probe_imports,
            structs,
            subject,
            &call.function,
            &call.args,
            call.parametric_arguments(),
        )?;
        probes.push_str(&format!("fn probe_{id}({params}) {{ let _ = {expr}; }}\n"));
    }
    let source = probe_imports.declarations() + &probes;
    let module = format!("0bx_batch_{index}");
    let explicit_values = call_ids.iter().any(|&id| !calls[id].parametrics.is_empty());
    let type_parameters = structs.import_features(subject).type_parameters;
    // The probe imports the selected subject and the public spellings of
    // nominal arguments, including types nested in arrays and tuples.
    let enum_specializations = type_parameters
        && probe_imports
            .aliases
            .keys()
            .any(|owner| structs.import_features(owner).numeric_enums);
    let checked = if has_instances {
        // Never share concrete invocation metadata with inference or ordinary
        // imports. Even an unused declaration in an earlier root can have
        // specialized a nested call site in a shared dependency.
        let mut context = structs.concrete_context(reuse);
        let check = |data: &mut ImportData| {
            let checked = structs.check_probe(&source, &module, data)?;
            let scope = conversion_guard::check(
                &checked,
                &structs.effect_sources(),
                conversion_guard::GuardMode::ConcreteStructs,
                explicit_values,
            )?;
            Ok::<_, String>((checked, scope))
        };
        match check(&mut context.data) {
            Ok((checked, conversion_guard::InvocationScope::WrapperOnly)) => {
                if reuse {
                    structs.recycle_concrete(context);
                }
                checked
            }
            result if context.is_reused() => {
                // Neither convert nested sites nor report diagnostics from a
                // potentially contaminated context. Retry once in isolation.
                drop(result);
                drop(context);
                check(&mut structs.source_files().import_data())?.0
            }
            result => result?.0,
        }
    } else {
        let checked = structs.check_probe(&source, &module, imports)?;
        if type_parameters || explicit_values {
            conversion_guard::check(
                &checked,
                &structs.effect_sources(),
                if enum_specializations {
                    conversion_guard::GuardMode::NumericEnums
                } else {
                    conversion_guard::GuardMode::TypeBindings
                },
                explicit_values,
            )?;
        }
        checked
    };
    let files = structs.source_files();
    let ir = with_native_dslx_stack(|| checked.to_ir_text())
        .map_err(|e| files.remap_diagnostic(e.to_string()))?;
    // XLS can embed filenames in generated symbols. Restore logical names
    // before parsing as temporary paths can contain invalid PIR punctuation.
    let mut ir = files.restore_ir_names(&ir);
    // libxls accepts a numeric initial in a synthetic DSLX module name.
    // Give just the enclosing PIR package a legal initial; the generated
    // function symbols retain their collision-free prefix.
    let header = "package ";
    if !ir.starts_with(&format!("{header}{module}\n")) {
        return Err("unexpected DSLX probe package header".into());
    }
    ir.replace_range(header.len()..header.len() + 1, "_");
    let mut package = ir_parser::Parser::new(&ir)
        .parse_xls_package()
        .map_err(|e| format!("reading imported functions as PIR: {e}"))?;
    // Undo source edits in the conversion snapshot before restoring filenames.
    for member in &mut package.members {
        for node in &mut member.graph_mut().nodes {
            for pos in node.pos.iter_mut().flatten() {
                if let Some(path) = package.file_table.id_to_path.get(&pos.fileno) {
                    pos.colno = files.original_column(Path::new(path), pos.lineno, pos.colno);
                }
            }
        }
    }
    for path in package.file_table.id_to_path.values_mut() {
        let physical = Path::new(path);
        let logical = files.logical_path(physical).unwrap_or(physical);
        if let Ok(relative) = logical.strip_prefix(stdlib_path) {
            let relative = relative
                .to_string_lossy()
                .replace(std::path::MAIN_SEPARATOR, "/");
            *path = format!("xls/dslx/stdlib/{relative}");
        } else if logical != Path::new(path) {
            *path = logical.to_string_lossy().into_owned();
        }
    }
    let functions: HashMap<_, _> = package
        .members
        .iter()
        .map(|m| (m.graph().name.as_str(), m.graph()))
        .collect();
    let mut roots = Vec::with_capacity(call_ids.len());
    for &id in &call_ids {
        let call = &calls[id];
        let name = xlsynth::mangle_dslx_name(&module, &format!("probe_{id}"))
            .map_err(|e| e.to_string())?;
        let probe = functions
            .get(name.as_str())
            .ok_or_else(|| format!("missing compiled probe for {subject}::{}", call.function))?;
        let mut invokes = probe.nodes.iter().filter_map(|n| match &n.payload {
            NodePayload::Invoke { to_apply, .. } => Some(to_apply),
            _ => None,
        });
        let symbol = invokes
            .next()
            .ok_or_else(|| format!("missing invoke for {subject}::{}", call.function))?;
        if invokes.next().is_some() {
            return Err(format!(
                "ambiguous compiled probe for {subject}::{}",
                call.function
            ));
        }
        roots.push(symbol.clone());
    }
    crate::import_link::retain_reachable_functions(&mut package, &roots)?;
    Ok((
        ImportBatch {
            package,
            roots,
            call_ids,
        },
        checked,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::MAX_SYNTAX_DEPTH;
    use std::error::Error;
    use std::fs;
    use tempfile::tempdir;
    use xlsynth_pir::IrValue;
    use xlsynth_pir::ir_eval::eval_fn_in_package_value;

    fn u32_args(values: &[u32]) -> Vec<BoundParametricValue> {
        values
            .iter()
            .map(|&n| BoundParametricValue {
                ty: Type::Bits {
                    signed: false,
                    width: 32,
                },
                value: IrValue::u32(n),
            })
            .collect()
    }

    #[test]
    fn inference_reuses_declarations_but_keeps_layouts_calls_and_errors_private()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("wire.x"),
            r#"pub struct Byte { x: u8 }
pub struct Word { x: u16 }
pub fn byte(x: u8) -> Byte { Byte { x } }
pub fn word(x: u16) -> Word { Word { x } }
pub fn identity(x: u8) -> u8 { x }"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let uses = crate::parse_module("use wire;")?.uses;
        let mut live = ImportResolver::new(&uses, &options)?;
        let byte = Type::unsigned(8);
        let word = Type::unsigned(16);
        assert_eq!(live.resolve("wire", "identity", vec![byte.clone()])?.0, 0);

        // Both probes inherit the live call at ID 0 and assign ID 1 privately.
        for (function, record, ty, witnesses) in [
            ("byte", "Byte", byte.clone(), 1),
            ("word", "Word", word.clone(), 0),
        ] {
            let mut probe = live.for_inference_probe();
            assert_eq!(
                probe.resolve("wire", function, vec![ty.clone()])?,
                (1, Type::Named(format!("wire::{record}")))
            );
            assert_eq!(probe.structs.type_witnesses(), witnesses);
            assert_eq!(probe.struct_defs().len(), 1);
            assert_eq!(probe.struct_defs()[0].fields[0].ty, ty);
            probe.recycle_inference();
        }

        let mut failed = live.for_inference_probe();
        let error = failed
            .resolve("wire", "word", vec![byte.clone()])
            .unwrap_err();
        assert_eq!(failed.resolve_named("wire", "Byte").unwrap_err(), error);
        failed.recycle_inference();
        let mut recovered = live.for_inference_probe();
        recovered.resolve_named("wire", "Byte")?;
        assert_eq!(recovered.structs.type_witnesses(), 1);
        assert!(live.struct_defs().is_empty());
        assert_eq!(live.resolve("wire", "word", vec![word])?.0, 1);
        assert_eq!(live.finish()?.batches[0].call_ids, [0, 1]);
        Ok(())
    }

    #[test]
    fn inference_retries_an_inherited_constexpr_call_after_registering_its_layout()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("wire.x"),
            r#"pub struct Byte { x: u8 }
pub struct Size { width: u32 }
pub fn make() -> Size { Size { width: 8 } }"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let uses = crate::parse_module("use wire;")?.uses;
        let mut live = ImportResolver::new(&uses, &options)?;
        let (id, size) = live.resolve("wire", "make", vec![])?;
        let mut probe = live.for_inference_probe();
        probe.resolve_named("wire", "Byte")?;
        assert_eq!(probe.structs.type_witnesses(), 1);
        let work = probe.constant_work;
        for _ in 0..3 {
            assert_eq!(
                probe.evaluate_constant_call(id, vec![]).unwrap_err(),
                "constexpr call to 'wire::make': unknown struct 'wire::Size'"
            );
        }
        assert_eq!(probe.constant_work, work);
        assert_eq!(probe.resolve_named("wire", "Size")?, size);
        assert_eq!(
            probe.evaluate_constant_call(id, vec![])?,
            IrValue::make_tuple(&[IrValue::u32(8)])
        );
        probe.recycle_inference();

        let mut next = live.for_inference_probe();
        next.resolve_named("wire", "Byte")?;
        assert_eq!(next.structs.type_witnesses(), 0);

        // A failed native call still takes precedence over a missing layout.
        let error = next
            .resolve("wire", "make", vec![Type::unsigned(8)])
            .unwrap_err();
        assert_eq!(next.evaluate_constant_call(id, vec![]).unwrap_err(), error);
        Ok(())
    }

    #[test]
    fn nested_inference_retries_an_unrenderable_signature_without_losing_declarations()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("wire.x"),
            r#"pub struct Byte { x: u8 }
pub struct Packet<N: u32> { data: uN[N] }
pub fn payload<N: u32, M: u32 = {N + u32:1}>(p: Packet<N>)
    -> uN[if true { let w = M; w } else { M }] { p.data as uN[M] }"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let uses = crate::parse_module("use wire;")?.uses;
        let mut session = NativeSession::default();
        let live = ImportResolver::with_bindings(
            &uses,
            &options,
            None,
            DslxSourceLoader::new(
                xlsynth::default_dslx_stdlib_path(),
                &options.additional_search_paths,
            ),
            ImportBackend::Native,
            Some(&mut session),
        )
        .map_err(|failure| failure.message)?
        .ok_or("missing native imports")?;
        let mut outer = live.for_inference_probe();
        let width = u32_args(&[8]);
        let packet = outer.resolve_applied("wire", "Packet", &width)?;
        let mut nested = outer.for_inference_probe();
        nested.resolve_named("wire", "Byte")?;
        assert_eq!(nested.structs.type_witnesses(), 1);

        // The outer probe knows this specialization, but the nested probe
        // cannot spell it until it has reflected the same layout itself.
        let data = vec![Some(packet.clone())];
        // The local let requires native capture analysis, but only once.
        let contexts = session.stats.get().native_contexts;
        let work = nested.explicit_work;
        for _ in 0..3 {
            assert!(
                nested
                    .signature_from_known_data("wire", "payload", vec![], data.clone())
                    .is_none()
            );
        }
        assert_eq!(session.stats.get().native_contexts, contexts + 1);
        assert_eq!(nested.data_signature_probes, 0);
        assert_eq!(nested.explicit_work, work);

        // Overriding M removes its dependency on N, so the result no longer
        // needs a spelling for Packet or a value for the first formal.
        let explicit = BoundParametricArgument::Value(width[0].clone());
        let overridden = nested
            .signature_from_known_data("wire", "payload", vec![None, Some(explicit)], data.clone())
            .ok_or("missing independent signature")?;
        assert_eq!(overridden.result, Some(Type::unsigned(8)));
        assert_eq!(nested.resolve_applied("wire", "Packet", &width)?, packet);
        let signature = nested
            .signature_from_known_data("wire", "payload", vec![], data)
            .ok_or("missing signature after registering Packet")?;
        assert_eq!(signature.result, Some(Type::unsigned(9)));
        nested.recycle_inference();

        let mut next = outer.for_inference_probe();
        next.resolve_named("wire", "Byte")?;
        assert_eq!(next.structs.type_witnesses(), 0);
        assert_eq!(outer.struct_defs().len(), 1);
        Ok(())
    }

    #[test]
    fn mixed_struct_bindings_preserve_alias_types_defaults_and_phantom_identity()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("flags.x"),
            r#"
type Enabled = bool;
type Width = u32;
pub struct Tag<Z: Width, B: Enabled = {Z == u32:4}> { x: u8 }
pub type DefaultTag = Tag<4>;
pub struct Frame { tags: DefaultTag[1] }
pub fn frame() -> Frame { zero!<Frame>() }
const W = u32:8;
pub struct SizedTag<W: Width, V: uN[W]> { x: u8 }
pub type WideTag = SizedTag<32, u32:13>;
pub fn flag() -> SizedTag<1, true> { zero!<SizedTag<1, true>>() }
pub struct Unsupported<T: s1> { x: u8 }
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let uses = crate::parse_module("use flags;")?.uses;
        let mut resolver = ImportResolver::new(&uses, &options)?;
        let mut values = u32_args(&[4]);
        values.push(BoundParametricValue {
            ty: Type::Bool,
            value: IrValue::bool(true),
        });
        // Reflect the nested instance before asking for its alias or template.
        let (_, result) = resolver.resolve("flags", "frame", vec![])?;
        let Type::Named(frame) = result else {
            panic!("expected Frame")
        };
        let layout = resolver
            .struct_defs()
            .iter()
            .find(|def| def.name == frame)
            .ok_or("missing Frame")?;
        let tag = Type::Named("flags::Tag<u32:4, true>".into());
        assert_eq!(layout.fields[0].ty, Type::array(tag.clone(), 1));
        assert_eq!(
            resolver.struct_parametric_type("flags", "Tag", &[])?,
            values[0].ty
        );
        assert_eq!(
            resolver.struct_parametric_type("flags", "Tag", &values[..1])?,
            Type::Bool
        );
        assert_eq!(resolver.resolve_named("flags", "DefaultTag")?, tag);
        assert_eq!(resolver.resolve_applied("flags", "Tag", &values[..1])?, tag);
        assert_eq!(resolver.resolve_applied("flags", "Tag", &values)?, tag);
        assert_eq!(
            resolver.struct_parametric_values("flags::Tag", "flags::Tag<u32:4, true>")?,
            Some(values.as_slice())
        );
        values[1].value = IrValue::bool(false);
        assert_eq!(
            resolver.resolve_applied("flags", "Tag", &values)?,
            Type::Named("flags::Tag<u32:4, false>".into())
        );
        let wide = u32_args(&[32, 13]);
        let wide_name = Type::Named("flags::SizedTag<u32:32, u32:13>".into());
        assert_eq!(resolver.resolve_named("flags", "WideTag")?, wide_name);
        assert_eq!(
            resolver.struct_parametric_type("flags", "SizedTag", &wide[..1])?,
            wide[1].ty
        );
        assert_eq!(
            resolver.resolve_applied("flags", "SizedTag", &wide)?,
            wide_name
        );
        let narrow_name = Type::Named("flags::SizedTag<u32:1, true>".into());
        assert_eq!(resolver.resolve("flags", "flag", vec![])?.1, narrow_name);
        let mut narrow = u32_args(&[1]);
        assert_eq!(
            resolver.struct_parametric_type("flags", "SizedTag", &narrow)?,
            Type::Bool
        );
        narrow.push(BoundParametricValue {
            ty: Type::Bool,
            value: IrValue::bool(true),
        });
        assert_eq!(
            resolver.resolve_applied("flags", "SizedTag", &narrow)?,
            narrow_name
        );
        Ok(())
    }

    #[test]
    fn applied_structs_share_native_layouts_with_aliases_and_inferred_results()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("wire.x"),
            r#"
pub struct Tag<N: u32 = {u32:7}, M: u32 = {N + N}> { value: u8 }
pub type Seven = Tag<7>;
pub fn make(x: u8) -> Seven { Seven { value: x } }
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let uses = crate::parse_module("use wire;")?.uses;
        for inferred_first in [false, true] {
            let mut resolver = ImportResolver::new(&uses, &options)?;
            let byte = Type::Bits {
                signed: false,
                width: 8,
            };
            let expected = Type::Named("wire::Tag<u32:7, u32:14>".into());
            if inferred_first {
                assert_eq!(
                    resolver.resolve("wire", "make", vec![byte.clone()])?.1,
                    expected
                );
            }
            for args in [&[][..], &[7], &[7, 14]] {
                assert_eq!(
                    resolver.resolve_applied("wire", "Tag", &u32_args(args))?,
                    expected
                );
            }
            assert_eq!(resolver.resolve_named("wire", "Tag")?, expected);
            assert_eq!(resolver.resolve_named("wire", "Seven")?, expected);
            assert_eq!(resolver.resolve("wire", "make", vec![byte])?.1, expected);
            assert_eq!(resolver.struct_defs().len(), 1);
            let probes = resolver.structs.type_witnesses();
            assert_eq!(
                resolver.resolve_applied("wire", "Tag", &u32_args(&[7]))?,
                expected
            );
            assert_eq!(resolver.structs.type_witnesses(), probes);
            assert_ne!(
                resolver.resolve_applied("wire", "Tag", &u32_args(&[7, 15]))?,
                expected
            );
            assert_eq!(resolver.struct_defs().len(), 2);
        }
        Ok(())
    }

    #[test]
    fn invalid_applications_validate_the_template_before_probing_and_check_all_bindings()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("wire.x"),
            r#"#![feature(generics)]
pub struct Pair<N: u32, M: u32> { x: u8 }
pub type Alias = Pair<1, 2>;
pub struct Plain { x: u8 }
struct Hidden<N: u32> { x: u8 }
pub fn value() -> u8 { u8:0 }
pub struct Small<N: u8> { x: u8 }
pub struct Generic<N: u32, T: type = u8> { x: T }
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let uses = crate::parse_module("use wire;")?.uses;
        let mut resolver = ImportResolver::new(&uses, &options)?;
        for member in ["Hidden", "Missing", "Plain", "value", "Alias", "Pair<1, 2>"] {
            assert_eq!(
                resolver
                    .resolve_applied("wire", member, &u32_args(&[1]))
                    .unwrap_err(),
                format!(
                    "type application 'wire::{member}' requires a public parametric DSLX struct declaration"
                )
            );
        }
        assert_eq!(resolver.structs.type_witnesses(), 0);
        assert_eq!(
            resolver.resolve_applied("wire", "Pair", &u32_args(&[1, 2]))?,
            Type::Named("wire::Pair<u32:1, u32:2>".into())
        );
        for (member, args) in [
            ("Pair", &[][..]),
            ("Pair", &[1]),
            ("Pair", &[1, 2, 3]),
            ("Small", &[1]),
            ("Generic", &[1]),
            ("Generic", &[1, 2]),
        ] {
            let mut resolver = ImportResolver::new(&uses, &options)?;
            let error = resolver
                .resolve_applied("wire", member, &u32_args(args))
                .unwrap_err();
            assert!(error.starts_with(&format!("wire::{member}<")), "{error}");
            // Retrying against failed ImportData can abort inside libxls v0.61.
            // Every entrypoint that could issue another probe retains the
            // error.
            assert_eq!(
                resolver
                    .resolve_applied("wire", "Pair", &u32_args(&[1]))
                    .unwrap_err(),
                error
            );
            assert_eq!(resolver.resolve_named("wire", "Alias").unwrap_err(), error);
            assert_eq!(
                resolver.resolve("wire", "value", vec![]).unwrap_err(),
                error
            );
            assert_eq!(resolver.finish().unwrap_err(), error);
        }
        Ok(())
    }

    #[test]
    fn import_argument_types_use_dslx_widths_and_reject_nested_nominals() {
        let module =
            crate::parse_module("extern fn f(x: (uN[0], s64, uN[65], (Packet,)[2])) -> ();")
                .unwrap();
        let mut ty = module.externs[0].params[0].ty.clone();
        assert_eq!(ty.to_string(), "(uN[0], s64, uN[65], (Packet,)[2])");
        assert_eq!(
            normalize_import_type(&mut ty, &[], &[]).unwrap_err(),
            "unsupported nominal type 'Packet' in imported function signature"
        );
    }

    #[test]
    fn invalid_use_components_from_a_programmatic_ast_are_rejected_before_loading_dslx() {
        for name in [
            "",
            ".m",
            "m..n",
            "foo::bar",
            "x\0y",
            "f(); } fn injected() {",
        ] {
            let declaration = UsePath {
                location: Default::default(),
                components: vec![name.to_owned()],
                alias: None,
            };
            assert!(ImportResolver::new(&[declaration], &ImportOptions::default()).is_err());
        }
        let mut module = crate::parse_module("use std as lib;").unwrap();
        module.uses[0].alias = Some("bad::alias".into());
        assert_eq!(
            crate::check_module(&module).unwrap_err(),
            "invalid use alias 'bad::alias'"
        );
        let empty = UsePath {
            location: Default::default(),
            components: Vec::new(),
            alias: None,
        };
        assert!(ImportResolver::new(&[empty], &ImportOptions::default()).is_err());
        let deep = UsePath {
            location: Default::default(),
            components: vec!["x".into(); MAX_SYNTAX_DEPTH + 1],
            alias: None,
        };
        let Err(error) = ImportResolver::new(&[deep], &ImportOptions::default()) else {
            panic!("expected an excessive use path to fail");
        };
        assert_eq!(
            error,
            format!("DSLX use path exceeds {MAX_SYNTAX_DEPTH} components")
        );
    }

    #[test]
    fn a_module_shadows_a_same_named_member_even_when_the_module_is_invalid()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::create_dir(dir.path().join("fabric"))?;
        fs::write(
            dir.path().join("fabric.x"),
            "pub fn leaf() -> u8 { u8:1 } pub fn plain() -> u8 { u8:2 }",
        )?;
        let leaf = dir.path().join("fabric/leaf.x");
        fs::write(&leaf, "pub fn child() -> u8 { u8:3 }")?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let declarations = crate::parse_module("use fabric::{leaf, plain};")?.uses;
        let resolver = ImportResolver::new(&declarations, &options)?;
        assert_eq!(
            resolver.lookup("leaf::child")?,
            Some(("fabric.leaf".into(), "child".into())),
        );
        assert_eq!(
            resolver.lookup("plain")?,
            Some(("fabric".into(), "plain".into())),
        );
        assert!(resolver.lookup("leaf").is_err());
        assert!(resolver.lookup("plain::child").is_err());
        assert_eq!(resolver.lookup("local")?, None);

        fs::write(&leaf, "pub fn child() -> u8 { missing }")?;
        assert!(ImportResolver::new(&declarations, &options).is_err());
        for source in ["use missing;", "use fabric::missing;"] {
            let module = crate::parse_module(source)?;
            assert!(
                ImportResolver::new(&module.uses, &options).is_err(),
                "{source}"
            );
        }
        Ok(())
    }

    #[test]
    fn private_native_types_and_functions_are_rejected_at_import_or_qualified_use()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("device.x"),
            "struct Hidden { x: u8 } fn hidden(x: u8) -> u8 { x }",
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        for member in ["Hidden", "hidden"] {
            let unused = crate::parse_module(&format!(
                "use device::{member}; block b(clk, x: u8) -> u8 {{ x }}"
            ))?;
            let error = crate::check_module_with_options(&unused, &options).unwrap_err();
            assert!(
                error.contains(&format!(
                    "Member `{member}` of module `device` is not public"
                )),
                "{error}"
            );
        }
        for block in [
            "block b(clk, x: device::Hidden) -> u8 { x.x }",
            "block b(clk, x: u8) -> u8 { device::hidden(x) }",
        ] {
            let used = crate::parse_module(&format!("use device; {block}"))?;
            let error = crate::check_module_with_options(&used, &options).unwrap_err();
            assert!(error.contains("public"), "{error}");
        }
        Ok(())
    }

    #[test]
    fn use_bound_calls_diagnose_unlinkable_ir_names() -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        for (subject, function) in [("logic'", "identity"), ("logic", "identity'")] {
            fs::write(
                dir.path().join(format!("{subject}.x")),
                format!("pub fn {function}(x: u8) -> u8 {{ x }}"),
            )?;
            let block = crate::parse_module(&format!(
                "use {subject}::{function}; block b(clk, x: u8) -> u8 {{ {function}(x) }}"
            ))?;
            assert_eq!(
                crate::check_module_with_options(&block, &options).unwrap_err(),
                format!(
                    "block 'b': result: cannot link '{subject}::{function}': XLS IR function symbols require module and function names made of letters, digits, and underscores"
                )
            );
        }
        Ok(())
    }

    #[test]
    fn nested_struct_calls_reuse_dslx_provenance_in_either_declaration_order()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        for (module, source) in [
            ("b_function", "pub fn Header() -> u8 { u8:0 }"),
            ("c_other", "pub struct Header { tag: u8, channel: u8 }"),
            ("d_constant", "pub const Header = u8:0;"),
            ("z_protocol", "pub struct Header { tag: u8, channel: u8 }"),
            (
                "public_api",
                "import z_protocol; pub type Payload = z_protocol::Header;",
            ),
            (
                "a_factory",
                r#"
import b_function;
import c_other;
import d_constant;
import z_protocol;
pub struct Envelope { header: z_protocol::Header }
pub fn make(x: u8) -> Envelope {
    Envelope { header: z_protocol::Header { tag: x, channel: x + u8:1 } }
}
pub fn read(h: z_protocol::Header) -> u8 { h.channel }
"#,
            ),
        ] {
            fs::write(dir.path().join(format!("{module}.x")), source)?;
        }
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let uses = crate::parse_module("use public_api; use a_factory; use c_other;")?.uses;
        let byte = Type::Bits {
            signed: false,
            width: 8,
        };
        for alias_first in [true, false] {
            let mut resolver = ImportResolver::new(&uses, &options)?;
            if alias_first {
                resolver.resolve_named("public_api", "Payload")?;
            }
            let (_, envelope) = resolver.resolve("a_factory", "make", vec![byte.clone()])?;
            let Type::Named(name) = envelope else {
                panic!("expected Envelope")
            };
            let def = resolver
                .struct_defs()
                .iter()
                .find(|def| def.name == name)
                .ok_or("missing Envelope")?;
            let [field] = def.fields.as_slice() else {
                panic!("expected one Envelope field")
            };
            assert_eq!(field.name, "header");
            let header = field.ty.clone();
            // In the function-first order this call must have a public spelling
            // for the projected field before BX has seen the explicit alias.
            let (_, result) = resolver.resolve("a_factory", "read", vec![header.clone()])?;
            assert_eq!(result, byte);
            assert_eq!(header, resolver.resolve_named("public_api", "Payload")?);
            assert_ne!(header, resolver.resolve_named("c_other", "Header")?);
            let imports = resolver.finish()?;
            assert_eq!(imports.type_witnesses, 1, "alias_first={alias_first}");
            let [batch] = imports.batches.as_slice() else {
                panic!("expected one factory batch")
            };
            let make = batch
                .package
                .get_fn("__a_factory__make")
                .ok_or("missing make")?;
            let read = batch
                .package
                .get_fn("__a_factory__read")
                .ok_or("missing read")?;
            let made =
                eval_fn_in_package_value(&batch.package, make, &[IrValue::make_ubits(8, 41)?]);
            let read = eval_fn_in_package_value(&batch.package, read, &[made.get_element(0)?]);
            assert_eq!(read, IrValue::make_ubits(8, 42)?);
        }
        Ok(())
    }

    #[test]
    fn unrelated_struct_imports_work_with_a_public_declaration_named_self()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(dir.path().join("other.x"), "pub struct self { v: u8 }")?;
        fs::write(
            dir.path().join("wire.x"),
            r#"import other;
struct Hidden { v: u8 }
pub type self = Hidden;
pub type value_t = Hidden;
pub fn make(x: u8) -> Hidden { Hidden { v: x } }
pub fn read(value: Hidden) -> u8 { value.v }
"#,
        )?;
        let paths = [dir.path()];
        let mut native = ImportData::new(None, &paths);
        dslx::parse_and_typecheck(
            "import wire; fn probe(x: u8) -> u8 { let v: wire::value_t = wire::make(x); wire::read(v) }",
            "probe.x",
            "probe",
            &mut native,
        )?;
        let block = crate::parse_module(
            "use wire; block b(clk, x: u8) -> u8 { let v: wire::value_t = wire::make(x); wire::read(v) }",
        )?;
        let options = ImportOptions {
            additional_search_paths: paths.to_vec(),
            ..Default::default()
        };
        crate::check_module_with_options(&block, &options)?;
        Ok(())
    }

    #[test]
    fn public_alias_resolves_against_the_import_snapshot_after_its_private_struct_is_renamed()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        let wire = dir.path().join("wire.x");
        fs::write(
            &wire,
            r#"
struct Hidden { tag: u8 }
pub type Item = Hidden;
pub struct Envelope { item: Hidden }
pub fn read(value: Hidden) -> u8 { value.tag }
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let uses = crate::parse_module("use wire;")?.uses;
        let mut resolver = ImportResolver::new(&uses, &options)?;
        // Source discovery now sees Item as a spelling for a different
        // declaration. The original graph still resolves it to Hidden.
        fs::write(
            wire,
            "struct Renamed { payload: u32 } pub type Item = Renamed;",
        )?;

        let Type::Named(name) = resolver.resolve_named("wire", "Envelope")? else {
            panic!("expected Envelope");
        };
        let envelope = resolver
            .struct_defs()
            .iter()
            .find(|def| def.name == name)
            .ok_or("missing Envelope layout")?;
        let [item] = envelope.fields.as_slice() else {
            panic!("expected one Envelope field");
        };
        resolver.resolve("wire", "read", vec![item.ty.clone()])?;
        let imports = resolver.finish()?;
        let [batch] = imports.batches.as_slice() else {
            panic!("expected one wire batch");
        };
        let read = batch.package.get_fn("__wire__read").ok_or("missing read")?;
        let value = IrValue::parse_typed("(bits[8]:42)")?;
        assert_eq!(
            eval_fn_in_package_value(&batch.package, read, &[value]),
            IrValue::make_ubits(8, 42)?
        );
        Ok(())
    }

    #[test]
    fn projecting_a_private_field_does_not_probe_an_unrelated_function_use()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(dir.path().join("helper.x"), "pub fn read() -> u8 { u8:42 }")?;
        fs::write(
            dir.path().join("factory.x"),
            r#"#![feature(type_inference_v1)]
#![feature(use_syntax)]
use helper::read;
struct Hidden { tag: u8 }
pub struct Frame { hidden: Hidden }
pub fn make() -> Frame { zero!<Frame>() }
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let bx = crate::parse_module(
            "use factory; block sample(clk) -> u8 { factory::make().hidden.tag }",
        )?;
        let checked = crate::check_module_with_options(&bx, &options)?;
        assert_eq!(checked.imported_calls().len(), 1);
        Ok(())
    }

    #[test]
    fn use_leaf_keeps_its_alias_when_the_exported_type_changes() -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        let wire = dir.path().join("wire.x");
        fs::write(
            dir.path().join("factory.x"),
            r#"#![feature(type_inference_v1)]
#![feature(use_syntax)]
use wire::Item;
pub struct Envelope { header: Item }
pub fn make() -> Envelope { zero!<Envelope>() }
pub fn read(header: Item) -> u8 { header.channel + u8:42 }
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let uses = crate::parse_module("use factory;")?.uses;
        for replacement in [
            "pub struct Item { other: u32 }",
            "pub type Item = u32;",
            "pub enum Item : u8 { ZERO = 0 }",
            // The pinned member API cannot enumerate this sum's name. The
            // generated read parameter must recover it from the checked use.
            "pub enum Item { None, Some(u8), }",
        ] {
            fs::write(
                &wire,
                "struct Header { channel: u8 } pub type Item = Header;",
            )?;
            let mut resolver = ImportResolver::new(&uses, &options)?;
            fs::write(&wire, replacement)?;

            resolver.resolve("factory", "make", vec![])?;
            let [_, envelope] = resolver.struct_defs() else {
                panic!("expected Header and Envelope layouts");
            };
            resolver.resolve("factory", "read", vec![envelope.fields[0].ty.clone()])?;
            let imports = resolver.finish()?;
            let package = &imports.batches[0].package;
            let make = package.get_fn("__factory__make").ok_or("missing make")?;
            let read = package.get_fn("__factory__read").ok_or("missing read")?;
            let envelope = eval_fn_in_package_value(package, make, &[]);
            assert_eq!(
                eval_fn_in_package_value(package, read, &[envelope.get_element(0)?]),
                IrValue::make_ubits(8, 42)?,
                "{replacement}"
            );
        }
        Ok(())
    }

    #[test]
    fn register_alias_names_an_opaque_dslx_use_leaf_in_either_order() -> Result<(), Box<dyn Error>>
    {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("wire.x"),
            "pub struct Header { channel: u8 } pub type Item = Header;",
        )?;
        fs::write(
            dir.path().join("public_api.x"),
            "import wire; pub type Payload = wire::Header;",
        )?;
        fs::write(
            dir.path().join("factory.x"),
            r#"#![feature(type_inference_v1)]
#![feature(use_syntax)]
use wire::Item;
pub struct Envelope { header: Item }
pub fn make() -> Envelope { zero!<Envelope>() }
pub fn read(value: Item) -> u8 { value.channel }
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let reg = "reg packet: (Payload[1], u8);";
        let calls = "let frame = factory::make(); let channel = factory::read(frame.header);";
        for (first, second) in [(reg, calls), (calls, reg)] {
            let bx = format!(
                r#"use public_api::Payload;
use factory;
block sample(clk) -> u8 {{
    {first}
    {second}
    packet := ([frame.header], channel);
    packet.1
}}"#
            );
            let checked = crate::check_module_with_options(&crate::parse_module(&bx)?, &options)?;
            assert_eq!(checked.imported_calls().len(), 2);
            assert_eq!(checked.imports.type_witnesses, 1, "{bx}");
        }

        let consumer = format!("block consume(clk) -> u8 {{ {calls} channel }}");
        let storage = format!("block store(clk) -> u8 {{ {reg} packet := packet; packet.1 }}");
        for (first, second) in [(&consumer, &storage), (&storage, &consumer)] {
            let bx = format!("use public_api::Payload; use factory;\n{first}\n{second}");
            let checked = crate::check_module_with_options(&crate::parse_module(&bx)?, &options)?;
            assert_eq!(checked.imported_calls().len(), 2);
            assert_eq!(checked.imports.type_witnesses, 1, "{bx}");
        }

        for statements in [
            "let public_api = x; reg packet: public_api::Missing;",
            "let public_api = child(); reg packet: public_api::Missing;",
        ] {
            let bx = format!(
                r#"use public_api;
block child(clk) -> u8 {{ u8:0 }}
block sample(clk, x: u8) -> u8 {{ {statements} packet := x; x }}"#
            );
            let shadow = crate::parse_module(&bx)?;
            assert_eq!(
                crate::check_module_with_options(&shadow, &options).unwrap_err(),
                "block 'sample': 'public_api' names a local value here"
            );
        }

        let invalid = crate::parse_module(
            r#"use public_api;
block sample(clk) -> u8 {
    reg saved: public_api::Payload;
    missing := saved;
    reg bad: public_api::Missing;
    saved := saved;
    bad := bad;
    saved.channel
}"#,
        )?;
        assert_eq!(
            crate::check_module_with_options(&invalid, &options).unwrap_err(),
            "block 'sample': 'missing' is not a declared register"
        );
        Ok(())
    }

    #[test]
    fn checked_batch_retains_only_runtime_callees() -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        // A user dependency can have the name of an ordinary generated module
        // and define a function with the name of the generated probe.
        fs::write(
            dir.path().join("bx_batch_0.x"),
            r#"#[extern_verilog("external_bound {fn} (.out({return}));")]
fn bound() -> u32 { u32:2 }
pub fn probe_0(x: u8) -> u8 {
    for (_i, acc): (u32, u8) in u32:0..bound() { acc + x }(x)
}"#,
        )?;
        fs::write(
            dir.path().join("wrapper.x"),
            "import bx_batch_0; pub fn apply(x: u8) -> u8 { bx_batch_0::probe_0(x) }",
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let module =
            crate::parse_module("use wrapper; block b(clk, x: u8) -> u8 { wrapper::apply(x) }")?;
        let checked = crate::check_module_with_options(&module, &options)?;
        let batch = &checked.imports.batches[0];
        assert_eq!(batch.roots, ["__wrapper__apply"]);
        // DSLX folds bound() into the trip count. The snapshot keeps apply,
        // the user's probe_0 and its loop body.
        assert!(batch.package.get_fn("__bx_batch_0__probe_0").is_some());
        assert!(batch.package.get_fn("__bx_batch_0__bound").is_none());
        assert_eq!(batch.package.members.len(), 3);
        xlsynth_pir::ir_verify::verify_package(&batch.package)?;
        Ok(())
    }
}
