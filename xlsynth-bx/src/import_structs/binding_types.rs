// SPDX-License-Identifier: Apache-2.0

//! Resolve native function annotations under the caller's explicit bindings.

use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;

use xlsynth::dslx::ImportData;

use super::outline_graph::{DeclId, SourceModule};
use super::specialization::{can_bind_local, unqualified_tokens};
use super::{ImportedStructs, NativeSourceFiles, ResolvedShape, probe_callee, probe_function};
use crate::ast::Type;
use crate::dslx_import::{ProbeCapture, SignatureInputs, TypeWitness};
use crate::parser::outline::{WrittenFunctionSignature, argument_identity};
use crate::parser::source_bytes::decode_dslx_source;
use crate::parser::{dslx_tokens, fixed_width, parse_value_type};
use crate::typed::BoundParametricArgument;
use crate::{OutlineFunctionParametric, OutlineShape, OutlineType};

/// Allocate witness declaration names outside the source's existing
/// identifiers.
pub(super) fn witness_names<'a>(
    source: &[u8],
    prefix: &'a str,
) -> impl Iterator<Item = String> + 'a {
    let occupied: BTreeSet<_> = source
        .split(|b| !b.is_ascii_alphanumeric() && *b != b'_')
        .filter_map(|word| {
            std::str::from_utf8(word.strip_prefix(prefix.as_bytes())?)
                .ok()?
                .parse::<usize>()
                .ok()
        })
        .collect();
    (0..)
        .filter(move |id| !occupied.contains(id))
        .map(move |id| format!("{prefix}{id}"))
}

/// The position of an annotation in a native function declaration.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum FunctionAnnotation {
    Binding(usize),
    Parameter(usize),
    Result,
}

impl FunctionAnnotation {
    /// The written type and the lexical formals which can occur in it.
    fn written<'a>(
        self,
        owner: &'a SourceModule,
        function: &str,
    ) -> Result<(Option<&'a OutlineType>, &'a [OutlineFunctionParametric]), String> {
        let formals = owner
            .outline
            .function_parametrics
            .get(function)
            .ok_or_else(|| {
                format!(
                    "'{}::{function}' requires a public parametric DSLX function",
                    owner.subject
                )
            })?;
        match self {
            Self::Binding(index) => {
                let binding = formals.get(index).ok_or_else(|| {
                    format!(
                        "'{}::{function}' expects at most {} parametric arguments",
                        owner.subject,
                        formals.len()
                    )
                })?;
                Ok((Some(&binding.ty), &formals[..index]))
            }
            Self::Parameter(index) => {
                let annotation = owner
                    .function_signature(function)
                    .and_then(|signature| signature.params.as_ref())
                    .and_then(|params| params.get(index))
                    .map(|(_, ty)| ty);
                Ok((annotation, formals))
            }
            Self::Result => Ok((owner.outline.functions.get(function), formals)),
        }
    }
}

/// Plans for known prefix lengths and the concrete annotations they produce.
#[derive(Default)]
pub(crate) struct FunctionAnnotationCache {
    pub(crate) plans: BTreeMap<usize, FunctionAnnotationPlan>,
    /// Count isolated native attempts even when they produce no cached type.
    pub(crate) probes: usize,
    /// Only supplied bindings that influence the annotation identify a result.
    /// Their positions distinguish explicit overrides from declaration
    /// defaults.
    pub(crate) results: HashMap<Vec<(usize, BoundParametricArgument)>, Type>,
}

/// Declaration positions included in an annotation witness, with supplied
/// arguments preceding the bindings evaluated from their written defaults.
pub(crate) struct FunctionAnnotationBindings {
    indices: Vec<usize>,
    supplied_count: usize,
}

impl FunctionAnnotationBindings {
    pub(crate) fn supplied(&self) -> &[usize] {
        &self.indices[..self.supplied_count]
    }
}

/// Dependencies of a written signature for one explicit prefix length. Only
/// the omitted formals can contribute references from their defaults.
pub(super) struct DataSignaturePlan {
    formal_refs: Vec<SignatureReferences>,
    field_refs: Vec<SignatureReferences>,
    names: OnceCell<DataSignatureNames>,
}

/// Collision-free names for the isolated witness and its empty-array slots.
struct DataSignatureNames {
    name: String,
    capture: String,
    slots: Vec<String>,
}

/// The original declaration slots referenced by one native type or default.
#[derive(Default, Eq, Ord, PartialEq, PartialOrd)]
struct SignatureReferences {
    formals: BTreeSet<usize>,
    data: BTreeSet<usize>,
}

impl SignatureReferences {
    fn available(&self, formals: &[bool], data: &[bool]) -> bool {
        self.formals.iter().all(|&index| formals[index])
            && self.data.iter().all(|&index| data[index])
    }
}

/// The declarations and actuals needed by the remaining open annotations.
#[derive(PartialEq, Eq)]
struct GroundedProjection {
    formals: BTreeSet<usize>,
    data: BTreeSet<usize>,
    fields: Vec<usize>,
}

/// Available data evidence for each binding, and the annotations it can
/// resolve.
struct GroundedFields {
    evidence: Vec<Vec<usize>>,
    slots: Vec<usize>,
}

impl GroundedFields {
    /// Follow prerequisites toward the supplied actuals and concrete operands.
    /// Data which uses an already fixed binding contributes no new evidence.
    fn projection(
        &self,
        slots: &[usize],
        include_evidence: impl Fn(usize) -> bool,
        formals: &[SignatureReferences],
        fields: &[SignatureReferences],
    ) -> GroundedProjection {
        let mut pending: Vec<_> = slots.iter().map(|&i| &fields[i]).collect();
        let mut projection = GroundedProjection {
            formals: BTreeSet::new(),
            data: BTreeSet::new(),
            fields: slots.to_vec(),
        };
        while let Some(refs) = pending.pop() {
            for &i in &refs.data {
                if projection.data.insert(i) {
                    pending.push(&fields[i]);
                }
            }
            for &i in &refs.formals {
                if projection.formals.insert(i) {
                    pending.push(&formals[i]);
                    for &j in &self.evidence[i] {
                        if include_evidence(j) && projection.data.insert(j) {
                            pending.push(&fields[j]);
                        }
                    }
                }
            }
        }
        projection
    }
}

/// Find which omitted bindings data can infer, then select inputs used by the
/// projected fields. A typed operand which itself requires an unavailable
/// explicit argument cannot provide native inference evidence.
fn grounded_fields(
    arguments: &[Option<BoundParametricArgument>],
    data_types: &[Option<Type>],
    defaults: &[Option<String>],
    formals: &[SignatureReferences],
    fields: &[SignatureReferences],
) -> GroundedFields {
    let mut known_data: Vec<_> = data_types.iter().map(Option::is_some).collect();
    let mut known_formals = vec![false; formals.len()];
    let mut evidence = vec![Vec::new(); formals.len()];
    for (i, field) in fields.iter().take(data_types.len()).enumerate() {
        for &binding in &field.formals {
            evidence[binding].push(i);
        }
    }
    loop {
        for (i, refs) in formals.iter().enumerate() {
            let has_value = match arguments.get(i) {
                Some(explicit) => explicit.is_some(),
                None => defaults[i].is_some() || evidence[i].iter().any(|&j| known_data[j]),
            };
            known_formals[i] = has_value && refs.available(&known_formals, &known_data);
        }
        let mut changed = false;
        for (i, field) in fields.iter().take(known_data.len()).enumerate() {
            if known_data[i] && !field.available(&known_formals, &known_data) {
                known_data[i] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for (i, operands) in evidence.iter_mut().enumerate() {
        if i < arguments.len() || defaults[i].is_some() {
            operands.clear();
        } else {
            operands.retain(|&j| known_data[j]);
        }
    }
    let slots = fields
        .iter()
        .enumerate()
        .filter_map(|(i, field)| {
            (!data_types.get(i).is_some_and(Option::is_some)
                && field.available(&known_formals, &known_data))
            .then_some(i)
        })
        .collect();
    GroundedFields { evidence, slots }
}

/// How a native annotation acquires a concrete type from explicit arguments.
pub(crate) enum FunctionAnnotationPlan {
    TypeFormal,
    Concrete(Type),
    TypeArgument(usize),
    /// Native DSLX evaluates the annotation in the declaring module with
    /// bindings named by the annotation, their types, and any omitted defaults.
    Witness(FunctionAnnotationBindings),
    Unspecified,
}

/// Identify references to visible function bindings, using native capture to
/// distinguish local binders and field labels when their spelling overlaps.
fn lexical_references(
    syntax: &str,
    visible: impl Fn(&str) -> bool,
    capture: impl FnOnce() -> Result<Option<BTreeSet<String>>, String>,
) -> Result<BTreeSet<String>, String> {
    let tokens = dslx_tokens(syntax)?;
    let mut candidates = BTreeSet::new();
    let mut ambiguous = false;
    for (name, next) in unqualified_tokens(&tokens) {
        ambiguous |= can_bind_local(name);
        if visible(name) {
            candidates.insert(name.to_owned());
            ambiguous |= next == ":";
        }
    }
    if ambiguous
        && !candidates.is_empty()
        && let Some(captured) = capture()?
    {
        candidates.retain(|name| captured.contains(name));
    }
    Ok(candidates)
}

/// Follow free formals in an annotation through their types and defaults.
fn annotation_dependencies(
    annotation: &OutlineType,
    preceding: &[OutlineFunctionParametric],
    defaults: &[Option<String>],
    supplied: usize,
    data_names: &BTreeSet<&str>,
    capture: impl Fn(&str, bool, usize, bool) -> Result<Option<BTreeSet<String>>, String>,
) -> Result<Option<FunctionAnnotationBindings>, String> {
    let by_name: HashMap<_, _> = preceding
        .iter()
        .enumerate()
        .map(|(index, formal)| (formal.name.as_str(), index))
        .collect();
    let mut seen = BTreeSet::new();
    let mut pending = vec![(annotation.syntax.as_str(), preceding.len(), true)];
    // Only the data/result annotation can use a runtime operand. The types and
    // defaults of parametric bindings precede the entire data parameter list.
    let mut data_visible = true;
    while let Some((syntax, limit, is_type)) = pending.pop() {
        let references = lexical_references(
            syntax,
            |name| {
                (data_visible && data_names.contains(name))
                    || by_name
                        .get(name)
                        .is_some_and(|&index| index < limit && !seen.contains(&index))
            },
            || capture(syntax, is_type, limit, data_visible),
        )?;
        for name in references {
            if data_visible && data_names.contains(name.as_str()) {
                // A sibling invocation must retain this operand in scope.
                return Ok(None);
            }
            let index = by_name[name.as_str()];
            let formal = &preceding[index];
            seen.insert(index);
            pending.push((&formal.ty.syntax, index, true));
            if index >= supplied {
                let Some(default) = defaults[index].as_deref() else {
                    // The invocation's data arguments must determine this
                    // binding.
                    return Ok(None);
                };
                pending.push((default, index, formal.ty.syntax == "type"));
            }
        }
        data_visible = false;
    }
    let indices: Vec<_> = seen.into_iter().collect();
    Ok(Some(FunctionAnnotationBindings {
        supplied_count: indices.partition_point(|&i| i < supplied),
        indices,
    }))
}

impl ImportedStructs {
    pub(crate) fn function_parameter_count(&self, subject: &str, function: &str) -> Option<usize> {
        let owner = self.graph.module_reference(subject, &[])?;
        Some(owner.function_signature(function)?.params.as_ref()?.len())
    }

    /// Classify one annotation before BX checks the actual at this position.
    pub(crate) fn function_annotation_plan(
        &mut self,
        subject: &str,
        function: &str,
        position: FunctionAnnotation,
        supplied: usize,
        data: &mut ImportData,
    ) -> Result<FunctionAnnotationPlan, String> {
        let graph = Rc::clone(&self.graph);
        let owner = graph
            .module_reference(subject, &[])
            .ok_or_else(|| format!("unknown DSLX module '{subject}'"))?;
        let (annotation, preceding) = position.written(owner, function)?;
        let Some(annotation) = annotation else {
            return Ok(FunctionAnnotationPlan::Unspecified);
        };
        if matches!(position, FunctionAnnotation::Binding(_)) && annotation.syntax == "type" {
            return Ok(FunctionAnnotationPlan::TypeFormal);
        }
        // Written keywords like u32 are concrete, but parse_value_type expects
        // the type checker's display spelling (uN[32]).
        if let Some(width) = fixed_width(&annotation.syntax) {
            return Ok(FunctionAnnotationPlan::Concrete(Type::Bits {
                signed: annotation.syntax.starts_with('s'),
                width,
            }));
        }
        if let Ok(ty) = parse_value_type(&annotation.syntax) {
            return Ok(FunctionAnnotationPlan::Concrete(ty));
        }
        if let Some(index) = preceding
            .iter()
            .position(|f| f.ty.syntax == "type" && f.name == annotation.syntax)
            && index < supplied
        {
            return Ok(FunctionAnnotationPlan::TypeArgument(index));
        }
        if let OutlineShape::Name(path) = &annotation.shape
            && !annotation.syntax.contains('<')
            && let Some(id) = graph.reference(subject, path)
            && graph.has_public_member(&id.subject, &id.name)
            && matches!(
                graph.named(&id.subject, &id.name),
                Some(
                    ResolvedShape::Enum(_)
                        | ResolvedShape::Struct(_)
                        | ResolvedShape::Tuple(_)
                        | ResolvedShape::Array(_)
                )
            )
        {
            return self
                .resolve_exported_type(&id.subject, &id.name, data)
                .map(FunctionAnnotationPlan::Concrete);
        }
        let signature = owner
            .function_signature(function)
            .ok_or("missing DSLX function signature")?;
        let params = signature.params.as_deref().unwrap_or_default();
        let visible_params = match position {
            FunctionAnnotation::Binding(_) => &[][..],
            FunctionAnnotation::Parameter(index) => &params[..=index],
            FunctionAnnotation::Result => params,
        };
        let data_names = visible_params
            .iter()
            .map(|(name, _)| name.as_str())
            .collect::<BTreeSet<_>>();
        let bindings = annotation_dependencies(
            annotation,
            preceding,
            &signature.defaults,
            supplied,
            &data_names,
            |syntax, is_type, limit, data_visible| {
                let formals = preceding[..limit]
                    .iter()
                    .filter(|f| !data_visible || !data_names.contains(f.name.as_str()))
                    .map(|f| (f.name.as_str(), f.ty.syntax.as_str()));
                let operands = data_names.iter().copied().filter(|_| data_visible);
                self.captured_formals(
                    owner,
                    signature.declaration_end,
                    formals,
                    operands,
                    syntax,
                    is_type,
                )
            },
        )?;
        Ok(bindings.map_or(
            FunctionAnnotationPlan::Unspecified,
            FunctionAnnotationPlan::Witness,
        ))
    }

    /// All isolated annotation witnesses for this frozen source can use the
    /// same name. Do not scan the module until the needed actuals are bound.
    pub(crate) fn binding_witness_name(&self, subject: &str) -> Result<&str, String> {
        let owner = self
            .graph
            .module_reference(subject, &[])
            .ok_or("unknown DSLX declaring module")?;
        Ok(owner.binding_witness_name.get_or_init(|| {
            witness_names(&owner.source, "BXBindingType")
                .next()
                .expect("finite source")
        }))
    }

    /// Reflect the annotation in an isolated registry, retaining its aggregate
    /// spellings for rebinding. A typed probe parameter gives every nominal
    /// member a concrete projection, including enums without a zero value.
    pub(crate) fn reflect_function_annotation(
        &self,
        subject: &str,
        function: &str,
        position: FunctionAnnotation,
        bindings: &FunctionAnnotationBindings,
        name: &str,
        witness: &TypeWitness,
    ) -> Result<(Self, Type), String> {
        let owner = self
            .graph
            .module_reference(subject, &[])
            .ok_or("unknown DSLX declaring module")?;
        let (annotation, preceding) = position.written(owner, function)?;
        let annotation = annotation.ok_or("missing DSLX function annotation")?;
        let signature = owner
            .function_signature(function)
            .ok_or("missing DSLX function signature")?;
        let bindings = if bindings.indices.is_empty() {
            String::new()
        } else {
            let formals = bindings
                .indices
                .iter()
                .enumerate()
                .map(|(i, &index)| {
                    let formal = &preceding[index];
                    let mut binding = format!("{}: {}", formal.name, formal.ty.syntax);
                    if i >= bindings.supplied_count {
                        binding.push_str(" = ");
                        binding
                            .push_str(signature.defaults[index].as_ref().expect("planned default"));
                    }
                    binding
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!("<{formals}>")
        };
        let declaration = format!(
            "\npub struct {name}{bindings} {{ value: {} }}\n",
            annotation.syntax
        );
        let (before, after) = owner.source.split_at(signature.declaration_end);
        let (mut registry, mut isolated) =
            self.annotation_snapshot(subject, [before, declaration.as_bytes(), after].concat())?;
        let source = format!(
            "#![feature(generics)]\n{}fn probe({}) {{}}",
            witness.imports, witness.params
        );
        let checked = registry
            .check_probe(&source, "0bx_binding_type", &mut isolated)
            .map_err(|e| {
                format!(
                    "checking annotation '{}' of '{subject}::{function}': {e}",
                    annotation.syntax
                )
            })?;
        let probe = probe_function(&checked)?;
        let wrapper = checked
            .get_type_info()
            .get_type_for_type_annotation(&probe.get_param(0).get_type_annotation())
            .ok_or("missing concrete DSLX binding annotation")?;
        let shape = self.graph.resolve_type(subject, annotation);
        let ty = registry.reflect_at(
            &wrapper.get_struct_member_type(0),
            &mut isolated,
            Some(witness),
            Some(&shape),
            false,
            0,
        )?;
        Ok((registry, ty))
    }

    /// Reuse lexical dependencies, including native captures for ambiguous
    /// syntax. Availability and nominal spellings belong to the current query.
    fn data_signature_plan(
        &mut self,
        owner: &SourceModule,
        function: &str,
        supplied: usize,
        sig: &WrittenFunctionSignature,
        params: &[(String, OutlineType)],
    ) -> Result<Rc<DataSignaturePlan>, String> {
        let key = (
            DeclId {
                subject: owner.subject.clone(),
                name: function.into(),
            },
            supplied,
        );
        if let Some(plan) = self.data_signature_plans.get(&key) {
            return Ok(Rc::clone(plan));
        }
        let formals = &owner.outline.function_parametrics[function];
        let by_formal = formals
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.as_str(), i))
            .collect::<HashMap<_, _>>();
        let by_data = params
            .iter()
            .enumerate()
            .map(|(i, (name, _))| (name.as_str(), i))
            .collect::<HashMap<_, _>>();
        let references = |syntax: &str, is_type: bool, formal_limit: usize, data_limit: usize| {
            let data_index = |name: &str| by_data.get(name).copied().filter(|&i| i < data_limit);
            let formal_index =
                |name: &str| by_formal.get(name).copied().filter(|&i| i < formal_limit);
            let names = lexical_references(
                syntax,
                |name| data_index(name).is_some() || formal_index(name).is_some(),
                || {
                    let bindings = formals[..formal_limit]
                        .iter()
                        .filter(|f| data_index(&f.name).is_none())
                        .map(|f| (f.name.as_str(), f.ty.syntax.as_str()));
                    let operands = params[..data_limit].iter().map(|(name, _)| name.as_str());
                    self.captured_formals(
                        owner,
                        sig.declaration_end,
                        bindings,
                        operands,
                        syntax,
                        is_type,
                    )
                },
            )?;
            let mut refs = SignatureReferences::default();
            for name in names {
                if let Some(i) = data_index(&name) {
                    refs.data.insert(i);
                } else if let Some(i) = formal_index(&name) {
                    refs.formals.insert(i);
                }
            }
            Ok::<_, String>(refs)
        };
        let formal_refs = formals
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let mut refs = references(&f.ty.syntax, true, i, 0)?;
                if i >= supplied
                    && let Some(default) = &sig.defaults[i]
                {
                    refs.formals
                        .extend(references(default, f.ty.syntax == "type", i, 0)?.formals);
                }
                Ok::<_, String>(refs)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let field_refs = params
            .iter()
            .map(|(_, ty)| ty)
            .chain(owner.outline.functions.get(function))
            .enumerate()
            .map(|(i, ty)| references(&ty.syntax, true, formals.len(), (i + 1).min(params.len())))
            .collect::<Result<Vec<_>, _>>()?;
        let plan = Rc::new(DataSignaturePlan {
            formal_refs,
            field_refs,
            names: OnceCell::new(),
        });
        self.data_signature_plans.insert(key, Rc::clone(&plan));
        Ok(plan)
    }

    /// Ask DSLX which signature the independently typed data operands select.
    /// Empty-array operands carry open annotations at their original positions
    /// so later operand names cannot shadow earlier module bindings.
    pub(crate) fn signature_from_known_data(
        &mut self,
        request: &SignatureInputs,
        mut reserve_retry: impl FnMut(usize) -> bool,
        make_probe: impl Fn(&str, &Self, &BTreeSet<usize>, &BTreeSet<usize>) -> Result<String, String>,
        data: &mut ImportData,
    ) -> Result<Option<crate::dslx_import::FixedNativeSignature>, String> {
        let subject = request.module.as_str();
        let function = request.function.as_str();
        let arguments = &request.arguments;
        let data_types = &request.data;
        let graph = Rc::clone(&self.graph);
        let owner = graph
            .module_reference(subject, &[])
            .ok_or("missing DSLX module")?;
        let sig = owner
            .function_signature(function)
            .ok_or("missing DSLX function signature")?;
        let Some(params) = &sig.params else {
            return Ok(None);
        };
        if params.len() != data_types.len() {
            return Ok(None);
        }
        let plan = self.data_signature_plan(owner, function, arguments.len(), sig, params)?;
        let formal_refs = &plan.formal_refs;
        let field_refs = &plan.field_refs;
        let grounded = grounded_fields(
            arguments,
            data_types,
            &sig.defaults,
            formal_refs,
            field_refs,
        );
        if grounded.slots.is_empty() {
            return Ok(Some(crate::dslx_import::FixedNativeSignature {
                params: data_types.clone(),
                result: None,
            }));
        }
        let formals = &owner.outline.function_parametrics[function];
        let fields = params
            .iter()
            .map(|(_, ty)| ty)
            .chain(owner.outline.functions.get(function))
            .collect::<Vec<_>>();
        let DataSignatureNames {
            name,
            capture,
            slots: slot_names,
        } = plan.names.get_or_init(|| {
            let mut names = witness_names(&owner.source, "BXDataSignature");
            DataSignatureNames {
                name: names.next().expect("finite source"),
                capture: names.next().expect("finite source"),
                slots: names.take(fields.len()).collect(),
            }
        });
        let mut reflected = data_types.to_vec();
        reflected.push(None);
        let mut reflect = |projection: &GroundedProjection,
                           retry_source: Option<usize>|
         -> Result<Option<bool>, String> {
            // A nominal operand may not yet have a spelling in this registry.
            // Rendering hasn't touched the native context, so it's safe to
            // reuse.
            let Ok(source) = make_probe(name, self, &projection.formals, &projection.data) else {
                return Ok(None);
            };
            let bindings = projection
                .formals
                .iter()
                .map(|&i| {
                    let p = &formals[i];
                    let mut declaration = format!("{}: {}", p.name, p.ty.syntax);
                    if i >= arguments.len()
                        && let Some(default) = &sig.defaults[i]
                    {
                        declaration.push_str(" = ");
                        declaration.push_str(default);
                    }
                    declaration
                })
                .collect::<Vec<_>>()
                .join(", ");
            let bindings = if bindings.is_empty() {
                bindings
            } else {
                format!("<{bindings}>")
            };
            let mut inputs = Vec::new();
            let mut operands = Vec::new();
            let mut actuals = Vec::new();
            let mut projected = Vec::new();
            let slots: BTreeSet<_> = projection
                .fields
                .iter()
                .chain(&projection.data)
                .copied()
                .collect();
            for i in slots {
                let ty = fields[i];
                if projection.data.contains(&i) {
                    operands.push(format!("{}: {}", params[i].0, ty.syntax));
                    let arg = if params[i].0 == "_" {
                        slot_names[i].clone()
                    } else {
                        params[i].0.clone()
                    };
                    inputs.push(format!("{arg}: {}", ty.syntax));
                    actuals.push(arg);
                } else {
                    let hole = &slot_names[i];
                    projected.push((i, operands.len()));
                    operands.push(format!("{hole}: {}[0]", ty.syntax));
                    actuals.push("[]".into());
                }
            }
            // Infer binding values from the known inputs first. Then the empty
            // arrays can occupy their original declaration positions, even when
            // a later data operand supplied their width.
            let prefix = projection
                .formals
                .iter()
                .map(|&i| {
                    let f = &formals[i];
                    if f.ty.syntax == "type" {
                        f.name.clone()
                    } else {
                        format!("{{{}}}", f.name)
                    }
                })
                .collect::<Vec<_>>()
                .join(", ");
            let prefix = if prefix.is_empty() {
                prefix
            } else {
                format!("<{prefix}>")
            };
            let declaration = format!(
                "\nfn {capture}{bindings}({}) {{}}\npub fn {name}{bindings}({}) {{ {capture}{prefix}({}) }}\n",
                operands.join(", "),
                inputs.join(", "),
                actuals.join(", ")
            );
            if let Some(bytes) = retry_source
                && !reserve_retry(
                    bytes
                        .saturating_add(declaration.len())
                        .saturating_add(source.len()),
                )
            {
                return Ok(None);
            }
            let (before, after) = owner.source.split_at(sig.declaration_end);
            let (mut registry, mut isolated) = self
                .annotation_snapshot(subject, [before, declaration.as_bytes(), after].concat())?;
            // Unavailable native bindings can keep this partial invocation
            // open. Check it in an isolated module so final checking retains
            // its own diagnostics.
            let Ok(checked) = registry.check_probe(&source, "0bx_data_signature", &mut isolated)
            else {
                return Ok(Some(false));
            };
            let (outer, outer_info) = probe_callee(&checked, name)?;
            let native_owner = outer.get_body().get_owner_module();
            let calls = outer_info
                .build_function_call_graph(&native_owner)
                .map_err(|e| e.to_string())?;
            let callee = (0..calls.callee_count(&outer))
                .filter_map(|i| calls.get_callee(&outer, i))
                .find(|f| f.get_identifier() == *capture)
                .ok_or("missing signature capture function")?;
            let info = if callee.is_parametric() {
                outer_info
                    .get_unique_invocation_callee_data(&callee)
                    .and_then(|sites| sites.get(0))
                    .and_then(|site| site.derived_type_info())
                    .ok_or("missing type information for signature capture")?
            } else {
                checked
                    .get_type_info_for_module(&native_owner)
                    .ok_or("missing native type information")?
            };
            for (slot, index) in projected {
                let carrier = info
                    .get_type_for_type_annotation(&callee.get_param(index).get_type_annotation())
                    .ok_or("missing native signature annotations")?;
                if !carrier.is_array() || carrier.get_array_size() != 0 {
                    return Err("unexpected native signature carrier".into());
                }
                let shape = graph.resolve_type(subject, fields[slot]);
                let ty = registry.reflect_at(
                    &carrier.get_array_element_type(),
                    &mut isolated,
                    None,
                    Some(&shape),
                    false,
                    0,
                )?;
                reflected[slot] = Some(self.import_binding_type(&registry, ty, data)?);
            }
            Ok(Some(true))
        };
        let projection = grounded.projection(&grounded.slots, |_| true, formal_refs, field_refs);
        // Only retry subsets after an attempted check. An unrenderable probe
        // is a temporary miss, not a partially resolved signature to cache.
        let Some(complete) = reflect(&projection, None)? else {
            return Ok(None);
        };
        if !complete {
            // A combined result can consume two independent sets of bindings.
            // Only a known operand can supply evidence back to those bindings.
            let mut groups = BTreeMap::<&SignatureReferences, Vec<usize>>::new();
            for slot in grounded.slots.iter().copied() {
                groups.entry(&field_refs[slot]).or_default().push(slot);
            }
            let bytes = graph.sources().fold(0usize, |total, module| {
                total.saturating_add(module.source.len())
            });
            let mut incomplete = Vec::new();
            let mut exhausted = false;
            for slots in groups.into_values() {
                let projected = grounded.projection(&slots, |_| true, formal_refs, field_refs);
                if projected == projection {
                    incomplete.push(projected);
                } else {
                    match reflect(&projected, Some(bytes))? {
                        Some(true) => { /* This group has its native types. */ }
                        Some(false) => incomplete.push(projected),
                        None => {
                            exhausted = true;
                            break;
                        }
                    }
                }
            }
            if !exhausted {
                // A formal mentioned by two operands can be independently
                // inferred from just one. Keep all named data prerequisites
                // and let native inference decide which optional subset works.
                'groups: for part in incomplete {
                    let required =
                        grounded.projection(&part.fields, |_| false, formal_refs, field_refs);
                    let optional: Vec<_> = part.data.difference(&required.data).copied().collect();
                    for count in 0..optional.len() {
                        let mut selected: Vec<_> = (0..count).collect();
                        loop {
                            let evidence: BTreeSet<_> =
                                selected.iter().map(|&i| optional[i]).collect();
                            let trial = grounded.projection(
                                &part.fields,
                                |i| evidence.contains(&i),
                                formal_refs,
                                field_refs,
                            );
                            match reflect(&trial, Some(bytes))? {
                                Some(true) => continue 'groups,
                                None => break 'groups,
                                Some(false) => { /* Try the next subset within the probe budget. */
                                }
                            }
                            let Some(last) =
                                (0..count).rfind(|&i| selected[i] < optional.len() - count + i)
                            else {
                                break;
                            };
                            selected[last] += 1;
                            for j in last + 1..count {
                                selected[j] = selected[j - 1] + 1;
                            }
                        }
                    }
                }
            }
        }
        // Replays keep already-grounded data types when the remaining open
        // annotations still need additional evidence.
        let result = reflected.pop().flatten();
        Ok(Some(crate::dslx_import::FixedNativeSignature {
            params: reflected,
            result,
        }))
    }

    /// An empty array supplies no nominal element witness. A sibling with
    /// the same signature can return that parameter, giving reflection the
    /// original constrained value to project through, including latent struct
    /// bindings.
    pub(crate) fn contextual_argument_type(
        &mut self,
        subject: &str,
        function: &str,
        index: usize,
        make_witness: impl FnOnce(&str) -> TypeWitness,
        data: &mut ImportData,
    ) -> Result<Type, String> {
        let owner = self
            .graph
            .module_reference(subject, &[])
            .ok_or("missing DSLX declaring module")?;
        let decoded = decode_dslx_source(&owner.source)?;
        let witness_name = witness_names(&owner.source, "BXArgumentWitness")
            .next()
            .expect("finite source reserves finitely many names");
        let (declaration, annotation) =
            argument_identity(&decoded, function, index, &witness_name)?;
        let shape = self.graph.resolve_type(subject, &annotation);
        let mut bytes = owner.source.clone();
        bytes.extend_from_slice(format!("\n{declaration}\n").as_bytes());
        let (mut registry, mut isolated) = self.annotation_snapshot(subject, bytes)?;
        let witness = make_witness(&witness_name);
        let source = format!(
            "#![feature(generics)]\n{}fn capture<T:type>(_v:T) {{}}\nfn probe({}) {{ capture({}) }}",
            witness.imports, witness.params, witness.expr
        );
        let checked = registry.check_probe(&source, "0bx_argument_type", &mut isolated)?;
        let capture = ProbeCapture::new(&checked, |_| None)?;
        let ty = registry.reflect_at(
            &capture.param_type(0)?,
            &mut isolated,
            Some(&witness),
            Some(&shape),
            false,
            0,
        )?;
        self.import_binding_type(&registry, ty, data)
    }

    /// Typecheck added witness declarations without changing the native module
    /// used for IR.
    pub(super) fn annotation_snapshot(
        &self,
        subject: &str,
        bytes: Vec<u8>,
    ) -> Result<(Self, ImportData), String> {
        let overrides = BTreeMap::from([(subject.to_owned(), bytes)]);
        let files = NativeSourceFiles::capture_with_overrides(&self.graph, overrides)?;
        let isolated = files.import_data();
        Ok((
            Self::for_snapshot(Rc::clone(&self.graph), Some(Rc::new(files))),
            isolated,
        ))
    }

    /// Rebind nominal layouts reflected in the type-only snapshot to handles
    /// in the main import graph. Concrete struct spellings include every
    /// binding.
    pub(crate) fn import_binding_type(
        &mut self,
        registry: &Self,
        ty: Type,
        data: &mut ImportData,
    ) -> Result<Type, String> {
        if let Some((subject, member)) = registry
            .aggregate_spelling(&ty)
            .and_then(|alias| alias.split_once("::"))
        {
            return self.resolve_exported_type(subject, member, data);
        }
        match ty {
            Type::Enum { ref name, .. } | Type::Named(ref name) => {
                let (subject, spelling) = name
                    .split_once("::")
                    .ok_or_else(|| format!("missing DSLX module for binding type '{ty}'"))?;
                if !self.graph.has_module(subject) {
                    return Err(format!(
                        "DSLX value parametric requires a public spelling for nominal type '{name}'"
                    ));
                }
                let member = spelling
                    .split('<')
                    .next()
                    .expect("spelling has a first component");
                if matches!(ty, Type::Named(_)) {
                    self.resolve_spelling(subject, member, spelling, data)
                        .map(Type::Named)
                } else {
                    self.resolve_exported_type(subject, member, data)
                }
            }
            Type::Tuple(fields) => fields
                .into_iter()
                .map(|f| self.import_binding_type(registry, f, data))
                .collect::<Result<Vec<_>, _>>()
                .map(Type::Tuple),
            Type::Array { element, size } => Ok(Type::array(
                self.import_binding_type(registry, *element, data)?,
                size,
            )),
            _ => Ok(ty),
        }
    }
}
