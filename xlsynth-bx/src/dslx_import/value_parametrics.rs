// SPDX-License-Identifier: Apache-2.0

//! Carry constexpr BX values and contextual data arguments into DSLX invocation
//! probes.

use super::{
    FixedNativeSignature, ImportResolver, ImportedStructs, NativeParametricFormal, ProbeImports,
    Type, TypeWitness,
};
use crate::import_structs::{FunctionAnnotation, FunctionAnnotationPlan, probe_callee};
use crate::parser::parse_value_type;
use crate::typed::BoundParametricArgument;
use std::collections::BTreeSet;
use xlsynth_pir::{IrFormatPreference, IrValue};

/// A data argument's type evidence for DSLX contextual literal inference.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) enum NativeDataArg {
    Typed(Type),
    Inferred(String),
    BoundLiteral(String),
    /// References with the same per-call ID name one native let binding.
    SharedLiteral {
        id: usize,
        literal: String,
    },
    Tuple(Vec<Self>),
    Array {
        members: Vec<Self>,
        has_ellipsis: bool,
    },
    /// A checked array binding has one shared element constraint and a known
    /// length.
    Repeated {
        element: Box<Self>,
        size: usize,
    },
    Branches(Vec<Self>),
}

impl NativeDataArg {
    /// Account for a retained or replayed data-argument witness.
    pub(crate) fn storage_work(&self) -> usize {
        match self {
            Self::Typed(ty) => crate::check::source_type_nodes(ty),
            Self::Inferred(literal)
            | Self::BoundLiteral(literal)
            | Self::SharedLiteral { literal, .. } => literal.len().max(1),
            Self::Repeated { element, size } => element
                .storage_work()
                .saturating_add((usize::BITS - size.leading_zeros()) as usize),
            Self::Array { members: items, .. } | Self::Tuple(items) | Self::Branches(items) => {
                items
                    .iter()
                    .fold(1usize, |sum, item| sum.saturating_add(item.storage_work()))
            }
        }
    }
}

/// Parameters and lexical bindings for one generated native type probe.
#[derive(Default)]
struct ProbeArguments {
    params: Vec<String>,
    lets: Vec<String>,
    shared: BTreeSet<usize>,
}

/// The contextual evidence used to infer each operand of one specialized native
/// call.
#[derive(Eq, Hash, PartialEq)]
pub(super) struct ContextInputs {
    subject: String,
    function: String,
    parametrics: Vec<BoundParametricArgument>,
    args: Vec<NativeDataArg>,
}

/// The native binding prefix and concrete data evidence in a partial signature.
#[derive(Eq, Hash, PartialEq)]
pub(crate) struct SignatureInputs {
    pub(crate) module: String,
    pub(crate) function: String,
    pub(crate) arguments: Vec<Option<BoundParametricArgument>>,
    pub(crate) data: Vec<Option<Type>>,
}

impl ProbeImports {
    /// Render a value using its source type, retaining signedness and nominal
    /// declarations.
    pub(super) fn render_value(
        &mut self,
        ty: &Type,
        value: &IrValue,
        structs: &ImportedStructs,
        aggregate_value: bool,
    ) -> Result<String, String> {
        let aggregate_value = aggregate_value || structs.aggregate_spelling(ty).is_some();
        match (ty, value) {
            (Type::Bits { signed, width }, IrValue::Bits(bits))
                if *width == bits.get_bit_count() =>
            {
                let format = if *signed {
                    IrFormatPreference::SignedDecimal
                } else {
                    IrFormatPreference::Hex
                };
                Ok(format!("{ty}:{}", bits.to_string_fmt(format, false)))
            }
            (Type::Bool, _) => Ok(value.to_bool().map_err(|e| e.to_string())?.to_string()),
            (Type::Enum { signed, width, .. }, IrValue::Bits(_)) => {
                let backing = Type::Bits {
                    signed: *signed,
                    width: *width,
                };
                Ok(format!(
                    "({} as {})",
                    self.render_value(&backing, value, structs, aggregate_value)?,
                    self.render_probe_type(ty, structs, aggregate_value)?
                ))
            }
            (Type::Named(name), IrValue::Tuple(values)) => {
                let def = structs
                    .definition(name)
                    .filter(|s| s.fields.len() == values.len())
                    .ok_or_else(|| format!("unknown DSLX struct layout '{name}'"))?;
                let fields = def
                    .fields
                    .iter()
                    .zip(values.iter())
                    .map(|(field, value)| {
                        Ok(format!(
                            "{}: {}",
                            field.name,
                            self.render_value(
                                &field.ty, value, structs, /* aggregate_value= */ true
                            )?
                        ))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                Ok(format!(
                    "{} {{ {} }}",
                    self.render_probe_type(ty, structs, aggregate_value)?,
                    fields.join(", ")
                ))
            }
            (Type::Array { element, size }, IrValue::Array(array))
                if *size == array.elements().len() =>
            {
                let items = array
                    .elements()
                    .iter()
                    .map(|v| self.render_value(element, v, structs, aggregate_value))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(format!(
                    "{}:[{}]",
                    self.render_probe_type(ty, structs, aggregate_value)?,
                    items.join(", ")
                ))
            }
            (Type::Tuple(types), IrValue::Tuple(values)) if types.len() == values.len() => {
                let fields = types
                    .iter()
                    .zip(values.iter())
                    .map(|(t, v)| self.render_value(t, v, structs, aggregate_value))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(tuple(&fields))
            }
            _ => Err(format!(
                "value '{value}' cannot be rendered as DSLX type '{ty}'"
            )),
        }
    }

    /// Reconstruct explicit compile-time operands in every native type and IR
    /// probe.
    pub(super) fn specialized_name<'a>(
        &mut self,
        subject: &str,
        function: &str,
        parametrics: impl Iterator<Item = (&'a Type, Option<&'a IrValue>)>,
        structs: &ImportedStructs,
    ) -> Result<String, String> {
        let mut name = self.qualify(subject, function);
        let arguments = parametrics
            .map(|(ty, value)| match value {
                Some(value) => self
                    .render_value(ty, value, structs, false)
                    .map(|v| format!("{{{v}}}")),
                None => self.render_type(ty, structs),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if !arguments.is_empty() {
            name.push_str(&format!("<{}>", arguments.join(", ")));
        }
        Ok(name)
    }

    /// Give every typed leaf a probe parameter while preserving literal
    /// constraints.
    fn render_argument(
        &mut self,
        arg: &NativeDataArg,
        structs: &ImportedStructs,
        arguments: &mut ProbeArguments,
        in_aggregate: bool,
    ) -> Result<String, String> {
        match arg {
            NativeDataArg::Typed(ty) => {
                let name = format!("arg_{}", arguments.params.len());
                if in_aggregate
                    && structs.aggregate_spelling(ty).is_none()
                    && let Some((alias, suffix)) = structs.aggregate_projection(ty)
                {
                    let (subject, member) = alias.split_once("::").expect("qualified public alias");
                    arguments
                        .params
                        .push(format!("{name}: {}", self.qualify(subject, member)));
                    return Ok(format!("{name}{suffix}"));
                }
                // A private field can arrive from a public record before the
                // aggregate alias in the callee's formal has been reflected.
                arguments.params.push(format!(
                    "{name}: {}",
                    self.render_probe_type(ty, structs, in_aggregate)?
                ));
                Ok(name)
            }
            NativeDataArg::Inferred(literal) => Ok(literal.clone()),
            NativeDataArg::BoundLiteral(literal) => {
                // DSLX infers a let initializer before applying the concrete
                // callee's constraints at a use of its name.
                let name = format!("bound_{}", arguments.lets.len());
                arguments.lets.push(format!("let {name} = {literal};"));
                Ok(name)
            }
            NativeDataArg::SharedLiteral { id, literal } => {
                let name = format!("shared_{id}");
                if arguments.shared.insert(*id) {
                    arguments.lets.push(format!("let {name} = {literal};"));
                }
                Ok(name)
            }
            NativeDataArg::Repeated { element, size } => {
                let member = self.render_argument(element, structs, arguments, true)?;
                if *size == 0 {
                    // Equal bounds retain an empty range's element constraint.
                    let name = format!("bound_{}", arguments.lets.len());
                    arguments
                        .lets
                        .push(format!("let {name} = {member}..{member};"));
                    return Ok(name);
                }
                // Double the same bound array so the probe preserves its shared
                // element constraint with logarithmic source size.
                let mut power = format!("[{member}]");
                let mut parts = Vec::new();
                let mut remaining = *size;
                while remaining != 0 {
                    let name = format!("bound_{}", arguments.lets.len());
                    arguments.lets.push(format!("let {name} = {power};"));
                    if remaining & 1 == 1 {
                        parts.push(name.clone());
                    }
                    power = format!("{name} ++ {name}");
                    remaining >>= 1;
                }
                Ok(format!("({})", parts.join(" ++ ")))
            }
            NativeDataArg::Tuple(items)
            | NativeDataArg::Array { members: items, .. }
            | NativeDataArg::Branches(items) => {
                let in_aggregate = in_aggregate || !matches!(arg, NativeDataArg::Branches(_));
                let mut values = items
                    .iter()
                    .map(|a| self.render_argument(a, structs, arguments, in_aggregate))
                    .collect::<Result<Vec<_>, _>>()?;
                if matches!(
                    arg,
                    NativeDataArg::Array {
                        has_ellipsis: true,
                        ..
                    }
                ) {
                    values.push("...".to_owned());
                }
                Ok(match arg {
                    NativeDataArg::Tuple(_) => tuple(&values),
                    NativeDataArg::Branches(_) => format!("[{}][u32:0]", values.join(", ")),
                    _ => format!("[{}]", values.join(", ")),
                })
            }
        }
    }
}

fn tuple(items: &[String]) -> String {
    let trailing = if items.len() == 1 { "," } else { "" };
    format!("({}{trailing})", items.join(", "))
}

impl ImportResolver {
    /// Resolve a compile-time formal using the explicit arguments bound before
    /// it.
    pub(crate) fn explicit_parametric_formal<'a>(
        &mut self,
        module: &str,
        function: &str,
        index: usize,
        bound_at: impl Fn(usize) -> Option<&'a BoundParametricArgument>,
    ) -> Result<NativeParametricFormal, String> {
        self.function_annotation(
            module,
            function,
            FunctionAnnotation::Binding(index),
            index,
            bound_at,
        )?
        .ok_or_else(|| {
            format!(
                "missing preceding argument for parametric {} of '{module}::{function}'",
                index + 1
            )
        })
    }

    /// Read the data and result annotations determined by available explicit
    /// arguments. Only positions beyond the written prefix can use defaults.
    pub(crate) fn explicit_function_signature<'a>(
        &mut self,
        module: &str,
        function: &str,
        supplied: usize,
        bound_at: impl Fn(usize) -> Option<&'a BoundParametricArgument>,
    ) -> Result<FixedNativeSignature, String> {
        let count = self
            .structs
            .function_parameter_count(module, function)
            .ok_or_else(|| {
                format!("unavailable data parameter annotations for '{module}::{function}'")
            })?;
        let mut value = |position| -> Result<Option<Type>, String> {
            match self.function_annotation(module, function, position, supplied, &bound_at)? {
                Some(NativeParametricFormal::Value(ty)) => Ok(Some(ty)),
                None => Ok(None),
                Some(NativeParametricFormal::Type) => {
                    Err("expected a DSLX value annotation".into())
                }
            }
        };
        Ok(FixedNativeSignature {
            params: (0..count)
                .map(|i| value(FunctionAnnotation::Parameter(i)))
                .collect::<Result<_, _>>()?,
            result: value(FunctionAnnotation::Result)?,
        })
    }

    /// Cache each annotation by the actuals its native type depends on.
    fn function_annotation<'a>(
        &mut self,
        module: &str,
        function: &str,
        position: FunctionAnnotation,
        supplied: usize,
        bound_at: impl Fn(usize) -> Option<&'a BoundParametricArgument>,
    ) -> Result<Option<NativeParametricFormal>, String> {
        let key = (module.to_owned(), function.to_owned(), position);
        if !self
            .binding_types
            .get(&key)
            .is_some_and(|cache| cache.plans.contains_key(&supplied))
        {
            let plan = self.with_imports(|structs, data| {
                structs.function_annotation_plan(module, function, position, supplied, data)
            })?;
            self.binding_types
                .entry(key.clone())
                .or_default()
                .plans
                .insert(supplied, plan);
        }
        let cache = &self.binding_types[&key];
        let (bindings, actuals) = match &cache.plans[&supplied] {
            FunctionAnnotationPlan::Unspecified => return Ok(None),
            FunctionAnnotationPlan::TypeFormal => return Ok(Some(NativeParametricFormal::Type)),
            FunctionAnnotationPlan::Concrete(ty) => {
                return Ok(Some(NativeParametricFormal::Value(ty.clone())));
            }
            FunctionAnnotationPlan::TypeArgument(index) => {
                return match bound_at(*index) {
                    Some(BoundParametricArgument::Type(ty)) => {
                        Ok(Some(NativeParametricFormal::Value(ty.clone())))
                    }
                    Some(BoundParametricArgument::Value(_)) => Err(format!(
                        "parametric {} of '{module}::{function}' expects a type",
                        index + 1
                    )),
                    None => Ok(None),
                };
            }
            FunctionAnnotationPlan::Witness(bindings) => {
                let Some(actuals) = bindings
                    .supplied()
                    .iter()
                    .map(|&index| Some((index, bound_at(index)?.clone())))
                    .collect::<Option<Vec<_>>>()
                else {
                    return Ok(None);
                };
                if let Some(ty) = cache.results.get(&actuals) {
                    return Ok(Some(NativeParametricFormal::Value(ty.clone())));
                }
                (bindings, actuals)
            }
        };
        let work = actuals.iter().fold(1usize, |sum, (_, arg)| {
            sum.saturating_add(arg.storage_work())
        });
        let total = self.explicit_probe_work(cache.probes, &[], work, 1)?;
        // Rendering can fail until this probe knows an argument's nominal
        // spelling. Only rebinding a checked annotation uses shared imports.
        self.imports.as_ref().map_err(Clone::clone)?;
        let name = self.structs.binding_witness_name(module)?;
        let mut imports = ProbeImports::default();
        let wrapper = imports.specialized_name(
            module,
            name,
            actuals.iter().map(|(_, arg)| arg.type_and_value()),
            &self.structs,
        )?;
        let witness = TypeWitness {
            imports: imports.declarations(),
            params: format!("wrapper: {wrapper}"),
            expr: "wrapper.value".into(),
        };
        self.explicit_work = total;
        let reflected = self
            .structs
            .reflect_function_annotation(module, function, position, bindings, name, &witness);
        self.binding_types
            .get_mut(&key)
            .expect("registered native annotation")
            .probes += 1;
        let (registry, ty) = reflected?;
        let ty =
            self.with_imports(|structs, data| structs.import_binding_type(&registry, ty, data))?;
        self.binding_types
            .get_mut(&key)
            .expect("registered native annotation")
            .results
            .insert(actuals, ty.clone());
        Ok(Some(NativeParametricFormal::Value(ty)))
    }

    /// Infer remaining bindings from concrete data without giving an open
    /// operand a temporary integer width.
    pub(crate) fn signature_from_known_data(
        &mut self,
        subject: &str,
        function: &str,
        arguments: Vec<Option<BoundParametricArgument>>,
        data_types: Vec<Option<Type>>,
    ) -> Option<FixedNativeSignature> {
        let key = SignatureInputs {
            module: subject.into(),
            function: function.into(),
            arguments,
            data: data_types,
        };
        if let Some(cached) = self.data_signatures.get(&key) {
            return Some(cached.clone());
        }
        let work = key.data.iter().flatten().fold(key.data.len(), |work, ty| {
            work.saturating_add(crate::check::source_type_nodes(ty))
        });
        let work = key
            .arguments
            .iter()
            .flatten()
            .fold(work, |work, arg| work.saturating_add(arg.storage_work()));
        let mut total = self
            .explicit_probe_work(self.data_signature_probes, &[], work, 1)
            .ok()?;
        let mut probes = self.data_signature_probes + 1;
        let resolved = self.with_imports(|structs, data| {
            structs.signature_from_known_data(
                &key,
                |source_bytes| {
                    let next = total.saturating_add(work).saturating_add(source_bytes);
                    if probes >= super::MAX_SPECIALIZATIONS || next > super::MAX_TYPE_SIZE {
                        return false;
                    }
                    total = next;
                    probes += 1;
                    true
                },
                |name, structs, formals, operands| {
                    let mut imports = ProbeImports::default();
                    let target = imports.specialized_name(
                        subject,
                        name,
                        formals
                            .iter()
                            .filter_map(|&i| key.arguments.get(i)?.as_ref())
                            .map(BoundParametricArgument::type_and_value),
                        structs,
                    )?;
                    let mut params = Vec::new();
                    let mut actuals = Vec::new();
                    for &i in operands {
                        let ty = key.data[i].as_ref().expect("projected known operand");
                        let arg = format!("arg_{i}");
                        params.push(format!("{arg}: {}", imports.render_type(ty, structs)?));
                        actuals.push(arg);
                    }
                    Ok(format!(
                        "#![feature(generics)]\n{}fn probe({}) {{ {target}({}) }}",
                        imports.declarations(),
                        params.join(", "),
                        actuals.join(", ")
                    ))
                },
                data,
            )
        });
        // A later lookup can register a nominal spelling for the same inputs.
        // A miss before rendering a probe consumes neither a slot nor its work.
        if matches!(resolved, Ok(None)) {
            return None;
        }
        self.data_signature_probes = probes;
        self.explicit_work = total;
        let resolved = resolved.ok()??;
        self.data_signatures.insert(key, resolved.clone());
        Some(resolved)
    }

    /// Typecheck synthetic operands under the concrete native call's
    /// constraints.
    pub(crate) fn contextual_data_types(
        &mut self,
        subject: &str,
        function: &str,
        parametrics: &[BoundParametricArgument],
        args: &[NativeDataArg],
    ) -> Result<Vec<Type>, String> {
        let key = ContextInputs {
            subject: subject.to_owned(),
            function: function.to_owned(),
            parametrics: parametrics.to_vec(),
            args: args.to_vec(),
        };
        if let Some(types) = self.context_types.get(&key) {
            return Ok(types.clone());
        }
        let work = args
            .iter()
            .fold(0usize, |sum, arg| sum.saturating_add(arg.storage_work()));
        self.explicit_work =
            self.explicit_probe_work(self.context_types.len(), parametrics, work, 1)?;
        let mut imports = ProbeImports::default();
        let target = imports.specialized_name(
            subject,
            function,
            parametrics
                .iter()
                .map(BoundParametricArgument::type_and_value),
            &self.structs,
        )?;
        let mut arguments = ProbeArguments::default();
        let values = args
            .iter()
            .map(|arg| imports.render_argument(arg, &self.structs, &mut arguments, false))
            .collect::<Result<Vec<_>, _>>()?;
        let target_name = imports.qualify(subject, function);
        let specialization = target
            .strip_prefix(&target_name)
            .expect("specialized name starts with its callee");
        let declarations = imports.declarations();
        let params = arguments.params.join(", ");
        let lets = arguments.lets.join("\n");
        let values = values.join(", ");
        let source =
            format!("{declarations}fn probe({params}) {{ {lets} let _ = {target}({values}); }}");
        let module = format!("0bx_context_{}", self.context_types.len());
        let types: Vec<Type> = self.with_imports(|structs, data| {
            let checked = structs.check_probe(&source, &module, data)?;
            let (callee, info) = probe_callee(&checked, function)?;
            args.iter()
                .enumerate()
                .map(|(i, arg)| {
                    let annotation = callee.get_param(i).get_type_annotation();
                    let ty = info
                        .get_type_for_type_annotation(&annotation)
                        .ok_or("missing native operand type")?;
                    // Use the concrete formal for numeric dimensions and the
                    // checked caller's identity for typed nominal leaves.
                    let display = ty.to_string().map_err(|e| e.to_string())?;
                    // A formal can include several aggregate aliases. Bind
                    // matching candidates before rendering the final signature.
                    let mut aggregates = Vec::new();
                    let shape = contextual_shape(arg, &display, &mut aggregates);
                    for aggregate in aggregates {
                        structs.bind_aggregate_display(aggregate, data)?;
                    }
                    match shape {
                        Some(ty) => Ok(ty),
                        None => structs.contextual_argument_type(
                            subject,
                            function,
                            i,
                            |name| {
                                let identity = imports.qualify(subject, name);
                                TypeWitness {
                                    imports: declarations.clone(),
                                    params: params.clone(),
                                    expr: format!(
                                        "{{ {lets} {identity}{specialization}({values}) }}"
                                    ),
                                }
                            },
                            data,
                        ),
                    }
                })
                .collect()
        })?;
        self.context_types.insert(key, types.clone());
        Ok(types)
    }
}

/// Combine DSLX's concrete dimensions with known BX source types. Only the
/// delimiters of a displayed nominal type are inspected, never its identifier.
fn contextual_shape<'d>(
    arg: &NativeDataArg,
    display: &'d str,
    aggregates: &mut Vec<&'d str>,
) -> Option<Type> {
    let display = display.trim();
    let ty = match arg {
        NativeDataArg::Typed(ty) => Some(ty.clone()),
        NativeDataArg::Branches(arms) => {
            return arms
                .iter()
                .find_map(|arm| contextual_shape(arm, display, aggregates));
        }
        NativeDataArg::Inferred(_)
        | NativeDataArg::BoundLiteral(_)
        | NativeDataArg::SharedLiteral { .. } => parse_value_type(display).ok(),
        NativeDataArg::Tuple(fields) => {
            let text = display.strip_prefix('(')?.strip_suffix(')')?;
            let mut depth = 0;
            let members = text
                .split(|c: char| match c {
                    '(' | '{' | '[' | '<' => {
                        depth += 1;
                        false
                    }
                    ')' | '}' | ']' | '>' => {
                        depth -= 1;
                        false
                    }
                    ',' => depth == 0,
                    _ => false,
                })
                .filter(|s| !s.trim().is_empty());
            let mut types = Vec::with_capacity(fields.len());
            for (i, member) in members.enumerate() {
                types.push(contextual_shape(fields.get(i)?, member, aggregates)?);
            }
            (types.len() == fields.len()).then_some(Type::Tuple(types))
        }
        NativeDataArg::Array { members: items, .. } => {
            let (element, size) = display.strip_suffix(']')?.rsplit_once('[')?;
            let size = size.parse().ok()?;
            let element = items
                .iter()
                .find_map(|a| contextual_shape(a, element, aggregates))
                .or_else(|| parse_value_type(element).ok())?;
            Some(Type::array(element, size))
        }
        NativeDataArg::Repeated { element, size } => {
            let (member, length) = display.strip_suffix(']')?.rsplit_once('[')?;
            if length.parse::<usize>().ok()? != *size {
                return None;
            }
            Some(Type::array(
                contextual_shape(element, member, aggregates)?,
                *size,
            ))
        }
    }?;
    if matches!(ty, Type::Tuple(_) | Type::Array { .. }) {
        aggregates.push(display);
    }
    Some(ty)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::typed::BoundParametricValue;
    use crate::{ImportOptions, parse_module};
    use std::{error::Error, fs};
    use tempfile::tempdir;

    #[test]
    fn explicit_annotation_can_retry_after_registering_an_enum() -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("wire.x"),
            r#"#![feature(generics)]
pub struct Byte { x: u8 }
pub enum Mode: u8 { A = 0, B = 1 }
pub fn first<T: type>(xs: T[1]) -> T { xs[0] }"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let mut live = ImportResolver::new(&parse_module("use wire;")?.uses, &options)?;
        let mode = live.resolve_named("wire", "Mode")?;
        let args = [BoundParametricArgument::Type(mode.clone())];
        let signature = |resolver: &mut ImportResolver| {
            resolver.explicit_function_signature("wire", "first", args.len(), |i| args.get(i))
        };

        // The private registry has checked the declarations but cannot spell
        // the live resolver's enum as a type argument yet.
        let mut probe = live.for_inference_probe();
        probe.resolve_named("wire", "Byte")?;
        assert_eq!(probe.structs.type_witnesses(), 1);
        let work = probe.explicit_work;
        for _ in 0..3 {
            assert_eq!(
                signature(&mut probe).err().as_deref(),
                Some("unsupported nominal type 'wire::Mode' in imported function signature")
            );
        }
        assert_eq!(probe.explicit_work, work);

        // A value in place of T renders, but the isolated checker rejects
        // it. Charge that attempt without discarding the shared context.
        let wrong = BoundParametricArgument::Value(BoundParametricValue {
            ty: Type::unsigned(8),
            value: IrValue::make_ubits(8, 1)?,
        });
        assert!(
            probe
                .explicit_function_signature("wire", "first", 1, |_| Some(&wrong))
                .is_err()
        );
        assert!(probe.explicit_work > work);
        assert_eq!(probe.resolve_named("wire", "Mode")?, mode);
        let resolved = signature(&mut probe)?;
        assert_eq!(resolved.params, [Some(Type::array(mode.clone(), 1))]);
        assert_eq!(resolved.result, Some(mode));
        probe.recycle_inference();

        let mut next = live.for_inference_probe();
        next.resolve_named("wire", "Byte")?;
        assert_eq!(next.structs.type_witnesses(), 0);
        Ok(())
    }

    #[test]
    fn explicit_prefix_resolves_native_formals_and_partial_data_signatures()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(dir.path().join("mode.x"), "pub enum Mode:u2 { A=1, B=2 }")?;
        fs::write(
            dir.path().join("wire.x"),
            r#"#![feature(generics)]
const EXTRA = u32:2;
pub fn configure<T:type, N:u32, W:uN[N+EXTRA]>(item:T, items:T[N]) -> T[N] { items }
pub fn chosen<T:type, V:T>() -> T { V }
pub fn widths<T:type, N:u32, M:u32={N+u32:1}, U:type=T>(x:uN[M]) -> uN[M] { x }
struct Count { N:u32, a:u32 }
pub fn scoped<T:type, N:u32>(a:u8[13], labels:T[Count {N:1, a:1}.N],
    local:T[if true { let a = u32:1; a } else { u32:1 }],
    b:uN[if true { let n = array_size(a); n } else { u32:1 }]) -> uN[array_size(a)] { b }
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let mut resolver =
            ImportResolver::new(&parse_module("use wire; use mode;")?.uses, &options)?;
        let mode = resolver.resolve_named("mode", "Mode")?;
        let mut prefix = vec![BoundParametricArgument::Type(mode.clone())];
        assert_eq!(
            resolver.explicit_parametric_formal("wire", "chosen", 0, |_| None)?,
            NativeParametricFormal::Type
        );
        assert_eq!(
            resolver.explicit_parametric_formal("wire", "chosen", 1, |i| prefix.get(i))?,
            NativeParametricFormal::Value(mode.clone())
        );
        let partial =
            resolver.explicit_function_signature("wire", "configure", prefix.len(), |i| {
                prefix.get(i)
            })?;
        assert_eq!(partial.params, [Some(mode.clone()), None]);
        assert_eq!(partial.result, None);
        let scoped = resolver
            .explicit_function_signature("wire", "scoped", prefix.len(), |i| prefix.get(i))?;
        // The field label and nested let are independent of the operand a.
        // The width of b and the result both capture it.
        let fixed = Some(Type::array(mode.clone(), 1));
        assert_eq!(
            scoped.params,
            [
                Some(Type::array(Type::unsigned(8), 13)),
                fixed.clone(),
                fixed,
                None
            ],
        );
        assert_eq!(scoped.result, None);

        prefix.push(BoundParametricArgument::Value(BoundParametricValue {
            ty: Type::Bits {
                signed: false,
                width: 32,
            },
            value: IrValue::make_ubits(32, 3)?,
        }));
        let width =
            resolver.explicit_parametric_formal("wire", "configure", 2, |i| prefix.get(i))?;
        assert_eq!(
            width,
            NativeParametricFormal::Value(Type::Bits {
                signed: false,
                width: 5
            })
        );
        let concrete =
            resolver.explicit_function_signature("wire", "configure", prefix.len(), |i| {
                prefix.get(i)
            })?;
        let array = Type::array(mode.clone(), 3);
        assert_eq!(concrete.params, [Some(mode), Some(array.clone())]);
        assert_eq!(concrete.result, Some(array));
        // W depends only on N. Changing T reuses its native witness result.
        prefix[0] = BoundParametricArgument::Type(Type::Bool);
        let work = resolver.explicit_work;
        assert_eq!(
            resolver.explicit_parametric_formal("wire", "configure", 2, |i| prefix.get(i))?,
            width
        );
        assert_eq!(resolver.explicit_work, work);

        // An equal value bound to N and M influences the witness differently.
        // A subsequent U override has no effect on the bounds of uN[M].
        let n = prefix[1].clone();
        let args = [prefix[0].clone(), n.clone(), n, prefix[0].clone()];
        for (count, width) in [(2, 4), (3, 3), (4, 3)] {
            let prior_work = resolver.explicit_work;
            let signature = resolver
                .explicit_function_signature("wire", "widths", count, |i| args[..count].get(i))?;
            let ty = Some(Type::Bits {
                signed: false,
                width,
            });
            assert_eq!(signature.params.as_slice(), std::slice::from_ref(&ty));
            assert_eq!(signature.result, ty);
            if count == 4 {
                assert_eq!(resolver.explicit_work, prior_work);
            }
        }
        Ok(())
    }

    #[test]
    fn generated_capture_types_do_not_count_as_operand_references() -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        // Capturing a_ls generates a type named parametric_type_for_a_ls.
        // The nested let shadows the similarly named first operand.
        fs::write(
            dir.path().join("wire.x"),
            r#"#![feature(generics)]
pub fn scoped<T:type>(parametric_type_for_a:T, a_ls:u8[13],
    b:uN[if true {
        let parametric_type_for_a = array_size(a_ls);
        parametric_type_for_a
    } else { u32:1 }])
    -> u32 { b as u32 }
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let mut resolver = ImportResolver::new(&parse_module("use wire;")?.uses, &options)?;
        let signature = resolver
            .signature_from_known_data(
                "wire",
                "scoped",
                vec![Some(BoundParametricArgument::Type(Type::unsigned(8)))],
                vec![None, Some(Type::array(Type::unsigned(8), 13)), None],
            )
            .ok_or("missing grounded signature")?;
        assert_eq!(signature.params[2], Some(Type::unsigned(13)));
        Ok(())
    }

    #[test]
    fn grounded_signature_retains_parameter_shadowing_order() -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("wire.x"),
            r#"#![feature(generics)]
const a = [u8:1, u8:2, u8:3];
pub fn widths<T:type,N:u32>(before:uN[array_size(a)+N], a:u8[4], _:uN[N], after:uN[array_size(a)]) -> u32 { before as u32 + after as u32 }
const_assert!(widths<u16>(u8:1, u8[4]:[0, ...], u5:1, u4:1) == u32:2);
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let mut resolver = ImportResolver::new(&parse_module("use wire;")?.uses, &options)?;
        let known = vec![
            None,
            Some(Type::array(Type::unsigned(8), 4)),
            Some(Type::unsigned(5)),
            None,
        ];
        let signature = resolver
            .signature_from_known_data(
                "wire",
                "widths",
                vec![Some(BoundParametricArgument::Type(Type::unsigned(16)))],
                known,
            )
            .ok_or("missing grounded signature")?;
        assert_eq!(signature.params[0], Some(Type::unsigned(8)));
        assert_eq!(signature.params[3], Some(Type::unsigned(4)));
        Ok(())
    }

    #[test]
    fn empty_array_operands_retain_nominal_elements_under_a_private_tuple_alias()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("wire.x"),
            r#"
pub enum Mode:u3 { A=0 }
pub struct Config<N:u32> { x:uN[N] }
type Operand = (u8, Config<8>[0], Mode[0]);
pub fn f<N:u32>(_:Operand)->u32 { N }
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let mut resolver = ImportResolver::new(&parse_module("use wire;")?.uses, &options)?;
        let values = [BoundParametricValue {
            ty: Type::Bits {
                signed: false,
                width: 32,
            },
            value: IrValue::make_ubits(32, 8)?,
        }];
        let operand = NativeDataArg::Tuple(vec![
            NativeDataArg::Inferred("3".into()),
            NativeDataArg::Array {
                members: vec![],
                has_ellipsis: false,
            },
            NativeDataArg::Array {
                members: vec![],
                has_ellipsis: false,
            },
        ]);
        let parametrics = values.clone().map(BoundParametricArgument::Value);
        let types = resolver.contextual_data_types("wire", "f", &parametrics, &[operand])?;
        let expected = Type::Tuple(vec![
            Type::Bits {
                signed: false,
                width: 8,
            },
            Type::Array {
                element: Box::new(resolver.resolve_applied("wire", "Config", &values)?),
                size: 0,
            },
            Type::Array {
                element: Box::new(resolver.resolve_named("wire", "Mode")?),
                size: 0,
            },
        ]);
        assert_eq!(types, [expected]);
        Ok(())
    }

    #[test]
    fn cached_explicit_probes_remain_usable_at_the_specialization_limit()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("wire.x"),
            "pub fn tag<N:u32>() -> u32 { N }",
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let mut resolver = ImportResolver::new(&parse_module("use wire;")?.uses, &options)?;
        let mut parametric = BoundParametricValue {
            ty: Type::Bits {
                signed: false,
                width: 32,
            },
            value: IrValue::make_ubits(32, 1)?,
        };
        resolver.explicit_count = crate::check::MAX_SPECIALIZATIONS - 1;
        let values = vec![BoundParametricArgument::Value(parametric.clone())];
        let first = resolver.resolve_explicit("wire", "tag", vec![], values.clone())?;
        assert_eq!(
            resolver.resolve_explicit("wire", "tag", vec![], values.clone())?,
            first
        );
        parametric.value = IrValue::make_ubits(32, 2)?;
        let values = vec![BoundParametricArgument::Value(parametric)];
        assert!(
            resolver
                .resolve_explicit("wire", "tag", vec![], values)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn phantom_type_arguments_distinguish_constexpr_calls_and_native_symbols()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("wire.x"),
            r#"#![feature(generics)]
pub fn size<T:type, N:u32, U:type>() -> u32 { bit_count<T>() + N + bit_count<U>() }
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let mut resolver = ImportResolver::new(&parse_module("use wire;")?.uses, &options)?;
        let value = BoundParametricValue {
            ty: Type::unsigned(32),
            value: IrValue::u32(2),
        };
        for (id, width) in [8, 16].into_iter().enumerate() {
            let args = vec![
                BoundParametricArgument::Type(Type::unsigned(width)),
                BoundParametricArgument::Value(value.clone()),
                BoundParametricArgument::Type(Type::array(Type::unsigned(3), 2)),
            ];
            let (call, _) = resolver.resolve_explicit("wire", "size", vec![], args.clone())?;
            assert_eq!(call, id);
            assert_eq!(
                resolver.resolve_explicit("wire", "size", vec![], args)?.0,
                id
            );
            assert_eq!(
                resolver.evaluate_constant_call(id, vec![])?,
                IrValue::u32(width as u32 + 8)
            );
            assert_eq!(
                resolver.calls[id].parametrics.as_slice(),
                std::slice::from_ref(&value)
            );
            assert_eq!(
                resolver.calls[id].type_parametrics,
                [
                    (0, Type::unsigned(width)),
                    (2, Type::array(Type::unsigned(3), 2))
                ]
            );
        }
        let imports = resolver.finish()?;
        assert_eq!(imports.batches.len(), 1);
        assert_ne!(imports.batches[0].roots[0], imports.batches[0].roots[1]);
        Ok(())
    }

    #[test]
    fn phantom_concrete_struct_type_argument_uses_native_conversion_guard()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("wire.x"),
            r#"#![feature(generics)]
pub struct Tag<N:u32> { value:u8 }
pub type Item = Tag<8>;
pub fn flag<T:type>() -> bool { true }
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let mut resolver = ImportResolver::new(&parse_module("use wire;")?.uses, &options)?;
        let item = resolver.resolve_named("wire", "Item")?;
        resolver.resolve_explicit(
            "wire",
            "flag",
            vec![],
            vec![BoundParametricArgument::Type(item)],
        )?;
        assert_eq!(
            resolver.finish().unwrap_err(),
            "compiling DSLX import 'wire': DSLX function 'flag' specializes type parameter 'T' as 'Tag<u32:8>'; BX supports only bits and arrays of bits as type-valued arguments when importing concrete parametric structs"
        );
        Ok(())
    }

    #[test]
    fn unsized_operand_cannot_infer_a_missing_native_dimension() -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("wire.x"),
            "pub fn f<K:u32,N:u32>(v:uN[N])->u32 { N }",
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let mut resolver = ImportResolver::new(&parse_module("use wire;")?.uses, &options)?;
        let parametrics = [BoundParametricArgument::Value(BoundParametricValue {
            ty: Type::Bits {
                signed: false,
                width: 32,
            },
            value: IrValue::make_ubits(32, 2)?,
        })];
        assert!(
            resolver
                .contextual_data_types(
                    "wire",
                    "f",
                    &parametrics,
                    &[NativeDataArg::Inferred("3".into())]
                )
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn native_invocation_exposes_contextual_widths_and_constexpr_specializations()
    -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("wire.x"),
            r#"
const W = u32:80;
type Word = sN[W];
pub enum Mode: u2 { A = 0, B = 1 }
pub struct Config<N: u32> { x: uN[N], modes: Mode[2] }
type Operand = (u8, Config<8>);
pub fn inspect<N: u32, K: Word, C: Config<8>, M: Mode>(x: Operand) -> (uN[N], Word, u8, Mode) { (x.0 as uN[N], K, C.x, M) }
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let mut resolver = ImportResolver::new(&parse_module("use wire;")?.uses, &options)?;
        let values = [
            "bits[32]:8",
            "bits[80]:-7",
            "(bits[8]:11, [bits[2]:0, bits[2]:1])",
            "bits[2]:1",
        ]
        .iter()
        .map(|s| IrValue::parse_typed(s))
        .collect::<Result<Vec<_>, _>>()?;
        let mut actuals = Vec::new();
        for (index, value) in values.into_iter().enumerate() {
            let NativeParametricFormal::Value(ty) =
                resolver
                    .explicit_parametric_formal("wire", "inspect", index, |i| actuals.get(i))?
            else {
                return Err("expected native value binding".into());
            };
            actuals.push(BoundParametricArgument::Value(BoundParametricValue {
                ty,
                value,
            }));
        }
        let config_type = actuals[2].ty().clone();
        let args = [NativeDataArg::Tuple(vec![
            NativeDataArg::Inferred("3".into()),
            NativeDataArg::Typed(config_type.clone()),
        ])];
        let types = resolver.contextual_data_types("wire", "inspect", &actuals, &args)?;
        let expected = vec![Type::Tuple(vec![
            Type::Bits {
                signed: false,
                width: 8,
            },
            config_type,
        ])];
        assert_eq!(types, expected);
        let (first, _) =
            resolver.resolve_explicit("wire", "inspect", types.clone(), actuals.clone())?;
        let BoundParametricArgument::Value(config) = &mut actuals[2] else {
            return Err("expected native value binding".into());
        };
        config.value = IrValue::parse_typed("(bits[8]:11, [bits[2]:1, bits[2]:0])")?;
        let (second, _) = resolver.resolve_explicit("wire", "inspect", types, actuals)?;
        assert_ne!(first, second);
        let imports = resolver.finish()?;
        assert_eq!(imports.batches.len(), 1);
        assert_ne!(imports.batches[0].roots[0], imports.batches[0].roots[1]);
        Ok(())
    }
}
