// SPDX-License-Identifier: Apache-2.0

//! Bind DSLX-style function value parametrics from constexpr actuals, argument
//! types and defaults, then typecheck each concrete function specialization.

use std::borrow::Cow;
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;

use xlsynth_pir::{IrValue, ir_value_utils::ir_bits_to_usize};

use super::callables::CallbackSource;
use super::function_specializations::{
    BoundValueSignature, ExplicitEnvironment, InferredCallback, SuppliedParametrics,
};
use super::generic_blocks::{Bindings, callback_argument_name};
use super::generic_inputs::{Input, InputPattern};
use super::struct_parametrics::{
    BoundStructArgument, DefaultWitness, StructApplication, StructLiteralError, struct_field_map,
};
use super::{
    BodyChecker, BodyKind, CallbackFormal, CallbackTarget, Declarations, FunctionInterface,
    IterationWitnessContext, K, MAX_ELABORATION_DEPTH, StructTable, TypeResolver, TypeShape,
    WitnessWidths, bits, child_type_budget, compatible, declare, literal_copy_work, minimum_type,
    resolve_type, source_type_nodes,
};
use crate::ast::{
    CallParametricRef, CallbackParam, Expr, Function, FunctionParametricRef, Param,
    ParametricBinding, SourceNode, StructArgument, StructArgumentRef, StructLiteralArgs,
    StructParametricRef, Type,
};
use crate::dslx_import::ImportResolver;
use crate::infer_literal::{CommonTypeHint, minimum_operand_type};
use crate::typed::{BoundParametricValue, TypedExpr};

pub(super) fn dimension_type() -> Type {
    Type::unsigned(32)
}

/// Total source storage copied from bound type parameters in one annotation.
#[derive(Default)]
pub(super) struct TypeArgumentCopies {
    nodes: usize,
    name_bytes: usize,
}

impl<'m> Declarations<'m> {
    /// Retain the declaration's symbolic signature until a call supplies its
    /// environment. Formal values occupy the same lexical namespace as data.
    pub(super) fn add_value_template(
        &mut self,
        f: &'m Function,
        structs: &StructTable,
    ) -> Result<(), String> {
        let mut names = BTreeSet::new();
        for name in &f.type_params {
            if !crate::parser::is_use_identifier(name) {
                return Err(format!("invalid type parameter name '{name}'"));
            }
            declare(&mut names, name)?;
        }
        let formal_count =
            f.type_params.len() + f.value_parametrics.len() + f.callback_params.len();
        if f.type_parametric_declarations.len() != f.type_params.len()
            || f.type_parametric_declarations
                .iter()
                .any(|decl| decl.index >= formal_count)
            || f.type_parametric_declarations
                .windows(2)
                .any(|pair| pair[0].index >= pair[1].index)
        {
            return Err(format!(
                "invalid type parametric positions for function '{}'",
                f.name
            ));
        }
        if f.type_parametric_declarations
            .iter()
            .any(|decl| decl.default.is_some())
        {
            self.function_type_defaults
                .insert(&f.name, FunctionTypeDefaults::new(f));
        }
        let mut last = None;
        for p in &f.value_parametrics {
            if p.index >= f.value_parametrics.len() + f.callback_params.len()
                || last.is_some_and(|i| i >= p.index)
            {
                return Err("invalid value parametric declaration order".into());
            }
            last = Some(p.index);
            declare(&mut names, &p.name)?;
            match &p.ty {
                Type::Bits { .. } | Type::Bool | Type::Enum { .. } => {
                    structs.validate_type(&p.ty)?
                }
                Type::ParametricBits { .. }
                | Type::Named(_)
                | Type::Applied { .. }
                | Type::ParametricStruct { .. }
                | Type::MixedApplied { .. }
                | Type::TypeApplied { .. } => {
                    // Resolve dependent widths and nominal enum or struct
                    // annotations in the template's declaration scope.
                }
                _ => {
                    return Err(format!(
                        "value parametric '{}' requires a bits, bool, enum, or struct type",
                        p.name
                    ));
                }
            }
        }
        let mut callback_indices = BTreeMap::new();
        for (index, callback) in f.callback_params.iter().enumerate() {
            declare(&mut names, &callback.name)?;
            callback_indices.insert(callback.name.clone(), index);
        }
        for p in &f.params {
            declare(&mut names, &p.name)?;
        }
        let required = formals_without_input_witnesses(f);
        if !required.is_empty() {
            self.result_context.insert(&f.name, required);
        }
        self.value_template_callbacks
            .insert(&f.name, callback_indices);
        self.function_templates.insert(&f.name, f);
        Ok(())
    }
}

/// Inferred values and source actuals available while binding a type default.
struct FunctionDefaultValues<'a, 'e> {
    bindings: &'a mut [Option<BoundParametricValue>],
    actuals: &'a [Option<&'e Expr>],
}

/// Bindings and remaining explicit arguments as a function call evaluates
/// each parametric declaration in order.
struct FunctionFormalBindings<'e> {
    scope: ExplicitScope,
    environment: usize,
    value_actuals: Vec<Option<&'e Expr>>,
    explicit_left: usize,
    value_index: usize,
}

/// Names an annotation or default captures from its parametric declaration.
#[derive(Default)]
pub(super) struct FunctionDefaultReferences<'m> {
    pub(super) types: Vec<&'m str>,
    pub(super) values: Vec<(&'m str, usize)>,
    pub(super) callbacks: Vec<&'m str>,
}

impl<'m> FunctionDefaultReferences<'m> {
    fn capture(
        references: &BTreeSet<&'m str>,
        types: &BTreeSet<&str>,
        values: &BTreeMap<&str, usize>,
        callbacks: &BTreeSet<&str>,
    ) -> Self {
        let mut captured = Self::default();
        for &name in references {
            if types.contains(name) {
                captured.types.push(name);
            } else if let Some(&slot) = values.get(name) {
                captured.values.push((name, slot));
            } else if callbacks.contains(name) {
                captured.callbacks.push(name);
            }
        }
        captured
    }

    /// Populate the definition scope with only the captured bindings.
    fn scope(
        &self,
        checker: &mut BodyChecker<'_, 'm>,
        types: &Bindings,
        values: &[Option<BoundParametricValue>],
    ) -> ExplicitScope {
        let mut visible = Bindings::new(&[]);
        visible.missing_type = types.missing_type.clone();
        for name in &self.types {
            visible.introduce_from(name, types);
        }
        let mut scope = ExplicitScope {
            types: Some(visible),
            names: self
                .callbacks
                .iter()
                .map(|name| (*name).to_owned())
                .collect(),
            ..Default::default()
        };
        for &(name, slot) in &self.values {
            scope.bind_value(
                checker,
                name,
                values[slot].as_ref().expect("resolved value dependency"),
            );
        }
        scope
    }
}

/// Earlier declaration bindings referenced by a particular type default.
pub(super) struct FunctionTypeDefault<'m> {
    pub(super) annotation: &'m Type,
    pub(super) references: FunctionDefaultReferences<'m>,
}

/// Explicit value operands need only their annotation. Omitted operands also
/// need their declaration's default expression.
struct FunctionValueReferences<'m> {
    annotation: FunctionDefaultReferences<'m>,
    with_default: Option<FunctionDefaultReferences<'m>>,
}

/// A parametric binding needed to evaluate a function type default.
#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum FunctionDefaultDependency<'m> {
    Type(&'m str),
    Value(usize),
}

/// Resolve a type default in its declaration scope even when a preceding
/// function annotation refers forward to the defaulted formal.
pub(super) struct FunctionTypeDefaults<'m> {
    defaults: BTreeMap<&'m str, FunctionTypeDefault<'m>>,
    required_values: BTreeSet<&'m str>,
    value_references: Vec<FunctionValueReferences<'m>>,
}

impl<'m> FunctionTypeDefaults<'m> {
    fn new(f: &'m Function) -> Self {
        let mut defaults = BTreeMap::new();
        let mut types = BTreeSet::new();
        let all_types = f.type_params.iter().map(String::as_str).collect();
        let mut values = BTreeMap::new();
        let mut callbacks = BTreeSet::new();
        let mut value_references = Vec::with_capacity(f.value_parametrics.len());
        for formal in f.all_parametric_bindings() {
            match formal {
                CallParametricRef::Type(name, decl) => {
                    types.insert(name);
                    if let Some(annotation) = &decl.default {
                        let references = SourceNode::Annotation(annotation)
                            .free_lookup_names()
                            .collect();
                        let default = FunctionTypeDefault {
                            annotation,
                            references: FunctionDefaultReferences::capture(
                                &references,
                                &types,
                                &values,
                                &callbacks,
                            ),
                        };
                        defaults.insert(name, default);
                    }
                }
                CallParametricRef::Value(value) => {
                    let mut refs = SourceNode::Annotation(&value.ty)
                        .free_lookup_names()
                        .collect();
                    let annotation =
                        FunctionDefaultReferences::capture(&refs, &all_types, &values, &callbacks);
                    let with_default = value.default.as_ref().map(|expr| {
                        refs.extend(SourceNode::Expression(expr).free_lookup_names());
                        FunctionDefaultReferences::capture(&refs, &all_types, &values, &callbacks)
                    });
                    value_references.push(FunctionValueReferences {
                        annotation,
                        with_default,
                    });
                    values.insert(value.name.as_str(), values.len());
                }
                CallParametricRef::Callback(callback) => {
                    callbacks.insert(callback.name.as_str());
                }
            }
        }
        Self {
            defaults,
            required_values: super::generic_blocks::values_for_type_defaults(
                f.all_parametric_bindings(),
            ),
            value_references,
        }
    }

    pub(super) fn get(&self, name: &str) -> Option<&FunctionTypeDefault<'m>> {
        self.defaults.get(name)
    }

    pub(super) fn value_references(
        &self,
        slot: usize,
        has_actual: bool,
    ) -> &FunctionDefaultReferences<'m> {
        let value = &self.value_references[slot];
        if !has_actual && let Some(references) = &value.with_default {
            references
        } else {
            &value.annotation
        }
    }

    /// Order the unresolved prerequisites before their users. A value can
    /// refer forward to a type whose default refers back to that value.
    pub(super) fn prerequisites(
        &self,
        name: &'m str,
        pending_type: impl Fn(&str) -> bool,
        needs_value: impl Fn(usize) -> bool,
        has_value_actual: impl Fn(usize) -> bool,
    ) -> Result<Vec<FunctionDefaultDependency<'m>>, String> {
        let mut stack = vec![(FunctionDefaultDependency::Type(name), false)];
        let mut active = BTreeSet::new();
        let mut completed = BTreeSet::new();
        let mut ordered = Vec::new();
        while let Some((dep, visited)) = stack.pop() {
            if visited {
                active.remove(&dep);
                completed.insert(dep);
                ordered.push(dep);
                continue;
            }
            if completed.contains(&dep) {
                continue;
            }
            if !active.insert(dep) {
                return Err(format!(
                    "cyclic dependency in default for type parameter '{name}'"
                ));
            }
            let refs = match dep {
                FunctionDefaultDependency::Type(name) => &self.defaults[name].references,
                FunctionDefaultDependency::Value(slot) => {
                    self.value_references(slot, has_value_actual(slot))
                }
            };
            stack.push((dep, true));
            stack.extend(
                refs.types
                    .iter()
                    .filter(|ty| pending_type(ty))
                    .map(|&ty| (FunctionDefaultDependency::Type(ty), false)),
            );
            stack.extend(
                refs.values
                    .iter()
                    .filter(|(_, slot)| needs_value(*slot))
                    .map(|&(_, slot)| (FunctionDefaultDependency::Value(slot), false)),
            );
        }
        Ok(ordered)
    }
}

/// Identify formals that need explicit arguments or contextual result types
/// before this call can provide a type to a sibling expression.
fn formals_without_input_witnesses(f: &Function) -> Vec<usize> {
    let mut known = Vec::new();
    for param in &f.params {
        super::type_parameter_references(&param.ty, &mut known);
    }
    let mut known: BTreeSet<_> = known.into_iter().collect();
    let mut required = BTreeSet::new();
    for callback in &f.callback_params {
        let mut refs = Vec::new();
        for ty in &callback.params {
            super::type_parameter_references(ty, &mut refs);
        }
        required.extend(refs.drain(..).filter(|name| !known.contains(name)));
        super::type_parameter_references(&callback.result, &mut refs);
        known.extend(refs);
    }
    let dimensions = super::direct_value_witnesses(f.params.iter().map(|p| &p.ty));
    f.all_parametric_bindings()
        .enumerate()
        .filter_map(|(i, formal)| {
            let needs_argument = match formal {
                CallParametricRef::Type(name, decl) => {
                    decl.default.is_none() && (!known.contains(name) || required.contains(name))
                }
                CallParametricRef::Value(p) => {
                    p.default.is_none() && !dimensions.contains(p.name.as_str())
                }
                CallParametricRef::Callback(_) => false,
            };
            needs_argument.then_some(i)
        })
        .collect()
}

/// Convert a bits or bool value to a host-sized dimension without truncating
/// high bits or interpreting a negative signed value as a width.
fn nonnegative_dimension(ty: &Type, value: &IrValue) -> Result<usize, String> {
    let (signed, _) =
        bits(ty).ok_or_else(|| format!("type dimension requires bits or bool, got {ty}"))?;
    let bits = value.as_bits().map_err(|e| e.to_string())?;
    if signed && bits.msb() {
        return Err("type dimension cannot be negative".into());
    }
    ir_bits_to_usize(bits).ok_or_else(|| "dimension does not fit usize".to_owned())
}

/// A bit width or sign can adopt a struct formal's type. Array lengths and
/// forwarded nominal bindings supply a value of a specific type.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WitnessType {
    BitDimension,
    Exact,
}

/// Only a bare binding in a dimension provides an inference constraint. A
/// computed dimension is checked after its operands have concrete values.
pub(super) struct InferredBindings<'f> {
    formals: &'f [ParametricBinding],
    indices: BTreeMap<&'f str, usize>,
    pub(super) values: Vec<Option<BoundParametricValue>>,
    explicit_count: usize,
    // Struct bit widths and signedness provide unsized integer witnesses.
    // Array lengths and nested nominal arguments retain their source types.
    struct_bit_dimensions: Option<BTreeSet<usize>>,
    /// An entry marks a dimension supplied by a constructor default, not
    /// just a value whose type happens to use the same layout.
    pub(super) witness_calls: Option<BTreeMap<usize, DefaultWitness>>,
    // Gather all witnesses from one data argument before its bindings become
    // context for later arguments. Tuple fields must agree with one another.
    witnesses: BTreeMap<usize, BoundParametricValue>,
}

impl<'f> InferredBindings<'f> {
    pub(super) fn new(formals: &'f [ParametricBinding], explicit_count: usize) -> Self {
        Self {
            formals,
            indices: formals
                .iter()
                .enumerate()
                .map(|(i, p)| (p.name.as_str(), i))
                .collect(),
            values: vec![None; formals.len()],
            explicit_count,
            struct_bit_dimensions: None,
            witness_calls: None,
            witnesses: BTreeMap::new(),
        }
    }

    pub(super) fn for_struct(formals: &'f [ParametricBinding], explicit_count: usize) -> Self {
        let mut bindings = Self::new(formals, explicit_count);
        bindings.struct_bit_dimensions = Some(BTreeSet::new());
        bindings
    }

    /// Give a bit-width or signedness witness its resolved declaration type.
    /// Other witnesses, including a forwarded nominal argument, must match
    /// exactly.
    pub(super) fn struct_value(
        &self,
        index: usize,
        ty: &Type,
    ) -> Result<Option<BoundParametricValue>, String> {
        let Some(bound) = self.values[index].as_ref() else {
            return Ok(None);
        };
        if !self
            .struct_bit_dimensions
            .as_ref()
            .is_some_and(|dims| dims.contains(&index))
        {
            return Ok(Some(bound.clone()));
        }
        let (signed, width) = bits(ty).ok_or_else(|| {
            format!(
                "parametric '{}' cannot infer {ty} from a bit dimension",
                self.formals[index].name
            )
        })?;
        let n = nonnegative_dimension(&bound.ty, &bound.value)?;
        let value = if signed {
            IrValue::make_sbits(
                width,
                i64::try_from(n).map_err(|_| "dimension exceeds i64")?,
            )
        } else {
            IrValue::make_ubits(width, n as u64)
        }
        .map_err(|_| {
            format!(
                "inferred dimension {n} does not fit {ty} for parametric '{}'",
                self.formals[index].name
            )
        })?;
        Ok(Some(BoundParametricValue {
            ty: ty.clone(),
            value,
        }))
    }

    fn missing(&self, dimension: &Expr) -> Option<usize> {
        let Expr::Name(name) = dimension else {
            return None;
        };
        let i = *self.indices.get(name.as_str())?;
        (self.formals[i].index >= self.explicit_count
            && self.values[i].is_none()
            && self.formals[i].default.is_none())
        .then_some(i)
    }

    pub(super) fn needs_witness(&self, ty: &Type) -> bool {
        match ty {
            Type::ParametricBits { signed, width } => {
                self.missing(signed).is_some() || self.missing(width).is_some()
            }
            Type::ParametricArray { element, size } => {
                self.missing(size).is_some_and(|i| {
                    self.witnesses.get(&i).is_none_or(|previous| {
                        // An array length supplies an exact u32. A prior bit
                        // dimension or a differently typed nominal argument
                        // still needs to agree with that constraint.
                        self.struct_bit_dimensions.as_ref().is_some_and(|dims| {
                            dims.contains(&i) || previous.ty != dimension_type()
                        })
                    })
                }) || self.needs_witness(element)
            }
            Type::Array { element, .. } => self.needs_witness(element),
            Type::Tuple(fields) | Type::TypeApplied { args: fields, .. } => {
                fields.iter().any(|f| self.needs_witness(f))
            }
            Type::MixedApplied { args, .. } => args.iter().any(|arg| match arg {
                StructArgument::Type(ty) => self.needs_witness(ty),
                StructArgument::Value(expr) => self.missing(expr).is_some(),
            }),
            Type::ParametricStruct { args, .. } => {
                args.iter().any(|arg| self.missing(arg).is_some())
            }
            _ => false,
        }
    }

    /// Merge evidence from one field. A typed nominal argument can also
    /// constrain a binding that supplies a numeric bit width in that field.
    fn bind_witness(
        &mut self,
        dimension: &Expr,
        ty: &Type,
        value: IrValue,
        witness_type: WitnessType,
    ) -> Result<(), String> {
        let Some(index) = self.missing(dimension) else {
            return Ok(());
        };
        let contextual =
            self.struct_bit_dimensions.is_some() && witness_type == WitnessType::BitDimension;
        let witness = BoundParametricValue {
            ty: ty.clone(),
            value,
        };
        if let Some(previous) = self.witnesses.get(&index) {
            let previous_contextual = self
                .struct_bit_dimensions
                .as_ref()
                .is_some_and(|dims| dims.contains(&index));
            let equal = (compatible(&previous.ty, &witness.ty) && previous.value == witness.value)
                || ((previous_contextual || contextual)
                    && nonnegative_dimension(&previous.ty, &previous.value)
                        .ok()
                        .is_some_and(|n| {
                            nonnegative_dimension(&witness.ty, &witness.value) == Ok(n)
                        }));
            if !equal {
                return Err(format!(
                    "conflicting values inferred for parametric '{}': {} and {}",
                    self.formals[index].name, previous.value, witness.value
                ));
            }
            if contextual && !previous_contextual {
                return Ok(());
            }
        }
        if let Some(dims) = &mut self.struct_bit_dimensions {
            if contextual {
                dims.insert(index);
            } else {
                dims.remove(&index);
            }
        }
        self.witnesses.insert(index, witness);
        Ok(())
    }

    pub(super) fn finish_argument(&mut self) {
        for (index, value) in std::mem::take(&mut self.witnesses) {
            self.values[index] = Some(value);
        }
    }

    fn bind_size(
        &mut self,
        dimension: &Expr,
        size: usize,
        witness_type: WitnessType,
    ) -> Result<(), String> {
        if self.missing(dimension).is_some() {
            let value = IrValue::make_ubits(32, size as u64).map_err(|e| e.to_string())?;
            self.bind_witness(dimension, &dimension_type(), value, witness_type)?;
        }
        Ok(())
    }

    pub(super) fn infer(
        &mut self,
        formal: &Type,
        actual: &Type,
        structs: &StructTable,
        resolver: &ImportResolver,
    ) -> Result<(), String> {
        match (formal, actual) {
            (Type::ParametricBits { signed, width }, actual) => {
                if let Some((sign, count)) = bits(actual) {
                    self.bind_witness(
                        signed,
                        &Type::Bool,
                        IrValue::bool(sign),
                        WitnessType::BitDimension,
                    )?;
                    self.bind_size(width, count, WitnessType::BitDimension)?;
                }
            }
            (
                Type::ParametricArray { element, size },
                Type::Array {
                    element: actual,
                    size: count,
                },
            ) => {
                self.bind_size(size, *count, WitnessType::Exact)?;
                self.infer(element, actual, structs, resolver)?;
            }
            (
                Type::Array { element, .. },
                Type::Array {
                    element: actual, ..
                },
            ) => self.infer(element, actual, structs, resolver)?,
            (Type::Tuple(fields), Type::Tuple(actuals)) => {
                for (field, actual) in fields.iter().zip(actuals) {
                    self.infer(field, actual, structs, resolver)?;
                }
            }
            (formal, Type::Named(canonical))
                if let Some((name, args)) = formal.struct_application()
                    && !matches!(args, StructLiteralArgs::Integers(_)) =>
            {
                if let Some(instance) = structs.instances.get(canonical) {
                    if instance.template.name != name {
                        return Ok(());
                    }
                    for (index, (arg, bound)) in args.iter().zip(&instance.args).enumerate() {
                        match (arg, bound) {
                            (StructArgumentRef::Type(ty), BoundStructArgument::Type(actual)) => {
                                self.infer(ty, actual, structs, resolver)?;
                            }
                            (StructArgumentRef::Value(expr), BoundStructArgument::Value(bound)) => {
                                if !instance.default_calls.is_empty()
                                    && let Some(slot) = self.missing(expr)
                                    && let Some(witnesses) = &mut self.witness_calls
                                    && let Some(used) = witnesses.get_mut(&self.formals[slot].index)
                                    && used.constructors.contains(&std::ptr::from_ref(expr))
                                {
                                    // A sibling may have supplied the common
                                    // type with a different explicit prefix.
                                    used.calls.extend(
                                        instance
                                            .default_calls
                                            .values()
                                            .filter_map(|calls| calls.get(&index)),
                                    );
                                }
                                self.bind_witness(
                                    expr,
                                    &bound.ty,
                                    bound.value.clone(),
                                    WitnessType::Exact,
                                )?;
                            }
                            _ if matches!(args, StructLiteralArgs::Mixed(_)) => {
                                return Err(format!("argument kind mismatch for struct '{name}'"));
                            }
                            _ => {
                                // Homogeneous lists supply witnesses only for
                                // their own kind.
                            }
                        }
                    }
                } else if let StructLiteralArgs::Expressions(args) = args
                    && let Some(values) = resolver.struct_parametric_values(name, canonical)?
                {
                    for (arg, bound) in args.iter().zip(values) {
                        self.bind_witness(arg, &bound.ty, bound.value.clone(), WitnessType::Exact)?;
                    }
                }
            }
            _ => { /* Concrete constraints are checked against the final signature. */ }
        }
        Ok(())
    }

    /// Gather array lengths and explicit constructor values while their
    /// contextual elements or fields await a type witness.
    pub(super) fn infer_literal_values(
        &mut self,
        pattern: &Type,
        expr: &Expr,
        checker: &mut BodyChecker<'_, '_>,
        remaining: usize,
    ) -> Result<(), String> {
        // A constructor can supply a missing argument through a default.
        // A variable of the same nominal type doesn't evaluate that default.
        if self.witness_calls.is_some()
            && let Some((name, args)) = pattern.struct_application()
            && let Some(literal) = {
                let mut source = expr;
                while let Some(seed) = source.unannotated_loop_seed() {
                    source = seed;
                }
                source.struct_literal()
            }
            && literal.name == name
            && literal.base.is_none()
        {
            for arg in args.iter().skip(literal.args.len()) {
                if let StructArgumentRef::Value(expr) = arg
                    && let Some(slot) = self.missing(expr)
                    && let Some(witnesses) = &mut self.witness_calls
                {
                    witnesses
                        .entry(self.formals[slot].index)
                        .or_default()
                        .constructors
                        .insert(std::ptr::from_ref(expr));
                }
            }
        }
        match (pattern, expr) {
            (_, Expr::Scope { result, .. }) if !expr.needs_scope_preparation() => {
                // Discarded operands remain attached for constexpr evaluation.
                // The captured trailing value supplies the dimension witness.
                self.infer_literal_values(pattern, result, checker, child_type_budget(remaining)?)?;
            }
            (
                Type::Array { element, .. } | Type::ParametricArray { element, .. },
                Expr::UnrollMap(map),
            ) => {
                if let Some(count) = checker.prepared_map_count(expr) {
                    if let Type::ParametricArray { size, .. } = pattern {
                        self.bind_size(size, count, WitnessType::Exact)?;
                    }
                    if count > 0
                        && self.needs_witness(element)
                        && let Some(result) = checker.map_first_result(map)?
                    {
                        self.infer_literal_values(
                            element,
                            &result,
                            checker,
                            child_type_budget(remaining)?,
                        )?;
                    }
                }
            }
            (
                Type::Array { .. } | Type::ParametricArray { .. },
                Expr::If {
                    then_value,
                    else_value,
                    ..
                },
            ) => {
                let depth = child_type_budget(remaining)?;
                self.infer_literal_values(pattern, then_value, checker, depth)?;
                self.infer_literal_values(pattern, else_value, checker, depth)?;
            }
            (Type::Array { .. } | Type::ParametricArray { .. }, Expr::Match { arms, .. }) => {
                let depth = child_type_budget(remaining)?;
                for arm in arms {
                    self.infer_literal_values(pattern, &arm.value, checker, depth)?;
                }
            }
            (Type::ParametricArray { size, element }, Expr::Array(items)) => {
                if let Some(first) = items.first() {
                    self.bind_size(size, items.len(), WitnessType::Exact)?;
                    self.infer_literal_values(
                        element,
                        first,
                        checker,
                        child_type_budget(remaining)?,
                    )?;
                }
            }
            (Type::Array { element, .. }, Expr::Array(items)) => {
                if let Some(first) = items.first() {
                    self.infer_literal_values(
                        element,
                        first,
                        checker,
                        child_type_budget(remaining)?,
                    )?;
                }
            }
            (Type::Tuple(fields), Expr::Tuple(items)) => {
                for (field, item) in fields.iter().zip(items) {
                    self.infer_literal_values(field, item, checker, child_type_budget(remaining)?)?;
                }
            }
            (Type::MixedApplied { name, args }, _) if self.needs_witness(pattern) => {
                let depth = child_type_budget(remaining)?;
                match expr {
                    Expr::If {
                        then_value,
                        else_value,
                        ..
                    } => {
                        self.infer_literal_values(pattern, then_value, checker, depth)?;
                        self.infer_literal_values(pattern, else_value, checker, depth)?;
                    }
                    Expr::Match { arms, .. } => {
                        for arm in arms {
                            self.infer_literal_values(pattern, &arm.value, checker, depth)?;
                        }
                    }
                    _ => {
                        let Some(literal) = expr.struct_literal().filter(|s| s.name == name) else {
                            return Ok(());
                        };
                        let Some(template) = checker.structs.template(name) else {
                            return Ok(());
                        };
                        // The length of S { lanes: [1, 2] } supplies N in S<T,
                        // N> even while T awaits a sibling witness. Do not
                        // force the unsized elements to adopt a width during
                        // this pass.
                        let count = match literal.args {
                            StructLiteralArgs::Omitted => 0,
                            StructLiteralArgs::Mixed(args) => args.len(),
                            _ => return Ok(()),
                        };
                        let mut nested =
                            InferredBindings::for_struct(&template.value_parametrics, count);
                        let needs_prefix = args.iter().take(count).any(|arg| match arg {
                            StructArgument::Value(expr) => self.missing(expr).is_some(),
                            StructArgument::Type(_) => false,
                        });
                        if needs_prefix {
                            // The final constructor check retains assertion
                            // operands. This pass only needs their constexpr
                            // values.
                            let operands = checker.assert_operands.take();
                            let prefix = checker.struct_prefix_at(
                                name,
                                literal.args,
                                remaining,
                                checker.function_position,
                            );
                            checker.assert_operands = operands;
                            let values = prefix?.into_iter().filter_map(|arg| match arg {
                                BoundStructArgument::Value(bound) => Some(bound),
                                BoundStructArgument::Type(_) => None,
                            });
                            for (slot, value) in nested.values.iter_mut().zip(values) {
                                *slot = Some(value);
                            }
                        }
                        if let Some(base) = literal.base {
                            self.infer_literal_values(pattern, &base.value, checker, depth)?;
                        } else {
                            let fields: BTreeMap<_, _> = literal
                                .fields
                                .iter()
                                .map(|(name, value)| (name.as_str(), value))
                                .collect();
                            for field in &template.fields {
                                if let Some(value) = fields.get(field.name.as_str()) {
                                    nested
                                        .infer_literal_values(&field.ty, value, checker, depth)?;
                                    nested.finish_argument();
                                }
                            }
                        }
                        for (formal, bound) in template.value_parametrics.iter().zip(nested.values)
                        {
                            if let (Some(StructArgument::Value(expr)), Some(bound)) =
                                (args.get(formal.index), bound)
                            {
                                self.bind_witness(
                                    expr,
                                    &bound.ty,
                                    bound.value,
                                    WitnessType::Exact,
                                )?;
                            }
                        }
                    }
                }
            }
            _ => { /* Nonliteral arguments provide their checked type instead. */ }
        }
        Ok(())
    }
}

/// A data operand may already have a type from inference or from map's element.
enum DataArgument<'e> {
    Source(&'e Expr),
    Checked(TypedExpr),
}

/// Declaration scope for the current field or function input during constructor
/// inference.
#[derive(Clone, Copy)]
struct ConstructorScope<'s> {
    owner: &'s str,
    /// Function inputs through the current parameter, or an empty slice for a
    /// struct field.
    params: &'s [Param],
}

/// Follow each required binding's annotation and default back to preceding
/// declarations. A later formal cannot shadow a name used by an earlier one.
fn required_bindings<'n>(
    roots: impl Iterator<Item = SourceNode<'n>>,
    declarations: impl DoubleEndedIterator<Item = (&'n str, &'n Type, Option<&'n Expr>)>,
) -> BTreeSet<&'n str> {
    let mut pending = roots
        .flat_map(SourceNode::free_names)
        .collect::<BTreeSet<_>>();
    let mut required = BTreeSet::new();
    for (name, ty, default) in declarations.rev() {
        if pending.remove(name) {
            required.insert(name);
            pending.extend(SourceNode::Annotation(ty).free_names());
            if let Some(default) = default {
                pending.extend(SourceNode::Expression(default).free_names());
            }
        }
    }
    required
}

/// Earlier explicit formals stay in declaration scope while the caller
/// evaluates each constexpr actual with the type of the next formal.
#[derive(Default)]
pub(super) struct ExplicitScope {
    pub(super) types: Option<Bindings>,
    pub(super) names: BTreeSet<String>,
    values: BTreeMap<String, Type>,
    literals: BTreeMap<String, TypedExpr>,
    constexpr_names: BTreeSet<String>,
    constant_pattern_names: BTreeSet<String>,
}

impl ExplicitScope {
    /// Move the lexical maps between successive checks without copying the
    /// types or literals of every preceding formal at each step.
    pub(super) fn exchange(&mut self, checker: &mut BodyChecker<'_, '_>) {
        std::mem::swap(&mut self.types, &mut checker.function_type_bindings);
        std::mem::swap(&mut self.names, &mut checker.names);
        std::mem::swap(&mut self.values, &mut checker.values);
        std::mem::swap(&mut self.literals, &mut checker.function_values);
        std::mem::swap(&mut self.constexpr_names, &mut checker.constexpr_names);
        std::mem::swap(
            &mut self.constant_pattern_names,
            &mut checker.constant_pattern_names,
        );
    }

    /// Make a value available to later defaults and annotations in this scope.
    fn bind_value(
        &mut self,
        caller: &mut BodyChecker<'_, '_>,
        name: &str,
        bound: &BoundParametricValue,
    ) {
        self.exchange(caller);
        caller.bind_parametric_value(name, bound);
        self.exchange(caller);
    }

    pub(super) fn evaluate<'m, T>(
        &mut self,
        caller: &mut BodyChecker<'_, 'm>,
        owner: &'m str,
        evaluate: impl FnOnce(&mut BodyChecker<'_, 'm>) -> Result<T, String>,
    ) -> Result<T, String> {
        caller.with_value_definition(owner, |definition| {
            self.exchange(definition);
            let result = evaluate(definition);
            self.exchange(definition);
            result
        })
    }
}

impl<'a, 'm> BodyChecker<'a, 'm> {
    /// Apply the selected parametric signature to unsized expressions and
    /// materialized references in the caller's lexical scope.
    pub(super) fn with_parametric_context<T>(
        &mut self,
        check: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        self.with_argument_context(true, check)
    }

    /// A fixed formal can supply signedness at an existing width. Parametric
    /// inference can also widen eligible bindings to a specialized width.
    pub(super) fn with_argument_context<T>(
        &mut self,
        parametric: bool,
        check: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        let saved = std::mem::replace(&mut self.parametric_argument_context, parametric);
        let result = self.with_dslx_value_context(check);
        self.parametric_argument_context = saved;
        result
    }

    pub(super) fn bind_parametric_value(&mut self, name: &str, bound: &BoundParametricValue) {
        self.names.insert(name.to_owned());
        self.constant_pattern_names.insert(name.to_owned());
        self.values.insert(name.to_owned(), bound.ty.clone());
        self.constexpr_names.insert(name.to_owned());
        self.function_values.insert(
            name.to_owned(),
            TypedExpr {
                ty: bound.ty.clone(),
                kind: K::Literal(bound.value.clone()),
            },
        );
    }

    /// Evaluate in the active lexical scope with the binding's declared type.
    pub(super) fn parametric_value(&mut self, expr: &Expr, ty: &Type) -> Result<IrValue, String> {
        let expr = expr.parametric_operand();
        self.constexpr_operand_value(expr, ty, "value parametric")
    }

    /// Evaluate an operand that must be constant for the given use.
    pub(super) fn constexpr_operand_value(
        &mut self,
        expr: &Expr,
        ty: &Type,
        purpose: &str,
    ) -> Result<IrValue, String> {
        let retain = self.assert_operands.is_some();
        let (constant, operand) = self.constexpr_value_and_operand(expr, ty, retain, purpose)?;
        self.record_assert_operand(operand);
        Ok(constant)
    }

    /// Fold an actual while optionally keeping its typed expression and
    /// constexpr-only lexical lets for an operand erased during lowering.
    pub(super) fn constexpr_value_and_operand(
        &mut self,
        expr: &Expr,
        ty: &Type,
        retain_operand: bool,
        purpose: &str,
    ) -> Result<(IrValue, TypedExpr), String> {
        let had_functions = self.constant_functions.is_some();
        let first = self.statements.len();
        let callees = std::mem::take(&mut self.local_callees);
        let outer_erased = self.in_erased_operand;
        self.in_erased_operand |= retain_operand;
        self.enable_constant_functions();
        let result = self.without_runtime_assertions(|checker| {
            checker.with_parametric_context(|checker| {
                let value = checker.dslx_argument(expr, ty)?;
                let constant = checker
                    .checked_constant_for(&value, checker.dslx_constant_use)?
                    .ok_or_else(|| format!("{purpose} requires a compile-time constant"))?;
                Ok((constant, value))
            })
        });
        // Scope elaboration may materialize lets while computing an actual
        // or dimension. Their values have been consumed at compile time.
        if !retain_operand || result.is_err() {
            self.discard_temporary_statements(first);
        }
        self.in_erased_operand = outer_erased;
        self.local_callees = callees;
        if !had_functions {
            self.constant_functions = None;
        }
        result
    }

    /// Whether checking this operand may require a witness from the constructor
    /// itself.
    pub(super) fn constructor_binding_pending(&self, source: SourceNode<'_>) -> bool {
        self.probing_constructor_types
            && source.free_names().any(|name| {
                (self.names.contains(name) && !self.constexpr_names.contains(name))
                    || self
                        .type_bindings()
                        .is_some_and(|types| types.declares(name) && types.get(name).is_none())
            })
    }

    /// An intermediate binding may depend on the very dimension its
    /// constructor will establish. Retain successful partial evaluations and
    /// leave unresolved declarations shadowing their module names.
    fn probe_constructor_binding<T>(
        &mut self,
        source: SourceNode<'_>,
        resolve: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        match resolve(self) {
            Ok(bound) => Ok(Some(bound)),
            Err(_) if self.constructor_binding_pending(source) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// A directly named struct value parameter can supply a dimension at its
    /// declared width. Computed dimensions use the usual bool or u32 context.
    fn struct_dimension(&self, expr: &Expr) -> Result<Option<usize>, String> {
        self.direct_struct_binding(expr)
            .map(|(ty, value)| nonnegative_dimension(ty, value))
            .transpose()
    }

    /// Substitute each written type parameter once, at its source reference.
    /// Already concrete names inside an alias or another argument retain their
    /// original identity even if a formal has the same spelling.
    pub(super) fn concrete_annotation(&mut self, ty: &Type) -> Result<Type, String> {
        let mut copies = Some(TypeArgumentCopies::default());
        self.resolve_annotation(ty, MAX_ELABORATION_DEPTH, &mut copies)
    }

    /// Resolve dimensions and aliases, keeping formals symbolic when checking
    /// an inference pattern. Concrete annotations budget all copied formals
    /// together before cloning their bound types.
    pub(super) fn resolve_annotation(
        &mut self,
        ty: &Type,
        remaining: usize,
        copies: &mut Option<TypeArgumentCopies>,
    ) -> Result<Type, String> {
        let size = |checker: &mut Self, expr: &Expr, purpose: &str| {
            if let Some(n) = checker.struct_dimension(expr)? {
                return Ok(n);
            }
            let value = checker.constexpr_operand_value(expr, &dimension_type(), purpose)?;
            ir_bits_to_usize(value.as_bits().map_err(|e| e.to_string())?)
                .ok_or_else(|| "dimension does not fit usize".to_owned())
        };
        match ty {
            Type::Named(name) if self.local_type_aliases.contains_key(name) => {
                let alias = &self.local_type_aliases[name].ty;
                self.charge_reference_copy(super::source_type_nodes(alias))?;
                Ok(alias.clone())
            }
            Type::TypeApplied { name, args } => {
                if self.has_local_name(name)
                    || self
                        .callback_indices()
                        .is_some_and(|indices| indices.contains_key(name))
                {
                    return Err(format!("'{name}' names a local value here"));
                }
                self.reject_type_parameter_value(name)?;
                self.decls.check_type_name_visibility(
                    name,
                    self.function_position.or(self.block_position),
                )?;
                let template = self
                    .structs
                    .template(name)
                    .ok_or_else(|| format!("unknown type-parametric struct '{name}'"))?;
                super::struct_parametrics::check_type_arity(template, args.len())?;
                let budget = child_type_budget(remaining)?;
                let args = args
                    .iter()
                    .map(|arg| self.resolve_annotation(arg, budget, copies))
                    .collect::<Result<Vec<_>, _>>()?;
                self.with_type_resolver(|types, dimensions, bindings| {
                    let bindings = if copies.is_some() { None } else { bindings };
                    types.resolve_struct_type_application(
                        name, args, bindings, dimensions, remaining,
                    )
                })
            }
            Type::MixedApplied { name, args } => {
                if copies.is_none()
                    && self
                        .type_bindings()
                        .is_some_and(|b| b.has_unbound_variable(ty))
                {
                    let depth = child_type_budget(remaining)?;
                    let args = args
                        .iter()
                        .map(|arg| match arg {
                            StructArgument::Type(ty) => self
                                .resolve_annotation(ty, depth, copies)
                                .map(StructArgument::Type),
                            StructArgument::Value(_) => Ok(arg.clone()),
                        })
                        .collect::<Result<_, _>>()?;
                    return Ok(Type::MixedApplied {
                        name: name.clone(),
                        args,
                    });
                }
                let args =
                    self.struct_prefix_at(name, StructLiteralArgs::Mixed(args), remaining, None)?;
                self.struct_applied_type(name, &args, remaining, Some(ty))
            }
            Type::ParametricStruct { name, args } => {
                let args = self.struct_prefix(name, StructLiteralArgs::Expressions(args))?;
                self.struct_applied_type(name, &args, remaining, Some(ty))
            }
            Type::ParametricBits { signed, width } => {
                let signed = match self.struct_dimension(signed)? {
                    Some(0) => false,
                    Some(1) => true,
                    Some(n) => return Err(format!("bit signedness must be 0 or 1, got {n}")),
                    None => self
                        .constexpr_operand_value(signed, &Type::Bool, "bit signedness")?
                        .to_bool()
                        .map_err(|e| e.to_string())?,
                };
                Ok(Type::Bits {
                    signed,
                    width: size(self, width, "bit width")?,
                })
            }
            Type::ParametricArray {
                element,
                size: expr,
            } => Ok(Type::array(
                self.resolve_annotation(element, child_type_budget(remaining)?, copies)?,
                size(self, expr, "array length")?,
            )),
            Type::Array { element, size } => Ok(Type::array(
                self.resolve_annotation(element, child_type_budget(remaining)?, copies)?,
                *size,
            )),
            Type::Tuple(fields) => {
                let depth = child_type_budget(remaining)?;
                fields
                    .iter()
                    .map(|t| self.resolve_annotation(t, depth, copies))
                    .collect::<Result<_, _>>()
                    .map(Type::Tuple)
            }
            _ => {
                let callbacks = self.callback_indices();
                let resolved = resolve_type(
                    ty,
                    &|name| {
                        self.names.contains(name)
                            || self
                                .enclosing_type_locals
                                .is_some_and(|contains| contains(name))
                            || callbacks.is_some_and(|indices| indices.contains_key(name))
                    },
                    self.function_type_bindings
                        .as_ref()
                        .or_else(|| self.specialization.map(|s| &s.bindings)),
                    self.decls.dimensions_at(
                        self.function_position.or(self.block_position),
                        &self.zero_binding,
                        self.warning_owner,
                    ),
                    &mut TypeResolver {
                        resolver: self.resolver,
                        structs: self.structs,
                        functions: self.function_registry.as_deref_mut(),
                    },
                    remaining,
                )?;
                if let Some(copies) = copies
                    && let Type::Named(name) = ty
                    && let Some(bindings) = self.type_bindings()
                    && let Some(shape) = bindings.shape(name)
                {
                    let bound = bindings.get(name).ok_or_else(|| {
                        if let Some(missing) = &bindings.missing_type {
                            missing.set(Some(name.clone()));
                        }
                        format!("cannot infer type parameter '{name}'")
                    })?;
                    copies.nodes = copies.nodes.saturating_add(shape.source_nodes);
                    copies.name_bytes = copies.name_bytes.saturating_add(shape.name_bytes);
                    TypeShape::check_source_budget(copies.nodes, copies.name_bytes)?;
                    return Ok(bound.clone());
                }
                Ok(resolved)
            }
        }
    }

    pub(super) fn value_function_call(
        &mut self,
        f: &'m Function,
        actuals: &[Expr],
        positions: &[Option<usize>],
        args: &[Expr],
        expected: Option<&Type>,
    ) -> Result<(Type, K), String> {
        for arg in args {
            crate::infer_literal::check_argument_array_sizes(arg)?;
        }
        self.with_parametric_context(|checker| {
            checker.with_scope_aliases(|checker| {
                // Keep branch-local and aggregate-member bindings visible
                // through both witness collection and application of the final
                // signature.
                let prepared = args
                    .iter()
                    .map(|expr| checker.prepare_function_operand(expr, !f.type_params.is_empty()))
                    .collect::<Result<Vec<_>, _>>()?;
                let args = prepared
                    .iter()
                    .map(|expr| DataArgument::Source(expr.as_ref()))
                    .collect();
                checker.instantiate_value_function(f, actuals, positions, args, expected)
            })
        })
    }

    pub(super) fn value_map_call_with_actuals(
        &mut self,
        f: &'m Function,
        actuals: &[Expr],
        element: TypedExpr,
    ) -> Result<TypedExpr, String> {
        let kinds = actuals
            .iter()
            .map(|arg| self.is_type_actual(arg))
            .collect::<Vec<_>>();
        let positions = f.actual_positions(&kinds)?;
        let (ty, kind) = self.instantiate_value_function(
            f,
            actuals,
            &positions,
            vec![DataArgument::Checked(element)],
            None,
        )?;
        Ok(TypedExpr { ty, kind })
    }

    /// Evaluate a declaration's annotations and defaults with its own imports
    /// and earlier module declarations, even when called from a different
    /// scope.
    pub(super) fn with_value_definition<T>(
        &mut self,
        owner: &'m str,
        evaluate: impl FnOnce(&mut BodyChecker<'_, 'm>) -> Result<T, String>,
    ) -> Result<T, String> {
        let registry = self
            .function_registry
            .as_deref_mut()
            .ok_or_else(|| format!("cannot specialize '{owner}' in this type annotation"))?;
        registry.with_definition(owner, |registry| {
            let mut definition =
                BodyChecker::new(self.decls, self.resolver, self.structs, BodyKind::Function);
            definition.function_position = self
                .decls
                .positions
                .get(owner)
                .map(|at| at.saturating_sub(1));
            definition.warning_owner = Some(owner);
            definition.zero_binding = self.decls.zero_binding(owner);
            definition.function_registry = Some(registry);
            self.decls
                .with_definition_calls(|| evaluate(&mut definition))
        })
    }

    /// Check an explicitly supplied value or evaluate its default in the
    /// declaration scope containing earlier bindings.
    pub(super) fn value_or_default(
        &mut self,
        owner: &str,
        formal: &ParametricBinding,
        ty: Type,
        supplied: Option<&BoundParametricValue>,
    ) -> Result<BoundParametricValue, String> {
        self.names.insert(formal.name.clone());
        Ok(match (supplied, &formal.default) {
            (Some(bound), default) => {
                if !compatible(&ty, &bound.ty) {
                    return Err(format!(
                        "parametric '{}' expects {ty}, got {}",
                        formal.name, bound.ty
                    ));
                }
                if let Some(expr) = default {
                    // An overridden default still has to typecheck. The
                    // formal has its supplied value inside its own default.
                    self.bind_parametric_value(&formal.name, bound);
                    self.with_parametric_context(|c| c.dslx_argument(expr, &ty))
                        .map_err(|e| format!("default for '{}': {e}", formal.name))?;
                }
                BoundParametricValue {
                    ty,
                    value: bound.value.clone(),
                }
            }
            (None, Some(expr)) => {
                let value = self
                    .parametric_value(expr, &ty)
                    .map_err(|e| format!("default for '{}': {e}", formal.name))?;
                BoundParametricValue { ty, value }
            }
            (None, None) => {
                return Err(format!(
                    "cannot infer value parametric '{}' of '{}'",
                    formal.name, owner
                ));
            }
        })
    }

    /// Bind defaults in declaration order, then resolve each data parameter
    /// and the result in the completed value environment.
    fn bound_value_signature(
        &mut self,
        f: &'m Function,
        provided: &[Option<BoundParametricValue>],
    ) -> Result<BoundValueSignature, String> {
        let mut values = Vec::with_capacity(f.value_parametrics.len());
        let mut callbacks = Vec::with_capacity(f.callback_params.len());
        // One inferred tuple can expand at every formal. Bound the retained
        // signature incrementally, before resolving the next annotation.
        let charge = |checker: &mut Self, work| {
            checker
                .function_registry
                .as_deref_mut()
                .expect("module function registry")
                .charge_bindings(work)
        };
        for formal in f.parametric_bindings() {
            let formal = match formal {
                FunctionParametricRef::Value(formal) => formal,
                FunctionParametricRef::Callback(formal) => {
                    let mut binding_work = 0;
                    let mut resolve = |source: &Type| -> Result<Type, String> {
                        let ty = self.source_type(source)?;
                        let nodes = source_type_nodes(&ty);
                        charge(self, nodes)?;
                        binding_work += nodes;
                        Ok(ty)
                    };
                    let params = formal
                        .params
                        .iter()
                        .map(&mut resolve)
                        .collect::<Result<Vec<_>, _>>()?;
                    let result = resolve(&formal.result)?;
                    callbacks.push(CallbackFormal {
                        signature: CallbackParam {
                            name: formal.name.clone(),
                            params,
                            result,
                        },
                        binding_work,
                    });
                    // Callback targets are selected after this signature has
                    // been resolved. The formal still hides
                    // the outer declaration.
                    self.names.insert(formal.name.clone());
                    continue;
                }
            };
            let supplied = &provided[values.len()];
            let ty = self.value_binding_type(formal)?;
            let bound = self.value_or_default(&f.name, formal, ty, supplied.as_ref())?;
            let shape = self.structs.aggregate_value_shape(&bound.ty)?;
            charge(
                self,
                shape.source_nodes + shape.name_bytes + literal_copy_work(&bound.value),
            )?;
            self.bind_parametric_value(&formal.name, &bound);
            values.push(bound);
        }
        let mut params = Vec::new();
        for p in &f.params {
            params.push(self.resolve_function_data_parameter(p)?);
        }
        let result = self.source_type(&f.result)?;
        Ok(BoundValueSignature {
            calls: self.decls.share_signature_calls(),
            values,
            type_bindings: self
                .function_type_bindings
                .take()
                .unwrap_or_else(|| Bindings::new(&[])),
            interface: FunctionInterface {
                location: f.location.clone(),
                params,
                result,
                callback_params: callbacks,
                callback_indices: self.decls.value_template_callbacks[f.name.as_str()].clone(),
                local: true,
                public: f.public,
            },
        })
    }

    /// Charge each resolved data input before retaining its type in the
    /// specialization scope.
    fn resolve_function_data_parameter(&mut self, formal: &Param) -> Result<Param, String> {
        self.resolve_data_parameter(formal, |checker, source| {
            let ty = checker.source_type(source)?;
            checker
                .function_registry
                .as_deref_mut()
                .expect("module function registry")
                .charge_bindings(source_type_nodes(&ty))?;
            Ok(ty)
        })
    }

    /// Resolve a constexpr formal's annotation with its name already in scope.
    pub(super) fn value_binding_type(
        &mut self,
        formal: &ParametricBinding,
    ) -> Result<Type, String> {
        self.names.insert(formal.name.clone());
        let ty = self.source_type(&formal.ty)?;
        self.retain_value_binding_type(Cow::Owned(ty))
    }

    /// Account for each concrete value formal before retaining its source
    /// type in a call or declaration scope.
    pub(super) fn retain_value_binding_type(&self, ty: Cow<'_, Type>) -> Result<Type, String> {
        let shape = self.structs.aggregate_value_shape(&ty)?;
        self.charge_reference_copy(shape.source_nodes - 1 + shape.name_bytes)?;
        Ok(ty.into_owned())
    }

    /// Explicit actuals and input types come from the caller. Defaults and
    /// formal annotations are evaluated in the function's definition scope.
    fn specialized_signature(
        &mut self,
        f: &'m Function,
        types: Bindings,
        values: Vec<Option<BoundParametricValue>>,
    ) -> Result<Rc<BoundValueSignature>, String> {
        let supplied = SuppliedParametrics {
            types: types.arguments(&f.type_params)?,
            values,
        };
        let registry = self
            .function_registry
            .as_deref_mut()
            .expect("module function registry");
        if let Some(bound) = registry.cached_value_signature(f, &supplied, self.structs)? {
            self.decls.record_signature_use(bound.calls);
            return Ok(bound);
        }
        let signature = self.with_value_definition(&f.name, |definition| {
            definition.function_type_bindings = (!f.type_params.is_empty()).then_some(types);
            definition.bound_value_signature(f, &supplied.values)
        })?;
        self.function_registry
            .as_deref_mut()
            .expect("module function registry")
            .cache_value_signature(f, supplied, signature)
    }

    /// An unsized scalar in a tuple or struct supplies its minimum width.
    /// An unsized scalar passed directly to a function can wait for context.
    fn dimension_witness(
        &mut self,
        formal: &Type,
        expr: &Expr,
        inferred: &mut InferredBindings<'_>,
        tuple_member: bool,
    ) -> Result<Option<TypedExpr>, String> {
        if !inferred.needs_witness(formal)
            || self.iteration_type_witness(expr, IterationWitnessContext::ParametricArgument)?
                == Some(false)
        {
            return Ok(None);
        }
        let value = if self.contains_type_struct_constructor(expr) {
            let Some(value) = self.constructor_type_witness(expr)? else {
                return Ok(None);
            };
            value
        } else if tuple_member {
            self.inferred_expr(expr)?
        } else if minimum_type(expr)?.is_none() {
            self.expr(expr, None)?
        } else {
            return Ok(None);
        };
        inferred.infer(formal, &value.ty, self.structs, self.resolver)?;
        Ok(Some(value))
    }

    /// Tuple fields have independent widths. Checking a field that supplies a
    /// dimension must leave the other fields free to use their inferred types.
    pub(super) fn infer_type_input<'e>(
        &mut self,
        formal: &Type,
        expr: &'e Expr,
        types: &mut Bindings,
        inferred: &mut InferredBindings<'_>,
        tuple_member: bool,
    ) -> Result<Input<'e>, String> {
        if inferred.needs_witness(formal)
            && let (Type::Tuple(fields), Expr::Tuple(items)) = (formal, expr)
            && fields.len() == items.len()
        {
            let members = fields
                .iter()
                .zip(items)
                .map(|(ty, item)| {
                    self.infer_type_input(ty, item, types, inferred, /* tuple_member= */ true)
                })
                .collect::<Result<_, _>>()?;
            return Ok(Input::Aggregate {
                expr,
                members,
                charged_fill: 0,
                checked_type: None,
            });
        }
        let witness = self.dimension_witness(formal, expr, inferred, tuple_member)?;
        self.infer_input(formal, expr, types, InputPattern::Function(witness))
    }

    /// Gather dimension witnesses from the same field across array rows or
    /// conditional arms. Other fields receive the completed signature later.
    fn dimension_input_group<'e>(
        &mut self,
        formal: &Type,
        exprs: &[&'e Expr],
        inferred: &mut InferredBindings<'_>,
        aggregate_member: bool,
    ) -> Result<Vec<Input<'e>>, String> {
        if exprs.is_empty() || !inferred.needs_witness(formal) {
            return Ok(exprs
                .iter()
                .map(|&expr| Input::Contextual {
                    expr,
                    prepared: None,
                })
                .collect());
        }
        if exprs
            .iter()
            .any(|expr| matches!(expr, Expr::If { .. } | Expr::Match { .. }))
            && exprs.iter().any(|expr| super::has_aggregate_literal(expr))
        {
            let (selectors, branches) = self.result_branches(exprs)?;
            let mut inputs = self
                .dimension_input_group(formal, &branches, inferred, aggregate_member)?
                .into_iter();
            return Ok(exprs
                .iter()
                .zip(selectors)
                .map(|(&expr, selector)| {
                    let count = match expr {
                        Expr::If { .. } => 2,
                        Expr::Match { arms, .. } => arms.len(),
                        _ => return inputs.next().expect("one input for an unbranched operand"),
                    };
                    Input::Branches {
                        expr,
                        selector: Some(selector),
                        results: inputs.by_ref().take(count).collect(),
                        checked_type: None,
                    }
                })
                .collect());
        }
        if let Type::Tuple(fields) = formal
            && let Some(rows) = exprs
                .iter()
                .map(|expr| match expr {
                    Expr::Tuple(items) if items.len() == fields.len() => Some(items),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()
        {
            let mut members: Vec<Vec<Input>> = rows
                .iter()
                .map(|_| Vec::with_capacity(fields.len()))
                .collect();
            for (index, field) in fields.iter().enumerate() {
                let column = rows.iter().map(|row| &row[index]).collect::<Vec<_>>();
                let inputs = self.dimension_input_group(
                    field, &column, inferred, /* aggregate_member= */ true,
                )?;
                for (row, input) in members.iter_mut().zip(inputs) {
                    row.push(input);
                }
            }
            return Ok(exprs
                .iter()
                .zip(members)
                .map(|(&expr, members)| Input::Aggregate {
                    expr,
                    members,
                    charged_fill: 0,
                    checked_type: None,
                })
                .collect());
        }
        if let Type::Array { element, .. } | Type::ParametricArray { element, .. } = formal
            && let Some(rows) = exprs
                .iter()
                .map(|expr| expr.unannotated_array())
                .collect::<Option<Vec<_>>>()
        {
            if let Type::ParametricArray { size, .. } = formal {
                for (row, fill) in &rows {
                    if !fill && !row.is_empty() {
                        inferred.bind_size(size, row.len(), WitnessType::Exact)?;
                    }
                }
            }
            let column = rows
                .iter()
                .flat_map(|(items, _)| items.iter())
                .collect::<Vec<_>>();
            let mut inputs = self
                .dimension_input_group(
                    element, &column, inferred, /* aggregate_member= */ true,
                )?
                .into_iter();
            return Ok(exprs
                .iter()
                .zip(rows)
                .map(|(&expr, (row, _))| {
                    if row.is_empty() {
                        // The complete element type is needed to materialize an
                        // empty array.
                        Input::Contextual {
                            expr,
                            prepared: None,
                        }
                    } else {
                        Input::Aggregate {
                            expr,
                            members: inputs.by_ref().take(row.len()).collect(),
                            charged_fill: 0,
                            checked_type: None,
                        }
                    }
                })
                .collect());
        }
        let mut needs_sibling = true;
        for expr in exprs {
            let contextual = if let Some(witness) =
                self.iteration_type_witness(expr, IterationWitnessContext::ParametricArgument)?
            {
                !witness
            } else {
                crate::infer_literal::requires_sibling_type(
                    expr,
                    self.common_widths(),
                    &|name, count| self.call_needs_result(name, count),
                )?
            };
            if !contextual {
                needs_sibling = false;
                break;
            }
        }
        if needs_sibling {
            return Ok(exprs
                .iter()
                .map(|&expr| Input::Contextual {
                    expr,
                    prepared: None,
                })
                .collect());
        }
        if let [expr] = exprs {
            let witness = self.dimension_witness(formal, expr, inferred, aggregate_member)?;
            return Ok(vec![Input::Contextual {
                expr,
                prepared: witness,
            }]);
        }
        let witnesses = self.infer_constructors(exprs, /* infer_literal_widths= */ true)?;
        let mut witnesses = witnesses.into_iter().flatten().peekable();
        if let Some(value) = witnesses.peek() {
            // Sibling checking has given the entire column one type.
            inferred.infer(formal, &value.ty, self.structs, self.resolver)?;
        }
        Ok(exprs
            .iter()
            .map(|&expr| Input::Contextual {
                expr,
                prepared: witnesses.next(),
            })
            .collect())
    }

    /// Gather dimension witnesses from a data argument, then infer its type
    /// variables using the same prepared operands.
    pub(super) fn infer_parametric_input<'e>(
        &mut self,
        formal: &Type,
        expr: &'e Expr,
        types: &mut Bindings,
        inferred: &mut InferredBindings<'_>,
        infer_types: bool,
    ) -> Result<Input<'e>, String> {
        inferred.infer_literal_values(formal, expr, self, MAX_ELABORATION_DEPTH)?;
        let mut input = self
            .dimension_input_group(
                formal,
                &[expr],
                inferred,
                /* aggregate_member= */ false,
            )?
            .pop()
            .expect("one input per argument");
        if infer_types {
            // Dimension witnesses share a column; type parameters
            // bind in the original order of the caller's rows and
            // fields.
            input.visit_leaves(formal, &mut |formal, leaf| {
                if let Input::Contextual { expr, prepared } = leaf {
                    *leaf = self.infer_input(
                        formal,
                        expr,
                        types,
                        InputPattern::Function(prepared.take()),
                    )?;
                }
                Ok(())
            })?;
        }
        Ok(input)
    }

    /// Check each data argument for witnesses in source order, retaining its
    /// checked leaves for application of the complete function signature.
    fn infer_function_inputs<'e>(
        &mut self,
        f: &Function,
        args: Vec<DataArgument<'e>>,
        types: &mut Bindings,
        inferred: &mut InferredBindings<'_>,
    ) -> Result<Vec<Input<'e>>, String> {
        let mut inputs = Vec::with_capacity(args.len());
        for (arg, param) in args.into_iter().zip(&f.params) {
            let input = match arg {
                DataArgument::Source(expr) => self.infer_parametric_input(
                    &param.ty,
                    expr,
                    types,
                    inferred,
                    !f.type_params.is_empty(),
                )?,
                DataArgument::Checked(value) => {
                    types.infer_source_type(
                        &param.ty,
                        &value.ty,
                        self.structs,
                        /* contextual_projection= */ false,
                    )?;
                    inferred.infer(&param.ty, &value.ty, self.structs, self.resolver)?;
                    Input::Checked { expr: None, value }
                }
            };
            inferred.finish_argument();
            inputs.push(input);
        }
        Ok(inputs)
    }

    /// Apply the bound signature to remaining operands and reuse the witnesses.
    fn finish_function_inputs(
        &mut self,
        f: &Function,
        inputs: Vec<Input>,
        params: &[Param],
    ) -> Result<Vec<TypedExpr>, String> {
        let mut checked = Vec::with_capacity(inputs.len());
        for (input, param) in inputs.into_iter().zip(params) {
            if let Some(expr) = input.source() {
                self.check_dslx_argument_widths(expr, &param.ty)?;
            }
            checked
                .push(self.finish_input(input, &param.ty).map_err(|e| {
                    format!("argument '{}', call to '{}': {e}", param.name, f.name)
                })?);
        }
        Ok(checked)
    }

    /// Recover remaining dimensions from constructor defaults, then from a
    /// fold's normally elaborated iterable and seed.
    pub(super) fn infer_contextual_defaults<'p>(
        &mut self,
        inputs: &mut [Input<'_>],
        params: impl IntoIterator<Item = &'p Param>,
        owner: &str,
        types: &Bindings,
        inferred: &mut InferredBindings<'_>,
    ) -> Result<(), String> {
        if inferred.values.iter().all(Option::is_some) {
            return Ok(());
        }
        let owner_params = self
            .decls
            .function_templates
            .get(owner)
            .map(|f| &f.params)
            .or_else(|| self.decls.templates.get(owner).map(|t| &t.block.params));
        let mut fold_groups = Vec::new();
        for (index, (input, param)) in inputs.iter_mut().zip(params).enumerate() {
            let mut folds = Vec::new();
            let scope = ConstructorScope {
                owner,
                params: owner_params.map_or(&[][..], |params| &params[..=index]),
            };
            input.visit_leaves(&param.ty, &mut |pattern, leaf| {
                if let Input::Contextual { expr, prepared } = leaf
                    && prepared.is_none()
                {
                    if super::has_callback_fold_result(expr) && inferred.needs_witness(pattern) {
                        folds.push((pattern, *expr, prepared));
                    } else {
                        self.infer_constructor_default(
                            pattern,
                            expr,
                            scope,
                            types,
                            inferred,
                            MAX_ELABORATION_DEPTH,
                        )?;
                    }
                }
                Ok(())
            })?;
            inferred.finish_argument();
            if !folds.is_empty() {
                fold_groups.push(folds);
            }
        }
        // Folds with the same formal type can supply complementary evidence.
        // Visit formal groups in argument order, using the map only for lookup.
        let mut peers = HashMap::<&Type, Vec<&Expr>>::new();
        for &(pattern, expr, _) in fold_groups.iter().flatten() {
            peers.entry(pattern).or_default().push(expr);
        }
        for folds in &fold_groups {
            for &(pattern, _, _) in folds {
                if inferred.needs_witness(pattern)
                    && let Some(exprs) = peers.remove(pattern)
                    && let Some(ty) = self.default_fold_result_type(&exprs)?
                {
                    inferred.infer(pattern, &ty, self.structs, self.resolver)?;
                }
            }
            inferred.finish_argument();
        }
        for folds in fold_groups {
            for (pattern, expr, prepared) in folds {
                if inferred.needs_witness(pattern) {
                    let value = self.expr(expr, None)?;
                    inferred.infer(pattern, &value.ty, self.structs, self.resolver)?;
                    *prepared = Some(value);
                }
            }
            inferred.finish_argument();
        }
        Ok(())
    }

    /// Follow the actual's nominal type through a prepared scope, branch, or
    /// update. Only an omitted default can supply a new value witness here.
    fn infer_constructor_default(
        &mut self,
        pattern: &Type,
        expr: &Expr,
        scope: ConstructorScope<'_>,
        types: &Bindings,
        inferred: &mut InferredBindings<'_>,
        remaining: usize,
    ) -> Result<(), String> {
        let Type::MixedApplied { name, args } = pattern else {
            return Ok(());
        };
        let depth = child_type_budget(remaining)?;
        match expr {
            Expr::Scope { result, .. } if !expr.needs_scope_preparation() => {
                return self
                    .infer_constructor_default(pattern, result, scope, types, inferred, depth);
            }
            Expr::If {
                then_value,
                else_value,
                ..
            } => {
                self.infer_constructor_default(pattern, then_value, scope, types, inferred, depth)?;
                return self
                    .infer_constructor_default(pattern, else_value, scope, types, inferred, depth);
            }
            Expr::Match { arms, .. } => {
                for arm in arms {
                    self.infer_constructor_default(
                        pattern, &arm.value, scope, types, inferred, depth,
                    )?;
                }
                return Ok(());
            }
            _ => { /* A constructor can supply its own specialization. */ }
        }
        let Some(literal) = expr.struct_literal().filter(|s| s.name == name) else {
            return Ok(());
        };
        if let Some(base) = literal.base {
            return self.infer_constructor_default(
                pattern,
                &base.value,
                scope,
                types,
                inferred,
                depth,
            );
        }
        let Some(template) = self.structs.template(name) else {
            return Ok(());
        };
        let count = literal.args.len();
        let needs_default = template.value_parametrics.iter().any(|param| {
            param.index >= count
                && param.default.is_some()
                && matches!(args.get(param.index), Some(StructArgument::Value(expr)) if inferred.missing(expr).is_some())
        });
        if !needs_default {
            return Ok(());
        }
        // The pattern's type arguments belong to the enclosing formal,
        // including its imports and previously inferred dimensions.
        let mut child_types = Bindings::new(&template.type_params);
        {
            let mut definition = BodyChecker::struct_type_scope(
                self.decls.module_dimensions(scope.owner),
                self.resolver,
                self.structs,
                self.function_registry.as_deref_mut(),
            );
            definition.in_struct_definition = definition.structs.template(scope.owner).is_some();
            let context_types = template
                .parametric_bindings()
                .zip(args)
                .skip(count)
                .filter_map(|(formal, arg)| {
                    if let (StructParametricRef::Type(name), StructArgument::Type(ty)) =
                        (formal, arg)
                        && !types.has_unbound_variable(ty)
                        && !inferred.needs_witness(ty)
                    {
                        Some((name, ty))
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>();
            definition.bind_constructor_input_types(scope, &context_types, inferred, types)?;
            for (name, ty) in context_types {
                let actual = definition.source_type(ty)?;
                child_types.match_input(
                    &Type::Named(name.to_owned()),
                    &actual,
                    definition.structs,
                )?;
            }
        }
        if count == 0
            && !template
                .type_params
                .iter()
                .any(|p| child_types.get(p).is_some())
        {
            // An earlier unconstrained probe already tried these fields.
            return Ok(());
        }
        // The final field check in the caller keeps its own statements
        // and assertion operands. Only the nominal type is a witness.
        let start = self.statements.len();
        let operands = self.assert_operands.take();
        let (result, captured) = self.capture_binding_types(|checker| {
            let prefix = checker.struct_prefix(name, literal.args)?;
            let source = StructApplication::Applied(name, &prefix);
            let row = struct_field_map(source, literal.fields)?;
            checker.infer_struct_rows(source, template, [&row], child_types)
        });
        self.assert_operands = operands;
        self.discard_temporary_statements(start);
        match result {
            Ok(rows) => {
                inferred.infer(pattern, &rows.ty, self.structs, self.resolver)?;
                // Keep only defaults that supplied a missing dimension. The
                // final context can override other arguments of this layout.
                for (index, mut witness) in rows.witnesses {
                    if let Some(StructArgument::Value(expr)) = args.get(index)
                        && let Some(slot) = inferred.missing(expr)
                        && let Some(used) = &captured
                    {
                        // A typed sibling may have supplied the layout
                        // without this attempt using its cached default.
                        witness.calls.retain(|&id| used.used_signature(id));
                        for &id in &witness.calls {
                            self.decls.record_signature_use(Some(id));
                        }
                        if let Some(outer) = &mut inferred.witness_calls {
                            outer
                                .entry(inferred.formals[slot].index)
                                .or_default()
                                .calls
                                .extend(witness.calls);
                        }
                    }
                }
                Ok(())
            }
            Err(StructLiteralError::Unbound(_)) => Ok(()),
            Err(error) => Err(error.into_message()),
        }
    }

    /// Resolve only the earlier inputs and omitted defaults needed by these
    /// type arguments. Other inputs may still depend on the witness this
    /// constructor is supplying.
    fn bind_constructor_input_types(
        &mut self,
        scope: ConstructorScope<'_>,
        context_types: &[(&str, &Type)],
        inferred: &InferredBindings<'_>,
        types: &Bindings,
    ) -> Result<(), String> {
        if context_types.is_empty() {
            return Ok(());
        }
        let block = self.decls.templates.get(scope.owner).map(|t| t.block);
        self.function_type_bindings = Some(if block.is_some() {
            Bindings::new(&[])
        } else {
            types.clone()
        });
        let Some((current, earlier)) = scope.params.split_last() else {
            for (formal, bound) in inferred.formals.iter().zip(&inferred.values) {
                if let Some(bound) = bound {
                    self.bind_parametric_value(&formal.name, bound);
                }
            }
            return Ok(());
        };
        let missing = inferred
            .formals
            .iter()
            .zip(&inferred.values)
            .filter(|(_, value)| value.is_none());
        let required = required_bindings(
            context_types
                .iter()
                .map(|(_, ty)| SourceNode::Annotation(ty)),
            missing
                .map(|(formal, _)| (formal.name.as_str(), &formal.ty, formal.default.as_ref()))
                .chain(
                    earlier
                        .iter()
                        .map(|param| (param.name.as_str(), &param.ty, None)),
                ),
        );
        let formals: Box<dyn Iterator<Item = CallParametricRef<'_>>> = if let Some(block) = block {
            Box::new(block.all_parametric_bindings())
        } else {
            Box::new(
                self.decls.function_templates[scope.owner]
                    .parametric_bindings()
                    .map(|formal| match formal {
                        FunctionParametricRef::Value(value) => CallParametricRef::Value(value),
                        FunctionParametricRef::Callback(callback) => {
                            CallParametricRef::Callback(callback)
                        }
                    }),
            )
        };
        self.probing_constructor_types = true;
        let mut values = inferred.values.iter();
        for formal in formals {
            let formal = match formal {
                CallParametricRef::Type(name, _) => {
                    self.function_type_bindings
                        .as_mut()
                        .expect("block declaration scope")
                        .introduce_from(name, types);
                    continue;
                }
                CallParametricRef::Callback(callback) => {
                    self.names.insert(callback.name.clone());
                    continue;
                }
                CallParametricRef::Value(formal) => formal,
            };
            self.names.insert(formal.name.clone());
            if let Some(bound) = values.next().expect("one slot per value formal") {
                self.bind_parametric_value(&formal.name, bound);
                continue;
            }
            if required.contains(formal.name.as_str())
                && let Some(ty) = self
                    .probe_constructor_binding(SourceNode::Annotation(&formal.ty), |checker| {
                        checker.value_binding_type(formal)
                    })?
            {
                if let Some(default) = &formal.default
                    && let Some(bound) = self
                        .probe_constructor_binding(SourceNode::Expression(default), |checker| {
                            checker.value_or_default(scope.owner, formal, ty.clone(), None)
                        })?
                {
                    self.bind_parametric_value(&formal.name, &bound);
                    continue;
                }
                self.values.insert(formal.name.clone(), ty);
            }
        }
        if let Some(block) = block {
            self.names
                .extend(block.clock.iter().chain(&block.reset).cloned());
        }
        for param in earlier {
            self.names.insert(param.name.clone());
            if required.contains(param.name.as_str()) {
                self.probe_constructor_binding(SourceNode::Annotation(&param.ty), |checker| {
                    checker.resolve_function_data_parameter(param)
                })?;
            }
        }
        self.names.insert(current.name.clone());
        Ok(())
    }

    /// Seed missing value parameters from dimensions in the expected result.
    fn function_value_witnesses<'f>(
        &mut self,
        f: &'f Function,
        non_type_count: usize,
        expected: Option<&Type>,
    ) -> Result<InferredBindings<'f>, String> {
        let mut inferred = InferredBindings::new(&f.value_parametrics, non_type_count);
        if let Some(result) = expected {
            inferred.infer(&f.result, result, self.structs, self.resolver)?;
            inferred.finish_argument();
        }
        Ok(inferred)
    }

    /// Infer type variables from explicit types, result context, data and
    /// callbacks before checking contextual arguments and the specialized body.
    fn instantiate_type_function(
        &mut self,
        f: &'m Function,
        actuals: &[Expr],
        positions: &[Option<usize>],
        args: Vec<DataArgument<'_>>,
        expected: Option<&Type>,
    ) -> Result<(Type, K), String> {
        let mut types = Bindings::new(&f.type_params);
        // Value indices count only values and callbacks. A non-type argument
        // skips each still-inferable type slot preceding it.
        let mut non_type_count = 0;
        for (formal, pos) in f.all_parametric_bindings().zip(positions) {
            if let CallParametricRef::Type(name, decl) = formal {
                let Some(i) = *pos else {
                    if decl.default.is_some() {
                        types.pending_defaults.insert(name.into());
                    }
                    continue;
                };
                let (ty, shape) = self.resolve_type_actual(name, &actuals[i])?;
                self.function_registry
                    .as_deref_mut()
                    .expect("module function registry")
                    .charge_bindings(shape.source_nodes + shape.name_bytes)?;
                types.match_input(&Type::Named(name.to_owned()), &ty, self.structs)?;
            } else if pos.is_some() {
                non_type_count += 1;
            }
        }
        let mut inferred = self.function_value_witnesses(f, non_type_count, expected)?;
        if let Some(result) = expected {
            types.infer_source_type(
                &f.result,
                result,
                self.structs,
                /* contextual_projection= */ false,
            )?;
        }
        let mut inputs = self.infer_function_inputs(f, args, &mut types, &mut inferred)?;
        self.infer_input_groups(&mut inputs, &f.params, &mut types, &format!("'{}'", f.name))?;
        // A concrete callback result can contextualize data literals. Defer
        // those minima until an earlier annotation actually needs one.
        let callback_types =
            types.referenced_parameters(f.callback_params.iter().map(|c| &c.result));
        let missing: Vec<_> = f
            .type_params
            .iter()
            .filter(|name| {
                types.get(name).is_none()
                    && !types.pending_defaults.contains(*name)
                    && callback_types.binary_search(name).is_err()
            })
            .cloned()
            .collect();
        self.infer_literal_argument_bindings(f, &missing, &mut inputs, &mut types)?;
        if callback_types
            .iter()
            .any(|name| types.get(name).is_none() && !types.pending_defaults.contains(name))
        {
            types.missing_type = Some(Rc::new(Cell::new(None)));
        }
        let (types, targets) =
            self.bind_function_formals(f, types, actuals, positions, &mut inputs, &mut inferred)?;
        self.infer_contextual_defaults(&mut inputs, &f.params, &f.name, &types, &mut inferred)?;
        let bound = self.specialized_signature(f, types, inferred.values)?;
        let checked = self.finish_function_inputs(f, inputs, &bound.interface.params)?;
        let result = bound.interface.result.clone();
        let name = self.intern_function(f, targets, Some(bound))?;
        Ok((
            result,
            K::Call {
                name,
                args: checked,
            },
        ))
    }

    /// A stored value or an aggregate literal has an independent type when
    /// no explicit argument, default, result, or typed sibling supplies one.
    fn infer_literal_argument_bindings(
        &mut self,
        f: &'m Function,
        missing: &[String],
        inputs: &mut [Input],
        types: &mut Bindings,
    ) -> Result<(), String> {
        if missing.is_empty() {
            return Ok(());
        }
        let mut witnesses = Bindings::new(missing);
        for (param, input) in f.params.iter().zip(inputs) {
            self.infer_literal_columns(
                &param.ty,
                input,
                &mut witnesses,
                Bindings::references_type_parameter,
            )?;
        }
        for name in missing {
            if witnesses.get(name).is_some() {
                types.introduce_from(name, &witnesses);
            }
        }
        Ok(())
    }

    /// Rows and arms visit the same formal node for a corresponding field.
    /// Separate tuple positions can have independent minima.
    pub(super) fn infer_literal_columns(
        &mut self,
        formal: &Type,
        input: &mut Input,
        witnesses: &mut Bindings,
        needs_witness: impl Fn(&Bindings, &Type) -> bool,
    ) -> Result<(), String> {
        let mut positions = BTreeMap::new();
        let mut columns = Vec::new();
        input.visit_leaves(formal, &mut |ty, leaf| {
            if needs_witness(witnesses, ty) {
                let index = positions.entry(std::ptr::from_ref(ty)).or_insert_with(|| {
                    columns.push((ty, Vec::new()));
                    columns.len() - 1
                });
                columns[*index].1.push(leaf);
            }
            Ok(())
        })?;
        for (ty, leaves) in columns {
            let aggregate_member = !std::ptr::eq(ty, formal);
            self.infer_literal_argument_type(ty, leaves, witnesses, aggregate_member)?;
        }
        Ok(())
    }

    /// Infer one formal position from its stored type or its common literal
    /// width across array rows and conditional arms.
    fn infer_literal_argument_type(
        &mut self,
        formal: &Type,
        inputs: Vec<&mut Input>,
        witnesses: &mut Bindings,
        aggregate_member: bool,
    ) -> Result<(), String> {
        let mut operands = Vec::with_capacity(inputs.len());
        let mut prepared_witness = false;
        for input in inputs {
            match input {
                Input::Checked { value, .. }
                | Input::Contextual {
                    prepared: Some(value),
                    ..
                } => {
                    witnesses.infer_source_type(formal, &value.ty, self.structs, false)?;
                    prepared_witness = true;
                }
                Input::Contextual { expr, prepared } => operands.push((*expr, prepared)),
                _ => unreachable!("aggregate and conditional inputs are visited by field"),
            }
        }
        if prepared_witness {
            return Ok(());
        }
        if let [(expr, _)] = operands.as_slice()
            && let Some((_, ty)) = self.reference_type(expr)
        {
            return witnesses.infer_source_type(formal, ty, self.structs, false);
        }
        let exprs: Vec<_> = operands.iter().map(|(expr, _)| *expr).collect();
        for expr in &exprs {
            // Once exact argument and callback evidence is exhausted, check
            // a fold normally so its iterable and aggregate seed can supply
            // their ordinary literal widths.
            if super::has_aggregate_literal(expr)
                || super::has_callback_fold_result(expr)
                || self.concrete_element_type(expr, WitnessWidths::None)?
                || aggregate_member && minimum_operand_type(expr, self.common_widths())?.is_some()
            {
                // Bare scalars need context. Within a constructor, sibling
                // evidence can bind the field without elaborating its values.
                if aggregate_member
                    && let CommonTypeHint::Inferred(ty) = self.common_hint(&exprs)?
                {
                    return witnesses.infer_source_type(formal, &ty, self.structs, false);
                }
                if let Some(values) =
                    self.infer_constructors(&exprs, /* infer_literal_widths= */ true)?
                {
                    witnesses.infer_source_type(formal, &values[0].ty, self.structs, false)?;
                    for ((_, prepared), value) in operands.into_iter().zip(values) {
                        *prepared = Some(value);
                    }
                }
                break;
            }
        }
        Ok(())
    }

    /// Evaluate a forward value after its lexical prerequisites have been
    /// bound. Its explicit operand is evaluated in caller scope.
    fn bind_forward_function_value(
        &mut self,
        f: &'m Function,
        slot: usize,
        references: &FunctionDefaultReferences<'m>,
        types: &Bindings,
        values: &mut FunctionDefaultValues<'_, '_>,
    ) -> Result<(), String> {
        let formal = &f.value_parametrics[slot];
        let actual = values.actuals[slot];
        let mut scope = references.scope(self, types, values.bindings);
        let ty = scope.evaluate(self, &f.name, |d| d.value_binding_type(formal))?;
        let bound = if let Some(actual) = actual {
            let value = self
                .parametric_value(actual, &ty)
                .map_err(|e| format!("parametric '{}': {e}", formal.name))?;
            BoundParametricValue { ty, value }
        } else {
            scope.evaluate(self, &f.name, |d| {
                d.value_or_default(&f.name, formal, ty, None)
            })?
        };
        values.bindings[slot] = Some(bound);
        Ok(())
    }

    /// Resolve an annotation's omitted type defaults and their dependencies
    /// before checking its explicit value or callback.
    fn bind_referenced_type_defaults(
        &mut self,
        f: &'m Function,
        defaults: &FunctionTypeDefaults<'m>,
        references: impl IntoIterator<Item = &'m str>,
        types: &mut Bindings,
        values: &mut FunctionDefaultValues<'_, '_>,
        environment: &mut usize,
    ) -> Result<(), String> {
        if types.pending_defaults.is_empty() {
            return Ok(());
        }
        for name in references {
            if types.pending_defaults.contains(name) {
                self.bind_function_type_default(
                    f,
                    name,
                    defaults,
                    types,
                    values,
                    Some(environment),
                )?;
            }
        }
        Ok(())
    }

    /// Bind missing type and value prerequisites in dependency order.
    fn bind_function_type_default(
        &mut self,
        f: &'m Function,
        name: &'m str,
        defaults: &FunctionTypeDefaults<'m>,
        types: &mut Bindings,
        values: &mut FunctionDefaultValues<'_, '_>,
        mut environment: Option<&mut usize>,
    ) -> Result<(), String> {
        let ordered = defaults.prerequisites(
            name,
            |name| types.pending_defaults.contains(name) && types.argument(name).is_none(),
            |slot| values.bindings[slot].is_none(),
            |slot| values.actuals[slot].is_some(),
        )?;
        for dep in ordered {
            match dep {
                FunctionDefaultDependency::Type(name) => self.check_function_type_default(
                    f,
                    name,
                    &defaults.defaults[name],
                    types,
                    values,
                    environment.as_deref_mut(),
                )?,
                FunctionDefaultDependency::Value(slot) => self.bind_forward_function_value(
                    f,
                    slot,
                    defaults.value_references(slot, values.actuals[slot].is_some()),
                    types,
                    values,
                )?,
            }
        }
        Ok(())
    }

    /// Check one default against the bindings captured at its declaration.
    fn check_function_type_default(
        &mut self,
        f: &'m Function,
        name: &'m str,
        default: &FunctionTypeDefault<'m>,
        types: &mut Bindings,
        values: &mut FunctionDefaultValues<'_, '_>,
        environment: Option<&mut usize>,
    ) -> Result<(), String> {
        let mut scope = default.references.scope(self, types, values.bindings);
        let (ty, shape) = scope
            .evaluate(self, &f.name, |d| {
                d.source_type_with_shape(default.annotation)
            })
            .map_err(|e| format!("default for type parameter '{name}': {e}"))?;
        self.function_registry
            .as_deref_mut()
            .expect("module function registry")
            .charge_bindings(shape.source_nodes + shape.name_bytes)?;
        if types.pending_defaults.remove(name) {
            types.match_input(&Type::Named(name.into()), &ty, self.structs)?;
            if let Some(environment) = environment {
                let binding = types.argument(name).expect("resolved type default").clone();
                *environment = self
                    .function_registry
                    .as_deref_mut()
                    .expect("module function registry")
                    .explicit_environment(
                        ExplicitEnvironment::Type(*environment, name, binding),
                        self.structs,
                    )?;
            }
        }
        Ok(())
    }

    /// Visit explicit formals in order. A callback's return can determine
    /// later callback inputs, constexpr annotations, and the function result.
    fn bind_function_formals(
        &mut self,
        f: &'m Function,
        types: Bindings,
        actuals: &[Expr],
        positions: &[Option<usize>],
        inputs: &mut [Input<'_>],
        inferred: &mut InferredBindings<'_>,
    ) -> Result<(Bindings, Vec<CallbackTarget<'m>>), String> {
        let defaults = self.decls.function_type_defaults.get(f.name.as_str());
        let explicit_left = inferred.explicit_count;
        if explicit_left == 0 && defaults.is_none() {
            return Ok((types, Vec::new()));
        }
        let value_actuals: Vec<_> = if defaults.is_some() {
            f.all_parametric_bindings()
                .zip(positions)
                .filter(|(formal, _)| matches!(formal, CallParametricRef::Value(_)))
                .map(|(_, pos)| pos.map(|i| &actuals[i]))
                .collect()
        } else {
            Vec::new()
        };
        let environment = self
            .function_registry
            .as_deref_mut()
            .expect("module function registry")
            .explicit_environment(
                ExplicitEnvironment::DataTypes(&f.name, types.partial_arguments()),
                self.structs,
            )?;
        let missing_type = types.missing_type.clone();
        let mut state = FunctionFormalBindings {
            scope: ExplicitScope {
                types: Some(types),
                ..Default::default()
            },
            environment,
            value_actuals,
            explicit_left,
            value_index: 0,
        };
        let mut targets = Vec::with_capacity(f.callback_params.len());
        for (formal, position) in f.all_parametric_bindings().zip(positions) {
            let actual = position.map(|i| &actuals[i]);
            state.explicit_left -=
                usize::from(position.is_some() && !matches!(formal, CallParametricRef::Type(..)));
            loop {
                if let Some(missing) = &missing_type {
                    missing.take();
                }
                let error = match self
                    .bind_function_formal(f, formal, actual, inputs, inferred, &mut state)
                {
                    Ok(target) => {
                        targets.extend(target);
                        break;
                    }
                    Err(error) => error,
                };
                let Some(name) = missing_type.as_ref().and_then(|missing| missing.take()) else {
                    return Err(error);
                };
                let types = state.scope.types.as_mut().expect("function type scope");
                // Inference probes can catch an unresolved annotation. Only
                // retry when this declaration actually failed on that lookup.
                if !error.ends_with(&format!("cannot infer type parameter '{name}'"))
                    || types.get(&name).is_some()
                    || types.pending_defaults.contains(&name)
                {
                    return Err(error);
                }
                self.infer_literal_argument_bindings(
                    f,
                    std::slice::from_ref(&name),
                    inputs,
                    types,
                )?;
                let Some(binding) = types.argument(&name) else {
                    return Err(error);
                };
                let name = f
                    .type_params
                    .iter()
                    .find(|formal| *formal == &name)
                    .expect("declared type parameter");
                state.environment = self
                    .function_registry
                    .as_deref_mut()
                    .expect("module function registry")
                    .explicit_environment(
                        ExplicitEnvironment::Type(state.environment, name, Rc::clone(binding)),
                        self.structs,
                    )?;
            }
            state.value_index += usize::from(matches!(formal, CallParametricRef::Value(_)));
        }
        let mut types = state.scope.types.expect("generic function bindings");
        types.missing_type = None;
        Ok((types, targets))
    }

    /// Evaluate one formal in declaration scope. On a missing type, completed
    /// forward bindings remain available while the caller supplies its witness.
    fn bind_function_formal(
        &mut self,
        f: &'m Function,
        formal: CallParametricRef<'m>,
        actual: Option<&Expr>,
        inputs: &mut [Input<'_>],
        inferred: &mut InferredBindings<'_>,
        state: &mut FunctionFormalBindings<'_>,
    ) -> Result<Option<CallbackTarget<'m>>, String> {
        let defaults = self.decls.function_type_defaults.get(f.name.as_str());
        match formal {
            CallParametricRef::Type(name, decl) => {
                if let Some(defaults) = defaults
                    && decl.default.is_some()
                {
                    let types = state.scope.types.as_mut().expect("function type scope");
                    // An earlier annotation may already have
                    // resolved an omitted default. Explicit
                    // overrides still check it.
                    if actual.is_some() || types.pending_defaults.contains(name) {
                        self.bind_function_type_default(
                            f,
                            name,
                            defaults,
                            types,
                            &mut FunctionDefaultValues {
                                bindings: &mut inferred.values,
                                actuals: &state.value_actuals,
                            },
                            (state.explicit_left > 0).then_some(&mut state.environment),
                        )?;
                    }
                }
            }
            CallParametricRef::Value(value) => {
                let index = state.value_index;
                if actual.is_none()
                    && !defaults.is_some_and(|d| d.required_values.contains(value.name.as_str()))
                {
                    return Ok(None);
                }
                if actual.is_none() && value.default.is_none() && inferred.values[index].is_none() {
                    self.infer_contextual_defaults(
                        inputs,
                        &f.params,
                        &f.name,
                        state.scope.types.as_ref().expect("function type scope"),
                        inferred,
                    )?;
                }
                if let Some(defaults) = defaults {
                    let refs = defaults.value_references(index, actual.is_some());
                    self.bind_referenced_type_defaults(
                        f,
                        defaults,
                        refs.types.iter().copied(),
                        state.scope.types.as_mut().expect("function type scope"),
                        &mut FunctionDefaultValues {
                            bindings: &mut inferred.values,
                            actuals: &state.value_actuals,
                        },
                        &mut state.environment,
                    )?;
                }
                let ty = state.scope.evaluate(self, &f.name, |d| {
                    if actual.is_some()
                        && let Some(ty) = d
                            .function_registry
                            .as_deref()
                            .expect("module function registry")
                            .explicit_value_type(state.environment)
                    {
                        return d.retain_value_binding_type(Cow::Borrowed(ty));
                    }
                    let ty = d.value_binding_type(value)?;
                    if actual.is_some() {
                        d.function_registry
                            .as_deref_mut()
                            .expect("module function registry")
                            .record_explicit_value_type(state.environment, &ty);
                    }
                    Ok(ty)
                })?;
                let bound = if let Some(actual) = actual {
                    if let Some(early) = inferred.values[index].take() {
                        // A forward type annotation already
                        // evaluated this actual.
                        early
                    } else {
                        let operand = self
                            .parametric_value(actual, &ty)
                            .map_err(|e| format!("parametric '{}': {e}", value.name))?;
                        BoundParametricValue { ty, value: operand }
                    }
                } else {
                    state.scope.evaluate(self, &f.name, |d| {
                        d.value_or_default(&f.name, value, ty, inferred.values[index].as_ref())
                    })?
                };
                if state.explicit_left > 0 {
                    state.environment = self
                        .function_registry
                        .as_deref_mut()
                        .expect("module function registry")
                        .explicit_environment(
                            ExplicitEnvironment::Value(state.environment, bound.clone()),
                            self.structs,
                        )?;
                }
                if state.explicit_left > 0 || defaults.is_some() {
                    state.scope.bind_value(self, &value.name, &bound);
                }
                inferred.values[index] = Some(bound);
            }
            CallParametricRef::Callback(callback) => {
                let actual = actual
                    .ok_or_else(|| format!("missing callable argument '{}'", callback.name))?;
                if let Some(defaults) = defaults {
                    // Direct type variables in the return pattern
                    // acquire their witnesses from the callback.
                    // Only its input types and result dimensions
                    // require a prior binding.
                    let mut references: Vec<_> =
                        callback.params.iter().map(SourceNode::Annotation).collect();
                    super::type_dependencies(
                        &callback.result,
                        |_, _| {},
                        |e| references.push(SourceNode::Expression(e)),
                    );
                    self.bind_referenced_type_defaults(
                        f,
                        defaults,
                        references
                            .into_iter()
                            .flat_map(SourceNode::free_lookup_names),
                        state.scope.types.as_mut().expect("function type scope"),
                        &mut FunctionDefaultValues {
                            bindings: &mut inferred.values,
                            actuals: &state.value_actuals,
                        },
                        &mut state.environment,
                    )?;
                }
                let name = callback_argument_name(actual)?;
                let source = self.callback_source(name, |head| self.has_local_name(head))?;
                let callback_environment = self
                    .function_registry
                    .as_deref_mut()
                    .expect("module function registry")
                    .explicit_environment(
                        ExplicitEnvironment::Callback(state.environment, source.clone()),
                        self.structs,
                    )?;
                let target = state
                    .scope
                    .evaluate(self, &f.name, |d| {
                        d.infer_callback_result(callback, &source, callback_environment)
                    })
                    .map_err(|e| {
                        format!(
                            "callable parameter '{}' of '{}': {e}",
                            callback.name, f.name
                        )
                    })?;
                state.environment = callback_environment;
                return Ok(Some(target));
            }
        }
        Ok(None)
    }

    /// A callback's concrete result binds variables in its return pattern
    /// after its input annotations resolve in the template's lexical scope.
    fn infer_callback_result(
        &mut self,
        callback: &CallbackParam,
        source: &CallbackSource<'m>,
        environment: usize,
    ) -> Result<CallbackTarget<'m>, String> {
        let bound = match self
            .function_registry
            .as_deref()
            .expect("module function registry")
            .inferred_callback(environment)
        {
            Some(bound) => {
                let registry = self
                    .function_registry
                    .as_deref_mut()
                    .expect("module function registry");
                self.function_type_bindings
                    .as_mut()
                    .expect("generic function bindings")
                    .merge_callback_results(&bound.results, |nodes| {
                        registry.charge_bindings(nodes)
                    })?;
                bound
            }
            None => {
                let call = self.check_dependent_callback_inputs(callback, source)?;
                let results = self.bind_callback_result_type(callback, &call.result)?;
                let bound = Rc::new(InferredCallback {
                    target: call.target,
                    results,
                });
                self.function_registry
                    .as_deref_mut()
                    .expect("module function registry")
                    .record_inferred_callback(environment, Rc::clone(&bound));
                bound
            }
        };
        self.names.insert(callback.name.clone());
        Ok(bound.target)
    }

    /// Bind a local template to its actuals and emit a call to its concrete
    /// symbol.
    fn instantiate_value_function(
        &mut self,
        f: &'m Function,
        actuals: &[Expr],
        positions: &[Option<usize>],
        args: Vec<DataArgument<'_>>,
        expected: Option<&Type>,
    ) -> Result<(Type, K), String> {
        if self.function_registry.is_none() {
            return Err(format!(
                "cannot specialize function '{}' in this type annotation",
                f.name
            ));
        }
        if args.len() != f.params.len() {
            return Err(format!(
                "'{}' expects {} arguments, got {}",
                f.name,
                f.params.len(),
                args.len()
            ));
        }
        if !f.type_params.is_empty() {
            return self.instantiate_type_function(f, actuals, positions, args, expected);
        }
        let mut inferred = self.function_value_witnesses(f, actuals.len(), expected)?;
        if !actuals.is_empty() {
            // Check explicit annotations before instantiating the callee.
            // Each formal hides module declarations starting at its own
            // annotation, before its value is available in this scope.
            let types = self.with_value_definition(&f.name, |definition| {
                let mut types = Vec::new();
                for formal in f.parametric_bindings().take(actuals.len()) {
                    match formal {
                        FunctionParametricRef::Value(value) => {
                            types.push(definition.value_binding_type(value)?);
                        }
                        FunctionParametricRef::Callback(callback) => {
                            definition.names.insert(callback.name.clone());
                        }
                    }
                }
                Ok(types)
            })?;
            for (i, (formal, ty)) in f.value_parametrics.iter().zip(types).enumerate() {
                let value = self
                    .parametric_value(&actuals[formal.index], &ty)
                    .map_err(|e| format!("parametric '{}': {e}", formal.name))?;
                inferred.values[i] = Some(BoundParametricValue { ty, value });
            }
        }
        let mut types = Bindings::new(&[]);
        let mut inputs = self.infer_function_inputs(f, args, &mut types, &mut inferred)?;
        self.infer_contextual_defaults(&mut inputs, &f.params, &f.name, &types, &mut inferred)?;
        let bound = self.specialized_signature(f, types, inferred.values)?;
        let interface = &bound.interface;
        let mut targets = Vec::new();
        for (i, formal) in f.parametric_bindings().enumerate() {
            if let FunctionParametricRef::Callback(_) = formal {
                let actual = actuals
                    .get(i)
                    .ok_or_else(|| format!("'{}' requires explicit callable arguments", f.name))?;
                let name = super::generic_blocks::callback_argument_name(actual)?;
                let source = self.callback_source(name, |head| self.has_local_name(head))?;
                let formal = &interface.callback_params[targets.len()];
                if self.replaying_body() {
                    self.charge_expansion("callback bindings", formal.binding_work)?;
                }
                let signature = &formal.signature;
                let (target, result) = self.callback_result(&signature.params, &source, None)?;
                if !compatible(&result, &signature.result) {
                    return Err(format!(
                        "callback '{name}' returns {result}, expected {}",
                        signature.result
                    ));
                }
                targets.push(target);
            }
        }
        let checked = self.finish_function_inputs(f, inputs, &interface.params)?;
        let result = interface.result.clone();
        let name = self.intern_function(f, targets, Some(bound))?;
        Ok((
            result,
            K::Call {
                name,
                args: checked,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Bindings, BodyChecker, BodyKind, Declarations, InferredBindings, StructTable, Type,
    };
    use crate::ast::Expr;
    use crate::check::{FunctionSpecializations, ImportResolver, MAX_TYPE_SIZE};
    use crate::typed::CheckedConstant;
    use crate::{ImportOptions, check_module, parse_module};
    use xlsynth_pir::IrValue;

    #[test]
    fn explicit_phantom_types_charge_their_nominal_name_before_specialization() -> Result<(), String>
    {
        let module = parse_module(
            "struct VeryLongNominalType { x: u8 } fn size<T>() -> u32 { bit_count<T>() }",
        )?;
        let f = &module.functions[0];
        let mut structs = StructTable::default();
        structs.definitions.push(module.structs[0].clone());
        structs.index(0)?;
        let mut decls = Declarations::default();
        decls.add_value_template(f, &structs)?;
        let mut resolver = ImportResolver::new(&[], &ImportOptions::default())?;
        let mut registry = FunctionSpecializations::new(Default::default());
        let name = &module.structs[0].name;
        registry.expansion_budget.elaboration = MAX_TYPE_SIZE - name.len();
        let actual = Expr::TypeArgument(Type::Named(name.clone()));
        let mut checker = BodyChecker::new(&decls, &mut resolver, &mut structs, BodyKind::Function);
        checker.function_registry = Some(&mut registry);
        let error = checker
            .value_function_call(f, &[actual], &[Some(0)], &[], None)
            .err();
        assert_eq!(
            error,
            Some(format!(
                "parametric bindings exceed the function specialization expansion limit of {MAX_TYPE_SIZE}"
            ))
        );
        assert_eq!(registry.expansion_budget.elaboration, MAX_TYPE_SIZE + 1);
        Ok(())
    }

    #[test]
    fn repeated_type_formals_stop_signature_construction_at_the_expansion_limit()
    -> Result<(), String> {
        let module = parse_module("fn repeat<T>(a:T,b:T)->T { a }")?;
        let f = &module.functions[0];
        let mut structs = StructTable::default();
        let mut decls = Declarations::default();
        decls.add_value_template(f, &structs)?;
        let mut types = Bindings::new(&f.type_params);
        let tuple = Type::Tuple(vec![Type::Bool, Type::Bool]);
        types.match_input(&f.params[0].ty, &tuple, &structs)?;
        let mut resolver = ImportResolver::new(&[], &ImportOptions::default())?;
        let mut registry = FunctionSpecializations::new(Default::default());
        // The first tuple fits. Resolving the second must stop construction.
        registry.expansion_budget.elaboration = MAX_TYPE_SIZE - 3;
        let mut checker = BodyChecker::new(&decls, &mut resolver, &mut structs, BodyKind::Function);
        checker.function_registry = Some(&mut registry);
        checker.function_type_bindings = Some(types);
        let error = checker.bound_value_signature(f, &[]).err();
        assert_eq!(
            error,
            Some(format!(
                "parametric bindings exceed the function specialization expansion limit of {MAX_TYPE_SIZE}"
            ))
        );
        Ok(())
    }

    #[test]
    fn inferred_aggregate_function_bindings_charge_nested_nominal_names() -> Result<(), String> {
        let module = parse_module("fn configured<T, V: T = {ARG}>(x: T) -> bool { true }")?;
        let f = &module.functions[0];
        let name = "PacketTag";
        let ty = Type::array(
            Type::Enum {
                name: name.into(),
                signed: false,
                width: 1,
            },
            1,
        );
        let value = IrValue::make_array(&[IrValue::bool(false)]).map_err(|e| e.to_string())?;
        let mut structs = StructTable::default();
        let mut types = Bindings::new(&f.type_params);
        types.match_input(&f.params[0].ty, &ty, &structs)?;
        let mut decls = Declarations::default();
        decls.add_value_template(f, &structs)?;
        decls.constants.insert(
            "ARG",
            CheckedConstant {
                name: "ARG".into(),
                public: false,
                ty,
                value,
            },
        );
        let mut resolver = ImportResolver::new(&[], &ImportOptions::default())?;
        let mut registry = FunctionSpecializations::new(Default::default());
        let mut checker = BodyChecker::new(&decls, &mut resolver, &mut structs, BodyKind::Function);
        checker.function_registry = Some(&mut registry);
        let actuals = [Expr::Name("ARG".into())];
        for call in 1..=2 {
            let mut inferred = InferredBindings::new(&f.value_parametrics, actuals.len());
            checker.bind_function_formals(
                f,
                types.clone(),
                &actuals,
                &[None, Some(0)],
                &mut [],
                &mut inferred,
            )?;
            // Both inserting and reading the cached array type copy its element
            // name.
            assert_eq!(
                checker
                    .function_registry
                    .as_ref()
                    .unwrap()
                    .reference_copy_work
                    .get(),
                call * (1 + name.len())
            );
        }

        let defaulted = checker.specialized_signature(f, types, vec![None])?;
        checker.intern_function(f, Vec::new(), Some(defaulted.clone()))?;
        // A cache hit needs two source type nodes, one slot, and two IR value
        // nodes. The defaulted value's nominal element name also belongs to the
        // key.
        checker
            .function_registry
            .as_mut()
            .unwrap()
            .expansion_budget
            .elaboration = MAX_TYPE_SIZE - 5;
        assert_eq!(
            checker.intern_function(f, Vec::new(), Some(defaulted)),
            Err(format!(
                "parametric bindings exceed the function specialization expansion limit of {MAX_TYPE_SIZE}"
            ))
        );
        Ok(())
    }

    #[test]
    fn callback_results_type_later_explicit_values_and_callbacks() -> Result<(), String> {
        let source = r#"
fn widen(x:u8)->u16 { x as u16 }
fn add(a:u16,b:u16)->u16 { a+b }
fn apply<T,R,F:fn(T)->R,V:R,G:fn(R,R)->R>(x:T)->R { G(F(x),V) }
const ANSWER = apply<widen,37,add>(u8:5);
"#;
        let checked = check_module(&parse_module(source)?)?;
        assert_eq!(
            checked.constants()[0].value,
            IrValue::make_ubits(16, 42).map_err(|e| e.to_string())?
        );
        Ok(())
    }

    #[test]
    fn nested_array_literal_supplies_a_length_while_its_element_type_awaits_context()
    -> Result<(), String> {
        let source = r#"
struct S<T, N:u32> { values:T[N] }
struct Outer<N:u32,T> { item:S<T,N> }
fn first<T,N:u32>(outer:Outer<N,T>, other:T)->T { outer.item.values[u32:0] }
fn sample(x:u8)->u8 { first(Outer { item:S { values:[1] } }, x) }
const RESULT = sample(u8:42);
"#;
        let checked = check_module(&parse_module(source)?)?;
        assert_eq!(
            checked.constants()[0].value,
            IrValue::make_ubits(8, 1).map_err(|e| e.to_string())?
        );
        Ok(())
    }

    #[test]
    fn partial_struct_prefix_supplies_values_before_a_sibling_binds_the_type() -> Result<(), String>
    {
        let source = r#"
struct S<N:u32,T> { xs:T[N] }
struct W<N:u32,T> { item:S<N,T>, anchor:T }
struct Tag<U,N:U,T> { x:T }
fn read<N:u32,T>(s:S<N,T>, anchor:T)->T { s.xs[u32:1] }
fn tag_value<V:u8,T>(s:Tag<u8,V,T>, anchor:T)->u8 { V }
fn sample(t:u8)->(u8,u8,u8,u8) {
    const NUM = u32:2;
    let from_prefix = read(S<NUM>{xs:[1,2]}, t);
    let from_base = read(S{..S<2>{xs:[3,4]}}, t);
    let outer = W{item:S<2>{xs:[5,6]}, anchor:t};
    let phantom = tag_value(Tag<u8,7>{x:1}, t);
    (from_prefix, from_base, outer.item.xs[u32:1], phantom)
}
const RESULT = sample(u8:0);
"#;
        let checked = check_module(&parse_module(source)?)?;
        assert_eq!(
            checked.constants()[0].value,
            IrValue::parse_typed("(bits[8]:2, bits[8]:4, bits[8]:6, bits[8]:7)")
                .map_err(|e| e.to_string())?
        );
        Ok(())
    }

    #[test]
    fn contextual_constructor_evaluates_a_default_after_other_types_bind() -> Result<(), String> {
        let source = r#"
struct S<T, N:u32={bit_count<T>()}> { x:T }
struct W<T, N:u32> { inner:S<T,N>, witness:T }
fn read<T, N:u32>(p:S<T,N>, y:T)->u32 { N }
fn read_reversed<T, N:u32>(y:T, p:S<T,N>)->u32 { N }
fn read_fixed<N:u32>(p:S<u8,N>)->u32 { N }
fn outer<T, N:u32>(p:W<T,N>)->u32 { N }
fn sample(y:u8)->(u32,u32,u32,u32) {
    let a = read(S{x:1}, y);
    let b = read_reversed(y, S{..S{x:1}});
    let c = outer(W{inner:S{x:1}, witness:y});
    let d = read_fixed(S{x:1});
    (a,b,c,d)
}
const RESULT = sample(u8:42);
"#;
        let checked = check_module(&parse_module(source)?)?;
        assert_eq!(
            checked.constants()[0].value,
            IrValue::parse_typed("(bits[32]:8, bits[32]:8, bits[32]:8, bits[32]:8)")
                .map_err(|e| e.to_string())?
        );
        Ok(())
    }

    #[test]
    fn a_constructor_witness_can_precede_bindings_in_an_untaken_dimension_arm() -> Result<(), String>
    {
        let source = r#"
const A = u32:12;
const pending = u32:19;
struct S<T, W:u32={bit_count<T>()}> { item:T }
fn defaulted<M:u32, A:u32={M}>(y:S<uN[if true { u32:5 } else { A }], M>) -> u32 { A }
fn runtime<M:u32>(pending:uN[M], y:S<uN[if false { pending as u32 } else { u32:7 }], M>) -> u32 { M }
fn nested<M:u32, N:u32={u32:3}, D:u32={if true { N+u32:1 } else { M }}>(
    pending:uN[M],
    y:S<uN[(if D == u32:4 { D } else { let x = pending as u32; x }) + u32:1], M>
) -> u32 { M }
const RESULT = (defaulted(S{item:1}), runtime(1, S{item:1}), nested(1, S{item:1}));
"#;
        let checked = check_module(&parse_module(source)?)?;
        assert_eq!(
            checked.constants().last().unwrap().value,
            IrValue::parse_typed("(bits[32]:5, bits[32]:7, bits[32]:5)")
                .map_err(|e| e.to_string())?
        );
        for (invalid, expected_error) in [
            (
                source.replace("if true { u32:5 }", "if false { u32:5 }"),
                "compile-time constant",
            ),
            (
                source.replace("if false { pending as u32 }", "if true { pending as u32 }"),
                "unknown value 'pending'",
            ),
            (
                source.replace(
                    "if false { pending as u32 }",
                    "if false { pending as bool }",
                ),
                "expected u32, got bool",
            ),
        ] {
            let error = check_module(&parse_module(&invalid)?).unwrap_err();
            assert!(error.contains(expected_error), "{error}");
        }
        Ok(())
    }

    #[test]
    fn constructor_witness_folds_only_required_predicates() -> Result<(), String> {
        let source = r#"
enum E:u2 { Z = u2:0 }
struct S<T, W:u32={bit_count<T>()}> { item:T }
fn read<M:u32>(y:S<uN[if true { u32:5 } else {
    if (u2:3 as E) == E::Z { u32:1 } else { u32:2 }
}], M>) -> u32 { M }
fn sibling<M:u32, D:u32={M}>(y:S<uN[(if true { 5 } else {
    if (u2:3 as E) == E::Z { D } else { u32:2 }
}) as u32], M>) -> u32 { M }
const RESULT = (read(S{item:1}), sibling(S{item:1}));
"#;
        let checked = check_module(&parse_module(source)?)?;
        assert_eq!(
            checked.constants()[0].value,
            IrValue::parse_typed("(bits[32]:5, bits[32]:5)").map_err(|e| e.to_string())?
        );
        let required = source.replace("if true { u32:5 }", "if false { u32:5 }");
        let error = check_module(&parse_module(&required)?).unwrap_err();
        assert!(error.contains("constant cast to enum 'E'"), "{error}");
        Ok(())
    }

    #[test]
    fn a_constructor_dimension_cast_preserves_its_branch_operand_width() -> Result<(), String> {
        let source = r#"
const D = u5:0;
struct S<T, W:u32={bit_count<T>()}> { item:T }
fn typed<M:u32, D:uN[M]={0}>(y:S<uN[(if true { u5:5 } else { D }) as u32], M>) -> u32 { M }
fn implicit<M:u32, D:u3={M as u3}>(y:S<uN[(!(if true { 0 } else { D })) as u32], M>) -> u32 { M }
fn scoped<M:u32, D:u3={M as u3}>(y:S<uN[(!(if false { D } else { let D = u2:3; let x = 0; x })) as u32], M>) -> u32 { M }
const K = u32:7;
fn scoped_cast<M:u32>(pending:uN[M], y:S<uN[(!(if false { pending as uN[K] } else { let K = u32:3; 0 })) as u32], M>) -> u32 { M }
const R = (typed(S{item:1}), implicit(S{item:1}), scoped(S{item:1}), scoped_cast(1,S{item:1}));
"#;
        let checked = check_module(&parse_module(source)?)?;
        assert_eq!(
            checked.constants().last().unwrap().value,
            IrValue::parse_typed("(bits[32]:5, bits[32]:7, bits[32]:7, bits[32]:127)")
                .map_err(|e| e.to_string())?
        );
        Ok(())
    }

    #[test]
    fn a_constructor_dimension_uses_the_known_type_of_either_conditional_arm() -> Result<(), String>
    {
        let source = r#"
const SEVEN = u32:7;
struct S<T,W:u32={bit_count<T>()}> { item:T }
fn seven() -> u32 { SEVEN }
fn read<M:u32>(pending:uN[M], y:S<uN[(if false { pending as u32 } else { SELECTED }) as u32], M>) -> u32 { M }
const R = read(1, S{item:1});
"#;
        // With no cast on the skipped operand, only the selected arm can
        // establish its type. Its value of seven specializes pending to u7.
        let bare_operand = source
            .replace("u32:7", "u7:7")
            .replace("seven() -> u32", "seven() -> u7")
            .replace("pending as u32", "pending");
        for (program, arm) in [
            (source, "SEVEN"),
            (source, "7"),
            (bare_operand.as_str(), "SEVEN"),
            (bare_operand.as_str(), "let n:u7 = 7; n"),
            (bare_operand.as_str(), "seven()"),
            (bare_operand.as_str(), "SEVEN + 0"),
        ] {
            let source = program.replace("SELECTED", arm);
            let checked = check_module(&parse_module(&source)?)?;
            assert_eq!(
                checked.constants().last().unwrap().value,
                IrValue::make_ubits(32, 7).map_err(|e| e.to_string())?,
                "{arm}"
            );
        }

        for (invalid, expected_error) in [
            (
                source
                    .replace("SELECTED", "SEVEN")
                    .replace("if false", "if true"),
                "unknown value 'pending'",
            ),
            (
                source
                    .replace("SELECTED", "7")
                    .replace("pending as u32", "pending"),
                "unknown value 'pending'",
            ),
            (
                source
                    .replace("pending:uN[M]", "runtime:u32, pending:uN[M]")
                    .replace("SELECTED", "runtime")
                    .replace("read(1,", "read(u32:7, 1,"),
                "compile-time constant",
            ),
            (
                source
                    .replace("SELECTED", "SEVEN")
                    .replace("pending as u32", "pending as u16"),
                "expected u16, got u32",
            ),
        ] {
            let error = check_module(&parse_module(&invalid)?).unwrap_err();
            assert!(error.contains(expected_error), "{error}");
        }
        Ok(())
    }

    #[test]
    fn a_skipped_scope_cast_can_type_an_implicit_constructor_dimension() -> Result<(), String> {
        let source = r#"
struct S<T, W:u32={bit_count<T>()}> { item:T }
fn f<M:u32>(pending:uN[M], y:S<uN[(if true { 5 } else { let t = pending; t as u32 }) as u32], M>) -> u32 { M }
const R = f(1, S{item:1});
"#;
        let checked = check_module(&parse_module(source)?)?;
        assert_eq!(
            checked.constants()[0].value,
            IrValue::make_ubits(32, 5).map_err(|e| e.to_string())?
        );
        // Reading the skipped scope's local K as the module constant would
        // hide a data-dependent cast width.
        let runtime_width = format!("const K = u32:32; {source}")
            .replace("fn f", "#[allow(local_let_as_const)] fn f")
            .replace(
                "let t = pending; t as u32",
                "let K = pending as u32; pending as uN[K]",
            );
        let error = check_module(&parse_module(&runtime_width)?).unwrap_err();
        assert!(error.contains("unknown value 'pending'"), "{error}");
        Ok(())
    }

    #[test]
    fn constructor_default_inference_uses_the_earlier_function_parameters() -> Result<(), String> {
        let source = r#"
struct S<T, M:u32={bit_count<T>()}> { item:T }
fn width<N:u32={u32:4}, M:u32>(
    pending:uN[M],
    previous:u32,
    x:uN[if N == u32:4 { u32:32 } else { previous }],
    y:S<uN[if N == u32:4 { u32:5 } else { x }], M>
) -> u32 { M }
const RESULT = width(1, u32:9, u32:7, S{item:1});
"#;
        let checked = check_module(&parse_module(source)?)?;
        assert_eq!(
            checked.constants()[0].value,
            IrValue::make_ubits(32, 5).map_err(|e| e.to_string())?
        );
        Ok(())
    }

    #[test]
    fn a_generic_block_type_can_supply_only_a_struct_value_argument() -> Result<(), String> {
        let source = r#"
struct Tag<U, N:u32> { data:U }
fn wrap(x:u8)->Tag<u8,8> { Tag { data:x } }
#[allow(combinational_block)]
block unpack<T>(clk, x:T, tag:Tag<u8,{bit_count<T>()}>)->u8 { tag.data }
#[allow(combinational_block)]
block call<T, U, F:fn(u8)->Tag<U,{bit_count<T>()}>>(clk, x:T, arg:u8)->U { F(arg).data }
pub block sample(clk, x:u8, y:u16)->(u8,u8) {
    let a = unpack(x,wrap(x));
    let b = call<wrap>(x,x);
    (a,b)
}
"#;
        check_module(&parse_module(source)?)?;
        // Reuse the callback with the same data signature. The distinct T
        // changes the required phantom argument and therefore the cache key.
        let mismatch = source.replace("(a,b)", "let c = call<wrap>(y,x); (a,c)");
        let error = check_module(&parse_module(&mismatch)?).unwrap_err();
        assert!(
            error.contains("returns Tag<u8, 8>, expected Tag<u8, 16>"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn mixed_constructor_siblings_share_the_typed_field() -> Result<(), String> {
        let source = r#"
struct S<T,N:u32> { values:T[N] }
fn sample(x:u8) -> (u8,u8) {
    let branch = if x == u8:1 { S { values:[x] } } else { S { values:[255] } };
    let array = [S { values:[x] }, S { values:[255] }];
    (branch.values[u32:0], array[u32:1].values[u32:0])
}
const RESULT = sample(u8:42);
"#;
        let checked = check_module(&parse_module(source)?)?;
        assert_eq!(
            checked.constants()[0].value,
            IrValue::parse_typed("(bits[8]:255, bits[8]:255)").map_err(|e| e.to_string())?
        );
        Ok(())
    }

    #[test]
    fn callback_result_infers_a_mixed_struct_type_and_checks_its_phantom_value()
    -> Result<(), String> {
        let declarations = r#"
struct Tag<T, N:u32> { data:T }
fn wrap(x:u8)->Tag<u8,3> { Tag { data:x } }
"#;
        for caller in [
            r#"
fn apply<T, F:fn(u8)->Tag<T,3>>(x:u8)->T { F(x).data }
const RESULT = apply<wrap>(u8:42);
"#,
            r#"
#[allow(combinational_block)]
block apply<T, F:fn(u8)->Tag<T,3>>(clk, x:u8)->T { F(x).data }
pub block sample(clk, x:u8)->u8 { let result = apply<wrap>(x); result }
"#,
        ] {
            let source = format!("{declarations}{caller}");
            check_module(&parse_module(&source)?)?;
            let mismatch = source.replace("Tag<T,3>", "Tag<T,4>");
            let error = check_module(&parse_module(&mismatch)?).unwrap_err();
            assert!(
                error.contains("returns Tag<u8, 3>, expected Tag<u8, 4>"),
                "{error}"
            );
        }
        Ok(())
    }

    #[test]
    fn aggregate_arguments_share_complementary_type_witnesses() -> Result<(), String> {
        let source = r#"
fn pick<T>(a:T,b:T)->T { a }
const ANSWER = pick((u4:1,2), (3,u8:4));
"#;
        let checked = check_module(&parse_module(source)?)?;
        assert_eq!(
            checked.constants()[0].value,
            IrValue::parse_typed("(bits[4]:1,bits[8]:2)").map_err(|e| e.to_string())?
        );
        Ok(())
    }

    #[test]
    fn generic_functions_preserve_contextual_aggregate_signedness() -> Result<(), String> {
        let source = r#"
fn width<T,N:u32>(t:T,x:sN[N][1])->u32 { N }
fn fixed<T>(t:T,x:(s4,s4))->u32 { u32:4 }
fn mixed<T,N:u32>(x:(T,sN[N][1]))->u32 { N }
fn test()->(u32,u32,u32,u32,u32) {
    let a = [0xf];
    let t = (0xf,0xf);
    let m = (u8:0,[0xf]);
    (width<4>(u8:0,a), fixed(u8:0,t), mixed(m),
     width(u8:0,if true { a } else { a }),
     mixed(match false { true => m, _ => m }))
}
const ANSWER = test();
"#;
        let checked = check_module(&parse_module(source)?)?;
        assert_eq!(
            checked.constants()[0].value,
            IrValue::parse_typed("(bits[32]:4,bits[32]:4,bits[32]:4,bits[32]:4,bits[32]:4)")
                .map_err(|e| e.to_string())?
        );
        Ok(())
    }

    #[test]
    fn generic_function_dimensions_use_each_arguments_original_witness() -> Result<(), String> {
        let source = r#"
fn leading<T,N:u32>(t:T,x:uN[N],xs:uN[N][1])->u32 { N }
fn trailing<T,N:u32>(t:T,xs:uN[N][1],x:uN[N])->u32 { N }
fn nested<T,N:u32>(p:(T,uN[N]),x:uN[N])->u32 { N }
fn tuple_width<T,N:u32>(p:(T,uN[N]))->u32 { N }
"#;
        let accepted =
            format!("{source} const WIDTH = (leading(u8:0,u8:3,[1]),tuple_width((u8:0,1)));");
        assert_eq!(
            check_module(&parse_module(&accepted)?)?.constants()[0].value,
            IrValue::parse_typed("(bits[32]:8,bits[32]:1)").map_err(|e| e.to_string())?
        );
        for call in ["trailing(u8:0,[1],u8:3)", "nested((u8:0,1),u8:3)"] {
            let rejected = format!("{source} const WIDTH = {call};");
            let err = check_module(&parse_module(&rejected)?).unwrap_err();
            assert!(err.contains("expected u1, got u8"), "{call}: {err}");
        }
        Ok(())
    }

    #[test]
    fn inferred_value_parametric_uses_the_concrete_aggregate_type() -> Result<(), String> {
        let source = r#"
fn configured<T, V: T = {zero!<T>()}>(x: T) -> T { V }
fn relay<T, V: T>(x: T) -> T { configured<V>(x) }
const ANSWER = (
    configured<{[7, 13]}>([u8:1, u8:2]),
    relay<{([s4:-1], true)}>(([s4:2], false)),
    configured(([s4:2], true))
);
"#;
        let checked = check_module(&parse_module(source)?)?;
        assert_eq!(
            checked.constants()[0].value,
            IrValue::parse_typed(
                "([bits[8]:7, bits[8]:13], ([bits[4]:15], bits[1]:1), ([bits[4]:0], bits[1]:0))"
            )
            .map_err(|e| e.to_string())?
        );
        Ok(())
    }

    #[test]
    fn inferred_aggregate_members_preserve_nominal_types_and_require_constants()
    -> Result<(), String> {
        let source = r#"
struct Tag { value: u8 }
struct Other { value: u8 }
type Payload = (Tag, bool);
fn configured<T, INIT: T>(x: T) -> T { INIT }
fn sample(x: Payload, valid: bool) -> Payload { configured<{(Tag { value: 1 }, true)}>(x) }
"#;
        check_module(&parse_module(source)?)?;
        for (actual, diagnostic) in [
            ("(Other { value: 1 }, true)", "expected Tag, got Other"),
            ("(Tag { value: 1 }, valid)", "compile-time constant"),
        ] {
            let invalid = source.replace("(Tag { value: 1 }, true)", actual);
            let error = check_module(&parse_module(&invalid)?).unwrap_err();
            assert!(error.contains(diagnostic), "{error}");
        }
        Ok(())
    }

    #[test]
    fn mixed_formals_resolve_callback_types_in_declaration_order() -> Result<(), String> {
        let source = r#"
const N = u32:8;
fn step(x:u8)->u8{x}
fn f<F:fn(uN[N])->uN[N],N:u32>(x:u8)->u8{F(x)}
fn sample(x:u8)->u8{f<step,3>(x)}
"#;
        check_module(&parse_module(source)?)?;
        Ok(())
    }

    #[test]
    fn a_callable_formal_hides_globals_in_defaults_and_dimensions() -> Result<(), String> {
        let definitions = "fn F(x:u32)->u32{x+u32:100} fn step(x:u32)->u32{x+u32:1}";
        for (signature, call) in [
            (
                "fn f<F:fn(u32)->u32,N:u32={F(u32:1)}>()->u32{N}",
                "f<step>()",
            ),
            (
                "fn f<F:fn(u32)->u32,N:u32={F(u32:1)}>()->u32{N}",
                "f<step,2>()",
            ),
            (
                "fn f<F:fn(u32)->u32,N:u32>(x:uN[F(N)])->u32{x as u32}",
                "f<step,1>(uN[101]:1)",
            ),
            (
                "fn f<F:fn(u32)->u32,N:uN[F(u32:1)]>()->u32{N as u32}",
                "f<step,uN[101]:1>()",
            ),
        ] {
            let source = format!("{definitions}\n{signature}\nfn sample()->u32{{{call}}}");
            let error = check_module(&parse_module(&source)?).unwrap_err();
            assert!(error.contains("'F' names a local value"), "{error}");
        }
        Ok(())
    }
}
