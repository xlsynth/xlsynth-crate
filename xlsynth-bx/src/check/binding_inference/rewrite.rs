// SPDX-License-Identifier: Apache-2.0

//! Identify source bindings that need inference, then apply solved types to a
//! checker-owned copy without changing the source module.

use std::collections::{BTreeMap, HashSet};

use super::Refinements;
use crate::ast::{
    BindingPattern, ConstDef, Expr, ForIterable, ForSyntax, LetBinding, NodeLocation,
    ScopeStatement, ScopedSourceNodes, SourceNode, Stmt, StructArgument, StructSplat, Type,
    WidthSliceType,
};
use crate::parser::MAX_SYNTAX_DEPTH;

/// Additional work needed by a body with refinable initializers.
pub(super) struct InferenceNeeds {
    pub(super) uses_scalar_context: bool,
    pub(super) open_constants: BTreeMap<*const Expr, NodeLocation>,
}

/// Find open constant types and refinable let initializers. Check the
/// caller-supplied AST depth before recursive cloning.
pub(super) fn needs_binding_inference(
    statements: &[Stmt],
    result: &Expr,
    mut needs_let_inference: impl FnMut(&Expr) -> bool,
) -> Result<Option<InferenceNeeds>, String> {
    let mut pending: Vec<_> = statements
        .iter()
        .map(SourceNode::Statement)
        .chain([SourceNode::Expression(result)])
        .map(|node| (node, [0usize; 3], false))
        .collect();
    let mut initializers = HashSet::new();
    let mut open_constants = BTreeMap::new();
    let mut written = BTreeMap::new();
    let mut children = Vec::new();
    let mut found = false;
    let mut uses_scalar_context = false;
    let mut excessive_depth = false;
    while let Some((node, mut depths, mut in_initializer)) = pending.pop() {
        match node {
            SourceNode::Statement(stmt) => {
                depths[0] += 1;
                match stmt {
                    Stmt::Let {
                        name,
                        ty: None,
                        value,
                        ..
                    } if !name.is_wildcard() => {
                        initializers.insert(std::ptr::from_ref(value));
                    }
                    Stmt::LetPattern(binding) => {
                        index_binding(binding, &mut initializers, &mut excessive_depth)
                    }
                    _ => { /* Other statements introduce no inferred local type. */ }
                }
            }
            SourceNode::Expression(expr) => {
                depths[1] += 1;
                let is_initializer = initializers.remove(&std::ptr::from_ref(expr));
                // Array and range elements can acquire a type from their
                // consumer without an intervening let.
                in_initializer |= is_initializer
                    || matches!(
                        expr,
                        Expr::Range { .. } | Expr::Index { .. } | Expr::Field { .. }
                    )
                    || super::array_transform(expr);
                found |= in_initializer && needs_let_inference(expr);
                uses_scalar_context |= matches!(
                    expr,
                    Expr::ConstIf { .. }
                        | Expr::ConstMatch { .. }
                        | Expr::ParametricCall { .. }
                        | Expr::ParametricStruct { .. }
                        | Expr::MixedAppliedStruct { .. }
                        | Expr::Range { .. }
                        | Expr::UnrollFor(_)
                        | Expr::UnrollMap(_)
                        | Expr::StaticSlice { .. }
                        | Expr::WidthSlice { .. }
                );
                match expr {
                    Expr::Scope { statements, .. } => {
                        for statement in statements {
                            if let ScopeStatement::Const(decl) = statement {
                                if let Some(ty) = &decl.ty {
                                    written.insert(std::ptr::from_ref(ty), decl);
                                } else {
                                    found = true;
                                }
                            } else if let ScopeStatement::Let(binding) = statement {
                                index_binding(binding, &mut initializers, &mut excessive_depth);
                            }
                        }
                    }
                    Expr::UnrollFor(fold) => {
                        inspect_pattern(&fold.element, &mut excessive_depth);
                        inspect_pattern(&fold.accumulator, &mut excessive_depth);
                    }
                    Expr::For(fold) => {
                        inspect_pattern(&fold.element, &mut excessive_depth);
                        inspect_pattern(&fold.accumulator, &mut excessive_depth);
                    }
                    Expr::UnrollMap(map) => {
                        inspect_pattern(&map.element, &mut excessive_depth);
                    }
                    Expr::ConstMatch { arms, .. } | Expr::Match { arms, .. } => {
                        excessive_depth |=
                            arms.iter().flat_map(|arm| &arm.patterns).any(|pattern| {
                                pattern
                                    .nodes()
                                    .any(|(depth, _)| depth > MAX_SYNTAX_DEPTH + 1)
                            });
                    }
                    _ => { /* Other expressions contain no let or iteration patterns. */ }
                }
            }
            SourceNode::Annotation(ty) => {
                depths[2] += 1;
                uses_scalar_context |= matches!(
                    ty,
                    Type::ParametricBits { .. }
                        | Type::ParametricArray { .. }
                        | Type::ParametricStruct { .. }
                        | Type::MixedApplied { .. }
                );
                // A constexpr operand in an annotation may introduce lets
                // of its own. Only those local initializers can be refined.
                in_initializer = false;
            }
            SourceNode::Iterable(iterable) => {
                if matches!(iterable, ForIterable::Range { .. }) {
                    uses_scalar_context = true;
                    in_initializer = true;
                }
            }
            SourceNode::TestStatement(_) => {
                unreachable!("ordinary block and function bodies contain no harness statements")
            }
        }
        // The parser bounds statement guards, expression height and annotation
        // height independently. A leaf has height zero.
        excessive_depth |= depths.into_iter().any(|depth| depth > MAX_SYNTAX_DEPTH + 1);
        node.push_children(&mut children);
        pending.extend(
            children
                .drain(..)
                .map(|child| (child, depths, in_initializer)),
        );
    }
    // Only lexical captures can make a written type depend on later uses.
    // Module types remain valid even in arms the constraint walk skips.
    if !written.is_empty() {
        let mut nodes = ScopedSourceNodes::default();
        nodes.push(SourceNode::Expression(result));
        for statement in statements.iter().rev() {
            nodes.push(SourceNode::Statement(statement));
        }
        while let Some(node) = nodes.next() {
            if let SourceNode::Annotation(ty) = node
                && let Some(&decl) = written.get(&std::ptr::from_ref(ty))
                && node.free_lookup_names().any(|name| nodes.is_local(name))
            {
                // Identical declarations in sibling scopes may have different
                // evidence, even if their source locations are absent or
                // shared.
                open_constants.insert(
                    std::ptr::from_ref(&decl.value),
                    NodeLocation::new(decl.location.as_ref().cloned()),
                );
            }
        }
    }
    found |= !open_constants.is_empty();
    if found && excessive_depth {
        return Err(format!("syntax nesting exceeds {MAX_SYNTAX_DEPTH} levels"));
    }
    Ok(found.then_some(InferenceNeeds {
        uses_scalar_context,
        open_constants,
    }))
}

fn index_binding(
    binding: &LetBinding,
    initializers: &mut HashSet<*const Expr>,
    excessive_depth: &mut bool,
) {
    if inspect_pattern(&binding.pattern, excessive_depth) && binding.ty.is_none() {
        initializers.insert(std::ptr::from_ref(&binding.value));
    }
}

/// Guard the recursive destructuring walk even on programmatically built
/// patterns.
fn inspect_pattern(pattern: &BindingPattern, excessive_depth: &mut bool) -> bool {
    if let BindingPattern::Name(name) = pattern {
        return !name.is_wildcard();
    }
    let mut named = false;
    let mut pending = vec![(pattern, 0)];
    while let Some((pattern, depth)) = pending.pop() {
        *excessive_depth |= depth > MAX_SYNTAX_DEPTH;
        match pattern {
            BindingPattern::Tuple(fields) => {
                pending.extend(fields.iter().map(|field| (field, depth + 1)))
            }
            BindingPattern::Struct { fields, .. } => {
                named |= fields.iter().any(|(_, name)| !name.is_wildcard());
            }
            BindingPattern::Name(name) => named |= !name.is_wildcard(),
            BindingPattern::Rest => { /* Rest patterns introduce no binding. */ }
        }
    }
    named
}

/// Materialize each inferred literal or binding type at its source site.
pub(super) fn refine_expr(source: &Expr, types: &Refinements) -> Expr {
    let mut output = source.clone();
    copy_annotations(
        vec![Source::Value(source)],
        vec![Destination::Value(&mut output)],
        types,
    );
    output
}

/// Copy the block statements once, preserving the binding identities found in
/// the source.
pub(super) fn refine_statements(source: &[Stmt], types: &Refinements) -> Vec<Stmt> {
    let mut output = source.to_vec();
    copy_annotations(
        source.iter().map(Source::Statement).collect(),
        output.iter_mut().map(Destination::Statement).collect(),
        types,
    );
    output
}

/// Walk a body and its identical clone in lockstep, applying only solved
/// literal and binding types.
fn copy_annotations(
    mut original: Vec<Source<'_>>,
    mut copy: Vec<Destination<'_>>,
    types: &Refinements,
) {
    while let Some(source) = Source::next_annotation(&mut original) {
        let target = Destination::next_annotation(&mut copy)
            .expect("the cloned body has the same annotation sites");
        match (source, target) {
            (AnnotationSite::Constant(decl), AnnotationSite::Constant(target)) => {
                if let Some(site) = types.open_constants.get(&std::ptr::from_ref(&decl.value)) {
                    target.location = site.clone();
                    continue;
                }
                Source::push_binding(&mut original, &decl.value, &decl.ty);
                Destination::push_binding(&mut copy, &mut target.value, &mut target.ty);
            }
            (AnnotationSite::Binding(origin, _), AnnotationSite::Binding(_, target)) => {
                *target = types.bindings.get(&origin).cloned();
            }
            (AnnotationSite::Literal(origin, _), AnnotationSite::Literal(_, target)) => {
                *target = types.literals.get(&origin).cloned();
            }
            _ => unreachable!("the cloned body has the same annotation sites"),
        }
    }
}

/// A source or destination where inference can supply a type or defer a
/// declaration.
enum AnnotationSite<T, S> {
    Binding(*const Expr, T),
    Literal(*const Expr, T),
    Constant(S),
}

// Use one child order for the shared and mutable walks, including constexpr
// operands in annotations, call and record arguments, and match patterns.
macro_rules! annotation_walk {
    ($node:ident, $iter:ident, $literals:ident, $($mut:tt)?) => {
        /// Value syntax in a body whose bare literals are being rewritten.
        enum $node<'a> {
            Value(&'a $($mut)? Expr),
            Statement(&'a $($mut)? Stmt),
            Iterable(&'a $($mut)? ForIterable),
            Annotation(&'a $($mut)? Type),
            Constant(&'a $($mut)? ConstDef),
            Binding(*const Expr, &'a $($mut)? Option<Type>),
        }

        impl<'a> $node<'a> {
            fn push_let(pending: &mut Vec<Self>, binding: &'a $($mut)? LetBinding) {
                if let BindingPattern::Struct { ty, .. } = &$($mut)? binding.pattern {
                    pending.push(Self::Annotation(ty));
                }
                Self::push_binding(pending, &$($mut)? binding.value, &$($mut)? binding.ty);
            }

            fn push_binding(pending: &mut Vec<Self>, value: &'a $($mut)? Expr, ty: &'a $($mut)? Option<Type>) {
                if ty.is_none() {
                    pending.push(Self::Binding(std::ptr::from_ref(value), ty));
                } else if let Some(ty) = ty {
                    pending.push(Self::Annotation(ty));
                }
                pending.push(Self::Value(value));
            }

            fn struct_argument(arg: &'a $($mut)? StructArgument) -> Self {
                match arg {
                    StructArgument::Value(value) => Self::Value(value),
                    StructArgument::Type(ty) => Self::Annotation(ty),
                }
            }

            fn push_fields(pending: &mut Vec<Self>, fields: &'a $($mut)? [(String, Expr)], base: &'a $($mut)? Option<Box<StructSplat>>) {
                pending.extend(fields.$iter().map(|(_, value)| Self::Value(value)));
                pending.extend(base.$iter().map(|splat| Self::Value(&$($mut)? splat.value)));
            }

            fn next_annotation(pending: &mut Vec<Self>) -> Option<AnnotationSite<&'a $($mut)? Option<Type>, &'a $($mut)? ConstDef>> {
                while let Some(node) = pending.pop() {
                    match node {
                        Self::Binding(origin, ty) => return Some(AnnotationSite::Binding(origin, ty)),
                        Self::Constant(stmt) => return Some(AnnotationSite::Constant(stmt)),
                        Self::Statement(stmt) => match stmt {
                            Stmt::Let { value, ty, .. } => Self::push_binding(pending, value, ty),
                            Stmt::Write { value, .. }
                            | Stmt::DriveWire { value, .. } => pending.push(Self::Value(value)),
                            Stmt::LetPattern(binding) => Self::push_let(pending, binding),
                            Stmt::Reg { ty, reset, .. } => {
                                pending.push(Self::Annotation(ty));
                                pending.extend(reset.$iter().map(Self::Value));
                            }
                            Stmt::If { condition, body } => {
                                pending.push(Self::Value(condition));
                                pending.extend(body.$iter().map(Self::Statement));
                            }
                            Stmt::Assert { predicate, .. } => pending.push(Self::Value(predicate)),
                            Stmt::ConstAssert(assertion) => pending.push(Self::Value(&$($mut)? assertion.predicate)),
                            Stmt::Wire { ty, .. } => pending.push(Self::Annotation(ty)),
                        },
                        Self::Annotation(ty) => match ty {
                            Type::ParametricBits { signed, width } => {
                                pending.extend([Self::Value(signed), Self::Value(width)]);
                            }
                            Type::ParametricArray { element, size } => {
                                pending.extend([Self::Annotation(element), Self::Value(size)]);
                            }
                            Type::Array { element, .. } => pending.push(Self::Annotation(element)),
                            Type::Tuple(fields) | Type::TypeApplied { args: fields, .. } => {
                                pending.extend(fields.$iter().map(Self::Annotation));
                            }
                            Type::ParametricStruct { args, .. } => pending.extend(args.$iter().map(Self::Value)),
                            Type::MixedApplied { args, .. } => pending.extend(args.$iter().map(Self::struct_argument)),
                            Type::Bool | Type::Bits { .. } | Type::Enum { .. } | Type::Named(_)
                            | Type::Applied { .. } => { /* Concrete types contain no value operands. */ }
                        },
                        Self::Iterable(ForIterable::Array(value)) => pending.push(Self::Value(value)),
                        Self::Iterable(ForIterable::Range { start, limit, .. }) => {
                            pending.extend([Self::Value(start), Self::Value(limit)]);
                        }
                        Self::Value(expr) => {
                            let origin = std::ptr::from_ref(expr);
                            match expr {
                                Expr::Literal { ty: ty @ None, .. } => return Some(AnnotationSite::Literal(origin, ty)),
                                Expr::Tuple(items) | Expr::Array(items) | Expr::Call { args: items, .. }
                                | Expr::MethodCall { args: items, .. } => pending.extend(items.$iter().map(Self::Value)),
                                Expr::ArrayLiteral { members, annotation, .. } => {
                                    pending.extend(members.$iter().map(Self::Value));
                                    pending.extend(annotation.$iter().map(Self::Annotation));
                                }
                                Expr::TypeBuiltin { types, args, .. } => {
                                    pending.extend(types.$iter().map(Self::Annotation));
                                    pending.extend(args.$iter().map(Self::Value));
                                }
                                Expr::ParametricCall { parametrics, args, .. } => {
                                    pending.extend(parametrics.$iter().chain(args).map(Self::Value));
                                }
                                Expr::MapBeforeUse { args, builtin_args, .. } => {
                                    pending.extend(args.$iter().chain(builtin_args.$iter().flatten()).map(Self::Value));
                                }
                                Expr::Index { value: left, index: right }
                                | Expr::Binary { left, right, .. }
                                | Expr::Range { start: left, limit: right, .. } => {
                                    pending.extend([Self::Value(left), Self::Value(right)]);
                                }
                                Expr::StaticSlice { value, start, limit } => {
                                    pending.push(Self::Value(value));
                                    pending.extend(start.$iter().chain(limit).map(|bound| Self::Value(bound)));
                                }
                                Expr::WidthSlice { value, start, width } => {
                                    pending.extend([Self::Value(value), Self::Value(start)]);
                                    match width {
                                        WidthSliceType::Concrete(ty) => pending.push(Self::Annotation(ty)),
                                        WidthSliceType::Bits { signed, bit_count } => {
                                            pending.extend([Self::Value(signed), Self::Value(bit_count)]);
                                        }
                                    }
                                }
                                Expr::Field { value, .. } | Expr::Unary { value, .. }
                                | Expr::SelectedOperand(value) | Expr::SelectedMatchArm(value) => pending.push(Self::Value(value)),
                                Expr::Cast { value, ty } => pending.extend([Self::Value(value), Self::Annotation(ty)]),
                                Expr::Struct { fields, base, .. } | Expr::AppliedStruct { fields, base, .. }
                                    => Self::push_fields(pending, fields, base),
                                Expr::ParametricStruct { fields, base, args, .. } => {
                                    pending.extend(args.$iter().map(Self::Value));
                                    Self::push_fields(pending, fields, base);
                                }
                                Expr::TypeAppliedStruct { fields, base, args, .. } => {
                                    pending.extend(args.$iter().map(Self::Annotation));
                                    Self::push_fields(pending, fields, base);
                                }
                                Expr::MixedAppliedStruct { fields, base, args, .. } => {
                                    pending.extend(args.$iter().map(Self::struct_argument));
                                    Self::push_fields(pending, fields, base);
                                }
                                Expr::If { condition, then_value, else_value }
                                | Expr::ConstIf { condition, then_value, else_value } => {
                                    pending.extend([Self::Value(condition), Self::Value(then_value), Self::Value(else_value)]);
                                }
                                Expr::Match { subject, arms } | Expr::ConstMatch { subject, arms } => {
                                    pending.push(Self::Value(subject));
                                    for arm in arms.$iter() {
                                        pending.push(Self::Value(&$($mut)? arm.value));
                                        pending.extend(arm.patterns.$iter().flat_map(|pattern| pattern.$literals()).map(Self::Value));
                                    }
                                }
                                Expr::Scope { statements, result } => {
                                    pending.push(Self::Value(result));
                                    for statement in statements.$iter() {
                                        match statement {
                                            ScopeStatement::Let(binding) => Self::push_let(pending, binding),
                                            ScopeStatement::Expression(value) => pending.push(Self::Value(value)),
                                            ScopeStatement::Const(decl) => pending.push(Self::Constant(decl)),
                                            ScopeStatement::ConstAssert(assertion) => pending.push(Self::Value(&$($mut)? assertion.predicate)),
                                            ScopeStatement::Assert { actual, expected, .. } => {
                                                pending.extend(expected.$iter().map(Self::Value));
                                                pending.push(Self::Value(actual));
                                            }
                                            ScopeStatement::TypeAlias(alias) => pending.push(Self::Annotation(&$($mut)? alias.ty)),
                                        }
                                    }
                                }
                                Expr::Map(map) => {
                                    pending.extend([Self::Value(&$($mut)? map.body), Self::Iterable(&$($mut)? map.iterable)]);
                                    pending.extend(map.parameter_type.$iter().chain(map.result_type.$iter()).map(Self::Annotation));
                                }
                                Expr::NamedMap { iterable, parametrics, .. } => {
                                    pending.push(Self::Iterable(iterable));
                                    pending.extend(parametrics.$iter().map(Self::Value));
                                }
                                Expr::For(fold) => {
                                    pending.extend([Self::Value(&$($mut)? fold.body), Self::Value(&$($mut)? fold.seed), Self::Iterable(&$($mut)? fold.iterable)]);
                                    match &$($mut)? fold.syntax {
                                        ForSyntax::Counted(annotation) => pending.extend(annotation.$iter().flat_map(|(element, accumulator)| [Self::Annotation(element), Self::Annotation(accumulator)])),
                                        ForSyntax::Callback(callback) => pending.extend(callback.accumulator_type.$iter().chain(callback.element_type.$iter()).chain(callback.result_type.$iter()).map(Self::Annotation)),
                                    }
                                }
                                Expr::UnrollFor(fold) => {
                                    pending.extend([Self::Value(&$($mut)? fold.result), Self::Value(&$($mut)? fold.seed), Self::Iterable(&$($mut)? fold.iterable)]);
                                    pending.extend(fold.body.$iter().map(Self::Statement));
                                    pending.extend(fold.annotation.$iter().flat_map(|(element, accumulator)| [Self::Annotation(element), Self::Annotation(accumulator)]));
                                }
                                Expr::UnrollMap(map) => {
                                    pending.extend([Self::Value(&$($mut)? map.result), Self::Iterable(&$($mut)? map.iterable)]);
                                    pending.extend(map.body.$iter().map(Self::Statement));
                                }
                                Expr::TypeArgument(ty) | Expr::Literal { ty: Some(ty), .. } | Expr::Zero { ty, .. } => pending.push(Self::Annotation(ty)),
                                Expr::Name(_) | Expr::ByteString(_) | Expr::Bool(_) => { /* These leaves have fixed types or refer to bindings. */ }
                            }
                        }
                    }
                }
                None
            }
        }
    };
}

annotation_walk!(Source, iter, literals,);
annotation_walk!(Destination, iter_mut, literals_mut, mut);
