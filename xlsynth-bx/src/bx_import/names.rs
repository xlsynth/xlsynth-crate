// SPDX-License-Identifier: Apache-2.0

//! Resolve module names before BX declarations share a checking environment.

use std::collections::{BTreeMap, BTreeSet};

use super::{BUILTIN_MAP, Binding, Names, ReferenceKind, ZeroBinding};
use crate::ast::{
    BindingPattern, BitTypeAttribute, Block, CallParametricKind, CallParametricRef, CallbackParam,
    ConstDef, EnumDef, EnumMember, Expr, ExternBlock, ExternFn, FoldCallback, ForIterable, ForLoop,
    ForSyntax, Function, FunctionParametricRef, InvariantDecl, LetBinding, MapExpr, MatchArm,
    MatchPattern, Module, Param, ParametricBinding, QuickCheckSignature, StageAnnotation, Stmt,
    StructArgument, StructDef, StructParametricRef, StructSplat, TestDecl, TestKind, TestStmt,
    TestStmtKind, Type, TypeAlias, TypeParametricDeclaration, UnrollFor, UnrollMap, WidthSliceType,
    align_call_parametrics,
};
use crate::ast::{
    ConstAssert, FOLD_ACCUMULATOR_NAME, FOLD_ELEMENT_NAME, MAP_BITS_ELEMENT_NAME, ScopeStatement,
};
use crate::check::{BUILTIN_PREFIX, is_call_builtin};
use crate::parser::MAX_SYNTAX_DEPTH;

/// A bound data name in call position. Zero-trip bodies only require it to
/// be in scope, while elaborating the call must report that it is a value.
const LOCAL_CALLEE_PREFIX: &str = "$local_callee$";

/// Keep a call on a data binding distinct from a call on a global declaration.
pub(crate) fn mark_local_callee(name: &str) -> String {
    format!("{LOCAL_CALLEE_PREFIX}{name}")
}

/// Recover the source value name when inspecting a qualified direct call.
pub(crate) fn local_callee_name(callee: &str) -> Option<&str> {
    callee.strip_prefix(LOCAL_CALLEE_PREFIX)
}

/// Copy declarations into the shared module namespace. Copy recursive nodes
/// during the bounded walk so programmatically supplied ASTs are checked
/// before a recursive clone can exhaust the stack.
pub(super) fn qualify(module: &Module, names: &Names) -> Result<Module, String> {
    let position = |name: &str| names.positions.get(name).copied();
    let mut out = Module::default();
    for (owner, types) in &module.overwritten_literal_types {
        if names.order.is_some() && !names.positions.contains_key(owner) {
            return Err(format!("unknown owner '{owner}' of literal annotation"));
        }
        let mut bare_types = BTreeSet::new();
        for name in types {
            if let Some((head, _)) = name.split_once("::") {
                // The outer annotation discards the member before typechecking.
                if !names.uses.contains_key(head) && !names.definitions.contains(head) {
                    return Err(format!("unknown name '{head}' in literal annotation"));
                }
                names.record_reference(Some(owner), head, name, None);
            } else {
                bare_types.insert(names.resolve(
                    name,
                    None,
                    Some(owner),
                    ReferenceKind::Name,
                    /* in_const_arm= */ false,
                )?);
            }
        }
        out.overwritten_literal_types
            .insert(names.declared(owner), bare_types);
    }
    for def in &module.type_aliases {
        let mut scope = Scope::new(names, position(&def.name), &def.name);
        out.type_aliases.push(TypeAlias {
            location: def.location.clone(),
            name: names.declared(&def.name),
            public: def.public,
            ty: scope.ty(&def.ty)?,
        });
    }
    for def in &module.structs {
        let at = position(&def.name);
        let mut scope = Scope::new(names, at, &def.name);
        let mut value_parametrics = Vec::with_capacity(def.value_parametrics.len());
        for formal in def.parametric_bindings() {
            match formal {
                StructParametricRef::Type(name) => scope.bind_as(name, Local::TypeFormal),
                StructParametricRef::Value(value) => {
                    value_parametrics.push(scope.value_parametric(value)?);
                }
            }
        }
        // A struct field can name a later declaration.
        scope.at = None;
        out.structs.push(StructDef {
            location: def.location.clone(),
            name: names.declared(&def.name),
            public: def.public,
            derives_to_bits: def.derives_to_bits,
            derives_from_bits: def.derives_from_bits,
            type_params: def.type_params.clone(),
            value_parametrics,
            fields: scope.fields(&def.fields)?,
        });
    }
    for def in &module.enums {
        let at = position(&def.name);
        let mut scope = Scope::new(names, at, &def.name);
        out.enums.push(EnumDef {
            location: def.location.clone(),
            name: names.declared(&def.name),
            public: def.public,
            underlying: scope.optional_type(&def.underlying)?,
            members: def
                .members
                .iter()
                .map(|member| {
                    Ok(EnumMember {
                        location: member.location.clone(),
                        name: member.name.clone(),
                        value: scope.expr(&member.value)?,
                    })
                })
                .collect::<Result<_, String>>()?,
        });
    }
    for def in &module.constants {
        let at = position(&def.name);
        let mut scope = Scope::new(names, at, &def.name);
        out.constants.push(ConstDef {
            location: def.location.clone(),
            name: names.declared(&def.name),
            public: def.public,
            ty: scope.optional_type(&def.ty)?,
            value: scope.expr(&def.value)?,
        });
    }
    for (label, assertion) in &module.const_asserts {
        let mut scope = Scope::new(names, position(label), label);
        let assertion = scope
            .const_assert(assertion)
            .map_err(|e| format!("{label}: {e}"))?;
        out.const_asserts.insert(names.declared(label), assertion);
    }
    for def in &module.externs {
        let mut scope = Scope::new(names, None, &def.name);
        out.externs.push(ExternFn {
            location: def.location.clone(),
            name: names.declared(&def.name),
            params: scope.params(&def.params, Local::Lexical)?,
            result: scope.ty(&def.result)?,
            symbol: def.symbol.clone(),
        });
    }
    for def in &module.extern_blocks {
        let mut scope = Scope::new(names, None, &def.name);
        scope.timing_ports(def.clock.as_deref(), def.reset.as_deref());
        out.extern_blocks.push(ExternBlock {
            location: def.location.clone(),
            name: names.declared(&def.name),
            clock: def.clock.clone(),
            reset: def.reset.clone(),
            params: scope.params(&def.params, Local::Hardware)?,
            result: scope.ty(&def.result)?,
        });
    }
    for def in &module.functions {
        let mut scope = Scope::new(names, position(&def.name), &def.name);
        out.functions.push(scope.function(def)?);
    }
    let hardware_callees = hardware_callees(module);
    for def in &module.blocks {
        out.blocks
            .push(qualify_block(def, names, &hardware_callees)?);
    }
    Ok(out)
}

impl<'a> Scope<'a> {
    /// Resolve ordinary and test functions with the same lexical scope rules.
    fn function(&mut self, def: &'a Function) -> Result<Function, String> {
        // Value and callback annotations see every function type parameter.
        // A type default sees only the prefix at its own declaration.
        let type_parametric_declarations = if def
            .type_parametric_declarations
            .iter()
            .any(|d| d.default.is_some())
        {
            let mut prefix = Scope::new(self.names, self.at, &def.name);
            let mut declarations = Vec::with_capacity(def.type_params.len());
            for formal in def.all_parametric_bindings() {
                match formal {
                    CallParametricRef::Type(name, decl) => {
                        declarations.push(prefix.type_parametric(name, decl)?);
                    }
                    CallParametricRef::Value(value) => prefix.bind(&value.name),
                    CallParametricRef::Callback(callback) => {
                        prefix.bind_as(&callback.name, Local::CallbackFormal);
                    }
                }
            }
            if declarations.len() != def.type_parametric_declarations.len() {
                return Err(format!(
                    "invalid type parametric positions for function '{}'",
                    def.name
                ));
            }
            declarations
        } else {
            def.type_parametric_declarations.clone()
        };
        for name in &def.type_params {
            self.bind_as(name, Local::TypeFormal);
        }
        let mut callback_params = Vec::with_capacity(def.callback_params.len());
        let mut value_parametrics = Vec::with_capacity(def.value_parametrics.len());
        for formal in def.parametric_bindings() {
            match formal {
                FunctionParametricRef::Value(value) => {
                    value_parametrics.push(self.value_parametric(value)?);
                }
                FunctionParametricRef::Callback(callback) => {
                    callback_params.push(self.callback(callback)?);
                }
            }
        }
        if let Some(target) = def.receiver_type() {
            self.bind_record("Self", Local::TypeAlias, self.names.receivers.get(target));
        }
        let params = self.params(&def.params, Local::Lexical)?;
        let result = self.ty(&def.result)?;
        Ok(Function {
            location: def.location.clone(),
            source: def.source.clone(),
            name: self.names.declared(&def.name),
            public: def.public,
            type_params: def.type_params.clone(),
            type_parametric_declarations,
            callback_params,
            value_parametrics,
            params,
            result,
            body: self.expr(&def.body)?,
        })
    }
}

fn hardware_callees(module: &Module) -> BTreeSet<&str> {
    module
        .externs
        .iter()
        .map(|d| d.name.as_str())
        .chain(module.blocks.iter().map(|d| d.name.as_str()))
        .chain(module.extern_blocks.iter().map(|d| d.name.as_str()))
        .collect()
}

/// Resolve only the tests requested by the runner, using their own lexical
/// scopes.
pub(super) fn qualify_tests(module: &Module, names: &Names) -> Result<Vec<TestDecl>, String> {
    let hardware = hardware_callees(module);
    module
        .tests
        .iter()
        .map(|test| {
            let at = (test.kind == TestKind::Function)
                .then(|| names.positions.get(&test.name).copied())
                .flatten();
            let mut scope = Scope::new(names, at, &test.name);
            if test.kind == TestKind::Block {
                scope.region = DeclarationRegion::BlockSignature;
                scope.hardware_callees = Some(&hardware);
            }
            let function = test
                .function
                .as_deref()
                .map(|f| scope.function(f).map(Box::new))
                .transpose()?;
            let quickcheck = match (&test.quickcheck, &function) {
                (None, _) => None,
                (Some(q), Some(f)) => Some(QuickCheckSignature::for_function(f, q.cases)),
                (Some(q), None) => Some(QuickCheckSignature {
                    params: scope.params(&q.params, Local::Lexical)?,
                    result: scope.ty(&q.result)?,
                    cases: q.cases,
                }),
            };
            if test.kind == TestKind::Block {
                scope.region = DeclarationRegion::BlockBody;
            }
            Ok(TestDecl {
                location: test.location.clone(),
                kind: test.kind,
                name: test.name.clone(),
                position: test.position,
                quickcheck,
                function,
                statements: scope.test_body(&test.statements, 0)?,
                overwritten_literal_types: test.overwritten_literal_types.clone(),
            })
        })
        .collect()
}

/// Resolve root property circuits without introducing their names as callees.
pub(super) fn qualify_invariants(
    module: &Module,
    names: &Names,
) -> Result<Vec<InvariantDecl>, String> {
    let hardware = hardware_callees(module);
    module
        .invariants
        .iter()
        .map(|i| {
            Ok(InvariantDecl {
                block: qualify_block(&i.block, names, &hardware)?,
                position: i.position,
                lemmas: i.lemmas.clone(),
                overwritten_literal_types: i.overwritten_literal_types.clone(),
            })
        })
        .collect()
}

/// Qualify a block with module-wide callable visibility.
fn qualify_block(
    block: &Block,
    names: &Names,
    hardware_callees: &BTreeSet<&str>,
) -> Result<Block, String> {
    let mut scope = Scope::new(names, None, &block.name);
    scope.region = DeclarationRegion::BlockSignature;
    scope.hardware_callees = Some(hardware_callees);
    scope.block(block)
}

/// Resolve local callees in an unlinked, uninstantiated block template whose
/// possible child names overlap data binders.
pub(crate) struct UnlinkedBlockScope<'m> {
    names: Names<'m>,
    hardware_callees: BTreeSet<&'m str>,
}

impl<'m> UnlinkedBlockScope<'m> {
    pub(crate) fn new(module: &'m Module) -> Result<Self, String> {
        let uses = module
            .uses
            .iter()
            .filter_map(|u| u.binding())
            .map(|name| (name.to_owned(), super::Binding::Dslx(name.to_owned())))
            .collect();
        Ok(Self {
            names: Names::new(module, None, uses)?,
            hardware_callees: hardware_callees(module),
        })
    }

    pub(crate) fn qualify(&self, block: &Block) -> Result<Block, String> {
        qualify_block(block, &self.names, &self.hardware_callees)
    }
}

/// BX data wires can share a spelling with an extern or a structural child
/// target. Lexical lets and loop binders shadow those targets as well.
#[derive(Clone, Copy, PartialEq)]
enum Local {
    Lexical,
    TypeAlias,
    Hardware,
    TypeFormal,
    CallbackFormal,
}

impl Local {
    fn is_formal(&self) -> bool {
        matches!(self, Self::TypeFormal | Self::CallbackFormal)
    }
}

/// A direct call may be inspected in a skipped loop. Parametric and structural
/// calls use their own callable-name resolution.
#[derive(Clone, Copy, PartialEq)]
enum CallSite {
    Direct,
    Parametric,
    Structural,
}

/// The block body can call later functions, while declaration types evaluate
/// their constexpr arguments in function scope.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DeclarationRegion {
    Other,
    BlockSignature,
    BlockBody,
}

/// The source order pass also tracks a known receiver across shadowing.
/// A generic receiver stays unresolved until specialization.
#[derive(Clone, Copy, PartialEq)]
struct LocalBinding<'a> {
    kind: Local,
    record: Option<&'a str>,
}

/// Local binders hide module names until the end of their lexical scope.
struct Scope<'a> {
    names: &'a Names<'a>,
    at: Option<usize>,
    value_at: Option<usize>,
    /// Source declaration whose selected references are being verified.
    source_owner: Option<&'a str>,
    locals: BTreeMap<String, LocalBinding<'a>>,
    /// A declaration's type and callable formals keep module callees hidden
    /// even when a nearer data binding shadows the formal itself.
    formals: BTreeSet<String>,
    introduced: Vec<(String, Option<LocalBinding<'a>>)>,
    hardware_callees: Option<&'a BTreeSet<&'a str>>,
    region: DeclarationRegion,
    /// Branches retain type-qualified source names until the checker selects an
    /// arm.
    in_const_arm: bool,
    expression_depth: usize,
    guard_depth: usize,
}

impl<'a> Scope<'a> {
    fn new(names: &'a Names<'a>, at: Option<usize>, owner: &'a str) -> Self {
        Self {
            names,
            at,
            value_at: names.positions.get(owner).copied(),
            source_owner: names.order.as_ref().map(|_| owner),
            locals: BTreeMap::new(),
            formals: BTreeSet::new(),
            hardware_callees: None,
            region: DeclarationRegion::Other,
            in_const_arm: false,
            introduced: Vec::new(),
            expression_depth: 0,
            guard_depth: 0,
        }
    }

    fn local(&self, name: &str) -> Option<&Local> {
        self.locals.get(name).map(|binding| &binding.kind)
    }

    fn bind_as(&mut self, name: &str, kind: Local) {
        self.bind_record(name, kind, None);
    }

    fn bind_record(&mut self, name: &str, kind: Local, record: Option<&'a str>) {
        if kind.is_formal() {
            self.formals.insert(name.to_owned());
        }
        let binding = LocalBinding { kind, record };
        if (name != "_" || matches!(kind, Local::Hardware | Local::TypeAlias))
            && self.locals.get(name) != Some(&binding)
        {
            let previous = self.locals.insert(name.to_owned(), binding);
            self.introduced.push((name.to_owned(), previous));
        }
    }

    /// Only local structs have method positions in this source file.
    fn record_type(&self, ty: &Type) -> Option<&'a str> {
        self.names.order.as_ref()?;
        let name = ty.constructor_head()?;
        match self.locals.get(name) {
            Some(binding) if binding.kind == Local::TypeAlias => binding.record,
            Some(_) => None,
            None => self.names.receivers.get(name),
        }
    }

    fn receiver(&self, expr: &Expr) -> Option<&'a str> {
        self.names.order.as_ref()?;
        self.names
            .receivers
            .receiver(expr, |name| match self.locals.get(name) {
                Some(binding) => binding.record,
                None => self.names.receivers.get(name),
            })
    }

    fn binding_record(&self, ty: Option<&Type>, value: &Expr) -> Option<&'a str> {
        ty.and_then(|ty| self.record_type(ty))
            .or_else(|| self.receiver(value))
    }

    fn bind(&mut self, name: &str) {
        self.bind_as(name, Local::Lexical);
    }

    fn bind_pattern(&mut self, pattern: &BindingPattern) {
        pattern.visit_names(&mut |name| self.bind(name));
    }

    fn nested<T>(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        let start = self.introduced.len();
        let value = body(self)?;
        for (name, previous) in self.introduced.drain(start..).rev() {
            if let Some(previous) = previous {
                self.locals.insert(name, previous);
            } else {
                self.locals.remove(&name);
            }
        }
        Ok(value)
    }

    fn reference(&self, name: &str, at: Option<usize>) -> Result<String, String> {
        self.reference_in_scope(name, at, ReferenceKind::Name)
    }

    fn reference_in_scope(
        &self,
        name: &str,
        at: Option<usize>,
        kind: ReferenceKind<'_>,
    ) -> Result<String, String> {
        // The parser binds these private names in generated fold and map calls.
        if matches!(
            name,
            FOLD_ACCUMULATOR_NAME | FOLD_ELEMENT_NAME | MAP_BITS_ELEMENT_NAME
        ) && self.local(name) == Some(&Local::Lexical)
        {
            return Ok(name.to_owned());
        }
        if name.contains('$') {
            return self
                .names
                .unresolved(name, format!("invalid source reference '{name}'"));
        }
        if let Some((head, member)) = name.split_once("::") {
            if let Some(binding) = self.local(head) {
                if *binding == Local::TypeAlias || self.in_const_arm && binding.is_formal() {
                    // The checker determines which formals can qualify a
                    // member.
                    return Ok(name.to_owned());
                }
                return self
                    .names
                    .unresolved(name, format!("'{head}' names a local value here"));
            }
            if crate::parser::fixed_width(head).is_some()
                && (self.in_const_arm
                    || matches!(kind, ReferenceKind::Value)
                        && BitTypeAttribute::parse(member).is_some())
            {
                return Ok(name.to_owned());
            }
        }
        if self.locals.contains_key(name) {
            Ok(name.to_owned())
        } else {
            self.names
                .resolve(name, at, self.source_owner, kind, self.in_const_arm)
        }
    }

    /// Preserve BX's structural call namespace for a data wire that has the
    /// same spelling as an extern function or a locally declared child block.
    fn callee(&self, name: &str, site: CallSite) -> Result<String, String> {
        let head = name.split_once("::").map_or(name, |(head, _)| head);
        if self.formals.contains(head)
            && !self.local(head).is_some_and(Local::is_formal)
            && self.names.definitions.contains(name)
        {
            // Keep the source spelling so the checker sees both the formal
            // and the nearer value when checking a skipped or executed call.
            return Ok(name.to_owned());
        }
        // A qualified extern is declared under its full name. An ordinary
        // value called `chip` does not hide the extern `chip::step`.
        if let Some((head, _)) = name.split_once("::")
            && self.names.definitions.contains(name)
            && !self.local(head).is_some_and(Local::is_formal)
        {
            return self.names.resolve(
                name,
                self.at,
                self.source_owner,
                ReferenceKind::Name,
                self.in_const_arm,
            );
        }
        match self.local(name) {
            Some(Local::Hardware)
                if site != CallSite::Parametric
                    && self
                        .hardware_callees
                        .is_some_and(|known| known.contains(name)) =>
            {
                self.names.resolve(
                    name,
                    self.at,
                    self.source_owner,
                    ReferenceKind::Name,
                    self.in_const_arm,
                )
            }
            Some(Local::Lexical | Local::Hardware | Local::TypeAlias)
                if site == CallSite::Direct
                    || site == CallSite::Parametric
                        && matches!(self.names.uses.get(name), Some(Binding::Dslx(_))) =>
            {
                // An imported function can be hidden by a data binding. DSLX
                // resolves that local in a skipped loop and diagnoses calling
                // it only when an iteration is typechecked.
                Ok(mark_local_callee(name))
            }
            Some(Local::Lexical | Local::Hardware | Local::TypeAlias) => self
                .names
                .unresolved(name, format!("'{name}' names a local value here")),
            None if site == CallSite::Direct && (name == "map" || is_call_builtin(name)) => {
                self.builtin_reference(name, &format!("{BUILTIN_PREFIX}{name}"))
            }
            Some(Local::TypeFormal | Local::CallbackFormal) | None => self.reference(name, self.at),
        }
    }

    /// Resolve a builtin spelling and record a dependency when a callable
    /// module binding supplies its value.
    fn builtin_reference(&self, name: &str, fallback: &str) -> Result<String, String> {
        let member = self.names.uses.get(name);
        let enum_or_alias = self.names.enums_or_aliases.contains(name)
            || matches!(member, Some(Binding::Member(export)) if export.can_qualify_member);
        let struct_binding = self.names.structs.contains(name)
            || matches!(member, Some(Binding::Member(export)) if export.is_struct);
        let at = if enum_or_alias || is_call_builtin(name) && struct_binding {
            self.value_at
        } else {
            self.at
        };
        // A root signature or struct field evaluates its type arguments with
        // declaration-order function visibility. Direct BX member imports
        // already name the linked declaration in its dependency module.
        let ordered_builtin = self.region != DeclarationRegion::BlockBody
            && self.names.subject.is_none()
            && !matches!(member, Some(Binding::Member(_)));
        // A BX type cannot supply the callee. The checker decides whether
        // that type leaves the builtin in scope.
        let owner = if enum_or_alias || struct_binding || ordered_builtin {
            None
        } else {
            self.source_owner
        };
        self.names.resolve(
            name,
            at,
            owner,
            ReferenceKind::Builtin(fallback),
            self.in_const_arm,
        )
    }

    /// A map target or named builtin callback can resolve to a later native
    /// import. The checker distinguishes an imported function from a type.
    fn map_reference(&self, name: &str) -> Result<String, String> {
        if !self.locals.contains_key(name) && (name == "map" || is_call_builtin(name)) {
            self.builtin_reference(name, name)
        } else {
            self.reference(name, self.at)
        }
    }

    /// Resolve qualified map callbacks like direct calls, including a qualified
    /// extern whose prefix happens to name a local value.
    fn map_callback(&self, name: &str) -> Result<String, String> {
        if name.contains("::") {
            self.callee(name, CallSite::Direct)
        } else if is_call_builtin(name) {
            self.map_reference(name)
        } else {
            self.reference(name, self.at)
        }
    }

    fn ty(&mut self, ty: &Type) -> Result<Type, String> {
        self.type_at_depth(ty, 0)
    }

    fn type_at_depth(&mut self, ty: &Type, depth: usize) -> Result<Type, String> {
        if depth > MAX_SYNTAX_DEPTH {
            return Err(format!("BX import type exceeds {MAX_SYNTAX_DEPTH} levels"));
        }
        Ok(match ty {
            Type::Named(name) => Type::Named(self.reference(name, self.at)?),
            Type::Enum {
                name,
                signed,
                width,
            } => Type::Enum {
                name: self.reference(name, self.at)?,
                signed: *signed,
                width: *width,
            },
            Type::Applied { name, args } => Type::Applied {
                name: self.reference(name, self.at)?,
                args: args.clone(),
            },
            Type::ParametricStruct { name, args } => Type::ParametricStruct {
                name: self.reference(name, self.at)?,
                args: args
                    .iter()
                    .map(|arg| self.type_expression(arg, depth))
                    .collect::<Result<_, _>>()?,
            },
            Type::MixedApplied { name, args } => Type::MixedApplied {
                name: self.reference(name, self.at)?,
                args: args
                    .iter()
                    .map(|arg| match arg {
                        StructArgument::Type(ty) => {
                            self.type_at_depth(ty, depth + 1).map(StructArgument::Type)
                        }
                        StructArgument::Value(value) => self
                            .type_expression(value, depth)
                            .map(StructArgument::Value),
                    })
                    .collect::<Result<_, _>>()?,
            },
            Type::TypeApplied { name, args } => Type::TypeApplied {
                name: self.reference(name, self.at)?,
                args: args
                    .iter()
                    .map(|arg| self.type_at_depth(arg, depth + 1))
                    .collect::<Result<_, _>>()?,
            },
            Type::Tuple(fields) => Type::Tuple(
                fields
                    .iter()
                    .map(|field| self.type_at_depth(field, depth + 1))
                    .collect::<Result<_, _>>()?,
            ),
            Type::Array { element, size } => {
                Type::array(self.type_at_depth(element, depth + 1)?, *size)
            }
            Type::ParametricArray { element, size } => Type::ParametricArray {
                element: Box::new(self.type_at_depth(element, depth + 1)?),
                size: Box::new(self.type_expression(size, depth)?),
            },
            Type::ParametricBits { signed, width } => Type::ParametricBits {
                signed: Box::new(self.type_expression(signed, depth)?),
                width: Box::new(self.type_expression(width, depth)?),
            },
            Type::Bits { .. } | Type::Bool => ty.clone(),
        })
    }

    /// Carry type nesting across an expression that can contain annotations.
    fn type_expression(&mut self, expr: &Expr, depth: usize) -> Result<Expr, String> {
        self.expression_depth += depth + 1;
        let result = self.expr(expr);
        self.expression_depth -= depth + 1;
        result
    }

    fn optional_type(&mut self, ty: &Option<Type>) -> Result<Option<Type>, String> {
        ty.as_ref().map(|ty| self.ty(ty)).transpose()
    }

    /// Struct field names do not shadow other field types.
    fn fields(&mut self, fields: &[Param]) -> Result<Vec<Param>, String> {
        fields.iter().map(|p| self.param(p)).collect()
    }

    /// A type formal enters scope before qualification of its default.
    fn type_parametric(
        &mut self,
        name: &str,
        declaration: &TypeParametricDeclaration,
    ) -> Result<TypeParametricDeclaration, String> {
        self.bind_as(name, Local::TypeFormal);
        Ok(TypeParametricDeclaration {
            index: declaration.index,
            default: self.optional_type(&declaration.default)?,
        })
    }

    /// The formal hides module names in its own annotation and default.
    fn value_parametric(&mut self, value: &ParametricBinding) -> Result<ParametricBinding, String> {
        self.bind(&value.name);
        Ok(ParametricBinding {
            name: value.name.clone(),
            ty: self.ty(&value.ty)?,
            default: value
                .default
                .as_ref()
                .map(|expr| self.expr(expr))
                .transpose()?,
            index: value.index,
        })
    }

    fn param(&mut self, p: &Param) -> Result<Param, String> {
        Ok(Param {
            location: p.location.clone(),
            name: p.name.clone(),
            ty: self.ty(&p.ty)?,
        })
    }

    /// A parameter enters signature scope before its own type annotation.
    fn params(&mut self, params: &[Param], local: Local) -> Result<Vec<Param>, String> {
        params
            .iter()
            .map(|p| {
                self.bind_record(&p.name, local, self.record_type(&p.ty));
                self.param(p)
            })
            .collect()
    }

    fn timing_ports(&mut self, clock: Option<&str>, reset: Option<&str>) {
        for name in clock.into_iter().chain(reset) {
            self.bind_as(name, Local::Hardware);
        }
    }

    fn callback(&mut self, param: &CallbackParam) -> Result<CallbackParam, String> {
        let signature = CallbackParam {
            name: param.name.clone(),
            params: param
                .params
                .iter()
                .map(|ty| self.ty(ty))
                .collect::<Result<_, _>>()?,
            result: self.ty(&param.result)?,
        };
        self.bind_as(&param.name, Local::CallbackFormal);
        Ok(signature)
    }

    fn binding(&mut self, binding: &LetBinding) -> Result<LetBinding, String> {
        let pattern = match &binding.pattern {
            BindingPattern::Struct { ty, fields, rest } => BindingPattern::Struct {
                ty: self.ty(ty)?,
                fields: fields.clone(),
                rest: *rest,
            },
            pattern => copy_pattern(pattern, 0)?,
        };
        let result = LetBinding {
            instance_name: binding.instance_name.clone(),
            pattern,
            ty: self.optional_type(&binding.ty)?,
            value: self.expr(&binding.value)?,
        };
        if let BindingPattern::Name(local) = &result.pattern {
            let record = self.binding_record(binding.ty.as_ref(), &binding.value);
            self.bind_record(&local.name, Local::Lexical, record);
        } else {
            self.bind_pattern(&result.pattern);
        }
        Ok(result)
    }

    /// Qualify the predicate in the assertion's declaring scope.
    fn const_assert(&mut self, assertion: &ConstAssert) -> Result<ConstAssert, String> {
        Ok(ConstAssert {
            predicate: self.expr(&assertion.predicate)?,
            position: assertion.position,
        })
    }

    /// Qualify statement operands before bringing their result binders into
    /// scope.
    fn test_body(&mut self, body: &[TestStmt], depth: usize) -> Result<Vec<TestStmt>, String> {
        if depth > MAX_SYNTAX_DEPTH {
            return Err(format!("BX test exceeds {MAX_SYNTAX_DEPTH} nesting levels"));
        }
        body.iter()
            .map(|stmt| {
                let kind = match &stmt.kind {
                    TestStmtKind::Call(value) => TestStmtKind::Call(self.expr(value)?),
                    TestStmtKind::Property(value) => TestStmtKind::Property(self.expr(value)?),
                    TestStmtKind::Reg { name, ty, init } => {
                        let record = self.record_type(ty);
                        let ty = self.ty(ty)?;
                        let init = init.as_ref().map(|e| self.expr(e)).transpose()?;
                        self.bind_record(name, Local::Lexical, record);
                        TestStmtKind::Reg {
                            name: name.clone(),
                            ty,
                            init,
                        }
                    }
                    TestStmtKind::Let(binding) => TestStmtKind::Let(self.binding(binding)?),
                    TestStmtKind::Assign { name, value } => TestStmtKind::Assign {
                        name: name.clone(),
                        value: self.expr(value)?,
                    },
                    TestStmtKind::Tick { reset } => TestStmtKind::Tick {
                        reset: reset.as_ref().map(|e| self.expr(e)).transpose()?,
                    },
                    TestStmtKind::Assert { predicate, label } => TestStmtKind::Assert {
                        predicate: self.expr(predicate)?,
                        label: label.clone(),
                    },
                    TestStmtKind::AssertEq { actual, expected } => TestStmtKind::AssertEq {
                        actual: self.expr(actual)?,
                        expected: self.expr(expected)?,
                    },
                    TestStmtKind::For {
                        pattern,
                        iterable,
                        body,
                    } => {
                        let iterable = self.iterable(iterable)?;
                        let pattern = copy_pattern(pattern, 0)?;
                        let body = self.nested(|scope| {
                            scope.bind_pattern(&pattern);
                            scope.test_body(body, depth + 1)
                        })?;
                        TestStmtKind::For {
                            pattern,
                            iterable,
                            body,
                        }
                    }
                    TestStmtKind::If {
                        condition,
                        then_body,
                        else_body,
                    } => TestStmtKind::If {
                        condition: self.expr(condition)?,
                        then_body: self.nested(|scope| scope.test_body(then_body, depth + 1))?,
                        else_body: self.nested(|scope| scope.test_body(else_body, depth + 1))?,
                    },
                };
                Ok(TestStmt {
                    position: stmt.position,
                    kind,
                })
            })
            .collect()
    }

    /// Resolve each block binding in source order.
    fn block(&mut self, def: &Block) -> Result<Block, String> {
        // A library's `@LATENCY` belongs to the library even if its caller
        // defines a constant with the same spelling.
        let stages = def.map_stages(
            |name| {
                self.names
                    .resolve(
                        name,
                        self.value_at,
                        self.source_owner,
                        ReferenceKind::Value,
                        self.in_const_arm,
                    )
                    .map(StageAnnotation::Constant)
            },
            |name| self.callee(name, CallSite::Direct),
        )?;
        let mut type_parametric_declarations = Vec::with_capacity(def.type_params.len());
        let mut value_parametrics = Vec::with_capacity(def.value_parametrics.len());
        let mut callback_params = Vec::with_capacity(def.callback_params.len());
        for formal in def.all_parametric_bindings() {
            match formal {
                CallParametricRef::Type(name, declaration) => {
                    type_parametric_declarations.push(self.type_parametric(name, declaration)?);
                }
                CallParametricRef::Value(value) => {
                    value_parametrics.push(self.value_parametric(value)?);
                }
                CallParametricRef::Callback(callback) => {
                    callback_params.push(self.callback(callback)?);
                }
            }
        }
        if value_parametrics.len() != def.value_parametrics.len() {
            return Err("invalid argument position for block value parametric".into());
        }
        if type_parametric_declarations.len() != def.type_parametric_declarations.len()
            || type_parametric_declarations.len() != def.type_params.len()
        {
            return Err(format!(
                "invalid type parametric positions for block '{}'",
                def.name
            ));
        }
        self.timing_ports(def.clock.as_deref(), def.reset.as_deref());
        let params = self.params(&def.params, Local::Hardware)?;
        let result = self.ty(&def.result)?;
        self.region = DeclarationRegion::BlockBody;
        let statements = def
            .statements
            .iter()
            .map(|stmt| self.statement(stmt, Local::Hardware))
            .collect::<Result<_, _>>()?;
        Ok(Block {
            location: def.location.clone(),
            name: self.names.declared(&def.name),
            name_position: def.name_position,
            source: def.source.clone(),
            allowed_warnings: def.allowed_warnings.clone(),
            public: def.public,
            type_params: def.type_params.clone(),
            type_parametric_declarations,
            callback_params,
            value_parametrics,
            clock: def.clock.clone(),
            reset: def.reset.clone(),
            params,
            input_cycles: stages.inputs,
            result,
            output_cycles: stages.output,
            validity: def.validity.clone(),
            statements,
            output: self.expr(&def.output)?,
        })
    }

    fn statement(&mut self, stmt: &Stmt, local: Local) -> Result<Stmt, String> {
        Ok(match stmt {
            Stmt::ConstAssert(assertion) => Stmt::ConstAssert(self.const_assert(assertion)?),
            Stmt::Assert {
                predicate,
                label,
                position,
            } => Stmt::Assert {
                predicate: self.expr(predicate)?,
                label: label.clone(),
                position: *position,
            },
            Stmt::Reg { name, ty, reset } => {
                let record = self.record_type(ty);
                let ty = self.ty(ty)?;
                self.bind_record(name, local, record);
                Stmt::Reg {
                    name: name.clone(),
                    ty,
                    reset: reset.as_ref().map(|v| self.expr(v)).transpose()?,
                }
            }
            Stmt::Let {
                name: binding,
                ty,
                value,
                instance_name,
            } => {
                let record = self.binding_record(ty.as_ref(), value);
                let ty = self.optional_type(ty)?;
                let value = self.expr(value)?;
                // After the initializer, a rebound data name also hides a
                // same-named structural callee, just like a tuple-pattern leaf.
                let kind = if matches!(
                    self.local(&binding.name),
                    Some(Local::Hardware | Local::Lexical)
                ) {
                    Local::Lexical
                } else {
                    local
                };
                self.bind_record(&binding.name, kind, record);
                Stmt::Let {
                    instance_name: instance_name.clone(),
                    name: binding.clone(),
                    ty,
                    value,
                }
            }
            Stmt::LetPattern(binding) => Stmt::LetPattern(self.binding(binding)?),
            Stmt::Wire { name: binding, ty } => {
                let record = self.record_type(ty);
                let ty = self.ty(ty)?;
                self.bind_record(&binding.name, local, record);
                Stmt::Wire {
                    name: binding.clone(),
                    ty,
                }
            }
            Stmt::DriveWire { name, value } => Stmt::DriveWire {
                name: name.clone(),
                value: self.expr(value)?,
            },
            Stmt::Write { name, value } => Stmt::Write {
                name: name.clone(),
                value: self.expr(value)?,
            },
            Stmt::If { condition, body } => {
                if self.guard_depth >= MAX_SYNTAX_DEPTH {
                    return Err(format!("BX import guard exceeds {MAX_SYNTAX_DEPTH} levels"));
                }
                self.guard_depth += 1;
                let condition = self.expr(condition)?;
                let body = self.nested(|scope| {
                    body.iter()
                        .map(|stmt| scope.statement(stmt, local))
                        .collect()
                })?;
                self.guard_depth -= 1;
                Stmt::If { condition, body }
            }
        })
    }

    fn iterable(&mut self, iterable: &ForIterable) -> Result<ForIterable, String> {
        Ok(match iterable {
            ForIterable::Range {
                start,
                limit,
                inclusive,
            } => ForIterable::Range {
                start: self.expr(start)?,
                limit: self.expr(limit)?,
                inclusive: *inclusive,
            },
            ForIterable::Array(array) => ForIterable::Array(self.expr(array)?),
        })
    }

    fn loop_annotation(
        &mut self,
        annotation: &Option<(Type, Type)>,
    ) -> Result<Option<(Type, Type)>, String> {
        annotation
            .as_ref()
            .map(|(a, b)| Ok((self.ty(a)?, self.ty(b)?)))
            .transpose()
    }

    /// Identify a bare BX type when the caller supplied a separately parsed
    /// AST.
    fn is_type_actual(&self, expr: &Expr) -> bool {
        let Expr::Name(name) = expr else {
            return matches!(expr, Expr::TypeArgument(_));
        };
        let (head, member) = name
            .split_once("::")
            .map_or((name.as_str(), None), |(h, m)| (h, Some(m)));
        if let Some(local) = self.local(head) {
            return matches!(local, Local::TypeAlias | Local::TypeFormal) && member.is_none();
        }
        let export = match (self.names.uses.get(head), member) {
            (Some(Binding::Member(export)), None) => Some(export),
            (Some(Binding::Module(library)), Some(member)) => library.exports.get(member),
            _ => None,
        };
        export.is_some_and(|e| e.is_struct || e.can_qualify_member)
            || self.names.native_type_names.contains(name)
            || self.names.enums_or_aliases.contains(name)
            || self.names.structs.contains(name)
    }

    /// Resolve callback and type actuals at the same visibility as their
    /// annotations.
    fn call_parametrics(&mut self, name: &str, actuals: &[Expr]) -> Result<Vec<Expr>, String> {
        let kinds = self.names.parametrics(name);
        let types = actuals
            .iter()
            .map(|actual| self.is_type_actual(actual))
            .collect::<Vec<_>>();
        let mut supplied = align_call_parametrics(kinds.iter().copied(), &types)
            .filter_map(|(kind, i)| i.map(|_| kind));
        actuals
            .iter()
            .map(
                |actual| match (supplied.next(), actual.parametric_operand()) {
                    (Some(CallParametricKind::Callback), Expr::Name(callback)) => {
                        let qualified = Expr::Name(self.reference(callback, self.at)?);
                        Ok(if matches!(actual, Expr::Scope { .. }) {
                            qualified.in_parametric_braces()
                        } else {
                            qualified
                        })
                    }
                    (Some(CallParametricKind::Type), Expr::Name(ty)) => Ok(Expr::TypeArgument(
                        Type::Named(self.reference(ty, self.at)?),
                    )),
                    _ => self.expr(actual),
                },
            )
            .collect()
    }

    fn expressions(&mut self, exprs: &[Expr]) -> Result<Vec<Expr>, String> {
        exprs.iter().map(|expr| self.expr(expr)).collect()
    }

    /// Rewrite a match pattern's literals while preserving its tuple shape.
    fn match_pattern(
        &mut self,
        pattern: &MatchPattern,
        depth: usize,
    ) -> Result<MatchPattern, String> {
        if depth > MAX_SYNTAX_DEPTH {
            return Err(format!(
                "BX import pattern exceeds {MAX_SYNTAX_DEPTH} levels"
            ));
        }
        Ok(match pattern {
            MatchPattern::Wildcard => MatchPattern::Wildcard,
            MatchPattern::Binding(name) => MatchPattern::Binding(name.clone()),
            MatchPattern::Rest => MatchPattern::Rest,
            MatchPattern::Literal(value) => MatchPattern::Literal(self.expr(value)?),
            MatchPattern::Range {
                start,
                end,
                inclusive,
            } => MatchPattern::Range {
                start: self.expr(start)?,
                end: self.expr(end)?,
                inclusive: *inclusive,
            },
            MatchPattern::Tuple(fields) => MatchPattern::Tuple(
                fields
                    .iter()
                    .map(|field| self.match_pattern(field, depth + 1))
                    .collect::<Result<_, _>>()?,
            ),
        })
    }

    /// Rewrite free references without changing the binders or the shape of the
    /// expression.
    fn expr(&mut self, expr: &Expr) -> Result<Expr, String> {
        // The parser bounds expression height independently of its surrounding
        // statement guards. Both counters stay active across unrolled bodies.
        if self.expression_depth > MAX_SYNTAX_DEPTH {
            return Err(format!(
                "BX import exceeds the syntax nesting limit of {MAX_SYNTAX_DEPTH}"
            ));
        }
        self.expression_depth += 1;
        // A full-height expression can start inside an already deeply nested
        // guard.
        let result = stacker::maybe_grow(256 * 1024, 2 * 1024 * 1024, || self.expr_kind(expr));
        self.expression_depth -= 1;
        result
    }

    fn expr_kind(&mut self, expr: &Expr) -> Result<Expr, String> {
        Ok(match expr {
            Expr::Scope { statements, result } => self.nested(|scope| {
                Ok(Expr::Scope {
                    statements: statements
                        .iter()
                        .map(|statement| match statement {
                            ScopeStatement::Let(binding) => {
                                scope.binding(binding).map(ScopeStatement::Let)
                            }
                            ScopeStatement::Const(def) => {
                                let ty = scope.optional_type(&def.ty)?;
                                let value = scope.expr(&def.value)?;
                                let record = scope.binding_record(def.ty.as_ref(), &def.value);
                                scope.bind_record(&def.name, Local::Lexical, record);
                                Ok(ScopeStatement::Const(ConstDef {
                                    location: def.location.clone(),
                                    name: def.name.clone(),
                                    public: def.public,
                                    ty,
                                    value,
                                }))
                            }
                            ScopeStatement::TypeAlias(alias) => {
                                let ty = scope.ty(&alias.ty)?;
                                let record = scope.record_type(&alias.ty);
                                scope.bind_record(&alias.name, Local::TypeAlias, record);
                                Ok(ScopeStatement::TypeAlias(TypeAlias {
                                    location: alias.location.clone(),
                                    name: alias.name.clone(),
                                    public: alias.public,
                                    ty,
                                }))
                            }
                            ScopeStatement::ConstAssert(assertion) => scope
                                .const_assert(assertion)
                                .map(ScopeStatement::ConstAssert),
                            ScopeStatement::Assert {
                                position,
                                actual,
                                expected,
                                label,
                            } => Ok(ScopeStatement::Assert {
                                position: *position,
                                actual: scope.expr(actual)?,
                                expected: expected.as_ref().map(|e| scope.expr(e)).transpose()?,
                                label: label.clone(),
                            }),
                            ScopeStatement::Expression(expr) => {
                                scope.expr(expr).map(ScopeStatement::Expression)
                            }
                        })
                        .collect::<Result<_, _>>()?,
                    result: Box::new(scope.expr(result)?),
                })
            })?,
            Expr::Name(name) => {
                let reference =
                    self.reference_in_scope(name, self.value_at, ReferenceKind::Value)?;
                if reference.contains("::") && !self.names.verification_only {
                    // Qualification can remove the distinction between `_::A`
                    // and `module::_::A`. Check the original value path first.
                    crate::parser::validate_dslx_value_path(name)?;
                }
                Expr::Name(reference)
            }
            Expr::Bool(value) => Expr::Bool(*value),
            Expr::ByteString(bytes) => Expr::ByteString(bytes.clone()),
            Expr::Literal { ty, text } => Expr::Literal {
                ty: self.optional_type(ty)?,
                text: text.clone(),
            },
            Expr::TypeArgument(ty) => Expr::TypeArgument(self.ty(ty)?),
            Expr::Zero { site, ty } => {
                // A syntax-only parse of an imported zero! preserves the
                // intrinsic syntax until its template signature is known.
                if let Some(Binding::Member(export)) = self.names.uses.get("zero!")
                    && export.overrides_zero_builtin
                    && !export.parametrics.is_empty()
                    && !self.locals.contains_key("zero!")
                    && self
                        .at
                        .zip(self.names.positions.get("zero!"))
                        .is_none_or(|(at, &pos)| pos <= at)
                {
                    let actual = match ty {
                        Type::Named(name) => Expr::Name(name.clone()),
                        other => Expr::TypeArgument(other.clone()),
                    };
                    return Ok(Expr::ParametricCall {
                        site: *site,
                        name: self.callee("zero!", CallSite::Parametric)?,
                        parametrics: self.call_parametrics("zero!", &[actual])?,
                        args: Vec::new(),
                    });
                }
                // A block lambda drops the hardware scope and checks its result
                // and body as a function with the enclosing block's call
                // visibility.
                let calls_override = match self.names.zero_binding {
                    ZeroBinding::BxFunction => {
                        self.region == DeclarationRegion::BlockBody
                            || (self.region == DeclarationRegion::BlockSignature
                                && self.names.uses.contains_key("zero!"))
                    }
                    ZeroBinding::ExternOrDslx => {
                        self.region == DeclarationRegion::BlockBody
                            && self.hardware_callees.is_none()
                    }
                    ZeroBinding::Intrinsic => false,
                };
                if calls_override && !self.locals.contains_key("zero!") {
                    let native = match self.names.uses.get("zero!") {
                        Some(Binding::Dslx(alias)) => Some(alias.as_str()),
                        _ => None,
                    };
                    self.names
                        .record_reference(self.source_owner, "zero!", "zero!", native);
                }
                Expr::Zero {
                    site: *site,
                    ty: self.ty(ty)?,
                }
            }
            Expr::TypeBuiltin { name, types, args } => Expr::TypeBuiltin {
                name: name.clone(),
                types: types
                    .iter()
                    .map(|ty| self.ty(ty))
                    .collect::<Result<_, _>>()?,
                args: self.expressions(args)?,
            },
            Expr::MethodCall { site, name, args } => {
                let qualified_args = self.expressions(args)?;
                // A skipped arm or unused template may never reach type
                // checking.
                if let Some(record) = args.first().and_then(|e| self.receiver(e)) {
                    let method = Function::method_name(record, name);
                    if self.names.positions.contains_key(&method) {
                        self.names
                            .record_reference(self.source_owner, &method, &method, None);
                    }
                }
                Expr::MethodCall {
                    site: *site,
                    name: name.clone(),
                    args: qualified_args,
                }
            }
            Expr::Tuple(fields) => Expr::Tuple(self.expressions(fields)?),
            Expr::Array(items) => Expr::Array(self.expressions(items)?),
            Expr::Range {
                start,
                limit,
                inclusive,
            } => Expr::Range {
                start: Box::new(self.expr(start)?),
                limit: Box::new(self.expr(limit)?),
                inclusive: *inclusive,
            },
            Expr::ArrayLiteral {
                annotation,
                members,
                has_ellipsis,
            } => Expr::ArrayLiteral {
                annotation: annotation.as_ref().map(|ty| self.ty(ty)).transpose()?,
                members: self.expressions(members)?,
                has_ellipsis: *has_ellipsis,
            },
            Expr::Struct { name, fields, base }
            | Expr::AppliedStruct {
                name, fields, base, ..
            }
            | Expr::ParametricStruct {
                name, fields, base, ..
            }
            | Expr::TypeAppliedStruct {
                name, fields, base, ..
            }
            | Expr::MixedAppliedStruct {
                name, fields, base, ..
            } => {
                let name = self.reference(name, self.at)?;
                let fields = fields
                    .iter()
                    .map(|(name, value)| Ok((name.clone(), self.expr(value)?)))
                    .collect::<Result<_, String>>()?;
                let base = base
                    .as_deref()
                    .map(|base| {
                        self.expr(&base.value).map(|value| {
                            Box::new(StructSplat {
                                value,
                                position: base.position,
                            })
                        })
                    })
                    .transpose()?;
                match expr {
                    Expr::AppliedStruct { args, .. } => Expr::AppliedStruct {
                        name,
                        args: args.clone(),
                        fields,
                        base,
                    },
                    Expr::ParametricStruct { args, .. } => Expr::ParametricStruct {
                        name,
                        args: self.expressions(args)?,
                        fields,
                        base,
                    },
                    Expr::MixedAppliedStruct { args, .. } => Expr::MixedAppliedStruct {
                        name,
                        args: args
                            .iter()
                            .map(|arg| match arg {
                                StructArgument::Type(ty) => self.ty(ty).map(StructArgument::Type),
                                StructArgument::Value(value) => {
                                    self.expr(value).map(StructArgument::Value)
                                }
                            })
                            .collect::<Result<_, _>>()?,
                        fields,
                        base,
                    },
                    Expr::TypeAppliedStruct { args, .. } => Expr::TypeAppliedStruct {
                        name,
                        args: args
                            .iter()
                            .map(|ty| self.ty(ty))
                            .collect::<Result<_, _>>()?,
                        fields,
                        base,
                    },
                    _ => Expr::Struct { name, fields, base },
                }
            }
            Expr::Field { value, name } => Expr::Field {
                value: Box::new(self.expr(value)?),
                name: name.clone(),
            },
            Expr::Index { value, index } => Expr::Index {
                value: Box::new(self.expr(value)?),
                index: Box::new(self.expr(index)?),
            },
            Expr::StaticSlice {
                value,
                start,
                limit,
            } => Expr::StaticSlice {
                value: Box::new(self.expr(value)?),
                start: start
                    .as_ref()
                    .map(|e| self.expr(e).map(Box::new))
                    .transpose()?,
                limit: limit
                    .as_ref()
                    .map(|e| self.expr(e).map(Box::new))
                    .transpose()?,
            },
            Expr::WidthSlice {
                value,
                start,
                width,
            } => Expr::WidthSlice {
                value: Box::new(self.expr(value)?),
                start: Box::new(self.expr(start)?),
                width: match width {
                    WidthSliceType::Concrete(ty) => WidthSliceType::Concrete(self.ty(ty)?),
                    WidthSliceType::Bits { signed, bit_count } => WidthSliceType::Bits {
                        signed: Box::new(self.expr(signed)?),
                        bit_count: Box::new(self.expr(bit_count)?),
                    },
                },
            },
            Expr::Call { site, name, args }
            | Expr::MapBeforeUse {
                site, name, args, ..
            } => {
                let callee = self.callee(name, CallSite::Direct)?;
                let builtin_args = match expr {
                    Expr::MapBeforeUse { builtin_args, .. } => builtin_args.as_deref(),
                    _ => Some(args.as_slice()),
                };
                if callee == BUILTIN_MAP
                    && let Some(args) = builtin_args
                {
                    // A block may reference a function imported later in this
                    // file. Resolve the callback at the same position as a
                    // direct call.
                    let args = args
                        .iter()
                        .enumerate()
                        .map(|(index, arg)| match (index, arg) {
                            (1, Expr::Name(callback)) => {
                                Ok(Expr::Name(self.map_callback(callback)?))
                            }
                            _ => self.expr(arg),
                        })
                        .collect::<Result<_, String>>()?;
                    return Ok(Expr::Call {
                        site: *site,
                        name: callee,
                        args,
                    });
                }
                let later_dslx_map = name == "map"
                    && matches!(self.names.uses.get(name), Some(Binding::Dslx(alias)) if alias == &callee)
                    && self
                        .value_at
                        .zip(self.names.positions.get(name))
                        .is_some_and(|(at, &pos)| at < pos);
                // A root's later parametric struct can leave the builtin map
                // visible. Its named callback still resolves in callable scope.
                let local_struct_map = self.source_owner.is_some()
                    && callee == "map"
                    && self.names.structs.contains("map");
                // A later DSLX use named map can denote a function or an enum.
                // A callback visible only in callable scope requires the
                // builtin.
                if (later_dslx_map || local_struct_map)
                    && let Some([array, Expr::Name(callback)]) = builtin_args
                {
                    let callable = self.map_callback(callback)?;
                    if later_dslx_map
                        && self.reference(callback, self.value_at).as_ref() != Ok(&callable)
                    {
                        return Ok(Expr::NamedMap {
                            site: *site,
                            target: callee,
                            iterable: Box::new(ForIterable::Array(self.expr(array)?)),
                            callback: callable,
                            parametrics: Vec::new(),
                        });
                    }
                }
                if matches!(expr, Expr::MapBeforeUse { .. })
                    && (later_dslx_map || callee == BUILTIN_MAP)
                {
                    // A later native function already violates the order at
                    // the map target. A later enum selects the builtin, so the
                    // ordinary operands cannot contribute an order violation.
                    let owner = self.source_owner.take();
                    let args = self.expressions(args);
                    self.source_owner = owner;
                    Expr::MapBeforeUse {
                        site: *site,
                        name: callee,
                        args: args?,
                        builtin_args: builtin_args
                            .map(|args| self.expressions(args))
                            .transpose()?,
                    }
                } else {
                    Expr::Call {
                        site: *site,
                        name: callee,
                        args: self.expressions(args)?,
                    }
                }
            }
            Expr::ParametricCall {
                site,
                name,
                parametrics,
                args,
            } => Expr::ParametricCall {
                site: *site,
                name: self.callee(
                    name,
                    if parametrics.is_empty() {
                        // AST callers may represent a plain structural call
                        // this way.
                        CallSite::Structural
                    } else {
                        CallSite::Parametric
                    },
                )?,
                parametrics: self.call_parametrics(name, parametrics)?,
                args: self.expressions(args)?,
            },
            Expr::Map(map) => Expr::Map(Box::new(self.map(map)?)),
            Expr::NamedMap {
                site,
                target,
                iterable,
                callback,
                parametrics,
            } => Expr::NamedMap {
                site: *site,
                target: self.map_reference(target)?,
                iterable: Box::new(self.iterable(iterable)?),
                callback: self.map_callback(callback)?,
                parametrics: self.call_parametrics(callback, parametrics)?,
            },
            Expr::Unary { op, value } => Expr::Unary {
                op: *op,
                value: Box::new(self.expr(value)?),
            },
            Expr::Binary { op, left, right } => Expr::Binary {
                op: *op,
                left: Box::new(self.expr(left)?),
                right: Box::new(self.expr(right)?),
            },
            Expr::Cast { value, ty } => Expr::Cast {
                value: Box::new(self.expr(value)?),
                ty: self.ty(ty)?,
            },
            Expr::If {
                condition,
                then_value,
                else_value,
            } => Expr::If {
                condition: Box::new(self.expr(condition)?),
                then_value: Box::new(self.expr(then_value)?),
                else_value: Box::new(self.expr(else_value)?),
            },
            Expr::SelectedOperand(value) => Expr::SelectedOperand(Box::new(self.expr(value)?)),
            Expr::SelectedMatchArm(value) => Expr::SelectedMatchArm(Box::new(self.expr(value)?)),
            Expr::ConstIf {
                condition,
                then_value,
                else_value,
            } => {
                let condition = Box::new(self.expr(condition)?);
                let enclosing = std::mem::replace(&mut self.in_const_arm, true);
                let then_value = Box::new(self.expr(then_value)?);
                let else_value = Box::new(self.expr(else_value)?);
                self.in_const_arm = enclosing;
                Expr::ConstIf {
                    condition,
                    then_value,
                    else_value,
                }
            }
            Expr::Match { subject, arms } | Expr::ConstMatch { subject, arms } => {
                let subject = Box::new(self.expr(subject)?);
                let is_const = matches!(expr, Expr::ConstMatch { .. });
                let arms = arms
                    .iter()
                    .map(|arm| {
                        let patterns = arm
                            .patterns
                            .iter()
                            .map(|pattern| self.match_pattern(pattern, 1))
                            .collect::<Result<_, String>>()?;
                        let value = self.nested(|scope| {
                            for name in arm.binding_names() {
                                scope.bind(name);
                            }
                            let enclosing = scope.in_const_arm;
                            scope.in_const_arm |= is_const;
                            let value = scope.expr(&arm.value);
                            scope.in_const_arm = enclosing;
                            value
                        })?;
                        Ok(MatchArm { patterns, value })
                    })
                    .collect::<Result<_, String>>()?;
                if is_const {
                    Expr::ConstMatch { subject, arms }
                } else {
                    Expr::Match { subject, arms }
                }
            }
            Expr::For(fold) => Expr::For(Box::new(self.fold(fold)?)),
            Expr::UnrollFor(fold) => Expr::UnrollFor(Box::new(self.unrolled_fold(fold)?)),
            Expr::UnrollMap(map) => {
                let iterable = self.iterable(&map.iterable)?;
                let element = copy_pattern(&map.element, 0)?;
                let (body, result) = self.nested(|scope| {
                    scope.bind_pattern(&element);
                    scope.unrolled_body(&map.body, &map.result)
                })?;
                Expr::UnrollMap(Box::new(UnrollMap {
                    element,
                    iterable,
                    body,
                    body_spans: map.body_spans.clone(),
                    result,
                }))
            }
        })
    }

    /// The map element is visible in the result annotation and body.
    fn map(&mut self, map: &MapExpr) -> Result<MapExpr, String> {
        let target = self.map_reference(&map.target)?;
        let iterable = self.iterable(&map.iterable)?;
        let parameter_type = self.optional_type(&map.parameter_type)?;
        let outer_hardware = self.hardware_callees.take();
        let (result_type, body) = self.nested(|scope| {
            scope.bind(&map.parameter);
            Ok((
                scope.optional_type(&map.result_type)?,
                scope.expr(&map.body)?,
            ))
        })?;
        self.hardware_callees = outer_hardware;
        Ok(MapExpr {
            target,
            iterable,
            parameter: map.parameter.clone(),
            parameter_type,
            result_type,
            body,
        })
    }

    /// Resolve loop inputs outside the body and callback annotations in binder
    /// order.
    fn fold(&mut self, fold: &ForLoop) -> Result<ForLoop, String> {
        let counted_annotation = match &fold.syntax {
            ForSyntax::Counted(annotation) => self.loop_annotation(annotation)?,
            ForSyntax::Callback(_) => None,
        };
        let iterable = self.iterable(&fold.iterable)?;
        let seed = self.expr(&fold.seed)?;
        let element = copy_pattern(&fold.element, 0)?;
        let accumulator = copy_pattern(&fold.accumulator, 0)?;
        let outer_hardware = self.hardware_callees;
        let qualified = self.nested(|scope| {
            let syntax = match &fold.syntax {
                ForSyntax::Counted(_) => {
                    scope.bind_pattern(&element);
                    scope.bind_pattern(&accumulator);
                    ForSyntax::Counted(counted_annotation)
                }
                ForSyntax::Callback(cb) => {
                    scope.hardware_callees = None;
                    let accumulator_type = scope.optional_type(&cb.accumulator_type)?;
                    scope.bind_pattern(&accumulator);
                    let element_type = scope.optional_type(&cb.element_type)?;
                    scope.bind_pattern(&element);
                    ForSyntax::Callback(FoldCallback {
                        reverse: cb.reverse,
                        accumulator_type,
                        element_type,
                        result_type: scope.optional_type(&cb.result_type)?,
                    })
                }
            };
            Ok((syntax, scope.expr(&fold.body)?))
        });
        self.hardware_callees = outer_hardware;
        let (syntax, body) = qualified?;
        Ok(ForLoop {
            element,
            accumulator,
            syntax,
            iterable,
            body,
            seed,
        })
    }

    /// Resolve an unrolled body's statements in source order before its result.
    fn unrolled_fold(&mut self, fold: &UnrollFor) -> Result<UnrollFor, String> {
        let annotation = self.loop_annotation(&fold.annotation)?;
        let iterable = self.iterable(&fold.iterable)?;
        let seed = self.expr(&fold.seed)?;
        let element = copy_pattern(&fold.element, 0)?;
        let accumulator = copy_pattern(&fold.accumulator, 0)?;
        let (body, result) = self.nested(|scope| {
            scope.bind_pattern(&element);
            scope.bind_pattern(&accumulator);
            scope.unrolled_body(&fold.body, &fold.result)
        })?;
        Ok(UnrollFor {
            element,
            accumulator,
            annotation,
            iterable,
            body,
            body_spans: fold.body_spans.clone(),
            result,
            seed,
        })
    }

    /// Qualify each local initializer before making its pattern visible.
    fn unrolled_body(&mut self, body: &[Stmt], result: &Expr) -> Result<(Vec<Stmt>, Expr), String> {
        let statements = body
            .iter()
            .map(|stmt| self.statement(stmt, Local::Lexical))
            .collect::<Result<_, _>>()?;
        Ok((statements, self.expr(result)?))
    }
}

/// Clone a binding pattern within the syntax nesting limit.
fn copy_pattern(pattern: &BindingPattern, depth: usize) -> Result<BindingPattern, String> {
    if depth > MAX_SYNTAX_DEPTH {
        return Err(format!(
            "BX import pattern exceeds {MAX_SYNTAX_DEPTH} levels"
        ));
    }
    Ok(match pattern {
        BindingPattern::Name(name) => BindingPattern::Name(name.clone()),
        BindingPattern::Rest => BindingPattern::Rest,
        BindingPattern::Struct { .. } => {
            return Err("struct pattern requires a top-level let binding".into());
        }
        BindingPattern::Tuple(fields) => BindingPattern::Tuple(
            fields
                .iter()
                .map(|field| copy_pattern(field, depth + 1))
                .collect::<Result<_, _>>()?,
        ),
    })
}
