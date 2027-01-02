// SPDX-License-Identifier: Apache-2.0

//! Parse the module declarations needed to resolve imported DSLX types.

use std::collections::{BTreeMap, BTreeSet};

use super::{
    CallArgumentGrammar, Dialect, ExpressionGrammar, MAX_SYNTAX_DEPTH, NameKind, Parser,
    TemplateBinding, Token, ValueContext, fixed_width, is_dslx_member_name, is_use_identifier, lex,
    parse_written_concrete_type,
};
use crate::ast::{Located, LocationError, Param, SourcePosition, Type};

/// Names, types, and import bindings written in one DSLX source module.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DslxOutline {
    /// Local import binding to the full dotted module subject.
    pub imports: BTreeMap<String, String>,
    /// Full paths of the leaves selected by DSLX use trees.
    pub uses: Vec<Vec<String>>,
    pub declarations: BTreeMap<String, OutlineDecl>,
    /// Public functions and constants, including functions with no return
    /// annotation.
    pub public_values: BTreeSet<String>,
    /// Directly declared public functions, including implicit unit results.
    pub public_functions: BTreeSet<String>,
    /// Ordered formal annotations for public functions with explicit bindings.
    pub function_parametrics: BTreeMap<String, Vec<OutlineFunctionParametric>>,
    /// Explicit function return annotations in their declaration scope.
    pub functions: BTreeMap<String, OutlineType>,
}

/// A parametric formal and its written annotation in the declaring module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutlineFunctionParametric {
    pub name: String,
    pub ty: OutlineType,
}

/// A binding in a written DSLX signature, including its original type or
/// value default. Native AST printing can replace lambdas with generated
/// closure declarations that do not exist in the source module.
pub(crate) struct WrittenParametric {
    pub(crate) name: String,
    pub(crate) ty: OutlineType,
    pub(crate) default_expr: Option<String>,
}

/// A struct's ordered formals and the boundary immediately following its
/// declaration, where witnesses have access to the same module bindings.
pub(crate) struct WrittenStructTemplate {
    pub(crate) formals: Vec<WrittenParametric>,
    pub(crate) declaration_end: usize,
}

/// Data parameters and the source boundary for a public DSLX function template.
pub(crate) struct WrittenFunctionSignature {
    pub(crate) params: Option<Vec<(String, OutlineType)>>,
    pub(crate) defaults: Vec<Option<String>>,
    pub(crate) declaration_end: usize,
}

/// A module-level DSLX type declaration and its visibility.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutlineDecl {
    pub public: bool,
    /// The declaration has its own explicit parametric bindings.
    pub parametric: bool,
    pub kind: OutlineKind,
}

impl OutlineDecl {
    /// DSLX can declare `self`, but a qualified reference requires an
    /// identifier.
    pub(crate) fn has_public_spelling(&self, name: &str) -> bool {
        self.public && is_use_identifier(name)
    }

    pub(crate) fn is_public_struct_template(&self, name: &str) -> bool {
        self.parametric
            && self.has_public_spelling(name)
            && matches!(self.kind, OutlineKind::Struct { .. })
    }
}

/// Type declarations and ordered members as written, before typechecking.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutlineKind {
    Struct {
        fields: Vec<(String, OutlineType)>,
    },
    /// A struct named by a DSLX fuzz-domain attribute. Its fields are derived
    /// by the native frontend.
    GeneratedStruct,
    Enum {
        underlying: Option<OutlineType>,
        members: Vec<(String, String)>,
    },
    Alias(OutlineType),
    /// A declaration such as a proc or semantic sum outside BX value types.
    Opaque,
}

/// A written type and the structure needed to follow its nominal leaves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutlineType {
    /// Original source between the first and last tokens of the annotation.
    pub syntax: String,
    pub shape: OutlineShape,
}

/// Written names and aggregate components. DSLX evaluates concrete widths,
/// array sizes and parametric bindings when the module is checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutlineShape {
    Name(Vec<String>),
    Array(Box<OutlineType>),
    Tuple(Vec<OutlineType>),
    Other,
}

/// A written type and the token of its final nominal path component, if any.
struct ParsedAnnotation {
    ty: OutlineType,
    name: Option<usize>,
}

/// Parse a DSLX outline with source locations. Within functions and constants,
/// retain references in the expression grammar shared with BX. Other DSLX
/// syntax remains opaque and cannot prevent outlining later declarations.
pub fn parse_dslx_outline_with_locations(
    source: &str,
) -> Result<Located<DslxOutline>, LocationError> {
    let mut parser = Parser::with_locations(source, Dialect::Dslx)?;
    let value = parse_outline_with_functions(&mut parser, |_, _, _, _| {}, None);
    parser.finish_locations(value)
}

/// Parse declaration syntax while retaining expressions for DSLX to evaluate.
/// Function bodies are skipped as balanced tokens in the same source snapshot.
pub fn parse_dslx_outline(source: &str) -> Result<DslxOutline, String> {
    parse_outline_with_functions(&mut outline_parser(source)?, |_, _, _, _| {}, None)
}

/// Declaration metadata used to resolve imported constructors and patterns.
#[derive(Default)]
pub(crate) struct ImportedTypeDeclarations {
    /// Attributes, items, or import spellings that the Rust import
    /// checker does not validate. This includes private and skipped items.
    pub(crate) needs_native_items: bool,
    /// Dispatch or control flow that can change across specializations.
    pub(crate) has_specialized_dispatch: bool,
    /// Written imports and concrete types, in lexical binding order.
    pub(crate) items: Vec<ConcreteTypeItem>,
    /// First namespace collision, for use once the whole graph's syntax is
    /// supported.
    pub(crate) duplicate_binding: Option<(String, SourcePosition)>,
    pub(crate) sums: BTreeSet<String>,
    pub(crate) struct_parametrics: BTreeMap<String, WrittenStructTemplate>,
    pub(crate) function_signatures: BTreeMap<String, WrittenFunctionSignature>,
    /// Bit conversions available from each struct's derive list.
    pub(crate) bit_derives: BTreeMap<String, BitDerives>,
}

impl ImportedTypeDeclarations {
    /// Record the binding before the public outline updates its name index.
    fn record_item(&mut self, outline: &DslxOutline, item: ConcreteTypeItem) {
        if self.duplicate_binding.is_none()
            && (outline.imports.contains_key(&item.name)
                || outline.declarations.contains_key(&item.name))
        {
            self.duplicate_binding = Some((item.name.clone(), item.position));
        }
        self.items.push(item);
    }

    /// Include every dependency even when two ordinary imports bind the same
    /// name.
    pub(crate) fn import_subjects(&self) -> impl Iterator<Item = &str> {
        self.items.iter().filter_map(|item| match &item.binding {
            ConcreteTypeBinding::Import(subject) => Some(subject.as_str()),
            _ => None,
        })
    }
}

/// One binding introduced by a concrete DSLX module. Unsupported declarations
/// mark the whole module for native checking.
pub(crate) struct ConcreteTypeItem {
    pub(crate) name: String,
    pub(crate) position: SourcePosition,
    pub(crate) public: bool,
    pub(crate) binding: ConcreteTypeBinding,
}

/// Written imports and value types whose syntax the Rust checker understands.
pub(crate) enum ConcreteTypeBinding {
    Import(String),
    Alias(Type),
    Struct(Vec<Param>),
}

impl ConcreteTypeBinding {
    fn parse(kind: &OutlineKind) -> Option<Self> {
        let parse = |annotation: &OutlineType| {
            parse_written_concrete_type(&annotation.syntax).filter(supported_type)
        };
        match kind {
            OutlineKind::Alias(annotation) => Some(Self::Alias(parse(annotation)?)),
            OutlineKind::Struct { fields } => {
                let mut names = BTreeSet::new();
                let mut params = Vec::with_capacity(fields.len());
                for (name, annotation) in fields {
                    // DSLX accepts multiple members with the same name. Use
                    // its checker for such declarations and their projections.
                    if !(is_use_identifier(name) || name == "self") || !names.insert(name) {
                        return None;
                    }
                    params.push(Param {
                        location: Default::default(),
                        name: name.clone(),
                        ty: parse(annotation)?,
                    });
                }
                Some(Self::Struct(params))
            }
            _ => None,
        }
    }
}

/// Only concrete structural types and ordinary DSLX names belong to this
/// checker. The native frontend owns its implicit types and their feature
/// gates.
fn supported_type(ty: &Type) -> bool {
    match ty {
        Type::Bits { .. } | Type::Bool => true,
        Type::Array { element, .. } => supported_type(element),
        Type::Tuple(fields) => fields.iter().all(supported_type),
        // Modules with feature attributes already require native checking.
        // In ordinary modules, names such as Source resolve lexically.
        Type::Named(name) => name.split("::").all(is_use_identifier),
        _ => false,
    }
}

/// Whether the builtin alone supplies a struct's conversion or DSLX must
/// resolve the trait list for the concrete receiver.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ToBitsDerive {
    Builtin,
    CheckNative,
}

/// Bit conversions that BX can supply for a reflected DSLX declaration.
#[derive(Clone, Copy, Default)]
pub(crate) struct BitDerives {
    pub(crate) to_bits: Option<ToBitsDerive>,
    pub(crate) from_bits: bool,
}

impl BitDerives {
    /// The pinned compiler accepts FromBits in declarations but cannot
    /// instantiate it. BX can decode layouts when all traits are known.
    fn from_list(args: &[Token<'_>]) -> Option<Self> {
        let builtin = args
            .iter()
            .all(|t| matches!(t.text, "," | "ToBits" | "FromBits"));
        let to_bits = args
            .iter()
            .any(|t| t.text == "ToBits")
            .then_some(if builtin {
                ToBitsDerive::Builtin
            } else {
                // DSLX can resolve other traits such as module-local markers.
                ToBitsDerive::CheckNative
            });
        let from_bits = builtin && args.iter().any(|t| t.text == "FromBits");
        (to_bits.is_some() || from_bits).then_some(Self { to_bits, from_bits })
    }

    /// A handwritten function conflicts with the whole derive list. Ignore
    /// names in nested scopes such as function-local type aliases.
    fn conflicts(self, tokens: &[Token<'_>]) -> bool {
        let mut braces = 0;
        tokens.windows(2).any(|pair| {
            match pair[0].text {
                "{" => braces += 1,
                "}" => braces -= 1,
                "fn" | "type" | "const" if braces == 1 => {
                    return self.to_bits.is_some() && pair[1].text == "to_bits"
                        || self.from_bits && pair[1].text == "from_bits";
                }
                _ => { /* Other tokens neither open scopes nor declare members. */ }
            }
            false
        })
    }
}

pub(crate) fn outline_import(
    source: &str,
    declarations: &mut ImportedTypeDeclarations,
) -> Result<DslxOutline, String> {
    parse_outline_with_functions(
        &mut outline_parser(source)?,
        |_, _, _, _| {},
        Some(declarations),
    )
}

/// Original declaration tokens for a checked DSLX function. Defaults and
/// signature types can contain calls that affect its calling convention.
pub(crate) struct DslxFunctionTokens<'s> {
    pub(crate) bindings: Vec<Token<'s>>,
    pub(crate) signature: Vec<Token<'s>>,
    pub(crate) body: Vec<Token<'s>>,
}

/// Index the original tokens of top-level functions on the diagnostic
/// path.
pub(crate) fn dslx_function_tokens(
    source: &str,
) -> Result<BTreeMap<String, DslxFunctionTokens<'_>>, String> {
    let mut functions = BTreeMap::new();
    let mut ambiguous = false;
    parse_outline_with_functions(
        &mut outline_parser(source)?,
        |name, bindings, signature, body| {
            let tokens = DslxFunctionTokens {
                bindings: bindings.to_vec(),
                signature: signature.to_vec(),
                body: body.to_vec(),
            };
            ambiguous |= functions.insert(name.to_owned(), tokens).is_some();
        },
        None,
    )?;
    if ambiguous {
        return Err("multiple DSLX source declarations for one function name".into());
    }
    Ok(functions)
}

/// Copy a public function's binding and parameter declarations for a type
/// witness that returns one operand under the original inference constraints.
pub(crate) fn argument_identity(
    source: &str,
    function: &str,
    index: usize,
    witness_name: &str,
) -> Result<(String, OutlineType), String> {
    let functions = dslx_function_tokens(source)?;
    let declaration = functions
        .get(function)
        .ok_or("missing DSLX function declaration")?;
    let start = declaration
        .bindings
        .first()
        .or(declaration.signature.first())
        .ok_or("missing DSLX function signature")?
        .start;
    let end = declaration
        .signature
        .last()
        .ok_or("missing DSLX function parameters")?;
    let mut p = outline_parser(&source[start..end.start + end.text.len()])?;
    let bindings = p.outline_bindings(None)?;
    p.expect("(")?;
    let params = p.list(")", |p| {
        let name = p.tokens[p.pos];
        p.outline_identifier()?;
        p.expect(":")?;
        Ok((name, p.outline_type(&bindings)?))
    })?;
    let (name, annotation) = params
        .get(index)
        .ok_or("missing native argument annotation")?;
    let mut signature = p.outline_syntax(0);
    // A discarded parameter can still constrain another operand. Give it a
    // fresh binding when this witness needs to return it.
    let mut value_name = format!("{witness_name}_value");
    let name = if name.text == "_" {
        while p.tokens.iter().any(|t| t.text == value_name) {
            value_name.push('_');
        }
        signature.replace_range(name.start..name.start + 1, &value_name);
        &value_name
    } else {
        name.text
    };
    Ok((
        format!(
            "pub fn {witness_name}{signature} -> {} {{ {name} }}",
            annotation.syntax
        ),
        annotation.clone(),
    ))
}

fn outline_parser(source: &str) -> Result<Parser<'_>, String> {
    Ok(outline_from_tokens(
        source,
        lex(source, Dialect::Dslx, None)?,
    ))
}

/// The outline skips bodies and does not need the BX declaration pre-scan.
pub(super) fn outline_from_tokens<'s>(source: &'s str, tokens: Vec<Token<'s>>) -> Parser<'s> {
    Parser {
        retain_sources: false,
        needs_body_source: false,
        source,
        last_error: Default::default(),
        diagnostic_body_spans: None,
        locations: None,
        diagnostic_source: None,
        dialect: Dialect::Dslx,
        tokens,
        saved_angle_tokens: None,
        pos: 0,
        position_cursor: (0, super::SOURCE_START),
        depth: 0,
        dslx_type_display: false,
        value_context: ValueContext::Block,
        forward_callables: false,
        instance_names: None,
        assertion_labels: Default::default(),
        in_function_body: false,
        test_function: None,
        expression_grammar: ExpressionGrammar::Block,
        in_subscript: false,
        forward_function_types: BTreeSet::new(),
        dependent_types: false,
        callable_templates: Default::default(),
        type_structs: Default::default(),
        qualified_heads: Default::default(),
        literal_type_heads: Default::default(),
        overwritten_literal_types: Default::default(),
        visible_names: Default::default(),
        match_module_names: BTreeSet::new(),
        literal_type_context: super::LiteralTypeContext::Live,
        allow_static_slices: false,
        module_shadows_block_map: false,
        forward_map_import: false,
        native_map_import: false,
    }
}

fn parse_outline_with_functions<'s>(
    parser: &mut Parser<'s>,
    mut visit: impl FnMut(&str, &[Token<'s>], &[Token<'s>], &[Token<'s>]),
    mut imported: Option<&mut ImportedTypeDeclarations>,
) -> Result<DslxOutline, String> {
    if let Some(imported) = &mut imported {
        // XLS can revisit old loop expansions or retain edges from other
        // const branches. Include defaults and skipped function bodies.
        imported.has_specialized_dispatch = parser.tokens.windows(2).any(|pair| {
            matches!(pair[0].text, "impl" | "derive" | "unroll_for!")
                || (pair[0].text == "const" && matches!(pair[1].text, "for" | "if" | "match"))
        });
    }
    let mut module = DslxOutline::default();
    let mut uses = Vec::new();
    let mut pending_domain = None;
    let mut pending_derives = None;
    let mut local_to_bits_trait = false;
    let mut local_from_bits_trait = false;
    while !parser.peek(0).is_empty() {
        let start = parser.pos;
        if parser.eat("#") {
            if let Some(imported) = &mut imported {
                imported.needs_native_items = true;
            }
            let inner = parser.eat("!");
            let bracket = parser.pos;
            if !inner
                && parser.peek(1) == "fuzz_domain"
                && parser.peek(2) == "("
                && parser.peek(4) == ")"
                && parser.peek(5) == "]"
            {
                pending_domain = fuzz_domain_name(parser.peek(3));
            }
            parser.outline_group("[")?;
            if !inner {
                parser.record_attribute(start);
            }
            if !inner
                && let [_, kind, open, args @ .., close, _] = &parser.tokens[bracket..parser.pos]
                && kind.text == "derive"
                && open.text == "("
                && close.text == ")"
            {
                pending_derives = BitDerives::from_list(args);
            }
            continue;
        }
        let domain = pending_domain.take();
        let derives = pending_derives.take();
        let public = parser.eat("pub");
        let declaration_position = parser.position_at(parser.tokens[parser.pos].start);
        if let Some(imported) = &mut imported {
            imported.needs_native_items |= !matches!(parser.peek(0), "type" | "struct" | "import")
                || (public && parser.peek(0) == "import");
        }
        match parser.peek(0) {
            "import" => {
                parser.pos += 1;
                let path_start = parser.pos;
                // An unfinished path or alias is not a use of a local name.
                let component = |p: &mut Parser<'_>| {
                    p.outline_identifier()
                        .inspect_err(|_| p.record_unparsed_since(path_start))
                };
                let mut parts = vec![component(parser)?];
                while parser.eat(".") {
                    parts.push(component(parser)?);
                }
                let path_end = parser.pos;
                let binding = if parser.eat("as") {
                    component(parser)?
                } else {
                    parts.last().unwrap().clone()
                };
                let binding_start = parser.pos - 1;
                parser
                    .expect(";")
                    .inspect_err(|_| parser.record_unparsed_since(path_start))?;
                parser.record_import(binding_start, path_start, path_end);
                parser.outline_import_grammar(&binding, start);
                let subject = parts.join(".");
                if let Some(imported) = &mut imported {
                    imported.needs_native_items |= !is_use_identifier(&binding)
                        || !parts.iter().all(|part| is_use_identifier(part));
                    imported.record_item(
                        &module,
                        ConcreteTypeItem {
                            name: binding.clone(),
                            position: declaration_position,
                            public,
                            binding: ConcreteTypeBinding::Import(subject.clone()),
                        },
                    );
                }
                module.imports.insert(binding, subject);
            }
            "use" => {
                parser.pos += 1;
                let first = uses.len();
                parser.use_tree(&mut uses, None)?;
                parser.expect(";")?;
                for name in uses[first..].iter().filter_map(|path| path.binding()) {
                    parser.outline_import_grammar(name, start);
                }
            }
            "type" | "struct" | "enum" | "proc" | "fn" => {
                let keyword = parser.peek(0);
                parser.pos += 1;
                let id = parser.pos;
                let name = parser.outline_identifier()?;
                let bindings_start = parser.pos;
                if matches!(keyword, "type" | "struct")
                    && parser.peek(0) == "<"
                    && let Some(imported) = &mut imported
                {
                    imported.needs_native_items = true;
                }
                let mut formals = Vec::new();
                let bindings = parser.outline_bindings(
                    (public && (keyword == "fn" || (keyword == "struct" && imported.is_some())))
                        .then_some(&mut formals),
                )?;
                if keyword != "proc" {
                    parser.begin_item(start, id, public);
                }
                let kind = match keyword {
                    "type" => {
                        parser.expect("=")?;
                        let annotation = parser.outline_annotation(&bindings)?;
                        parser.record_signature(annotation.name);
                        parser.expect(";")?;
                        // Later value expressions can use this alias as the
                        // type of a literal, e.g. `Byte:1`.
                        if parser.locations.is_some() {
                            parser.literal_type_heads.insert(name.clone());
                            parser
                                .visible_names
                                .insert(name.clone(), NameKind::ModuleType);
                        }
                        OutlineKind::Alias(annotation.ty)
                    }
                    "struct" => {
                        if let (Some(derives), Some(imported)) = (derives, &mut imported) {
                            imported.bit_derives.insert(name.clone(), derives);
                        }
                        parser.record_signature(None);
                        parser.expect("{")?;
                        let fields = parser.list("}", |p| {
                            let start = p.pos;
                            let field = p.outline_identifier()?;
                            p.expect(":")?;
                            let annotation = p.outline_annotation(&bindings)?;
                            p.record_member(start, annotation.name);
                            Ok((field, annotation.ty))
                        })?;
                        if let Some(domain) = domain
                            && bindings.is_empty()
                        {
                            module.declarations.insert(
                                domain,
                                OutlineDecl {
                                    public,
                                    parametric: false,
                                    kind: OutlineKind::GeneratedStruct,
                                },
                            );
                        }
                        OutlineKind::Struct { fields }
                    }
                    "enum" => {
                        let kind = parser.outline_enum(&bindings)?;
                        if matches!(kind, OutlineKind::Opaque)
                            && let Some(imported) = &mut imported
                        {
                            imported.sums.insert(name.clone());
                        }
                        kind
                    }
                    "fn" => {
                        let mut defaults = Vec::new();
                        if public {
                            module.public_values.insert(name.clone());
                            module.public_functions.insert(name.clone());
                            if !formals.is_empty() {
                                let mut annotations = Vec::with_capacity(formals.len());
                                for formal in formals {
                                    annotations.push(OutlineFunctionParametric {
                                        name: formal.name,
                                        ty: formal.ty,
                                    });
                                    defaults.push(formal.default_expr);
                                }
                                module
                                    .function_parametrics
                                    .insert(name.clone(), annotations);
                            }
                        }
                        let signature_start = parser.pos;
                        let scope = parser.scope_mark();
                        let capture =
                            imported.is_some() && module.function_parametrics.contains_key(&name);
                        let params = parser.outline_function_parameters(&bindings, capture)?;
                        let result = parser
                            .eat("->")
                            .then(|| parser.outline_annotation(&bindings))
                            .transpose()?;
                        let body_start = parser.pos;
                        parser.record_signature(
                            result.as_ref().and_then(|annotation| annotation.name),
                        );
                        let body = parser.outline_function_body(&bindings, params.as_deref());
                        parser.close_scope(scope);
                        body?;
                        parser.finish_item();
                        if parser.locations.is_some() {
                            // Later calls to a written `fold` or `decode` use
                            // ordinary argument syntax, not a builtin form.
                            parser
                                .visible_names
                                .insert(name.clone(), NameKind::ModuleValue);
                            if !bindings.is_empty() {
                                parser.callable_templates.insert(
                                    name.clone(),
                                    TemplateBinding::local(
                                        parser.tokens[id].start,
                                        CallArgumentGrammar::Mixed,
                                    ),
                                );
                            }
                        }
                        if let Some(imported) = &mut imported
                            && capture
                        {
                            let close = parser.tokens[parser.pos - 1];
                            imported.function_signatures.insert(
                                name.clone(),
                                WrittenFunctionSignature {
                                    params,
                                    defaults,
                                    declaration_end: close.start + close.text.len(),
                                },
                            );
                        }
                        visit(
                            &name,
                            &parser.tokens[bindings_start..signature_start],
                            &parser.tokens[signature_start..body_start],
                            &parser.tokens[body_start..parser.pos],
                        );
                        if let Some(result) = result {
                            module.functions.insert(name, result.ty);
                        }
                        continue;
                    }
                    "proc" => {
                        parser.skip_outline_item(true)?;
                        OutlineKind::Opaque
                    }
                    _ => unreachable!(),
                };
                parser.finish_item();
                let declaration = OutlineDecl {
                    public,
                    parametric: !bindings.is_empty(),
                    kind,
                };
                if let Some(imported) = &mut imported
                    && declaration.is_public_struct_template(&name)
                {
                    let close = parser.tokens[parser.pos - 1];
                    imported.struct_parametrics.insert(
                        name.clone(),
                        WrittenStructTemplate {
                            formals,
                            declaration_end: close.start + close.text.len(),
                        },
                    );
                }
                if let Some(imported) = &mut imported
                    && !imported.needs_native_items
                {
                    if is_use_identifier(&name)
                        && let Some(binding) = ConcreteTypeBinding::parse(&declaration.kind)
                    {
                        imported.record_item(
                            &module,
                            ConcreteTypeItem {
                                name: name.clone(),
                                position: declaration_position,
                                public,
                                binding,
                            },
                        );
                    } else {
                        imported.needs_native_items = true;
                    }
                }
                module.declarations.insert(name, declaration);
            }
            "impl" => {
                parser.pos += 1;
                let owner = parser.outline_identifier()?;
                if parser.peek(0) == "<" {
                    parser.outline_group("<")?;
                }
                let start = parser.pos;
                parser.skip_outline_item(true)?;
                if let Some(imported) = &mut imported
                    && let Some(derives) = imported.bit_derives.get(&owner)
                    && derives.conflicts(&parser.tokens[start..parser.pos])
                {
                    imported.bit_derives.remove(&owner);
                }
            }
            "trait" => {
                local_to_bits_trait |= parser.peek(1) == "ToBits";
                local_from_bits_trait |= parser.peek(1) == "FromBits";
                parser.skip_outline_item(true)?;
            }
            "const" => {
                parser.pos += 1;
                let id = parser.pos;
                let name = parser.outline_identifier()?;
                parser.begin_item(start, id, public);
                if public {
                    module.public_values.insert(name);
                }
                // Source tracking must not require all DSLX annotations or
                // expressions to be supported by the shared value grammar.
                let mut type_name = None;
                if parser.locations.is_some() && parser.eat(":") {
                    let start = parser.pos;
                    match parser.outline_annotation(&BTreeSet::new()) {
                        Ok(annotation) => type_name = annotation.name,
                        Err(_) => parser.pos = start,
                    }
                }
                parser.outline_constant_value(id)?;
                parser.record_signature_at(parser.pos - 1, type_name);
                parser.finish_item();
            }
            "const_assert!" => parser.skip_outline_item(false)?,
            _ => return Err(parser.error("expected a DSLX module declaration")),
        }
    }
    // Native trait lookup checks named traits of the declaring module before
    // builtin stubs, independent of source order. A use or import alias does
    // not declare a trait.
    if let Some(imported) = imported {
        for derives in imported.bit_derives.values_mut() {
            if local_to_bits_trait && derives.to_bits.is_some()
                || local_from_bits_trait && derives.from_bits
            {
                derives.to_bits = derives.to_bits.map(|_| ToBitsDerive::CheckNative);
                derives.from_bits = false;
            }
        }
    }
    module.uses = uses.into_iter().map(|path| path.components).collect();
    Ok(module)
}

/// DSLX accepts arbitrary strings for derived fuzz-domain names. Keep the
/// decoded names that can be selected by a DSLX identifier. Of the string
/// escapes, only hex, Unicode, and a quoted prime can produce such a name.
fn fuzz_domain_name(token: &str) -> Option<String> {
    let raw = token.strip_prefix('"')?.strip_suffix('"')?;
    let mut chars = raw.chars();
    let mut name = String::new();
    while let Some(c) = chars.next() {
        let c = if c == '\\' {
            match chars.next()? {
                '\'' => '\'',
                'x' => {
                    let value = chars.next()?.to_digit(16)? * 16 + chars.next()?.to_digit(16)?;
                    char::from_u32(value)?
                }
                'u' => {
                    let (digits, rest) = chars.as_str().strip_prefix('{')?.split_once('}')?;
                    if digits.is_empty()
                        || digits.len() > 6
                        || !digits.bytes().all(|b| b.is_ascii_hexdigit())
                    {
                        return None;
                    }
                    chars = rest.chars();
                    char::from_u32(u32::from_str_radix(digits, 16).ok()?)?
                }
                _ => return None,
            }
        } else {
            c
        };
        name.push(c);
    }
    is_use_identifier(&name).then_some(name)
}

impl Parser<'_> {
    /// A located body can call an import without knowing its signature.
    /// Allow commas in nested calls such as `f(g<N, M>(x))`.
    fn outline_import_grammar(&mut self, name: &str, start: usize) {
        if self.locations.is_some() {
            self.visible_names
                .insert(name.to_owned(), NameKind::ModuleValue);
            // An unknown signature permits template syntax, but isn't
            // evidence that a slice bound in x[START:LIMIT] names a type.
            self.callable_templates.insert(
                name.to_owned(),
                TemplateBinding {
                    direct: Some((self.tokens[start].start, CallArgumentGrammar::Mixed)),
                    members: None,
                    may_be_bx_member: false,
                },
            );
        }
    }

    fn outline_identifier(&mut self) -> Result<String, String> {
        self.take_identifier(is_dslx_member_name)
    }

    /// Copy the exact source of consumed tokens, including internal trivia.
    fn outline_syntax(&self, start: usize) -> String {
        let last = self.tokens[self.pos - 1];
        self.source[self.tokens[start].start..last.start + last.text.len()].to_owned()
    }

    /// Skip a delimited group without parsing executable expressions. Angles
    /// nest only in type-argument context, never inside a dimension or body.
    fn outline_group(&mut self, open: &str) -> Result<(), String> {
        let close = match open {
            "(" => ")",
            "[" => "]",
            "{" => "}",
            "<" => ">",
            _ => unreachable!(),
        };
        self.expect(open)?;
        let mut pending = vec![close];
        while let Some(&expected) = pending.last() {
            let token = self.peek(0);
            if token == expected {
                pending.pop();
            } else {
                match token {
                    "(" => pending.push(")"),
                    "[" => pending.push("]"),
                    "{" => pending.push("}"),
                    "<" if expected == ">" => pending.push(">"),
                    "" | ")" | "]" | "}" => {
                        return Err(self.error(&format!("expected '{expected}'")));
                    }
                    _ => { /* Other tokens cannot close this group. */ }
                }
            }
            self.pos += 1;
        }
        Ok(())
    }

    /// Parametric bindings shadow module-level names in annotations.
    fn outline_bindings(
        &mut self,
        mut formals: Option<&mut Vec<WrittenParametric>>,
    ) -> Result<BTreeSet<String>, String> {
        let mut names = BTreeSet::new();
        if self.eat("<") {
            self.list(">", |p| {
                let name = p.outline_identifier()?;
                p.expect(":")?;
                if let Some(formals) = &mut formals {
                    let start = p.pos;
                    let ty = match p.outline_type(&names) {
                        Ok(ty) if matches!(p.peek(0), "=" | "," | ">") => ty,
                        _ => {
                            // Preserve annotations outside the nominal-value
                            // grammar,
                            // including function types. DSLX checks them when
                            // used.
                            p.pos = start;
                            while !matches!(p.peek(0), "=" | "," | ">") {
                                p.skip_binding_token()?;
                            }
                            if p.pos == start {
                                return Err(p.error("expected a parametric binding type"));
                            }
                            OutlineType {
                                syntax: p.outline_syntax(start),
                                shape: OutlineShape::Other,
                            }
                        }
                    };
                    let default_expr = if p.eat("=") {
                        let start = p.pos;
                        while !matches!(p.peek(0), "," | ">") {
                            p.skip_binding_token()?;
                        }
                        if p.pos == start {
                            return Err(p.error("expected a parametric binding default"));
                        }
                        Some(p.outline_syntax(start))
                    } else {
                        None
                    };
                    formals.push(WrittenParametric {
                        name: name.clone(),
                        ty,
                        default_expr,
                    });
                }
                names.insert(name);
                while !matches!(p.peek(0), "," | ">") {
                    p.skip_binding_token()?;
                }
                Ok(())
            })?;
        }
        Ok(names)
    }

    /// Capture ordinary data annotations of imported templates. Other
    /// parameter grammars are checked by DSLX when the function is invoked.
    fn outline_function_parameters(
        &mut self,
        bindings: &BTreeSet<String>,
        capture: bool,
    ) -> Result<Option<Vec<(String, OutlineType)>>, String> {
        let start = self.pos;
        if (capture || self.locations.is_some()) && self.eat("(") {
            if let Ok(params) = self.value_parameters(|p| {
                let id = p.pos;
                let name = p.outline_identifier()?;
                p.expect(":")?;
                let annotation = p.outline_annotation(bindings)?;
                p.record_parameter(id, annotation.name);
                Ok((name, annotation.ty))
            }) {
                return Ok(Some(params));
            }
            self.pos = start;
        }
        self.outline_group("(")?;
        Ok(None)
    }

    /// A grouped type or default may contain its own commas and comparisons.
    fn skip_binding_token(&mut self) -> Result<(), String> {
        match self.peek(0) {
            "(" | "[" | "{" | "<" => self.outline_group(self.peek(0)),
            "" => Err(self.error("expected end of parametric bindings")),
            _ => {
                self.pos += 1;
                Ok(())
            }
        }
    }

    fn outline_type(&mut self, bindings: &BTreeSet<String>) -> Result<OutlineType, String> {
        Ok(self.outline_annotation(bindings)?.ty)
    }

    /// Read a type using DSLX's tuple, reference, parametric and dimension
    /// productions. The first dimensions of parametric bit types describe a
    /// scalar; subsequent dimensions describe arrays of that scalar.
    fn outline_annotation(
        &mut self,
        bindings: &BTreeSet<String>,
    ) -> Result<ParsedAnnotation, String> {
        self.nested(|p| {
            let start = p.pos;
            let mut last_component = start;
            let mut is_channel = false;
            let shape = if p.eat("(") {
                OutlineShape::Tuple(p.list(")", |p| p.outline_type(bindings))?)
            } else {
                let head = p.outline_identifier()?;
                let mut bit_dims = match head.as_str() {
                    "uN" | "sN" | "bits" => 1,
                    "xN" => 2,
                    _ => 0,
                };
                is_channel = head == "chan";
                let builtin = bit_dims > 0
                    || fixed_width(&head).is_some()
                    || matches!(head.as_str(), "bool" | "token" | "chan" | "Self" | "type");
                let local = bindings.contains(&head);
                let mut path = vec![head];
                while p.eat("::") {
                    last_component = p.pos;
                    path.push(p.outline_identifier()?);
                    p.record_qualified();
                }
                if p.peek(0) == "<" {
                    p.outline_group("<")?;
                }
                while bit_dims > 0 && p.peek(0) == "[" {
                    p.outline_group("[")?;
                    bit_dims -= 1;
                }
                if builtin || local {
                    OutlineShape::Other
                } else {
                    OutlineShape::Name(path)
                }
            };
            let mut ty = OutlineType {
                syntax: p.outline_syntax(start),
                shape,
            };
            let mut dimensions = 0;
            while p.peek(0) == "[" {
                dimensions += 1;
                if dimensions + p.depth > MAX_SYNTAX_DEPTH {
                    // DSLX permits arbitrarily many array suffixes. A module
                    // can define such a type without using it in BX. Keep its
                    // syntax and let the normal checker bound used layouts.
                    while p.peek(0) == "[" {
                        p.outline_group("[")?;
                    }
                    ty = OutlineType {
                        syntax: p.outline_syntax(start),
                        shape: OutlineShape::Other,
                    };
                    break;
                }
                p.outline_group("[")?;
                ty = OutlineType {
                    syntax: p.outline_syntax(start),
                    shape: OutlineShape::Array(Box::new(ty)),
                };
            }
            if is_channel {
                if !p.eat("in") && !p.eat("out") {
                    return Err(p.error("expected channel direction"));
                }
                ty = OutlineType {
                    syntax: p.outline_syntax(start),
                    shape: OutlineShape::Other,
                };
            }
            let name = matches!(ty.shape, OutlineShape::Name(_)).then_some(last_component);
            Ok(ParsedAnnotation { ty, name })
        })
    }

    /// Keep ordinary enum discriminants in source order. A payload-bearing
    /// variant makes this declaration a DSLX semantic sum.
    fn outline_enum(&mut self, bindings: &BTreeSet<String>) -> Result<OutlineKind, String> {
        let underlying = if self.eat(":") {
            Some(self.outline_type(bindings)?)
        } else {
            None
        };
        let open = self.pos;
        self.record_signature(None);
        self.expect("{")?;
        let mut members = Vec::new();
        while !self.eat("}") {
            let member = self.pos;
            let name = self.outline_identifier()?;
            if !self.eat("=") {
                self.pos = open;
                self.outline_group("{")?;
                return Ok(OutlineKind::Opaque);
            }
            let start = self.pos;
            loop {
                match self.peek(0) {
                    "}" => break,
                    // A comma can also separate parametric arguments in an
                    // enum's value expression, e.g. f<A, B>().
                    "," if self.peek(1) == "}"
                        || (is_dslx_member_name(self.peek(1))
                            && matches!(self.peek(2), "=" | "(" | "{")) =>
                    {
                        break;
                    }
                    "(" | "[" | "{" => self.outline_group(self.peek(0))?,
                    "" => return Err(self.error("expected end of enum")),
                    _ => self.pos += 1,
                }
            }
            if self.pos == start {
                return Err(self.error("expected enum discriminant"));
            }
            self.record_member(member, None);
            members.push((name, self.outline_syntax(start)));
            if !self.eat(",") {
                self.expect("}")?;
                break;
            }
        }
        if underlying.is_none() && members.is_empty() {
            Ok(OutlineKind::Opaque)
        } else {
            Ok(OutlineKind::Enum {
                underlying,
                members,
            })
        }
    }

    /// Reuse the BX function grammar for lexical scopes and selectors. Fall
    /// back to the balanced outline for DSLX-only constructs.
    fn outline_function_body(
        &mut self,
        bindings: &BTreeSet<String>,
        params: Option<&[(String, OutlineType)]>,
    ) -> Result<(), String> {
        if self.locations.is_none() {
            return self.outline_group("{");
        }
        let open = self.pos;
        self.expect("{")?;
        self.value_context = ValueContext::DslxItem;
        self.in_function_body = true;
        self.assertion_labels.clear();
        let body = self.with_name_scope(|p| {
            // A parameter hides a module template: in `pair(x < b, c > (d))`
            // the comma belongs to pair when x is a parameter.
            for name in bindings {
                p.bind_pattern_name(name);
            }
            for (name, _) in params.into_iter().flatten() {
                p.bind_pattern_name(name);
            }
            p.value_scope_contents(super::ValueScopeKind::Nested, None)
        });
        self.in_function_body = false;
        self.value_context = ValueContext::Block;
        if body.is_err() {
            let unparsed = self.pos;
            self.pos = open;
            return self.skip_outline_body(unparsed);
        }
        Ok(())
    }

    /// Mark the skipped suffix even if the closing brace is still missing.
    fn skip_outline_body(&mut self, unparsed: usize) -> Result<(), String> {
        let result = self.outline_group("{");
        self.record_unparsed_since(unparsed);
        result
    }

    /// Only a complete expression can supply an initializer's outer name.
    fn outline_constant_value(&mut self, id: usize) -> Result<(), String> {
        let equals = self.pos;
        let mut unparsed = equals;
        if self.locations.is_some() && self.eat("=") {
            self.value_context = ValueContext::DslxItem;
            let value = self.with_name_scope(Self::expr);
            self.value_context = ValueContext::Block;
            if let Ok(value) = value
                && self.peek(0) == ";"
            {
                self.record_initializer(id, id..id + 1, equals, value.name_token);
                self.pos += 1;
                return Ok(());
            }
            // Rewind to balance delimiters, but keep the parsed prefix
            // navigable even when only the final semicolon is missing.
            unparsed = self.pos;
            self.pos = equals;
        }
        let result = self.skip_outline_item(false);
        self.record_unparsed_since(unparsed);
        result
    }

    /// Skip a declaration with a brace body, or a semicolon-terminated
    /// constant/alias. Braces inside its signature or expression stay nested.
    fn skip_outline_item(&mut self, body: bool) -> Result<(), String> {
        loop {
            match self.peek(0) {
                ";" => {
                    self.pos += 1;
                    return Ok(());
                }
                "{" if body => return self.skip_outline_body(self.pos),
                "(" | "[" | "{" => self.outline_group(self.peek(0))?,
                "<" if body => self.outline_group("<")?,
                "" => return Err(self.error("expected end of DSLX declaration")),
                _ => self.pos += 1,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use xlsynth::dslx::{ImportData, parse_and_typecheck};

    #[test]
    fn reusing_an_assertion_label_in_another_function_keeps_its_scopes() -> Result<(), String> {
        let source = r#"fn a(x: bool) -> bool { assert!(x, "ok"); x }
fn b(x: bool) -> bool { assert!(x, "ok"); let y = x; y }"#;
        let map = parse_dslx_outline_with_locations(source)?.locations;
        assert!(map.unparsed.is_empty());
        assert!(map.scopes.iter().any(|s| map.word(source, s.name) == "y"));
        Ok(())
    }

    #[test]
    fn inferred_constant_names_require_a_complete_initializer() -> Result<(), String> {
        let source = r#"import wire;
pub const DEFAULT = wire::Packet<8> { valid: true };
pub const COPY = DEFAULT;
pub const EMPTY = wire::empty();
pub const SAME = COPY == DEFAULT;
pub const LESS = X < Y;
pub const TYPED: wire::Packet<8> = DEFAULT;"#;
        let parsed = parse_dslx_outline_with_locations(source)?;
        assert_eq!(parsed.value, parse_dslx_outline(source)?);
        let map = &parsed.locations;
        let names: Vec<_> = map
            .declarations
            .values()
            .map(|decl| {
                let init = decl.initializer.as_ref()?;
                let span = map.span(init.value.extent.clone());
                Some((
                    map.word(source, init.value.name?),
                    &source[span.start..span.end],
                ))
            })
            .collect();
        assert_eq!(
            names,
            [
                Some(("Packet", "wire::Packet<8> { valid: true }")),
                Some(("DEFAULT", "DEFAULT")),
                Some(("empty", "wire::empty()")),
                None,
                None,
                Some(("DEFAULT", "DEFAULT")),
            ]
        );
        Ok(())
    }

    #[test]
    fn locations_retain_parsed_signatures_in_an_incomplete_file() {
        let source = r#"
import protocol as bus;
pub enum Kind : u8 { A = select<16, 8>(), B = 1 }
pub fn get() -> bus::Header<16, 8> { zero!<bus::Header<16, 8>>() }
pub const EMPTY: Kind = Kind::A;
pub struct Unfinished { stray: u8, missing:
"#;
        let locations = parse_dslx_outline_with_locations(source)
            .unwrap_err()
            .locations
            .expect("locations for partial file");
        let token = |i| locations.word(source, i);
        let signatures = locations
            .declarations
            .values()
            .map(|declaration| {
                let signature = declaration.signature;
                (
                    &source[signature.start..signature.end],
                    declaration.parent.map(token),
                    declaration.annotation.map(token),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            signatures,
            [
                ("pub enum Kind : u8", None, None),
                ("A = select<16, 8>()", Some("Kind"), None),
                ("B = 1", Some("Kind"), None),
                ("pub fn get() -> bus::Header<16, 8>", None, Some("Header")),
                ("pub const EMPTY: Kind = Kind::A", None, Some("Kind")),
                ("pub struct Unfinished", None, None),
                ("stray: u8", Some("Unfinished"), None),
            ]
        );
    }

    #[test]
    fn outline_retains_declaration_order_scopes_and_type_expressions() -> Result<(), String> {
        let source = r#"
#![feature(type_inference_v1)]
import net.protocol as wire;
import common.format;
#[sv_type("nested } \" type Fake = u32;")]
pub struct Frame {
    header: wire::Header,
    values: (wire::Header, uN[width()])[N // computed
        + u32:1],
}
type Local = Frame;
struct T { x: u8 }
pub enum Kind : uN[width()] { A = f<u32:1, u32:2>(), B = if x < y { u8:1 } else { u8:0 }, }
pub enum Choice { Empty, Word(u32), }
pub fn build<T: type, N: u32 = {if X < Y {u32:2} else {u32:3}}>(x: T) -> (T, Local) {
    let s = " pub struct Fake { \" }"; let b = ` }`; (x, zero!<Frame>())
}
const X = if true { u8:0 } else { u8:1 };
"#;
        let parsed = parse_dslx_outline(source)?;
        assert_eq!(parse_dslx_outline_with_locations(source)?.value, parsed);
        assert_eq!(
            parsed.imports,
            BTreeMap::from([
                ("wire".into(), "net.protocol".into()),
                ("format".into(), "common.format".into()),
            ])
        );
        assert_eq!(parsed.declarations.len(), 5);
        assert!(!parsed.declarations["Local"].public);
        assert!(parsed.declarations["Frame"].public);
        let OutlineKind::Struct { fields } = &parsed.declarations["Frame"].kind else {
            panic!("expected struct")
        };
        assert_eq!(
            fields
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>(),
            ["header", "values"]
        );
        assert_eq!(
            fields[0].1.shape,
            OutlineShape::Name(vec!["wire".into(), "Header".into()])
        );
        assert_eq!(
            fields[1].1.syntax,
            "(wire::Header, uN[width()])[N // computed\n        + u32:1]"
        );
        let OutlineShape::Array(element) = &fields[1].1.shape else {
            panic!("expected array");
        };
        let OutlineShape::Tuple(items) = &element.shape else {
            panic!("expected tuple");
        };
        assert_eq!(
            items,
            &[
                fields[0].1.clone(),
                OutlineType {
                    syntax: "uN[width()]".into(),
                    shape: OutlineShape::Other
                }
            ]
        );
        let OutlineKind::Enum {
            underlying,
            members,
        } = &parsed.declarations["Kind"].kind
        else {
            panic!("expected enum")
        };
        assert_eq!(underlying.as_ref().unwrap().syntax, "uN[width()]");
        assert_eq!(
            members,
            &[
                ("A".into(), "f<u32:1, u32:2>()".into()),
                ("B".into(), "if x < y { u8:1 } else { u8:0 }".into()),
            ]
        );
        assert_eq!(parsed.declarations["Choice"].kind, OutlineKind::Opaque);
        assert_eq!(
            parsed.function_parametrics["build"]
                .iter()
                .map(|p| (p.name.as_str(), p.ty.syntax.as_str()))
                .collect::<Vec<_>>(),
            [("T", "type"), ("N", "u32")]
        );
        let OutlineShape::Tuple(result) = &parsed.functions["build"].shape else {
            panic!("expected tuple");
        };
        assert_eq!(result[0].shape, OutlineShape::Other);
        assert_eq!(result[1].shape, OutlineShape::Name(vec!["Local".into()]));
        Ok(())
    }

    #[test]
    fn missing_parametric_default_is_a_parse_error() {
        assert!(parse_dslx_outline("pub fn f<T: type = >() {}").is_err());
    }

    #[test]
    fn outline_shares_use_trees_and_handles_nested_type_arguments() -> Result<(), String> {
        let module = parse_dslx_outline(
            "use pkg::{a::Outer, b::{Inner, Item}}; pub type Alias = Outer<Inner<Item>>[u32:2];",
        )?;
        assert_eq!(
            module.uses,
            [
                vec!["pkg", "a", "Outer"],
                vec!["pkg", "b", "Inner"],
                vec!["pkg", "b", "Item"],
            ]
        );
        let OutlineKind::Alias(ty) = &module.declarations["Alias"].kind else {
            panic!("expected alias")
        };
        let OutlineShape::Array(element) = &ty.shape else {
            panic!("expected array")
        };
        assert_eq!(element.syntax, "Outer<Inner<Item>>");
        assert_eq!(element.shape, OutlineShape::Name(vec!["Outer".into()]));
        // Native DSLX permits two equal leaf names in one tree and resolves
        // uses of that name to the final leaf.
        assert_eq!(
            parse_dslx_outline("use pkg::{a::Item, b::Item};")?.uses,
            [vec!["pkg", "a", "Item"], vec!["pkg", "b", "Item"]]
        );
        Ok(())
    }

    #[test]
    fn bang_names_before_equals_match_native_dslx_declarations()
    -> Result<(), Box<dyn std::error::Error>> {
        let source = "pub type Byte!=u8; pub enum E:u8{A!=0}";
        let outline = parse_dslx_outline(source)?;
        let checked = parse_and_typecheck(source, "bang.x", "bang", &mut ImportData::default())?;
        let module = checked.get_module();
        let alias = module.get_type_definition_as_type_alias(0).unwrap();
        let enumeration = module.get_type_definition_as_enum_def(1).unwrap();
        assert_eq!(alias.get_identifier(), "Byte!");
        assert!(outline.declarations.contains_key(&alias.get_identifier()));
        let OutlineKind::Enum { members, .. } =
            &outline.declarations[&enumeration.get_identifier()].kind
        else {
            panic!("expected enum");
        };
        assert_eq!(members[0].0, enumeration.get_member(0).get_name());
        assert_eq!(members[0].0, "A!");
        Ok(())
    }

    #[test]
    fn outlined_fuzz_domains_match_native_names_and_visibility()
    -> Result<(), Box<dyn std::error::Error>> {
        let source = r#"#[fuzz_domain("\x50ub\u{44}omain\'!")]
#[sv_type("pkg::packet_t")]
pub struct Packet { value: u8 }
#[fuzz_domain("PrivateDomain")]
struct Hidden { value: u8 }
#[fuzz_domain("bad name")]
pub struct Odd { value: u8 }
#[fuzz_domain("fn")]
pub struct Keyword { value: u8 }
#[fuzz_domain("u8")]
pub struct Builtin { value: u8 }"#;
        let outline = parse_dslx_outline(source)?;
        let mut data = ImportData::default();
        let checked = parse_and_typecheck(source, "domain.x", "domain", &mut data)?;
        let module = checked.get_module();
        let names: BTreeSet<_> = (0..module.get_type_definition_count())
            .map(|i| {
                module
                    .get_type_definition_as_struct_def(i)
                    .unwrap()
                    .get_identifier()
            })
            .collect();
        for (name, public) in [("PubDomain'!", true), ("PrivateDomain", false)] {
            assert!(names.contains(name));
            assert_eq!(
                outline.declarations[name],
                OutlineDecl {
                    public,
                    parametric: false,
                    kind: OutlineKind::GeneratedStruct,
                }
            );
        }
        for unusable in ["bad name", "fn", "u8"] {
            assert!(names.contains(unusable));
            assert!(!outline.declarations.contains_key(unusable));
        }
        parse_and_typecheck(
            "import domain; fn public_consumer(x: domain::PubDomain'!) {}",
            "public_user.x",
            "public_user",
            &mut data,
        )?;
        assert!(
            parse_and_typecheck(
                "import domain; fn private_consumer(x: domain::PrivateDomain) {}",
                "private_user.x",
                "private_user",
                &mut data,
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn unused_deep_array_retains_syntax_without_a_deep_shape() -> Result<(), String> {
        let deep = format!("u1{}", "[1]".repeat(MAX_SYNTAX_DEPTH + 1));
        let outline = parse_dslx_outline(&format!("type Deep = {deep}; fn id(x:u8) -> u8 {{x}}"))?;
        assert_eq!(
            outline.declarations["Deep"].kind,
            OutlineKind::Alias(OutlineType {
                syntax: deep,
                shape: OutlineShape::Other,
            })
        );
        assert_eq!(outline.functions["id"].syntax, "u8");
        Ok(())
    }

    #[test]
    fn outline_parses_bundled_dslx_standard_library() -> Result<(), Box<dyn std::error::Error>> {
        for entry in fs::read_dir(xlsynth::default_dslx_stdlib_path())? {
            let path = entry?.path();
            if path.extension().is_some_and(|ext| ext == "x") {
                let source = fs::read_to_string(&path)?;
                let outline =
                    parse_dslx_outline(&source).map_err(|e| format!("{}: {e}", path.display()))?;
                assert_eq!(
                    parse_dslx_outline_with_locations(&source)?.value,
                    outline,
                    "{}",
                    path.display()
                );
            }
        }
        Ok(())
    }
}
