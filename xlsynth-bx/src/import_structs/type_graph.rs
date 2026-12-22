// SPDX-License-Identifier: Apache-2.0

//! Check DSLX imports consisting of concrete structs and type aliases.

use std::collections::{BTreeMap, BTreeSet};

use super::{DeclId, OutlineGraph, SourceModule, UseBinding};
use crate::ast::{Param, SourcePosition, StructDef, Type};
use crate::check::{ImportedValueShapes, MAX_TYPE_SIZE};
use crate::parser::outline::ConcreteTypeBinding;

/// Unsupported syntax or layout requires native validation of the whole
/// graph. A binding error in the supported grammar is a final diagnosis.
enum TypeError {
    Unsupported,
    Invalid(String),
}

/// Names visible at the current declaration in one DSLX module.
enum LocalBinding<'a> {
    Module(&'a str),
    Type { layout: Type, public: bool },
}

impl OutlineGraph {
    /// Select a single semantic backend for all reachable sources. Validate
    /// every field and alias, including private declarations unused by BX.
    pub(in crate::import_structs) fn check_type_graph(
        &mut self,
    ) -> Option<Result<(), (usize, String)>> {
        for module in self.sources() {
            if module.type_declarations.needs_native_items {
                return None;
            }
            // The outline lexer skips C-style comments and ASCII vertical
            // whitespace that the native DSLX scanner distinguishes. Only
            // claim a graph whose original bytes use the shared lexical rules.
            let source = std::str::from_utf8(&module.source).ok()?;
            if source.lines().any(|line| {
                let code = line.split("//").next().unwrap_or(line);
                code.contains("/*") || code.bytes().any(|c| matches!(c, 0x0b | 0x0c))
            }) {
                return None;
            }
        }

        let at_module = |module: &SourceModule, position: SourcePosition, message: String| {
            let index = self.first_import_of(&module.subject);
            (
                index,
                format!(
                    "{}:{}:{}: {message}",
                    module.source_path.display(),
                    position.line,
                    position.column
                ),
            )
        };
        // Every written declaration is in the Rust grammar. A duplicate is
        // invalid regardless of the budget needed to materialize its type.
        for module in self.sources() {
            if let Some((name, position)) = &module.type_declarations.duplicate_binding {
                return Some(Err(at_module(
                    module,
                    *position,
                    format!("duplicate DSLX binding '{name}'"),
                )));
            }
        }

        let mut layouts = BTreeMap::new();
        let mut definitions = Vec::new();
        let mut shapes = ImportedValueShapes::default();
        let mut remaining_nodes = MAX_TYPE_SIZE;
        for module in self.sources() {
            let mut scope = BTreeMap::new();
            for item in &module.type_declarations.items {
                let name = item.name.as_str();
                let mut resolve_type =
                    |ty: &Type| resolve(ty, &scope, &layouts, &mut remaining_nodes);
                let result = match &item.binding {
                    ConcreteTypeBinding::Import(subject) => {
                        scope.insert(name, LocalBinding::Module(subject));
                        continue;
                    }
                    ConcreteTypeBinding::Alias(ty) => resolve_type(ty)
                        .map_err(|e| e.in_declaration(format_args!("type alias '{name}'"))),
                    ConcreteTypeBinding::Struct(fields) => {
                        let resolved = fields
                            .iter()
                            .map(|field| {
                                let ty = resolve_type(&field.ty).map_err(|e| {
                                    e.in_declaration(format_args!(
                                        "struct field '{name}.{}'",
                                        field.name
                                    ))
                                })?;
                                Ok(Param {
                                    location: field.location.clone(),
                                    name: field.name.clone(),
                                    ty,
                                })
                            })
                            .collect::<Result<Vec<_>, _>>();
                        resolved.map(|fields| {
                            let public = self.public_path(&DeclId {
                                subject: module.subject.clone(),
                                name: name.to_owned(),
                            });
                            let canonical = public.map_or_else(
                                || format!("0bx_private_struct_{}::{name}", module.subject),
                                str::to_owned,
                            );
                            definitions.push(StructDef {
                                location: Default::default(),
                                name: canonical.clone(),
                                public: public.is_some(),
                                derives_to_bits: false,
                                derives_from_bits: false,
                                type_params: Vec::new(),
                                value_parametrics: Vec::new(),
                                fields,
                            });
                            Type::Named(canonical)
                        })
                    }
                };
                let layout = match result {
                    Ok(layout) => layout,
                    Err(TypeError::Unsupported) => return None,
                    Err(TypeError::Invalid(e)) => {
                        return Some(Err(at_module(module, item.position, e)));
                    }
                };
                // Native DSLX can accept unused types beyond BX's layout
                // limits. Checking a port type does not materialize its
                // elements.
                shapes.validate(&layout, &definitions).ok()?;
                scope.insert(
                    name,
                    LocalBinding::Type {
                        layout,
                        public: item.public,
                    },
                );
            }
            for (name, binding) in scope {
                if let LocalBinding::Type {
                    layout,
                    public: true,
                } = binding
                {
                    layouts.insert(
                        DeclId {
                            subject: module.subject.clone(),
                            name: name.to_owned(),
                        },
                        layout,
                    );
                }
            }
        }
        for (index, binding) in self.roots.iter().enumerate() {
            if let UseBinding::Member(id) = binding
                && !self.has_public_type(&id.subject, &id.name)
            {
                return Some(Err((index, format!("no public DSLX type '{binding}'"))));
            }
        }
        self.checked_types = layouts;
        self.checked_structs = definitions
            .into_iter()
            .map(|def| (def.name.clone(), def))
            .collect();
        Some(Ok(()))
    }

    /// Attribute an invalid dependency to the first BX use that reaches it.
    fn first_import_of(&self, invalid: &str) -> usize {
        let mut visited = BTreeSet::new();
        for (index, root) in self.roots.iter().enumerate() {
            let mut pending = vec![&self.modules[root.subject()]];
            while let Some(module) = pending.pop() {
                if module.subject == invalid {
                    return index;
                }
                if visited.insert(&module.subject) {
                    pending.extend(
                        module
                            .type_declarations
                            .import_subjects()
                            .map(|s| &self.modules[s]),
                    );
                }
            }
        }
        0
    }
}

impl TypeError {
    fn in_declaration(self, context: std::fmt::Arguments<'_>) -> Self {
        match self {
            Self::Invalid(e) => Self::Invalid(format!("{context}: {e}")),
            Self::Unsupported => Self::Unsupported,
        }
    }
}

/// Substitute earlier, fully resolved declarations. Budget each copied node
/// before cloning so aliases that repeatedly double a tuple stay bounded.
fn resolve(
    ty: &Type,
    scope: &BTreeMap<&str, LocalBinding<'_>>,
    exports: &BTreeMap<DeclId, Type>,
    budget: &mut usize,
) -> Result<Type, TypeError> {
    *budget = budget.checked_sub(1).ok_or(TypeError::Unsupported)?;
    match ty {
        Type::Bits { .. } => Ok(ty.clone()),
        Type::Bool => Ok(Type::unsigned(1)),
        Type::Array { element, size } => Ok(Type::array(
            resolve(element, scope, exports, budget)?,
            *size,
        )),
        Type::Tuple(fields) => fields
            .iter()
            .map(|f| resolve(f, scope, exports, budget))
            .collect::<Result<_, _>>()
            .map(Type::Tuple),
        Type::Named(spelling) => {
            let missing =
                || TypeError::Invalid(format!("DSLX type '{spelling}' is not visible here"));
            let layout = if let Some((head, name)) = spelling.split_once("::") {
                if head == "_" {
                    return Err(TypeError::Invalid(
                        "wildcard '_' cannot qualify a DSLX type".into(),
                    ));
                }
                let Some(LocalBinding::Module(subject)) = scope.get(head) else {
                    return Err(missing());
                };
                exports
                    .get(&DeclId {
                        subject: (*subject).to_owned(),
                        name: name.to_owned(),
                    })
                    .ok_or_else(missing)?
            } else {
                let Some(LocalBinding::Type { layout, .. }) = scope.get(spelling.as_str()) else {
                    return Err(missing());
                };
                layout
            };
            // This node was already charged above. Account for everything a
            // deep clone copies, including the full names of nominal leaves.
            *budget = budget
                .checked_sub(layout_copy_cost(layout) - 1)
                .ok_or(TypeError::Unsupported)?;
            Ok(layout.clone())
        }
        _ => unreachable!("classified concrete DSLX type"),
    }
}

/// Size of the checked BX type syntax copied when an alias is substituted.
fn layout_copy_cost(ty: &Type) -> usize {
    match ty {
        Type::Tuple(fields) => fields
            .iter()
            .fold(1usize, |sum, t| sum.saturating_add(layout_copy_cost(t))),
        Type::Array { element, .. } => 1usize.saturating_add(layout_copy_cost(element)),
        Type::Named(name) => 1usize.saturating_add(name.len()),
        Type::Bool | Type::Bits { .. } => 1,
        _ => unreachable!("resolved concrete DSLX type"),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use tempfile::tempdir;
    use xlsynth::dslx;

    #[test]
    fn deeply_nested_unused_annotations_follow_the_native_parser_limit()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempdir()?;
        let options = crate::ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        let bx = "use wire; block probe(clk, x: wire::Byte) -> u8 { x }";
        for (depth, leaf, valid) in [
            (60, "u8", true),
            (63, "u8", false),
            (61, "u8[2]", false),
            (60, "uN[u32:8]", false),
        ] {
            let ty = format!("{}{leaf}{}", "(".repeat(depth), ")".repeat(depth));
            for decl in [
                format!("type Hidden = {ty};"),
                format!("struct Hidden {{ value: {ty} }}"),
            ] {
                let source = format!("pub type Byte = u8; {decl}");
                fs::write(dir.path().join("wire.x"), &source)?;
                let native = dslx::parse_and_typecheck(
                    &source,
                    "wire.x",
                    "wire",
                    &mut dslx::ImportData::new(None, &[]),
                );
                assert_eq!(native.is_ok(), valid, "{decl}");
                assert!(crate::check_source_with_rust_imports(bx, &options)?.is_none());
                assert_eq!(
                    crate::check_source_with_options(bx, &options).is_ok(),
                    valid,
                    "{decl}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn unsupported_syntax_keeps_every_alias_with_the_native_checker()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempdir()?;
        let uses = crate::parse_module("use client;")?.uses;
        let path = dir.path();
        fs::write(
            path.join("client.x"),
            "import dep; pub type Result = dep::Word;",
        )?;
        for extra in [
            "fn helper() {}",
            "const C = u32:2;",
            "const_assert!(true);",
            "#[test] fn check() {}",
            "type T = u8[u32:1 + u32:2];",
            "type T = u8[4294967295];",
            "type T = token;",
            "type T<> = u8;",
            "struct T<N: u32> { x: uN[N] }",
            "struct T<> { x: u8 }",
            "struct T { x: u8, x: u16 }",
            "type T = /* comment */ u8;",
            "type\x0cT = u8;",
        ] {
            fs::write(path.join("dep.x"), format!("pub type Word = u8; {extra}"))?;
            let mut graph = OutlineGraph::load_uses(&uses, path, &[path])?;
            assert_eq!(graph.check_type_graph(), None, "{extra}");
            assert_eq!(graph.checked_type("client", "Result"), None, "{extra}");
        }
        fs::write(path.join("dep.x"), "pub type\x0bWord = u8;")?;
        assert!(OutlineGraph::load_uses(&uses, path, &[path]).is_err());
        Ok(())
    }

    #[test]
    fn large_imported_array_fields_are_compact_port_types() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempdir()?;
        let source = r#"pub struct Word { value: u64 }
pub struct Frame { bytes: u8[1048576], words: Word[16384] }"#;
        fs::write(dir.path().join("wide.x"), source)?;
        dslx::parse_and_typecheck(
            source,
            "wide.x",
            "wide",
            &mut dslx::ImportData::new(None, &[]),
        )?;
        let bx = r#"use wide;
block fields(clk, frame: wide::Frame) -> (u8[1048576], wide::Word[16384]) {
    (frame.bytes, frame.words)
}"#;
        let options = crate::ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        crate::check_source_with_rust_imports(bx, &options)?
            .ok_or("large array ports should be checked in Rust")?;
        Ok(())
    }

    #[test]
    fn backend_selection_considers_every_duplicate_binding()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempdir()?;
        let path = dir.path();
        let options = crate::ImportOptions {
            additional_search_paths: vec![path],
            ..Default::default()
        };
        let bx = "use wire; block inspect(clk, x: u8) -> u8 { x }";
        fs::write(path.join("computed.x"), "pub type A = u8[1 + 2];")?;
        fs::write(path.join("concrete.x"), "pub type A = u8;")?;
        for (first, second) in [
            ("type T = u8[1 + 2];", "type T = u8;"),
            ("struct T { x: u8[1 + 2] }", "struct T { x: u8 }"),
            ("import computed as dep;", "import concrete as dep;"),
        ] {
            for source in [format!("{first} {second}"), format!("{second} {first}")] {
                fs::write(path.join("wire.x"), &source)?;
                assert!(
                    crate::check_source_with_rust_imports(bx, &options)?.is_none(),
                    "{source}"
                );
                assert!(
                    crate::check_source_with_options(bx, &options).is_err(),
                    "{source}"
                );
            }
        }
        let wire = path.join("wire.x");
        for source in [
            "type T = u8;\n  type T = u16;",
            "type T = u8;\n  type T = u8[2147483648];",
            "type T = u8[2147483648];\n  type T = u8;",
            "import concrete as T;\n  type T = u8;",
            "type T = u8;\n  import concrete as T;",
        ] {
            fs::write(&wire, source)?;
            assert_eq!(
                crate::check_source_with_rust_imports(bx, &options).err(),
                Some(format!(
                    "{}:2:3: duplicate DSLX binding 'T'",
                    wire.display()
                )),
                "{source}"
            );
        }
        let bx = "use wire; use computed; block inspect(clk, x: u8) -> u8 { x }";
        assert!(crate::check_source_with_rust_imports(bx, &options)?.is_none());
        Ok(())
    }

    #[test]
    fn rust_graph_checks_unused_aliases_and_attributes_their_bx_use()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempdir()?;
        let path = dir.path();
        let uses = crate::parse_module("use unrelated; use client;")?.uses;
        fs::write(path.join("unrelated.x"), "pub type X = ();")?;
        fs::write(
            path.join("dep.x"),
            "type Hidden = u8; pub type Word = Hidden;",
        )?;
        for item in [
            "type Bad = NoType;",
            "type Bad = dep::Hidden;",
            "type Bad = dep::Missing;",
            "type Bad = u65;",
            "type Bad = u0;",
            "type First = Later; type Later = ();",
            "type Twice = u1; type Twice = u8;",
            "type Later = future::Word; import dep as future;",
            "import dep as _; type Bad = _::Word;",
            "struct Bad { x: dep::Hidden }",
            "struct Bad { inner: Bad }",
            "struct Bad { x: Later } struct Later { x: u16 }",
            "type Bad = u1; struct Bad { x: u8 }",
        ] {
            fs::write(
                path.join("client.x"),
                format!("import dep; pub type A = u8; {item}"),
            )?;
            let mut graph = OutlineGraph::load_uses(&uses, path, &[path])?;
            let Some(Err((1, _))) = graph.check_type_graph() else {
                panic!("expected a Rust diagnosis at the second use for {item}");
            };
        }
        let client = path.join("client.x");
        fs::write(
            &client,
            "import dep;\npub type A = u8;\n  type Bad = dep::Hidden;",
        )?;
        let mut graph = OutlineGraph::load_uses(&uses, path, &[path])?;
        assert_eq!(
            graph.check_type_graph(),
            Some(Err((
                1,
                format!(
                    "{}:3:3: type alias 'Bad': DSLX type 'dep::Hidden' is not visible here",
                    client.display()
                )
            )))
        );
        Ok(())
    }

    #[test]
    fn rust_graph_resolves_literal_dimensions_and_singleton_tuples()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempdir()?;
        let path = dir.path();
        fs::write(
            path.join("dep.x"),
            "type Word = xN[true][u32:0x0_8]; pub type Data = (Word)[u32:0b10];",
        )?;
        fs::write(
            path.join("client.x"),
            "// ignored /* and \x0c\nimport dep as d; pub type Payload = d::Data;",
        )?;
        let uses = crate::parse_module("use client::Payload;")?.uses;
        let mut graph = OutlineGraph::load_uses(&uses, path, &[path])?;
        assert_eq!(graph.check_type_graph(), Some(Ok(())));
        assert_eq!(
            graph.checked_type("client", "Payload"),
            Some(&Type::array(
                Type::Tuple(vec![Type::Bits {
                    signed: true,
                    width: 8
                }]),
                2
            ))
        );
        assert!(graph.checked_type("dep", "Word").is_none());
        Ok(())
    }

    #[test]
    fn exported_aliases_preserve_nominal_identity_and_private_fields()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempdir()?;
        let path = dir.path();
        fs::write(
            path.join("left.x"),
            r#"
struct Hidden { flag: bool }
struct Inner { item: Hidden }
pub type Visible = Inner;
pub struct Packet { inner: Visible, count: s8 }
"#,
        )?;
        fs::write(
            path.join("right.x"),
            "pub struct Packet { inner: u1, count: s8 } pub struct Source { port: u8 }",
        )?;
        fs::write(
            path.join("bus.x"),
            r#"
import left as l; import right as r;
pub type Either = (l::Packet, r::Packet)[2];
pub type Forward = l::Visible;
pub type Input = r::Source;
"#,
        )?;
        let uses = crate::parse_module("use bus;")?.uses;
        let mut graph = OutlineGraph::load_uses(&uses, path, &[path])?;
        assert_eq!(graph.check_type_graph(), Some(Ok(())));
        assert_eq!(
            graph.checked_type("bus", "Input"),
            Some(&Type::Named("right::Source".into()))
        );
        assert_eq!(
            graph.checked_type("bus", "Either"),
            Some(&Type::array(
                Type::Tuple(vec![
                    Type::Named("left::Packet".into()),
                    Type::Named("right::Packet".into())
                ]),
                2
            ))
        );
        let Some(Type::Named(inner)) = graph.checked_type("left", "Visible") else {
            panic!("missing struct alias")
        };
        assert_eq!(
            graph.checked_type("bus", "Forward"),
            Some(&Type::Named(inner.clone()))
        );
        assert!(graph.checked_type("left", "Hidden").is_none());
        let [
            Param {
                name,
                ty: Type::Named(hidden),
                ..
            },
        ] = &graph.checked_struct(inner).unwrap().fields[..]
        else {
            panic!("expected one private field");
        };
        assert_eq!(name, "item");
        assert_eq!(hidden, "0bx_private_struct_left::Hidden");
        assert!(!graph.checked_struct(hidden).unwrap().public);
        Ok(())
    }

    #[test]
    fn field_names_do_not_bind_types() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempdir()?;
        let path = dir.path();
        fs::write(
            path.join("wire.x"),
            "type W = s7; pub struct S { W: u8, self: W, _: () }",
        )?;
        let uses = crate::parse_module("use wire;")?.uses;
        let mut graph = OutlineGraph::load_uses(&uses, path, &[path])?;
        assert_eq!(graph.check_type_graph(), Some(Ok(())));
        let fields = &graph.checked_struct("wire::S").unwrap().fields;
        assert_eq!(
            fields,
            &[
                Param {
                    location: Default::default(),
                    name: "W".into(),
                    ty: Type::unsigned(8)
                },
                Param {
                    location: Default::default(),
                    name: "self".into(),
                    ty: Type::Bits {
                        signed: true,
                        width: 7
                    }
                },
                Param {
                    location: Default::default(),
                    name: "_".into(),
                    ty: Type::Tuple(Vec::new())
                },
            ]
        );
        Ok(())
    }
}
