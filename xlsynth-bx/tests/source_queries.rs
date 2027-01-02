// SPDX-License-Identifier: Apache-2.0

//! Exercise definition and reference queries with the source maps of a BX
//! check, independently of any editor's document cache or position encoding.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use xlsynth_bx::ReferenceScope::{CrossFile, FileLocal, FileLocalWithCallers};
use xlsynth_bx::{
    ImportOptions, ImportSpec, NameRef, ReferenceContext, ResolvedImport, SemanticFacts,
    SourceBindings, SourceFile, SourceProvider, SourceQueries, SourceResolver, analyze_source,
    parse_dslx_outline_with_locations, parse_module_with_locations,
};

/// One parsed revision of a BX file.
struct File {
    path: PathBuf,
    bindings: SourceBindings,
}

impl SourceFile for File {
    fn path(&self) -> &Path {
        &self.path
    }

    fn bindings(&self) -> &SourceBindings {
        &self.bindings
    }
}

/// Unedited sources, which may have been parsed again since checking.
struct Sources {
    root: Arc<File>,
    imports: BTreeMap<PathBuf, Arc<File>>,
}

impl Sources {
    /// Syntax alone is available for unfinished edits and DSLX outlines.
    fn parsed(path: &Path, text: &str) -> Result<Self, String> {
        Ok(Self {
            root: Arc::new(File {
                path: path.to_owned(),
                bindings: SourceBindings::parse(path, text)?,
            }),
            imports: BTreeMap::new(),
        })
    }

    /// Index the checker's parses rather than reparsing the same text.
    fn checked(path: &Path, text: &str) -> Result<(Self, SemanticFacts), String> {
        let check = analyze_source(text, path, &ImportOptions::default(), &BTreeMap::new())
            .into_binding_sources();
        assert_eq!(check.diagnostics, []);
        let sources = check.sources;
        let source = sources.root.ok_or("missing root source map")?;
        let root = Arc::new(File {
            path: path.to_owned(),
            bindings: source.bindings(text),
        });
        let mut imports = BTreeMap::new();
        for (path, import) in sources.imports {
            let source = import.source.ok_or("missing import source map")?;
            let bindings = source.bindings(import.text);
            imports.insert(path.clone(), Arc::new(File { path, bindings }));
        }
        Ok((Self { root, imports }, sources.facts))
    }
}

impl SourceProvider for Sources {
    type File = File;

    fn load(&mut self, path: &Path) -> Option<Arc<File>> {
        if path == self.root.path() {
            Some(Arc::clone(&self.root))
        } else {
            self.imports.get(path).cloned()
        }
    }

    fn resolve_import(
        &mut self,
        file: &File,
        binding: NameRef<'_>,
        import: &ImportSpec,
    ) -> Option<ResolvedImport> {
        assert!(file.bindings.name_for_token(binding.name_token()) == Some(binding));
        SourceResolver::default().resolve(import, self.root.path(), &ImportOptions::default())
    }

    fn is_current(&mut self, _file: &Arc<File>) -> bool {
        // All inputs are fresh; BX must check parse identity itself.
        true
    }
}

#[test]
fn call_arguments_follow_imports_and_checked_method_targets()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("packets.bx");
    std::fs::write(
        &path,
        r#"pub struct Packet { data: u8 }
impl Packet { pub fn plus(self, offset: u8) -> u8 { self.data + offset } }
pub fn mask(value: u8, keep: u8) -> u8 { value & keep }"#,
    )?;
    let text = r#"use packets as bus;
fn read(xs: bus::Packet[2]) -> u8 { bus::mask(xs[0].plus(u8:2), u8:7) }"#;
    let (mut sources, facts) = Sources::checked(&dir.path().join("root.bx"), text)?;
    let root = Arc::clone(&sources.root);
    let library = Arc::clone(&sources.imports[&path]);
    let mut checked = SourceQueries::new(&mut sources, Some(&facts));
    let args: Vec<_> = root
        .bindings
        .calls()
        .flat_map(|call| checked.call_arguments(&root, call).unwrap())
        .collect();
    let matches: Vec<_> = args
        .iter()
        .map(|arg| {
            assert!(Arc::ptr_eq(arg.parameter.file(), &library));
            let param = arg.parameter.name().unwrap();
            assert!(param.declaration().is_some());
            (&text[arg.span.start..arg.span.end], param.text())
        })
        .collect();
    assert_eq!(
        matches,
        [
            ("xs[0].plus(u8:2)", "value"),
            ("u8:7", "keep"),
            ("u8:2", "offset"),
        ]
    );
    let mut syntax = SourceQueries::new(&mut sources, None);
    let method = root.bindings.calls().last().unwrap();
    assert!(syntax.call_arguments(&root, method).is_none());
    Ok(())
}

#[test]
fn call_arguments_require_a_matching_signature_in_the_same_parse() -> Result<(), String> {
    let text = r#"fn map(_: u8, selected: u8) -> u8 { selected }
fn apply<map: fn(u8, u8) -> u8>(x: u8) -> u8 { map(x, x) }
fn test_it(x: u8) -> u8 { map(x, u8:3) + map(x) + missing(x) }"#;
    let path = Path::new("root.bx");
    let mut sources = Sources::parsed(path, text)?;
    let root = Arc::clone(&sources.root);
    let mut queries = SourceQueries::new(&mut sources, None);
    let calls: Vec<_> = root.bindings.calls().collect();
    let &[shadowed, call, wrong_arity, unresolved] = calls.as_slice() else {
        panic!("expected four calls");
    };
    // The callback shadows the top-level function, but names no parameters.
    assert!(queries.call_arguments(&root, shadowed).is_none());
    let args = queries.call_arguments(&root, call).unwrap();
    assert_eq!(args.len(), 1);
    assert_eq!(&text[args[0].span.start..args[0].span.end], "u8:3");
    assert_eq!(args[0].parameter.name().unwrap().text(), "selected");
    assert!(queries.call_arguments(&root, wrong_arity).is_none());
    assert!(queries.call_arguments(&root, unresolved).is_none());
    let other = SourceBindings::parse(path, text)?;
    let foreign = other.calls().nth(1).unwrap();
    assert!(queries.call_arguments(&root, foreign).is_none());
    Ok(())
}

#[test]
fn conflicting_method_specializations_do_not_supply_parameter_names() -> Result<(), String> {
    let text = r#"struct A { x: u8 }
impl A { fn add(self, offset: u8) -> u8 { self.x + offset } }
struct B { x: u8 }
impl B { fn add(self, amount: u8) -> u8 { self.x + amount } }
fn inc<T>(t: T) -> u8 { t.add(u8:1) }
fn both(a: A, b: B) -> u8 { inc(a) + inc(b) }"#;
    let (mut sources, facts) = Sources::checked(Path::new("root.bx"), text)?;
    let root = Arc::clone(&sources.root);
    let mut queries = SourceQueries::new(&mut sources, Some(&facts));
    let add = root.bindings.calls().next().unwrap();
    assert_eq!(add.text(), "add");
    assert!(queries.call_arguments(&root, add).is_none());
    Ok(())
}

#[test]
fn structural_calls_obey_the_same_shadowing_as_values() -> Result<(), String> {
    // The first initializer sees the extern. The second call sees the let;
    // a port named chip would hide the extern even in the initializer.
    let text = r#"extern fn chip(data: u8) -> u8;
block a(clk, x: u8) -> u8 { let chip = chip(x); chip(x) }
block b(clk, chip: u8) -> u8 { chip(chip) }"#;
    let path = Path::new("root.bx");
    let mut sources = Sources::parsed(path, text)?;
    let root = Arc::clone(&sources.root);
    let mut queries = SourceQueries::new(&mut sources, None);
    let calls: Vec<_> = root.bindings.calls().collect();
    let &[initializer, rebound, port] = calls.as_slice() else {
        panic!("expected three calls to chip");
    };
    let args = queries.call_arguments(&root, initializer).unwrap();
    assert_eq!(args[0].parameter.name().unwrap().text(), "data");
    let locals: Vec<_> = root
        .bindings
        .occurrences("chip")
        .filter(|n| n.declaration().is_some())
        .collect();
    let &[_, binding, input] = locals.as_slice() else {
        panic!("expected an extern, a let and an input");
    };
    for (call, local) in [(rebound, binding), (port, input)] {
        assert!(queries.definition_at(&root, call).unwrap().name() == Some(local));
        assert!(queries.call_arguments(&root, call).is_none());
    }
    Ok(())
}

#[test]
fn builtin_calls_do_not_borrow_a_later_signature() -> Result<(), String> {
    let text = r#"fn before(x: u8) -> u8 { rev(x) }
#[allow(combinational_block)]
block b(clk, x: u8) -> u8 { rev(x) }
fn rev(custom: uN[rev(u32:0) + u32:8]) -> u8 { custom }"#;
    let (mut sources, facts) = Sources::checked(Path::new("root.bx"), text)?;
    let root = Arc::clone(&sources.root);
    let mut queries = SourceQueries::new(&mut sources, Some(&facts));
    let calls: Vec<_> = root.bindings.calls().collect();
    let &[before, body, signature] = calls.as_slice() else {
        panic!("expected three rev calls");
    };
    for call in [before, signature] {
        assert!(queries.definition_at(&root, call).is_none());
        assert!(queries.call_arguments(&root, call).is_none());
    }
    let args = queries.call_arguments(&root, body).unwrap();
    assert_eq!(args[0].parameter.name().unwrap().text(), "custom");
    Ok(())
}

#[test]
fn unfinished_signatures_and_missing_imports_do_not_supply_parameter_names() -> Result<(), String> {
    for text in [
        "fn rev(custom: u8) -> uN[rev(u32:0) +",
        "block b(clk, x: u8) -> u8 { rev(x) } use missing::rev;",
    ] {
        let mut sources = Sources::parsed(Path::new("root.bx"), text)?;
        let root = Arc::clone(&sources.root);
        let mut queries = SourceQueries::new(&mut sources, None);
        let call = root.bindings.calls().next().unwrap();
        assert!(queries.definition_at(&root, call).is_none());
        assert!(queries.references_in_file(&root, call).is_none());
        assert!(queries.call_arguments(&root, call).is_none());
    }
    Ok(())
}

#[test]
fn dslx_outline_uses_written_functions_even_when_named_like_builtins() -> Result<(), String> {
    let text = r#"fn fold(_: bool, operand: u8) -> u8 { operand }
fn decode<N: u32>(bits: uN[N]) -> uN[N] { bits }
fn f(x: u8) -> u8 { fold(true, decode<8>(x)) }"#;
    let mut sources = Sources::parsed(Path::new("ops.x"), text)?;
    let root = Arc::clone(&sources.root);
    let mut queries = SourceQueries::new(&mut sources, None);
    let mut names = Vec::new();
    for call in root.bindings.calls() {
        for arg in queries.call_arguments(&root, call).unwrap() {
            names.push(arg.parameter.name().unwrap().text().to_owned());
        }
    }
    assert_eq!(names, ["operand", "bits"]);
    Ok(())
}

#[test]
fn dslx_use_shadows_a_builtin_only_after_the_use() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("helpers.x");
    let library = "pub fn rev(custom: u8) -> u8 { custom }";
    std::fs::write(&path, library)?;
    let text = r#"#![feature(use_syntax)]
fn before(x: u8) -> u8 { rev(x) }
use helpers::rev;
fn after(x: u8) -> u8 { rev(x) }"#;
    let mut sources = Sources::parsed(&dir.path().join("root.x"), text)?;
    sources
        .imports
        .insert(path.clone(), Sources::parsed(&path, library)?.root);
    let root = Arc::clone(&sources.root);
    let mut queries = SourceQueries::new(&mut sources, None);
    let calls: Vec<_> = root.bindings.calls().collect();
    let &[before, after] = calls.as_slice() else {
        panic!("expected two rev calls");
    };
    assert!(queries.definition_at(&root, before).is_none());
    assert!(queries.call_arguments(&root, before).is_none());
    let args = queries.call_arguments(&root, after).unwrap();
    assert_eq!(args[0].parameter.name().unwrap().text(), "custom");
    Ok(())
}

#[test]
fn later_imports_follow_the_checkers_declaration_order() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let library = "pub fn rev(custom: u32) -> u32 { u32:7 }";
    let native = dir.path().join("native.x");
    std::fs::write(&native, library)?;
    std::fs::write(dir.path().join("library.bx"), library)?;
    for (module, value) in [("library", 7), ("native", 0)] {
        // An unqualified BX member is already linked in a block signature
        // or struct field. A native import only takes effect in the body.
        let text = format!(
            r#"struct Tag<N: u32> {{ data: u8 }}
struct Record {{ field: Tag<{{rev(u32:0)}}> }}
extern fn external(x: Tag<{{rev(u32:0)}}>) -> u8;
fn before() -> u32 {{ rev(u32:0) }}
#[allow(combinational_block)]
block sample(clk, p: Tag<{{rev(u32:0)}}>) -> (Tag<{value}>, u32) {{ (p, rev(u32:0)) }}
use {module}::rev;"#
        );
        let (mut sources, facts) = Sources::checked(&dir.path().join("root.bx"), &text)?;
        sources.imports.insert(
            native.clone(),
            Arc::new(File {
                path: native.clone(),
                bindings: SourceBindings::parse(&native, library)?,
            }),
        );
        let root = Arc::clone(&sources.root);
        let mut queries = SourceQueries::new(&mut sources, Some(&facts));
        let calls: Vec<_> = root.bindings.calls().collect();
        let linked = module == "library";
        assert_eq!(calls.len(), 5);
        for (call, visible) in calls.into_iter().zip([linked, linked, false, linked, true]) {
            assert_eq!(
                queries.definition_at(&root, call).is_some(),
                visible,
                "{module} {:?}",
                call.span()
            );
            let args = queries.call_arguments(&root, call);
            assert_eq!(args.is_some(), visible);
            if let Some(args) = args {
                assert_eq!(args[0].parameter.name().unwrap().text(), "custom");
            }
        }
    }
    Ok(())
}

#[test]
fn computed_receiver_needs_facts_but_its_import_does_not() -> Result<(), Box<dyn std::error::Error>>
{
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("packets.bx");
    let packets = "pub struct Leaf { tag: u8 } pub struct Packet { item: Leaf }";
    std::fs::write(&path, packets)?;
    let text = r#"use packets as bus;
fn first(xs: bus::Packet[2]) -> bus::Leaf { xs[0].item }"#;
    let (mut sources, facts) = Sources::checked(&dir.path().join("root.bx"), text)?;
    let root = Arc::clone(&sources.root);
    let library = Arc::clone(&sources.imports[&path]);
    let module = root.bindings.occurrences("bus").nth(1).unwrap();
    let item = root.bindings.occurrences("item").next().unwrap();
    let mut syntax = SourceQueries::new(&mut sources, None);
    let target = syntax.definition_at(&root, module).unwrap();
    assert!(Arc::ptr_eq(target.file(), &library));
    assert!(target.name().is_none());
    assert_eq!(target.reference_scope(), None);
    assert!(target.reference_contexts(root.path()).is_none());
    assert!(!target.may_be_referenced_in(text));
    assert!(target.reference_candidates(&root.bindings).next().is_none());
    assert!(!syntax.refers_to(&root, module, &target));
    // The file's own import binding is still meaningful for local queries.
    let uses = syntax.references_in_file(&root, module).unwrap();
    assert_eq!(
        uses.iter().map(|name| name.text()).collect::<Vec<_>>(),
        ["packets", "bus", "bus", "bus"]
    );
    assert!(syntax.type_definition_at(&root, module).is_none());
    assert!(syntax.definition_at(&root, item).is_none());
    assert!(syntax.type_definition_at(&root, item).is_none());

    let mut checked = SourceQueries::new(&mut sources, Some(&facts));
    let field = checked.definition_at(&root, item).unwrap();
    let ty = checked.type_definition_at(&root, item).unwrap();
    let packet = library.bindings.global("Packet").unwrap();
    assert!(field.name().unwrap() == packet.declared_member("item").unwrap());
    assert!(ty.name().unwrap() == library.bindings.global("Leaf").unwrap());

    // A different file from the same check cannot supply the destination
    // token, even if the provider returns it for the requested path.
    sources.imports.insert(path.clone(), Arc::clone(&root));
    let mut checked = SourceQueries::new(&mut sources, Some(&facts));
    assert!(checked.definition_at(&root, item).is_none());
    assert!(checked.type_definition_at(&root, item).is_none());

    // Only the destination changed parses. The type-only library still
    // supports ordinary qualified names, but not the check's token links.
    let reparsed = Arc::new(File {
        path: path.clone(),
        bindings: SourceBindings::from_bx(packets, &parse_module_with_locations(packets))?,
    });
    sources.imports.insert(path, Arc::clone(&reparsed));
    let mut checked = SourceQueries::new(&mut sources, Some(&facts));
    assert!(checked.definition_at(&root, item).is_none());
    assert!(checked.type_definition_at(&root, item).is_none());
    let written = root.bindings.occurrences("Packet").next().unwrap();
    let target = checked.definition_at(&root, written).unwrap();
    assert!(target.name() == reparsed.bindings.global("Packet"));
    Ok(())
}

#[test]
fn local_references_respect_disjoint_loop_scopes_and_enclosing_functions() -> Result<(), String> {
    let text = r#"fn f(a: u8) -> u8 {
    for (i, a): (u32, uN[u32:(uN[a]:8)]) in u32:0..u32:2 { a }(a)
}
fn g(a: u8) -> u8 { a }"#;
    let path = Path::new("root.bx");
    let root = Arc::new(File {
        path: path.to_owned(),
        bindings: SourceBindings::from_bx(text, &parse_module_with_locations(text))?,
    });
    let mut sources = Sources {
        root: Arc::clone(&root),
        imports: BTreeMap::new(),
    };
    let mut syntax = SourceQueries::new(&mut sources, None);
    let a: Vec<_> = root.bindings.occurrences("a").collect();
    // The loop binder is visible in the annotation and body but not the seed.
    assert!(syntax.references_in_file(&root, a[3]).unwrap() == a[1..4]);
    assert!(syntax.references_in_file(&root, a[4]).unwrap() == [a[0], a[4]]);
    assert!(syntax.references_in_file(&root, a[5]).unwrap() == a[5..]);
    Ok(())
}

#[test]
fn reference_contexts_distinguish_search_files_from_checked_imports() -> Result<(), String> {
    let packets = Path::new("packets.bx");
    let facade = Path::new("facade.bx");
    let caller = Path::new("caller.bx");
    let (mut sources, facts) = Sources::checked(packets, "pub struct Packet { valid: bool }")?;
    let root = Arc::clone(&sources.root);
    let packet = root.bindings.global("Packet").unwrap();
    let target = SourceQueries::new(&mut sources, Some(&facts))
        .definition_at(&root, packet)
        .unwrap();
    let mut contexts = target.reference_contexts(caller).unwrap();
    assert!(contexts.needs_callers());
    assert!(contexts.searches_other_files());

    // Neither the checking root nor an external import is a search file
    // just because it contributed to a check.
    contexts.add_check(caller, [packets, facade, Path::new("external.bx")]);
    contexts.add_check(packets, []);
    contexts.add_check(facade, []);
    contexts.add_file(facade.to_owned());

    let context = |root, path| ReferenceContext { root, path };
    let mut files = contexts.files();
    let other = files.next().unwrap();
    assert!(!other.is_definition);
    assert_eq!(other.primary, context(facade, facade));
    assert!(!other.primary.is_import());
    assert!(other.additional().eq([context(caller, facade)]));
    let definition = files.next().unwrap();
    assert!(definition.is_definition);
    assert_eq!(definition.primary, context(caller, packets));
    assert!(definition.primary.is_import());
    assert!(definition.additional().eq([context(packets, packets)]));
    assert!(files.next().is_none());
    Ok(())
}

#[cfg(unix)]
#[test]
fn reference_contexts_keep_the_checkers_spelling_of_an_alias()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let src = dir.path().join("src");
    let alias = dir.path().join("alias");
    std::fs::create_dir(&src)?;
    std::os::unix::fs::symlink(&src, &alias)?;
    let packets = src.join("packets.bx");
    let selected = alias.join("packets.bx");
    let facade = src.join("facade.bx");
    let open = alias.join("facade.bx");
    let caller = dir.path().join("caller.bx");
    let (mut sources, facts) = Sources::checked(&selected, "pub struct Packet { valid: bool }")?;
    let root = Arc::clone(&sources.root);
    let packet = root.bindings.global("Packet").unwrap();
    let target = SourceQueries::new(&mut sources, Some(&facts))
        .definition_at(&root, packet)
        .unwrap();

    // Navigation reached the declaration through alias/, but this same
    // caller's checked facts use src/. Neither spelling can replace the other.
    let mut contexts = target.reference_contexts(&caller).unwrap();
    contexts.add_check(&caller, [packets.as_path(), facade.as_path()]);
    contexts.add_file(open.clone());
    contexts.add_file(facade.clone());
    contexts.add_file(packets.clone());
    let mut files = contexts.files();
    let other = files.next().unwrap();
    assert_eq!(other.primary.path, open);
    assert!(other.additional().eq([ReferenceContext {
        root: &caller,
        path: &facade
    }]));
    let definition = files.next().unwrap();
    assert_eq!(definition.primary.path, selected);
    assert!(definition.additional().eq([ReferenceContext {
        root: &caller,
        path: &packets
    }]));
    assert!(files.next().is_none());
    Ok(())
}

#[test]
fn private_method_references_can_need_a_callers_specialization()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("packets.bx");
    let packets = r#"pub struct Packet { valid: bool }
impl Packet {
    fn ok(self) -> bool { self.valid }
    pub fn copy(self) -> Self { self }
}
fn helper(x: bool) -> bool { x }
pub fn ready<T>(p: T) -> bool { let (q, _) = (p, false); helper(q.ok()) }"#;
    std::fs::write(&path, packets)?;
    // Select the private declaration in the library's own parse.
    let (mut standalone, own_facts) = Sources::checked(&path, packets)?;
    let own = Arc::clone(&standalone.root);
    let method = own.bindings.occurrences("ok").next().unwrap();
    let mut own_queries = SourceQueries::new(&mut standalone, Some(&own_facts));
    let target = own_queries.definition_at(&own, method).unwrap();
    assert_eq!(target.reference_scope(), Some(FileLocalWithCallers));
    let mut candidates = target.reference_candidates(&own.bindings);
    assert!(candidates.next() == Some(method));
    let call = candidates.next().unwrap();
    assert!(candidates.next().is_none());
    assert!(!own_queries.refers_to(&own, call, &target));

    // The importing check knows the receiver type at the same call.
    let text = "use packets; fn read(p: packets::Packet) -> bool { packets::ready(p.copy()) }";
    let (mut sources, facts) = Sources::checked(&dir.path().join("root.bx"), text)?;
    let caller = Arc::clone(&sources.root);
    let library = Arc::clone(&sources.imports[&path]);
    let mut contexts = target.reference_contexts(own.path()).unwrap();
    assert!(contexts.needs_callers());
    assert!(!contexts.searches_other_files());
    contexts.add_check(caller.path(), [library.path()]);
    contexts.add_file(caller.path.clone());
    let mut files = contexts.files();
    let definition = files.next().unwrap();
    assert!(definition.is_definition);
    assert!(definition.additional().eq([ReferenceContext {
        root: caller.path(),
        path: library.path(),
    }]));
    assert!(files.next().is_none());

    let mut queries = SourceQueries::new(&mut sources, Some(&facts));
    // The caller's specialization does not apply to the standalone parse,
    // even though the provider can load the checked destination.
    assert!(!queries.refers_to(&own, call, &target));
    let call = library.bindings.name_for_token(call.name_token()).unwrap();
    assert!(queries.refers_to(&library, call, &target));
    for (word, scope) in [
        ("q", FileLocal),
        ("helper", FileLocal),
        ("copy", CrossFile),
        ("ready", CrossFile),
        ("Packet", CrossFile),
    ] {
        let name = library.bindings.occurrences(word).last().unwrap();
        let target = queries.definition_at(&library, name).unwrap();
        assert_eq!(target.reference_scope(), Some(scope), "{word}");
        if scope == FileLocal {
            let mut contexts = target.reference_contexts(own.path()).unwrap();
            assert!(!contexts.needs_callers());
            assert!(!contexts.searches_other_files());
            contexts.add_check(caller.path(), [library.path()]);
            let definition = contexts.files().next().unwrap();
            assert!(definition.additional().next().is_none());
        }
    }
    Ok(())
}

#[test]
fn aliases_can_expose_members_of_private_types() -> Result<(), String> {
    let text = r#"enum State: u1 { Idle = 0 }
struct Frame { state: State }
pub type Status = State;
pub type Packet = Frame;"#;
    let (mut sources, facts) = Sources::checked(Path::new("root.bx"), text)?;
    let root = Arc::clone(&sources.root);
    let mut queries = SourceQueries::new(&mut sources, Some(&facts));
    for (word, scope) in [
        ("State", FileLocal),
        ("Frame", FileLocal),
        ("Idle", CrossFile),
        ("state", CrossFile),
        ("Status", CrossFile),
        ("Packet", CrossFile),
    ] {
        let name = root.bindings.occurrences(word).next().unwrap();
        let target = queries.definition_at(&root, name).unwrap();
        assert_eq!(target.reference_scope(), Some(scope), "{word}");
    }
    Ok(())
}

#[test]
fn specializations_can_agree_on_only_the_declaration_or_only_the_type() -> Result<(), String> {
    let text = r#"struct Leaf { flag: bool }
struct A { item: Leaf }
struct B { item: Leaf }
struct Wrap<T> { data: T }
struct Outer<T> { inner: Wrap<T> }
fn get<T>(o: Outer<T>) -> Leaf { o.inner.data.item }
fn both(a: Outer<A>, b: Outer<B>) -> (Leaf, Leaf) { (get(a), get(b)) }"#;
    let (mut sources, facts) = Sources::checked(Path::new("root.bx"), text)?;
    let root = Arc::clone(&sources.root);
    let inner = root.bindings.occurrences("inner").last().unwrap();
    let item = root.bindings.occurrences("item").last().unwrap();

    // Syntax alone finds Wrap, but a checked conflict between Wrap<A> and
    // Wrap<B> must not fall back to that plausible answer.
    let mut syntax = SourceQueries::new(&mut sources, None);
    let written = syntax.type_definition_at(&root, inner).unwrap();
    assert!(written.name().unwrap() == root.bindings.global("Wrap").unwrap());
    let mut queries = SourceQueries::new(&mut sources, Some(&facts));
    let field = queries.definition_at(&root, inner).unwrap();
    assert!(field.name() == root.bindings.occurrences("inner").next());
    assert!(queries.type_definition_at(&root, inner).is_none());
    assert!(queries.definition_at(&root, item).is_none());
    for decl in root.bindings.occurrences("item").take(2) {
        let candidate = queries.definition_at(&root, decl).unwrap();
        assert!(!queries.refers_to(&root, item, &candidate));
    }
    let ty = queries.type_definition_at(&root, item).unwrap();
    assert!(ty.name().unwrap() == root.bindings.global("Leaf").unwrap());
    Ok(())
}

#[test]
fn a_checked_primitive_result_can_still_name_a_written_alias() -> Result<(), String> {
    let text = r#"type Byte = u8;
struct Packet { data: Byte }
impl Packet { fn read(self) -> Byte { self.data } }
fn first(xs: Packet[2]) -> Byte { let value = xs[0].read(); value }"#;
    let (mut sources, facts) = Sources::checked(Path::new("root.bx"), text)?;
    let root = Arc::clone(&sources.root);
    let mut queries = SourceQueries::new(&mut sources, Some(&facts));
    let byte = root.bindings.global("Byte").unwrap();
    for word in ["read", "value"] {
        let name = root.bindings.occurrences(word).last().unwrap();
        let ty = queries.type_definition_at(&root, name).unwrap();
        assert!(ty.name().unwrap() == byte, "{word}");
    }
    Ok(())
}

#[test]
fn deferred_bindings_reuse_the_analysis_map_even_after_errors() -> Result<(), String> {
    let path = Path::new("root.bx");
    for text in [
        "fn f() -> u8 { u8:1 }",
        "fn f() -> u8 { true }",
        "fn f() -> u8 { u8:1 } fn unfinished(",
    ] {
        let check = analyze_source(text, path, &ImportOptions::default(), &BTreeMap::new());
        let original = match &check.parsed {
            Ok(tree) => Arc::downgrade(&tree.locations),
            Err(error) => Arc::downgrade(error.locations.as_ref().expect("partial parse")),
        };
        let sources = check.into_binding_sources().sources;
        let source = sources.root.ok_or("missing root source map")?;
        let bindings = source.bindings(text);
        assert!(Arc::ptr_eq(
            &original.upgrade().unwrap(),
            bindings.locations()
        ));
    }
    Ok(())
}

#[test]
fn partial_import_keeps_its_map_and_lookup_inputs() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("root.bx");
    let library = dir.path().join("packets.bx");
    let shadow = library.with_extension("x");
    // An unfinished use fails during import discovery, before the usual
    // dependency-ordered parse. The preceding function is still navigable.
    let text = "pub fn id(x: bool) -> bool { x } use unfinished::";
    std::fs::write(&library, text)?;
    let options = ImportOptions::default();
    let analysis = analyze_source("use packets;", &root, &options, &BTreeMap::new());
    let error = analysis.imports[&library].parsed.as_ref().unwrap_err();
    let original = Arc::downgrade(error.locations.as_ref().expect("partial parse"));
    let diagnostics = analysis.diagnostics.clone();
    let check = analysis.into_binding_sources();
    assert_eq!(check.diagnostics, diagnostics);
    assert_eq!(check.diagnostics[0].file, library);
    assert!(check.dependencies.contains(&library));
    assert!(check.dependencies.contains(&shadow));

    let import = &check.sources.imports[&library];
    assert_eq!(import.text, text);
    let bindings = import.source.as_ref().unwrap().bindings(&import.text);
    assert!(Arc::ptr_eq(
        &original.upgrade().unwrap(),
        bindings.locations()
    ));
    assert!(bindings.global("id").is_some());

    // A previously missing DSLX file takes precedence over the BX library.
    let resolver = SourceResolver::default();
    let inputs = &check.sources.import_inputs;
    assert!(inputs.metadata_matches(&resolver));
    std::fs::write(shadow, "pub fn id(x: bool) -> bool { x }")?;
    assert!(!inputs.metadata_matches(&resolver));
    Ok(())
}

#[test]
fn checked_links_accept_separate_bindings_from_the_same_parse() -> Result<(), String> {
    let path = Path::new("root.bx");
    let text = r#"struct Packet { valid: bool }
fn read(xs: Packet[2]) -> bool { xs[0].valid }"#;
    let check = analyze_source(text, path, &ImportOptions::default(), &BTreeMap::new());
    assert_eq!(check.diagnostics, []);
    let file = || -> Result<_, String> {
        Ok(Arc::new(File {
            path: path.to_owned(),
            bindings: SourceBindings::from_bx(text, &check.parsed)?,
        }))
    };
    let mut sources = Sources {
        root: file()?,
        imports: BTreeMap::new(),
    };
    let view = file()?;
    drop(check.parsed);
    let selector = view.bindings.occurrences("valid").last().unwrap();
    let mut queries = SourceQueries::new(&mut sources, Some(&check.facts));
    let target = queries.definition_at(&view, selector).unwrap();
    assert!(Arc::ptr_eq(target.file(), &sources.root));
    assert!(target.name() == sources.root.bindings.occurrences("valid").next());
    Ok(())
}

#[test]
fn matching_bytes_do_not_make_names_or_facts_interchangeable() -> Result<(), String> {
    let text = r#"struct Packet { valid: bool }
fn copy(p: Packet) -> Packet { let (q, _) = (p, false); q }"#;
    let (mut sources, facts) = Sources::checked(Path::new("root.bx"), text)?;
    let root = Arc::clone(&sources.root);
    let other = Arc::new(File {
        path: root.path.clone(),
        bindings: SourceBindings::from_bx(text, &parse_module_with_locations(text))?,
    });
    let name = root.bindings.occurrences("q").last().unwrap();
    let foreign = other.bindings.occurrences("q").last().unwrap();
    assert_eq!(name.name_token(), foreign.name_token());
    let mut queries = SourceQueries::new(&mut sources, Some(&facts));
    let ty = queries.type_definition_at(&root, name).unwrap();
    assert!(ty.name().unwrap() == root.bindings.global("Packet").unwrap());
    assert!(queries.definition_at(&root, foreign).is_none());
    assert!(queries.type_definition_at(&root, foreign).is_none());

    // The new parse has its own local binding but no checked tuple element
    // type.
    let decl = queries.definition_at(&other, foreign).unwrap();
    assert!(decl.name() == other.bindings.occurrences("q").next());
    assert!(queries.type_definition_at(&other, foreign).is_none());
    // Unlike a NameRef, a reference target can come from another root.
    assert!(queries.refers_to(&root, name, &decl));
    assert!(!queries.refers_to(&root, foreign, &decl));
    Ok(())
}

#[test]
fn reference_candidates_cover_self_across_independent_parses() -> Result<(), String> {
    let text = r#"struct Packet { valid: bool }
impl Packet { fn copy(self) -> Self { self } }
struct Other { valid: bool }
impl Other { fn copy(self) -> Self { self } }"#;
    let (mut sources, facts) = Sources::checked(Path::new("root.bx"), text)?;
    let root = Arc::clone(&sources.root);
    let mut queries = SourceQueries::new(&mut sources, Some(&facts));
    let packet = root.bindings.global("Packet").unwrap();
    let target = queries.definition_at(&root, packet).unwrap();
    assert!(target.may_be_referenced_in("use wire::Packet;"));
    assert!(!target.may_be_referenced_in("impl Other { fn copy(self) -> Self { self } }"));

    // The search file can be a different parse of the same revision.
    let file = Arc::new(File {
        path: root.path.clone(),
        bindings: SourceBindings::from_bx(text, &parse_module_with_locations(text))?,
    });
    let references = target
        .reference_candidates(&file.bindings)
        .filter(|&name| queries.refers_to(&file, name, &target))
        .collect::<Vec<_>>();
    assert_eq!(
        references
            .iter()
            .map(|name| name.text())
            .collect::<Vec<_>>(),
        ["Packet", "Packet", "Self"]
    );
    // Declaration inclusion is independent of which parse supplied the target.
    for (include, expected) in [(false, &references[1..]), (true, &references[..])] {
        let mut matches = target.references_in(&file, include);
        matches.consider(&mut queries, &root);
        assert!(matches.names().eq(expected.iter().copied()));
    }
    // Scanning every name must give the same sites in the same order.
    let all = (0..file.bindings.locations().tokens.len())
        .filter_map(|i| file.bindings.name_for_token(i))
        .filter(|&name| queries.refers_to(&file, name, &target));
    assert!(all.eq(references));
    Ok(())
}

#[test]
fn reference_matches_combine_callers_in_source_order() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let wire = dir.path().join("wire.bx");
    let packet = "pub struct Packet { a: bool, b: u8, c: u16, valid: bool }";
    std::fs::write(&wire, packet)?;
    let (mut types, facts) = Sources::checked(&wire, packet)?;
    let declarations = Arc::clone(&types.root);
    let field = declarations.bindings.occurrences("valid").next().unwrap();
    let target = SourceQueries::new(&mut types, Some(&facts))
        .definition_at(&declarations, field)
        .unwrap();

    let path = dir.path().join("facade.bx");
    let facade = r#"pub fn first<T>(packet: T) -> bool { packet.valid }
pub fn second<T>(packet: T) -> bool { packet.valid }"#;
    std::fs::write(&path, facade)?;
    let (mut standalone, facts) = Sources::checked(&path, facade)?;
    let file = Arc::clone(&standalone.root);
    // Excluding the declaration must not hide a use at the same token
    // number and byte range in a different file.
    let first = file.bindings.occurrences("valid").next().unwrap();
    assert_eq!(field.name_token(), first.name_token());
    assert_eq!(field.span(), first.span());
    let mut matches = target.references_in(&file, false);
    matches.consider(
        &mut SourceQueries::new(&mut standalone, Some(&facts)),
        &file,
    );
    assert!(matches.names().next().is_none());
    assert!(!matches.is_complete());

    // Two different callers resolve the later occurrence before a third
    // resolves the earlier one. Return each name once from the original parse.
    for (i, function) in ["second", "second", "first"].into_iter().enumerate() {
        let caller = dir.path().join(format!("caller_{i}.bx"));
        let text = format!(
            "use facade; use wire::Packet; fn read(p: Packet) -> bool {{ facade::{function}(p) }}"
        );
        let (mut sources, facts) = Sources::checked(&caller, &text)?;
        let imported = Arc::clone(&sources.imports[&path]);
        matches.consider(
            &mut SourceQueries::new(&mut sources, Some(&facts)),
            &imported,
        );
        let mut expected = file.bindings.occurrences("valid");
        if function == "second" {
            assert!(!matches.is_complete());
            assert!(matches.names().eq(expected.nth(1)));
        } else {
            assert!(matches.is_complete());
            assert!(matches.names().eq(expected));
        }
    }
    Ok(())
}

#[test]
fn reference_matches_follow_spans_when_token_numbers_differ() -> Result<(), String> {
    // A DSLX outline splits `>>` into two tokens. Both parses agree about
    // the parameter and use following the shift, but not their token IDs.
    let text = "const N = u8:8 >> u3:1; fn read(x: bool) -> bool { x }";
    let (mut sources, _) = Sources::checked(Path::new("root.bx"), text)?;
    let bx = Arc::clone(&sources.root);
    let outline = Arc::new(File {
        path: bx.path.clone(),
        bindings: SourceBindings::from_dslx(text, &parse_dslx_outline_with_locations(text))?,
    });
    let parameter = bx.bindings.occurrences("x").next().unwrap();
    let mut queries = SourceQueries::new(&mut sources, None);
    let target = queries.definition_at(&bx, parameter).unwrap();
    let mut names = outline.bindings.occurrences("x");
    assert_ne!(parameter.name_token(), names.next().unwrap().name_token());
    let use_site = names.next().unwrap();
    let mut matches = target.references_in(&outline, false);
    matches.consider(&mut queries, &bx);
    assert!(matches.names().eq([use_site]));
    assert!(matches.is_complete());
    assert!(queries.refers_to(&outline, use_site, &target));
    Ok(())
}

#[test]
fn references_distinguish_shadowed_declarations() -> Result<(), String> {
    let text = "fn flip(x: bool) -> bool { let x = !x; x }";
    let (mut sources, facts) = Sources::checked(Path::new("root.bx"), text)?;
    let root = Arc::clone(&sources.root);
    let mut queries = SourceQueries::new(&mut sources, Some(&facts));
    let parameter = root.bindings.occurrences("x").next().unwrap();
    let target = queries.definition_at(&root, parameter).unwrap();
    let matches = target
        .reference_candidates(&root.bindings)
        .map(|name| queries.refers_to(&root, name, &target))
        .collect::<Vec<_>>();
    assert_eq!(matches, [true, false, true, false]);
    Ok(())
}

#[test]
fn reference_matches_require_the_same_file_and_revision() -> Result<(), Box<dyn std::error::Error>>
{
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("root.bx");
    let other = dir.path().join("other.bx");
    let text = "fn read(x: bool) -> bool { x }";
    let edit = "fn copy(x: bool) -> bool { x }";
    let (mut sources, facts) = Sources::checked(&path, text)?;
    let root = Arc::clone(&sources.root);
    let mut queries = SourceQueries::new(&mut sources, Some(&facts));
    let name = root.bindings.occurrences("x").next().unwrap();
    let original_use = root.bindings.occurrences("x").last().unwrap();
    let target = queries.definition_at(&root, name).unwrap();

    // Every revision has an x parameter at the same token. Alternate the
    // snapshots on both sides of the comparison within a single search.
    #[cfg(unix)]
    let alias = {
        std::fs::write(&path, text)?;
        let alias = dir.path().join("alias.bx");
        std::os::unix::fs::symlink(&path, &alias)?;
        alias
    };
    let cases = [
        (&path, text, true),
        (&path, edit, false),
        (&other, text, false),
        #[cfg(unix)]
        (&alias, text, true),
        #[cfg(unix)]
        (&alias, edit, false),
    ];
    for (path, source, expected) in cases {
        let file = Arc::new(File {
            path: path.clone(),
            bindings: SourceBindings::from_bx(source, &parse_module_with_locations(source))?,
        });
        let use_site = file.bindings.occurrences("x").last().unwrap();
        assert_eq!(queries.refers_to(&file, use_site, &target), expected);
        let reverse = queries.definition_at(&file, use_site).unwrap();
        assert_eq!(queries.refers_to(&root, name, &reverse), expected);

        // The use resolves in its own check in every case. Its token only
        // describes a use in the original file if both path and text agree.
        let mut matches = reverse.references_in(&root, false);
        matches.consider(&mut queries, &file);
        assert!(matches.names().eq(expected.then_some(original_use)));
    }
    Ok(())
}
