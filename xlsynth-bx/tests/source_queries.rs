// SPDX-License-Identifier: Apache-2.0

//! Exercise definition queries with the exact source maps of a BX check,
//! independently of any editor's document cache or position encoding.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use xlsynth_bx::{
    ImportOptions, ImportSpec, NameRef, ResolvedImport, SemanticFacts, SourceBindings, SourceFile,
    SourceProvider, SourceQueries, SourceResolver, analyze_source, parse_module_with_locations,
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

/// The files belonging to one successful check, with no edits or evictions.
struct Sources {
    root: Arc<File>,
    imports: BTreeMap<PathBuf, Arc<File>>,
}

impl Sources {
    /// Index the checker's parses rather than reparsing the same text.
    fn checked(path: &Path, text: &str) -> Result<(Self, SemanticFacts), String> {
        let check = analyze_source(text, path, &ImportOptions::default(), &BTreeMap::new());
        assert_eq!(check.diagnostics, []);
        let root = Arc::new(File {
            path: path.to_owned(),
            bindings: SourceBindings::from_bx(text, &check.parsed)?,
        });
        let mut imports = BTreeMap::new();
        for (path, source) in check.imports {
            let bindings = SourceBindings::from_bx(source.text, &source.parsed)?;
            imports.insert(path.clone(), Arc::new(File { path, bindings }));
        }
        Ok((Self { root, imports }, check.facts))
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

    fn is_current(&mut self, file: &Arc<File>) -> bool {
        self.load(file.path())
            .is_some_and(|f| Arc::ptr_eq(&f, file))
    }
}

#[test]
fn computed_receiver_needs_facts_but_its_import_does_not() -> Result<(), Box<dyn std::error::Error>>
{
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("packets.bx");
    std::fs::write(
        &path,
        "pub struct Leaf { tag: u8 } pub struct Packet { item: Leaf }",
    )?;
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
    assert!(syntax.type_definition_at(&root, module).is_none());
    assert!(syntax.definition_at(&root, item).is_none());
    assert!(syntax.type_definition_at(&root, item).is_none());

    let mut checked = SourceQueries::new(&mut sources, Some(&facts));
    let field = checked.definition_at(&root, item).unwrap();
    let ty = checked.type_definition_at(&root, item).unwrap();
    let packet = library.bindings.global("Packet").unwrap();
    assert!(field.name().unwrap() == packet.declared_member("item").unwrap());
    assert!(ty.name().unwrap() == library.bindings.global("Leaf").unwrap());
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
    Ok(())
}
