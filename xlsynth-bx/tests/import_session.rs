// SPDX-License-Identifier: Apache-2.0

//! A warm DSLX graph must not change what an independent BX caller sees.

mod support;

use std::{error::Error, fmt::Write, fs, path::Path, thread};
use support::search_paths;
use tempfile::tempdir;
use xlsynth_bx::{
    CompilationSession, ImportOptions, ImportStats, ResetBehavior, check_source_with_options,
    compile_with_options, empty_package, lower_module,
};
use xlsynth_pir::ir::Type;

#[test]
fn warm_parametric_root_fits_on_a_worker_stack() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("shared.x"),
        "pub fn pass<N: u32>(x: uN[N]) -> uN[N] { x }",
    )?;
    fs::write(
        dir.path().join("first.x"),
        "import shared; pub fn run(x: u32) -> u32 { shared::pass(x) }",
    )?;
    // Flat declarations keep parsing shallow. The second root reuses the
    // first root's shared::pass<32> at the end of a deep call chain.
    let mut root =
        String::from("import shared;\nfn step_0<N: u32>(x: uN[N]) -> uN[N] { shared::pass(x) }\n");
    const DEPTH: usize = 960;
    for i in 1..=DEPTH {
        writeln!(
            root,
            "fn step_{i}<N: u32>(x: uN[N]) -> uN[N] {{ step_{}(x) }}",
            i - 1
        )?;
    }
    writeln!(root, "pub fn run(x: u32) -> u32 {{ step_{DEPTH}(x) }}")?;
    fs::write(dir.path().join("second.x"), root)?;

    thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(move || -> Result<(), String> {
            let options = search_paths(&[dir.path()]);
            let mut session = CompilationSession::new(&options);
            session.check_source("use first;")?;
            assert_eq!(session.last_import_stats().native_contexts, 1);
            // Calling run forces native IR conversion as well as typechecking.
            let source = r#"use second;
pub block Deep(clk, x: u32) -> u32 {
    reg q: u32 = 0;
    q := second::run(x);
    q
}"#;
            let reset = ResetBehavior::default();
            let warm = session.compile(source, empty_package("p"), reset)?;
            assert_eq!(session.last_import_stats().native_contexts, 0);
            let one_shot = compile_with_options(source, empty_package("p"), reset, &options)?;
            assert_eq!(warm.to_string(), one_shot.to_string());
            Ok(())
        })?
        .join()
        .expect("BX worker panicked")?;
    Ok(())
}

#[test]
fn independent_inference_passes_reuse_only_matching_declarations() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("shared.x"),
        "pub fn id(x: u32) -> u32 { x }",
    )?;
    for (root, width) in [("left", 8), ("right", 16)] {
        fs::write(
            dir.path().join(format!("{root}.x")),
            format!(
                "import shared;
                 pub struct A {{ data: u{width} }}
                 pub struct B {{ data: u{width} }}"
            ),
        )?;
    }
    let options = search_paths(&[dir.path()]);
    let mut session = CompilationSession::new(&options);
    assert_eq!(session.last_import_stats(), ImportStats::default());
    // Each body infers its literal's width from a different nominal type.
    // Changing roots preserves the spellings and arity but changes both types.
    for (i, (root, checks)) in [
        ("left", 2),
        ("left", 0),
        ("right", 2),
        ("right", 0),
        ("left", 2),
    ]
    .into_iter()
    .enumerate()
    {
        let source = format!(
            r#"use {root}::{{A, B}};
fn first() -> u32 {{ let n = 1; let a = A {{ data: n }}; (!a.data) as u32 }}
fn second() -> u32 {{ let n = 2; let b = B {{ data: n }}; (!b.data) as u32 }}
pub block Pipe_{i}(clk) -> u32 {{
    reg q: u32 = 0;
    q := first() + second();
    q
}}"#
        );
        let reset = ResetBehavior::default();
        let expected = compile_with_options(&source, empty_package("p"), reset, &options)?;
        let actual = session.compile(&source, empty_package("p"), reset)?;
        assert_eq!(actual.to_string(), expected.to_string());
        assert_eq!(
            session.last_import_stats(),
            ImportStats {
                inference_probes: 2,
                native_contexts: if i == 0 { 2 } else { 0 },
                declaration_checks: checks,
            }
        );
    }
    assert!(session.check_source("invalid BX").is_err());
    assert_eq!(session.last_import_stats(), ImportStats::default());
    Ok(())
}

#[test]
fn bare_struct_inference_defers_only_required_arguments() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("records.x"),
        r#"pub struct Word<N: u32, M: u32 = {N + u32:1}> { data: uN[M] }
pub type Byte = Word<7>;
pub struct Defaulted<N: u32 = {7}, M: u32 = {N + u32:1}> { data: uN[M] }
pub struct Marker { data: u8 }"#,
    )?;
    let options = search_paths(&[dir.path()]);
    let mut session = CompilationSession::new(&options);
    // The annotation supplies Word's missing N. The other two constructors
    // must still provide field widths to inference without an annotation.
    let source = r#"use records;
fn required(x: u8) -> u8 {
    let n = 1;
    let a: records::Byte = records::Word { data: x };
    let b = records::Marker { data: n };
    a.data + b.data
}
fn defaults() -> u8 { let n = 2; let a = records::Defaulted { data: n }; !a.data }
fn alias() -> u8 { let n = 3; let a = records::Byte { data: n }; !a.data }
"#;
    session.compile(source, empty_package("p"), ResetBehavior::default())?;
    assert_eq!(
        session.last_import_stats(),
        ImportStats {
            inference_probes: 3,
            native_contexts: 2,
            declaration_checks: 2,
        }
    );

    // A mandatory annotation still goes through DSLX and reports the missing N.
    let error = session
        .check_source("use records; fn bad(x: records::Word) -> u8 { x.data }")
        .unwrap_err();
    assert_eq!(
        error,
        "fn 'bad': xlsynth error: INVALID_ARGUMENT: TypeInferenceError: 0bx_named_0.x:2:19-2:34 Could not infer parametric(s) for instance of struct Word: N"
    );
    Ok(())
}

#[test]
fn forwarded_u1_uses_the_imported_bool_formal_during_inference() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("records.x"),
        r#"pub struct Flag<B: bool> { x: uN[if B { 8 } else { 4 }] }
pub struct Result { x: u32 }"#,
    )?;
    let options = search_paths(&[dir.path()]);
    let mut session = CompilationSession::new(&options);
    // Only take's Flag<B> argument fixes the width of n. The earlier
    // complements must reflect that width, even before checking the call.
    let source = r#"use records;
fn take<B: u1>(a: records::Flag<B>) -> records::Result {
    records::Result { x: a.x as u32 }
}
#[allow(local_let_as_const)]
fn wide() -> u32 {
    let n = 1;
    const_assert!((!n) as u32 == 254);
    take<u1:1>(records::Flag { x: n }).x
}
#[allow(local_let_as_const)]
fn narrow() -> u32 {
    let n = 1;
    const_assert!((!n) as u32 == 14);
    take<u1:0>(records::Flag { x: n }).x
}
"#;
    session.compile(source, empty_package("p"), ResetBehavior::default())?;
    assert_eq!(
        session.last_import_stats(),
        ImportStats {
            inference_probes: 2,
            native_contexts: 2,
            declaration_checks: 2,
        }
    );
    Ok(())
}

#[test]
fn imported_word_matches_a_local_type_across_distinct_blocks() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("shared.x"),
        "pub type Word = bits[32]; pub fn id(x: Word) -> Word { x }",
    )?;
    let options = search_paths(&[dir.path()]);
    let mut session = CompilationSession::new(&options);
    let reset = ResetBehavior::default();
    let mut expected = empty_package("design");
    let mut actual = empty_package("design");
    for name in ["First", "Second"] {
        let block = format!(
            "pub block {name}(clk, x: Word) -> Word {{ reg q: Word = zero!(); q := x; q }}"
        );
        expected = compile_with_options(
            &format!("type Word = bits[32]; {block}"),
            expected,
            reset,
            &options,
        )?;
        actual = session.compile(&format!("use shared::Word; {block}"), actual, reset)?;
        assert_eq!(actual.to_string(), expected.to_string());
    }
    Ok(())
}

#[test]
fn overlapping_imports_keep_bindings_and_source_positions_local() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let shared = dir.path().join("shared.x");
    fs::write(&shared, "pub fn bump(x: u8) -> u8 {\n    x + 1\n}")?;
    for (root, width) in [("left", 8), ("right", 16)] {
        fs::write(
            dir.path().join(format!("{root}.x")),
            format!(
                r#"import shared;
pub type Word = u{width};
pub fn step(x: Word) -> Word {{ shared::bump(x as u8) as Word }}"#
            ),
        )?;
    }
    let options = search_paths(&[dir.path()]);
    let mut session = CompilationSession::new(&options);
    let reset = ResetBehavior::default();
    for (root, name) in [("left", "First"), ("right", "Second"), ("left", "Third")] {
        let source = format!(
            r#"use {root}::{{Word, step}};
pub block {name}(clk, x: Word) -> Word {{
    reg q: Word = zero!();
    q := step(x);
    q
}}"#
        );
        let expected = compile_with_options(&source, empty_package("design"), reset, &options)?;
        let actual = session.compile(&source, empty_package("design"), reset)?;
        assert_eq!(actual.to_string(), expected.to_string());
        let bump = actual.get_fn("__shared__bump").ok_or("missing bump")?;
        let add = bump.get_node(bump.ret_node_ref.ok_or("missing bump result")?);
        let [pos] = add.pos.as_deref().ok_or("missing position")? else {
            panic!("expected one position for the shared addition");
        };
        assert_eq!(
            Path::new(&actual.file_table.id_to_path[&pos.fileno]),
            shared
        );
        assert_eq!((pos.lineno, pos.colno), (1, 4));
    }
    Ok(())
}

#[test]
fn warnings_and_failed_native_checks_do_not_poison_later_checks() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("ops.x"),
        "pub fn inc(x: u8) -> u8 { x + 1 }",
    )?;
    fs::write(
        dir.path().join("broken.x"),
        "import ops; pub fn wrong(x: u8) -> u16 { ops::inc(x) }",
    )?;
    let options = search_paths(&[dir.path()]);
    let mut session = CompilationSession::new(&options);
    let reset = ResetBehavior::default();
    let warn = "use ops; pub block b(x: u8) -> u8 { ops::inc(x) }";
    let checked = session.check_source(warn)?;
    assert_eq!(checked.warnings().len(), 1);
    assert_eq!(
        checked.warnings(),
        check_source_with_options(warn, &options)?.warnings()
    );
    assert_eq!(
        session
            .compile(warn, empty_package("design"), reset)
            .unwrap_err(),
        compile_with_options(warn, empty_package("design"), reset, &options).unwrap_err()
    );
    let good = "use ops; pub block b(clk, x: u8) -> u8 { reg q: u8; q := ops::inc(x); q }";
    let saved = session.check_source(good)?;
    for bad in [
        "use broken;",
        "use ops::missing;",
        "use ops; fn bad(x: u16) -> u8 { ops::inc(x) }",
    ] {
        assert_eq!(
            session.check_source(bad).unwrap_err(),
            check_source_with_options(bad, &options).unwrap_err()
        );
        assert!(session.check_source(good)?.warnings().is_empty());
    }
    drop(session);
    let expected = compile_with_options(good, empty_package("design"), reset, &options)?;
    dir.close()?;
    let lowered = lower_module(&saved, empty_package("design"), reset)?;
    assert_eq!(lowered.to_string(), expected.to_string());
    Ok(())
}

#[test]
fn native_specializations_stay_local_to_each_caller() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("ops.x"),
        "pub fn flip<K: u8, N: u32>(x: uN[N]) -> uN[N] { x ^ (K as uN[N]) }",
    )?;
    let options = search_paths(&[dir.path()]);
    let mut session = CompilationSession::new(&options);
    let reset = ResetBehavior::default();
    for (width, key) in [(8, 1), (13, 2), (8, 2), (8, 1)] {
        let source = format!(
            "use ops; pub block b(clk, x: u{width}) -> u{width} {{
                reg q: u{width}; q := ops::flip<{key}>(x); q
            }}"
        );
        let expected = compile_with_options(&source, empty_package("design"), reset, &options)?;
        let actual = session.compile(&source, empty_package("design"), reset)?;
        assert_eq!(actual.to_string(), expected.to_string());
    }
    Ok(())
}

#[test]
fn private_aggregate_members_do_not_invalidate_overlapping_imports() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let library = r#"struct Hidden { data: u8 }
enum Mode: u2 { Off = 0, On = 3 }
pub type Pair = (Hidden, Mode);
pub struct Word { data: u8 }
pub fn add<P: Pair>(x: u8) -> u8 { x + P.0.data + (P.1 as u8) }"#;
    for module in ["alpha", "zed"] {
        fs::write(dir.path().join(format!("{module}.x")), library)?;
    }
    let options = search_paths(&[dir.path()]);
    let mut session = CompilationSession::new(&options);
    let reset = ResetBehavior::default();
    // Adding a lexically earlier module used to renumber the private type
    // witnesses in zed.x. Both the ordinary and inference contexts can stay
    // warm even though each graph has different nominal declarations.
    for (i, with_alpha) in [false, true, false, true].into_iter().enumerate() {
        let (extra_use, input) = if with_alpha {
            ("use alpha;", "alpha::add<{zero!<alpha::Pair>()}>(x)")
        } else {
            ("", "x")
        };
        let source = format!(
            r#"use zed;
{extra_use}
fn bias() -> u8 {{
    let n = 1;
    let word = zed::Word {{ data: n }};
    word.data
}}
pub block Pipe(clk, x: u8) -> u8 {{
    reg q: u8 = 0;
    q := zed::add<{{all_ones!<zed::Pair>()}}>({input}) + bias();
    q
}}"#
        );
        let expected = compile_with_options(&source, empty_package("p"), reset, &options)?;
        let actual = session.compile(&source, empty_package("p"), reset)?;
        assert_eq!(actual.to_string(), expected.to_string());
        let stats = session.last_import_stats();
        assert!(stats.inference_probes > 0);
        assert_eq!(stats.native_contexts, if i == 0 { 2 } else { 0 });
    }
    Ok(())
}

#[test]
fn a_new_root_cannot_see_a_previous_graphs_private_type_witness() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("records.x"),
        "struct Hidden { x: u8 } pub type Pair = (Hidden, u8); pub fn id(x: Pair) -> Pair { x }",
    )?;
    // The first graph adds a private witness named BXConstexprType0 to its
    // copy of records.x. The second graph reserves that spelling itself.
    fs::write(
        dir.path().join("other.x"),
        "import records; pub type Bad = records::BXConstexprType0;",
    )?;
    let options = search_paths(&[dir.path()]);
    let mut session = CompilationSession::new(&options);
    session.check_source("use records::Pair; fn pass(x: Pair) -> Pair { x }")?;
    assert_eq!(
        session.check_source("use other;").unwrap_err(),
        check_source_with_options("use other;", &options).unwrap_err()
    );
    Ok(())
}

#[test]
fn fresh_sessions_observe_edits_search_order_and_stdlib() -> Result<(), Box<dyn Error>> {
    let a = tempdir()?;
    let b = tempdir()?;
    let (a, b) = (a.path(), b.path());
    let wire = "pub type Word = u8; pub fn id(x: Word) -> Word { x }";
    fs::write(a.join("wire.x"), wire)?;
    fs::write(b.join("wire.x"), wire.replace("u8", "u16"))?;
    fs::write(a.join("std.x"), "pub type Word = u32;")?;
    fs::write(b.join("std.x"), "pub type Word = u64;")?;
    let mut options = ImportOptions {
        additional_search_paths: vec![a, b],
        dslx_stdlib_path: Some(a),
    };
    let check = |options: &ImportOptions<'_>, wire, stdlib| -> Result<(), String> {
        let source =
            "use wire; use std; fn f(x: wire::Word, y: std::Word) -> wire::Word { wire::id(x) }";
        let checked = CompilationSession::new(options).check_source(source)?;
        assert_eq!(
            checked.port_types(&checked.functions()[0].params)?,
            [
                ("x".into(), Type::Bits(wire)),
                ("y".into(), Type::Bits(stdlib))
            ]
        );
        Ok(())
    };
    check(&options, 8, 32)?;
    fs::write(a.join("wire.x"), wire.replace("u8", "u4"))?;
    check(&options, 4, 32)?;
    options.additional_search_paths.reverse();
    check(&options, 16, 32)?;
    options.dslx_stdlib_path = Some(b);
    check(&options, 16, 64)?;
    Ok(())
}

#[test]
fn concrete_context_rotates_and_failed_checks_discard_it() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("words.x"),
        r#"pub struct Word<N: u32> { data: uN[N] }
pub fn read<N: u32>(x: Word<N>) -> uN[N] { x.data }"#,
    )?;
    fs::write(
        dir.path().join("broken.x"),
        "pub fn bad(x: u8) -> u16 { x }",
    )?;
    let options = search_paths(&[dir.path()]);
    let mut session = CompilationSession::new(&options);
    let source = "use words; pub block Top(clk, x: words::Word<8>) -> u8 {
        reg q: u8; q := words::read(x); q
    }";
    let reset = ResetBehavior::default();
    let expected = compile_with_options(source, empty_package("p"), reset, &options)?;
    for contexts in [2, 0, 0, 0, 0, 0, 0, 0, 1] {
        let actual = session.compile(source, empty_package("p"), reset)?;
        assert_eq!(actual.to_string(), expected.to_string());
        assert_eq!(session.last_import_stats().native_contexts, contexts);
    }
    let bad = "use broken;";
    assert_eq!(
        session.check_source(bad).unwrap_err(),
        check_source_with_options(bad, &options).unwrap_err()
    );
    let actual = session.compile(source, empty_package("p"), reset)?;
    assert_eq!(actual.to_string(), expected.to_string());
    assert_eq!(session.last_import_stats().native_contexts, 2);
    Ok(())
}

#[test]
fn concrete_method_graphs_still_get_fresh_contexts() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("words.x"),
        r#"pub struct Word<N: u32> { data: uN[N] }
impl Word<N> { fn get(self) -> uN[N] { self.data } }
pub fn read(x: Word<8>) -> u8 { x.get() }"#,
    )?;
    let options = search_paths(&[dir.path()]);
    let mut session = CompilationSession::new(&options);
    let source = "use words; pub block Top(clk, x: words::Word<8>) -> u8 {
        reg q: u8; q := words::read(x); q
    }";
    let reset = ResetBehavior::default();
    let expected = compile_with_options(source, empty_package("p"), reset, &options)?;
    for contexts in [2, 1] {
        let actual = session.compile(source, empty_package("p"), reset)?;
        assert_eq!(actual.to_string(), expected.to_string());
        assert_eq!(session.last_import_stats().native_contexts, contexts);
    }
    Ok(())
}

#[test]
fn concrete_control_flow_does_not_revisit_previous_specializations() -> Result<(), Box<dyn Error>> {
    for body in [
        "const for (_, a) in u32:0..N { inc(a) }(x.value)",
        "unroll_for! (_, a) in u32:0..N { inc(a) }(x.value)",
        "const if N == 3 { read__0(x.value) } else { x.value }",
        "const match N { u32:3 => read__0(x.value), _ => x.value }",
    ] {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("words.x"),
            format!(
                r#"pub struct Tag<N: u32> {{ value: u8 }}
fn inc(x: u8) -> u8 {{ x + 1 }}
fn read__0(x: u8) -> u8 {{ !x }}
pub fn read<N: u32>(x: Tag<N>) -> u8 {{ {body} }}"#
            ),
        )?;
        let options = search_paths(&[dir.path()]);
        let mut session = CompilationSession::new(&options);
        let reset = ResetBehavior::default();
        for n in [3, 0] {
            let source = format!(
                "use words; pub block Top(clk, x: words::Tag<{n}>) -> u8 {{
                    reg q: u8; q := words::read(x); q
                }}"
            );
            let expected = compile_with_options(&source, empty_package("p"), reset, &options)?;
            let actual = session.compile(&source, empty_package("p"), reset)?;
            assert_eq!(actual.to_string(), expected.to_string());
        }
    }
    Ok(())
}

#[test]
fn nested_specializations_do_not_change_later_ir_ids() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("helper.x"),
        "pub fn add<N: u32>(x: u8) -> u32 { N + (x as u32) }",
    )?;
    fs::write(
        dir.path().join("words.x"),
        r#"import helper;
pub struct Tag<N: u32> { value: u8 }
pub fn read<N: u32>(x: Tag<N>) -> u32 { helper::add<N>(x.value) }"#,
    )?;
    // Typechecking an unused declaration can specialize read, even though
    // the first wrapper's own reachable call graph has no nested calls.
    fs::write(
        dir.path().join("other.x"),
        r#"import words;
pub fn unused(x: words::Tag<1>) -> u32 { words::read(x) }
pub fn plain<N: u32>(x: words::Tag<N>) -> u8 { x.value }"#,
    )?;
    let options = search_paths(&[dir.path()]);
    let mut session = CompilationSession::new(&options);
    let reset = ResetBehavior::default();
    session.check_source(
        "use words; use other; pub block First(clk, x: words::Tag<3>) -> u8 {
            reg q: u8; q := other::plain(x); q
        }",
    )?;
    for n in [3, 7, 3] {
        let source = format!(
            "use words; pub block Top(clk, x: words::Tag<{n}>) -> u32 {{
            reg q: u32; q := words::read(x); q
        }}"
        );
        let expected = compile_with_options(&source, empty_package("p"), reset, &options)?;
        let actual = session.compile(&source, empty_package("p"), reset)?;
        assert_eq!(actual.to_string(), expected.to_string());
    }
    Ok(())
}
