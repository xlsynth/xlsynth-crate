// SPDX-License-Identifier: Apache-2.0

use super::{ExpressionEvaluator, compile_dslx_module, search_paths};
use std::{error::Error, fs};
use tempfile::tempdir;
use xlsynth_bx::{
    ImportOptions, ResetBehavior, check_module, check_source_with_options, empty_package,
    lower_module, parse_module,
};
use xlsynth_pir::IrValue;
use xlsynth_pir::ir::NodePayload;

#[test]
fn chained_methods_preserve_the_original_value_and_match_dslx() -> Result<(), Box<dyn Error>> {
    let helpers = r#"
struct Pos { row: u8, col: u8 }
impl Pos {
    fn next_row(self, stride: u8) -> Self {
        Self { row: self.row + stride, ..self }
    }
    fn is_legal(self) -> bool { self.row < u8:16 && self.col < u8:16 }
}
"#;
    let body = r#"
    let p = Pos { row, col: u8:8 };
    (p.row, p.next_row(stride).row, p.next_row(stride).is_legal())
"#;
    let signature = "sample(row: u8, stride: u8) -> (u8, u8, bool)";
    let bx = format!("{helpers} block {signature} {{ {body} }}");
    let dslx = format!("{helpers} fn {signature} {{ {body} }}");
    let eval = ExpressionEvaluator::compile_block(
        &bx,
        &ImportOptions::default(),
        compile_dslx_module(&dslx, &[]),
    )?;
    for row in [3, 14, 255] {
        eval.compare(&[IrValue::make_ubits(8, row)?, IrValue::make_ubits(8, 2)?])?;
    }
    Ok(())
}

#[test]
fn method_lookup_uses_nominal_types_and_lowers_the_receiver_once() -> Result<(), Box<dyn Error>> {
    let source = r#"
struct A { value: u8 }
struct B { value: u8 }
impl A { fn value(self) -> u8 { self.value } }
impl B { fn value(self) -> u8 { !self.value } }
fn value(x: u8) -> u8 { x + u8:1 }
type Alias = A;
fn make(x: u8) -> Alias { A { value: x } }
fn read(x: u8) -> (u8, u8, u8) {
    (make(x).value(), B { value: x }.value(), value(x))
}
const RESULT = read(u8:3);
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed("(bits[8]:3, bits[8]:252, bits[8]:4)")?
    );
    let package = lower_module(&checked, empty_package("methods"), ResetBehavior::default())?;
    xlsynth::IrPackage::parse_ir(&package.to_string(), None)?;
    let read = package.get_fn("read").ok_or("missing read")?;
    let invokes = read
        .nodes
        .iter()
        .filter_map(|node| match &node.payload {
            NodePayload::Invoke { to_apply, .. } => Some(to_apply.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(invokes.len(), 4);
    assert_eq!(invokes.iter().filter(|&&name| name == "make").count(), 1);
    Ok(())
}

#[test]
fn method_arguments_constrain_earlier_bindings() -> Result<(), String> {
    let source = r#"
struct Word { data: u8 }
impl Word {
    fn add(self, n: u8) -> u8 { self.data + n }
}
fn observe(w: Word) -> (u16, u8) {
    let n = 1;
    let seen = (!n) as u16;
    (seen, w.add(n))
}
const RESULT = observe(Word { data: u8:42 });
const_assert!(RESULT == (u16:254, u8:43));
"#;
    check_module(&parse_module(source)?)?;
    Ok(())
}

#[test]
fn self_keeps_the_receiver_type_under_shadowing() -> Result<(), String> {
    let source = r#"
#[derive(FromBits)]
struct S { x: u8 }
impl S {
    fn with_x(self, S: u8) -> Self { Self { x: S } }
    fn decode(self, raw: u8) -> (Self, u32, u32) {
        type S = u16;
        (Self::from_bits(raw + self.x), bit_count<Self>(), bit_count<S>())
    }
}
const RESULT = S { x: u8:0 }.with_x(u8:2).decode(u8:3);
const_assert!(RESULT == (S { x: u8:5 }, u32:8, u32:16));
"#;
    check_module(&parse_module(source)?)?;
    Ok(())
}

#[test]
fn self_is_a_visible_constructor_even_in_a_skipped_arm() -> Result<(), String> {
    let source = r#"
struct S { x: u8 }
impl S {
    fn keep(self) -> Self {
        const if true { self } else { Self { x: u8:0 } }
    }
}
"#;
    check_module(&parse_module(source)?)?;
    Ok(())
}

#[test]
fn field_dimensions_wait_for_method_definitions() -> Result<(), String> {
    let source = r#"
struct S { x: u32 }
const W = S { x: u32:5 };
impl S { fn width(self) -> u32 { self.x } }
struct Packet { a: uN[(S { x: u32:8 }).width()], b: uN[W.width()] }
const_assert!(bit_count<Packet>() == u32:13);
"#;
    check_module(&parse_module(source)?)?;
    Ok(())
}

#[test]
fn method_predicate_selects_the_binding_width() -> Result<(), String> {
    let source = r#"
struct Word { data: u8 }
impl Word {
    fn enabled(self) -> bool { self.data != u8:0 }
    fn pick(self) -> u8 {
        let n = 1;
        const if zero!<Self>().enabled() { u8:0 } else { n }
    }
}
const W = Word { data: u8:2 };
fn sample() -> u8 {
    let n = 1;
    const if W.enabled() { n } else { u8:0 }
}
fn empty() -> u8 {
    let n = 1;
    const if zero!<Word>().enabled() { u8:0 } else { n }
}
const_assert!(sample() == u8:1);
const_assert!(empty() == u8:1);
const_assert!(W.pick() == u8:1);
"#;
    check_module(&parse_module(source)?)?;
    Ok(())
}

#[test]
fn block_method_calls_follow_the_module_declaration_order_policy() -> Result<(), String> {
    let record = r#"
#[derive(FromBits)]
struct S { x: u8 }
type Alias = S;
const C = S { x: u8:0 };
impl S { fn copy(self) -> Self { self } }
const Z = zero!<S>();
const COPY = C.copy();
"#;
    let method = "impl S { fn get(self) -> u8 { self.x } }";
    let strict = "#![require_define_before_use]";
    for block in [
        "block read(s: S) -> u8 { s.get() }",
        "block read(s: S) -> u8 { const match true { true => s.x, false => s.get() } }",
        "block read(s: Alias) -> u8 { const if true { s.x } else { s.copy().get() } }",
        "block read() -> u8 { const if true { C.x } else { C.get() } }",
        "block read() -> u8 { const if true { Z.x } else { Z.get() } }",
        "block read() -> u8 { const if true { COPY.x } else { COPY.get() } }",
        "block read() -> u8 { const if true { C.x } else { S::from_bits(u8:0).get() } }",
        "block read() -> u8 { const if true { C.x } else { all_ones!<S>().get() } }",
        "block read<T>(s: S, t: T) -> u8 { s.get() }",
        "block read(s: S) -> u8 { unroll_for! (_, acc) in u32:0..u32:0 { s.get() }(s.x) }",
    ] {
        let forward = format!("{record} {block} {method}");
        check_module(&parse_module(&forward)?)?;
        let ordered = format!("{strict}\n{record} {method} {block}");
        check_module(&parse_module(&ordered)?)?;
        let strict_forward = parse_module(&format!("{strict}\n{forward}"))?;
        let error = check_module(&strict_forward).expect_err(block);
        assert_eq!(
            error, "in 'read': 'S.get' is declared later in the module",
            "{block}"
        );
    }
    // The nearer binding is a different struct whose method is already visible.
    let shadow = r#"
struct Other { x: u8 }
impl Other { fn get(self) -> u8 { self.x } }
block read(s: S) -> u8 {
    let s = Other { x: s.x };
    s.get()
}
"#;
    let shadowed = format!("{strict}\n{record} {shadow} {method}");
    check_module(&parse_module(&shadowed)?)?;
    Ok(())
}

const PUBLIC_GET: &str = "pub struct S { x: u8 } impl S { pub fn get(self) -> u8 { self.x } }";

#[test]
fn method_visibility_is_independent_of_import_order() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("helper.bx"),
        "pub fn read<T>(s: T) -> u8 { s.get() }",
    )?;
    fs::write(dir.path().join("types.bx"), PUBLIC_GET)?;
    let options = search_paths(&[dir.path()]);
    for imports in ["use types::S; use helper;", "use helper; use types::S;"] {
        let source = format!("{imports} const N = helper::read(S {{ x: u8:42 }});");
        let checked = check_source_with_options(&source, &options)?;
        assert_eq!(checked.constants()[0].value, IrValue::make_ubits(8, 42)?);
    }
    Ok(())
}

#[test]
fn imported_generic_block_can_only_call_public_root_methods() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("stage.bx"),
        "pub block read<T>(clk, s: T) -> u8 { s.get() }",
    )?;
    let options = search_paths(&[dir.path()]);
    let source = format!(
        "use stage; {PUBLIC_GET} block top(clk, s: S) -> u8 {{ let y = stage::read(s); y }}"
    );
    check_source_with_options(&source, &options)?;
    let private = source.replace("pub fn", "fn");
    let error = check_source_with_options(&private, &options).unwrap_err();
    assert!(error.contains("method 'get' is private"), "{error}");
    Ok(())
}

#[test]
fn imported_methods_respect_module_visibility() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("counter.bx"),
        r#"
pub struct Counter { n: u8 }
impl Counter {
    fn increment(self) -> u8 { self.n + u8:1 }
    pub fn next(self) -> Self { Self { n: self.increment() } }
}
"#,
    )?;
    let options = search_paths(&[dir.path()]);
    let checked = check_source_with_options(
        "use counter::Counter; const N = Counter { n: u8:4 }.next().n;",
        &options,
    )?;
    assert_eq!(checked.constants()[0].value, IrValue::make_ubits(8, 5)?);
    let private = "use counter; fn f(c: counter::Counter) -> u8 { c.increment() }";
    let error = check_source_with_options(private, &options).unwrap_err();
    assert!(error.contains("method 'increment' is private"), "{error}");
    Ok(())
}

#[test]
fn parser_rejects_invalid_impl_targets_and_method_syntax() {
    for invalid in [
        "impl Unknown { fn f(self) {} }",
        "type Alias = S; impl Alias { fn f(self) {} }",
        "struct Box<T> { x: T } impl Box { fn f(self) {} }",
        "impl S { fn f<T>(self, x: T) {} }",
        "impl S { fn to_bits(self) -> u8 { self.x } }",
        "impl S { fn f() {} }",
        "impl S { fn f(mut self) {} }",
        "impl S { fn f(self: S) {} }",
        "impl S { fn f(self) { self.x = u8:0; } }",
        "impl S { fn f(self) { reg q: u8; } }",
    ] {
        let source = format!("struct S {{ x: u8 }} {invalid}");
        assert!(parse_module(&source).is_err(), "{invalid}");
    }
}

#[test]
fn checker_rejects_invalid_method_definitions_and_calls() -> Result<(), String> {
    for invalid in [
        "block child(clk) -> u8 { u8:0 } impl S { fn f(self) { let q = child(); } }",
        "impl S { fn f(self) { self.f() } }",
        "impl S { fn f(self) {} fn f(self) {} }",
        "fn f(s: S) {} fn g(s: S) { s.f() }",
        "impl S { fn f(self) {} } fn g(x: u8) { x.f() }",
        "impl S { fn f(self) {} } fn g(s: S) { s.f(true) }",
        "impl S { fn f(self, x: u8) {} } fn g(s: S) { s.f(u16:0) }",
    ] {
        let module = parse_module(&format!("struct S {{ x: u8 }} {invalid}"))?;
        assert!(check_module(&module).is_err(), "{invalid}");
    }
    Ok(())
}
