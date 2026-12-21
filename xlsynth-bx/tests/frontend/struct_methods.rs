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
fn method_arguments_constrain_earlier_bindings() -> Result<(), Box<dyn Error>> {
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
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed("(bits[16]:254, bits[8]:43)")?
    );
    Ok(())
}

#[test]
fn self_keeps_the_receiver_type_under_shadowing() -> Result<(), Box<dyn Error>> {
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
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed("((bits[8]:5), bits[32]:8, bits[32]:16)")?
    );
    Ok(())
}

#[test]
fn field_dimensions_wait_for_method_definitions() -> Result<(), Box<dyn Error>> {
    let source = r#"
struct S { x: u32 }
const W = S { x: u32:5 };
impl S { fn width(self) -> u32 { self.x } }
struct Packet { a: uN[(S { x: u32:8 }).width()], b: uN[W.width()] }
const WIDTH = bit_count<Packet>();
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(checked.constants()[1].value, IrValue::make_ubits(32, 13)?);
    Ok(())
}

#[test]
fn method_predicate_selects_the_binding_width() -> Result<(), Box<dyn Error>> {
    let source = r#"
struct Word { data: u8 }
impl Word { fn enabled(self) -> bool { self.data != u8:0 } }
const W = Word { data: u8:2 };
fn sample() -> u8 {
    let n = 1;
    const if W.enabled() { n } else { u8:0 }
}
fn empty() -> u8 {
    let n = 1;
    const if zero!<Word>().enabled() { u8:0 } else { n }
}
const N = sample() + empty();
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(checked.constants()[1].value, IrValue::make_ubits(8, 2)?);
    Ok(())
}

#[test]
fn block_method_calls_follow_the_module_declaration_order_policy() -> Result<(), String> {
    let record = r#"
struct S { x: u8 }
type Alias = S;
const C = S { x: u8:0 };
impl S { fn copy(self) -> Self { self } }
"#;
    let method = "impl S { fn get(self) -> u8 { self.x } }";
    let strict = "#![require_define_before_use]";
    for block in [
        "block read(s: S) -> u8 { s.get() }",
        "block read(s: S) -> u8 { const match true { true => s.x, false => s.get() } }",
        "block read(s: Alias) -> u8 { const if true { s.x } else { s.copy().get() } }",
        "block read() -> u8 { const if true { C.x } else { C.get() } }",
        "block read<T>(s: S, t: T) -> u8 { s.get() }",
        "block read(s: S) -> u8 { unroll_for! (_, acc) in u32:0..u32:0 { s.get() }(s.x) }",
    ] {
        let forward = format!("{record} {block} {method}");
        check_module(&parse_module(&forward)?)?;
        check_module(&parse_module(&format!(
            "{strict}\n{record} {method} {block}"
        ))?)?;
        let error = check_module(&parse_module(&format!("{strict}\n{forward}"))?).unwrap_err();
        assert_eq!(error, "in 'read': 'S.get' is declared later in the module");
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
    check_module(&parse_module(&format!(
        "{strict}\n{record} {shadow} {method}"
    ))?)?;
    Ok(())
}

#[test]
fn method_visibility_is_independent_of_import_order() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    fs::write(
        dir.path().join("helper.bx"),
        "pub fn read<T>(s: T) -> u8 { s.get() }",
    )?;
    let record = "pub struct S { x: u8 } impl S { pub fn get(self) -> u8 { self.x } }";
    fs::write(dir.path().join("types.bx"), record)?;
    let options = search_paths(&[dir.path()]);
    for imports in ["use types::S; use helper;", "use helper; use types::S;"] {
        let source = format!("{imports} const N = helper::read(S {{ x: u8:42 }});");
        let checked = check_source_with_options(&source, &options)?;
        assert_eq!(checked.constants()[0].value, IrValue::make_ubits(8, 42)?);
    }
    fs::write(
        dir.path().join("stage.bx"),
        "pub block read<T>(clk, s: T) -> u8 { s.get() }",
    )?;
    let source =
        format!("use stage; {record} block top(clk, s: S) -> u8 {{ let y = stage::read(s); y }}");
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
    let paths = [dir.path()];
    let options = search_paths(&paths);
    let checked = check_source_with_options(
        "use counter::Counter; const N = Counter { n: u8:4 }.next().n;",
        &options,
    )?;
    assert_eq!(checked.constants()[0].value, IrValue::make_ubits(8, 5)?);
    assert!(
        check_source_with_options(
            "use counter; fn f(c: counter::Counter) -> u8 { c.increment() }",
            &options,
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn methods_require_a_struct_receiver_and_a_pure_function_body() {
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
        "impl S { fn f(self) { let q = child(); } }",
        "impl S { fn f(self) { self.f() } }",
        "impl S { fn f(self) {} fn f(self) {} }",
        "fn f(s: S) {} fn g(s: S) { s.f() }",
        "impl S { fn f(self) {} } fn g(x: u8) { x.f() }",
        "impl S { fn f(self) {} } fn g(s: S) { s.f(true) }",
        "impl S { fn f(self, x: u8) {} } fn g(s: S) { s.f(u16:0) }",
    ] {
        let source = format!("struct S {{ x: u8 }} block child(clk) -> u8 {{ u8:0 }} {invalid}");
        assert!(
            parse_module(&source)
                .and_then(|m| check_module(&m))
                .is_err(),
            "{invalid}"
        );
    }
}
