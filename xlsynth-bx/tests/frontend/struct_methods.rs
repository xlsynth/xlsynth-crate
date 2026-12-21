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
fn block_method_calls_follow_the_module_declaration_order_policy() -> Result<(), String> {
    let source = r#"
struct S { x: u8 }
block read(s: S) -> u8 { s.get() }
impl S { fn get(self) -> u8 { self.x } }
"#;
    check_module(&parse_module(source)?)?;
    let strict = format!("#![require_define_before_use]\n{source}");
    assert!(check_module(&parse_module(&strict)?).is_err());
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
