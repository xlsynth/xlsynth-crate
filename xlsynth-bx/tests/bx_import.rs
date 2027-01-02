// SPDX-License-Identifier: Apache-2.0

//! Exercise name resolution and linking across BX and DSLX imports.

mod support;

use std::{error::Error, fs, io, path::Path};
use support::search_paths;

use tempfile::tempdir;
use xlsynth_bx::ast::{Expr, Stmt};
use xlsynth_bx::{
    ImportOptions, ResetBehavior, check_module_with_options, check_source_with_options,
    compile_with_options, empty_package, lower_module, parse_module, parse_module_with_options,
    run_tests,
};
use xlsynth_pir::IrValue;
use xlsynth_pir::block_inline::inline_all_blocks_in_package;
use xlsynth_pir::block2fn::combinational_block_to_fn;
use xlsynth_pir::ir::Package;
use xlsynth_pir::ir_eval::eval_fn_in_package_value;
use xlsynth_pir::ir_parser::Parser;

/// Write a BX or DSLX module in a test-specific import tree.
fn write_module(root: &Path, name: &str, source: &str) -> io::Result<()> {
    let path = root.join(name);
    fs::create_dir_all(path.parent().unwrap())?;
    fs::write(path, source)
}

fn compile_design(source: &str, options: &ImportOptions<'_>) -> Result<Package, String> {
    compile_with_options(
        source,
        empty_package("test"),
        ResetBehavior::default(),
        options,
    )
}

#[test]
fn ordinary_maps_receive_enum_members_named_to_bits() -> Result<(), Box<dyn Error>> {
    let declarations = r#"
pub enum E: u1 { to_bits = 0 }
pub fn map(x: u8, y: E) -> E { y }
"#;
    let local = format!(
        r#"{declarations}
type A = E;
fn from_function() -> E {{ map(u8:0, A::to_bits) }}
fn from_scope() -> E {{ type Local = E; map(u8:0, Local::to_bits) }}
block from_block(clk) -> E {{ map(u8:0, A::to_bits) }}"#
    );
    check_source_with_options(&local, &ImportOptions::default())?;
    let qualified_extern = r#"
struct S { x: u8 }
extern fn S::to_bits(x: u8) -> u8;
block apply(clk, words: u8[2]) -> u8[2] { map(words, S::to_bits) }
"#;
    check_source_with_options(qualified_extern, &ImportOptions::default())?;
    let dir = tempdir()?;
    let paths = [dir.path()];
    let options = search_paths(&paths);
    for (module, extension) in [("bxmap", "bx"), ("nativemap", "x")] {
        write_module(dir.path(), &format!("{module}.{extension}"), declarations)?;
        let head = format!("use {module}::E; type A = E;");
        let import = format!("use {module}::map;");
        let function = "fn f() -> E { map(u8:0, A::to_bits) }";
        let block = "block b(clk) -> E { map(u8:0, A::to_bits) }";
        check_source_with_options(&format!("{head}{import}{function}{block}"), &options)?;
        check_source_with_options(&format!("{head}{block}{import}"), &options)?;
    }
    Ok(())
}

#[test]
fn a_local_type_alias_hides_qualified_externs_for_derived_conversions() -> Result<(), Box<dyn Error>>
{
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    let library = r#"
#[derive(FromBits, ToBits)] struct Byte { x: u8 }
extern fn S::from_bits(x: u16) -> u16;
extern fn S::to_bits(x: u16) -> u16;
pub fn convert(x: u8) -> u8 {
    type S = Byte;
    let byte = S::from_bits(x);
    map([byte], S::to_bits)[0]
}
pub fn empty(x: u8) -> u8 {
    type S = Byte;
    let byte = S::from_bits<>(x);
    map([byte], S::to_bits::<>)[0]
}
pub fn grouped(x: u8) -> u8 {
    type S = Byte;
    let bytes = map([x], (S::from_bits::<>));
    map(bytes, S::to_bits<>)[0]
}
pub fn external(x: u16) -> u16 { S::from_bits(x) }
pub fn external_empty(x: u16) -> u16 { S::from_bits::<>(x) }
"#;
    write_module(dir.path(), "device.bx", library)?;
    for source in [library, "use device;"] {
        check_source_with_options(source, &options)?;
    }
    Ok(())
}

#[test]
fn qualified_to_bits_externs_follow_callback_visibility() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let paths = [dir.path()];
    let options = search_paths(&paths);
    let record = "#[derive(ToBits)] pub struct S { x: u8 }";
    write_module(dir.path(), "records.bx", record)?;
    write_module(dir.path(), "native.x", record)?;
    let callers = r#"
fn before(xs: S[1]) -> u8[1] { map(xs, S::to_bits) }
block forward(clk, xs: u16[1]) -> u16[1] { map(xs, S::to_bits) }
extern fn S::to_bits(x: u16) -> u16;
fn after(xs: u16[1]) -> u16[1] { map(xs, S::to_bits) }
"#;
    for declaration in [
        record,
        "use records; type S = records::S;",
        "use native; type S = native::S;",
    ] {
        check_source_with_options(&format!("{declaration}\n{callers}"), &options)?;
    }
    for subject in ["records", "native"] {
        let source = format!("use {subject}::S;\n{callers}");
        assert_eq!(
            check_source_with_options(&source, &options).unwrap_err(),
            "extern fn 'S::to_bits' conflicts with use binding 'S'"
        );
    }
    Ok(())
}

#[test]
fn to_bits_map_in_declaration_types_and_defaults_uses_source_order() -> Result<(), String> {
    let declarations = r#"
#[derive(ToBits)] struct S { value: u32 }
const XS = [S { value: u32:8 }];
struct Field { x: uN[map(XS, S::to_bits)[u32:0]] }
struct Defaulted<N:u32 = {map(XS, S::to_bits)[u32:0]}> { x: uN[N] }
block port(clk, x: uN[map(XS, S::to_bits)[u32:0]]) -> u8 { x }
block generic<N:u32 = {map(XS, S::to_bits)[u32:0]}>(clk, x: uN[N]) -> uN[N] { x }
block caller(clk, x: Defaulted) -> u8 { let y = generic(x.x); y }
extern fn external(x: uN[map(XS, S::to_bits)[u32:0]]) -> u8;
extern block child(clk, x: uN[map(XS, S::to_bits)[u32:0]]) -> u8;
"#;
    for later in [
        "extern fn S::to_bits(x: u16) -> u16;",
        "extern fn S::to_bits(x: uN[map(XS, S::to_bits)[u32:0]]) -> u8;",
        "fn map(x: u8, y: u16) -> u8 { x }",
    ] {
        check_source_with_options(&format!("{declarations}{later}"), &ImportOptions::default())?;
    }
    Ok(())
}

#[test]
fn to_bits_in_a_block_signature_respects_imported_map_bindings() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let paths = [dir.path()];
    let options = search_paths(&paths);
    let library = "pub enum E: u2 { to_bits = 1 } pub fn map(x: u8, e: E) -> u32 { u32:8 }";
    write_module(dir.path(), "helpers.bx", library)?;
    write_module(dir.path(), "native.x", library)?;
    let linked = r#"
use helpers::E;
type A = E;
#[derive(ToBits)] struct S { value: u32 }
const XS = [S { value: u32:8 }];
struct F<N:u32 = {map(XS, S::to_bits)[u32:0]}> { field: uN[map(u8:0, A::to_bits)], value: uN[N] }
block main(clk, x: uN[map(u8:0, A::to_bits)]) -> u8 { x }
block fields(clk, x: F) -> u8 { x.field + x.value }
use helpers::map;
"#;
    check_source_with_options(linked, &options)?;
    let native = r#"
#[derive(ToBits)] struct S { value: u32 }
const XS = [S { value: u32:8 }];
block main(clk, x: uN[map(XS, S::to_bits)[u32:0]]) -> u8 { x }
use native::map;
"#;
    check_source_with_options(native, &options)?;
    Ok(())
}

#[test]
fn block_body_type_annotations_can_see_forward_to_bits_externs() -> Result<(), String> {
    for (statement, owner) in [
        ("let y: uN[map(XS, S::to_bits)[u32:0]] = x;", "let 'y': "),
        ("reg y: uN[map(XS, S::to_bits)[u32:0]]; y := x;", ""),
    ] {
        let source = format!(
            r#"
#[derive(ToBits)] struct S {{ value: u32 }}
const XS = [S {{ value: u32:8 }}];
block body(clk, x: u8) -> u8 {{ {statement} y }}
extern fn S::to_bits(x: u16) -> u16;
"#
        );
        assert_eq!(
            check_source_with_options(&source, &ImportOptions::default()).unwrap_err(),
            format!(
                "block 'body': {owner}callback 'S::to_bits' has parameter types (u16), expected (S)"
            )
        );
    }
    Ok(())
}

#[test]
fn array_size_in_a_const_guard_precedes_a_later_imported_type() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let paths = [dir.path()];
    let options = search_paths(&paths);
    write_module(dir.path(), "native.x", "pub type array_size = u32;")?;
    let source = r#"
pub block b(xs: u8[3]) -> bool {
    let a = xs;
    const if array_size(a) == 3 { true } else { false }
}
use native::{array_size};
"#;
    check_source_with_options(source, &options)?;
    write_module(dir.path(), "lib.bx", source)?;
    check_source_with_options(
        "use lib; block main(xs: u8[3]) -> bool { let y = lib::b(xs); y }",
        &options,
    )?;
    Ok(())
}

#[test]
fn to_bits_map_uses_the_builtin_before_later_type_names() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let paths = [dir.path()];
    let options = search_paths(&paths);
    write_module(dir.path(), "enums.bx", "pub enum map : u1 { A = 0 }")?;
    write_module(dir.path(), "native.x", "pub enum map : u1 { A = 0 }")?;
    let before = r#"
#[derive(ToBits)] struct S { b: u8 }
block apply(clk, xs: S[1]) -> u8[1] { map(xs, S::to_bits) }
"#;
    for later in [
        "struct map<N:u32> { data: uN[N] }",
        "use enums::map;",
        "use native::map;",
    ] {
        check_source_with_options(&format!("{before}{later}"), &options)?;
    }
    Ok(())
}

#[test]
fn from_bits_calls_and_maps_resolve_the_declaring_bx_type() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "records.bx",
        r#"
#[derive(FromBits)] pub struct Word<N: u32> { value: uN[N] }
#[derive(FromBits)] pub struct Byte { hi: Word<4>, lo: Word<4> }
pub fn from_bits(x: u8) -> Byte { Byte::from_bits(!x) }
"#,
    )?;
    let source = r#"
use records;
use records::Byte;
type Alias = Byte;
const XS = [u8:0xa3, u8:0x5c];
const A = records::Byte::from_bits(XS[0]);
const B = Alias::from_bits(XS[1]);
const_assert!(A.hi.value == 10 && A.lo.value == 3);
const_assert!(B.hi.value == 5 && B.lo.value == 12);
const_assert!(records::from_bits(XS[0]) == B);
const_assert!(map(XS, records::from_bits) == [B, A]);
const_assert!(map(XS, Byte::from_bits) == [A, B]);
const_assert!(map(XS, records::Byte::from_bits) == [A, B]);
fn unpack<receiver: u32>(xs: uN[receiver][2]) -> records::Word<receiver>[2] {
    map(xs, records::Word<receiver>::from_bits)
}
const_assert!(unpack<4>([u4:10, u4:3]) == [A.hi, A.lo]);
fn decode<T: type>(x: u8) -> T { T::from_bits(x) }
const_assert!(decode<Byte>(XS[0]) == A);
#[allow(combinational_block)]
block sample(clk, x: u8) -> Byte { Byte::from_bits(x) }
"#;
    let options = search_paths(&[dir.path()]);
    compile_design(source, &options)?;
    Ok(())
}

#[test]
fn to_bits_map_callbacks_follow_bx_struct_identity_across_imports() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "records.bx",
        r#"
#[derive(ToBits)] pub struct Byte { hi: u4, lo: u4 }
#[derive(ToBits)] pub struct Other { hi: u4, lo: u4 }
pub fn to_bits(x: Byte) -> u8 { x.lo ++ x.hi }
"#,
    )?;
    let declarations = r#"
use records;
use records::Byte;
type Alias = Byte;
const receiver = [Byte { hi: u4:10, lo: u4:3 }];
"#;
    let source = format!(
        r#"{declarations}
const_assert!(map(receiver, Alias::to_bits) == [u8:0xa3]);
const_assert!(map(receiver, Byte::to_bits) == [u8:0xa3]);
const_assert!(map(receiver, records::Byte::to_bits) == [u8:0xa3]);
const_assert!(map(receiver, records::to_bits) == [u8:0x3a]);
"#,
    );
    let paths = [dir.path()];
    let options = search_paths(&paths);
    check_module_with_options(&parse_module_with_options(&source, &options)?, &options)?;
    let wrong = format!(
        "{declarations} const_assert!(map(receiver, records::Other::to_bits) == [u8:0xa3]);"
    );
    let error = check_source_with_options(&wrong, &options).unwrap_err();
    assert!(error.contains("map lambda parameter expects"), "{error}");
    Ok(())
}

#[test]
fn imported_match_function_resolves_tuple_bindings_in_each_arm() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(dir.path(), "flags.bx", "pub const SELECT = true;")?;
    write_module(
        dir.path(),
        "select.bx",
        r#"
        #![require_define_before_use]
        use flags::SELECT;
        pub fn select(pair: (bool, (u8, u8))) -> u8 {
            match pair {
                (SELECT, (byte, _)) => byte,
                (_, (_, byte)) => byte,
            }
        }
        pub fn select_const(x: u8) -> u8 {
            const match (true, (u8:17, u8:42)) {
                (SELECT, (byte, _)) => x + byte,
                (_, (_, byte)) => x + byte,
            }
        }
        "#,
    )?;
    let source = r#"
        use select;
        const SELECT = false;
        const byte = u8:99;
        fn sample(flag: bool) -> u8 {
            select::select((flag, (u8:17, u8:42)))
        }
        fn sample_const(x: u8) -> u8 { select::select_const(x) }
    "#;
    let package = compile_design(source, &search_paths(&[dir.path()]))?;
    let sample = package.get_fn("sample").ok_or("missing sample")?;
    for (flag, expected) in [(0, 42), (1, 17)] {
        assert_eq!(
            eval_fn_in_package_value(&package, sample, &[IrValue::make_ubits(1, flag)?]),
            IrValue::make_ubits(8, expected)?
        );
    }
    let sample_const = package
        .get_fn("sample_const")
        .ok_or("missing sample_const")?;
    assert_eq!(
        eval_fn_in_package_value(&package, sample_const, &[IrValue::make_ubits(8, 2)?]),
        IrValue::make_ubits(8, 19)?
    );
    Ok(())
}

#[test]
fn imported_block_specializes_its_dslx_reset_helper_by_boolean_parameter()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "config.x",
        r#"
pub fn width() -> u32 { u32:13 }
pub fn widen(n: u32) -> u32 { n + u32:1 }
pub fn reset_value(split: bool) -> u13 {
    if split { u13:0x123 } else { u13:0x456 }
}
"#,
    )?;
    write_module(
        dir.path(),
        "stages.bx",
        r#"
use config;
const WIDTH = config::width();
pub block stage<SPLIT: bool = {false}>(clk, x: uN[WIDTH]) -> uN[WIDTH] {
    reg q: uN[WIDTH] = config::reset_value(SPLIT);
    q := x;
    q
}
"#,
    )?;
    let source = r#"
use stages::stage;
use config;
const PAYLOAD_BITS = u32:12;
struct Input { data: uN[config::widen(PAYLOAD_BITS)] }
pub block pipeline(clk, x: Input) -> (uN[config::width()], u13, u13) {
    let default_stage = stage(x.data);
    let unsplit_stage = stage<false>(x.data);
    let split_stage = stage<true>(x.data);
    (default_stage, unsplit_stage, split_stage)
}
"#;
    let package = compile_design(source, &search_paths(&[dir.path()]))?;
    let top = package.get_top_block().ok_or("missing pipeline")?;
    let [default, unsplit, split] = top.instantiations.as_slice() else {
        return Err("expected three stage instances".into());
    };
    assert_eq!(default.block, unsplit.block);
    for (instance, expected) in [(default, 0x456), (split, 0x123)] {
        let stage = package.get_block(&instance.block).ok_or("missing stage")?;
        let [register] = stage.registers.as_slice() else {
            return Err("expected one stage register".into());
        };
        assert_eq!(
            register.reset_value,
            Some(IrValue::make_ubits(13, expected)?)
        );
    }
    Ok(())
}

#[test]
fn struct_width_uses_the_zero_override_imported_by_its_module() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "ip/widths.bx",
        "const WIDTH = u32:7; pub fn zero!() -> u32 { WIDTH }",
    )?;
    write_module(
        dir.path(),
        "format.bx",
        r#"
use ip::widths::zero!;
pub struct Packet { code: uN[zero!<u32>()] }
"#,
    )?;
    let source = r#"
use format::Packet;
fn zero!() -> u32 { u32:9 }
#[allow(combinational_block)]
pub block circuit(p: Packet) -> u7 { p.code }
"#;
    compile_design(source, &search_paths(&[dir.path()]))?;
    Ok(())
}

#[test]
fn imported_block_uses_stage_constants_from_its_defining_module() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "stages.bx",
        r#"
const START = u32:0;
pub const SAVED = u32:1;
pub block delay(clk, x: u8 @START) -> u8 @SAVED { reg q: u8; q := x; q }
"#,
    )?;
    let source = r#"
use stages;
const START = u32:4;
const SAVED = u32:6;
block parent(clk, x: u8 @START) -> u8 @SAVED {
    let q = stages::delay(x);
    reg r: u8; r := q; r
}
block first(clk, x: u8) -> u8 @stages::SAVED { let q = stages::delay(x); q }
"#;
    let checked = check_source_with_options(source, &search_paths(&[dir.path()]))?;
    lower_module(&checked, empty_package("timing"), ResetBehavior::default())?;
    Ok(())
}

#[test]
fn explicit_reset_permission_belongs_to_the_defining_file() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    let permission = "#![allow(block_reset_signal)]";
    let child = "pub block hold<T>(clk, rst, x: T) -> T { reg q: T; if !rst { q := x; } q }";
    let parent = "use stages; block pipeline(clk, x: u8) -> u8 { let q = stages::hold(x); q }";
    write_module(dir.path(), "stages.bx", &format!("{permission}\n{child}"))?;
    let package = compile_design(parent, &options)?;
    assert!(package.get_block("pipeline").unwrap().reset.is_some());

    let explicit_parent = parent.replace("pipeline(clk,", "pipeline(clk, rst,");
    let diagnostic = "declaring an explicit reset signal requires #![allow(block_reset_signal)] in the defining module; omit `rst` to infer reset";
    let error = compile_design(&explicit_parent, &options).unwrap_err();
    assert_eq!(error, format!("block 'pipeline': {diagnostic}"));

    write_module(dir.path(), "stages.bx", child)?;
    let error = compile_design(&format!("{permission}\n{explicit_parent}"), &options).unwrap_err();
    assert_eq!(error, format!("block 'stages::hold': {diagnostic}"));
    Ok(())
}

#[test]
fn test_register_defaults_are_independent_of_imported_zero_functions() -> Result<(), Box<dyn Error>>
{
    let dir = tempdir()?;
    write_module(dir.path(), "values.bx", "pub fn zero!() -> u8 { u8:7 }")?;
    let options = search_paths(&[dir.path()]);
    let source = r#"
use values::zero!;
#[test] block drivers() {
    reg implicit: u8;
    reg explicit: u8 = zero!<u8>();
    assert_eq(implicit, u8:0);
    assert_eq(explicit, u8:7);
}
#[test] fn explicit_call() { assert_eq(zero!<u8>(), u8:7); }
"#;
    let report = run_tests(
        source,
        Path::new("driver_tests.bx"),
        empty_package("suite"),
        ResetBehavior::default(),
        &options,
        true,
    )?;
    assert_eq!(report.tests.len(), 2);
    for test in report.tests {
        assert_eq!(test.failure, None, "{}", test.name);
    }
    Ok(())
}

#[test]
fn imported_tuple_match_uses_the_library_constant() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "flags.bx",
        r#"
const TARGET = u8:73;
pub fn decode(x: u8) -> u8 {
    match (true, (x, ())) {
        (true, (TARGET, ())) => u8:1,
        _ => u8:0,
    }
}
"#,
    )?;
    let source = r#"
use flags;
const TARGET = u8:74;
#[allow(combinational_block)]
block circuit(clk, x: u8) -> u8 { flags::decode(x) }
"#;
    let options = search_paths(&[dir.path()]);
    let package = compile_design(source, &options)?;
    assert_eq!(run(package.clone(), 73)?, IrValue::make_ubits(8, 1)?);
    assert_eq!(run(package, 74)?, IrValue::make_ubits(8, 0)?);
    Ok(())
}

#[test]
fn imported_function_local_declarations_resolve_private_dependencies() -> Result<(), Box<dyn Error>>
{
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "sizes.bx",
        "pub type Count = u32; pub const WIDTH = u32:4;",
    )?;
    write_module(
        dir.path(),
        "codec.bx",
        r#"
use sizes;
type Count = sizes::Count;
const EXTRA = u32:1;
fn bias(x: u8) -> u8 { x + u8:1 }
pub fn encode(x: u8) -> u8 {
    const WIDTH: Count = sizes::WIDTH + EXTRA;
    type Packed = uN[WIDTH];
    const STEP = bias(Packed:31 as u8);
    const MARKER: Packed = 1;
    let low: Packed = x as Packed;
    match low {
        MARKER => STEP,
        _ => (low as u8) + (WIDTH as u8),
    }
}
"#,
    )?;
    let caller = r#"
use codec::encode;
type Count = u16;
type Packed = u2;
const WIDTH = u32:2;
const EXTRA = u32:9;
fn bias(x: u8) -> u8 { x }
#[allow(combinational_block)]
block circuit(x: u8) -> u8 { encode(x) }
"#;
    let options = search_paths(&[dir.path()]);
    let package = compile_design(caller, &options)?;
    assert_eq!(run(package.clone(), 33)?, IrValue::make_ubits(8, 32)?);
    assert_eq!(run(package, 63)?, IrValue::make_ubits(8, 36)?);
    for private in ["codec::WIDTH", "codec::Packed:0 as u8"] {
        let source = format!("use codec; fn sample() -> u8 {{ {private} as u8 }}");
        assert!(
            check_source_with_options(&source, &options).is_err(),
            "{source}"
        );
    }
    Ok(())
}

/// Evaluate the selected block, including its imported child instances.
fn run(mut package: Package, x: u8) -> Result<IrValue, Box<dyn Error>> {
    xlsynth::IrPackage::parse_ir(&package.to_string(), None)?;
    inline_all_blocks_in_package(&mut package)?;
    let top = package.get_top_block().ok_or("missing top block")?;
    let function = combinational_block_to_fn(top)?;
    let input = IrValue::make_ubits(8, u64::from(x))?;
    Ok(eval_fn_in_package_value(&package, &function, &[input]))
}

#[test]
fn imported_generic_block_checks_the_stage_of_a_destructured_register() -> Result<(), Box<dyn Error>>
{
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    let caller = "use pipe::saved; block parent(clk, x: u8 @4) -> u8 @5 { let q = saved(x); q }";
    let pipe = r#"
pub block saved<T>(clk, x: T @2) -> T @3 {
    reg pair: (T, T);
    pair := (x, x);
    let (head, _) = pair;
    head
}
"#;
    write_module(dir.path(), "pipe.bx", pipe)?;
    let lower = || {
        let checked = check_source_with_options(caller, &options)?;
        lower_module(&checked, empty_package("timing"), ResetBehavior::default())
    };
    lower()?;
    write_module(dir.path(), "pipe.bx", &pipe.replace("@3", "@4"))?;
    assert_eq!(
        lower().unwrap_err(),
        "block 'pipe::saved' (pipe::saved__0): expected cycle 4, got cycle 3"
    );
    Ok(())
}

#[test]
fn overwritten_literal_dimensions_resolve_in_library_source_order() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(dir.path(), "sizes.bx", "pub const W = u8:3;")?;
    let options = search_paths(&[dir.path()]);
    let root = "use lib; const ROOT_ONLY = u32:2; fn sample()->u8 { lib::pick() }";
    let pick = "pub fn pick()->u8 { u8:(uN[sizes::W]:129) }";
    write_module(dir.path(), "lib.bx", &format!("use sizes; {pick}"))?;
    check_source_with_options(root, &options)?;
    for library in [
        format!("{pick} use sizes;"),
        "pub fn pick()->u8 { u8:(uN[ROOT_ONLY]:129) }".to_owned(),
    ] {
        write_module(dir.path(), "lib.bx", &library)?;
        assert!(
            check_source_with_options(root, &options).is_err(),
            "{library}"
        );
    }
    Ok(())
}

#[test]
fn library_dimensions_keep_their_defining_scope() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "shape.bx",
        r#"
const WIDTH = u32:7;
pub const LANES = u32:2;
pub struct Packet { row: uN[WIDTH][LANES] }
pub fn sum(p: Packet) -> uN[WIDTH] {
    for (i, acc) in u32:0..LANES { acc + p.row[i] }(uN[WIDTH]:0)
}
"#,
    )?;
    let source = r#"
use shape;
const WIDTH = u32:5;
const LANES = u32:3;
#[allow(combinational_block)]
pub block circuit(clk, x:u8)->u8 {
    let row: u7[shape::LANES] = [x as u7, (x as uN[WIDTH]) as u7];
    shape::sum(shape::Packet { row: row }) as u8
}
"#;
    let options = search_paths(&[dir.path()]);
    assert_eq!(
        run(compile_design(source, &options)?, 228)?,
        IrValue::make_ubits(8, 104)?
    );
    let private = "use shape; fn bad(x:uN[shape::WIDTH])->u7 { x }";
    assert!(check_source_with_options(private, &options).is_err());
    Ok(())
}

#[test]
fn imported_array_fill_resolves_its_dimension_and_last_value_in_the_library()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "lanes.bx",
        r#"
const COUNT = u32:4;
fn step(x: u8) -> u8 { x + u8:1 }
pub fn spread(x: u8) -> u8[COUNT] { u8[COUNT]:[0, step(x), ...] }
"#,
    )?;
    let source = r#"
use lanes;
const COUNT = u32:2;
fn step(x: u8) -> u8 { x - u8:1 }
#[allow(combinational_block)]
block circuit(clk, x: u8) -> u8 { lanes::spread(x)[3] }
"#;
    let package = compile_design(source, &search_paths(&[dir.path()]))?;
    assert_eq!(run(package, 41)?, IrValue::make_ubits(8, 42)?);
    Ok(())
}

#[test]
fn library_struct_arguments_keep_their_defining_zero_binding() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(dir.path(), "widths.bx", "pub fn zero!() -> u32 { u32:7 }")?;
    let options = search_paths(&[dir.path()]);
    let source = r#"
use wire;
fn zero!() -> u32 { u32:5 }
#[allow(combinational_block)]
block circuit(clk, x: u8) -> u8 {
    let packet = wire::Packet { lane: wire::Lane<7> { value: x as u7 } };
    wire::apply<wire::read>(packet.lane) as u8
}
"#;
    for binding in ["fn zero!() -> u32 { u32:7 }", "use widths::zero!;"] {
        write_module(
            dir.path(),
            "wire.bx",
            &format!(
                r#"
{binding}
pub struct Lane<N: u32> {{ value: uN[N] }}
pub struct Packet {{ lane: Lane<{{zero!<u32>()}}> }}
pub fn read(x: Lane<{{zero!<u32>()}}>) -> u7 {{ x.value }}
pub fn apply<F: fn(Lane<{{zero!<u32>()}}>) -> u7>(x: Lane<7>) -> u7 {{ F(x) }}
extern fn external_read(x: Lane<{{zero!<u32>()}}>) -> u7;
extern block external_stage(clk, x: Lane<{{zero!<u32>()}}>) -> u7;
fn read_external(x: Lane<7>) -> u7 {{ external_read(x) }}
block stage_external(clk, x: Lane<7>) -> u7 {{ let y = external_stage(x); y }}
"#
            ),
        )?;
        assert_eq!(
            run(compile_design(source, &options)?, 228)?,
            IrValue::make_ubits(8, 100)?
        );
    }
    Ok(())
}

#[test]
fn public_bx_aliases_preserve_private_types_across_module_and_member_uses()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    write_module(
        dir.path(),
        "device.bx",
        r#"
const WIDTH = u32:7;
type Payload = uN[WIDTH];
enum State: u8 { Ready = 3, Busy = 5 }
struct Frame<T> { data: T, state: State }
pub type Packet = Frame<Payload>;
pub type Status = State;
"#,
    )?;
    write_module(
        dir.path(),
        "bus.bx",
        r#"
use device;
pub type Data = device::Packet;
pub type Phase = device::Status;
"#,
    )?;
    let root = r#"
use bus;
use bus::Phase;
type Payload = u16;
enum State: u8 { Ready = 20 }
#[allow(combinational_block)]
block circuit(clk, x: u8) -> u8 {
    let p: bus::Data = bus::Data { data: x as u7, state: Phase::Ready };
    match p.state {
        bus::Phase::Ready => (p.data as u8) + (p.state as u8),
        _ => Phase::Busy as u8,
    }
}
"#;
    assert_eq!(
        run(compile_design(root, &options)?, 250)?,
        IrValue::make_ubits(8, 125)?
    );
    for source in [
        "use device::Payload;",
        "use device; fn bad(x:device::State) {}",
        "use bus; fn bad(x:bus::Packet) {}",
        "use bus::Phase; type Phase = u8;",
        "use bus::Data; fn bad() -> u8 { Data::Ready as u8 }",
    ] {
        assert!(
            check_source_with_options(source, &options).is_err(),
            "{source}"
        );
    }
    Ok(())
}

#[test]
fn library_define_before_use_checks_alias_references_and_their_dimensions()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    let path = dir.path().join("lib.bx");
    let declarations = "pub block take(clk, x: Word) -> Word { x }\npub type Word = u8;";
    fs::write(&path, declarations)?;
    let source = "use lib; block top(clk, x: u8) -> u8 { let y = lib::take(x); y }";
    check_source_with_options(source, &options)?;
    for (declarations, owner, referenced) in [
        (declarations, "take", "Word"),
        (
            "type Pair = (Word, Word); pub type Word = u8;",
            "Pair",
            "Word",
        ),
        (
            "type Word = uN[WIDTH + u32:1]; const WIDTH = u32:7;",
            "Word",
            "WIDTH",
        ),
        (
            "type Word = uN[array_size(u32:0..WIDTH)]; const WIDTH = u32:8;",
            "Word",
            "WIDTH",
        ),
    ] {
        fs::write(
            &path,
            format!("#![require_define_before_use]\n{declarations}"),
        )?;
        assert_eq!(
            check_source_with_options("use lib;", &options).unwrap_err(),
            format!(
                "BX import 'lib' ({}): in '{owner}': '{referenced}' is declared later in the module",
                path.display()
            )
        );
    }
    Ok(())
}

#[test]
fn imported_bx_enum_members_resolve_through_module_and_member_uses() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "device/phase.bx",
        r#"
const BASE = u8:2;
fn step(x:u8) -> u8 { x + u8:1 }
pub enum Mode : u8 { First = BASE, Next = step(BASE) }
enum Hidden : u8 { A = 0 }
pub fn decode(x:Mode) -> u8 { x as u8 }
"#,
    )?;
    let options = search_paths(&[dir.path()]);
    let bx = r#"
use device::phase;
use device::phase::Mode;
#[allow(combinational_block)]
block circuit(clk, x:u8) -> u8 {
    let m = if x == u8:0 { Mode::First } else { phase::Mode::Next };
    match m { phase::Mode::First => phase::decode(m), _ => Mode::Next as u8 }
}

"#;
    let package = compile_design(bx, &options)?;
    assert_eq!(run(package.clone(), 0)?, IrValue::make_ubits(8, 2)?);
    assert_eq!(run(package, 1)?, IrValue::make_ubits(8, 3)?);

    for source in [
        "use device::phase; fn bad() -> u8 { phase::Hidden::A as u8 }",
        "use device::phase; fn bad(phase:u8) -> u8 { phase::Mode::First as u8 }",
        "use device::phase; enum Mode:u8 { Next=3 } fn bad() -> u8 { phase::decode(Mode::Next) }",
    ] {
        assert!(
            check_source_with_options(source, &options).is_err(),
            "{source}"
        );
    }
    Ok(())
}

#[test]
fn skipped_native_calls_distinguish_value_templates_from_fixed_functions()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    write_module(
        dir.path(),
        "native.x",
        "pub fn fixed(x: u8) -> u8 { x } pub fn sized<N: u32>(x: u8) -> u8 { x }",
    )?;
    for name in ["sized", "fixed"] {
        let source = format!(
            "use native; fn run(x: u8) -> u8 {{ const if false {{ native::{name}<1>(x) }} else {{ x }} }}"
        );
        assert_eq!(
            check_source_with_options(&source, &options).err(),
            (name == "fixed").then(|| {
                "fn 'run': result: 'native::fixed' does not accept parametric arguments".to_owned()
            })
        );
    }
    Ok(())
}

#[test]
fn skipped_calls_check_native_type_parametrics() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "native.x",
        r#"#![feature(generics)]
pub fn fixed(x: u8) -> u8 { x }
pub fn by_width<N: u32>(x: uN[N]) -> uN[N] { x }
pub fn by_type<T: type>(x: T) -> T { x }
"#,
    )?;
    let options = search_paths(&[dir.path()]);
    for name in ["fixed", "by_width", "by_type"] {
        let callee = format!("native::{name}<u8>");
        for call in [format!("{callee}(a)"), format!("map([a], {callee})[0]")] {
            let source = format!(
                r#"
use native;
fn test(x: u8) -> u8 {{
    unroll_for! (_, a) in u8:0..u8:0 {{ {call} }}(x)
}}
"#
            );
            // Parse without an import outline so the checker must resolve the
            // formal.
            let checked = check_module_with_options(&parse_module(&source)?, &options);
            if name == "by_type" {
                checked?;
                check_source_with_options(&source, &options)?;
            } else {
                assert_eq!(
                    checked.unwrap_err(),
                    if name == "fixed" {
                        "fn 'test': result: 'native::fixed' does not accept parametric arguments"
                            .to_string()
                    } else {
                        format!(
                            "fn 'test': result: 'native::{name}' does not accept type arguments"
                        )
                    },
                    "{call}"
                );
                assert!(
                    check_source_with_options(&source, &options).is_err(),
                    "{call}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn empty_map_parametrics_resolve_builtin_callbacks_in_unrolled_bodies() -> Result<(), Box<dyn Error>>
{
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    let caller =
        "use lib; #[allow(combinational_block)] block circuit(clk, x: u8) -> u8 { lib::run(x) }";
    for (trips, expected) in [(0, 1), (1, 128)] {
        for callee in ["map", "map<>", "map::<>"] {
            let source = format!(
                r#"
pub fn run(x: u8) -> u8 {{
    unroll_for! (_, a) in u8:0..u8:{trips} {{ {callee}([a], rev)[u32:0] }}(x)
}}
"#
            );
            write_module(dir.path(), "lib.bx", &source)?;
            let standalone = format!(
                "{source}\n#[allow(combinational_block)] block circuit(clk, x: u8) -> u8 {{ run(x) }}"
            );
            for program in [standalone.as_str(), caller] {
                assert_eq!(
                    run(compile_design(program, &options)?, 1)?,
                    IrValue::make_ubits(8, expected)?,
                    "{source}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn a_library_enum_hides_map_starting_at_its_declaration() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "lib.bx",
        r#"
fn inc(x:u8)->u8 { x+u8:1 }
#[allow(combinational_block)]
pub block earlier(clk, x:u8)->u8 { map({ [x] }, inc)[u32:0] }
pub enum map:u8 { A=0 }
"#,
    )?;
    let source = r#"
use lib;
block circuit(clk, x:u8)->u8 { let y=lib::earlier(x); y }
"#;
    let options = search_paths(&[dir.path()]);
    assert_eq!(
        run(compile_design(source, &options)?, 12)?,
        IrValue::make_ubits(8, 13)?
    );
    let hidden =
        "fn inc(x:u8)->u8 { x } enum map:u8 { A=0 } fn f(xs:u8[1])->u8[1] { map(xs, inc) }";
    assert!(check_source_with_options(hidden, &options).is_err());
    Ok(())
}

#[test]
fn a_dslx_enum_use_shadows_map_in_block_declaration_order() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    write_module(dir.path(), "ops.x", "pub enum map:u8 { A=0 }")?;
    write_module(dir.path(), "math.x", "pub fn inc(x:u8)->u8 { x+u8:1 }")?;
    write_module(
        dir.path(),
        "types.x",
        "pub struct Box<N:u32> { x:uN[N] } pub fn two(x:Box<2>)->u8 { (x.x as u8)+u8:2 }",
    )?;
    let check_both = |source: &str, accepted: bool| -> Result<(), Box<dyn Error>> {
        write_module(dir.path(), "helper.bx", source)?;
        let root = "use helper; block run(clk,x:u8)->u8 { let y=helper::circuit(x); y }";
        for program in [source, root] {
            let result = compile_design(program, &options);
            if accepted {
                assert_eq!(run(result?, 1)?, IrValue::make_ubits(8, 2)?);
            } else {
                assert!(result.is_err(), "{source}");
            }
        }
        Ok(())
    };
    for (call, callback_use) in [
        ("map([x], |v| v+u8:1)", ""),
        ("map([x], math::inc)", "use math;"),
        ("map({ [x] }, math::inc)", "use math;"),
        // In a pure operand, (u8) groups the first field of this tuple
        // annotation.
        (
            "map({ let (y,_):((u8),u8)=(x,x); [y] }, math::inc)",
            "use math;",
        ),
        ("map((u8:1..u8:2), math::inc)", "use math;"),
        ("map([zero!<types::Box<2>>()], types::two)", "use types;"),
    ] {
        let body = format!(
            "#[allow(combinational_block)] pub block circuit(clk,x:u8)->u8 {{ {call}[u32:0] }}"
        );
        for (source, accepted) in [
            (format!("{body}\nuse ops::map; {callback_use}"), true),
            (format!("use ops::map;\n{body}\n{callback_use}"), false),
        ] {
            check_both(&source, accepted)?;
        }
    }
    let fold = "unroll_for! (_,a) in u32:0..u32:0 { a }";
    // In a pure map operand, postfix indexing of the whole fold requires
    // parentheses. Ordinary BX call arguments permit the index directly.
    check_both(
        &format!(
            "use math; #[allow(combinational_block)] pub block circuit(clk,x:u8)->u8 {{ map({fold}([[x]])[u32:0], math::inc)[u32:0] }} use ops::map;"
        ),
        false,
    )?;
    write_module(dir.path(), "ops.x", "pub fn map(a:u8,b:u8)->u8 { a+b }")?;
    let ordinary_fold = format!("map({fold}([x])[u32:0],x)");
    for (body, accepted) in [
        ("map(x,x)", true),
        (&ordinary_fold, true),
        // Ordinary block tuple patterns treat (u8) as a singleton tuple.
        ("map({ let (y,_):((u8),u8)=((x,),x); y.0 },x)", true),
        ("map({ x },x)", false),
    ] {
        let source = format!(
            "#[allow(combinational_block)] pub block circuit(clk,x:u8)->u8 {{ {body} }} use ops::map;"
        );
        check_both(&source, accepted)?;
    }
    Ok(())
}

#[test]
fn nested_module_and_grouped_members_share_structs_and_child_blocks() -> Result<(), Box<dyn Error>>
{
    let root = tempdir()?;
    write_module(
        root.path(),
        "device/lanes.bx",
        r#"
pub const BIAS = u8:4;
pub struct Sample { value: u8 }
fn bump(x: u8) -> u8 { let (BIAS, extra) = (x, BIAS); BIAS + extra }
pub fn pack(x: u8) -> Sample { Sample { value: bump(x) } }
#[allow(combinational_block)]
pub block stage(clk, x: u8) -> u8 { pack(x).value }
"#,
    )?;
    let source = r#"
use device::lanes;
use device::lanes::{Sample, pack, BIAS};
block circuit(clk, x: u8) -> (u8, u8, u8) {
    let first = lanes::stage(x);
    let second = lanes::stage(first);
    let p: Sample = pack(x);
    let q: lanes::Sample = Sample { value: BIAS + lanes::BIAS };
    (second, p.value, q.value)
}
"#;
    let options = search_paths(&[root.path()]);
    let package = compile_design(source, &options)?;
    assert_eq!(
        package.get_top_block().ok_or("missing top")?.name,
        "circuit"
    );
    assert_eq!(
        run(package, 5)?,
        IrValue::parse_typed("(bits[8]:13, bits[8]:9, bits[8]:8)")?
    );
    Ok(())
}

#[test]
fn module_aliases_share_specializations_by_path_not_local_name() -> Result<(), Box<dyn Error>> {
    let source = r#"
use west::scoreboard as left;
use west::scoreboard as again;
use east::scoreboard as right;
type Port = left::Release;
#[allow(combinational_block)]
block circuit(x: u8) -> (u8, u8, u8, u8) {
    let port: Port = again::Release { value: x + left::BIAS, state: left::State::Ready };
    (left::read(port), left::adjust<8>(x), again::adjust<8>(x), right::adjust<8>(x))
}
"#;
    for extension in ["bx", "x"] {
        let root = tempdir()?;
        write_module(
            root.path(),
            &format!("west/scoreboard.{extension}"),
            r#"
pub enum State : u8 { Ready = 3 }
pub struct Release { value: u8, state: State }
pub const BIAS = u8:2;
pub fn read(port: Release) -> u8 { port.value + (port.state as u8) }
pub fn adjust<N: u32>(x: uN[N]) -> uN[N] { x + (BIAS as uN[N]) }
"#,
        )?;
        write_module(
            root.path(),
            &format!("east/scoreboard.{extension}"),
            "pub fn adjust<N: u32>(x: uN[N]) -> uN[N] { !x }",
        )?;
        let options = search_paths(&[root.path()]);
        let package = compile_design(source, &options)?;
        // One top, one read, and one specialization of adjust per module.
        assert_eq!(package.members.len(), 4);
        if extension == "x" {
            assert!(package.get_fn("__west_scoreboard__adjust__8").is_some());
            assert!(package.get_fn("__east_scoreboard__adjust__8").is_some());
        }
        assert_eq!(
            run(package, 5)?,
            IrValue::parse_typed("(bits[8]:10, bits[8]:7, bits[8]:7, bits[8]:250)")?
        );
        let invalid =
            "use west::scoreboard as left; fn bad() -> u8 { left::BIAS + scoreboard::BIAS }";
        assert!(check_source_with_options(invalid, &options).is_err());
        assert_eq!(
            check_source_with_options("use west::scoreboard::read as get;", &options).unwrap_err(),
            "could not resolve module 'west::scoreboard::read' for alias 'get': only modules can be aliased"
        );
    }
    Ok(())
}

#[test]
fn diamond_dependencies_keep_private_bindings_and_dslx_imports_in_their_own_modules()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    for (name, body) in [
        (
            "common/shared.bx",
            "fn helper(x: u8) -> u8 { x + u8:1 } pub fn base(x: u8) -> u8 { helper(x) }",
        ),
        ("west/arithmetic.x", "pub fn step(x: u8) -> u8 { x + u8:2 }"),
        ("east/arithmetic.x", "pub fn step(x: u8) -> u8 { x * u8:3 }"),
        (
            "left.bx",
            r#"
use common::shared;
use west::arithmetic;
fn helper(x: u8) -> u8 { arithmetic::step(x) }
pub fn apply(x: u8) -> u8 { helper(shared::base(x)) }"#,
        ),
        (
            "right.bx",
            r#"
use common::shared::base;
use east::arithmetic;
fn helper(x: u8) -> u8 { arithmetic::step(x) }
pub fn apply(x: u8) -> u8 { helper(base(x)) }"#,
        ),
    ] {
        write_module(root.path(), name, body)?;
    }
    let source = r#"
use left;
use right;
fn helper(x: u8) -> u8 { !x }
#[allow(combinational_block)]
block circuit(clk, x: u8) -> (u8, u8, u8) {
    (left::apply(x), right::apply(x), helper(x))
}
"#;
    let options = search_paths(&[root.path()]);
    let checked = check_module_with_options(&parse_module(source)?, &options)?;
    assert_eq!(checked.functions().len(), 7);
    assert_eq!(checked.imported_calls().len(), 2);
    let fresh = compile_design(source, &options)?;
    drop(root);
    let saved = lower_module(&checked, empty_package("test"), ResetBehavior::default())?;
    assert_eq!(saved.to_string(), fresh.to_string());
    assert_eq!(
        run(saved, 5)?,
        IrValue::parse_typed("(bits[8]:8, bits[8]:18, bits[8]:250)")?
    );
    Ok(())
}

#[test]
fn imported_block_templates_distinguish_callbacks_with_the_same_signature()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "pipe.bx",
        r#"
pub block apply<In, Out, F: fn(In) -> Out>(clk, x: In) -> Out { F(x) }
pub fn widen(x: u8) -> u16 { (x as u16) + u16:1 }
"#,
    )?;
    let source = r#"
use pipe;
fn widen(x: u8) -> u16 { (x as u16) + u16:2 }
pub block circuit(clk, x: u8) -> (u16, u16) {
    let a = pipe::apply<pipe::widen>(x);
    let b = pipe::apply<widen>(x);
    (a, b)
}
"#;
    let options = search_paths(&[root.path()]);
    let package = compile_design(source, &options)?;
    assert_eq!(
        run(package, 255)?,
        IrValue::parse_typed("(bits[16]:256, bits[16]:257)")?
    );
    Ok(())
}

#[test]
fn imported_value_parametrics_resolve_in_their_lexical_modules() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "math.bx",
        r#"
const STEP = u32:2;
const N = u32:7;
pub fn own<N: u32 = {N}>() -> u32 { N }
pub fn widen<N: u32, W: u32 = {N + STEP}>(x: uN[N]) -> uN[W] {
    (x as uN[W]) + (STEP as uN[W])
}
pub fn narrow<N: u32>(x: uN[N]) -> u5 {
    const N = u32:3;
    widen<N>(x as uN[N])
}
"#,
    )?;
    write_module(
        dir.path(),
        "mid.bx",
        r#"
use math::widen;
const STEP = u32:4;
pub fn apply(x: u8) -> u12 { widen<8, {8 + STEP}>(x) }
"#,
    )?;
    let source = r#"
use math;
use mid::apply;
const STEP = u32:6;
#[allow(combinational_block)]
pub block circuit(clk, x: u8) -> (u10, u12, u14, u5) {
    (math::widen(x), apply(x), math::widen<8, {8 + STEP}>(x), math::narrow(x))
}
"#;
    let options = search_paths(&[dir.path()]);
    assert_eq!(
        run(compile_design(source, &options)?, 19)?,
        IrValue::parse_typed("(bits[10]:21, bits[12]:21, bits[14]:21, bits[5]:5)")?
    );
    let defaulted = "use math; const N = u32:9; fn f() -> u32 { math::own() }";
    assert!(check_source_with_options(defaulted, &options).is_err());
    check_source_with_options(&defaulted.replace("own()", "own<4>()"), &options)?;
    Ok(())
}

#[test]
fn range_bounds_resolve_in_imported_modules_and_captured_scopes() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "bounds.bx",
        r#"
const OFFSET = u32:5;
pub type Word = uN[array_size(OFFSET..=u32:12)];
pub fn sequence<N: u32>() -> u32[N] { OFFSET..(OFFSET + N) }
pub fn captured() -> u32[2] {
    array_rev({ const OFFSET = u32:1; OFFSET..=u32:2 })
}
#[allow(combinational_block)]
pub block word<N: u32>(clk, x: uN[array_size(u32:0..N)]) -> uN[N] { x }
"#,
    )?;
    let source = r#"
use bounds;
const OFFSET = u32:9;
pub block circuit(clk, x: bounds::Word) -> (u8, u32[3], u32[2]) {
    let y = bounds::word<8>(x);
    (y, bounds::sequence<3>(), bounds::captured())
}
"#;
    let options = search_paths(&[dir.path()]);
    assert_eq!(
        run(compile_design(source, &options)?, 47)?,
        IrValue::parse_typed(
            "(bits[8]:47, [bits[32]:5, bits[32]:6, bits[32]:7], [bits[32]:2, bits[32]:1])"
        )?
    );
    Ok(())
}

#[test]
fn imported_blocks_resolve_explicit_types_and_type_defaults_in_their_own_scopes()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(dir.path(), "native.x", "pub type Word = u12;")?;
    write_module(
        dir.path(),
        "library.bx",
        r#"
const OFFSET = u32:4;
pub type Word = u11;
#[allow(combinational_block)]
pub block width<N: u32, T: type = uN[N + OFFSET]>(clk) -> u32 { bit_count<T>() }
#[allow(combinational_block)]
pub block measure<T>(clk) -> u32 { bit_count<T>() }
#[allow(combinational_block)]
pub block measured_input<T>(clk, data: T) -> u32 { bit_count<T>() }
#[allow(combinational_block)]
pub block shadow<T: type = Word, Word: type = u16>(clk, data: T) -> u32 {
    bit_count<T>() + bit_count<Word>()
}
#[allow(combinational_block)]
pub block apply<T, F: fn(T) -> T>(clk, x: T) -> T { F(x) }
pub fn inc(x: u8) -> u8 { x + u8:1 }
"#,
    )?;
    let source = r#"
use library;
use native;
type Word = u8;
const OFFSET = u32:1;
pub block circuit(clk, x: u8) -> (u32, u32, u32, u32, u32, u8) {
    let data = 3;
    let bumped = library::apply<Word, inc>(data);
    let default_width = library::width<3>();
    let native_data = 3;
    let native_width = library::measured_input<native::Word>(native_data);
    let bx_width = library::measure<library::Word>();
    let tuple_width = library::measure<(Word, bool)>();
    let shadow_data = 4;
    let shadow_width = library::shadow(shadow_data);
    (default_width, native_width, bx_width, tuple_width, shadow_width, x + bumped)
}
use library::inc;
"#;
    let options = search_paths(&[dir.path()]);
    assert_eq!(
        run(compile_design(source, &options)?, 19)?,
        IrValue::parse_typed(
            "(bits[32]:7, bits[32]:12, bits[32]:11, bits[32]:9, bits[32]:27, bits[8]:23)"
        )?
    );
    Ok(())
}

#[test]
fn block_parametric_annotations_resolve_before_a_later_type_formal() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "operations.bx",
        r#"
type Word = u11;
#[allow(combinational_block)]
pub block apply<F: fn(Word) -> Word, Word: type = u8>(clk, x: Word) -> Word {
    F(x as u11) as Word
}
#[allow(combinational_block)]
pub block constant<V: Word, Word: type = u8>(clk) -> Word { V as Word }
#[allow(combinational_block)]
pub block self_width<Word: type = Word>(clk) -> u32 { bit_count<Word>() }
"#,
    )?;
    let source = r#"
use operations;
type Word = u16;
fn increment(x: u11) -> u11 { x + u11:1 }
pub block circuit(clk, x: u8) -> u8 {
    let data = 7;
    let bumped = operations::apply<increment>(data);
    let value = 259;
    let c = operations::constant<value>();
    let width = operations::self_width<u8>();
    x + bumped + c + (width as u8)
}
"#;
    assert_eq!(
        run(compile_design(source, &search_paths(&[dir.path()]))?, 19)?,
        IrValue::make_ubits(8, 38)?
    );
    let no_actual = source.replace("self_width<u8>()", "self_width()");
    assert!(check_source_with_options(&no_actual, &search_paths(&[dir.path()])).is_err());
    for annotation in ["F: fn(Word) -> Word", "V: Word"] {
        write_module(
            dir.path(),
            "operations.bx",
            &format!("pub block hold<{annotation}, Word: type = u8>(clk, x: Word) -> Word {{ x }}"),
        )?;
        let error =
            check_source_with_options("use operations;", &search_paths(&[dir.path()])).unwrap_err();
        assert!(
            error.contains("unknown name 'Word' in BX module 'operations'"),
            "{error}"
        );
    }
    Ok(())
}

#[test]
fn braced_parametric_names_keep_their_value_or_callback_meaning() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "native.x",
        "pub type Word = u8; pub const OFFSET = u8:3;",
    )?;
    write_module(
        dir.path(),
        "ops.bx",
        r#"
pub fn inc(x: u8) -> u8 { x + u8:1 }
#[allow(combinational_block)]
block apply<T, V: T, F: fn(T) -> T>(clk, x: T) -> T { F(x + V) }
#[allow(combinational_block)]
pub block forward<T, V: T, F: fn(T) -> T>(clk, x: T) -> T {
    let y = const if false { apply<{V}, {F}>(x) } else { apply<{V}, {inc}>(x) };
    y
}
"#,
    )?;
    let options = search_paths(&[dir.path()]);
    let source = r#"
use native;
use ops;
pub block circuit(clk, x: u8) -> u8 {
    let data = 2;
    let y = ops::forward<{native::OFFSET}, {ops::inc}>(data);
    x + y
}
"#;
    for module in [
        parse_module(source)?,
        parse_module_with_options(source, &options)?,
    ] {
        let checked = check_module_with_options(&module, &options)?;
        let package = lower_module(&checked, empty_package("test"), ResetBehavior::default())?;
        assert_eq!(run(package, 19)?, IrValue::make_ubits(8, 25)?);
    }

    let measure = r#"
use native;
#[allow(combinational_block)]
block width<T>(clk) -> u32 { bit_count<T>() }
pub block circuit(clk) -> u32 { let y = width<{ARG}>(); y }
enum Mode: u2 { A = 1 }
"#;
    for imports in ["", "use ops;"] {
        for arg in ["Mode", "native::Word"] {
            let source = format!("{imports}{}", measure.replace("ARG", arg));
            assert!(
                check_source_with_options(&source, &options).is_err(),
                "{source}"
            );
            let parsed = parse_module(&source)?;
            assert!(
                check_module_with_options(&parsed, &options).is_err(),
                "{source}"
            );
        }
    }
    let wrong = r#"
use native;
use ops;
#[allow(combinational_block)]
block apply<T, F: fn(T) -> T>(clk, x: T) -> T { F(x) }
pub block circuit(clk, x: u8) -> u8 {
    let y = apply<{native::Word}, ops::inc>(x);
    y
}
"#;
    assert!(check_module_with_options(&parse_module(wrong)?, &options).is_err());
    Ok(())
}

#[test]
fn explicit_function_types_resolve_at_the_caller_across_bx_imports() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(dir.path(), "wire.x", "pub type Word = u8;")?;
    write_module(
        dir.path(),
        "helpers.bx",
        r#"
type Word = u3;
pub fn id<T>(x: T) -> T { x }
pub fn width<T: type>() -> u32 { bit_count<T>() }
pub fn word_width() -> u32 { width<Word>() }
"#,
    )?;
    let options = search_paths(&[dir.path()]);
    let source = r#"
use wire;
use helpers;
fn sample(x: u8) -> (u32, u32, u32, u8) {
    type Word = u12;
    let n = 1;
    let observed = (!n) as u32;
    let _ = helpers::id<Word>(n);
    let widths = (helpers::width<Word>(), helpers::word_width());
    let xs = map([x, x], helpers::id<wire::Word>);
    (observed, widths.0, widths.1, xs[u32:0])
}
#[allow(combinational_block)]
pub block circuit(x: u8) -> (u32, u32, u32, u8) { sample(x) }
"#;
    for module in [
        parse_module(source)?,
        parse_module_with_options(source, &options)?,
    ] {
        let checked = check_module_with_options(&module, &options)?;
        let package = lower_module(&checked, empty_package("test"), ResetBehavior::default())?;
        assert_eq!(
            run(package, 19)?,
            IrValue::make_tuple(&[
                IrValue::make_ubits(32, 4094)?,
                IrValue::make_ubits(32, 12)?,
                IrValue::make_ubits(32, 3)?,
                IrValue::make_ubits(8, 19)?,
            ]),
        );
    }
    Ok(())
}

#[test]
fn function_type_defaults_resolve_in_the_library_declaration_scope() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "library.bx",
        r#"
#![require_define_before_use]
const WIDTH = u32:7;
type Word = uN[WIDTH];
pub fn widths<T: type = Word, Word: type = u16>() -> (u32, u32) {
    (bit_count<T>(), bit_count<Word>())
}
pub fn identity<T: type = Word>(x:T) -> T { x }
"#,
    )?;
    let package = compile_design(
        r#"
use library;
type Word = u32;
#[allow(combinational_block)]
pub block circuit(x:u8) -> ((u32,u32), (u32,u32), u7[2]) {
    (library::widths(), library::widths<Word>(), map([x as u7, u7:1], library::identity))
}
"#,
        &search_paths(&[dir.path()]),
    )?;
    let expected = IrValue::parse_typed(
        "((bits[32]:7, bits[32]:16), (bits[32]:32, bits[32]:16), [bits[7]:5, bits[7]:1])",
    )?;
    assert_eq!(run(package, 5)?, expected);
    Ok(())
}

#[test]
fn imported_type_arguments_constrain_earlier_uses_of_a_local() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(dir.path(), "wire.x", "pub type Word = u8;")?;
    let options = search_paths(&[dir.path()]);
    let program = r#"
use wire;
fn id<T>(x: T) -> T { x }
fn observe() -> u32 {
    type Word = wire::Word;
    let n = 1;
    let observed = (!n) as u32;
    let _ = CALL;
    observed
}
#[allow(combinational_block)]
pub block circuit(x: u8) -> u32 { observe() + (x as u32) }
"#;
    for call in [
        "id<wire::Word>(n)",
        "id<Word>(n)",
        "map([n], id<wire::Word>)",
        "id<(wire::Word, bool)>((n, false))",
        "id<wire::Word[2]>([n, n])",
    ] {
        let package = compile_design(&program.replace("CALL", call), &options)
            .map_err(|e| format!("{call}: {e}"))?;
        assert_eq!(run(package, 0)?, IrValue::make_ubits(32, 254)?, "{call}");
    }
    Ok(())
}

#[test]
fn explicit_imported_aggregate_preserves_its_private_record_projection()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "wire.x",
        r#"
struct OtherCell { word: u16 }
struct Cell { word: u8 }
pub type Other = (OtherCell, bool);
pub type Batch = (Cell[2], bool);
pub type Tagged = (bool, Cell);
"#,
    )?;
    let source = r#"
use wire;
fn cleared<T>() -> T { zero!() }
fn id<T>(value:T) -> T { value }
fn identical<T>(x:T, y:T) -> T { y }
fn other() -> u16 { zero!<wire::Other>().0.word }
fn sample() -> u32 {
    let cell = cleared();
    let n = 1;
    let observed = (!n) as u32;
    let _ = n == cell.word;
    let batch = id<wire::Batch>(([cell, cell], false));
    let again = id<wire::Batch>(batch);
    let tagged = id<wire::Tagged>((true, cell));
    let _ = identical(tagged.1, again.0[u32:0]);
    observed
}
#[allow(combinational_block)]
pub block circuit(x:u8) -> u32 { sample() + (other() as u32) + (x as u32) }
"#;
    let options = search_paths(&[dir.path()]);
    let package = compile_design(source, &options)?;
    assert_eq!(run(package, 0)?, IrValue::make_ubits(32, 254)?);
    Ok(())
}

#[test]
fn explicit_imported_record_application_constrains_private_fields() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "wire.x",
        r#"
struct Cell { word: u8 }
pub struct Packet<N:u32> { lanes: (Cell[2], uN[N]) }
"#,
    )?;
    let source = r#"
use wire;
CACHED_ALIAS
fn cleared<T>() -> T { zero!() }
fn id<T>(x:T) -> T { x }
fn same<T>(x:T,y:T) -> T { y }
fn sample() -> u32 {
    let packet = cleared();
    let cell = cleared();
    let n = 1;
    let m = 1;
    let observed = ((!n) as u32) + ((!m) as u32);
    let _ = n == cell.word;
    let _ = m == packet.lanes.1;
    let _ = same(cell, packet.lanes.0[u32:0]);
    let _ = id<wire::Packet<8>>(packet);
    observed
}
#[allow(combinational_block)]
pub block circuit(x:u8) -> u32 { sample() + (x as u32) }
"#;
    let paths = [dir.path()];
    let options = search_paths(&paths);
    for alias in ["", "type BytePacket = wire::Packet<8>;"] {
        let package = compile_design(&source.replace("CACHED_ALIAS", alias), &options)?;
        assert_eq!(run(package, 0)?, IrValue::make_ubits(32, 508)?);
    }
    Ok(())
}

#[test]
fn imported_type_argument_determines_a_function_value_default() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "wire.x",
        r#"struct Cell { word: u8 }
enum Code : u1 { Z = 0 }
enum Empty : u2 {}
pub const EMPTY = Empty[0]:[];
pub type Packet = (Cell[2], Code);"#,
    )?;
    write_module(
        dir.path(),
        "header.x",
        r#"struct Cell { field: u3 }
enum Code : u1 { Z = 0 }
enum Empty : u2 {}
pub type Fields = (Cell, Code);"#,
    )?;
    let source = r#"
use wire;
use header;
type Header = header::Fields;
fn keep<T, U, N:u32={bit_count<T>() + bit_count<U>()}>(x:uN[N]) -> uN[N] { x }
fn shared_width<T>(left:T, right:T) -> u32 { bit_count<T>() }
fn keep_shared<T, U, N:u32={shared_width(zero!<T>(), zero!<U>())}>(x:uN[N]) -> uN[N] { x }
fn sample() -> u32 {
    let n = 1;
    let m = 1;
    let observed = (!n) as u32;
    let shared = (!m) as u32;
    let _ = keep<Header, wire::Packet>(n);
    let _ = keep_shared<Header, header::Fields>(m);
    let _ = shared_width(wire::EMPTY, wire::EMPTY);
    observed + shared
}
#[allow(combinational_block)]
pub block circuit(x:u8) -> u32 { sample() + (x as u32) }
"#;
    let package = compile_design(source, &search_paths(&[dir.path()]))?;
    assert_eq!(run(package, 0)?, IrValue::make_ubits(32, 0x1ffffe + 14)?);
    Ok(())
}

#[test]
fn explicit_block_type_leaves_the_result_width_inferable() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(dir.path(), "native.x", "pub type Word = u8;")?;
    write_module(dir.path(), "ops.bx", "pub fn inc(x: u8) -> u8 { x + u8:1 }")?;
    let source = r#"
use native;
#[allow(combinational_block)]
block resize<T, N: u32>(clk, x: T) -> uN[N] { x as uN[N] }
#[allow(combinational_block)]
block apply<T, F: fn(T) -> T>(clk, x: T) -> T { F(x) }
pub block circuit(clk, x: u8) -> u16 {
    let adjusted = apply<native::Word, inc>(x);
    let y = resize<native::Word>(adjusted);
    y
}
use ops::inc;
"#;
    let options = search_paths(&[dir.path()]);
    for module in [
        parse_module(source)?,
        parse_module_with_options(source, &options)?,
    ] {
        let checked = check_module_with_options(&module, &options)?;
        let package = lower_module(&checked, empty_package("test"), ResetBehavior::default())?;
        assert_eq!(run(package, 19)?, IrValue::make_ubits(16, 20)?);
    }
    Ok(())
}

#[test]
fn imported_templates_keep_callback_and_value_actuals_in_their_respective_scopes()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "library.bx",
        r#"
pub fn apply<N: u32, F: fn(uN[N]) -> uN[N]>(x: uN[N]) -> uN[N] { F(x) }
pub fn inc(x: u8) -> u8 { x + u8:1 }
pub const W = u32:8;
"#,
    )?;
    let source = r#"
use library::apply;
#[allow(combinational_block)]
pub block circuit(clk, x: u8) -> u8 { apply<8, inc>(x) }
use library::inc;
use library::W;
"#;
    let options = search_paths(&[dir.path()]);
    assert_eq!(
        run(compile_design(source, &options)?, 19)?,
        IrValue::make_ubits(8, 20)?
    );
    let later_value = source.replace("apply<8,", "apply<W,");
    let error = check_source_with_options(&later_value, &options).unwrap_err();
    assert!(error.contains("declared later"), "{error}");
    Ok(())
}

#[test]
fn callback_signatures_see_module_names_before_the_callback_binds() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    let caller = r#"
fn increment(x: u8) -> u8 { x + u8:1 }
pub block circuit(clk, x: u8) -> u8 {
    let y = stage<4, increment>(x);
    fixed<increment>(apply<4, increment>(y))
}
"#;
    for (declaration, offset) in [("const F = u32:4;", "F"), ("type F = u32;", "F:4")] {
        let templates = format!(
            r#"{declaration}
pub fn fixed<F: fn(uN[{offset} + u32:4]) -> u8>(x: u8) -> u8 {{ F(x) }}
pub fn apply<N: u32, F: fn(uN[{offset} + N]) -> u8>(x: u8) -> u8 {{ F(x) }}
#[allow(combinational_block)]
pub block stage<N: u32, F: fn(uN[{offset} + N]) -> u8>(clk, x: u8) -> u8 {{ F(x) }}"#
        );
        write_module(dir.path(), "library.bx", &templates)?;
        for header in [templates.as_str(), "use library::{fixed, apply, stage};"] {
            let package = compile_design(&format!("{header}\n{caller}"), &options)?;
            assert_eq!(run(package, 19)?, IrValue::make_ubits(8, 22)?);
        }
    }
    Ok(())
}

#[test]
fn bx_libraries_keep_their_extern_link_symbols() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "ops.bx",
        r#"
extern fn unused(x: u8) -> u8;
extern fn adjust(x: u8) -> u8 = "linked_adjust";
extern fn identity(x: u8) -> u8;
extern fn chip::invert(x: u8) -> u8;
extern block bridge(clk, x: u8) -> u8;
pub block apply(clk, x: u8) -> u8 {
    let y = bridge(identity(x));
    adjust(chip::invert(y))
}
"#,
    )?;
    write_module(
        root.path(),
        "other.bx",
        r#"
extern fn adjust(x: u8) -> u8 = "identity";
extern fn bump(x: u8) -> u8;
extern block bridge(clk, x: u8) -> u8;
pub block apply(clk, x: u8) -> u8 {
    let y = bridge(x);
    adjust(bump(y))
}
"#,
    )?;
    let source = r#"
use ops;
use other;
fn adjust(x: u8) -> u8 { x }
block circuit(clk, x: u8) -> (u8, u8, u8) {
    let y = ops::apply(x);
    let z = other::apply(x);
    (adjust(x), y, z)
}
"#;
    let supplied = Parser::new(
        r#"package test
fn linked_adjust(x: bits[8] id=1) -> bits[8] { ret n: bits[8] = not(x, id=2) }
fn identity(x: bits[8] id=3) -> bits[8] { ret v: bits[8] = identity(x, id=4) }
fn __chip__invert(x: bits[8] id=5) -> bits[8] { ret n: bits[8] = not(x, id=6) }
block bridge(clk: clock, x: bits[8], out: bits[8]) {
  x: bits[8] = input_port(name=x, id=7)
  v: bits[8] = neg(x, id=8)
  out: () = output_port(v, name=out, id=9)
}
fn __test__bump(x: bits[8] id=10) -> bits[8] {
  one: bits[8] = literal(value=1, id=11)
  ret sum: bits[8] = add(x, one, id=12)
}
"#,
    )
    .parse_and_verify_package()?;
    let options = search_paths(&[root.path()]);
    let checked = check_module_with_options(&parse_module(source)?, &options)?;
    assert_eq!(
        checked
            .externs()
            .iter()
            .map(|f| (f.name.as_str(), f.symbol.as_deref()))
            .collect::<Vec<_>>(),
        [
            ("adjust", Some("linked_adjust")),
            ("identity", None),
            ("chip::invert", None),
            ("adjust", Some("identity")),
            ("bump", None),
        ]
    );
    assert_eq!(
        checked
            .extern_blocks()
            .iter()
            .map(|b| b.name.as_str())
            .collect::<Vec<_>>(),
        ["bridge", "bridge"]
    );
    let package = lower_module(&checked, supplied, ResetBehavior::default())?;
    assert_eq!(
        run(package, 3)?,
        IrValue::parse_typed("(bits[8]:3, bits[8]:253, bits[8]:254)")?
    );
    Ok(())
}

#[test]
fn private_members_missing_members_and_implicit_transitive_imports_are_rejected()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(root.path(), "hidden.bx", "pub fn marker(x: u8) -> u8 { x }")?;
    write_module(
        root.path(),
        "lib.bx",
        r#"
use hidden::marker;
const BIAS = u8:1;
struct Payload { value: u8 }
fn adjust(x: u8) -> u8 { marker(x) }
block child(clk, x: u8) -> u8 { adjust(x) }
pub fn expose(x: u8) -> u8 { adjust(x) + BIAS }
"#,
    )?;
    let options = search_paths(&[root.path()]);
    for member in ["BIAS", "Payload", "adjust", "child", "marker", "absent"] {
        let source = format!("use lib::{member}; block circuit(clk, x: u8) -> u8 {{ x }}");
        let error = check_module_with_options(&parse_module(&source)?, &options).unwrap_err();
        assert!(error.contains(member), "{source}\n{error}");
    }
    for callee in ["lib::adjust", "lib::marker", "marker"] {
        let source = format!("use lib; block circuit(clk, x: u8) -> u8 {{ {callee}(x) }}");
        assert!(
            check_module_with_options(&parse_module(&source)?, &options).is_err(),
            "{source}"
        );
    }
    Ok(())
}

#[test]
fn transitive_bx_use_cycles_report_the_modules_involved() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(root.path(), "first.bx", "use second;")?;
    write_module(root.path(), "second.bx", "use first;")?;
    let options = search_paths(&[root.path()]);
    let module = parse_module("use first; block circuit(clk, x: u8) -> u8 { x }")?;
    let error = check_module_with_options(&module, &options).unwrap_err();
    assert!(
        error.contains("cyclic BX import: first -> second -> first"),
        "{error}"
    );
    Ok(())
}

#[test]
fn an_independent_export_omits_unused_functions_blocks_and_prelinked_externs()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "arithmetic.x",
        r#"
pub fn increment(x: u8) -> u8 { x + u8:1 }
pub fn subtract(x: u8) -> u8 { x - u8:1 }
"#,
    )?;
    write_module(
        root.path(),
        "lanes.bx",
        r#"
use arithmetic;
extern fn external_score(x: u8) -> u8;
extern block external_stage(clk, x: u8) -> u8;
fn score(x: u8) -> u8 { external_score(arithmetic::subtract(x)) }
pub block scoring(clk, x: u8) -> u8 { let y = external_stage(x); score(y) }
fn step(x: u8) -> u8 { arithmetic::increment(x) }
pub fn adjust(xs: u8[1]) -> u8[1] {
    map(xs, |x| for (i, carry) in u8:0..u8:1 {
        match x {
            u8:0..u8:0 => external_score(x),
            _ => step(carry + i),
            u8:9 => external_score(x),
        }
    }(x))
}
"#,
    )?;
    let options = search_paths(&[root.path()]);
    let source = "use lanes; block circuit(clk, x: u8) -> u8 { lanes::adjust([x])[u32:0] }";
    let checked = check_module_with_options(&parse_module(source)?, &options)?;
    assert_eq!(checked.functions().len(), 2);
    assert_eq!(checked.blocks().len(), 1);
    assert!(checked.extern_blocks().is_empty() && checked.externs().is_empty());
    let package = lower_module(&checked, empty_package("test"), ResetBehavior::default())?;
    assert!(package.get_fn("__arithmetic__subtract").is_none());
    assert_eq!(run(package, 73)?, IrValue::make_ubits(8, 74)?);

    let source = source.replace("lanes::adjust([x])[u32:0]", "let y = lanes::scoring(x); y");
    assert!(
        compile_design(&source, &options)
            .unwrap_err()
            .contains("external_score")
    );
    let root_extern =
        "use lanes; extern fn root_score(x: u8) -> u8; block circuit(clk, x: u8) -> u8 { x }";
    assert!(
        compile_design(root_extern, &options)
            .unwrap_err()
            .contains("root_score")
    );
    Ok(())
}

#[test]
fn a_member_use_ignores_an_unrelated_bx_file_named_after_the_member() -> Result<(), Box<dyn Error>>
{
    let root = tempdir()?;
    let caller = "use arithmetic::bump; #[allow(combinational_block)] block circuit(clk, x: u8) -> u8 { bump(x) }";
    write_module(root.path(), "bump.bx", caller)?;
    let options = search_paths(&[root.path()]);
    for ext in ["bx", "x"] {
        write_module(
            root.path(),
            &format!("arithmetic.{ext}"),
            "pub fn bump(x: u8) -> u8 { x + u8:1 }",
        )?;
        assert_eq!(
            run(compile_design(caller, &options)?, 3)?,
            IrValue::make_ubits(8, 4)?
        );
    }
    Ok(())
}

#[test]
fn search_order_prefers_full_module_paths_and_existing_dslx_modules() -> Result<(), Box<dyn Error>>
{
    let first = tempdir()?;
    let second = tempdir()?;
    let source = "use device::probe; #[allow(combinational_block)] block circuit(clk, x: u8) -> u8 { probe::tag(x) }";
    for (dir, offset) in [(first.path(), 1), (second.path(), 7)] {
        write_module(
            dir,
            "device/probe.bx",
            &format!("pub fn tag(x: u8) -> u8 {{ x + u8:{offset} }}"),
        )?;
    }
    // A full module path wins over the same member name in a parent module.
    write_module(first.path(), "device.x", "pub fn probe(x: u8) -> u8 { x }")?;
    for (paths, expected) in [
        ([first.path(), second.path()], 4),
        ([second.path(), first.path()], 10),
    ] {
        let package = compile_design(source, &search_paths(&paths))?;
        assert_eq!(run(package, 3)?, IrValue::make_ubits(8, expected)?);
    }
    write_module(
        second.path(),
        "device/probe.x",
        "pub fn tag(x: u8) -> u8 { !x }",
    )?;
    let package = compile_design(source, &search_paths(&[first.path(), second.path()]))?;
    assert_eq!(run(package, 3)?, IrValue::make_ubits(8, 252)?);
    Ok(())
}

#[test]
fn matching_struct_layouts_in_different_libraries_remain_distinct_types()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    let library = r#"
pub struct Tag { value: u8 }
pub fn make(x: u8) -> Tag { Tag { value: x } }
pub fn read(x: Tag) -> u8 { x.value + u8:1 }
"#;
    write_module(root.path(), "a/b.bx", library)?;
    write_module(root.path(), "a_b.bx", &library.replace("u8:1", "u8:7"))?;
    let options = search_paths(&[root.path()]);
    let source = "use a::b; use a_b; block circuit(clk, x: u8) -> u8 { b::read(a_b::make(x)) }";
    assert!(
        check_module_with_options(&parse_module(source)?, &options).is_err(),
        "{source}"
    );
    let source = r#"
use a::b;
use a_b;
#[allow(combinational_block)]
block circuit(clk, x: u8) -> (u8, u8) {
    (b::read(b::make(x)), a_b::read(a_b::make(x)))
}
"#;
    assert_eq!(
        run(compile_design(source, &options)?, 47)?,
        IrValue::parse_typed("(bits[8]:48, bits[8]:54)")?
    );
    Ok(())
}

#[test]
fn builtin_calls_follow_their_defining_module_and_use_order() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "ops.bx",
        r#"
pub fn map() -> u8 { u8:4 }
pub fn update() -> u8 { u8:5 }
pub fn zero!() -> u8 { u8:6 }
"#,
    )?;
    write_module(
        dir.path(),
        "lib.bx",
        r#"
pub fn original(x: u8) -> u8 {
    let xs = map([x], |v| v + u8:1);
    let ys = update([zero!<u8>()], u32:0, xs[u32:0]);
    ys[u32:0]
}
use ops::{map, update, zero!};
pub fn overridden() -> u8 { map() + update() + zero!<u8>() }
"#,
    )?;
    let source = r#"
use lib;
fn map() -> u8 { u8:7 }
fn update() -> u8 { u8:8 }
fn zero!() -> u8 { u8:9 }
#[allow(combinational_block)]
block circuit(clk, x: u8) -> (u8, u8) { (lib::original(x), lib::overridden()) }
"#;
    let package = compile_design(source, &search_paths(&[dir.path()]))?;
    assert_eq!(
        run(package, 10)?,
        IrValue::parse_typed("(bits[8]:11,bits[8]:15)")?
    );
    Ok(())
}

#[test]
fn enums_shadow_zero_and_update_in_declaration_order() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    for (name, call) in [
        ("zero!", "zero!<u8>()"),
        ("update", "update([u8:0], u32:0, u8:7)[u32:0]"),
    ] {
        let declaration = format!("pub enum {name}:u8 {{ A=0 }}");
        write_module(dir.path(), "ops_bx.bx", &declaration)?;
        write_module(dir.path(), "ops_dslx.x", &declaration)?;
        for binding in [
            declaration,
            format!("use ops_bx::{name};"),
            format!("use ops_dslx::{name};"),
        ] {
            for callable in ["fn run()", "block run(clk)"] {
                let body = format!("{callable}->u8 {{ {call} }}");
                for (source, accepted) in [
                    (format!("{body}\n{binding}"), true),
                    (format!("{binding}\n{body}"), false),
                ] {
                    write_module(dir.path(), "helper.bx", &source)?;
                    for program in [source.as_str(), "use helper;"] {
                        let module = parse_module(program)?;
                        let result = check_module_with_options(&module, &options);
                        if accepted {
                            result?;
                        } else {
                            let error = result.unwrap_err();
                            assert!(
                                error.contains("cannot be called as a function"),
                                "{source}: {error}"
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn skipped_loops_distinguish_enum_annotations_from_struct_constructors()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    write_module(
        dir.path(),
        "wire.x",
        "enum Hidden:u8 { Idle=0 } pub type State = Hidden;",
    )?;
    for (declarations, name, permits_unused_read) in [
        ("enum State:u8 { Idle=0 }", "State", false),
        ("use wire;", "wire::State", false),
        ("use wire::State;", "State", true),
    ] {
        let loop_body = |result: &str| {
            format!(
                "{declarations}\nfn f()->u8 {{ unroll_for! (_i, v) in u32:0..u32:0 {{ {result} }}(u8:0) }}"
            )
        };
        let valid = loop_body(&format!("let state:{name}={name}::Idle; state as u8"));
        check_module_with_options(&parse_module(&valid)?, &options)?;
        let invalid = loop_body(&format!("{name} {{ value:v }}"));
        assert!(
            check_module_with_options(&parse_module(&invalid)?, &options).is_err(),
            "{invalid}"
        );
        let unused_call = loop_body(&format!("{name}()"));
        check_module_with_options(&parse_module(&unused_call)?, &options)?;
        // Native DSLX resolves a direct use binding in an unelaborated body.
        // A local type name and a module-qualified type still require a member.
        let bare_type = loop_body(name);
        assert_eq!(
            check_module_with_options(&parse_module(&bare_type)?, &options).is_ok(),
            permits_unused_read,
            "{bare_type}"
        );
    }
    Ok(())
}

#[test]
fn named_maps_in_library_blocks_resolve_later_callback_imports() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "math.bx",
        "pub fn bump(x: u8) -> u8 { x + u8:1 }",
    )?;
    write_module(
        dir.path(),
        "stage.bx",
        r#"
#[allow(combinational_block)]
pub block apply(clk, x: u8) -> u8 {
    let ys = map({ [x] }, math::bump);
    let zs = map((u8:2..u8:4), math::bump);
    ys[u32:0] + zs[u32:0]
}
use math;
"#,
    )?;
    let source = r#"
use stage;
fn map(x: u8, y: u8) -> u8 { x ^ y }
#[allow(combinational_block)]
block circuit(clk, x: u8) -> u8 { let y = stage::apply(x); y }
"#;
    let package = compile_design(source, &search_paths(&[dir.path()]))?;
    assert_eq!(run(package, 10)?, IrValue::make_ubits(8, 14)?);

    let root_block = r#"
#[allow(combinational_block)]
block circuit(clk, x: u8) -> u8 { map([x], bump)[u32:0] }
use math::bump;
"#;
    let package = compile_design(root_block, &search_paths(&[dir.path()]))?;
    assert_eq!(run(package, 10)?, IrValue::make_ubits(8, 11)?);
    Ok(())
}

#[test]
fn signatures_bind_each_parameter_before_qualifying_its_type() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    for module in ["helper", "clk", "rst"] {
        write_module(
            root.path(),
            &format!("{module}.bx"),
            "pub struct Tag { value: u8 }",
        )?;
    }
    let options = search_paths(&[root.path()]);
    for (module, declaration) in [
        (
            "helper",
            "fn read(helper: u8, x: helper::Tag) -> u8 { x.value }",
        ),
        (
            "helper",
            "fn read(helper: helper::Tag) -> u8 { helper.value }",
        ),
        ("helper", "extern fn read(helper: u8) -> helper::Tag;"),
        (
            "helper",
            "block read(clk, helper: u8, x: helper::Tag) -> u8 { x.value }",
        ),
        (
            "helper",
            "fn read<helper: fn(u8) -> u8>(x: helper::Tag) -> u8 { x.value }",
        ),
        ("clk", "block read(clk, x: clk::Tag) -> u8 { x.value }"),
        ("rst", "extern block read(clk, rst, x: rst::Tag) -> u8;"),
    ] {
        let source = format!("use {module}; {declaration}");
        let error = check_module_with_options(&parse_module(&source)?, &options).unwrap_err();
        assert!(
            error.contains(&format!("'{module}' names a local value here")),
            "{source}\n{error}"
        );
    }
    let source = "use helper::Tag; fn read(Tag: Tag) -> u8 { Tag.value }";
    let error = check_module_with_options(&parse_module(source)?, &options).unwrap_err();
    assert!(error.contains("'Tag' names a local value here"), "{error}");
    write_module(
        root.path(),
        "hidden.bx",
        "struct Tag { value: u8 } pub fn read(Tag: Tag) -> u8 { Tag.value }",
    )?;
    let error = check_module_with_options(&parse_module("use hidden;")?, &options).unwrap_err();
    assert!(error.contains("'Tag' names a local value here"), "{error}");

    // A field named helper leaves the module visible to the next field, and a
    // type parameter remains a type inside a generic block signature.
    let source = r#"
use helper;
struct Payload { helper: u8, tag: helper::Tag }
block identity<T>(clk, data: T) -> T { data }
block circuit(clk, x: u8) -> u8 {
    let p = Payload { helper: x, tag: helper::Tag { value: x } };
    let result = identity(p);
    result.tag.value
}
"#;
    assert_eq!(
        run(compile_design(source, &options)?, 47)?,
        IrValue::make_ubits(8, 47)?
    );
    Ok(())
}

#[test]
fn qualified_extern_calls_and_underscore_prefixed_ports_keep_their_source_bindings()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "device.bx",
        r#"
extern fn chip::invert(x: u8) -> u8;
fn invert(data: u8) -> u8 { let chip = chip::invert(data); chip }
#[allow(combinational_block)]
pub block drive(clk, _data: u8) -> u8 { invert(_data) }
"#,
    )?;
    let source = r#"
use device;
extern fn chip::invert(x: u8) -> u8;
pub block circuit(clk, data: u8) -> (u8, u8) {
    let y = device::drive(data);
    (y, chip::invert(data))
}
"#;
    let linked = Parser::new(
        r#"package test
fn __chip__invert(x: bits[8] id=1) -> bits[8] { ret v: bits[8] = not(x, id=2) }
"#,
    )
    .parse_and_verify_package()?;
    let package = compile_with_options(
        source,
        linked,
        ResetBehavior::default(),
        &search_paths(&[dir.path()]),
    )?;
    assert_eq!(
        run(package, 5)?,
        IrValue::parse_typed("(bits[8]:250, bits[8]:250)")?
    );
    Ok(())
}

#[test]
fn qualified_externs_require_a_visible_qualifier_in_roots_and_libraries()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    for call in [
        "chip::step(x)",
        "map([x], chip::step)[0]",
        "apply<chip::step>(x)",
    ] {
        for expr in [
            call.to_owned(),
            format!("const if false {{ {call} }} else {{ x }}"),
            format!("unroll_for! (_, a) in u8:0..u8:0 {{ {call} }}(x)"),
        ] {
            for param in ["data", "chip"] {
                let source = format!(
                    r#"extern fn chip::step(x: u8) -> u8;
fn apply<F: fn(u8) -> u8>(x: u8) -> u8 {{ F(x) }}
pub fn run({param}: u8, x: u8) -> u8 {{ {expr} }}"#
                );
                write_module(dir.path(), "device.bx", &source)?;
                for root in [source.as_str(), "use device;"] {
                    let result = check_source_with_options(root, &options);
                    if param == "chip" {
                        let error = result.unwrap_err();
                        assert!(
                            error.ends_with("'chip' names a local value here"),
                            "{source}: {error}"
                        );
                    } else {
                        result?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn imported_unroll_resolves_the_iterable_and_seed_before_tuple_binders()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "folds.bx",
        r#"
const pairs = [(u8:2, u8:3), (u8:4, u8:5)];
fn seed(x: u8) -> (u8, u8) { (x, u8:0) }
pub fn folded(x: u8) -> u8 {
    let (sum, last) = unroll_for! ((pairs, item), (seed, _)) in pairs {
        (seed + pairs, item)
    }(seed(x));
    sum + last
}
"#,
    )?;
    let root = r#"
use folds::folded;
#[allow(combinational_block)]
pub block circuit(clk, x: u8) -> u8 { folded(x) }
"#;
    let package = compile_design(root, &search_paths(&[dir.path()]))?;
    assert_eq!(run(package, 7)?, IrValue::make_ubits(8, 18)?);
    Ok(())
}

#[test]
fn imported_unroll_map_resolves_iterables_before_patterns_and_preserves_outer_scope()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "lanes.bx",
        r#"
const pairs = [(u8:2, u8:3), (u8:4, u8:5)];
fn add(x: u8, y: u8) -> u8 { x + y }
#[allow(combinational_block)]
pub block mapped(clk, x: u8) -> u8 {
    let sums = unroll_map! (pairs, item) in pairs {
        let add = add(pairs, x);
        add + item
    };
    add(sums[0], sums[1])
}
"#,
    )?;
    let root = r#"
use lanes::mapped;
pub block circuit(clk, x: u8) -> u8 { let result = mapped(x); result }
"#;
    let package = compile_design(root, &search_paths(&[dir.path()]))?;
    assert_eq!(run(package, 7)?, IrValue::make_ubits(8, 28)?);
    Ok(())
}

#[test]
fn calls_on_local_values_are_checked_when_a_loop_iteration_elaborates() -> Result<(), Box<dyn Error>>
{
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    let library = r#"
#[allow(combinational_block)]
pub block stage(clk, x: u8) -> u8 {
    unroll_for! (i, a) in u8:0..u8:0 { let y = x(a); y }(x)
}
"#;
    // The root has a block named x. A skipped call only needs its local x to
    // be in scope, and an elaborated call cannot instantiate the root block.
    let root = r#"
use device;
#[allow(combinational_block)]
block x(clk, data: u8) -> u8 { !data }
pub block circuit(clk, data: u8) -> u8 { let y = device::stage(data); y }
"#;
    write_module(dir.path(), "device.bx", library)?;
    assert_eq!(
        run(compile_design(root, &options)?, 5)?,
        IrValue::make_ubits(8, 5)?
    );
    write_module(
        dir.path(),
        "device.bx",
        &library.replace("..u8:0", "..u8:1"),
    )?;
    let error = compile_design(root, &options).unwrap_err();
    assert!(error.contains("'x' names a local value here"), "{error}");

    for call in ["i(a)", "i<>(a)"] {
        let loop_binder = library.replace("x(a)", call);
        write_module(dir.path(), "device.bx", &loop_binder)?;
        assert_eq!(
            run(compile_design(root, &options)?, 5)?,
            IrValue::make_ubits(8, 5)?
        );
        write_module(
            dir.path(),
            "device.bx",
            &loop_binder.replace("..u8:0", "..u8:1"),
        )?;
        assert_eq!(
            compile_design(root, &options).unwrap_err(),
            "block 'device::stage': result: unroll_for! iteration 0, let 'y': 'i' names a loop-local value"
        );
    }

    // A name absent from the library is still invalid in a skipped loop,
    // even if the root declares that name.
    write_module(
        dir.path(),
        "device.bx",
        &library
            .replace("clk, x:", "clk, v:")
            .replace("}(x)", "}(v)"),
    )?;
    let error = compile_design(root, &options).unwrap_err();
    assert!(
        error.contains("unknown name 'x' in BX module 'device'"),
        "{error}"
    );
    Ok(())
}

/// Vary elaboration without changing the scope of the call or its operands.
fn local_callee_stage(call: &str, trips: u32) -> String {
    format!(
        r#"pub block stage(clk, x: u8) -> u8 {{
    let f = x;
    unroll_for! (_, a) in u8:0..u8:{trips} {{ let y = {call}; y }}(x)
}}"#
    )
}

#[test]
fn a_hidden_import_cannot_turn_a_call_into_a_struct_initializer() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    for item in [
        "pub struct F<T> { value: T }",
        "pub fn F<T>(x: T) -> T { x }",
    ] {
        write_module(dir.path(), "library.bx", item)?;
        let source = "use library; fn run(library: u8, x: u8) -> u8 { library::F::<u8>(x) }";
        assert_eq!(
            check_source_with_options(source, &options).unwrap_err(),
            "'library' names a local value here",
        );
        // Only the head of a path must resolve in a discarded annotation.
        let discarded = source.replace("library::F::<u8>(x)", "u8:(uN[library::F::<u8>(x)]:1)");
        check_source_with_options(&discarded, &options)?;
    }
    Ok(())
}

#[test]
fn local_callee_resolution_ignores_hidden_signatures() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    let function = "pub fn f(x: u8, y: u8) -> u8 { x + y }";
    write_module(dir.path(), "native.x", function)?;
    write_module(dir.path(), "helpers.bx", function)?;
    for declaration in [
        "",
        "use native::f;",
        "use helpers::f;",
        function,
        "fn f<F: fn(u8) -> u8>(x: u8) -> u8 { F(x) }",
        "block f<N: u32, M: u32>(clk, x: u8) -> u8 { x }",
    ] {
        // Neither a hidden arity nor a callback formal should affect how
        // the skipped loop resolves the call or its operands.
        for call in ["f(a)", "f<>(a)", "f::<>(a)", "f<1>(a)", "f<a>(a)"] {
            for trips in [0, 1] {
                let library = format!("{declaration}\n{}", local_callee_stage(call, trips));
                write_module(dir.path(), "device.bx", &library)?;
                for (source, stage) in [
                    (library.as_str(), "stage"),
                    ("use device;", "device::stage"),
                ] {
                    let expected = match (trips, call) {
                        (0, "f(a)" | "f<>(a)" | "f::<>(a)") => None,
                        (_, "f<1>(a)" | "f<a>(a)") => {
                            let context = if trips == 0 {
                                ""
                            } else {
                                "unroll_for! iteration 0, let 'y': "
                            };
                            Some(format!(
                                "block '{stage}': result: {context}'f' does not accept parametric arguments"
                            ))
                        }
                        _ => Some(format!(
                            "block '{stage}': result: unroll_for! iteration 0, let 'y': 'f' names a local value here"
                        )),
                    };
                    assert_eq!(
                        check_source_with_options(source, &options).err(),
                        expected,
                        "{stage}: {library}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn skipped_local_callee_calls_still_resolve_operands() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    for call in ["f(missing)", "f<>(missing)", "f::<>(missing)"] {
        let library = format!(
            "fn f<G: fn(u8) -> u8>(x: u8) -> u8 {{ G(x) }}\n{}",
            local_callee_stage(call, 0)
        );
        assert_eq!(
            check_source_with_options(&library, &options).unwrap_err(),
            "block 'stage': result: unknown value 'missing'",
            "{call}"
        );
        write_module(dir.path(), "device.bx", &library)?;
        let error = check_source_with_options("use device;", &options).unwrap_err();
        assert!(
            error.ends_with("unknown name 'missing' in BX module 'device'"),
            "{call}: {error}"
        );
    }
    let library = format!(
        "fn f<T>(x: T) -> T {{ x }}\n{}",
        local_callee_stage("f<u8>(a)", 0)
    );
    write_module(dir.path(), "device.bx", &library)?;
    for (module, stage) in [
        (library.as_str(), "stage"),
        ("use device;", "device::stage"),
    ] {
        assert_eq!(
            check_source_with_options(module, &options).unwrap_err(),
            format!("block '{stage}': result: 'f' does not accept parametric arguments")
        );
    }
    Ok(())
}

#[test]
fn block_values_shadow_callees_in_roots_and_libraries() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    for declaration in [
        "extern fn chip(x: u8) -> u8;",
        "extern block chip(clk, x: u8) -> u8;",
        "block chip(clk, x: u8) -> u8 { x }",
    ] {
        for (input, body, failure) in [
            // The new name becomes visible only after its initializer.
            ("data", "let chip = chip(data); chip", None),
            // Leaving the guard restores the module binding.
            (
                "data",
                "reg r: u8; if true { let chip = data; r := chip; } let y = chip(r); y",
                None,
            ),
            (
                "data",
                "let chip = chip(data); let y = chip(data); y",
                Some("y"),
            ),
            ("chip", "let y = chip(chip); y", Some("y")),
            ("chip", "let y = chip<>(chip); y", Some("y")),
            (
                "data",
                "let chip = data; let chip = chip(chip); chip",
                Some("chip"),
            ),
            (
                "data",
                "let (chip, _) = (data, data); let y = chip(data); y",
                Some("y"),
            ),
            (
                "data",
                "reg chip: u8; chip := data; let y = chip(data); y",
                Some("y"),
            ),
            (
                "data",
                "let chip: u8; chip = data; let y = chip(data); y",
                Some("y"),
            ),
        ] {
            let library =
                format!("{declaration}\npub block stage(clk, {input}: u8) -> u8 {{ {body} }}");
            write_module(dir.path(), "device.bx", &library)?;
            for (source, stage) in [
                (library.as_str(), "stage"),
                ("use device;", "device::stage"),
            ] {
                let result = check_source_with_options(source, &options);
                if let Some(binding) = failure {
                    assert_eq!(
                        result.unwrap_err(),
                        format!(
                            "block '{stage}': let '{binding}': 'chip' names a local value here"
                        ),
                        "{library}"
                    );
                } else {
                    result?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn shadowed_externs_do_not_constrain_inferred_widths() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    // Borrowing chip's signature would report conflicting widths for n
    // before the checker can diagnose the invalid call.
    for (input, statement, context) in [
        ("chip", "let y = chip(n);", "let 'y'"),
        (
            "data",
            "reg chip: u8 = chip(n); chip := data;",
            "reset of register 'chip'",
        ),
    ] {
        let library = format!(
            r#"extern fn chip(x: u8) -> u8;
fn word(x: u16) -> u16 {{ x }}
pub block stage(clk, {input}: u8) -> u16 {{ let n = 1; {statement} word(n) }}"#
        );
        write_module(dir.path(), "device.bx", &library)?;
        for (source, stage) in [
            (library.as_str(), "stage"),
            ("use device;", "device::stage"),
        ] {
            let error = check_source_with_options(source, &options).unwrap_err();
            assert_eq!(
                error,
                format!("block '{stage}': {context}: 'chip' names a local value here")
            );
        }
    }
    Ok(())
}

#[test]
fn call_syntax_does_not_bypass_a_formal_for_a_hidden_template() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    for hidden in [
        "",
        "fn F<N: u32>(x: u8) -> u8 { x }",
        "fn F<G: fn(u8) -> u8>(x: u8) -> u8 { G(x) }",
        "block F<N: u32>(clk, x: u8) -> u8 { x }",
    ] {
        for call in [
            "F(x)",
            "F<>(x)",
            "F<1>(x)",
            "unroll_for! (_, a) in u8:0..u8:0 { F<1>(a) }(x)",
        ] {
            let source = format!(
                r#"{hidden}
fn apply<F: fn(u8) -> u8>(x: u8) -> u8 {{ {call} }}
fn inc(x: u8) -> u8 {{ x + u8:1 }}
pub block sample(clk, x: u8) -> u8 {{ apply<inc>(x) }}"#
            );
            write_module(dir.path(), "device.bx", &source)?;
            for (module, function) in [(source.as_str(), "apply"), ("use device;", "device::apply")]
            {
                let error = call.contains("<1>").then(|| {
                    format!("fn '{function}': result: 'F' does not accept parametric arguments")
                });
                assert_eq!(
                    check_source_with_options(module, &options).err(),
                    error,
                    "{source}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn a_named_input_hides_a_map_callback_in_linked_functions() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    for params in ["(_step: u8)", "<_step: u32>()", "<N: u32>(_step: u8)"] {
        let source = format!(
            r#"
fn _step<N: u32>(x: u8) -> u8 {{ x }}
pub fn run{params} -> u8 {{ map([u8:0], _step<1>)[0] }}"#
        );
        write_module(dir.path(), "device.bx", &source)?;
        for root in [source.as_str(), "use device;"] {
            let error = check_source_with_options(root, &options).unwrap_err();
            assert!(
                error.ends_with("'_step' names a local value here"),
                "{error}"
            );
        }
    }
    Ok(())
}

#[test]
fn discarded_function_inputs_keep_their_positions_and_types_when_linked()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "device.bx",
        "pub fn _keep<N: u32>(_: uN[N], _x: u8, _: uN[N]) -> u8 { _x }",
    )?;
    let options = search_paths(&[dir.path()]);
    // Only the discarded inputs determine N, and both must agree.
    let source = r#"use device;
#[allow(combinational_block)]
block sample(clk, x: u8) -> u8 { device::_keep(u4:1, x, u4:2) }"#;
    assert_eq!(
        run(compile_design(source, &options)?, 47)?,
        IrValue::make_ubits(8, 47)?
    );
    assert!(check_source_with_options(&source.replace("u4:2", "u5:2"), &options).is_err());
    Ok(())
}

#[test]
fn linked_call_heads_keep_their_declaration_scope() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    for (library, body) in [
        (
            r#"fn _id(x: u8) -> u8 { x }
pub block lane(clk, x: u8) -> u8 {
    unroll_for! (_, a) in u8:0..u8:0 { _id<>(_id(a)) }(x)
}"#,
            "let y = device::lane(x); y",
        ),
        (
            r#"fn _op(x: u8, y: u8) -> u8 { x + y }
pub block lane<_op: fn(u8) -> u8>(clk, x: u8) -> u8 { _op(x) }"#,
            "let y = device::lane<id>(x); y",
        ),
        (
            r#"pub fn run<f: u32, T: type = uN[const if true { u32:8 } else { f<>(u32:8) }]>(x: u8) -> u8 { x }"#,
            "device::run<1>(x)",
        ),
        (
            r#"pub block lane(clk, x: uN[rev(u32:0) + u32:8]) -> u8 { x }
fn rev<N: u32>(x: u32) -> u32 { x }"#,
            "let y = device::lane(x); y",
        ),
    ] {
        write_module(dir.path(), "device.bx", library)?;
        let caller =
            format!("fn id(x: u8) -> u8 {{ x }} block sample(clk, x: u8) -> u8 {{ {body} }}");
        check_source_with_options(
            &format!("{library}\n{}", caller.replace("device::", "")),
            &options,
        )?;
        check_source_with_options(&format!("use device; {caller}"), &options)?;
    }
    Ok(())
}

#[test]
fn linked_declaration_types_see_only_earlier_callees() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    for declaration in [
        "struct Envelope { tag: Tag<{rev(u32:0)}> }",
        "extern fn read(p: Tag<{rev(u32:0)}>) -> u8;",
        "extern block pipe(clk, p: Tag<{rev(u32:0)}>) -> u8;",
    ] {
        let library = format!(
            r#"struct Tag<N: u32> {{ data: u8 }}
{declaration}
fn rev(x: u32) -> u32 {{ u32:7 }}
pub block lane(clk, x: u8) -> u8 {{ x }}"#
        );
        write_module(dir.path(), "device.bx", &library)?;
        check_source_with_options(&library, &options)?;
        check_source_with_options(
            "use device; block sample(clk, x: u8) -> u8 { let y = device::lane(x); y }",
            &options,
        )?;
    }
    Ok(())
}

#[test]
fn explicit_builtin_call_ignores_a_later_native_type() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    write_module(dir.path(), "defs.x", "pub type rev = u8;")?;
    for import in ["", "use defs::rev;"] {
        let library = format!("pub block lane(clk, x: u8) -> u8 {{ rev<1>(x) }} {import}");
        write_module(dir.path(), "device.bx", &library)?;
        let root = "use device; block sample(clk, x: u8) -> u8 { let y = device::lane(x); y }";
        for (source, block) in [(library.as_str(), "lane"), (root, "device::lane")] {
            assert_eq!(
                check_source_with_options(source, &options).unwrap_err(),
                format!("block '{block}': result: 'rev' does not accept parametric arguments")
            );
        }
    }
    Ok(())
}

#[test]
fn later_native_type_does_not_hide_a_library_builtin() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    write_module(
        dir.path(),
        "defs.x",
        "pub type array_rev = u8; pub type zero! = u8; pub type map = u8;",
    )?;
    for (result, body, expected) in [
        ("u8", "let a = array_rev([1, 2]); a[0] + x", "bits[8]:3"),
        ("u8[2]", "array_rev([1, 2])", "[bits[8]:2, bits[8]:1]"),
        ("u8", "let z = zero!(); z + x", "bits[8]:1"),
        ("bool", "zero!() == x", "bits[1]:0"),
        ("u8", "let n = 1; map([n], inc)[0] + x", "bits[8]:3"),
        ("u8", "let n = 1; map<>([n], inc)[0] + x", "bits[8]:3"),
    ] {
        let library = format!(
            r#"
fn inc(x: u8) -> u8 {{ x + u8:1 }}
#[allow(combinational_block)]
pub block stage(clk, x: u8) -> {result} {{ {body} }}
use defs::{{array_rev, zero!, map}};
"#
        );
        write_module(dir.path(), "device.bx", &library)?;
        let root = format!(
            "use device; pub block sample(clk, x: u8) -> {result} {{ let y = device::stage(x); y }}"
        );
        assert_eq!(
            run(compile_design(&root, &options)?, 1)?,
            IrValue::parse_typed(expected)?,
            "{body}"
        );
    }
    Ok(())
}

#[test]
fn type_formals_hide_blocks_before_call_validation() -> Result<(), String> {
    for call in ["child(x)", "child<>(x)", "child<1>(x)"] {
        let source = format!(
            r#"block child(clk, x: u8) -> u8 {{ x }}
block stage<child>(clk, x: child) -> child {{ {call} }}
block top(clk, x: u8) -> u8 {{ let y = stage(x); y }}"#
        );
        assert_eq!(
            check_source_with_options(&source, &ImportOptions::default()).unwrap_err(),
            "block 'stage' (stage__0): result: 'child' names a type parameter here",
        );
    }
    Ok(())
}

#[test]
fn rebinding_a_block_formal_keeps_module_callees_hidden() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let options = search_paths(&[dir.path()]);
    for (formal, ty, call) in [
        ("child: fn(u8) -> u8", "u8", "stage<id>(x)"),
        ("child", "child", "stage(x)"),
    ] {
        let caller = format!(
            "fn id(x: u8) -> u8 {{ x }} block circuit(clk, x: u8) -> u8 {{ let y = {call}; y }}"
        );
        for body in ["let y = child(x); y", "child::op(x)"] {
            let declarations = format!(
                r#"
extern fn child::op(x: u8) -> u8;
block child(clk, x: u8) -> u8 {{ reg q: u8; q := x; q }}
pub block stage<{formal}>(clk, x: {ty}) -> {ty} {{ let child = x; {body} }}
"#
            );
            write_module(dir.path(), "device.bx", &declarations)?;
            for (source, name) in [
                (declarations.as_str(), "stage"),
                ("use device::stage;", "device::stage"),
            ] {
                let error = check_source_with_options(&format!("{source}\n{caller}"), &options)
                    .unwrap_err();
                let reason = "'child' names a local value here";
                if body == "child::op(x)" {
                    // A hidden qualifier can already be diagnosed when linking.
                    assert!(error.ends_with(reason), "{error}");
                } else {
                    assert_eq!(
                        error,
                        format!("block '{name}' ({name}__0): let 'y': {reason}")
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn a_scoped_callee_keeps_its_binding_when_prepared_for_a_loop() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(dir.path(), "unused.bx", "")?;
    let options = search_paths(&[dir.path()]);
    let source = r#"
fn ident(x: u8) -> u8 { x }
#[allow(combinational_block)]
block circuit(clk, x: u8) -> u8 {
    ident({ let w = x; unroll_for! (i, a) in u8:0..u8:0 { let y = w(a); y }(x) })
}
"#;
    for uses in ["", "use unused;"] {
        let source = format!("{uses}\n{source}");
        assert_eq!(
            run(compile_design(&source, &options)?, 9)?,
            IrValue::make_ubits(8, 9)?
        );
        let error = compile_design(&source.replace("..u8:0", "..u8:1"), &options).unwrap_err();
        assert!(error.contains("'w' names a local value"), "{error}");
    }
    Ok(())
}

#[test]
fn import_qualification_bounds_guard_nesting_independently_of_expression_height()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(dir.path(), "unused.bx", "")?;
    let options = search_paths(&[dir.path()]);
    let sum = ["x"; 63].join("+");
    for guards in [3, 55] {
        let source = format!(
            "block circuit(clk, x: u8) -> u8 {{ reg r: u8; {} r := {sum}; {} r }}",
            "if true { ".repeat(guards),
            "} ".repeat(guards),
        );
        let standalone = compile_design(&source, &options)?;
        let imported = compile_design(&format!("use unused; {source}"), &options)?;
        assert_eq!(imported.to_string(), standalone.to_string());
    }

    let mut module = parse_module("use unused; block circuit(clk) -> () { () }")?;
    let statements = &mut module.blocks[0].statements;
    for _ in 0..128 {
        let body = std::mem::take(statements);
        statements.push(Stmt::If {
            condition: Expr::Bool(true),
            body,
        });
    }
    let error = check_module_with_options(&module, &options).unwrap_err();
    assert_eq!(error, "BX import guard exceeds 64 levels");
    Ok(())
}

#[test]
fn nested_bx_record_preserves_imported_type_arguments_for_factories_and_defaults()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "wire.x",
        "struct Cell { word: u4 } pub type Packet = (Cell[3], bool);",
    )?;
    let source = r#"
use wire;
WARM_ALIAS
struct Envelope<P: type> { payload: P }
struct Batch<P: type, N: u32> { payload: P[N] }
fn cleared<T>() -> T { zero!() }
fn id<T>(x:T) -> T { x }
fn keep<T, N:u32={bit_count<T>()}>(x:uN[N]) -> uN[N] { x }
fn sample() -> u32 {
    let packet = cleared();
    let n = 1;
    let observed = (!n) as u32;
    let _ = keep<Batch<Envelope<PACKET>, 2>>(n);
    let _ = id<Batch<Envelope<PACKET>, 2>>(packet);
    observed
}
#[allow(combinational_block)]
pub block circuit(x:u8) -> u32 { sample() + (x as u32) }
"#;
    let options = search_paths(&[dir.path()]);
    for (alias, ty) in [("", "wire::Packet"), ("type Warm = wire::Packet;", "Warm")] {
        let program = source.replace("WARM_ALIAS", alias).replace("PACKET", ty);
        let package = compile_design(&program, &options)?;
        assert_eq!(run(package, 0)?, IrValue::make_ubits(32, (1 << 26) - 2)?);
    }
    Ok(())
}

#[test]
fn value_default_uses_a_new_bx_record_and_a_cold_import_together() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "wire.x",
        "struct Cell { word: u4 } pub type Packet = (Cell[3], bool);",
    )?;
    let source = r#"
use wire;
struct Envelope<T> { payload: T }
fn keep<T, U, N:u32={bit_count<T>() + bit_count<U>()}>(x:uN[N]) -> uN[N] { x }
fn sample() -> u32 {
    let n = 1;
    let _ = keep<TYPES>(n);
    (!n) as u32
}
#[allow(combinational_block)]
pub block circuit(x:u8) -> u32 { sample() + (x as u32) }
"#;
    let options = search_paths(&[dir.path()]);
    for types in ["Envelope<u4>, wire::Packet", "wire::Packet, Envelope<u4>"] {
        let package = compile_design(&source.replace("TYPES", types), &options)?;
        assert_eq!(run(package, 0)?, IrValue::make_ubits(32, (1 << 17) - 2)?);
    }
    Ok(())
}
