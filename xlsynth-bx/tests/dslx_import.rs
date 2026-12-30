// SPDX-License-Identifier: Apache-2.0

mod support;

use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fs, io,
    path::Path,
};
use support::search_paths;

use tempfile::tempdir;
use xlsynth::dslx::{ImportData, parse_and_typecheck};
use xlsynth_bx::ast::Type;
use xlsynth_bx::{
    CompilationSession, ImportOptions, ResetBehavior, check_module_with_options,
    check_source_with_options, compile_with_options, empty_package, lower_module, parse_module,
};
use xlsynth_pir::IrValue;
use xlsynth_pir::block2fn::combinational_block_to_fn;
use xlsynth_pir::ir::{Package, Type as IrType};
use xlsynth_pir::ir_eval::eval_fn_in_package_value;
use xlsynth_pir::ir_parser::Parser;

/// Writes a DSLX module under one of the test's import roots.
fn write_module(root: &Path, relative_path: &str, source: &str) -> io::Result<()> {
    let path = root.join(relative_path);
    fs::create_dir_all(path.parent().unwrap())?;
    fs::write(path, source)
}

/// Native declarations linked by the entry point of a BX or DSLX package.
fn imported_names(package: &Package, entry: &str) -> BTreeSet<String> {
    package
        .members
        .iter()
        .map(|m| &m.graph().name)
        .filter(|name| name.as_str() != entry)
        .cloned()
        .collect()
}

/// Evaluates the entire block, including its linked calls, for one u8 input.
fn run_block(package: &Package, x: u8) -> Result<IrValue, Box<dyn Error>> {
    let block = package.get_top_block().ok_or("expected a top block")?;
    let function = combinational_block_to_fn(block)?;
    let input = IrValue::make_ubits(8, u64::from(x))?;
    Ok(eval_fn_in_package_value(package, &function, &[input]))
}

#[test]
fn imported_function_formal_constrains_every_use_of_a_local_literal() -> Result<(), Box<dyn Error>>
{
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "native.x",
        r#"
pub fn take_byte(x: u8) -> u8 { x }
pub fn take_word(x: u16) -> u16 { x }
pub fn width<N: u32>(x: uN[N]) -> u32 { N }
pub fn value<K: u16>() -> u16 { K }
"#,
    )?;
    let bx = r#"
use native;
fn observed(x: u8) -> (u8, u32, u32, u32, u32, u16) {
    let tiny = 1;
    let isolated = 3;
    let early = (!tiny) as u32;
    let k = 1;
    let prior = (!k) as u32;
    (native::take_byte(tiny) ^ x, early, native::width(tiny), native::width(isolated), prior, native::value<k>())
}
#[allow(combinational_block)]
pub block sample(x: u8) -> (u8, u32, u32, u32, u32, u16) { observed(x) }
"#;
    let options = search_paths(&[dir.path()]);
    let package = compile_with_options(
        bx,
        empty_package("design"),
        ResetBehavior::default(),
        &options,
    )?;
    assert_eq!(
        run_block(&package, 0)?,
        IrValue::parse_typed(
            "(bits[8]:1, bits[32]:254, bits[32]:8, bits[32]:2, bits[32]:65534, bits[16]:1)"
        )?
    );
    let conflicting = bx.replace("(!tiny) as u32", "native::take_word(tiny) as u32");
    let error = check_source_with_options(&conflicting, &options).unwrap_err();
    assert_eq!(
        error,
        "fn 'observed': conflicting widths for inferred binding 'tiny': 16 and 8"
    );
    Ok(())
}

#[test]
fn imported_type_arguments_select_the_same_helpers_in_functions_constants_and_maps()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "native.x",
        r#"#![feature(generics)]
pub fn width<T:type>() -> u32 { bit_count<T>() }
pub fn id<T:type = u8>(x:T) -> T { x }
pub fn configured<T:type, X:T>() -> T { X }
pub struct Header { data: u8 }
"#,
    )?;
    write_module(
        dir.path(),
        "library.bx",
        r#"use native;
pub fn identity<T>(x:T) -> T { native::id<T>(x) }"#,
    )?;
    let source = r#"
use native;
use native::width;
use library;
type Word = u13;
const DEFAULT = native::configured<Word, 7>();
type Header = native::Header;
const HEADERS = map([Header { data: u8:3 }, Header { data: u8:5 }], native::id<Header>);
const_assert!(HEADERS[u32:1].data == u8:5);
fn sample(x: u8) -> (u32, u32, u13, u8[2], u13) {
    type Lane = u8;
    let n = 1;
    let before = (!n) as u32;
    let _ = native::id<Word>(n);
    (width<Lane>(), before, library::identity<Word>(DEFAULT), map([x, x], native::id<Lane>), native::id<Word>(1))
}
#[allow(combinational_block)] block circuit(x:u8) -> (u32, u32, u13, u8[2], u13) { sample(x) }
"#;
    let options = search_paths(&[dir.path()]);
    let package = compile_with_options(
        source,
        empty_package("test"),
        ResetBehavior::default(),
        &options,
    )?;
    assert_eq!(
        run_block(&package, 9)?,
        IrValue::parse_typed(
            "(bits[32]:8, bits[32]:8190, bits[13]:7, [bits[8]:9, bits[8]:9], bits[13]:1)"
        )?
    );
    Ok(())
}

#[test]
fn omitted_native_parametric_defaults_constrain_earlier_literal_uses() -> Result<(), Box<dyn Error>>
{
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "native.x",
        r#"#![feature(generics)]
const WIDTH = u32:8;
pub fn fixed<T:type, N:u32={WIDTH}>(x:uN[N]) -> u32 { x as u32 }
pub fn dependent<T:type, U:type=T>(x:U) -> U { x }
pub fn chain<T:type, U:type=T, N:u32={bit_count<U>()}, M:u32={N+u32:1}>
    (x:uN[M]) -> uN[M] { x }
"#,
    )?;
    let source = r#"
use native;
const WIDTH = u32:16;
fn observed(x: u8) -> (u32, u32, u32, u32, u32) {
    let fixed = 1;
    let a = (!fixed) as u32;
    let _ = native::fixed<u16>(fixed);
    let dependent = 1;
    let b = (!dependent) as u32;
    let _ = native::dependent<u8>(dependent);
    let over = 1;
    let c = (!over) as u32;
    let _ = native::fixed<u16, u32:5>(over);
    let chain = 1;
    let d = (!chain) as u32;
    let _ = native::chain<u12>(chain);
    let midway = 1;
    let e = (!midway) as u32;
    let _ = native::chain<u12, u7>(midway);
    (a, b, c, d, e)
}
#[allow(combinational_block)]
block circuit(x:u8) -> (u32, u32, u32, u32, u32) { observed(x) }
"#;
    let expected = IrValue::parse_typed(
        "(bits[32]:254, bits[32]:254, bits[32]:30, bits[32]:8190, bits[32]:254)",
    )?;
    let options = search_paths(&[dir.path()]);
    let package = compile_with_options(
        source,
        empty_package("design"),
        ResetBehavior::default(),
        &options,
    )?;
    assert_eq!(run_block(&package, 0)?, expected);
    Ok(())
}

#[test]
fn imported_type_prefix_constrains_operands_with_an_aliased_enum_argument()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "native.x",
        r#"#![feature(generics)]
pub enum Mode: u2 { OFF = 0, ON = 1 }
pub fn id<T:type, M:Mode>(x:T) -> T { x }
pub fn first<M:Mode, T:type>(xs:T[1]) -> T { xs[u32:0] }
"#,
    )?;
    let source = r#"use native;
fn sample(x: u8) -> (u32, u32, u32, u8, u8, u8[2]) {
    const MODE = native::Mode::ON;
    let direct = 1;
    let aliased = 1;
    let mapped = 1;
    let before = ((!direct) as u32, (!aliased) as u32, (!mapped) as u32);
    let a = native::id<u8, native::Mode::ON>(direct);
    let b = native::id<u8, MODE>(aliased);
    let c = map([[mapped], [mapped]], native::first<MODE, u8>);
    (before.0, before.1, before.2, a ^ x, b ^ x, c)
}
#[allow(combinational_block)]
block circuit(x: u8) -> (u32, u32, u32, u8, u8, u8[2]) { sample(x) }
"#;
    let package = compile_with_options(
        source,
        empty_package("design"),
        ResetBehavior::default(),
        &search_paths(&[dir.path()]),
    )?;
    assert_eq!(
        run_block(&package, 8)?,
        IrValue::parse_typed(
            "(bits[32]:254, bits[32]:254, bits[32]:254, bits[8]:9, bits[8]:9, [bits[8]:1, bits[8]:1])"
        )?
    );
    Ok(())
}

#[test]
fn imported_function_nominal_signature_constrains_earlier_field_uses() -> Result<(), Box<dyn Error>>
{
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "packet.x",
        r#"
pub struct Header<N:u32> { data:uN[N] }
pub enum Mode:u2 { OFF = 0, ON = 1 }
"#,
    )?;
    write_module(
        dir.path(),
        "native.x",
        r#"#![feature(generics)]
import packet;
pub fn read<T:type>(p: packet::Header<13>, m:packet::Mode) -> u32 { (p.data as u32) + (m as u32) }
pub fn make<T:type>() -> packet::Header<5> { zero!<packet::Header<5>>() }
"#,
    )?;
    let source = r#"
use native;
fn zeros<T>() -> T { zero!<T>() }
fn observe(x:u8) -> u32 {
    let p = zeros();
    let before = (!p.data) as u32;
    let m = zeros();
    let observed = native::read<u8>(p, m);
    let q = zeros();
    let other = (!q.data) as u32;
    let _ = if x == u8:0 { q } else { native::make<u8>() };
    before + other + observed + (x as u32)
}
#[allow(combinational_block)] block circuit(x:u8) -> u32 { observe(x) }
"#;
    let package = compile_with_options(
        source,
        empty_package("design"),
        ResetBehavior::default(),
        &search_paths(&[dir.path()]),
    )?;
    assert_eq!(run_block(&package, 1)?, IrValue::make_ubits(32, 8223)?);
    Ok(())
}

#[test]
fn native_annotation_field_labels_and_locals_do_not_capture_inferred_formals()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "wire.x",
        r#"#![feature(generics)]
struct Count { N: u32 }
pub struct Packet { data: u13 }
pub fn label<T:type, N:u32>(p:T[Count { N:u32:1 }.N], w:uN[N]) -> u32 {
    (p[u32:0].data as u32) + (w as u32)
}
pub fn from_data<T:type>(lanes:u8[13], pair:(T,uN[array_size(lanes)])) -> u32 { pair.1 as u32 }
pub fn local<T:type, N:u32>(w:uN[N], p:Packet[if true { let w = u32:1; w } else { u32:1 }]) -> u32 {
    (p[u32:0].data as u32) + (w as u32)
}
"#,
    )?;
    let source = r#"
use wire;
fn zeros<T>() -> T { zero!<T>() }
fn observe(w:u8) -> u32 {
    let a = zeros();
    let b = zeros();
    let before = ((!a[u32:0].data) as u32) + ((!b[u32:0].data) as u32);
    let n = 1;
    let mask = (!n) as u32;
    let _ = wire::from_data<wire::Packet>(u8[13]:[w, ...], (b[u32:0], n));
    mask + before + wire::label<wire::Packet>(a,w) + wire::local<u8>(w,b)
}
#[allow(combinational_block)] block circuit(w:u8) -> u32 { observe(w) }
"#;
    let package = compile_with_options(
        source,
        empty_package("design"),
        ResetBehavior::default(),
        &search_paths(&[dir.path()]),
    )?;
    assert_eq!(run_block(&package, 3)?, IrValue::make_ubits(32, 24578)?);
    Ok(())
}

#[test]
fn imported_type_call_uses_concrete_siblings_to_constrain_earlier_integer_uses()
-> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    write_module(
        dir.path(),
        "native.x",
        r#"#![feature(generics)]
pub enum Mode:u2 { OFF=0, ON=1 }
pub fn same<T:type,N:u32>(a:uN[N], b:uN[N])->uN[N] { a+b }
pub fn separate<T:type,E:Mode,N:u32,M:u32>(a:uN[N], b:uN[N], c:uN[M])->uN[N] { a+b }
pub fn next<T:type,N:u32,M:u32={N+u32:1}>(a:uN[N], b:uN[M])->uN[M] { b }
pub fn partial<T:type,N:u32,M:u32,K:u32>(a:uN[N], b:uN[N], c:uN[M], d:uN[K], sum:uN[M+K])->uN[N] { a+b }
pub fn pair<T:type,N:u32,M:u32,K:u32>(a:uN[N], b:uN[N], c:uN[M], d:uN[K], sum:uN[M+K])->(uN[N],uN[M]) { (a+b,c) }
pub fn shared<T:type,N:u32,M:u32,K:u32>(a:(T,uN[N]), b:uN[N], c:uN[M], d:uN[K], sum:(T,uN[M+K]))->uN[N] { a.1+b }
pub fn overlap<T:type,N:u32,M:u32,K:u32>(a:uN[N], b:uN[N], c:uN[M], d:uN[K], sum:uN[N+M+K])->uN[N] { a+b }
pub fn structured<T:type,N:u32,L:u32,M:u32,K:u32>(a:(uN[N],uN[L]), b:uN[N], c:uN[M], d:uN[K], sum:uN[N+M+K])->uN[N] { a.0+b }
"#,
    )?;
    let source = r#"
use native;
const MODE=native::Mode::ON;
fn observe()->(u32,u32,u32,u32) {
    let a=1; let first=(!a) as u32; let _=native::same<u16>(a, u8:4);
    let b=1; let second=(!b) as u32; let _=native::next<u16>(u7:3, b);
    let c=1; let later=3; let third=(!c) as u32;
    let _=native::next<u16>(later, c);
    let _:u5=later;
    let d=1; let unrelated=1; let fourth=(!d) as u32;
    let _=native::separate<u16,MODE>(u8:4,d,unrelated);
    (first, second, third, fourth)
}
const_assert!(observe() == (u32:254,u32:254,u32:62,u32:254));
"#;
    let options = search_paths(&[dir.path()]);
    check_source_with_options(source, &options)?;
    for call in [
        "native::partial<u16>(u8:1, x, y, z, u2:3)",
        "native::pair<u16>(u8:1, x, y, z, u2:3)",
        "native::shared<u16>((u16:1,u8:1), x, y, z, (u16:0,u2:3))",
        "native::overlap<u16>(u8:1, x, y, z, u10:3)",
        "native::structured<u16>((u8:1,u3:1), x, y, z, u10:3)",
    ] {
        let source = format!(
            r#"use native;
fn sample() -> u32 {{
    let x=1; let y=1; let z=1;
    let before=(!x) as u32;
    let _={call};
    before
}}
const_assert!(sample() == u32:254);"#
        );
        check_source_with_options(&source, &options).map_err(|e| format!("{call}: {e}"))?;
    }
    Ok(())
}

/// Compare rejection at the public BX compiler and native DSLX typechecker.
fn assert_import_rejected(module: &str, body: &str, result: &str, options: &ImportOptions) {
    let bx = format!(
        "use {module}; #[allow(combinational_block)] block b(clk,x:u8)->{result} {{ {body} }}"
    );
    let native = format!("import {module}; fn sample(x:u8)->{result} {{ {body} }}");
    assert!(
        compile_with_options(
            &bx,
            empty_package("test"),
            ResetBehavior::default(),
            options
        )
        .is_err(),
        "{bx}"
    );
    assert!(
        parse_and_typecheck(
            &native,
            "sample.x",
            "sample",
            &mut ImportData::new(None, &options.additional_search_paths)
        )
        .is_err(),
        "{native}"
    );
}

#[test]
fn imported_from_bits_uses_the_specialized_dslx_layout() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "wire.x",
        r#"
pub enum Flag : u1 { OFF = 0, ON = 1 }
#[derive(ToBits, FromBits)]
pub struct Word<N: u32> { value: uN[N] }
#[derive(FromBits)]
pub struct Header { flag: Flag, words: Word<3>[2] }
pub type Alias = Header;
"#,
    )?;
    let options = search_paths(&[root.path()]);
    check_source_with_options(
        r#"
use wire;
use wire::Header;
#[derive(ToBits, FromBits)]
struct Foo<N: u32> { flag: wire::Flag, words: wire::Word<N>[2] }
const F = Foo<3>::from_bits(u7:0b1_010_110);
const_assert!(F.flag == wire::Flag::ON);
const_assert!(F.words[0].value == 2 && F.words[1].value == 6);
const_assert!(Foo<4>::from_bits(u9:0x182).to_bits() == u9:0x182);
const H: Header = wire::Alias::from_bits(F.to_bits());
const_assert!(H.words == F.words && H.flag == F.flag);
const_assert!(wire::Word<3>::from_bits(u3:6) == H.words[1]);
"#,
        &options,
    )?;
    Ok(())
}

#[test]
fn imported_from_bits_does_not_replace_handwritten_or_shadowed_decoders()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    let options = search_paths(&[root.path()]);
    for (traits, extra) in [
        ("FromBits", "trait FromBits {}"),
        (
            "FromBits",
            "impl S { fn from_bits(x: u8) -> Self { S { a: !x } } }",
        ),
        ("Unknown, FromBits", ""),
        (
            "ToBits, FromBits",
            "trait ToBits { fn from_bits(x: u8) -> Self; }",
        ),
        (
            "FromBits, ToBits",
            "impl S { fn to_bits(self) -> u8 { !self.a } }",
        ),
    ] {
        let native =
            format!("#![feature(traits)]\n#[derive({traits})] pub struct S {{ a: u8 }}\n{extra}");
        write_module(root.path(), "records.x", &native)?;
        check_source_with_options("use records; fn get(s: records::S) -> u8 { s.a }", &options)?;
        let error = check_source_with_options(
            "use records; fn unpack(x: u8) -> records::S { records::S::from_bits(x) }",
            &options,
        )
        .unwrap_err();
        assert!(
            error.contains("does not derive FromBits"),
            "{native}\n{error}"
        );
    }
    Ok(())
}

#[test]
fn imported_to_bits_uses_native_trait_resolution() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    let options = search_paths(&[root.path()]);
    write_module(
        root.path(),
        "traits.x",
        "#![feature(traits)]\npub trait ToBits {}",
    )?;
    for (declarations, traits, impl_or_trait, eligible) in [
        ("", "Marker, ToBits", "trait Marker {}", true),
        ("trait Marker {}", "ToBits, Marker", "", true),
        ("", "ToBits", "trait ToBits {}", false),
        (
            "trait ToBits { fn to_bits(self) -> u8; }",
            "ToBits",
            "",
            true,
        ),
        (
            "trait ToBits { fn to_bits(self) -> u16; }",
            "ToBits",
            "",
            false,
        ),
        (
            "#![feature(use_syntax)]\nuse traits::ToBits;",
            "ToBits",
            "",
            true,
        ),
        ("import traits as ToBits;", "ToBits", "", true),
        ("", "Unknown, ToBits", "", false),
        ("", "Spawn, ToBits", "", false),
        ("", "ToBits", "impl S { const to_bits = u8:42; }", false),
        ("", "ToBits", "impl S { type to_bits = u8; }", false),
        (
            "",
            "ToBits",
            "impl S { fn read(self) -> u8 { type to_bits = u8; self.a as to_bits } }",
            true,
        ),
    ] {
        let source = format!(
            "#![feature(traits)]\n{declarations}\n#[derive({traits})] pub struct S {{ a: u8 }}\n{impl_or_trait}"
        );
        write_module(root.path(), "records.x", &source)?;
        // DSLX resolves a derive on first use. Merely importing its layout
        // must work even for a struct whose trait list cannot supply a method.
        check_source_with_options("use records; fn get(s: records::S) -> u8 { s.a }", &options)?;
        let native = parse_and_typecheck(
            "import records; fn pack(s: records::S) -> u8 { s.to_bits() }",
            "pack.x",
            "pack",
            &mut ImportData::new(None, &options.additional_search_paths),
        );
        assert_eq!(native.is_ok(), eligible, "{source}\n{:?}", native.err());
        let bx = check_source_with_options(
            "use records; fn pack(s: records::S) -> u8 { s.to_bits() }",
            &options,
        );
        assert_eq!(bx.is_ok(), eligible, "{source}\n{:?}", bx.err());
    }
    Ok(())
}

#[test]
fn imported_to_bits_checks_each_concrete_receiver() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "packed.x",
        r#"
#![feature(traits)]
trait ToBits { fn to_bits(self) -> u8; }
#[derive(ToBits)] pub struct Word<N: u32> { value: uN[N] }
pub type Byte = Word<8>;
pub type Nibble = Word<4>;
"#,
    )?;
    write_module(
        root.path(),
        "records.x",
        r#"
#![feature(traits)]
import packed;
trait Marker {}
#[derive(ToBits, Marker)] struct Private { a: u4, b: u4 }
pub const VALUE = Private { a: u4:10, b: u4:3 };
#[derive(ToBits)] pub struct Envelope { nibble: packed::Nibble }
"#,
    )?;
    let options = search_paths(&[root.path()]);
    let source = r#"
use records;
use packed::Byte;
const_assert!(records::VALUE.to_bits() == u8:0xa3);
const_assert!(map([Byte { value: u8:0xbf }], Byte::to_bits) == [u8:0xbf]);
"#;
    check_source_with_options(source, &options)?;
    let nested = format!("{source} fn pack(x: records::Envelope) -> u4 {{ x.to_bits() }}");
    assert!(check_source_with_options(&nested, &options).is_err());
    Ok(())
}

#[test]
fn imported_derived_to_bits_follows_declaration_identity() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "marked.x",
        r#"
#[derive(ToBits)]
struct Private { a: u4, b: u4 }
pub const HEADER = Private { a: 6, b: 9 };
#[sv_type("pkg::word_t")]
#[derive(ToBits)]
pub struct Word<N:u32> { high: uN[N], low: u4 }
impl Word<N> { fn high(self) -> uN[N] { self.high } }
pub type Byte = Word<4>;
"#,
    )?;
    write_module(
        root.path(),
        "ordinary.x",
        r##"
// #[derive(ToBits)]
#[sv_type("#[derive(ToBits)]")]
pub struct Word { high: u4, low: u4 }
impl Word { fn to_bits(self) -> u8 { self.low ++ self.high } }
#[derive(ToBits)]
pub struct Envelope { word: Word }
pub fn encode(x: Envelope) -> u8 { x.to_bits() }
#[derive(ToBits)]
pub struct Conflict { a: u8 }
impl Conflict { fn to_bits(self) -> u8 { self.a } }
"##,
    )?;
    let source = r#"
use marked;
use marked::Byte;
use ordinary;
#[allow(combinational_block)]
block pack(clk, x: u8) -> (u8, u8, u8, u8[1], u8[1]) {
    let high = (x >> u32:4) as u4;
    let low = x as u4;
    let direct = marked::Byte { high, low };
    let word = ordinary::Word { high, low };
    (direct.to_bits(), marked::HEADER.to_bits(), ordinary::encode(ordinary::Envelope { word }),
     map([direct], Byte::to_bits), map([direct], marked::Word<4>::to_bits))
}"#;
    let options = search_paths(&[root.path()]);
    let package = compile_with_options(
        source,
        empty_package("pack"),
        ResetBehavior::default(),
        &options,
    )?;
    assert_eq!(
        run_block(&package, 0xa3)?,
        IrValue::parse_typed(
            "(bits[8]:0xa3,bits[8]:0x69,bits[8]:0x3a,[bits[8]:0xa3],[bits[8]:0xa3])"
        )?
    );
    for name in ["Word", "Envelope", "Conflict"] {
        let source = format!("use ordinary; fn pack(x: ordinary::{name}) -> u8 {{ x.to_bits() }}");
        assert!(
            check_source_with_options(&source, &options).is_err(),
            "{name}"
        );
    }
    Ok(())
}

#[test]
fn nominal_specializations_share_native_names_with_explicit_value_calls()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(root.path(), "left.x", "pub enum Mode : u2 { A=0, B=1 }")?;
    write_module(root.path(), "right.x", "pub enum Mode : u2 { A=1, B=0 }")?;
    write_module(
        root.path(),
        "ops.x",
        r#"#![feature(generics)]
import left;
import right;
fn classify<T: type>(x:T)->bool { x == T::A }
fn classify__Mode(x:u2)->bool { x == u2:0 }
pub fn compare<N:u32>(x:left::Mode, y:right::Mode)->(bool, bool, bool) {
    (classify(x), classify(y), classify__Mode(N as u2))
}"#,
    )?;
    let call = "ops::compare<1>(x,y)";
    let bx = format!(
        "use left; use right; use ops; #[allow(combinational_block)] block b(clk,x:left::Mode,y:right::Mode)->(bool,bool,bool) {{ {call} }}"
    );
    let linked = compile_with_options(
        &bx,
        empty_package("test"),
        ResetBehavior::default(),
        &search_paths(&[root.path()]),
    )?;
    let caller = parse_and_typecheck(
        &format!(
            "import left; import right; import ops; fn main(x:left::Mode,y:right::Mode)->(bool,bool,bool) {{ {call} }}"
        ),
        "caller.x",
        "caller",
        &mut ImportData::new(None, &[root.path()]),
    )?;
    let native = Parser::new(&caller.to_ir_text()?).parse_and_verify_package()?;
    assert_eq!(
        imported_names(&linked, "b"),
        imported_names(&native, "__caller__main")
    );
    Ok(())
}

#[test]
fn native_constants_supply_dimensions_initializers_and_match_patterns() -> Result<(), Box<dyn Error>>
{
    let root = tempdir()?;
    write_module(
        root.path(),
        "device/config.x",
        r#"
const BASE = u32:4;
fn increment(x: u32) -> u32 { x + u32:1 }
pub const WIDTH = increment(BASE);
pub const SIGNED = true;
pub const LANES = u32:2;
pub const NEG = s5:-3;
pub const HIGH = uN[81]:0x1_0000_0000_0000_0000;
"#,
    )?;
    let source = r#"
use device::config;
use device::config::{LANES, NEG};
const TAG = config::HIGH + uN[81]:7;
fn classify(x: xN[config::SIGNED][config::WIDTH]) -> bool {
    match x { NEG => true, _ => false }
}
#[allow(combinational_block)]
block sample(clk, x: u8) -> (bool, s8, uN[81]) {
    let words: sN[config::WIDTH][LANES] = [NEG, x as s5];
    (classify(words[u32:1]), words[u32:0] as s8, TAG)
}
"#;
    let options = search_paths(&[root.path()]);
    let package = compile_with_options(
        source,
        empty_package("test"),
        ResetBehavior::default(),
        &options,
    )?;
    for (x, matched) in [(29, true), (30, false)] {
        assert_eq!(
            run_block(&package, x)?,
            IrValue::make_tuple(&[
                IrValue::bool(matched),
                IrValue::make_sbits(8, -3)?,
                IrValue::parse_typed("bits[81]:0x1_0000_0000_0000_0007")?,
            ])
        );
    }
    Ok(())
}

#[test]
fn native_constant_types_and_values_keep_their_defining_module() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    for (subject, offset) in [("device", 13), ("other", 41)] {
        write_module(
            root.path(),
            &format!("{subject}.x"),
            &format!(
                r#"
pub enum Mode : u2 {{ Ready = 1, Done = 2 }}
pub struct Record {{ offset: u8, mode: Mode }}
pub const BOOT = Record {{ offset: u8:{offset}, mode: Mode::Ready }};
pub const MODES = [Mode::Done, Mode::Ready];
"#
            ),
        )?;
    }
    write_module(
        root.path(),
        "stage.bx",
        r#"
use device;
use device::BOOT;
pub fn score(x: u8) -> u8 {
    let boot: device::Record = BOOT;
    if boot.mode == device::MODES[u32:1] { x + boot.offset } else { x }
}
"#,
    )?;
    let source = r#"
use stage::score;
use other;
use other::BOOT;
#[allow(combinational_block)]
block sample(clk, x: u8) -> (u8, other::Mode, u8) {
    let first = score(x);
    let BOOT = x;
    (first, other::MODES[u32:0], BOOT + other::BOOT.offset)
}
"#;
    let options = search_paths(&[root.path()]);
    let package = compile_with_options(
        source,
        empty_package("test"),
        ResetBehavior::default(),
        &options,
    )?;
    assert_eq!(
        run_block(&package, 4)?,
        IrValue::parse_typed("(bits[8]:17,bits[2]:2,bits[8]:45)")?,
    );
    // Each check starts without a signature or annotation naming Record.
    for source in [
        "use device; fn f() -> u8 { const C = device::BOOT; C.offset }",
        "use device::BOOT; fn f() -> u8 { const C = BOOT.offset; C }",
        "use device; fn f() -> u8 { const C = device::Record { offset: u8:3, mode: device::Mode::Ready }; C.offset }",
    ] {
        check_source_with_options(source, &options)?;
    }
    for source in [
        "use device; use other; fn bad() -> device::Record { other::BOOT }",
        "use device; use other; fn bad() -> device::Mode { other::MODES[u32:0] }",
        "use stage; fn bad() -> u8 { device::BOOT.offset }",
    ] {
        assert!(
            check_source_with_options(source, &options).is_err(),
            "{source}"
        );
    }
    Ok(())
}

#[test]
fn native_constant_parametric_structs_keep_bindings_absent_from_their_fields()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    let declarations = r#"
pub struct Tag<K:u32> { data:u8 }
pub fn label<K:u32>(_tag:Tag<K>) -> u32 { K }
"#;
    for subject in ["first", "second"] {
        write_module(root.path(), &format!("{subject}.x"), declarations)?;
    }
    write_module(
        root.path(),
        "presets.x",
        r#"
import first;
import second;
pub const TAGS = (second::Tag<u32:7> { data:u8:3 }, [first::Tag<u32:2> { data:u8:3 }]);
"#,
    )?;
    let options = search_paths(&[root.path()]);
    let source = r#"
use first;
use second;
use presets::TAGS;
#[allow(combinational_block)]
block sample(clk, x:u8) -> (u32, u32, u8) {
    (second::label(TAGS.0), first::label(TAGS.1[u32:0]), x + TAGS.0.data)
}
"#;
    let package = compile_with_options(
        source,
        empty_package("test"),
        ResetBehavior::default(),
        &options,
    )?;
    assert_eq!(
        run_block(&package, 1)?,
        IrValue::parse_typed("(bits[32]:7,bits[32]:2,bits[8]:4)")?
    );
    for wrong in ["first::Tag<7>", "second::Tag<2>"] {
        let source =
            format!("use first; use second; use presets::TAGS; fn bad()->{wrong} {{ TAGS.0 }}");
        assert!(
            check_source_with_options(&source, &options).is_err(),
            "{source}"
        );
    }
    Ok(())
}

#[test]
fn native_constant_imports_obey_visibility_and_source_order() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "config.x",
        "const PRIVATE = u32:5; pub const WIDTH = PRIVATE;",
    )?;
    write_module(
        root.path(),
        "middle.x",
        "#![feature(use_syntax)]\nuse config::WIDTH;",
    )?;
    let options = search_paths(&[root.path()]);
    let empty_loop = r#"block fold(clk)->u32 {
    unroll_for! (_, acc) in u32:0..u32:0 {
        match acc { config::WIDTH => config::WIDTH, _ => acc }
    }(u32:0)
}"#;
    check_source_with_options(&format!("use config; {empty_loop}"), &options)?;
    assert!(check_source_with_options(&format!("{empty_loop} use config;"), &options).is_err());
    check_source_with_options("use config::WIDTH;", &options)?;
    for source in [
        "use config::PRIVATE;",
        "use middle::WIDTH;",
        "use config::PRIVATE; const BAD = PRIVATE;",
        "use middle::WIDTH; const BAD = WIDTH;",
        "use middle; const BAD = middle::WIDTH;",
        "use config::MISSING; fn id(x:u32)->u32 { x }",
        "use config; const BAD = config::PRIVATE;",
        "use config; const BAD = config::MISSING;",
        "use config::WIDTH; fn bad()->u32 { config::WIDTH }",
        "use config; fn bad(config:u32)->u32 { config::WIDTH }",
        "const BAD = config::WIDTH; use config;",
        "fn bad(x:uN[WIDTH])->u5 { x } use config::WIDTH;",
    ] {
        assert!(
            check_source_with_options(source, &options).is_err(),
            "{source}"
        );
    }
    Ok(())
}

#[test]
fn large_imported_table_array_survives_identity_and_register_lowering() -> Result<(), Box<dyn Error>>
{
    let root = tempdir()?;
    write_module(
        root.path(),
        "records.x",
        r#"
pub struct Entry { payload: uN[256], valid: bool }
pub struct Table { entries: Entry[4096] }
pub fn identity(x: Table) -> Table { x }
"#,
    )?;
    let source = r#"
use records;
pub block capture(clk, table: records::Table) -> records::Table {
    reg saved: records::Table = zero!<records::Table>();
    saved := records::identity(table);
    saved
}
"#;
    let package = compile_with_options(
        source,
        empty_package("design"),
        ResetBehavior::default(),
        &search_paths(&[root.path()]),
    )?;
    let block = package.get_top_block().ok_or("missing capture block")?;
    let entries = IrType::new_array(
        IrType::Tuple(vec![Box::new(IrType::Bits(256)), Box::new(IrType::Bits(1))]),
        4096,
    );
    let table = IrType::Tuple(vec![Box::new(entries.clone())]);
    let input = block.get_input_port("table").ok_or("missing table port")?;
    let output = block
        .get_output_port("entries")
        .ok_or("missing entries port")?;
    assert_eq!(block.port_type(input), &table);
    assert_eq!(block.port_type(output), &entries);
    let [saved] = block.registers.as_slice() else {
        panic!("expected one table register");
    };
    assert_eq!(saved.ty, table);
    assert_eq!(
        saved.reset_value,
        Some(xlsynth_pir::ir_value_utils::zero_ir_value_for_type(&table))
    );
    xlsynth::IrPackage::parse_ir(&package.to_string(), None)?;
    Ok(())
}

#[test]
fn native_helpers_supply_typed_resets_and_keep_runtime_calls() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "config.x",
        r#"
pub struct State { word: uN[81], tags: u8[0] }
pub fn state<N: u32>(word: uN[N]) -> State {
    State { word: word as uN[81], tags: zero!<u8[0]>() }
}
pub fn bump(x: s8) -> s8 { x + s8:1 }
pub fn width() -> u32 { u32:4 }
"#,
    )?;
    let source = r#"
use config;
use config::bump;
const BOOT = config::state<81>(uN[81]:0x1_0000_0000_0000_0001);
fn next(x: s8) -> s8 { bump(x) }
fn nibble(x:u8) -> u4 {
    const W = config::width();
    const WIDTH = W;
    x[0+:uN[WIDTH]]
}
pub block delay(clk, x:s8) -> s8 {
    let seed = next(s8:-4);
    reg q:s8 = seed;
    q := bump(x);
    q
}
"#;
    let options = search_paths(&[root.path()]);
    let checked = check_source_with_options(source, &options)?;
    let boot = &checked.constants()[0];
    assert_eq!(boot.ty, Type::Named("config::State".into()));
    let empty = IrValue::make_array_typed(xlsynth_pir::ir::Type::Bits(8), &[])?;
    assert_eq!(
        boot.value,
        IrValue::make_tuple(&[
            IrValue::parse_typed("bits[81]:0x1_0000_0000_0000_0001")?,
            empty,
        ])
    );
    let package = lower_module(&checked, empty_package("design"), ResetBehavior::default())?;
    let block = package.get_top_block().ok_or("expected delay block")?;
    assert_eq!(
        block.registers[0].reset_value,
        Some(IrValue::make_sbits(8, -3)?)
    );
    assert!(package.get_fn("__config__bump").is_some());
    Ok(())
}

#[test]
fn native_constexpr_calls_reconstruct_private_fields_of_a_public_struct()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "config.x",
        r#"
enum Mode: u2 { Off = 0, On = 1 }
struct Inner { x: u8, mode: Mode }
pub struct Wrapper { inner: Inner }
pub fn make() -> Wrapper { Wrapper { inner: Inner { x: u8:13, mode: Mode::On } } }
pub fn read(w: Wrapper) -> u8 { w.inner.x + (w.inner.mode as u8) }
"#,
    )?;
    let options = search_paths(&[root.path()]);
    let checked = check_source_with_options(
        "use config; const V = config::read(config::make());",
        &options,
    )?;
    assert_eq!(checked.constants()[0].value, IrValue::make_ubits(8, 14)?);
    Ok(())
}

#[test]
fn native_reset_calls_require_constant_data_and_pure_helpers() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "settings.x",
        r#"
pub fn id(x:u8) -> u8 { x }
pub fn pick(i:u32) -> u8 { [u8:7, u8:42][i] }
pub fn require(x:u8) -> u8 { if x == u8:0 { fail!("zero", x) } else { x } }
"#,
    )?;
    let options = search_paths(&[root.path()]);
    for (call, diagnostic) in [
        ("settings::id(x)", "must be a compile-time constant"),
        ("settings::require(u8:1)", "implicit token"),
        (
            "settings::pick(u32:4)",
            "constexpr call to 'settings::pick'",
        ),
    ] {
        let source =
            format!("use settings; block delay(clk, x:u8)->u8 {{ reg q:u8 = {call}; q := x; q }}");
        let error = check_source_with_options(&source, &options).unwrap_err();
        assert!(error.contains(diagnostic), "{error}");
    }
    // Runtime IR can index out of bounds. Native constexpr checking occurs
    // only when the result of the imported call is demanded at compile time.
    let source = r#"
use settings;
block delay(clk, x:u8) -> u8 {
    let last = settings::pick(u32:4);
    reg q:u8 = if true { u8:1 } else { last };
    q := x + last;
    q
}
"#;
    let package = compile_with_options(
        source,
        empty_package("design"),
        ResetBehavior::default(),
        &options,
    )?;
    assert_eq!(
        package
            .get_top_block()
            .ok_or("expected delay block")?
            .registers[0]
            .reset_value,
        Some(IrValue::make_ubits(8, 1)?)
    );
    Ok(())
}

#[test]
fn native_constant_register_reset_keeps_the_checked_source_value() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "config.x",
        "pub const INITIAL = [s8:-4, s8:7];",
    )?;
    let source = r#"
use config::INITIAL;
block delay(clk, x:s8[2])->s8[2] {
    reg q:s8[2] = INITIAL;
    q := x;
    q
}
"#;
    let options = search_paths(&[root.path()]);
    let checked = check_module_with_options(&parse_module(source)?, &options)?;
    write_module(
        root.path(),
        "config.x",
        "pub const INITIAL = [s8:5, s8:-1];",
    )?;
    let saved = lower_module(&checked, empty_package("saved"), ResetBehavior::default())?;
    let fresh = compile_with_options(
        source,
        empty_package("fresh"),
        ResetBehavior::default(),
        &options,
    )?;
    for (package, expected) in [
        (saved, "[bits[8]:252,bits[8]:7]"),
        (fresh, "[bits[8]:5,bits[8]:255]"),
    ] {
        assert_eq!(
            package
                .get_top_block()
                .ok_or("expected delay block")?
                .registers[0]
                .reset_value,
            Some(IrValue::parse_typed(expected)?)
        );
    }
    Ok(())
}

#[test]
fn direct_and_mapped_imports_bind_values_in_the_callers_scope() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "math.x",
        "pub fn mix<K:uN[81], N:u32>(x:uN[N])->uN[81] { (x as uN[81]) ^ K }",
    )?;
    write_module(
        root.path(),
        "lanes.bx",
        r#"
use math::mix;
const HIGH = uN[81]:0x1_0000_0000_0000_0000;
pub fn mapped<K:uN[81]>(x:u8)->uN[81][2] {
    map([x, x], mix<{HIGH + K}>)
}"#,
    )?;
    let source = r#"
use lanes;
use math;
use std::{lsbs, msbs};
const HIGH = uN[81]:1;
#[allow(combinational_block)]
block sample(clk, x:u8)->(u3, u4[2], uN[81], uN[81][2], uN[81]) {
    let n = u32:2 + u32:1;
    (lsbs<n>(x), map([x, x], msbs<{n+u32:1}>), math::mix<HIGH>(x), lanes::mapped<HIGH>(x), math::mix<1>(x))
}
"#;
    let options = search_paths(&[root.path()]);
    let package = compile_with_options(
        source,
        empty_package("test"),
        ResetBehavior::default(),
        &options,
    )?;
    xlsynth::IrPackage::parse_ir(&package.to_string(), None)?;
    assert_eq!(
        run_block(&package, 0xc6)?,
        IrValue::parse_typed(
            "(bits[3]:6,[bits[4]:12,bits[4]:12],bits[81]:199,[bits[81]:0x100000000000000c7,bits[81]:0x100000000000000c7],bits[81]:199)"
        )?
    );
    Ok(())
}

#[test]
fn invalid_explicit_import_arguments_are_rejected_for_direct_and_mapped_calls()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "logic.x",
        "pub fn flip<K:u8, N:u32>(x:uN[N])->uN[N] { x ^ (K as uN[N]) }",
    )?;
    let options = search_paths(&[root.path()]);
    for actuals in ["<u16:3>", "<x>", "<3,7>", "<3,8,true>", "<256>"] {
        for (call, result) in [
            (format!("logic::flip{actuals}(x)"), "u8"),
            (format!("map([x],logic::flip{actuals})"), "u8[1]"),
        ] {
            assert_import_rejected("logic", &call, result, &options);
        }
    }
    Ok(())
}

#[test]
fn fixed_width_native_annotations_preserve_signedness_and_specialization_checks()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "ops.x",
        r#"
pub fn increase<K: u1>(x: u64) -> u64 {
    const_assert!(K == u1:1);
    x + (K as u64)
}
pub fn offset<K: s1>(x: s64) -> s64 { x + (K as s64) }
"#,
    )?;
    let options = search_paths(&[root.path()]);
    let source = r#"use ops;
#[allow(combinational_block)]
block sample(x: u8) -> (u64, s64) {
    let a = ops::increase<1>(x as u64);
    let b = ops::offset<s1:-1>(x as s64);
    (a, b)
}"#;
    let mut session = CompilationSession::new(&options);
    let reset = ResetBehavior::default();
    session.compile(source, empty_package("test"), reset)?;
    let package = session.compile(source, empty_package("test"), reset)?;
    // Once the ordinary and inference contexts are warm, these annotations
    // should require no isolated typechecking snapshots.
    let stats = session.last_import_stats();
    assert!(stats.inference_probes > 0);
    assert_eq!(stats.native_contexts, 0);
    assert_eq!(
        run_block(&package, 2)?,
        IrValue::parse_typed("(bits[64]:3, bits[64]:1)")?
    );
    // The signature accepts zero, but the specialized DSLX body rejects it.
    assert_import_rejected("ops", "ops::increase<0>(x as u64)", "u64", &options);
    Ok(())
}

#[test]
fn native_annotation_names_outside_the_keyword_set_resolve_as_declared()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "ops.x",
        r#"
type u65 = u3;
pub enum s128 : u8 { MAX = 255 }
type u032 = u5;
pub fn mix<N: u32, K: u65>(x: s128, y: u032) -> (uN[N], u032) {
    (((x as u8) as uN[N]) + (K as uN[N]), y)
}
"#,
    )?;
    let package = compile_with_options(
        r#"use ops;
#[allow(combinational_block)]
block sample(x: u8) -> (u9, u5) {
    let pair = ops::mix<9, 3>(ops::s128::MAX, x as u5);
    pair
}"#,
        empty_package("test"),
        ResetBehavior::default(),
        &search_paths(&[root.path()]),
    )?;
    assert_eq!(
        run_block(&package, 255)?,
        IrValue::parse_typed("(bits[9]:258, bits[5]:31)")?
    );
    Ok(())
}

#[test]
fn imported_calls_infer_integer_arguments_without_explicit_parametrics()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "operands.x",
        r#"
pub fn decode(command: u8, step: u7) -> u8 { command + (step as u8) }
pub fn offset(step: s7) -> s16 { step as s16 }
pub fn add<S: bool, N: u32>(x: xN[S][N], y: xN[S][N]) -> xN[S][N] { x + y }
pub fn widen<N: u32, M: u32 = {N + u32:1}>(x: uN[N], y: uN[M]) -> uN[M] { (x as uN[M]) + y }
"#,
    )?;
    let options = search_paths(&[root.path()]);
    let source = r#"
use operands;
use operands::add;
fn sample(command: u8) -> (u8, s16, s16, u8, s8) {
    (operands::decode(command, 3), operands::offset(-3), operands::offset(0x7f),
     add(command, 3), add(-3, command as s8))
}
#[allow(combinational_block)]
block circuit(x: u8) -> ((u8, s16, s16, u8, s8), u9) {
    (sample(x), operands::widen(x, 3))
}
"#;
    let package = compile_with_options(
        source,
        empty_package("design"),
        ResetBehavior::default(),
        &options,
    )?;
    assert_eq!(
        run_block(&package, 255)?,
        IrValue::parse_typed(
            "((bits[8]:2, bits[16]:-3, bits[16]:-1, bits[8]:2, bits[8]:-4), bits[9]:258)"
        )?
    );
    for body in [
        "operands::decode(x, 128)",
        "operands::decode(x, -1)",
        "operands::decode(x, u6:3)",
        "operands::offset(64) as u8",
        "operands::add(1, 3) as u8",
        "operands::add(1, if x == 0 { 1 } else { 2 }) as u8",
    ] {
        assert_import_rejected("operands", body, "u8", &options);
    }
    Ok(())
}

#[test]
fn native_value_arguments_supply_context_to_scalar_and_aggregate_data_literals()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "data.x",
        r#"
pub fn scalar<N:u32>(x:uN[N])->uN[N] { x + uN[N]:1 }
pub fn pair<N:u32>(p:(uN[N],uN[N]))->uN[N] { p.0 - p.1 }
pub fn lanes<N:u32>(xs:uN[N][2])->uN[N] { xs[u32:0] ^ xs[u32:1] }
pub fn width<K:u32,N:u32>(x:uN[N])->u32 { N + K }
"#,
    )?;
    let options = search_paths(&[root.path()]);
    let helper = "fn increment(v:u32)->u32 { v + u32:1 }";
    let body = r#"
    let width = increment(u32:7);
    let literal = 3;
    (data::scalar<width>(3), data::pair<8>((x, 7)), data::lanes<8>([9, 2]),
     data::pair<8>(if x == u8:7 { (10, x) } else { (x, 5) }), data::width<2>(literal),
     data::pair<8>(for (_, acc) in u32:0..u32:3 { (acc.0+2, acc.1+1) }((0, 0))))
"#;
    let result = "(u8,u8,u8,u8,u32,u8)";
    let source = format!(
        "use data; {helper} #[allow(combinational_block)] block b(clk,x:u8)->{result} {{ {body} }}"
    );
    let package = compile_with_options(
        &source,
        empty_package("test"),
        ResetBehavior::default(),
        &options,
    )?;
    xlsynth::IrPackage::parse_ir(&package.to_string(), None)?;
    let reference = format!("import data; {helper} fn sample(x:u8)->{result} {{ {body} }}");
    let reference = xlsynth::convert_dslx_to_ir(
        &reference,
        Path::new("sample.x"),
        &xlsynth::DslxConvertOptions {
            additional_search_paths: vec![root.path()],
            ..Default::default()
        },
    )?
    .ir
    .get_function("__sample__sample")?;
    for (x, expected) in [
        (
            7,
            "(bits[8]:4,bits[8]:0,bits[8]:11,bits[8]:3,bits[32]:4,bits[8]:3)",
        ),
        (
            11,
            "(bits[8]:4,bits[8]:4,bits[8]:11,bits[8]:6,bits[32]:4,bits[8]:3)",
        ),
    ] {
        let actual = run_block(&package, x)?;
        assert_eq!(actual, IrValue::parse_typed(expected)?);
        assert_eq!(
            xlsynth_pir::libxls_bridge::value_to_libxls(&actual)?,
            reference.interpret(&[xlsynth::XlsIrValue::make_ubits(8, u64::from(x))?])?
        );
    }
    for body in [
        "data::scalar<8>(256)",
        "data::width<2>(3) as u8",
        "data::pair<8>((x, u7:3))",
        "data::lanes<8>([1, u9:2])",
        "data::pair<8>(if x == u8:0 { (x, 1) } else { (u7:2, x) })",
        "let n=match true { true=>u32:8, _=>x as u32 }; let alias=n; data::scalar<alias>(3)",
    ] {
        assert_import_rejected("data", body, "u8", &options);
    }
    Ok(())
}

// Verifies: one import batch points to both the 4-bit and 8-bit versions of id.
// Catches: Merging instances or losing the DSLX parameter name.
#[test]
fn imported_declarations_bind_to_their_linked_specializations() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "ops.x",
        "pub fn id<N: u32>(operand: uN[N]) -> uN[N] { operand }",
    )?;
    let options = ImportOptions {
        additional_search_paths: vec![root.path()],
        ..Default::default()
    };
    let compiled = xlsynth_bx::compile_with_source(
        "use ops; block widths(clk, a: u8, b: u4) -> (u8, u4) { (ops::id(a), ops::id(b)) }",
        empty_package("top"),
        ResetBehavior::default(),
        &options,
    )?;
    let [batch] = &*compiled.imports else {
        panic!("expected one DSLX compilation")
    };
    assert_eq!(batch.symbols.len(), 2);
    let widths: std::collections::BTreeSet<_> = batch
        .symbols
        .values()
        .map(|symbol| {
            let function = compiled.package.get_fn(symbol).unwrap();
            assert_eq!(function.get_param(0).param_name(), "operand");
            let xlsynth_pir::ir::Type::Bits(width) = function.ret_ty else {
                panic!("expected bits")
            };
            width
        })
        .collect();
    assert_eq!(widths, [4, 8].into());
    Ok(())
}

#[test]
fn native_signed_range_arguments_require_an_independent_bound_type() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "lanes.x",
        "pub fn pick(a: s1[1]) -> s1 { a[u32:0] }",
    )?;
    let options = search_paths(&[root.path()]);
    let source = r#"use lanes;
        const H = s1:0x1;
        #[allow(combinational_block)]
        block run(clk, x: u8) -> s1 { lanes::pick(H..=H) }
    "#;
    let package = compile_with_options(
        source,
        empty_package("test"),
        ResetBehavior::default(),
        &options,
    )?;
    assert_eq!(run_block(&package, 0)?, IrValue::make_sbits(1, -1)?);
    Ok(())
}

#[test]
fn native_signed_array_arguments_preserve_repeated_literal_bindings() -> Result<(), Box<dyn Error>>
{
    let root = tempdir()?;
    write_module(
        root.path(),
        "lanes.x",
        r#"pub fn take(xs: s8[2]) -> s8[2] { xs }
           pub fn diagonal(xs: s8[2][2]) -> s8[2] { [xs[u32:0][u32:0], xs[u32:1][u32:1]] }"#,
    )?;
    let options = search_paths(&[root.path()]);
    let expected = IrValue::parse_typed("[bits[8]:255, bits[8]:255]")?;
    let block = "#[allow(combinational_block)] block b(x: u8) -> s8[2]";
    for call in [
        "lanes::take([h, h])",
        "lanes::take([h | h, h])",
        "let xs = [h, h]; lanes::take(xs)",
        "let xs = [h, h]; let alias = xs; lanes::take(alias)",
        "let (xs, _) = ([h, h], true); lanes::take(xs)",
        "lanes::take(if x == u8:0 { [h, h] } else { [h, h] })",
        "lanes::take(if x == u8:0 { [h, ...] } else { [s8:-1, s8:-1] })",
        "let a = [h, h]; lanes::diagonal([a, a])",
        "map([x], |_v| lanes::take([h, h]))[u32:0]",
    ] {
        let body = format!("let h = 0xff; {call}");
        let native = format!(
            "import lanes; fn sample(x: u8) -> s8[2] {{ {body} }}
             const_assert!(sample(u8:0) == [s8:-1, s8:-1]);
             const_assert!(sample(u8:1) == [s8:-1, s8:-1]);"
        );
        parse_and_typecheck(
            &native,
            "sample.x",
            "sample",
            &mut ImportData::new(None, &options.additional_search_paths),
        )
        .map_err(|e| format!("{native}\n{e}"))?;
        for source in [
            format!("use lanes; {block} {{ {body} }}"),
            format!("use lanes; fn sample(x: u8) -> s8[2] {{ {body} }} {block} {{ sample(x) }}"),
        ] {
            let package = compile_with_options(
                &source,
                empty_package("test"),
                ResetBehavior::default(),
                &options,
            )
            .map_err(|e| format!("{source}\n{e}"))?;
            for x in [0, 1] {
                assert_eq!(run_block(&package, x)?, expected, "{source}, x={x}");
            }
        }
    }
    for body in [
        "let h: u8 = 0xff; let xs = [h, h]; lanes::take(xs)",
        "let h = 0xff; let xs = [h, u8:0xff]; lanes::take(xs)",
        "let h = 255; let xs = [h, h]; lanes::take(xs)",
        "let h = 0xff; let (xs, _) = ([h, 255], true); lanes::take(xs)",
    ] {
        assert_import_rejected("lanes", body, "s8[2]", &options);
    }
    Ok(())
}

#[test]
fn imported_and_local_array_formals_fix_the_element_width_of_a_shared_literal()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    let options = search_paths(&[root.path()]);
    for (ty, width) in [("u8[2]", 8), ("s8[2]", 8), ("u16[2]", 16), ("s16[2]", 16)] {
        let declaration = format!("pub fn take(xs: {ty}) -> {ty} {{ xs }}");
        write_module(root.path(), "lanes.x", &declaration)?;
        let block = format!("#[allow(combinational_block)] block b(x: u8) -> {ty}");
        for (module, callee) in [
            (declaration.as_str(), "take"),
            ("use lanes;", "lanes::take"),
        ] {
            let source = format!("{module} {block} {{ let h = 0xff; {callee}([h, h]) }}");
            let package = compile_with_options(
                &source,
                empty_package("design"),
                ResetBehavior::default(),
                &options,
            )?;
            let lane = IrValue::make_ubits(width, 255)?;
            assert_eq!(
                run_block(&package, 0)?,
                IrValue::make_array(&[lane.clone(), lane])?
            );
        }
    }
    Ok(())
}

#[test]
fn native_array_arguments_can_be_longer_than_the_element_domain() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "lanes.x",
        "pub fn pick(a: u1[4]) -> u1 { a[u32:2] }",
    )?;
    let options = search_paths(&[root.path()]);
    let body = "let (xs, _) = ([1, 1, 0, 1], true); lanes::pick(xs)";
    let source = format!(
        "use lanes; #[allow(combinational_block)] block run(clk, x: u8) -> u1 {{ {body} }}"
    );
    let package = compile_with_options(
        &source,
        empty_package("test"),
        ResetBehavior::default(),
        &options,
    )?;
    assert_eq!(run_block(&package, 0)?, IrValue::make_ubits(1, 0)?);
    Ok(())
}

#[test]
fn native_formals_reach_ranges_through_scopes_branches_and_aggregates() -> Result<(), Box<dyn Error>>
{
    let root = tempdir()?;
    write_module(
        root.path(),
        "lanes.x",
        r#"
pub fn head(xs: u8[2]) -> u8 { xs[u32:0] }
pub fn pair(xs: (u8[2], bool)) -> u8 { xs.0[u32:1] }
pub fn matrix(xs: u8[2][3]) -> u8 { xs[u32:2][u32:0] }
pub fn byte(x: u8) -> u8 { x }
"#,
    )?;
    let options = search_paths(&[root.path()]);
    let body = r#"
        let r = 1..3;
        let s = 4..6;
        let t = (r, true);
        let m = [r, r, s];
        (lanes::head(if x == u8:1 { r } else { s }), lanes::head(match x { u8:1 => s, _ => r }),
         lanes::head({ let q = 6..8; let alias = q; alias }), lanes::pair(t),
         lanes::matrix(m), lanes::byte(r[u32:1] + 1))
    "#;
    let ty = "(u8, u8, u8, u8, u8, u8)";
    let native = format!("import lanes; fn run(x: u8) -> {ty} {{ {body} }}");
    parse_and_typecheck(
        &native,
        "sample.x",
        "sample",
        &mut ImportData::new(None, &options.additional_search_paths),
    )?;
    let source = format!(
        "use lanes; #[allow(combinational_block)] block run(clk, x: u8) -> {ty} {{ {body} }}"
    );
    let package = compile_with_options(
        &source,
        empty_package("test"),
        ResetBehavior::default(),
        &options,
    )?;
    for (x, expected) in [
        (
            1,
            "(bits[8]:1, bits[8]:4, bits[8]:6, bits[8]:2, bits[8]:4, bits[8]:3)",
        ),
        (
            2,
            "(bits[8]:4, bits[8]:1, bits[8]:6, bits[8]:2, bits[8]:4, bits[8]:3)",
        ),
    ] {
        assert_eq!(run_block(&package, x)?, IrValue::parse_typed(expected)?);
    }
    Ok(())
}

#[test]
fn native_array_formals_supply_range_element_widths() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "words.x",
        r#"
pub fn fixed(xs: u8[2]) -> u8 { xs[u32:1] }
pub fn byte(x: u8) -> u8 { x }
pub fn from_width<N: u32>(xs: sN[N][3]) -> sN[N] { xs[u32:0] }
pub fn from_lane<N: u32>(x: uN[N], xs: uN[N][2]) -> uN[N] { x + xs[u32:1] }
pub fn from_array<N: u32>(xs: uN[N][2], x: uN[N]) -> uN[N] { x + xs[u32:1] }
pub fn length<M: u32>(xs: u8[M]) -> u32 { M }
pub fn pair(xs: (u8[2], u8)) -> u8 { xs.0[u32:1] + xs.1 }
"#,
    )?;
    let body = r#"
        let xs = 2..4;
        let grouped = (6..8, u8:1);
        let alias = grouped.0;
        (words::fixed(1..=2), words::fixed(xs), words::from_width<8>(-2..1),
         words::from_lane(x, 3..5), words::length(5..5), words::pair((1..3, x)),
         words::fixed(alias), words::fixed(({ let lo = 2; lo })..=3), words::byte((6..8)[u32:0]))
    "#;
    let ty = "(u8, u8, s8, u8, u32, u8, u8, u8, u8)";
    let options = search_paths(&[root.path()]);
    // The pinned native frontend recurses on a range node directly inside
    // a tuple argument. Use its equivalent let-bound operand for comparison.
    let native_body = body.replace(
        "words::pair((1..3, x))",
        "words::pair(({ let r = 1..3; r }, x))",
    );
    let native = format!("import words; fn run(x: u8) -> {ty} {{ {native_body} }}");
    parse_and_typecheck(
        &native,
        "sample.x",
        "sample",
        &mut ImportData::new(None, &options.additional_search_paths),
    )?;
    let bx = format!(
        "use words; #[allow(combinational_block)] block run(clk, x: u8) -> {ty} {{ {body} }}"
    );
    let package = compile_with_options(
        &bx,
        empty_package("test"),
        ResetBehavior::default(),
        &options,
    )?;
    let actual = run_block(&package, 9)?;
    assert_eq!(
        actual,
        IrValue::parse_typed(
            "(bits[8]:2, bits[8]:3, bits[8]:254, bits[8]:13, bits[32]:0, bits[8]:11, bits[8]:7, bits[8]:3, bits[8]:6)"
        )?
    );
    // Native IR conversion needs the inferred widths spelled out and cannot
    // emit the empty array value. Its length is nevertheless known to be zero.
    let executable = format!(
        r#"import words;
fn sample(x: u8) -> {ty} {{
    let pair_range = u8:1..u8:3;
    (words::fixed(u8:1..=u8:2), words::fixed(u8:2..u8:4), words::from_width<8>(s8:-2..s8:1),
     words::from_lane(x, u8:3..u8:5), u32:0, words::pair((pair_range, x)),
     words::fixed(u8:6..u8:8), words::fixed(u8:2..=u8:3), words::byte((u8:6..u8:8)[u32:0]))
}}"#
    );
    let reference = xlsynth::convert_dslx_to_ir(
        &executable,
        Path::new("sample.x"),
        &xlsynth::DslxConvertOptions {
            additional_search_paths: vec![root.path()],
            ..Default::default()
        },
    )?
    .ir
    .get_function("__sample__sample")?;
    assert_eq!(
        xlsynth_pir::libxls_bridge::value_to_libxls(&actual)?,
        reference.interpret(&[xlsynth::XlsIrValue::make_ubits(8, 9)?])?,
    );
    // Native DSLX specializes N from the first argument. BX also uses x
    // to size an unsized range, whether or not it has a name.
    let native = "import words; fn sample(x:u8) -> u8 { words::from_array(1..3, x) }";
    assert!(
        parse_and_typecheck(
            native,
            "sample.x",
            "sample",
            &mut ImportData::new(None, &options.additional_search_paths)
        )
        .is_err()
    );
    for body in [
        "words::from_array(1..3, x)",
        "let xs = 1..3; words::from_array(xs, x)",
    ] {
        let source = format!(
            "use words; #[allow(combinational_block)] block run(clk, x: u8) -> u8 {{ {body} }}"
        );
        let package = compile_with_options(
            &source,
            empty_package("test"),
            ResetBehavior::default(),
            &options,
        )?;
        assert_eq!(run_block(&package, 9)?, IrValue::make_ubits(8, 11)?);
    }
    for call in [
        "words::fixed(1..4)",
        "words::fixed(u2:1..u2:3)",
        "words::from_array(u2:1..3, x)",
    ] {
        assert_import_rejected("words", call, "u8", &options);
    }
    Ok(())
}

/// Read the actual DSLX bindings from the retained annotation, even when
/// the parameter does not affect the physical layout.
fn word_bindings(link: &xlsynth_bx::LinkedStruct) -> Result<BTreeMap<String, u64>, Box<dyn Error>> {
    let ty = link
        .module
        .get_type_info()
        .get_type_for_type_annotation(&link.annotation)
        .unwrap();
    let def = ty.get_struct_def()?;
    assert_eq!(def.get_identifier(), "Word");
    assert_eq!(
        link.module_names
            .source_module_name(&def.get_owner_module().get_name()),
        "words"
    );
    let mut bindings = BTreeMap::new();
    for (name, value) in ty.get_struct_parametric_env()?.bindings() {
        bindings.insert(name, value.convert_to_ir()?.to_u64()?);
    }
    Ok(bindings)
}

#[test]
fn retained_type_only_import_keeps_the_alias_and_its_struct_declaration()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(root.path(), "wire.x", "pub struct Header { data: u8 }")?;
    write_module(
        root.path(),
        "bus.x",
        "import wire; pub type Payload = wire::Header;",
    )?;
    let bx = "use bus::Payload; block passthrough(clk, x: Payload) -> Payload { x }";
    let options = search_paths(&[root.path()]);
    let rust = xlsynth_bx::check_source_with_rust_imports(bx, &options)?
        .ok_or("expected a Rust-checkable import graph")?;
    let compiled = xlsynth_bx::compile_with_source(
        bx,
        empty_package("top"),
        ResetBehavior::default(),
        &options,
    )?;
    root.close()?;
    assert_eq!(
        compiled.imported_modules,
        BTreeSet::from(["bus".into(), "wire".into()])
    );
    let written = &compiled.source.blocks[0].params[0].ty;
    let checked = &compiled.checked.blocks()[0].params[0].ty;
    assert_eq!(checked, &rust.blocks()[0].params[0].ty);
    let link = compiled
        .imported_structs
        .get(written, checked)
        .ok_or("missing written alias")?;
    let reference = link
        .annotation
        .to_type_ref_type_annotation()
        .ok_or("expected a type reference")?;
    let alias = reference
        .get_type_ref()
        .get_type_definition()
        .to_colon_ref()
        .ok_or("expected a qualified alias")?;
    assert_eq!(alias.get_attr(), "Payload");
    let ty = link
        .module
        .get_type_info()
        .get_type_for_type_annotation(&link.annotation)
        .ok_or("missing checked type")?;
    let declaration = ty.get_struct_def()?;
    assert_eq!(declaration.get_identifier(), "Header");
    assert_eq!(
        link.module_names
            .source_module_name(&declaration.get_owner_module().get_name()),
        "wire"
    );
    Ok(())
}

#[test]
fn retained_struct_annotations_use_evaluated_arguments() -> Result<(), Box<dyn Error>> {
    for (definition, application, expected) in [
        (
            "pub struct Word<S: bool, N: u32> { data: xN[S][N] }",
            "words::Word<false, 8>",
            BTreeMap::from([("S".into(), 0), ("N".into(), 8)]),
        ),
        (
            "pub struct Word<N: u32> { data: uN[N] }",
            "words::Word<{4 + 4}>",
            BTreeMap::from([("N".into(), 8)]),
        ),
    ] {
        let root = tempdir()?;
        write_module(root.path(), "words.x", definition)?;
        let compiled = xlsynth_bx::compile_with_source(
            &format!(
                "use words; block passthrough(clk, x: {application}) -> {application} {{ x }}"
            ),
            empty_package("top"),
            ResetBehavior::default(),
            &search_paths(&[root.path()]),
        )?;
        let written = &compiled.source.blocks[0].params[0].ty;
        let checked = &compiled.checked.blocks()[0].params[0].ty;
        let link = compiled.imported_structs.get(written, checked).unwrap();
        assert_eq!(word_bindings(link)?, expected);
    }
    Ok(())
}

// Verifies: A written reference matches only its own BX annotation.
// Catches: Treating a checked name as an application with the same display.
#[test]
fn retained_annotation_requires_the_written_type() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "words.x",
        "pub struct Word<N: u32> { data: uN[N] }",
    )?;
    let compiled = xlsynth_bx::compile_with_source(
        "use words; block demo(clk, w: words::Word<{u32:8}>) -> u8 { w.data }",
        empty_package("demo"),
        ResetBehavior::default(),
        &search_paths(&[root.path()]),
    )?;
    let written = &compiled.source.blocks[0].params[0].ty;
    let checked = &compiled.checked.blocks()[0].params[0].ty;
    // The application and the checked record name can both print as
    // words::Word<u32:8>. Only the application was written in BX.
    assert_ne!(written, checked);
    let types = &compiled.imported_structs;
    assert_eq!(word_bindings(types.get(written, checked).unwrap())?["N"], 8);
    assert!(types.get(checked, checked).is_none());
    Ok(())
}

#[test]
fn retained_struct_annotations_distinguish_specializations_of_one_field()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "words.x",
        "pub struct Word<N: u32> { data: u8 }",
    )?;
    for widths in [[4, 8], [8, 4]] {
        let compiled = xlsynth_bx::compile_with_source(
            &format!(
                r#"
use words;
struct Envelope<N: u32> {{ item: words::Word<N> }}
block pair(clk, a: Envelope<{0}>, b: Envelope<{1}>) -> (u8, u8) {{ (a.item.data, b.item.data) }}
"#,
                widths[0], widths[1]
            ),
            empty_package("top"),
            ResetBehavior::default(),
            &search_paths(&[root.path()]),
        )?;
        let written = &compiled.source.structs[0].fields[0].ty;
        for (port, width) in compiled.checked.blocks()[0].params.iter().zip(widths) {
            let Type::Named(name) = &port.ty else {
                panic!("expected Envelope")
            };
            let envelope = compiled
                .checked
                .structs()
                .iter()
                .find(|s| s.name == *name)
                .unwrap();
            let checked = &envelope.fields[0].ty;
            let link = compiled.imported_structs.get(written, checked).unwrap();
            assert_eq!(word_bindings(link)?["N"], width);
        }
    }
    Ok(())
}

#[test]
fn retained_enum_bindings_identify_the_renamed_linked_functions() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(root.path(), "first.x", "pub enum Mode: u2 { A=0, B=1 }")?;
    write_module(root.path(), "second.x", "pub enum Mode: u2 { A=1, B=0 }")?;
    write_module(
        root.path(),
        "ops.x",
        "#![feature(generics)]\npub fn classify<T: type>(x: T) -> bool { x == T::A }",
    )?;
    write_module(
        root.path(),
        "wrappers.x",
        r#"
import ops;
import first;
import second;
pub fn classify_first(x: first::Mode) -> bool { ops::classify(x) }
pub fn classify_again(x: first::Mode) -> bool { ops::classify(x) }
pub fn classify_second(x: second::Mode) -> bool { ops::classify(x) }
"#,
    )?;
    let compiled = xlsynth_bx::compile_with_source(
        r#"
use ops; use first; use second; use wrappers;
block sample(clk, x: first::Mode, y: second::Mode) -> (bool, bool, bool, bool, bool) {
    (ops::classify(x), ops::classify(y), wrappers::classify_first(x),
     wrappers::classify_again(x), wrappers::classify_second(y))
}
"#,
        empty_package("top"),
        ResetBehavior::default(),
        &search_paths(&[root.path()]),
    )?;
    let [ops, wrappers] = &*compiled.imports else {
        panic!("expected two batches")
    };
    let info = wrappers.module.get_type_info();
    let graph = info.build_function_call_graph(&wrappers.module.get_module())?;
    let probe = graph.get_function(0).unwrap();
    let wrapper = graph.get_callee(&probe, 0).unwrap();
    let classify = graph.get_callee(&wrapper, 0).unwrap();
    assert_eq!(classify.get_identifier(), "classify");
    let module = classify.get_body().get_owner_module().get_name();
    let sites = info.get_all_invocation_callee_data(&classify).unwrap();
    let mut targets = std::collections::BTreeMap::new();
    for index in 0..sites.len() {
        let site = sites.get(index).unwrap();
        let caller = info
            .get_root_invocation_data(&site.invocation().unwrap())
            .unwrap()
            .caller()
            .unwrap();
        let name = caller.get_identifier();
        if !name.starts_with("classify_") {
            continue;
        }
        let native = xlsynth::mangle_dslx_name_with_env(
            &module,
            "classify",
            xlsynth::DslxCallingConvention::Typical,
            &["T"],
            Some(&site.callee_bindings().unwrap()),
            None,
        )?;
        let key = wrappers.module_names.restore_ir_name(&native);
        let linked = wrappers
            .symbols
            .get(&key)
            .unwrap_or_else(|| panic!("missing {key}"));
        assert_ne!(linked, &key);
        assert_ne!(linked, &ops.symbols[&key]);
        let function = compiled
            .package
            .get_fn(&format!("__wrappers__{name}"))
            .unwrap();
        assert_eq!(
            xlsynth_pir::ir_utils::direct_function_references(function),
            [linked.as_str()].into()
        );
        let result =
            eval_fn_in_package_value(&compiled.package, function, &[IrValue::make_ubits(2, 0)?]);
        assert_eq!(result, IrValue::bool(name != "classify_second"));
        targets.insert(name, linked);
    }
    assert_eq!(targets["classify_first"], targets["classify_again"]);
    assert_ne!(targets["classify_first"], targets["classify_second"]);
    Ok(())
}

#[test]
fn ordered_roots_select_the_body_and_qualified_and_direct_calls_share_one_specialization()
-> Result<(), Box<dyn Error>> {
    let first = tempdir()?;
    let second = tempdir()?;
    write_module(
        first.path(),
        "device/logic.x",
        "pub fn tag(x: u8) -> u8 { x + u8:1 }",
    )?;
    write_module(
        second.path(),
        "device/logic.x",
        "pub fn tag(x: u8) -> u8 { x + u8:9 }",
    )?;
    let module = parse_module(
        r#"
use device::logic;
use device::logic::tag;
block tags(clk, x: u8) -> (u8, u8) { (logic::tag(x), tag(x)) }
"#,
    )?;
    for (paths, expected) in [
        ([first.path(), second.path()], "(bits[8]:6, bits[8]:6)"),
        ([second.path(), first.path()], "(bits[8]:14, bits[8]:14)"),
    ] {
        let options = ImportOptions {
            dslx_stdlib_path: None,
            additional_search_paths: paths.to_vec(),
        };
        let checked = check_module_with_options(&module, &options)?;
        let [call] = checked.imported_calls() else {
            panic!("expected a single specialization of device.logic::tag");
        };
        assert_eq!(call.module, "device.logic");
        assert_eq!(call.function, "tag");
        let byte = Type::Bits {
            signed: false,
            width: 8,
        };
        assert_eq!(call.args.as_slice(), std::slice::from_ref(&byte));
        assert_eq!(call.result, byte);
        let package = lower_module(&checked, empty_package("design"), ResetBehavior::default())?;
        assert_eq!(run_block(&package, 5)?, IrValue::parse_typed(expected)?);
    }
    Ok(())
}

#[test]
fn dotted_and_underscored_subjects_keep_distinct_callees_alongside_externs_and_stdlib()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "a/b.x",
        "pub fn score(x: u8) -> u8 { x + u8:2 }",
    )?;
    write_module(
        root.path(),
        "a_b.x",
        "pub fn score(x: u8) -> u8 { x + u8:7 }",
    )?;
    let supplied = Parser::new(
        r#"package circuit
fn score(x: bits[8] id=1) -> bits[8] { ret n: bits[8] = not(x, id=2) }"#,
    )
    .parse_and_verify_package()?;
    let source = r#"
use a::b;
use a_b;
use acm_random::rng_deterministic_seed;
extern fn score(x: u8) -> u8;
#[allow(combinational_block)]
block results(clk, x: u8) -> (u8, u8, u8, u32) {
    (b::score(x), a_b::score(x), score(x), rng_deterministic_seed())
}
"#;
    let options = ImportOptions {
        dslx_stdlib_path: None,
        additional_search_paths: vec![root.path()],
    };
    let package = compile_with_options(source, supplied, ResetBehavior::default(), &options)?;
    assert_eq!(
        run_block(&package, 5)?,
        IrValue::parse_typed("(bits[8]:7, bits[8]:12, bits[8]:250, bits[32]:301)")?
    );
    xlsynth::IrPackage::parse_ir(&package.to_string(), None)?;
    Ok(())
}

#[test]
fn checked_module_keeps_its_transitive_dslx_bodies_after_sources_change()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "fabric/adjust.x",
        "pub fn twice(x: u8) -> u8 { x + x }",
    )?;
    write_module(
        root.path(),
        "fabric/stage.x",
        r#"
import fabric.adjust;
pub fn score(x: u8) -> u8 { adjust::twice(x) + u8:3 }
pub fn checked_score(x: u8) -> u8 { if x == u8:0 { fail!("zero", x) } else { score(x) } }
"#,
    )?;
    let options = ImportOptions {
        dslx_stdlib_path: None,
        additional_search_paths: vec![root.path()],
    };
    let source = "use fabric::stage; #[allow(combinational_block)] block b(clk, x: u8) -> u8 { stage::score(x) }";
    let checked = check_module_with_options(&parse_module(source)?, &options)?;
    let effectful = "use fabric::stage; block b(clk, x: u8) -> u8 { stage::checked_score(x) }";
    let error = compile_with_options(
        effectful,
        empty_package("effects"),
        ResetBehavior::default(),
        &options,
    )
    .unwrap_err();
    assert!(
        error.contains("checked_score")
            && (error.contains("implicit token") || error.contains("effectful")),
        "{error}"
    );

    write_module(
        root.path(),
        "fabric/stage.x",
        "pub fn score(x: u8) -> u8 { x - u8:1 }",
    )?;
    fs::remove_file(root.path().join("fabric/adjust.x"))?;
    let saved = lower_module(&checked, empty_package("saved"), ResetBehavior::default())?;
    assert_eq!(run_block(&saved, 5)?, IrValue::make_ubits(8, 13)?);
    let fresh = compile_with_options(
        source,
        empty_package("fresh"),
        ResetBehavior::default(),
        &options,
    )?;
    assert_eq!(run_block(&fresh, 5)?, IrValue::make_ubits(8, 4)?);
    Ok(())
}

#[test]
fn an_unused_missing_import_fails_during_checking() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    let options = ImportOptions {
        dslx_stdlib_path: None,
        additional_search_paths: vec![root.path()],
    };
    let module = parse_module("use test::missing_probe; block b(clk, x: u8) -> u8 { x }")?;
    let error = check_module_with_options(&module, &options).unwrap_err();
    assert!(error.contains("missing_probe"), "{error}");
    Ok(())
}

#[test]
fn imported_proc_spawning_tests_are_checked_and_preserve_function_positions()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    let dslx = r#"// Keep blank lines so pretty-printing changes the source locations.

proc P {
    config() { () }
    init { () }
    next(state: ()) { () }
}

#[test]
fn spawn_test() { spawn P(); () }

// Deliberately indent the expression independently of the function.
pub fn tag(x: u8) -> u8 {
        x + u8:3
}"#;
    write_module(root.path(), "wire.x", dslx)?;
    let options = ImportOptions {
        dslx_stdlib_path: None,
        additional_search_paths: vec![root.path()],
    };
    let bx = "use wire; #[allow(combinational_block)] block run(clk, x: u8) -> u8 { wire::tag(x) }";
    let package = compile_with_options(
        bx,
        empty_package("design"),
        ResetBehavior::default(),
        &options,
    )?;
    assert_eq!(run_block(&package, 5)?, IrValue::make_ubits(8, 8)?);
    let function = package.get_fn("__wire__tag").ok_or("missing wire::tag")?;
    let add = function.get_node(function.ret_node_ref.ok_or("missing tag result")?);
    let [pos] = add.pos.as_deref().ok_or("missing tag source location")? else {
        panic!("expected one source location for the imported addition");
    };
    assert_eq!(
        Path::new(&package.file_table.id_to_path[&pos.fileno]),
        root.path().join("wire.x")
    );
    assert_eq!((pos.lineno, pos.colno), (13, 8));

    let invalid = dslx.replace("spawn P(); ()", "spawn P(); let bad: u8 = u32:1; ()");
    write_module(root.path(), "wire.x", &invalid)?;
    let error = check_module_with_options(&parse_module(bx)?, &options).unwrap_err();
    assert!(error.contains("size mismatch: u32 vs. u8"), "{error}");
    Ok(())
}

#[test]
fn imported_module_errors_report_the_original_path_across_checks() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(root.path(), "wire.x", "pub fn broken() -> u8 { missing }")?;
    let options = ImportOptions {
        dslx_stdlib_path: None,
        additional_search_paths: vec![root.path()],
    };
    let bx = parse_module("use wire; block run(clk, x: u8) -> u8 { x }")?;
    let first = check_module_with_options(&bx, &options).unwrap_err();
    let second = check_module_with_options(&bx, &options).unwrap_err();
    assert_eq!(first, second);
    let location = format!("{}:1:25-1:32", root.path().join("wire.x").display());
    assert!(first.contains(&location), "{first}");
    Ok(())
}

#[test]
fn a_frame_like_parameter_name_preserves_the_following_call_target() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    // In native IR the argument is immediately followed by ", to_apply=" and
    // the specialized callee. The digits in the argument belong to its name.
    write_module(
        root.path(),
        "ops.x",
        r#"#![feature(generics)]
fn keep<T: type>(x: T) -> T { x }
pub fn run(x_0T__1_A_0__120_x: u8) -> u8 { keep(x_0T__1_A_0__120_x) }"#,
    )?;
    let bx = "use ops; #[allow(combinational_block)] block run(clk, x: u8) -> u8 { ops::run(x) }";
    let package = compile_with_options(
        bx,
        empty_package("design"),
        ResetBehavior::default(),
        &search_paths(&[root.path()]),
    )?;
    assert!(package.get_fn("_0T__3_ops_0__4_keep__T3_u8_").is_some());
    assert_eq!(run_block(&package, 42)?, IrValue::make_ubits(8, 42)?);
    Ok(())
}

#[test]
fn imported_lambda_symbols_match_native_source_spans_across_checks() -> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    let modules = root.path().join("lambda search-path");
    write_module(
        &modules,
        "nested/wire.x",
        r#"#![feature(generics)]
pub enum Flag : u1 { On = 1 }
fn keep<T: type>(x:T)->T { x }
pub fn adjust(x: u8) -> u8 { keep((Flag::On, x)).1 + u8:1 }"#,
    )?;
    // A native lambda symbol includes its filename and both endpoint columns.
    // Putting the import on this line makes relocation affect both columns.
    // Its enclosing function has a frame-like name. The synthetic loop must
    // preserve both that name and the specialized lambda that follows it.
    write_module(
        &modules,
        "wire_x.x",
        "import nested.wire; pub fn run_0T__1_A_0__20_x(x: u8, arr: u8[2]) -> u8[2] { map(arr, |i| wire::adjust(i + x)) }",
    )?;
    let bx = "use wire_x; #[allow(combinational_block)] block run(clk, x: u8, arr: u8[2]) -> u8[2] { wire_x::run_0T__1_A_0__20_x(x, arr) }";
    let options = search_paths(&[&modules]);
    let compile = || {
        compile_with_options(
            bx,
            empty_package("design"),
            ResetBehavior::default(),
            &options,
        )
    };
    let first = compile()?;
    assert_eq!(first.to_string(), compile()?.to_string());

    let mut data = ImportData::new(None, &[&modules]);
    let caller = parse_and_typecheck(
        "import wire_x; fn main(x: u8, arr: u8[2]) -> u8[2] { wire_x::run_0T__1_A_0__20_x(x, arr) }",
        "caller.x",
        "caller",
        &mut data,
    )?;
    let native = Parser::new(&caller.to_ir_text()?).parse_and_verify_package()?;
    let expected = imported_names(&native, "__caller__main");
    assert!(
        expected
            .iter()
            .any(|name| name.starts_with("_0T__")
                && name.contains("lambda_5Fcapture_5Fstruct_5Fat_"))
    );
    assert_eq!(imported_names(&first, "run"), expected);
    Ok(())
}

#[test]
fn a_generated_public_fuzz_domain_can_be_passed_directly_between_calls()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "wire.x",
        r#"#[fuzz_domain("SDomain")]
pub struct S { x: u8 }
pub fn make() -> SDomain { SDomain { x: () } }
pub fn read(_value: SDomain, x: u8) -> u8 { x + u8:5 }"#,
    )?;
    let options = ImportOptions {
        dslx_stdlib_path: None,
        additional_search_paths: vec![root.path()],
    };
    let package = compile_with_options(
        "use wire; #[allow(combinational_block)] block run(clk, x: u8) -> u8 { wire::read(wire::make(), x) }",
        empty_package("design"),
        ResetBehavior::default(),
        &options,
    )?;
    assert_eq!(run_block(&package, 7)?, IrValue::make_ubits(8, 12)?);
    Ok(())
}

#[test]
fn stdlib_override_supplies_the_body_and_its_portable_source_path() -> Result<(), Box<dyn Error>> {
    let stdlib = tempdir()?;
    write_module(
        stdlib.path(),
        "acm_random.x",
        "pub fn rng_deterministic_seed() -> u32 { u32:42 }",
    )?;
    let options = ImportOptions {
        dslx_stdlib_path: Some(stdlib.path()),
        additional_search_paths: Vec::new(),
    };
    let source = r#"
use acm_random;
#[allow(combinational_block)]
block seed(clk, x: u8) -> u32 { acm_random::rng_deterministic_seed() + (x as u32) }
"#;
    let package = compile_with_options(
        source,
        empty_package("design"),
        ResetBehavior::default(),
        &options,
    )?;
    assert_eq!(run_block(&package, 5)?, IrValue::make_ubits(32, 47)?);
    let function = package
        .get_fn("__acm_random__rng_deterministic_seed")
        .unwrap();
    let literal = function.get_node(function.ret_node_ref.unwrap());
    let paths: Vec<_> = literal
        .pos
        .iter()
        .flatten()
        .map(|pos| package.file_table.id_to_path[&pos.fileno].as_str())
        .collect();
    assert_eq!(paths, ["xls/dslx/stdlib/acm_random.x"]);
    Ok(())
}

#[test]
fn native_callbacks_can_compute_explicit_values_inside_imported_functions()
-> Result<(), Box<dyn Error>> {
    let root = tempdir()?;
    write_module(
        root.path(),
        "bias.x",
        r#"
struct Config { offset: u8 }
fn add<K: u8>(x: u8) -> u8 { x + K }
pub fn shifted<K: u8>(x: u8) -> u8 {
    let xs = map([x], add<{zero!<u8>()}>);
    map(xs, add<{Config { offset: K }.offset}>)[u32:0]
}
"#,
    )?;
    let options = search_paths(&[root.path()]);
    let package = compile_with_options(
        "use bias; #[allow(combinational_block)] block b(clk, x:u8)->u8 { bias::shifted<2>(x) }",
        empty_package("test"),
        ResetBehavior::default(),
        &options,
    )?;
    assert_eq!(run_block(&package, 4)?, IrValue::make_ubits(8, 6)?);
    Ok(())
}
