// SPDX-License-Identifier: Apache-2.0

//! A shared declaration must denote the same type in separate exports.

#[path = "common/block_project.rs"]
mod block_project;

use std::fs;
use std::path::Path;

use anyhow::Result;
use xlsynth_bx::{ImportOptions, empty_package};
use xlsynth_lean::block::{LeanBlockBundle, compile_bx};

fn export(root: &Path, owner: &str, source: &str, name: &str) -> Result<LeanBlockBundle> {
    let options = ImportOptions {
        additional_search_paths: vec![root],
        ..Default::default()
    };
    compile_bx(
        owner,
        source,
        empty_package(owner),
        Default::default(),
        &options,
    )?
    .emit_readable_project(Some(name))
}

/// The packets have identical physical shapes. The circuit writes the entire
/// packet without inspecting it, so only checked source metadata distinguishes
/// the two field orders and the two declaring modules.
#[test]
fn shared_type_rejects_conflicting_order_or_owner() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let source = r#"
struct Packet { a: u8, b: u8 }
block Saved(clk, x: Packet) -> u8 {
    reg old: Packet;
    old := x;
    u8:0
}
"#;
    export(root, "storage", source, "Saved")?.write_shared(root)?;
    let reordered = source.replace("a: u8, b: u8", "b: u8, a: u8");
    let error = export(root, "storage", &reordered, "Saved")?
        .write_shared(root)
        .unwrap_err();
    assert!(error.to_string().contains("Packet.lean"), "{error:#}");
    let error = export(root, "other", source, "Saved")?
        .write_shared(root)
        .unwrap_err();
    assert!(
        error.to_string().contains("XlsTyped/Saved.lean"),
        "{error:#}"
    );
    Ok(())
}

/// Both checked specializations find the same template annotations, but
/// their widths, public model names and instance states are distinct.
#[test]
fn separately_selectable_specializations() -> Result<()> {
    // Keep the state fields stable when the two calls change order.
    let wide = r#"#[instance_name("wide")] let wide = Delay(a);"#;
    let flag = r#"#[instance_name("flag")] let flag = Delay(b);"#;
    let compile = |parent: &str, first: &str, second: &str| {
        let source = format!(
            r#"
block Delay<T>(clk, src: T) -> T {{ reg old: T; old := src; old }}
block {parent}(clk, a: u8, b: bool) -> (u8, bool) {{
    {first}
    {second}
    (wide, flag)
}}
"#
        );
        compile_bx(
            "delays",
            &source,
            empty_package("delays"),
            Default::default(),
            &Default::default(),
        )
    };
    let bx = compile("Pair", wide, flag)?;
    let parent = bx.package().get_block("Pair").unwrap();
    assert_eq!(parent.instantiations.len(), 2);
    let dir = tempfile::tempdir()?;
    for instance in &parent.instantiations {
        bx.emit_readable_project(Some(&instance.block))?
            .write_shared(dir.path())?;
    }
    assert!(bx.emit_readable(Some("Pair")).is_err());
    let pair = bx.emit_readable_project(Some("Pair"))?;
    check_import(dir.path(), &pair, "Pair")?;
    // Reversing the acquisition order changes BX's numbered symbols.
    // Use the original names so both exports import the exact same models.
    let other = compile("Second", flag, wide)?;
    let second = other.package().get_block("Second").unwrap();
    let names = second
        .instantiations
        .iter()
        .map(|instance| {
            let prior = parent
                .instantiations
                .iter()
                .find(|i| i.name == instance.name)
                .unwrap();
            (instance.block.clone(), prior.block.clone())
        })
        .collect();
    let second = other.emit_readable_project_as(Some("Second"), &names)?;
    second.write_shared(dir.path())?;
    if cfg!(feature = "lean-tests") {
        let client = dir.path().join("Both.lean");
        fs::write(
            &client,
            "import XlsTyped.Pair\nimport XlsTyped.Second\nexample (q : XlsTyped.Pair.State) : XlsTyped.Second.State := { flag := q.flag, wide := q.wide }\n",
        )?;
        block_project::compile_shared(dir.path(), &second, &client)?;
    }
    Ok(())
}

/// Compile a child with a nominal register type before its parents exist.
/// The second compilation links the child under a different IR symbol.
#[test]
#[cfg_attr(not(feature = "lean-tests"), ignore = "requires XLSYNTH_LEAN")]
fn imported_block_preserves_shared_nominal_state_and_arbitrary_encodings() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(
        root.join("status.x"),
        r#"
pub enum Tag : u2 { Ready = 0, Waiting = 2 }
pub struct Status { tag: Tag }
"#,
    )?;
    let storage = r#"
use status;
pub struct Packet { data: u8, info: status::Status }
fn payload(src: Packet) -> u8 { src.data }
pub block Saved(clk, src: Packet) -> u8 {
    reg old: Packet;
    old := src;
    payload(old)
}
"#;
    let saved = export(root, "storage", storage, "Saved")?;
    let proof = root.join("SavedProof.lean");
    fs::write(
        &proof,
        r#"
import XlsTyped.Saved
open XlsTyped.Saved
theorem saved_write (q : State) (x : Input) : (step q x).old = x.src := rfl
"#,
    )?;
    block_project::compile_shared(root, &saved, &proof)?;
    let changed = storage.replace("{ src.data }", "{ !src.data }");
    let conflict = export(root, "storage", &changed, "Saved")?
        .write_shared(root)
        .unwrap_err();
    assert!(
        conflict.to_string().contains("XlsRaw/Saved.lean"),
        "{conflict:#}"
    );

    fs::write(root.join("storage.bx"), storage)?;
    let parent = export(
        root,
        "design",
        r#"
use storage;
block Middle(clk, src: storage::Packet) -> u8 {
    #[instance_name("first")]
    let first = storage::Saved(src);
    first
}
block Parent(clk, src: storage::Packet) -> u8 {
    #[instance_name("mid")]
    let mid = Middle(src);
    mid
}
"#,
        "Parent",
    )?;
    let client = root.join("Client.lean");
    fs::write(
        &client,
        r#"
import SavedProof
import XlsTyped.Parent
open XlsTyped.Parent

abbrev initial : State :=
  { mid := { first := { old := { data := 42, info := { tag := .«xls:unnamed» 3 (by decide) } } } } }

example : (decodeState (encodeState initial)).mid.first.old.info.tag = .«xls:unnamed» 3 (by decide) := by
  rw [decode_encode_state]
example : (encodeState initial).mid.first.old.2.1.1 = (3 : BitVec 2) := rfl

example (q : State) (x : Input) :
    (step q x).mid.first.old =
      (XlsTyped.Middle.Instances.first.input q.mid (Instances.mid.input q x)).src := by
  rw [Instances.mid.step_eq, XlsTyped.Middle.Instances.first.step_eq, saved_write]

example (q : State) (xs : Nat → Input) (t : Nat) :
    (XlsRaw.Parent.trace (encodeState q) (fun n => encodeInput (xs n)) t).mid.first =
      XlsTyped.Saved.encodeState (trace q xs t).mid.first := by
  change (rawTrace (encodeState q) (fun n => encodeInput (xs n)) t).mid.first = _
  rw [← encoded_trace, Instances.mid.encoded_state, XlsTyped.Middle.Instances.first.encoded_state]

example (q : XlsRaw.Parent.State) (xs : Nat → XlsRaw.Parent.Input) (t : Nat) :
    (trace (decodeState q) (fun n => decodeInput (xs n)) t).mid.first =
      XlsTyped.Saved.decodeState (XlsRaw.Parent.trace q xs t).mid.first := by
  rw [← decoded_trace, Instances.mid.decoded_state, XlsTyped.Middle.Instances.first.decoded_state]
"#,
    )?;
    block_project::compile_shared(root, &parent, &client)
}

/// Check source identity even without Lean; also elaborate every generated
/// declaration and the importing client in the Lean-enabled suite.
fn check_import(root: &Path, bundle: &LeanBlockBundle, top: &str) -> Result<()> {
    check_client(root, bundle, &format!("import XlsTyped.{top}\n"))
}

fn check_client(root: &Path, bundle: &LeanBlockBundle, source: &str) -> Result<()> {
    bundle.write_shared(root)?;
    if cfg!(feature = "lean-tests") {
        let path = root.join("Client.lean");
        fs::write(&path, source)?;
        block_project::compile_shared(root, bundle, &path)?;
    }
    Ok(())
}

/// A checked block parameter can be a nominal DSLX struct, even though
/// the template names only T. Preserve the enum's undeclared bit patterns.
#[test]
fn specialization_retains_the_dslx_type_bound_to_a_parameter() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(
        root.join("status.x"),
        "pub enum Tag : u2 { A = 0, B = 2 } pub struct Status { tag: Tag }",
    )?;
    let model = export(
        root,
        "storage",
        r#"
use status;
block Delay<T>(clk, src: T) -> T { reg old: T; old := src; old }
block Top(clk, src: status::Status) -> status::Status {
    let stage = Delay(src);
    stage
}
"#,
        "Top",
    )?;
    check_import(root, &model, "Top")
}

/// The BX linker qualifies both the wrapper and its argument.
#[test]
fn importing_a_bx_generic_struct_keeps_its_type_arguments() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let storage = r#"
pub struct Packet { data: u8 }
pub struct Wrap<T> { item: T }
pub block Child(clk, src: Wrap<Packet>) -> u8 { src.item.data }
"#;
    fs::write(root.join("storage.bx"), storage)?;
    export(root, "storage", storage, "Child")?.write_shared(root)?;
    let parent = export(
        root,
        "design",
        r#"
use storage;
block Top(clk, src: storage::Wrap<storage::Packet>) -> u8 {
    let stage = storage::Child(src);
    stage
}
"#,
        "Top",
    )?;
    check_import(root, &parent, "Top")
}

/// An inferred child has no written Packet annotation to disambiguate its
/// inputs. Both packets encode to the same bits, but have different fields.
#[test]
#[cfg_attr(not(feature = "lean-tests"), ignore = "requires XLSYNTH_LEAN")]
fn inferred_wrappers_keep_distinct_packet_owners() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(
        root.join("lib.bx"),
        "pub struct Packet { data: u8 } pub struct Wrap<T> { item: T }",
    )?;
    let bx = compile_bx(
        "local",
        r#"
use lib;
struct Packet { code: u8 }
block Pair<A, B>(clk, first: A, second: B) -> (A, B) { (first, second) }
pub block Top(clk, a: u8, b: u8) -> u8 {
    let left = lib::Wrap<lib::Packet> { item: lib::Packet { data: a } };
    let right = lib::Wrap<Packet> { item: Packet { code: b } };
    let p = Pair(left, right);
    p.0.item.data + p.1.item.code
}
"#,
        empty_package("local"),
        Default::default(),
        &ImportOptions {
            additional_search_paths: vec![root],
            ..Default::default()
        },
    )?;
    let pair = &bx.package().get_block("Top").unwrap().instantiations[0].block;
    let model =
        bx.emit_readable_project_as(Some("Top"), &[(pair.clone(), "Pair".into())].into())?;
    let client = root.join("Client.lean");
    fs::write(
        &client,
        r#"
import XlsTyped.Top
open XlsTyped.Pair
example (x : Input) : BitVec 8 := x.first.item.data
example (x : Input) : BitVec 8 := x.second.item.code
#check_failure fun (x : Input) => x.second.item.data
example (x : Input) : XLS.lib.«Wrap<lib::Packet>» := x.first
example (x : Input) : XLS.lib.«Wrap<local::Packet>» := x.second
example (x : Output) : BitVec 8 := x.2.item.code
"#,
    )?;
    block_project::compile_shared(root, &model, &client)
}

/// The template and argument have different owners. Linking the child must
/// leave both its own and the wrapper's source intact.
#[test]
fn importing_a_packet_into_another_modules_wrapper_preserves_identity() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(root.join("wrap.bx"), "pub struct Wrap<T> { item: T }")?;
    let storage = r#"
use wrap;
pub struct Packet { data: u8 }
pub block Child(clk, src: wrap::Wrap<Packet>) -> u8 {
    reg old: u8;
    old := src.item.data;
    old
}
"#;
    fs::write(root.join("storage.bx"), storage)?;
    export(root, "storage", storage, "Child")?.write_shared(root)?;
    let parent = export(
        root,
        "design",
        r#"
use storage;
use wrap;
block Top(clk, src: wrap::Wrap<storage::Packet>) -> u8 {
    let stage = storage::Child(src);
    stage
}
"#,
        "Top",
    )?;
    check_import(root, &parent, "Top")
}

/// Two spellings of the same type argument share one checked specialization.
#[test]
fn aliases_of_one_struct_do_not_split_a_shared_wrapper() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(
        root.join("ops.x"),
        "pub struct Packet { data: u8 } pub type First = Packet; pub type Second = Packet;",
    )?;
    let source = r#"
use ops;
struct Wrap<T> { item: T }
block Child(clk, src: Wrap<ops::First>) -> u8 { src.item.data }
block Top(clk, src: Wrap<ops::Second>) -> u8 { let stage = Child(src); stage }
"#;
    export(root, "design", source, "Child")?.write_shared(root)?;
    check_import(root, &export(root, "design", source, "Top")?, "Top")
}

/// Introducing another public alias changes BX's public spelling of Hidden.
/// The specialization still names the declaration behind both aliases.
#[test]
fn wrapper_names_use_the_declaration_behind_dslx_aliases() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(
        root.join("wire.x"),
        "struct Hidden { x: u8 } pub type Item = Hidden;",
    )?;
    fs::write(
        root.join("facade.x"),
        "import wire as w; pub type Payload = w::Item;",
    )?;
    let storage = r#"
use wire;
pub struct Wrap<T> { item: T }
block Echo<T>(clk, x: T) -> T { x }
pub block Child(clk, src: Wrap<wire::Item>) -> u8 {
    let copy = Echo(src);
    copy.item.x
}
"#;
    fs::write(root.join("storage.bx"), storage)?;
    export(root, "storage", storage, "Child")?.write_shared(root)?;
    let parent = export(
        root,
        "design",
        r#"
use storage;
use facade;
block Top(clk, src: storage::Wrap<facade::Payload>) -> u8 { let s = storage::Child(src); s }
"#,
        "Top",
    )?;
    check_client(
        root,
        &parent,
        r#"
import XlsTyped.Top
example (x : XlsTyped.Top.Input) : XLS.storage.«Wrap<wire::Hidden>» := x.src
"#,
    )
}

/// Even a defaulted parameter absent from all fields contributes its type
/// and value to the name of a nested specialization.
#[test]
fn nested_specializations_qualify_the_types_of_constant_arguments() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let storage = r#"
struct Config { n: u8 }
pub struct Cell<C: Config = {Config { n: u8:3 }}> { data: u8 }
pub struct Wrap<T> { item: T }
pub block Child(clk, x: Wrap<Cell<>>) -> u8 { x.item.data }
"#;
    fs::write(root.join("storage.bx"), storage)?;
    export(root, "storage", storage, "Child")?.write_shared(root)?;
    let parent = export(
        root,
        "design",
        r#"
use storage;
block Top(clk, x: storage::Wrap<storage::Cell<>>) -> u8 { let s = storage::Child(x); s }
"#,
        "Top",
    )?;
    check_client(
        root,
        &parent,
        r#"
import XlsTyped.Top
example (x : XlsTyped.Top.Input) : XLS.storage.«Wrap<storage::Cell<storage::Config:(3)>>» := x.x
"#,
    )
}

/// The two callees of run change their alphabetical order at link time.
#[test]
fn helper_names_survive_imports_and_nested_symbol_reordering() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(root.join("z.bx"), "pub fn g(x: u8) -> u8 { !x }")?;
    let a = r#"
use z;
fn f(x: u8) -> u8 { x + u8:1 }
fn run(x: u8) -> u8 { z::g(f(x)) }
pub block Child(clk, x: u8) -> u8 { run(x) }
"#;
    fs::write(root.join("a.bx"), a)?;
    export(root, "a", a, "Child")?.write_shared(root)?;
    let parent = export(
        root,
        "design",
        "use a; block Top(clk, x: u8) -> u8 { let stage = a::Child(x); stage }",
        "Top",
    )?;
    check_import(root, &parent, "Top")
}

/// The scalar output port keeps `out` in IR. The typed state should still
/// expose the BX register by that name when a parent imports the child.
#[test]
#[cfg_attr(not(feature = "lean-tests"), ignore = "requires XLSYNTH_LEAN")]
fn parent_reuses_load_theorem_for_renamed_register() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let cell = "pub block Reg(clk, d: bool) -> bool { reg out: bool; out := d; out }";
    let bx = compile_bx(
        "cell",
        cell,
        empty_package("cell"),
        Default::default(),
        &Default::default(),
    )?;
    let leaf = bx.emit_readable(Some("Reg"))?;
    let proof = root.join("LeafProof.lean");
    fs::write(
        &proof,
        r#"
import ReadableCorrespondence
open XlsReadable
example (q : State) : (encodeState q).out__1 = BitVec.ofBool q.out := rfl
"#,
    )?;
    block_project::compile_shared(root, &leaf, &proof)?;

    let child = bx.emit_readable_project(Some("Reg"))?;
    let proof = root.join("RegProof.lean");
    fs::write(
        &proof,
        r#"
import XlsTyped.Reg
open XlsTyped.Reg
example (q : State) : (encodeState q).out__1 = BitVec.ofBool q.out := rfl
theorem reg_load (q : State) (x : Input) : (step q x).out = x.d := rfl
"#,
    )?;
    block_project::compile_shared(root, &child, &proof)?;

    fs::write(root.join("cell.bx"), cell)?;
    let parent = export(
        root,
        "design",
        r#"use cell;
pub block Top(clk, src: bool) -> bool {
    #[instance_name("r")]
    let r = cell::Reg(src);
    r
}"#,
        "Top",
    )?;
    let client = root.join("Client.lean");
    fs::write(
        &client,
        r#"
import RegProof
import XlsTyped.Top
open XlsTyped.Top
attribute [local irreducible] XlsTyped.Reg.step
example (q : State) (x : Input) : (step q x).r.out = x.src := by
  rw [Instances.r.step_eq, reg_load]
  exact XlsCodec.decode_encodeBool x.src
"#,
    )?;
    block_project::compile_shared(root, &parent, &client)
}
