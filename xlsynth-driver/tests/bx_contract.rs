// SPDX-License-Identifier: Apache-2.0

//! Exercise the public BX interface through the driver and its Lean consumer.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use anyhow::{Context, Result};
use xlsynth_test_helpers::compare_golden_text;

fn driver(root: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"));
    command.current_dir(root).env("NO_COLOR", "1").args(args);
    command
}

fn stdout(command: &mut Command) -> Result<String> {
    let output = command.output()?;
    assert!(
        output.status.success(),
        "{command:?}: {}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(String::from_utf8(output.stdout)?)
}

fn rejected(output: Output, reason: &str) {
    let diagnostics = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{diagnostics}");
    assert!(output.stdout.is_empty(), "unexpected output: {output:?}");
    assert!(
        diagnostics.contains(reason),
        "expected {reason}: {diagnostics}"
    );
}

// Lean ordinarily reports an unfinished proof as a warning.
fn check_interface(root: &Path) -> Result<()> {
    let lean = std::env::var_os("XLSYNTH_LEAN").context("set XLSYNTH_LEAN")?;
    stdout(
        Command::new(lean)
            .current_dir(root)
            .args(["-DwarningAsError=true", "Interface.lean"]),
    )?;
    Ok(())
}

const INTERFACE: &[&str] = &[
    "bx-extern-to-lean",
    "api.bx",
    "--module-name",
    "tx",
    "--extern",
    "delay",
];

fn declaration_only(root: &Path) -> Result<String> {
    fs::write(
        root.join("api.bx"),
        "struct Result { second: bool, first: u1 }\nextern block delay(clk, rst, x: u1, y: bool) -> Result;",
    )?;
    stdout(&mut driver(root, INTERFACE))
}

// Verifies: The interface requires a module and follows BX pin order.
// Catches: Invalid names, swapped pins or unsupported reset and link options.
#[test]
fn public_pins_follow_the_declaration() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let interface = declaration_only(root)?;
    compare_golden_text(&interface, "tests/bx_extern_interface.golden.txt");
    rejected(
        driver(root, &["bx-extern-to-lean", "api.bx", "--extern", "delay"]).output()?,
        "--module-name",
    );
    let mut invalid_module = INTERFACE.to_vec();
    invalid_module[3] = "network..tx";
    rejected(
        driver(root, &invalid_module).output()?,
        "invalid BX module name",
    );
    assert_eq!(
        stdout(driver(root, INTERFACE).args(["--clock-reset", "sync_high_v1"]))?,
        interface
    );
    for (option, invalid) in [
        ("--clock-reset", "sync_low"),
        ("--reset-active-low", "true"),
        ("--reset-asynchronous", "true"),
        ("--link-ir", "unused.ir"),
    ] {
        rejected(
            driver(root, INTERFACE).args([option, invalid]).output()?,
            option,
        );
    }
    Ok(())
}

// Verifies: A standalone typed trace preserves the raw pins at every cycle.
// Catches: Mixing up bool and u1, swapping pins, or reading the wrong cycle.
#[test]
#[cfg_attr(
    not(feature = "lean-tests"),
    ignore = "requires lean-tests and XLSYNTH_LEAN"
)]
fn lean_can_use_named_pins_without_an_implementation() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let interface = declaration_only(root)?;
    fs::write(
        root.join("Interface.lean"),
        format!(
            r#"{interface}
open Interface
example (i : Input) : Output := {{ second := i.y, first := i.x }}
example (i : Input) : Bool := i.y
example (i : Input) : BitVec 1 := i.x
example : encodeInput {{ x := 0, y := true }} = {{ x := 0, y := 1 }} := rfl
example : decodeOutput {{ second := 0, first := 1 }} = {{ second := false, first := 1 }} := rfl
example (xs : Nat → Raw.Input) (t : Nat) :
    onRaw (fun inputs k => {{ second := (inputs k).y, first := (inputs k).x }}) xs t =
      {{ second := (xs t).y, first := (xs t).x }} := by
  simp [onRaw, decodeInput, encodeOutput]
"#
        ),
    )?;
    check_interface(root)
}

// Verifies: Source types retain their identity and every physical encoding.
// Catches: Interchangeable records, lost enum names or truncated bits.
#[test]
#[cfg_attr(
    not(feature = "lean-tests"),
    ignore = "requires lean-tests and XLSYNTH_LEAN"
)]
fn imported_and_local_types_remain_distinct_and_lossless() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(
        root.join("protocol.x"),
        r#"pub enum Phase : u2 { WAIT = 0, DONE = 2 }
pub struct Packet { phase: Phase, mark: bool }
pub type Message = Packet;
pub enum Wide : sN[129] { NEG = -1, ALSO_NEG = -1 }
pub enum Empty : u2 {}
"#,
    )?;
    fs::write(
        root.join("api.bx"),
        r#"use protocol;
enum Status : u2 { WAIT = 0, DONE = 2 }
enum State : u2 { rec = 0, FINISHED = 2, casesOn = 2 }
type Flag = bool;
type Request = protocol::Message;
struct Work { phase: Status, mark: Flag }
type Batch = (Work, Work[2]);
struct Snapshot { packet: protocol::Packet, batch: Batch }
extern block delay(clk, rst, job: Work, remote: Request,
                   wide: protocol::Wide, empty: protocol::Empty, state: State, delta: s1) -> Snapshot;
"#,
    )?;
    let interface = stdout(&mut driver(root, INTERFACE))?;
    // The local alias and its imported target are transparent to Lean.
    assert!(interface.contains("abbrev «Request» := XLS.«protocol».«Message»\n"));
    assert!(interface.contains("  «remote» : _root_.XLS.«tx».«Request»\n"));
    let checks = include_str!("fixtures/bx_contract/Imported.lean");
    fs::write(
        root.join("Interface.lean"),
        format!("{interface}\n{checks}"),
    )?;
    check_interface(root)
}

// Verifies: Imported fields retain their written aliases in Lean.
// Catches: Confusing two aliases with each other or with bare bits.
#[test]
#[cfg_attr(not(feature = "lean-tests"), ignore = "requires XLSYNTH_LEAN")]
fn imported_field_aliases_keep_their_written_spelling() -> Result<()> {
    let lean = std::env::var_os("XLSYNTH_LEAN").context("set XLSYNTH_LEAN")?;
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(
        root.join("protocol.x"),
        r#"pub type LaneId = u9;
pub type Tag = u9;
pub struct Packet { lane: LaneId, tag: Tag, raw: u9, valid: bool, offset: s9 }
"#,
    )?;
    fs::write(
        root.join("bus.bx"),
        r#"use protocol;
pub type LaneId = u9;
pub type Tag = u9;
pub struct Envelope<T> {
    lane: LaneId, tag: T, raw: u9, packet: protocol::Packet, remote: protocol::Tag
}
"#,
    )?;
    fs::write(
        root.join("api.bx"),
        "use bus; extern block delay(clk, rst, id: bus::LaneId) -> bus::Envelope<bus::Tag>;",
    )?;
    let interface = stdout(&mut driver(root, INTERFACE))?;
    // Lean accepts all three spellings as BitVec 9. Check the declarations
    // themselves before asking Lean to elaborate the same interface.
    for fields in [
        r#"  «lane» : «LaneId»
  «tag» : «Tag»
  «raw» : L.BitVec 9
  «valid» : L.BitVec 1
  «offset» : L.BitVec 9
"#,
        r#"  «lane» : «LaneId»
  «tag» : «Tag»
  «raw» : L.BitVec 9
  «packet» : XLS.«protocol».«Packet»
  «remote» : XLS.«protocol».«Tag»
"#,
        "  «id» : _root_.XLS.«bus».«LaneId»\n",
    ] {
        assert!(
            interface.contains(fields),
            "missing:\n{fields}\n{interface}"
        );
    }
    fs::write(
        root.join("Interface.lean"),
        format!(
            r#"{interface}
example (o : Interface.Output) : XLS.bus.Tag := o.tag
example (o : Interface.Output) : XLS.protocol.Tag := o.packet.tag
example (i : Interface.Raw.Input) : BitVec 9 := i.id
"#
        ),
    )?;
    stdout(Command::new(lean).current_dir(root).arg("Interface.lean"))?;
    Ok(())
}

// Verifies: A retained extern uses its library's written alias.
// Catches: Looking up the restored short name in the root module.
#[test]
fn retained_library_extern_uses_its_own_annotation() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(
        root.join("bus.bx"),
        r#"type Tag = u9;
extern block delay(clk, rst, id: Tag) -> u9;
pub block pass(clk, x: u9) -> u9 {
    let y = delay(x);
    y
}
"#,
    )?;
    fs::write(
        root.join("api.bx"),
        "use bus; pub block top(clk, x: u9) -> u9 { let y = bus::pass(x); y }",
    )?;
    let interface = stdout(&mut driver(root, INTERFACE))?;
    assert!(interface.contains("  «id» : _root_.XLS.«bus».«Tag»\n"));
    Ok(())
}

// Verifies: Both libraries' names remain usable in one Lean specification.
// Catches: Import order changing pin order or spelling, including a field
// of a shared result struct, and silently accepting a conflicting pin.
#[test]
#[cfg_attr(not(feature = "lean-tests"), ignore = "requires XLSYNTH_LEAN")]
fn shared_extern_aliases_are_independent_of_import_order() -> Result<()> {
    let lean = std::env::var_os("XLSYNTH_LEAN").context("set XLSYNTH_LEAN")?;
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(root.join("bus.bx"), "pub struct Response<T> { value: T }")?;
    let library = |name: &str, pins: &str| {
        fs::write(
            root.join(format!("{name}.bx")),
            format!(
                r#"use bus;
type Tag = u9;
type Reply = u9;
extern block delay(clk, rst, {pins}) -> bus::Response<Reply>;
pub block pass(clk, x: u9) -> u9 {{
    let y = delay(x, x);
    y.value
}}
"#
            ),
        )
    };
    library("left", "id: Tag, mask: u9")?;
    library("right", "mask: u9, id: Tag")?;
    // Calling both wrappers keeps both declarations in the checked module.
    let generate = |imports: &str| -> Result<String> {
        fs::write(
            root.join("api.bx"),
            format!(
                r#"{imports}
pub block top(clk, x: u9) -> (u9, u9) {{
    let a = left::pass(x);
    let b = right::pass(x);
    (a, b)
}}
"#
            ),
        )?;
        stdout(&mut driver(root, INTERFACE))
    };
    let interface = generate("use left; use right;")?;
    assert_eq!(interface, generate("use right; use left;")?);
    compare_golden_text(&interface, "tests/bx_shared_extern_interface.golden.txt");
    fs::write(
        root.join("Interface.lean"),
        format!(
            r#"{interface}
example (i : Interface.Input) : XLS.left.Tag := i.id
example (i : Interface.Input) : XLS.right.Tag := i.id
example (o : Interface.Output) : XLS.left.Reply := o.value
example (o : Interface.Output) : XLS.right.Reply := o.value
"#
        ),
    )?;
    stdout(Command::new(lean).current_dir(root).arg("Interface.lean"))?;
    library("right", "other: u9, id: Tag")?;
    rejected(
        driver(root, INTERFACE).output()?,
        "conflicting declarations of extern block 'delay'",
    );
    Ok(())
}

// Verifies: Aliases and projections survive BX output flattening.
// Catches: Lost projections or identity conversions on fields and arrays.
#[test]
#[cfg_attr(
    not(feature = "lean-tests"),
    ignore = "requires lean-tests and XLSYNTH_LEAN"
)]
fn bit_aliases_and_reserved_field_names_survive_flattened_outputs() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(
        root.join("api.bx"),
        r#"type VlId = u9;
struct Lane { rec: VlId, casesOn: u2 }
type Answer = (VlId, Lane);
extern block delay(clk, rst, x: Lane, ids: VlId[2]) -> Answer;
"#,
    )?;
    let interface = stdout(&mut driver(root, INTERFACE))?;
    fs::write(
        root.join("Interface.lean"),
        format!(
            r#"{interface}
open Interface
example (x : Input) : XLS.tx.VlId := x.x.rec
example (x : Input) : (encodeInput x).ids = x.ids := rfl
example (x : Raw.Input) : (decodeInput x).ids = x.ids := rfl
example (y : Output) : XLS.tx.VlId := y.out_0
example (y : Output) : BitVec 2 := y.out_1.casesOn
example (x : XLS.tx.Lane) (v : XLS.tx.VlId) (h : x.rec = v) :
    (XlsCodec.Lane.encode x).1 = v := by
  simp only [XlsCodec.Lane.encode, h]
"#
        ),
    )?;
    check_interface(root)
}

// Verifies: A source type can share the spelling of a derived instance.
// Catches: Instance collisions that depend on declaration order.
#[test]
#[cfg_attr(
    not(feature = "lean-tests"),
    ignore = "requires lean-tests and XLSYNTH_LEAN"
)]
fn generated_instances_do_not_take_source_names() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    for declarations in [
        "struct A { x: u8 }\nstruct instReprA { x: u8 }",
        "enum A : u2 { OTHER = 1 }\nenum instReprA : u2 { OTHER = 1 }",
    ] {
        for inputs in ["a: A, b: instReprA", "b: instReprA, a: A"] {
            fs::write(
                root.join("api.bx"),
                format!("{declarations}\nextern block delay(clk, rst, {inputs}) -> A;"),
            )?;
            let mut args = INTERFACE.to_vec();
            args[3] = "network.tx";
            let interface = stdout(&mut driver(root, &args))?;
            let check = if declarations.starts_with("struct") {
                "example (i : Interface.Input) : BitVec 8 := i.a.x"
            } else {
                "example : XLS.network.tx.A := .OTHER"
            };
            fs::write(
                root.join("Interface.lean"),
                format!(
                    r#"{interface}
#synth Repr XLS.network.tx.A
#synth Repr XLS.network.tx.instReprA
example (i : Interface.Input) : XLS.network.tx.instReprA := i.b
#check_failure fun (i : Interface.Input) => (show XLS.network.tx.A from i.b)
{check}
"#
                ),
            )?;
            check_interface(root)?;
        }
    }
    Ok(())
}

fn example(root: &Path) -> Result<()> {
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../xlsynth-lean/examples/block_contract");
    fs::create_dir(root.join("spec"))?;
    fs::create_dir(root.join("proof"))?;
    for file in [
        "contract.bx",
        "caller.bx",
        "delay.ir",
        "pair.bx",
        "spec/Spec.lean",
        "proof/Proof.lean",
    ] {
        fs::copy(source.join(file), root.join(file))?;
    }
    Ok(())
}

fn verify(root: &Path, ir: &str, work: &str, lean: &std::ffi::OsStr) -> Command {
    let mut command = driver(
        root,
        &[
            "bx-verify-ir",
            "contract.bx",
            "--module-name",
            "tx",
            "--extern",
            "delay",
            "--link-ir",
            ir,
            "--spec-dir",
            "spec",
            "--proof-dir",
            "proof",
            "--work-dir",
            work,
            "--lean",
        ],
    );
    command.arg(lean);
    command
}

const VERIFIED: &[&str] = &[
    "--module-name",
    "tx",
    "--verified-contract",
    "contract.json",
];
const MISMATCH: &str = "does not match the verified contract";

fn link(root: &Path, file: &str, top: &str, ir: &str) -> Command {
    driver(root, &["bx2ir", file, "--top", top, "--link-ir", ir])
}

#[test]
fn verified_link_rejects_validity_output_before_reading_inputs() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    // This is deliberately not a contract. Argument parsing must fail first.
    fs::write(root.join("contract.json"), "keep me")?;
    for path in ["rules.json", "contract.json"] {
        let output = link(root, "caller.bx", "caller", "delay.ir")
            .args(VERIFIED)
            .args(["--validity-out", path])
            .output()?;
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(error.contains("--verified-contract"), "{error}");
        assert!(error.contains("--validity-out"), "{error}");
        rejected(output, "cannot be used with");
    }
    assert!(!root.join("rules.json").exists());
    assert_eq!(fs::read_to_string(root.join("contract.json"))?, "keep me");
    Ok(())
}

/// Checking the proof's interface must leave ordinary BX lowering unchanged.
fn check_link(root: &Path, file: &str, top: &str, ir: &str) -> Result<xlsynth_pir::ir::Package> {
    let mut command = link(root, file, top, ir);
    let ordinary = stdout(&mut command)?;
    let verified = stdout(command.args(VERIFIED))?;
    assert_eq!(verified, ordinary);
    let package = xlsynth_pir::ir_parser::Parser::new(&verified).parse_and_validate_package()?;
    assert_eq!(package.get_top_block().context("linked caller")?.name, top);
    Ok(package)
}

// Verifies: A fixed proof follows the declared enum codes on physical pins.
// Catches: Stale children or equal-width ports bound by position.
#[test]
#[cfg_attr(not(feature = "lean-tests"), ignore = "requires XLSYNTH_LEAN")]
fn grant_proof_tracks_the_declared_encodings_and_rejects_a_stale_child() -> Result<()> {
    let lean = std::env::var_os("XLSYNTH_LEAN").context("set XLSYNTH_LEAN")?;
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::create_dir(root.join("spec"))?;
    fs::create_dir(root.join("proof"))?;
    fs::write(
        root.join("spec/Spec.lean"),
        include_str!("fixtures/bx_contract/GrantSpec.lean"),
    )?;
    fs::write(
        root.join("proof/Proof.lean"),
        include_str!("fixtures/bx_contract/GrantProof.lean"),
    )?;
    fs::write(
        root.join("ids.bx"),
        "pub type Tag = u9; pub type Sequence = u9;",
    )?;

    // The child reverses two equal-shaped input ports. The binding must
    // match them by name for both choices of the enum codes.
    for (work, codes, free, dequeue, caller_tag) in [
        ("original", "FREE = 2, DEQUEUE = 3", 2, 3, "ids::Sequence"),
        ("swapped", "FREE = 3, DEQUEUE = 2", 3, 2, "u9"),
    ] {
        let types = format!(
            r#"use ids;
enum GrantKind : u2 {{ IDLE = 0, REWIND = 1, {codes} }}
struct Grant {{ kind: GrantKind, tag: ids::Tag }}
struct Request {{ grant: Grant, valid: bool }}
struct Response {{ chosen: Grant, freed: bool }}
"#
        );
        let contract = format!(
            "{types}extern block delay(clk, rst, request: Request, fallback: Request) -> Response;\n"
        );
        fs::write(root.join("contract.bx"), &contract)?;
        fs::write(
            root.join("child.bx"),
            format!(
                r#"{types}
pub block delay(clk, fallback: Request, request: Request) -> Response {{
    reg freed: bool = false;
    freed := request.valid && (request.grant.kind == GrantKind::FREE);
    Response {{ chosen: fallback.grant, freed }}
}}
"#
            ),
        )?;
        let interface = stdout(&mut driver(
            root,
            &[
                "bx-extern-to-lean",
                "contract.bx",
                "--module-name",
                "tx",
                "--extern",
                "delay",
            ],
        ))?;
        assert_eq!(
            interface.lines().find(|line| line.starts_with("  «tag» :")),
            Some("  «tag» : XLS.«ids».«Tag»")
        );
        let ir = format!("{work}.ir");
        fs::write(
            root.join(&ir),
            stdout(&mut driver(root, &["bx2ir", "child.bx"]))?,
        )?;
        let verified = stdout(&mut verify(root, &ir, work, &lean))?;
        let generated = root.join(work);
        assert_eq!(
            interface,
            fs::read_to_string(generated.join("Interface.lean"))?
        );

        // The proof never sees the expected bit patterns.
        fs::write(
            generated.join("Pins.lean"),
            format!(
                r#"import Target
example : (Binding.input 0 (Spec.sample .FREE)).request = (({free}, 1, ()), 1, ()) := rfl
example : (Binding.input 0 (Spec.sample .DEQUEUE)).request = (({dequeue}, 1, ()), 1, ()) := rfl
"#
            ),
        )?;
        stdout(
            Command::new(&lean)
                .current_dir(&generated)
                .env("LEAN_PATH", &generated)
                .arg("Pins.lean"),
        )?;

        // Link by the resolved tag type even when the caller writes another
        // alias or the underlying u9.
        let caller_contract = contract.replace("ids::Tag", caller_tag);
        fs::write(
            root.join("caller.bx"),
            format!(
                r#"{caller_contract}
pub block caller(clk, x: Request, y: Request) -> Response {{
    let result = delay(x, y);
    result
}}
"#
            ),
        )?;
        if work == "swapped" {
            // Both codes fit in two bits. Ordinary linking accepts this caller
            // with the original child, but the original contract no longer
            // fits.
            let mut stale = link(root, "caller.bx", "caller", "original.ir");
            stdout(&mut stale)?;
            rejected(stale.args(VERIFIED).output()?, MISMATCH);
            rejected(verify(root, "original.ir", "stale", &lean).output()?, "rfl");
        }
        fs::write(root.join("contract.json"), verified)?;
        check_link(root, "caller.bx", "caller", &ir)?;
    }
    Ok(())
}

// Negative test: Reject unsupported IR before invoking Lean.
#[test]
fn unsupported_implementations_fail_before_proof_compilation() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    example(root)?;
    let ir = fs::read_to_string(root.join("delay.ir"))?;
    let unused = std::ffi::OsStr::new("no-lean");
    rejected(
        verify(root, "delay.ir", "work", unused)
            .args(["--clock-reset", "sync_high_v1"])
            .output()?,
        "unexpected argument '--clock-reset'",
    );
    let assertion = ir.replace(
        "  out: ()",
        r#"  tok: token = literal(value=token, id=11)
  checked: token = assert(tok, clear, message="unexpected data cycle", label="check", id=12)
  out: ()"#,
    );
    let promise = ir.replace(
        "  ret selected: bits[8] = identity(a, id=3)",
        "  arr: bits[8][1] = array(a, id=11)\n  ret selected: bits[8] = array_index(arr, indices=[b], assumed_in_bounds=true, id=3)",
    );
    for (invalid, reason) in [
        (
            ir.replace("active_low=false", "active_low=true"),
            "active_low=true",
        ),
        (
            ir.replace("asynchronous=false", "asynchronous=true"),
            "asynchronous=true",
        ),
        (assertion, "do not yet cover assertions"),
        (promise, "do not yet cover assumed_in_bounds"),
    ] {
        fs::write(root.join("invalid.ir"), invalid)?;
        rejected(verify(root, "invalid.ir", "work", unused).output()?, reason);
    }
    // Matching widths alone cannot identify the selected child's data pins.
    fs::write(
        root.join("contract.bx"),
        "extern block delay(clk, rst, z: u8, y: u8) -> u8;",
    )?;
    rejected(
        verify(root, "delay.ir", "work", unused).output()?,
        "no data input named 'z'",
    );
    Ok(())
}

/// A second caller can reach the same child through two imported declarations.
/// Either declaration alone would suffice for physical linking.
fn check_imported_callers(root: &Path) -> Result<()> {
    let wrapper = r#"extern block delay(clk, rst, x: u8, y: u8) -> u8;
pub block apply(clk, x: u8, y: u8) -> u8 {
    let result = delay(x, y);
    result
}
"#;
    fs::write(root.join("left.bx"), wrapper)?;
    fs::write(root.join("right.bx"), wrapper)?;
    fs::write(
        root.join("second.bx"),
        r#"use left;
use right;
pub block second(clk, x: u8, y: u8) -> (u8, u8) {
    let a = left::apply(x, y);
    let b = right::apply(y, x);
    (a, b)
}
pub block unrelated(clk, x: u8) -> u8 {
    reg saved: u8 = u8:0;
    saved := x;
    saved
}
"#,
    )?;
    check_link(root, "second.bx", "second", "delay.ir")?;

    // The child is present in the package but unreachable from this top.
    let mut unrelated = link(root, "second.bx", "unrelated", "delay.ir");
    stdout(&mut unrelated)?;
    rejected(unrelated.args(VERIFIED).output()?, "must instantiate");

    // Changing the signedness of one result preserves all physical pins.
    // Check both orders to catch a linker that checks only the first or last.
    let signed = r#"extern block delay(clk, rst, x: u8, y: u8) -> s8;
pub block apply(clk, x: u8, y: u8) -> u8 {
    let result = delay(x, y);
    result as u8
}
"#;
    for (left, right) in [(wrapper, signed), (signed, wrapper)] {
        fs::write(root.join("left.bx"), left)?;
        fs::write(root.join("right.bx"), right)?;
        let mut mixed = link(root, "second.bx", "second", "delay.ir");
        stdout(&mut mixed)?;
        rejected(mixed.args(VERIFIED).output()?, MISMATCH);
    }
    Ok(())
}

// Verifies: One child proof supports multiple parents and register layouts.
// Catches: Requiring unrelated implementations, conflicting externs or
// unchecked helpers.
#[test]
#[cfg_attr(not(feature = "lean-tests"), ignore = "requires XLSYNTH_LEAN")]
fn standalone_proof_covers_the_child_and_its_helpers_for_multiple_callers() -> Result<()> {
    let lean = std::env::var_os("XLSYNTH_LEAN").context("set XLSYNTH_LEAN")?;
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    example(root)?;
    // Both packages implement delay. Neither needs to implement other.
    let contract = fs::read_to_string(root.join("contract.bx"))?;
    fs::write(
        root.join("contract.bx"),
        format!("extern block other(clk, rst, x: u8) -> u8;\n{contract}"),
    )?;
    fs::write(
        root.join("pair.ir"),
        stdout(&mut driver(root, &["bx2ir", "pair.bx"]))?,
    )?;

    // The same spec and proof work with either private register layout.
    for (ir, work) in [("pair.ir", "pair"), ("delay.ir", "single")] {
        let verified = stdout(&mut verify(root, ir, work, &lean))?;
        fs::write(root.join("contract.json"), verified)?;
        let linked = check_link(root, "caller.bx", "caller", ir)?;
        let caller = linked.get_top_block().context("linked caller")?;
        assert_eq!(caller.instantiations[0].block, "delay");
        if ir == "delay.ir" {
            check_imported_callers(root)?;
            for flag in [
                "--source-positions",
                "--source-map-out=map.json",
                "--reset-active-low",
                "--reset-asynchronous",
            ] {
                let mut command = link(root, "caller.bx", "caller", ir);
                let reason = if flag.starts_with("--source") {
                    "--verified-contract"
                } else {
                    "active-high reset"
                };
                rejected(command.args(VERIFIED).arg(flag).output()?, reason);
            }
            assert!(!root.join("map.json").exists());
            rejected(
                link(root, "caller.bx", "caller", ir)
                    .args([
                        "--module-name",
                        "bad..root",
                        "--verified-contract",
                        "contract.json",
                    ])
                    .output()?,
                "invalid BX module name",
            );
        }
        // BX imports the package through libxls, which can reorder independent
        // nodes. Use that same serialization for the standalone PIR reader.
        let source = fs::read_to_string(root.join(ir))?;
        let package = xlsynth::IrPackage::parse_ir(&source, None)?;
        fs::write(root.join("candidate.ir"), package.to_string())?;
        let extracted = stdout(&mut driver(
            root,
            &["ir-block-to-lean", "candidate.ir", "--top", "delay"],
        ))?;
        assert_eq!(
            extracted,
            fs::read_to_string(root.join(work).join("HW.lean"))?
        );
    }

    // Changing only the helper still links. The old proof must fail even
    // with a genuine object from the successful run beside its source.
    fs::copy(
        root.join("single/Proof.olean"),
        root.join("proof/Proof.olean"),
    )?;
    let ir = fs::read_to_string(root.join("delay.ir"))?;
    fs::write(
        root.join("wrong.ir"),
        ir.replace("identity(a,", "identity(b,"),
    )?;
    stdout(&mut link(root, "caller.bx", "caller", "wrong.ir"))?;
    rejected(verify(root, "wrong.ir", "changed", &lean).output()?, "rfl");

    fs::write(
        root.join("proof/Proof.lean"),
        "import Target\naxiom fake : Target.Satisfies\ntheorem Proof.satisfies : Target.Satisfies := fake\n",
    )?;
    rejected(
        verify(root, "delay.ir", "axiom", &lean).output()?,
        "unverified axiom",
    );
    fs::write(root.join("proof/Spec.lean"), "def Spec.Holds := True\n")?;
    rejected(
        verify(root, "delay.ir", "override", &lean).output()?,
        "collides",
    );
    Ok(())
}
