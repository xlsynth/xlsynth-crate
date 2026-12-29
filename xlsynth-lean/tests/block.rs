// SPDX-License-Identifier: Apache-2.0

//! Public block emission contracts, including port and sequential semantics.

#[path = "common/block_project.rs"]
mod block_project;

use block_project::compile_project;

use xlsynth_lean::LeanModuleName;
use xlsynth_lean::block::{emit, select_block, write_to};
#[cfg(feature = "lean-tests")]
use xlsynth_lean::export_ir_function;
use xlsynth_pir::ir::Package;
use xlsynth_pir::ir_parser::Parser;
#[cfg(feature = "lean-tests")]
use xlsynth_pir::{
    IrValue,
    block_eval::{BlockEvaluator, RegisterInit},
    ir_eval::eval_fn_in_package_value,
};

const BLOCK: &str = include_str!("fixtures/block_step.ir");

/// Elaborate the shared renderer golden and execute its call and array-update
/// guards.
#[cfg(feature = "lean-tests")]
#[test]
fn shared_helpers_and_caller_operands_elaborate() {
    let directory = tempfile::tempdir().unwrap();
    let client = directory.path().join("Example.lean");
    std::fs::write(&client, include_str!("goldens/shared_helpers.lean")).unwrap();
    compile_project(directory.path(), [client]).unwrap();
}

/// Compiles the top block as `XlsBlock`, then checks a client that imports it.
fn check_block(package: &Package, client: &str) {
    check_block_in(package, "XlsBlock", client);
}

/// Compile the named block module and a separate Lean client that imports it.
fn check_block_in(package: &Package, module: &str, client: &str) {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let name = LeanModuleName::new(module).unwrap();
    let block = write_to(package, package.get_top_block().unwrap(), &name, root).unwrap();
    let proof = root.join("Client.lean");
    std::fs::write(&proof, format!("import {module}\n{client}")).unwrap();
    compile_project(root, [block, proof]).unwrap();
}

// Verifies: Each indexed dimension contributes one Lean vector operation.
// Catches: Repeating earlier array reads in a fallback or nested update.
#[test]
fn multidimensional_array_operations_emit_each_level_once() {
    let rank = 10;
    let array_type = format!("bits[8]{}", "[1]".repeat(rank));
    let indices = vec!["i"; rank].join(", ");
    let package = Parser::new(&format!(
        "package arrays
top block arrays(a: {array_type}, i: bits[1], v: bits[8], read: bits[8], written: {array_type}) {{
  a: {array_type} = input_port(name=a, id=1)
  i: bits[1] = input_port(name=i, id=2)
  v: bits[8] = input_port(name=v, id=3)
  element: bits[8] = array_index(a, indices=[{indices}], id=4)
  updated: {array_type} = array_update(a, v, indices=[{indices}], id=5)
  read: () = output_port(element, name=read, id=6)
  written: () = output_port(updated, name=written, id=7)
}}"
    ))
    .parse_and_validate_package()
    .unwrap();
    let source = emit(&package, package.get_top_block().unwrap()).unwrap();
    let read = source
        .lines()
        .find(|line| line.contains("_element :"))
        .unwrap();
    let write = source
        .lines()
        .find(|line| line.contains("_updated :"))
        .unwrap();
    assert_eq!(read.matches("IR.arrayIndex").count(), rank);
    assert_eq!(write.matches("IR.arrayIndex").count(), 0);
    assert_eq!(write.matches("IR.arrayModify").count(), rank);
}

// Verifies: Raw emission preserves old outputs, simultaneous writes, and
// assertions. Catches: Port adaptation that changes clock-step semantics or
// drops assertions.
#[test]
fn raw_step_preserves_old_outputs_simultaneous_writes_and_disconnected_assertions() {
    let package = Parser::new(BLOCK).parse_and_validate_package().unwrap();
    let source = emit(&package, package.get_top_block().unwrap()).unwrap();
    // The golden reads output/a and next/b from old_a, next/a from old_b,
    // gives reset precedence over enable, and retains the unused assertion.
    // The checked-in fixture's license is metadata, not generated user text.
    let golden = include_str!("fixtures/block_step.lean")
        .strip_prefix("-- SPDX-License-Identifier: Apache-2.0\n\n")
        .unwrap();
    pretty_assertions::assert_eq!(source, golden);
    let directory = tempfile::tempdir().unwrap();
    let name = LeanModuleName::new("Swap").unwrap();
    let written = write_to(
        &package,
        package.get_top_block().unwrap(),
        &name,
        directory.path(),
    )
    .unwrap();
    assert_eq!(written, directory.path().join("Swap.lean"));
    assert_eq!(
        std::fs::read_to_string(written).unwrap(),
        golden.replace("XlsBlock", "«Swap»")
    );
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
}

#[cfg(feature = "lean-tests")]
#[test]
fn evaluates_swap_reset_and_disconnected_assertion_in_lean() {
    let package = Parser::new(BLOCK).parse_and_validate_package().unwrap();
    check_block(
        &package,
        r#"
open XlsBlock
def sample (rst en : BitVec 1) :=
  let v := eval { a := 2, b := 3 } { rst := rst, en := en }
  (v.output.out, v.next.a, v.next.b, v.assertions.checked)
example : sample 1 1 = (2, 3, 2, true) := by decide
example : sample 0 1 = (2, 1, 2, true) := by decide
example : sample 1 0 = (2, 2, 2, false) := by decide
"#,
    );
}

// Verifies: Lean can check a RAM reset at its default work limit.
// Catches: Expanding every row in full or losing a distinct row while sharing.
#[cfg(feature = "lean-tests")]
#[test]
fn checks_large_ram_reset_and_preserves_distinct_rows() {
    let mut bytes = ["7"; 48];
    bytes[47] = "9";
    let row = format!("[{}]", bytes.join(", "));
    let rows = vec![row; 512].join(", ");
    let ty = "(bits[8][48][512], (bits[8], bits[8])[3])";
    let package = Parser::new(&format!(
        r#"package ram
top block ram(clk: clock, rst: bits[1], out: {ty}) {{
  #![reset(port="rst", asynchronous=false, active_low=true)]
  reg image({ty}, reset_value=([{rows}], [(2, 4), (2, 5), (2, 4)]))
  rst: bits[1] = input_port(name=rst, id=1)
  old: {ty} = register_read(register=image, id=2)
  write: () = register_write(old, register=image, reset=rst, id=3)
  out: () = output_port(old, name=out, id=4)
}}"#
    ))
    .parse_and_validate_package()
    .unwrap();
    check_block(
        &package,
        r#"
open XlsBlock
def cleared := (eval { image := default } { rst := 0 }).next.image
#guard cleared.1[0][0] == 7 && cleared.1[511][47] == 9
#guard cleared.2.1[0].2.1 == 4 && cleared.2.1[1].2.1 == 5 && cleared.2.1[2].2.1 == 4
example (q : State) : (eval q { rst := 1 }).next.image = q.image := rfl
"#,
    );
}

// Verifies: Distinct callbacks reach a nested helper and the next block
// segment. Catches: Hard-wired raw calls or swapped callbacks across a segment
// cut.
#[cfg(feature = "lean-tests")]
#[test]
fn raw_block_can_supply_a_different_nested_callee() {
    use std::fmt::Write;

    let mut ir = String::from(
        r#"package calls
fn inc(x: bits[8] id=1) -> bits[8] {
  one: bits[8] = literal(value=1, id=2)
  ret plus_one: bits[8] = add(x, one, id=3)
}
fn twice(x: bits[8] id=4) -> bits[8] {
  first: bits[8] = invoke(x, to_apply=inc, id=5)
  ret second: bits[8] = invoke(first, to_apply=inc, id=6)
}
top block pipeline(x: bits[8], out: bits[8]) {
  x: bits[8] = input_port(name=x, id=7)
  v0: bits[8] = invoke(x, to_apply=twice, id=8)
"#,
    );
    // An even number of complements is the identity and crosses the 160-op cut.
    for i in 1..=160 {
        writeln!(ir, "  v{i}: bits[8] = not(v{}, id={})", i - 1, i + 8).unwrap();
    }
    ir.push_str("  result: bits[8] = invoke(v160, to_apply=inc, id=169)\n  out: () = output_port(result, name=out, id=170)\n}");
    let package = Parser::new(&ir).parse_and_validate_package().unwrap();
    check_block(
        &package,
        r#"
open XlsBlock
#guard (eval {} { x := 10 }).output.out == 13
#guard (evalWith (Bodies.twice (fun n => n + 3)) (fun n => n * 2) {} { x := 10 }).output.out == 32
"#,
    );
}

// Verifies: A disconnected assertion tracks its input across a cut.
// Catches: Dropping a live predicate because no output or register uses it.
#[cfg(feature = "lean-tests")]
#[test]
fn segmented_raw_eval_keeps_disconnected_assertion_activation() {
    use std::fmt::Write;

    let mut ir = String::from(
        r#"package flags
top block flags(flag: bits[1], v0: bits[8], out: bits[8]) {
  flag: bits[1] = input_port(name=flag, id=1)
  v0: bits[8] = input_port(name=v0, id=2)
  active: bits[1] = not(flag, id=3)
  tok: token = literal(value=token, id=4)
  checked: token = assert(tok, active, message="flag set", label="flag", id=5)
"#,
    );
    // Only the assertion uses active. Its public result needs the predicate
    // after the independent data path has crossed the cut.
    for i in 1..=160 {
        writeln!(ir, "  v{i}: bits[8] = not(v{}, id={})", i - 1, i + 5).unwrap();
    }
    ir.push_str("  out: () = output_port(v160, name=out, id=166)\n}");
    let package = Parser::new(&ir).parse_and_validate_package().unwrap();
    check_block(
        &package,
        r#"
open XlsBlock
#guard (assertions {} {flag := 0, v0 := 0}).checked
#guard !(assertions {} {flag := 1, v0 := 0}).checked
"#,
    );
}

#[cfg(feature = "lean-tests")]
#[test]
fn lowering_carry_preserves_source_identity_and_port_order() {
    let package = Parser::new(
        r#"package adder
file_number 0 "adder.x"
top block adder(rhs: bits[4], cin: bits[1], lhs: bits[4], copied: bits[4], cout: bits[1]) {
  lhs: bits[4] = input_port(name=lhs, id=1)
  rhs: bits[4] = input_port(name=rhs, id=2)
  cin: bits[1] = input_port(name=cin, id=3)
  carry: bits[1] = ext_carry_out(lhs, rhs, cin, id=40, pos=[(0,2,3)])
  cout: () = output_port(carry, name=cout, id=41)
  copied: () = output_port(rhs, name=copied, id=42)
}"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let source = emit(&package, package.get_top_block().unwrap()).unwrap();
    assert!(
        source
            .lines()
            .any(|line| line.contains("node carry [id=40,") && line.contains("adder.x:3:4")),
        "missing source identity for the lowered carry:\n{source}"
    );

    // Positional construction and matching use the port list in the block
    // header. Both inputs and outputs appear in a different order in the body.
    check_block(
        &package,
        r#"
open XlsBlock
def outputs (cin : BitVec 1) :=
  let ⟨copied, cout⟩ := observe {} (Input.Constructors.mk 3 cin 12)
  (copied, cout)
example : outputs 0 = (3, 0) := by decide
example : outputs 1 = (3, 1) := by decide
"#,
    );
}

#[cfg(feature = "lean-tests")]
#[test]
fn indexes_array_literal_of_tuples_with_zero_width_field() {
    let package = Parser::new(
        r#"package lookup
top block lookup(i: bits[2], y: (bits[0], bits[4])) {
  i: bits[2] = input_port(name=i, id=1)
  values: (bits[0], bits[4])[2] = literal(value=[(0, 2), (0, 9)], id=2)
  selected: (bits[0], bits[4]) = array_index(values, indices=[i], id=3)
  y: () = output_port(selected, name=y, id=4)
}"#,
    )
    .parse_and_validate_package()
    .unwrap();
    check_block(
        &package,
        r#"
open XlsBlock
example : (observe {} { i := 0 }).y = (0#0, 2#4, ()) := by decide
example : (observe {} { i := 3 }).y = (0#0, 9#4, ()) := by decide
"#,
    );
}

#[cfg(feature = "lean-tests")]
#[test]
fn shifts_and_gates_use_qualified_library_names() {
    let package = Parser::new(
        r#"package offsets
top block offsets(amount: bits[64], enable: bits[1], result: (bits[5], bits[3])) {
  amount: bits[64] = input_port(name=amount, id=1)
  enable: bits[1] = input_port(name=enable, id=2)
  input: bits[5] = literal(value=13, id=3)
  shifted: bits[5] = shll(input, amount, id=4)
  slice: bits[3] = dynamic_bit_slice(input, amount, width=3, id=5)
  pair: (bits[5], bits[3]) = tuple(shifted, slice, id=6)
  gated: (bits[5], bits[3]) = gate(enable, pair, id=7)
  result: () = output_port(gated, name=result, id=8)
}"#,
    )
    .parse_and_validate_package()
    .unwrap();
    check_block(
        &package,
        r#"
open XlsBlock
#guard (observe {} { amount := 1, enable := 1 }).result == (26#5, 6#3, ())
#guard (observe {} { amount := 1, enable := 0 }).result == (0#5, 0#3, ())
#guard (observe {} { amount := 1152921504606846976, enable := 1 }).result == (0#5, 0#3, ())
"#,
    );
}

// Verifies: Dotted-module clients can use source names on all four records.
// Catches: Fields hiding record types or calls missing the renamed helper.
#[cfg(feature = "lean-tests")]
#[test]
fn raw_projections_keep_lean_generated_member_names() {
    let package = Parser::new(
        r#"package ports
fn _root_(x: bits[1] id=10) -> bits[1] {
  ret inverted: bits[1] = not(x, id=11)
}
top block ports(clk: clock, Input: bits[1], recOn: bits[1], rec: bits[1]) {
  #![reset(port="recOn", asynchronous=false, active_low=false)]
  reg noConfusion(bits[1], reset_value=1)
  reg b(bits[1])
  Input: bits[1] = input_port(name=Input, id=2)
  recOn: bits[1] = input_port(name=recOn, id=1)
  en: bits[1] = invoke(Input, to_apply=_root_, id=12)
  current: bits[1] = register_read(register=noConfusion, id=3)
  old_b: bits[1] = register_read(register=b, id=9)
  tok: token = literal(value=token, id=4)
  ctorIdx: token = assert(tok, en, message="enabled", label="enabled", id=5)
  set_current: () = register_write(en, register=noConfusion, reset=recOn, id=6)
  save_old: () = register_write(current, register=b, id=7)
  rec: () = output_port(current, name=rec, id=8)
}"#,
    )
    .parse_and_validate_package()
    .unwrap();
    check_block_in(
        &package,
        "Generated.Counter",
        r#"
open Generated.Counter
example (rst en : BitVec 1) :
    let x : Input := ⟨en, rst⟩
    (x.recOn, x.Input) = (rst, en) := rfl
example (q : State) (x : Input) : (observe q x).rec = q.noConfusion := rfl
example (q : State) (x : Input) : (step q x).b = q.noConfusion := rfl
example (q : State) (x : Input) : (eval q x).assertions.ctorIdx = (BitVec.not x.Input == 1) := rfl
example (q : State) (x : Input) : (reset q x).next.noConfusion = 1 := rfl
"#,
    );
}

// A port named mk must remain distinct from the constructor and from ports
// with trailing underscores when proofs construct and observe an input.
#[test]
#[cfg_attr(
    not(feature = "lean-tests"),
    ignore = "requires lean-tests and XLSYNTH_LEAN"
)]
fn qualified_constructors_preserve_port_projections() {
    let package = Parser::new(
        r#"package ports

top block ports(mk: bits[1], mk_: bits[1], mk__: bits[1], rec_: bits[1], result: bits[1]) {
  mk: bits[1] = input_port(name=mk, id=1)
  mk_: bits[1] = input_port(name=mk_, id=2)
  mk__: bits[1] = input_port(name=mk__, id=3)
  rec_: bits[1] = input_port(name=rec_, id=4)
  result: () = output_port(mk_, name=result, id=5)
}"#,
    )
    .parse_and_validate_package()
    .unwrap();
    check_block(
        &package,
        r#"
open XlsBlock
example (a b c d : BitVec 1) :
    let x := Input.Constructors.mk a b c d
    (x.mk, x.mk_, x.mk__, x.rec_) = (a, b, c, d) := rfl
example (q : State) (x : Input) : (observe q x).result = x.mk_ := rfl
#check State.Constructors.mk
#check Output.Constructors.mk
#check Assertions.Constructors.mk
#check Evaluation.Constructors.mk
"#,
    );
}

// Verifies: Lean and PIR combine both selected tuple cases field by field.
// Catches: Dropping a selected case or reversing the generated case order.
#[cfg(feature = "lean-tests")]
#[test]
fn tuple_one_hot_select_agrees_with_pir_for_functions_and_blocks() {
    let package = Parser::new(
        r#"package selection
fn select_pair(s: bits[2] id=1, a: (bits[4], bits[4]) id=2, b: (bits[4], bits[4]) id=3) -> (bits[4], bits[4]) {
  ret chosen: (bits[4], bits[4]) = one_hot_sel(s, cases=[a, b], id=4)
}
top block select_ports(s: bits[2], a: (bits[4], bits[4]), b: (bits[4], bits[4]), y: (bits[4], bits[4])) {
  s: bits[2] = input_port(name=s, id=5)
  a: (bits[4], bits[4]) = input_port(name=a, id=6)
  b: (bits[4], bits[4]) = input_port(name=b, id=7)
  chosen: (bits[4], bits[4]) = one_hot_sel(s, cases=[a, b], id=8)
  y: () = output_port(chosen, name=y, id=9)
}
block swap_cases(s: bits[2], a: (bits[4], bits[4]), b: (bits[4], bits[4]), y: (bits[4], bits[4])) {
  s: bits[2] = input_port(name=s, id=10)
  a: (bits[4], bits[4]) = input_port(name=a, id=11)
  b: (bits[4], bits[4]) = input_port(name=b, id=12)
  chosen: (bits[4], bits[4]) = one_hot_sel(s, cases=[b, a], id=13)
  y: () = output_port(chosen, name=y, id=14)
}"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let args = [
        "bits[2]:3",
        "(bits[4]:1, bits[4]:2)",
        "(bits[4]:4, bits[4]:8)",
    ]
    .map(|s| IrValue::parse_typed(s).unwrap())
    .to_vec();
    // Both selector bits are set, so the result ORs the cases field by field.
    let expected = IrValue::parse_typed("(bits[4]:5, bits[4]:10)").unwrap();
    let pir_function = package.get_fn("select_pair").unwrap();
    assert_eq!(
        eval_fn_in_package_value(&package, pir_function, &args),
        expected
    );
    let pir_block = BlockEvaluator::prepare(&package, "select_ports").unwrap();
    let state = pir_block.initial_state(RegisterInit::AllZeros).unwrap();
    assert_eq!(
        pir_block.step(&state, &args).unwrap().outputs.as_slice(),
        std::slice::from_ref(&expected)
    );

    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    for (block, module) in [
        ("select_ports", "Generated.Select"),
        ("swap_cases", "Generated.Swap"),
    ] {
        write_to(
            &package,
            package.get_block(block).unwrap(),
            &LeanModuleName::new(module).unwrap(),
            root,
        )
        .unwrap();
    }
    let module = LeanModuleName::new("Generated.Selection").unwrap();
    let function = export_ir_function(&package, Some("select_pair"), &module).unwrap();
    let function = function.write_to(root).unwrap();
    let client = root.join("Client.lean");
    std::fs::write(
        &client,
        r#"import XlsynthLean.IR
import Generated.Selection
import Generated.Select
import Generated.Swap

abbrev Pair4 := BitVec 4 × BitVec 4 × Unit

-- A proof can use library operations absent from every generated model.
example : XlsynthLean.IR.arrayIndex (#[2#4, 9#4].toVector) 3 = 9#4 := by decide

def selected (s : BitVec 2) (a b : Pair4) := XlsynthLean.IR.oneHotSel s #[a, b]
example (s : BitVec 2) (a b : Pair4) :
    Generated.Selection.eval s a b = selected s a b := rfl
example (s : BitVec 2) (a b : Pair4) :
    (Generated.Select.observe {} ⟨s, a, b⟩).y = selected s a b := rfl
example (s : BitVec 2) (a b : Pair4) :
    (Generated.Swap.observe {} ⟨s, a, b⟩).y = selected s b a := rfl
example : selected 3 (1, 2, ()) (4, 8, ()) = (5, 10, ()) := by decide
"#,
    )
    .unwrap();
    compile_project(
        root,
        [
            function,
            root.join("Generated/Select.lean"),
            root.join("Generated/Swap.lean"),
            client,
        ],
    )
    .unwrap();
}

// Verifies: Named, top, and sole-block selection, including invalid choices.
#[test]
fn selects_top_or_explicit_block_and_reports_ambiguity() {
    let another = BLOCK
        .split_once("top block")
        .unwrap()
        .1
        .replace("swap(", "other(")
        .replace("id=", "id=10");
    let multiple = format!("{BLOCK}\nblock{another}");
    let with_top = Parser::new(&multiple).parse_and_validate_package().unwrap();
    assert_eq!(select_block(&with_top, None).unwrap().name, "swap");
    assert_eq!(
        select_block(&with_top, Some("other")).unwrap().name,
        "other"
    );
    assert!(select_block(&with_top, Some("missing")).is_err());
    let ambiguous = Parser::new(&multiple.replace("top block", "block"))
        .parse_and_validate_package()
        .unwrap();
    assert!(select_block(&ambiguous, None).is_err());
    let sole = Parser::new(&BLOCK.replace("top block", "block"))
        .parse_and_validate_package()
        .unwrap();
    assert_eq!(select_block(&sole, None).unwrap().name, "swap");
}

// A same-named block from a different package would use the wrong file table.
#[test]
fn emission_rejects_block_from_another_package() {
    let original = Parser::new(BLOCK).parse_and_validate_package().unwrap();
    let copy = original.clone();
    let error = emit(&original, copy.get_top_block().unwrap()).unwrap_err();
    assert!(error.to_string().contains("does not belong to package"));
}

// Negative test: Unsupported resets and operations return contextual emission
// errors.
#[test]
fn emission_rejects_an_open_inout_port() {
    let package = Parser::new(
        r#"package pads
top block cell(io: bits[1]) {
  ext_inout_net isolated(bits[1])
  contact: () = ext_inout_port(name=io, net=isolated, id=1)
}
block ordinary() {}
"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let error = emit(&package, package.get_top_block().unwrap()).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Lean block emission: ext_inout_net 'isolated' in 'cell' requires block-to-Verilog codegen"
    );
    emit(&package, package.get_block("ordinary").unwrap()).unwrap();
}

#[test]
fn emission_rejects_asynchronous_reset_and_unsupported_operations() {
    let asynchronous = Parser::new(&BLOCK.replace("asynchronous=false", "asynchronous=true"))
        .parse_and_validate_package()
        .unwrap();
    let error = emit(&asynchronous, asynchronous.get_top_block().unwrap()).unwrap_err();
    assert!(format!("{error:#}").contains("asynchronous reset"));
    let unsupported = BLOCK
        .replace(
            "package swap",
            "package swap\n\nfile_number 0 \"counter.x\"",
        )
        .replace(
            "  out: ()",
            "  hit: () = cover(en, label=\"hit\", id=10, pos=[(0,1,2)])\n  out: ()",
        );
    let unsupported = Parser::new(&unsupported)
        .parse_and_validate_package()
        .unwrap();
    let error = emit(&unsupported, unsupported.get_top_block().unwrap()).unwrap_err();
    assert!(format!("{error:#}").contains("unsupported Lean operation cover"));
    assert!(format!("{error:#}").contains("counter.x:2:3"));
}
