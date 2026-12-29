// SPDX-License-Identifier: Apache-2.0
#![cfg(feature = "with-z3-binary-test")]
use std::fmt::Write;
use xlsynth_pir::{
    ir::{NodePayload, Package},
    ir_parser::Parser,
    ir_verify::verify_package,
};
use xlsynth_pir_opt::passes::ir_form_maps::form_maps;
use xlsynth_prover::prover::{SolverChoice, prover_for_choice, types::EquivResult};

fn map_count(package: &Package) -> usize {
    package
        .get_top_fn()
        .unwrap()
        .nodes
        .iter()
        .filter(|n| matches!(n.payload, NodePayload::Map { .. }))
        .count()
}

#[test]
fn prove_two_waves_and_catch_a_swapped_lane() {
    let before = r#"package parallel
fn mix(x: bits[13] id=1, b: bits[7] id=2, unused: bits[5] id=3) -> bits[13] {
  c: bits[13] = sign_ext(b, new_bit_count=13, id=4)
  ret s: bits[13] = add(x, c, id=5)
}
top fn main(x: bits[13] id=6, y: bits[13] id=7, u: bits[7] id=8, v: bits[7] id=9, z: bits[5] id=10) -> bits[26] {
  a: bits[13] = invoke(x,u,z,to_apply=mix,id=11)
  inv: bits[13] = not(a,id=12)
  c: bits[13] = invoke(inv,v,z,to_apply=mix,id=13)
  b: bits[13] = invoke(y,v,z,to_apply=mix,id=14)
  d: bits[13] = invoke(b,u,z,to_apply=mix,id=15)
  ret out: bits[26] = concat(c,d,id=16)
}"#;
    let package = Parser::new(before).parse_and_validate_package().unwrap();
    // The IR finishes a lane before starting the next. We can still map
    // a with b, then c with d. The intervening not must stay between maps.
    let mut package = form_maps(&package, "main", 2, |_| true).unwrap().unwrap();
    assert_eq!(map_count(&package), 2);
    verify_package(&package).unwrap();
    let prover = prover_for_choice(SolverChoice::Z3Binary, None);
    assert_eq!(
        prover.prove_ir_pkg_text_equiv(before, &package.to_string(), None),
        EquivResult::Proved
    );
    let top = package.get_top_fn_mut().unwrap();
    let first = top
        .nodes
        .iter_mut()
        .find_map(|n| {
            if let NodePayload::Array(a) = &mut n.payload {
                Some(a)
            } else {
                None
            }
        })
        .unwrap();
    // Swapping two rows keeps the IR well typed but feeds not(b) to c
    // and a to d. The prover should find inputs that expose the mix-up.
    first.swap(0, 1);
    verify_package(&package).unwrap();
    assert!(matches!(
        prover.prove_ir_pkg_text_equiv(before, &package.to_string(), None),
        EquivResult::Disproved { .. }
    ));
}

#[test]
fn prove_a_full_word_plus_three_elements() {
    let mut before = String::from(
        r#"package tail
fn mix(x: bits[7] id=1, b: bits[5] id=2) -> bits[7] {
  c: bits[7] = sign_ext(b, new_bit_count=7, id=3)
  ret add.4: bits[7] = add(x, c, id=4)
}
top fn main(xs: bits[7][67] id=5, b: bits[5] id=6) -> bits[7][67] {
"#,
    );
    let mut results = Vec::new();
    for i in 0..67 {
        let id = 3 * i + 7;
        writeln!(before, "  k{i}: bits[7] = literal(value={i}, id={id})").unwrap();
        writeln!(
            before,
            "  x{i}: bits[7] = array_index(xs, indices=[k{i}], id={})",
            id + 1
        )
        .unwrap();
        writeln!(
            before,
            "  y{i}: bits[7] = invoke(x{i}, b, to_apply=mix, id={})",
            id + 2
        )
        .unwrap();
        results.push(format!("y{i}"));
    }
    writeln!(
        before,
        "  ret all: bits[7][67] = array({}, id=208)\n}}",
        results.join(", ")
    )
    .unwrap();
    let package = Parser::new(&before).parse_and_validate_package().unwrap();
    let package = form_maps(&package, "main", 64, |_| true).unwrap().unwrap();
    assert_eq!(map_count(&package), 1);
    verify_package(&package).unwrap();
    let prover = prover_for_choice(SolverChoice::Z3Binary, None);
    assert_eq!(
        prover.prove_ir_pkg_text_equiv(&before, &package.to_string(), None),
        EquivResult::Proved
    );
}
