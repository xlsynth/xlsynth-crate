// SPDX-License-Identifier: Apache-2.0

//! Inputs to ir-fn-lean-prepare and ir-fn-lean-check. Keep the proof text
//! fixed as the distance between the calls grows.

use std::fmt::Write as _;

use anyhow::{Result, ensure};

/// One package supplies both selected entrypoints. The proof imports Target.
pub struct Proof {
    pub ir: String,
    pub lhs: String,
    pub rhs: String,
    pub source: String,
    pub theorem: &'static str,
    pub expect_failure: bool,
}

/// Builds a call workload, returning `None` for other families.
/// Fixed fixtures require size zero. Other sizes count live computations
/// in the left entrypoint, excluding parameters, dead calls and callee bodies.
pub fn make(family: &str, size: usize) -> Result<Option<Proof>> {
    let proof = match family {
        "route-control" => {
            ensure!(size == 0, "{family} requires size 0");
            Proof {
                ir: include_str!("../../tests/fixtures/decomposition/route.ir").into(),
                lhs: "twice".into(),
                rhs: "reference".into(),
                source: include_str!("../../tests/fixtures/decomposition/RouteProof.lean").into(),
                theorem: "RouteProof.equivalent",
                expect_failure: false,
            }
        }
        "duplicates-control" => {
            ensure!(size == 0, "{family} requires size 0");
            Proof {
                ir: include_str!("../../tests/fixtures/decomposition/duplicates.ir").into(),
                lhs: "both".into(),
                rhs: "both".into(),
                source: include_str!("../../tests/fixtures/decomposition/DuplicateProof.lean")
                    .into(),
                theorem: "DuplicateProof.equivalent",
                expect_failure: false,
            }
        }
        "route" | "route-swap" => {
            ensure!(size >= 9, "{family} needs at least 9 live computations");
            let swapped = family == "route-swap";
            Proof {
                ir: route(size - 8, if swapped { "b, a" } else { "a, b" }),
                lhs: "route".into(),
                rhs: "reference".into(),
                source: include_str!("proofs/Route.lean").into(),
                theorem: "ScaleProof.equivalent",
                expect_failure: swapped,
            }
        }
        _ => {
            let order = match family {
                "duplicates" => MixOrder::Periodic,
                "duplicates-six" => MixOrder::Six,
                "duplicates-varied" => MixOrder::Varied,
                _ => return Ok(None),
            };
            ensure!(size >= 8, "{family} needs at least 8 live computations");
            Proof {
                ir: duplicates(size - 7, order),
                lhs: "both".into(),
                rhs: "reference".into(),
                source: include_str!("proofs/Duplicates.lean").into(),
                theorem: "ScaleProof.equivalent",
                expect_failure: false,
            }
        }
    };
    Ok(Some(proof))
}

#[derive(Clone, Copy)]
enum MixOrder {
    Periodic,
    Varied,
    Six,
}

/// Apply SplitMix64 to the step index so both chains use the same sequence
/// regardless of their node IDs or the length of the benchmark.
pub(super) fn splitmix64(index: u64) -> u64 {
    let z = index.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Each step permutes the incoming word for a fixed key. Inline the chain
/// between the two calls on the left. On the right, give it a name so the
/// proof can refer to the entire expression regardless of its length.
fn mix(ir: &mut String, width: usize, steps: usize, first_id: usize, order: MixOrder) {
    let mut previous = "seed".to_owned();
    for i in 0..steps {
        let name = if i + 1 == steps {
            "mixed".to_owned()
        } else {
            format!("m{i}")
        };
        let choice = match order {
            MixOrder::Periodic => i as u64 % 3,
            MixOrder::Varied => splitmix64(i as u64) % 3,
            MixOrder::Six => splitmix64(i as u64) % 6,
        };
        let (op, before, after) = match choice {
            0 => ("reverse", "", ""),
            1 => ("add", "", ", key"),
            2 => ("xor", "", ", key"),
            3 => ("sub", "key, ", ""),
            4 => ("neg", "", ""),
            _ => ("not", "", ""),
        };
        let id = first_id + i;
        writeln!(
            ir,
            "  {name}: bits[{width}] = {op}({before}{previous}{after}, id={id})"
        )
        .unwrap();
        previous = name;
    }
}

fn reference_mix(ir: &mut String, width: usize, steps: usize, order: MixOrder) {
    let word = format!("bits[{width}]");
    writeln!(
        ir,
        "fn mix(seed: {word} id=91, key: {word} id=92) -> {word} {{"
    )
    .unwrap();
    // The fixed nodes use IDs below 100. The two chains have disjoint ranges.
    mix(ir, width, steps, 100 + steps, order);
    writeln!(ir, "  ret out: {word} = identity(mixed, id=93)\n}}\n").unwrap();
}

/// With p=0 the two exchanges pass (x,y) through. With p=1 the first
/// supplies key=y and seed=x. The second returns (y,mix(x,y)).
fn route(steps: usize, wires: &str) -> String {
    let mut ir = String::from(
        r#"package routing

fn exchange(p: bits[1] id=1, pair: (bits[7], bits[7]) id=2) -> (bits[7], bits[7]) {
  x: bits[7] = tuple_index(pair, index=0, id=3)
  y: bits[7] = tuple_index(pair, index=1, id=4)
  swapped: (bits[7], bits[7]) = tuple(y, x, id=5)
  ret out: (bits[7], bits[7]) = sel(p, cases=[pair, swapped], id=6)
}

top fn route(p: bits[1] id=7, x: bits[7] id=8, y: bits[7] id=9) -> (bits[7], bits[7]) {
  pair: (bits[7], bits[7]) = tuple(x, y, id=10)
  first: (bits[7], bits[7]) = invoke(p, pair, to_apply=exchange, id=11)
  key: bits[7] = tuple_index(first, index=0, id=12)
  seed: bits[7] = tuple_index(first, index=1, id=13)
"#,
    );
    mix(&mut ir, 7, steps, 100, MixOrder::Periodic);
    writeln!(
        ir,
        r#"  a: bits[7] = sel(p, cases=[key, mixed], id=14)
  b: bits[7] = sel(p, cases=[seed, key], id=15)
  wired: (bits[7], bits[7]) = tuple({wires}, id=16)
  unused: (bits[7], bits[7]) = invoke(p, pair, to_apply=exchange, id=17)
  ret second: (bits[7], bits[7]) = invoke(p, wired, to_apply=exchange, id=18)
}}
"#
    )
    .unwrap();
    reference_mix(&mut ir, 7, steps, MixOrder::Periodic);
    ir.push_str(
        r#"fn reference(p: bits[1] id=19, x: bits[7] id=20, y: bits[7] id=21) -> (bits[7], bits[7]) {
  mixed: bits[7] = invoke(x, y, to_apply=mix, id=22)
  a: bits[7] = sel(p, cases=[x, y], id=23)
  b: bits[7] = sel(p, cases=[y, mixed], id=24)
  ret out: (bits[7], bits[7]) = tuple(a, b, id=25)
}
"#,
    );
    ir
}

/// The first inversion feeds the chain and both operands of a later add.
/// The identical second inversion feeds the final XOR. Cutting invert must
/// skip both the unused call and the live call inside negate.
fn duplicates(steps: usize, order: MixOrder) -> String {
    let mut ir = String::from(
        r#"package duplicates

fn invert(x: bits[8] id=1) -> bits[8] {
  ret out: bits[8] = not(x, id=2)
}

fn negate(key: bits[8] id=3) -> bits[8] {
  inverted: bits[8] = invoke(key, to_apply=invert, id=4)
  ret out: bits[8] = neg(inverted, id=5)
}

top fn both(x: bits[8] id=6, key: bits[8] id=7) -> bits[8] {
  seed: bits[8] = invoke(x, to_apply=invert, id=8)
"#,
    );
    mix(&mut ir, 8, steps, 100, order);
    ir.push_str(
        r#"  doubled: bits[8] = add(seed, seed, id=9)
  combined: bits[8] = xor(mixed, doubled, id=10)
  other: bits[8] = invoke(key, to_apply=negate, id=11)
  weighted: bits[8] = add(combined, other, id=12)
  unused: bits[8] = invoke(x, to_apply=invert, id=13)
  second: bits[8] = invoke(x, to_apply=invert, id=14)
  ret out: bits[8] = xor(weighted, second, id=15)
}

"#,
    );
    reference_mix(&mut ir, 8, steps, order);
    ir.push_str(
        r#"fn reference(x: bits[8] id=16, key: bits[8] id=17) -> bits[8] {
  inverted: bits[8] = not(x, id=18)
  mixed: bits[8] = invoke(inverted, key, to_apply=mix, id=19)
  doubled: bits[8] = add(inverted, inverted, id=20)
  combined: bits[8] = xor(mixed, doubled, id=21)
  complement: bits[8] = not(key, id=22)
  other: bits[8] = neg(complement, id=23)
  weighted: bits[8] = add(other, combined, id=24)
  ret out: bits[8] = xor(weighted, inverted, id=25)
}
"#,
    );
    ir
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth::{IrPackage, XlsIrValue};
    use xlsynth_pir::ir_parser::Parser;

    #[test]
    fn bypass_exposes_the_swapped_wires_at_any_size() {
        let x = XlsIrValue::make_ubits(7, 1).unwrap();
        let y = XlsIrValue::make_ubits(7, 2).unwrap();
        let ordered = XlsIrValue::make_tuple(&[x.clone(), y.clone()]);
        let swapped = XlsIrValue::make_tuple(&[y.clone(), x.clone()]);
        let args = [XlsIrValue::bool(false), x, y];
        for size in [9, 162] {
            for (family, expected) in [("route", &ordered), ("route-swap", &swapped)] {
                let case = make(family, size).unwrap().unwrap();
                let pkg = IrPackage::parse_ir(&case.ir, None).unwrap();
                let lhs = pkg
                    .get_function(&case.lhs)
                    .unwrap()
                    .interpret(&args)
                    .unwrap();
                let rhs = pkg
                    .get_function(&case.rhs)
                    .unwrap()
                    .interpret(&args)
                    .unwrap();
                assert_eq!(&lhs, expected);
                assert_eq!(rhs, ordered);
                assert_eq!(case.expect_failure, lhs != rhs);
            }
        }
    }

    #[test]
    fn enabled_route_returns_the_mixed_word_in_the_second_lane() {
        let case = make("route", 11).unwrap().unwrap();
        let pkg = IrPackage::parse_ir(&case.ir, None).unwrap();
        let args = [
            XlsIrValue::bool(true),
            XlsIrValue::make_ubits(7, 2).unwrap(),
            XlsIrValue::make_ubits(7, 33).unwrap(),
        ];
        // Reversing 2 in seven bits gives 32. (32 + 33) XOR 33 = 96.
        let expected = XlsIrValue::parse_typed("(bits[7]:33, bits[7]:96)").unwrap();
        for name in [&case.lhs, &case.rhs] {
            assert_eq!(
                pkg.get_function(name).unwrap().interpret(&args).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn both_inversions_contribute_to_the_result() {
        let case = make("duplicates", 10).unwrap().unwrap();
        let pkg = IrPackage::parse_ir(&case.ir, None).unwrap();
        let args = [
            XlsIrValue::make_ubits(8, 0xfe).unwrap(),
            XlsIrValue::make_ubits(8, 3).unwrap(),
        ];
        // invert(0xfe) = 1. Reverse, add 3, and XOR 3 yield 128.
        // ((128 XOR 2) + 4) XOR 1 = 135.
        for name in [&case.lhs, &case.rhs] {
            let result = pkg.get_function(name).unwrap().interpret(&args).unwrap();
            assert_eq!(result, XlsIrValue::make_ubits(8, 135).unwrap());
        }
    }

    #[test]
    fn six_operations_distinguish_negation_and_subtraction_order() {
        // These inputs detect mistakes shared by both models. Reversing
        // every subtraction returns 176. Replacing each neg in the chain
        // with not returns 83.
        let case = make("duplicates-six", 7 + 20).unwrap().unwrap();
        let args = [33, 13].map(|v| XlsIrValue::make_ubits(8, v).unwrap());
        let pkg = IrPackage::parse_ir(&case.ir, None).unwrap();
        for name in [&case.lhs, &case.rhs] {
            // The seed is 222 and the mixed word is 163.
            let result = pkg.get_function(name).unwrap().interpret(&args).unwrap();
            assert_eq!(result, XlsIrValue::make_ubits(8, 243).unwrap());
        }
    }

    #[test]
    fn varied_duplicates_use_the_same_changing_sequence_on_both_sides() {
        let case = make("duplicates-varied", 7 + 128).unwrap().unwrap();
        assert_eq!(
            case.ir,
            make("duplicates-varied", 7 + 128).unwrap().unwrap().ir
        );
        let graph = Parser::new(&case.ir).parse_and_validate_package().unwrap();
        let chain = |name: &str| {
            graph
                .get_fn(name)
                .unwrap()
                .nodes
                .iter()
                .filter(|node| node.text_id >= 100)
                .map(|node| node.payload.get_operator())
                .collect::<Vec<_>>()
        };
        let ops = chain(&case.lhs);
        assert_eq!(ops, chain("mix"));
        assert_eq!(ops.len(), 128);
        assert_eq!(ops[..3], ["add", "xor", "add"]);
        assert_eq!(ops[64..67], ["add", "reverse", "reverse"]);

        // For seed 1 and key 3, the first 64 steps give 233 and the next
        // 64 give 151. ((151 XOR 2) + 4) XOR 1 = 152.
        let args = [0xfe, 3].map(|v| XlsIrValue::make_ubits(8, v).unwrap());
        let pkg = IrPackage::parse_ir(&case.ir, None).unwrap();
        for name in [&case.lhs, &case.rhs] {
            let result = pkg.get_function(name).unwrap().interpret(&args).unwrap();
            assert_eq!(result, XlsIrValue::make_ubits(8, 152).unwrap());
        }
    }
}
