// SPDX-License-Identifier: Apache-2.0

//! Deterministic pure functions for measuring Lean export and proof costs.

use std::collections::VecDeque;
use std::fmt::{Display, Write as _};

use anyhow::{Result, bail, ensure};

use super::proofs::{Proof, splitmix64};

/// Size counts computations for pr, chain, lanes and mixed-rounds. For wide
/// and early it counts saved words. For select and aggregate it counts
/// elements.
pub fn make(family: &str, size: usize) -> Result<String> {
    let mut ir = String::from("package scale\n\n");
    function(&mut ir, family, size, 1, Arithmetic::Original)?;
    Ok(ir)
}

/// Prove that rewriting every arithmetic operation preserves the entire
/// result. Mixed rounds commute each addition. The other families replace
/// additions and subtractions with the opposite operation on a negated operand.
pub fn equivalence(family: &str, size: usize) -> Result<Proof> {
    let (family, use_congruence) = match family {
        "select-congr" => ("select", true),
        "aggregate" => ("aggregate", true),
        family => (family, false),
    };
    let mut ir = String::from("package scale\n\n");
    let next = function(&mut ir, family, size, 1, Arithmetic::Original)?;
    let (rewrite, setup, steps) = if family == "mixed-rounds" {
        (
            Arithmetic::CommuteAdd,
            r#"import XlsynthLean.IRProof

private theorem commute : @BitVec.add 32 = (fun a b => BitVec.add b a) := by
  funext a b
  exact BitVec.add_comm a b
"#,
            "  xls_congr commute",
        )
    } else if use_congruence {
        (
            Arithmetic::NegateRight,
            r#"import XlsynthLean.IRProof

private theorem operation (w : Nat) :
    @BitVec.add w =
    (fun x y => BitVec.sub x (-y)) := by
  funext x y
  simp only [BitVec.add_eq, BitVec.sub_eq, BitVec.sub_eq_add_neg, BitVec.neg_neg]
"#,
            "  xls_congr operation 32",
        )
    } else {
        (
            Arithmetic::NegateRight,
            r#"private theorem sub_as_add {w : Nat} (x y : BitVec w) :
    BitVec.sub x y = BitVec.add x (-y) := BitVec.sub_eq_add_neg x y"#,
            r#"  unfold Generated.Lhs.eval Generated.Rhs.eval Generated.Lhs.ir_main Generated.Rhs.ir_rewritten
  simp only [sub_as_add, BitVec.neg_neg]"#,
        )
    };
    function(&mut ir, family, size, next, rewrite)?;
    let source = format!(
        r#"-- SPDX-License-Identifier: Apache-2.0
import Target
{setup}
theorem ScaleProof.equivalent : Target.Equivalent := by
  intro x y
{steps}
"#
    );
    Ok(Proof {
        ir,
        lhs: "main".into(),
        rhs: "rewritten".into(),
        source,
        theorem: "ScaleProof.equivalent",
        expect_failure: false,
    })
}

#[derive(Clone, Copy)]
enum Arithmetic {
    Original,
    NegateRight,
    CommuteAdd,
}

/// Emit both sides from the same traversal. Allocate IDs package-wide and
/// mark the final node as the return without adding a measured identity op.
struct Function<'a> {
    ir: &'a mut String,
    next_id: usize,
    last_line: usize,
    word: &'static str,
    arithmetic: Arithmetic,
}

impl Function<'_> {
    fn node(&mut self, ty: &str, op: &str, args: impl Display) -> String {
        let id = self.next_id;
        self.next_id += 1;
        self.last_line = self.ir.len();
        let name = format!("v{id}");
        writeln!(self.ir, "  {name}: {ty} = {op}({args}, id={id})").unwrap();
        name
    }

    fn binary(&mut self, op: &str, a: &str, b: &str) -> String {
        match self.arithmetic {
            Arithmetic::NegateRight if matches!(op, "add" | "sub") => {
                let negated = self.node(self.word, "neg", b);
                let opposite = if op == "add" { "sub" } else { "add" };
                self.node(self.word, opposite, format_args!("{a}, {negated}"))
            }
            Arithmetic::CommuteAdd if op == "add" => {
                self.node(self.word, op, format_args!("{b}, {a}"))
            }
            Arithmetic::Original | Arithmetic::NegateRight | Arithmetic::CommuteAdd => {
                self.node(self.word, op, format_args!("{a}, {b}"))
            }
        }
    }

    /// PR 1434 numbers x and y as 1 and 2. The oldest of the last 19
    /// *original* values is max(1, i-19), even when the proof adds negations.
    fn published(&mut self, size: usize) {
        let mut recent = VecDeque::from(["x".to_owned(), "y".to_owned()]);
        for step in 0..size {
            let i = step + 3;
            let op = ["xor", "add", "or", "sub", "and"][i % 5];
            let value = self.binary(op, recent.back().unwrap(), &recent[0]);
            if recent.len() == 19 {
                recent.pop_front();
            }
            recent.push_back(value);
        }
    }

    /// Carry two evolving words so each round uses both the new result and
    /// a wire from the preceding round. Vary the operator and the constant.
    fn mixed_rounds(&mut self, rounds: usize) {
        let (mut older, mut state) = ("x".to_owned(), "y".to_owned());
        for i in 0..rounds {
            let constant = splitmix64(i as u64) as u32;
            let choice = splitmix64(i as u64 + 47_003) as u32 % 3;
            let op = ["reverse", "not", "neg"][choice as usize];
            let word = self.node(self.word, op, &state);
            let value = self.node(self.word, "literal", format_args!("value={constant}"));
            let sum = self.binary("add", &word, &value);
            let next = self.binary("xor", &older, &sum);
            (older, state) = (state, next);
        }
    }

    /// One evolving word and one fixed key. Each step is reversible given
    /// the key, so arbitrarily long chains still depend on the initial word.
    fn chain(&mut self, mut value: String, key: &str, steps: usize) -> String {
        for i in 0..steps {
            value = match i % 3 {
                0 => self.binary("add", &value, key),
                1 => self.binary("xor", &value, key),
                _ => self.node(self.word, "reverse", &value),
            };
        }
        value
    }

    /// Both orders build seed[i] = y + i*x for i starting at 1, then fold
    /// (acc + x) XOR seed[i]. Only the lifetime of the seeds changes.
    fn wide(&mut self, size: usize, batch: usize) {
        let mut seed = "y".to_owned();
        let mut acc = "x".to_owned();
        let mut saved = Vec::new();
        for _ in 0..size {
            seed = self.binary("add", &seed, "x");
            saved.push(seed.clone());
            if saved.len() == batch {
                for word in saved.drain(..) {
                    let sum = self.binary("add", &acc, "x");
                    acc = self.binary("xor", &sum, &word);
                }
            }
        }
    }

    /// Split the budget evenly after a shared prefix. Each lane costs a
    /// distinct constant, an addition and its chain. Reduction takes n-1 adds.
    fn lanes(&mut self, size: usize) {
        let count = (size / 3).min(8);
        if count < 2 {
            self.chain("x".into(), "y", size);
        } else {
            let shared = self.chain("x".into(), "y", 1 + size % count);
            let mut results = Vec::new();
            for i in 1..=count {
                let offset = self.node(self.word, "literal", format_args!("value={i}"));
                let start = self.binary("add", &shared, &offset);
                results.push(self.chain(start, &shared, size / count - 3));
            }
            results
                .into_iter()
                .reduce(|a, b| self.binary("add", &a, &b))
                .unwrap();
        }
    }

    /// Use the same distinct, input-dependent data for each arm or element.
    /// A 32-bit index exercises the out-of-bounds path even at power-of-two
    /// sizes.
    fn indexed(&mut self, size: usize, family: &str, result: &str) {
        let mut items = String::new();
        for i in 0..size {
            let offset = self.node(self.word, "literal", format_args!("value={i}"));
            if i > 0 {
                items.push_str(", ");
            }
            items.push_str(&self.binary("add", "x", &offset));
        }
        if family == "select" {
            self.node(
                self.word,
                "sel",
                format_args!("y, cases=[{items}], default=y"),
            );
        } else {
            let array = format!("bits[32][{size}]");
            let words = self.node(&array, "array", items);
            let old = self.node(
                self.word,
                "array_index",
                format_args!("{words}, indices=[y]"),
            );
            let new = self.node(self.word, "not", &old);
            let updated = self.node(
                &array,
                "array_update",
                format_args!("{words}, {new}, indices=[y]"),
            );
            self.node(result, "tuple", format_args!("{old}, {updated}"));
        }
    }
}

/// Append one definition and return the first free package node ID.
fn function(
    ir: &mut String,
    family: &str,
    size: usize,
    first_id: usize,
    arithmetic: Arithmetic,
) -> Result<usize> {
    ensure!(size > 0, "{family} needs a positive size");
    let word = if matches!(family, "select" | "aggregate") {
        ensure!(
            u32::try_from(size).is_ok(),
            "index must reach the default case"
        );
        "bits[32]"
    } else if family == "mixed-rounds" {
        ensure!(
            size.is_multiple_of(4),
            "{family} needs a multiple of four operations"
        );
        "bits[32]"
    } else {
        "bits[16]"
    };
    let result = if family == "aggregate" {
        format!("({word}, {word}[{size}])")
    } else {
        word.to_owned()
    };
    let name = match arithmetic {
        Arithmetic::Original => "top fn main",
        Arithmetic::NegateRight | Arithmetic::CommuteAdd => "fn rewritten",
    };
    writeln!(
        ir,
        "{name}(x: {word} id={first_id}, y: {word} id={}) -> {result} {{",
        first_id + 1
    )?;
    let mut f = Function {
        ir,
        next_id: first_id + 2,
        last_line: 0,
        word,
        arithmetic,
    };
    match family {
        "pr" => f.published(size),
        "mixed-rounds" => f.mixed_rounds(size / 4),
        "chain" => {
            f.chain("x".into(), "y", size);
        }
        "wide" => f.wide(size, size),
        "early" => f.wide(size, 1),
        "lanes" => f.lanes(size),
        "select" | "aggregate" => f.indexed(size, family, &result),
        _ => bail!("unknown model family {family}"),
    }
    f.ir.insert_str(f.last_line + 2, "ret ");
    f.ir.push_str("}\n\n");
    Ok(f.next_id)
}

/// Independent reference for the published recurrence. Keep all previous
/// words and start the operation cycle at the first computed value.
pub fn published_result(x: u16, y: u16, size: usize) -> u16 {
    let mut words = vec![x, y];
    for step in 0..size {
        let a = words[step + 1];
        let b = words[(step + 2).saturating_sub(19)];
        words.push(match step % 5 {
            0 => a.wrapping_sub(b),
            1 => a & b,
            2 => a ^ b,
            3 => a.wrapping_add(b),
            _ => a | b,
        });
    }
    words[size + 1]
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth::{IrPackage, XlsIrValue};
    use xlsynth_pir::ir_parser::Parser;
    use xlsynth_pir::ir_utils::operands;

    #[test]
    fn selector_proofs_compare_the_same_two_functions() {
        let simp = equivalence("select", 65).unwrap();
        let congr = equivalence("select-congr", 65).unwrap();
        assert_eq!(simp.ir, congr.ir);
        assert_eq!(simp.theorem, congr.theorem);
        assert_ne!(simp.source, congr.source);
    }

    /// Check both sides with native XLS before using a separate expected value.
    fn evaluate(family: &str, size: usize, width: usize, x: u64, y: u64) -> XlsIrValue {
        let pair = equivalence(family, size).unwrap();
        let package = IrPackage::parse_ir(&pair.ir, None).unwrap();
        let args = [x, y].map(|v| XlsIrValue::make_ubits(width, v).unwrap());
        let run = |name: &str| {
            package
                .get_function(name)
                .unwrap()
                .interpret(&args)
                .unwrap()
        };
        let lhs = run(&pair.lhs);
        assert_eq!(lhs, run(&pair.rhs), "{family}, size {size}");
        lhs
    }

    #[test]
    fn published_graph_matches_every_numbered_operation() {
        let ir = make("pr", 6144).unwrap();
        let package = Parser::new(&ir).parse_and_validate_package().unwrap();
        let f = package.get_fn("main").unwrap();
        assert_eq!(f.nodes.len(), 6147); // Nil, two parameters, 6144 operations.
        assert_eq!(f.get_node(f.ret_node_ref.unwrap()).text_id, 6146);
        for (i, node) in f.nodes.iter().enumerate().skip(3) {
            assert_eq!(node.text_id, i);
            assert_eq!(
                node.payload.get_operator(),
                ["xor", "add", "or", "sub", "and"][i % 5]
            );
            let ids: Vec<_> = operands(&node.payload)
                .iter()
                .map(|r| f.get_node(*r).text_id)
                .collect();
            assert_eq!(ids, [i - 1, i.saturating_sub(19).max(1)], "node {i}");
        }
    }

    #[test]
    fn mixed_rounds_swap_each_addition_and_preserve_the_known_result() {
        assert!(make("mixed-rounds", 5).is_err());
        let size = 260;
        let pair = equivalence("mixed-rounds", size).unwrap();
        let package = Parser::new(&pair.ir).parse_and_validate_package().unwrap();
        for (name, order) in [("main", [0, 1]), ("rewritten", [1, 0])] {
            let f = package.get_fn(name).unwrap();
            assert_eq!(f.nodes.len(), size + 3);
            let (rounds, remainder) = f.nodes[3..].as_chunks::<4>();
            assert!(remainder.is_empty());
            for round in rounds {
                let add = &round[2].payload;
                assert_eq!(add.get_operator(), "add");
                let args: Vec<_> = operands(add)
                    .iter()
                    .map(|r| f.get_node(*r).text_id)
                    .collect();
                assert_eq!(args, order.map(|i| round[i].text_id));
            }
        }
        // Independently calculated with wrapping 32-bit arithmetic over 65
        // rounds.
        let result = evaluate("mixed-rounds", size, 32, 0x8011_427f, 0x99ee_3021);
        assert_eq!(result.to_u64().unwrap(), 0xeda2_a9b8);
    }

    #[test]
    fn published_outputs_across_the_first_delayed_operands() {
        for size in [1, 17, 18, 19, 20, 41] {
            let actual = evaluate("pr", size, 16, 0xf013, 0x1234);
            assert_eq!(
                actual.to_u64().unwrap(),
                u64::from(published_result(0xf013, 0x1234, size))
            );
        }
    }

    #[test]
    fn the_same_fold_keeps_different_words_live_after_export_ordering() {
        assert_eq!(
            evaluate("wide", 8, 16, 7, 3),
            evaluate("early", 8, 16, 7, 3)
        );
        for (family, expected) in [("wide", 8), ("early", 2)] {
            let ir = make(family, 8).unwrap();
            let stats = crate::shape::inspect(&ir, "main", 8).unwrap();
            let top = &stats["functions"][0];
            assert_eq!(top["computations"], 24);
            assert_eq!(top["cuts"][0]["after"], 8);
            assert_eq!(top["cuts"][0]["live"], expected);
            assert_eq!(top["cuts"][2]["live"], 1);
        }
    }

    #[test]
    fn chain_wraps_and_lanes_share_the_remainder_of_the_budget() {
        assert_eq!(evaluate("chain", 2, 16, 65535, 2).to_u64().unwrap(), 3);
        // At 33 operations, the common prefix is (3 + 5) XOR 5 = 13.
        // Lane i adds 13 to (13 + i). The sum of 27 through 34 is 244.
        assert_eq!(evaluate("lanes", 33, 16, 3, 5).to_u64().unwrap(), 244);
    }

    #[test]
    fn the_last_index_and_the_first_missing_index_have_distinct_semantics() {
        for (index, selected, last) in [(2, 9, !9u32), (3, 3, 9)] {
            assert_eq!(
                evaluate("select", 3, 32, 7, index),
                XlsIrValue::u32(selected)
            );
            let array = XlsIrValue::make_array(&[7, 8, last].map(XlsIrValue::u32)).unwrap();
            assert_eq!(
                evaluate("aggregate", 3, 32, 7, index),
                XlsIrValue::make_tuple(&[XlsIrValue::u32(9), array])
            );
        }
    }
}
