// SPDX-License-Identifier: Apache-2.0

//! Share leaves with identical wiring. A slot can hold a scalar constant
//! or a width-preserving unary operation on the same wire in every leaf.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::ops::Range;

use xlsynth_pir::IrBits;

use super::{declare_segment, segment_body};
use crate::local_expr::{LocalRenderer, WordUnary, write_numeral};
use crate::segments::Stage;

/// A numeral goes after its typed prefix. A unary operation goes around an
/// operand. Keep that operand in the shared text to match the wiring.
#[derive(Eq, Hash, PartialEq)]
enum Position {
    Number {
        index: usize,
        offset: usize,
    },
    Unary {
        index: usize,
        width: usize,
        operand: Range<usize>,
    },
}

/// The constants and unary operators for one leaf, indexed separately.
/// Reusing a call requires both lists to match.
#[derive(Default, Eq, Hash, PartialEq)]
struct Arguments<'a> {
    numbers: Vec<&'a IrBits>,
    operators: Vec<WordUnary>,
}

/// Positions in the rendered leaf determine the order of parameters and
/// call arguments. Each position indexes the corresponding list of values.
#[derive(Default)]
pub(super) struct Slots<'a> {
    positions: Vec<Position>,
    values: Arguments<'a>,
}

impl<'a> Slots<'a> {
    pub(super) fn bind(&mut self, body: &mut String, bits: &'a IrBits) {
        LocalRenderer::Function.bit_literal_prefix(body, bits);
        self.positions.push(Position::Number {
            index: self.values.numbers.len(),
            offset: body.len(),
        });
        self.values.numbers.push(bits);
    }

    pub(super) fn bind_unary(&mut self, body: &mut String, arg: &str, width: usize, op: WordUnary) {
        let start = body.len();
        body.push_str(arg);
        self.positions.push(Position::Unary {
            index: self.values.operators.len(),
            width,
            operand: start..body.len(),
        });
        self.values.operators.push(op);
    }

    pub(super) fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }
}

/// Match the exact typed leaf, including the kind and location of each slot.
#[derive(PartialEq, Eq, Hash)]
struct Shape {
    input: String,
    output: String,
    term: String,
    positions: Vec<Position>,
}

/// The original values in slot order for one use of the leaf.
struct Row<'a> {
    stage: Stage,
    values: Arguments<'a>,
}

/// Group matching leaves in first-use order, so their first stage names the
/// template.
#[derive(Default)]
pub(super) struct LiteralLeaves<'a>(HashMap<Shape, Vec<Row<'a>>>);

impl<'a> LiteralLeaves<'a> {
    pub(super) fn record(
        &mut self,
        stage: Stage,
        input: String,
        output: String,
        term: String,
        slots: Slots<'a>,
    ) {
        let key = Shape {
            input,
            output,
            term,
            positions: slots.positions,
        };
        self.0.entry(key).or_default().push(Row {
            stage,
            values: slots.values,
        });
    }

    /// Preserve groups that already share the same operators. Combining
    /// them could turn many fixed positions into arguments at every use.
    /// Share the remaining distinct computations with each other.
    fn groups(&self) -> Vec<(&Shape, Vec<&Row<'a>>)> {
        let mut groups = Vec::new();
        for (shape, rows) in &self.0 {
            if rows
                .iter()
                .all(|r| r.values.operators == rows[0].values.operators)
            {
                groups.push((shape, rows.iter().collect()));
                continue;
            }
            let mut patterns = HashMap::new();
            for row in rows {
                patterns
                    .entry(&row.values.operators)
                    .or_insert_with(Vec::new)
                    .push(row);
            }
            let mut distinct = Vec::new();
            for matched in patterns.into_values() {
                if matched.len() == 1 {
                    distinct.push(matched[0]);
                } else {
                    groups.push((shape, matched));
                }
            }
            if !distinct.is_empty() {
                distinct.sort_unstable_by_key(|r| r.stage);
                groups.push((shape, distinct));
            }
        }
        groups.sort_unstable_by_key(|(_, rows)| rows[0].stage);
        groups
    }

    /// Keep common arguments in the body. The same ordered positions
    /// determine both the binders and the arguments at every use.
    pub(super) fn declare(self, out: &mut String) -> BTreeMap<Stage, String> {
        let mut segments = BTreeMap::new();
        for (shape, rows) in self.groups() {
            let first = rows[0];
            let name = first.stage.name();
            let mut head = name.clone();
            let mut varying = Vec::new();
            let mut term = String::with_capacity(shape.term.len());
            let mut start = 0;
            for pos in &shape.positions {
                match *pos {
                    Position::Number { index, offset } => {
                        term.push_str(&shape.term[start..offset]);
                        let bits = first.values.numbers[index];
                        if rows.iter().any(|r| r.values.numbers[index] != bits) {
                            varying.push(pos);
                            write!(head, " (c{index} : Nat)").unwrap();
                            write!(term, "c{index}").unwrap();
                        } else {
                            write_numeral(&mut term, bits);
                        }
                        start = offset;
                    }
                    Position::Unary {
                        index,
                        width,
                        ref operand,
                    } => {
                        term.push_str(&shape.term[start..operand.start]);
                        let arg = &shape.term[operand.clone()];
                        let op = first.values.operators[index];
                        if rows.iter().any(|r| r.values.operators[index] != op) {
                            varying.push(pos);
                            write!(head, " (u{index} : BitVec {width} → BitVec {width})").unwrap();
                            write!(term, "u{index} {arg}").unwrap();
                        } else {
                            term.push_str(&op.apply(arg));
                        }
                        start = operand.end;
                    }
                }
            }
            term.push_str(&shape.term[start..]);
            declare_segment(
                out,
                &head,
                &segment_body(&shape.input, &shape.output, &term),
            );
            if varying.is_empty() {
                for row in rows {
                    segments.insert(row.stage, name.clone());
                }
                continue;
            }

            // Joins can differ even when they reuse the same long argument
            // list. Name repeated applications before composing those joins.
            let mut uses = HashMap::new();
            for row in &rows {
                let (_, count) = uses.entry(&row.values).or_insert((row.stage, 0usize));
                *count += 1;
            }
            for row in &rows {
                let (stage, count) = uses[&row.values];
                if row.stage != stage {
                    segments.insert(row.stage, segments[&stage].clone());
                    continue;
                }
                let mut call = format!("({name}");
                for &pos in &varying {
                    call.push(' ');
                    match *pos {
                        Position::Number { index, .. } => {
                            write_numeral(&mut call, row.values.numbers[index])
                        }
                        Position::Unary { index, .. } => {
                            call.push_str(row.values.operators[index].function())
                        }
                    }
                }
                call.push(')');
                if count > 1 {
                    // Keep the constructor: xls_open and xls_cut follow its
                    // run into the template with these actual arguments.
                    let term = format!("fun w => {call}.run w");
                    call = format!("{}_values", stage.name());
                    declare_segment(
                        out,
                        &call,
                        &segment_body(&shape.input, &shape.output, &term),
                    );
                }
                segments.insert(stage, call);
            }
        }
        segments
    }
}
