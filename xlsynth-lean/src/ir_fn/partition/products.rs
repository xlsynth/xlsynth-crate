// SPDX-License-Identifier: Apache-2.0

//! Lay out the wires crossing a group boundary as a binary product.
//!
//! Give each wire a fixed position for the whole function. For example,
//! removing the first wire from ((a,b),(c,d)) leaves (b,(c,d)). We can
//! still pass (c,d) unchanged. Rebalancing every subset independently
//! can instead require rebuilding most of a wide product at each join.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

use super::Field;

/// The first input follows the caller's order and the block exporter's
/// balanced packing. Interior bundles are sorted by rank and use the
/// highest differing bit of their positions to choose a split.
#[derive(Clone, Copy)]
pub(super) enum Layout<'a> {
    Entry,
    Interior(&'a BTreeMap<Field, usize>),
}

impl Layout<'_> {
    fn split(self, fields: &[Field]) -> (&[Field], &[Field]) {
        let at = match self {
            Self::Entry => fields.len() / 2,
            Self::Interior(rank) => {
                let first = rank[&fields[0]];
                let last = rank[&fields[fields.len() - 1]];
                let bit = 1usize << (first ^ last).ilog2();
                fields.partition_point(|field| rank[field] & bit == 0)
            }
        };
        fields.split_at(at)
    }

    fn render(
        self,
        fields: &[Field],
        empty: &str,
        existing: &mut impl FnMut(&[Field]) -> Option<String>,
        pair: &mut impl FnMut(String, String) -> String,
    ) -> String {
        if fields.is_empty() {
            return empty.to_owned();
        }
        if let Some(term) = existing(fields) {
            return term;
        }
        assert!(fields.len() > 1, "missing product field {fields:?}");
        let (left, right) = self.split(fields);
        let a = self.render(left, empty, existing, pair);
        let b = self.render(right, empty, existing, pair);
        pair(a, b)
    }

    pub(super) fn value(self, fields: &[Field], mut value: impl FnMut(Field) -> String) -> String {
        self.render(
            fields,
            "()",
            &mut |group| match group {
                [wire] => Some(value(*wire)),
                _ => None,
            },
            &mut tuple,
        )
    }

    /// Name repeated pairs once so Lean need not elaborate thousands
    /// of identical product types in a wide model.
    pub(super) fn ty(
        self,
        fields: &[Field],
        ty: &impl Fn(Field) -> String,
        names: &mut HashMap<String, String>,
        out: &mut String,
    ) -> String {
        self.render(
            fields,
            "Unit",
            &mut |group| match group {
                [wire] => Some(ty(*wire)),
                _ => None,
            },
            &mut |a, b| {
                let next = names.len();
                names
                    .entry(format!("({a} × {b})"))
                    .or_insert_with_key(|pair| {
                        let name = format!("xls_pair_{next}");
                        writeln!(out, "@[reducible] def {name} := {pair}\n").unwrap();
                        name
                    })
                    .clone()
            },
        )
    }

    fn index<'f>(
        self,
        fields: &'f [Field],
        path: String,
        paths: &mut BTreeMap<&'f [Field], String>,
    ) {
        if fields.len() > 1 {
            let (a, b) = self.split(fields);
            self.index(a, format!("{path}.1"), paths);
            self.index(b, format!("{path}.2"), paths);
        }
        paths.insert(fields, path);
    }

    pub(super) fn leaf_inputs(self, fields: &[Field]) -> BTreeMap<Field, String> {
        let mut paths = BTreeMap::new();
        // A leaf opens the outermost pair using Prod.casesOn.
        if fields.len() > 1 {
            let (a, b) = self.split(fields);
            self.index(a, "a".into(), &mut paths);
            self.index(b, "b".into(), &mut paths);
        } else {
            self.index(fields, "w".into(), &mut paths);
        }
        paths
            .into_iter()
            .filter_map(|(fields, path)| match fields {
                [wire] => Some((*wire, path)),
                _ => None,
            })
            .collect()
    }

    fn project(self, fields: &[Field], paths: &BTreeMap<&[Field], String>) -> String {
        self.render(
            fields,
            "()",
            &mut |group| paths.get(group).cloned(),
            &mut tuple,
        )
    }
}

fn tuple(a: String, b: String) -> String {
    format!("({a}, {b})")
}

/// Fit a child's actual signature to one half of the parent composition.
/// A wire that bypasses the child stays in p. New values come from q.
/// Reuse a whole subtree only if it has the same layout on both sides.
pub(super) fn adapt(
    child: &super::Ports,
    segment: &str,
    input: &[Field],
    output: &[Field],
    incoming: Layout,
    outgoing: Layout,
    input_type: &str,
) -> String {
    if child.input == input && child.output == output {
        return format!("{segment}.run");
    }
    let mut paths = BTreeMap::new();
    incoming.index(input, "p".into(), &mut paths);
    let arg = incoming.project(&child.input, &paths);
    let call = format!("{segment}.run ({arg})");
    if child.output == output {
        return format!("(fun (p : {input_type}) => {call})");
    }
    if matches!(incoming, Layout::Entry) {
        paths.retain(|fields, _| fields.len() == 1);
    }
    outgoing.index(&child.output, "q".into(), &mut paths);
    let result = outgoing.project(output, &paths);
    format!("(fun (p : {input_type}) => let q := {call}; {result})")
}
