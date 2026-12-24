// SPDX-License-Identifier: Apache-2.0

//! Schedule clocked properties while preserving eager sampled calls.

use xlsynth_pir::block_inline::{HierarchySchedule, extract_modeled_block_hierarchy};
use xlsynth_pir::ir::Package;

/// The bit-range scheduler tries whole values first at each substitution.
/// Only feedback that survives wiring projection needs any calls expanded.
pub(super) fn flatten_for_trials(package: &Package, top: &str) -> Result<Package, String> {
    let mut flat = extract_modeled_block_hierarchy(package, top)?;
    HierarchySchedule::BitRanges
        .inline_all(&mut flat)
        .map_err(|error| error.to_string())?;
    Ok(flat)
}

#[cfg(test)]
mod tests {
    use super::flatten_for_trials;
    use crate::{ResetBehavior, compile, empty_package};
    use std::fmt::Write;
    use xlsynth_pir::ir_utils::direct_function_references;

    #[test]
    fn projecting_a_lane_can_avoid_opening_a_call_on_the_cycle() -> Result<(), String> {
        let source = r#"
fn invert(x: u4) -> u4 { !x }
#[allow(combinational_block)]
block pair(clk, high: u4, low: u4) -> u8 { high ++ invert(low) }
pub block route(clk, seed: u4) -> u8 {
    let feedback: u4;
    let word = pair(seed, feedback);
    feedback = word[4+:u4];
    word
}
"#;
        let package = compile(source, empty_package("lanes"), ResetBehavior::default())?;
        let flat = flatten_for_trials(&package, "route")?;
        let calls = direct_function_references(flat.get_top_block().unwrap());
        assert_eq!(calls.into_iter().collect::<Vec<_>>(), ["invert"]);
        Ok(())
    }

    #[test]
    fn retry_keeps_an_unrelated_call_tree_shared() -> Result<(), String> {
        // Expanding each call twice per level would add over 65,000 nodes.
        let mut source = String::from("fn f0(x: u8) -> u8 { !x }\n");
        for i in 1..=14 {
            let prev = i - 1;
            writeln!(
                source,
                "fn f{i}(x: u8) -> u8 {{ let a = f{prev}(x); a + f{prev}(a) }}"
            )
            .unwrap();
        }
        source.push_str(
            r#"
fn first(a: bool, _b: bool) -> bool { a }
#[allow(combinational_block)]
block sibling(clk, x: u8) -> u8 {
    assert!(x != u8:0, "good");
    f14(x)
}
block delay(clk, d: bool) -> bool {
    reg q: bool = false;
    q := d;
    first(q, d)
}
pub block circuit(clk, x: u8) -> bool {
    let d: bool;
    let q = delay(d);
    d = q;
    let _other = sibling(x);
    q
}
"#,
        );
        let package = compile(&source, empty_package("feedback"), ResetBehavior::default())?;
        let sibling = package.get_block("sibling").unwrap();
        let expected = direct_function_references(sibling);
        assert_eq!(expected.len(), 1);
        let flat = flatten_for_trials(&package, "circuit")?;
        let top = flat.get_top_block().unwrap();
        assert_eq!(direct_function_references(top), expected);
        assert!(
            top.nodes.len() < 100,
            "expanded to {} nodes",
            top.nodes.len()
        );
        Ok(())
    }
}
