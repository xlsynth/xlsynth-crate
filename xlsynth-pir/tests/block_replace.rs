// SPDX-License-Identifier: Apache-2.0

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvaluator, RegisterInit, test_fixtures};
use xlsynth_pir::block_replace::{Implementation, Replacement, replace_instances};
use xlsynth_pir::instance_path::ScopedInstancePath;
use xlsynth_pir::ir_parser::Parser;

const DESIGN: &str = r#"package design
block identity(d: bits[8], q: bits[8]) {
  d: bits[8] = input_port(name=d, id=1)
  q: () = output_port(d, name=q, id=2)
}
block chain(d: bits[8], q: bits[8]) {
  instantiation step(block=identity, source_name=step, kind=block)
  d: bits[8] = input_port(name=d, id=3)
  send: () = instantiation_input(d, instantiation=step, port_name=d, id=4)
  read: bits[8] = instantiation_output(instantiation=step, port_name=q, id=5)
  q: () = output_port(read, name=q, id=6)
}
top block design(d: bits[8], a: bits[8], b: bits[8], c: bits[8]) {
  instantiation first(block=chain, source_name=first, kind=block)
  instantiation second(block=chain, source_name=second, kind=block)
  instantiation third(block=chain, kind=block)
  d: bits[8] = input_port(name=d, id=7)
  one: () = instantiation_input(d, instantiation=first, port_name=d, id=8)
  two: () = instantiation_input(d, instantiation=second, port_name=d, id=9)
  three: () = instantiation_input(d, instantiation=third, port_name=d, id=10)
  x: bits[8] = instantiation_output(instantiation=first, port_name=q, id=11)
  y: bits[8] = instantiation_output(instantiation=second, port_name=q, id=12)
  z: bits[8] = instantiation_output(instantiation=third, port_name=q, id=13)
  a: () = output_port(x, name=a, id=14)
  b: () = output_port(y, name=b, id=15)
  c: () = output_port(z, name=c, id=16)
}
block invert(q: bits[8], d: bits[8]) {
  d: bits[8] = input_port(name=d, id=17)
  negated: bits[8] = not(d, id=18)
  q: () = output_port(negated, name=q, id=19)
}
"#;

fn replace(path: &[&str], name: &str) -> Replacement {
    Replacement {
        targets: vec![ScopedInstancePath {
            scope: None,
            path: path.iter().map(|s| s.to_string()).collect(),
        }],
        implementation: Implementation::Block(name.into()),
    }
}

#[test]
fn distinct_paths_share_only_identical_edits_and_use_named_ports() {
    let package = Parser::new(DESIGN).parse_and_verify_package().unwrap();
    let rules = [
        replace(&["first", "step"], "invert"),
        replace(&["second", "step"], "invert"),
    ];
    let result = replace_instances(&package, "design", &rules).unwrap();
    let instances = &result.get_top_block().unwrap().instantiations;
    assert_eq!(instances[0].block, instances[1].block);
    assert_eq!(instances[2].block, "chain");
    assert_ne!(instances[0].block, instances[2].block);
    let variant = result.get_block(&instances[0].block).unwrap();
    assert_eq!(
        variant.instantiations[0].source_name.as_deref(),
        Some("step")
    );
    assert_eq!(
        package.get_block("chain").unwrap().instantiations[0].block,
        "identity"
    );
    let evaluator = BlockEvaluator::prepare(&result, "design").unwrap();
    let state = evaluator.initial_state(RegisterInit::AllZeros).unwrap();
    let input = IrValue::make_ubits(8, 17).unwrap();
    let inverted = IrValue::make_ubits(8, 238).unwrap();
    let outputs = evaluator
        .step(&state, std::slice::from_ref(&input))
        .unwrap()
        .outputs;
    assert_eq!(outputs, [inverted.clone(), inverted, input]);
}

#[test]
fn different_implementations_specialize_in_a_stable_order() {
    let package = Parser::new(DESIGN).parse_and_verify_package().unwrap();
    let mut rules = [
        replace(&["first", "step"], "invert"),
        Replacement {
            targets: vec![ScopedInstancePath {
                scope: None,
                path: vec!["second".into(), "step".into()],
            }],
            implementation: Implementation::ExternalModule("GateCell".into()),
        },
    ];
    let result = replace_instances(&package, "design", &rules).unwrap();
    let instances = &result.get_top_block().unwrap().instantiations;
    assert_ne!(instances[0].block, instances[1].block);
    let second = result.get_block(&instances[1].block).unwrap();
    assert_eq!(second.instantiations[0].block, "identity");
    assert_eq!(second.instantiations[0].rtl_module_name(), Some("GateCell"));
    let err = replace_instances(&result, "design", &rules[1..]).unwrap_err();
    assert!(err.contains("external instance"), "{err}");
    rules.reverse();
    assert_eq!(
        replace_instances(&package, "design", &rules)
            .unwrap()
            .to_string(),
        result.to_string()
    );
}

#[test]
fn unscoped_sites_match_all_uses_but_only_below_the_selected_top() {
    let package = Parser::new(DESIGN).parse_and_verify_package().unwrap();
    let rule = replace(&["step"], "invert");
    let result = replace_instances(&package, "design", &[rule]).unwrap();
    let parents = &result.get_top_block().unwrap().instantiations;
    // Including the third, unnamed use of chain.
    for parent in parents {
        let chain = result.get_block(&parent.block).unwrap();
        assert_eq!(chain.instantiations[0].block, "invert");
    }
    // "first.step" exists in the package, but only above the selected top.
    let rule = replace(&["first", "step"], "invert");
    let err = replace_instances(&package, "chain", &[rule]).unwrap_err();
    assert!(
        err.contains("first.step") && err.contains("matches no reachable"),
        "{err}"
    );
}

#[test]
fn scoped_rule_follows_unnamed_ancestors_and_conflicts_per_occurrence() {
    let package = Parser::new(DESIGN).parse_and_verify_package().unwrap();
    let mut rule = replace(&["step"], "invert");
    rule.targets[0].scope = Some("chain".into());
    let result = replace_instances(&package, "design", std::slice::from_ref(&rule)).unwrap();
    let parents = &result.get_top_block().unwrap().instantiations;
    assert!(parents.iter().all(|inst| inst.block == parents[0].block));
    let variant = result.get_block(&parents[0].block).unwrap();
    assert_eq!(variant.instantiations[0].block, "invert");
    assert_eq!(
        result.get_block("chain").unwrap().instantiations[0].block,
        "identity"
    );
    // Only the specialized variant is reachable after the first pass.
    let err = replace_instances(&result, "design", std::slice::from_ref(&rule)).unwrap_err();
    assert!(
        err.contains("no reachable block") && err.contains("chain"),
        "{err}"
    );
    for other in [
        replace(&["first", "step"], "invert"),
        replace(&["first"], "invert"),
    ] {
        let error = replace_instances(&package, "design", &[rule.clone(), other]).unwrap_err();
        assert!(
            error.contains("overlapping")
                && error.contains("chain/step")
                && error.contains("first"),
            "{error}"
        );
    }
}

#[test]
fn overriding_top_keeps_callers_after_late_replacements() {
    let package = Parser::new(DESIGN).parse_and_verify_package().unwrap();
    // In the input, design calls chain and precedes invert.
    let result = replace_instances(&package, "chain", &[replace(&["step"], "invert")]).unwrap();
    let reparsed = Parser::new(&result.to_string())
        .parse_and_verify_package()
        .unwrap();
    let chain = reparsed.get_top_block().unwrap();
    assert_eq!(chain.name, "chain");
    assert_eq!(chain.instantiations[0].block, "invert");
    assert_eq!(
        reparsed.get_block("design").unwrap().instantiations[0].block,
        "chain"
    );
}

#[test]
fn unrelated_opaque_sibling_and_unused_function_survive() {
    let source = r#"package design
fn unused(x: bits[8] id=1) -> bits[8] {
  ret y: bits[8] = identity(x, id=2)
}
block old() {}
block new_child() {}
top block design() {
  instantiation other(module_name=vendor_cell, ports={}, kind=opaque_extern_block)
  instantiation child(block=old, source_name=child, kind=block)
}
"#;
    let package = Parser::new(source).parse_and_verify_package().unwrap();
    let result =
        replace_instances(&package, "design", &[replace(&["child"], "new_child")]).unwrap();
    assert!(result.get_fn("unused").is_some());
    assert!(result.get_block("old").is_some());
    let instances = &result.get_top_block().unwrap().instantiations;
    assert_eq!(instances[0].rtl_module_name(), Some("vendor_cell"));
    assert_eq!(instances[1].block, "new_child");
}

#[test]
fn rejects_incompatible_bindings_before_emitting_a_package() {
    let source = format!(
        r#"{DESIGN}
block packed(d: bits[4][2], q: bits[8]) {{
  d: bits[4][2] = input_port(name=d, id=20)
  zero: bits[8] = literal(value=0, id=21)
  q: () = output_port(zero, name=q, id=22)
}}
block swapped(d: bits[8], q: bits[8]) {{
  q: bits[8] = input_port(name=q, id=23)
  d: () = output_port(q, name=d, id=24)
}}
block clocked(clk: clock) {{}}
block resettable(rst: bits[1]) {{
  #![reset(port="rst", asynchronous=false, active_low=true)]
  rst: bits[1] = input_port(name=rst, id=25)
}}
block missing() {{}}
block extra(d: bits[8], q: bits[8], en: bits[1]) {{
  d: bits[8] = input_port(name=d, id=26)
  en: bits[1] = input_port(name=en, id=27)
  q: () = output_port(d, name=q, id=28)
}}
"#
    );
    let package = Parser::new(&source).parse_and_verify_package().unwrap();
    for (block, expected) in [
        ("packed", "input bits[4][2]"),
        ("swapped", "output bits[8]"),
        ("clocked", "clock mismatch"),
        ("resettable", "reset mismatch"),
        ("missing", "missing input port 'd'"),
        ("extra", "unexpected input port 'en'"),
        ("design", "recursive"),
    ] {
        let err = replace_instances(&package, "design", &[replace(&["first", "step"], block)])
            .unwrap_err();
        assert!(
            err.contains("first.step") && err.contains(expected),
            "{err}"
        );
    }
}

#[test]
fn replacement_checks_feedback_through_the_selected_bit() {
    let source = r#"package feedback
block zero(d: bits[2], q: bits[1]) {
  d: bits[2] = input_port(name=d, id=1)
  z: bits[1] = literal(value=0, id=2)
  q: () = output_port(z, name=q, id=3)
}
block low_bit(d: bits[2], q: bits[1]) {
  d: bits[2] = input_port(name=d, id=4)
  low: bits[1] = bit_slice(d, start=0, width=1, id=5)
  q: () = output_port(low, name=q, id=6)
}
top block parent(seed: bits[1], result: bits[1]) {
  instantiation first(block=zero, source_name=first, kind=block)
  seed: bits[1] = input_port(name=seed, id=7)
  a: bits[1] = instantiation_output(instantiation=first, port_name=q, id=8)
  x: bits[2] = concat(a, seed, id=9)
  drive: () = instantiation_input(x, instantiation=first, port_name=d, id=10)
  result: () = output_port(a, name=result, id=11)
}
"#;
    let rules = [replace(&["first"], "low_bit")];
    let package = Parser::new(source).parse_and_verify_package().unwrap();
    replace_instances(&package, "parent", &rules).unwrap();

    // Moving the feedback to bit zero closes the loop through low_bit.
    let cyclic = source.replace("concat(a, seed", "concat(seed, a");
    let package = Parser::new(&cyclic).parse_and_verify_package().unwrap();
    let err = replace_instances(&package, "parent", &rules).unwrap_err();
    assert!(err.contains("combinational cycle"), "{err}");
}

#[test]
fn detects_combinational_feedback_introduced_by_replacement() {
    let source = test_fixtures::SIBLING_STATE
        .replace("left(block=leaf,", "left(block=leaf, source_name=left,")
        .replace("right(block=leaf,", "right(block=leaf, source_name=right,");
    let source = format!(
        r#"{source}
block wire_through(clk: clock, d: bits[32], out: bits[32]) {{
  d: bits[32] = input_port(name=d, id=11)
  out: () = output_port(d, name=out, id=12)
}}
"#
    );
    let package = Parser::new(&source).parse_and_verify_package().unwrap();
    let rules = [
        replace(&["left"], "wire_through"),
        replace(&["right"], "wire_through"),
    ];
    replace_instances(&package, "pair", &rules[..1]).unwrap();
    let err = replace_instances(&package, "pair", &rules).unwrap_err();
    assert!(err.contains("cycle"), "{err}");

    // Rewriting a shared stage can close the same loop in its caller.
    let source = source.replace("(block=leaf,", "(block=stage,").replace(
        "top block pair(",
        r#"block stage(clk: clock, d: bits[32], out: bits[32]) {
  instantiation delay(block=leaf, source_name=delay, kind=block)
  d: bits[32] = input_port(name=d, id=13)
  w: () = instantiation_input(d, instantiation=delay, port_name=d, id=14)
  q: bits[32] = instantiation_output(instantiation=delay, port_name=out, id=15)
  out: () = output_port(q, name=out, id=16)
}
top block pair("#,
    );
    let package = Parser::new(&source).parse_and_verify_package().unwrap();
    let err =
        replace_instances(&package, "stage", &[replace(&["delay"], "wire_through")]).unwrap_err();
    assert!(err.contains("cycle"), "{err}");
}
