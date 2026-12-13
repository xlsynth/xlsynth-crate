// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "lean-tests")]
use std::{fmt::Write as _, path::PathBuf, sync::OnceLock};

#[cfg(feature = "lean-tests")]
use xlsynth_g8r::test_utils::interesting_ir_roundtrip_cases;
use xlsynth_lean::{LeanError, LeanModuleName, export_ir_function};
#[cfg(feature = "lean-tests")]
use xlsynth_lean::{LeanEvaluator, LeanFunction, LeanFunctionInputs};
use xlsynth_pir::ir_parser::Parser;
#[cfg(feature = "lean-tests")]
use xlsynth_pir::{
    IrValue,
    ir_eval::{FnEvalResult, eval_fn_in_package},
    random_inputs::{
        BitValuePattern, generate_argument_sets_from_seed, generate_pattern_arguments,
    },
};

const EMPTY_MAP: &str = r#"package empty_map
fn widen(x: bits[4] id=1) -> bits[8] {
  ret result: bits[8] = sign_ext(x, new_bit_count=8, id=2)
}
top fn entry() -> bits[8][0] {
  empty: bits[4][0] = array(id=3)
  ret result: bits[8][0] = map(empty, to_apply=widen, id=4)
}"#;

const MAP: &str = include_str!("fixtures/word_map.ir");

#[test]
fn rejects_incorrect_widths_even_when_lean_could_infer_a_usable_word() {
    // Slicing off the low bit works at either width. Only the intermediate
    // operation's declared width is inconsistent with its operands.
    let module = LeanModuleName::new("Generated.Function").unwrap();
    for op in ["add(x, x, id=2)", "reverse(x, id=2)", "xor(x, x, id=2)"] {
        let ir = format!(
            "package widths
top fn entry(x: bits[8] id=1) -> bits[1] {{
  value: bits[16] = {op}
  ret low: bits[1] = bit_slice(value, start=0, width=1, id=3)
}}"
        );
        let package = Parser::new(&ir).parse_package().unwrap();
        assert!(matches!(
            export_ir_function(&package, None, &module),
            Err(LeanError::InvalidIr(_))
        ));
    }
}

#[test]
fn emits_typed_lean_for_array_map() {
    let pkg = Parser::new(MAP).parse_and_validate_package().unwrap();
    let module = LeanModuleName::new("Generated.Function").unwrap();
    let f = export_ir_function(&pkg, None, &module).unwrap();
    assert_eq!(f.lean_source(), include_str!("goldens/word_map.lean"));
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    assert_eq!(
        f.write_to(root).unwrap(),
        root.join("Generated/Function.lean")
    );
    assert_eq!(std::fs::read_dir(root).unwrap().count(), 1);
    assert_eq!(
        std::fs::read_dir(root.join("Generated")).unwrap().count(),
        1
    );
    assert_eq!(
        std::fs::read_to_string(root.join("Generated/Function.lean")).unwrap(),
        f.lean_source()
    );
}

#[test]
fn rejects_both_partial_products_even_in_a_callee() {
    for op in ["smulp", "umulp"] {
        let text = format!(
            r#"package p
fn child(x: bits[8] id=1) -> (bits[8], bits[8]) {{
  ret p: (bits[8], bits[8]) = {op}(x, x, id=2)
}}
top fn entry(x: bits[8] id=3) -> (bits[8], bits[8]) {{
  ret result: (bits[8], bits[8]) = invoke(x, to_apply=child, id=4)
}}"#
        );
        let pkg = Parser::new(&text).parse_and_validate_package().unwrap();
        let module = LeanModuleName::new("Generated.Function").unwrap();
        let error = export_ir_function(&pkg, None, &module).unwrap_err();
        assert!(
            matches!(error, LeanError::UnsupportedIr { function, op: actual, id: 2, .. } if function == "child" && actual == op)
        );
    }
}

#[test]
fn rejects_unused_events_and_allows_selecting_an_unrelated_pure_function() {
    let text = r#"package p
fn clean(a: bits[1] id=1) -> bits[1] { ret x: bits[1] = not(a, id=2) }
top fn checked(a: bits[1] id=3) -> bits[1] {
  c: () = cover(a, label="hit", id=4)
  ret x: bits[1] = identity(a, id=5)
}"#;
    let pkg = Parser::new(text).parse_and_validate_package().unwrap();
    let module = LeanModuleName::new("Generated.Function").unwrap();
    assert!(
        matches!(export_ir_function(&pkg, None, &module), Err(LeanError::UnsupportedIr { op, id: 4, .. }) if op == "cover")
    );
    export_ir_function(&pkg, Some("clean"), &module).unwrap();
}

/// Shares the compiled Lean support modules across integration tests.
#[cfg(feature = "lean-tests")]
fn evaluator() -> &'static LeanEvaluator {
    static EVALUATOR: OnceLock<LeanEvaluator> = OnceLock::new();
    EVALUATOR.get_or_init(|| {
        let exe = std::env::var_os("XLSYNTH_LEAN").expect("set XLSYNTH_LEAN");
        LeanEvaluator::new(PathBuf::from(exe)).unwrap()
    })
}

/// Runs the real Lean module against the original, unmodified PIR function.
#[cfg(feature = "lean-tests")]
fn check_differential(ir: &str) {
    check_differential_with_inputs(ir, &[]);
}

#[cfg(feature = "lean-tests")]
fn check_differential_with_inputs(ir: &str, extra: &[Vec<IrValue>]) -> LeanFunction {
    let pkg = Parser::new(ir).parse_and_validate_package().unwrap();
    let top = pkg.get_top_fn().unwrap();
    let f = export_ir_function(
        &pkg,
        None,
        &LeanModuleName::new("Generated.Function").unwrap(),
    )
    .unwrap();
    let mut inputs = generate_argument_sets_from_seed(top, 0x51cafe, 64);
    inputs.push(generate_pattern_arguments(top, BitValuePattern::Zero));
    inputs.push(generate_pattern_arguments(top, BitValuePattern::AllOnes));
    inputs.extend_from_slice(extra);
    let results = evaluator()
        .eval_ir_function_batch(&f, &inputs)
        .unwrap_or_else(|e| panic!("{e}\n{}", f.lean_source()));
    assert_eq!(results.len(), inputs.len());
    for (args, actual) in inputs.iter().zip(results) {
        let FnEvalResult::Success(expected) = eval_fn_in_package(&pkg, top, args) else {
            panic!("PIR evaluation failed for {args:?}")
        };
        assert_eq!(actual, expected.value, "{ir}\n{args:?}");
    }
    f
}

#[cfg(feature = "lean-tests")]
#[test]
fn evaluates_mixed_signatures_and_repeated_module_names_together() {
    let module = LeanModuleName::new("Generated.Function").unwrap();
    let packages = [
        "package p\ntop fn entry(x: bits[8] id=1) -> bits[8] { ret n: bits[8] = neg(x, id=2) }",
        "package p\ntop fn entry(x: bits[8] id=1) -> bits[8] { ret n: bits[8] = not(x, id=2) }",
        "package p\ntop fn entry() -> () { ret t: () = tuple(id=1) }",
        MAP,
        MAP,
    ]
    .map(|ir| Parser::new(ir).parse_and_validate_package().unwrap());
    let functions = packages
        .each_ref()
        .map(|p| export_ir_function(p, None, &module).unwrap());
    let inputs = packages
        .iter()
        .zip([2, 2, 1, 3, 0])
        .map(|(p, count)| generate_argument_sets_from_seed(p.get_top_fn().unwrap(), 47, count))
        .collect::<Vec<_>>();
    let batches = functions
        .iter()
        .zip(&inputs)
        .map(|(function, input_cases)| LeanFunctionInputs {
            function,
            input_cases,
        })
        .collect::<Vec<_>>();
    let expected = packages
        .iter()
        .zip(&inputs)
        .map(|(p, cases)| {
            cases
                .iter()
                .map(|args| {
                    let FnEvalResult::Success(result) =
                        eval_fn_in_package(p, p.get_top_fn().unwrap(), args)
                    else {
                        panic!("PIR failed on {args:?}");
                    };
                    result.value
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    assert_eq!(evaluator().eval_ir_functions(&batches).unwrap(), expected);
    assert!(evaluator().eval_ir_functions(&[]).unwrap().is_empty());
}

#[cfg(feature = "lean-tests")]
#[test]
fn evaluates_word_operations_and_aggregate_interfaces() {
    check_differential(
        "package nullary\ntop fn empty() -> bits[0] { ret concat.1: bits[0] = concat(id=1) }",
    );
    for ir in [
        MAP,
        include_str!("fixtures/word_ops.ir"),
        include_str!("fixtures/word_ext.ir"),
    ] {
        check_differential(ir);
    }
    for case in interesting_ir_roundtrip_cases() {
        check_differential(case.ir_text);
    }
}

#[cfg(feature = "lean-tests")]
#[test]
fn imported_bitvec_module_uses_xls_signed_division() {
    let ir = r#"package division
top fn divide(x: bits[8] id=1, y: bits[8] id=2) -> bits[8] {
  ret result: bits[8] = sdiv(x, y, id=3)
}"#;
    let package = Parser::new(ir).parse_and_validate_package().unwrap();
    let module = LeanModuleName::new("BitVec").unwrap();
    let function = export_ir_function(&package, None, &module).unwrap();
    let inputs = [[1, 0], [0xff, 0], [0xf4, 3]]
        .map(|args| args.map(|v| IrValue::make_ubits(8, v).unwrap()).to_vec());
    let actual = evaluator()
        .eval_ir_function_batch(&function, &inputs)
        .unwrap();
    assert_eq!(actual.len(), inputs.len());
    let top = package.get_top_fn().unwrap();
    for (args, value) in inputs.iter().zip(actual) {
        let FnEvalResult::Success(expected) = eval_fn_in_package(&package, top, args) else {
            panic!("PIR evaluation failed for {args:?}");
        };
        assert_eq!(value, expected.value, "signed division for {args:?}");
    }
}

#[cfg(feature = "lean-tests")]
#[test]
fn evaluates_a_long_chain_of_shared_additions() {
    // A long chain must compile under Lean's defaults. At 16 bits,
    // dropping any whole subtree changes the answer for an odd input.
    const LAST_ID: usize = 1 + 5120;
    let mut ir = String::from("package depth\ntop fn main(n1: bits[16] id=1) -> bits[16] {\n");
    for i in 2..=LAST_ID {
        let prefix = if i == LAST_ID { "ret " } else { "" };
        writeln!(ir, "  {prefix}n{i}: bits[16] = add(n{}, n1, id={i})", i - 1).unwrap();
    }
    ir.push_str("}\n");
    check_differential(&ir);
}

#[cfg(feature = "lean-tests")]
#[test]
fn evaluates_nested_word_operands_and_shared_results() {
    let mut ir = String::from(
        "package words\ntop fn step(x: bits[8] id=1, key: bits[8] id=2) -> bits[8] {\n",
    );
    let mut previous = "x".to_owned();
    for i in 0..81 {
        writeln!(ir, "  a{i}: bits[8] = add({previous}, key, id={})", i + 3).unwrap();
        previous = format!("a{i}");
    }
    // Modulo reads its divisor twice in Lean. After it, subtraction must
    // keep its computed operand on the right. The final addition shares it.
    ir.push_str(
        "  rem: bits[8] = umod(key, a80, id=84)\n\
         r: bits[8] = reverse(rem, id=85)\n\
         d: bits[8] = sub(key, r, id=86)\n\
         ret out: bits[8] = add(d, d, id=87)\n}\n",
    );
    check_differential(&ir);
}

#[cfg(feature = "lean-tests")]
#[test]
fn evaluates_transformed_operands_across_a_leaf_boundary() {
    let mut ir = String::from(
        "package words\ntop fn step(x: bits[8] id=1, key: bits[8] id=2) -> bits[8] {\n\
         a0: bits[8] = add(x, key, id=3)\n",
    );
    // The first leaf ends after k40. Both the running word and k40
    // must cross the cut. Subtraction makes operand order observable.
    for i in 1..=42 {
        let id = i * 4;
        writeln!(ir, "r{i}: bits[8] = reverse(a{}, id={id})", i - 1).unwrap();
        writeln!(ir, "p{i}: bits[8] = not(r{i}, id={})", id + 1).unwrap();
        writeln!(ir, "k{i}: bits[8] = neg(key, id={})", id + 2).unwrap();
        let operands = if i % 2 == 0 {
            format!("k{i}, p{i}")
        } else {
            format!("p{i}, k{i}")
        };
        writeln!(ir, "a{i}: bits[8] = sub({operands}, id={})", id + 3).unwrap();
    }
    // The second use of k42 prevents nesting it inside a42.
    ir.push_str("ret out: bits[8] = xor(a42, k42, id=172)\n}\n");
    check_differential(&ir);
}

#[cfg(feature = "lean-tests")]
#[test]
fn evaluates_a_short_function_with_thousands_of_selector_cases() {
    // Each group needs a value from the preceding group. The selector uses
    // all four groups and a flat case literal exceeds Lean's recursion limit.
    const WORDS: usize = 193;
    let mut ir = String::from(
        "package arms\ntop fn main(x: bits[13] id=1, y: bits[13] id=2) -> bits[13] {\n",
    );
    let mut previous = String::from("x");
    for i in 0..WORDS {
        writeln!(ir, "  w{i}: bits[13] = add({previous}, y, id={})", i + 3).unwrap();
        previous = format!("w{i}");
    }
    let cases = (0..8191)
        .map(|i| format!("w{}", (i * 71 + 3) % WORDS))
        .collect::<Vec<_>>()
        .join(", ");
    writeln!(
        ir,
        "  ret result: bits[13] = sel(x, cases=[{cases}], default=y, id={})\n}}",
        WORDS + 3
    )
    .unwrap();
    // These first four indices select w3, w81, w152 and w192.
    let inputs = [0, 31, 32, 38, 8190, 8191].map(|index| {
        vec![
            IrValue::make_ubits(13, index).unwrap(),
            IrValue::make_ubits(13, 1).unwrap(),
        ]
    });
    check_differential_with_inputs(&ir, &inputs);
}

#[cfg(feature = "lean-tests")]
#[test]
fn evaluates_exhaustive_selector_and_masked_selectors_across_pieces() {
    // With 64 distinct values the selectors are in the next group. The
    // exhaustive lookup still needs its last value as a separate fallback.
    // With two alternating values the same 64-entry tables are local.
    for distinct in [64, 2] {
        let mut ir = String::from(
            "package arms\ntop fn pick(i: bits[6] id=1, s: bits[64] id=2) -> (bits[8], bits[8], bits[8]) {\n",
        );
        for i in 0..distinct {
            let value = if distinct == 64 { (i + 34) % 64 } else { i + 1 };
            writeln!(ir, "  w{i}: bits[8] = literal(value={value}, id={})", i + 3).unwrap();
        }
        let mut wires = (0..64)
            .map(|i| format!("w{}", i % distinct))
            .collect::<Vec<_>>();
        let cases = wires.join(", ");
        wires.swap(31, 32);
        let priority = wires.join(", ");
        writeln!(
            ir,
            "  indexed: bits[8] = sel(i, cases=[{cases}], id=67)\n\
               first: bits[8] = priority_sel(s, cases=[{priority}], default=w0, id=68)\n\
               merged: bits[8] = one_hot_sel(s, cases=[{cases}], id=69)\n\
               ret out: (bits[8], bits[8], bits[8]) = tuple(indexed, first, merged, id=70)\n}}"
        )
        .unwrap();
        // Bits 31 and 32 distinguish the two orders across the piece
        // boundary. With both set, priority returns 2 in the segmented
        // model and one-hot combines 1 and 2 into 3.
        let inputs = [
            (0, 0),
            (31, 1 << 31),
            (32, 1 << 32),
            (31, 3 << 31),
            (63, 1 << 63),
        ]
        .map(|(i, mask)| {
            vec![
                IrValue::make_ubits(6, i).unwrap(),
                IrValue::make_ubits(64, mask).unwrap(),
            ]
        });
        let model = check_differential_with_inputs(&ir, &inputs);
        let table = if distinct == 64 {
            // Two pieces per ordered list. Indexed and one-hot share a
            // producer, but all three selectors consume their own table.
            assert_eq!(model.lean_source().matches(":: tail").count(), 4);
            "List.toArray"
        } else {
            "Array.append"
        };
        assert_eq!(model.lean_source().matches(table).count(), 3);
    }
}

#[cfg(feature = "lean-tests")]
#[test]
fn evaluates_wide_nary_operations_and_arrays() {
    let operands: Vec<_> = (0..2048)
        .map(|i| if i % 5 < 2 { "x" } else { "y" })
        .collect();
    // Concat mixes widths 1 and 2, in bits or in array elements.
    let concat_len = operands.len() + operands.iter().filter(|&&name| name == "y").count();
    let operands = operands.join(", ");
    for (op, x_ty, y_ty, result_ty) in [
        (
            "concat",
            "bits[1]",
            "bits[2]",
            format!("bits[{concat_len}]"),
        ),
        (
            "array_concat",
            "bits[8][1]",
            "bits[8][2]",
            format!("bits[8][{concat_len}]"),
        ),
        ("nor", "bits[8]", "bits[8]", "bits[8]".into()),
        ("array", "bits[8]", "bits[8]", "bits[8][2048]".into()),
    ] {
        check_differential(&format!(
            "package wide\ntop fn entry(x: {x_ty} id=1, y: {y_ty} id=2) -> {result_ty} {{\n  ret result: {result_ty} = {op}({operands}, id=3)\n}}"
        ));
    }
    let values = (0..1025)
        .map(|i| (i % 256).to_string())
        .collect::<Vec<_>>()
        .join(", ");
    check_differential(&format!(
        "package wide_literal\ntop fn entry() -> bits[8][1025] {{\n  ret result: bits[8][1025] = literal(value=[{values}], id=1)\n}}"
    ));
}

#[cfg(feature = "lean-tests")]
#[test]
fn evaluates_nested_array_pieces_in_element_order() {
    // The last part of each array is ready first. The original row is
    // still needed after the update, including for out-of-bounds indices.
    let mut ir = String::from(
        "package nested\ntop fn f(x: bits[8] id=1, i: bits[7] id=2, j: bits[7] id=3) -> (bits[8][65], bits[8][65]) {\n",
    );
    let mut words = vec!["x".to_owned()];
    for n in 1..65 {
        let prev = &words[n - 1];
        writeln!(ir, "w{n}: bits[8] = add({prev}, x, id={})", n + 3).unwrap();
        words.push(format!("w{n}"));
    }
    words.reverse();
    let words = words.join(", ");
    let first = ["changed"; 32].join(", ");
    let last = ["row"; 33].join(", ");
    writeln!(
        ir,
        "row: bits[8][65] = array({words}, id=68)
  changed: bits[8][65] = array_update(row, x, indices=[i], id=69)
  rows: bits[8][65][65] = array({first}, {last}, id=70)
  selected: bits[8][65] = array_index(rows, indices=[j], id=71)
  ret result: (bits[8][65], bits[8][65]) = tuple(row, selected, id=72)
}}"
    )
    .unwrap();
    check_differential(&ir);
}

#[cfg(feature = "lean-tests")]
#[test]
fn evaluates_deep_tuple_input_and_output() {
    let input_ty = ["bits[8]"; 786].join(", ");
    let output_ty = ["bits[8]"; 201].join(", ");
    let fields = (0..201)
        .map(|i| if i % 3 == 0 { "first" } else { "last" })
        .collect::<Vec<_>>()
        .join(", ");
    check_differential(&format!(
        r#"package deep_tuple
top fn entry(t: ({input_ty}) id=1) -> ({output_ty}) {{
  first: bits[8] = tuple_index(t, index=0, id=2)
  last: bits[8] = tuple_index(t, index=785, id=3)
  ret result: ({output_ty}) = tuple({fields}, id=4)
}}"#
    ));
}

#[cfg(feature = "lean-tests")]
#[test]
fn evaluates_array_of_computed_tuple_field() {
    check_differential(
        r#"package computed_element
top fn entry(a: (bits[2], bits[2], bits[2], bits[2])[2] id=1) -> bits[2][2] {
  x: bits[256] = literal(value=0xabcd, id=2)
  i: bits[8] = encode(x, id=3)
  t: (bits[2], bits[2], bits[2], bits[2]) = array_index(a, indices=[i], id=4)
  v: bits[2] = tuple_index(t, index=3, id=5)
  ret result: bits[2][2] = array(v, v, id=6)
}"#,
    );
}

#[test]
fn rejects_zero_length_arrays_in_exported_functions() {
    let module = LeanModuleName::new("Generated.Function").unwrap();
    for (text, function, op, id) in [
        (EMPTY_MAP, "entry", "array", 3),
        (
            r#"package nested_param
top fn entry(x: (bits[4], bits[8][0])[2] id=1) -> () {
  ret result: () = tuple(id=2)
}"#,
            "entry",
            "param",
            1,
        ),
        (
            r#"package empty_result
top fn entry() -> bits[8][0] {
  ret result: bits[8][0] = array(id=1)
}"#,
            "entry",
            "array",
            1,
        ),
    ] {
        let package = Parser::new(text).parse_and_validate_package().unwrap();
        assert!(matches!(
            export_ir_function(&package, None, &module),
            Err(LeanError::UnsupportedIr { function: f, op: o, id: i, reason: "zero-length array" })
                if (f.as_str(), o.as_str(), i) == (function, op, id)
        ));
    }
}

#[test]
fn checks_unused_nodes_only_in_reachable_functions_for_zero_length_arrays() {
    let text = r#"package p
fn child() -> bits[8] {
  dead: bits[8][0] = array(id=1)
  ret result: bits[8] = literal(value=0, id=2)
}
top fn entry() -> bits[8] {
  ret result: bits[8] = invoke(to_apply=child, id=3)
}
fn clean(x: bits[0][2] id=4) -> () {
  ret result: () = tuple(id=5)
}"#;
    let package = Parser::new(text).parse_and_validate_package().unwrap();
    let module = LeanModuleName::new("Generated.Function").unwrap();
    assert!(matches!(
        export_ir_function(&package, None, &module),
        Err(LeanError::UnsupportedIr { function, id: 1, reason: "zero-length array", .. })
            if function == "child"
    ));
    export_ir_function(&package, Some("clean"), &module).unwrap();
}
