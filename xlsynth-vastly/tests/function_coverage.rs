// SPDX-License-Identifier: Apache-2.0

//! Check helper results across plain and instrumented simulation and verify
//! that coverage counts belong to the corresponding source expressions.

use std::collections::BTreeMap;

use xlsynth_vastly::CompiledPipelineModule;
use xlsynth_vastly::CoverageCounters;
use xlsynth_vastly::Env;
use xlsynth_vastly::Error;
use xlsynth_vastly::LogicBit;
use xlsynth_vastly::PipelineCycle;
use xlsynth_vastly::PipelineStimulus;
use xlsynth_vastly::Signedness;
use xlsynth_vastly::SourceText;
use xlsynth_vastly::Value4;
use xlsynth_vastly::compile_pipeline_module;
use xlsynth_vastly::eval_combo_seeded;
use xlsynth_vastly::eval_combo_seeded_with_coverage;
use xlsynth_vastly::plan_combo_eval;
use xlsynth_vastly::render_annotated_source;
use xlsynth_vastly::run_pipeline_and_collect_coverage;
use xlsynth_vastly::run_pipeline_and_collect_outputs;
use xlsynth_vastly::step_pipeline_state_with_env;

fn vbits(width: u32, signedness: Signedness, msb: &str) -> Value4 {
    assert_eq!(msb.len(), width as usize);
    let mut bits = Vec::with_capacity(width as usize);
    for c in msb.chars().rev() {
        bits.push(match c {
            '0' => LogicBit::Zero,
            '1' => LogicBit::One,
            'x' | 'X' => LogicBit::X,
            'z' | 'Z' => LogicBit::Z,
            _ => panic!("bad bit char {c}"),
        });
    }
    Value4::new(width, signedness, bits)
}

fn output_snapshot(
    m: &CompiledPipelineModule,
    values: &BTreeMap<String, Value4>,
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for p in &m.combo.output_ports {
        out.insert(
            p.name.clone(),
            values.get(&p.name).unwrap().to_bit_string_msb_first(),
        );
    }
    out
}

fn build_seed_env(
    m: &CompiledPipelineModule,
    inputs: &BTreeMap<String, Value4>,
    clk_msb: &str,
) -> Env {
    let mut seed = Env::new();
    seed.insert(m.clk_name.clone(), vbits(1, Signedness::Unsigned, clk_msb));
    for (k, v) in inputs {
        seed.insert(k.clone(), v.clone());
    }
    seed
}

fn eval_step_and_compare(
    m: &CompiledPipelineModule,
    plan: &xlsynth_vastly::ComboEvalPlan,
    inputs: &BTreeMap<String, Value4>,
    clk_msb: &str,
    src: &SourceText,
    cov: &mut CoverageCounters,
) -> BTreeMap<String, String> {
    let seed = build_seed_env(m, inputs, clk_msb);
    let plain = eval_combo_seeded(&m.combo, plan, &seed).unwrap();
    let covered =
        eval_combo_seeded_with_coverage(&m.combo, plan, &seed, src, cov, &m.fn_meta).unwrap();
    let plain_snapshot = output_snapshot(m, &plain);
    let covered_snapshot = output_snapshot(m, &covered);
    assert_eq!(covered_snapshot, plain_snapshot);
    covered_snapshot
}

fn run_combinational_pipeline_with_output_equivalence(
    m: &CompiledPipelineModule,
    stimulus: &PipelineStimulus,
    src: &SourceText,
) -> (Vec<BTreeMap<String, String>>, CoverageCounters) {
    assert!(
        m.seqs.is_empty(),
        "helper only supports combinational pipeline modules"
    );
    let plan = plan_combo_eval(&m.combo).unwrap();
    let mut cov = CoverageCounters::default();
    cov.register_functions(&m.fn_meta);
    let mut coverage_steps: Vec<BTreeMap<String, String>> = Vec::new();
    let mut cycle_low_outputs: Vec<BTreeMap<String, String>> = Vec::new();

    let c0 = stimulus.cycles.first().expect("stimulus must be non-empty");
    coverage_steps.push(eval_step_and_compare(
        m, &plan, &c0.inputs, "0", src, &mut cov,
    ));

    for (cyc_idx, cyc) in stimulus.cycles.iter().enumerate() {
        if cyc_idx != 0 {
            coverage_steps.push(eval_step_and_compare(
                m,
                &plan,
                &cyc.inputs,
                "0",
                src,
                &mut cov,
            ));
        }
        coverage_steps.push(eval_step_and_compare(
            m,
            &plan,
            &cyc.inputs,
            "1",
            src,
            &mut cov,
        ));
        let low = eval_step_and_compare(m, &plan, &cyc.inputs, "0", src, &mut cov);
        cycle_low_outputs.push(low.clone());
        coverage_steps.push(low);
    }

    let init = m.initial_state_x();
    let harness_low_outputs: Vec<BTreeMap<String, String>> =
        run_pipeline_and_collect_outputs(m, stimulus, &init)
            .unwrap()
            .into_iter()
            .map(|values| output_snapshot(m, &values))
            .collect();
    assert_eq!(cycle_low_outputs, harness_low_outputs);

    (coverage_steps, cov)
}

fn build_function_expr_ternary_module(lhs_decl: &str, op: &str, rhs: &str) -> String {
    format!(
        "module m(input logic clk, input {lhs_decl} sel, input logic a, input logic b, output logic y);\n  function automatic logic pick(input {lhs_decl} s, input logic t, input logic f);\n    begin\n      pick = ((s {op} {rhs}) ? t : f);\n    end\n  endfunction\n  assign y = pick(sel, a, b);\nendmodule\n"
    )
}

fn make_sel_cycle(sel: Value4, a_msb: &str, b_msb: &str) -> PipelineCycle {
    PipelineCycle {
        inputs: [
            ("sel".to_string(), sel),
            ("a".to_string(), vbits(1, Signedness::Unsigned, a_msb)),
            ("b".to_string(), vbits(1, Signedness::Unsigned, b_msb)),
        ]
        .into_iter()
        .collect(),
    }
}

#[test]
fn function_arguments_use_formal_widths_during_evaluation() {
    let dut = r#"module m(
  input logic clk, output wire [11:0] fills, output logic [11:0] q,
  output wire [1:0] high_bits, output wire [3:0] carry,
  output wire [3:0] cast_sum, output wire [3:0] shifted
);
  function automatic logic [3:0] copy4(input logic [3:0] v);
    begin
      copy4 = v;
    end
  endfunction
  function automatic logic [1:0] probe(input logic [3:0] a, input logic [5:0] b);
    begin
      probe = {a[3], b[5]};
    end
  endfunction
  assign fills = {copy4('1), copy4('x), copy4('z)};
  assign high_bits = probe('1, 'z);
  assign carry = copy4(2'b11 + 2'b01);
  assign cast_sum = copy4($unsigned(2'b11 + 2'b01));
  assign shifted = copy4(2'sb10 >>> 1);
  always_ff @(posedge clk) q <= {copy4('1), copy4('x), copy4('z)};
endmodule
"#;
    let module = compile_pipeline_module(dut).unwrap();
    let plan = plan_combo_eval(&module.combo).unwrap();
    let source = SourceText::new(dut.to_owned());
    let inputs = BTreeMap::new();
    let mut cov = CoverageCounters::default();
    let outputs = eval_step_and_compare(&module, &plan, &inputs, "1", &source, &mut cov);
    assert_eq!(outputs["fills"], "1111xxxxzzzz");
    assert_eq!(outputs["high_bits"], "1z");
    assert_eq!(outputs["carry"], "0100");
    // The cast operand is self-determined. The shift retains its own sign.
    assert_eq!(outputs["cast_sum"], "0000");
    assert_eq!(outputs["shifted"], "1111");

    let env = build_seed_env(&module, &inputs, "1");
    let next = step_pipeline_state_with_env(&module, &env, &module.initial_state_x()).unwrap();
    assert_eq!(next["q"].to_bit_string_msb_first(), outputs["fills"]);
}

#[test]
fn nested_function_reads_module_signal_shadowed_by_caller_argument() {
    let dut = r#"module m(input logic clk, input logic v, output wire [1:0] y);
  function automatic logic [1:0] capture(input logic x);
    begin
      capture = {v, x};
    end
  endfunction
  function automatic logic [1:0] forward(input logic v);
    begin
      forward = capture(v);
    end
  endfunction
  assign y = forward(1'b0);
endmodule
"#;
    let module = compile_pipeline_module(dut).unwrap();
    let plan = plan_combo_eval(&module.combo).unwrap();
    let source = SourceText::new(dut.to_owned());
    let inputs = BTreeMap::from([("v".into(), vbits(1, Signedness::Unsigned, "1"))]);
    let mut cov = CoverageCounters::default();
    let outputs = eval_step_and_compare(&module, &plan, &inputs, "0", &source, &mut cov);
    assert_eq!(outputs["y"], "10");
    assert_eq!(cov.function_calls["capture"], 1);
}

#[test]
fn function_casez_arm_coverage_is_aggregated_at_definition() {
    let dut = concat!(
        "module m(input logic clk, input logic [1:0] sel, output logic y);\n",
        "  function automatic logic f (input reg [1:0] sel, input reg case0, input reg case1, input reg def);\n",
        "    begin\n",
        "      unique casez (sel)\n",
        "        2'b?1: begin f = case0; end\n",
        "        2'b10: begin f = case1; end\n",
        "        default: begin f = def; end\n",
        "      endcase\n",
        "    end\n",
        "  endfunction\n",
        "  assign y = f(sel, 1'b0, 1'b1, 1'b0);\n",
        "endmodule\n",
    );
    let cm = compile_pipeline_module(dut).unwrap();
    let src = SourceText::new(dut.to_string());

    let stimulus = PipelineStimulus {
        half_period: 5,
        cycles: vec![
            PipelineCycle {
                inputs: [("sel".to_string(), vbits(2, Signedness::Unsigned, "01"))]
                    .into_iter()
                    .collect(),
            },
            PipelineCycle {
                inputs: [("sel".to_string(), vbits(2, Signedness::Unsigned, "10"))]
                    .into_iter()
                    .collect(),
            },
        ],
    };
    let init = BTreeMap::new();

    let mut cov = CoverageCounters::default();
    cov.register_functions(&cm.fn_meta);
    run_pipeline_and_collect_coverage(&cm, &stimulus, &init, &src, &mut cov).unwrap();

    // With 2 cycles and no seq, the harness evaluates combo 3*cycles times, so
    // the function call should be observed 6 times (one call per eval due
    // to the single `assign y = f(...)`).
    assert_eq!(cov.function_calls.get("f").copied().unwrap_or(0), 6);

    let rendered = render_annotated_source(&src, &cov, false);
    let expected = concat!(
        "SKP    1 | module m(input logic clk, input logic [1:0] sel, output logic y);\n",
        "SKP    2 |   function automatic logic f (input reg [1:0] sel, input reg case0, input reg case1, input reg def); // calls=6\n",
        "HIT    3 |     begin\n",
        "HIT    4 |       unique casez (sel)\n",
        "HIT    5 |         [A+]2'b?1: begin f = case0; end[/A]\n",
        "HIT    6 |         [A+]2'b10: begin f = case1; end[/A]\n",
        "MIS    7 |         [A-]default: begin f = def; end[/A]\n",
        "HIT    8 |       endcase\n",
        "HIT    9 |     end\n",
        "SKP   10 |   endfunction\n",
        "HIT   11 |   assign y = f(sel, 1'b0, 1'b1, 1'b0);\n",
        "SKP   12 | endmodule\n",
    );
    assert_eq!(rendered, expected);
}

#[test]
fn ternary_widens_both_arms_with_the_common_signedness() {
    // IEEE 1800-2023 §11.6.1 (Table 11-21) and §§11.8.1–11.8.3.
    // The assignment supplies the width. Both arms determine the sign,
    // even when the selector is known.
    let dut = r#"module m(
  input logic clk, input logic sel, input logic a, input logic signed [0:0] b,
  output wire [2:0] mixed, output wire [2:0] reversed,
  output wire [2:0] arithmetic, output wire [2:0] both_signed,
  output wire [2:0] nested, output wire [2:0] from_fn, output wire [2:0] reduced
);
  function automatic logic signed [2:0] pick(input logic s, input logic t, input logic signed [0:0] f);
    begin
      pick = s ? t : f;
    end
  endfunction
  assign mixed = sel ? a : b;
  assign reversed = sel ? b : a;
  assign arithmetic = sel ? a : (b + 1'sb0);
  assign both_signed = sel ? 1'sb0 : b;
  assign nested = sel ? a : (sel ? 1'sb0 : b);
  assign from_fn = pick(sel, a, b);
  assign reduced = sel ? a : (&(2'sb10 >>> 1));
endmodule
"#;
    let module = compile_pipeline_module(dut).unwrap();
    let plan = plan_combo_eval(&module.combo).unwrap();
    let source = SourceText::new(dut.to_owned());
    for (sel, mixed, reversed, both_signed) in [
        ("0", "001", "000", "111"),
        ("1", "000", "001", "000"),
        ("x", "00x", "00x", "xxx"),
    ] {
        let inputs = BTreeMap::from([
            ("sel".into(), vbits(1, Signedness::Unsigned, sel)),
            ("a".into(), vbits(1, Signedness::Unsigned, "0")),
            ("b".into(), vbits(1, Signedness::Signed, "1")),
        ]);
        let mut cov = CoverageCounters::default();
        let outputs = eval_step_and_compare(&module, &plan, &inputs, "0", &source, &mut cov);
        for port in ["mixed", "arithmetic", "nested", "from_fn", "reduced"] {
            assert_eq!(outputs[port], mixed, "port={port} sel={sel}");
        }
        assert_eq!(outputs["reversed"], reversed, "sel={sel}");
        assert_eq!(outputs["both_signed"], both_signed, "sel={sel}");
        // Propagating unsignedness into the inner conditional must not
        // count its decision twice.
        for counts in cov.ternary_branches.values() {
            assert_eq!(counts.t_taken + counts.f_taken + counts.cond_unknown, 1);
        }
    }
}

#[test]
fn function_expr_ternary_coverage_is_tracked() {
    let dut = concat!(
        "module m(input logic clk, input logic sel, input logic a, input logic b, output logic y);\n",
        "  function automatic logic pick(input logic s, input logic t, input logic f);\n",
        "    begin\n",
        "      pick = s ? t : f;\n",
        "    end\n",
        "  endfunction\n",
        "  assign y = pick(sel, a, b);\n",
        "endmodule\n",
    );
    let cm = compile_pipeline_module(dut).unwrap();
    let src = SourceText::new(dut.to_string());
    let stimulus = PipelineStimulus {
        half_period: 5,
        cycles: vec![
            PipelineCycle {
                inputs: [
                    ("sel".to_string(), vbits(1, Signedness::Unsigned, "0")),
                    ("a".to_string(), vbits(1, Signedness::Unsigned, "1")),
                    ("b".to_string(), vbits(1, Signedness::Unsigned, "0")),
                ]
                .into_iter()
                .collect(),
            },
            PipelineCycle {
                inputs: [
                    ("sel".to_string(), vbits(1, Signedness::Unsigned, "1")),
                    ("a".to_string(), vbits(1, Signedness::Unsigned, "1")),
                    ("b".to_string(), vbits(1, Signedness::Unsigned, "0")),
                ]
                .into_iter()
                .collect(),
            },
        ],
    };
    let init = BTreeMap::new();

    let mut cov = CoverageCounters::default();
    cov.register_functions(&cm.fn_meta);
    run_pipeline_and_collect_coverage(&cm, &stimulus, &init, &src, &mut cov).unwrap();

    assert_eq!(cov.ternary_branches.len(), 1);
    let counts = cov.ternary_branches.values().next().unwrap();
    assert_eq!(counts.f_taken, 3);
    assert_eq!(counts.t_taken, 3);
    assert_eq!(counts.cond_unknown, 0);
}

#[test]
fn function_expr_ternary_equality_recontexts_unbased_unsized_rhs() {
    let dut = concat!(
        "module m(input logic clk, input logic [1:0] sel, input logic a, input logic b, output logic y);\n",
        "  function automatic logic pick(input logic [1:0] s, input logic t, input logic f);\n",
        "    begin\n",
        "      pick = (s == '1) ? t : f;\n",
        "    end\n",
        "  endfunction\n",
        "  assign y = pick(sel, a, b);\n",
        "endmodule\n",
    );
    let cm = compile_pipeline_module(dut).unwrap();
    let src = SourceText::new(dut.to_string());
    let stimulus = PipelineStimulus {
        half_period: 5,
        cycles: vec![
            PipelineCycle {
                inputs: [
                    ("sel".to_string(), vbits(2, Signedness::Unsigned, "11")),
                    ("a".to_string(), vbits(1, Signedness::Unsigned, "1")),
                    ("b".to_string(), vbits(1, Signedness::Unsigned, "0")),
                ]
                .into_iter()
                .collect(),
            },
            PipelineCycle {
                inputs: [
                    ("sel".to_string(), vbits(2, Signedness::Unsigned, "10")),
                    ("a".to_string(), vbits(1, Signedness::Unsigned, "1")),
                    ("b".to_string(), vbits(1, Signedness::Unsigned, "0")),
                ]
                .into_iter()
                .collect(),
            },
        ],
    };
    let init = BTreeMap::new();

    let mut cov = CoverageCounters::default();
    cov.register_functions(&cm.fn_meta);
    run_pipeline_and_collect_coverage(&cm, &stimulus, &init, &src, &mut cov).unwrap();

    assert_eq!(cov.ternary_branches.len(), 1);
    let counts = cov.ternary_branches.values().next().unwrap();
    assert_eq!(counts.t_taken, 3);
    assert_eq!(counts.f_taken, 3);
    assert_eq!(counts.cond_unknown, 0);
}

#[test]
fn function_expr_packed_index_matches_plain_eval_in_coverage_mode() {
    let dut = concat!(
        "module m(input logic clk, input logic [1:0][3:0] a, input logic idx, output logic [3:0] y);\n",
        "  function automatic logic [3:0] pick(input logic i);\n",
        "    begin\n",
        "      pick = a[i];\n",
        "    end\n",
        "  endfunction\n",
        "  assign y = pick(idx);\n",
        "endmodule\n",
    );
    let cm = compile_pipeline_module(dut).unwrap();
    let src = SourceText::new(dut.to_string());
    let stimulus = PipelineStimulus {
        half_period: 5,
        cycles: vec![
            PipelineCycle {
                inputs: [
                    ("a".to_string(), vbits(8, Signedness::Unsigned, "10100011")),
                    ("idx".to_string(), vbits(1, Signedness::Unsigned, "0")),
                ]
                .into_iter()
                .collect(),
            },
            PipelineCycle {
                inputs: [
                    ("a".to_string(), vbits(8, Signedness::Unsigned, "10100011")),
                    ("idx".to_string(), vbits(1, Signedness::Unsigned, "1")),
                ]
                .into_iter()
                .collect(),
            },
        ],
    };

    let (coverage_steps, _cov) =
        run_combinational_pipeline_with_output_equivalence(&cm, &stimulus, &src);

    let ys: Vec<String> = coverage_steps
        .into_iter()
        .map(|snapshot| snapshot.get("y").unwrap().clone())
        .collect();
    assert_eq!(
        ys,
        vec![
            "0011".to_string(),
            "0011".to_string(),
            "0011".to_string(),
            "1010".to_string(),
            "1010".to_string(),
            "1010".to_string(),
        ]
    );
}

#[test]
fn packed_reads_check_each_subscript_before_selecting_a_bit_or_word() {
    let dut = r#"module m(input logic clk, input logic [1:0][3:0] d,
    input logic [1:0][1:0][1:0] words, input logic [2:0] i,
    output wire b, output wire [1:0] word, output wire nested);
  function automatic logic [2:0] column(input logic [2:0] n);
    begin
      column = n;
    end
  endfunction
  assign b = d[0][column(i)];
  assign word = words[0][i];
  assign nested = words[0][i][0];
endmodule
"#;
    let module = compile_pipeline_module(dut).unwrap();
    let plan = plan_combo_eval(&module.combo).unwrap();
    let source = SourceText::new(dut.to_owned());
    // IEEE 1800-2023 §§7.4.5 and 11.5.1. An invalid inner subscript
    // cannot read the next row, even if the flat offset is in bounds.
    for (index, bit, word, nested) in [
        ("000", "0", "01", "1"),
        ("001", "0", "10", "0"),
        ("010", "0", "xx", "x"),
        ("011", "1", "xx", "x"),
        ("100", "x", "xx", "x"),
        ("00x", "x", "xx", "x"),
        ("0z0", "x", "xx", "x"),
    ] {
        let inputs = BTreeMap::from([
            ("d".into(), vbits(8, Signedness::Unsigned, "00011000")),
            ("words".into(), vbits(8, Signedness::Unsigned, "11111001")),
            ("i".into(), vbits(3, Signedness::Unsigned, index)),
        ]);
        let mut cov = CoverageCounters::default();
        let out = eval_step_and_compare(&module, &plan, &inputs, "0", &source, &mut cov);
        assert_eq!(out["b"], bit, "i={index}");
        assert_eq!(out["word"], word, "i={index}");
        assert_eq!(out["nested"], nested, "i={index}");
        assert_eq!(cov.function_calls["column"], 1);
    }
}

#[test]
fn packed_bit_and_element_reads_use_the_subscripts_own_signedness() {
    let dut = r#"module m(input logic clk, input logic [3:0][3:0] d,
    input logic signed [1:0] i, output wire b, output wire ub,
    output wire [3:0] word, output wire [3:0] uword);
  assign b = d[0][i];
  assign ub = d[0][$unsigned(i)];
  assign word = d[i];
  assign uword = d[$unsigned(i)];
endmodule
"#;
    let module = compile_pipeline_module(dut).unwrap();
    let plan = plan_combo_eval(&module.combo).unwrap();
    let source = SourceText::new(dut.to_owned());
    // IEEE 1800-2023 §§7.4.5, 11.5.1 and 11.8.1. The same bits can
    // address element 3 as unsigned or fall outside [3:0] as signed -1.
    for (i, bit, unsigned_bit, word, unsigned_word) in [
        ("00", "1", "1", "1001", "1001"),
        ("01", "0", "0", "0011", "0011"),
        ("10", "x", "0", "xxxx", "1100"),
        ("11", "x", "1", "xxxx", "1010"),
        ("0x", "x", "x", "xxxx", "xxxx"),
        ("z1", "x", "x", "xxxx", "xxxx"),
    ] {
        let inputs = BTreeMap::from([
            (
                "d".into(),
                vbits(16, Signedness::Unsigned, "1010110000111001"),
            ),
            ("i".into(), vbits(2, Signedness::Signed, i)),
        ]);
        let mut cov = CoverageCounters::default();
        let out = eval_step_and_compare(&module, &plan, &inputs, "0", &source, &mut cov);
        assert_eq!(
            [&out["b"], &out["ub"], &out["word"], &out["uword"]],
            [bit, unsigned_bit, word, unsigned_word],
            "i={i}"
        );
    }
}

#[test]
fn signed_unpacked_elements_keep_their_sign_as_subscripts() {
    // IEEE 1800-2023 §§7.4.6 and 11.8.1. An unpacked element inherits
    // signedness, while a packed bit-select on that element is unsigned.
    let dut = r#"module m(input logic clk, input logic [1:0][3:0] d,
    input logic signed [1:0] cols [0:0], input logic signed rows [0:0],
    output wire b, output wire [3:0] word, output wire [3:0] by_bit);
  assign b = d[0][cols[0]];
  assign word = d[rows[0]];
  assign by_bit = d[cols[0][0]];
endmodule
"#;
    let module = compile_pipeline_module(dut).unwrap();
    let plan = plan_combo_eval(&module.combo).unwrap();
    let source = SourceText::new(dut.to_owned());
    let inputs = BTreeMap::from([
        ("d".into(), vbits(8, Signedness::Unsigned, "10101111")),
        ("cols".into(), vbits(2, Signedness::Signed, "11")),
        ("rows".into(), vbits(1, Signedness::Signed, "1")),
    ]);
    let mut cov = CoverageCounters::default();
    let out = eval_step_and_compare(&module, &plan, &inputs, "0", &source, &mut cov);
    assert_eq!(out["b"], "x");
    assert_eq!(out["word"], "xxxx");
    assert_eq!(out["by_bit"], "1010");
}

#[test]
fn function_expr_ternary_unbased_unsized_rhs_matrix_tracks_outputs_and_counts() {
    let lhs_decls = ["logic [3:0]", "logic signed [3:0]"];
    let known_cases = [
        ("==", "'0", "0000", "0010", "1", "0"),
        ("==", "'1", "1111", "0010", "1", "0"),
        ("!=", "'0", "0000", "0010", "0", "1"),
        ("!=", "'1", "1111", "0010", "0", "1"),
        ("===", "'0", "0000", "0010", "1", "0"),
        ("===", "'1", "1111", "0010", "1", "0"),
        ("!==", "'0", "0000", "0010", "0", "1"),
        ("!==", "'1", "1111", "0010", "0", "1"),
        ("===", "'x", "xxxx", "0000", "1", "0"),
        ("===", "'z", "zzzz", "0000", "1", "0"),
        ("!==", "'x", "xxxx", "0000", "0", "1"),
        ("!==", "'z", "zzzz", "0000", "0", "1"),
    ];

    for &lhs_decl in &lhs_decls {
        let lhs_signedness = if lhs_decl.contains("signed") {
            Signedness::Signed
        } else {
            Signedness::Unsigned
        };
        for &(op, rhs, true_sel, false_sel, true_out, false_out) in &known_cases {
            let dut = build_function_expr_ternary_module(lhs_decl, op, rhs);
            let cm = compile_pipeline_module(&dut).unwrap();
            let src = SourceText::new(dut);
            let stimulus = PipelineStimulus {
                half_period: 5,
                cycles: vec![
                    make_sel_cycle(vbits(4, lhs_signedness, true_sel), "1", "0"),
                    make_sel_cycle(vbits(4, lhs_signedness, false_sel), "1", "0"),
                ],
            };

            let (coverage_steps, cov) =
                run_combinational_pipeline_with_output_equivalence(&cm, &stimulus, &src);

            let ys: Vec<String> = coverage_steps
                .into_iter()
                .map(|snapshot| snapshot.get("y").unwrap().clone())
                .collect();
            let expected = vec![
                true_out.to_string(),
                true_out.to_string(),
                true_out.to_string(),
                false_out.to_string(),
                false_out.to_string(),
                false_out.to_string(),
            ];
            assert_eq!(ys, expected, "lhs_decl={lhs_decl} op={op} rhs={rhs}");

            assert_eq!(
                cov.ternary_branches.len(),
                1,
                "lhs_decl={lhs_decl} op={op} rhs={rhs}"
            );
            let counts = cov.ternary_branches.values().next().unwrap();
            assert_eq!(counts.t_taken, 3, "lhs_decl={lhs_decl} op={op} rhs={rhs}");
            assert_eq!(counts.f_taken, 3, "lhs_decl={lhs_decl} op={op} rhs={rhs}");
            assert_eq!(
                counts.cond_unknown, 0,
                "lhs_decl={lhs_decl} op={op} rhs={rhs}"
            );
        }
    }
}

#[test]
fn function_expr_ternary_unbased_unsized_rhs_unknown_conditions_track_cond_unknown() {
    let lhs_decls = ["logic [3:0]", "logic signed [3:0]"];
    let unknown_cases = [("==", "'x"), ("==", "'z"), ("!=", "'x"), ("!=", "'z")];

    for &lhs_decl in &lhs_decls {
        let lhs_signedness = if lhs_decl.contains("signed") {
            Signedness::Signed
        } else {
            Signedness::Unsigned
        };
        for &(op, rhs) in &unknown_cases {
            let dut = build_function_expr_ternary_module(lhs_decl, op, rhs);
            let cm = compile_pipeline_module(&dut).unwrap();
            let src = SourceText::new(dut);
            let stimulus = PipelineStimulus {
                half_period: 5,
                cycles: vec![make_sel_cycle(vbits(4, lhs_signedness, "0000"), "1", "0")],
            };

            let (coverage_steps, cov) =
                run_combinational_pipeline_with_output_equivalence(&cm, &stimulus, &src);

            let ys: Vec<String> = coverage_steps
                .into_iter()
                .map(|snapshot| snapshot.get("y").unwrap().clone())
                .collect();
            assert_eq!(
                ys,
                vec!["x".to_string(), "x".to_string(), "x".to_string()],
                "lhs_decl={lhs_decl} op={op} rhs={rhs}"
            );

            assert_eq!(
                cov.ternary_branches.len(),
                1,
                "lhs_decl={lhs_decl} op={op} rhs={rhs}"
            );
            let counts = cov.ternary_branches.values().next().unwrap();
            assert_eq!(counts.t_taken, 0, "lhs_decl={lhs_decl} op={op} rhs={rhs}");
            assert_eq!(counts.f_taken, 0, "lhs_decl={lhs_decl} op={op} rhs={rhs}");
            assert_eq!(
                counts.cond_unknown, 3,
                "lhs_decl={lhs_decl} op={op} rhs={rhs}"
            );
        }
    }
}

#[test]
fn packed_selections_use_the_shape_visible_in_each_function() {
    let dut = r#"module m(input logic clk, input logic [1:0][3:0] lanes, output wire [7:0] y);
  function automatic logic [1:0] from_arg(input logic [3:0][1:0] lanes);
    begin
      from_arg = lanes[1];
    end
  endfunction
  function automatic logic [1:0] from_local(input logic [7:0] bits);
    logic [3:0][1:0] lanes;
    begin
      lanes = bits;
      from_local = lanes[2];
    end
  endfunction
  function automatic logic [3:0] from_module(input logic i);
    begin
      from_module = lanes[i];
    end
  endfunction
  assign y = {from_arg(lanes), from_local(lanes), from_module(1'b1)};
endmodule
"#;
    let module = compile_pipeline_module(dut).unwrap();
    let plan = plan_combo_eval(&module.combo).unwrap();
    let source = SourceText::new(dut.to_owned());
    let inputs = BTreeMap::from([("lanes".into(), vbits(8, Signedness::Unsigned, "10010011"))]);
    let mut cov = CoverageCounters::default();
    let outputs = eval_step_and_compare(&module, &plan, &inputs, "0", &source, &mut cov);
    // The three selections read bits [3:2], [5:4] and [7:4] respectively.
    assert_eq!(outputs["y"], "00011001");
}

#[test]
fn helper_calls_follow_conditional_and_short_circuit_control_flow() {
    let dut = r#"module m(input logic clk, input logic en, output wire [5:0] y, output logic [5:0] q);
  function automatic logic [3:0] f(input logic v);
    begin
      f = v ? f(1'b0) : 4'h3;
    end
  endfunction
  assign y = {en ? f(1'b1) : 1'b1, 1'b0 && f(en), 1'b1 || f(en)};
  always_ff @(posedge clk)
    q <= {en ? f(1'b1) : 1'b1, 1'b0 && f(en), 1'b1 || f(en)};
endmodule
"#;
    let module = compile_pipeline_module(dut).unwrap();
    let plan = plan_combo_eval(&module.combo).unwrap();
    let source = SourceText::new(dut.to_owned());
    for (en, expected, calls) in [
        ("0", "000101", 0),
        ("1", "001101", 2),
        ("x", "00x101", 2),
        ("z", "00x101", 2),
    ] {
        let inputs = BTreeMap::from([("en".into(), vbits(1, Signedness::Unsigned, en))]);
        let mut cov = CoverageCounters::default();
        cov.register_functions(&module.fn_meta);
        let outputs = eval_step_and_compare(&module, &plan, &inputs, "1", &source, &mut cov);
        // The wider return type still sizes the concatenation when en=0.
        assert_eq!(outputs["y"], expected);
        assert_eq!(cov.function_calls["f"], calls);

        let state = module.initial_state_x();
        let env = build_seed_env(&module, &inputs, "1");
        let next = step_pipeline_state_with_env(&module, &env, &state).unwrap();
        assert_eq!(next["q"].to_bit_string_msb_first(), expected);

        let stimulus = PipelineStimulus {
            half_period: 5,
            cycles: vec![PipelineCycle { inputs }],
        };
        let mut cov = CoverageCounters::default();
        cov.register_functions(&module.fn_meta);
        run_pipeline_and_collect_coverage(&module, &stimulus, &state, &source, &mut cov).unwrap();
        // Four combinational settles and one clocked write.
        assert_eq!(cov.function_calls["f"], 5 * calls);
        assert_eq!(cov.line_hits.get(&4).copied().unwrap_or(0), 5 * calls);
    }
}

#[test]
fn clocked_procedure_counts_nested_calls_and_each_assignment_once() {
    let dut = r#"module m(input logic clk, output logic q);
  function automatic logic flip(input logic v);
    begin
      flip = ~v;
    end
  endfunction
  function automatic logic via_local(input logic v);
    logic tmp;
    begin
      tmp = flip(v);
      via_local = tmp;
    end
  endfunction
  always_ff @(posedge clk) q <= via_local(1'b0) == 1'b1;
endmodule
"#;
    let module = compile_pipeline_module(dut).unwrap();
    let mut cov = CoverageCounters::default();
    cov.register_functions(&module.fn_meta);
    let stimulus = PipelineStimulus {
        half_period: 5,
        cycles: vec![PipelineCycle {
            inputs: BTreeMap::new(),
        }],
    };
    run_pipeline_and_collect_coverage(
        &module,
        &stimulus,
        &module.initial_state_x(),
        &SourceText::new(dut.to_owned()),
        &mut cov,
    )
    .unwrap();
    assert_eq!(cov.function_calls["flip"], 1);
    assert_eq!(cov.function_calls["via_local"], 1);
    for line in [4, 10, 11] {
        assert_eq!(cov.line_hits[&line], 1);
    }
}

#[test]
fn sizing_a_short_circuited_expression_does_not_execute_its_rhs() {
    let dut = r#"module m(input logic clk, output wire y);
  function automatic logic [7:0] count(input logic [7:0] n);
    begin
      count = n ? count(n - 8'd1) : 8'd1;
    end
  endfunction
  assign y = 1'b1 ? ((1'b0 ? 1'b1 : 1'b0) && count(8'd32)'(1'b1)) : 1'b1;
endmodule
"#;
    // The logical expression has a one-bit type regardless of the cast
    // width. Its false left operand makes the call unreachable at run time.
    let module = compile_pipeline_module(dut).unwrap();
    let plan = plan_combo_eval(&module.combo).unwrap();
    let mut cov = CoverageCounters::default();
    let outputs = eval_step_and_compare(
        &module,
        &plan,
        &BTreeMap::new(),
        "0",
        &SourceText::new(dut.to_owned()),
        &mut cov,
    );
    assert_eq!(outputs["y"], "0");
    assert!(cov.function_calls.is_empty());
}

#[test]
fn helper_evaluates_a_deep_generated_xor_chain() {
    const WIDTH: u32 = 256;
    let chain = (0..WIDTH)
        .map(|i| format!("v[{i}]"))
        .collect::<Vec<_>>()
        .join(" ^ ");
    let dut = format!(
        r#"module m(input logic clk, input logic [{msb}:0] data, output wire y);
  function automatic logic parity(input logic [{msb}:0] v);
    begin
      parity = {chain};
    end
  endfunction
  assign y = parity(data);
endmodule
"#,
        msb = WIDTH - 1
    );
    let module = compile_pipeline_module(&dut).unwrap();
    let plan = plan_combo_eval(&module.combo).unwrap();
    let source = SourceText::new(dut);
    // Toggle the deepest operand while keeping the last operand set.
    for (lsb, expected) in [("0", "1"), ("1", "0")] {
        let data = format!("1{}{lsb}", "0".repeat(WIDTH as usize - 2));
        let inputs = BTreeMap::from([("data".into(), vbits(WIDTH, Signedness::Unsigned, &data))]);
        let mut cov = CoverageCounters::default();
        let outputs = eval_step_and_compare(&module, &plan, &inputs, "0", &source, &mut cov);
        assert_eq!(outputs["y"], expected);
        assert_eq!(cov.function_calls["parity"], 1);
    }
}

#[test]
fn recursive_arithmetic_helper_evaluates_one_call_per_level() {
    // Each recursive call retains several enclosing muxes. Only active
    // calls count toward the recursion limit, regardless of expression depth.
    let dut = r#"module m(input logic clk, output logic [7:0] q);
  function automatic logic [7:0] count(input logic [7:0] n);
    begin
      count = 1'b0 ? n : 1'b0 ? n : 1'b0 ? n : 1'b0 ? n : 1'b0 ? n : 1'b0 ? n :
              n ? count(n - 8'd1) + 8'd1 : 8'd0;
    end
  endfunction
  always_ff @(posedge clk) q <= count(8'd31);
endmodule
"#;
    // Counting down through zero uses exactly 32 calls. Re-executing each
    // call to size the addition would take billions of invocations.
    let module = compile_pipeline_module(dut).unwrap();
    let init = module.initial_state_x();
    let next = step_pipeline_state_with_env(&module, &Env::new(), &init).unwrap();
    assert_eq!(next["q"].to_bit_string_msb_first(), "00011111");
    let stimulus = PipelineStimulus {
        half_period: 1,
        cycles: vec![PipelineCycle {
            inputs: BTreeMap::new(),
        }],
    };
    let mut cov = CoverageCounters::default();
    run_pipeline_and_collect_coverage(
        &module,
        &stimulus,
        &init,
        &SourceText::new(dut.to_owned()),
        &mut cov,
    )
    .unwrap();
    assert_eq!(cov.function_calls["count"], 32);
    assert_eq!(cov.line_hits[&4], 32);

    // Both a countdown needing one more call and an unknown selector
    // reach the same limit in plain and instrumented evaluation.
    for input in ["8'd32", "'x"] {
        let deep = dut.replace("8'd31", input);
        let module = compile_pipeline_module(&deep).unwrap();
        let expected =
            Error::Parse("call to `count` exceeds the limit of 32 active functions".into());
        assert_eq!(
            step_pipeline_state_with_env(&module, &Env::new(), &init).unwrap_err(),
            expected
        );
        let mut cov = CoverageCounters::default();
        assert_eq!(
            run_pipeline_and_collect_coverage(
                &module,
                &stimulus,
                &init,
                &SourceText::new(deep),
                &mut cov
            )
            .unwrap_err(),
            expected
        );
    }
}

#[test]
fn continuous_write_selector_calls_use_the_module_scope() {
    let dut = r#"module m(input logic clk, output wire [3:0] y);
  function automatic logic [1:0] idx(input logic [1:0] n);
    begin
      idx = n;
    end
  endfunction
  assign y[idx('1)] = 1'b1;
endmodule
"#;
    let module = compile_pipeline_module(dut).unwrap();
    let plan = plan_combo_eval(&module.combo).unwrap();
    let source = SourceText::new(dut.to_owned());
    let mut cov = CoverageCounters::default();
    let outputs = eval_step_and_compare(&module, &plan, &BTreeMap::new(), "0", &source, &mut cov);
    assert_eq!(outputs["y"], "1xxx");
    assert_eq!(cov.function_calls["idx"], 1);
}
