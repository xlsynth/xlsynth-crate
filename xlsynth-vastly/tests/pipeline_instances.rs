// SPDX-License-Identifier: Apache-2.0

//! Exercise port binding, scheduling and observable state across RTL instances.

use std::collections::BTreeMap;
use std::fmt::Write;

use xlsynth_vastly::{
    CoverageCounters, Env, Error, FixtureRunner, LogicBit, PipelineCycle, PipelineStimulus,
    Signedness, SourceText, State, Value4, compile_combo_module_with_top,
    compile_pipeline_module_with_top, compile_pipeline_module_with_top_and_defines, eval_combo,
    plan_combo_eval, render_annotated_source, run_pipeline_and_collect_coverage,
};

// The helper's formal shadows the child wire. Its callee must still read the
// child wire, whose driver appears after the call in the source.
const TWO_INSTANCES: &str = r#"
module pair(input wire clk, input wire [3:0] a, input wire [3:0] b,
            output logic [7:0] result);
  wire [3:0] left_value;
  wire [3:0] right_value;
  stage left (.y(left_value), .sample(a));
  stage right (.sample({2'b01, b[1:0]}), .y(right_value));
  always @(posedge clk) result <= {left_value, right_value};
endmodule

module stage(input wire [3:0] sample, output wire [3:0] y);
  wire [3:0] inner;
  function automatic [3:0] captured(input reg [3:0] sample);
    begin
      captured = inner ^ sample;
    end
  endfunction
  function automatic [3:0] combine(input reg [3:0] inner);
    reg [3:0] tmp;
    begin
      tmp = captured(inner);
      combine = tmp;
    end
  endfunction
  assign y = combine(4'b1010);
  assign inner = sample;
endmodule

module unused(input wire a, output wire b);
  assign b = a;
endmodule
"#;

#[test]
fn repeated_child_has_independent_wires_and_helpers() {
    let module = compile_pipeline_module_with_top(TWO_INSTANCES, "pair").unwrap();
    let mut runner = FixtureRunner::new(&module).unwrap();
    let ports = runner.port_bindings();
    let a = ports.input_with_width("a", 4).unwrap();
    let b = ports.input_with_width("b", 4).unwrap();
    let edge = runner
        .step_cycle_with_drive(&mut [], |drive| {
            drive.set_u64(&a, 3)?;
            drive.set_u64(&b, 2)
        })
        .unwrap();
    assert_eq!(edge.outputs["result"].to_u64_if_known(), Some(0x9c));

    let four_state = Value4::new(
        4,
        Signedness::Unsigned,
        vec![LogicBit::Z, LogicBit::One, LogicBit::Zero, LogicBit::X],
    );
    let edge = runner
        .step_cycle_with_drive(&mut [], |drive| {
            drive.set(&a, four_state.clone())?;
            drive.set_u64(&b, 3)
        })
        .unwrap();
    assert_eq!(edge.outputs["left.inner"], four_state);
    assert_eq!(edge.outputs["result"].to_bit_string_msb_first(), "x00x1101");

    // Coverage uses the spanned expression tree and the original file offsets.
    let mut cov = CoverageCounters::default();
    cov.register_functions(&module.fn_meta);
    let src = SourceText::new(TWO_INSTANCES.to_owned());
    run_pipeline_and_collect_coverage(
        &module,
        &PipelineStimulus {
            half_period: 1,
            cycles: vec![PipelineCycle {
                inputs: edge.inputs,
            }],
        },
        &module.initial_state_x(),
        &src,
        &mut cov,
    )
    .unwrap();
    assert_eq!(cov.function_calls["left.combine"], 4);
    assert_eq!(cov.function_calls["right.combine"], 4);
    assert_eq!(
        render_annotated_source(&src, &cov, false).lines().nth(17),
        Some("SKP   18 |   function automatic [3:0] combine(input reg [3:0] inner); // calls=8")
    );
    let assign_line = TWO_INSTANCES
        .lines()
        .position(|l| l.trim() == "assign inner = sample;")
        .unwrap() as u32
        + 1;
    assert!(cov.line_hits[&assign_line] > 0);
    let unused_line = TWO_INSTANCES
        .lines()
        .position(|l| l.trim() == "assign b = a;")
        .unwrap() as u32
        + 1;
    let cover = cov.coverability(&src);
    assert!(cover.is_coverable(assign_line));
    assert!(!cover.is_coverable(unused_line));
}

#[test]
fn port_boundaries_apply_the_childs_declared_width_and_signedness() {
    let rtl = r#"
module top #(parameter W = 8)(input wire clk, input wire [W-1:0] data,
                               output wire [W-1:0] result);
  stage inst (.x(data), .y(result));
endmodule
module stage #(parameter W = 4)(input wire [W-1:0] x, output wire signed [W-1:0] y);
  assign y = x;
endmodule
"#;
    let module = compile_pipeline_module_with_top(rtl, "top").unwrap();
    let mut runner = FixtureRunner::new(&module).unwrap();
    let data = runner.port_bindings().input("data").unwrap();
    let edge = runner
        .step_cycle_with_drive(&mut [], |drive| drive.set_u64(&data, 0x7e))
        .unwrap();
    assert_eq!(edge.outputs["result"].to_u64_if_known(), Some(0xfe));
    assert!(edge.outputs.keys().eq(module.combo.decls.keys()));
}

#[test]
fn malformed_instance_connections_are_rejected_at_compile_time() {
    for (source, error) in [
        (
            TWO_INSTANCES.replace(".y(left_value)", ".z(left_value)"),
            "missing port connection `left.y`",
        ),
        (
            TWO_INSTANCES.replace(".y(left_value)", ".y(left_value), .z(left_value)"),
            "unknown port `z` on instance `left` of `stage`",
        ),
        (
            TWO_INSTANCES.replace(".y(left_value)", ".y(left_value), .y(right_value)"),
            "duplicate port connection `left.y`",
        ),
        (
            TWO_INSTANCES.replace(".y(left_value)", ".y(4'b0)"),
            "output `left.y` must connect to a signal name",
        ),
        (
            TWO_INSTANCES.replace(".sample(a)", ".sample(absent)"),
            "input `left.sample` references unknown signal or parameter `absent`",
        ),
        (
            TWO_INSTANCES.replace("stage left", "other left"),
            "unknown child module `other` in instance `left`",
        ),
        (
            TWO_INSTANCES.replace("stage right", "stage left"),
            "duplicate instance `left`",
        ),
    ] {
        assert_eq!(
            compile_pipeline_module_with_top(&source, "pair").unwrap_err(),
            Error::Parse(error.into())
        );
    }
    assert_eq!(
        compile_pipeline_module_with_top(TWO_INSTANCES, "missing").unwrap_err(),
        Error::Parse("unknown top module `missing`".into())
    );
}

// With load low, the two registers swap values when both enables are high.
// Only the grandchildren have clocked logic, with a different clock name at
// each level. The mux and storage instances are in reverse dependency order.
const SWAP: &str = r#"
module pair(input wire launch, input wire reset_n, input wire [1:0] en,
            input wire load, input wire [3:0] data,
            output wire [3:0] a, output wire [3:0] b);
  stage left(.phase(launch), .clear(~reset_n), .enable(en[0]),
             .select_input(load), .incoming(data), .feedback(b), .out(a));
  stage right(.phase(launch), .clear(~reset_n), .enable(en[1]),
              .select_input(1'b0), .incoming(data), .feedback(a), .out(b));
endmodule
module stage(input wire phase, input wire clear, input wire enable,
             input wire select_input, input wire [3:0] incoming,
             input wire [3:0] feedback, output wire [3:0] out);
  wire [3:0] next_value;
  storage ff(.tick(phase), .rst(clear), .we(enable), .d(next_value), .q(out));
  choose mux(.s(select_input), .x(incoming), .y(feedback), .z(next_value));
endmodule
module storage(input wire tick, input wire rst, input wire we,
               input wire [3:0] d, output logic [3:0] q);
  always_ff @(posedge tick) begin
    if (rst) q <= 4'b0000;
    else if (we) q <= d;
  end
`ifdef SIMULATION
  always_ff @(posedge tick) begin
    if (we) $display("old=%d new=%d", q, d);
  end
`endif
endmodule
module choose(input wire s, input wire [3:0] x, input wire [3:0] y,
              output wire [3:0] z);
  assign z = s ? x : y;
endmodule
"#;

#[test]
fn nested_reset_enable_and_feedback_preserve_four_state_data() {
    let module = compile_pipeline_module_with_top(SWAP, "pair").unwrap();
    assert_eq!(module.clk_name, "launch");
    let mut runner = FixtureRunner::new(&module).unwrap();
    let ports = runner.port_bindings();
    let reset_n = ports.input("reset_n").unwrap();
    let en = ports.input("en").unwrap();
    let load = ports.input("load").unwrap();
    let data = ports.input("data").unwrap();

    // Synchronous reset must wait for the edge and win over a disabled write.
    let reset = runner.step_cycle(&mut []).unwrap();
    for name in ["a", "b"] {
        assert_eq!(reset.pre_outputs[name].to_bit_string_msb_first(), "xxxx");
        assert_eq!(reset.outputs[name].to_u64_if_known(), Some(0));
    }

    let value = Value4::new(
        4,
        Signedness::Unsigned,
        vec![LogicBit::X, LogicBit::Zero, LogicBit::One, LogicBit::Z],
    );
    let write = runner
        .step_cycle_with_drive(&mut [], |drive| {
            drive.set_bool(&reset_n, true)?;
            drive.set_u64(&en, 1)?;
            drive.set_bool(&load, true)?;
            drive.set(&data, value.clone())
        })
        .unwrap();
    assert_eq!(write.pre_outputs["left.mux.z"], value);
    assert_eq!(write.outputs["a"], value);
    assert_eq!(write.outputs["b"].to_u64_if_known(), Some(0));

    let swap = runner
        .step_cycle_with_drive(&mut [], |drive| {
            drive.set_bool(&reset_n, true)?;
            drive.set_u64(&en, 3)
        })
        .unwrap();
    assert_eq!(swap.pre_outputs["right.ff.d"], value);
    assert_eq!(swap.outputs["a"].to_u64_if_known(), Some(0));
    assert_eq!(swap.outputs["b"], value);
    assert_eq!(runner.register_value("right.ff.q"), Some(&value));
}

#[test]
fn hierarchical_replay_preserves_pre_edge_observers_and_coverage() {
    let defines = ["SIMULATION".to_string()].into_iter().collect();
    let module = compile_pipeline_module_with_top_and_defines(SWAP, "pair", &defines).unwrap();
    let mut runner = FixtureRunner::new(&module).unwrap();
    let reset_n = runner.port_bindings().input("reset_n").unwrap();
    let en = runner.port_bindings().input("en").unwrap();
    let initial = State::from([
        (
            "left.ff.q".into(),
            Value4::from_u64(4, Signedness::Unsigned, 3),
        ),
        (
            "right.ff.q".into(),
            Value4::from_u64(4, Signedness::Unsigned, 12),
        ),
    ]);
    runner.reset_with_state(initial.clone()).unwrap();
    let edge = runner
        .step_cycle_with_drive(&mut [], |drive| {
            drive.set_bool(&reset_n, true)?;
            drive.set_u64(&en, 2)
        })
        .unwrap();
    let mut env = Env::new();
    for (name, value) in &edge.pre_outputs {
        env.insert(name, value.clone());
    }
    let messages: Vec<_> = module
        .observers
        .iter()
        .filter_map(|obs| obs.eval_and_format(&env).unwrap())
        .collect();
    assert_eq!(messages, ["old=12 new=3"]);
    assert_eq!(
        module
            .observers
            .iter()
            .map(|obs| obs.instance_path())
            .collect::<Vec<_>>(),
        [Some("left.ff"), Some("right.ff")]
    );
    for name in initial.keys() {
        assert_eq!(runner.register_value(name), initial.get("left.ff.q"));
    }

    // Replay the same edge through the coverage harness. The shared source
    // line executes twice, but only the enabled instance's register toggles.
    let src = SourceText::new(SWAP.to_owned());
    let mut cov = CoverageCounters {
        defines,
        ..Default::default()
    };
    run_pipeline_and_collect_coverage(
        &module,
        &PipelineStimulus {
            half_period: 1,
            cycles: vec![PipelineCycle {
                inputs: edge.inputs,
            }],
        },
        &initial,
        &src,
        &mut cov,
    )
    .unwrap();
    assert_eq!(cov.toggle_counts["left.ff.q"], [0; 4]);
    assert_eq!(cov.toggle_counts["right.ff.q"], [1; 4]);
    let line = SWAP
        .lines()
        .position(|l| l.trim() == "else if (we) q <= d;")
        .unwrap() as u32
        + 1;
    assert_eq!(cov.line_hits[&line], 2);
    assert!(cov.coverability(&src).is_coverable(line));
}

#[test]
fn independent_outputs_break_an_apparent_instance_cycle() {
    let rtl = r#"
module top(input wire clk, input wire x, input wire y, output wire [1:0] out);
  wire a;
  wire b;
  wire p;
  wire q;
  split left(.i(x), .j(b), .first(a), .second(p));
  split right(.i(y), .j(a), .first(b), .second(q));
  assign out = {p, q};
endmodule
module split(input wire i, input wire j, output wire first, output wire second);
  assign second = j;
  assign first = ~i;
endmodule
"#;
    let module = compile_pipeline_module_with_top(rtl, "top").unwrap();
    let runner = FixtureRunner::new(&module).unwrap();
    let x = runner.port_bindings().input("x").unwrap();
    let y = runner.port_bindings().input("y").unwrap();
    for i in 0..4 {
        let sample = runner
            .sample_with_drive(|drive| {
                drive.set_u64(&x, i & 1)?;
                drive.set_u64(&y, i >> 1)
            })
            .unwrap();
        assert_eq!(sample["out"].to_u64_if_known(), Some(3 ^ i));
    }
}

#[test]
fn repeated_registers_rotate_from_one_snapshot_per_edge() {
    const COUNT: usize = 64;
    let mut rtl = String::from(
        r#"
module delay(input wire clk, input wire [7:0] d, output logic [7:0] q);
  always @(posedge clk) q <= d;
endmodule
module ring(input wire clk, output wire [7:0] result);
"#,
    );
    let mut initial = State::new();
    for i in 0..COUNT {
        let prev = (i + COUNT - 1) % COUNT;
        writeln!(rtl, "wire [7:0] q{i};").unwrap();
        writeln!(rtl, "delay u{i}(.clk(clk), .d(q{prev}), .q(q{i}));").unwrap();
        initial.insert(
            format!("u{i}.q"),
            Value4::from_u64(8, Signedness::Unsigned, i as u64),
        );
    }
    rtl.push_str("assign result = q0; endmodule");
    let module = compile_pipeline_module_with_top(&rtl, "ring").unwrap();
    let mut runner = FixtureRunner::new(&module).unwrap();
    runner.reset_with_state(initial).unwrap();
    for tick in 1..=3 {
        let edge = runner.step_cycle(&mut []).unwrap();
        assert_eq!(
            edge.outputs["result"].to_u64_if_known(),
            Some((COUNT - tick) as u64)
        );
        for i in 0..COUNT {
            let value = runner.register_value(&format!("u{i}.q")).unwrap();
            assert_eq!(
                value.to_u64_if_known(),
                Some(((i + COUNT - tick) % COUNT) as u64)
            );
        }
    }
}

#[test]
fn clockless_top_elaborates_nested_combinational_logic() {
    let rtl = r#"
module invert(input wire x, output wire y);
  assign y = ~x;
endmodule
module wrapper(input wire a, output wire b);
  invert inner(.x(a), .y(b));
endmodule
module pair(input wire x, output wire y);
  wire tmp;
  wrapper left(.a(x), .b(tmp));
  wrapper right(.a(tmp), .b(y));
endmodule
"#;
    let module = compile_combo_module_with_top(rtl, "pair").unwrap();
    let plan = plan_combo_eval(&module).unwrap();
    let one = Value4::from_u64(1, Signedness::Unsigned, 1);
    let values = eval_combo(&module, &plan, &BTreeMap::from([("x".into(), one.clone())])).unwrap();
    assert_eq!(values["right.inner.x"].to_u64_if_known(), Some(0));
    assert_eq!(values["y"], one);
}

#[test]
fn clock_alias_and_local_function_drive_partial_nonblocking_writes() {
    let rtl = r#"
module parent(input wire launch, input wire [1:0] sel, output wire [3:0] result);
  wire forwarded;
  assign forwarded = launch;
  stage u(.clk(forwarded), .index(sel), .q(result));
endmodule
module stage #(parameter MASK = 1)(input wire clk, input wire [1:0] index, output logic [3:0] q);
  function automatic flip(input reg v);
    begin
      flip = v ^ MASK;
    end
  endfunction
  always_ff @(posedge clk) begin
    q <= '1;
    q[index] <= flip(q[index]);
  end
endmodule
"#;
    let module = compile_pipeline_module_with_top(rtl, "parent").unwrap();
    assert_eq!(module.clk_name, "launch");
    let mut runner = FixtureRunner::new(&module).unwrap();
    let sel = runner.port_bindings().input("sel").unwrap();
    let first = runner
        .step_cycle_with_drive(&mut [], |drive| drive.set_u64(&sel, 2))
        .unwrap();
    assert_eq!(first.outputs["result"].to_bit_string_msb_first(), "1x11");
    let snapshot = runner.register_state().clone();
    let second = runner.step_cycle(&mut []).unwrap();
    assert_eq!(second.outputs["result"].to_bit_string_msb_first(), "1110");
    runner.reset_with_state(snapshot).unwrap();
    assert_eq!(runner.step_cycle(&mut []).unwrap().outputs, second.outputs);

    let mut cov = CoverageCounters::default();
    cov.register_functions(&module.fn_meta);
    run_pipeline_and_collect_coverage(
        &module,
        &PipelineStimulus {
            half_period: 1,
            cycles: vec![PipelineCycle {
                inputs: first.inputs,
            }],
        },
        &module.initial_state_x(),
        &SourceText::new(rtl.to_owned()),
        &mut cov,
    )
    .unwrap();
    assert_eq!(cov.function_calls["u.flip"], 1);
    assert_eq!(cov.line_hits[&10], 1); // flip = v ^ MASK;

    let slice = rtl.replace("q[index] <= flip(q[index]);", "q[2:1] <= 'z;");
    let module = compile_pipeline_module_with_top(&slice, "parent").unwrap();
    let mut runner = FixtureRunner::from_compiled(module).unwrap();
    assert_eq!(
        runner.step_cycle(&mut []).unwrap().outputs["result"].to_bit_string_msb_first(),
        "1zz1"
    );
}

#[test]
fn clocked_child_cannot_read_past_the_end_of_a_packed_row() {
    let rtl = r#"module parent(input wire clk, input wire [2:0] i, output wire q);
  leaf u(.clk(clk), .d(8'h10), .i(i), .q(q));
endmodule
module leaf(input wire clk, input wire [1:0][3:0] d, input wire [2:0] i, output logic q);
  always_ff @(posedge clk) q <= d[0][i];
endmodule
"#;
    let module = compile_pipeline_module_with_top(rtl, "parent").unwrap();
    let mut runner = FixtureRunner::from_compiled(module).unwrap();
    let i = runner.port_bindings().input("i").unwrap();
    for (index, expected) in [(3, "0"), (4, "x"), (0, "0")] {
        let edge = runner
            .step_cycle_with_drive(&mut [], |drive| drive.set_u64(&i, index))
            .unwrap();
        assert_eq!(edge.outputs["q"].to_bit_string_msb_first(), expected);
    }
}

#[test]
fn clocked_part_select_write_respects_the_prefix_signedness() {
    // IEEE 1800-2023 §§7.4.5, 11.5.1 and 11.8.1. Only the unsigned
    // one-bit prefix addresses the high nibble.
    let rtl = r#"module parent(input wire clk, input wire use_signed, output wire [7:0] q);
  leaf u(.clk(clk), .use_signed(use_signed), .q(q));
endmodule
module leaf(input wire clk, input wire use_signed, output logic [1:0][3:0] q);
  always_ff @(posedge clk) begin
    q <= 8'h00;
    if (use_signed) q[1'sb1][2:1] <= 2'b11;
    else q[1'b1][2:1] <= 2'b11;
  end
endmodule
"#;
    let module = compile_pipeline_module_with_top(rtl, "parent").unwrap();
    let mut runner = FixtureRunner::from_compiled(module).unwrap();
    let select = runner.port_bindings().input("use_signed").unwrap();
    for (signed, expected) in [(0, 0x60), (1, 0x00)] {
        let edge = runner
            .step_cycle_with_drive(&mut [], |drive| drive.set_u64(&select, signed))
            .unwrap();
        assert_eq!(edge.outputs["q"].to_u64_if_known(), Some(expected));
    }
}

#[test]
fn invalid_clocked_part_select_preserves_standalone_register_state() {
    let rtl = r#"module m(input wire clk, output logic [1:0][3:0] q);
  always_ff @(posedge clk) q[1'sb1][2:1] <= q[0][2:1];
endmodule"#;
    let module = compile_pipeline_module_with_top(rtl, "m").unwrap();
    let block = &module.seqs[0];
    let mut state = block.initial_state_x();
    assert_eq!(block.step(&Env::new(), &state).unwrap(), state);
    state.insert("q".into(), Value4::from_u64(8, Signedness::Unsigned, 0x06));
    assert_eq!(block.step(&Env::new(), &state).unwrap(), state);
}

#[test]
fn invalid_part_select_writes_do_not_hide_toggles_or_add_clock_dependencies() {
    let rtl = r#"module m(input wire clk, input wire [7:0] a, output wire [1:0][3:0] d);
  assign d = a;
  assign d[1'sb1][2:1] = 2'b00;
  assign d[1'sb1][3:2] = {clk, clk};
endmodule"#;
    let module = compile_pipeline_module_with_top(rtl, "m").unwrap();
    let mut runner = FixtureRunner::new(&module).unwrap();
    let a = runner.port_bindings().input("a").unwrap();
    let mut stimulus = PipelineStimulus {
        half_period: 1,
        cycles: Vec::new(),
    };
    for value in [0, 0xff] {
        let edge = runner
            .step_cycle_with_drive(&mut [], |drive| drive.set_u64(&a, value))
            .unwrap();
        assert_eq!(edge.outputs["d"].to_u64_if_known(), Some(value));
        stimulus.cycles.push(PipelineCycle {
            inputs: edge.inputs,
        });
    }
    let mut cov = CoverageCounters::default();
    run_pipeline_and_collect_coverage(
        &module,
        &stimulus,
        &State::new(),
        &SourceText::new(rtl.into()),
        &mut cov,
    )
    .unwrap();
    assert_eq!(cov.toggle_counts["d"], [1; 8]);
}

#[test]
fn clocked_casez_uses_one_width_for_selector_and_all_patterns() {
    let rtl = r#"module parent(input wire clk, input wire [1:0] d, output wire q, output wire carry);
  leaf u(.clk(clk), .d(d), .q(q), .carry(carry));
endmodule
module leaf(input wire clk, input wire [1:0] d, output logic q, output logic carry);
  function automatic logic decode(input logic [1:0] v);
    begin
      casez (v)
        1'b1: decode = 1'b1;
        default: decode = 1'b0;
      endcase
    end
  endfunction
  function automatic logic increment(input logic [1:0] v);
    begin
      casez (v + 2'd1)
        2'b00: increment = 1'b0;
        3'b100: increment = 1'b1;
        default: increment = 1'b0;
      endcase
    end
  endfunction
  always_ff @(posedge clk) begin
    q <= decode(d);
    carry <= increment(d);
  end
endmodule
"#;
    let module = compile_pipeline_module_with_top(rtl, "parent").unwrap();
    let mut runner = FixtureRunner::new(&module).unwrap();
    let d = runner.port_bindings().input("d").unwrap();
    let edge = runner
        .step_cycle_with_drive(&mut [], |drive| drive.set_u64(&d, 3))
        .unwrap();
    // The narrow pattern extends to 2'b01. The later three-bit pattern
    // widens the addition before the first comparison, preserving its carry.
    assert_eq!(edge.outputs["q"].to_u64_if_known(), Some(0));
    assert_eq!(edge.outputs["carry"].to_u64_if_known(), Some(1));

    let mut cov = CoverageCounters::default();
    cov.register_functions(&module.fn_meta);
    run_pipeline_and_collect_coverage(
        &module,
        &PipelineStimulus {
            half_period: 1,
            cycles: vec![PipelineCycle {
                inputs: edge.inputs,
            }],
        },
        &module.initial_state_x(),
        &SourceText::new(rtl.to_owned()),
        &mut cov,
    )
    .unwrap();
    let arm_hits = |name: &str| {
        module.fn_meta[name]
            .arms
            .iter()
            .map(|arm| cov.selected_arm_spans[&arm.arm_span.into()])
            .collect::<Vec<_>>()
    };
    assert_eq!(arm_hits("u.decode"), [0, 1]);
    assert_eq!(arm_hits("u.increment"), [0, 1, 0]);
}

#[test]
fn invalid_nonblocking_writes_still_evaluate_selectors_and_rhs_once() {
    let rtl = r#"
module stage(input wire clk, output logic [1:0] q,
             output logic [1:0][1:0] rows, output logic [3:0] word);
  function automatic [1:0] idx(input logic [1:0] i);
    begin
      idx = i;
    end
  endfunction
  function automatic data(input logic d);
    begin
      data = d;
    end
  endfunction
  always_ff @(posedge clk) begin
    q <= '0;
    q[idx(3)] <= data(1'b1);
    q[idx(3):idx(2)] <= data(1'b1);
    rows <= '0;
    rows[idx('x)][idx(1)] <= data(1'b1);
    rows[idx(0)] <= ~data(1'b0);
    word <= '0;
    word[idx('x):idx(0)] <= data(1'b1);
    word[idx(3):idx(2)] <= ~data(1'b0);
  end
endmodule
"#;
    let module = compile_pipeline_module_with_top(rtl, "stage").unwrap();
    let mut runner = FixtureRunner::new(&module).unwrap();
    let edge = runner.step_cycle(&mut []).unwrap();
    // Out-of-range writes leave q alone. Unknown selections clobber all bits
    // before the later two-bit writes overwrite just their selected bits.
    assert_eq!(edge.outputs["q"].to_bit_string_msb_first(), "00");
    assert_eq!(edge.outputs["rows"].to_bit_string_msb_first(), "xx11");
    assert_eq!(edge.outputs["word"].to_bit_string_msb_first(), "11xx");

    let mut cov = CoverageCounters::default();
    run_pipeline_and_collect_coverage(
        &module,
        &PipelineStimulus {
            half_period: 1,
            cycles: vec![PipelineCycle {
                inputs: edge.inputs,
            }],
        },
        &module.initial_state_x(),
        &SourceText::new(rtl.to_owned()),
        &mut cov,
    )
    .unwrap();
    assert_eq!(cov.function_calls["idx"], 10);
    assert_eq!(cov.function_calls["data"], 6);

    let invalid = rtl.replacen("data(1'b1)", "missing(1'b1)", 1);
    let module = compile_pipeline_module_with_top(&invalid, "stage").unwrap();
    let mut runner = FixtureRunner::from_compiled(module).unwrap();
    assert_eq!(
        runner.step_cycle(&mut []).unwrap_err(),
        Error::Parse("unknown function `missing`".into())
    );
}

#[test]
fn recursive_definitions_are_rejected_only_on_the_selected_path() {
    let rtl = r#"
module valid(input wire clk);
endmodule
module outer();
  inner a();
endmodule
module inner();
  outer b();
endmodule
module direct();
  direct self_ref();
endmodule
"#;
    compile_pipeline_module_with_top(rtl, "valid").unwrap();
    for (top, path) in [("outer", "a.b"), ("direct", "self_ref")] {
        assert_eq!(
            compile_pipeline_module_with_top(rtl, top).unwrap_err(),
            Error::Parse(format!(
                "recursive instantiation of module `{top}` at `{path}`"
            ))
        );
    }
}

#[test]
fn invalid_clock_paths_cannot_silently_tick_with_the_top() {
    let rtl = r#"
module parent(input wire clk, input wire other, output wire q);
  logic r;
  always_ff @(posedge clk) r <= q;
  leaf u(.tick(other), .d(r), .q(q));
endmodule
module leaf(input wire tick, input wire d, output logic q);
  always_ff @(posedge tick) q <= d;
endmodule
"#;
    assert_eq!(
        compile_pipeline_module_with_top(rtl, "parent").unwrap_err(),
        Error::Parse(
            "always_ff clock mismatch: `u.tick` resolves to `other` but expected `clk`".into()
        )
    );
    for clock in ["clk & other", "1'b0", "q"] {
        let source = rtl.replace(".tick(other)", &format!(".tick({clock})"));
        let stop = if clock == "q" { "u.q" } else { "u.tick" };
        assert_eq!(
            compile_pipeline_module_with_top(&source, "parent").unwrap_err(),
            Error::Parse(format!(
                "clock `u.tick` must connect to a scalar top input through simple signal aliases (stopped at `{stop}`)"
            ))
        );
    }
}

#[test]
fn child_output_cannot_overwrite_a_clocked_parent_register() {
    let rtl = r#"
module parent(input wire clk, input wire d, output logic q);
  leaf u(.d(d), .y(q));
  always_ff @(posedge clk) q <= d;
endmodule
module leaf(input wire d, output wire y);
  assign y = ~d;
endmodule
"#;
    assert_eq!(
        compile_pipeline_module_with_top(rtl, "parent").unwrap_err(),
        Error::Parse("state register `q` also has a continuous driver".into())
    );
}

#[test]
fn fixture_rejects_clock_dependent_child_write_selection() {
    let rtl = r#"
module parent(input wire clk, output wire [1:0] y);
  leaf u(.phase(clk), .y(y));
endmodule
module leaf(input wire phase, output wire [1:0] y);
  assign y[phase] = 1'b1;
endmodule
"#;
    let module = compile_pipeline_module_with_top(rtl, "parent").unwrap();
    assert_eq!(
        FixtureRunner::from_compiled(module).err(),
        Some(Error::Parse(
            "fixture runner does not support combinational outputs that depend on clock `clk`: y"
                .into()
        ))
    );
}
