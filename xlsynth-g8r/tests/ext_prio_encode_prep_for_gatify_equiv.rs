// SPDX-License-Identifier: Apache-2.0

use xlsynth_g8r::check_equivalence;
use xlsynth_g8r::gatify::ir2gate::{GatifyOptions, gatify};
use xlsynth_g8r::gatify::prep_for_gatify::{PrepForGatifyOptions, prep_for_gatify};
use xlsynth_pir::FnBuilder;
use xlsynth_pir::desugar_extensions::desugar_extensions_in_fn;
use xlsynth_pir::ir::{self, NodePayload, Unop};
use xlsynth_pir::ir_parser;
use xlsynth_pir::math::ceil_log2;

fn parse_top_fn(ir_text: &str) -> ir::Fn {
    let mut parser = ir_parser::Parser::new(ir_text);
    let pkg = parser.parse_and_validate_package().expect("parse/validate");
    pkg.get_top_fn().expect("top fn").clone()
}

fn assert_ir_fns_equivalent(orig_fn: &ir::Fn, prepared_fn: &ir::Fn) {
    let mut orig_desugared = orig_fn.clone();
    desugar_extensions_in_fn(&mut orig_desugared).expect("desugar original PIR");
    let mut prepared_desugared = prepared_fn.clone();
    desugar_extensions_in_fn(&mut prepared_desugared).expect("desugar prepared PIR");
    let orig_pkg_text = format!("package orig\n\ntop {}", orig_desugared);
    let prepared_pkg_text = format!("package prepared\n\ntop {}", prepared_desugared);
    check_equivalence::check_equivalence_via_toolchain(&orig_pkg_text, &prepared_pkg_text)
        .expect("prepared PIR should be equivalent to original PIR");
}

fn build_encode_one_hot_ir_text(bit_count: u32, lsb_prio: bool) -> String {
    let fn_name = match lsb_prio {
        true => format!("encode_one_hot_lsb_{bit_count}b"),
        false => format!("encode_one_hot_msb_{bit_count}b"),
    };
    let mut fb = FnBuilder::new(&fn_name);

    let ty_bits = ir::Type::Bits(bit_count as usize);
    let input = fb.param("input", ty_bits.clone()).expect("build parameter");
    let one_hot = fb.one_hot(input, lsb_prio).expect("build one_hot");
    let encoded = fb.encode(one_hot).expect("build encode");

    let package = fb.build_package(encoded, "sample").expect("build function");
    package.to_string()
}

fn build_encode_one_hot_with_extra_user_ir_text(bit_count: u32, lsb_prio: bool) -> String {
    let fn_name = match lsb_prio {
        true => format!("encode_one_hot_with_extra_user_lsb_{bit_count}b"),
        false => format!("encode_one_hot_with_extra_user_msb_{bit_count}b"),
    };
    let mut fb = FnBuilder::new(&fn_name);

    let ty_bits = ir::Type::Bits(bit_count as usize);
    let input = fb.param("input", ty_bits.clone()).expect("build parameter");
    let one_hot = fb.one_hot(input, lsb_prio).expect("build one_hot");
    let encoded = fb.encode(one_hot).expect("build encode");
    let any = fb.or_reduce(one_hot).expect("build or_reduce");
    let result = fb.tuple(&[encoded, any]).expect("build tuple");

    let package = fb.build_package(result, "sample").expect("build function");
    package.to_string()
}

fn build_ext_prio_encode_ir_text(bit_count: u32, lsb_prio: bool) -> String {
    let out_w = ceil_log2((bit_count as usize).saturating_add(1));
    format!(
        "package sample\n\
top fn ext_prio_encode_{bit_count}b_lsb{lsb_prio}(input: bits[{bit_count}] id=1) -> bits[{out_w}] {{\n\
  ret ext_prio_encode.2: bits[{out_w}] = ext_prio_encode(input,lsb_prio={lsb_prio},id=2)\n\
}}\n"
    )
}

fn gatify_for_test(pir_fn: &ir::Fn, enable_rewrite_prio_encode: bool) -> xlsynth_g8r::aig::GateFn {
    gatify(
        pir_fn,
        GatifyOptions {
            enable_rewrite_prio_encode,
            ..GatifyOptions::all_opts_disabled()
        },
    )
    .expect("gatify")
    .gate_fn
}

#[test]
fn rewrite_triggers_for_all_positive_widths() {
    for bit_count in 1u32..=16 {
        for lsb_prio in [true, false] {
            let ir_text = build_encode_one_hot_ir_text(bit_count, lsb_prio);
            let pir_fn = parse_top_fn(&ir_text);

            let prepared = prep_for_gatify(
                &pir_fn,
                None,
                PrepForGatifyOptions {
                    enable_rewrite_prio_encode: true,
                    enable_rewrite_nary_add: false,
                    enable_rewrite_mask_low: false,
                    ..PrepForGatifyOptions::default()
                },
            );
            assert_eq!(
                prepared.get_node(prepared.ret_node_ref.unwrap()).payload,
                NodePayload::ExtPrioEncode {
                    arg: prepared.params[0],
                    lsb_prio,
                },
                "bit_count={bit_count}"
            );
            assert_ir_fns_equivalent(&pir_fn, &prepared);
        }
    }
}

/// Check the original encoding and return the one_hot node for sharing checks.
fn assert_encode_of_one_hot(f: &ir::Fn, encoded: ir::NodeRef, lsb_prio: bool) -> ir::NodeRef {
    let NodePayload::Encode { arg } = f.get_node(encoded).payload else {
        panic!("expected encode of one_hot:\n{f}");
    };
    assert_eq!(
        f.get_node(arg).payload,
        NodePayload::OneHot {
            arg: f.params[0],
            lsb_prio,
        }
    );
    arg
}

#[test]
fn disabled_rewrite_preserves_single_use_one_hot() {
    for lsb_prio in [true, false] {
        let pir_fn = parse_top_fn(&build_encode_one_hot_ir_text(8, lsb_prio));
        let prepared = prep_for_gatify(
            &pir_fn,
            None,
            PrepForGatifyOptions {
                enable_rewrite_prio_encode: false,
                ..PrepForGatifyOptions::all_opts_enabled()
            },
        );
        assert_encode_of_one_hot(&prepared, prepared.ret_node_ref.unwrap(), lsb_prio);
    }
}

#[test]
fn rewrite_does_not_trigger_when_one_hot_has_multiple_users() {
    let bit_count = 8u32;
    for lsb_prio in [true, false] {
        let ir_text = build_encode_one_hot_with_extra_user_ir_text(bit_count, lsb_prio);
        let pir_fn = parse_top_fn(&ir_text);

        let prepared = prep_for_gatify(
            &pir_fn,
            None,
            PrepForGatifyOptions {
                enable_rewrite_prio_encode: true,
                enable_rewrite_nary_add: false,
                enable_rewrite_mask_low: false,
                ..PrepForGatifyOptions::default()
            },
        );
        let result = prepared.get_node(prepared.ret_node_ref.unwrap());
        let NodePayload::Tuple(outputs) = &result.payload else {
            panic!("expected a tuple of encode and or_reduce:\n{prepared}");
        };
        let one_hot = assert_encode_of_one_hot(&prepared, outputs[0], lsb_prio);
        assert_eq!(
            prepared.get_node(outputs[1]).payload,
            NodePayload::Unop(Unop::OrReduce, one_hot)
        );
        assert_ir_fns_equivalent(&pir_fn, &prepared);
    }
}

#[test]
fn gate_graph_equivalence_old_vs_rewrite_width_sweep() {
    for bit_count in 1u32..=16 {
        for lsb_prio in [true, false] {
            let ir_text = build_encode_one_hot_ir_text(bit_count, lsb_prio);
            let pir_fn = parse_top_fn(&ir_text);

            let gate_old = gatify_for_test(&pir_fn, /* enable_rewrite_prio_encode= */ false);
            let gate_new = gatify_for_test(&pir_fn, /* enable_rewrite_prio_encode= */ true);

            check_equivalence::prove_same_gate_fn_via_ir_via_toolchain(&gate_old, &gate_new)
                .expect("expected old vs rewritten prio-encode lowering to be equivalent");
        }
    }
}

#[test]
fn direct_ext_prio_encode_matches_desugared_semantics_width_sweep() {
    for bit_count in 0u32..=16 {
        for lsb_prio in [true, false] {
            let ir_text = build_ext_prio_encode_ir_text(bit_count, lsb_prio);
            let pir_fn = parse_top_fn(&ir_text);
            let mut desugared_fn = pir_fn.clone();
            desugar_extensions_in_fn(&mut desugared_fn).expect("desugar ext_prio_encode");

            let gate_ext = gatify_for_test(&pir_fn, /* enable_rewrite_prio_encode= */ false);
            let gate_desugared =
                gatify_for_test(&desugared_fn, /* enable_rewrite_prio_encode= */ false);
            if bit_count == 0 {
                assert!(
                    gate_ext.outputs.len() == 1 && gate_ext.outputs[0].get_bit_count() == 0,
                    "expected zero-width direct ext_prio_encode lowering to produce one zero-width output"
                );
                assert!(
                    gate_desugared.outputs.len() == 1
                        && gate_desugared.outputs[0].get_bit_count() == 0,
                    "expected zero-width desugared ext_prio_encode lowering to produce one zero-width output"
                );
                continue;
            }

            check_equivalence::prove_same_gate_fn_via_ir_via_toolchain(&gate_ext, &gate_desugared)
                .unwrap_or_else(|e| {
                    panic!(
                        "expected direct ext_prio_encode lowering to match desugared semantics for bit_count={bit_count} lsb_prio={lsb_prio}: {e}"
                    )
                });
        }
    }
}
