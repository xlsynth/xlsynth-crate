// SPDX-License-Identifier: Apache-2.0

//! Checks the validator by mutating finalized CLIF while keeping the PIR
//! reference fixed. The controls distinguish a genuine counterexample from
//! an instruction or memory access the checker must reject.

use std::ops::Range;

use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::ir::{
    Function, Inst, InstBuilder, InstructionData, MemFlags, Opcode, types,
};
use cranelift_codegen::isa::CallConv;
use xlsynth_pir::block_transition::lower_block_transition;
use xlsynth_pir::ir;
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir_compiler::{lower_package_to_clif, lower_to_clif};

use super::{Finding, abi};

/// Check an instruction mutant with no module data references.
fn check(f: &ir::Fn, clif: &Function, scratch: Range<usize>) -> Result<(), Finding> {
    super::check(f, clif, scratch, &Default::default())
}

/// Exercise free operands and a directed case whose only counterexample
/// has x = 1 and n = count. Make the count input-dependent so the PIR
/// simplifier leaves the shift guard in the CLIF for the mutation test.
fn shift_samples(width: usize, count_width: usize, count: usize) -> [ir::Fn; 2] {
    let text = format!(
        r#"package shifts

fn free(x: bits[{width}] id=1, n: bits[{count_width}] id=2) -> bits[{width}] {{
  ret result: bits[{width}] = shll(x, n, id=3)
}}

fn directed(b: bits[1] id=4) -> bits[{width}] {{
  x: bits[{width}] = zero_ext(b, new_bit_count={width}, id=5)
  k: bits[{count_width}] = literal(value={}, id=6)
  bit: bits[{count_width}] = zero_ext(b, new_bit_count={count_width}, id=7)
  n: bits[{count_width}] = add(k, bit, id=8)
  ret result: bits[{width}] = shll(x, n, id=9)
}}
"#,
        count - 1
    );
    let package = Parser::new(&text).parse_and_validate_package().unwrap();
    ["free", "directed"].map(|name| package.get_fn(name).unwrap().clone())
}

/// Locates the one instruction that implements the operation under test.
fn unique_inst(clif: &Function, opcode: Opcode) -> Inst {
    let block = clif.layout.entry_block().unwrap();
    let mut matches = clif
        .layout
        .block_insts(block)
        .filter(|&inst| clif.dfg.insts[inst].opcode() == opcode);
    let inst = matches.next().expect("mutation site");
    assert!(matches.next().is_none(), "ambiguous mutation site");
    inst
}

/// A malformed mutant or an unsupported instruction cannot pass a SAT control.
fn expect_counterexample(function: &ir::Fn, clif: &Function) {
    match check(function, clif, 0..0) {
        Err(Finding::Failure(msg)) if msg.starts_with("counterexample") => eprintln!("{msg}"),
        other => panic!("expected a solver counterexample, got {other:?}"),
    }
}

#[test]
fn entry_requires_the_native_calling_convention_and_signature() {
    let [function, _] = shift_samples(32, 32, 32);
    let mut clif = lower_to_clif(&function).unwrap().entry_function().clone();
    let sig = &mut clif.signature;
    abi::entry(sig).unwrap();

    let native = sig.call_conv;
    sig.call_conv = match native {
        CallConv::AppleAarch64 => CallConv::SystemV,
        CallConv::SystemV => CallConv::AppleAarch64,
        other => panic!("unexpected native calling convention {other}"),
    };
    assert!(matches!(abi::entry(sig), Err(Finding::Unsupported(_))));

    sig.call_conv = native;
    sig.returns[0].value_type = types::I64;
    assert!(matches!(abi::entry(sig), Err(Finding::Failure(_))));
}

/// Check both scan directions against ordinary PIR, including the count
/// for zero and the MSB-priority one_hot that exposed the missing CLZ spec.
#[test]
fn leading_and_trailing_zero_counts_match_pir() {
    let package = Parser::new(
        r#"package scans

fn scans(x: bits[33] id=1) -> (bits[34], bits[6], bits[6]) {
  hot: bits[34] = one_hot(x, lsb_prio=false, id=2)
  leading: bits[6] = ext_clz(x, offset=0, new_bit_count=6, id=3)
  trailing: bits[6] = ext_prio_encode(x, lsb_prio=true, id=4)
  ret result: (bits[34], bits[6], bits[6]) = tuple(hot, leading, trailing, id=5)
}

fn reference(x: bits[33] id=6) -> (bits[34], bits[6], bits[6]) {
  hot: bits[34] = one_hot(x, lsb_prio=false, id=7)
  rev: bits[33] = reverse(x, id=8)
  first: bits[34] = one_hot(rev, lsb_prio=true, id=9)
  last: bits[34] = one_hot(x, lsb_prio=true, id=10)
  leading: bits[6] = encode(first, id=11)
  trailing: bits[6] = encode(last, id=12)
  ret result: (bits[34], bits[6], bits[6]) = tuple(hot, leading, trailing, id=13)
}
"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let f = package.get_fn("reference").unwrap();
    let code = lower_to_clif(package.get_fn("scans").unwrap()).unwrap();
    let mut clif = code.entry_function().clone();
    check(f, &clif, 0..code.scratch_bytes).unwrap();

    // Omitting the reversal in ctz(x) = clz(rev(x)) must change the result.
    let ctz = unique_inst(&clif, Opcode::Ctz);
    let x = clif.dfg.inst_args(ctz)[0];
    clif.dfg.replace(ctz).clz(x);
    expect_counterexample(f, &clif);
}

/// Switching just the high half of a signed multiply to unsigned must fail.
#[test]
fn high_product_preserves_operand_signedness() {
    let package = Parser::new(
        r#"package multiply
fn f(x: bits[64] id=1, y: bits[2] id=2) -> bits[128] {
  ret product: bits[128] = smul(x, y, id=3)
}
"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let f = package.get_fn("f").unwrap();
    let mut clif = lower_to_clif(f).unwrap().entry_function().clone();
    check(f, &clif, 0..0).unwrap();
    let high = unique_inst(&clif, Opcode::Smulhi);
    let args = clif.dfg.inst_args(high);
    let (x, y) = (args[0], args[1]);
    clif.dfg.replace(high).umulhi(x, y);
    expect_counterexample(f, &clif);
}

#[test]
fn removing_shift_guard_exposes_native_modulo_count() {
    for function in shift_samples(32, 32, 32) {
        let mut clif = lower_to_clif(&function).unwrap().entry_function().clone();
        check(&function, &clif, 0..0).unwrap();
        let guard = unique_inst(&clif, Opcode::Select);
        let shift = unique_inst(&clif, Opcode::Ishl);
        let shifted = clif.dfg.first_result(shift);
        assert_eq!(clif.dfg.inst_args(guard)[2], shifted);
        // Replace the select with an identity on the native shift result.
        clif.dfg.replace(guard).bor_imm(shifted, 0);
        expect_counterexample(&function, &clif);
    }
}

#[test]
fn truncating_shift_count_before_comparison_loses_high_bits() {
    for function in shift_samples(5, 16, 256) {
        let mut clif = lower_to_clif(&function).unwrap().entry_function().clone();
        check(&function, &clif, 0..0).unwrap();
        let cmp = unique_inst(&clif, Opcode::IcmpImm);
        let count = clif.dfg.inst_args(cmp)[0];
        assert_eq!(clif.dfg.value_type(count), types::I16);
        let low = FuncCursor::new(&mut clif)
            .at_inst(cmp)
            .ins()
            .ireduce(types::I8, count);
        clif.dfg.inst_args_mut(cmp)[0] = low;
        expect_counterexample(&function, &clif);
    }
}

#[test]
fn unused_potentially_trapping_instruction_is_unsupported() {
    let [function, _] = shift_samples(32, 32, 32);
    let mut clif = lower_to_clif(&function).unwrap().entry_function().clone();
    check(&function, &clif, 0..0).unwrap();
    let shift = unique_inst(&clif, Opcode::Ishl);
    let x = clif.dfg.inst_args(shift)[0];
    // Even though nobody uses the quotient, x = 0 could trap.
    FuncCursor::new(&mut clif).at_inst(shift).ins().udiv(x, x);
    match check(&function, &clif, 0..0) {
        Err(Finding::Unsupported(msg)) => assert!(msg.contains("udiv"), "{msg}"),
        other => panic!("expected unsupported udiv, got {other:?}"),
    }
}

#[test]
fn unchanged_sampled_output_does_not_hide_wrong_next_register_value() {
    let package = Parser::new(
        r#"package enabled
top block enabled(clk: clock, rst: bits[1], en: bits[1], d: bits[5], out: bits[5]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  reg r(bits[5], reset_value=7)
  rst: bits[1] = input_port(name=rst, id=1)
  en: bits[1] = input_port(name=en, id=2)
  d: bits[5] = input_port(name=d, id=3)
  q: bits[5] = register_read(register=r, id=4)
  w: () = register_write(d, register=r, load_enable=en, reset=rst, id=5)
  out: () = output_port(q, name=out, id=6)
}
"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let function = lower_block_transition(&package, "enabled")
        .unwrap()
        .function;
    let mut clif = lower_to_clif(&function).unwrap().entry_function().clone();
    check(&function, &clif, 0..0).unwrap();
    let block = clif.layout.entry_block().unwrap();
    // The two byte stores materialize (output, next state), followed by
    // a whole-tuple copy. Keep the output and always hold the old state.
    let stores: Vec<_> = clif
        .layout
        .block_insts(block)
        .filter(|&inst| {
            clif.dfg.insts[inst].opcode() == Opcode::Store
                && clif.dfg.value_type(clif.dfg.inst_args(inst)[0]) == types::I8
        })
        .collect();
    assert_eq!(stores.len(), 2);
    let old = clif.dfg.inst_args(stores[0])[0];
    clif.dfg.inst_args_mut(stores[1])[0] = old;
    expect_counterexample(&function, &clif);
}

#[test]
fn matching_low_bits_are_insufficient_if_status_or_padding_is_wrong() {
    let [function, _] = shift_samples(5, 16, 256);
    let original = lower_to_clif(&function).unwrap().entry_function().clone();
    check(&function, &original, 0..0).unwrap();

    let mut clif = original.clone();
    let ret = unique_inst(&clif, Opcode::Return);
    let failed = FuncCursor::new(&mut clif)
        .at_inst(ret)
        .ins()
        .iconst(types::I32, 1);
    clif.dfg.inst_args_mut(ret)[0] = failed;
    expect_counterexample(&function, &clif);

    let mut clif = original;
    let store = unique_inst(&clif, Opcode::Store);
    let carrier = clif.dfg.inst_args(store)[0];
    let dirty = FuncCursor::new(&mut clif)
        .at_inst(store)
        .ins()
        .bor_imm(carrier, 1 << 5);
    clif.dfg.inst_args_mut(store)[0] = dirty;
    expect_counterexample(&function, &clif);
}

#[test]
fn output_store_crossing_buffer_end_is_rejected() {
    let [function, _] = shift_samples(32, 32, 32);
    let mut clif = lower_to_clif(&function).unwrap().entry_function().clone();
    check(&function, &clif, 0..0).unwrap();
    let store = unique_inst(&clif, Opcode::Store);
    let InstructionData::Store { offset, .. } = &mut clif.dfg.insts[store] else {
        panic!("expected an offset store");
    };
    // Start inside the result buffer, but end one byte past it.
    *offset = 1.into();
    match check(&function, &clif, 0..0) {
        Err(Finding::Failure(msg)) => assert!(msg.contains("out of bounds"), "{msg}"),
        other => panic!("expected out of bounds error, got {other:?}"),
    }
}

#[test]
fn wrong_input_table_slot_or_missing_result_store_is_observable() {
    let [function, _] = shift_samples(32, 32, 32);
    let original = lower_to_clif(&function).unwrap().entry_function().clone();
    check(&function, &original, 0..0).unwrap();

    let mut clif = original.clone();
    let block = clif.layout.entry_block().unwrap();
    let table = clif.dfg.block_params(block)[0];
    let load = clif
        .layout
        .block_insts(block)
        .find(|&inst| {
            matches!(clif.dfg.insts[inst], InstructionData::Load {arg, offset, ..}
            if arg == table && i64::from(offset) == 8)
        })
        .unwrap();
    let InstructionData::Load { offset, .. } = &mut clif.dfg.insts[load] else {
        unreachable!();
    };
    *offset = 0.into();
    expect_counterexample(&function, &clif);

    let mut missing_store = original;
    let store = unique_inst(&missing_store, Opcode::Store);
    missing_store.layout.remove_inst(store);
    expect_counterexample(&function, &missing_store);
}

#[test]
fn empty_result_cannot_prove() {
    let package = Parser::new(
        r#"package empty
fn empty(x: bits[4] id=1) -> () {
  ret result: () = tuple(id=2)
}
"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let result = super::prove(package.get_fn("empty").unwrap());
    assert!(matches!(result, Err(Finding::Unsupported(_))), "{result:?}");
}

#[test]
fn swapping_wide_select_sources_changes_the_result() {
    let package = Parser::new(
        r#"package wide
fn pick(s: bits[1] id=1, x: bits[65] id=2, y: bits[65] id=3) -> bits[65] {
  ret v: bits[65] = sel(s, cases=[x, y], id=4)
}
"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let f = package.get_fn("pick").unwrap();
    let mut clif = lower_to_clif(f).unwrap().entry_function().clone();
    check(f, &clif, 0..0).unwrap();
    // The last select chooses the source address for both result limbs.
    let select = clif
        .layout
        .block_insts(clif.layout.entry_block().unwrap())
        .rfind(|&i| clif.dfg.insts[i].opcode() == Opcode::Select)
        .unwrap();
    clif.dfg.inst_args_mut(select).swap(1, 2);
    expect_counterexample(f, &clif);
}

#[test]
fn wide_literal_proof_reads_the_emitted_data() {
    let package = Parser::new(
        r#"package wide
fn pick(x: bits[65] id=1) -> bits[65] {
  s: bits[1] = bit_slice(x, start=0, width=1, id=2)
  k: bits[65] = literal(value=0x1_0123_4567_89ab_cdef, id=3)
  ret v: bits[65] = sel(s, cases=[x, k], id=4)
}
top fn f(xs: bits[65][3] id=5) -> bits[65][3] {
  ret ys: bits[65][3] = map(xs, to_apply=pick, id=6)
}
"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let f = package.get_fn("pick").unwrap();
    super::prove(f).unwrap();
    assert_eq!(
        super::prove_map(&package).unwrap(),
        super::MapLowering::Scalar
    );

    // Corrupt the high limb. The original PIR remains the oracle.
    let mut code = lower_to_clif(f).unwrap();
    code.literal_data.values_mut().next().unwrap()[8] ^= 1;
    assert!(matches!(
        super::check(f, code.entry_function(), 0..code.scratch_bytes, &code.literal_data),
        Err(Finding::Failure(msg)) if msg.starts_with("counterexample")
    ));
}

#[test]
fn vector_load_checks_the_entire_literal() {
    let package = Parser::new(
        r#"package wide
fn fields() -> (bits[64], bits[64]) {
  a: bits[64] = literal(value=0x1234, id=1)
  b: bits[64] = literal(value=0x5678, id=2)
  ret result: (bits[64], bits[64]) = tuple(a, b, id=3)
}
"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let f = package.get_fn("fields").unwrap();
    let code = lower_to_clif(f).unwrap();
    let verify = |clif: &Function| super::check(f, clif, 0..code.scratch_bytes, &code.literal_data);
    let mut clif = code.entry_function().clone();
    verify(&clif).unwrap();
    let copy = unique_inst(&clif, Opcode::Load);
    assert_eq!(
        clif.dfg.value_type(clif.dfg.first_result(copy)),
        types::I8X16
    );
    // A one-byte displacement makes only the last byte out of bounds.
    let InstructionData::Load { offset, .. } = &mut clif.dfg.insts[copy] else {
        unreachable!();
    };
    *offset = 1.into();
    assert!(matches!(
        verify(&clif),
        Err(Finding::Failure(msg)) if msg.starts_with("ABI access out of bounds")
    ));
}

#[test]
fn three_byte_tuple_literal_is_proved_across_split_loads() {
    let package = Parser::new(
        r#"package small
fn fields() -> (bits[8], bits[8], bits[8]) {
  a: bits[8] = literal(value=0x12, id=1)
  b: bits[8] = literal(value=0x34, id=2)
  c: bits[8] = literal(value=0x56, id=3)
  ret result: (bits[8], bits[8], bits[8]) = tuple(a, b, c, id=4)
}
"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let f = package.get_fn("fields").unwrap();
    let mut code = lower_to_clif(f).unwrap();
    let verify = |clif: &Function| super::check(f, clif, 0..code.scratch_bytes, &code.literal_data);
    verify(code.entry_function()).unwrap();

    // The copy reads bytes 0 and 1 together, then byte 2 separately.
    // Reading byte 1 again is in bounds but changes the result.
    let mut clif = code.entry_function().clone();
    let block = clif.layout.entry_block().unwrap();
    let tail = clif
        .layout
        .block_insts(block)
        .find(|&inst| {
            clif.dfg.insts[inst].opcode() == Opcode::Load
                && clif.dfg.insts[inst].load_store_offset() == Some(2)
        })
        .expect("last byte of the literal");
    for (new_offset, expected) in [(1, "counterexample"), (3, "ABI access out of bounds")] {
        let InstructionData::Load { offset, .. } = &mut clif.dfg.insts[tail] else {
            unreachable!();
        };
        *offset = new_offset.into();
        match verify(&clif) {
            Err(Finding::Failure(msg)) => assert!(msg.starts_with(expected), "{msg}"),
            other => panic!("expected {expected}, got {other:?}"),
        }
    }

    // Corrupt the literal itself, leaving the original loads intact.
    code.literal_data.values_mut().next().unwrap()[2] ^= 1;
    assert!(matches!(
        super::check(f, code.entry_function(), 0..code.scratch_bytes, &code.literal_data),
        Err(Finding::Failure(msg)) if msg.starts_with("counterexample")
    ));
}

#[test]
fn mixed_carriers_follow_c_layout_and_little_endian_byte_order() {
    let package = Parser::new(
        r#"package layout
fn fields(x: bits[1] id=1) -> (bits[1], bits[17], bits[1]) {
  k: bits[17] = literal(value=66051, id=2)
  ret t: (bits[1], bits[17], bits[1]) = tuple(x, k, x, id=3)
}
"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let f = package.get_fn("fields").unwrap();
    let mut clif = lower_to_clif(f).unwrap().entry_function().clone();
    check(f, &clif, 0..0).unwrap();
    let ret = unique_inst(&clif, Opcode::Return);
    let out = clif.dfg.block_params(clif.layout.entry_block().unwrap())[1];
    let mut cursor = FuncCursor::new(&mut clif).at_inst(ret);
    // C fields start at bytes 0, 4 and 8. Set both kinds of alignment
    // padding and write 0x00010203 to the middle carrier one byte at a time.
    for (offset, byte) in [(1, 99), (11, 99), (4, 3), (5, 2), (6, 1), (7, 0)] {
        let v = cursor.ins().iconst(types::I8, byte);
        cursor.ins().store(MemFlags::new(), v, out, offset);
    }
    check(f, &clif, 0..0).unwrap();
    // Byte 7 belongs to the carrier and must stay zero.
    let mut cursor = FuncCursor::new(&mut clif).at_inst(ret);
    let dirty = cursor.ins().iconst(types::I8, 1);
    cursor.ins().store(MemFlags::new(), dirty, out, 7);
    expect_counterexample(f, &clif);
}

/// Crosses five- and six-limb boundaries outside the sampling range.
/// The chain gives a batch-capable JIT enough work to select its kernel.
#[test]
fn wide_body_and_map_prove_with_different_input_and_output_strides() {
    let mut body = String::from(
        "package wide\nfn body(x: bits[257] id=1) -> bits[321] {\n  x0: bits[8] = bit_slice(x, start=0, width=8, id=2)\n",
    );
    for i in 1..=33 {
        body.push_str(&format!(
            "  x{i}: bits[8] = reverse(x{}, id={})\n",
            i - 1,
            i + 2
        ));
    }
    body.push_str(
        r#"  pad: bits[64] = sign_ext(x33, new_bit_count=64, id=36)
  ret wide: bits[321] = concat(pad, x, id=37)
}
top fn f(xs: bits[257][65] id=38) -> bits[321][65] {
  ret ys: bits[321][65] = map(xs, to_apply=body, id=39)
}
"#,
    );
    let package = Parser::new(&body).parse_and_validate_package().unwrap();
    let f = package.get_fn("body").unwrap();
    super::prove(f).unwrap();
    let lowering = super::prove_map(&package).unwrap();
    let package_code = lower_package_to_clif(&package).unwrap();
    if package_code.batch_run.is_some()
        && cfg!(any(target_arch = "x86_64", target_arch = "aarch64"))
    {
        assert_eq!(lowering, super::MapLowering::Batched);
    } else {
        assert_eq!(lowering, super::MapLowering::Scalar);
    }

    // Leave the highest result word at its arbitrary initial value.
    let code = lower_to_clif(f).unwrap();
    let mut clif = code.entry_function().clone();
    let block = clif.layout.entry_block().unwrap();
    let store = clif
        .layout
        .block_insts(block)
        .find(|&inst| {
            clif.dfg.insts[inst].opcode() == Opcode::Store
                && clif.dfg.inst_args(inst)[1] == clif.dfg.block_params(block)[1]
                && clif.dfg.insts[inst].load_store_offset() == Some(40)
        })
        .expect("sixth result limb");
    clif.layout.remove_inst(store);
    assert!(
        matches!(check(f, &clif, 0..code.scratch_bytes), Err(Finding::Failure(msg)) if msg.starts_with("counterexample"))
    );
}
