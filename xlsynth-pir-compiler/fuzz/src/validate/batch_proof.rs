// SPDX-License-Identifier: Apache-2.0

//! Proves the transposed kernel computes scalar PIR in every lane. A column
//! is an i64 whose bit j belongs to call j. All accepted instructions act
//! identically and independently on each bit, so one lane suffices even
//! when the other calls have different inputs or stale data.

use cranelift_codegen::ir::{Function, InstructionData, Opcode, types};
use xlsynth_pir::ir::{self, Type};
use xlsynth_prover::solver::Solver;

use super::Finding::{Failure, Unsupported};
use super::{Bv, Finding, Smt, abi, clif_to_smt, isle_to_smt};

/// Each bitwise result depends only on the corresponding input bits.
/// Uniform constants and aligned whole-word transfers preserve this
/// property through SSA and memory. In particular, integer addition,
/// partial stores and scalar select would invalidate the argument.
fn check_pointwise(kernel: &Function) -> Result<(), Finding> {
    let d = &kernel.dfg;
    for block in kernel.layout.blocks() {
        for inst in kernel.layout.block_insts(block) {
            let data = &d.insts[inst];
            let pointwise = match data.opcode() {
                Opcode::Return => true,
                Opcode::Iconst => matches!(data, InstructionData::UnaryImm { imm, .. }
                    if matches!(i64::from(*imm), 0 | -1)),
                Opcode::Store | Opcode::Load => {
                    data.load_store_offset().is_some_and(|off| off % 8 == 0)
                }
                // Restrict the remaining instructions to register forms
                // executed by the ISLE interpreter. Check the actual spec.
                Opcode::Select | Opcode::Bitrev | Opcode::Ireduce => false,
                op => {
                    matches!(
                        data,
                        InstructionData::Unary { .. }
                            | InstructionData::Binary { .. }
                            | InstructionData::Ternary { .. }
                    ) && isle_to_smt::is_pointwise(&op.to_string())
                }
            };
            if !pointwise
                || d.inst_results(inst)
                    .iter()
                    .any(|v| d.value_type(*v) != types::I64)
            {
                return Err(Unsupported(format!(
                    "unmodeled batch instruction: {}",
                    d.display_inst(inst)
                )));
            }
        }
    }
    Ok(())
}

/// Reassembles the scalar value in lane zero. Column zero is the low bit.
fn lane(s: &mut Smt, columns: &[Bv]) -> Bv {
    let bits: Vec<_> = columns.iter().rev().map(|c| s.slice(c, 0, 1)).collect();
    s.concat_many(bits.iter().collect())
}

/// Compares every output tile, including the zero padding above
/// the declared result width. The executor verifies the native ABI.
pub(super) fn check(f: &ir::Fn, kernel: &Function) -> Result<(), Finding> {
    let ([param], Type::Bits(width @ 1..)) = (f.params.as_slice(), &f.ret_ty) else {
        return Err(Unsupported("expected unary scalar batch body".into()));
    };
    if !matches!(f.get_node_ty(*param), Type::Bits(1..)) {
        return Err(Unsupported("expected unary scalar batch body".into()));
    }
    check_pointwise(kernel)?;
    let mut s = super::solver()?;
    let (inputs, result) = super::encode(&mut s, f)?;
    let x = &inputs[0];
    let mut columns = vec![];
    for i in 0..x.get_width() {
        let bit = s.slice(x, i, 1);
        let others = s.declare_fresh("other_lanes", 63)?;
        columns.push(s.concat(&others, &bit));
    }
    let mut memory = abi::Memory::columns(&mut s, columns, *width)?;
    clif_to_smt::execute_columns(&mut s, kernel, &mut memory)?;
    let output = memory.output_columns(&mut s);
    let actual = lane(&mut s, &output);
    let padded = width.next_multiple_of(64);
    let expected = s.zero_extend_to(&result, padded);
    let differs = s.ne(&expected, &actual);
    if super::mismatch(&mut s, &differs)? {
        let initial: Vec<_> = (0..padded)
            .map(|i| s.slice(&memory.initial, i * 64, 64))
            .collect();
        let before = lane(&mut s, &initial);
        let mut model = |v: &Bv| s.get_value(v, &Type::Bits(v.get_width()));
        return Err(Failure(format!(
            "counterexample in batch lane 0: input {}, output_before {}, expected {}, actual {}",
            model(x)?,
            model(&before)?,
            model(&expected)?,
            model(&actual)?
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use cranelift_codegen::cursor::{Cursor, FuncCursor};
    use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlags};
    use xlsynth_pir::ir_parser::Parser;
    use xlsynth_pir_compiler::lower_to_clif;

    use super::*;

    /// Checks both tiles, final padding and the precondition for observing one
    /// lane.
    #[test]
    fn batch_kernel_mutants() {
        let package = Parser::new(
            r#"package test

fn invert(x: bits[65] id=1) -> bits[65] {
  ret y: bits[65] = not(x, id=2)
}
"#,
        )
        .parse_and_validate_package()
        .unwrap();
        let f = package.get_fn("invert").unwrap();
        let mut kernel = Function::new();
        kernel.signature.call_conv = lower_to_clif(f)
            .unwrap()
            .entry_function()
            .signature
            .call_conv;
        kernel.signature.params = vec![AbiParam::new(types::I64); 2];
        let block = kernel.dfg.make_block();
        kernel.layout.append_block(block);
        let input = kernel.dfg.append_block_param(block, types::I64);
        let output = kernel.dfg.append_block_param(block, types::I64);
        let flags = MemFlags::new();
        let mut b = FuncCursor::new(&mut kernel).at_bottom(block);
        let zero = b.ins().iconst(types::I64, 0);
        let ones = b.ins().iconst(types::I64, -1);
        let lo = b.ins().load(types::I64, flags, input, 0);
        let hi = b.ins().load(types::I64, flags, input, 64 * 8);
        let a = b.ins().bxor(lo, ones);
        let d = b.ins().bitselect(hi, zero, ones);
        b.ins().store(flags, a, output, 0);
        for i in 1..64 {
            let bit = b.ins().load(types::I64, flags, input, i * 8);
            let inverted = b.ins().bnot(bit);
            b.ins().store(flags, inverted, output, i * 8);
        }
        b.ins().store(flags, d, output, 64 * 8);
        for i in 65..128 {
            b.ins().store(flags, zero, output, i * 8);
        }
        let ret = b.ins().return_(&[]);
        check(f, &kernel).unwrap();

        let mut wrong = kernel.clone();
        let load = kernel.dfg.value_def(hi).inst().unwrap();
        wrong.dfg.replace(load).load(types::I64, flags, input, 0);
        let mut missing = kernel.clone();
        missing
            .layout
            .remove_inst(kernel.layout.prev_inst(ret).unwrap());
        for mutant in [&wrong, &missing] {
            assert!(
                matches!(check(f, mutant), Err(Failure(msg)) if msg.starts_with("counterexample"))
            );
        }

        // Both mutations preserve bit zero. The mask changes bits 1..63
        // and integer carries propagate between calls.
        let mut mask = kernel.clone();
        let constant = kernel.dfg.value_def(ones).inst().unwrap();
        mask.dfg.replace(constant).iconst(types::I64, 1);
        let mut carry = kernel.clone();
        let xor = kernel.dfg.value_def(a).inst().unwrap();
        carry.dfg.replace(xor).iadd(lo, ones);
        for mutant in [&mask, &carry] {
            assert!(matches!(check(f, mutant), Err(Unsupported(_))));
        }
    }
}
