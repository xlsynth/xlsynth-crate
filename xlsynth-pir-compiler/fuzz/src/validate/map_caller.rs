// SPDX-License-Identifier: Apache-2.0

//! Checks the entire map caller against a small typed CLIF template. The
//! callee proof supplies the one-element contract used by the scalar loop.
//! The batch path additionally trusts the native packing routine.

use std::ops::Range;

use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::ir::{
    AbiParam, ExternalName, FuncRef, Function, InstBuilder, MemFlags, Opcode, Signature, Value,
    condcodes::IntCC, types,
};
use cranelift_codegen::{settings, verify_function};
use xlsynth_pir_compiler::PackageClif;

use super::{Finding, Finding::Failure, abi};

/// Module ID of the function whose semantics still need to be proved.
#[derive(Debug)]
pub(super) enum Target {
    /// Only this subrange of the shared scratch buffer belongs to the callee.
    Scalar(u32, Range<usize>),
    Batch(u32),
}

/// Select a reference to a captured body. Template equality below requires
/// the actual call or func_addr to use this reference.
fn target(code: &PackageClif, f: &Function, sig: &Signature) -> Result<(FuncRef, u32), Finding> {
    for (r, ext) in f.dfg.ext_funcs.iter() {
        let ExternalName::User(name) = ext.name else {
            continue;
        };
        let name = &f.params.user_named_funcs()[name];
        if name.namespace == 0
            && name.index != code.entry
            && !ext.patchable
            && f.dfg.signatures[ext.signature] == *sig
            && code
                .functions
                .get(&name.index)
                .is_some_and(|body| body.signature == *sig)
        {
            return Ok((r, name.index));
        }
    }
    Err(Failure("missing map callee or incorrect signature".into()))
}

/// The scalar loop invariant is that elements below i are complete. Scratch
/// owned by the caller holds one input pointer followed by the results.
/// The callee must succeed and may write only its own scratch and result i.
pub(super) fn check(
    code: &PackageClif,
    count: usize,
    input_width: usize,
    output_width: usize,
) -> Result<Target, Finding> {
    let f = code
        .functions
        .get(&code.entry)
        .ok_or_else(|| Failure("missing map entry".into()))?;
    verify_function(f, &settings::Flags::new(settings::builder()))
        .map_err(|e| Failure(format!("invalid map caller CLIF: {e}")))?;
    abi::entry(&f.signature)?;
    // Keep all byte offsets representable, including the pointer slot.
    let src = abi::size(input_width);
    let dst = abi::size(output_width);
    if count == 0
        || count > (isize::MAX as usize - 8) / src.max(dst)
        || code.scratch_bytes > isize::MAX as usize
    {
        return Err(Failure("invalid map size".into()));
    }
    let bytes = count * dst;
    if code.scratch_bytes < 8 + bytes {
        return Err(Failure("map scratch too small".into()));
    }

    let mut expected = Function::with_name_signature(f.name.clone(), f.signature.clone());
    expected.dfg.signatures = f.dfg.signatures.clone();
    expected.dfg.ext_funcs = f.dfg.ext_funcs.clone();
    let mut b = FuncCursor::new(&mut expected);
    let entry = b.func.dfg.make_block();
    b.insert_block(entry);
    let [table, output, scratch, context] =
        std::array::from_fn(|_| b.func.dfg.append_block_param(entry, types::I64));
    let input = b.ins().load(types::I64, MemFlags::new(), table, 0);
    // After loading the input, two iadd_imms mean the caller also
    // displaces its argument table. Place its region at the end in
    // that case. Stencil equality below enforces both offsets.
    let displaced = f
        .layout
        .block_insts(f.layout.entry_block().unwrap())
        .nth(2)
        .is_some_and(|inst| f.dfg.insts[inst].opcode() == Opcode::IaddImm);
    let (args, base, private) = if displaced {
        let base = code.scratch_bytes - (8 + bytes);
        if !base.is_multiple_of(8) {
            return Err(Failure("unaligned map scratch".into()));
        }
        (b.ins().iadd_imm(scratch, base as i64), base, 0..base)
    } else {
        (scratch, 0, 8 + bytes..code.scratch_bytes)
    };
    let results = b.ins().iadd_imm(scratch, (base + 8) as i64);
    let word = AbiParam::new(types::I64);
    let mut sig = Signature::new(f.signature.call_conv);
    let callee = if f.layout.blocks().count() == 1 {
        // The trusted runner shares 64 limb slots between input and output.
        if src.div_ceil(8) + dst.div_ceil(8) > 64 {
            return Err(Failure("map exceeds batch runner capacity".into()));
        }
        let run = code
            .batch_run
            .ok_or_else(|| Failure("missing batch runner".into()))?;
        sig.params = vec![word; 2];
        let (kernel, id) = target(code, f, &sig)?;
        sig.params = vec![word; 6];
        let (r, _) = f
            .dfg
            .signatures
            .iter()
            .find(|(_, s)| **s == sig)
            .ok_or_else(|| Failure("incorrect batch runner signature".into()))?;
        let address = b.ins().iconst(types::I64, run as i64);
        let kernel = b.ins().func_addr(types::I64, kernel);
        let [n, x, y] = [count, src, dst].map(|v| b.ins().iconst(types::I64, v as i64));
        b.ins()
            .call_indirect(r, address, &[kernel, input, results, n, x, y]);
        Target::Batch(id)
    } else {
        let (scalar, id) = target(code, f, &f.signature)?;
        let [header, body, done, failed, advance] =
            std::array::from_fn(|_| b.func.dfg.make_block());
        let i = b.func.dfg.append_block_param(header, types::I64);
        let zero = b.ins().iconst(types::I64, 0);
        b.ins().jump(header, &[zero.into()]);
        b.insert_block(header);
        let more = b.ins().icmp_imm(IntCC::UnsignedLessThan, i, count as i64);
        b.ins().brif(more, body, &[], done, &[]);

        b.insert_block(body);
        let [x, y] = [(input, src), (results, dst)].map(|(base, stride)| {
            let offset = if stride == 1 {
                i
            } else {
                b.ins().imul_imm(i, stride as i64)
            };
            b.ins().iadd(base, offset)
        });
        b.ins().store(MemFlags::new(), x, args, 0);
        let call = b.ins().call(scalar, &[args, y, scratch, context]);
        let status = b.func.dfg.first_result(call);
        let error = b.ins().icmp_imm(IntCC::NotEqual, status, 0);
        b.ins().brif(error, failed, &[], advance, &[]);
        b.insert_block(failed);
        b.func.layout.set_cold(failed);
        b.ins().return_(&[status]);

        b.insert_block(advance);
        let next = b.ins().iadd_imm(i, 1);
        b.ins().jump(header, &[next.into()]);
        b.insert_block(done);
        Target::Scalar(id, private)
    };

    // Copy every byte, including the unused high bits of each carrier.
    if let Some((r, _)) = f
        .dfg
        .ext_funcs
        .iter()
        .find(|(_, ext)| abi::is_memmove(f, ext))
    {
        let n = b.ins().iconst(types::I64, bytes as i64);
        b.ins().call(r, &[output, results, n]);
    } else if bytes <= 128 {
        inline_copy(&mut b, output, results, bytes as i32);
    } else {
        return Err(Failure("missing map result copy".into()));
    }
    let ok = b.ins().iconst(types::I32, 0);
    b.ins().return_(&[ok]);
    // Stencil equality covers the layout, types, instructions and backing
    // value-list pool (including call operands and branch arguments).
    if expected.stencil != f.stencil {
        expected.params = f.params.clone();
        return Err(Failure(format!(
            "unexpected map caller CLIF\n{}\nexpected\n{}",
            f.display(),
            expected.display()
        )));
    }
    Ok(callee)
}

/// Partition the copy into contiguous chunks with matching load/store offsets.
fn inline_copy(b: &mut FuncCursor, output: Value, results: Value, bytes: i32) {
    let mut chunks = vec![];
    let mut offset = 0;
    for ty in [types::I8X16, types::I64, types::I32, types::I16, types::I8] {
        let size = ty.bytes() as i32;
        while offset + size <= bytes {
            let v = b.ins().load(ty, MemFlags::new(), results, offset);
            chunks.push((offset, v));
            offset += size;
        }
    }
    for (offset, v) in chunks {
        b.ins().store(MemFlags::new(), v, output, offset);
    }
}

#[cfg(test)]
mod tests {
    use cranelift_codegen::ir::{ExtFuncData, InstructionData, LibCall, UserExternalName};
    use xlsynth_pir::ir_parser::Parser;
    use xlsynth_pir_compiler::lower_package_to_clif;

    use super::*;

    /// A scalar loop with unequal element strides.
    fn scalar_map(count: usize) -> PackageClif {
        let package = Parser::new(&format!(
            r#"package test

fn shrink(x: bits[17] id=1) -> bits[7] {{
  ret y: bits[7] = bit_slice(x, start=4, width=7, id=2)
}}

top fn f(xs: bits[17][{count}] id=3) -> bits[7][{count}] {{
  ret ys: bits[7][{count}] = map(xs, to_apply=shrink, id=4)
}}
"#,
        ))
        .parse_and_validate_package()
        .unwrap();
        lower_package_to_clif(&package).unwrap()
    }

    #[test]
    fn checks_inline_and_libcall_map_result_copies() {
        // A full vector and every scalar tail size, plus both call boundaries.
        for count in [31, 32, 33, 127, 128, 129] {
            let code = scalar_map(count);
            assert!(matches!(
                check(&code, count, 17, 7).unwrap(),
                Target::Scalar(..)
            ));
        }
    }

    #[test]
    fn rejects_wrong_count_stride_scratch_and_call_arguments() {
        let mut code = scalar_map(15);
        assert!(matches!(
            check(&code, 15, 17, 7).unwrap(),
            Target::Scalar(..)
        ));
        let original = code.functions[&code.entry].clone();
        for op in [
            Opcode::IcmpImm,
            Opcode::ImulImm,
            Opcode::IaddImm,
            Opcode::Call,
        ] {
            let mut f = original.clone();
            let inst = f
                .layout
                .blocks()
                .flat_map(|block| f.layout.block_insts(block))
                .find(|&i| f.dfg.insts[i].opcode() == op)
                .unwrap();
            match &mut f.dfg.insts[inst] {
                InstructionData::IntCompareImm { imm, .. } => *imm = 14.into(),
                // Move the result array onto the input pointer slot.
                InstructionData::BinaryImm64 { imm, .. } if op == Opcode::IaddImm => {
                    *imm = 0.into()
                }
                InstructionData::BinaryImm64 { imm, .. } => *imm = 2.into(),
                // Changes only the value-list pool, keeping the instruction
                // intact.
                InstructionData::Call { .. } => f.dfg.inst_args_mut(inst).swap(0, 1),
                _ => unreachable!(),
            }
            verify_function(&f, &settings::Flags::new(settings::builder())).unwrap();
            code.functions.insert(code.entry, f);
            assert!(matches!(check(&code, 15, 17, 7), Err(Failure(_))));
        }
    }

    /// Exercise the indirect call even on compiler revisions without batching.
    /// Only the runner address and kernel signature are needed to check the
    /// caller.
    #[test]
    fn batch_caller_checks_runner_kernel_and_stride_order() {
        let mut code = scalar_map(15);
        let original = code.entry_function();
        let mut caller =
            Function::with_name_signature(original.name.clone(), original.signature.clone());
        let word = AbiParam::new(types::I64);
        let mut sig = Signature::new(caller.signature.call_conv);
        sig.params = vec![word; 2];
        let mut kernel = Function::new();
        kernel.signature = sig.clone();
        let kernel_id = 10;
        let name = caller.declare_imported_user_function(UserExternalName {
            namespace: 0,
            index: kernel_id,
        });
        let kernel_sig = caller.import_signature(sig.clone());
        let kernel_ref = caller.import_function(ExtFuncData {
            name: ExternalName::User(name),
            signature: kernel_sig,
            colocated: true,
            patchable: false,
        });
        sig.params = vec![word; 6];
        let run = caller.import_signature(sig.clone());
        sig.params = vec![word; 3];
        sig.returns.push(word);
        let copy_sig = caller.import_signature(sig);
        let copy = caller.import_function(ExtFuncData {
            name: ExternalName::LibCall(LibCall::Memmove),
            signature: copy_sig,
            colocated: false,
            patchable: false,
        });

        // bits[17][73] -> bits[7][73] uses four input bytes and one output byte
        // per lane.
        let mut b = FuncCursor::new(&mut caller);
        let block = b.func.dfg.make_block();
        b.insert_block(block);
        let [table, out, scratch, _] =
            std::array::from_fn(|_| b.func.dfg.append_block_param(block, types::I64));
        let input = b.ins().load(types::I64, MemFlags::new(), table, 0);
        let results = b.ins().iadd_imm(scratch, 8);
        let runner = b.ins().iconst(types::I64, 1234);
        let entry = b.ins().func_addr(types::I64, kernel_ref);
        let [count, src, dst] = [73, 4, 1].map(|v| b.ins().iconst(types::I64, v));
        let call = b
            .ins()
            .call_indirect(run, runner, &[entry, input, results, count, src, dst]);
        let bytes = b.ins().iconst(types::I64, 73);
        b.ins().call(copy, &[out, results, bytes]);
        let status = b.ins().iconst(types::I32, 0);
        b.ins().return_(&[status]);

        code.scratch_bytes = 8 + 73;
        code.batch_run = Some(1234);
        code.functions.insert(kernel_id, kernel);
        code.functions.insert(code.entry, caller.clone());
        assert!(matches!(
            check(&code, 73, 17, 7).unwrap(),
            Target::Batch(10)
        ));

        let mut address = caller.clone();
        address
            .dfg
            .replace(caller.dfg.value_def(runner).inst().unwrap())
            .iconst(types::I64, 1235);
        let mut callee = caller.clone();
        let other = callee.declare_imported_user_function(UserExternalName {
            namespace: 0,
            index: 11,
        });
        callee.dfg.ext_funcs[kernel_ref].name = ExternalName::User(other);
        // The first operand is the indirect call address.
        caller.dfg.inst_args_mut(call).swap(5, 6);
        for mutant in [address, callee, caller] {
            verify_function(&mutant, &settings::Flags::new(settings::builder())).unwrap();
            code.functions.insert(code.entry, mutant);
            assert!(matches!(check(&code, 73, 17, 7), Err(Failure(_))));
        }
    }
}
