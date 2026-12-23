// SPDX-License-Identifier: Apache-2.0

//! Symbolically executes finalized CLIF by following SSA operands through a
//! straight-line function. The ISLE interpreter supplies scalar semantics
//! where available, and the ABI model handles pointers and memory.

use std::collections::HashMap;

use cranelift_codegen::ir::{
    ExternalName, Function, GlobalValueData, InstructionData, MemFlags, Opcode, types,
};
use cranelift_codegen::{settings, verify_function};
use xlsynth_prover::solver::Solver;

use super::abi::{self, Memory, Value};
use super::{
    Bv, Finding,
    Finding::{Failure, Unsupported},
    Smt, isle_to_smt,
};

/// Bind immediates to the register form. The direct adapters lack a
/// functional ISLE result and follow Cranelift's instruction definitions.
fn scalar(s: &mut Smt, data: &InstructionData, width: usize, mut args: Vec<Bv>) -> Option<Bv> {
    let op = data.opcode();
    match (op, args.as_slice()) {
        (Opcode::Iconst, []) => {
            let InstructionData::UnaryImm { imm, .. } = data else {
                return None;
            };
            Some(s.numerical(width, i64::from(*imm) as u64))
        }
        (Opcode::Select, [c, x, y]) => {
            let zero = s.is_zero(c);
            Some(s.ite(&zero, y, x))
        }
        (Opcode::Bitrev, [x]) => Some(s.reverse(x)),
        (Opcode::Ireduce, [x]) => Some(s.slice(x, 0, width)),
        (Opcode::Umulhi | Opcode::Smulhi, [x, y]) => {
            let signed = op == Opcode::Smulhi;
            let lhs = s.extend(x, width, signed);
            let rhs = s.extend(y, width, signed);
            let product = s.mul(&lhs, &rhs);
            Some(s.slice(&product, width, width))
        }
        _ => {
            let name = op.to_string();
            let mut term = name.as_str();
            if let InstructionData::BinaryImm64 { imm, .. }
            | InstructionData::IntCompareImm { imm, .. } = data
            {
                term = name.strip_suffix("_imm")?;
                let w = args.first()?.get_width();
                args.push(s.numerical(w, i64::from(*imm) as u64));
            }
            let cond = data.cond_code().map(|cc| format!("IntCC.{cc:?}"));
            isle_to_smt::translate(s, term, cond, width, &args)
        }
    }
}

/// Executes every instruction, including unused ones. Returns the status.
pub(super) fn execute(s: &mut Smt, f: &Function, memory: &mut Memory) -> Result<Bv, Finding> {
    execute_body(s, f, memory, abi::entry(&f.signature)?)?
        .ok_or_else(|| Failure("missing status".into()))
}

/// Executes the same scalar instructions on packed column words.
pub(super) fn execute_columns(
    s: &mut Smt,
    f: &Function,
    memory: &mut Memory,
) -> Result<(), Finding> {
    if execute_body(s, f, memory, abi::column_entry(&f.signature)?)?.is_some() {
        return Err(Failure("unexpected kernel return value".into()));
    }
    Ok(())
}

fn execute_body(
    s: &mut Smt,
    f: &Function,
    memory: &mut Memory,
    params: impl IntoIterator<Item = Value>,
) -> Result<Option<Bv>, Finding> {
    verify_function(f, &settings::Flags::new(settings::builder()))
        .map_err(|e| Failure(format!("invalid CLIF: {e}")))?;
    if f.layout.blocks().count() != 1 {
        return Err(Unsupported("expected straight-line CLIF".into()));
    }
    let d = &f.dfg;
    let block = f.layout.entry_block().unwrap();
    let mut env: HashMap<_, _> = d.block_params(block).iter().copied().zip(params).collect();
    for inst in f.layout.block_insts(block) {
        let data = &d.insts[inst];
        let op = data.opcode();
        let unsupported = || Unsupported(format!("unmodeled CLIF: {}", d.display_inst(inst)));
        let args: Vec<_> = d
            .inst_args(inst)
            .iter()
            .map(|v| &env[&d.resolve_aliases(*v)])
            .collect();
        if data
            .memflags()
            .is_some_and(|flags| flags != MemFlags::new())
        {
            return Err(unsupported());
        }
        if op == Opcode::Return {
            return match args.as_slice() {
                [] => Ok(None),
                [Value::Bits(status)] => Ok(Some(status.clone())),
                _ => Err(unsupported()),
            };
        }
        if let (Opcode::Store, [Value::Bits(value), addr]) = (op, args.as_slice()) {
            memory.store(s, addr, data.load_store_offset().unwrap(), value)?;
            continue;
        }
        let [res] = d.inst_results(inst) else {
            return Err(unsupported());
        };
        let ty = d.value_type(*res);
        // Inline copies move 16 raw bytes at a time. Model a vector load
        // as a single bitvector and leave vector computation unsupported.
        if !(matches!(ty, types::I8 | types::I16 | types::I32 | types::I64)
            || (op == Opcode::Load && ty == types::I8X16))
        {
            return Err(unsupported());
        }
        let width = ty.bits() as usize;
        let value = match (op, args.as_slice()) {
            (Opcode::GlobalValue | Opcode::SymbolValue, []) if ty == types::I64 => {
                let InstructionData::UnaryGlobalValue { global_value, .. } = data else {
                    return Err(unsupported());
                };
                let Some(GlobalValueData::Symbol {
                    name: ExternalName::User(name),
                    offset,
                    tls: false,
                    ..
                }) = f.global_values.get(*global_value)
                else {
                    return Err(unsupported());
                };
                let name = f
                    .params
                    .user_named_funcs()
                    .get(*name)
                    .filter(|name| name.namespace == 1)
                    .ok_or_else(|| Failure("expected a module data symbol".into()))?;
                memory.literal_address(name.index, i64::from(*offset))?
            }
            // Large result copies use a libcall. Read the entire source
            // before writing anything, including for overlapping regions.
            (Opcode::Call, [dst, src, _]) => {
                let InstructionData::Call { func_ref, .. } = data else {
                    return Err(unsupported());
                };
                if !abi::is_memmove(f, &d.ext_funcs[*func_ref]) {
                    return Err(unsupported());
                }
                let size = d
                    .value_def(d.resolve_aliases(d.inst_args(inst)[2]))
                    .inst()
                    .ok_or_else(unsupported)?;
                let InstructionData::UnaryImm {
                    opcode: Opcode::Iconst,
                    imm,
                    ..
                } = d.insts[size]
                else {
                    return Err(unsupported());
                };
                let bits = usize::try_from(i64::from(imm))
                    .ok()
                    .and_then(|n| n.checked_mul(8))
                    .filter(|n| *n > 0)
                    .ok_or_else(unsupported)?;
                let Value::Bits(contents) = memory.load(s, src, 0, bits)? else {
                    return Err(unsupported());
                };
                memory.store(s, dst, 0, &contents)?;
                dst.displaced(0)?
            }
            (Opcode::Load, [addr]) => {
                memory.load(s, addr, data.load_store_offset().unwrap(), width)?
            }
            (Opcode::Select, [Value::Bits(c), x, y]) if !matches!(x, Value::Bits(_)) => {
                memory.select_address(s.is_zero(c), y, x)?
            }
            (Opcode::IaddImm, [addr]) if !matches!(addr, Value::Bits(_)) => {
                let InstructionData::BinaryImm64 { imm, .. } = data else {
                    return Err(unsupported());
                };
                addr.displaced(i64::from(*imm))?
            }
            _ => {
                if op.can_trap()
                    || op.can_store()
                    || op.can_load()
                    || op.other_side_effects()
                    || op.is_call()
                {
                    return Err(unsupported());
                }
                let mut bits = vec![];
                for arg in args {
                    let Value::Bits(b) = arg else {
                        return Err(unsupported());
                    };
                    bits.push(b.clone());
                }
                Value::Bits(scalar(s, data, width, bits).ok_or_else(unsupported)?)
            }
        };
        env.insert(*res, value);
    }
    Err(Failure("missing return".into()))
}
