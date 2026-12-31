// SPDX-License-Identifier: Apache-2.0

//! Evaluate clocked statements directly against one settled snapshot. Each
//! register's pending bits are committed after its last nonblocking write.

use std::collections::BTreeMap;

use crate::Error;
use crate::LogicBit;
use crate::Result;
use crate::Value4;
use crate::ast::Expr;
use crate::combo_eval::ComboResolver;
use crate::compiled_module::CompiledFunction;
use crate::compiled_module::CompiledSeqBlock;
use crate::compiled_module::State;
use crate::eval::slice_bounds;
use crate::eval::{CallResolver, eval_ast_with_calls};
use crate::packed::packed_index_selection_if_in_bounds;
use crate::sv_ast::Lhs;
use crate::sv_ast::Stmt;

pub fn step_module(m: &CompiledSeqBlock, inputs: &crate::Env, state: &State) -> Result<State> {
    // Build evaluation environment: inputs shadow state (as per plan default).
    let mut env = crate::Env::new();
    for (k, v) in state.iter() {
        env.insert(k.clone(), v.clone());
    }
    for (k, v) in inputs.iter() {
        env.insert(k.clone(), v.clone());
    }

    step_module_with_env(m, &env, state)
}

pub fn step_module_with_env(
    m: &CompiledSeqBlock,
    env: &crate::Env,
    state: &State,
) -> Result<State> {
    step_regions(
        std::slice::from_ref(m),
        &m.consts,
        &BTreeMap::new(),
        env,
        state,
    )
}

/// All regions read the same pre-edge environment. Their write sets are
/// disjoint, so each may commit to the private next state as soon as it
/// finishes without changing what any other region reads.
pub(crate) fn step_regions(
    regions: &[CompiledSeqBlock],
    consts: &BTreeMap<String, Value4>,
    functions: &BTreeMap<String, CompiledFunction>,
    env: &crate::Env,
    state: &State,
) -> Result<State> {
    let mut with_consts;
    let env = if consts.is_empty() {
        env
    } else {
        with_consts = env.clone();
        for (name, value) in consts {
            if env.get(name).is_none() {
                with_consts.insert(name.clone(), value.clone());
            }
        }
        &with_consts
    };
    let calls = ComboResolver {
        funcs: functions,
        globals: env,
    };
    let mut next = state.clone();
    for m in regions {
        let mut pending = BTreeMap::new();
        exec_stmt(&m.body, env, &calls, m, &mut pending)?;
        commit(m, pending, &mut next)?;
    }
    Ok(next)
}

/// Merge partial writes with the old bits of each register.
fn commit(
    m: &CompiledSeqBlock,
    pending: BTreeMap<String, PendingBits>,
    next: &mut State,
) -> Result<()> {
    for (reg, pb) in pending {
        let info = m
            .decls
            .get(&reg)
            .ok_or_else(|| Error::Parse(format!("no decl info for reg {reg}")))?;
        let mut bits = next
            .get(&reg)
            .map(|old| old.bits_lsb_first().to_vec())
            .unwrap_or_else(|| vec![LogicBit::X; info.width as usize]);
        for (dst, bit) in bits.iter_mut().zip(pb.bits) {
            if let Some(value) = bit {
                *dst = value;
            }
        }
        next.insert(reg, Value4::new(info.width, info.signedness, bits));
    }
    Ok(())
}

/// Last scheduled write for each bit, with None retaining its old value.
#[derive(Debug, Clone)]
struct PendingBits {
    bits: Vec<Option<LogicBit>>,
}

fn exec_stmt(
    stmt: &Stmt,
    env: &crate::Env,
    calls: &dyn CallResolver,
    m: &CompiledSeqBlock,
    pending: &mut BTreeMap<String, PendingBits>,
) -> Result<()> {
    match stmt {
        Stmt::Begin(stmts) => {
            for s in stmts {
                exec_stmt(s, env, calls, m, pending)?;
            }
            Ok(())
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            let c = eval_ast_with_calls(cond, env, Some(calls), None)?;
            match c.to_bool4() {
                LogicBit::One => exec_stmt(then_branch, env, calls, m, pending),
                // Procedural if takes the else branch on 0, X and Z.
                LogicBit::Zero | LogicBit::X | LogicBit::Z => {
                    if let Some(e) = else_branch {
                        exec_stmt(e, env, calls, m, pending)
                    } else {
                        Ok(())
                    }
                }
            }
        }
        Stmt::NbaAssign { lhs, rhs } => apply_nba(lhs, rhs, env, calls, m, pending),
        Stmt::Display { .. } => Ok(()),
        Stmt::Empty => Ok(()),
    }
}

fn ensure_pending<'a>(
    pending: &'a mut BTreeMap<String, PendingBits>,
    reg: &str,
    width: u32,
) -> &'a mut PendingBits {
    pending
        .entry(reg.to_string())
        .or_insert_with(|| PendingBits {
            bits: vec![None; width as usize],
        })
}

/// Resolve the write selection before evaluating the RHS so context-sized
/// expressions such as `'z` fill the selected bits. Selectors and RHS both
/// read the original environment, even after earlier writes to this register.
fn apply_nba(
    lhs: &Lhs,
    rhs: &Expr,
    env: &crate::Env,
    calls: &dyn CallResolver,
    m: &CompiledSeqBlock,
    pending: &mut BTreeMap<String, PendingBits>,
) -> Result<()> {
    let base = lhs.base();
    let info = m
        .decls
        .get(base)
        .ok_or_else(|| Error::Parse(format!("no decl for {base}")))?;
    let (offset, width) = match lhs {
        Lhs::Ident(_) => (0, info.width),
        Lhs::Index { .. } | Lhs::PackedIndex { .. } => {
            let mut indices = Vec::new();
            for index in lhs.selectors() {
                let value = eval_ast_with_calls(index, env, Some(calls), None)?;
                let Some(index) = value.to_u32_saturating_if_known() else {
                    // Vastly conservatively clobbers the register on an unknown
                    // index.
                    ensure_pending(pending, base, info.width)
                        .bits
                        .fill(Some(LogicBit::X));
                    return Ok(());
                };
                indices.push(index);
            }
            let Some(selection) = packed_index_selection_if_in_bounds(info, &indices)? else {
                // Out-of-bounds indexed writes have no effect.
                return Ok(());
            };
            selection
        }
        Lhs::Slice { msb, lsb, .. } => {
            let hi = eval_ast_with_calls(msb, env, Some(calls), None)?;
            let lo = eval_ast_with_calls(lsb, env, Some(calls), None)?;
            let Some((hi, lo)) = slice_bounds(&hi, &lo)? else {
                ensure_pending(pending, base, info.width)
                    .bits
                    .fill(Some(LogicBit::X));
                return Ok(());
            };
            if hi < lo || lo >= info.width {
                return Ok(());
            }
            (lo, hi - lo + 1)
        }
    };
    let value = eval_ast_with_calls(rhs, env, Some(calls), Some(width))?.resize(width);
    let bits = &mut ensure_pending(pending, base, info.width).bits;
    for (dst, bit) in bits
        .iter_mut()
        .skip(offset as usize)
        .zip(value.bits_lsb_first())
    {
        *dst = Some(*bit);
    }
    Ok(())
}
