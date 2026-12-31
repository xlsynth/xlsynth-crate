// SPDX-License-Identifier: Apache-2.0

//! Evaluate clocked statements directly against one settled snapshot. Each
//! register's pending bits are committed after its last nonblocking write.

use std::collections::BTreeMap;

use crate::Error;
use crate::LogicBit;
use crate::Result;
use crate::Value4;
use crate::ast::Expr;
use crate::combo_eval::{EvalScope, FunctionCoverage};
use crate::compiled_module::CompiledFunction;
use crate::compiled_module::CompiledSeqBlock;
use crate::compiled_module::DeclInfo;
use crate::compiled_module::State;
use crate::eval::slice_bounds;
use crate::packed::packed_index_selection;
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
        None,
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
    mut coverage: Option<&mut FunctionCoverage<'_>>,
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
    let scope = EvalScope::module(env, functions);
    let mut next = state.clone();
    for m in regions {
        let mut pending = BTreeMap::new();
        exec_stmt(&m.body, scope, coverage.as_deref_mut(), m, &mut pending)?;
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
    scope: EvalScope<'_>,
    mut coverage: Option<&mut FunctionCoverage<'_>>,
    m: &CompiledSeqBlock,
    pending: &mut BTreeMap<String, PendingBits>,
) -> Result<()> {
    match stmt {
        Stmt::Begin(stmts) => {
            for s in stmts {
                exec_stmt(s, scope, coverage.as_deref_mut(), m, pending)?;
            }
            Ok(())
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            let c = scope.eval(cond, None, coverage.as_deref_mut())?;
            match c.to_bool4() {
                LogicBit::One => exec_stmt(then_branch, scope, coverage, m, pending),
                // Procedural if takes the else branch on 0, X and Z.
                LogicBit::Zero | LogicBit::X | LogicBit::Z => {
                    if let Some(e) = else_branch {
                        exec_stmt(e, scope, coverage, m, pending)
                    } else {
                        Ok(())
                    }
                }
            }
        }
        Stmt::NbaAssign { lhs, rhs } => apply_nba(lhs, rhs, scope, coverage, m, pending),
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

/// An invalid destination can still give the RHS a width. Only unknown or
/// reversed slice bounds leave the width undetermined.
enum NbaSelection {
    Bits { offset: u32, width: u32 },
    OutOfBounds(Option<u32>),
    Unknown(Option<u32>),
}

/// Evaluate every selector once against the original register snapshot.
fn select_nba(
    lhs: &Lhs,
    info: &DeclInfo,
    scope: EvalScope<'_>,
    mut coverage: Option<&mut FunctionCoverage<'_>>,
) -> Result<NbaSelection> {
    Ok(match lhs {
        Lhs::Ident(_) => NbaSelection::Bits {
            offset: 0,
            width: info.width,
        },
        Lhs::Index { .. } | Lhs::PackedIndex { .. } => {
            let mut indices = Vec::new();
            let mut unknown = false;
            for index in lhs.selectors() {
                let value = scope.eval(index, None, coverage.as_deref_mut())?;
                let index = value.to_u32_saturating_if_known();
                unknown |= index.is_none();
                indices.push(index.unwrap_or_default());
            }
            if !unknown
                && let Some((offset, width)) = packed_index_selection_if_in_bounds(info, &indices)?
            {
                NbaSelection::Bits { offset, width }
            } else {
                // The number of consumed dimensions determines the element
                // width even when no element can be addressed.
                indices.fill(0);
                let (_, width) = packed_index_selection(info, &indices)?;
                if unknown {
                    NbaSelection::Unknown(Some(width))
                } else {
                    NbaSelection::OutOfBounds(Some(width))
                }
            }
        }
        Lhs::Slice { msb, lsb, .. } => {
            let hi = scope.eval(msb, None, coverage.as_deref_mut())?;
            let lo = scope.eval(lsb, None, coverage)?;
            match slice_bounds(&hi, &lo)? {
                None => NbaSelection::Unknown(None),
                Some((hi, lo)) if hi < lo => NbaSelection::OutOfBounds(None),
                Some((hi, lo)) if lo >= info.width => NbaSelection::OutOfBounds(Some(hi - lo + 1)),
                Some((hi, lo)) => NbaSelection::Bits {
                    offset: lo,
                    width: hi - lo + 1,
                },
            }
        }
    })
}

/// Every executed assignment evaluates its RHS, even if the selected bits
/// cannot be written. Only the pending write depends on the destination.
fn apply_nba(
    lhs: &Lhs,
    rhs: &Expr,
    scope: EvalScope<'_>,
    mut coverage: Option<&mut FunctionCoverage<'_>>,
    m: &CompiledSeqBlock,
    pending: &mut BTreeMap<String, PendingBits>,
) -> Result<()> {
    let base = lhs.base();
    let info = m
        .decls
        .get(base)
        .ok_or_else(|| Error::Parse(format!("no decl for {base}")))?;
    let selection = select_nba(lhs, info, scope, coverage.as_deref_mut())?;
    let width = match selection {
        NbaSelection::Bits { width, .. } => Some(width),
        NbaSelection::OutOfBounds(width) | NbaSelection::Unknown(width) => width,
    };
    let value = scope.eval(rhs, width, coverage)?;
    let (offset, width) = match selection {
        NbaSelection::Bits { offset, width } => (offset, width),
        NbaSelection::OutOfBounds(_) => return Ok(()),
        NbaSelection::Unknown(_) => {
            // Vastly conservatively clobbers the register on an unknown index.
            ensure_pending(pending, base, info.width)
                .bits
                .fill(Some(LogicBit::X));
            return Ok(());
        }
    };
    let value = value.resize(width);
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
