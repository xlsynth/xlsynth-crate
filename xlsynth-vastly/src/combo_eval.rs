// SPDX-License-Identifier: Apache-2.0

//! Schedules continuous assignments across port boundaries and evaluates the
//! resulting data flow against a snapshot of inputs and register values.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::VecDeque;

use crate::CoverageCounters;
use crate::Env;
use crate::Error;
use crate::Result;
use crate::Signedness;
use crate::SourceText;
use crate::SpanKey;
use crate::Value4;
use crate::ast::Expr;
use crate::ast_spanned::SpannedExpr;
use crate::ast_spanned::SpannedExprKind;
use crate::combo_compile::CasezPattern;
use crate::combo_compile::CompiledComboModule;
use crate::combo_compile::CompiledFunction;
use crate::combo_compile::CompiledFunctionBody;
use crate::eval::TernaryContext;
use crate::eval::binary_operand_expected_signednesses;
use crate::eval::binary_operand_expected_widths;
use crate::eval::eval_binary_op;
use crate::eval::eval_unary_op;
use crate::eval::merged_signedness;
use crate::eval::replication_count_to_u32;
use crate::eval::short_circuit;
use crate::eval::slice_bounds;
use crate::eval::unary_operand_context;
use crate::eval::{eval_ast, eval_ast_inner};
use crate::packed::packed_index_selection;
use crate::packed::packed_index_selection_if_in_bounds;
use crate::pipeline_compile::FunctionMeta;
use crate::sv_ast::Lhs;
use crate::value::LogicBit;

/// One evaluation order for every continuous assignment in an elaborated
/// design.
pub struct ComboEvalPlan {
    /// Assign indices in evaluation order.
    pub assign_order: Vec<usize>,
}

/// Orders assignments after all writers of the signals they read, including
/// free variables captured by functions.
pub fn plan_combo_eval(m: &CompiledComboModule) -> Result<ComboEvalPlan> {
    let mut lhs_to_idxs: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, a) in m.assigns.iter().enumerate() {
        lhs_to_idxs
            .entry(a.lhs_base().to_string())
            .or_default()
            .push(i);
    }
    let mut const_env = Env::new();
    for (name, value) in &m.consts {
        const_env.insert(name.clone(), value.clone());
    }

    let mut function_reads = BTreeMap::new();
    let mut assign_reads = Vec::with_capacity(m.assigns.len());
    for assign in &m.assigns {
        let mut reads = BTreeSet::new();
        let mut calls = BTreeSet::new();
        assign.rhs.collect_refs(&mut reads, &mut calls);
        for selector in assign.lhs.selectors() {
            selector.collect_refs(&mut reads, &mut calls);
        }
        for name in calls {
            if !function_reads.contains_key(&name) {
                let reachable = collect_function_reads(&name, &m.functions, &function_reads)?;
                function_reads.insert(name.clone(), reachable);
            }
            reads.extend(function_reads[&name].iter().cloned());
        }
        assign_reads.push(reads);
    }

    for (lhs, writer_indices) in &lhs_to_idxs {
        if writer_indices.len() <= 1 {
            continue;
        }
        let info = m
            .decls
            .get(lhs)
            .ok_or_else(|| Error::Parse(format!("no decl for assign lhs `{lhs}`")))?;
        let mut seen_writers_by_bit: Vec<Option<usize>> = vec![None; info.width as usize];
        for &writer in writer_indices {
            let assign = &m.assigns[writer];
            if assign_reads[writer].contains(lhs) {
                return Err(Error::Parse(format!(
                    "multiple assigns to `{lhs}` with RHS dependency on `{lhs}` are not supported"
                )));
            }
            let static_bits =
                static_written_bits(&assign.lhs, info, &const_env).map_err(|e| match e {
                    Error::Parse(msg) => Error::Parse(format!(
                        "multiple assigns to `{lhs}` require static disjoint LHS selections: {msg}"
                    )),
                    other => other,
                })?;
            for bit in static_bits {
                let slot = bit as usize;
                if let Some(prev_writer) = seen_writers_by_bit[slot] {
                    return Err(Error::Parse(format!(
                        "overlapping assigns to `{lhs}` are not supported (assign {prev_writer} overlaps assign {writer})"
                    )));
                }
                seen_writers_by_bit[slot] = Some(writer);
            }
        }
    }

    let mut indeg: Vec<u32> = vec![0; m.assigns.len()];
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); m.assigns.len()];

    for (i, deps) in assign_reads.into_iter().enumerate() {
        for d in deps {
            if let Some(writers) = lhs_to_idxs.get(&d) {
                for &j in writers {
                    // i depends on j => edge j -> i
                    succ[j].push(i);
                    indeg[i] += 1;
                }
            }
        }
    }

    let mut q: VecDeque<usize> = VecDeque::new();
    for i in 0..indeg.len() {
        if indeg[i] == 0 {
            q.push_back(i);
        }
    }
    let mut order: Vec<usize> = Vec::with_capacity(m.assigns.len());
    while let Some(n) = q.pop_front() {
        order.push(n);
        for &s in &succ[n] {
            indeg[s] -= 1;
            if indeg[s] == 0 {
                q.push_back(s);
            }
        }
    }
    if let Some(blocked) = indeg.iter().position(|&degree| degree != 0) {
        let cycle = assignment_cycle(m, blocked, &indeg, &succ);
        return Err(Error::Parse(format!(
            "combinational cycle detected in assigns: {cycle}"
        )));
    }
    Ok(ComboEvalPlan {
        assign_order: order,
    })
}

/// Follows unscheduled writers until one repeats, excluding any downstream
/// signals which are blocked by the cycle but do not participate in it.
fn assignment_cycle(
    m: &CompiledComboModule,
    mut blocked: usize,
    indeg: &[u32],
    succ: &[Vec<usize>],
) -> String {
    // Each assignment left by the topological sort has at least one remaining
    // predecessor. Choose one deterministically in source order.
    let mut predecessor = vec![0; indeg.len()];
    for (writer, readers) in succ.iter().enumerate() {
        if indeg[writer] != 0 {
            for &reader in readers {
                predecessor[reader] = writer;
            }
        }
    }
    let mut positions = vec![None; indeg.len()];
    let mut path = Vec::new();
    loop {
        let signal = m.assigns[blocked].lhs_base();
        if let Some(start) = positions[blocked] {
            path.push(signal);
            // The walk followed reads backwards. Report driver -> reader.
            let cycle = &mut path[start..];
            cycle.reverse();
            return cycle.join(" -> ");
        }
        positions[blocked] = Some(path.len());
        path.push(signal);
        blocked = predecessor[blocked];
    }
}

pub fn eval_combo(
    m: &CompiledComboModule,
    plan: &ComboEvalPlan,
    inputs: &BTreeMap<String, Value4>,
) -> Result<BTreeMap<String, Value4>> {
    let mut env = Env::new();
    // Initialize everything to X.
    for (name, info) in &m.decls {
        env.insert(name.clone(), x_value(info.width, info.signedness));
    }
    for (name, value) in &m.consts {
        env.insert(name.clone(), value.clone());
    }
    // Drive inputs.
    for p in &m.input_ports {
        let v = inputs
            .get(&p.name)
            .ok_or_else(|| Error::Parse(format!("missing input `{}`", p.name)))?;
        let info = m
            .decls
            .get(&p.name)
            .ok_or_else(|| Error::Parse(format!("no decl for input `{}`", p.name)))?;
        env.insert(p.name.clone(), coerce_to_declinfo(v, info));
    }

    eval_combo_assigns(m, plan, &mut env)?;

    Ok(into_signal_values(m, env))
}

pub fn eval_combo_seeded(
    m: &CompiledComboModule,
    plan: &ComboEvalPlan,
    seed: &Env,
) -> Result<BTreeMap<String, Value4>> {
    let mut env = Env::new();
    // Initialize everything to X.
    for (name, info) in &m.decls {
        env.insert(name.clone(), x_value(info.width, info.signedness));
    }
    for (name, value) in &m.consts {
        env.insert(name.clone(), value.clone());
    }
    // Overlay seed values.
    for (k, v) in seed.iter() {
        let info = m
            .decls
            .get(k)
            .ok_or_else(|| Error::Parse(format!("no decl for seeded identifier `{}`", k)))?;
        env.insert(k.clone(), coerce_to_declinfo(v, info));
    }

    eval_combo_assigns(m, plan, &mut env)?;

    Ok(into_signal_values(m, env))
}

/// Reuse the settled environment as the snapshot. All drives and writes are
/// checked against declarations, so only parameters can be extra entries.
fn into_signal_values(m: &CompiledComboModule, mut env: Env) -> BTreeMap<String, Value4> {
    for name in m.consts.keys() {
        if !m.decls.contains_key(name) {
            env.remove(name);
        }
    }
    env.vars
}

fn eval_combo_assigns(m: &CompiledComboModule, plan: &ComboEvalPlan, env: &mut Env) -> Result<()> {
    for &ai in &plan.assign_order {
        let a = &m.assigns[ai];
        let lhs_base = a.lhs_base();
        let info = m
            .decls
            .get(lhs_base)
            .ok_or_else(|| Error::Parse(format!("no decl for assign lhs `{lhs_base}`")))?;
        let expected_width = lhs_expected_write_width(&a.lhs, info)?;
        let rhs_v = EvalScope::module(env, &m.functions).eval(&a.rhs, expected_width, None)?;
        apply_lhs_to_env(&a.lhs, &rhs_v, env, info)?;
    }
    Ok(())
}

pub fn eval_combo_seeded_with_coverage(
    m: &CompiledComboModule,
    plan: &ComboEvalPlan,
    seed: &Env,
    src: &SourceText,
    cov: &mut CoverageCounters,
    fn_meta: &BTreeMap<String, crate::pipeline_compile::FunctionMeta>,
) -> Result<BTreeMap<String, Value4>> {
    let mut env = Env::new();
    for (name, info) in &m.decls {
        env.insert(name.clone(), x_value(info.width, info.signedness));
    }
    for (name, value) in &m.consts {
        env.insert(name.clone(), value.clone());
    }
    for (k, v) in seed.iter() {
        let info = m
            .decls
            .get(k)
            .ok_or_else(|| Error::Parse(format!("no decl for seeded identifier `{}`", k)))?;
        env.insert(k.clone(), coerce_to_declinfo(v, info));
    }
    for &ai in &plan.assign_order {
        let a = &m.assigns[ai];
        let lhs_base = a.lhs_base();
        cov.hit_span(src, a.rhs_span);
        let info = m
            .decls
            .get(lhs_base)
            .ok_or_else(|| Error::Parse(format!("no decl for assign lhs `{lhs_base}`")))?;
        let expected_width = lhs_expected_write_width(&a.lhs, info)?;
        let rhs_spanned = a
            .rhs_spanned
            .as_ref()
            .expect("coverage evaluation requires spanned assign expressions");
        let scope = EvalScope::module(&env, &m.functions);
        let mut coverage = FunctionCoverage { cov, src, fn_meta };
        let rhs_v = eval_spanned(
            rhs_spanned,
            scope,
            expected_width,
            None,
            Some(&mut coverage),
        )?;
        apply_lhs_to_env(&a.lhs, &rhs_v, &mut env, info)?;
    }
    Ok(into_signal_values(m, env))
}

/// Coverage shared by continuous assignments, clocked statements and helpers.
pub(crate) struct FunctionCoverage<'a> {
    pub(crate) cov: &'a mut CoverageCounters,
    pub(crate) src: &'a SourceText,
    pub(crate) fn_meta: &'a BTreeMap<String, FunctionMeta>,
}

/// Evaluate an expression with source locations for branch coverage.
fn eval_spanned(
    expr: &SpannedExpr,
    scope: EvalScope<'_>,
    expected_width: Option<u32>,
    expected_signedness: Option<Signedness>,
    mut coverage: Option<&mut FunctionCoverage<'_>>,
) -> Result<Value4> {
    if scope.sizing_only {
        coverage = None;
    }
    match &expr.kind {
        SpannedExprKind::Ident(name) => scope
            .get(name)
            .cloned()
            .ok_or_else(|| Error::UnknownIdentifier(name.clone())),
        SpannedExprKind::Literal(v) => Ok(v.clone()),
        SpannedExprKind::UnsizedNumber(v) => Ok(v.clone()),
        SpannedExprKind::UnbasedUnsized(bit) => {
            let w = expected_width.unwrap_or(1);
            Ok(Value4::new(w, Signedness::Unsigned, vec![*bit; w as usize]))
        }
        SpannedExprKind::Call { name, args } => {
            if name == "$signed" || name == "$unsigned" {
                if args.len() != 1 {
                    return Err(Error::Parse(format!(
                        "builtin cast `{name}` expects 1 argument, got {}",
                        args.len()
                    )));
                }
                let v = eval_spanned(&args[0], scope, None, None, coverage.as_deref_mut())?;
                return Ok(if name == "$signed" {
                    v.with_signedness(Signedness::Signed)
                } else {
                    v.with_signedness(Signedness::Unsigned)
                });
            }
            scope.call(name, args, coverage, |arg, width, hits| {
                eval_spanned(arg, scope, Some(width), None, hits)
            })
        }
        SpannedExprKind::Concat(parts) => {
            let mut vs: Vec<Value4> = Vec::with_capacity(parts.len());
            for p in parts {
                vs.push(eval_spanned(p, scope, None, None, coverage.as_deref_mut())?);
            }
            Ok(Value4::concat(&vs))
        }
        SpannedExprKind::Replicate { count, expr } => {
            let c = eval_spanned(count, scope.for_size(), None, None, coverage.as_deref_mut())?;
            let count_u = replication_count_to_u32(&c)?;
            let v = eval_spanned(expr, scope, None, None, coverage.as_deref_mut())?;
            Ok(Value4::replicate(count_u, &v))
        }
        SpannedExprKind::Cast { width, expr } => {
            let width_v =
                eval_spanned(width, scope.for_size(), None, None, coverage.as_deref_mut())?;
            let width_u = width_v
                .to_u32_if_known()
                .ok_or_else(|| Error::Parse("cast width must be known".to_string()))?;
            let v = eval_spanned(expr, scope, Some(width_u), None, coverage.as_deref_mut())?;
            Ok(v.resize(width_u))
        }
        SpannedExprKind::Index { expr, index } => {
            let v = eval_spanned(expr, scope, None, None, coverage.as_deref_mut())?;
            let idx_v = eval_spanned(index, scope, None, None, coverage.as_deref_mut())?;
            match idx_v.to_u32_saturating_if_known() {
                Some(idx_u) => Ok(v.index(idx_u)),
                None => Ok(Value4::new(1, Signedness::Unsigned, vec![LogicBit::X])),
            }
        }
        SpannedExprKind::Slice { expr, msb, lsb } => {
            let v = eval_spanned(expr, scope, None, None, coverage.as_deref_mut())?;
            let msb_v = eval_spanned(msb, scope.for_size(), None, None, coverage.as_deref_mut())?;
            let lsb_v = eval_spanned(lsb, scope.for_size(), None, None, coverage.as_deref_mut())?;
            match slice_bounds(&msb_v, &lsb_v)? {
                Some((msb_u, lsb_u)) => Ok(v.slice(msb_u, lsb_u)),
                None => {
                    let width = expected_width.unwrap_or(1);
                    Ok(Value4::new(
                        width,
                        Signedness::Unsigned,
                        vec![LogicBit::X; width as usize],
                    ))
                }
            }
        }
        SpannedExprKind::IndexedSlice {
            expr,
            base,
            width,
            upward,
        } => {
            let v = eval_spanned(expr, scope, None, None, coverage.as_deref_mut())?;
            let base_v = eval_spanned(base, scope, None, None, coverage.as_deref_mut())?;
            let width_v =
                eval_spanned(width, scope.for_size(), None, None, coverage.as_deref_mut())?;
            let width_u = width_v.to_u32_saturating_if_known().ok_or_else(|| {
                Error::Parse("indexed slice width is unknown (contains x/z)".to_string())
            })?;
            match base_v.to_u32_saturating_if_known() {
                Some(base_u) => Ok(v.indexed_slice(base_u, width_u, *upward)),
                None => Ok(Value4::new(
                    width_u,
                    Signedness::Unsigned,
                    vec![LogicBit::X; width_u as usize],
                )),
            }
        }
        SpannedExprKind::Unary { op, expr } => {
            let child_expected_width = unary_operand_context(*op, expected_width);
            let child_expected_signedness = unary_operand_context(*op, expected_signedness);
            let v = eval_spanned(
                expr,
                scope,
                child_expected_width,
                child_expected_signedness,
                coverage.as_deref_mut(),
            )?;
            Ok(eval_unary_op(*op, v, expected_width, expected_signedness))
        }
        SpannedExprKind::Binary { op, lhs, rhs } => {
            let (lhs_expected_width, rhs_expected_width) =
                binary_operand_expected_widths(*op, expected_width);
            let (lhs_expected_signedness, rhs_expected_signedness) =
                binary_operand_expected_signednesses(*op, expected_signedness);
            let a0 = eval_spanned(
                lhs,
                scope,
                lhs_expected_width,
                lhs_expected_signedness,
                coverage.as_deref_mut(),
            )?;
            if let Some(result) = short_circuit(*op, &a0) {
                return Ok(result);
            }
            let b0 = eval_spanned(
                rhs,
                scope,
                rhs_expected_width,
                rhs_expected_signedness,
                coverage.as_deref_mut(),
            )?;
            let op_expected_width = match op {
                crate::ast::BinaryOp::Add
                | crate::ast::BinaryOp::Sub
                | crate::ast::BinaryOp::Mul
                | crate::ast::BinaryOp::Div
                | crate::ast::BinaryOp::Mod
                | crate::ast::BinaryOp::BitAnd
                | crate::ast::BinaryOp::BitOr
                | crate::ast::BinaryOp::BitXor => {
                    Some(expected_width.unwrap_or(0).max(a0.width.max(b0.width)))
                }
                crate::ast::BinaryOp::Lt
                | crate::ast::BinaryOp::Le
                | crate::ast::BinaryOp::Gt
                | crate::ast::BinaryOp::Ge
                | crate::ast::BinaryOp::Eq
                | crate::ast::BinaryOp::Neq
                | crate::ast::BinaryOp::CaseEq
                | crate::ast::BinaryOp::CaseNeq => Some(a0.width.max(b0.width)),
                crate::ast::BinaryOp::Shl
                | crate::ast::BinaryOp::Shr
                | crate::ast::BinaryOp::Sshr => expected_width,
                crate::ast::BinaryOp::LogicalAnd | crate::ast::BinaryOp::LogicalOr => None,
            };
            let op_lhs_expected_width_rhs_expected_width = match op {
                crate::ast::BinaryOp::Lt
                | crate::ast::BinaryOp::Le
                | crate::ast::BinaryOp::Gt
                | crate::ast::BinaryOp::Ge
                | crate::ast::BinaryOp::Eq
                | crate::ast::BinaryOp::Neq
                | crate::ast::BinaryOp::CaseEq
                | crate::ast::BinaryOp::CaseNeq => (op_expected_width, op_expected_width),
                _ => binary_operand_expected_widths(*op, op_expected_width),
            };
            let op_expected_signedness = match op {
                crate::ast::BinaryOp::Add
                | crate::ast::BinaryOp::Sub
                | crate::ast::BinaryOp::Mul
                | crate::ast::BinaryOp::Div
                | crate::ast::BinaryOp::Mod
                | crate::ast::BinaryOp::BitAnd
                | crate::ast::BinaryOp::BitOr
                | crate::ast::BinaryOp::BitXor => {
                    Some(expected_signedness.unwrap_or_else(|| merged_signedness(&a0, &b0)))
                }
                crate::ast::BinaryOp::Lt
                | crate::ast::BinaryOp::Le
                | crate::ast::BinaryOp::Gt
                | crate::ast::BinaryOp::Ge
                | crate::ast::BinaryOp::Eq
                | crate::ast::BinaryOp::Neq
                | crate::ast::BinaryOp::CaseEq
                | crate::ast::BinaryOp::CaseNeq => Some(merged_signedness(&a0, &b0)),
                crate::ast::BinaryOp::Shl
                | crate::ast::BinaryOp::Shr
                | crate::ast::BinaryOp::Sshr => expected_signedness,
                crate::ast::BinaryOp::LogicalAnd | crate::ast::BinaryOp::LogicalOr => None,
            };
            let op_lhs_expected_signedness_rhs_expected_signedness = match op {
                crate::ast::BinaryOp::Lt
                | crate::ast::BinaryOp::Le
                | crate::ast::BinaryOp::Gt
                | crate::ast::BinaryOp::Ge
                | crate::ast::BinaryOp::Eq
                | crate::ast::BinaryOp::Neq
                | crate::ast::BinaryOp::CaseEq
                | crate::ast::BinaryOp::CaseNeq => (op_expected_signedness, op_expected_signedness),
                _ => binary_operand_expected_signednesses(*op, op_expected_signedness),
            };
            let needs_recontext = op_expected_signedness != expected_signedness
                || op_expected_width != expected_width
                || op_lhs_expected_width_rhs_expected_width
                    != (lhs_expected_width, rhs_expected_width)
                || op_lhs_expected_signedness_rhs_expected_signedness
                    != (lhs_expected_signedness, rhs_expected_signedness);
            let (a, b) = if needs_recontext {
                let a = eval_spanned(
                    lhs,
                    scope,
                    op_lhs_expected_width_rhs_expected_width.0,
                    op_lhs_expected_signedness_rhs_expected_signedness.0,
                    None,
                )?;
                let b = eval_spanned(
                    rhs,
                    scope,
                    op_lhs_expected_width_rhs_expected_width.1,
                    op_lhs_expected_signedness_rhs_expected_signedness.1,
                    None,
                )?;
                (a, b)
            } else {
                (a0, b0)
            };
            Ok(eval_binary_op(
                *op,
                a,
                b,
                op_expected_width,
                op_expected_signedness,
            ))
        }
        SpannedExprKind::Ternary { cond, t, f } => {
            let c = eval_spanned(cond, scope, None, None, coverage.as_deref_mut())?;
            if let Some(ctx) = coverage.as_deref_mut() {
                ctx.cov.record_ternary_decision_with_spans(
                    SpanKey::from(expr.span),
                    SpanKey::from(t.span),
                    SpanKey::from(f.span),
                    c.to_bool4(),
                );
            }
            let (t_scope, f_scope) = scope.ternary_arms(c.to_bool4());
            let tv0 = eval_spanned(
                t,
                t_scope,
                expected_width,
                expected_signedness,
                coverage.as_deref_mut(),
            )?;
            let fv0 = eval_spanned(f, f_scope, expected_width, expected_signedness, coverage)?;
            let ctx = TernaryContext::new(&tv0, &fv0, expected_width, expected_signedness);
            let arm = |scope: EvalScope<'_>, expr: &SpannedExpr, value| {
                let propagate = match &expr.kind {
                    SpannedExprKind::UnbasedUnsized(_) | SpannedExprKind::Ternary { .. } => true,
                    SpannedExprKind::Unary { op, .. } => ctx.propagates_to_unary(*op),
                    SpannedExprKind::Binary { op, .. } => ctx.propagates_to_binary(*op),
                    _ => false,
                };
                ctx.arm(value, propagate, |width, sign| {
                    // A second pass for type propagation must not count
                    // another hit.
                    eval_spanned(expr, scope, Some(width), Some(sign), None)
                })
            };
            Ok(Value4::ternary(
                &c,
                &arm(t_scope, t, tv0)?,
                &arm(f_scope, f, fv0)?,
            ))
        }
    }
}

fn x_value(width: u32, signedness: Signedness) -> Value4 {
    Value4::new(width, signedness, vec![LogicBit::X; width as usize])
}

fn function_return_decl(f: &CompiledFunction) -> crate::compiled_module::DeclInfo {
    crate::compiled_module::DeclInfo {
        width: f.ret_width,
        signedness: f.ret_signedness,
        packed_dims: vec![f.ret_width],
        unpacked_dims: vec![],
    }
}

fn coerce_to_declinfo(v: &Value4, info: &crate::compiled_module::DeclInfo) -> Value4 {
    let resized = v.resize(info.width);
    Value4::new(
        info.width,
        info.signedness,
        resized.bits_lsb_first().to_vec(),
    )
}

fn lhs_expected_write_width(
    lhs: &Lhs,
    info: &crate::compiled_module::DeclInfo,
) -> Result<Option<u32>> {
    match lhs {
        Lhs::Ident(_) => Ok(Some(info.width)),
        Lhs::Index { .. } => {
            let (_offset, width) = packed_index_selection(info, &[0])?;
            Ok(Some(width))
        }
        Lhs::PackedIndex { indices, .. } => {
            let zeros = vec![0; indices.len()];
            let (_offset, width) = packed_index_selection(info, &zeros)?;
            Ok(Some(width))
        }
        Lhs::Slice { .. } => Ok(None),
    }
}

fn apply_lhs_to_env(
    lhs: &Lhs,
    rhs: &Value4,
    env: &mut Env,
    info: &crate::compiled_module::DeclInfo,
) -> Result<()> {
    match lhs {
        Lhs::Ident(base) => {
            env.insert(base.clone(), coerce_to_declinfo(rhs, info));
            Ok(())
        }
        Lhs::Index { base, index } => {
            let index_v = eval_ast(index, env, None)?;
            let Some(index_u) = index_v.to_u32_saturating_if_known() else {
                clobber_lhs_base_to_x(base, info, env);
                return Ok(());
            };
            let Some((offset, width)) = packed_index_selection_if_in_bounds(info, &[index_u])?
            else {
                // Out-of-bounds indexed write is a no-op.
                return Ok(());
            };
            write_partial_lhs(base, info, rhs, offset, width, env);
            Ok(())
        }
        Lhs::PackedIndex { base, indices } => {
            let mut index_values: Vec<u32> = Vec::with_capacity(indices.len());
            for index in indices {
                let index_v = eval_ast(index, env, None)?;
                let Some(index_u) = index_v.to_u32_saturating_if_known() else {
                    clobber_lhs_base_to_x(base, info, env);
                    return Ok(());
                };
                index_values.push(index_u);
            }
            let Some((offset, width)) = packed_index_selection_if_in_bounds(info, &index_values)?
            else {
                // Out-of-bounds indexed write is a no-op.
                return Ok(());
            };
            write_partial_lhs(base, info, rhs, offset, width, env);
            Ok(())
        }
        Lhs::Slice { base, msb, lsb, .. } => {
            let msb_v = eval_ast(msb, env, None)?;
            let lsb_v = eval_ast(lsb, env, None)?;
            let Some((msb_u, lsb_u)) = slice_bounds(&msb_v, &lsb_v)? else {
                clobber_lhs_base_to_x(base, info, env);
                return Ok(());
            };
            if msb_u < lsb_u {
                return Ok(());
            }
            let width = msb_u - lsb_u + 1;
            write_partial_lhs(base, info, rhs, lsb_u, width, env);
            Ok(())
        }
    }
}

fn write_partial_lhs(
    base: &str,
    info: &crate::compiled_module::DeclInfo,
    rhs: &Value4,
    offset: u32,
    width: u32,
    env: &mut Env,
) {
    let current = env
        .get(base)
        .cloned()
        .unwrap_or_else(|| x_value(info.width, info.signedness));
    let mut bits = current.resize(info.width).bits_lsb_first().to_vec();
    let rhs_bits = rhs.resize(width);
    for i in 0..width {
        let dst = offset + i;
        if dst < info.width {
            bits[dst as usize] = rhs_bits.bits_lsb_first()[i as usize];
        }
    }
    env.insert(
        base.to_string(),
        Value4::new(info.width, info.signedness, bits),
    );
}

fn clobber_lhs_base_to_x(base: &str, info: &crate::compiled_module::DeclInfo, env: &mut Env) {
    env.insert(base.to_string(), x_value(info.width, info.signedness));
}

fn static_written_bits(
    lhs: &Lhs,
    info: &crate::compiled_module::DeclInfo,
    consts: &Env,
) -> Result<Vec<u32>> {
    match lhs {
        Lhs::Ident(_) => Ok((0..info.width).collect()),
        Lhs::Index { index, .. } => {
            let Some(index_u) = eval_static_u32(index, consts)? else {
                return Err(Error::Parse(
                    "index expression is not statically known".to_string(),
                ));
            };
            let Some((offset, width)) = packed_index_selection_if_in_bounds(info, &[index_u])?
            else {
                return Ok(Vec::new());
            };
            Ok((0..width)
                .map(|i| offset + i)
                .filter(|bit| *bit < info.width)
                .collect())
        }
        Lhs::PackedIndex { indices, .. } => {
            let mut values: Vec<u32> = Vec::with_capacity(indices.len());
            for index in indices {
                let Some(index_u) = eval_static_u32(index, consts)? else {
                    return Err(Error::Parse(
                        "packed index expression is not statically known".to_string(),
                    ));
                };
                values.push(index_u);
            }
            let Some((offset, width)) = packed_index_selection_if_in_bounds(info, &values)? else {
                return Ok(Vec::new());
            };
            Ok((0..width)
                .map(|i| offset + i)
                .filter(|bit| *bit < info.width)
                .collect())
        }
        Lhs::Slice { msb, lsb, .. } => {
            let msb_v = eval_ast(msb, consts, None)?;
            let lsb_v = eval_ast(lsb, consts, None)?;
            let Some((msb_u, lsb_u)) = slice_bounds(&msb_v, &lsb_v)? else {
                return Err(Error::Parse(
                    "slice bounds are not statically known".to_string(),
                ));
            };
            if msb_u < lsb_u {
                return Ok(Vec::new());
            }
            Ok((lsb_u..=msb_u)
                .take_while(|bit| *bit < info.width)
                .collect())
        }
    }
}

fn eval_static_u32(expr: &Expr, consts: &Env) -> Result<Option<u32>> {
    match eval_ast(expr, consts, None) {
        Ok(value) => Ok(value.to_u32_saturating_if_known()),
        Err(_) => Ok(None),
    }
}

/// Allocate storage only for this activation. All other reads borrow the
/// module.
fn init_function_env<T>(
    f: &CompiledFunction,
    args: &[T],
    mut eval: impl FnMut(&T, u32) -> Result<Value4>,
) -> Result<Env> {
    let mut env = Env::new();
    for (formal, actual) in f.args.iter().zip(args) {
        let value = eval(actual, formal.width)?;
        env.insert(
            formal.name.clone(),
            value
                .into_width(formal.width)
                .into_signedness(formal.signedness),
        );
    }
    for (name, info) in &f.locals {
        env.insert(name.clone(), x_value(info.width, info.signedness));
    }
    env.insert(f.name.clone(), x_value(f.ret_width, f.ret_signedness));
    Ok(env)
}

fn function_target_decl(
    f: &CompiledFunction,
    lhs: &str,
) -> Option<crate::compiled_module::DeclInfo> {
    if lhs == f.name {
        return Some(function_return_decl(f));
    }
    if let Some(info) = f.locals.get(lhs) {
        return Some(info.clone());
    }
    f.args
        .iter()
        .find(|a| a.name == lhs)
        .map(|a| crate::compiled_module::DeclInfo {
            width: a.width,
            signedness: a.signedness,
            packed_dims: vec![a.width],
            unpacked_dims: vec![],
        })
}

fn exec_function_procedure(
    f: &CompiledFunction,
    env: &mut Env,
    assigns: &[crate::combo_compile::FunctionAssign],
    scope: EvalScope<'_>,
    mut coverage: Option<&mut FunctionCoverage<'_>>,
) -> Result<Value4> {
    for a in assigns {
        let info = function_target_decl(f, &a.lhs).ok_or_else(|| {
            Error::Parse(format!(
                "unknown function-local assignment target `{}` in `{}`",
                a.lhs, f.name
            ))
        })?;
        let rhs_v =
            scope
                .with_locals(env)
                .eval(&a.expr, Some(info.width), coverage.as_deref_mut())?;
        env.insert(a.lhs.clone(), coerce_to_declinfo(&rhs_v, &info));
    }
    let ret = env
        .get(&f.name)
        .cloned()
        .unwrap_or_else(|| x_value(f.ret_width, f.ret_signedness));
    Ok(coerce_to_declinfo(&ret, &function_return_decl(f)))
}

/// Collects free module signals across all helpers reachable from a call.
fn collect_function_reads(
    root: &str,
    functions: &BTreeMap<String, CompiledFunction>,
    cache: &BTreeMap<String, BTreeSet<String>>,
) -> Result<BTreeSet<String>> {
    let mut result = BTreeSet::new();
    let mut pending = vec![root.to_owned()];
    let mut visited = BTreeSet::new();
    while let Some(name) = pending.pop() {
        // Recursive helpers share dependencies. Visit each body once and cache
        // only the complete set for the root after traversal.
        if !visited.insert(name.clone()) {
            continue;
        }
        if let Some(reads) = cache.get(&name) {
            result.extend(reads.iter().cloned());
            continue;
        }
        let func = functions
            .get(&name)
            .ok_or_else(|| Error::Parse(format!("unknown function `{name}`")))?;
        let mut reads = BTreeSet::new();
        let mut calls = BTreeSet::new();
        match &func.body {
            CompiledFunctionBody::Expr { expr, .. } => expr.collect_refs(&mut reads, &mut calls),
            CompiledFunctionBody::Casez { selector, arms } => {
                selector.collect_refs(&mut reads, &mut calls);
                for arm in arms {
                    arm.value.collect_refs(&mut reads, &mut calls);
                }
            }
            CompiledFunctionBody::Procedure { assigns } => {
                for assign in assigns {
                    assign.expr.collect_refs(&mut reads, &mut calls);
                }
            }
        }
        reads.remove(&name);
        for arg in &func.args {
            reads.remove(&arg.name);
        }
        for local in func.locals.keys() {
            reads.remove(local);
        }
        result.extend(reads);
        pending.extend(calls);
    }
    Ok(result)
}

/// A helper sees its own locals and the enclosing module. Nested calls
/// replace the local frame, so a caller cannot shadow a callee's free names.
#[derive(Clone, Copy)]
pub(crate) struct EvalScope<'a> {
    globals: &'a Env,
    locals: Option<&'a Env>,
    functions: Option<&'a BTreeMap<String, CompiledFunction>>,
    pub(crate) sizing_only: bool,
}

impl<'a> EvalScope<'a> {
    pub(crate) fn standalone(globals: &'a Env) -> Self {
        Self {
            globals,
            locals: None,
            functions: None,
            sizing_only: false,
        }
    }

    pub(crate) fn module(
        globals: &'a Env,
        functions: &'a BTreeMap<String, CompiledFunction>,
    ) -> Self {
        Self {
            globals,
            locals: None,
            functions: Some(functions),
            sizing_only: false,
        }
    }

    fn with_locals(self, locals: &'a Env) -> Self {
        Self {
            locals: Some(locals),
            ..self
        }
    }

    /// Both ternary arms contribute to the type. Only a selected arm
    /// executes calls. An X/Z selector needs values from both arms.
    pub(crate) fn ternary_arms(self, cond: LogicBit) -> (Self, Self) {
        let arm = |inactive| Self {
            sizing_only: self.sizing_only || inactive,
            ..self
        };
        (arm(cond == LogicBit::Zero), arm(cond == LogicBit::One))
    }

    /// Widths, repetition counts and slice bounds require a constant value
    /// even when determining the type of an unselected branch.
    pub(crate) fn for_size(self) -> Self {
        Self {
            sizing_only: false,
            ..self
        }
    }

    pub(crate) fn get(self, name: &str) -> Option<&'a Value4> {
        self.locals
            .and_then(|env| env.get(name))
            .or_else(|| self.globals.get(name))
    }

    pub(crate) fn eval(
        self,
        expr: &Expr,
        width: Option<u32>,
        coverage: Option<&mut FunctionCoverage<'_>>,
    ) -> Result<Value4> {
        eval_ast_inner(expr, self, width, None, coverage)
    }

    /// Resolve before evaluating actual arguments so each gets the formal
    /// width.
    fn resolve(self, name: &str, arity: usize) -> Result<&'a CompiledFunction> {
        let Some(functions) = self.functions else {
            return Err(Error::Parse(format!(
                "function call `{name}` not supported in this context"
            )));
        };
        let f = functions
            .get(name)
            .ok_or_else(|| Error::Parse(format!("unknown function `{name}`")))?;
        if arity != f.args.len() {
            return Err(Error::Parse(format!(
                "function `{name}` arg count mismatch: got {arity} want {}",
                f.args.len()
            )));
        }
        Ok(f)
    }

    /// Bind actuals in the caller's scope. Assignment context must reach
    /// each expression before a carry or an unbased literal loses bits.
    pub(crate) fn call<T>(
        self,
        name: &str,
        args: &[T],
        mut coverage: Option<&mut FunctionCoverage<'_>>,
        eval_arg: impl Fn(&T, u32, Option<&mut FunctionCoverage<'_>>) -> Result<Value4>,
    ) -> Result<Value4> {
        let f = self.resolve(name, args.len())?;
        if self.sizing_only {
            return Ok(x_value(f.ret_width, f.ret_signedness));
        }
        let locals = init_function_env(f, args, |arg, width| {
            eval_arg(arg, width, coverage.as_deref_mut())
        })?;
        self.eval_body(f, locals, coverage)
    }

    /// Attribute body and arm hits to the callee even for an unspanned caller.
    fn eval_body(
        self,
        f: &CompiledFunction,
        mut locals: Env,
        mut coverage: Option<&mut FunctionCoverage<'_>>,
    ) -> Result<Value4> {
        let scope = self.with_locals(&locals);
        if let Some(ctx) = coverage.as_deref_mut() {
            *ctx.cov.function_calls.entry(f.name.clone()).or_default() += 1;
            if let Some(meta) = ctx.fn_meta.get(&f.name) {
                // Leave unselected case arms unhit.
                for &span in meta.scaffold_spans.iter().chain(&meta.assign_expr_span) {
                    ctx.cov.bump_span(span);
                    ctx.cov.hit_span(ctx.src, span);
                }
            }
        }
        let value = match &f.body {
            CompiledFunctionBody::Expr { expr, expr_spanned } => {
                // A return assignment supplies width only (IEEE 1800-2023
                // §11.8.3).
                if let (Some(spanned), Some(ctx)) = (expr_spanned, coverage.as_deref_mut()) {
                    eval_spanned(spanned, scope, Some(f.ret_width), None, Some(ctx))?
                } else {
                    scope.eval(expr, Some(f.ret_width), coverage)?
                }
            }
            CompiledFunctionBody::Casez { selector, arms } => {
                let sel = scope
                    .eval(selector, None, coverage.as_deref_mut())?
                    .to_bit_string_msb_first();
                let selected = arms
                    .iter()
                    .position(|arm| arm.pat.as_ref().is_some_and(|pat| casez_matches(&sel, pat)))
                    .or_else(|| arms.iter().position(|arm| arm.pat.is_none()));
                let Some(i) = selected else {
                    return Ok(x_value(f.ret_width, f.ret_signedness));
                };
                if let Some(ctx) = coverage.as_deref_mut()
                    && let Some(arm) = ctx.fn_meta.get(&f.name).and_then(|meta| meta.arms.get(i))
                {
                    ctx.cov.bump_selected_arm(arm.arm_span);
                    ctx.cov.bump_span(arm.value_span);
                    ctx.cov.hit_span(ctx.src, arm.value_span);
                    ctx.cov.hit_span(ctx.src, arm.arm_span);
                }
                scope.eval(&arms[i].value, Some(f.ret_width), coverage)?
            }
            CompiledFunctionBody::Procedure { assigns } => {
                return exec_function_procedure(f, &mut locals, assigns, self, coverage);
            }
        };
        Ok(value
            .into_width(f.ret_width)
            .into_signedness(f.ret_signedness))
    }
}

fn casez_matches(sel_bits_msb: &str, pat: &CasezPattern) -> bool {
    // Align widths by truncating/left-padding sel with Xs (conservative).
    let mut sel: String = sel_bits_msb.to_string();
    if sel.len() > pat.width as usize {
        sel = sel[sel.len() - pat.width as usize..].to_string();
    } else if sel.len() < pat.width as usize {
        let mut pad = "x".repeat(pat.width as usize - sel.len());
        pad.push_str(&sel);
        sel = pad;
    }
    let bits = pat.bits_msb.as_str();
    if bits.len() != pat.width as usize {
        // Accept shorter patterns by left-padding with zeros (generator
        // shouldn't do this).
        if bits.len() > pat.width as usize {
            return false;
        }
        let mut pad = "0".repeat(pat.width as usize - bits.len());
        pad.push_str(bits);
        return casez_matches(
            &sel,
            &CasezPattern {
                width: pat.width,
                bits_msb: pad,
            },
        );
    }

    for (sb, pb) in sel.chars().zip(bits.chars()) {
        // `casez` treats z/? bits in either selector or pattern as wildcards.
        if matches!(sb, '?' | 'z' | 'Z') || matches!(pb, '?' | 'z' | 'Z') {
            continue;
        }
        match pb {
            '0' => {
                if sb != '0' {
                    return false;
                }
            }
            '1' => {
                if sb != '1' {
                    return false;
                }
            }
            'x' | 'X' => {
                if !matches!(sb, 'x' | 'X') {
                    return false;
                }
            }
            other => {
                // Unknown pattern char => no match.
                let _ = other;
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile_combo_module;

    #[test]
    fn helper_frame_borrows_unrelated_module_values() {
        let module = compile_combo_module(
            r#"module m(input logic g, output logic y);
  function automatic logic read_g(input logic v);
    begin
      read_g = v ^ g;
    end
  endfunction
  assign y = read_g(g);
endmodule"#,
        )
        .unwrap();
        let mut globals = Env::new();
        globals.insert("g", x_value(1, Signedness::Unsigned));
        for i in 0..128 {
            globals.insert(format!("lane{i}.q"), x_value(32, Signedness::Unsigned));
        }

        let scope = EvalScope::module(&globals, &module.functions);
        let f = scope.resolve("read_g", 1).unwrap();
        let locals = init_function_env(f, &[()], |_, width| {
            Ok(x_value(width, Signedness::Unsigned))
        })
        .unwrap();
        let frame = scope.with_locals(&locals);
        assert_eq!(
            locals
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>(),
            ["read_g", "v"]
        );
        for (name, value) in globals.iter() {
            assert!(std::ptr::eq(frame.get(name).unwrap(), value));
        }
    }
}
