// SPDX-License-Identifier: Apache-2.0
//! Schedule pure invokes and commit a clock only after all their reads finish.
mod canonical;
mod emit;
mod expr;
mod invoke_batches;

use super::queue::{Queue, QueueCode};
use crate::{
    CompiledFunctionMetadata, CompilerError, ExecutionContext, PirFunctionCompiler,
    RawExecutionContext,
};
use cranelift_jit::JITModule;
use invoke_batches::plan_invoke_batches;
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::ops::Range;
use xlsynth_pir::block_eval::PreparedBlock;
use xlsynth_pir::ir::{Block, Fn, NodePayload as P, NodeRef, Package, Type};
use xlsynth_pir::ir_utils::{compute_users, operands};

/// Expressions for one word of wiring between invoked functions.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Expr {
    Constant(u64),
    Word(usize),
    Shl(Box<Expr>, usize),
    Shr(Box<Expr>, usize),
    And(Box<Expr>, u64),
    Or(Box<Expr>, Box<Expr>),
    Neg(Box<Expr>),
    ShiftRight(Box<Expr>, Box<Expr>),
    Select(Box<Expr>, Box<Expr>, Box<Expr>),
    Memory(usize, usize, Box<Expr>),
}

/// Captures all data needed for one pure call; dirty sets contain only relevant
/// bits.
struct Call {
    callee: usize,
    queue: Option<usize>,
    guard: Option<Expr>,
    args: [Vec<Expr>; 2],
    target: usize,
    words: usize,
    next: bool,
    dirty: Option<Vec<(usize, u64)>>,
}
/// One call, pre-edge result or synchronous memory update.
enum Op {
    Call(Call),
    Store(usize, Expr),
    Write {
        base: usize,
        len: usize,
        reset: Expr,
        enable: Expr,
        index: Expr,
        data: Vec<Expr>,
    },
}

/// Immutable layout of the persistent buffers of one simulation.
#[derive(Default)]
struct Layout {
    mirrors: Vec<usize>,
    inputs: Vec<Range<usize>>,
    regs: Vec<(bool, Range<usize>)>,
    outputs: Vec<Range<usize>>,
    s: usize,
    n: usize,
    mem: usize,
    tmp: usize,
    scratch: usize,
}
fn allocate(count: &mut usize, words: usize) -> Option<Range<usize>> {
    let start = *count;
    *count = start.checked_add(words)?;
    (*count < i32::MAX as usize / 8).then_some(start..*count)
}
fn bits(t: &Type) -> Option<usize> {
    if let Type::Bits(w) = t
        && *w > 0
    {
        Some(*w)
    } else {
        None
    }
}
fn layout(plan: &PreparedBlock, block: &Block) -> Option<Layout> {
    let mut l = Layout::default();
    for p in plan.inputs() {
        l.inputs
            .push(allocate(&mut l.s, bits(&p.ty)?.div_ceil(64))?);
    }
    if plan.registers().len() != block.registers.len() {
        return None;
    }
    for (field, r) in plan.registers().iter().zip(&block.registers) {
        if field.ty != r.ty || r.reset_value.is_some() {
            return None;
        }
        if let Type::Array(a) = &r.ty {
            let len = bits(&a.element_type)?
                .div_ceil(64)
                .checked_mul(a.element_count)?;
            l.regs.push((true, allocate(&mut l.mem, len)?));
        } else {
            l.regs
                .push((false, allocate(&mut l.s, bits(&r.ty)?.div_ceil(64))?));
        }
    }
    l.n = l.s;
    for p in plan.outputs() {
        l.outputs
            .push(allocate(&mut l.n, bits(&p.ty)?.div_ceil(64))?);
    }
    l.s = l.n;
    Some(l)
}

type Chunk = unsafe extern "C" fn(*const Env);
/// Borrowed by generated chunks for one tick only.
#[repr(C)]
struct Env {
    s: *mut u64,
    n: *mut u64,
    p: *const u64,
    mem: *mut u64,
    tmp: *mut u64,
    scratch: *mut u64,
    ctx: *mut RawExecutionContext,
    queues: *const *mut c_void,
    first: usize,
}

/// Native schedules and kernels shared by independently clocked instances.
pub(super) struct Schedule {
    layout: Layout,
    module: Option<JITModule>,
    chunks: Vec<Chunk>,
    _checks: Vec<emit::Check>,
    queues: Vec<QueueCode>,
    _callees: Vec<PirFunctionCompiler>,
    meta: CompiledFunctionMetadata,
}

impl Drop for Schedule {
    fn drop(&mut self) {
        // Instances borrow this owner and cannot retain pointers past its
        // lifetime.
        if let Some(m) = self.module.take() {
            unsafe { m.free_memory() }
        }
    }
}

/// All writable state, cache information and scratch are private to this
/// instance.
pub(super) struct Machine<'a> {
    code: &'a Schedule,
    s: Vec<u64>,
    n: Vec<u64>,

    mem: Vec<u64>,
    queues: Vec<Queue<'a>>,
    handles: Vec<*mut c_void>,
    tmp: Vec<u64>,
    scratch: Vec<u64>,
    first: bool,
    ctx: ExecutionContext<'a>,
}

impl Schedule {
    pub(super) fn instance(&self) -> Machine<'_> {
        let l = &self.layout;
        Machine {
            code: self,
            s: vec![0; l.s],
            n: vec![0; l.s],

            mem: vec![0; l.mem],
            queues: self.queues.iter().map(QueueCode::instance).collect(),
            handles: Vec::with_capacity(self.queues.len()),
            tmp: vec![0; l.tmp],
            scratch: vec![0; l.scratch],
            first: true,
            ctx: ExecutionContext::new(&self.meta),
        }
    }
}

impl Machine<'_> {
    pub(super) fn input(&mut self, i: usize) -> &mut [u64] {
        &mut self.s[self.code.layout.inputs[i].clone()]
    }
    pub(super) fn output(&self, i: usize) -> &[u64] {
        &self.s[self.code.layout.outputs[i].clone()]
    }
    pub(super) fn register(&self, i: usize) -> &[u64] {
        let (mem, range) = &self.code.layout.regs[i];
        if *mem {
            &self.mem[range.clone()]
        } else {
            &self.s[range.clone()]
        }
    }
    pub(super) fn register_mut(&mut self, i: usize) -> &mut [u64] {
        let (mem, range) = &self.code.layout.regs[i];
        if *mem {
            &mut self.mem[range.clone()]
        } else {
            &mut self.s[range.clone()]
        }
    }
    pub(super) fn invalidate(&mut self) {
        self.first = true
    }
    pub(super) fn tick(&mut self) {
        let code = self.code;
        self.handles.clear();
        for q in &mut self.queues {
            self.handles.push(std::ptr::from_mut(q).cast());
        }
        let mut ctx = self.ctx.raw_context();
        // Preserve register words that are also needed after another group
        // overwrites their previous values. Mirrored slots track the current
        // and previous inputs.
        let mirrors = &code.layout.mirrors;
        let base = self.s.len() - mirrors.len();
        for (idx, &w) in mirrors.iter().enumerate() {
            self.s[base + idx] = self.s[w];
        }
        let next = self.n.as_mut_ptr();
        let env = Env {
            s: self.s.as_mut_ptr(),
            n: next,
            p: next,
            mem: self.mem.as_mut_ptr(),
            tmp: self.tmp.as_mut_ptr(),
            scratch: self.scratch.as_mut_ptr(),
            ctx: &mut ctx,
            queues: self.handles.as_ptr(),
            first: self.first as usize,
        };
        // All offsets were allocated when compiling, and buffers never resize.
        // Deferred destinations in n stay valid and untouched until finish().
        for chunk in &code.chunks {
            unsafe { chunk(&env) }
        }
        for q in &mut self.queues {
            q.finish();
        }
        std::mem::swap(&mut self.s, &mut self.n);
        let comb = code.layout.n..base;
        self.s[comb.clone()].copy_from_slice(&self.n[comb]);
        self.first = false;
    }
}

/// Derive the bits that a callee reads directly, falling back to all bits.
fn read_masks(f: &Fn) -> [Vec<u64>; 2] {
    let mut masks = [0, 1].map(|i| vec![0; bits(&f.get_node(f.params[i]).ty).unwrap() / 64]);
    for (idx, mask) in masks.iter_mut().enumerate() {
        let p = f.params[idx];
        if Some(p) == f.ret_node_ref {
            mask.fill(!0);
        }
        for node in &f.nodes {
            if let P::BitSlice { arg, start, width } = node.payload {
                if arg == p {
                    for i in start..start + width {
                        mask[i / 64] |= 1 << (i % 64)
                    }
                }
            } else if operands(&node.payload).contains(&p) {
                mask.fill(!0);
                break;
            }
        }
    }
    masks
}
fn dependencies(e: &Expr, bits: u64, dep: &mut BTreeMap<usize, u64>) -> Option<()> {
    if bits == 0 {
        return Some(());
    }
    match e {
        Expr::Constant(_) => (),
        Expr::Word(w) => *dep.entry(*w).or_default() |= bits,
        Expr::And(v, m) => dependencies(v, bits & m, dep)?,
        Expr::Shl(v, s) => dependencies(v, bits >> s, dep)?,
        Expr::Shr(v, s) => dependencies(v, bits << s, dep)?,
        Expr::Neg(v) => dependencies(v, !0, dep)?,
        Expr::Or(x, y) => {
            dependencies(x, bits, dep)?;
            dependencies(y, bits, dep)?;
        }
        Expr::ShiftRight(x, y) => {
            dependencies(x, !0, dep)?;
            dependencies(y, !0, dep)?;
        }
        Expr::Select(p, x, y) => {
            dependencies(p, !0, dep)?;
            dependencies(x, bits, dep)?;
            dependencies(y, bits, dep)?;
        }
        Expr::Memory(..) => return None,
    }
    Some(())
}
fn dirty(args: &[Vec<Expr>; 2], masks: &[Vec<u64>; 2]) -> Option<Vec<(usize, u64)>> {
    let mut deps = BTreeMap::new();
    for (arg, mask) in args.iter().zip(masks) {
        for (e, m) in arg.iter().zip(mask) {
            dependencies(e, *m, &mut deps)?;
        }
    }
    Some(deps.into_iter().collect())
}

fn mux(block: &Block, n: NodeRef) -> Option<(NodeRef, NodeRef, NodeRef)> {
    let P::Sel {
        selector,
        cases,
        default: None,
    } = &block.get_node(n).payload
    else {
        return None;
    };
    let &[lo, hi] = cases.as_slice() else {
        return None;
    };
    (bits(&block.get_node(*selector).ty) == Some(1)).then_some((*selector, lo, hi))
}

/// A synchronous memory resets to zero, holds, or updates one element.
/// Delay the in-place write until every read has sampled the old array.
fn memory_write(
    block: &Block,
    data: NodeRef,
    read: NodeRef,
    slot: Range<usize>,
    slots: &[Option<usize>],
) -> Option<Op> {
    let Type::Array(a) = &block.get_node(read).ty else {
        return None;
    };
    let (rst, normal, zero) = mux(block, data)?;
    let P::Literal(v) = &block.get_node(zero).payload else {
        return None;
    };
    if !v
        .as_elements()
        .ok()?
        .iter()
        .all(|w| w.bits_equals_u64_value(0))
    {
        return None;
    }
    let (wen, hold, update) = mux(block, normal)?;
    let P::ArrayUpdate {
        array,
        value,
        indices,
        ..
    } = &block.get_node(update).payload
    else {
        return None;
    };
    let &[addr] = indices.as_slice() else {
        return None;
    };
    if hold != read
        || *array != read
        || !a.element_count.is_power_of_two()
        || bits(&block.get_node(addr).ty)? != a.element_count.trailing_zeros() as usize
    {
        return None;
    }
    let reset = expr::words(block, rst, slots)?.pop()?;
    let enable = expr::words(block, wen, slots)?.pop()?;
    let index = expr::words(block, addr, slots)?.pop()?;
    let data = expr::words(block, *value, slots)?;
    // Write predicates, addresses and values may use sampled registers but
    // cannot depend directly on arrays that could have been overwritten.
    for e in data.iter().chain([&reset, &enable, &index]) {
        dependencies(e, !0, &mut BTreeMap::new())?;
    }
    Some(Op::Write {
        base: slot.start,
        len: slot.len(),
        reset,
        enable,
        index,
        data,
    })
}

/// Index the block's executable functions only after proving them pure.
fn pure_leaf(f: &Fn) -> bool {
    let bus = |t: &Type| bits(t).is_some_and(|w| w % 64 == 0 && w < 1 << 24);
    f.params.len() == 2
        && f.ffi_proto().is_none()
        && bus(&f.ret_ty)
        && f.params.iter().all(|p| bus(&f.get_node(*p).ty))
        && f.nodes.iter().all(invoke_batches::bit_node)
}

/// A compiled function and the input bits it may observe.
struct Kernel<'a> {
    id: usize,
    function: &'a Fn,
    masks: [Vec<u64>; 2],
}

/// Bind plans to the destinations discovered on the unexpanded graph.
fn lower(
    block: &Block,
    plan: &PreparedBlock,
    l: &mut Layout,
    kernels: &HashMap<String, Kernel<'_>>,
    batched: &HashMap<NodeRef, (usize, invoke_batches::BatchCall)>,
) -> Option<Vec<Op>> {
    let regs = block.register_accesses();
    let users = compute_users(block);
    let mut writes = BTreeMap::new();
    let mut direct = HashMap::new();
    let mut slots = vec![None; block.nodes.len()];
    let inputs: HashMap<_, _> = plan
        .inputs()
        .iter()
        .enumerate()
        .map(|(i, f)| (&f.name, i))
        .collect();
    let outputs: HashMap<_, _> = plan
        .outputs()
        .iter()
        .enumerate()
        .map(|(i, f)| (&f.name, i))
        .collect();
    let mut reg_names = HashMap::new();
    for (i, r) in block.registers.iter().enumerate() {
        reg_names.insert(r.name.as_str(), i);
        let read = regs.read(&r.name).ok()?;
        slots[read.index] = Some(l.regs[i].1.start);
        let write = regs.unique_write(&r.name).ok()?;
        let P::RegisterWrite {
            arg,
            load_enable: None,
            reset: None,
            ..
        } = block.get_node(write).payload
        else {
            return None;
        };
        writes.insert(i, (arg, read));
        if !l.regs[i].0
            && matches!(block.get_node(arg).payload, P::Invoke { .. })
            && users.get(&arg)?.len() == 1
        {
            direct.insert(arg, i);
        }
    }
    for (call, (_, info)) in batched {
        direct.insert(*call, *reg_names.get(info.register.as_str())?);
    }
    let mut ops = Vec::new();
    let mut late = Vec::new();
    for (index, node) in block.nodes.iter().enumerate() {
        match &node.payload {
            P::InputPort { name, .. } => slots[index] = Some(l.inputs[*inputs.get(name)?].start),
            P::Invoke { to_apply, operands } => {
                let kernel = &kernels[to_apply];
                let args = [
                    expr::words(block, operands[0], &slots)?,
                    expr::words(block, operands[1], &slots)?,
                ];
                l.tmp = l.tmp.max(2 + args[0].len() + args[1].len());
                let words = bits(&node.ty)? / 64;
                let n = NodeRef { index };
                let next = direct.contains_key(&n);
                let target = if let Some(&i) = direct.get(&n) {
                    writes.remove(&i)?;
                    l.regs[i].1.start
                } else {
                    let start = allocate(&mut l.s, words)?.start;
                    slots[index] = Some(start);
                    start
                };
                let mut guard = None;
                let queue = if let Some((id, info)) = batched.get(&n) {
                    if let Some(g) = info.guard {
                        let pred = expr::words(block, g.selector, &slots)?.pop()?;
                        guard = Some(if g.active_high {
                            pred
                        } else {
                            Expr::Select(
                                Box::new(pred),
                                Box::new(Expr::Constant(0)),
                                Box::new(Expr::Constant(1)),
                            )
                        });
                    }
                    Some(*id)
                } else {
                    None
                };
                let dirty = if queue.is_some() {
                    None
                } else {
                    dirty(&args, &kernel.masks)
                };
                let op = Op::Call(Call {
                    callee: kernel.id,
                    queue,
                    guard,
                    args,
                    target,
                    words,
                    next,
                    dirty,
                });
                if next { late.push(op) } else { ops.push(op) }
            }
            P::Nil
            | P::RegisterRead { .. }
            | P::RegisterWrite { .. }
            | P::OutputPort { .. }
            | P::Literal(_)
            | P::BitSlice { .. }
            | P::Nary(..)
            | P::SignExt { .. }
            | P::ZeroExt { .. }
            | P::Unop(..)
            | P::Binop(..)
            | P::Sel { .. }
            | P::ArrayUpdate {
                assumed_in_bounds: false,
                ..
            }
            | P::ArrayIndex {
                assumed_in_bounds: false,
                ..
            } => {
                // Wiring and writes are projected from each destination.
            }
            _ => return None,
        }
    }
    let mut overwritten = vec![false; l.s];
    let mut mirrors = BTreeMap::new();
    for op in &mut late {
        let Op::Call(c) = op else { unreachable!() };
        let dst = c.target..c.target + c.words;
        if let Some(d) = &mut c.dirty {
            // The skipped result must already equal the current state.
            d.extend(dst.clone().map(|w| (w, u64::MAX)));
            for (w, _) in d.iter_mut() {
                if overwritten[*w] {
                    if !mirrors.contains_key(w) {
                        mirrors.insert(*w, allocate(&mut l.s, 1)?.start);
                        l.mirrors.push(*w);
                    }
                    *w = mirrors[w];
                }
            }
        }
        overwritten[dst].fill(true);
    }
    ops.extend(late);
    let mut arrays = Vec::new();
    for (i, (arg, read)) in writes {
        let (array, slot) = &l.regs[i];
        if *array {
            arrays.push(memory_write(block, arg, read, slot.clone(), &slots)?);
        } else {
            for (w, v) in expr::words(block, arg, &slots)?.into_iter().enumerate() {
                ops.push(Op::Store(slot.start + w, v));
            }
        }
    }
    for node in &block.nodes {
        if let P::OutputPort { name, arg, .. } = &node.payload {
            let target = l.outputs[*outputs.get(name)?].start;
            for (w, v) in expr::words(block, *arg, &slots)?.into_iter().enumerate() {
                ops.push(Op::Store(target + w, v));
            }
        }
    }
    ops.extend(arrays);
    Some(ops)
}

impl Schedule {
    /// Conservatively accept flat, event-free blocks with independent invokes.
    pub(super) fn compile(
        pkg: &Package,
        top: &str,
        plan: &PreparedBlock,
    ) -> Result<Option<Self>, CompilerError> {
        let block = pkg.get_block(top).unwrap();
        if !cfg!(all(target_pointer_width = "64", target_endian = "little"))
            || !block.instantiations.is_empty()
            || block.reset.as_ref().is_some_and(|r| r.asynchronous)
            || !block
                .nodes
                .iter()
                .any(|n| matches!(n.payload, P::Invoke { .. }))
            || block
                .nodes
                .iter()
                .enumerate()
                .any(|(i, n)| operands(&n.payload).iter().any(|r| r.index >= i))
            || !block.inout_nets.is_empty()
        {
            return Ok(None);
        }
        let pkg = &canonical::package(pkg, top);
        let block = pkg.get_block(top).unwrap();
        let groups = plan_invoke_batches(pkg, block);
        if groups.is_empty() {
            return Ok(None);
        }
        let Some(mut layout) = layout(plan, block) else {
            return Ok(None);
        };
        let mut kernels = HashMap::new();
        let mut callees = Vec::new();
        for node in &block.nodes {
            if let P::Invoke { to_apply, .. } = &node.payload
                && !kernels.contains_key(to_apply)
            {
                let f = pkg.get_fn(to_apply).unwrap();
                if !pure_leaf(f) {
                    return Ok(None);
                }
                let Ok(compiler) = PirFunctionCompiler::compile_scheduled_leaf(f) else {
                    return Ok(None);
                };
                if compiler.scratch_alignment() > 8 || !compiler.metadata().event_sites.is_empty() {
                    return Ok(None);
                }
                layout.scratch = layout
                    .scratch
                    .max(compiler.scratch_byte_count().div_ceil(8));
                kernels.insert(
                    to_apply.clone(),
                    Kernel {
                        id: callees.len(),
                        function: f,
                        masks: read_masks(f),
                    },
                );
                callees.push(compiler);
            }
        }
        let mut queues = Vec::new();
        let mut batched = HashMap::new();
        for group in groups {
            let kernel = &kernels[&group.callee];
            let callee = &callees[kernel.id];
            if let Some(queue) = QueueCode::compile(
                kernel.function,
                callee.entrypoint,
                callee.scratch_byte_count(),
                group.calls.len(),
            ) {
                for call in group.calls {
                    batched.insert(call.invoke, (queues.len(), call));
                }
                queues.push(queue);
            }
        }
        if queues.is_empty() {
            return Ok(None);
        }
        let Some(ops) = lower(block, plan, &mut layout, &kernels, &batched) else {
            return Ok(None);
        };
        let mut checks = Vec::new();
        let (module, chunks) = emit::compile(&ops, &callees, &queues, &mut checks)?;
        Ok(Some(Self {
            layout,
            module: Some(module),
            chunks,
            _checks: checks,
            queues,
            _callees: callees,
            meta: CompiledFunctionMetadata {
                event_sites: Vec::new(),
            },
        }))
    }
}
