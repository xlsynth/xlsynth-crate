// SPDX-License-Identifier: Apache-2.0
//! Native data movement and call scheduling for a clock edge.

use super::*;
use cranelift_codegen::ir::{
    AbiParam, InstBuilder, MemFlags, SigRef, Value, condcodes::IntCC, types,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module, default_libcall_names};
use std::collections::BTreeMap;
use std::mem::offset_of;

/// Sparse read masks shared by all simulations of this schedule.
pub(super) struct Reads {
    runs: Vec<usize>,
    words: Vec<(usize, u64)>,
}
pub(super) type Check = Box<Reads>;

/// CLIF values and signatures used while emitting one schedule chunk.
struct Emit<'a, 'b> {
    indexed: BTreeMap<usize, Value>,
    target: Option<Value>,
    guarded: bool,
    checks: &'a mut Vec<Check>,
    b: &'a mut FunctionBuilder<'b>,
    s: Value,
    n: Value,
    p: Value,
    mem: Value,
    tmp: Value,
    scratch: Value,
    ctx: Value,
    queues: Value,
    first: Value,
    scalar: SigRef,
    submit: SigRef,
    reset: SigRef,
}

fn offset(word: usize) -> i32 {
    i32::try_from(word * 8).expect("schedule offsets fit in i32")
}
unsafe extern "C" fn clear(words: *mut u64, count: usize) {
    // SAFETY: The schedule uses fixed windows inside the allocated RAM.
    unsafe { std::ptr::write_bytes(words, 0, count) }
}

/// Iterate over large dirty sets in one shared routine, limiting code size.
unsafe extern "C" fn changed(s: *const u64, p: *const u64, items: *const Reads, _: usize) -> u32 {
    // SAFETY: All mask records are owned by the schedule until after execution.
    // Masks only read validated offsets. A run contains four consecutive
    // offsets of the equally sized current and previous arenas.
    let reads = unsafe { &*items };
    for &(offset, mask) in &reads.words {
        if unsafe { (*s.add(offset) ^ *p.add(offset)) & mask } != 0 {
            return 1;
        }
    }
    for &i in &reads.runs {
        if unsafe { *s.add(i).cast::<[u64; 4]>() != *p.add(i).cast::<[u64; 4]>() } {
            return 1;
        }
    }
    0
}

/// Verify an identical expression shape and a fixed stride per input word.
fn offsets(e: &Expr, next: &Expr, strides: &mut BTreeMap<usize, i64>, n: i64) -> bool {
    match (e, next) {
        (Expr::Word(i), Expr::Word(j)) => {
            let delta = *j as i64 - *i as i64;
            *strides.entry(*i).or_insert(delta) * n == delta
        }
        (Expr::Constant(a), Expr::Constant(b)) => a == b,
        (Expr::And(a, m), Expr::And(b, k)) => m == k && offsets(a, b, strides, n),
        (Expr::Shl(a, m), Expr::Shl(b, k)) | (Expr::Shr(a, m), Expr::Shr(b, k)) => {
            m == k && offsets(a, b, strides, n)
        }
        (Expr::Or(a, b), Expr::Or(c, d)) | (Expr::ShiftRight(a, b), Expr::ShiftRight(c, d)) => {
            offsets(a, c, strides, n) && offsets(b, d, strides, n)
        }
        (Expr::Neg(a), Expr::Neg(b)) => offsets(a, b, strides, n),
        (Expr::Select(a, b, c), Expr::Select(d, e, f)) => {
            offsets(a, d, strides, n) && offsets(b, e, strides, n) && offsets(c, f, strides, n)
        }
        _ => false,
    }
}

impl Emit<'_, '_> {
    fn base(&self, i: usize) -> Value {
        self.indexed.get(&i).copied().unwrap_or(self.s)
    }
    /// Turn a sequence of calls into a loop when all offsets are affine.
    fn repeat(
        &mut self,
        calls: &[&Call],
        callees: &[PirFunctionCompiler],
        queues: &[QueueCode],
    ) -> usize {
        let [first, second, ..] = calls else {
            return 0;
        };
        let target = second.target as i64 - first.target as i64;
        let mut strides = BTreeMap::new();
        let mut count = 1;
        for (i, call) in calls.iter().enumerate().skip(1) {
            if call.target as i64 != first.target as i64 + target * i as i64
                || call.dirty.is_some() != first.dirty.is_some()
                || call.queue != first.queue
                || call.callee != first.callee
                || call.next != first.next
                || call.guard.is_some() != first.guard.is_some()
            {
                break;
            }
            let a = first.args.iter().flatten().chain(&first.guard);
            let b = call.args.iter().flatten().chain(&call.guard);
            if !a.zip(b).all(|(x, y)| offsets(x, y, &mut strides, i as i64)) {
                break;
            }
            count += 1;
        }
        if count < 3 {
            return 0;
        }
        let start = self.val(0);
        let body = self.b.create_block();
        let done = self.b.create_block();
        let iteration = self.b.append_block_param(body, types::I64);
        self.b.ins().jump(body, &[start.into()]);
        self.b.switch_to_block(body);
        let mut bases = BTreeMap::new();
        for (i, stride) in strides {
            if stride != 0 {
                let base = *bases.entry(stride).or_insert_with(|| {
                    let offset = self.b.ins().imul_imm(iteration, 8 * stride);
                    self.b.ins().iadd(self.s, offset)
                });
                self.indexed.insert(i, base);
            }
        }
        let delta = self.b.ins().imul_imm(iteration, 8 * target);
        self.target = Some(
            self.b
                .ins()
                .iadd(if first.next { self.n } else { self.s }, delta),
        );
        self.call(first, callees, queues);
        self.target = None;
        self.indexed.clear();
        let next = self.b.ins().iadd_imm(iteration, 1);
        let again = self.b.ins().icmp_imm(IntCC::NotEqual, next, count as i64);
        self.b.ins().brif(again, body, &[next.into()], done, &[]);
        self.b.switch_to_block(done);
        count
    }
    fn val(&mut self, k: u64) -> Value {
        self.b.ins().iconst(types::I64, k as i64)
    }
    fn address(&mut self, base: Value, i: usize) -> Value {
        self.b.ins().iadd_imm(base, i64::from(offset(i)))
    }
    fn memory(&mut self, base: usize, stride: usize, idx: &Expr) -> Value {
        let index = self.eval(idx);
        let bytes = self.b.ins().imul_imm(index, i64::from(offset(stride)));
        let start = self.address(self.mem, base);
        self.b.ins().iadd(start, bytes)
    }
    fn load(&mut self, base: Value, i: usize) -> Value {
        self.b
            .ins()
            .load(types::I64, MemFlags::new(), base, offset(i))
    }
    fn store(&mut self, base: Value, i: usize, v: Value) {
        self.b.ins().store(MemFlags::new(), v, base, offset(i));
    }
    fn eval(&mut self, e: &Expr) -> Value {
        match e {
            Expr::Constant(k) => self.val(*k),
            Expr::Word(i) => self.load(self.base(*i), *i),
            Expr::Shl(x, k) => {
                let v = self.eval(x);
                self.b.ins().ishl_imm(v, *k as i64)
            }
            Expr::Shr(x, k) => {
                let v = self.eval(x);
                self.b.ins().ushr_imm(v, *k as i64)
            }
            Expr::And(x, m) => {
                let v = self.eval(x);
                self.b.ins().band_imm(v, *m as i64)
            }
            Expr::Or(x, y) => {
                let l = self.eval(x);
                let r = self.eval(y);
                self.b.ins().bor(l, r)
            }
            Expr::Neg(x) => {
                let v = self.eval(x);
                self.b.ins().ineg(v)
            }
            Expr::ShiftRight(x, k) => {
                let v = self.eval(x);
                let shift = self.eval(k);
                let in_range = self.b.ins().icmp_imm(IntCC::UnsignedLessThan, shift, 64);
                let shifted = self.b.ins().ushr(v, shift);
                let zero = self.val(0);
                self.b.ins().select(in_range, shifted, zero)
            }
            Expr::Select(pred, x, y) => {
                let condition = self.eval(pred);
                let on = self.eval(x);
                let off = self.eval(y);
                self.b.ins().select(condition, on, off)
            }
            Expr::Memory(base, stride, index) => {
                let ptr = self.memory(*base, *stride, index);
                self.load(ptr, 0)
            }
        }
    }
    /// Use the existing storage for contiguous arguments. Otherwise assemble
    /// packed fields in the reusable, private argument slab.
    fn argument(&mut self, e: &[Expr], start: usize) -> Value {
        if let Some(Expr::Word(first)) = e.first()
            && e.iter()
                .enumerate()
                .all(|(i, v)| matches!(v, Expr::Word(j) if *j == first + i && self.base(*j) == self.base(*first)))
        {
            return self.address(self.base(*first), *first);
        }
        let mut i = 0;
        while i < e.len() {
            if let Expr::Word(word) = e[i] {
                let base = self.base(word);
                let count = e[i..].iter().enumerate().take_while(|(j, expr)| {
                    matches!(expr, Expr::Word(w) if *w == word + j && self.base(*w) == base)
                }).count();
                self.copy(base, word, self.tmp, start + i, count);
                i += count;
            } else {
                let value = self.eval(&e[i]);
                self.store(self.tmp, start + i, value);
                i += 1;
            }
        }
        self.address(self.tmp, start)
    }

    fn copy(&mut self, src: Value, from: usize, dst: Value, to: usize, words: usize) {
        for i in (0..words).step_by(2) {
            let ty = if i + 1 < words {
                types::I64X2
            } else {
                types::I64
            };
            let v = self
                .b
                .ins()
                .load(ty, MemFlags::new(), src, offset(from + i));
            self.store(dst, to + i, v);
        }
    }

    fn call(&mut self, call: &Call, callees: &[PirFunctionCompiler], queues: &[QueueCode]) {
        let out = self.address(
            self.target
                .unwrap_or(if call.next { self.n } else { self.s }),
            call.target,
        );
        let done = if !self.guarded
            && let Some(pred) = &call.guard
        {
            let v = self.eval(pred);
            let active = self.b.create_block();
            let skip = self.b.create_block();
            let done = self.b.create_block();
            self.b.ins().brif(v, active, &[], skip, &[]);
            self.b.switch_to_block(skip);
            let z = self.val(0);
            for i in 0..call.words {
                self.store(out, i, z);
            }
            self.b.ins().jump(done, &[]);
            self.b.switch_to_block(active);
            Some(done)
        } else {
            None
        };
        if let Some(i) = call.queue {
            let x = self.argument(&call.args[1], 2);
            let ptr = self.val(queues[i].submit() as *const () as u64);
            let q = self.load(self.queues, i);
            self.b.ins().call_indirect(self.submit, ptr, &[q, x, out]);
        } else {
            let q = self.argument(&call.args[0], 2);
            let x = self.argument(&call.args[1], 2 + call.args[0].len());
            self.store(self.tmp, 0, q);
            self.store(self.tmp, 1, x);
            let ptr = self.val(callees[call.callee].entrypoint as *const () as u64);
            // Only pure, verified callees can reach this path, with no events
            // or fallible operations. Their status is always zero.
            self.b
                .ins()
                .call_indirect(self.scalar, ptr, &[self.tmp, out, self.scratch, self.ctx]);
        }
        if let Some(done) = done {
            self.b.ins().jump(done, &[]);
            self.b.switch_to_block(done);
        }
    }

    /// Compare only input bits the next group actually reads.
    fn dirty(&mut self, masks: &BTreeMap<usize, u64>) -> Value {
        if masks.len() >= 16 {
            let mut data = Box::new(Reads {
                runs: vec![],
                words: vec![],
            });
            let mut left = masks.iter();
            while let Some((&i, &mask)) = left.next() {
                if mask == !0 && (1..4).all(|k| masks.get(&(i + k)) == Some(&u64::MAX)) {
                    data.runs.push(i);
                    left.nth(2);
                } else {
                    data.words.push((i, mask));
                }
            }
            let ptr = self.val(changed as *const () as u64);
            let arr = self.val(&*data as *const Reads as u64);
            let len = self.val(0);
            self.checks.push(data);
            let op = self
                .b
                .ins()
                .call_indirect(self.scalar, ptr, &[self.s, self.p, arr, len]);
            let run = self.b.inst_results(op)[0];
            let run = self.b.ins().uextend(types::I64, run);
            return self.b.ins().bor(run, self.first);
        }
        let mut result = self.first;
        let mut vectors = None;
        let mut sites = masks.iter().peekable();
        while let Some((&i, &mask)) = sites.next() {
            if mask == u64::MAX
                && sites
                    .peek()
                    .is_some_and(|(j, m)| **j == i + 1 && **m == u64::MAX)
            {
                sites.next();
                let a = self
                    .b
                    .ins()
                    .load(types::I64X2, MemFlags::new(), self.s, offset(i));
                let b = self
                    .b
                    .ins()
                    .load(types::I64X2, MemFlags::new(), self.p, offset(i));
                let diff = self.b.ins().bxor(a, b);
                vectors = Some(if let Some(old) = vectors {
                    self.b.ins().bor(old, diff)
                } else {
                    diff
                });
            } else {
                let a = self.load(self.s, i);
                let b = self.load(self.p, i);
                let diff = self.b.ins().bxor(a, b);
                let bits = self.b.ins().band_imm(diff, mask as i64);
                result = self.b.ins().bor(result, bits);
            }
        }
        if let Some(v) = vectors {
            let any = self.b.ins().vany_true(v);
            let any = self.b.ins().uextend(types::I64, any);
            result = self.b.ins().bor(result, any);
        }
        result
    }

    fn emit(&mut self, mut ops: &[Op], callees: &[PirFunctionCompiler], queues: &[QueueCode]) {
        while let Some(op) = ops.first() {
            match op {
                Op::Store(to, Expr::Word(from)) => {
                    let count = ops.iter().enumerate().take_while(|(j, op)| {
                        matches!(op, Op::Store(dest, Expr::Word(src)) if *dest == to + j && *src == from + j)
                    }).count();
                    self.copy(self.s, *from, self.n, *to, count);
                    ops = &ops[count..];
                    continue;
                }
                Op::Store(i, v) => {
                    let v = self.eval(v);
                    self.store(self.n, *i, v)
                }
                Op::Write {
                    base,
                    len,
                    reset,
                    enable,
                    index,
                    data,
                } => {
                    let pred = self.eval(reset);
                    let clear_block = self.b.create_block();
                    let normal = self.b.create_block();
                    let write = self.b.create_block();
                    let done = self.b.create_block();
                    self.b.ins().brif(pred, clear_block, &[], normal, &[]);
                    self.b.switch_to_block(clear_block);
                    let start = self.address(self.mem, *base);
                    let n = self.val(*len as u64);
                    let ptr = self.val(clear as *const () as u64);
                    self.b.ins().call_indirect(self.reset, ptr, &[start, n]);
                    self.b.ins().jump(done, &[]);
                    self.b.switch_to_block(normal);
                    let pred = self.eval(enable);
                    self.b.ins().brif(pred, write, &[], done, &[]);
                    self.b.switch_to_block(write);
                    let addr = self.memory(*base, data.len(), index);
                    let values: Vec<_> = data.iter().map(|x| self.eval(x)).collect();
                    for (i, v) in values.into_iter().enumerate() {
                        self.store(addr, i, v)
                    }
                    self.b.ins().jump(done, &[]);
                    self.b.switch_to_block(done);
                }
                Op::Call(c) if c.dirty.is_some() => {
                    let mut masks = BTreeMap::new();
                    let mut calls: Vec<&Call> = Vec::new();
                    for op in ops.iter().take(16) {
                        let Op::Call(call) = op else { break };
                        if c.callee != call.callee || call.next != c.next {
                            break;
                        }
                        let Some(dirty) = &call.dirty else { break };
                        // A mask is observable only after its producers run.
                        if !call.next
                            && calls.iter().any(|prev| {
                                dirty.iter().any(|(i, _)| {
                                    (prev.target..prev.target + prev.words).contains(i)
                                })
                            })
                        {
                            break;
                        }
                        for &(i, m) in dirty {
                            *masks.entry(i).or_insert(0) |= m
                        }
                        calls.push(call);
                    }
                    let changed = self.dirty(&masks);
                    let run = self.b.create_block();
                    let done = self.b.create_block();
                    self.b.ins().brif(changed, run, &[], done, &[]);
                    self.b.switch_to_block(run);
                    let mut skip = 0usize;
                    for (i, call) in calls.iter().enumerate() {
                        if i < skip {
                            continue;
                        }
                        let k = self.repeat(&calls[i..], callees, queues);
                        if k > 0 {
                            skip = i + k;
                        } else {
                            self.call(call, callees, queues)
                        }
                    }
                    self.b.ins().jump(done, &[]);
                    self.b.switch_to_block(done);
                    ops = &ops[calls.len()..];
                    continue;
                }
                Op::Call(c) => {
                    if !self.guarded
                        && let Some(pred) = &c.guard
                    {
                        let len = ops.iter().take_while(|op| {
                            matches!(op, Op::Call(x) if x.next && x.dirty.is_none() && x.guard == c.guard)
                        }).count();
                        if len > 1 {
                            let v = self.eval(pred);
                            let run = self.b.create_block();
                            let skip = self.b.create_block();
                            let done = self.b.create_block();
                            self.b.ins().brif(v, run, &[], skip, &[]);
                            self.b.switch_to_block(run);
                            self.guarded = true;
                            self.emit(&ops[..len], callees, queues);
                            self.guarded = false;
                            self.b.ins().jump(done, &[]);
                            self.b.switch_to_block(skip);
                            let z = self.val(0);
                            for op in &ops[..len] {
                                let Op::Call(x) = op else { unreachable!() };
                                for i in 0..x.words {
                                    self.store(self.n, x.target + i, z);
                                }
                            }
                            self.b.ins().jump(done, &[]);
                            self.b.switch_to_block(done);
                            ops = &ops[len..];
                            continue;
                        }
                    }
                    if c.dirty.is_none() {
                        let calls = ops
                            .iter()
                            .map_while(|op| if let Op::Call(v) = op { Some(v) } else { None })
                            .collect::<Vec<_>>();
                        let k = self.repeat(&calls, callees, queues);
                        if k > 0 {
                            ops = &ops[k..];
                            continue;
                        }
                    }
                    self.call(c, callees, queues)
                }
            }
            ops = &ops[1..]
        }
    }
}

/// Compile small functions sharing one instance descriptor at execution time.
pub(super) fn compile(
    ops: &[Op],
    callees: &[PirFunctionCompiler],
    queues: &[QueueCode],
    checks: &mut Vec<Check>,
) -> Result<(JITModule, Vec<Chunk>), CompilerError> {
    let mut module = JITModule::new(
        JITBuilder::with_flags(&[("opt_level", "speed")], default_libcall_names())
            .map_err(|e| CompilerError::Backend(e.to_string()))?,
    );
    let mut ids = Vec::new();
    let mut context = module.make_context();
    let mut builder_context = FunctionBuilderContext::new();
    for (index, ops) in ops.chunks(128).enumerate() {
        context
            .func
            .signature
            .params
            .push(AbiParam::new(types::I64));
        let id = module
            .declare_function(
                &format!("clock{index}"),
                Linkage::Local,
                &context.func.signature,
            )
            .map_err(|e| CompilerError::Backend(e.to_string()))?;
        let mut b = FunctionBuilder::new(&mut context.func, &mut builder_context);
        let block = b.create_block();
        b.append_block_params_for_function_params(block);
        b.switch_to_block(block);
        let env = b.block_params(block)[0];
        let mut sig = |num, ret| {
            let mut s = module.make_signature();
            s.params = vec![AbiParam::new(types::I64); num];
            if ret {
                s.returns.push(AbiParam::new(types::I32))
            }
            b.import_signature(s)
        };
        let scalar = sig(4, true);
        let submit = sig(3, false);
        let reset = sig(2, false);
        let mut get = |off: usize| b.ins().load(types::I64, MemFlags::new(), env, off as i32);
        let mut e = Emit {
            indexed: BTreeMap::new(),
            target: None,
            guarded: false,
            checks,
            scalar,
            submit,
            reset,
            s: get(offset_of!(Env, s)),
            n: get(offset_of!(Env, n)),
            p: get(offset_of!(Env, p)),
            mem: get(offset_of!(Env, mem)),
            tmp: get(offset_of!(Env, tmp)),
            scratch: get(offset_of!(Env, scratch)),
            ctx: get(offset_of!(Env, ctx)),
            queues: get(offset_of!(Env, queues)),
            first: get(offset_of!(Env, first)),
            b: &mut b,
        };
        e.emit(ops, callees, queues);
        b.ins().return_(&[]);
        b.seal_all_blocks();
        b.finalize();
        module
            .define_function(id, &mut context)
            .map_err(|e| CompilerError::Backend(e.to_string()))?;

        module.clear_context(&mut context);
        ids.push(id);
    }
    module
        .finalize_definitions()
        .map_err(|e| CompilerError::Backend(e.to_string()))?;
    let entries = ids
        .into_iter()
        .map(|id| {
            // SAFETY: Functions above take one environment pointer. Schedule
            // owns their module, each callee and every submit callback through
            // all ticks.
            unsafe { std::mem::transmute::<*const u8, Chunk>(module.get_finalized_function(id)) }
        })
        .collect();
    Ok((module, entries))
}
