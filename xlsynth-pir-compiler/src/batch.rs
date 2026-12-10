// SPDX-License-Identifier: Apache-2.0

//! Batch independent calls to the same pure function in a compiled block.

mod lower;
mod transpose;

use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use cranelift_codegen::ir::{
    AbiParam, FuncRef, Function, InstBuilder, MemFlags, Signature, Value, types,
};
use cranelift_frontend::FunctionBuilder;
use cranelift_jit::JITModule;
use cranelift_module::Module;
use xlsynth_pir::ir::{Fn, NodePayload, NodeRef};
use xlsynth_pir::ir_utils::operands;

use crate::{
    CompilerError, ComputedValue, NativeValueLayout, PlannedFunction, computed_value_for,
    deferred_value_from_storage, materialize_scalar, pointer_at_offset, reserve_scratch_region,
    store_nonoverlapping_value_to_storage,
};
use lower::{Mode, width};

pub(super) const SUPPORTED: bool = cfg!(all(
    target_pointer_width = "64",
    target_endian = "little",
    any(target_arch = "x86_64", target_arch = "aarch64")
));

/// Each argument starts at a whole-word offset within an invocation.
#[derive(Debug)]
struct Argument {
    index: usize,
    word: usize,
    layout: NativeValueLayout,
}

/// The vector function and its input/output sizes in 64-bit words per call.
#[derive(Debug)]
struct Kernel {
    entry: FuncRef,
    args: Vec<Argument>,
    inputs: usize,
    outputs: usize,
    mode: Mode,
}

/// A call writes its arguments to one row. The last row runs the group.
#[derive(Debug)]
pub(super) struct Site {
    kernel: Rc<Kernel>,
    base: usize,
    row: usize,
    count: usize,
}

/// A group must finish before any member's first consumer.
struct Group {
    calls: Vec<NodeRef>,
    first_use: usize,
}

/// Split calls at the first scheduled use of any result in the current group.
fn groups<'a>(f: &'a Fn, order: &[NodeRef]) -> BTreeMap<&'a str, Vec<Group>> {
    let mut first_use = vec![order.len(); f.nodes.len()];
    for (i, &node) in order.iter().enumerate().rev() {
        for arg in operands(&f.get_node(node).payload) {
            first_use[arg.index] = i;
        }
    }
    let mut by_callee = BTreeMap::<&str, Vec<Group>>::new();
    for (i, &node) in order.iter().enumerate() {
        let NodePayload::Invoke { to_apply, .. } = &f.get_node(node).payload else {
            continue;
        };
        let groups = by_callee.entry(to_apply).or_default();
        if groups.last().is_none_or(|group| i >= group.first_use) {
            groups.push(Group {
                calls: Vec::new(),
                first_use: order.len(),
            });
        }
        let group = groups.last_mut().expect("started a group");
        group.calls.push(node);
        group.first_use = group.first_use.min(first_use[node.index]);
    }
    by_callee
}

/// Attach batch locations to the existing call sites after scalar scratch
/// offsets are final. All planning metadata dies with the lowering pass.
pub(super) fn plan(
    module: &mut JITModule,
    caller: &mut Function,
    plans: &mut HashMap<String, PlannedFunction<'_>>,
    top: &Fn,
    scratch_bytes: &mut usize,
    scratch_alignment: &mut usize,
) -> Result<(), CompilerError> {
    for (name, groups) in groups(top, &plans[&top.name].order) {
        let largest = groups.iter().map(|g| g.calls.len()).max().unwrap_or(0);
        let callee = &plans[name];
        let Some(kernel) = Kernel::compile(module, caller, callee, largest) else {
            continue;
        };
        let kernel = Rc::new(kernel);
        let top = plans.get_mut(&top.name).expect("planned top");
        for group in groups {
            let count = group.calls.len();
            if count < kernel.mode.minimum() {
                continue;
            }
            let Some(size) = count.checked_mul(8 * (kernel.inputs + kernel.outputs)) else {
                continue;
            };
            let base = reserve_scratch_region(
                scratch_bytes,
                scratch_alignment,
                size,
                8,
                "batch scratch size overflow",
            )?;
            for (row, node) in group.calls.into_iter().enumerate() {
                let call = top
                    .scratch_plan
                    .call_sites
                    .get_mut(&node)
                    .expect("planned invoke");
                call.batch = Some(Site {
                    kernel: Rc::clone(&kernel),
                    base,
                    row,
                    count,
                });
            }
        }
    }
    Ok(())
}

impl Kernel {
    /// Skip unused parameters and leave unsupported functions on the scalar
    /// path.
    fn compile(
        module: &mut JITModule,
        caller: &mut Function,
        callee: &PlannedFunction<'_>,
        count: usize,
    ) -> Option<Self> {
        let f = callee.function;
        if count < 4 || f.ffi_proto().is_some() {
            return None;
        }
        let ret = f.ret_node_ref?;
        let mut used = vec![false; f.nodes.len()];
        for &node in &callee.order {
            for arg in operands(&f.get_node(node).payload) {
                used[arg.index] = true;
            }
        }
        // A wide return concat is packed directly into the output buffer.
        if used[ret.index] {
            return None;
        }
        let mut args = Vec::new();
        let mut inputs = 0usize;
        for (index, &param) in f.params.iter().enumerate() {
            if !used[param.index] {
                continue;
            }
            let bits = width(f, param);
            if bits == 0 {
                return None;
            }
            args.push(Argument {
                index,
                word: inputs,
                layout: callee.param_layouts[index].clone(),
            });
            inputs = inputs.checked_add(bits.div_ceil(64))?;
        }
        let outputs = width(f, ret).div_ceil(64);
        if inputs == 0 || outputs == 0 || inputs.checked_add(outputs)? > MAX_WORDS {
            return None;
        }
        let mode = lower::choose(callee, count, inputs + outputs)?;
        let id = lower::compile(module, callee, &args, mode)?;
        let entry = module.declare_func_in_func(id, caller);
        Some(Self {
            entry,
            args,
            inputs,
            outputs,
            mode,
        })
    }
}

impl Site {
    /// Capture operands before scalar scratch can be reused. The result stays
    /// in the batch buffer until its consumers run.
    pub(super) fn emit(
        &self,
        b: &mut FunctionBuilder<'_>,
        scratch: Value,
        operands: &[NodeRef],
        values: &[Option<ComputedValue>],
        layout: &NativeValueLayout,
    ) -> Result<ComputedValue, CompilerError> {
        let k = &self.kernel;
        for arg in &k.args {
            let offset = self.base + (self.row * k.inputs + arg.word) * 8;
            let dest = pointer_at_offset(b, scratch, offset);
            let v = computed_value_for(values, operands[arg.index])?;
            if let NativeValueLayout::Scalar(s) = &arg.layout {
                let v = materialize_scalar(b, v)?;
                let word = if s.clif_type() == types::I64 {
                    v
                } else {
                    b.ins().uextend(types::I64, v)
                };
                b.ins().store(MemFlags::new(), word, dest, 0);
            } else {
                store_nonoverlapping_value_to_storage(b, dest, v, &arg.layout)?;
            }
        }
        if self.row + 1 == self.count {
            let runner = match k.mode {
                Mode::Pairs => run::<2> as *const (),
                Mode::Quads => run::<4> as *const (),
                Mode::Columns => run::<64> as *const (),
            };
            let mut sig = Signature::new(b.func.signature.call_conv);
            sig.params = vec![AbiParam::new(types::I64); 5];
            let sig = b.import_signature(sig);
            let target = b.ins().iconst(types::I64, runner as i64);
            let entry = b.ins().func_addr(types::I64, k.entry);
            let data = pointer_at_offset(b, scratch, self.base);
            let [rows, inputs, outputs] =
                [self.count, k.inputs, k.outputs].map(|n| b.ins().iconst(types::I64, n as i64));
            b.ins()
                .call_indirect(sig, target, &[entry, data, rows, inputs, outputs]);
        }
        let out = self.base + (self.count * k.inputs + self.row * k.outputs) * 8;
        Ok(deferred_value_from_storage(
            pointer_at_offset(b, scratch, out),
            layout,
        ))
    }
}

// Bound the stack buffer even for 64-way bit-sliced code.
const MAX_WORDS: usize = 64;

/// Gather rows into parallel lanes and scatter only the live results of the
/// last, possibly partial, group. Each word is two vectors in 32-bit mode.
unsafe extern "C" fn run<const N: usize>(
    entry: unsafe extern "C" fn(*const u64, *mut u64),
    data: *mut u64,
    count: usize,
    inputs: usize,
    outputs: usize,
) {
    // SAFETY: plan reserves this many aligned words after scalar scratch.
    let data = unsafe { std::slice::from_raw_parts_mut(data, count * (inputs + outputs)) };
    let (src, dst) = data.split_at_mut(count * inputs);
    let mut lanes = [[0u64; N]; MAX_WORDS];
    let (x, y) = lanes[..inputs + outputs].split_at_mut(inputs);
    for (batch, results) in src.chunks(inputs * N).zip(dst.chunks_mut(outputs * N)) {
        for (i, row) in batch.chunks_exact(inputs).enumerate() {
            for (lanes, &word) in x.iter_mut().zip(row) {
                lanes[i] = word;
            }
        }
        for word in x.iter_mut() {
            transpose::pack(word);
        }
        // SAFETY: the JIT function has the signature above and the mode
        // selected at compilation determines the exact width of each word.
        unsafe { entry(x.as_ptr().cast(), y.as_mut_ptr().cast()) }
        for word in y.iter_mut() {
            transpose::unpack(word);
        }
        for (i, row) in results.chunks_exact_mut(outputs).enumerate() {
            for (word, lanes) in row.iter_mut().zip(y.iter()) {
                *word = lanes[i];
            }
        }
    }
}
