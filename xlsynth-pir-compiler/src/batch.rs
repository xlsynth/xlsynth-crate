// SPDX-License-Identifier: Apache-2.0
//! Compile pure, independent invokes into fixed batches. The scalar schedule
//! still determines when every argument is available and every result is read.
mod lower;
mod transpose;

use cranelift_codegen::ir::{AbiParam, InstBuilder, Signature, Value, types};
use cranelift_frontend::FunctionBuilder;
use cranelift_jit::JITModule;
use std::collections::{BTreeMap, HashMap};
use xlsynth_pir::ir::{Fn, NodePayload as P, NodeRef, Package};
use xlsynth_pir::ir_utils::compute_users;

use crate::{
    CompilerError, ComputedValue, NativeValueLayout, computed_value_for,
    deferred_value_from_storage, materialize_scalar, pointer_at_offset,
    store_nonoverlapping_value_to_storage,
};
use lower::{Mode, width};
use transpose::transpose;

/// Each argument starts at a whole-word offset in one row of batch inputs.
struct Argument {
    index: usize,
    word: usize,
    layout: NativeValueLayout,
}

/// A static row assignment. The final producer runs the group.
struct Site {
    kernel: usize,
    base: usize,
    row: usize,
    count: usize,
}

/// One native entry for all independent groups of a given pure function.
struct Kernel {
    module: Option<JITModule>,
    entry: lower::Batch,
    args: Vec<Argument>,
    inputs: usize,
    outputs: usize,
    mode: Mode,
}

impl Drop for Kernel {
    fn drop(&mut self) {
        if let Some(module) = self.module.take() {
            // SAFETY: Compiled callers own the plan for their entire lifetime.
            unsafe { module.free_memory() }
        }
    }
}

/// Immutable metadata for code shared between block instances. Scratch belongs
/// to the individual instance. Boxes keep the addresses embedded in code
/// stable.
#[derive(Default)]
pub(super) struct Plan {
    sites: HashMap<NodeRef, Site>,
    kernels: Vec<Box<Kernel>>,
}

impl Plan {
    #[cfg(test)]
    pub(super) fn site_count(&self) -> usize {
        self.sites.len()
    }

    /// Split at the earliest consumer, including dependencies between calls.
    /// Calls in a window can all finish at its final invoke. No operation that
    /// reads their results or reports an event moves in the original order.
    pub fn new(package: &Package, f: &Fn, order: &[NodeRef], scratch: &mut usize) -> Self {
        let mut plan = Self::default();
        if !cfg!(all(
            target_pointer_width = "64",
            target_endian = "little",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )) {
            return plan;
        }
        let users = compute_users(f);
        let mut rank = vec![usize::MAX; f.nodes.len()];
        let mut calls = BTreeMap::<_, Vec<_>>::new();
        for (i, &n) in order.iter().enumerate() {
            rank[n.index] = i;
            if let P::Invoke { to_apply, .. } = &f.get_node(n).payload {
                calls.entry(to_apply).or_default().push(n);
            }
        }
        for (name, sites) in calls {
            if sites.len() < 4 {
                continue;
            }
            let mut last = 0;
            let mut end = usize::MAX;
            let mut groups = vec![];
            for (i, &n) in sites.iter().enumerate() {
                if rank[n.index] >= end {
                    groups.push(&sites[last..i]);
                    last = i;
                    end = usize::MAX;
                }
                for user in users.get(&n).unwrap_or_default() {
                    end = end.min(rank[user.index]);
                }
            }
            groups.push(&sites[last..]);
            let largest = groups.iter().map(|s| s.len()).max().unwrap_or(0);
            let Some(g) = package.get_fn(name) else {
                continue;
            };
            let Some(kernel) = Kernel::compile(g, largest) else {
                continue;
            };
            let id = plan.kernels.len();
            for group in groups {
                let count = group.len();
                if count < kernel.mode.minimum() {
                    continue;
                }
                let Some(base) = scratch.checked_next_multiple_of(8) else {
                    continue;
                };
                let Some(next) = count
                    .checked_mul(8 * (kernel.inputs + kernel.outputs))
                    .and_then(|size| base.checked_add(size))
                else {
                    continue;
                };
                *scratch = next;
                for (row, &n) in group.iter().enumerate() {
                    plan.sites.insert(
                        n,
                        Site {
                            kernel: id,
                            base,
                            row,
                            count,
                        },
                    );
                }
            }
            plan.kernels.push(Box::new(kernel));
        }
        plan
    }

    /// Capture arguments before the regular scratch planner can reuse them.
    /// Results stay in private storage until the last consumer has run.
    pub fn invoke(
        &self,
        b: &mut FunctionBuilder<'_>,
        scratch: Value,
        n: NodeRef,
        operands: &[NodeRef],
        values: &[Option<ComputedValue>],
        layout: &NativeValueLayout,
    ) -> Result<Option<ComputedValue>, CompilerError> {
        let Some(&Site {
            kernel,
            base,
            row,
            count,
        }) = self.sites.get(&n)
        else {
            return Ok(None);
        };
        let k = &*self.kernels[kernel];
        for arg in &k.args {
            let dest = pointer_at_offset(b, scratch, base + (row * k.inputs + arg.word) * 8);
            let v = computed_value_for(values, operands[arg.index])?;
            if let NativeValueLayout::Scalar(s) = &arg.layout {
                let v = materialize_scalar(b, v)?;
                let word = if s.clif_type() == types::I64 {
                    v
                } else {
                    b.ins().uextend(types::I64, v)
                };
                b.ins()
                    .store(cranelift_codegen::ir::MemFlags::new(), word, dest, 0);
            } else {
                store_nonoverlapping_value_to_storage(b, dest, v, &arg.layout)?;
            }
        }
        if row + 1 == count {
            let mut sig = Signature::new(b.func.signature.call_conv);
            sig.params = vec![AbiParam::new(types::I64); 3];
            let sig = b.import_signature(sig);
            let address = b.ins().iconst(types::I64, k as *const Kernel as i64);
            let data = pointer_at_offset(b, scratch, base);
            let rows = b.ins().iconst(types::I64, count as i64);
            let target = b.ins().iconst(types::I64, run as *const () as i64);
            b.ins().call_indirect(sig, target, &[address, data, rows]);
        }
        let out = base + (count * k.inputs + row * k.outputs) * 8;
        let pointer = pointer_at_offset(b, scratch, out);
        Ok(Some(deferred_value_from_storage(pointer, layout)))
    }
}

impl Kernel {
    /// Ignore unused arguments without assuming a particular parameter order.
    fn compile(f: &Fn, count: usize) -> Option<Self> {
        if count < 4 || f.ffi_proto().is_some() {
            return None;
        }
        let ret = f.ret_node_ref?;
        let outputs = width(f, ret).div_ceil(64);
        let uses = compute_users(f);
        if !uses.get(&ret)?.is_empty() {
            return None;
        }
        let mut args = Vec::new();
        let mut inputs = 0usize;
        for (index, &n) in f.params.iter().enumerate() {
            if uses.get(&n)?.is_empty() {
                continue;
            }
            let w = width(f, n);
            if w == 0 {
                return None;
            }
            let layout = NativeValueLayout::from_type(&f.get_node(n).ty).ok()?;
            args.push(Argument {
                index,
                word: inputs,
                layout,
            });
            inputs = inputs.checked_add(w.div_ceil(64))?;
        }
        // Bound the native stack temporaries. Wider interfaces stay scalar.
        if inputs == 0 || outputs == 0 || inputs.checked_add(outputs)? > 64 {
            return None;
        }
        let mode = lower::choose(f, count, inputs + outputs)?;
        let (entry, module) = lower::compile(f, &args, mode)?;
        Some(Self {
            module: Some(module),
            entry,
            args,
            inputs,
            outputs,
            mode,
        })
    }
}

/// Pack only this batch's arguments, run the vector code and scatter the
/// results. Unused tail lanes are initialized and have no visible results.
unsafe extern "C" fn run(kernel: *const Kernel, data: *mut u64, count: usize) {
    // SAFETY: The JIT passes a live kernel, an aligned region after all scalar
    // scratch, and the row count used to reserve that region.
    let k = unsafe { &*kernel };
    let (nx, ny) = (k.inputs, k.outputs);
    let data = unsafe { std::slice::from_raw_parts_mut(data, count * (nx + ny)) };
    let (input, output) = data.split_at_mut(count * nx);
    match k.mode {
        Mode::Columns => run_words(k, input, output, transpose),
        Mode::Pairs => run_words::<2>(k, input, output, |_| {}),
        Mode::Quads => {
            let size = 4;
            let mut lanes = [[0u32; 8]; 64];
            let (x, y) = lanes[..nx + ny].split_at_mut(nx);
            for (a, d) in input.chunks(nx * size).zip(output.chunks_mut(ny * size)) {
                for (i, row) in a.chunks_exact(nx).enumerate() {
                    for (v, &w) in x.iter_mut().zip(row) {
                        v[i] = w as u32;
                        v[i + 4] = (w >> 32) as u32
                    }
                }
                // SAFETY: The generated function uses two four-lane vectors
                // per word.
                unsafe { (k.entry)(x.as_ptr().cast(), y.as_mut_ptr().cast()) }
                for (i, row) in d.chunks_exact_mut(ny).enumerate() {
                    for (w, v) in row.iter_mut().zip(y.iter()) {
                        *w = u64::from(v[i]) | (u64::from(v[i + 4]) << 32)
                    }
                }
            }
        }
    }
}

/// Each input/output word occupies N parallel lanes. Column mode additionally
/// transposes each square to process all invocations of a bit at once.
fn run_words<const N: usize>(
    k: &Kernel,
    input: &[u64],
    output: &mut [u64],
    reorder: impl std::ops::Fn(&mut [u64; N]),
) {
    let (nx, ny) = (k.inputs, k.outputs);
    let mut lanes = [[0u64; N]; 64];
    let (x, y) = lanes[..nx + ny].split_at_mut(nx);
    for (a, d) in input.chunks(nx * N).zip(output.chunks_mut(ny * N)) {
        for (i, row) in a.chunks_exact(nx).enumerate() {
            for (v, &w) in x.iter_mut().zip(row) {
                v[i] = w
            }
        }
        for v in x.iter_mut() {
            reorder(v)
        }
        // SAFETY: The generated entry reads and writes N lanes per word.
        unsafe { (k.entry)(x.as_ptr().cast(), y.as_mut_ptr().cast()) }
        for v in y.iter_mut() {
            reorder(v)
        }
        for (i, row) in d.chunks_exact_mut(ny).enumerate() {
            for (w, v) in row.iter_mut().zip(y.iter()) {
                *w = v[i]
            }
        }
    }
}
