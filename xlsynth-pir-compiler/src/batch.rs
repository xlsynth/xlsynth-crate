// SPDX-License-Identifier: Apache-2.0
//! Evaluate 64 elements of an ordinary PIR map in parallel. The original
//! scalar map loop handles small arrays and unsupported bodies.

mod columns;

use std::collections::{BTreeMap, HashMap};

use crate::{CompilerError, PirModule, PlannedFunction, PlannedFunctions, comparison};
use cranelift_codegen::ir::{AbiParam, FuncRef, Function, InstBuilder, Signature, Value, types};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Module};
use xlsynth_pir::ir::{Binop, Fn, NaryOp, NodePayload as P, NodeRef, Package, Type};

pub(super) const SUPPORTED: bool = cfg!(all(
    target_pointer_width = "64",
    target_endian = "little",
    any(target_arch = "x86_64", target_arch = "aarch64")
));
pub(super) const LANES: usize = 64;
const MAX_WORDS: usize = 64;

/// Limit both packing cost and code growth. Multipliers expand quadratically.
pub fn is_batch_eligible(f: &Fn) -> bool {
    let &[param] = f.params.as_slice() else {
        return false;
    };
    let (Type::Bits(input @ 1..=4096), Type::Bits(output @ 1..=4096)) =
        (f.get_node_ty(param), &f.ret_ty)
    else {
        return false;
    };
    // For each limb, run() holds one u64 per lane in a 64 × 64 bit
    // tile. Count input and output tiles separately since both must
    // fit in the stack buffer at the same time.
    let words = input.div_ceil(64) + output.div_ceil(64);
    if f.ffi_proto().is_some() || words > MAX_WORDS {
        return false;
    }
    // Estimate code size in bit operations and the potential savings
    // in scalar operations. A wide multiply expands into many partial
    // products but still replaces just one multiply per lane.
    let mut cost = 0usize;
    let mut work = 0;
    for node in &f.nodes {
        if matches!(node.payload, P::Nil | P::Param) {
            continue;
        }
        let Type::Bits(w @ 1..=4096) = node.ty else {
            return false;
        };
        cost += w;
        if cost > 100_000 {
            return false;
        }
        match &node.payload {
            P::Literal(_) | P::BitSlice { .. } | P::Nary(NaryOp::Concat, _) | P::ZeroExt { .. } => {
                continue;
            }
            P::Binop(Binop::Umul | Binop::Smul, ..) => {
                // Estimate the active bits in the partial-product rows
                // (w, w-1, ..., 1) at five Boolean ops per full adder.
                cost += 5 * w * (w + 1) / 2;
                work += 1;
            }
            P::Binop(Binop::Add | Binop::Sub, ..) => {
                cost += 4 * w; // Already charged one op per output bit.
                work += 1;
            }
            P::Sel {
                selector,
                cases,
                default: None,
            } if *f.get_node_ty(*selector) == Type::Bits(1) && cases.len() == 2 => work += 1,
            P::SignExt { .. } | P::Unop(..) => work += 1,
            P::Binop(op, ..) if comparison(*op).is_some() => work += 1,
            P::Nary(_, terms) if !terms.is_empty() => work += 1,
            _ => return false,
        }
    }
    // The work cutoffs are heuristics. Even a narrow map pays a fixed
    // call overhead, and each extra limb needs another transpose.
    // One bit-sliced invocation replaces LANES scalar invocations. A
    // long carry chain can cost more than the scalar work it replaces.
    cost <= 100_000 && cost <= LANES * work && work >= 12 && work >= words * 3
}

/// The JIT entry consumes transposed words. Strides are the scalar map ABI.
pub(super) struct Kernel {
    entry: FuncRef,
    count: usize,
    input: usize,
    output: usize,
}

/// Group independent calls before planning the scratch space for map arrays.
pub(super) fn form_maps(
    package: Option<&Package>,
    top: &Fn,
) -> Result<Option<Package>, CompilerError> {
    let Some(pkg) = package.filter(|_| SUPPORTED) else {
        return Ok(None);
    };
    let mapped =
        xlsynth_pir_opt::passes::ir_form_maps::form_maps(pkg, &top.name, LANES, is_batch_eligible)
            .map_err(CompilerError::InvalidFunction)?;
    if let Some(pkg) = &mapped {
        xlsynth_pir::ir_verify::verify_package(pkg)
            .map_err(|e| CompilerError::InvalidFunction(e.to_string()))?;
    }
    Ok(mapped)
}

/// One kernel per eligible map body, shared across callers and array lengths.
/// AOT uses the empty table because the runner address is process-local.
#[derive(Default)]
pub(super) struct Kernels {
    ids: HashMap<String, FuncId>,
    pub sites: usize,
}

impl Kernels {
    /// Only bit-sliced maps can skip independent groups of lanes.
    pub(super) fn contains(&self, body: &str) -> bool {
        self.ids.contains_key(body)
    }

    /// The prover captures the same CLIF bodies and IDs the JIT would compile.
    pub(super) fn new(
        module: &mut JITModule,
        planned: &PlannedFunctions<'_>,
        mut capture: Option<&mut BTreeMap<u32, Function>>,
    ) -> Result<Self, CompilerError> {
        let mut kernels = Self::default();
        if !SUPPORTED {
            return Ok(kernels);
        }
        // Emit anonymous functions in a stable order and inspect each body
        // once.
        let mut calls = BTreeMap::new();
        for (_, body, count) in planned.plans.values().flat_map(iter_batchable_maps) {
            *calls.entry(body).or_insert(0) += count;
        }
        for (body, count) in calls {
            let callee = &planned.plans[body];
            if !callee.function.as_function().is_some_and(is_batch_eligible) {
                continue;
            }
            let (id, mut context) = kernel(module, callee)?;
            if let Some(bodies) = capture.as_deref_mut() {
                bodies.insert(id.as_u32(), context.func);
            } else {
                module
                    .define_function(id, &mut context)
                    .map_err(|e| CompilerError::Backend(e.to_string()))?;
            }
            kernels.ids.insert(body.to_owned(), id);
            kernels.sites += count;
        }
        Ok(kernels)
    }

    /// A map already owns contiguous arrays. Use the scalar ABI strides.
    pub(super) fn declare<M: PirModule>(
        &self,
        module: &mut M,
        caller: &mut Function,
        plan: &PlannedFunction<'_>,
        callees: &HashMap<String, PlannedFunction<'_>>,
    ) -> HashMap<NodeRef, Kernel> {
        let mut result = HashMap::new();
        if self.ids.is_empty() {
            return result;
        }
        let mut refs = HashMap::new();
        for (node, body, count) in iter_batchable_maps(plan) {
            let Some(&id) = self.ids.get(body) else {
                continue;
            };
            let entry = *refs
                .entry(id)
                .or_insert_with(|| module.declare_pir_callee(id, caller));
            let callee = &callees[body];
            let input = callee.param_layouts[0].byte_count();
            let output = callee.result_layout.byte_count();
            result.insert(
                node,
                Kernel {
                    entry,
                    count,
                    input,
                    output,
                },
            );
        }
        result
    }
}

/// A full word of independent elements amortizes the transpose.
/// Map lengths for which the JIT can emit a bit-sliced kernel.
pub(super) fn get_batchable_map_length(ty: &Type) -> Option<usize> {
    match ty {
        Type::Array(array) if array.element_count >= LANES => Some(array.element_count),
        _ => None,
    }
}

fn iter_batchable_maps<'a>(
    plan: &'a PlannedFunction<'_>,
) -> impl Iterator<Item = (NodeRef, &'a str, usize)> {
    plan.order.iter().filter_map(|&node| {
        let P::Map { to_apply, .. } = &plan.function.get_node(node).payload else {
            return None;
        };
        get_batchable_map_length(plan.function.get_node_ty(node))
            .map(|len| (node, to_apply.as_str(), len))
    })
}

impl Kernel {
    /// A changed lane only invalidates its group of up to 64 elements.
    pub(super) fn emit(
        &self,
        b: &mut FunctionBuilder<'_>,
        input: Value,
        output: Value,
        scratch: Value,
        memo: Option<crate::memo::Entry>,
    ) -> Result<(), CompilerError> {
        let Some(mut entry) = memo else {
            self.emit_run(b, input, output, self.count);
            return Ok(());
        };
        for base in (0..self.count).step_by(LANES) {
            let live = (self.count - base).min(LANES);
            let x = crate::pointer_at_offset(b, input, base * self.input);
            let y = crate::pointer_at_offset(b, output, base * self.output);
            entry.emit(
                b,
                scratch,
                &[crate::memo::Input::Buffer(x, live * self.input)],
                crate::memo::Output::Buffer(y, live * self.output),
                |b| {
                    self.emit_run(b, x, y, live);
                    None
                },
            )?;
        }
        Ok(())
    }

    /// Invoke the runner on a contiguous range of live lanes.
    fn emit_run(&self, b: &mut FunctionBuilder<'_>, input: Value, output: Value, count: usize) {
        // The pointers and usize arguments all fit I64 on supported hosts.
        let mut sig = Signature::new(b.func.signature.call_conv);
        sig.params = vec![AbiParam::new(types::I64); 6];
        let sig = b.import_signature(sig);
        let target = b.ins().iconst(types::I64, run as *const () as i64);
        let entry = b.ins().func_addr(types::I64, self.entry);
        let [count, src, dst] =
            [count, self.input, self.output].map(|v| b.ins().iconst(types::I64, v as i64));
        b.ins()
            .call_indirect(sig, target, &[entry, input, output, count, src, dst]);
    }
}

/// The JIT passes distinct contiguous bit-vector arrays with native byte
/// strides. The last group writes only the elements belonging to the array.
pub(super) unsafe extern "C" fn run(
    entry: unsafe extern "C" fn(*const u64, *mut u64),
    input: *const u8,
    output: *mut u8,
    count: usize,
    src: usize,
    dst: usize,
) {
    let mut lanes = [[0u64; LANES]; MAX_WORDS];
    let (x, y) = lanes[..src.div_ceil(8) + dst.div_ceil(8)].split_at_mut(src.div_ceil(8));
    for base in (0..count).step_by(LANES) {
        // With 67 elements, the second group only loads rows 0..3.
        // The other rows can keep stale bits because the kernel never
        // mixes lanes and we only store the three live results.
        let live = (count - base).min(LANES);
        for (k, word) in x.iter_mut().enumerate() {
            for (i, d) in word[..live].iter_mut().enumerate() {
                // SAFETY: every full limb is in bounds. Scalar carriers under
                // eight bytes use their exact stride and have no padding.
                let ptr = unsafe { input.add((base + i) * src + k * 8) };
                *d = unsafe {
                    match src {
                        1 => u64::from(*ptr),
                        2 => u64::from(ptr.cast::<u16>().read_unaligned()),
                        4 => u64::from(ptr.cast::<u32>().read_unaligned()),
                        _ => ptr.cast::<u64>().read_unaligned(),
                    }
                };
            }
            // Before the transpose, word[i] holds limb k of element base+i.
            // Afterward, bit i of word[j] holds bit 64*k+j of that element.
            transpose(word);
        }
        // SAFETY: is_batch_eligible bounds the buffer and the kernel writes all
        // output words. Calls have no cross-lane dependencies or effects.
        unsafe { entry(x.as_ptr().cast(), y.as_mut_ptr().cast()) }
        for (k, word) in y.iter_mut().enumerate() {
            transpose(word);
            for (i, &value) in word[..live].iter().enumerate() {
                // SAFETY: the native result is a scalar or whole u64 limbs.
                let ptr = unsafe { output.add((base + i) * dst + k * 8) };
                unsafe {
                    match dst {
                        1 => *ptr = value as u8,
                        2 => ptr.cast::<u16>().write_unaligned(value as u16),
                        4 => ptr.cast::<u32>().write_unaligned(value as u32),
                        _ => ptr.cast::<u64>().write_unaligned(value),
                    }
                }
            }
        }
    }
}

/// Exchange the row and column index one bit at a time. Self-inverse.
#[inline(never)]
fn transpose(words: &mut [u64; 64]) {
    fn stage<const S: usize>(words: &mut [u64; 64]) {
        const fn lo(s: usize) -> u64 {
            // Select the low half of each 2*s-bit field. For s=2,
            // dividing all ones by 5 gives 0x3333... (0011 repeated).
            u64::MAX / ((1u64 << s) + 1)
        }
        for base in (0..64).step_by(S * 2) {
            for i in base..base + S {
                // At S=1, exchange the odd bits of the first row with the
                // even bits of the second. Each subsequent stage doubles
                // the field width and the distance between paired rows.
                let delta = ((words[i] >> S) ^ words[i + S]) & lo(S);
                words[i] ^= delta << S;
                words[i + S] ^= delta;
            }
        }
    }
    stage::<1>(words);
    stage::<2>(words);
    stage::<4>(words);
    stage::<8>(words);
    stage::<16>(words);
    stage::<32>(words);
}

/// Build the vector function in the same module as its callers.
fn kernel(
    module: &mut JITModule,
    callee: &PlannedFunction<'_>,
) -> Result<(FuncId, cranelift_codegen::Context), CompilerError> {
    let mut context = module.make_context();
    let pointer = module.target_config().pointer_type();
    context
        .func
        .signature
        .params
        .extend([AbiParam::new(pointer); 2]);
    let id = module
        .declare_anonymous_function(&context.func.signature)
        .map_err(|e| CompilerError::Backend(e.to_string()))?;
    let mut builder_context = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut context.func, &mut builder_context);
    let block = b.create_block();
    b.append_block_params_for_function_params(block);
    b.switch_to_block(block);
    b.seal_block(block);
    let input = b.block_params(block)[0];
    let output = b.block_params(block)[1];
    columns::emit(callee, &mut b, input, output);
    b.finalize();
    Ok((id, context))
}
