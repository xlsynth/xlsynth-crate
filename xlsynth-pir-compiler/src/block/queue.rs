// SPDX-License-Identifier: Apache-2.0
//! Execute groups of independently guarded invokes that feed next-state
//! registers.

mod lower;
mod transpose;

use cranelift_jit::JITModule;
use xlsynth_pir::ir::Fn;
use xlsynth_pir::ir_utils::operands;

use crate::{CompiledEntrypoint, CompiledFunctionMetadata, ExecutionContext};
use lower::{Batch, width};
use transpose::transpose;

const CACHE_BITS: usize = 10;

/// Machine code and immutable sizing shared by instances of the same block.
pub(super) struct QueueCode {
    module: Option<JITModule>,
    entry: Option<Batch>,
    columns: bool,
    scalar: CompiledEntrypoint,
    metadata: CompiledFunctionMetadata,
    scratch_words: usize,
    inputs: usize,
    outputs: usize,
    sites: usize,
}

impl Drop for QueueCode {
    fn drop(&mut self) {
        if let Some(module) = self.module.take() {
            // SAFETY: Each instance borrows its QueueCode for its entire
            // lifetime.
            unsafe { module.free_memory() }
        }
    }
}

impl QueueCode {
    /// Accept already verified, pure, edge-only calls with one live input bus.
    /// The parent block owns the scalar entrypoint for the lifetime of this
    /// plan.
    pub(super) fn compile(
        f: &Fn,
        scalar: CompiledEntrypoint,
        scratch_bytes: usize,
        count: usize,
    ) -> Option<Self> {
        let [q, x] = f.params.as_slice() else {
            return None;
        };
        let ret = f.ret_node_ref?;
        if count < 2
            || width(f, *q) != 64
            || ret == *q
            || f.nodes.iter().any(|n| operands(&n.payload).contains(q))
        {
            return None;
        }
        let wx = width(f, *x);
        let wy = width(f, ret);
        // Bound cache and batch storage. Larger buses still work on the
        // conventional scalar invoke path.
        if ![wx, wy].iter().all(|w| *w > 0 && *w <= 2048 && w % 64 == 0) {
            return None;
        }
        let eligible = lower::eligible(f);
        if !eligible && f.nodes.len() < 100 {
            return None;
        }
        let columns = wy == 64
            && f.nodes
                .iter()
                .filter(|n| matches!(n.ty, xlsynth_pir::ir::Type::Bits(1)))
                .count()
                * 2
                >= f.nodes.len();
        let batch = if eligible {
            lower::compile(f, columns)
        } else {
            None
        };
        let (entry, module) = batch.unzip();
        Some(Self {
            columns: entry.is_some() && columns,
            module,
            entry,
            scalar,
            metadata: CompiledFunctionMetadata {
                event_sites: Vec::new(),
            },
            scratch_words: scratch_bytes.div_ceil(8),
            inputs: wx / 64,
            outputs: wy / 64,
            sites: count,
        })
    }

    #[cfg(test)]
    fn mode(&self) -> &'static str {
        if self.entry.is_none() {
            "scalar"
        } else if self.columns {
            "columns"
        } else {
            "simd"
        }
    }

    /// Pick the ABI shim once, so small fixed bus copies inline at cache hits.
    pub(super) fn submit(&self) -> unsafe extern "C" fn(*mut Queue<'_>, *const u64, *mut u64) {
        match (self.inputs, self.outputs) {
            (1, 1) => submit::<1, 1>,
            (2, 1) => submit::<2, 1>,
            (4, 1) => submit::<4, 1>,
            (8, 1) => submit::<8, 1>,
            (4, 4) => submit::<4, 4>,
            (8, 8) => submit::<8, 8>,
            _ => submit::<0, 0>,
        }
    }

    pub(super) fn instance(&self) -> Queue<'_> {
        let (x, y) = (self.inputs, self.outputs);
        Queue {
            code: self,
            context: ExecutionContext::new(&self.metadata),
            scratch: vec![0; self.scratch_words],
            cache: vec![0; (1 << CACHE_BITS) * (1 + x + y)],
            pending: Vec::with_capacity(self.sites),
            data: Vec::with_capacity(self.sites * x),
            vectors: if self.columns {
                Vec::new()
            } else {
                vec![[0; 8]; x + y]
            },
            planes: if self.columns {
                vec![[0; 64]; x + y]
            } else {
                Vec::new()
            },
        }
    }
}

/// Destination and memo slot for one active cache miss in the current clock.
struct Pending {
    destination: *mut u64,
    slot: usize,
}

/// All mutable state belongs to one simulator instance. Only code is shared.
pub(super) struct Queue<'a> {
    code: &'a QueueCode,
    context: ExecutionContext<'a>,
    scratch: Vec<u64>,
    cache: Vec<u64>,
    pending: Vec<Pending>,
    data: Vec<u64>,
    vectors: Vec<[u32; 8]>,
    planes: Vec<[u64; 64]>,
}

/// The generated caller must provide the matching instance, readable input
/// words, and an exclusive next-state window valid through finish. The scalar
/// entrypoint must remain live throughout submission.
unsafe extern "C" fn submit<const X: usize, const Y: usize>(
    queue: *mut Queue<'_>,
    input: *const u64,
    destination: *mut u64,
) {
    // SAFETY: The compiler emits one sequential, exclusive call per site.
    let q = unsafe { &mut *queue };
    let nx = if X == 0 { q.code.inputs } else { X };
    let ny = if Y == 0 { q.code.outputs } else { Y };
    // SAFETY: This shim and the input layout come from the same verified
    // callee.
    let x = unsafe { std::slice::from_raw_parts(input, nx) };
    let h = x.iter().fold(0u64, |h, &v| h.rotate_left(11) ^ v);
    let stride = 1 + nx + ny;
    let slot = (h.wrapping_mul(0x9e3779b97f4a7c15) >> (64 - CACHE_BITS)) as usize * stride;
    let row = &mut q.cache[slot..slot + stride];
    if row[0] == 0 || &row[1..1 + nx] != x {
        if q.code.entry.is_some() {
            q.pending.push(Pending { destination, slot });
            q.data.extend_from_slice(x);
            return;
        }
        let zero = 0u64;
        let args = [std::ptr::from_ref(&zero).cast::<u8>(), input.cast::<u8>()];
        // SAFETY: The first parameter is an unused 64-bit bus. The owning
        // block guarantees this pure callee and scratch size match the ABI.
        let status = unsafe {
            (q.code.scalar)(
                args.as_ptr(),
                row[1 + nx..].as_mut_ptr().cast(),
                q.scratch.as_mut_ptr().cast(),
                &mut q.context.raw_context(),
            )
        };
        assert_eq!(status, 0, "pure scalar callee produced an effect");
        row[0] = 1;
        row[1..1 + nx].copy_from_slice(x);
    }
    // SAFETY: The instance cache is disjoint from all next-state storage.
    unsafe { std::ptr::copy_nonoverlapping(row[1 + nx..].as_ptr(), destination, ny) }
}

impl Queue<'_> {
    /// Resolve every pending call before committing the clock. Transposed
    /// scratch is initialized once. Incomplete batches ignore the unused lanes.
    pub(super) fn finish(&mut self) {
        let Some(entry) = self.code.entry else { return };
        if self.pending.is_empty() {
            return;
        }
        let nx = self.code.inputs;
        let ny = self.code.outputs;
        let lanes = if self.code.columns { 64 } else { 4 };
        for (requests, data) in self.pending.chunks(lanes).zip(self.data.chunks(lanes * nx)) {
            if self.code.columns {
                let (x, y) = self.planes.split_at_mut(nx);
                for (i, words) in data.chunks_exact(nx).enumerate() {
                    for (v, &word) in x.iter_mut().zip(words) {
                        v[i] = word
                    }
                }
                for v in x.iter_mut() {
                    transpose(v)
                }
                // SAFETY: This entry uses 64 u64 columns per word. Both
                // initialized arrays have the exact size required by the entry.
                unsafe { entry(x.as_ptr().cast(), y.as_mut_ptr().cast()) }
                for v in y.iter_mut() {
                    transpose(v)
                }
            } else {
                let (x, y) = self.vectors.split_at_mut(nx);
                for (i, words) in data.chunks_exact(nx).enumerate() {
                    for (v, &word) in x.iter_mut().zip(words) {
                        v[i] = word as u32;
                        v[i + 4] = (word >> 32) as u32;
                    }
                }
                // SAFETY: The four-lane entry uses two vectors per word.
                unsafe { entry(x.as_ptr().cast(), y.as_mut_ptr().cast()) }
            }
            for (i, (req, words)) in requests.iter().zip(data.chunks_exact(nx)).enumerate() {
                let row = &mut self.cache[req.slot..req.slot + 1 + nx + ny];
                row[0] = 1;
                row[1..1 + nx].copy_from_slice(words);
                let out = &mut row[1 + nx..];
                if self.code.columns {
                    for (word, plane) in out.iter_mut().zip(&self.planes[nx..]) {
                        *word = plane[i];
                    }
                } else {
                    for (word, v) in out.iter_mut().zip(&self.vectors[nx..]) {
                        *word = u64::from(v[i]) | (u64::from(v[i + 4]) << 32);
                    }
                }
                // SAFETY: The submission contract keeps each distinct
                // next-state window writable until this finish call.
                unsafe { std::ptr::copy_nonoverlapping(out.as_ptr(), req.destination, ny) }
            }
        }
        self.pending.clear();
        self.data.clear();
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::PirFunctionCompiler;
    use xlsynth_pir::ir_parser::Parser;
    use xlsynth_pir::{IrBits, IrValue};

    /// Exercise arithmetic over the same mixed-width fields, packed through
    /// 32-bit boundaries, in both native batch representations.
    fn compare_batches(wide: bool) {
        let low = "p, d, v, eq, ne, lt, le, ge, gt, any, all, l, h, z, i, j, k, r, t";
        let (width, mode, fields) = if wide {
            (
                128,
                "simd",
                format!("v, p, d, eq, ne, lt, le, ge, gt, any, all, l, h, z, i, j, k, r, t, {low}"),
            )
        } else {
            (64, "columns", low.to_owned())
        };
        let source = format!(
            r#"package example

top fn mixed(q: bits[64] id=1, x: bits[128] id=2) -> bits[{width}] {{
  a: bits[13] = bit_slice(x, start=17, width=13, id=3)
  b: bits[13] = bit_slice(x, start=99, width=13, id=4)
  c: bits[17] = bit_slice(x, start=34, width=17, id=5)
  ex: bits[17] = sign_ext(a, new_bit_count=17, id=6)
  d: bits[17] = sub(c, ex, id=7)
  p: bits[13] = umul(a, b, id=8)
  eq: bits[1] = eq(a, b, id=9)
  ne: bits[1] = ne(a, b, id=10)
  lt: bits[1] = ult(a, b, id=11)
  le: bits[1] = ule(a, b, id=12)
  ge: bits[1] = uge(a, b, id=13)
  gt: bits[1] = ugt(a, b, id=14)
  any: bits[1] = or_reduce(a, id=15)
  all: bits[1] = and_reduce(b, id=16)
  l: bits[1] = bit_slice(x, start=0, width=1, id=17)
  h: bits[1] = bit_slice(x, start=127, width=1, id=18)
  z: bits[1] = not(l, id=19)
  i: bits[1] = nand(l, h, id=20)
  j: bits[1] = nor(l, h, id=21)
  k: bits[1] = xor(lt, h, id=22)
  r: bits[1] = or(any, h, id=23)
  t: bits[1] = and(all, l, id=24)
  s: bits[18] = concat(h, d, id=25)
  n: bits[18] = neg(s, id=26)
  m: bits[18] = zero_ext(p, new_bit_count=18, id=27)
  u: bits[18] = add(m, s, id=28)
  v: bits[18] = sel(k, cases=[u, n], id=29)
  ret y: bits[{width}] = concat({fields}, id=30)
}}
"#
        );
        let package = Parser::new(&source).parse_and_verify_package().unwrap();
        let f = package.get_fn("mixed").unwrap();
        let scalar = PirFunctionCompiler::compile(f).unwrap();
        let code =
            QueueCode::compile(f, scalar.entrypoint, scalar.scratch_byte_count(), 129).unwrap();
        assert_eq!(code.mode(), mode);
        let mut q = code.instance();
        let mut seed = 0x10934u64;
        for size in [129, 1, 3, 4, 5, 63, 64, 65, 0] {
            let mut expected = Vec::new();
            let mut results = vec![[0u64; 2]; size];
            for (i, out) in results.iter_mut().enumerate() {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                // Every third pair hashes to zero. Other keys repeat across
                // finishes, giving a mix of immediate hits and deferred misses.
                let input = match i % 6 {
                    0 | 3 => [seed, seed.rotate_left(11)],
                    1 => [0, 0],
                    2 => [u64::MAX, u64::MAX],
                    4 => [u64::MAX, 0],
                    _ => [!seed, seed],
                };
                let bytes = [input[0].to_le_bytes(), input[1].to_le_bytes()].concat();
                let bits = IrBits::from_le_bytes(128, &bytes).unwrap();
                let y = scalar
                    .run_ir_values(&[IrValue::u64(0), IrValue::Bits(bits)])
                    .unwrap();
                expected.push(y);
                // SAFETY: Each submit samples two words immediately. The
                // destinations remain disjoint and stable through finish.
                unsafe {
                    (code.submit())(&mut q, input.as_ptr(), out.as_mut_ptr());
                }
            }
            q.finish();
            for (got, want) in results.iter().zip(expected) {
                assert_eq!(&got[..width / 64], want.as_bits().unwrap().limbs());
            }
        }
    }

    #[test]
    fn columns_match_scalar_on_partial_batches_and_cache_collisions() {
        compare_batches(false);
    }

    #[test]
    fn simd_matches_scalar_on_partial_batches_and_cache_collisions() {
        compare_batches(true);
    }
}
