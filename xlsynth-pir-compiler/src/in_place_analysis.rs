// SPDX-License-Identifier: Apache-2.0

//! Analyze storage lifetimes and decide which operations can overwrite an
//! operand. No physical offsets are assigned here.

use std::collections::HashMap;

use crate::fused_graph::{FusedGraph, FusedOp, FusedOpRef};
use crate::{BufferRequirements, CallScratchPlan, CompilerError, NativeValueLayout};

/// Storage lifetime through all aliases, plus selects that could consume
/// one of their arms instead of continuing to borrow it.
pub(super) struct Liveness {
    last: Vec<usize>,
    consuming_select: HashMap<FusedOpRef, usize>,
}

impl Liveness {
    /// At a select, ignore only the borrow through that select itself.
    /// An earlier projection of the same value can still have a later reader.
    fn overwrite_sources(&self, op: FusedOp<'_>, pos: usize) -> impl Iterator<Item = FusedOpRef> {
        op.overwrite_choices()
            .into_iter()
            .flatten()
            .filter(move |source| self.consuming_select.get(source) == Some(&pos))
    }
}

/// Propagate end positions through views without enumerating possible owners.
/// Each operand edge is visited a constant number of times.
pub(super) fn analyze_liveness(graph: &FusedGraph<'_>, order: &[FusedOpRef]) -> Liveness {
    let mut last = vec![0; graph.len()];
    let mut consuming_select = HashMap::new();
    if let Some(ret) = graph.return_node() {
        // Blocks store each result immediately. A function loads its return
        // value after all scheduled effects and computations.
        last[ret.index] = order.len();
    }
    for (pos, &n) in order.iter().enumerate().rev() {
        let op = graph.op(n);
        last[n.index] = last[n.index].max(pos);
        for arg in op.operands() {
            last[arg.index] = last[arg.index].max(pos);
        }
        // The final direct use may be able to consume the arm. Record it
        // before extending the lifetime through the select's own readers.
        for arm in op.overwrite_choices().into_iter().flatten() {
            if last[arm.index] == pos {
                consuming_select.insert(arm, pos);
            }
        }
        for arg in op.borrowed_operands() {
            if let Some(&select) = consuming_select.get(&arg)
                && pos < select
                && last[n.index] > select
            {
                // A different, earlier view survives the proposed overwrite.
                consuming_select.remove(&arg);
            }
            last[arg.index] = last[arg.index].max(last[n.index]);
        }
    }
    Liveness {
        last,
        consuming_select,
    }
}

/// A projection can borrow a subarray of one scratch allocation. To allow
/// a write through a view, every alternative must have the same owner.
fn view_owner(op: FusedOp<'_>, owners: &[Option<FusedOpRef>]) -> Option<FusedOpRef> {
    let mut inputs = op.storage_sources().into_iter();
    let owner = owners[inputs.next()?.index]?;
    inputs
        .all(|arg| owners[arg.index] == Some(owner))
        .then_some(owner)
}

/// Storage requirements indexed by node, before scratch offsets are assigned.
pub(super) struct ReusePlan {
    /// Updates that consume an operand inherit its address.
    pub reuse: HashMap<FusedOpRef, FusedOpRef>,
    /// Only the first producer in a reuse chain needs a slot.
    pub slots: Vec<Option<BufferRequirements>>,
    /// Each slot remains live through the last read of its entire chain.
    pub last_reads: Vec<usize>,
}

/// The same overwrite test applies to an owned temporary or one version
/// of a register. The last read includes reads through all borrowed views.
fn dying_source(
    op: FusedOp<'_>,
    pos: usize,
    last: &[usize],
    owner: impl FnOnce(FusedOpRef) -> Option<FusedOpRef>,
) -> Option<FusedOpRef> {
    let source = op.in_place_update_operand()?;
    (last[owner(source)?.index] == pos).then_some(source)
}

/// One version of a register, linked back to its preceding version.
/// A chain of whole-value selects alone needs no special register storage.
#[derive(Clone, Copy)]
struct RegisterVersion {
    origin: FusedOpRef,
    previous: FusedOpRef,
    has_partial_write: bool,
}

/// Track complete same-register chains before assigning bank offsets. A
/// conditional overwrite can precede, follow or separate partial updates.
pub(super) struct RegisterChains(Vec<Option<RegisterVersion>>);

impl RegisterChains {
    /// For `a = update(sel(p, a, b), ...)`, prefer a even if both arms die
    /// at the select. This is a preference only. Bind checks the entire chain.
    pub fn find(graph: &FusedGraph<'_>, order: &[FusedOpRef], live: &Liveness) -> Self {
        // Follow last uses backwards from each register result. A later
        // update takes precedence over a store of the intermediate select.
        let mut destination = vec![None; graph.len()];
        for &result in graph.register_candidates.values() {
            destination[result.index] = Some((result, false));
        }
        for (pos, &n) in order.iter().enumerate().rev() {
            let Some((result, partial)) = destination[n.index] else {
                continue;
            };
            let op = graph.op(n);
            if let Some(source) = dying_source(op, pos, &live.last, Some) {
                destination[source.index] = Some((result, true));
            }
            for source in live.overwrite_sources(op, pos) {
                destination[source.index] = Some((result, partial));
            }
        }

        let mut versions = vec![None; graph.len()];
        for (pos, &n) in order.iter().enumerate() {
            let op = graph.op(n);
            versions[n.index] = if graph.is_register_candidate(n) {
                Some(RegisterVersion {
                    origin: n,
                    previous: n,
                    has_partial_write: false,
                })
            } else if let Some(source) = dying_source(op, pos, &live.last, Some) {
                versions[source.index].map(|v: RegisterVersion| RegisterVersion {
                    previous: source,
                    has_partial_write: true,
                    ..v
                })
            } else {
                live.overwrite_sources(op, pos)
                    .filter_map(|source| {
                        let v = versions[source.index]?;
                        Some(RegisterVersion {
                            previous: source,
                            ..v
                        })
                    })
                    .max_by_key(|v| {
                        let completes_chain =
                            destination[n.index].is_some_and(|(result, partial)| {
                                (partial || v.has_partial_write)
                                    && graph.register_candidates[&v.origin] == result
                            });
                        (completes_chain, v.has_partial_write)
                    })
            };
        }
        Self(versions)
    }

    /// Commit links only after proving the entire chain ends in its own bank.
    pub fn bind(
        &self,
        old: FusedOpRef,
        mut result: FusedOpRef,
        reuse: &mut HashMap<FusedOpRef, FusedOpRef>,
    ) -> bool {
        if !self.0[result.index].is_some_and(|v| v.origin == old && v.has_partial_write) {
            return false;
        }
        while result != old {
            let previous = self.0[result.index]
                .expect("complete register chain")
                .previous;
            reuse.insert(result, previous);
            result = previous;
        }
        true
    }
}

/// Choose scratch slots after excluding the updates already bound to registers.
pub(super) fn analyze(
    graph: &FusedGraph<'_>,
    order: &[FusedOpRef],
    calls: &HashMap<FusedOpRef, CallScratchPlan>,
) -> Result<ReusePlan, CompilerError> {
    let mut reuse = HashMap::new();
    let registers = graph.block().and_then(|b| b.schedule.as_ref());
    let local;
    let live = if let Some(schedule) = registers {
        &schedule.liveness
    } else {
        local = analyze_liveness(graph, order);
        &local
    };
    let mut last = live.last.clone();
    let mut slots = vec![None; graph.len()];
    // A destructive update starts a new lifetime on the same allocation.
    // This lets a chain consume a projection without losing its true owner.
    let mut owners = vec![None; graph.len()];
    for (pos, &n) in order.iter().enumerate() {
        if registers.is_some_and(|s| s.reuse.contains_key(&n)) {
            // Register-backed results must never become scratch owners.
            continue;
        }
        let op = graph.op(n);
        let layout = NativeValueLayout::from_type(op.ty())?;
        let bytes = layout.byte_count();
        if calls.contains_key(&n) {
            if bytes == 0 {
                continue;
            }
            if layout.as_scalar().is_some() {
                // A buffered scalar result is loaded into SSA before the next
                // call.
                last[n.index] = pos;
            }
        } else if graph.has_destination(n) || !op.needs_destination_buffer() {
            if !graph.has_destination(n) && layout.is_memory_backed() {
                owners[n.index] = view_owner(op, &owners);
                // A read-only select is already a cheap pointer choice. Only
                // overwrite a dying scratch arm to enable a later partial
                // update, and only if it owns the entire storage lifetime.
                if owners[n.index].is_none()
                    && bytes != 0
                    && op.overwrite_choices().is_some()
                    && let Some(&user) = order.get(last[n.index])
                    && !graph.has_destination(user)
                    && graph.op(user).in_place_update_operand() == Some(n)
                    && let Some(source) = live
                        .overwrite_sources(op, pos)
                        .find(|s| owners[s.index] == Some(*s))
                {
                    reuse.insert(n, source);
                    owners[n.index] = Some(n);
                }
            }
            continue;
        }
        if bytes != 0
            && let Some(source) = dying_source(op, pos, &last, |s| owners[s.index])
        {
            reuse.insert(n, source);
        } else {
            slots[n.index] = Some(BufferRequirements {
                byte_count: bytes,
                alignment: layout.alignment(),
            });
        }
        owners[n.index] = Some(n);
    }
    // Collapse each chain into its first allocation, which remains live
    // through the final use of the last update.
    for &n in order.iter().rev() {
        if let Some(source) = reuse.get(&n) {
            let owner = owners[source.index].expect("reused scratch has one owner");
            last[owner.index] = last[n.index];
        }
    }

    if let Some(schedule) = registers {
        reuse.extend(&schedule.reuse);
    }
    Ok(ReusePlan {
        reuse,
        slots,
        last_reads: last,
    })
}
