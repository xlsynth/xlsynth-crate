// SPDX-License-Identifier: Apache-2.0

//! Classify and resolve directed assignments before binding input pins.

use super::{BitConnections, Interner};
use crate::netlist::connectivity::directed::resolve_dense;
use crate::netlist::normalized::{BitExpr, BitSource, NormalizedAssign, NormalizedNetlistModule};
use crate::netlist::parse::Net;
use anyhow::{Result, anyhow};

/// Direct sources by destination bit and expressions to check once loads are
/// known.
pub(crate) struct AssignSourceAnalysis<'a> {
    pub(crate) bit_sources: Vec<Option<BitSource>>,
    unsupported: Vec<&'a NormalizedAssign>,
}

/// Classifies continuous assigns into direct bit sources and
/// unsupported sources that may still be harmless if they are unused.
pub(crate) fn analyze_assign_sources<'a>(
    normalized: &'a NormalizedNetlistModule<'_>,
    nets: &[Net],
    interner: &Interner,
) -> Result<AssignSourceAnalysis<'a>> {
    let mut sources = vec![None; normalized.bit_count()];
    let mut unsupported = Vec::new();
    for assign in &normalized.assigns {
        if let Some(rhs_sources) = supported_assign_bit_sources(assign.rhs_bits.as_slice()) {
            for (lhs_bit_idx, rhs_source) in assign.lhs_bits.iter().copied().zip(rhs_sources) {
                if sources[lhs_bit_idx.index()].is_some() {
                    let bit_name = normalized.render_bit(lhs_bit_idx, nets, interner);
                    return Err(anyhow!(
                        "net bit '{}' has multiple continuous assign drivers; wired multi-driver nets are unsupported in basic STA",
                        bit_name
                    ));
                }
                sources[lhs_bit_idx.index()] = Some(rhs_source);
            }
        } else {
            unsupported.push(assign);
        }
    }
    Ok(AssignSourceAnalysis {
        bit_sources: sources,
        unsupported,
    })
}

/// Returns supported zero-delay assign bit sources, or `None` for unsupported
/// expression shapes.
fn supported_assign_bit_sources(rhs_bits: &[BitExpr]) -> Option<Vec<BitSource>> {
    rhs_bits
        .iter()
        .map(|bit| match bit {
            BitExpr::Source(source) => Some(*source),
            BitExpr::Not(_) | BitExpr::And(_, _) | BitExpr::Or(_, _) | BitExpr::Xor(_, _) => None,
        })
        .collect()
}

impl AssignSourceAnalysis<'_> {
    /// Rejects unsupported continuous assigns only when they drive a load or
    /// module output.
    pub(super) fn check_live(
        &self,
        bits: &[BitConnections],
        normalized: &NormalizedNetlistModule<'_>,
        nets: &[Net],
        interner: &Interner,
    ) -> Result<()> {
        if self.unsupported.is_empty() {
            return Ok(());
        }
        let mut live: Vec<bool> = bits.iter().map(|b| b.has_load || b.output).collect();
        let mut changed = true;
        while changed {
            changed = false;
            for (bit_idx, source) in self.bit_sources.iter().enumerate() {
                if !live[bit_idx] {
                    continue;
                }
                let Some(BitSource::Bit(source_bit)) = source else {
                    continue;
                };
                if !live[source_bit.index()] {
                    live[source_bit.index()] = true;
                    changed = true;
                }
            }
        }
        for assign in &self.unsupported {
            let live_names: Vec<_> = assign
                .lhs_bits
                .iter()
                .filter(|bit| live[bit.index()])
                .map(|bit| normalized.render_bit(*bit, nets, interner))
                .collect();
            if !live_names.is_empty() {
                return Err(anyhow!(
                    "basic STA only supports literal, alias, slice, or concat continuous assigns for live bits; unsupported assign to '{}' drives live bit(s): {}",
                    assign.rendered_lhs,
                    live_names.join(", ")
                ));
            }
        }
        Ok(())
    }
}

pub(crate) fn canonicalize_pin_bit_source(
    source: BitSource,
    resolved_sources: &[BitSource],
) -> BitSource {
    match source {
        BitSource::Bit(bit) => resolved_sources[bit.index()],
        BitSource::Literal(_) | BitSource::Unknown => source,
    }
}

/// Resolves zero-delay continuous-assign aliases once for all input lookups.
pub(crate) fn resolve_timing_sources(
    assign_sources: &[Option<BitSource>],
    normalized: &NormalizedNetlistModule<'_>,
    nets: &[Net],
    interner: &Interner,
) -> Result<Vec<BitSource>> {
    resolve_dense(assign_sources).map_err(|bit| {
        anyhow!(
            "continuous assign aliases contain a cycle involving net bit '{}'",
            normalized.render_bit(bit, nets, interner)
        )
    })
}
