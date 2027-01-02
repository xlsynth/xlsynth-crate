// SPDX-License-Identifier: Apache-2.0

//! Backend-supplied costs for local regions and whole PIR functions.

use xlsynth_pir::ir::{self, NodeRef};

/// Ignores floating-point noise when comparing delays from the same model.
const DELAY_COMPARISON_TOLERANCE: f64 = 1e-9;

/// Estimated area and delay of a region or function in a backend's cost model.
///
/// Compare values from the same evaluator: evaluators define the units and
/// which operations contribute to the estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IrCost {
    pub area: usize,
    /// Finite, nonnegative delay in the evaluator's model.
    pub delay: f64,
}

impl IrCost {
    /// Requires a strict improvement with a 1e-9 absolute delay tolerance.
    pub fn is_pareto_improvement_on(self, other: Self) -> bool {
        if !self.delay.is_finite()
            || !other.delay.is_finite()
            || self.delay < 0.0
            || other.delay < 0.0
        {
            return false;
        }
        let delay_change = self.delay - other.delay;
        self.area <= other.area
            && delay_change <= DELAY_COMPARISON_TOLERANCE
            && (self.area < other.area || delay_change < -DELAY_COMPARISON_TOLERANCE)
    }
}

/// A borrowed region of a PIR function with an explicit input/output boundary.
///
/// Inputs are distinct, independent values regardless of how the function
/// defines them. Each interior node appears once, after all its operands,
/// and cannot also be an input. Outputs can refer to inputs or interior
/// nodes. Unused inputs and repeated outputs are allowed.
#[derive(Clone, Copy, Debug)]
pub struct IrRegion<'a> {
    /// Contains the node payloads and types referenced by this region.
    pub function: &'a ir::Fn,
    /// Interior nodes in dependency order, excluding the inputs.
    pub nodes: &'a [NodeRef],
    /// Independent inputs in interface order.
    pub inputs: &'a [NodeRef],
    /// Output values in interface order, most significant first when
    /// concatenated.
    pub outputs: &'a [NodeRef],
}

/// Estimates the cost of the listed nodes with inputs treated as leaves.
/// Other logic and loads in the containing function must not affect the cost.
pub trait RegionCostEvaluator {
    fn estimate(&mut self, region: &IrRegion<'_>) -> Result<IrCost, String>;
}

/// Cost model for the augmented optimization pipeline.
///
/// Constant-shift choices compare isolated regions. Priority-result fusion
/// and low-bit nonzero simplification compare complete functions so their
/// costs include sharing and fanout outside the rewritten expression.
/// Sum equality estimates a small function holding only the comparison.
pub trait AugOptCostEvaluator: RegionCostEvaluator {
    fn estimate_function(&mut self, f: &ir::Fn) -> Result<IrCost, String>;
}

/// Apply a complete candidate atomically. Both estimates are made even when
/// the first fails, matching the evaluation order of the two function passes.
pub(crate) fn apply_if_profitable(
    f: &mut ir::Fn,
    candidate: ir::Fn,
    rewrites: usize,
    estimate: &mut impl FnMut(&ir::Fn) -> Result<IrCost, String>,
) -> usize {
    let (Ok(old), Ok(new)) = (estimate(f), estimate(&candidate)) else {
        return 0;
    };
    if !new.is_pareto_improvement_on(old) {
        return 0;
    }
    *f = candidate;
    rewrites
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pareto_comparison_tolerates_delay_noise_without_counting_it_as_a_win() {
        let incumbent = IrCost {
            area: 10,
            delay: 5.0,
        };
        for delay_change in [0.0, -0.5e-9, 0.5e-9] {
            let candidate = IrCost {
                delay: incumbent.delay + delay_change,
                ..incumbent
            };
            assert!(!candidate.is_pareto_improvement_on(incumbent));
            assert!(
                IrCost {
                    area: 9,
                    ..candidate
                }
                .is_pareto_improvement_on(incumbent)
            );
        }
        let faster = IrCost {
            delay: incumbent.delay - 2e-9,
            ..incumbent
        };
        assert!(faster.is_pareto_improvement_on(incumbent));
        assert!(!IrCost { area: 11, ..faster }.is_pareto_improvement_on(incumbent));
        assert!(
            !IrCost {
                area: 9,
                delay: incumbent.delay + 2e-9,
            }
            .is_pareto_improvement_on(incumbent)
        );
    }

    #[test]
    fn pareto_comparison_rejects_invalid_delays_from_either_estimate() {
        let valid = IrCost {
            area: 10,
            delay: 5.0,
        };
        for delay in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1e-12] {
            assert!(!IrCost { area: 9, delay }.is_pareto_improvement_on(valid));
            assert!(!valid.is_pareto_improvement_on(IrCost { area: 11, delay }));
        }
    }
}
