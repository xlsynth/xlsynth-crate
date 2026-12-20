// SPDX-License-Identifier: Apache-2.0

//! Analyses, pattern matching and transformations for XLS PIR.

pub mod analysis;
pub mod ir_cost;
pub mod ir_match;
pub mod ir_query;
pub mod ir_rewrite;
mod optimizer;
pub mod passes;

#[cfg(test)]
mod test_utils;

pub use optimizer::{
    AugOptMode, AugOptOptions, AugOptRewriteStats, AugOptRunResult, run_aug_opt_over_ir_text,
    run_aug_opt_over_ir_text_with_stats,
};
