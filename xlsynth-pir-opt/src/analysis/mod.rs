// SPDX-License-Identifier: Apache-2.0

//! Facts about values, users and subgraphs in PIR.

use std::fmt;
use xlsynth_pir::ValueError;

pub mod demanded_bits;
pub mod ir_annotate_ranges;
pub mod ir_bool_cones;
pub mod ir_fn_cone_extract;
pub mod ir_fn_mffcs;
pub mod ir_range_info;
pub mod known_bits;
pub mod range_analysis;

/// An invalid graph, type, or requested combination of abstract values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalysisError(pub(crate) String);

impl AnalysisError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for AnalysisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AnalysisError {}

impl From<ValueError> for AnalysisError {
    fn from(error: ValueError) -> Self {
        Self(error.to_string())
    }
}

impl From<String> for AnalysisError {
    fn from(error: String) -> Self {
        Self(error)
    }
}
