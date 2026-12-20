// SPDX-License-Identifier: Apache-2.0

//! Shared error type for numerical graph analyses.

use std::fmt;
use xlsynth_pir::ValueError;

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
