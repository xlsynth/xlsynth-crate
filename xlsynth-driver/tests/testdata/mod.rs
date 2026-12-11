// SPDX-License-Identifier: Apache-2.0

use std::path::{Path, PathBuf};

/// Resolves a read-only fixture independently of the test process's working
/// directory.
pub(crate) fn path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/testdata")
        .join(relative)
}
