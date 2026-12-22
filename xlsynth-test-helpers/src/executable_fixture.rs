// SPDX-License-Identifier: Apache-2.0

use std::fs::{File, Permissions};
use std::io::{self, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

/// Writes a script with mode `0755` to a test-owned path and waits for the
/// writer's exclusive lock to be released.
///
/// Use this when a Unix test creates a fake tool and then spawns it. A
/// concurrent fork can inherit the writable descriptor and cause the spawn
/// to fail with `ETXTBSY` even after the creating thread has closed the file.
pub fn write_executable_fixture(path: &Path, contents: &str) -> io::Result<()> {
    let mut writer = File::create(path)?;
    writer.lock()?;
    writer.write_all(contents.as_bytes())?;
    writer.set_permissions(Permissions::from_mode(0o755))?;
    // The exclusive flock follows the open file description across fork.
    // Leave it locked so the reader waits for every copy of the writer to
    // close. See https://github.com/rust-lang/rust/issues/114554.
    drop(writer);
    File::open(path)?.lock_shared()
}
