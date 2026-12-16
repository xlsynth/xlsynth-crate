// SPDX-License-Identifier: Apache-2.0

//! Checks the exported import tree against the source files, including modules
//! that might otherwise go missing when a new block is added.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::Path;

use xlsynth_bx_stdlib::{export_sources, modules_dir};

fn file_names(dir: &Path) -> io::Result<BTreeSet<OsString>> {
    fs::read_dir(dir)?
        .map(|entry| entry.map(|file| file.file_name()))
        .collect()
}

#[test]
fn export_writes_all_modules_directly_into_output_dir() -> io::Result<()> {
    let output = tempfile::tempdir()?;
    export_sources(output.path())?;

    let expected = file_names(modules_dir())?;
    assert_eq!(file_names(output.path())?, expected);
    for name in expected {
        assert_eq!(
            fs::read_to_string(output.path().join(&name))?,
            fs::read_to_string(modules_dir().join(&name))?,
            "wrong contents for {name:?}",
        );
    }
    Ok(())
}

#[test]
fn export_rejects_unrelated_files_before_writing_any_sources() -> io::Result<()> {
    let output = tempfile::tempdir()?;
    let existing = output.path().join("README");
    fs::write(&existing, "local notes")?;

    let error = export_sources(output.path()).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::DirectoryNotEmpty);
    assert_eq!(
        file_names(output.path())?,
        BTreeSet::from([OsString::from("README")])
    );
    assert_eq!(fs::read_to_string(existing)?, "local notes");
    Ok(())
}
