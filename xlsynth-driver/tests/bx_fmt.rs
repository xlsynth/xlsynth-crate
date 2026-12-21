// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::io::{self, Write};
use std::process::{Command, Stdio};

const PACKED: &str = "struct Point{x:u8,y:u8,}";
const FORMATTED: &str = "struct Point {\n  x: u8,\n  y: u8,\n}\n";

fn driver() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"));
    cmd.arg("bx-fmt")
        .env_remove("RUST_LOG")
        .env("NO_COLOR", "1");
    cmd
}

#[test]
fn stdout_check_and_update() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("point.bx");
    fs::write(&file, PACKED)?;
    let result = driver().arg(&file).output()?;
    assert!(result.status.success(), "{result:?}");
    assert_eq!(result.stdout, FORMATTED.as_bytes());
    assert_eq!(fs::read_to_string(&file)?, PACKED);

    let check = driver().arg("--check").arg(&file).output()?;
    assert!(!check.status.success());
    assert!(check.stdout.is_empty());
    assert_eq!(
        check.stderr,
        format!(
            "xlsynth-driver: bx-fmt: would reformat {}\n",
            file.display()
        )
        .as_bytes()
    );
    assert_eq!(fs::read_to_string(&file)?, PACKED);

    let updated = driver().arg("--in-place").arg(&file).output()?;
    assert!(updated.status.success(), "{updated:?}");
    assert!(updated.stdout.is_empty());
    assert_eq!(fs::read_to_string(&file)?, FORMATTED);
    let clean = driver().arg("--check").arg(&file).output()?;
    assert!(clean.status.success(), "{clean:?}");
    assert!(clean.stdout.is_empty());
    Ok(())
}

#[test]
fn rejects_invalid_batch_before_writing() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let good = dir.path().join("good.bx");
    let bad = dir.path().join("bad.bx");
    fs::write(&good, PACKED)?;
    fs::write(&bad, "struct Incomplete {")?;
    let result = driver().arg("--in-place").arg(&good).arg(&bad).output()?;
    assert!(!result.status.success());
    assert_eq!(fs::read_to_string(&good)?, PACKED);
    assert_eq!(fs::read_to_string(&bad)?, "struct Incomplete {");
    for args in [["--in-place", "-"], ["--check", "--in-place"]] {
        assert!(!driver().args(args).arg(&good).output()?.status.success());
    }
    assert_eq!(fs::read_to_string(&good)?, PACKED);
    Ok(())
}

#[test]
fn stdin_to_stdout() -> io::Result<()> {
    let mut child = driver()
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    child.stdin.take().unwrap().write_all(PACKED.as_bytes())?;
    let result = child.wait_with_output()?;
    assert!(result.status.success(), "{result:?}");
    assert_eq!(result.stdout, FORMATTED.as_bytes());
    Ok(())
}

/// Exercise multi-file replacement and idempotence on the shipped library.
#[test]
fn formatted_stdlib_passes_check() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    xlsynth_bx_stdlib::export_sources(dir.path())?;
    let mut files = Vec::new();
    for entry in fs::read_dir(dir.path())? {
        let path = entry?.path();
        if path.extension().is_some_and(|ext| ext == "bx") {
            files.push(path);
        }
    }
    assert!(!files.is_empty());
    files.sort();
    for mode in ["--in-place", "--check"] {
        let result = driver().arg(mode).args(&files).output()?;
        assert!(result.status.success(), "{result:?}");
        assert!(result.stdout.is_empty());
    }
    Ok(())
}
