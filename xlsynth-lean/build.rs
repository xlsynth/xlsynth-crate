// SPDX-License-Identifier: Apache-2.0

//! Ship the same tactic modules to an installed driver that Lake sees in
//! the checkout. Lean imports determine which of them a proof uses.

use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

fn collect_modules(dir: &Path, paths: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let path = entry.path();
        if kind.is_dir() {
            collect_modules(&path, paths)?;
        } else if kind.is_file() && path.extension().is_some_and(|ext| ext == "lean") {
            paths.push(path);
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let root = Path::new("lean");
    let mut paths = vec![root.join("XlsynthTactics.lean")];
    // Watch the directory too, so adding or removing a module rebuilds the
    // list.
    println!("cargo:rerun-if-changed=lean/XlsynthTactics");
    println!("cargo:rerun-if-changed=lean/XlsynthTactics.lean");
    collect_modules(&root.join("XlsynthTactics"), &mut paths)?;
    paths.sort();

    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    let mut file = fs::File::create(out.join("tactics.rs"))?;
    writeln!(file, "&[")?;
    for path in paths {
        let relative = path
            .strip_prefix(root)
            .unwrap()
            .to_str()
            .expect("UTF-8 module path");
        writeln!(
            file,
            "({relative:?}, include_bytes!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/lean/\", {relative:?}))),"
        )?;
    }
    writeln!(file, "]")
}
