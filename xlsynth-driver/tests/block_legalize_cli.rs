// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::Path;
use std::process::Command;

use anyhow::{Result, bail};
use xlsynth_pir::ir_parser::Parser;

const FEEDBACK: &str = r#"package feedback
block wire(d: bits[2], q: bits[2]) {
  d: bits[2] = input_port(name=d, id=1)
  q: () = output_port(d, name=q, id=2)
}
top block root(seed: bits[1], result: bits[2]) {
  instantiation u(block=wire, kind=block)
  seed: bits[1] = input_port(name=seed, id=3)
  q: bits[2] = instantiation_output(instantiation=u, port_name=q, id=4)
  low: bits[1] = bit_slice(q, start=0, width=1, id=5)
  driver: bits[2] = concat(low, seed, id=6)
  drive: () = instantiation_input(driver, instantiation=u, port_name=d, id=7)
  result: () = output_port(q, name=result, id=8)
}
"#;

#[test]
fn legalized_output_is_accepted_by_block2fn() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    fs::write(path.join("in.ir"), FEEDBACK)?;
    let flat = run(path, &["block-legalize", "in.ir"])?;
    let package = Parser::new(&flat).parse_and_verify_package()?;
    let top = package.get_top_block().unwrap();
    assert_eq!(top.name, "root");
    assert!(top.instantiations.is_empty());

    fs::write(path.join("flat.ir"), flat)?;
    let output = run(path, &["block2fn", "--block_ir", "flat.ir"])?;
    let package = Parser::new(&output).parse_and_verify_package()?;
    assert_eq!(package.get_top_fn().unwrap().name, "root");
    Ok(())
}

#[test]
fn explicit_top_selects_an_unmarked_hierarchy() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    fs::write(path.join("in.ir"), FEEDBACK.replace("top block", "block"))?;
    let error = run(path, &["block-legalize", "in.ir"]).unwrap_err();
    assert!(error.to_string().contains("--top"), "{error}");
    let output = run(path, &["block-legalize", "in.ir", "--top", "wire"])?;
    let package = Parser::new(&output).parse_and_verify_package()?;
    assert_eq!(package.get_top_block().unwrap().name, "wire");
    Ok(())
}

/// Run the driver and check that errors leave stdout empty.
fn run(path: &Path, args: &[&str]) -> Result<String> {
    let output = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
        .current_dir(path)
        .args(args)
        .output()?;
    if !output.status.success() {
        assert!(output.stdout.is_empty());
        bail!("{}", String::from_utf8_lossy(&output.stderr));
    }
    Ok(String::from_utf8(output.stdout)?)
}
