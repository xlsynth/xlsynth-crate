// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use std::fs;
use std::process::Command;
use xlsynth_pir::ir::IrFormat;
use xlsynth_pir::ir_parser::Parser;

const BLOCK: &str = r#"block carry(x: bits[8], y: bits[8], cin: bits[1], cout: bits[1]) {
  x: bits[8] = input_port(name=x, id=1)
  y: bits[8] = input_port(name=y, id=2)
  cin: bits[1] = input_port(name=cin, id=3)
  r: bits[1] = ext_carry_out(x, y, cin, id=4)
  cout: () = output_port(r, name=cout, id=5)
}"#;

#[test]
fn block_text_diff_compares_matching_formats_and_preserves_input_copies() -> Result<()> {
    let source = format!("package arithmetic\n\ntop {BLOCK}\n");
    let package = Parser::new(&source).parse_and_verify_package()?;
    let block = package.get_top_block().unwrap();
    for (flags, format) in [
        (&[][..], IrFormat::Pir),
        (
            &["--ir-format=xls-compatible"][..],
            IrFormat::XLS_COMPATIBLE,
        ),
    ] {
        let dir = tempfile::tempdir()?;
        fs::write(dir.path().join("input.ir"), &source)?;
        let output = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
            .current_dir(dir.path())
            .args([
                "ir-localized-eco",
                "input.ir",
                "input.ir",
                "--output_dir=out",
                "--compute-text-diff=true",
            ])
            .args(flags)
            .output()?;
        anyhow::ensure!(
            output.status.success(),
            "{flags:?}: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let out = dir.path().join("out");
        let report: serde_json::Value =
            serde_json::from_slice(&fs::read(out.join("eco_report.json"))?)?;
        assert_eq!(report["text_edit_distance_old_to_patched"], 0, "{flags:?}");
        assert_eq!(fs::read_to_string(out.join("old.ir"))?, BLOCK);
        assert_eq!(fs::read_to_string(out.join("new.ir"))?, BLOCK);
        assert_eq!(
            fs::read_to_string(out.join("patched_old.block.ir"))?,
            block.emit_ir(format, false)?
        );
    }
    Ok(())
}
