// SPDX-License-Identifier: Apache-2.0

use cranelift_codegen::ir::{Opcode, types};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir_compiler::{PirFunctionCompiler, lower_to_clif};

/// Include both full SIMD chunks and tails. The identity operation allows
/// exact aliasing. Verify the stronger load-before-store invariant in CLIF.
#[test]
fn fixed_size_copies_preload_all_chunks() -> Result<(), Box<dyn std::error::Error>> {
    for bytes in [15, 16, 17, 31, 32, 33, 48, 79, 112, 127, 128, 129] {
        let ir = format!(
            r#"package test

fn f(x: bits[8][{bytes}] id=1) -> bits[8][{bytes}] {{
  ret result: bits[8][{bytes}] = identity(x, id=2)
}}
"#
        );
        let package = Parser::new(&ir)
            .parse_and_validate_package()
            .map_err(|e| e.to_string())?;
        let f = package.get_fn("f").unwrap();
        let clif = lower_to_clif(f)?;
        let entry = clif.entry_function();
        let mut saw_store = false;
        let mut calls = 0;
        let mut vectors = 0;
        for block in entry.layout.blocks() {
            for inst in entry.layout.block_insts(block) {
                match entry.dfg.insts[inst].opcode() {
                    Opcode::Load => {
                        assert!(!saw_store);
                        let value = entry.dfg.first_result(inst);
                        if entry.dfg.value_type(value) == types::I8X16 {
                            vectors += 1;
                        }
                    }
                    Opcode::Store => saw_store = true,
                    Opcode::Call => calls += 1,
                    _ => {} // Pointer arithmetic and ABI setup do not access the data.
                }
            }
        }
        assert_eq!(calls, usize::from(bytes > 128));
        assert_eq!(vectors, if bytes <= 128 { bytes / 16 } else { 0 });
        let compiler = PirFunctionCompiler::compile(f)?;
        let mut source = (0..bytes as u8).collect::<Vec<_>>();
        let expected = source.clone();
        let mut output = vec![0xa5; bytes + 2];
        let base = source.as_mut_ptr();
        // SAFETY: byte arrays permit unaligned access and both regions have
        // the requested size. The second call is an exact identity alias.
        unsafe {
            compiler.run_native(&[base], output.as_mut_ptr().add(1))?;
            compiler.run_native(&[base], base)?;
        }
        assert_eq!(&output[1..=bytes], &expected);
        assert_eq!((output[0], output[bytes + 1]), (0xa5, 0xa5));
        assert_eq!(source, expected);
    }
    Ok(())
}

/// Repeating one row exercises the code-size cutoff without constructing
/// a large number of PIR operations.
#[test]
fn large_functions_stop_expanding_row_copies() -> Result<(), Box<dyn std::error::Error>> {
    let rows = ["x"; 128].join(", ");
    let ir = format!(
        r#"package test
fn f(x: bits[8][128] id=1) -> bits[8][128][128] {{
  ret result: bits[8][128][128] = array({rows}, id=2)
}}
"#
    );
    let package = Parser::new(&ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let clif = lower_to_clif(package.get_fn("f").unwrap())?;
    let entry = clif.entry_function();
    let calls = entry
        .layout
        .blocks()
        .flat_map(|block| entry.layout.block_insts(block))
        .filter(|&inst| entry.dfg.insts[inst].opcode() == Opcode::Call)
        .count();
    // Some rows are copied inline and others use a libcall. Ignore a possible
    // final whole-result copy.
    assert!(
        (2..128).contains(&calls),
        "expected mixed copies, got {calls} calls"
    );
    Ok(())
}
