// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use xlsynth_pir::IrValue;
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir_compiler::PirFunctionCompiler;

#[test]
fn native_matches_dslx_including_signed_zeros_and_nan_payloads() {
    for (width, fraction, one, infinity) in [
        (32, 23, 0x3f80_0000_u64, 0x7f80_0000_u64),
        (64, 52, 0x3ff0_0000_0000_0000, 0x7ff0_0000_0000_0000),
    ] {
        let source = format!(
            r#"
            import float{width} as f;
            pub fn check(x: u{width}, y: u{width}) -> (u{width}, u{width}, u{width}) {{
                let a = f::unflatten(x);
                let b = f::unflatten(y);
                (f::flatten(f::add(a, b)), f::flatten(f::sub(a, b)), f::flatten(f::mul(a, b)))
            }}
        "#
        );
        let ir = xlsynth::convert_dslx_to_ir_text(&source, Path::new("ops.x"), &Default::default())
            .unwrap()
            .ir;
        let package = Parser::new(&ir).parse_package().unwrap();
        let name = "__ops__check";
        let standard = PirFunctionCompiler::compile_package_function(&package, name).unwrap();
        let native =
            PirFunctionCompiler::compile_package_function_with_native_apfloat(&package, name)
                .unwrap();
        assert!(native.scratch_byte_count() < standard.scratch_byte_count());

        let min = 1_u64 << fraction;
        let sign = 1_u64 << (width - 1);
        let cases = [
            0,
            1,
            min - 1,
            min,
            min + 1,
            one - 1,
            one,
            one + 1,
            infinity - 1,
            infinity,
            infinity + 1,
            infinity + min / 2 + 1,
        ];
        let signed = || cases.into_iter().flat_map(|bits| [bits, bits | sign]);
        for a in signed() {
            for b in signed() {
                let args = [a, b].map(|v| IrValue::make_ubits(width, v).unwrap());
                assert_eq!(
                    native.run_ir_values(&args).unwrap(),
                    standard.run_ir_values(&args).unwrap(),
                    "f{width} x={a:#x} y={b:#x}"
                );
            }
        }
    }
}

#[test]
fn matching_requires_opt_in_and_the_exact_signature() {
    let ir = r#"package collisions
fn __float32__mul(x: (bits[1], bits[8], bits[23]) id=1, y: (bits[1], bits[8], bits[23]) id=2) -> (bits[1], bits[8], bits[23]) {
  ret result: (bits[1], bits[8], bits[23]) = identity(x, id=3)
}
fn __float64__mul(x: bits[64] id=4, y: bits[64] id=5) -> bits[64] {
  ret result: bits[64] = add(x, y, id=6)
}
"#;
    let package = Parser::new(ir).parse_package().unwrap();
    let plain = PirFunctionCompiler::compile_package_function(&package, "__float32__mul").unwrap();
    let one = IrValue::parse_typed("(bits[1]:0, bits[8]:127, bits[23]:0)").unwrap();
    let zero = IrValue::parse_typed("(bits[1]:0, bits[8]:0, bits[23]:0)").unwrap();
    assert_eq!(plain.run_ir_values(&[one.clone(), zero]).unwrap(), one);
    let opt_in = PirFunctionCompiler::compile_package_function_with_native_apfloat(
        &package,
        "__float64__mul",
    )
    .unwrap();
    assert_eq!(opt_in.run_u64(&[2, 3]).unwrap(), 5);
}
