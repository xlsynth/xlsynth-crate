// SPDX-License-Identifier: Apache-2.0

//! Deterministic checks using the same VAST emitter and reference calculation
//! as the coverage-guided target.

use super::*;
use rand::{Rng, RngCore, SeedableRng, rngs::StdRng};

/// Run the complete byte decoder, including casts, selects and four-state data.
#[test]
fn seeded_assignments() {
    let mut rng = StdRng::seed_from_u64(0x7661_7374);
    for _ in 0..32 {
        let mut data = [0; 128];
        rng.fill_bytes(&mut data);
        check(&data);
    }
}

/// Cross all six operations with both operand signs, both high bits and
/// all three width relationships, keeping both operands wider than 64 bits.
#[test]
fn wide_arithmetic() {
    let mut rng = StdRng::seed_from_u64(0x7769_6465);
    let pairs = [(false, false), (false, true), (true, false), (true, true)];
    for op in ARITHMETIC {
        for (aw, bw) in [(65, 129), (129, 129), (129, 65)] {
            for (a_signed, b_signed) in pairs {
                for (a_msb, b_msb) in pairs {
                    let mut dut = Dut::new(VastFileType::SystemVerilog);
                    let a = wide_input(&mut dut, &mut rng, "a", aw, a_signed, a_msb);
                    let b = wide_input(&mut dut, &mut rng, "b", bw, b_signed, b_msb);
                    dut.check(a, Operation::Binary(op, b), Cast::None, aw.max(bw), false);
                }
            }
        }
    }
}

/// Exercise the unsigned all-ones and wide-base Icarus regressions on
/// wires. The wide arithmetic matrix excludes the special bases 0 and ±1.
#[test]
fn negative_powers() {
    for (bits, signed) in [
        ("1111".to_owned(), false), // unsigned 15, not signed -1
        ("0".repeat(33), false),
        (format!("{:033b}", 1), false),
        ("1".repeat(65), true), // signed -1
    ] {
        // Two-bit signed exponents -1 and -2 exercise both parities.
        for exponent in ["11", "10"] {
            let mut dut = Dut::new(VastFileType::SystemVerilog);
            let base = input(&mut dut, "base", bits.clone(), signed);
            let exp = input(&mut dut, "exponent", exponent.to_owned(), true);
            dut.check(
                base,
                Operation::Binary(Op::Power, exp),
                Cast::None,
                bits.len(),
                signed,
            );
        }
    }
}

/// Keep the operand away from 0 and ±1 without fixing its parity. Large
/// exponents would truncate every even base's power to zero.
fn wide_input(
    dut: &mut Dut,
    rng: &mut StdRng,
    name: &str,
    width: usize,
    signed: bool,
    msb: bool,
) -> Value {
    let mut bits = String::with_capacity(width);
    bits.push(if msb { '1' } else { '0' });
    bits.push_str("01");
    for _ in 0..width - 3 {
        bits.push(if rng.gen_bool(0.5) { '1' } else { '0' });
    }
    input(dut, name, bits, signed)
}

/// Drive a port at runtime so Icarus cannot constant-fold the expression.
fn input(dut: &mut Dut, name: &str, bits: String, signed: bool) -> Value {
    let ty = dut
        .file
        .make_bit_vector_type(bits.len() as i64, signed)
        .unwrap();
    let expr = dut.file.add_input(dut.module, name, &ty).unwrap().to_expr();
    dut.inputs.extend(bindings(&[(name, &bits)]));
    Value { expr, bits, signed }
}
