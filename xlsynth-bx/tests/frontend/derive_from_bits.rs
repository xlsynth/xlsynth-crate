// SPDX-License-Identifier: Apache-2.0

//! Check derived decoding against an independent packet layout and exercise
//! the same type and value invariants during constant evaluation.

use std::error::Error;

use super::expr_eval::BlockEvaluator;
use xlsynth_bx::{check_module, parse_module};
use xlsynth_pir::IrValue;
use xlsynth_pir::ir::Type;

#[test]
fn exhaustive_packet_layout_and_both_round_trips() -> Result<(), Box<dyn Error>> {
    let source = r#"
enum Opcode: u2 { Add = 0, Sub = 1, Mul = 2, Div = 3 }
#[derive(ToBits, FromBits)]
struct Operation { opcode: Opcode, offset: s3 }
#[derive(FromBits, ToBits)]
struct Packet { op: Operation, flags: (bool, bool[2]) }

fn decode(x: u8) -> Packet { Packet::from_bits(x) }
block sample(clk, x: u8, p: Packet) -> (Packet, u8, Packet, u8) {
    let decoded = decode(x);
    let encoded = p.to_bits();
    (decoded, encoded, Packet::from_bits(encoded), decoded.to_bits())
}
"#;
    let checked = check_module(&parse_module(source)?)?;
    let evaluator = BlockEvaluator::lower(&checked, source)?;
    for byte in 0..=255 {
        let bits = IrValue::make_ubits(8, byte)?;
        // Construct the packet directly so matching mistakes in the two
        // derived operations cannot cancel each other out.
        let op = IrValue::make_tuple(&[
            IrValue::make_ubits(2, byte >> 6)?,
            IrValue::make_ubits(3, (byte >> 3) & 7)?,
        ]);
        let flags = IrValue::make_tuple(&[
            IrValue::bool(byte & 4 != 0),
            IrValue::make_array(&[IrValue::bool(byte & 2 != 0), IrValue::bool(byte & 1 != 0)])?,
        ]);
        let packet = IrValue::make_tuple(&[op, flags]);
        assert_eq!(
            evaluator.evaluate(&[bits.clone(), packet.clone()])?,
            IrValue::make_tuple(&[packet.clone(), bits.clone(), packet, bits]),
            "byte {byte:#04x}"
        );
    }
    Ok(())
}

#[test]
fn from_bits_alone_decodes_signed_constants_and_complete_aliased_enums() -> Result<(), String> {
    let source = r#"
enum Tag: s2 { A = -2, B = -1, C = 0, D = 1, Alias = -2 }
#[derive(FromBits)]
struct Frame { sample: s3, pairs: (Tag, u2)[2], valid: bool }
const F = Frame::from_bits(0b101_1001_0110_1);
const_assert!(F.sample == -3);
const_assert!(F.pairs == [(Tag::Alias, u2:1), (Tag::D, u2:2)]);
const_assert!(F.valid);
"#;
    check_module(&parse_module(source)?)?;
    Ok(())
}

#[test]
fn the_decoder_input_width_constrains_earlier_local_uses() -> Result<(), Box<dyn Error>> {
    let source = r#"
#[derive(FromBits)] struct Header { valid: bool, length: u7 }
fn probe() -> (u32, Header) {
    let raw = 1;
    let inverted = (!raw) as u32;
    (inverted, Header::from_bits(raw))
}
const RESULT = probe();
"#;
    let checked = check_module(&parse_module(source)?)?;
    assert_eq!(
        checked.constants()[0].value,
        IrValue::parse_typed("(bits[32]:254, (bits[1]:0, bits[7]:1))")?
    );
    Ok(())
}

#[test]
fn specialization_preserves_nominal_arguments_and_wide_fields() -> Result<(), String> {
    let source = r#"
enum Mode: u1 { A = 0, B = 1 }
#[derive(FromBits)] struct Word<T, M: Mode> { data: T }
#[derive(FromBits)] struct Pair<N: u32> { words: Word<sN[N], Mode::B>[2] }
type BytePair = Pair<8>;
const P = BytePair::from_bits(u16:0xff02);
const_assert!(P.words[0] == Word<s8, Mode::B> { data: -1 });
const_assert!(P.words[1].data == 2);
const WIDE = Pair<65>::from_bits(uN[130]:0x200000000000000000000000000000001);
const_assert!(WIDE.words[0].data == sN[65]:-0x10000000000000000);
const_assert!(WIDE.words[1].data == 1);
"#;
    check_module(&parse_module(source)?)?;
    Ok(())
}

#[test]
fn empty_layouts_retain_their_shapes_in_constants_and_ir() -> Result<(), Box<dyn Error>> {
    let source = r#"
struct Plain { x: u8 }
#[derive(FromBits)] struct Empty {}
#[derive(FromBits)] struct Zero { a: (), b: Empty, c: Plain[0], d: uN[0][2] }
const Z = Zero::from_bits(uN[0]:0);
const_assert!(Z == zero!<Zero>());
#[derive(FromBits)] struct Mixed { a: bool, z: Zero, b: bool }
block sample(clk, x: u2) -> Mixed { Mixed::from_bits(x) }
"#;
    let checked = check_module(&parse_module(source)?)?;
    let evaluator = BlockEvaluator::lower(&checked, source)?;
    let zero = IrValue::make_ubits(0, 0)?;
    let fields = IrValue::make_tuple(&[
        IrValue::make_tuple(&[]),
        IrValue::make_tuple(&[]),
        IrValue::make_array_typed(Type::Tuple(vec![Box::new(Type::Bits(8))]), &[])?,
        IrValue::make_array(&[zero.clone(), zero])?,
    ]);
    assert_eq!(
        evaluator.evaluate(&[IrValue::make_ubits(2, 2)?])?,
        IrValue::make_tuple(&[IrValue::bool(true), fields, IrValue::bool(false)])
    );
    Ok(())
}

#[test]
fn decoding_charges_each_constructed_tuple_even_when_it_has_no_bits() -> Result<(), String> {
    // Each entry needs the three-node tuple type and both child values.
    let source = |count| {
        format!(
            r#"
#[derive(FromBits)] struct Bank {{ entries: ((), uN[0])[{count}] }}
fn decode(x: uN[0]) -> Bank {{ Bank::from_bits(x) }}
"#
        )
    };
    check_module(&parse_module(&source(200000))?)?;
    assert_eq!(
        check_module(&parse_module(&source(250000))?).unwrap_err(),
        "fn 'decode': result: from_bits() exceeds the function expansion limit of 1048576"
    );
    Ok(())
}

#[test]
fn sparse_enums_are_rejected_even_when_the_given_encoding_is_valid() -> Result<(), String> {
    for (width, members, field) in [
        (2, "A = 0, B = 1, C = 2", "E"),
        (2, "A = 0, B = 1, C = 1, D = 3", "E"),
        (65, "A = 0, B = 1", "E"),
        (2, "A = 0, B = 3", "(bool, Child[2])"),
        (2, "A = 0, B = 3", "Child[0]"),
    ] {
        let declarations = format!(
            r#"
enum E: uN[{width}] {{ {members} }}
#[derive(ToBits, FromBits)] struct Child {{ e: E }}
#[derive(ToBits, FromBits)] struct Outer {{ field: {field} }}
const RECORD = zero!<Outer>();
"#
        );
        // Constructing a value does not request derivation. Packing alone
        // works with sparse enums when the declaration requests only ToBits.
        check_module(&parse_module(&declarations)?)?;
        let pack_only = declarations.replace("ToBits, FromBits", "ToBits");
        check_module(&parse_module(&format!(
            "{pack_only} const PACKED = RECORD.to_bits();"
        ))?)?;
        for call in ["Outer::from_bits(0)", "RECORD.to_bits()"] {
            let source = format!("{declarations} const BAD = {call};");
            let error = check_module(&parse_module(&source)?).unwrap_err();
            assert!(
                error.contains(&format!("does not cover all {width}-bit patterns")),
                "{source}\n{error}"
            );
        }
    }
    Ok(())
}

#[test]
fn from_bits_field_conflicts_only_when_the_decoder_is_called() -> Result<(), String> {
    let declarations = r#"
#[derive(FromBits)] struct Child { from_bits: u8 }
#[derive(FromBits)] struct Row<N: u32> { data: Child[N] }
fn read(x: Child) -> u8 { x.from_bits }
const EMPTY = Row<0>::from_bits(uN[0]:0);
"#;
    check_module(&parse_module(declarations)?)?;
    for target in ["Child", "Row<1>"] {
        let source = format!("{declarations} const BAD = {target}::from_bits(u8:0);");
        assert_eq!(
            check_module(&parse_module(&source)?).unwrap_err(),
            "const 'BAD': field 'Child.from_bits' conflicts with the derived from_bits() function"
        );
    }
    Ok(())
}

#[test]
fn from_bits_requires_a_derived_target_and_one_exact_unsigned_argument() -> Result<(), String> {
    let declarations = r#"
#[derive(ToBits)] struct Plain { data: u8 }
#[derive(FromBits)] struct Wrapped { field: (Plain, bool)[2] }
#[derive(FromBits)] struct Both { absent: Plain[0], live: Plain }
#[derive(FromBits)] struct Byte { data: u8 }
"#;
    for (name, width) in [("Plain", 8), ("Wrapped", 18), ("Both", 8)] {
        let source =
            format!("{declarations} fn decode(x: u{width}) -> {name} {{ {name}::from_bits(x) }}");
        let error = check_module(&parse_module(&source)?).unwrap_err();
        assert!(error.contains("does not derive FromBits"), "{error}");
    }
    for args in [
        "", "x, x", "s8:1", "u7:1", "u9:1", "-1", "256", "[x]", "(x,)",
    ] {
        let source =
            format!("{declarations} fn decode(x: u8) -> Byte {{ Byte::from_bits({args}) }}");
        assert!(
            parse_module(&source)
                .and_then(|m| check_module(&m))
                .is_err(),
            "{source}"
        );
    }
    Ok(())
}
