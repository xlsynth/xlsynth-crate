// SPDX-License-Identifier: Apache-2.0

//! Aliasing and reordering uses must not change the inferred type.

use super::BitConstraints;
use super::Constraint::{self, AtLeast, Bottom, Exact, Top};
use super::Shape;
use crate::ast::Type;
use crate::infer_literal::LiteralWidth;

/// Check idempotence, commutativity and associativity across the sample.
fn check_meet<T: Copy + Eq + std::fmt::Debug>(values: &[T], meet: fn(T, T) -> T) {
    for &a in values {
        assert_eq!(meet(a, a), a);
        for &b in values {
            let ab = meet(a, b);
            assert_eq!(ab, meet(b, a), "{a:?}, {b:?}");
            for &c in values {
                assert_eq!(meet(ab, c), meet(a, meet(b, c)), "{a:?}, {b:?}, {c:?}");
            }
        }
    }
}

/// Exercise every fact kind with both ordered values of a dimension.
fn check_dimension<T: Copy + Ord + std::fmt::Debug>(a: T, b: T) {
    let values = [Top, AtLeast(a), AtLeast(b), Exact(a), Exact(b), Bottom];
    check_meet(&values, Constraint::meet);
    for value in values {
        assert_eq!(value.meet(Top), value);
        assert_eq!(value.meet(Bottom), Bottom);
    }
    assert_eq!(AtLeast(a).meet(AtLeast(b)), AtLeast(b));
    assert_eq!(AtLeast(a).meet(Exact(b)), Exact(b));
    assert_eq!(AtLeast(b).meet(Exact(a)), Bottom);
    assert_eq!(Exact(a).meet(Exact(b)), Bottom);
}

#[test]
fn shape_meet_laws() {
    let a = Shape::Nominal(Type::Named("A".into()));
    let b = Shape::Nominal(Type::Named("B".into()));
    let array = Shape::Array(None);
    let pair = Shape::Array(Some(2));
    let triple = Shape::Array(Some(3));
    let shapes = [
        &Shape::Top,
        &Shape::Bits,
        &array,
        &pair,
        &triple,
        &Shape::Tuple(0),
        &Shape::Tuple(2),
        &a,
        &b,
        &Shape::Bottom,
    ];
    check_meet(&shapes, Shape::meet);
    for shape in shapes {
        assert_eq!(shape.meet(&Shape::Top), shape);
        assert_eq!(shape.meet(&Shape::Bottom), &Shape::Bottom);
    }
    assert_eq!(array.meet(&pair), &pair);
    assert_eq!(pair.meet(&triple), &Shape::Bottom);
    assert_eq!(pair.meet(&Shape::Tuple(2)), &Shape::Bottom);
    assert_eq!(a.meet(&b), &Shape::Bottom);
}

#[test]
fn scalar_meet_laws() {
    check_dimension(0usize, 8);
    check_dimension(false, true);
}

#[test]
fn exact_dimensions_can_arrive_independently() -> Result<(), String> {
    let literal = BitConstraints::literal(&LiteralWidth::parse("255")?);
    let sign = BitConstraints::from_dimensions(Exact(true), Top);
    let width = BitConstraints::from_dimensions(Top, Exact(16));
    let signed = literal.meet(sign);
    assert_eq!(signed.concrete_type(), None);
    assert_eq!(
        signed.default_type(),
        Some(Type::Bits {
            signed: true,
            width: 9
        })
    );
    assert_eq!(literal.meet(width).concrete_type(), None);
    let fixed = signed.meet(width);
    assert_eq!(fixed, literal.meet(width).meet(sign));
    assert_eq!(
        fixed.concrete_type(),
        Some(Type::Bits {
            signed: true,
            width: 16
        })
    );
    assert_eq!(fixed.default_type(), fixed.concrete_type());
    Ok(())
}

#[test]
fn literal_minima_and_exact_uses() -> Result<(), String> {
    let unknown = BitConstraints::default();
    let zero = BitConstraints::literal(&LiteralWidth::parse("0")?);
    let hex = BitConstraints::literal(&LiteralWidth::parse("0xff")?);
    let decimal = BitConstraints::literal(&LiteralWidth::parse("255")?);
    let negative = BitConstraints::literal(&LiteralWidth::parse("-1")?);
    let signed = BitConstraints::exact(true, 8);
    let unsigned = BitConstraints::exact(false, 8);
    let facts = [unknown, zero, hex, decimal, negative, signed, unsigned];
    check_meet(&facts, BitConstraints::meet);
    // Adding evidence must never admit a type that either input excluded.
    for a in facts {
        for b in facts {
            for signed in [false, true] {
                for width in 0..=10 {
                    let ty = Type::Bits { signed, width };
                    assert_eq!(a.meet(b).fits(&ty), a.fits(&ty) && b.fits(&ty));
                }
            }
        }
    }

    let signed_type = |width| {
        Some(Type::Bits {
            signed: true,
            width,
        })
    };
    assert_eq!(unknown.default_type(), None);
    assert_eq!(zero.default_type(), Some(Type::unsigned(0)));
    let signed_zero = zero.meet(BitConstraints::exact(true, 0));
    assert_eq!(signed_zero.concrete_type(), signed_type(0));
    assert_eq!(negative.default_type(), signed_type(1));
    assert_eq!(negative.meet(unsigned).default_type(), None);
    for (literal, width) in [(hex, 8), (decimal, 9)] {
        assert_eq!(literal.default_type(), Some(Type::unsigned(8)));
        assert_eq!(literal.concrete_type(), None);
        assert_eq!(literal.meet(negative).default_type(), signed_type(width));
        assert_eq!(literal.meet(negative).concrete_type(), None);
        let fixed = literal.meet(unsigned);
        assert_eq!(fixed.concrete_type(), Some(Type::unsigned(8)));
    }
    assert_eq!(hex.meet(signed).concrete_type(), signed_type(8));
    assert_eq!(decimal.meet(signed).concrete_type(), None);
    assert_eq!(decimal.meet(signed).default_type(), None);
    Ok(())
}
