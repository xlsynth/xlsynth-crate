// SPDX-License-Identifier: Apache-2.0

//! A BX type is factored into an outer shape, dimensions and member terms.
//! The solver links terms and shared dimensions; these meets only narrow the
//! facts at one position. Choosing a default is a separate read.

use crate::ast::Type;
use crate::infer_literal::LiteralWidth;
use crate::typed::bits;

#[cfg(test)]
mod tests;

/// The outer constructor. Member identities stay in the solver so that
/// meeting two tuples can equate their fields without copying either tree.
#[derive(Debug, Default, Eq, PartialEq)]
pub(super) enum Shape {
    #[default]
    Top,
    Bits,
    Array(Option<usize>),
    Tuple(usize),
    Nominal(Type),
    Bottom,
}

impl Shape {
    /// Borrow the stronger fact so a meet need not clone a nominal type.
    pub(super) fn meet<'a>(&'a self, other: &'a Self) -> &'a Self {
        match (self, other) {
            (Self::Top, shape) | (shape, Self::Top) => shape,
            (Self::Array(None), array @ Self::Array(_))
            | (array @ Self::Array(_), Self::Array(None)) => array,
            (a, b) if a == b => a,
            _ => &Self::Bottom,
        }
    }
}

/// One ordered dimension of a type. A lower bound, even zero, carries
/// defaulting evidence that an unconstrained dimension does not have.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum Constraint<T> {
    #[default]
    Top,
    AtLeast(T),
    Exact(T),
    Bottom,
}

impl<T: Copy + Ord> Constraint<T> {
    /// Intersect two requirements without picking a provisional witness.
    pub(super) fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bottom, _) | (_, Self::Bottom) => Self::Bottom,
            (Self::Top, fact) | (fact, Self::Top) => fact,
            (Self::AtLeast(a), Self::AtLeast(b)) => Self::AtLeast(a.max(b)),
            (Self::Exact(a), Self::Exact(b)) if a == b => Self::Exact(a),
            (Self::Exact(x), Self::AtLeast(min)) | (Self::AtLeast(min), Self::Exact(x))
                if x >= min =>
            {
                Self::Exact(x)
            }
            _ => Self::Bottom,
        }
    }

    pub(super) fn is_exact(self) -> bool {
        matches!(self, Self::Exact(_))
    }

    pub(super) fn default_value(self) -> Option<T> {
        match self {
            Self::Exact(value) | Self::AtLeast(value) => Some(value),
            Self::Top | Self::Bottom => None,
        }
    }
}

/// A bit type can require different widths at each signedness. For example,
/// decimal 255 needs a sign bit at a signed type, but 0xff does not.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct BitConstraints {
    pub(super) signed: Constraint<bool>,
    unsigned_width: Constraint<usize>,
    signed_width: Constraint<usize>,
}

impl BitConstraints {
    pub(super) fn exact(signed: bool, width: usize) -> Self {
        Self::from_dimensions(Constraint::Exact(signed), Constraint::Exact(width))
    }

    pub(super) fn from_dimensions(signed: Constraint<bool>, width: Constraint<usize>) -> Self {
        Self {
            signed,
            unsigned_width: width,
            signed_width: width,
        }
    }

    pub(super) fn literal(literal: &LiteralWidth) -> Self {
        let sign_bit = usize::from(!literal.negative && !literal.prefixed && literal.width != 0);
        Self {
            signed: Constraint::AtLeast(literal.negative),
            unsigned_width: Constraint::AtLeast(literal.width),
            signed_width: Constraint::AtLeast(literal.width + sign_bit),
        }
    }

    /// Combine evidence before projecting a width into a shared width class.
    pub(super) fn meet(self, other: Self) -> Self {
        Self {
            signed: self.signed.meet(other.signed),
            unsigned_width: self.unsigned_width.meet(other.unsigned_width),
            signed_width: self.signed_width.meet(other.signed_width),
        }
    }

    pub(super) fn width(self, signed: bool) -> Constraint<usize> {
        if signed {
            self.signed_width
        } else {
            self.unsigned_width
        }
    }

    /// An exact type witness must not depend on a literal default, even
    /// when a negative literal would force the choice of signedness.
    pub(super) fn concrete_type(self) -> Option<Type> {
        let Constraint::Exact(signed) = self.signed else {
            return None;
        };
        let Constraint::Exact(width) = self.width(signed) else {
            return None;
        };
        Some(Type::Bits { signed, width })
    }

    /// Default only the dimensions still open after propagation.
    pub(super) fn default_type(self) -> Option<Type> {
        let signed = self.signed.default_value()?;
        let width = self.width(signed).default_value()?;
        Some(Type::Bits { signed, width })
    }

    /// Recheck at the chosen type before rewriting an initializer. Explicitly
    /// typed literals can have different overflow rules.
    pub(super) fn fits(self, ty: &Type) -> bool {
        bits(ty).is_some_and(|(signed, width)| {
            self.meet(Self::exact(signed, width))
                .concrete_type()
                .is_some()
        })
    }

    /// A single exact component can require rewriting an initializer even
    /// if the other component still comes from literal defaulting.
    pub(super) fn has_exact_dimension(self) -> bool {
        self.signed.is_exact() || self.unsigned_width.is_exact() || self.signed_width.is_exact()
    }
}
