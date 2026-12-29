// SPDX-License-Identifier: Apache-2.0

//! Intersect outer type shapes without resolving member terms or dimensions.
//! A provisional probe may still need a witness after an intersection fails.

use super::lattice::Shape;
use crate::ast::Type;

/// First witness of each kind, needed only for conflicting constraints.
struct Witnesses {
    bits: bool,
    array: bool,
    array_size: Option<usize>,
    arity: Option<usize>,
    nominal: Option<Type>,
}

/// Keep ordered probe choices separate from the order-independent meet.
#[derive(Default)]
pub(super) struct ShapeEvidence {
    fact: Shape,
    conflict: Option<Box<Witnesses>>,
}

impl ShapeEvidence {
    pub(super) fn constrain(&mut self, fact: Shape) {
        self.merge(Self {
            fact,
            conflict: None,
        });
    }

    pub(super) fn set_nominal(&mut self, ty: Type) {
        self.constrain(Shape::Nominal(ty));
    }

    /// Speculative arms may disappear on retry. Preserve the representative's
    /// first witness of each kind and let ordinary elaboration report errors.
    pub(super) fn merge(&mut self, other: Self) {
        if other.fact == Shape::Top {
            return;
        }
        let meet = self.fact.meet(&other.fact);
        if *meet == Shape::Bottom {
            let mut first = self
                .conflict
                .take()
                .unwrap_or_else(|| Box::new(std::mem::take(self).into_witnesses()));
            let next = other.into_witnesses();
            first.bits |= next.bits;
            first.array |= next.array;
            first.array_size = first.array_size.or(next.array_size);
            first.arity = first.arity.or(next.arity);
            first.nominal = first.nominal.or(next.nominal);
            self.conflict = Some(first);
            self.fact = Shape::Bottom;
        } else if *meet != self.fact {
            *self = other;
        }
    }

    /// Only conflicting classes need to retain more than one shape.
    fn into_witnesses(self) -> Witnesses {
        if let Some(witnesses) = self.conflict {
            return *witnesses;
        }
        Witnesses {
            bits: self.is_bits(),
            array: self.is_array(),
            array_size: self.array_size(),
            arity: self.arity(),
            nominal: match self.fact {
                Shape::Nominal(ty) => Some(ty),
                _ => None,
            },
        }
    }

    pub(super) fn is_bits(&self) -> bool {
        self.fact == Shape::Bits || self.conflict.as_ref().is_some_and(|w| w.bits)
    }

    pub(super) fn is_array(&self) -> bool {
        matches!(self.fact, Shape::Array(_)) || self.conflict.as_ref().is_some_and(|w| w.array)
    }

    pub(super) fn array_size(&self) -> Option<usize> {
        match self.fact {
            Shape::Array(size) => size,
            _ => self.conflict.as_ref()?.array_size,
        }
    }

    pub(super) fn arity(&self) -> Option<usize> {
        match self.fact {
            Shape::Tuple(arity) => Some(arity),
            _ => self.conflict.as_ref()?.arity,
        }
    }

    pub(super) fn nominal(&self) -> Option<&Type> {
        match &self.fact {
            Shape::Nominal(ty) => Some(ty),
            _ => self.conflict.as_ref()?.nominal.as_ref(),
        }
    }

    pub(super) fn index_depth(&self) -> Option<usize> {
        self.arity().or(self.is_bits().then_some(1))
    }
}

#[cfg(test)]
mod tests {
    use super::Shape::{Array, Bits, Bottom, Tuple};
    use super::ShapeEvidence;
    use crate::ast::Type;

    #[test]
    fn array_sizes_refine_and_preserve_the_first_witness_on_conflict() {
        let mut shape = ShapeEvidence::default();
        shape.constrain(Array(None));
        shape.constrain(Array(Some(2)));
        assert_eq!(shape.fact, Array(Some(2)));
        shape.constrain(Array(Some(3)));
        assert_eq!(shape.fact, Bottom);
        assert_eq!(shape.array_size(), Some(2));
    }

    #[test]
    fn provisional_witnesses_survive_merging_conflicts() {
        let mut left = ShapeEvidence::default();
        left.constrain(Bits);
        assert_eq!(left.index_depth(), Some(1));
        left.constrain(Tuple(2));
        let mut right = ShapeEvidence::default();
        right.constrain(Array(None));
        right.constrain(Tuple(3));
        right.set_nominal(Type::Named("A".into()));
        left.merge(right);
        left.set_nominal(Type::Named("B".into()));
        assert_eq!(left.fact, Bottom);
        assert!(left.is_bits());
        assert!(left.is_array());
        assert_eq!(left.index_depth(), Some(2));
        assert_eq!(left.nominal(), Some(&Type::Named("A".into())));
    }
}
