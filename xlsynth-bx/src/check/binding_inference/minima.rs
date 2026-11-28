// SPDX-License-Identifier: Apache-2.0

use crate::ast::Type;
use crate::infer_literal::LiteralWidth;
use crate::typed::bits;

/// Widths required by the literals sharing a type, for either signedness.
#[derive(Default)]
pub(super) struct Minima {
    width: Option<usize>,
    signed_width: usize,
    requires_signed: bool,
}

impl Minima {
    /// Add a literal's independent constraints, preserving its radix when
    /// checking the representable signed range.
    pub(super) fn include(&mut self, literal: &LiteralWidth) {
        self.width = Some(self.width.unwrap_or(0).max(literal.width));
        self.requires_signed |= literal.negative;
        let sign_bit = usize::from(!literal.negative && !literal.prefixed && literal.width != 0);
        self.signed_width = self.signed_width.max(literal.width + sign_bit);
    }

    pub(super) fn requires_signed(&self) -> bool {
        self.requires_signed
    }

    pub(super) fn width_for(&self, signed: bool) -> usize {
        if signed {
            self.signed_width
        } else {
            self.width.unwrap_or(0)
        }
    }

    /// Check the exact type from a use before rewriting an initializer as an
    /// explicitly typed literal, which can have different overflow behavior.
    pub(super) fn fits(&self, ty: &Type) -> bool {
        let Some(minimum) = self.width else {
            return true;
        };
        bits(ty).is_some_and(|(signed, width)| {
            if signed {
                self.signed_width <= width
            } else {
                !self.requires_signed && minimum <= width
            }
        })
    }
}
