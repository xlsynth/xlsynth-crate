// SPDX-License-Identifier: Apache-2.0

//! Transformations of PIR graphs and packages.

pub mod array_alias_rewrite;
pub mod bit_scan_conversion;
mod bitwise_simplification;
pub mod constant_shift_choices;
mod cse;
pub mod dce;
pub mod ir_fn_rm_asserts;
pub mod ir_form_maps;
pub mod ir_inline;
pub mod ir_operand_gate;
pub mod ir_outline;
pub mod loop_unrolling;
pub mod low_bit_nonzero;
pub mod predicate_implication;
pub mod priority_result_fusion;
pub mod simplify;
pub mod split_adder;
