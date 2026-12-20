// SPDX-License-Identifier: Apache-2.0

//! Transformations of PIR graphs and packages.

pub mod array_alias_rewrite;
pub mod dce;
pub mod ir_fn_rm_asserts;
pub mod ir_form_maps;
pub mod ir_inline;
pub mod ir_operand_gate;
pub mod ir_outline;
pub mod wiring;
