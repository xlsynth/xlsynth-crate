// SPDX-License-Identifier: Apache-2.0

#![feature(map_try_insert)]

//! Functionality that is purely related to the XLS IR, i.e. parsing,
//! representing, querying/manipulating, etc.

mod analysis_utils;
pub mod array_alias_rewrite;
pub mod block2fn;
pub mod block_cycles;
pub mod block_eval;
mod block_field_projections;
pub mod block_hoist;
pub mod block_inline;
pub mod block_invoke_inline;
pub mod block_transition;
pub mod corners;
pub mod dce;
pub mod desugar_extensions;
pub mod edit_distance;
mod ffi_proto;
pub mod fuzz_utils;
pub mod greedy_matching_ged;
pub mod inout;
pub mod ir;
pub mod ir_annotate_ranges;
mod ir_block;
pub mod ir_bool_cones;
pub mod ir_builder;
pub mod ir_corpus;
pub mod ir_deduce;
pub mod ir_emit;
pub mod ir_eval;
pub mod ir_fn_cone_extract;
pub mod ir_fn_generate_inputs;
pub mod ir_fn_mffcs;
pub mod ir_fn_rm_asserts;
pub mod ir_fn_to_dslx;
pub mod ir_form_maps;
pub mod ir_inline;
pub mod ir_match;
pub mod ir_node_env;
pub mod ir_operand_gate;
pub mod ir_outline;
pub mod ir_parser;
pub mod ir_query;
pub mod ir_random;
pub mod ir_range_info;
pub mod ir_rebase_ids;
pub mod ir_rewrite;
pub mod ir_utils;
pub mod ir_value_utils;
pub mod ir_verify;
pub mod ir_verify_parity;
pub mod known_bits;
pub mod libxls_bridge;
pub mod localized_eco2;
pub mod matching_ged;
pub mod math;
pub mod node_hashing;
pub mod prove_equiv_via_toolchain;
pub mod random_inputs;
pub mod range_analysis;
pub mod simple_rebase;
pub mod source_map;
pub mod structural_similarity;
pub mod validity;

pub use xlsynth_ir_value::{ir_values, value};

pub use block_cycles::{BlockCycleConnection, BlockCycleStep};
pub use ir_builder::{
    BInoutNet, BInstantiation, BRegister, BValue, BlockBuilder, BuilderError, FnBuilder,
    NaryAddOptions, NaryAddTerm, NormalizeLeftOptions, RegisterWriteOptions, ResetBehavior,
};
pub use ir_inline::{IrInlineBackend, IrInlineOptions, run_ir_inline_over_ir_text};
pub use ir_values::{
    IrValuesFile, IrValuesFileKind, NamedIrValue, NamedIrValueSet, parse_ir_values,
    parse_ir_values_file,
};
pub use value::{IrArray, IrBits, IrFormatPreference, IrValue, ValueError};

#[cfg(test)]
mod block2fn_test;
