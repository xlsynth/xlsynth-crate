// SPDX-License-Identifier: Apache-2.0

mod annotation_scope;
mod array_concat;
mod array_literals;
mod array_ranges;
mod binding_inference;
mod bit_type_attributes;
mod bits_array_casts;
mod block_callbacks;
mod block_let_patterns;
mod block_port_dimensions;
mod block_value_parametrics;
mod builtins;
mod call_parametrics;
mod clocked_test;
mod clocked_test_oracle;
mod clocked_test_sample;
mod const_assert;
mod const_if;
mod const_match;
mod counted_for;
mod derive_to_bits;
mod enums;
mod eval;
mod fold;
mod function_calls;
mod function_oracle;
mod function_parametrics;
mod function_syntax;
mod function_type_parametrics;
mod function_value_parametrics;
mod generator;
mod imported_alias_layouts;
mod imported_array_literals;
mod imported_constants;
mod imported_struct_layouts;
mod imported_struct_methods;
mod imported_struct_parametrics;
mod imported_type_graph;
mod let_extraction;
mod local_declarations;
mod map_lambda;
mod mixed_struct_parametrics;
mod module_constants;
mod module_graph;
mod pure_test;
mod pure_test_oracle;
mod pure_test_sample;
mod runtime_assert;
mod scalar_match;
mod sink_only_wildcard;
mod static_slices;
mod struct_let_patterns;
mod struct_methods;
mod struct_parametrics;
mod struct_type_parameters;
mod struct_updates;
mod structural_const_match;
mod tuple_match;
mod type_aliases;
mod type_parameter_shadowing;
mod unroll_arrays;
mod unroll_map;
mod unroll_map_clocked;
mod unroll_types;

pub use annotation_scope::check_annotation_scope;
pub use array_concat::check_array_concat;
pub use array_literals::check_array_literals;
pub use array_ranges::check_array_ranges;
pub use binding_inference::check_binding_inference;
pub use bit_type_attributes::check_bit_type_attributes;
pub use bits_array_casts::check_bits_array_casts;
pub use block_callbacks::check_block_callbacks;
pub use block_let_patterns::check_block_let_patterns;
pub use block_port_dimensions::check_block_port_dimensions;
pub use block_value_parametrics::check_block_value_parametrics;
pub use builtins::check_builtins;
pub use call_parametrics::check_call_parametrics;
pub use clocked_test::check_clocked_test;
pub use const_assert::check_const_assert;
pub use const_if::check_const_if;
pub use const_match::check_const_match;
pub use counted_for::check_counted_for;
pub use derive_to_bits::check_derive_to_bits;
pub use enums::check_enums;
pub use fold::check_fold;
pub use function_calls::check_function_calls;
pub use function_parametrics::check_function_parametrics;
pub use function_syntax::check_function_syntax;
pub use function_type_parametrics::check_function_type_parametrics;
pub use function_value_parametrics::check_function_value_parametrics;
pub use imported_alias_layouts::check_imported_alias_layouts;
pub use imported_array_literals::check_imported_array_literals;
pub use imported_constants::check_imported_constants;
pub use imported_struct_layouts::check_imported_struct_layouts;
pub use imported_struct_methods::check_imported_struct_methods;
pub use imported_struct_parametrics::check_imported_struct_parametrics;
pub use let_extraction::check_let_extraction;
pub use local_declarations::check_local_declarations;
pub use map_lambda::check_map_lambda;
pub use mixed_struct_parametrics::check_mixed_struct_parametrics;
pub use module_constants::check_module_constants;
pub use module_graph::check_module_graph;
pub use pure_test::check_pure_test;
pub use runtime_assert::check_runtime_assert;
pub use scalar_match::check_scalar_match;
pub use sink_only_wildcard::check_sink_only_wildcard;
pub use static_slices::check_static_slices;
pub use struct_let_patterns::check_struct_let_patterns;
pub use struct_methods::check_struct_methods;
pub use struct_parametrics::check_struct_parametrics;
pub use struct_type_parameters::check_struct_type_parameters;
pub use struct_updates::check_struct_updates;
pub use structural_const_match::check_structural_const_match;
pub use tuple_match::check_tuple_match;
pub use type_aliases::check_type_aliases;
pub use type_parameter_shadowing::check_type_parameter_shadowing;
pub use unroll_arrays::check_unroll_arrays;
pub use unroll_map::check_unroll_map;
pub use unroll_map_clocked::check_unroll_map_clocked;
pub use unroll_types::check_unroll_types;

/// Generate a shared expression and compare both frontends on reproducible
/// inputs.
pub fn check(data: &[u8]) -> Result<(), String> {
    let sample = generator::generate(data, generator::EvaluationDomain::Hardware);
    eval::check_sample(&sample, input_seed(data))
}

/// Seed the shared concrete input sampler from the end of the fuzz input.
fn input_seed(data: &[u8]) -> u64 {
    let tail = &data[data.len().saturating_sub(8)..];
    let mut seed = [0; 8];
    seed[..tail.len()].copy_from_slice(tail);
    u64::from_le_bytes(seed)
}
