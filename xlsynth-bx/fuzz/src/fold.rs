// SPDX-License-Identifier: Apache-2.0

//! Compare BX array folds with independently traversed counted loops in DSLX.

use crate::eval::expr_eval::bx_source;
use crate::function_oracle::{DslxExecution, FunctionProgram, compare_bx_program};
use crate::input_seed;

/// Compare both traversal directions for the same callback, seed and inputs.
pub fn check_fold(data: &[u8]) -> Result<(), String> {
    let mut bytes = data.iter().copied().chain(std::iter::repeat(0));
    let flags = bytes.next().unwrap();
    let length = usize::from(bytes.next().unwrap() % 6);
    let element_width = usize::from(bytes.next().unwrap() % 129) + 1;
    let cast_width = usize::from(bytes.next().unwrap() % 129) + 1;
    let seed_kind = bytes.next().unwrap() % 4;
    let operation = bytes.next().unwrap();
    let annotate_result = operation & 4 != 0;
    let conversion = (operation >> 3) & 3;
    // encode and one_hot take unsigned inputs and yield unsigned results.
    let element_sign = if conversion == 0 && flags & 1 != 0 {
        's'
    } else {
        'u'
    };
    let carry_sign = if conversion == 0 && flags & 2 != 0 {
        's'
    } else {
        'u'
    };
    let element_bits = format!("{element_sign}N[{element_width}]");
    let (element, input) = if flags & 4 == 0 {
        (element_bits, "item")
    } else {
        (
            format!("({element_bits}, bool)"),
            "(if item.1 { item.0 } else { !item.0 })",
        )
    };
    let encoded_width = element_width.next_power_of_two().ilog2() as usize;
    let (carry_width, value) = match conversion {
        0 => (
            cast_width,
            format!("({input} as {carry_sign}N[{cast_width}])"),
        ),
        1 => (encoded_width, format!("encode({input})")),
        2 => (element_width + 1, format!("one_hot({input}, true)")),
        _ => (
            encoded_width + 1,
            format!("one_hot(encode({input}), false)"),
        ),
    };
    let carry_bits = format!("{carry_sign}N[{carry_width}]");
    let tuple_carry = flags & 8 != 0;
    let partial_tuple = tuple_carry && seed_kind == 1 && operation & 32 != 0;
    let (carry, word) = if tuple_carry {
        let second = if partial_tuple { "bool" } else { &carry_bits };
        (format!("({carry_bits}, {second})"), "acc.0")
    } else {
        (carry_bits.clone(), "acc")
    };
    let named = flags & 16 != 0;
    let captured = !named && flags & 32 != 0;
    let value = if captured {
        format!("({value} ^ offset)")
    } else {
        value
    };
    let step = match (operation & 3) % 3 {
        0 => format!("{value} - {word}"),
        1 if carry_width > 0 => format!("({word} + {value}) << u32:1"),
        _ => format!("{word} + {value}"),
    };
    let step = if tuple_carry {
        let second = if partial_tuple {
            "acc.1"
        } else {
            "acc.1 ^ acc.0"
        };
        format!("({step}, {second})")
    } else {
        step
    };

    let mut params = format!("initial: {carry}, bias: {carry_bits}");
    let mut bindings = String::new();
    if length == 0 {
        // Avoid an empty runtime input, which the native IR value API cannot
        // build.
        bindings.push_str(&format!("let xs: {element}[0] = [];\n"));
    } else {
        params.push_str(&format!(", xs: {element}[{length}]"));
    }
    if captured {
        bindings.push_str("let offset = !bias;\n");
    }
    let (helper, callback) = if named {
        (
            format!("fn step(acc: {carry}, item: {element}) -> {carry} {{ {step} }}"),
            "step".to_owned(),
        )
    } else {
        // Projecting a field of an as-yet-untyped accumulator needs its tuple
        // shape.
        let acc = if flags & 64 != 0 || (seed_kind == 3 && tuple_carry && !annotate_result) {
            format!("acc: {carry}")
        } else {
            "acc".to_owned()
        };
        let item = if flags & 128 != 0 {
            format!("item: {element}")
        } else {
            "item".to_owned()
        };
        let result = if annotate_result {
            format!(" -> {carry}")
        } else {
            String::new()
        };
        (
            String::new(),
            format!("|{acc}, {item}|{result} {{ {step} }}"),
        )
    };
    let typed_zero = format!("zero!<{carry}>()");
    let seed = match seed_kind {
        0 => "initial".to_owned(),
        1 if partial_tuple => format!("(zero!<{carry_bits}>(), initial.1)"),
        1 if tuple_carry => "(!initial.1, initial.0 ^ bias)".to_owned(),
        1 => "(!initial ^ bias)".to_owned(),
        _ => typed_zero.clone(),
    };
    // Project the running word before binding a partially inferred tuple.
    // Binding the whole tuple can supply its type from subsequent uses.
    let projection = if partial_tuple { ".0" } else { "" };
    // Widen observed words so the result annotation cannot supply their width.
    let (result, observation) = if tuple_carry && !partial_tuple {
        (format!("({carry}, {carry})"), "(first, last)".to_owned())
    } else {
        let widened = format!("uN[{}]", carry_width + 1);
        (
            format!("({widened}, {widened})"),
            format!("(first as {widened}, last as {widened})"),
        )
    };
    let forward = format!("for (item, acc): ({element}, {carry}) in xs {{ {step} }}({seed})");
    let reverse = if let Some(last) = length.checked_sub(1) {
        format!(
            "for (i, acc): (u32, {carry}) in u32:0..u32:{length} {{ let item = xs[u32:{last} - i]; {step} }}({seed})"
        )
    } else {
        forward.clone()
    };
    let reference = format!(
        "{bindings}let first = ({forward}){projection}; let last = ({reverse}){projection}; {observation}"
    );
    let compare = |bx_seed: &str| {
        let body = format!(
            "{bindings}let first = fold(xs, {bx_seed}, {callback}){projection};\n\
             let last = rfold(xs, {bx_seed}, {callback}){projection};\n{observation}"
        );
        let bx = format!("{helper}\n{}", bx_source(&params, &result, &body));
        compare_bx_program(
            &bx,
            FunctionProgram {
                functions: String::new(),
                params: params.clone(),
                result: result.clone(),
                body: reference.clone(),
                valid: Some(true),
                // Pinned DSLX converts nonempty loops to IR. Its constexpr
                // evaluator also supports local empty array literals.
                dslx_ir: length != 0,
                dynamic_index: None,
            },
            input_seed(data),
            DslxExecution::ConcreteConstants,
            Vec::new(),
            &[],
        )
    };
    compare(&seed)?;
    if seed_kind == 3 {
        // With the explicitly typed seed as a positive control, exercise the
        // same calls with the accumulator inferred solely from the callback.
        compare("zero!()")?;
    } else if partial_tuple {
        // The step supplies the word type, and the seed supplies the flag type.
        compare("(zero!(), initial.1)")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::check_fold;

    #[test]
    fn compare_forward_and_reverse_folds() -> Result<(), String> {
        for flags in [0, 16, 32, 64, 128, 255, 7, 15, 24, 47] {
            for seed in 0..4 {
                for length in [0, 1, 4] {
                    let operation = (length + seed) % 3;
                    for result_annotation in [0, 4] {
                        check_fold(&[flags, length, 7, 71, seed, operation | result_annotation])?;
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn infer_fold_carries_from_builtin_results() -> Result<(), String> {
        for conversion in [8, 16, 24] {
            for width in [1, 8, 9, 65, 128] {
                for flags in [0, 4, 16, 32] {
                    for reducer in [0, 1] {
                        check_fold(&[flags, 3, width - 1, 15, 3, conversion | reducer])?;
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn infer_partial_tuple_carries() -> Result<(), String> {
        for length in [0, 1, 4] {
            for conversion in [0, 8, 16, 24] {
                check_fold(&[8, length, 7, 71, 1, 32 | conversion])?;
            }
        }
        Ok(())
    }
}
