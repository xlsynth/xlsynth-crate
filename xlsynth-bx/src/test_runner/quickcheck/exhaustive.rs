// SPDX-License-Identifier: Apache-2.0

//! Enumerate legal function arguments in DSLX's flattened bit order, skipping
//! holes in sparse enum domains without visiting their unused encodings.

use std::iter::repeat_n;

use xlsynth_pir::IrValue;
use xlsynth_pir::ir::Type;
use xlsynth_pir::ir_value_utils::zero_ir_value_for_type;

use super::Stimulus;

/// Check the source width before enumerating, even for a sparse domain or a
/// property that would fail on its first input.
pub(super) fn arguments(
    mut stimuli: Vec<Stimulus>,
) -> Result<impl Iterator<Item = Result<Vec<IrValue>, String>>, String> {
    let bits = stimuli.iter().map(width).fold(0, usize::saturating_add);
    if bits > 48 {
        return Err(format!(
            "exhaustive QuickCheck requires at most 48 parameter bits, got {bits}"
        ));
    }
    let count = stimuli.iter_mut().map(prepare).product::<u64>();
    if count == 0 {
        return Err("exhaustive QuickCheck has no legal inputs".into());
    }
    let count = usize::try_from(count)
        .map_err(|_| "exhaustive QuickCheck trial count exceeds the platform limit")?;
    Ok((0..count).map(move |mut index| values(stimuli.iter(), &mut index)))
}

/// Count the representation bits, not just the legal enum encodings.
fn width(stimulus: &Stimulus) -> usize {
    match stimulus {
        Stimulus::Uniform(Type::Bits(width)) => *width,
        Stimulus::Uniform(_) => 0, // Zero-length array.
        Stimulus::Enum(members) => members.first().map_or(0, |bits| bits.get_bit_count()),
        Stimulus::Tuple(fields) => fields.iter().map(width).fold(0, usize::saturating_add),
        Stimulus::Array { size, element, .. } => width(element).saturating_mul(*size),
    }
}

/// Sort enum encodings once and compute the mixed-radix domain size. After
/// deduplication every subdomain has at most 2^48 distinct values.
fn prepare(stimulus: &mut Stimulus) -> u64 {
    match stimulus {
        Stimulus::Uniform(Type::Bits(width)) => 1 << *width,
        Stimulus::Uniform(_) => 1, // Zero-length array.
        Stimulus::Enum(members) => {
            members.sort_unstable_by(|a, b| a.limbs().iter().rev().cmp(b.limbs().iter().rev()));
            members.dedup();
            members.len() as u64
        }
        Stimulus::Tuple(fields) => fields.iter_mut().map(prepare).product(),
        Stimulus::Array { size: 0, .. } => 1,
        Stimulus::Array { size, element, .. } => match prepare(element) {
            n @ (0 | 1) => n,
            // A nontrivial element consumes at least one of the 48 bits.
            n => n.pow(*size as u32),
        },
    }
}

/// Consume least significant digits first, then restore declaration order.
fn values<'a>(
    stimuli: impl DoubleEndedIterator<Item = &'a Stimulus>,
    index: &mut usize,
) -> Result<Vec<IrValue>, String> {
    let mut result = Vec::new();
    for stimulus in stimuli.rev() {
        let value = match stimulus {
            Stimulus::Uniform(Type::Bits(width)) => {
                let radix = 1usize << *width;
                let value = *index % radix;
                *index /= radix;
                IrValue::make_ubits(*width, value as u64).map_err(|e| e.to_string())?
            }
            // Only zero-length arrays use a non-bits uniform stimulus.
            Stimulus::Uniform(ty) => zero_ir_value_for_type(ty),
            Stimulus::Enum(members) => {
                let value = &members[*index % members.len()];
                *index /= members.len();
                IrValue::from_bits(value)
            }
            Stimulus::Tuple(fields) => IrValue::make_tuple(&values(fields.iter(), index)?),
            Stimulus::Array {
                size,
                element_type,
                element,
            } => {
                let elements = values(repeat_n(element.as_ref(), *size), index)?;
                IrValue::make_array_typed(element_type.clone(), &elements)
                    .map_err(|e| e.to_string())?
            }
        };
        result.push(value);
    }
    result.reverse();
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::IrBits;

    #[test]
    fn enumerates_distinct_nested_values_in_flattened_order() -> Result<(), String> {
        let low = IrBits::make_ubits(20, 255).unwrap();
        let high = IrBits::make_ubits(20, 256).unwrap();
        let lanes = Stimulus::Array {
            size: 2,
            element_type: Type::Bits(20),
            element: Box::new(Stimulus::Enum(vec![
                high.clone(),
                low.clone(),
                high.clone(),
            ])),
        };
        let bit = || Stimulus::Uniform(Type::Bits(1));
        let inputs = arguments(vec![bit(), Stimulus::Tuple(vec![bit(), lanes])])?
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(inputs.len(), 16);
        for (i, args) in inputs.iter().enumerate() {
            let lane = |mask: usize| IrValue::from_bits(if i & mask == 0 { &low } else { &high });
            let array = IrValue::make_array(&[lane(2), lane(1)]).unwrap();
            assert_eq!(
                args,
                &[
                    IrValue::bool(i & 8 != 0),
                    IrValue::make_tuple(&[IrValue::bool(i & 4 != 0), array]),
                ]
            );
        }
        Ok(())
    }

    #[test]
    fn empty_products_have_one_case_and_width_limits_apply_before_iteration() -> Result<(), String>
    {
        assert_eq!(arguments(vec![])?.collect::<Vec<_>>(), [Ok(vec![])]);
        let empty = Stimulus::Uniform(Type::new_array(Type::Bits(128), 0));
        let cases = arguments(vec![empty, Stimulus::Tuple(vec![])])?.collect::<Vec<_>>();
        assert_eq!(
            cases,
            [Ok(vec![
                IrValue::make_array_typed(Type::Bits(128), &[]).unwrap(),
                IrValue::make_tuple(&[]),
            ])]
        );
        let sparse = || Stimulus::Enum(vec![IrBits::all_ones(48)]);
        assert_eq!(arguments(vec![sparse()])?.count(), 1);
        assert!(arguments(vec![sparse(), Stimulus::Uniform(Type::Bits(1))]).is_err());
        assert!(arguments(vec![Stimulus::Enum(vec![])]).is_err());
        Ok(())
    }
}
