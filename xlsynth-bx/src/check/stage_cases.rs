// SPDX-License-Identifier: Apache-2.0

//! Evaluate a stage helper for every hardware encoding of its control inputs.

use std::collections::{BTreeMap, HashMap};
use xlsynth_pir::{IrBits, IrValue};

use crate::ast::Type;
use crate::check::{MAX_TYPE_SIZE, compatible};
use crate::constexpr::{
    AvailableFunctions, ConstantBinding, ConstantCallees, ConstantFunctions, ConstantUse,
};
use crate::typed::{CheckedBlock, CheckedEnum, StageCase, TypedExpr, TypedExprKind as K, bits};

const MAX_CASES: usize = 64;

/// Enumerate every hardware encoding, keeping enum spellings for diagnostics.
fn domain(
    ty: &Type,
    enums: &BTreeMap<String, CheckedEnum>,
) -> Result<Vec<(String, IrValue)>, String> {
    let (width, enumeration) = match ty {
        Type::Bool
        | Type::Bits {
            signed: false,
            width: 1,
        } => {
            return Ok([false, true]
                .into_iter()
                .map(|value| (value.to_string(), IrValue::bool(value)))
                .collect());
        }
        Type::Enum { name, width, .. } => (*width, Some(&enums[name])),
        Type::Bits {
            signed: false,
            width,
        } => (*width, None),
        _ => {
            return Err(format!(
                "stage input must be bool, an enum or small unsigned bits, got {ty}"
            ));
        }
    };
    if width > MAX_CASES.ilog2() as usize {
        return Err(format!("stage input domain exceeds {MAX_CASES} cases"));
    }

    // Enum ports are bits in RTL, and runtime casts can produce unnamed
    // encodings. Check those too; checking only declared members is unsound.
    let mut members = HashMap::new();
    if let Some(def) = enumeration {
        for (name, bits) in &def.members {
            members.entry(bits.clone()).or_insert(name);
        }
    }
    (0..1u64 << width)
        .map(|raw| {
            let bits = IrBits::make_ubits(width, raw).map_err(|e| e.to_string())?;
            let label = match enumeration {
                Some(def) => members.get(&bits).map_or_else(
                    || format!("{}({raw})", def.name),
                    |member| format!("{}::{member}", def.name),
                ),
                None => raw.to_string(),
            };
            Ok((label, IrValue::Bits(bits)))
        })
        .collect()
}

/// Resolve and evaluate the ordinary pure BX helper once per control case.
pub(super) fn enumerate(
    block: &CheckedBlock,
    name: &str,
    inputs: &[String],
    functions: &AvailableFunctions,
    enums: &BTreeMap<String, CheckedEnum>,
) -> Result<Vec<StageCase>, String> {
    let function = functions
        .borrow()
        .get(name)
        .cloned()
        .ok_or_else(|| format!("stage helper '{name}' must be a concrete pure BX function"))?;
    if inputs.is_empty() || inputs.len() != function.params.len() {
        return Err(format!(
            "stage helper '{name}' requires {} arguments and at least one control input",
            function.params.len()
        ));
    }
    if !matches!(bits(&function.result), Some((false, _))) {
        return Err(format!(
            "stage helper '{name}' must return an unsigned integer"
        ));
    }
    let mut count = 1;
    let mut domains = BTreeMap::new();
    let mut args = Vec::new();
    for (input, param) in inputs.iter().zip(&function.params) {
        let port = block
            .params
            .iter()
            .find(|p| p.name == *input)
            .ok_or_else(|| format!("unknown stage input '{input}'"))?;
        if !compatible(&port.ty, &param.ty) {
            return Err(format!(
                "stage helper '{name}' expects {} for '{input}', got {}",
                param.ty, port.ty
            ));
        }
        if !domains.contains_key(input) {
            let values = domain(&port.ty, enums)?;
            if values.is_empty() || count * values.len() > MAX_CASES {
                return Err(format!(
                    "stage input domain must contain 1 to {MAX_CASES} cases"
                ));
            }
            count *= values.len();
            domains.insert(input, values);
        }
        args.push(TypedExpr {
            ty: port.ty.clone(),
            kind: K::Name(input.clone()),
        });
    }
    let call = TypedExpr {
        ty: function.result.clone(),
        kind: K::Call {
            name: name.to_owned(),
            args,
        },
    };
    let mut evaluator = ConstantFunctions::new(functions.clone());
    let mut remaining = MAX_TYPE_SIZE;
    let mut cases = Vec::with_capacity(count);
    for index in 0..count {
        let mut index = index;
        let mut values = BTreeMap::new();
        let mut names = BTreeMap::new();
        let mut labels = Vec::new();
        for (input, domain) in &domains {
            let (label, value) = &domain[index % domain.len()];
            index /= domain.len();
            values.insert((*input).clone(), value.clone());
            names.insert((*input).clone(), ConstantBinding::Known(value.clone()));
            labels.push(format!("{input}={label}"));
        }
        let stage = call
            .fold(
                &names,
                &mut remaining,
                true,
                ConstantUse::Bx,
                ConstantCallees {
                    local: Some(&mut evaluator),
                    imports: None,
                },
                enums,
            )
            .map_err(|e| format!("stage helper evaluation failed: {e:?}"))?
            .ok_or("stage helper did not evaluate to a constant")?
            .value
            .to_u64()
            .map_err(|_| "stage helper result does not fit in u64")?;
        cases.push(StageCase {
            inputs: values,
            stage,
            label: labels.join(", "),
        });
    }
    Ok(cases)
}
