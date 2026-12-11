// SPDX-License-Identifier: Apache-2.0

//! Static domains for the fixed indices of an invariant transfer.

use std::collections::BTreeMap;

use xlsynth_pir::ir_builder::{BValue, FnBuilder};

use super::terms::{Bindings, predicate};
use super::transfer::FixedIndex;
use super::{ProofEnvironment, conjunction};

/// Evaluate every declared domain predicate using only the instantiated
/// indices. An unrestricted family includes all values of the declared index
/// types.
pub(super) fn validity(
    builder: &mut FnBuilder,
    hardware: &dyn ProofEnvironment,
    indices: &BTreeMap<String, FixedIndex>,
    values: &Bindings,
) -> Result<Option<BValue>, String> {
    if indices.values().all(|index| index.valid.is_none()) {
        return Ok(None);
    }
    let mut scope = Bindings::new();
    for name in indices.keys() {
        let key = format!("index.{name}");
        let value = values
            .get(&key)
            .ok_or_else(|| format!("missing fixed index '{name}'"))?;
        scope.insert(key, *value);
    }
    let mut checks = Vec::new();
    for (name, index) in indices {
        if let Some(expr) = &index.valid {
            let check = predicate(expr, builder, hardware, &scope)
                .map_err(|e| format!("index '{name}' validity: {e}"))?;
            checks.push(check);
        }
    }
    conjunction(builder, &checks)
        .map(Some)
        .map_err(|e| e.to_string())
}
