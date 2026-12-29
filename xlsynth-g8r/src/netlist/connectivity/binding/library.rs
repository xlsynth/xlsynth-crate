// SPDX-License-Identifier: Apache-2.0

//! Checked Liberty name lookup for scalar netlist bindings.

use crate::liberty_model::Library;
use anyhow::{Result, anyhow};
use std::collections::HashMap;

/// Borrow the library so its cell and pin indices remain stable. Unlike the
/// permissive lookups used for traversal, binding requires unambiguous names.
pub(crate) struct LibraryIndex<'a> {
    pub(super) library: &'a Library,
    cell_by_name: HashMap<&'a str, usize>,
    pin_by_cell: Vec<HashMap<&'a str, usize>>,
}

impl<'a> LibraryIndex<'a> {
    pub(crate) fn new(library: &'a Library) -> Result<Self> {
        let mut cell_by_name = HashMap::with_capacity(library.cells.len());
        let mut pin_by_cell = Vec::with_capacity(library.cells.len());
        for (cell_idx, cell) in library.cells.iter().enumerate() {
            if cell_by_name.insert(cell.name.as_str(), cell_idx).is_some() {
                return Err(anyhow!(
                    "library defines cell '{}' more than once; duplicate cell names are unsupported in basic STA",
                    cell.name
                ));
            }
            let mut pins = HashMap::with_capacity(cell.pins.len());
            for (pin_idx, pin) in cell.pins.iter().enumerate() {
                let pin_name = library.resolve_string(&pin.name);
                if pins.insert(pin_name, pin_idx).is_some() {
                    return Err(anyhow!(
                        "library cell '{}' defines pin '{}' more than once; duplicate pin names are unsupported in basic STA",
                        cell.name,
                        pin_name
                    ));
                }
            }
            pin_by_cell.push(pins);
        }
        Ok(Self {
            library,
            cell_by_name,
            pin_by_cell,
        })
    }

    pub(crate) fn cell_index(&self, cell_name: &str) -> Option<usize> {
        self.cell_by_name.get(cell_name).copied()
    }

    pub(crate) fn pin_index(&self, cell_idx: usize, pin_name: &str) -> Option<usize> {
        self.pin_by_cell.get(cell_idx)?.get(pin_name).copied()
    }
}
