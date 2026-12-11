// SPDX-License-Identifier: Apache-2.0

//! Read a floorplan and library geometry in DEF database units.

mod def;
mod inputs;
mod lef;
mod tokens;

pub use inputs::{PhysicalConfig, PhysicalInputs};

type Point = [f64; 2];

#[cfg(test)]
mod tests;
