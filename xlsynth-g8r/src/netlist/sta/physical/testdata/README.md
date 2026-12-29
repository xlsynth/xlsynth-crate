<!-- SPDX-License-Identifier: Apache-2.0 -->

# Synthetic layout for the LEF and DEF readers

The three files describe a small design called `Patch` invented for these
tests. The readers use the files directly through `include_str!`. No
external library or download is needed.

`floorplan.def` has two rows of ten sites and two single sites. Four signal
pins sit on the die edges. The fixed `Seed` and the `Gap` marked `COVER`
reserve sites. Two hard rectangles also exclude placement.

`tech.lef` uses 1,000 units per micron. At 100 DEF units per micron, each
`Tile` occupies 50 × 100 units. The manufacturing grid is half a DEF unit.
The spacing of 0.075 µm on `Stripe` rounds up to an 8-unit minimum run.
Its largest `ZEROPRL` width of 0.035 µm rounds up to 4 units of clearance.

In `cells.lef`, the center of the bounds of pin `A` is (0.375, 0.0625) µm.
It falls between the rectangles. The closest point is (0.5, 0.0625) µm.
Adding the origin of `Seed` and scaling gives (62.5, 31.25) DEF units.
Pin `Z` maps to (37.5, 62.5).

Run the reader tests from the workspace root with
`cargo test -p xlsynth-g8r --lib netlist::sta::physical::tests::readers`.
