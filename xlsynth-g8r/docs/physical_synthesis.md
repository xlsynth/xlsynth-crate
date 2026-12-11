# Floorplan-driven post-map synthesis

The entry point is the complete, flat, technology-mapped module. The
floorplan, LEF geometry and a wire-capacitance coefficient belong to the
caller. No site, cell family, process, PVT corner, file location or reference
placement is selected by the library.

## Calling the library

Use `netlist::sta::physical::PhysicalInputs::load` for paths or
`PhysicalInputs::parse` for already resolved text and a `PhysicalConfig`.
Pass these inputs to one of the following entry points.

- `netlist::sta::physical::Placement::place` keeps masters fixed. This is also
  the placement path when the caller disables final resizing.
- `netlist::resize::resize_netlist_physical` returns a `ResizeReport` and a
  verified `Placement`. It updates the module only after the final independent
  full timing check and area check succeed.
- `netlist::resize::resize_netlist` preserves the stock API and behavior. It
  has no physical file dependencies.

`Placement::report` summarizes occupancy and estimates. `placement_def` and
`estimated_spef` borrow the committed state. The implementation never needs to
write and read an intermediate DEF or SPEF. The DEF is a COMPONENTS overlay
for an existing floorplan. Fixed objects remain in that parent floorplan.

The SPEF lists port declarations even for aliases and constant outputs.
Only cell-driven nets have `*D_NET` records. If there are none,
`estimated_spef` returns an error. Clocks and dangling drivers
have zero wire load. Literal brackets in a name are escaped so a scalar
named `n[7]` remains distinct from bit 7 of the bus `n`.
Use the same literal instance names in the parent floorplan and netlist.
For example, the DEF overlay preserves `r$1.a-2` and SPEF spells it
`r\$1\.a\-2`.
Each net has one grounded wire capacitor at its driver. A zero-ohm
`*RES` entry connects each sink to the driver. These ideal connections
preserve the lumped load without modeling wire resistance or coupling.
Receiver capacitance comes from the timing library.

## Checking the integration

The [driver commands and input flags](../../xlsynth-driver/README.md#post-map-physical-synthesis)
use the same library path. To exercise it on Unix, run the following tests
from the workspace root with the usual workspace build environment.

```bash
cargo test -p xlsynth-driver --test g8r2gv_test \
  default_native_mapping_resizes_with_wire_load_only_after_assembly
cargo test -p xlsynth-g8r --lib netlist::sta::physical
```

The first test builds a synthetic module and library in a temporary directory.
It holds mapping, cell delay tables, wire coefficient, row capacity and input
position fixed. The near output anchor selects the smaller inverter. Moving
just that anchor farther away makes its additional wire load favor the stronger
inverter. Disabling resizing retains the original master. The test checks
that logging and all four combinations of DEF and SPEF export preserve the
selected netlist. No design kit or physical design tool is required.

The library tests cover row legality, same-size replacements with different
pin geometry, neighbor movement and the global refinement transaction.
Rejected edits, failed propagation and work limits must restore placement
and timing together. Accepted edits must agree with a full recomputation.

## Inputs and supported constraints

Provide an assigned floorplan for exactly the selected mapped top. Rows
define available capacity. The die encloses the rows and is not itself a
placement region. Input IO anchors are used as supplied, including IOs
outside the core. The graph provides all movable cells and all connectivity.

| Source | Used by this path |
| --- | --- |
| DEF | DESIGN, BUSBITCHARS, UNITS, rectangular DIEAREA, horizontal ROW arrays, PINS with placement anchors, FIXED and COVER components, rectangular HALO and hard rectangular placement BLOCKAGES |
| Technology LEF | DATABASE MICRONS, MANUFACTURINGGRID when specified, SITE dimensions and symmetry, simple implant layer widths and spacings |
| Cell LEFs | MACRO SIZE, SITE, ORIGIN, SYMMETRY, PIN PORT rectangles, OBS implant layer membership, spacer class |
| Liberty | Master and pin identities, direction, clock semantics and capacitance units, plus the existing timing, electrical, functionality and area model |
| Physical configuration | One finite, positive, externally calibrated `capacitance_ff_per_um` scalar. Keep the input outside the source tree. |

The files may be gzip-compressed. Supply technology before cell definitions.
DEF units must divide the LEF database units. Row origins and pitches must
lie on one commensurate grid. Duplicate row coverage counts once, and every
cell needs a complete tiling of its specified site type. The supported cell
orientations are N, FS, FN and S. Rectangular macro obstructions and halos
round outwards onto the site grid. A fixed instance in the mapped graph must
match its DEF master and cannot be resized.

Routed nets, tracks, movable component coordinates and routing blockages
do not enter the model. The reader rejects unsupported regions, grouping
constraints, partial and soft placement blockages. It expects scalar standard
cell connections and at least one simple RECT per connected physical pin.
For disjoint pin rectangles, the representative point is the nearest point
on their union to the center of the aggregate bounds. ORIGIN is applied
before reflecting the drawing into the oriented placement box.

### Scope of the legality check

The checker rebuilds every rectangle against the immutable site map. It
checks row compatibility, orientation, occupancy, excluded regions and the
supported horizontal spacing constraints. It also verifies the final master
indices and recomputes all wire loads without using the incremental journal.

When binding the mapped netlist, the placer groups masters by the set of
implant layers in their LEF OBS. Each class shares a minimum run length
from the largest simple WIDTH or SPACING and a clearance from ZEROPRL.
A run of cells in the same class may extend into whitespace. The checker
saves a boundary between adjacent classes and checks its alignment or
clearance against boundaries in neighboring rows.

The minimum explicit base-row spacer width
guards short vacancies. For implant libraries that omit spacers, the
smallest compatible base-cell width supplies the vacancy guard.

This approximation assumes full lateral implant coverage. It does not
perform polygon DRC, insert fillers, evaluate arbitrary conditional rule
properties, resolve edge-specific spacing tables or guarantee routability.
A placement that satisfies this model still needs independent physical
verification. A failed search means the heuristic did not find a legal
solution. It does not prove infeasibility.

## Placement and timing

1. **Initial placement.** Construct a normalized quadratic clique graph for
   small nets and introduce star vertices for high fanout. Use fixed IOs and
   fixed cell centers as anchors. Relax vertex locations, recursively bisect
   the region in proportion to usable capacity, then strengthen the spreading
   targets. Cell areas for spreading come from LEF dimensions.
1. **Legalization.** Place taller and wider cells first. Search increasing
   Manhattan distance in site coordinates, weighted by row pitch. Check the
   resulting rows after each insertion. Refine the legal placement in one
   deterministic sweep using the actual pin locations.
1. **Wire estimation.** Resolve assigns onto the same normalized bits used
   by timing. Compute a Manhattan minimum spanning tree over actual pin
   points on each estimated net, multiply microns by the externally supplied
   fF/µm, and convert fF to Liberty units. For 3 to 64 terminals use dense
   Prim. Above 64, use an octant sweep followed by Kruskal. Both compute
   the same metric. Dangling drivers, ideal inputs and clocks are excluded
   from timing wire loads. Clock classification comes from Liberty pin and
   gate roles. The timing kernel adds receiver and external capacitances once.
1. **Atomic sizing.** Try a compatible master at the incumbent position,
   then horizontal neighbor compaction and bounded nearby positions.
   Recheck spacing and pin locations even for a same-size replacement.
   Recompute every net touching a changed cell or displaced neighbor. Seed
   incremental STA with the drivers of all altered loads. The existing
   electrical veto, timing comparison, tie-breakers, area limits and work
   accounting decide the outcome. An infeasible trial, veto, error or
   exhausted budget restores the old state, including row witnesses.
1. **Refinement.** After a productive first timing round, a further global
   sweep may run if the phase has remaining rounds and work. It must pass
   the same electrical and timing improvement tests and consumes the same
   timing budget. The entire sweep rolls back on failure. Area recovery
   uses the resulting fixed timing checkpoint.

This first integration keeps topology fixed. It does not move fanout
optimization into physical synthesis, introduce a new placement-driven
cell objective or optimize a downstream slack or power score. Compare
candidate netlists under identical external conditions. Timing from a
zero-wire run and a run with estimated loads has different boundary
conditions.

## Initial placement parameters

The solver uses dimensionless heuristics. A net with up to 32 distinct
vertices uses a clique. Larger nets use a star to keep the edge count
linear. The first 35 relaxation sweeps use only net attraction. Each of
12 spreading rounds alternates the first cut axis and runs four more
sweeps. The spreading weight rises from 0.005 to 1.8 so available area
has more influence as the solve progresses. The first five rounds limit
bisection depth to 8, then use 10 for finer regions. Relaxation factors
of 1.38 initially and 1.12 during spreading extrapolate each update,
taking smaller steps as the targets change.

At a cut, the solver sorts cells by location and chooses the prefix
closest in area to the usable capacity share. Ties favor the earlier
cut. If only one side has capacity, it receives all cells.

## Local refinement

Visit each movable cell once in netlist order. Try a legal mirror at its
current site, then translations by one site or one cell width horizontally
and by one row vertically. Check every candidate with the same placement
rules used for legalization. Fixed cells and ports stay in place.

Score the full Manhattan tree of each distinct non-clock net touching the
cell. Compare lengths in database units and treat differences within
floating-point roundoff as ties. Keep the best legal improvement and
retain the current pose on a tie.
The score includes primary inputs, so a shorter input connection can outweigh
a longer cell-driven wire. The reported wire load can therefore increase.
Only affected wire loads are recomputed after each accepted move.
`refinement_moves` counts committed translations and in-place mirrors.

## Reported wire estimates

`estimated_nets` counts non-clock nets with a cell driver and at least
one other terminal. `tree_length_um` sums their Manhattan minimum spanning
tree lengths over placed pin and port locations. `wire_capacitance_ff`
uses that same set and excludes receiver and external loads. Primary
inputs can anchor placement without contributing to these totals.
These lengths estimate connectivity before routing.

## Algorithm background

These are standard algorithm families. The particular deterministic
tie-breakers, search bounds, spacing approximation and transaction
integration are implementation choices.

- J. M. Kleinhans et al., *GORDIAN: VLSI placement by quadratic programming
  and slicing optimization*, IEEE TCAD, 1991.
- N. Viswanathan and C. Chu, *FastPlace: efficient analytical placement using
  cell shifting, iterative local refinement and a hybrid net model*, ISPD,
  2004\.
- P. Spindler, U. Schlichtmann and F. M. Johannes, *Abacus: fast legalization
  of standard cell circuits with minimal movement*, ISPD, 2008. Background
  for row legalization. Here the search uses nearest free sites and bounded
  chain shifts.
- H. Zhou, N. Shenoy and W. Nicholls, *Efficient minimum spanning tree
  construction without Delaunay triangulation*, Information Processing
  Letters, 2002.

For flags and examples, see the [driver guide](../../xlsynth-driver/README.md#post-map-physical-synthesis).
