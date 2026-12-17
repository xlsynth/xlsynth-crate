# Floorplan-driven post-map synthesis

The entry point is the complete, flat, technology-mapped module. The
floorplan, LEF geometry and a wire-capacitance coefficient belong to the
caller. No site, cell family, process, PVT corner, file location or reference
placement is selected by the library.

## Calling the library

Use `netlist::sta::physical::PhysicalInputs::load` for paths or
`PhysicalInputs::parse` for already resolved text and a `PhysicalConfig`.

Use `netlist::sta::physical::Placement::place` to place the mapped module
with its masters held fixed. `Placement::verify` checks the result.

`Placement::report` summarizes occupancy and wire estimates.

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

When building the site map, the reader checks the oriented rectangles of
all DEF `FIXED` and `COVER` components in database units. It rejects any
positive-area overlap and names both components. Edges may touch and
halos may overlap. The grid excludes all sites touched by the components,
their halos or placement blockages from movable placement.

The checker rebuilds each movable cell against the immutable site map. It
checks row compatibility, orientation, occupancy, excluded regions and the
supported horizontal spacing constraints. It recomputes the wire loads
from the placed pin locations.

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

1. **Initial placement.** A [quadratic placer](#spring-based-quadratic-placement)
   finds target cell centers. Connections pull cells together while
   spreading distributes them according to available placement area.
1. **Legalization.** Place taller and wider cells first. Search increasing
   Manhattan distance in site coordinates, weighted by row pitch. Check the
   resulting rows after each insertion.
1. **Wire estimation.** Resolve assigns onto the same normalized bits used
   by timing. Compute a Manhattan minimum spanning tree over actual pin
   points on each estimated net, multiply microns by the externally supplied
   fF/µm, and convert fF to Liberty units. Use dense Prim to find the
   length. Exclude dangling drivers, ideal inputs and clocks. Deduce clocks
   from Liberty pin and gate roles.

### Spring-based quadratic placement

Consider a buffer between two fixed I/O pins on the same horizontal line.
Each of its two nets acts like a spring pulling the buffer toward one pin.

```text
  A ----------- [BUF] ----------- Y
x = 0          x = ?           x = 100
```

With equal spring weights, the cost is `x² + (x − 100)²`. It is smallest
at `x = 50`, halfway between the pins. Moving twice as far from a pin
quadruples that spring's contribution to the cost.

For a complete netlist, the placer builds a graph from non-clock nets.
Each distinct cell on a net contributes its center, and each I/O pin
contributes its assigned location. Small nets connect every pair of
vertices (a clique). Large nets connect each vertex to a single movable
helper vertex (a star). Each edge from `i` to `j` acts like a spring
with weight `w_ij`. The quadratic cost sums the weighted squared
distances over all edges.

```math
E_{\mathrm{nets}} = \sum_{(i,j) \in \mathcal{E}} w_{ij}
\left((x_i-x_j)^2 + (y_i-y_j)^2\right)
```

I/O pins and fixed cell centers stay in place. Each relaxation sweep
updates the other vertices in turn, using the weighted average of each
vertex's neighbors as its equilibrium position.

### Why cells need spreading

Several cells can minimize their spring costs at the same location.
To spread them out, the placer recursively splits each region in half.
It uses LEF dimensions to divide the cells between the two halves in
proportion to the usable area on each side.

For example, consider four equal cells and eight sites. Blockages (`#`)
leave one usable site on the left and three on the right. The first
split assigns one cell to the left half and three to the right.

```text
                       Left   |  Right
Available sites      # # # .  |  . . . #
One legal placement  # # # A  |  B C D #
```

Each movable cell gets an additional spring pulling it toward the
centroid of the usable area in its final region. The solver recomputes
these targets and strengthens the spreading springs over successive
rounds. The resulting cell centers can still overlap. The legalizer
assigns cells to compatible sites near those centers. Wire estimation
then uses the actual pin locations on the legalized cells.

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

## Reported wire estimates

`estimated_nets` counts non-clock nets with a cell driver and at least
one other terminal. `tree_length_um` sums their Manhattan minimum spanning
tree lengths over placed pin and port locations. `wire_capacitance_ff`
uses that same set and excludes receiver and external loads. Primary
inputs can anchor placement without contributing to these totals.
These lengths estimate connectivity before routing.

## Algorithm background

These are standard algorithm families. The particular deterministic
tie-breakers, search bounds and spacing approximation are implementation
choices.

- J. M. Kleinhans et al., *GORDIAN: VLSI placement by quadratic programming
  and slicing optimization*, IEEE TCAD, 1991.
- N. Viswanathan and C. Chu, *FastPlace: efficient analytical placement using
  cell shifting, iterative local refinement and a hybrid net model*, ISPD,
  2004\.
- P. Spindler, U. Schlichtmann and F. M. Johannes, *Abacus: fast legalization
  of standard cell circuits with minimal movement*, ISPD, 2008. Background
  for row legalization. Here the search uses nearest free sites.
