# Floorplan-driven post-map synthesis

The entry point is the complete, flat, technology-mapped module. The
floorplan, LEF geometry and a wire-capacitance coefficient belong to the
caller. No site, cell family, process, PVT corner, file location or reference
placement is selected by the library.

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
| Physical configuration | One finite, positive, externally calibrated `capacitance_ff_per_um` scalar. Keep the input outside the source tree. |

The files may be gzip-compressed. Supply technology before cell definitions.
DEF units must divide the LEF database units. Row origins and pitches must
lie on one commensurate grid. Duplicate row coverage counts once, and every
cell needs a complete tiling of its specified site type. The supported cell
orientations are N, FS, FN and S. Rectangular macro obstructions and halos
round outwards onto the site grid.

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
supported horizontal spacing constraints. A group of moves is checked
together, with the original state restored on failure.

The checker takes an implant class, minimum run length and clearance
for each master. The tests supply these values directly. A run of cells
in the same class may extend into whitespace. The checker saves a boundary
between adjacent classes and checks its alignment or clearance against
boundaries in neighboring rows.

The minimum explicit base-row spacer width
guards short vacancies. For implant libraries that omit spacers, the
smallest compatible base-cell width supplies the vacancy guard.

This approximation assumes full lateral implant coverage. It does not
perform polygon DRC, insert fillers, evaluate arbitrary conditional rule
properties, resolve edge-specific spacing tables or guarantee routability.
A placement that satisfies this model still needs independent physical
verification.
