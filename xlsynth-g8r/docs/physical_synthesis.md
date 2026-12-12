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
DEF units must divide the LEF database units.

Routed nets, tracks, movable component coordinates and routing blockages
do not enter the model. The reader rejects unsupported regions, grouping
constraints, partial and soft placement blockages. It expects scalar standard
cell connections and at least one simple RECT per connected physical pin.
For disjoint pin rectangles, the representative point is the nearest point
on their union to the center of the aggregate bounds. ORIGIN is applied
when converting each pin to a point in the cell's coordinate system.
