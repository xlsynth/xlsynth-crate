# `xlsynth-driver` command line interface

The `xlsynth-driver` binary is a "driver program" for various XLS/xlsynth tools and functionality behind a single unified command line interface. It is organized into subcommands.

## Example Usage

While developing you can invoke the driver with `cargo run`. The example below
assumes a toolchain configuration file at `$HOME/xlsynth-toolchain.toml`:

```shell
cargo run -p xlsynth-driver -- --toolchain=$HOME/xlsynth-toolchain.toml \
    dslx2ir ../sample-usage/src/sample.x
cargo run -p xlsynth-driver -- --toolchain=$HOME/xlsynth-toolchain.toml \
    dslx2pipeline ../sample-usage/src/sample.x add1 \
    --delay_model=asap7 --pipeline_stages=2
cargo run -p xlsynth-driver -- dslx2sv-types \
    --dslx_input_file=../xlsynth-codegen/tests/structure_zoo.x \
    --sv_enum_case_naming_policy=unqualified \
    --sv_struct_field_ordering=reversed
```

For a full list of options, run `xlsynth-driver <subcommand> --help`.

## IR output formats

All commands that write IR to stdout or to files default to PIR. The
output options apply after the command's transformation. They do not
change which input dialects a command can read.

| Output options | Result |
| --- | --- |
| `--ir-format=pir` (default) | Preserve PIR extension operations and metadata. |
| `--ir-format=xls-compatible` | Expand supported extensions into ordinary XLS nodes. |
| `--ir-format=xls-compatible --extension-lowering=as-ffi` | Generate calls to FFI helpers so PIR can recover the operations after XLS optimization. |

`--extension-lowering=desugar` is the default for XLS-compatible output.
Both strategies require `--ir-format=xls-compatible` and reject external
block bindings and bidirectional nets. A standalone block that needs FFI
helpers must be emitted as part of a package.

For example, convert a PIR package for use with XLS and then recover
the extension operations.

```sh
xlsynth-driver ir-round-trip design.pir --ir-format=xls-compatible \
  --extension-lowering=as-ffi > wrapped.ir
xlsynth-driver ir-round-trip wrapped.ir --ir-format=pir > recovered.pir
```

When the next step uses upstream XLS, pass `--ir-format=xls-compatible`
to the producing command. To convert an existing PIR file, run
`xlsynth-driver ir-round-trip design.pir --ir-format=xls-compatible > design.ir`.

`--extension-lowering` controls how the driver converts PIR operations to
XLS. Both XLS strategies emit functions before their callers, followed by
blocks in their original child-before-parent order. PIR preserves declaration
order.

When libxls or an upstream tool produces native XLS IR, `--ir-format=xls-compatible`
passes the dump through unchanged, including existing FFI helpers. For example,
`ir2opt wrapped.ir --top=main --ir-format=xls-compatible` keeps the helpers
even with `--extension-lowering=desugar`. PIR output recovers the original
extension operations. To explicitly expand those helpers, run
`ir-round-trip wrapped.ir --ir-format=xls-compatible`. With `--aug-opt=true`,
the optimizer returns PIR, so the requested lowering applies.

Conversion uses the PIR parser for functions and blocks. For pipeline
block dumps, `--output_block_ir_path` requires a toolchain with `codegen_main`.

Only generated IR results are formatted. Input copies, temporary compiler
files and cost measurements keep their original representation.

## Subcommands

### `ir-equiv`

Proves two IR functions to be equivalent or provides a counterexample to their equivalence.

Key flags:

- `--top <NAME>` or per-side `--lhs_ir_top <NAME>` / `--rhs_ir_top <NAME>` to select entry points.
- `--solver <bitwuzla|toolchain|boolector|z3-binary|bitwuzla-binary|boolector-binary>`
- `--flatten_aggregates=<BOOL>`
- `--drop_params <CSV>`
- `--parallelism-strategy <single-threaded|output-bits|input-bit-split>`
- `--assertion-semantics <ignore|never|same|assume|implies>`
- `--assert-label-filter <REGEX>` – include only assertions whose label matches this regex (use `|` to combine multiple labels)
- `--lhs_fixed_implicit_activation=<BOOL>` / `--rhs_fixed_implicit_activation=<BOOL>`
- `--output_json <PATH>` to write the JSON result.

### `ir-equiv-blocks`

Proves two IR blocks to be equivalent by selecting block members from package-form IR inputs (both operands must be packages) and checking function-level equivalence on the lifted blocks (as in `ir-equiv`). Each side retains its calls and the reachable helper definitions from its own package.

Key flags:

- `--lhs_top <NAME>` / `--rhs_top <NAME>` or shared `--top <NAME>` to select block entry points (by block name in each package). If omitted, the package `top` block is used when present; otherwise the first block member is selected.
- `--solver <bitwuzla|toolchain|boolector|z3-binary|bitwuzla-binary|boolector-binary>`
- `--flatten_aggregates=<BOOL>`
- `--drop_params <CSV>`
- `--parallelism-strategy <single-threaded|output-bits|input-bit-split>`
- `--assertion-semantics <ignore|never|same|assume|implies>`
- `--lhs_fixed_implicit_activation=<BOOL>` / `--rhs_fixed_implicit_activation=<BOOL>`
- `--output_json <PATH>` to write the JSON result.

### `ir-prove-operand-gate`

Proves that conditionally clamping bits of a selected function operand preserves
the function's complete return value for every possible input. All requested
sites are clamped together in one proof. The predicate is evaluated in the
original function: when it is false, each operand is unchanged; when true,
the selected bits are replaced with the clamp constant. Assertions are ignored
when comparing returns.

```shell
xlsynth-driver ir-prove-operand-gate design.ir \
  --top main --consumer shrl.42 --operand 0 \
  --start 0 --width 4 --when near.17 --clamp 0
```

Flags:

- `--top <FUNCTION>` selects the function; it overrides a package top. Without
  a package top, the sole function is selected automatically; packages with
  several functions require `--top`. A package top that is a block also
  requires an explicit function name.
- `--when <NODE>` selects a one-bit predicate node in the selected function.
  Node references can be printed names (including `shrl.42`) or numeric `id=`
  values. The predicate must not depend on a targeted consumer.
- `--consumer <NODE> --operand <INDEX> --clamp <VALUE>` describes one site.
  Operand indexes are zero-based, in XLS IR operand order. Constants are
  unsigned decimal, `0x` hexadecimal, or `0b` binary; they must fit the
  selected width, with no truncation.
- `--start <BIT> --width <COUNT>` optionally selects `[start, start + width)`
  (bit zero is least significant). Both flags must occur together. Without
  them, the whole bits-typed operand is clamped.
- `--sites-json <PATH>` selects several simultaneous sites instead of the
  single-site flags. The file is an array of objects with `consumer`,
  `operand`, and string `clamp` fields, and optional `start` and `width`
  fields. Both optional fields must be present together. Empty site arrays,
  duplicate/overlapping operand slices, and unobservable consumers are errors.
- `--time-limit-ms <MS>` limits each Bitwuzla satisfiability check; no limit by
  default. The in-process Bitwuzla backend must be enabled in the build.
- `--format <text|json>` selects deterministic output (`text` by default).

Multiple sites example (`sites.json`):

```json
[
  {"consumer":"shrl.42","operand":0,"start":0,"width":4,"clamp":"0"},
  {"consumer":"add.53","operand":1,"start":4,"width":4,"clamp":"0x3"}
]
```

```shell
xlsynth-driver ir-prove-operand-gate design.ir --top main \
  --when near.17 --sites-json sites.json --format json
```

The result is `proved`, `counterexample` (including parameter values and
original/gated returns), or `unknown` with a reason. A separate predicate
reachability check reports `reachable`, `unreachable`, or `unknown`; a proof
with an unreachable predicate has `vacuous: true`. Exit codes are 0 for
`proved`, 1 for `counterexample`, 3 for `unknown`, and 2 for input or solver
errors. This command operates on functions; blocks and procs are not supported.

### `ir-toggle-hotspots`

Runs an ordered `.irvals` stimulus sequence through a selected package function
and ranks the most active IR values. This does not lower IR to an AIG; use
`aig-toggle-hotspots` to analyze a separately produced gate artifact.
Each pair of adjacent samples is one transition. An IR word toggle counts once
when any output bit changes; `bit_toggles` counts every flipped bit. Only nodes
that toggle appear in the report.

```shell
xlsynth-driver ir-toggle-hotspots design.ir \
  --top main --input-irvals stimulus.irvals --limit 30 --format json
```

Flags:

- `--input-irvals <PATH>` (required) reads at least two named or positional
  records in the same format as other `.irvals` commands. Samples must match
  the function's parameter types, including tuples and arrays.
- `--top <FUNCTION>` overrides the package top; without a top, a sole function
  is selected. Packages with several functions require this flag.
- `--limit <COUNT>` prints up to COUNT words (default 20). Equal activity is
  ordered by IR node ID.
- `--format <text|json>` chooses text (default) or structured JSON.

Inline invokes and counted loops before using this command.

### `aig-toggle-hotspots`

Ranks output-reachable AND2 gates in an existing combinational `.aag`, `.aig`,
`.g8r`, or `.g8rbin` artifact on an ordered `.irvals` stimulus. Use the separate
`ir2g8r` lowering command to choose optimization flags and produce an artifact.
This command does not lower IR. Each adjacent sample pair is one transition;
only gates that toggle appear. JSON contains `sample_count`, `transition_count`,
and a ranked `gates` array with `node_id`, `toggle_count`, and `sources`.

```shell
xlsynth-driver ir-prep-for-gates design.ir --top main \
  --track-pir-node-ids=true --enable-formal-array-alias-analysis=false \
  > prepared.ir
xlsynth-driver ir2g8r design.ir --top main \
  --track-pir-node-ids=true --enable-formal-array-alias-analysis=false \
  --bin-out design.g8rbin > /path/to/design.g8r
xlsynth-driver aig-toggle-hotspots design.g8rbin \
  --input-irvals stimulus.irvals --source-ir prepared.ir --format json
```

Flags:

- `--input-irvals <PATH>` (required) reads at least two named or positional
  `.irvals` records in order. Inputs must match the effective AIG interface.
- `--source-ir <PATH>` provides the exact IR used for lowering, supplies its
  parameter names and types, and labels stored provenance IDs with operation
  names. For a rewritten lowering, supply its prepared IR using the same
  lowering flags. Use `--top <FUNCTION>` to select a function in this package.
- `--fn-type <FN_TYPE>` imposes an explicit typed interface on flattened AIGER
  inputs (for example, `'(bits[8], bits[8]) -> bits[8]'`). With `--source-ir`,
  this type must agree with the selected IR function.
- `--limit <COUNT>` prints up to COUNT gates (default 20). Ties are ordered by
  AIG node ID.
- `--format <text|json>` chooses text (default) or structured JSON.

Native `.g8r` and `.g8rbin` files retain source node IDs when generated with
`--track-pir-node-ids=true`; `--source-ir` resolves those IDs to names and ops.
AIGER does not carry these IDs, so its `sources` arrays are empty. Repacking an
interface with `--source-ir` or `--fn-type` does not regenerate provenance.
Source IDs are associations, not exact output-bit matches; serialized artifacts
do not retain the lowering map needed to identify individual IR bits. Supply the
IR matching the artifact, such as the prepared IR written with
`ir2gates --prepared-ir-out` when the lowering performs IR rewrites.

### `lib2proto`: liberty files to proto

Use `--reference-buffer-cell <CELL>` to record a library-specific ordinary
non-inverting buffer for default input driving (default: unspecified).
The cell is validated after filtering and must have one input and one output.
Use `--default-output-load <CAPACITANCE>` to record an independent positive finite
output load in the library's declared capacitance units (default: unspecified).
Missing/invalid capacitance units are rejected when setting the load. Direct ABC
mapping uses these defaults unless explicit mapping constraints are supplied;
there is no buffer-capacitance multiplier or implicit load fallback. These are
user-selected flow metadata, not Liberty source attributes. For a library with
`capacitive_load_unit (1, pf)`, this example records a 5 fF load:

```shell
xlsynth-driver lib2proto /path/to/cells.lib \
  --reference-buffer-cell BUF --default-output-load 0.005 --output cells.proto
```

Liberty files can be unwieldy and large in their textual form -- this command reformats the data
for streamlined querying, e.g. by the `gv2ir` subcommand.

```shell
xlsynth-driver lib2proto \
  --output /tmp/asap7.notiming.nopower.proto \
  ~/src/asap7/asap7sc7p5t_28/LIB/NLDM/*TT*.lib
```

Use `--provenance <TEXT>` to attach a free-form source identifier to the
generated library, for example a PDK release name or source-control commit.
The value is preserved verbatim in `Library.provenance`:

```shell
xlsynth-driver lib2proto \
  --output /tmp/asap7.proto \
  --provenance 'asap7 commit abcde1234' \
  /path/to/asap7/LIB/NLDM/SS/*_RVT_SS_*.lib
```

Timing and dynamic-power payloads are independently excluded by default. Pass
`--include-timing` to preserve timing arcs, the nominal delay/transition and
constraint tables consumed by the deterministic evaluator, and
`lu_table_template` definitions. Pass `--include-power` to preserve `nom_voltage`,
`internal_power` groups, and `power_lut_template` definitions.
For example, the two standard variants are:

```shell
xlsynth-driver lib2proto \
  --output /tmp/asap7.notiming.nopower.proto \
  /path/to/asap7/LIB/NLDM/SS/*_RVT_SS_*.lib

xlsynth-driver lib2proto \
  --output /tmp/asap7.timing.power.proto \
  --include-timing \
  --include-power \
  /path/to/asap7/LIB/NLDM/SS/*_RVT_SS_*.lib
```

The flags are independent, so timing-only and power-only payloads can also be
generated when needed.

`lib2proto` emits the `liberty.Library` format defined in
`xlsynth-g8r/proto/liberty.proto`. The wire format uses float32 table values,
typed enums for standard Liberty vocabularies, and library-wide interned
strings, axis vectors, and table shapes. Loaders expand it to strings, float64
values, and inline table geometry for the in-memory evaluator API. Loaders accept
V4, V5, and V6 of xlsynth-g8r's protobuf import contract; these are not Liberty
file format versions. V4 lacks reliable pin-driver and sizing-restriction coverage;
V5 lacks reliable sizing-restriction coverage. Both can be inspected and their
timing payloads read. V5 also supports Boolean evaluation, but structural
INV/NAND2 mapping, area mapping, and register cell selection require
regeneration from source Liberty with the current `lib2proto`. V4 also
requires regeneration for Boolean evaluation and behavior-dependent timing or
power analysis. V3 and earlier formats remain incompatible.
In Rust, `xlsynth_g8r::liberty_proto` contains the generated wire types, while
`xlsynth_g8r::liberty_model` contains the normalized evaluator-facing types.

Use `--cell-filter-policy <PATH>` to remove unavailable cells while generating
the proto. Policy files contain ordered `exclude REGEX` and `include REGEX`
rules, with blank lines and lines beginning with `#` ignored. Each cell starts
with its native Liberty `dont_use` value, then matching rules are applied in
file order; the last matching rule wins. This permits a later `include` rule to
re-enable an intentional exception:

```text
exclude ^FILLER.*
exclude ^DECAP.*
include ^INVx1_ASAP7_75t_R$
```

```shell
xlsynth-driver lib2proto \
  --cell-filter-policy /path/to/asap7.policy \
  --output /tmp/asap7.usable.notiming.nopower.proto \
  /path/to/asap7/LIB/NLDM/SS/*_RVT_SS_*.lib
```

Unfiltered protos preserve native cell-level `dont_use` metadata. Filtered
protos omit cells whose final policy state is `dont_use` and record retained
cells with `dont_use: false`.

Outputs ending in `.textproto` use indented multiline protobuf text format and
include comments identifying the schema file and message type.

When Liberty files omit native `threshold_voltage_group` metadata, use repeated
`--vt-group <NAME:CLASS_INDEX:REGEX>` rules to classify cell names and define
relative VT speed classes. Class `0` is nominal; larger values are faster and
smaller values are slower. Regex rules and native Liberty VT metadata are
mutually exclusive; if any rules are supplied, every cell must match exactly one
rule.

Example for the extracted ASAP7 standard-cell TT Liberty files (intentionally
excluding SRAM libraries):

```shell
xlsynth-driver lib2proto \
  --output /tmp/asap7.proto \
  --vt-group 'RVT:0:_R$' \
  --vt-group 'LVT:1:_L$' \
  --vt-group 'SLVT:2:_SL$' \
  /path/to/asap7/LIB/NLDM/TT/*_RVT_TT_*.lib \
  /path/to/asap7/LIB/NLDM/TT/*_LVT_TT_*.lib \
  /path/to/asap7/LIB/NLDM/TT/*_SLVT_TT_*.lib
```

### `liberty-proto-info`: inspect a Liberty proto

Reports file identity, generation metadata, and structural counts for a binary
Liberty proto or textproto. Inputs may be gzip-compressed by appending `.gz`.
For compressed inputs, size and SHA-256 describe the stored compressed file.
Newly generated protos list the source Liberty basenames in their original
parsing order.

```shell
xlsynth-driver liberty-proto-info /path/to/asap7.proto
xlsynth-driver liberty-proto-info /path/to/asap7.proto.gz
```

The report includes file size and SHA-256, provenance, source files, total,
combinational, sequential, and native `dont_use` cell counts, LUT templates,
timing arcs, internal-power groups and tables, and nominal voltage.
When present, it also reports the reference input buffer and default output
load with the library's capacitance units.

All `xlsynth-driver` subcommands that consume a Liberty proto accept `.proto`,
`.textproto`, `.proto.gz`, and `.textproto.gz`. `lib2proto` itself emits
uncompressed `.proto` or `.textproto` files.

### `lib-query`: query Liberty AST blocks

Runs a rough XPath-like query over Liberty AST blocks and prints matching paths/blocks.

```shell
xlsynth-driver lib-query ~/asap7.lib.gz "//cell[qual0='NAND2']//timing"
```

Key flags:

- `--max-matches <N>`: maximum number of matches to print (default: `20`).
- `--path-only`: print only matched paths (suppress full block debug dumps).
- `--jsonl`: emit each match as one JSON line with fields `path` and `block`.

Regex predicate example:

```shell
xlsynth-driver lib-query ~/asap7.lib \
  "//cell[matches(qual0, '^(NAND2|NOR2)$')]//timing" \
  --max-matches 10 --path-only
```

### `gv2pb` — encode a mapped netlist

Packs all modules from a gate-level Verilog file (`.gv`, `.v`, or either with
`.gz`) into a binary netlist protobuf. Instances with the same cell type and
ordered pins share one interface, and connections refer to nets by index.
Cell and pin names come from the netlist, so no Liberty library is needed.
The GV reader accepts named-pin instances and wiring such as aliases, selects,
concatenations, literal tieoffs, and `tran` connections. Logic must be mapped
to cells. Non-ANSI module headers must list each declared port exactly once.
Empty positional slots and repeated port names cannot be represented.

```shell
xlsynth-driver gv2pb design.gv.gz -o design.pb
```

- `-o, --output <PATH>` writes the binary protobuf to a file. The default is stdout.

The protobuf captures the parsed netlist and omits comments and attributes.
Unknown literals such as `4'bxxxx` retain their width and unfurl as `4'hx`.
`gv2pb` rejects literals that mix known and unknown digits (such as
`4'b10x1`), high-impedance digits (`z` and `?`), and named or arrayed
`tran` instances. Use an explicit width for decimal tieoffs above
2,147,483,647 so their extension into wider nets is unambiguous.
Concatenations can nest up to 48 levels in the binary format.
See the [netlist schema](../xlsynth-g8r/proto/netlist.proto).

### `pb2gv` — emit a mapped netlist as Verilog

Renders every module in a binary netlist protobuf as canonical gate-level
Verilog, in module order. Whitespace, declaration layout, and literal spelling
can differ from the input used by `gv2pb`.

```shell
xlsynth-driver pb2gv design.pb > restored.gv
```

- `-o, --output <PATH>` writes the Verilog to a file. The default is stdout.

### `gv2ir`: gate-level netlist to IR

```shell
xlsynth-driver gv2ir \
  --netlist ~/my_netlist.v \
  --liberty_proto ~/asap7.proto > ~/my_netlist.ir
```

- Optional flags:
  - `--module_name <NAME>` – select the netlist module to convert. Required when the netlist contains multiple modules.
  - `--collapse_sequential <BOOL>` – if true (default), collapse sequential state variables by substituting next_state during projection. If false and a pin function references a sequential state variable (e.g., `IQ`/`IQN`), projection will fail.
  - `--output_function_name <NAME>` – override the emitted XLS IR function name. Use this when the netlist module is named `top`, because `top` is reserved in XLS IR.

Example (ASAP7):

```shell
xlsynth-driver gv2ir \
  --netlist add_mul.vg \
  --liberty_proto ~/asap7.proto \
  --module_name top \
  --output_function_name top_fn > add_mul.ir
```

### `gv2block`: gate-level netlist to Block IR

Converts a techmapped gate-level netlist plus Liberty proto into an XLS block IR package. Cells are defined as separate blocks instantiated in the top block. The netlist must contain exactly one module. Preserved `assign` / `tran` statements are accepted only when they are wiring artifacts such as aliases, slices, concats, or literal tieoffs; top-level combinational assign logic must be technology-mapped into cells first.

Module, top-level port, and instance names are legalized to XLS identifiers, with deterministic collision handling. Reserved words receive an underscore suffix: for example, a module named `top` produces package `top_` with top block `top_`. Valid, non-colliding names are preserved. Instance input connections are checked against their cell signatures; explicitly empty input connections remain tied to zero, while missing or incorrectly sized inputs are rejected.

`gv2block` rejects functional clock gates because its FF block would lose the
capture enable. Use `stitch-equiv` for a proof or `gv-eval --sequential` for
cycle-level evaluation of supported gated netlists.

```shell
xlsynth-driver gv2block \
  --netlist ~/my_netlist.v \
  --liberty_proto ~/asap7.proto > ~/my_netlist.block.ir
```

### `export-bx-stdlib`

Writes the [BX standard library](../xlsynth-bx-stdlib/README.md#using-the-bx-routines)
embedded in the driver to disk, including the Bedrock blocks and their DSLX
dependencies. No repository checkout is needed.

- `--output-dir <DIR>` (required): write the `.bx` and `.x` files directly into
  `<DIR>`, without a `modules/` subdirectory. The driver creates missing parent
  directories. The destination must be absent or empty; the driver never
  overwrites existing files.

```shell
xlsynth-driver export-bx-stdlib --output-dir third_party/bx-stdlib
xlsynth-driver bx2ir design.bx --dslx-path third_party/bx-stdlib
```

Exporting does not change import resolution. Instead of passing `--dslx-path`
on each invocation, add `"third_party/bx-stdlib"` to the `dslx_path` array
under `[toolchain.dslx]` in `xlsynth-toolchain.toml`.

### `bx2ir`: BX to Block IR

Compiles a `.bx` file to a block IR package on stdout. A BX pipeline
declares the registers between stages and can use blocks and functions from BX
libraries or call imported DSLX functions for the combinational work. `bx2ir`
preserves block instances, registers and ordinary function calls. When treating
a call or tuple as a single node creates an apparent combinational cycle across
instances, `bx2ir` inlines calls and simplifies tuple accesses on the affected
paths to expose the actual dependencies.

This `mul_inc.bx` captures a product on one clock edge and the incremented
product on the next.

```text
use std;

block mul_inc(clk, a: u8, b: u8) -> u16 {
    reg product: u16;
    reg result: u16;
    product := std::umul(a, b);
    result := product + u16:1;
    result
}
```

```shell
xlsynth-driver bx2ir mul_inc.bx > mul_inc.ir
xlsynth-driver block2sv mul_inc.ir > mul_inc.sv
```

- `--ir-format=pir` (default) preserves PIR extensions, including
  `source_name` on explicitly named block instances and
  `source_replica_index` on their copies in unrolled loops. For upstream
  XLS, use `--ir-format=xls-compatible` to lower extensions and omit this
  metadata.
- `--source-positions` records standard XLS file numbers and node positions.
- `--source-map-out <PATH>` writes a JSON array of BX source ranges and adds
  their start positions to the IR nodes. Keep the catalog with the matching
  IR for `block2sv`.
- `--validity-out <PATH>` writes a JSON map of
  [payload guards](../xlsynth-bx/README.md#block-validity) keyed by emitted
  IR block name. Only explicit rules are exported, using physical input,
  output or register names and any remaining tuple indices. The map omits
  unannotated blocks and does not record proof results. Keep it with
  the matching IR. By default no map is written. This option works with
  either IR format and does not change the emitted IR. Both JSON output
  paths must be distinct from each other, the BX source, linked IR, and
  imported BX or DSLX files.
- `--top <BLOCK>` selects a block in the emitted package. A BX file with one
  block selects it automatically. A file with multiple blocks selects its
  unique `pub block`, or requires `--top` if that choice is ambiguous.
- `--link-ir <PACKAGE>` supplies an existing XLS IR package for `extern fn`
  and `extern block` declarations. By default, compilation starts with an
  empty package named after the BX file stem, or `design` if the stem cannot
  serve as an IR package name. BX `use` declarations resolve `.bx` and `.x`
  modules on the search path.
- `--dslx-path 'dir1;dir2'` sets the BX and DSLX module search directories in
  order, overriding the directories from the toolchain configuration. The
  directory containing the BX input is also searched after these directories.
- `--dslx-stdlib-path <DIR>` overrides the toolchain's DSLX standard library
  directory. The default uses the configured directory or the bundled library.
- `--warnings-as-errors[=true|false]` defaults to `true`. Warnings from the
  input file or its BX imports stop compilation. Use
  `--warnings-as-errors=false` to print the warnings to stderr and continue.
  Omit `clk` to declare a combinational module, as in
  `block add(a: u8, b: u8) -> u8 { a + b }`. When the block only computes
  a value, put `#[allow(combinational_block)]` before its declaration to opt in
  to a module interface.
- `--reset-active-low[=true|false]` selects active-low reset for the block
  hierarchy. Defaults to `false` (active-high). The bare flag enables it.
- `--reset-asynchronous[=true|false]` selects asynchronous reset for the
  block hierarchy. Defaults to `false` (synchronous). The bare flag enables it.

`bx2ir` infers a reset port for an ordinary BX block that initializes a
register or instantiates a child that needs reset. Explicit `clk, rst`
signatures require `#![allow(block_reset_signal)]` in their defining BX file.
Both reset flags apply to inferred and explicit ports.

### `bx-fn-eval` evaluates a BX function over an input file

Evaluates a function once per `.irvals` record and prints one typed XLS IR
result per line, in input order. For example, given this `math.bx`:

```text
fn add(a: u8, b: u8) -> u8 { a + b }
```

```shell
cat > inputs.irvals <<EOF
(bits[8]:1, bits[8]:2)
(bits[8]:3, bits[8]:4)
EOF
xlsynth-driver bx-fn-eval math.bx --top add --input-ir-path inputs.irvals
# bits[8]:3
# bits[8]:7
```

Both backends check `assert!(predicate, "label")` and
`assert_eq(actual, expected)` in the selected function and its BX helpers.
On the first failure, evaluation stops and reports the input record number
and the check's source location. Results for earlier records remain on stdout.

- `--top <FUNCTION>` (required) names an ordinary, non-parametric free
  function defined in the input file. It can be private or `pub`. Blocks,
  methods, tests, properties, externs, and imported functions are not entry
  points. A concrete wrapper can call a parametric helper.
- `--input-ir-path <PATH>` (required) reads either positional tuples or named
  argument sets. Use one form throughout the file. Named records must supply
  each BX parameter exactly once, in any order: `{b: bits[8]:2, a: bits[8]:1}`
  is equivalent to the first tuple above. A single positional argument still
  needs parentheses, for example `(bits[8]:42)`.
- `--eval-mode <interp|pir-interp|jit>` defaults to `interp`, as in
  `dslx-fn-eval`. In BX, `interp` and `pir-interp` both use the native PIR
  interpreter. `jit` compiles once with Cranelift for the entire file and
  fails for unsupported types such as zero-length arrays rather than falling
  back to the interpreter.
- `--link-ir <PACKAGE>` supplies IR implementations of BX externs. Only
  externs reached by the selected function need implementations. The default
  is an empty package.
- `--dslx-path 'dir1;dir2'` and `--dslx-stdlib-path <DIR>` override toolchain
  import paths as in [`bx2ir`](#bx2ir-bx-to-block-ir). The input file's
  directory is also searched.
- `--warnings-as-errors[=true|false]` defaults to `true`. Set it to `false`
  to print BX warnings to stderr and continue.

### `bx-test` runs BX unit tests, QuickChecks and invariants

Runs the `#[test] fn`, `#[test] block`, `#[quickcheck] fn`,
`#[quickcheck] block`, and `#[invariant] block` declarations in the input file.
Results are reported in declaration order and each test starts with fresh state.
Imported modules provide functions, blocks, types, and constants. Run
`bx-test` on a library's own file to execute its tests.

```shell
xlsynth-driver bx-test counter.bx
xlsynth-driver bx-test counter.bx --block-backend vastly
xlsynth-driver bx-test counter.bx --cross-check-backend pir
xlsynth-driver bx-test counter.bx --cross-check-backend vastly
xlsynth-driver bx-test design.bx --dslx-path='lib;models' --link-ir=externs.ir
```

The command writes each test's result and the pass/fail counts to stdout.
An assertion failure produces a source diagnostic on stderr. The remaining
tests still run, and the command exits with a nonzero status if any test fails.

Function tests and QuickChecks run as ordinary PIR functions, including
assertions in the BX helpers they call. BX compiles each function once with
Cranelift and uses the PIR interpreter for unsupported operations or types.
Function QuickChecks use the same seed and default trial count as block
QuickChecks, but ignore simulator selection and have no four-valued run.

- `--dslx-path 'dir1;dir2'` sets the BX and DSLX import directories, overriding
  the toolchain search path. The input file's directory is also searched.
- `--dslx-stdlib-path <DIR>` overrides the configured or bundled DSLX standard
  library directory.
- `--link-ir <PACKAGE>` supplies the IR implementations of BX externs. The
  default is an empty package.
- `--warnings-as-errors[=true|false]` defaults to `true`. Set it to `false`
  to print source warnings and run the tests.
- `--reset-active-low[=true|false]` configures reset polarity for the
  block hierarchy. The default is active-high. Tests use synchronous reset
  and `tick!(rst: true)` asserts reset at an edge with either polarity.
- `--block-backend <cranelift|pir|vastly>` selects the primary simulator for
  clocked unit tests and block QuickChecks. The default is Cranelift. `pir` runs
  the PIR interpreter. `vastly` runs generated SystemVerilog and checks
  unknown power-up state. Unit tests start DUT registers at zero with
  Cranelift or PIR, and at X with Vastly. Sampling an unknown value fails
  a unit test. QuickCheck always runs seeded concrete trials. Vastly as
  primary also reports a separate run from X for each trial.
- `--cross-check-backend <cranelift|pir|vastly>` adds a second simulator,
  disabled by default. Choose a different backend from the primary. Both
  start from identical concrete registers (zero for unit tests, seeded for
  QuickCheck) and compare samples, committed registers and whether an edge
  assertion fired. Choosing Vastly as the peer does not trigger an X run.
  As primary, Vastly still runs from X separately. Cranelift falls back
  to PIR for unsupported types or operations only when running alone.
  Invariants keep PIR as primary. If the requested peer is PIR, the
  selected block backend becomes the peer for invariants.
- `--quickcheck-trials <COUNT>` sets the default number of random trials per
  QuickCheck or invariant (positive, default 1,000). A concrete failure stops
  that property. A function or block may override the count with
  `#[quickcheck(test_count=N)]`. A function may instead request
  `#[quickcheck(exhaustive)]` for up to 48 input bits.
- `--invariant-cycles <COUNT>` sets the positive number of sampled cycles per
  invariant trial. The default is 16.
- `--seed <U64>` seeds parameter and DUT register generation for each randomized
  property. By default the command chooses one fresh seed and prints it with
  each result. To replay a failure, rerun with the same options and the printed
  seed, for example `xlsynth-driver bx-test design.bx --seed=42`. Zero is a
  valid explicit seed. Exhaustive cases do not use a seed.
- `--cross-check-vastly` is a legacy shorthand for selecting Vastly as the
  peer and also reporting X runs for block QuickChecks and invariants. It cannot
  be combined with `--cross-check-backend`.
- `--max-rtl-expansion-nodes <COUNT>` limits the additional IR nodes used to expand
  maps, counted loops, and nested calls in each test or property run with
  Vastly. Repeated hardware instances each count toward the limit. The
  default is 16,777,216 nodes.

Every BX `assert!` requires a string label matching `[A-Za-z_][A-Za-z0-9_]*`
and unique within its function, block, test, or QuickCheck. For example:
`assert!(ready, "ready_after_reset");`

Reset edges suppress hardware assertion failures and commit register updates.
Unit tests, QuickCheck and invariant trials ignore `assumed_in_bounds`,
clamping out-of-range reads and skipping out-of-range updates.

See the [BX unit test examples](../xlsynth-bx/README.md#unit-tests) for
combinational assertions and a clocked test with a table of drive/expect pairs.
The [function QuickCheck example](../xlsynth-bx/README.md#function-quickcheck-properties)
checks an arithmetic property. The
[clocked QuickCheck example](../xlsynth-bx/README.md#clocked-quickcheck-properties)
checks a counter against a reference using a randomly generated sequence of drives.

### `bx-prove-validity` checks a block's validity contract

```shell
xlsynth-driver bx-prove-validity transform.bx --top transform_pipe --solver bitwuzla
xlsynth-driver bx-prove-validity transform.bx --top transform_pipe --mode bmc --max-depth 8
```

Checks the selected block's [`prove_validity!` declaration](../xlsynth-bx/README.md#block-validity).
Write port rules as `x when valid_in` or `out.data when out.valid`.
Only register lemmas use a prefix, as in `state data_q when valid_q`.
Two copies may differ on invalid inputs but must always agree on observable
outputs, including the valid bits. They start with independent arbitrary
register values. If the block has reset, both take an asserted reset edge
before the first sample. Otherwise checking starts at power-up.

The BX invariant runner checks the port contract directly. If induction
stays open, raise `--max-depth` or add a `state` rule. Each such rule is a
lemma that the runner must prove, not an assumption. A counterexample
replays the initialized trace with inputs and registers for both copies.
An open induction step is inconclusive. Missing rules, counterexamples,
inconclusive results and errors return a nonzero exit status.

- `--top <BLOCK>` selects the block. BX defaults to the sole block or the
  unique `pub block`. If neither is unique, specify `--top` explicitly.
- `--mode <induction|bmc>` defaults to `induction` for an unbounded proof.
  `bmc` checks a bounded prefix only.
- `--max-depth <K>` sets the maximum induction depth or number of sampled
  cycles for BMC. The default is 16. The initial reset edge does not count.
- `--solver <SOLVER>` defaults to in-process Bitwuzla. Run with `--help`
  for the choices in your build.
- `--time-limit-ms <MS>` sets a positive time limit per Bitwuzla check.
  The default is unlimited.
- `--reset-active-low[=true|false]` selects synchronous reset polarity.
  The default is active-high. Traces print `rst=true` for an asserted reset
  with either polarity.

### `bx-prove-quickcheck` proves function and block properties

Proves the `#[quickcheck] fn` and `#[quickcheck] block` declarations in a BX file.
The SMT solver checks whether any legal arguments can make an active assertion
fail, including in a BX helper, or make the property return `false`.
For a block, the command unrolls the ticks into word-level IR and checks
all possible initial DUT register values.
For `assumed_in_bounds=true`, it also checks whether
substituting arbitrary results for out-of-range accesses can change a
sampled value, an active hardware assertion or a committed register. A block can
tick inside a loop over a fixed-size array. Stimulus
can control reset, load enables, and the values sampled at each edge.

```shell
xlsynth-driver bx-prove-quickcheck counter.bx
xlsynth-driver bx-prove-quickcheck design.bx --solver=bitwuzla --time-limit-ms=30000
```

- `--solver <SOLVER>` selects an SMT backend and defaults to in-process
  Bitwuzla. Build with `with-bitwuzla-system` or `with-bitwuzla-built` to use
  that backend. Run the command with `--help` for the choices in your build.
- `--time-limit-ms <MS>` sets a positive per-check time limit for in-process
  Bitwuzla. The default is unlimited.
- `--dslx-path 'dir1;dir2'` sets the BX and DSLX import directories. The
  default uses the toolchain search path and the input file's directory.
- `--dslx-stdlib-path <DIR>` overrides the configured or bundled DSLX standard
  library directory.
- `--link-ir <PACKAGE>` supplies IR definitions for BX externs. The default
  is an empty package.
- `--warnings-as-errors[=true|false]` defaults to `true`. Set it to `false`
  to print source warnings and continue.
- `--reset-active-low[=true|false]` configures synchronous reset polarity for
  the block hierarchy. The default is active-high.

For a failed reference assertion or property, BX replays the counterexample
and reports the failing check and named inputs. For a block, the report
also includes initial register values and a stimulus trace. If only the
bounds observability check fails, BX reports the solver's inputs, any initial
register values and arbitrary values for marked accesses without replay.

The result is inconclusive if the solver returns unknown, the property is
unsupported or the proof exceeds the expansion limit. The command checks
the remaining properties and exits successfully only if it finds at least
one property and proves them all. See the clocked counter example and proof limits in the
[BX guide](../xlsynth-bx/README.md#bounded-proofs-for-clocked-properties).

### `bx-prove-invariant` checks per-cycle properties and their helper lemmas

By default, the command checks each private `#[invariant]` block in the input
file with fresh symbolic data inputs each cycle. The block's trailing Boolean
defines the predicate for the current cycle. An induction proof establishes
that it stays true on every legal execution from the specified initialization,
for arbitrarily many cycles. In BMC mode, a successful result covers the
sampled prefix. The command checks every named `#[lemma]` by default. An
`Induct` tactic selects the lemmas for its proof. The prover checks that
arbitrary out-of-range results of marked array operations cannot change
the selected observations or any committed register.
Both modes also check inline `assert!` statements in the selected hierarchy.
Use `--top` for a direct proof without an invariant harness.

```shell
xlsynth-driver bx-prove-invariant parity.bx --engine=bitwuzla --max-depth 8
xlsynth-driver bx-prove-invariant fifo.bx --mode=bmc --max-depth 32
xlsynth-driver bx-prove-invariant counter.bx --top counter
```

- `--engine bitwuzla` uses the in-process Bitwuzla engine (default). Build the
  driver with `with-bitwuzla-system` or `with-bitwuzla-built` to enable it.
- `--mode induction|bmc` selects k-induction (default) or bounded model checking.
- `--top BLOCK` checks the conjunction of the inline assertions in a concrete
  root block and its children. For marked array accesses, it compares
  ordinary data outputs and committed registers. The block must contain
  an assertion or a marked access. Use a concrete wrapper to specialize a parametric
  block. This option conflicts with `--invariant`. See the
  [inline assertion example](../xlsynth-bx/README.md#proving-inline-block-assertions).
- `--assertions LABEL,...` requires `--top` and selects all instances of the
  listed labels. By default all inline assertions are checked.
- `--invariant NAME` checks the private `#[invariant]` block with that exact
  name. By default the command checks every invariant in the input file.
- `--tactic-json PATH` (alias `--tactic_json`) reads a proof tactic for the
  block selected by `--invariant`. In induction mode, `Induct` checks one
  clock step on the selected block. Each child used by `UseInvariant` is
  proved independently by k-induction up to `--max-depth`.
- `--max-depth <K>` sets the maximum induction depth or the number of BMC
  samples. The default is 16. When the block declares reset, its initial reset
  edge precedes the first sample.
- `--time-limit-ms <MS>` sets a positive time limit per solver query.
- `--dslx-path`, `--dslx-stdlib-path`, `--link-ir`, `--warnings-as-errors`, and
  `--reset-active-low` have the same behavior as in `bx-test`.

In direct induction and BMC, BX replays a reachable reference failure on
the original circuit. For an observability failure alone, BX reports the
solver's initial register values, input frames and arbitrary values for
marked accesses without replay. An open induction
step at the depth limit, an unsupported operation,
or a solver timeout yields an inconclusive result. Each property is reported
separately. The command exits successfully when every selected property passes
and at least one was checked. Three runnable examples compare DSLX state
machines using the same input stream and show the effect of induction depth
and a checked helper lemma.
[Observational equivalence case studies](examples/bx-observational-equivalence/README.md)

For a worked example of `--tactic_json`, including how to choose `#[lemma]`
bindings and interpret a failed proof, see the
[BX induction guide](../xlsynth-bx/docs/induct.md).

### `bx-to-lean`: BX to raw and readable Lean

Generate a clock-step model from a BX block. Proofs can use its declared
register, input, and output field names. For example, this block outputs the
old value of `count`, then captures `x` on the clock edge unless reset is active.

```text
struct Outputs { seen: u8, valid: bool }
block counter(clk, x: u8) -> Outputs {
    reg count: u8 = 0;
    count := x;
    Outputs { seen: count, valid: true }
}
```

```shell
xlsynth-driver bx-to-lean counter.bx --output-dir lean
```

Choose either `--project-dir` or `--output-dir`.

- `--project-dir <DIR>` adds the selected block and its descendants to a new
  or existing Lean project. Each concrete block gets a physical model and a
  source-typed model. For instance, export `Reg` by itself and then export
  `Swap` into the same directory. A proof of `Swap` can import both
  `XlsTyped.Swap` and an independent proof about `XlsTyped.Reg`.
  BX uses the checked local block name by default. Use
  `--block-name SYMBOL=NAME` to map a linked IR symbol to a shared name,
  for example when BX numbers generic specializations in a different order.
  If a parent uses `use ip::parts;`, give a standalone export of
  `ip/parts.bx` the source owner `--bx-module ip.parts`. By default the
  owner is the file stem. It identifies checked BX declarations and types.
  Model names must be distinct within the selected hierarchy. See the
  [shared project rules](#ir-block-to-lean-block-ir-to-lean) below.
- `--output-dir <NEW_DIR>` writes the five-file interface for a leaf block.
  Its parent must exist and the directory itself must be new.
  The command generates the complete model before creating
  the directory. It writes `ReadableTypes.lean`, `Generated.lean`,
  `ReadableGenerated.lean`, `ReadableRepresentation.lean`, and
  `ReadableCorrespondence.lean`. To check the generated correspondence proof,
  build the repository module `XlsynthLean.IR` in your Lean project, add its build output to the module search path, and compile these files in order.
- `--top <BLOCK>` selects a BX-defined block. The default is the sole block or
  the unique public block. If several blocks qualify, specify the name.
- `--link-ir`, `--dslx-path`, and `--dslx-stdlib-path` resolve externs and
  DSLX imports as in [`bx2ir`](#bx2ir-bx-to-block-ir). The selected block
  and the functions it calls must use operations supported by the Lean emitter.
- `--link-dslx <MODULE.x>` takes a DSLX source file in place of `--link-ir`.
  It compiles the module to implement BX extern functions. Project exports
  use physical helper signatures. With `--output-dir`, when a helper's
  declared signature is supported, readable Lean uses its DSLX parameter
  names and types, including types declared in imports. The function's public
  definition in the five-file interface's `Generated.lean` contains its equations. Callers use that
  definition for both clock interfaces. Other helpers use
  their IR types. For example, a block declaring
  `extern fn arithmetic::twice(x: u8) -> u8;` can link the implementation
  with `--link-dslx arithmetic.x`.
- BX warnings stop generation by default. Use `--warnings-as-errors=false`
  to print them to stderr and continue.
- Reset defaults to synchronous and active-high. Use `--reset-active-low` to
  change polarity. The clock-step model rejects asynchronous register resets.

### `bx-extern-to-lean` generates public Lean types from BX

Write `Interface.Input` and `Interface.Output` to stdout. The BX file can
contain just the extern declaration. You can write the specification before
choosing an implementation or its registers.

```shell
xlsynth-driver bx-extern-to-lean caller.bx --module-name tx --extern delay > Interface.lean
```

- `--extern <BLOCK>` selects the required clocked extern declaration.
- `--module-name <NAME>` gives the full dotted BX module name. Use the
  same logical name when the file moves or is generated in a build directory.
- `--clock-reset sync_high_v1` is the only supported convention and the
  default. Assert synchronous active-high reset for one edge, ignore that
  cycle's outputs, then hold reset low. The next cycle is time zero.
  Generating the interface does not check an implementation's reset.
- Use `--dslx-path` and `--dslx-stdlib-path` as in
  [`bx2ir`](#bx2ir-bx-to-block-ir). Warnings stop the build by default.
  Use `--warnings-as-errors=false` to continue after a warning.

For example, `extern block delay(clk, rst, x: u8, y: u8) -> u8;`
gives the input fields `x` and `y` and output field `out`, all of type
`BitVec 8`. A struct result exposes the fields in declaration order.
BX calls still bind arguments by position. In `delay(b, a)`, `b` drives
`x`.

For a local enum `GrantKind`, the generated input uses `XLS.tx.GrantKind`.
Imported types keep their defining module. The generated conversions and
derived instances live under `XlsCodec`. For an existing property over
physical pins, use `Interface.Raw.Input` and `Interface.Raw.Output`, then
pass `Interface.onRaw run` to that property. This preserves every bit pattern,
including values without an enum member.

To run the interface tests, set `XLSYNTH_LEAN` to the Lean executable
specified by [lean-toolchain](../xlsynth-lean/lean/lean-toolchain) and run
`cargo test -p xlsynth-driver --features lean-tests --test bx_contract`.

### `bx-verify-ir` checks a child independently of its callers

From [the delay example](../xlsynth-lean/examples/block_contract), prove
the child once, then check each caller as you link it.

```shell
xlsynth-driver bx-verify-ir contract.bx --module-name tx --extern delay \
    --link-ir delay.ir --spec-dir spec --proof-dir proof \
    --lean "$(command -v lean)" --work-dir work > delay.contract
xlsynth-driver bx2ir caller.bx --top caller --module-name tx \
    --link-ir delay.ir --verified-contract delay.contract > linked.ir
```

The first command checks `Proof.satisfies` against the selected implementation
and its helpers. It reads the clock and reset roles from the child IR and
requires synchronous active-high reset. The proof observes cycle zero after
one reset edge and holds reset low from then on.

Use a fresh work directory and trusted Lean sources. On
success the command writes the checked interface as JSON. The proof covers
the child. In this example the caller supplies `y` to the child's `x` pin,
so the caller sees the previous `y`. Proving the child alone says nothing
about whether the caller intended this wiring.

Use the **same child IR package** for both commands. The JSON describes the
pins and their source types. It cannot identify the implementation by itself.
Keep the proof result and the package together in the build graph. Recheck
the proof if the package, specification, proof or contract changes.

With `--verified-contract`, `bx2ir` follows the selected top's instances
through BX blocks and requires a use of the verified child. Every retained
declaration of that child must agree with the checked interface. For
example, swapping two enum encodings in one imported wrapper fails the
link even if another wrapper still matches. This mode requires synchronous
active-high reset and cannot be combined with `--source-positions`,
`--source-map-out` or `--validity-out`.

To export validity rules as well, run `bx2ir` twice with the same inputs,
`--top`, `--link-ir` and lowering options. Keep the IR from the verified
link. On the second run, replace `--verified-contract` and `--module-name`
with `--validity-out rules.json`. Choose a fresh JSON path and redirect
stdout to a different file. Ordinary `bx2ir` works without Lean or a proof.

See [the Lean proof contract](../xlsynth-lean/README.md#check-a-bx-extern-block-against-a-lean-specification)
for the theorem and the limits of the model.

### `ir-block-to-lean`: Block IR to Lean

Generate a raw Lean clock-step model for a block in a saved XLS IR package. The model imports the project module `XlsynthLean.IR`.
Like `ir-fn-to-lean`, this command parses and verifies the input package with PIR.
The model evaluates outputs and simultaneous register updates from current
inputs and old register values. Assertions are reported as results.

```shell
xlsynth-driver ir-block-to-lean counter.ir --top counter --output Generated.lean
xlsynth-driver ir-block-to-lean reg.ir --top Reg --project-dir lean
xlsynth-driver ir-block-to-lean swap.ir --top Swap --project-dir lean --block-name linked_reg=Reg
```

- `--top <NAME>` selects a block, overriding the declared package top. Without
  a top, a package containing exactly one block selects it automatically.
- `--output <FILE>` writes a leaf model to a file after successful generation.
  The default is stdout. A block with instances requires `--project-dir`.
- `--project-dir <DIR>` adds one physical Lean module per reachable block,
  including the selected block. It cannot be combined with `--output`.
- `--block-name <SYMBOL=NAME>` sets a shared name for a block in the selected
  hierarchy. Repeat this option to rename more blocks. It requires
  `--project-dir`. By default each block uses its IR symbol. In the example,
  both packages export the register as `XlsRaw.Reg` in `XlsRaw/Reg.lean`.

Both commands compare all generated sources, including `XlsynthLean/IR.lean`
and the `lean-toolchain` pin, against any existing files before writing to a
shared project. A difference is an error, even if the child has the same name
and ports. Matching files and handwritten proofs are left untouched.
Model names escape case and punctuation so distinct symbols have distinct
paths. For example, `Reg` and `reg` generate `XlsRaw.Reg` and
`XlsRaw.B__reg`.

These commands generate source only. Build the imports before the modules
that use them, and check the proofs in Lean. For the saved-IR example, from
the project directory with `LEAN_PATH` including `.`, run

```shell
lean -o XlsynthLean/IR.olean XlsynthLean/IR.lean
lean -o XlsRaw/Reg.olean XlsRaw/Reg.lean
lean -o XlsRaw/Swap.olean XlsRaw/Swap.lean
```

### `bx2gv`: BX to mapped gate-level netlist

Maps a `.bx` design to Liberty cells. The command compiles the selected BX
block, runs the XLS optimizer in process to inline DSLX calls, and lowers
the optimized block to sequential g8r. It then uses the same mapper as a
stitched DSLX pipeline. Linked blocks inherit the BX clock even when their
clock ports have different names. Register load enables and synchronous
register resets are supported. Blocks with asynchronous register resets can emit RTL through
`bx2ir` and `block2sv`. The shared mapping flags are documented under
`g8r2gv`; `bx2gv` retains its native area strategy and disabled final resizing
by default. Use `--strategy=delay` to select delay mapping and final resizing.
With `--mapper=abc`, `bx2gv` skips final g8r resizing unless explicitly enabled.

To map the two-stage multiplier above using the native mapper, supply a
normalized Liberty library containing combinational cells and flip-flops.

```shell
xlsynth-driver bx2gv mul_inc.bx --liberty-proto cells.proto -o mul_inc.gv
```

For a binary GV netlist protobuf, use a `.pb` output path. Specify
`--netlist-format=pb` when writing protobuf to stdout or to a filename
with another suffix.

```shell
xlsynth-driver bx2gv mul_inc.bx --liberty-proto cells.proto -o mul_inc.pb
xlsynth-driver bx2gv mul_inc.bx --liberty-proto cells.proto --netlist-format=pb > mul_inc.protobin
```

- `--top`, `--link-ir`, `--dslx-path`, `--dslx-stdlib-path`,
  `--warnings-as-errors`, `--reset-active-low`, and `--reset-asynchronous`
  use the same inputs and defaults as [`bx2ir`](#bx2ir-bx-to-block-ir).
- `--liberty-proto <PATH>` supplies the required normalized library.
  `--mapper <native|abc>` defaults to `native`. To use ABC, specify
  `--mapper=abc` and supply the matching raw `--liberty <PATH>` files.
- `-o, --output <PATH>` writes the mapped netlist to a file. The default is
  gate-level Verilog on stdout. `.pb` and `.proto` filenames select
  protobuf, and `--netlist-format <gv|pb>` overrides the filename.
- Register cleanup, clock-gate extraction, ABC settings, and diagnostics use
  the options documented for [`g8r2gv`](#g8r2gv-g8r-to-mapped-gate-level-netlist).

To inspect the optimized block IR and the g8r for this multiplier, run the
steps individually. The standalone `ir2g8r` step requires registered child
blocks with explicit clock ports to use the top block's clock port name.

```shell
xlsynth-driver bx2ir mul_inc.bx --ir-format=xls-compatible > mul_inc.ir
xlsynth-driver ir2opt mul_inc.ir --top mul_inc > mul_inc.opt.ir
xlsynth-driver ir2g8r mul_inc.opt.ir > mul_inc.g8r
xlsynth-driver g8r2gv mul_inc.g8r --liberty-proto cells.proto -o mul_inc.gv
```

### `block-legalize`

Flatten a selected block hierarchy and write a Block IR package to stdout.
Use this explicit step before a consumer such as `block2fn` when whole
values appear cyclic but the individual bit ranges are independent. For
example, feeding the low half of a bus into its high half through an
instance can look like feedback on the entire bus. The command exposes
the independent wiring, preserves registers and rejects combinational
loops that remain. Flattening requires behavioral models for external
blocks and does not support bidirectional ports.

- `--top <BLOCK>` overrides the marked block. An unmarked package with
  one block uses that block. With multiple unmarked blocks, supply `--top`.
- The shared [IR output options](#ir-output-formats) default to PIR.

```shell
xlsynth-driver block-legalize input.ir --top design > flat.ir
xlsynth-driver block2fn --block_ir flat.ir > design.fn.ir
```

### `block2fn`: Block IR to PIR function package

Inlines block instances and recursively expands ordinary `invoke` calls before
collapsing registers. This exposes cases where a selected tuple field is
independent of the register being collapsed. The output package contains the
top function and any definitions still needed by `map` or `counted_for`.

- Optionally removes inputs ports and ties their uses to a constant. Specified via `--tie-input-ports`.
- Optionally removes output ports (`--drop-output-ports`).
- Performs a trivial optimization pass handling the tied input ports. The motivation for this is to remove feedback loops caused by load-enable functionality. A common case is an `input_valid` signal muxing the register output with data to form the register input. Tying `input_valid` to 1 and optimizing cuts this cycle.
- Collapses registers into wires. If a cycle is created after collapsing, an error is returned.
- Removes clock port.
- Converts the resulting combinational block into a function.

This is useful for converting a block generated from a netlist into a package-form function IR that can be consumed directly by package-oriented tooling such as `ir-equiv`.

```shell
xlsynth-driver block2fn \
  --block_ir ~/my_netlist.block.ir \
  --tie-input-ports "A=bits[1]:0,B=bits[4]:0b1011" \
  --drop-output-ports "unused_out" > ~/my_netlist.fn.ir
```

### Scoped instance paths

`ir-block-replace` and `ir-block-hoist` resolve
[scoped instance paths](proto/block_transforms.proto) in the original
hierarchy. Each replacement rule takes one or more `targets`, as shown below.
Each [hoist](#ir-block-hoist) takes one `target`.

Keep the default PIR output from `bx2ir` until after selection. Each path
component matches an explicit BX `#[instance_name("...")]`, including all
replicas of that site in unrolled loops. Generated names and result bindings
are not selectors.

Without a scope, each path matches **anywhere in the hierarchy reachable
from the selected top**. For example, this selects every `tap`, even
under unnamed ancestors.

```textproto
targets { path: ["tap"] }
```

Add a step to select only taps directly inside an instance named `left`.
This matches both `left.tap` and `outer.left.tap`. It skips `left.other.tap`
and any `left` without a `tap` child. Each target needs at least one
complete match.

```textproto
targets { path: ["left", "tap"] }
```

To anchor the path at every reachable use of a particular block, set
`scope` to the exact block name printed in the input PIR. For example, if
the top block is `pair`, this selects its `left.tap` and leaves
`outer.left.tap` alone.

```textproto
targets { scope: "pair" path: ["left", "tap"] }
```

Each specialization of a parametric BX block has its own PIR name. A
scope selects just that specialization. To match several specializations,
name each one separately or omit the scope to search the entire reachable
hierarchy. Replicas at one site within a parent must all instantiate the
same concrete block.

If your hoist or replacement spec used a structured `scope`, replace it
with the PIR block name and regenerate any binary specs.

### `ir-block-replace`

Change a child's implementation in place and write the verified package to
stdout. Use `--top` to override the package top.

For one implementation, repeat `--target=[BLOCK/]INSTANCE[.CHILD...]` for
each [path](#scoped-instance-paths) and supply exactly one of
`--replacement-block=NAME` or `--external-module=NAME`. For example,
`--target=left.tap` matches anywhere under the selected top.
`--target=pair/left.tap` starts only at uses of the PIR block `pair`.

Save the [BX pair](../xlsynth-bx/README.md#naming-a-child-instance) as
`pair.bx` and supply a different delay for just its left input.

```sh
cat > alternate.bx <<'EOF'
pub block alternate(clk, data: u8) -> u8 {
    reg hi: u4;
    reg lo: u4;
    hi := data[4+:u4];
    lo := data[0+:u4];
    hi ++ lo
}
EOF
xlsynth-driver bx2ir alternate.bx > alternate.ir
xlsynth-driver bx2ir pair.bx --link-ir alternate.ir > design.ir
xlsynth-driver ir-block-replace design.ir \
  --target=left --replacement-block=alternate > replaced.ir
xlsynth-driver block2sv replaced.ir > replaced.sv
```

This scoped example binds the same delay to a supplied RTL module and
keeps the original behavioral model.

```sh
xlsynth-driver ir-block-replace design.ir \
  --target=pair/left --external-module=DelayCell > external.ir
```

For multiple implementations in one pass, supply a
[`xlsynth.block_transforms.ReplaceConfig`](proto/block_transforms.proto)
with `--spec` as textproto or binary protobuf (`.pb` or `.proto`). The
`--spec` flag conflicts with `--target`, `--replacement-block`, and
`--external-module`. This configuration reproduces the first replacement.

```sh
cat > replace.textproto <<'EOF'
replacements {
  targets { path: ["left"] }
  replacement_block: "alternate"
}
EOF
xlsynth-driver ir-block-replace design.ir --spec replace.textproto > replaced.ir
```

To use `--spec replace.pb` instead, encode the same configuration at the
repository root.

```shell
protoc -I xlsynth-driver/proto \
  --encode=xlsynth.block_transforms.ReplaceConfig block_transforms.proto \
  < replace.textproto > replace.pb
```

Choose one implementation per rule.

- `replacement_block` names a concrete block already in the input package.
  The replacement drives both evaluation and RTL. Port names, directions,
  types, clock and reset policy must match. Check latency and behavioral
  equivalence separately.
- `external_module` names a SystemVerilog module you supply to the RTL
  build. PIR evaluation keeps the original model. [`block2sv`](#block2sv-block-ir-to-systemverilog)
  emits a module instance using the model's interface. This binding
  requires PIR output.

Rules match only instances reachable from the selected top in the input
hierarchy. Duplicate replacements and replacing both a parent and its
descendant in one invocation are errors.

The output retains unused blocks and functions. You can link all replacement
blocks up front, then run a second pass to target children introduced by
the first replacement.

### `ir-block-hoist`

Expose [selected instances](#scoped-instance-paths) for separate
implementation. Each hoist lands at the nearest enclosing emitted module
or the logic top, regardless of where the match starts.

- `--top <BLOCK>` overrides the package's marked top block. If no block
  is marked, the command selects the sole block or requires `--top` to
  choose among multiple blocks.
- `--logic-top <NAME>` names the remaining logic.
- `--hoists <FILE>` reads an
  [`xlsynth.block_transforms.HoistConfig`](proto/block_transforms.proto)
  protobuf. Use `.textproto` for a hand-written spec. The driver reads `.pb` and
  `.proto` as binary protobuf and all other suffixes as textproto.
  Each entry in `hoists` requires one `target` and a binding for each
  non-clock port. Set `emit_block` to generate an implementation or omit
  it to supply the implementation externally.
- `--output-dir <DIR>` receives a version 5 `manifest.json` and one
  `<NAME>.block.ir` file for the logic top and each distinct `emit_block`.
- [IR output options](#ir-output-formats) apply to the emitted blocks
  after path resolution. The default is PIR. Use
  `--ir-format=xls-compatible` for upstream XLS tools.

Within each destination module, a hoist must resolve to a single source
path relative to that module, ignoring replica indices. This rule applies
even when all ports are external or share drivers.

For example, suppose `pair` instantiates `left` and `right`, each with a
child named `tap`. If both taps land in the same logic top, use separate
hoists targeting `["left", "tap"]` and `["right", "tap"]` and give their
independent outputs distinct port names. If each parent has its own
emitted module, one `target { path: ["tap"] }` works across both modules.
A loop instantiating several replicas of `lane` also needs only one
[hoist for `lane.tap`](#replicated-ports-in-the-manifest).

Each `ports` entry identifies one `instance_port` on the original child.
Specify exactly one of these two alternatives.

- `hoisted_port` creates a named port on the enclosing logic. The
  compiler routes the signal through that port even for a direct wire.
  Choose one name per array. These names, `--logic-top` and `emit_block`
  must be valid identifiers in both PIR and SystemVerilog.
- `external: true` connects the pin in the wrapper. The signal must
  come from an original wrapper input or another external pin. The
  compiler rejects connections that need a new logic port. It also
  rejects `external: false`.

Bind every non-clock port exactly once, including reset when present.
Each request applies the same bindings to every match of its target.

All hoisted pins on one net must agree on whether it is external.
For example, if `a.out` drives `b.in`, mark both external to wire them
directly in the wrapper. Give both a `hoisted_port` to route the signal
through the logic instead. If the signal also feeds an adder in the
logic, both pins need named ports. An original wrapper input such as
reset can still drive both external pins and the existing logic input.

Save the [BX pair example](../xlsynth-bx/README.md#naming-a-child-instance)
as `pair.bx`. The following commands extract `left` and keep the other
delay instance inside `pair_logic`. Both data pins on `left` connect
directly to the wrapper.

```shell
xlsynth-driver bx2ir pair.bx > pair.ir
cat > hoists.textproto <<'EOF'
hoists {
  target { path: ["left"] }
  ports { instance_port: "data" external: true }
  ports { instance_port: "out" external: true }
}
EOF
xlsynth-driver ir-block-hoist pair.ir --logic-top pair_logic \
  --hoists hoists.textproto --output-dir out
xlsynth-driver block2sv out/pair_logic.block.ir > out/pair_logic.sv
```

To migrate a hoist with repeated `targets`, create one `hoists` entry
per `target` and regenerate any binary specs. To encode `hoists.pb`, run
this command at the repository root and pass `--hoists hoists.pb` to
`ir-block-hoist`.

```shell
protoc -I xlsynth-driver/proto \
  --encode=xlsynth.block_transforms.HoistConfig block_transforms.proto \
  < hoists.textproto > hoists.pb
```

#### Wiring manifest

Both input encodings produce the same version 5 JSON manifest.
Use `out/manifest.json` to reconnect the extracted instances.

- `top` names the root entry in `modules`.
- `models` gives each original block's clock and data ports, including
  their PIR types, packed widths in bits and directions.
- `modules` describes each emitted implementation. Its `model` identifies
  the original interface. Wire each data port in `logic_ports` to the net
  of the same name. Use `output_drivers` for wrapper outputs driven
  directly by hoisted children.
- Each module's `instances` list gives the selected children, their
  clock and data connections, and their `emitted_block` when present.
  Supply an external implementation of the child's `model` otherwise.

The original `pair.ir` remains available for simulation or another hoist.
See the [BX wiring example](../xlsynth-bx/README.md#selecting-named-instances-for-hoisting)
for nested hoists and shared implementations.

#### Replicated ports in the manifest

Each record in `modules[...].instances` identifies a concrete instance by
`path` and its source site by `instance_path`, both relative to the emitted
module. At each replicated step, `ir-block-hoist` infers the shape from the
`source_replica_index` values for that source name in the parent block.
It concatenates the shapes and indices along the path, outermost first,
to produce `replica_shape` and `replica_indices` in the manifest. It omits
both fields when the path has no replicated steps.

In the [nested BX example](tests/ir_block_hoist_cli.rs) in
`replica_dimensions_follow_the_path_across_blocks`, a loop instantiates
three copies of `lane` and each lane instantiates two copies of `tap`.
This request selects all six instances.

```textproto
hoists {
  target { path: ["lane", "tap"] }
  ports { instance_port: "x" hoisted_port: "tap_input" }
  ports { instance_port: "out" hoisted_port: "tap_output" }
}
```

Each tap receives a distinct computed byte and returns a byte to the
logic, so the emitted block has one array port per pin.

```systemverilog
output logic [2:0][1:0][7:0] tap_input,
input  logic [2:0][1:0][7:0] tap_output
```

The following fields describe the first tap in the second lane.

```json
{
  "instance_path": "lane.tap",
  "path": ["lane_1", "tap_0"],
  "replica_shape": [3, 2],
  "replica_indices": [1, 0],
  "connections": {
    "x": {"port": "tap_input", "indices": [1, 0]},
    "out": {"port": "tap_output", "indices": [1, 0]}
  }
}
```

In version 5, values in `connections` and `output_drivers` are either
whole-net strings or indexed connections as above. Apply the indices
left to right. Element `[0][0]` occupies the least significant byte and
`[1][0]` occupies bits 23 through 16. Use the recorded indices to wire
the array, independent of declaration order.

For each pin of a source path, `ir-block-hoist` gathers distinct signals
into an array with up to 64 replica dimensions. When one computed
value drives that pin on every replica, one shared port carries the
value. A named array can mix direct wires and computed values. Each
feedthrough occupies its normal replica index. Use `external: true`
only if the wrapper can connect every replica directly. The command
rejects a driver shared by only a subset of replicas on a named port.

Choose valid XLS IR and SystemVerilog identifiers that avoid existing
names in the enclosing module. Pins that share a promoted signal must
use the same name. Two arrays can share a name only if their shapes
match and every corresponding element has the same driver.

### `block2sv`: Block IR to SystemVerilog

Emits an XLS block IR package as synthesizable SystemVerilog using the native
Rust block emitter. Existing registers, resets, load enables, and hierarchy are
preserved. Each register must have exactly one write node. Before emission,
the driver inlines ordinary `invoke` nodes, unrolls `counted_for` loops, and
expands `map` operations in emitted modules and their helpers.
With an explicit expansion limit, unrolling shares one node budget across
those modules, including nodes copied from nested calls. The driver verifies
the expanded IR so combinational loop checks see the inputs each function
actually uses. Rust callers can run `xlsynth_codegen::inline_invokes_for_codegen`
with the default library limit of 16,777,216 nodes or supply a limit to
`xlsynth_codegen::inline_invokes_for_codegen_with_limit` before emission.
Use an explicit external instantiation for a function marked `#[ffi_proto]`.

For a SystemVerilog module with a block IR behavioral model, use
`instantiation u(block=model, kind=behavioral_extern_block)`. The RTL module
name defaults to `model`. Set `module_name=external_rtl` to target a different
module.
Define `model` earlier in the package with the external module's port names
and types. The emitter connects the parent clock to the model's clock port
when present and emits an instance of the external module. Supply that module
alongside the generated RTL. Models reached only through external instances
are omitted from the generated RTL. Use the default `--layout=none` for designs
that instantiate an external block.

For an opaque RTL module, use `kind=opaque_extern_block` with `module_name=`
and an inline map such as `ports={clk:clock, data:input bits[8], q:output bits[8]}`.
`block2sv` uses the declared interface to emit the named connections. Native
evaluation reports a reachable opaque instance as an error.

Both external block kinds accept `parameters={WIDTH:"42"}` to emit a named
SystemVerilog parameter override. Use a behavioral model or inline interface
that matches the external module's elaborated configuration.

Either external block kind can use `input_casts={mode:"pkg::mode_t"}` to
cast the named input connection to a typedef supplied with the external RTL.

Leading-zero counts, priority encoders, normalization, and
priority selects use explicit `casez` helper functions. Arithmetic helpers retain
the original operand widths, and name collisions use `__1`, `__2`, etc.
Arrays retain descending packed dimensions on ports, signals, and registers;
for example, `bits[8][3][2]` becomes `logic [1:0][2:0][7:0]`. Tuples remain flat
packed vectors. Element-zero packing, bounds behavior, and explicit `sv_type`
port overrides are preserved.

Declare a resolved wire with `ext_inout_net bus(bits[4])`. A public header
port `pad: bits[4]` connects to that wire through the block node
`pin: () = ext_inout_port(name=pad, net=bus, id=1)`. Each public port and
each child inout requires one full-width binding. A whole net preserves
the exact PIR type. Bit-vector ports also accept constant selects and MSB-first
concats, for example `net={bus[3:2], spare, bus[7:4]}`. An optional `sv_type`
on the public port controls its SystemVerilog spelling. `ext_inout_read(net=bus)` samples the wire and
`ext_inout_drive(tx, oe, net=bus)` adds a whole-wire, active-high driver.
Multiple child pins can share the net through `ext_instantiation_inout`.
Each bit of a declared net needs at least one connection. A single public or child pin
satisfies that requirement. Give an otherwise unused pin its own net.
Use the default `--layout=none` for inout designs.
See the [PIR extension reference](../xlsynth-pir/docs/extensions.md).

```shell
xlsynth-driver block2sv input.block.ir --top=my_block > output.sv
xlsynth-driver block2sv input.block.ir --layout=pipeline > pipeline.sv
```

Flags:

- `--top <BLOCK>` selects a block and overrides the package top. If omitted, the
  package top is used; a package with exactly one block also selects that block.
- `--max-rtl-expansion-nodes <COUNT>` limits the additional IR nodes used when
  expanding maps and counted loops across emitted modules. Each module
  definition counts once. By default, expansion is unlimited.
- `--layout <none|pipeline>` selects the emitted source organization. The default
  is `none`. Pipeline layout requires a feed-forward register graph and rejects
  external block instances, inout ports, and inout nets in the selected top or
  its transitive children, including nets used only by a single port.
- `--module_name <NAME>` overrides the generated top module name.
- `--array_index_bounds_checking <BOOL>` controls out-of-range array indexing
  (default: `true`).
- `--source-map-out <PATH>` maps emitted SV expressions to XLS node positions.
  Add `--source-map-in <CATALOG>` for exact BX expression ranges.
- `--separate_lines <BOOL>` emits combinational nodes as separate assignments
  (default: `false`).
- `--max_inline_depth <DEPTH>` controls combinational expression inlining
  (default: `5`).
- `--emit_sv_types <BOOL>` controls emission of SystemVerilog port types
  (default: `true`).
- `--emit_asserts <BOOL>` emits assert operations present in the input block
  (default: `true`). This does not affect coverage or trace statements.
- `--register_codegen_options <TOML>` loads optional custom register-emission
  templates from a TOML file. Templates must preserve the block's reset and
  enable behavior; incompatible asynchronous-reset templates are rejected.

The underscore-separated flags also accept their hyphen-separated spellings.

For example, a custom register template can be configured as:

```toml
reg_template = "always_ff @(posedge {{clock}}) {{reg}} <= {{next}};"
```

```shell
xlsynth-driver block2sv input.block.ir \
  --register_codegen_options=registers.toml > output.sv
```

#### Trace an SV signal to BX

Standard XLS positions are enough to locate a signal's source:

```shell
xlsynth-driver bx2ir mul_inc.bx --source-positions > mul_inc.ir
xlsynth-driver block2sv mul_inc.ir --source-map-out sv-map.json > mul_inc.sv
```

To also recover the full expression behind register `result`:

```shell
xlsynth-driver bx2ir mul_inc.bx --source-map-out ranges.json > mul_inc.ir
xlsynth-driver block2sv mul_inc.ir --source-map-in ranges.json \
  --source-map-out sv-map.json > mul_inc.sv
jq -r '.sources as $bx | .signals[] |
  select(.module == "mul_inc" and .expression == "result") |
  .source_ids[] | $bx[.].expression' sv-map.json
```

The read points to `reg result: u16` and the write points to
`product + u16:1`. A guarded write also points to its conditions.
Inlined BX helper operations can point to both the call and the definition.

The map has XLS `file_numbers`, optional BX `sources`, and `signals`. Each signal records its emitted module, IR
`node_id`, SV `expression`, standard XLS `positions` (zero-based), and
zero-based `source_ids` into `sources`. An expression can be a wire name,
inline logic, or the destination of a write. A null expression means the
node has no emitted SV expression. Extra signals created for one IR operation,
such as intermediate array-index wires, have separate rows with the same node ID. An empty list of IDs means none of its
positions resolved. Child modules have one set of entries shared by their
instances.

Each source records the XLS file number, file, original text (`expression`),
one-based lines and UTF-8 byte columns, and zero-based byte offsets. Ends are
exclusive.
An operator inside a larger initializer maps to the enclosing initializer.
The lookup joins by XLS file number, path and start position, so use the catalog from the same
compilation. Transformations that discard positions lose that mapping.
The SV side identifies expressions by module and IR node ID.

### GV and UGV netlist formats

GV is gate Verilog whose logic is represented by cell instances. Continuous
assignments may only provide wiring: aliases, bit selects, slices,
concatenations, and literal tie-offs. Plain `tran` aliases are also supported.
Assignments containing Boolean operators are rejected, including when cells
are present elsewhere in the input. Commands that interpret cell behavior
require a Liberty proto.

UGV means **unmapped gate Verilog**. It represents generic Boolean logic using
continuous assignments. The UGV emitters can also write procedural registers,
but `ugv2aig` currently accepts only the combinational subset described in
[UGV.md](../xlsynth-g8r/src/netlist/UGV.md). Leaf cell instances are rejected.

The command selects the input format; filename extensions do not select it.
Plain and gzip-compressed files are supported. Both readers accept ANSI and
non-ANSI port declarations.

### `gv2aig`: GV plus Liberty to AIGER

Converts a GV cell netlist into a combinational AIGER file. Boolean logic in
assignments must be technology-mapped into cells first.

```shell
xlsynth-driver gv2aig \
  --netlist my_design.gv \
  --liberty_proto cells.proto \
  --aiger-out my_design.aig
```

Flags:

- `--netlist <PATH>` – required GV input.
- `--liberty_proto <PATH>` – required Liberty proto, optionally gzip-compressed.
- `--aiger-out <PATH>` – required output; use `.aig` for binary AIGER or `.aag` for ASCII AIGER.
- `--module_name <MODULE>` – select the module when the input contains multiple modules.
- `--collapse_sequential_cells <BOOL>` – if true, collapse reached flops by substituting their next-state formulas. Defaults to false; reaching a flop that is not a source boundary is then an error. The previous `--collapse_sequential` spelling remains accepted as an alias.
- `--collapse_load_enable_feedback` – opt in to collapsing recognized load-enable feedback loops while assuming their prior Q values are zero. Disabled by default; this applies when `--collapse_sequential_cells true`.
- `--cone_sources <SELECTOR>` – add a compact source selector; repeat the flag for multiple selectors.
- `--cone_sinks <SELECTOR>` – add a compact sink selector; repeat the flag for multiple selectors.
- `--cone_boundary_file <PATH>` – read compact source and sink selectors from a JSON file. This cannot be combined with `--cone_sources` or `--cone_sinks`.

### `gv2g8r`: GV plus Liberty to native g8r

Converts a GV cell netlist into native g8r text on stdout. It uses the same
conversion path and input, module, boundary, and collapsing flags as `gv2aig`.
The generated native g8r design is combinational, with flops handled by those
boundary and collapsing options.

```shell
xlsynth-driver gv2g8r \
  --netlist my_design.gv \
  --liberty_proto cells.proto \
  --bin-out my_design.g8rbin > my_design.g8r
```

The optional `--bin-out <PATH>` flag also writes the native binary
representation. Without it, the command only emits native text on stdout.

### GV source and sink boundaries

Both `gv2aig` and `gv2g8r` use this extractor. It elaborates structural module hierarchy, walks backward from the selected module outputs, and stops at the selected module inputs or mapped cell output pins. With no cone flags, it selects all top-module input and output ports in declaration order. Use the cone flags to select particular datapaths through this same traversal.

For example, `boundaries.json` can contain:

```json
{
  "sources": [
    "input_port:data",
    "cell_output_regex:u_state_reg_[0-9]+:Q"
  ],
  "sinks": [
    "output_port:result"
  ]
}
```

```shell
xlsynth-driver gv2aig \
  --netlist design.gv \
  --liberty_proto cells.proto \
  --module_name top \
  --cone_boundary_file boundaries.json \
  --collapse_sequential_cells true \
  --aiger-out datapath.aig
```

The same selection can be supplied directly. Each flag takes one selector, so regexp commas remain part of the regexp:

```shell
xlsynth-driver gv2aig \
  --netlist design.gv \
  --liberty_proto cells.proto \
  --module_name top \
  --cone_sources 'input_port:data' \
  --cone_sources 'cell_output_regex:u_state_reg_[0-9]+:Q' \
  --cone_sinks 'output_port:result' \
  --collapse_sequential_cells true \
  --aiger-out datapath.aig
```

Selectors use `[<aig-name>=]<kind>:<endpoint-or-regexp>`:

| Kind | Endpoint or regexp example | Meaning |
|---|---|---|
| `input_port` | `data` or `u_stage:data` | Exact top or child module input port |
| `input_port_regex` | `data_[0-9]+` | Regexp over module input endpoints |
| `cell_output` | `u_stage/u_logic:Y` | Exact mapped cell output pin |
| `cell_output_regex` | `u_stage/u_logic_[0-9]+:Y` | Regexp over mapped cell output endpoints |
| `output_port` | `result` or `u_stage:result` | Exact top or child module output port |
| `output_port_regex` | `result_[0-9]+` | Regexp over module output endpoints |

- A top-module port endpoint is its port name. A child-module endpoint is `<instance_name>:<port>`, and a cell output endpoint is `<instance_name>:<pin>`. Instance names are exact names after hierarchy elaboration; nested instances use qualified names such as `u_stage/u_state_reg_0`.
- Regexp selectors use Rust `regex` syntax and require a full match of the canonical endpoint text. Use `.*` explicitly for a substring match. The regexp includes the port or pin suffix, and everything after the selector kind's first `:` belongs to the regexp. Invalid regexps and selectors matching no eligible endpoints are errors.
- Exact endpoint components escape a literal `:` as `\:` and a literal backslash as `\\`. Canonical endpoint text uses these same escapes during regexp matching. In JSON, each backslash must also be escaped according to JSON syntax. AIG aliases additionally escape a literal `=` as `\=`.
- An optional alias sets the extracted AIG port name, for example `state_bit_0=cell_output:u_state_reg_0:Q`. An alias requires exactly one match. Otherwise, each matched endpoint's canonical text becomes its AIG name.
- The file's `sources` and `sinks` arrays are both required. Sources accept input-port and cell-output selectors; sinks accept output-port selectors. Cone extraction requires at least one sink. Direct CLI selectors and `--cone_boundary_file` are mutually exclusive.
- A module input source selects the entire port. A cell output source selects one connected scalar output pin of a mapped leaf cell, whether combinational or sequential. A sink selects an entire module output port. Sources cut the selected signal, including any `tran` aliases of it. Other outputs of the same cell are evaluated normally unless selected. Multiple selected outputs become independent AIG inputs, so relationships between those outputs are omitted from the extracted graph.
- Selector order determines AIG interface order, with each regexp's matches sorted lexicographically by canonical endpoint text. Names must be unique within each list, and selected source net bits must not overlap. Vector bits are emitted least-significant bit first, with AIGER symbols such as `data_0`, `data_1`. Every declared source remains an input, including unused sources.
- With `--collapse_sequential_cells true`, reached flops that are not sources are replaced by their Liberty `next_state` expressions. Recognized load-enable feedback loops are rejected by default with an error describing `--collapse_load_enable_feedback`.
- With `--collapse_load_enable_feedback`, a direct Q feedback connection implementing `(old_q & !enable) | (data & enable)` is collapsed with the prior Q value assumed zero. The enable signals may differ by one external inverter, and constant cell inputs such as disabled scan controls are folded when recognizing this pattern. This zero-prior-state assumption applies only to collapsed flops; explicitly selected `cell_output` sources retain their arbitrary input values. No implicit inputs are added. Asynchronous clear/preset, Liberty-internal state-dependent `next_state` formulas, and other feedback patterns remain unsupported. The result is a combinational AIG with no latches under the stated zero-prior-state assumption.
- With `--collapse_sequential_cells false` (the default), reaching an unselected sequential cell is an error. Reaching an unselected top-module input, an undriven or multiply driven signal, an unknown value, or a dependency cycle is also an error. This requires the source list to cover every terminal signal needed by the selected sinks.
- Without any cone flags, the source and sink lists contain all top-module inputs and outputs, preserving their names and declaration order. The same traversal and flop-collapsing logic handles default and explicit boundaries.

### `ugv2aig`: combinational UGV to AIGER

Converts unmapped Boolean Verilog into a combinational AIGER file without
Liberty. It accepts continuous assignments using bitwise `~`, `&`, `|`, and
`^`, plus simple nets, bit selects, part selects, parentheses, and literals.

```shell
xlsynth-driver ugv2aig \
  --netlist my_design.ugv \
  --aiger-out my_design.aig
```

Flags:

- `--netlist <PATH>` – required UGV input.
- `--aiger-out <PATH>` – required output; use `.aig` for binary AIGER or `.aag` for ASCII AIGER.
- `--module_name <MODULE>` – select the module when the input contains multiple modules.

The current converter rejects leaf cells, `tran` primitives, procedural blocks, `inout` ports,
concatenations, ternaries, logical operators, arithmetic, shifts, and
reductions. The selected module must be flattened; helper-module hierarchy is
not projected by this converter. Bitwise expressions use exact-width structural
semantics. Bare literal tie-offs are zero-extended or truncated to the destination width.
Every output must be driven, and dependency cycles are rejected.

Both commands print a one-line AIG summary containing the AND-node count,
depth, and fanout histogram excluding literals.

### `gv-eval`: evaluate a gate-level netlist

Projects a Liberty-backed standard-cell netlist into a labeled AIG and
accepts a typed input tuple, an ordered `.irvals` file, or a combinational
timed stimulus.
By default the netlist is combinational. With `--sequential`, one input
record represents one active clock edge and evaluation uses the labeled
sequential transition AIG. Inputs are supplied in module-header order; in
sequential mode the selected clock is metadata and is omitted from input
records. For tuple and `.irvals` inputs, a module with one output prints a
bits value, and multiple outputs print a tuple in module-header order.

Structural helper-module hierarchy is elaborated recursively before projection:
parsed submodules are flattened into the selected top module, while instances
whose types are not parsed modules remain Liberty-backed leaf cells. Leaf
instance labels use slash-separated paths such as `u_stage/u_inv`. Toggle JSON
also includes `module_boundaries` entries for flattened child-module ports;
those boundary counts are informative and are not added to the top-level
aggregate, because one electrical signal may cross several module boundaries.
Recursive hierarchy and child `inout` ports are rejected.

An `.irvals` input file is a homogeneous sequence using one of two forms. The
positional form contains one typed value per line:

```text
(bits[8]:7, bits[8]:13)
(bits[8]:9, bits[8]:4)
```

The named form contains one named argument set per line:

```text
{a: bits[8]:7, b: bits[8]:13}
{b: bits[8]:4, a: bits[8]:9}
```

Named entries are bound by name, so their textual order is immaterial. Every
record must contain each effective input name exactly once; in sequential mode
that excludes the selected clock. Missing, unknown, and duplicate names are
rejected. Positional and named records cannot be mixed in one file.

Sequential mode follows `g8r-eval` cycle semantics. External outputs are
observed from the current mapped register state, then effective D values are
committed for the next active edge. A mapped design with registers requires
exactly one of `--initial-state-all-zeros` or `--initial-state-file`.
Mapped register names are internal netlist names, so a state file and
`--final-state-irvals` use those mapped names rather than source-IR register
names.

Sequential toggle counting keeps those pre-edge functional outputs, but counts
settled phase transitions around each cycle: input changes while clock is
inactive, the active edge and resulting Q/combinational settle, then the
inactive clock edge. It intentionally counts no glitches. The first input
record establishes the input baseline; a clocked one-cycle trace can still
count its active-edge and clock transitions.

```shell
xlsynth-driver gv-eval \
  --netlist /path/to/design.gv \
  --liberty_proto /path/to/cells.textproto \
  '(bits[8]:7, bits[8]:13)'
```

Ordered batch evaluation prints one typed result per input line:

```shell
xlsynth-driver gv-eval \
  --netlist /path/to/design.gv \
  --liberty_proto /path/to/cells.textproto \
  --input-irvals /path/to/stimulus.irvals \
  --toggle-output-json /path/to/activity.json
```

Sequential evaluation uses the same toggle flag and adds native G8R
logic/interface/register categories plus labeled mapped ports and pins:

```shell
xlsynth-driver gv-eval \
  --sequential \
  --netlist /path/to/design.gv \
  --liberty_proto /path/to/cells.textproto \
  --input-irvals /path/to/cycles.irvals \
  --initial-state-all-zeros \
  --final-state-irvals /path/to/final-state.irvals \
  --toggle-output-json /path/to/sequential-activity.json
```

The same ordered combinational stimulus can drive dynamic-power analysis:

```shell
xlsynth-driver gv-eval \
  --netlist /path/to/design.gv \
  --liberty_proto /path/to/cells.textproto \
  --input-irvals /path/to/stimulus.irvals \
  --power-output-json /path/to/power.json \
  --primary-input-transition 0.01 \
  --module-output-load 0.0 \
  --cycle-time 1.0
```

To observe transitions within a combinational circuit, supply a timed stimulus.
For a design with one input port named `a`, this JSON requests a rising edge at
time 2 and a falling edge at time 8.

```json
{
  "initial_inputs": "(bits[1]:0)",
  "input_events": [
    {"port": "a", "bit": 0, "time": 2, "value": true, "slew": 0.05},
    {"port": "a", "bit": 0, "time": 8, "value": false, "slew": 0.05}
  ],
  "duration": 12
}
```

```shell
xlsynth-driver gv-eval \
  --netlist /path/to/design.gv \
  --liberty_proto /path/to/cells.timing.power.proto \
  --timed-stimulus-json /path/to/edges.json \
  --timed-output-json /path/to/timed-report.json
```

`initial_inputs` is the settled typed tuple in module-input order. `bit`
selects the declared Verilog bit number. Times, positive slews, and the positive
observation duration use the Liberty time unit. A run requires nominal
voltage and explicit time, voltage, and capacitance units. The report covers events
at or after zero and strictly before `duration`. It records physical
signal transitions, their capacitive switching energy, characterized
internal energy, and total dynamic energy. Dividing total dynamic energy
by `duration` gives average dynamic power including idle time. Interpret
the numeric energy and power in the units reported in the JSON. For
example, with V, pF and ns, energy is in pJ and average power is in mW.
In timed mode continuous assignments must wire named bits or constants. Map
Boolean expressions to characterized cells. Wire assigns and `tran` aliases
share the physical driver's load and transition history.
An exercised timing arc needs both delay and output slew data. Cell
internal energy is counted where applicable Liberty power tables exist.
Absent characterization contributes zero to the estimate.

The model treats a driver's output crossing as the input crossing at its
sinks. It cancels a pending output crossing when the cell function reverses
before the delay elapses. For simultaneous changes on up to eight input pins,
a timing arc must be enabled in a pin state where its input can cause the
output edge. Wider batches use the pin values just before the batch for
Liberty conditions. The estimate covers propagated full-swing glitches and
excludes partial-swing energy and leakage.

Sequential dynamic-power analysis uses the same cycle records as sequential
evaluation. Each cycle contributes an inactive input settle, one active clock
edge with Q/combinational settle, and one inactive clock edge:

```shell
xlsynth-driver gv-eval \
  --sequential \
  --netlist /path/to/design.gv \
  --liberty_proto /path/to/cells.textproto \
  --input-irvals /path/to/cycles.irvals \
  --initial-state-all-zeros \
  --power-output-json /path/to/sequential-power.json \
  --primary-input-transition 0.01 \
  --clock-transition 0.01 \
  --cycle-time 1.0
```

Flags:

- `--netlist <PATH>`: gate-level netlist (`.gv`, `.v`, or `.gv.gz`). Required.
- `--liberty_proto <PATH>`: Liberty proto, optionally gzip-compressed. Required.
- `--module_name <MODULE>`: optional module selection when the netlist contains multiple modules.
- Supply exactly one input source: a positional typed argument tuple,
  `--input-irvals <PATH>`, or `--timed-stimulus-json <PATH>`.
- `--timed-stimulus-json <PATH>` selects combinational timed evaluation
  with per-edge input slews and an explicit duration.
- `--timed-output-json <PATH>` writes the event and energy report. The timed
  stimulus and output flags are required together.
- `--sequential`: evaluate one active clock edge per input record using the
  labeled sequential transition graph.
- `--clock-port-name <PORT>`: optional sequential-only top-level clock hint
  for a mapped netlist whose FFs were optimized away.
- `--initial-state-all-zeros`: initialize every mapped register to zero.
- `--initial-state-file <IRVALS_PATH>`: initialize mapped registers from one
  positional tuple or named state record.
- `--final-state-irvals <PATH>`: in sequential mode, write final mapped
  register state as one named record.
- `--toggle-output-json <PATH>`: with `--input-irvals`, write source-labeled
  toggle activity JSON. Sequential mode additionally reports native G8R
  logic, interface, register-D, and clocked register-Q categories. At least two
  combinational input samples are required; a clocked sequential trace may
  contain one cycle.
- `--power-output-json <PATH>`: with `--input-irvals`, write sample-driven
  dynamic-energy JSON. Combinational mode requires at least two input samples;
  clocked sequential mode may use one cycle. Liberty `nominal_voltage` is
  required.
- `--primary-input-transition <TIME>`: input rise/fall transition time for
  sample-driven power analysis. Defaults to `0.01` in the Liberty time unit.
  Timed stimuli specify a slew for each input edge.
- `--clock-transition <TIME>`: sequential clock rise/fall transition time.
  Defaults to `--primary-input-transition`.
- `--module-output-load <CAPACITANCE>`: external load added to every design
  output bit. Defaults to `0` in the Liberty capacitance unit.
- `--wire-capacitance-constant-ff <FF>` and
  `--wire-capacitance-per-sink-ff <FF>`: affine wire capacitance, both default
  to zero. Require `--power-output-json` or `--timed-output-json`. Values
  must be finite and nonnegative and are converted from
  fF to Liberty capacitance units; conversion and total-load overflow are errors.
- `--cycle-time <TIME>`: optional time represented by each adjacent
  combinational sample pair or each sequential cycle. When present, the report
  includes average dynamic power.

Sample-driven power JSON reports include a `wire_load` object whenever either applied
coefficient is nonzero. Its `constant_capacitance` and
`capacitance_per_sink` are expressed in the report's `capacitance_unit`,
after conversion from the CLI's fF values. An absent `wire_load` means both
coefficients are zero, preserving the JSON format for disabled wire load.

Sequential toggle reports preserve clock ports and pins as explicit
`kind: "clock"` entries. The root clock makes two transitions per cycle.
A gated clock makes two transitions for each cycle in which its enable is
asserted immediately before the root rising edge. These clock
transitions are included in labeled port and pin aggregates. The report also
records active-edge count separately.

Sample-driven power analysis is edge-based and excludes leakage and glitches.
It computes internal energy from Liberty `internal_power` tables and switching
energy as `0.5 * C * V^2` for each observed rise and fall. Net capacitance is
the sum of connected cell-input capacitances plus the requested design-output
load, plus optional wire capacitance. As in `gv-sta`, each used cell-driven
net receives `Cconstant + CperSink * F` once, where `F` counts connected
input pin bits (including multiple pins on the same cell). Output ports do
not increment `F`; output-only nets receive the constant term and dangling
nets receive neither term. Aliased outputs retain each external load but share
one wire term. Primary inputs and clocks retain their pin/output loads without
added wire capacitance. This adjusted load is used for switching energy,
slew propagation, and internal-power LUT lookups, without a separate wire-energy
term. Boolean evaluation and toggle counts are unchanged.

Internal-power table values already have the Liberty energy scale
(`voltage_unit^2 * capacitance_unit`), so `nominal_voltage` is applied only to
the explicit capacitive-switching term.

Rise and fall slews are propagated separately as weighted histograms. The
analyzer creates 32 logarithmically spaced buckets over the transition range
present in the Liberty timing and power tables; each lookup uses the arithmetic
midpoint of its bucket. Output transitions with multiple simultaneously
eligible related inputs are fractionally attributed so one observed output edge
still has total weight one. For internal power, competing causes share the
event within each `related_pg_pin`. The model sums the signed energy
contributions from the characterized rails. Liberty `when` expressions use
the stable pin values from the earlier sample in each adjacent sample pair. Consequently, an
`.irvals` record should represent one stable cycle boundary rather than an
intra-cycle event trace.

Sequential power uses the clock connected to each FF for its Liberty
`rising_edge` or `falling_edge` clock-to-Q slew. For a supported ICG, the root
clock drives the gate's clock-input capacitance every cycle, including cycles
with a blocked pulse. On a passed pulse the gate's clock-to-output arc sets
the slew at the downstream FF clock pins. The ICG output's switching energy
includes those pins' capacitance and the configured wire load. The model
evaluates `internal_power` groups on the ICG's external pins. Their `when`
conditions may reference the held latch state. The report gives average
power as total energy divided by `cycle_count * cycle_time`.

The toggle JSON has this structure:

```json
{
  "module_name": "top",
  "sample_count": 3,
  "transition_count": 2,
  "aggregate": {
    "module_input_toggles": 2,
    "module_output_toggles": 1,
    "cell_input_pin_toggles": 3,
    "cell_output_pin_toggles": 2
  },
  "module_ports": [
    {
      "port_name": "a",
      "direction": "input",
      "bits_lsb_to_msb": [
        { "bit_number": 0, "toggle_count": 1, "toggle_rate": 0.5 }
      ]
    }
  ],
  "instances": [
    {
      "instance_name": "u_and",
      "cell_type": "AND2",
      "pins": [
        {
          "pin_name": "A",
          "direction": "input",
          "connection": { "kind": "net", "net_name": "a", "bit_number": 0 },
          "toggle_count": 1,
          "toggle_rate": 0.5
        }
      ]
    }
  ]
}
```

Counts are transitions between consecutive samples, and rates divide each
count by `transition_count`. Aggregate cell counts count each external pin use,
so a signal connected to two pins contributes its toggles twice. Module ports,
instances, pins, and port bits retain deterministic source/Liberty/LSb-to-MSb
ordering. Connections use `kind: "net"`, `kind: "literal"`, or
`kind: "unconnected"`. Internal Liberty nodes and AIG implementation nodes are
not included.

Combinational mode supports combinational cells with scalar external pins.
Sequential mode supports one root clock. Rising-edge FFs can also receive that
clock through one supported integrated clock gate (ICG). The Liberty importer
recognizes a low-transparent latch that captures an active-high enable and a
clock output that ANDs the latched value with the root clock, as in ASAP7
`ICGx1_ASAP7_75t_R`. Tie any test-enable pin low. Regenerate older Liberty
protos with `lib2proto` to record the gate behavior. Each input record supplies
the settled data inputs immediately before the root edge. Gated FFs hold their
previous value on disabled edges. Toggle and dynamic-power reports use the same
pre-edge enable to determine which clock pulses pass.

Sequential mode rejects standalone latches, asynchronous clear/preset cells,
mixed clock edges, cascaded gates, and other derived clocks. Both
modes reject module `inout` ports, unconnected input pins, non-scalar
standard-cell pin connections, and unresolved combinational cycles.

### `aig-tech-map`: AIGER to library-cell netlist

Maps an input AIGER graph with `--strategy nand2|area|delay`. The default `nand2`
strategy preserves the structural decomposition:

- each `And2` becomes `NAND2` followed by `INV`
- negated operands and output negations are materialized with explicit `INV` instances

The `nand2` strategy auto-selects suitable `INV` and `NAND2` cells by name,
pin shape, and Boolean function. It does not require timing data. Running
`gv-sta` on the mapped netlist requires a matching timing-enabled proto; see
the timing coverage limitation in the `gv-sta` section below.
All mapping strategies exclude cells marked `dont_use` or `use_for_size_only`.
The structural mapping design is described in
[`xlsynth-g8r/docs/tech_mapper_design.md`](../xlsynth-g8r/docs/tech_mapper_design.md).

```shell
xlsynth-driver aig-tech-map my_design.aag \
  --liberty_proto cells.liberty.proto \
  -o my_design.mapped.gv
```

The `area` strategy matches single-output combinational cells by function and area,
using both polarities and input-pin permutations on cuts of at most six inputs.
It keeps the AIG fixed, without choices or graph rewriting. Shared AND nodes
are mandatory cut boundaries. When consumers need only one polarity, the mapper
compares the cover for that polarity with an inverted cover for the opposite
polarity. When consumers need both, they share one implementation and an inverter.
If the polarity choices change, area mode compares total emitted cell area so
that inverters shared between consumers are counted once. During cut matching,
proven wire aliases can expose a constant in either polarity. At emission,
tied or constant cell inputs can simplify a function to a literal
or a wire, as with `XOR(x, x)`. The mapper removes cells made unused by these folds.
Cut search and polarity selection are local heuristics.
The area report sums the cells in the selected cover and treats constants and
aliases as ideal wiring. The subsequent fanout optimization
requires timing tables; use `--fanout-opt=false` for raw area mapping without them.
Cells with unsupported function syntax or semantics are excluded from area
mapping, and all excluded cells are listed in the optional JSON summary.

```shell
xlsynth-driver aig-tech-map my_design.aig --strategy area \
  --liberty_proto cells.proto -o my_design.mapped.pb \
  --json_out mapping.json
```

The experimental `delay` strategy reuses the same cuts and emission, retaining
cell and pin alternatives and minimizing estimated arrival before area. It requires
explicit `--primary-input-transition` and `--module-output-load` values in Liberty
units, frozen for **every cell** during selection. One state per polarity, fixed
shared boundaries, ideal wires and fixed loads are approximations, not a global
optimum or hard delay constraint. Every input pin must have applicable timing for
both output edges; complementary rise/fall arcs are combined. Validate the emitted
network with `gv-sta` and formal equivalence. Fanout optimization is enabled by
default for delay mode to repair the load and slew effects omitted by the
frozen-reference covering model. Use
`--fanout-opt=false` to disable it.

Delay mode follows covering and fanout optimization with bounded
area recovery using the native resizer. It substitutes cheaper equivalent cells
without increasing the boundary delay reached before recovery, and allows no
area growth. If consumer demands change a shared polarity, the mapper runs the
enabled timing stages on both covers and selects the lower final output arrival,
using area to break ties. Both covers reuse the same cut search. An explicit
recovery evaluation budget is shared between them. The JSON optimization reports
describe the selected cover.
Use `--area-recovery=false` to disable recovery while retaining fanout repair.
Combine it with `--fanout-opt=false` for the original raw delay cover, disabling
both post-mapping stages. Area recovery is off by default for area mode and
unsupported for nand2.

- `--area-recovery[=true|false]`: default true for delay, false otherwise.
- `--area-recovery-rounds <COUNT>`: default 2; zero disables recovery search.
- `--area-recovery-evaluation-budget <COUNT>`: propagation visits across all
  recovery rounds. The default is `max(100000, 8 * N)` per evaluated cover,
  where N is its instance count after fanout optimization. Zero permits no
  search work. A budget stop retains
  completed, verified substitutions; it does not imply convergence.
- `--wire-capacitance-constant-ff <VALUE>`,
  `--wire-capacitance-per-sink-ff <VALUE>`: default 0 each. Both post-mapping
  stages share these affine lumped wire-capacitance terms, the input slew and
  output load. Output ports are not sink pins; output-only driven nets receive
  the constant term, dangling nets neither. Primary inputs remain ideal sources.
  These options require at least one post-mapping stage. They do not change the
  delay cover's frozen reference load or model wire propagation delay.

Recovery tuning flags require recovery to be enabled. The JSON summary keeps
covering `stats` unchanged and adds `area_recovery` with final area/delay,
accepted substitutions, resolved budgets and stopping reasons,
`area_recovery_rounds`, and `post_mapping_timing` with the shared resolved
model. Fanout results remain under `fanout_optimization`.

Key flags:

- `--strategy <nand2|area|delay>`: mapping strategy (default: `nand2`).
- `--liberty_proto <PATH>`: Liberty proto, optionally gzip-compressed. Required.
  `nand2` requires suitable `INV` and `NAND2` functions; `area` requires cell
  functions and positive areas. Default area optimization also requires usable
  timing data and an output load (library default or `--module-output-load`).
  `delay` requires usable timing data even with `--fanout-opt=false`.
  `nand2` and raw area mapping with `--fanout-opt=false` do not require timing.
- `-o, --output <PATH>` writes the mapped netlist to a file. Omit the option or
  use `-o -` for stdout. `--netlist_out` is an alias for `--output`.
- `--netlist-format <gv|pb>` overrides the format inferred from the output path.
  The extensions `.pb` and `.proto` select binary netlist protobuf, ignoring
  case. Other paths and stdout default to gate-level Verilog. For protobuf on a
  pipe or with shell redirection, use `--netlist-format pb`. The mapper encodes
  the final cells and wiring, including fanout optimization and area recovery.
  Use `pb2gv` to render the protobuf as Verilog.
- `--module_name <MODULE>`: optional override for emitted module name.
- `--cell_policy <small-normal-vt|max-speed>`: auto-selection policy for `nand2` (default: `small-normal-vt`); specifying it with `area` or `delay` is an error.
  `small-normal-vt` prefers VT class `0` and canonical/x1 cells for a stable baseline;
  `max-speed` prefers the highest available VT class and then the highest
  drive strength inferred from cell names. Neither policy compares timing tables.
- `--json_out <PATH>`: optional deterministic mapping summary with the strategy,
  module, and instance/net counts. With `area`,
  it also includes unique emitted cell area, cell counts by type, inverter and
  sharing statistics, the AND duplication audit, and excluded library cells.
  With `delay`, it includes mapping statistics, the timing model and reference
  slew/load.
  Diagnostics go to stderr. Keep stderr separate from the netlist when writing
  protobuf, including when redirecting stdout to a file.
  The JSON destination must differ from the netlist output and stderr, including
  redirected streams.
  On Unix, a JSON FIFO cannot be combined with a netlist sent to a stdout pipe or socket.

With `--strategy area` or `--strategy delay`, fanout optimization is enabled by
default: a bounded
post-mapping pass tries equivalent
cell upsizing, buffering, and replication. Each accepted edit improves modeled
worst delay and the delay/area score. The pass requires timing-enabled Liberty;
timing uses pin capacitances plus optional affine wire capacitance. Use
`--fanout-opt=false` for raw area mapping without timing requirements. Bare
`--fanout-opt` and `--fanout-opt=true` explicitly enable the pass. The default
`nand2` strategy leaves it disabled. Enabling it requires
`--strategy area` or `--strategy delay`.
Missing or unusable timing data, or a missing output-load default without an
explicit `--module-output-load`, causes an error before outputs are written; the
pass is never silently skipped.

```shell
xlsynth-driver aig-tech-map design.aig --strategy area \
  --liberty_proto timed-cells.proto -o optimized.gv \
  --module-output-load 1 --json_out mapping.json
```

- `--primary-input-transition`: source slew in Liberty time units (default: `0.01`
  for area fanout optimization); explicitly required as the frozen reference slew
  for delay mapping.
- `--module-output-load`: capacitance per output in Liberty units; defaults to the
  library's `default_output_load` for area fanout optimization, or must be supplied
  if that value is absent. Delay mapping always requires an explicit value as its
  frozen reference load.
- `--fanout-max-area-growth`: maximum fractional growth over mapped area
  (default: `0.05`); requires enabled fanout optimization. The slew/load options
  require either delay mapping or enabled area fanout optimization. All three
  options are rejected with `nand2`.
- The underscored spellings `--primary_input_transition` and
  `--module_output_load` remain accepted compatibility aliases.
- JSON `stats` retains the original mapping statistics; `fanout_optimization`
  contains before/after metrics and decisions with electrical diagnostics. Trial
  metrics contain only area, cell count, and worst delay. Top-level instance/net
  counts describe the emitted netlist. Elapsed times are omitted.

### `gv-sta`: gate-level max-arrival STA

Runs basic combinational max-arrival STA over a parsed gate-level netlist using Liberty timing arcs/tables.
For parseable functions of at most five input pins with direct input-related
arcs, STA checks rise and fall coverage for inputs that can affect the output.
It does not fully validate coverage for larger or unsupported functions,
output-related arcs, or conditional timing arcs. Verify timing coverage before
relying on the reported delay. The same limitation applies to `gv-stats`.

```shell
xlsynth-driver gv-sta \
  --netlist my_design.mapped.gv \
  --liberty_proto ~/timing-enabled.liberty.proto \
  --primary_input_transition 0.01 \
  --module_output_load 0.0
```

Key flags:

- `--netlist <PATH>`: gate-level netlist (`.gv`, `.v`, or `.gv.gz`). Required.
- `--liberty_proto <PATH>`: timing-enabled Liberty proto, optionally gzip-compressed. Required.
- `--module_name <MODULE>`: optional module selection when netlist has multiple modules.
- `--primary_input_transition <VALUE>`: source transition for primary inputs (default: `0.01`).
- `--module_output_load <VALUE>`: extra load capacitance added at module outputs (default: `0.0`).
- `--json_out <PATH>`: optional JSON summary output path.
- Debug tracing: set `XLSYNTH_G8R_STA_TRACE=1` and enable the
  `xlsynth_g8r::netlist::sta_trace` log target to emit per-arc timing-candidate
  diagnostics.

#### Optional affine wire capacitance

`gv-sta` accepts `--wire-capacitance-constant-ff` and
`--wire-capacitance-per-sink-ff`, both defaulting to zero. Parameters must be
finite and nonnegative; overflow in conversion or total net load is rejected.
CLI values are in femtofarads, converted to the Liberty capacitance unit.
The reusable `StaOptions::wire_load` API uses Liberty units and is honored by
both full and incremental STA.

For each used cell-driven net, add `Cwire = Cconstant + CperSink * F` once
to each edge's actual Liberty sink-pin capacitance plus external output load.
`F` counts connected input pin bits, including two pins on the same cell.
Output ports do not increment `F`; an output-only net receives the constant
term. Aliased outputs retain their individual external loads but share one
wire term. Dangling nets receive no wire load. Primary inputs remain ideal
arrival/slew sources. No fanout cutoff is applied.

This capacitance-only model omits wire resistance, distributed propagation,
and coupling activity; it does not import Liberty wire-load models.

For illustration, this ASAP7 example uses a constant of `0` fF and
`0.13` fF per sink. These values are technology- and flow-dependent, not
universal defaults:

```shell
xlsynth-driver gv-sta --netlist mapped.gv --liberty_proto asap7.proto \
  --primary_input_transition 10 --module_output_load 1 \
  --wire-capacitance-constant-ff 0 --wire-capacitance-per-sink-ff 0.13
```

### `gv-area`: gate-level mapped cell area

Reports the summed standard-cell area for one selected gate-level netlist module using per-cell `area` values from a Liberty proto.

```shell
xlsynth-driver gv-area \
  --netlist my_design.mapped.gv \
  --liberty_proto ~/timing-enabled.liberty.proto
```

Key flags:

- `--netlist <PATH>`: gate-level netlist (`.gv`, `.v`, or `.gv.gz`). Required.
- `--liberty_proto <PATH>`: Liberty proto, optionally gzip-compressed. Required.
- `--module_name <MODULE>`: optional module selection when netlist has multiple modules.
- `--json_out <PATH>`: optional JSON area summary output path.

### `gv-stats`: gate-level mapped area + timing summary

Reports mapped standard-cell area, combinational input-to-output max-arrival delay, instance count, and combinational cell levels for one selected gate-level netlist module. For modules containing sequential cells it also reports maximum input-to-register, register-to-register, and register-to-output delays. Register launches include Liberty clock-to-Q/QN delay and output slew; register captures include Liberty setup constraints. Acyclic combinational timing dependencies between output pins of the same cell are propagated, including dependencies through unconnected outputs. Propagation-delay and output-transition NLDM lookups conservatively repair non-monotone characterization points with a coordinatewise upper envelope. Below-minimum timing-table queries are clamped. An output with zero modeled load is evaluated at each table's minimum characterized load coordinate. A delay/slew query with exactly one above-maximum axis is linearly extrapolated from its final characterized interval; a delay/slew query with multiple above-maximum axes is held at the upper characterized boundaries instead of applying raw multilinear extrapolation. Setup queries remain clamped to characterized bounds. The sequential model assumes an ideal clock edge evaluated at the minimum characterized clock transition in each applicable table, and does not model hold, skew, jitter, or physical clock delivery.

`max_input_to_register_delay` includes capture setup, `max_register_to_register_delay` includes launch clock-to-Q/QN plus combinational logic plus capture setup, and `max_register_to_output_delay` includes launch clock-to-Q/QN plus combinational logic. A path-class maximum with no path in the selected module is reported as `n/a` in text and `null` in JSON. In text output, each present maximum is followed by indented applicable component values: input-to-register reports combinational/setup, register-to-register reports clock-to-output/combinational/setup, and register-to-output reports clock-to-output/combinational. JSON represents these as the corresponding `*_breakdown` objects. When register dependencies admit an unambiguous adjacent-stage partition, each stage row is followed by matching indented register-to-register component lines; JSON represents these as the stage's `max_delay_breakdown`. Cycle-closing register dependencies may be treated as feedback; an ambiguous or non-partitionable register graph is reported without stage rows. Area is always completely accounted for as `cell_area = sequential_cell_area + non_stage_combinational_cell_area + sum(stage combinational_cell_area)`, with shared, boundary, and feedback combinational logic included in `non_stage_combinational_cell_area`.

Text and JSON output include `timing_query_diagnostic_counts`. Below-minimum clamp counts are separated between delay/slew and setup tables. The ideal clock and zero-load output model select the corresponding minimum characterized timing-table coordinates directly, so these modeling choices are not counted as out-of-range clamps. Upper-range counts distinguish single-axis delay/slew extrapolations, multi-axis delay/slew upper-bound clamps, and setup upper-bound clamps. The counts cover timing-table evaluations made while calculating the reported overall metrics and any emitted stage rows.

```shell
xlsynth-driver gv-stats \
  --netlist my_design.mapped.gv \
  --liberty_proto ~/timing-enabled.liberty.proto \
  --primary_input_transition 0.01
```

Key flags:

- `--netlist <PATH>`: gate-level netlist (`.gv`, `.v`, or `.gv.gz`). Required.
- `--liberty_proto <PATH>`: timing-enabled Liberty proto, optionally gzip-compressed. Required.
- `--module_name <MODULE>`: optional module selection when netlist has multiple modules.
- `--primary_input_transition <VALUE>`: source transition for primary inputs (default: `0.01`).
- `--module_output_load <VALUE>`: extra load capacitance added to each module output bit, in the library's capacitance units. Defaults to the Liberty proto's positive, finite `default_output_load`; if that default is missing or invalid, an explicit override is required. An explicit `0` disables external output load. Internal sink-pin capacitances are still counted.
- `--json_out <PATH>`: optional JSON report output path.

### `gv-read-stats`: netlist statistics

Reads a gate-level netlist (optionally gzipped) and prints summary statistics such as
instance counts, net counts, memory usage, parse time, and per-cell instance histogram.

```shell
xlsynth-driver gv-read-stats my_module.gv.gz
```

This command has no flags.

### `gv-dump-cone`: traverse a netlist cone and emit CSV

Traverses the fanin or fanout cone around a particular gate-level instance and prints a CSV
stream to stdout with one row per visited `(instance_type,instance_name,traversal_pin,levels)` tuple.

Basic usage:

```shell
xlsynth-driver gv-dump-cone \
  my_module.gv.gz \
  --liberty_proto ~/asap7.proto \
  --instance u123 \
  --traverse fanin \
  --stop-at-levels 3
```

Key flags:

- `--liberty_proto <LIBERTY_PROTO>`: Liberty proto, optionally gzip-compressed, describing the cell library used by the netlist. Required.
- `--instance <INSTANCE>`: Instance name at the cone center. Required.
- `--traverse <fanin|fanout>`: Traversal direction from the center instance. Required.
- One of (exactly one is required):
  - `--stop-at-levels <N>`: Stop traversal once instances beyond graph distance `N` from the start instance would be reached.
  - `--stop-at-dff` includes flip-flops reached from the starting instance in the output and stops traversal at them. By default, it uses the Liberty protobuf's flip-flop metadata.
  - `--stop-at-block-port`: Stop traversal at module ports; do not traverse beyond the module boundary.

Additional flags:

- `--module_name <MODULE>`: Optional module name to restrict the search; required when the netlist contains multiple modules.
- `--start-pins <CSV>`: Optional comma-separated list of starting pins on the instance; defaults to all input pins for `--traverse=fanin` and all output pins for `--traverse=fanout`.
- `--dff-cells <CSV>` optionally supplies the exact list of one or more cell names to stop at when using `--stop-at-dff`. The existing spelling `--dff_cells` is also accepted.
- `gv-dump-cone` operates on normalized bit-level connectivity, including preserved continuous `assign` dependencies that can be normalized by the frontend.

Output format:

- A single header row: `instance_type,instance_name,traversal_pin,levels`
- One data row per visited instance/pin in a deterministic traversal order.

### `ir2g8r`: IR function or block to native g8r

Converts the selected XLS IR member to a native `SequentialGateFn`. If the
selected member is a function, the result has no clock or registers. If it is
a block, register boundaries and its clock are preserved and the block's
combinational transition logic is lowered into the stored transition function.
Block lowering resolves retained calls, including maps and counted loops,
before building the transition function. Expansion is limited to 16,777,216 added
nodes in the flattened block.
`--top` may name either kind of member.

- By default a text `.g8r` design beginning with `g8r_v4` is sent to **stdout**.
- Additional artifacts can be emitted with flags:
  - `--bin-out <PATH>` – write the design as a binary **.g8rbin** file beginning with the visible `g8rbin_v4` format prefix.
  - `--aiger-out <PATH>` – write a clockless, register-free result as AIGER:
    - use a `.aag` suffix for ASCII AIGER (`aag`)
    - use a `.aig` suffix for binary AIGER (`aig`)
  - `--stats-out <PATH>` – write a JSON summary of structural statistics for a selected function. Sequential block statistics are not yet exposed by this command.
  - `--ugv-out <PATH>` – write unmapped gate Verilog to a file.
- For selected functions, the same optimization / analysis flags accepted by `ir2gates` are supported (`--fold`, `--hash`, `--fraig`, `--reassociation`, `--toggle-sample-count`, ...).
- For selected blocks, the transition lowering honors gatification flags such as `--fold`, `--hash`, `--enable-rewrite-*`, and adder mapping; function-only post-lowering statistics are not run.
  - `--enable-rewrite-carry-out=<BOOL>` – when `true`, enable a carry-out idiom rewrite during `prep_for_gatify` (introduces `ext_carry_out`). Default `true`.
  - `--enable-rewrite-prio-encode=<BOOL>` – when `true`, enable prio-encode and CLZ idiom rewrites during `prep_for_gatify` (introduces `ext_prio_encode` / `ext_clz`). Default `true`.
  - `--enable-rewrite-nary-add=<BOOL>` – when `true`, rewrite width-preserving add/sub trees and explicit gated increment/decrement helper networks into `ext_nary_add`, then greedily absorb/merge nested terms to a fixed point during `prep_for_gatify`. Default `true`.
  - `--enable-rewrite-mask-low=<BOOL>` – when `true`, rewrite dynamic low-mask idioms into `ext_mask_low` during `prep_for_gatify`. Default `true`.
  - `--enable-rewrite-normalize-left=<BOOL>` – when `true`, rewrite left-normalization idioms into `ext_normalize_left` during `prep_for_gatify`. Default `true`.
  - `--enable-formal-array-alias-analysis=<BOOL>` – when `true`, use Bitwuzla before `prep_for_gatify` to prove whether reads can observe individual layers of an `array_update` chain. Proven non-aliasing layers are bypassed and proven always-aliasing reads are replaced by the written value. Default `true`. Builds without Bitwuzla must pass `false`. Solver checks are currently unbounded.
  - `--unsafe-gatify-gate-operation=<BOOL>` – when `true`, lower XLS `gate` operations by masking the flattened value with the `bits[1]` predicate. Default `false`.
  - `--track-pir-node-ids=<BOOL>` – when `true`, record originating PIR node IDs on AIG nodes and propagate them through optimization for provenance and per-IR-node reports. Default `false` because provenance propagation adds substantial runtime and memory overhead.
  - `--cadical-terminate-limit=<N>` – set the deterministic CaDiCaL internal
    termination-check budget for each FRAIG proof. When the budget is exhausted,
    the candidate is left unproven and synthesis continues. Default `1000`; use
    `0` for unlimited solving. This flag only affects the `cadical` formal backend.
  - `--reassociation=<BOOL>` – when `true`, rebalance single-fanout AND supergates after FRAIG and again after cut-db rewrite. Default `true`.
  - `--cut-db-rewrite=<BOOL>` – when `true`, run the cut-db rewrite stages after FRAIG and reassociation. Default `true`; when `false`, the cut-db mode and large-cone settings have no effect.
  - `--cut-db-enable-large-cone-rewrite=<BOOL>` – when `true`, run the large-cone cut-db rewrite phases after the 4-input cut-db phases. Default `true`.
  - `--cut-db-enable-large-cone-bottom-up-rewrite=<BOOL>` – run bottom-up area recovery after the top-down large-cone rewriter. Defaults to `true` when large-cone rewriting is enabled. Set to `false` to run only the top-down large-cone phases.
  - `--cut-db-rewrite-mode=<delay|balanced|area>` – choose the cut-db optimization policy. `delay` runs delay-focused phases before area recovery and allows the delay phases to expand area; area phases preserve delay. `balanced` skips delay phases and preserves delay during area recovery. `area` skips delay phases and allows area recovery to increase delay. Default `delay`.
  - `--top <TOP>` – override the selected function or block. If the IR package
    has no declared top, it may be omitted only when the package contains
    exactly one function or block.

Example:

```shell
xlsynth-driver ir2g8r my_module.opt.ir \
  --fraig=true \
  --bin-out my_module.g8rbin \
  --stats-out my_module.stats.json > my_module.g8r
```

Block example:

```shell
xlsynth-driver ir2g8r pipeline.ir --top pipe \
  --bin-out pipeline.g8rbin \
  --ugv-out pipeline.ugv > pipeline.g8r
```

The function example above leaves three artifacts:

1. `my_module.g8r` – human-readable native g8r file containing the combinational design.
1. `my_module.g8rbin` – compact native g8r binary file containing the same design.
1. `my_module.stats.json` – structural summary statistics as JSON.

Every native `.g8r` and `.g8rbin` file stores a `SequentialGateFn`: transition
logic plus optional clock and register bindings. Its single clock is an XLS
block clock port; the native representation does not include an alternate
clock-edge selector. Combinational consumers accept only designs with no clock
and no registers, converting those designs to `GateFn` after loading.

### `g8r-optimize`: run post-gatification optimizations

Runs the same post-gatification optimization sequence used for function inputs
by `ir2g8r`, starting from an existing `.g8r` or `.g8rbin` design. The input
must be clockless and register-free. This makes it possible to gatify once,
save a checkpoint, and independently exercise FRAIG, reassociation, or cut-DB
rewriting.

- By default, the optimized text `.g8r` design is emitted to stdout.
- `--quiet=<BOOL>` – suppress text `.g8r` output. Default `false`; useful when
  profiling or when another output flag is used.
- `--bin-out <PATH>` – write the optimized design as `.g8rbin`.
- `--aiger-out <PATH>` – write AIGER, using `.aag` for ASCII and `.aig` for
  binary output.
- `--stats-out <PATH>` – write deterministic input/output AIG node and level
  metrics plus FRAIG statistics as JSON.
- `--ugv-out <PATH>` – write the optimized design as unmapped gate Verilog.
- `--fraig=<BOOL>` – run FRAIG. Default `true`.
- `--reassociation=<BOOL>` – rebalance single-fanout AND supergates after
  FRAIG and again after cut-DB when cut-DB is enabled. Default `true`.
- `--cut-db-rewrite=<BOOL>` – run cut-DB rewriting. Default `true`.
- `--max-fraig-sim-samples=<N>` – cap random FRAIG simulation samples.
  Default `8192`.
- `--gate-formal-backend=<BACKEND>` – select the FRAIG formal backend;
  FRAIG currently requires `cadical`. Default `cadical`.
- `--cadical-terminate-limit=<N>` – set the deterministic per-query CaDiCaL
  termination-check budget. Default `1000`; `0` is unlimited.
- `--cut-db-enable-large-cone-rewrite=<BOOL>` – enable large-cone cut-DB
  phases. Default `true`.
- `--cut-db-enable-large-cone-bottom-up-rewrite=<BOOL>` – run bottom-up area recovery after the top-down large-cone rewriter. Defaults to `true` when large-cone rewriting is enabled. Set to `false` to run only the top-down large-cone phases.
- `--cut-db-rewrite-mode=<delay|balanced|area>` – select the cut-DB QoR
  policy. Default `delay`.

Create a gatification checkpoint and run only reassociation:

```shell
xlsynth-driver ir2g8r my_module.opt.ir \
  --fraig=false \
  --reassociation=false \
  --cut-db-rewrite=false \
  --bin-out gatified.g8rbin >/dev/null

xlsynth-driver g8r-optimize gatified.g8rbin \
  --fraig=false \
  --reassociation=true \
  --cut-db-rewrite=false \
  --quiet=true \
  --bin-out reassociated.g8rbin \
  --stats-out reassociated.stats.json
```

Similarly, a FRAIG-only run uses `--fraig=true --reassociation=false --cut-db-rewrite=false`, and a cut-DB-only run uses `--fraig=false --reassociation=false --cut-db-rewrite=true`.

### Priority-result fusion in aug-opt

The `ir2opt`, `dslx2ir`, `ir2combo`, and `ir2pipeline` commands accept
`--aug-opt-fuse-priority-results=false` to disable priority fusion for ablation.
Fusion defaults to true whenever `--aug-opt=true`; aug-opt itself remains
opt-in. `--aug-opt-rounds=N` defaults to one.
Scalar reductions and unsigned comparisons with literals can also use selected
one-hot bits directly. Each reachable ordinal, including the zero-input
sentinel and exact-width arithmetic wrap, is evaluated before wiring the
one-bit predicate. The same whole-function raw AND/LE profitability gate
applies; shared count intermediates are rejected.
It preserves a one-hot result when an affine encoded priority index feeds
`decode` or a constant-one left shift. Both priority directions, modular
constant addition/subtraction, lossless zero extensions, and an optional
one-bit predicate mask are supported. Truncated counts, externally shared
count/index intermediates, and incompletely guarded expanded decoders are
declined.

Candidates remain ordinary XLS IR and pass through the complete aug-opt
sandwich, including subsequent XLS optimization. Profitability compares two
complete private gate graphs after mandatory DCE, with folding/hashing,
Brent-Kung adders, no range information, and graph logical effort beta1=1,
beta2=0. At least one of live AND count and graph logical effort must improve,
and neither may worsen. Cost errors preserve the input. This reference
g8r profile does not guarantee gains for another mapping or physical PPA:
the measured whole-function Yosys/ABC case adds two AND nodes and slightly
increases graph logical effort. Such downstream results are diagnostic;
acceptance uses raw g8r AND count and graph logical effort before FRAIG or ABC.

```sh
xlsynth-driver ir2opt input.ir --top main --aug-opt=true \
  --aug-opt-rounds=3 > output.ir
```

The lowering commands `ir2gates`, `ir2g8r`, and `dslx-g8r-stats` do not
invoke aug-opt. Use the optimized IR from `ir2opt --aug-opt=true` when composing
it with gate mapping; changing the fusion default does not enable aug-opt in
those commands.

### `ir-prep-for-gates`: IR to prepared residual PIR

Runs the same `prep_for_gatify` stage used by `ir2gates` / `ir2g8r`, then emits
the top-only residual PIR package to stdout without constructing a `GateFn`.
This is useful for inspecting extension-op rewrites such as `ext_clz`,
`ext_prio_encode`, `ext_nary_add`, `ext_mask_low`, and
`ext_normalize_left`.

Supported flags:

- `--top <TOP>` – override the top-level entry point (required if the IR package has no `top fn`).
- The same gate-lowering flags accepted by `ir2gates` are accepted. The prep
  output is affected by the `--enable-rewrite-*` flags; later GateFn-only
  optimization / analysis flags are accepted for CLI consistency but do not
  change the emitted prepared PIR.

Example:

```shell
xlsynth-driver ir-prep-for-gates my_module.opt.ir --top main > my_module.prepared.ir
```

### `gv-resize`: Native timing-driven cell resizing

Resizes a flat mapped GV module, including compatible flip-flops, and writes
the resulting GV to stdout. A bounded timing-improvement phase is followed by
area recovery against the timing checkpoint reached by that phase. Connectivity,
register polarity, and direct module/register wires are unchanged. No buffers
are inserted or removed. Independent full STA verifies the final result using
the same model as `gv-stats`: Liberty max-delay/setup timing with ideal clocks,
not hold, placement, wire-delay or clock-tree signoff.

The timing phase prioritizes near-critical paths and can change either cell
strength direction. Area-growing moves must improve an area-delay-squared merit
as well as pass the fixed area/timing limits. Area recovery prioritizes potential
savings with estimated timing headroom; every acceptance uses exact incremental
timing. Unchanged arrival/slew frontiers stop propagation, with no approximate
cutoffs. Replacements that change arc-less output constants used to evaluate
timing conditions are skipped.

- `--netlist <PATH>`: required mapped GV input, optionally gzip-compressed.
- `--liberty_proto <PATH>`: required matching timing-enabled Liberty proto.
- `--module_name <NAME>`: selected module; optional for a single-module file.
- `--primary_input_transition <VALUE>`: input slew in library time units;
  default `0.01`. This is a fixed slew, not ABC's virtual driving-cell model.
- `--module_output_load <VALUE>`: output capacitance in library units;
  defaults to the proto's `default_output_load`. Explicit `0` is supported.
- `--wire-capacitance-constant-ff <VALUE>`,
  `--wire-capacitance-per-sink-ff <VALUE>`: affine lumped wire capacitance,
  default 0 each, with the same units and semantics as `gv-sta` and
  `aig-tech-map`. Use identical timing/load settings across these tools.
- `--max-area-growth <FRACTION>`: noncompounding growth relative to input area;
  default `0.02` (2%).
- `--timing-evaluation-budget <COUNT>`: instance evaluation visits across all
  timing rounds; defaults to `max(50000, 4 * N)` for `N` mapped instances,
  including FFs. Explicit `0` permits no evaluation work.
- `--recovery-evaluation-budget <COUNT>`: instance evaluation visits across all
  recovery rounds. With a registered stage, the automatic search starts with
  `max(100000, 8 * N)` visits and renews that allowance while it continues to
  reduce area, up to `1 + floor(log2(max(1, N)))` windows. Each renewal
  preserves all four achieved boundary delays. A combinational circuit gets
  one window. An explicit count sets a hard total, including zero.
- `--upsize-rounds <COUNT>`, `--downsize-rounds <COUNT>`: default `4` and `2`;
  `0` disables that phase. Evaluation budgets do not reset each round or borrow
  unused work from the other phase.
- `--timing-cell-menu <nearest-area|delay-bands-fastest-first>` selects timing
  trials. The default, `nearest-area`, tries cells closest to the current area
  first. `delay-bands-fastest-first` tries the fastest predicted cell, then the
  smallest cell in each successive band by predicted delay. Estimates use the
  configured input transition and actual output load. The menu falls back to
  nearest-area order when no estimate is available.
- `--recovery-cell-menu <area|electrical-min-area>` selects downsizing trials.
  The default, `area`, tries the smallest cells first. With a bounded shortlist,
  `electrical-min-area` visits the smallest area groups in order. It tries
  the fastest cell in each group and reserves the last trial for the fastest
  remaining alternative. Exact timing checks decide whether the replacement
  is acceptable, including its effect on the upstream driver.
- `--recovery-cell-limit <COUNT>`: maximum alternatives considered per site
  in area recovery. The limit must be positive and defaults to 8. Use
  `--downsize-rounds=0` to disable the standalone area-recovery phase.
  The timing-search shortlist has its own limit.
- `--monotone-recovery-checkpoint`: keep the lowest delay observed for each
  timing boundary when an automatic registered area-recovery window renews.
  This prevents each new window from adding another timing tolerance. By
  default the renewed window uses the latest observed delays. This flag
  applies to standalone `gv-resize`.
- `--no-register-resize`: leave FF cells fixed; default permits resizing.
- `--report-json <PATH>`: deterministic before/after boundary timing, cell area,
  accepted moves, propagation counts, resolved `work_limits`, per-phase stopping
  reasons, and budget-exhaustion status. Phase reasons are `disabled`,
  `no_improvement`, `round_limit`, and `propagation_limit`. `budget_exhausted` is
  true if either phase stops because its evaluation budget is exhausted.

Search defaults come from the library's `ResizeOptions`. Timing visits up to
`max(64, ceil(N / 512))` candidate sites per round; recovery has no site cap.
By default, both phases try up to eight alternative sizes per site. Evaluation visits count
timing propagation and, when a replacement may change inferred Boolean constants,
functional timing-coverage propagation; both are included in the report's
`propagated_instances` count. One trial can require many instance visits. There
is no separate trial-count or combined phase-work limit. The historical
`upsize`/`downsize` report fields mean timing search and area recovery;
`no_improvement` means no improvement among the bounded candidates tried,
not a local-optimality guarantee.

```bash
xlsynth-driver gv-resize --netlist mapped.gv \
  --liberty_proto /path/to/cells.timing.proto \
  --report-json resize.json > resized.gv
xlsynth-driver gv-stats --netlist resized.gv \
  --liberty_proto /path/to/cells.timing.proto
```

### `g8r2gv`: G8R to mapped gate-level netlist

Registered native delay mapping runs the complete adaptive sizing flow in this command. The [registered fixture example](../docs/registered-native.md) shows the clock, boundary registers, and timing library used to map a circuit with boundary registers.

Maps a `.g8r` or `.g8rbin` design to a flat gate-level netlist. With
`--liberty-proto` alone, g8r delay-maps the combinational logic natively.
To use standalone ABC for that logic, specify `--mapper=abc` and supply
the matching raw `--liberty` files.
ABC's default speed flow also buffers and resizes combinational cells.
Both paths use g8r to legalize synchronous reset and enable controls, select
physical flip-flops and clock gates, and assemble the netlist.
Native mapping optimizes the combinational cover, attaches the physical
registers and buffers overloaded launch outputs. Full sizing runs on the
assembled netlist. For registered delay mapping, adaptive sizing alternates timing and area recovery. It writes the finished gates to the requested output. ABC uses a separate final `gv-resize` pass by default.
A fixed `--register-cell` remains fixed. Delay mapping and electrical
optimization require a timing-enabled proto. For timing-free native area
mapping, use `--strategy=area`.

Existing direct input-to-register and register-to-output connections remain
wires, without added buffers or inverters. FFs are selected per bit by minimum
compatible Liberty area. Polarity compensation is absorbed into the interior
logic: downstream of input-facing registers and upstream of output-facing
registers. A register directly connecting both a module input and output needs
a non-inverting D-to-output implementation; mapping fails if none is available.
Direct wires bypass ABC, and wire-only designs need no ABC mapping invocation.

The native mapper selects FFs before it maps combinational logic. In a library
without an inverter, the chosen FF can require a polarity the mapper cannot
produce. `--register-cell` can help when one alternative FF works for every
bit. A design that needs different FF polarities on individual bits can still
fail to map.

By default, `g8r2gv` looks for flop bits whose next state is
`enable ? data : own_Q`. For eligible bits sharing the same enable and
polarity, the mapper emits one integrated clock gate (ICG), connects the
data arms to the FFs, and ties the ICG's optional test-enable pin low.
This requires a Liberty proto with a certified low-transparent ICG. Libraries
without a usable ICG, including older role-only protos, use feedback muxes.
Use `--clock-gating=false` to generate an ungated baseline.

- `--mapper <native|abc>` – select the combinational mapper (default: `native`).
  Native never invokes ABC. Both `--abc-path` and raw `--liberty` files are
  rejected unless you explicitly select `--mapper=abc`.
- `--strategy <delay|area>` – native covering objective (default: delay).
- `--fanout-opt <BOOL>` – before attaching flops, optimize fanout on internal
  combinational gates. After attaching flops, try buffer trees on overloaded
  register data outputs using the actual launch and capture cells. Defaults
  to true for native delay mapping and false for native area mapping.
  See [Buffering register outputs](../xlsynth-g8r/docs/registered_fanout.md) for the strategy.
- `--adaptive-resize-report <PATH>` writes the sizing decisions and gate hashes for the adaptive flow. Gate checkpoint hashes
  refer to Verilog text. The `output_sha256` field hashes the output file's
  bytes in the chosen format. The report also identifies the sizing library
  by its content hash.
- `--resize-liberty-proto <PATH>` selects a separate timing view for adaptive
  sizing. By default, sizing uses the mapping proto. The sizing view must
  contain every mapped master and may supply additional cells. For each shared
  master the driver checks pin names, directions, clock roles and output
  functions. Sequential and clock-gate metadata must match exactly. A conflict
  on a mapped master is an error. The driver excludes other conflicting masters
  before sizing so the search can choose a compatible replacement.
  The top module name must be distinct from every master in both views.
- `--area-recovery <BOOL>` – recover area on the combinational cover after
  internal fanout optimization, before attaching flops. Defaults to true for
  native delay mapping and false for native area mapping. The ABC mapper
  rejects explicit `--strategy`, `--fanout-opt`, and `--area-recovery` options.
- `--g8r-resize <BOOL>` – permit timing-driven cell sizing and area recovery
  on combinational cells and compatible flops. Defaults to true for native
  delay and ABC, false for native area. With native delay mapping, registered
  inputs also run adaptive sizing, even if cleanup removes the registers.
  To disable full sizing and area recovery, set both sizing flags to false.
- `--timing-cell-menu <nearest-area|delay-bands-fastest-first>`
  selects the timing-search shortlist and trial order during final sizing.
  The adaptive timing phase defaults to `delay-bands-fastest-first`. Ordinary
  sizing defaults to `nearest-area`. See [gv-resize](#gv-resize-native-timing-driven-cell-resizing)
  for the nomination and ordering rules.
- `--recovery-cell-menu <area|electrical-min-area>`,
  `--recovery-cell-limit <COUNT>` – select the area-recovery shortlist in the
  assembled netlist's final sizing when `--g8r-resize=true`. Defaults to
  `electrical-min-area` and 12 cells per site in the adaptive flow. Ordinary
  sizing defaults to `area` and 8 cells per site. See [gv-resize](#gv-resize-native-timing-driven-cell-resizing)
  for each policy.
- `--primary-input-transition <SLEW>` – input slew in the mapping proto's
  time units for native delay mapping and electrical optimization. Defaults
  to 0.01. Adaptive sizing converts this slew into its own library's units.
- `--liberty-proto <PATH>` – required normalized library for cell selection.
  Accepts binary or text proto, optionally gzip-compressed.
- `--liberty <PATH>` – required raw, uncompressed Liberty file for ABC. Repeat
  this flag for split libraries, in loading order. The first one or two files
  must together supply a usable combinational library, including buffers and
  inverters; remaining files are merged with `read_lib -m`.
  The raw libraries must match the normalized library used for FF selection
  and ABC I/O defaults.
- `--abc-path <PATH>` – ABC executable; defaults to `XLSYNTH_ABC_PATH`, then
  `abc` on PATH.
- `--abc-script <PATH>` – override the default speed flow's optimization/mapping
  passes. The wrapper supplies library/input/constraint loading and final
  Verilog export. The trusted script must preserve the combinational boundary
  and leave a mapped network in ABC's main workspace (`&put` after GIA commands).
- `--driving-cell <CELL>` – override ABC's input driver, which defaults to the proto's `reference_buffer_cell`.
- `--output-load-ff <FF>` – override the output load for native timing and ABC **in femtofarads**.
  Defaults to the mapping proto's `default_output_load`. Adaptive sizing uses
  the same physical load, converted into its library's capacitance units.
  Each override is independent; missing/invalid defaults are errors only when
  needed. The resolved driver/load must be valid. There is no unconstrained mode.
- `--timeout-seconds <SECONDS>` – positive ABC mapping timeout; default `180`.
- `--cleanup-registers` – opt in to native register cleanup; default is to
  preserve registers.
- `--clock-gating <BOOL>` – extract ICGs after optional register cleanup
  (default `true`).
- `--clock-gate-min-flops <N>` – minimum number of eligible flop bits per
  shared enable, inclusive (default `4`, must be positive).
- `--clock-gate-max-enable-depth <N>` – maximum AIG depth of the enable,
  inclusive (default `8`). Inputs, register Qs, and literals have depth zero.
  Each AND adds one level and inversion adds none.
- `--register-cell <CELL>` – require a supported FF cell instead of selecting
  the smallest-area compatible one. The cell must preserve every direct boundary
  connection; an incompatible forced cell is rejected rather than substituted.
- `--add-clk-port <NAME>` – declare a clock for a clockless design or check the
  stored clock's name.
- `--flop-inputs`, `--flop-outputs` – add boundary-register layers; require a
  stored clock or `--add-clk-port`.
- `--module-name <NAME>` – override the emitted module name.
- `-o, --output <PATH>` writes the mapped netlist to a file. Omit the option or
  use `-o -` for stdout.
- `--netlist-format <gv|pb>` overrides the format inferred from the output path.
  The extensions `.pb` and `.proto` select binary netlist protobuf, ignoring
  case. Other paths and stdout default to gate-level Verilog. For protobuf on a
  pipe or with shell redirection, use `--netlist-format pb`. The protobuf
  includes physical flip-flops and their connections. Keep stderr separate from
  the protobuf destination.
- `--diagnostics-out <PATH>` – write deterministic successful-run ABC metadata,
  including the executable/version, raw Liberty paths, resolved constraints, and
  full ABC script, but excluding raw tool logs. Failures are reported on stderr.
- `--abc-stdout-out <PATH>`, `--abc-stderr-out <PATH>` – optionally save ABC's
  raw stdout/stderr after successful mapping. Unlike the metadata, these logs
  can contain nondeterministic timings and memory usage. The diagnostics and raw
  logs must use destinations separate from the netlist, including redirected stdout.

Raw Liberty, driver/load overrides, the process timeout, script, diagnostics
and raw logs apply only to the ABC mapper. ABC uses global driver/load
constraints, including at register Q/D boundaries.
Use `gv-stats` with a matching timing-enabled proto for final registered timing.
The mapper omits zero-width ports from the flat netlist in both output formats.

```bash
xlsynth-driver ir2g8r pipeline.ir --top main > pipeline.g8r
xlsynth-driver g8r2gv pipeline.g8r --liberty-proto /path/to/cells.proto -o native.gv
xlsynth-driver g8r2gv pipeline.g8r --mapper abc \
  --liberty /path/to/buffers.lib --liberty /path/to/logic.lib \
  --liberty /path/to/registers.lib \
  --liberty-proto /path/to/cells.proto \
  -o mapped.pb --diagnostics-out mapping.json
xlsynth-driver pb2gv mapped.pb -o mapped.gv
xlsynth-driver gv-stats --netlist mapped.gv \
  --liberty_proto /path/to/cells.timing.proto \
  --primary_input_transition 0.01 --module_output_load 4
```

The `gv-stats` transition and load values above are examples in the timing
library's native units; choose values consistent with the mapping constraints.
For combinational input, add `--add-clk-port clk --flop-inputs --flop-outputs`
to `g8r2gv` to create a registered wrapper.

### `g8r2ugv`: SequentialGateFn to UGV

Converts a `.g8r` (text) or `.g8rbin` (binary) `SequentialGateFn` design to a
`.ugv` netlist (human-readable, Verilog-like) on **stdout**. Stored register
bindings are emitted as `always_ff @ (posedge <clock>)` assignments. A
combinational design is the zero-register case.

- By default, emits the stored design interface and sequential boundaries.
- The `--add-clk-port[=NAME]` flag inserts an (unused) clock port as the first input:
  - If omitted: no clock port is added.
  - If given as `--add-clk-port` (no value): adds a port named `clk`.
  - If given as `--add-clk-port=foo`: adds a port named `foo`.
  - If the input design already declares a clock, the supplied name must match it.

Additional flags:

- `--flop-inputs` – add a layer of boundary registers for all external inputs.
- `--flop-outputs` – add a layer of boundary registers for all external outputs.
- `--use-system-verilog` – emit SystemVerilog instead of Verilog.
- `--module-name <NAME>` – override the generated module name.

Note: If `--flop-inputs` or `--flop-outputs` is used on a clockless
combinational design, provide `--add-clk-port=<NAME>`. A design that already
declares its clock uses that clock for added boundary registers.

Example usage:

```shell
# No clock port
xlsynth-driver g8r2ugv my_module.g8r > my_module.ugv

# Add a clock port named 'clk'
xlsynth-driver g8r2ugv my_module.g8r --add-clk-port > my_module.ugv

# Add a clock port named 'myclk'
xlsynth-driver g8r2ugv my_module.g8r --add-clk-port=myclk > my_module.ugv
```

The output is always written to stdout; redirect to a `.ugv` file as needed.

Example with flops and SystemVerilog output:

```shell
xlsynth-driver g8r2ugv my_module.g8r \
  --add-clk-port=clk \
  --flop-inputs --flop-outputs \
  --use-system-verilog \
  --module-name=my_module_g8r > my_module.ugv
```

### `g8r2blif`: SequentialGateFn to BLIF

Converts a `.g8r` or `.g8rbin` `SequentialGateFn` design to BLIF on
**stdout**. Combinational logic is emitted as `.names` tables and stored
registers are emitted as rising-edge `.latch` records. Synchronous controls
already represented in register `D` logic remain combinational logic in the
BLIF.

Positional arguments:

- `<g8r_input_file>` - input `.g8r` or `.g8rbin` file.

Example usage:

```shell
xlsynth-driver g8r2blif pipeline.g8r > pipeline.blif
```

### `blif2g8r`: BLIF to SequentialGateFn

Converts supported synchronous BLIF to canonical `.g8r` text on **stdout**.
This reader targets BLIF written by `g8r2blif` and compatible ABC output: port,
register, and clock identities are recovered using the emitted flattened-net
naming convention. It is not intended as a general-purpose BLIF frontend.

Positional arguments:

- `<blif_input_file>` - input `.blif` file.

Example usage:

```shell
xlsynth-driver blif2g8r pipeline.blif > pipeline.g8r
```

### `aig2ugv`: AIGER to UGV

Converts a combinational AIGER file (`.aag` or `.aig`) to unmapped gate
Verilog on **stdout**. This is useful for materializing an AIGER
artifact as Verilog/SystemVerilog without lifting it through XLS IR.

The generated module name must be provided explicitly with `--module-name`
because AIGER does not carry a module name. The emitted ports use the raw loaded
AIGER interface: scalar AIGER inputs and outputs, with AIGER symbol-table names
preserved when present. No port regrouping, IR lifting, or optimization is
performed by default.

`--fn-type <FN_TYPE>` opts into a typed packed-port interpretation of the raw
AIGER bitstream. The same function-type parser used by `aig2ir` and `aig-eval`
is used here, but `aig2ugv` initially supports only top-level `bits[N]`
parameters and either a `bits[M]` return value or a top-level tuple of
`bits[M]` return elements, with all widths greater than zero. In this mode the
generated ports are synthetic because the function-type syntax does not carry
parameter names: inputs are named `arg0`, `arg1`, ..., a bits return is named
`output_value`, and tuple return elements are named `output_value_0`,
`output_value_1`, ... by tuple element index. The raw AIGER input and output
bit totals are checked against the signature before emission.

Typed packed-port emission still produces a single module named by
`--module-name`; it does not emit a wrapper or instantiate an inner module.
Internal AIG nodes remain scalar wires, while top-level packed ports are
connected with bit-select assigns such as `arg0[0]`, `output_value[0]`, or
`output_value_0[0]`. This shape is directly consumable by `xlsynth-vastly`'s
`compile_pipeline_module` when the emitted subset is otherwise supported.

Positional arguments:

- `<aig_input_file>` – input AIGER file (`.aag` or `.aig`).

Flags:

- `--module-name <NAME>` – required name of the generated module.
- `--fn-type <FN_TYPE>` – optional bits-oriented function type used to emit
  packed synthetic ports (`arg0`, `arg1`, ..., `output_value`, or
  `output_value_0`, `output_value_1`, ... for tuple returns) and validate raw
  AIGER interface widths.
- `--add-clk-port <NAME>` – add a clock port with this name; required when
  `--flop-inputs` or `--flop-outputs` is used.
- `--flop-inputs` – add a layer of flops for all inputs.
- `--flop-outputs` – add a layer of flops for all outputs.
- `--use-system-verilog` – emit SystemVerilog instead of Verilog.

Note: AIGER latch support is not implemented in the underlying loader, so
sequential AIGER files with latches are rejected.

AIGER artifacts may come from other tools, such as ABC, before being passed to
`aig2ugv`; this command only consumes the AIGER file it is given.

Example with clocked input/output flops:

```shell
xlsynth-driver aig2ugv design.aig \
  --module-name add_bf16 \
  --add-clk-port clk \
  --fn-type '(bits[16], bits[16]) -> bits[16]' \
  --flop-inputs \
  --flop-outputs > add_bf16.sv
```

Combinational example:

```shell
xlsynth-driver aig2ugv design.aig \
  --module-name add_bf16 > add_bf16_comb.v
```

### `g8r2ir-block`: SequentialGateFn to XLS block IR

Converts a `.g8r` (text) or `.g8rbin` (binary) `SequentialGateFn` design into
an XLS IR package whose top member is a block, and prints it on **stdout**.
This is the state-preserving conversion for the native g8r representation:
clock and register bindings become block clock/register boundaries, and a
zero-register design remains a combinational block.

Positional arguments:

- `<g8r_input_file>` – input `.g8r` or `.g8rbin` file.

Example usage:

```shell
xlsynth-driver g8r2ir-block pipeline.g8r > pipeline.block.ir
```

The output is always written to stdout; redirect to a `.ir` file as needed.

### `g8r2ir-fn`: SequentialGateFn to XLS function IR

Projects a native `.g8r` or `.g8rbin` design into an XLS function IR package.
This command succeeds only if the stored `SequentialGateFn` has no clock and
no registers; use `g8r2ir-block` when preserving block identity or sequential
state.

Example usage:

```shell
xlsynth-driver g8r2ir-fn adder.g8r > adder.fn.ir
```

### `aig2ir`: AIGER to XLS IR package

Converts an AIGER file (`.aag` or `.aig`) into an XLS IR *package* and prints
it on **stdout**.

- `--fn-type <FN_TYPE>` is required. It defines how the raw AIGER interface is
  interpreted before lift.
- If `--fn-type` is omitted, `aig2ir` errors and prints a parseable naive type
  suggestion derived from the raw loaded AIGER interface.
- No port regrouping is inferred from `_N` suffixes or other AIGER symbol
  naming conventions.

Positional arguments:

- `<aig_input_file>` – input `.aag` or `.aig` file.

Flags:

- `--fn-type <FN_TYPE>` – required explicit signature to impose before lift,
  e.g.
  `(bits[8][4]) -> bits[8][4]`.

Example usage:

```shell
xlsynth-driver aig2ir my_module.aag --fn-type '(bits[8][4]) -> bits[8][4]' > my_module.typed.ir
```

### `g8r-area-table`: Per-PIR-node live AIG area attribution

Reads a combinational `.g8r` or `.g8rbin` design plus an XLS IR package and prints a table that attributes live AIG AND-node area back to PIR node ids carried in g8r provenance. Designs with clocks or registers are not accepted by this combinational attribution command.

Generate the input design with `ir2g8r --track-pir-node-ids=true`; provenance tracking is disabled by default.

- One row is emitted per PIR node id that appears on at least one live `And2` node and resolves against the selected IR member.

- `--group-by-opcode` switches the table to one row per PIR opcode (`add`, `shrl`, `param`, etc.) instead of one row per PIR node id.

- The output starts with the selected function name and the total number of live AIG `And2` nodes used as the area denominator.

- Rows are sorted by descending `weighted_aig_nodes`.

- `ir_op` uses the corresponding XLS IR line text with `id=...` and `pos=[...]` metadata omitted for readability, and any literal operands are shown inline as typed hex values (for example `MY_CONST: bits[8]:0xab`).

- `aig_nodes` is the number of live `And2` nodes whose provenance includes that PIR node id, printed as `count (pct%)` where `pct` is that row's share of total live AIG area.

- `weighted_aig_nodes` assigns each live `And2` node weight `1/N` per provenance id when that node carries `N` ids, and prints each row as `count (pct%)` using the same total live AIG area denominator.

- In opcode-grouped mode, each live `And2` contributes at most one raw `aig_nodes` count per opcode it references, while `weighted_aig_nodes` still sums all matching `1/N` provenance shares for that opcode.

- If a live `And2` node has no provenance, or references a PIR node id that is not present in the selected IR member, the missing share is accumulated into a final `unattributed` row.

- Missing PIR node ids are also reported as warnings on stderr.
  Positional arguments:

- `<g8r_input_file>` – input `.g8r` or `.g8rbin` file.

- `<ir_input_file>` – input XLS IR package.

Optional flags:

- `--top <TOP>` – function or block name to use from the IR package. If omitted, the IR package top is used.
- `--group-by-opcode` – aggregate the table by PIR opcode instead of PIR node id.

Example usage:

```shell
xlsynth-driver g8r-area-table my_module.g8r my_module.ir
xlsynth-driver g8r-area-table my_module.g8rbin my_module.ir --top=main
xlsynth-driver g8r-area-table my_module.g8r my_module.ir --group-by-opcode
```

### `g8r-critical-path-table`: Per-PIR-node attribution for level-critical AIG nodes

Reads a combinational `.g8r` or `.g8rbin` design plus an XLS IR package and prints the same attribution table shape as `g8r-area-table`, but only for live AIG `And2` nodes that lie on at least one critical path as measured by AIG levels from primary inputs to primary outputs. Designs with clocks or registers are not accepted by this combinational attribution command.

Generate the input design with `ir2g8r --track-pir-node-ids=true`; provenance tracking is disabled by default.

- One row is emitted per PIR node id that appears on at least one critical-path `And2` node and resolves against the selected IR member.

- `--group-by-opcode` switches the table to one row per PIR opcode (`add`, `shrl`, `param`, etc.) instead of one row per PIR node id.

- The output starts with the selected function name, the total number of live AIG `And2` nodes, the number of unique live AIG `And2` nodes that lie on at least one critical path, and `critical_path_depth_nodes` for one deepest path measured in AIG `And2` nodes.

- Rows are sorted by descending `weighted_aig_nodes`.

- `ir_op` uses the corresponding XLS IR line text with `id=...` and `pos=[...]` metadata omitted for readability, and any literal operands are shown inline as typed hex values (for example `MY_CONST: bits[8]:0xab`).

- `aig_nodes` is the number of critical-path `And2` nodes whose provenance includes that PIR node id, printed as `count (pct%)` where `pct` is that row's share of `critical_path_aig_nodes`.

- `weighted_aig_nodes` assigns each critical-path `And2` node weight `1/N` per provenance id when that node carries `N` ids, and prints each row as `count (pct%)` using the same `critical_path_aig_nodes` denominator.

- In opcode-grouped mode, each critical-path `And2` contributes at most one raw `aig_nodes` count per opcode it references, while `weighted_aig_nodes` still sums all matching `1/N` provenance shares for that opcode.

- If a critical-path `And2` node has no provenance, or references a PIR node id that is not present in the selected IR member, the missing share is accumulated into a final `unattributed` row.

- Missing PIR node ids are also reported as warnings on stderr.
  Positional arguments:

- `<g8r_input_file>` – input `.g8r` or `.g8rbin` file.

- `<ir_input_file>` – input XLS IR package.

Optional flags:

- `--top <TOP>` – function or block name to use from the IR package. If omitted, the IR package top is used.
- `--group-by-opcode` – aggregate the table by PIR opcode instead of PIR node id.

Example usage:

```shell
xlsynth-driver g8r-critical-path-table my_module.g8r my_module.ir
xlsynth-driver g8r-critical-path-table my_module.g8rbin my_module.ir --top=main
xlsynth-driver g8r-critical-path-table my_module.g8r my_module.ir --group-by-opcode
```

### `ir-round-trip`

Parses a package or standalone block and writes it back to stdout. The
[IR output formats](#ir-output-formats) control how to emit the parsed IR.
For packages, parsing recovers generated FFI wrappers before applying the
selected format.

- Positional arguments: `<ir_input_file>`
- Option:
  - `--strip-pos-attrs=<BOOL>` – when `true`, strip `file_number` lines and any `pos=[(fileno,line,col), ...]` attributes from the output.

Example:

```shell
xlsynth-driver ir-round-trip my_pkg.ir --strip-pos-attrs=true > my_pkg.nopos.ir
```

### `ir-annotate-ranges`

Reads an IR *package* and re-emits it to stdout, adding per-node end-of-line comments for the (selected) top function showing:

- `range: [...]` – interval set from libxls range analysis
- `known_bits: 0b...` – known-bits mask/value rendered as binary with `X` for unknown bits

Positional arguments:

- `<ir_input_file>`

Optional flags:

- `--top <TOP>` – function name to treat as top (otherwise uses the package top function).

Example:

```shell
xlsynth-driver ir-annotate-ranges my_pkg.ir --top=main > my_pkg.ra.ir
```

### `version`

Prints the driver version string to **stdout**.

### `dslx2pipeline`: DSLX to pipelined Verilog

Translates a DSLX entry point to a pipelined SystemVerilog module.
The resulting Verilog is printed on **stdout**.
Diagnostic messages and the path to temporary files (when
`--keep_temps=true`) are written to **stderr**.

Additional outputs:

- `--output_unopt_ir <PATH>` – write the unoptimized IR package to a file.
- `--output_opt_ir <PATH>` – write the optimized IR package to a file.

Extern-Verilog policy:

- `--allow_extern_verilog=true|false` – permit codegen IR that still contains
  Verilog FFI declarations (`#[ffi_proto(...)]`), such as IR emitted for DSLX
  `extern_verilog`. The default is `true`; set it to `false` to reject such IR
  before codegen.

### `dslx2ir`: DSLX to IR

Converts DSLX source code to the XLS IR. The IR text is emitted on **stdout**.
DSLX warnings and errors appear on **stderr**.

Optional optimization:

- `--opt=true` – run the IR optimizer before emitting. When set, `--dslx_top` becomes required.
- `--aug-opt=true|false` – use the [augmented optimizer](../xlsynth-pir-opt/docs/aug_opt.md) “opt sandwich” when `--opt=true` (default: `false`).

Additional flags:

- `--convert_tests=<BOOL>` – convert DSLX `#[test]` procs/functions to IR as regular IR functions (default `false`).

### `dslx2sv-types`: DSLX type definitions to SystemVerilog

Generates SystemVerilog type declarations and evaluated constants for the
definitions in a DSLX file. Scalar constants retain their declared width and
signedness. Enum, struct, nested struct, and array constants become typed
`localparam` declarations; struct initializers use named fields, and packed-array
initializers use explicit indices so DSLX element zero remains SystemVerilog
element zero. Each struct field and array element is emitted on its own indented
line. Tuple constants are not supported. The output is written to **stdout**.

For example:

```dslx
struct Sample {
    channel: u32,
    value: u32,
}

const DEFAULT_SAMPLE = Sample { channel: 16, value: 7 };
const SAMPLES = [
    Sample { channel: 16, value: 7 },
    Sample { channel: 4, value: 8 },
];
```

produces:

```systemverilog
typedef struct packed {
    logic [31:0] channel;
    logic [31:0] value;
} sample_t;

localparam sample_t DefaultSample = '{
    channel: 32'h00000010,
    value: 32'h00000007
};
localparam sample_t [1:0] Samples = '{
    0: '{
        channel: 32'h00000010,
        value: 32'h00000007
    },
    1: '{
        channel: 32'h00000004,
        value: 32'h00000008
    }
};
```

With the default `as_declared` struct-field ordering, these packed struct
constants can be connected directly to the corresponding inputs of generated XLS
modules: both representations place the first DSLX field in the high bits and
the last field in the low bits. Array element zero likewise occupies the low
bits. Selecting `reversed` changes the struct ABI and requires matching
compensation when connecting to generated modules.

Required flags:

- `--sv_enum_case_naming_policy <unqualified|enum_qualified>` – controls whether enum members are emitted as unqualified case names (e.g. `Read`) or prefixed with the enum name (e.g. `OpType_Read`).

Optional flags:

- `--sv_struct_field_ordering <as_declared|reversed>` – controls the packed bit layout of generated `typedef struct packed` declarations by emitting members in DSLX declaration order (`as_declared`, the default) or in reverse declaration order (`reversed`).

### `dslx-show`: Show a DSLX symbol definition

Resolves and prints a DSLX symbol definition (enums, structs, type aliases, constants, functions, quickchecks).

- Positional: `SYMBOL` – either unqualified (`Name`) or qualified with a dotted module path plus `::member` (e.g., `foo.bar::Name`, `foo.bar.baz::Name`).
- Optional flags:
  - `--dslx_input_file <FILE>` – required when `SYMBOL` is unqualified; the file’s directory is added to the search path.
  - `--dslx_path <P1;P2;...>` – semicolon-separated list of additional DSLX search directories.
  - `--dslx_stdlib_path <PATH>` – path to the DSLX standard library root.

Note: In DSLX source files, imports use dot-separated module paths (e.g., `import foo.bar.baz;`). On the CLI, qualify symbols as `<dotted.module.path>::<Member>`, e.g., `foo.bar.baz::Name`.

Examples:

```shell
# Show a struct defined in a local file
xlsynth-driver dslx-show \
  --dslx_input_file sample-usage/src/sample_with_struct_def.x \
  Point

# Show an enum defined in another module by qualifying the symbol
xlsynth-driver dslx-show \
  --dslx_path=sample-usage/src \
  sample_with_enum_def::MyEnum

# Modules under nested directories (example)
xlsynth-driver dslx-show \
  --dslx_path=/path/to/dslx/libs \
  foo.bar.baz::Baz
```

The definition is printed to stdout; errors are written to stderr and a non-zero status is returned if the symbol cannot be resolved.

### `dslx-list-fns`: List DSLX functions in structured form

Parses and typechecks a DSLX file, then emits one structured record per function found in the module.

- Required flags:
  - `--dslx_input_file <FILE>` – DSLX source file to inspect.
- Optional flags:
  - `--dslx_path <P1;P2;...>` – semicolon-separated list of additional search directories.
  - `--dslx_stdlib_path <PATH>` – path to the DSLX standard library root.
  - `--format <jsonl|json>` – output format (default: `jsonl`).

Output schema (`jsonl` default; one object per line):

- `module_name`: module name.
- `name`: function identifier.
- `is_public`: whether the function is public.
- `is_parametric`: whether the function is parametric.
- `params`: array of `{name, type}` objects; `type` is `null` when not concretely resolvable.
- `parametric_bindings`: array of `{name, type, default_expr}` objects; empty for non-parametric functions.
- `return_type`: concrete return type string, or `null`.
- `function_type`: formatted type `(<param types>) -> <return type>` for concrete functions, or `null`.

Note: parametric functions may have unresolved (`null`) parameter/return type strings until specialized.
Note: this command only lists ordinary functions and excludes `#[test]` / `#[quickcheck]`-annotated entries.

Examples:

```shell
# JSONL (default): one function record per line
xlsynth-driver dslx-list-fns --dslx_input_file sample-usage/src/sample.x

# JSON array
xlsynth-driver dslx-list-fns --dslx_input_file sample-usage/src/sample.x --format json
```

### `dslx-specialize`: Specialize parametric DSLX functions

Creates a new DSLX module in which every parametric function reachable from a given top function (within the same source file) is specialized for the concrete instantiations observed in the type information. Imported functions are never specialized; invocations targeting them are left untouched.

- Required flags:
  - `--dslx_input_file <FILE>` – DSLX source containing the top.
  - `--dslx_top <NAME>` – entry function used as the root for reachability. Parameterized
    tops can be specialized by providing positional bindings, e.g. `--dslx_top foo<u32:32>`.
    Each value must be a DSLX typed literal (`TYPE:VALUE`), in the same order as the
    function's parametric bindings.
- Optional flags:
  - `--dslx_path <P1;P2;...>` – semicolon-separated list of additional search directories.
  - `--dslx_stdlib_path <PATH>` – override the XLS DSLX standard library root.

The specialized module is printed to **stdout**. Diagnostics (parse/type errors, unsupported module members) are written to **stderr**.

Example:

```shell
xlsynth-driver dslx-specialize \
  --dslx_input_file path/to/parametric.x \
  --dslx_top call
```

The output contains only the reachable functions from `call`, with every parametric callee replaced by specialized clones and unused definitions removed.

### `dslx-g8r-stats`: DSLX GateFn statistics

Converts a DSLX entry point all the way to a gate-level representation and
prints a JSON summary of structural statistics. It performs IR conversion,
optimization, and gatification using either the toolchain or the runtime APIs.

- Gate-lowering flags are shared with `ir2g8r` / `ir2gates` (e.g. `--fold`, `--hash`, `--track-pir-node-ids`, `--fraig`, `--adder-mapping`, and `--enable-rewrite-*`).

### `ir2opt`: optimize IR

Runs the XLS optimizer on an IR file and prints the optimized IR to **stdout**.
Requires `--top <NAME>` to select the entry point.

- Optional flags:
  - `--aug-opt=true|false` – enable the augmented optimizer “opt sandwich” (default: `false`).
  - `--aug-opt-recover-split-adders=true|false` – control split-adder recovery
    within aug-opt (default: `true`); useful for comparing mappings in the same build.

With `--aug-opt=true`, `xlsynth-pir-opt` applies local PIR rewrites before and
between XLS optimization passes. The driver supplies g8r gate cost estimates.
See the [optimizer guide](../xlsynth-pir-opt/docs/aug_opt.md) for the rewrites
and the [crate README](../xlsynth-pir-opt/README.md#augmented-optimization)
for direct library use.

### `ir-inline`: inline into the selected top function

Runs a small explicit XLS pass pipeline to flatten calls into the selected top
function and prints the rewritten IR to **stdout**.

- Currently requires `--toolchain` so the driver can invoke the external
  `opt_main`.
- Optional flags:
  - `--top <NAME>` – select the entry point explicitly; defaults to the package
    `top` function when present, or the only function when the package defines
    exactly one function, and is otherwise required.
  - `--unroll=true|false` – also run loop unrolling so `counted_for` nodes are
    flattened into the top (default: `true`).

With `--unroll=true`, the pass expands `map`, inlines `invoke`, and unrolls
`counted_for`. With `--unroll=false`, it still expands maps and inlines
invocations. Counted loop bodies remain as separate reachable functions in
the emitted package.

Example:

```shell
xlsynth-driver --toolchain ~/xlsynth-toolchain.toml ir-inline \
  my_design.ir \
  --top main \
  --unroll=true
```

### `ir2pipeline`: IR to pipelined Verilog

Produces a pipelined SystemVerilog design from an IR file. The generated code
is printed to **stdout**. When `--keep_temps=true` the location of temporary
files is reported on **stderr**.

Optional optimization:

- `--opt=true` – optimize the IR before scheduling/codegen.
- `--aug-opt=true|false` – use the [augmented optimizer](../xlsynth-pir-opt/docs/aug_opt.md) “opt sandwich” when `--opt=true` (default: `false`).

Extern-Verilog policy:

- `--allow_extern_verilog=true|false` – permit codegen IR that still contains
  Verilog FFI declarations (`#[ffi_proto(...)]`), such as IR emitted for DSLX
  `extern_verilog`. The default is `true`; set it to `false` to reject such IR
  before codegen.

### `ir2combo`: IR to *combinational* SystemVerilog

Similar to `ir2pipeline` but requests the *combinational* backend in `codegen_main`.
Generates a single‐cycle (no pipeline registers) SystemVerilog module on **stdout**.
All the usual code-gen flags (e.g., `--use_system_verilog`, `--add_invariant_assertions`,
`--flop_inputs`, `--flop_outputs`, etc.) are supported.

Optional optimization:

- `--opt=true` – optimize the IR before code generation.
- `--aug-opt=true|false` – use the [augmented optimizer](../xlsynth-pir-opt/docs/aug_opt.md) “opt sandwich” when `--opt=true` (default: `false`).

Extern-Verilog policy:

- `--allow_extern_verilog=true|false` – permit codegen IR that still contains
  Verilog FFI declarations (`#[ffi_proto(...)]`), such as IR emitted for DSLX
  `extern_verilog`. The default is `true`; set it to `false` to reject such IR
  before codegen.

Example:

```shell
xlsynth-driver --toolchain=$HOME/xlsynth-toolchain.toml \
  ir2combo my_design.opt.ir \
  --top my_main \
  --delay_model=unit \
  --use_system_verilog=true > my_design.sv
```

### `ir-fn-to-block`: IR function to Block IR (toolchain-only)

Emits the Block IR for a single IR function using the external toolchain.

_Implementation note:_ This is a thin wrapper over `codegen_main` with `--generator=combinational`, `--delay_model=unit`, and `--output_block_ir` directed to a temporary file that is then printed to **stdout**.

- Requires a `--toolchain` whose TOML points to a valid `tool_path` containing `codegen_main`.
- Positional arguments and flags:
  - `<ir_input_file>` – path to the package IR file.
  - `--top <NAME>` – name of the IR function to emit as a block.

Example:

```shell
xlsynth-driver --toolchain=$HOME/xlsynth-toolchain.toml \
  ir-fn-to-block my_pkg.ir --top my_main > my_main.block.ir
```

### `ir-fn-to-dslx`: IR function to DSLX function text

Converts a selected IR function in a package into DSLX function text and writes it to **stdout**.

- Positional arguments and flags:
  - `<ir_input_file>` – path to the package IR file.
  - `--top <NAME>` – IR function name to translate.
  - `--verify-roundtrip=<BOOL>` – when `true`, compiles emitted DSLX back to IR and proves equivalence against the input function (default: `false`).

Example:

```shell
xlsynth-driver ir-fn-to-dslx my_pkg.ir --top my_main > my_main.x
```

Roundtrip check:

```shell
xlsynth-driver ir-fn-to-dslx my_pkg.ir --top my_main --verify-roundtrip=true > my_main.x
```

### `ir2delayinfo`

Runs the `delay_info_main` tool for a given IR entry point and delay model.
The produced delay-information proto text is written to **stdout**; any tool
diagnostics appear on **stderr**.

### `ir-ged`

Computes the Graph-Edit-Distance between two IR functions. Without further
flags a summary line like `Distance: N` is printed on **stdout**. With
`--json=true` the result is emitted as JSON.

### `ir-fn-node-count`

Prints the node count for a single IR function (including parameter nodes, excluding the reserved Nil node).

- Positional arguments: `<ir_input_file>`
- Optional:
  - `--top <NAME>` – function name to count (overrides the package top).

Example:

```shell
xlsynth-driver ir-fn-node-count my_pkg.ir --top main
```

### `ir-fn-node-count-corpus`

Recursively scans a corpus directory for `.ir` files, computes node count per file in parallel using `num_cpus::get()` worker threads, and streams one line per file as:

`<path>: <node_count>`

- Positional arguments: `<corpus_dir>`
- Optional:
  - `--top <NAME>` – function name to count in each package (overrides each package top).
  - `--ignore-parse-errors=<BOOL>` – skip unreadable/unparseable files or files where `--top` cannot be selected (default: `true`).
  - `--max-files <N>` – optional cap after deterministic path sorting (`0` means no cap).

Example:

```shell
xlsynth-driver ir-fn-node-count-corpus ./ir_corpus --top main
```

### `ir-fn-structural-hash`

Prints a rename-insensitive structural hash for a single IR function.

- Positional arguments: `<ir_input_file>`
- Optional:
  - `--top <NAME>` – function name to hash (overrides the package top).
  - `--json=<BOOL>` – when true, emits `{"structural_hash":"<hex>"}` (default: false).

Example:

```shell
xlsynth-driver ir-fn-structural-hash my_pkg.ir --top main
```

### `ir-fn-to-json`

Emits a JSON object for a selected IR function. The output includes package/name metadata, canonical PIR text, and a `nodes` array where each node is a structured record (index/id/op/type/operands/etc.).

- Positional arguments: `<ir_input_file>`
- Optional:
  - `--top <NAME>` – function name to emit (overrides the package top).

Example:

```shell
xlsynth-driver ir-fn-to-json my_pkg.ir --top main
```

### `xls-ir-fn-to-z3-smtlib`

Emits Z3 SMT-LIB text for a selected XLS IR function.

- Positional arguments: `<ir_input_file>`
- Required:
  - `--top <NAME>` – function name to convert.

Example:

```shell
xlsynth-driver xls-ir-fn-to-z3-smtlib my_pkg.ir --top main
```

### `ir-fn-cone-extract`

Extracts the backward cone feeding a selected sink node down to primary inputs (function parameters) and emits the extracted package IR on **stdout**.

- Positional arguments:
  - `<ir_input_file>` – path to the package IR file.
  - `<sink>` – sink node selector:
    - node name (e.g. `my_node`)
    - numeric `id=` / `text_id` (e.g. `123`)
    - or `op.id` shorthand (e.g. `and.123`)
- Optional:
  - `--top <NAME>` – function name to treat as top (overrides the package top).
  - `--emit_pos_data=<BOOL>` – retain `pos=...` metadata and the package file table in the extracted IR (defaults to false).

Examples:

```shell
xlsynth-driver ir-fn-cone-extract my_pkg.ir 123 --top main > cone.ir
xlsynth-driver ir-fn-cone-extract my_pkg.ir my_node --top main > cone.ir
```

### `ir-fn-mffcs`

Extracts ranked MFFCs (maximal fanout-free cones) from a selected IR function and writes each selected cone as a standalone package to an output directory.

- MFFCs are enumerated for eligible roots first, then ranked by a "meat" score:
  - `internal_non_literal_count^2 / (frontier_non_literal_count + 1)`
- This favors large internal logic with smaller frontiers.
- Literals are embedded into extracted cones and do not count toward frontier-size thresholding.
- Output files are named by SHA-256 of emitted package text: `${sha256}.ir`.

Required:

- Positional: `<ir_input_file>`
- `--output_dir <DIR>`

Optional:

- `--top <NAME>`: select the IR function to analyze (defaults to package `top` or first function).
- `--max_mffcs <N>`: cap emitted MFFCs after ranking (default `200`; `0` means no cap).
- `--min_internal_non_literal <N>`: drop candidates with fewer internal non-literal nodes (default `4`).
- `--max_frontier_non_literal <N>`: optional frontier cap (default `0`, meaning no cap).
- `--emit_pos_data=<BOOL>`: retain `pos=...` metadata and `file_number` table in emitted cones (default `false`).
- `--manifest_jsonl <PATH>`: write JSONL manifest here (default `<output_dir>/manifest.jsonl`).

Example:

```shell
xlsynth-driver ir-fn-mffcs my_design.opt.ir \
  --top main \
  --output_dir ./mffcs_out \
  --max_mffcs 150 \
  --min_internal_non_literal 8 \
  --max_frontier_non_literal 24 \
  --emit_pos_data=false
```

### `ir-fn-rm-asserts`

Removes every `assert` operation from one selected IR function, bypasses each
assert token result to its incoming token, then runs full function DCE. Other
side-effecting operations such as `trace` and `cover` are left unchanged.

- Positional arguments: `<ir_input_file>`
- Optional:
  - `--top <NAME>` - function name to rewrite.
    - Without `--top`, the package top function is used when present.
    - If the package has no top and exactly one function, that function is used.
    - If the package top is a block, or the package has multiple functions and no
      top function, pass `--top` explicitly.

Output is the full rewritten package IR on **stdout**. The package's existing
top marker is preserved even when rewriting a non-top helper function.

Example:

```shell
xlsynth-driver ir-fn-rm-asserts my_pkg.ir --top main > my_pkg.noassert.ir
```

### `ir-query`

Matches a query expression against the top function of an IR package and prints each matching node on **stdout**.

- Positional arguments: `<ir_input_file> <query>`
- Optional:
  - `--top <NAME>` – function name to treat as top (overrides the package top).
  - `--check_query=true` – validate the query and exit without reading/parsing IR (useful for preflight before corpus scans).
  - `--show-file=true` – prefix each match with the input file path as `<path>: <match>`.
  - `--show-ret=false` – disable prefixing matches that are return values with `ret` (defaults to `true`).

Query expression basics:

- `$anycmp(...)` matches any comparison op (e.g., `eq`, `ugt`, `slt`).
- `$anymul(...)` matches any multiply op (e.g., `umul`, `smul`, `umulp`, `smulp`).
- `$users(pattern)` matches any node that consumes a node matching `pattern`.
- Concrete operator matchers like `add(...)`, `sub(...)`, `and(...)`, etc. match nodes with that exact IR operator name.
- Add `[comm]` to selected exact-binary operator matchers to match either operand order, e.g. `add[comm](x, literal(0))`. Supported operators are `add`, `eq`, `ne`, `umul`, `smul`, `umulp`, `smulp`, and exact two-operand `and`, `or`, `xor`, `nand`, `nor`.
- `...` is a variadic wildcard usable inside operator argument lists for n-ary ops:
  - `nor(..., a, ...)` means `a` appears in *some* operand position.
  - `nor(a, ...)` means `a` is the *first* operand.
  - `nor(..., a)` means `a` is the *last* operand.
- Placeholders like `x` and `y` match any node (repeated placeholders must bind the same node).
- Placeholders can be constrained by type using `name: <type>` (e.g., `b: bits[1]`, `t: token`, `p: (bits[8], bits[1])`).
  - When used in `$width(name: <type>)`, the type acts as an assertion about the already-bound placeholder `name`.
- The special placeholder `_` matches any node but does not create a binding (wildcard).
- User-count constraints can be added as `[Nu]` (e.g., `[1u]` means exactly one user in the function).
- `$anycmp` and `$anymul` are binary operators, so they always take two arguments. Use `_` for a wildcard position.
- `literal(L)` matches a `literal` node and binds `L` to the literal **value** (reusing `L` requires the same literal value, even if it is a different literal node).
- `literal[pow2](L)` additionally constrains the literal to be a strict power-of-two bits value (exactly one bit set; `0` does not match).
- `$all_ones()` matches a `literal` node whose value is all ones for its bit-width.
- `$mask_low(N)` matches a `literal` node whose low `N` bits are ones and upper bits are zeros.
  - `N` is a numeric expression (e.g., `4`, `$width(x)`, `$width(x)-1`).
- `msb(x)` is shorthand for matching a `bit_slice` of the highest bit (width 1) of `x`.
- Named arguments are supported where the IR operator accepts them (e.g., `sel(selector=..., cases=[...], default=...)`).
  - Named-arg values use the same expression syntax as positional args, so numeric literals like `selector=1` and `default=0` match literal nodes.
  - Select-like `default` arguments support Rust-like option matching: `default=_` matches either present or absent defaults, `default=None` matches only absent defaults, and `default=Some(d)` matches and binds a present default. For compatibility, `default=d` is equivalent to `default=Some(d)`.
  - String literals are supported in named args (e.g., `name="foo"`).
  - `name="foo"` is a universal named-arg matcher that checks the node's name.
  - `lsb_prio` accepts only `true`, `false`, or `_` and is rejected otherwise.
  - Numeric attributes such as `start`, `width`, `new_bit_count`, and `index` can be captured with `$num(name)` for reuse by rewrite rules; use `_` when the value should match but remain unbound.

Example:

```shell
xlsynth-driver ir-query my_pkg.ir '$anycmp($anymul[1u](x, y), _)'
```

Preflight a query once before running a large scan (avoids repeating parse errors per file when using `xargs`):

```shell
xlsynth-driver ir-query ignored.ir '$anycmp(x, _)' --check_query=true
```

Example: match subtraction of an addition with a repeated constant:

```shell
xlsynth-driver ir-query my_pkg.ir 'sub(add(x, literal(L)), literal(L))'
```

Example: rewrite additions by zero regardless of operand order:

```shell
xlsynth-driver ir-rewrite my_pkg.ir 'add[comm](x, literal(0))' 'x'
```

Example: find comparisons against a power-of-two constant:

```shell
xlsynth-driver ir-query my_pkg.ir '$anycmp(x, literal[pow2](L))'
```

Example: find comparisons against an all-ones constant:

```shell
xlsynth-driver ir-query my_pkg.ir 'eq(x, $all_ones())'
```

Example: match comparisons against a low-bits mask:

```shell
xlsynth-driver ir-query my_pkg.ir 'eq(x, $mask_low($width(x)-1))'
```

Example: match the MSB of a negated value:

```shell
xlsynth-driver ir-query my_pkg.ir 'msb(neg(x))'
```

Example: find all consumers of `encode(one_hot(x))`:

```shell
xlsynth-driver ir-query my_pkg.ir '$users(encode(one_hot(x)))'
```

Example: match only select nodes with no default arm:

```shell
xlsynth-driver ir-query my_pkg.ir 'sel(selector=s, cases=[a, b], default=None)'
```

### `ir-rewrite`

Rewrites all nodes matching a query expression in a selected function using a single snapshot-based pass, then prints the resulting package IR on **stdout**.

- Positional arguments: `<ir_input_file> <match> <replacement>`
- Optional:
  - `--top <NAME>` – function name to rewrite (overrides the package top for target selection).
  - `--target <NODE_ID[:OPERAND]>` – rewrite exactly one target instead of all matches. `NODE_ID` is a numeric PIR `id=` / `text_id`; optional `OPERAND` is a zero-based operand slot using the same ordering as the IR operand list.
  - `--must-match` – exit with an error if the match expression finds no rewrite target.

Rewrite expression basics:

- The match side uses the full `ir-query` pattern language documented above.
- The replacement side uses rewrite-template syntax:
  - bound placeholders like `x` or `L`
  - operator calls like `and(x, y)` or `sel(selector=p, cases=[x, x])`
  - named arguments where the rewritten operator accepts them
  - rewrite helpers like `$const(value=1, width=$width(x))`
  - captured numeric attributes via `$num(name)`, including arithmetic such as `start=$num(s1)+$num(s2)`
- Replacement expressions do not accept query-only constructs like `_`, `...`, or `$users(...)`.
- If no match is found, the input package is emitted unchanged.
  - Use `--must-match` to make a no-match run fail instead.
- With `--target`, the selected node or operand must match the pattern; target mismatch is an error.

Example: collapse all duplicated `sel` nodes into the selected value:

```shell
xlsynth-driver ir-rewrite my_pkg.ir 'sel(selector=p, cases=[x, x])' 'x'
```

Example: rewrite exactly node `id=42`:

```shell
xlsynth-driver ir-rewrite my_pkg.ir 'sel(selector=p, cases=[x, x])' 'x' --target 42
```

Example: rewrite only operand slot 1 of node `id=42`:

```shell
xlsynth-driver ir-rewrite my_pkg.ir 'literal(0)' '$const(value=1, width=8)' --target 42:1
```

Example: fold nested static slices while preserving the captured numeric attrs:

```shell
xlsynth-driver ir-rewrite my_pkg.ir \
  'bit_slice(bit_slice(x, start=$num(s1), width=$num(w1)), start=$num(s2), width=$num(w2))' \
  'bit_slice(x, start=$num(s1)+$num(s2), width=$num(w2))'
```

### `ir-query-corpus`

Runs `ir-query` over every `.ir` file under a corpus directory (recursive) and prints matches as:
`<path>: <match>`.

- Positional arguments: `<corpus_dir> <query>`
- Optional:
  - `--top <NAME>` – function name to treat as top (overrides the package top).
  - `--show-ret=false` – disable prefixing matches that are return values with `ret` (defaults to `true`).
  - `--prefilter=true|false` – enable a fast textual prefilter based on explicit operator names in the query (defaults to `true`).
  - `--ignore-parse-errors=true|false` – skip files that fail PIR parse/validate instead of exiting (defaults to `true`).
  - `--max-files <N>` – stop after scanning N files (default: unlimited).
  - `--max-matches <N>` – stop after emitting N matches (default: unlimited).

Example:

```shell
xlsynth-driver ir-query-corpus /tmpfs/my_design_k3_cones 'and(a, nor(a, _))' --max-matches 20
```

### `ir-op-histo`

Computes an operation histogram for one package-form IR file and prints a
single histogram line.

- Positional arguments: `<ir_file>`
- Optional:
  - `--top <NAME>` – function name to treat as top (overrides the package top).
  - `--include-types=true|false` – include operand/result types in histogram keys (defaults to `true`).

Output format:

- `{op_or_signature: count, ...}`

When `--include-types=true`, keys are operation signatures, e.g.
`and(bits[1], bits[1]) -> bits[1]`.

Notes:

- Histogram keys are printed in sorted order.
- Histograms exclude bookkeeping-only nodes (`nil` and `param`), matching
  `ir-op-histo-corpus`.

Example:

```shell
xlsynth-driver ir-op-histo ./input.ir --top main
```

### `ir-op-histo-corpus`

Scans every `.ir` file under a corpus directory (recursive), prints a per-file
operation histogram as each file is processed, then prints a cumulative
`total` histogram at the end.

- Positional arguments: `<corpus_dir>`
- Optional:
  - `--top <NAME>` – function name to treat as top (overrides the package top).
  - `--ignore-parse-errors=true|false` – skip files that fail PIR parse/validate instead of exiting (defaults to `true`).
  - `--include-types=true|false` – include operand/result types in histogram keys (defaults to `true`).
  - `--max-files <N>` – stop after scanning N files (default: unlimited).

Output format:

- Per file: `<path>: {op_a: count, op_b: count, ...}`
- Final line: `total: {op_a: count, op_b: count, ...}`

When `--include-types=true`, keys are operation signatures, e.g.
`and(bits[1], bits[1]) -> bits[1]`.

Notes:

- Histograms are deterministic: files are visited in sorted path order and
  operator keys are printed in sorted order.
- Histograms exclude bookkeeping-only nodes (`nil` and `param`).

Example:

```shell
xlsynth-driver ir-op-histo-corpus ./corpus --max-files 100
```

### `ir-structural-similarity`

Computes a structural similarity summary between two IR functions by hashing node structure per depth and comparing multisets.

- Positional arguments: `<lhs.ir> <rhs.ir>`
- Entry-point selection (optional): `--lhs_ir_top <NAME>` and `--rhs_ir_top <NAME>`; if omitted, the package `top` or first function is used on each side.
- Output:
  - Always prints the return-node depth for each side, then one line per discrepant depth with the total discrepancy count, followed by concise opcode summaries on separate lines for LHS and RHS.
  - With `--show_discrepancies=true`, also prints detailed signature lines for items present only on one side.
  - Copies the original inputs to an output directory for convenience:
    - `lhs_orig.ir` and `rhs_orig.ir`.
    - Control the directory with `--output-dir=<DIR>`. If omitted, a temporary directory is created and its path is printed.

Example:

```shell
xlsynth-driver ir-structural-similarity lhs.opt.ir rhs.opt.ir
```

Sample output (truncated):

```text
LHS return depth: 53
RHS return depth: 53
depth 12: 2
  lhs: {}
  rhs: {nor: 1, or: 1}
depth 13: 5
  lhs: {and: 1, or: 1}
  rhs: {and: 1, or: 2}
```

Verbose details:

```shell
xlsynth-driver ir-structural-similarity lhs.opt.ir rhs.opt.ir --show_discrepancies=true
```

Notes:

- Structural hashing ignores position metadata, assertion/trace strings, and parameter text ids (params are keyed by ordinal position in the signature). It includes node kinds, types, selected attributes (e.g., widths), and child structure.
- Opcode summaries group discrepancies by operator per depth to make eyeballing easier; detailed signatures include operand/attribute types for precise diagnosis.
- `--solver <bitwuzla|toolchain|boolector|z3-binary|bitwuzla-binary|boolector-binary>` selects the backend used for the emitted equivalence checks. The default is `bitwuzla`.

### `ir-localized-eco`

Computes a localized ECO between two combinational blocks or two IR functions.
The command expands `invoke`, `map` and `counted_for` on each side before
comparing graphs, so edits inside same-named helpers affect the patch. The
patched block stands alone. For function inputs, the patched package contains
only the selected entry function. Expansion is limited to 16,777,216 additional
IR nodes per side.

- Positional arguments: `<old.ir> <new.ir>`
- Entry-point selection (optional): `--old_ir_top <NAME>` and `--new_ir_top <NAME>`; if omitted, the package `top` or first function is used on each side.
- Output controls:
  - `--json_out <PATH>` – write the JSON edit list to this file; if omitted, a temp file is created and its path printed.
  - `--output_dir <DIR>` – write outputs (JSON, patched old .ir) to this directory; if omitted, a temp dir is created and printed.
- Sanity checks:
  - `--sanity-samples <N>` – if > 0, run N randomized interpreter samples (in addition to all-zeros and all-ones) to sanity-check that patched(old) ≡ new.
  - `--sanity-seed <SEED>` – seed for randomized interpreter samples.
  - `--compute-text-diff=<BOOL>` – compute IR/RTL text diffs (expensive). Defaults to `false`.
  - `--solver <bitwuzla|toolchain|boolector|z3-binary|bitwuzla-binary|boolector-binary>` – backend for the final equivalence proof. Defaults to `bitwuzla`.

Example:

```shell
xlsynth-driver ir-localized-eco old.opt.ir new.opt.ir \
  --old_ir_top=main --new_ir_top=main \
  --output_dir=eco_out --sanity-samples=10 --sanity-seed=0
```

### `dslx2pipeline-eco`

Produces a patched Verilog file which has minimal changes against a baseline. Accepts same arguments as `dslx2pipeline` as well as an input file `--baseline_unopt_ir` which contains the unoptimized baseline XLS IR before the source change was applied. The resulting Verilog is printed on **stdout**.

Additional outputs:

- `--edits_debug_out <PATH>` – write the debug string (`{:#?}`) of the IrEdits to a file (optional).
- `--output_baseline_verilog_path <PATH>` – if set, also write the baseline (pre‑ECO) Verilog/SystemVerilog to `PATH`.

### `ir2gates`: IR to GateFn statistics

Maps an IR function to a gate-level representation and prints a structural
statistics report. By default the report is human-readable text. With
`--quiet=true` the summary is emitted as JSON instead. The optional
`--output_json=<PATH>` flag writes the same JSON summary to a file regardless of
the quiet setting.

Supported flags include the common gate-optimization controls:

- `--top <TOP>` – override the top-level entry point (required if the IR package has no `top fn`).
- `--fold` – fold the gate representation (default `true`).
- `--hash` – hash-cons the gate representation (default `true`).
- `--track-pir-node-ids=<BOOL>` – record and propagate originating PIR node IDs for provenance and per-IR-node reports. Default `false`.
- `--enable-rewrite-carry-out=<BOOL>` – when `true`, enable a carry-out idiom rewrite during `prep_for_gatify` (introduces `ext_carry_out`). Default `true`.
- `--enable-rewrite-prio-encode=<BOOL>` – when `true`, enable prio-encode and CLZ idiom rewrites during `prep_for_gatify` (introduces `ext_prio_encode` / `ext_clz`). Default `true`.
- `--enable-rewrite-nary-add=<BOOL>` – when `true`, rewrite width-preserving add/sub trees and explicit gated increment/decrement helper networks into `ext_nary_add`, then greedily absorb/merge nested terms to a fixed point during `prep_for_gatify`. Default `true`.
- `--enable-rewrite-mask-low=<BOOL>` – when `true`, rewrite dynamic low-mask idioms into `ext_mask_low` during `prep_for_gatify`. Default `true`.
- `--enable-rewrite-normalize-left=<BOOL>` – when `true`, rewrite left-normalization idioms into `ext_normalize_left` during `prep_for_gatify`. Default `true`.
- `--unsafe-gatify-gate-operation=<BOOL>` – when `true`, lower XLS `gate` operations by masking the flattened value with the `bits[1]` predicate. Default `false`.
- `--enable-formal-array-alias-analysis=<BOOL>` – use Bitwuzla to conservatively simplify reads through `array_update` chains before `prep_for_gatify`. Default `true`. Builds without Bitwuzla must pass `false`. Solver checks are currently unbounded.
- `--reassociation=<BOOL>` – when `true`, rebalance single-fanout AND supergates after FRAIG and again after cut-db rewrite. Default `true`.
- `--cut-db-rewrite=<BOOL>` – when `true`, run the cut-db rewrite stages after FRAIG and reassociation. Default `true`; when `false`, the cut-db mode and large-cone settings have no effect.
- `--cut-db-enable-large-cone-rewrite=<BOOL>` – when `true`, run the large-cone cut-db rewrite phases after the 4-input cut-db phases. Default `true`.
- `--cut-db-enable-large-cone-bottom-up-rewrite=<BOOL>` – run bottom-up area recovery after the top-down large-cone rewriter. Defaults to `true` when large-cone rewriting is enabled. Set to `false` to run only the top-down large-cone phases.
- `--cut-db-rewrite-mode=<delay|balanced|area>` – choose the cut-db optimization policy. `delay` runs delay-focused phases before area recovery and allows the delay phases to expand area; area phases preserve delay. `balanced` skips delay phases and preserves delay during area recovery. `area` skips delay phases and allows area recovery to increase delay. Default `delay`.
- `--prepared-ir-out=<PATH>` – write the residual PIR (after `prep_for_gatify`) to `PATH`.
- `--adder-mapping=<ripple-carry|brent-kung|kogge-stone>` – choose the adder
  topology.
- `--mul-adder-mapping=<ripple-carry|brent-kung|kogge-stone>` – optional override
  for the adder topology used inside multipliers. If not set, inherits
  `--adder-mapping`.
- `--fraig` – run fraig optimization (default `true`).
- `--emit-independent-op-stats` – if `true`, also compute an independent-op cost
  model by gatifying each IR node in isolation (direct operands treated as
  inputs) and emitting `independent_op_stats` in the JSON output (and a
  corresponding text section when not quiet). This can be expensive on large IRs.
  The independent-op model skips IR node kinds that are typically zero-cost
  reshapes: `Param`, `Literal`, `Nil`, `Unop(Not)`, `Unop(Identity)`, `Tuple`,
  `TupleIndex`, `Array`, `Concat`, `Invoke`, `Cover`, `CountedFor`, `BitSlice`,
  `ZeroExt`, and `SignExt`.
- `--max-fraig-sim-samples=<N>` – maximum number of random simulation samples
  used for FRAIG candidate discovery. The uncapped count is scaled from the
  live node count and rounded to a SIMD batch boundary; default `8192`.
- `--gate-formal-backend=<cadical|z3|ir>` – formal backend for
  gate-level proof steps (default `cadical`). FRAIG requires `cadical` and
  returns an error when another backend is selected.
- `--cadical-terminate-limit=<N>` – deterministic CaDiCaL internal
  termination-check budget for each FRAIG proof. Exhausted candidates are left
  unproven and synthesis continues. Default `1000`; use `0` for unlimited
  solving. Ignored when another formal backend is selected.
- `--toggle-sample-count=<N>` – if non-zero, generate `N` random samples and
  report toggle statistics.
- `--toggle-seed=<SEED>` – seed for toggle sampling (default `0`).
- `--compute-graph-logical-effort` – compute graph logical effort statistics.
- `--graph-logical-effort-beta1=<BETA1>` / `--graph-logical-effort-beta2=<BETA2>`
  – parameters for graph logical effort analysis.

### `aig-stats`: AIGER structural + logical-effort statistics

Reads an AIGER file (`.aag` or `.aig`) and reports:

- `and_nodes`
- `depth`
- `fanout_histogram`
- logical effort deepest-path min delay (FO4 units)
- optional graph logical effort worst-case delay (FO4 units)

Flags:

- positional: `<AIG_INPUT_FILE>`
- `--compute-graph-logical-effort=<BOOL>` (default `true`)
- `--graph-logical-effort-beta1=<BETA1>` / `--graph-logical-effort-beta2=<BETA2>`
- `--quiet=<BOOL>` – emit JSON to stdout
- `--output_json=<PATH>` – write JSON summary to file

Example:

```shell
xlsynth-driver aig-stats /tmp/design.aag \
  --compute-graph-logical-effort=true \
  --graph-logical-effort-beta1=1.0 \
  --graph-logical-effort-beta2=0.0
```

### `ir-fn-eval`

Interprets an IR function with a tuple of typed argument values and prints the
result. Example:

```shell
xlsynth-driver ir-fn-eval my_mod.ir add '(bits[32]:1, bits[32]:2)'
```

### `ir-block-eval`

Evaluates a block from an IR package with the PIR interpreter. Each input
record represents one cycle. It supplies the external input ports in block
header order, including any reset or load-enable inputs. Omit the clock port.
Each output line shows the values observed **before** that cycle's register
updates. A single output is printed directly, multiple outputs form a tuple in
port order, and a block with no outputs prints `()`.

- `<BLOCK_IR>` — package-form IR file.
- `--top <BLOCK>` — choose the block. Defaults to the declared block top, or
  to the only block if the package has no block top.
- Provide exactly one input source: a positional `<ARG_TUPLE>` for one cycle,
  or `--input-irvals <PATH>` for a file of positional tuples or named port
  records. Named records must supply every input exactly once. Values retain
  their IR types, including tuples and arrays.
- For a block with registers, select exactly one startup policy:
  - `--initial-state-all-zeros` — start every register at its type's zero.
  - `--initial-state-random-seed <U64>` — select reproducible register values.
  - `--initial-state-file <PATH>` — use one positional register tuple in
    register declaration order (top first, then child instances in preorder)
    or one named record containing every register. Child register names
    include the instance path, for example `stage.r`. In a path segment a
    literal `$` is escaped as `$$` and a literal `.` as `$d`.
- `--final-state-irvals <PATH>` — save the registers **after** the last
  cycle as a named record for a later `--initial-state-file` run.
  Omit all register state flags for combinational blocks.

Trace messages and runtime failures go to stderr with the one-based cycle
number. The evaluator supports synchronous register resets and child block
instances. Asynchronous resets and external instances produce an error.
The block interface supplies the element type for empty arrays written as
`[]` in input tuples and register checkpoints.

A declared register reset value takes effect when the reset input is driven
active during a cycle. For a register `r` with reset value 7 whose Q drives the
output, a first reset cycle starting from zero prints the old value 0. The
register then holds 7 for the next cycle.

```shell
xlsynth-driver ir-block-eval design.ir '(bits[1]:1, bits[8]:0)' \
  --top pipeline --initial-state-all-zeros --final-state-irvals regs.irvals
xlsynth-driver ir-block-eval design.ir --top pipeline \
  --input-irvals samples.irvals --initial-state-file regs.irvals
```

### `g8r-eval`

Evaluates a native combinational or sequential G8R design (`.g8r` or
`.g8rbin`) for one or more cycles. One typed IR result is printed per cycle.
Each input record supplies only the externally visible inputs; register Q
values are supplied by the selected initial state and prior cycles. The G8R
clock is metadata and is not an input record field. Both explicit-control and
legalized designs can be evaluated; explicit synchronous reset overrides enable,
and a disabled enable holds state.

- Required:
  - `<G8R_FILE>`
  - Exactly one input source:
    - `<ARG_TUPLE>` – positional external inputs for one cycle.
    - `--input-irvals <IRVALS_PATH>` – one positional tuple or named external
      input set per cycle. Named entries must exactly match the external G8R
      input names.
  - For a design containing registers, exactly one initial-state option:
    - `--initial-state-all-zeros`
    - `--initial-state-file <IRVALS_PATH>` – exactly one positional tuple in
      G8R register order or named record matching the G8R register names.
- Optional:
  - `--final-state-irvals <PATH>` – write the final register state as one named
    record that can subsequently be passed to `--initial-state-file`.
  - `--toggle-output-json <PATH>` – with `--input-irvals`, write separate
    combinational-logic, external-interface, register-D, clock, and clocked
    register-Q toggle counts, plus output-reachable per-node activity. A
    clocked design may use one cycle; a clockless combinational design still
    needs two samples. This physical accounting requires a legalized design.

One input record represents one active clock cycle. External outputs are
observed from the current state, then register D values are committed for the
next cycle. Toggle accounting compares settled pre-edge and post-edge values:
there are `N` active-edge settles and `N - 1` next-input settles for a clocked
trace. Register-input toggles count effective D changes across those settled
phases; register-output toggles count actual Q changes across all simulated
clock edges. Clocked reports assume two clock transitions per cycle.
Initialization itself is not a toggle from an unknown prior state.

```shell
xlsynth-driver g8r-eval pipeline.g8r \
  --input-irvals inputs.irvals \
  --initial-state-all-zeros \
  --final-state-irvals final-state.irvals \
  --toggle-output-json toggles.json
```

### `aig-eval`

Evaluates an AIGER file (`.aag` or `.aig`) with one typed IR argument tuple or
an ordered `.irvals` stimulus file and prints one IR typed result per input
sample.

- Required:
  - `<AIG_FILE>`
  - Exactly one of:
    - `<ARG_TUPLE>` – typed tuple, e.g. `(bits[8]:7, bits[8]:13)`.
    - `--input-irvals <IRVALS_PATH>` – `.irvals` file containing one positional
      tuple or named argument set per line. Named entries must exactly match the
      effective AIG input names. With `--fn-type`, those names are `arg0`,
      `arg1`, and so on.
- Optional:
  - `--fn-type <FN_TYPE>` – explicit function type used to impose structured
    params / return values on the raw AIGER bitstream, e.g.
    `(bits[8], bits[8]) -> bits[8]`.
  - `--toggle-output-json <PATH>` – with `--input-irvals`, write ordered
    stimulus toggle activity JSON including aggregate toggle counts plus
    output-reachable per-node toggle counts and rates.

Examples:

```shell
# Evaluate with native AIG input/output packing.
xlsynth-driver aig-eval add.aag '(bits[8]:7, bits[8]:13)'

# Evaluate with an explicit function type (useful when AIGER flattened a
# structured interface to 1-bit ports / outputs).
xlsynth-driver aig-eval add.aag '(bits[8]:7, bits[8]:13)'   --fn-type '(bits[8], bits[8]) -> bits[8]'

# Evaluate ordered stimulus and write toggle activity.
xlsynth-driver aig-eval add.aag \
  --input-irvals add.irvals \
  --toggle-output-json add.toggles.json
```

### `ir-fn-autocov`

Runs coverage-guided corpus growth for an IR function and appends interesting
inputs to a newline-delimited `.irvals` file. Existing corpora may use positional
tuples or named records whose names exactly match the IR function parameters.
New samples preserve an existing corpus's form; new and empty files use
positional tuples.

- Required:
  - `<ir_input_file>` – input IR package path.
  - `--corpus-file <CORPUS_FILE>` – output corpus path (created if needed; appended to if it exists).
- Optional:
  - `--top <NAME>` – function to analyze (defaults to package top).
  - `--seed <SEED>` – PRNG seed (default `0`).
  - `--max-iters <MAX_ITERS>` – max candidates to evaluate (omit to run until interrupted).
  - `--max-corpus-len <MAX_CORPUS_LEN>` – stop successfully once the replayed/seeded/discovered corpus reaches this size.
  - `--progress-every <N>` – progress interval in iterations (default `10000`; `0` disables periodic progress lines).
  - `--threads <THREADS>` – worker thread count (default: host parallelism).
  - `--seed-structured <true|false>` – seed corpus with structured patterns (default `true`).
  - `--seed-two-hot-max-bits <BITS>` – max width for two-hot seed generation (default `4096`).
  - `--no-mux-space <true|false>` – suppress startup mux-space summary (default `false`).

Example:

```shell
xlsynth-driver ir-fn-autocov my_design.opt.ir \
  --top my_main \
  --corpus-file my_design.interesting.irvals \
  --max-corpus-len 1000 \
  --max-iters 20000 \
  --threads 32
```

### `ir-fn-generate-inputs`

Generates typed argument tuples for an IR function and prints one newline-delimited `.irvals` entry per line.

- Positional arguments:
  - `<ir_input_file>` - input IR package path.
- Optional flags:
  - `--top <NAME>` - function to analyze. Uses the package top when present; if there is no package top, a single function is selected automatically and multiple functions require `--top`.
  - `--count <COUNT>` - number of tuples to generate (default `1`).
  - `--seed <SEED>` - PRNG seed (default `0`).
  - `--float-param <PARAM=FORMAT:DISTRIBUTION>` - override one top-level float-shaped parameter with a floating-point distribution. Supported formats are `fp8` (`(bits[1], bits[4], bits[3])`), `bf16` (`(bits[1], bits[8], bits[7])`), `fp32` (`(bits[1], bits[8], bits[23])`), and `fp64` (`(bits[1], bits[11], bits[52])`). The initial distribution is `gaussian(mean=...,stddev=...)`.

Without `--float-param`, every non-token input bit is sampled uniformly.

Example:

```shell
xlsynth-driver ir-fn-generate-inputs my_design.opt.ir \
  --top my_main \
  --count 1000 \
  --seed 0 \
  --float-param 'x=fp32:gaussian(mean=3.2,stddev=3.0)' \
  --float-param 'y=bf16:gaussian(mean=0.0,stddev=1.0)' \
  > my_design.inputs.irvals
```

### `dslx-fn-eval`

Evaluates a DSLX function for each input record in a `.irvals` file and prints one output per line (XLS IR typed values).

- Inputs:
  - `--dslx_input_file <FILE>` – the DSLX source file.
  - `--dslx_top <NAME>` – the entry function to evaluate.
- `--input_ir_path <PATH>` – path to a file with one positional typed IR tuple
  or named argument set per line. Unary positional inputs require a 1-tuple
  like `(bits[32]:42)`. Named entries must exactly match the DSLX function
  parameter names.
  - `--eval_mode <interp|jit|pir-interp>` – backend mode (default `interp`).
- When using `--eval_mode=pir-interp`:
  - `--pir_dump_node_values` – dump intermediate PIR node values (in topological evaluation order) to stdout immediately before the final output line for each sample. Each dump line is:
    - `pir_node_value node_text_id=<ID> value=<TYPED_IR_VALUE>`
- Search paths (optional): `--dslx_path <P1;P2;...>` and `--dslx_stdlib_path <PATH>`.

Example:

```shell
xlsynth-driver dslx-fn-eval \
  --dslx_input_file foo.x \
  --dslx_top add \
  --input_ir_path inputs.irvals
# inputs.irvals lines, e.g.:
# (bits[32]:0x1, bits[32]:0x2)
# (bits[32]:0x3, bits[32]:0x4)
# Or equivalently:
# {a: bits[32]:0x1, b: bits[32]:0x2}
# {b: bits[32]:0x4, a: bits[32]:0x3}
```

Float32 struct example (uses DSLX stdlib `float32::F32` as a tuple `(u1, u8, u23)`):

```shell
# Unary: add2(f) = f + f; input is a 1-tuple whose sole element is the F32 tuple
cat > inputs.irvals <<EOF
((bits[1]:0, bits[8]:127, bits[23]:0))
EOF
xlsynth-driver dslx-fn-eval \
  --dslx_input_file f32_add2.x \
  --dslx_top add2 \
  --input_ir_path inputs.irvals
# Prints (2.0f): (bits[1]:0, bits[8]:128, bits[23]:0)

# Ternary: muladd(a,b,c) = a*b + c
cat > inputs.irvals <<EOF
((bits[1]:0, bits[8]:127, bits[23]:0), (bits[1]:0, bits[8]:128, bits[23]:0), (bits[1]:0, bits[8]:0, bits[23]:0))
EOF
xlsynth-driver dslx-fn-eval \
  --dslx_input_file f32_muladd.x \
  --dslx_top muladd \
  --input_ir_path inputs.irvals
# Prints (2.0f): (bits[1]:0, bits[8]:128, bits[23]:0)
```

### `ir-strip-pos-data`

Reads an `.ir` file and emits the same IR with all position data removed. This drops:

- `file_number` lines (the file table)
- any `pos=[(fileno, line, col), ...]` attributes on nodes

Output is written to **stdout**.

Example:

```shell
xlsynth-driver ir-strip-pos-data input.ir > input.nopos.ir
```

### `ir-bool-cones`: extract boolean cones via k-feasible cuts

Extracts cones feeding every `bits[1]`-typed node in a selected IR function by enumerating all cuts whose **frontier size ≤ K**, then writing each extracted cone as a standalone IR package to an output directory.

- The output directory is populated with files named by SHA-256 of the emitted package text: `${sha256}.ir`.
- **Literals do not count** toward the frontier size `K` (they are embedded as constants in the extracted cone).
- **Aggregate frontier values** (tuples/arrays) count by shape: e.g. an N-element tuple leaf contributes cost N (recursively through nested aggregates).
- Deterministic ordering is used so repeated runs produce the same set of outputs (subject to any safety caps you set).

Required flags:

- `--k <N>`: maximum frontier size.
- `--output_dir <DIR>`: directory to write `${sha256}.ir` packages and a manifest.

Optional flags:

- `--top <NAME>`: select the IR function to analyze (defaults to the package `top` or first function).
- `--max_cuts_per_node <N>`: safety cap on cut enumeration per IR node (default `2048`).
- `--max_cones <N>`: optional cap on emitted cones (default `0`, meaning no cap).
- `--emit_pos_data=<BOOL>`: retain `pos=...` metadata and `file_number` table in outputs (default `false`).
- `--manifest_jsonl <PATH>`: write JSONL manifest here (default `<output_dir>/manifest.jsonl`).

Example:

```shell
xlsynth-driver ir-bool-cones my_design.opt.ir \
  --k 6 \
  --output_dir ./bool_cones_out \
  --max_cuts_per_node 512 \
  --max_cones 500 \
  --emit_pos_data=false
```

### `ir-diverse-samples`

Walks a corpus directory recursively, finds all demonstration `.ir` files, and selects a diverse subset based on depth-N PIR operation signatures.

- Positional arguments: `<corpus-dir>`
- Optional flags:
  - `--signature-depth <N>`: depth for structural signature hashing (default `2`)
  - `--log-skipped=<BOOL>`: log skipped samples (read/parse/lower failures) via the logger (default `false`)
  - `--explain-new-hashes=<BOOL>`: print the PIR node signatures that introduced new hashes for each selected sample (default `false`)
  - `--make-symlink-dir <DIR>`: create `DIR` (must be empty if it exists) and populate it with symlinks to each selected sample
- For each `.ir` file, we compute:
  - A set of **depth-N forward structural hashes** for all nodes in the package **top** function (computed from PIR parsing).
  - `g8r-nodes` and `g8r-levels` from `ir2gates` lowering with **fraiging disabled**.
- We sort by `g8r-nodes * g8r-levels` (descending) and greedily include a sample if it contributes any previously unseen hashes.

Selected samples are printed to **stdout** as:

```text
<ir-file-path> g8r-nodes=<node-count> g8r-levels=<levels> new-hashes=<count>
```

Note: `ir-diverse-samples` canonicalizes `<corpus-dir>` up front, so `<ir-file-path>` is printed as an absolute path (independent of the process CWD).

With `--explain-new-hashes=true`, additional indented lines are printed after each selected sample:

```text
  new-signature node_index=<idx> text_id=<id> <pir-node-signature>
```

The printed signature expands operands recursively up to `--signature-depth`.

Example:

```shell
xlsynth-driver ir-diverse-samples ./corpus_dir > selected.txt
```

### `g8r-equiv`

Checks two combinational `.g8r`/`.g8rbin` designs for functional equivalence by lifting both sides to IR and
running the same prover-backed flow as `ir-equiv`.

- Positional arguments: `<lhs_g8r_file> <rhs_g8r_file>`
- Solver selection:
  - `--solver bitwuzla|z3-binary|bitwuzla-binary|boolector-binary|boolector|toolchain`
  - Default: `bitwuzla`
- Optional JSON output:
  - `--output_json <path>` writes the structured result to a file

On success the command prints timing and a success line to **stdout**. On
inequivalence or prover failure it prints details to **stderr** and exits
non-zero.

### `ir-fn-to-lean`

Exports a pure XLS IR function and its reachable callees as executable,
word-level Lean definitions. The generated module exposes a typed `eval`
and a single-bitvector adapter `evalPacked`. Export runs entirely in Rust.

- `<IR>` is a package-form IR file.
- `--output-dir <DIR>` is required. The command writes only the generated
  module beneath this directory. The module imports `XlsynthLean.IR`.
- `--top <FUNCTION>` overrides the package top. A package without a top
  uses its sole function or requires an explicit selection.
- `--module <NAME>` sets the dotted Lean module name (default `Generated.Function`).

For a new project, compile the shared library once. From the repository root,
use the Lean version pinned in `xlsynth-lean/lean/lean-toolchain` for both
the library and the generated model.

```bash
project_root="$PWD/lean-out"
mkdir -p "$project_root/XlsynthLean"
(cd xlsynth-lean/lean && lean -o "$project_root/XlsynthLean/IR.olean" XlsynthLean/IR.lean)
```

Then export and compile each model in that project.

```bash
xlsynth-driver ir-fn-to-lean design.ir --top main --output-dir "$project_root"
(cd "$project_root" && LEAN_PATH=. lean -o Generated/Function.olean Generated/Function.lean)
```

See the [word-level exporter](../xlsynth-lean/README.md#word-level-ir-functions)
for type mappings, supported operations, and evaluation.

### `ir-fn-lean-prepare`

Exports two pure XLS IR functions, their reachable callees and their typed,
pointwise Lean equivalence proposition. The sides must have identical positional
argument and return types. Each side uses the package top or sole function by default.

```bash
xlsynth-driver ir-fn-lean-prepare --lhs lhs.ir --rhs rhs.ir --output-dir target-lean
```

- `--lhs <IR>`, `--rhs <IR>` select the package files.
- `--lhs-top <FUNCTION>`, `--rhs-top <FUNCTION>` override each side's default entrypoint.
- `--output-dir <DIR>` receives both generated modules, `Target.lean`, the Lean support files, and the toolchain pin.

### `ir-fn-lean-check`

Checks a named theorem in a Lean module against a bundle from `ir-fn-lean-prepare`.
The driver generates a wrapper that imports the proof module and assigns the
selected theorem to `UserProof.equivalent : Target.Equivalent`. The verifier
checks the compiled proof against the original target and runs the
[equivalence proof audit](../xlsynth-lean/README.md#equivalence-proof-audit).

```bash
xlsynth-driver ir-fn-lean-check --target-dir target-lean --lean /path/to/lean \
  --proof proofs/AdderProof.lean --proof-theorem AdderProof.equivalent
```

- `--target-dir <DIR>` and `--lean <PATH>` select the prepared target and Lean executable. Both are required.
- `--proof <PATH>` is the required Lean module defining the theorem.
- `--proof-theorem <NAME>` is the required Lean declaration name, including its namespace, such as `AdderProof.equivalent`.
- `--reject-native-checks` allows only `propext`, `Classical.choice` and `Quot.sound` throughout the proof's dependencies. By default the verifier also accepts native Boolean checks that replay successfully.
- `--proof-root <DIR>` resolves Lean module paths and defaults to the directory containing `--proof`.
- `--proof-source <PATH>` supplies a project module imported by the proof or its dependencies. Repeat for each additional module. The checker supplies the [tactic library](../xlsynth-lean/README.md#using-the-tactic-library) when a proof imports `XlsynthTactics`.
- `--work-dir <DIR>` keeps the staged proof and compiled modules in an empty directory. The default is temporary.
- `--output-json <PATH>` records the result, diagnostics and audit status. A successful IR audit includes `native_checks_replayed`, the number of distinct native Boolean checks replayed across the theorem and its dependencies. A successful strict check reports zero. Failed checks omit this field.

### `g8r-lean-prepare`

Emits canonical ASCII AIGER files for two combinational `.g8r` or `.g8rbin`
designs and generates one Lean target that embeds both through the shared AAG
loader. Ordered input and output port names and widths must match.

```shell
xlsynth-driver g8r-lean-prepare \
  --lhs reference.g8r \
  --rhs optimized.g8r \
  --output-dir lean-target
```

The output directory contains the companion support files, `Lhs.aag`,
`Rhs.aag`, `Target.lean`, and `Check.lean`. `Target.lean` defines both circuits
and `Target.Equivalent`, which is equality of all output bits for every shared
input vector. The command performs mechanical export in Rust and does not
invoke Lean.

### `g8r-lean-check`

Runs a supplied Lean proof body against a directory from `g8r-lean-prepare`.
See [Writing Lean proofs](../xlsynth-lean/README.md#writing-lean-proofs)
for guidance on choosing tactics.

```shell
xlsynth-driver g8r-lean-check \
  --target-dir lean-target \
  --proof proof/Body.lean \
  --proof-root proof \
  --proof-source proof/Helpers/Partition.lean \
  --lean /path/to/lean/bin/lean \
  --output-json lean-result.json
```

Flags:

- `--target-dir <DIR>` – required prepared target directory.
- `--proof <PATH>` – required file containing a complete Lean term for `Target.Equivalent`, such as `by ...` or a helper theorem name.
- `--proof-root <DIR>` – root for helper paths; defaults to the body's directory.
- `--proof-source <PATH>` supplies a Lean helper module under the proof root. The generated wrapper imports every supplied module. To use the [tactic library](../xlsynth-lean/README.md#using-the-tactic-library) in the proof body, put `import XlsynthTactics` in a helper.
- `--lean <PATH>` – required explicit Lean executable.
- `--work-dir <DIR>` – empty work directory; otherwise a temporary directory is used.
- `--output-json <PATH>` – write status, version, timing, and diagnostics on success or proof failure. The version is null if its query did not succeed.

The driver generates `UserProof.lean` with imports for `Target` and every helper,
then wraps the body in `theorem UserProof.equivalent : Target.Equivalent := (...)`.
Helpers retain their paths relative to the proof root and are compiled in
dependency order using Lean's `--src-deps` mode. Lean is invoked directly
without a Lake project.
`bv_decide` uses Lean's default solver lookup, which finds the bundled CaDiCaL
beside the Lean executable.

The verifier checks the exact original goal and runs the same
[audit](../xlsynth-lean/README.md#equivalence-proof-audit) as
`ir-fn-lean-check` in its default mode. The gate command has no
`--reject-native-checks` flag.

Successful JSON results retain status `accepted_by_lean`, set
`audit_performed` to `true` and include `native_checks_replayed`, the number
of distinct native checks replayed, including those in the generated target.
Rerun older results with `audit_performed` false before relying on the audit.
Proof failures omit the count.

### `g8r-ir-equiv`

Checks a combinational **`.g8r` or `.g8rbin`** design against an **IR** function by
lifting the GateFn into IR and then running the same IR equivalence flow as
`ir-equiv`. Designs with clocks or registers are not accepted by this
function-equivalence command.

- Positional arguments: `<g8r_file> <rhs_ir_file>`
- Top selection:
  - `--top <NAME>` selects the entry function in `<rhs_ir_file>`.
  - The GateFn side uses the GateFn's own name as its lifted IR top.
- Proving flags (same shape as `ir-equiv`):
  - `--solver <bitwuzla|toolchain|boolector|z3-binary|bitwuzla-binary|boolector-binary>`
  - `--flatten_aggregates=<BOOL>`
  - `--drop_params <CSV>`
  - `--parallelism-strategy <single-threaded|output-bits|input-bit-split>`
  - `--assertion-semantics <ignore|never|same|assume|implies>`
  - `--assert-label-filter <REGEX>`
  - `--lhs_fixed_implicit_activation=<BOOL>` / `--rhs_fixed_implicit_activation=<BOOL>`
  - `--output_json <PATH>`

Examples:

```shell
xlsynth-driver g8r-ir-equiv my_design.g8r my_design.ir --top main
```

Binary GateFn is also accepted:

```shell
xlsynth-driver g8r-ir-equiv my_design.g8rbin my_design.ir --top main
```

### `aig-equiv`

Checks two **AIGER (`.aag` or `.aig`)** files for functional equivalence by
loading them into GateFn form, lifting both sides to IR, and then running the
same prover-backed flow as `ir-equiv`.

- Positional arguments: `<lhs_aig_file> <rhs_aig_file>`
- Solver selection:
  - `--solver bitwuzla|z3-binary|bitwuzla-binary|boolector-binary|boolector|toolchain`
  - Default: `bitwuzla`
- Optional JSON output:
  - `--output_json <path>` writes the structured result to a file

On success the command prints timing and a success line to **stdout**. On
inequivalence or prover failure it prints details to **stderr** and exits
non-zero.

Example:

```shell
xlsynth-driver aig-equiv lhs.aag rhs.aag
```

Binary AIGER is also accepted:

```shell
xlsynth-driver aig-equiv lhs.aig rhs.aig
```

### `aig-ir-equiv`

Checks an **AIGER (`.aag` or `.aig`)** design against an **IR** function by first
lifting the AIGER into IR and then running the same IR equivalence flow as
`ir-equiv`.

- Positional arguments: `<aig_file> <rhs_ir_file>`
- Top selection:
  - `--top <NAME>` selects the entry function in `<rhs_ir_file>`.
  - The AIGER side has a natural single entry point and does not use per-side top flags.
- The RHS IR function type determines how raw AIGER inputs and outputs are
  interpreted before lift. See the
  [bit-blasted contract](../docs/bit_blasted_output_ordering.md#bit-blasted-contract)
  for the canonical flattening rule.
- No AIGER-side regrouping is inferred from symbol names or suffixes.
- Proving flags (same shape as `ir-equiv`):
  - `--solver <bitwuzla|toolchain|boolector|z3-binary|bitwuzla-binary|boolector-binary>`
  - `--flatten_aggregates=<BOOL>`
  - `--drop_params <CSV>`
  - `--parallelism-strategy <single-threaded|output-bits|input-bit-split>`
  - `--assertion-semantics <ignore|never|same|assume|implies>`
  - `--assert-label-filter <REGEX>`
  - `--lhs_fixed_implicit_activation=<BOOL>` / `--rhs_fixed_implicit_activation=<BOOL>`
  - `--output_json <PATH>`

Examples:

```shell
xlsynth-driver aig-ir-equiv my_design.aig my_design.ir --top main
```

Roundtrip-style check from IR lowering:

```shell
xlsynth-driver ir2g8r my_design.ir --top main --aiger-out /tmp/my_design.aig
xlsynth-driver aig-ir-equiv /tmp/my_design.aig my_design.ir --top main
```

### `ir-aig-sharing`

Finds and (optionally) proves correspondences between **PIR/XLS IR node output bits**
and **AIG node outputs** (or their inverses). This is intended as a “sharing”
analysis tool: it can identify places where an IR-visible boolean signal matches
an existing internal AIG node, so downstream passes can potentially reuse logic.

The flow is:

- Simulate PIR and AIG over random inputs to propose candidate correspondences.
- Use the selected gate formal backend to prove or refute each candidate.
  `cadical` uses the bulk incremental SAT path; `z3` and `ir` use a pairwise
  proof path.

Example:

```shell
xlsynth-driver ir-aig-sharing my_design.ir my_design.aig --samples 256 --seed 0 --max-proofs 200 --gate-formal-backend cadical --print-mappings 0 --output-json report.json
```

### `dslx-equiv`

Checks two DSLX functions for functional equivalence. By default it converts both to IR and uses the selected solver/toolchain to prove equivalence. Alternatively, you can provide a tactic script to drive a tactic-based prover flow.

- Positional arguments: `<lhs.x> <rhs.x>`
- Entry-point selection: either `--dslx_top <NAME>` or both `--lhs_dslx_top <NAME>` and `--rhs_dslx_top <NAME>`.
- Search paths: `--dslx_path <P1;P2;...>` and `--dslx_stdlib_path <PATH>`.
- Behavior flags:
  - `--solver <bitwuzla|toolchain|boolector|z3-binary|bitwuzla-binary|boolector-binary>`
  - `--flatten_aggregates=<BOOL>`
  - `--drop_params <CSV>`
  - `--parallelism-strategy <single-threaded|output-bits|input-bit-split>`
  - `--assertion-semantics <ignore|never|same|assume|implies>`
  - `--assert-label-filter <REGEX>` – include only assertions whose label matches this regex (use `|` to combine multiple labels)
  - `--lhs_fixed_implicit_activation=<BOOL>` / `--rhs_fixed_implicit_activation=<BOOL>`
  - `--assume-enum-in-bound=<BOOL>`
  - `--lhs_uf <func_name:uf_name>` (may be specified multiple times)
  - `--rhs_uf <func_name:uf_name>` (may be specified multiple times)
  - `--tactic_json <PATH>` Provide a tactic script as a JSON array of `ScriptStep` (mutually exclusive with `--tactic_jsonl`). The prover executes the script on the requested equivalence property.
  - `--tactic_jsonl <PATH>` Provide a tactic script as JSONL (one `ScriptStep` per line; `#` comments and blank lines allowed).
  - `--output_json <PATH>`

UF semantics:

- Functions mapped to the same uf_name are treated as the same uninterpreted symbol and are assumed equivalent at call sites.
- In `func_name:uf_name`, both names must be nonempty and have no leading or trailing whitespace. The first colon separates the DSLX function name from the UF symbol. Repeating a function on the same side is allowed only if its mappings agree.
- Assertions inside uninterpreted functions are ignored during proving.

#### Tactic Scripts

When two DSLX top functions are equivalent but a direct whole-design proof is too heavy or times out, **tactic scripts** let you describe a structured proof plan. The driver invokes the [xlsynth-prover tactic engine](../xlsynth-prover/README.md), which owns the obligation tree and discharges the leaves with SMT.

##### Workflow

1. Start at `root` – the default “prove `LHS:top ≡ RHS:top`” obligation.
1. Apply a tactic – decompose the obligation into named child obligations. Tactics can also be further applied to the child obligations.
1. Mark leaves with `Solve` – those leaves are proved directly.
1. Succeed when all leaves succeed.

Every leaf must be marked with `Solve` and proved before the command reports
success. An empty script, an apply-only script, or a script that solves only
some leaves exits with status 1 and lists the unresolved obligation paths.
With `--output_json`, `report.unresolved` contains those paths as selector
arrays, including obligations reopened by a failed tactic. `report.solved`
records successful attempts; it does not establish whole-proof completion
because a rollback may discard those children. These rules also apply to
`prove-quickcheck` tactic scripts.

Only definite counterexamples trigger decomposition rollback. Inconclusive
results and execution errors leave obligations unresolved; they do not discard
the decomposition.

For `dslx-equiv`, a root-only `Solve` honors the same proof settings as direct
equivalence, including `--assertion-semantics` (default `ignore`),
`--assert-label-filter`, `--assume-enum-in-bound` (default `true`),
`--drop_params`, `--flatten_aggregates`, fixed implicit activation, and
parallelism. Original module names are retained for assertion-label matching.

`Focus` and `Cosliced` require `--assertion-semantics=ignore`, empty parameter
drops, `--flatten_aggregates=false`, both fixed-activation settings `false`, and
`--parallelism-strategy=single-threaded` (the defaults). Other combinations are
rejected because the current decomposition rules do not preserve their
meaning. Child obligations always check all enum bit representations: an
internal call may receive an invalid enum value even when the root assumes
valid enum inputs. A decomposition can therefore fail where a direct proof
restricted to valid root inputs succeeds.

Provide the plan via `--tactic_json` for a JSON array, or `--tactic_jsonl` for JSONL (one JSON object per line).

```shell
xlsynth-driver dslx-equiv lhs.x rhs.x \
  --dslx_top main \
  --tactic_json tactic.json \
  --output_json report.json
```

##### Script anatomy

Each step says **where** to act and **what** to do:

```json
{ "selector": ["root", "..."], "command": "Solve" }
```

- `selector`: a path like `["root", "pair_1", "skeleton"]`. Tactics create named children; select them by name.
- `command` is either:
  - `"Solve"` – mark the selected leaf to be proved directly, or
  - `{ "Apply": <Tactic> }` – replace the leaf with children (new obligations).

You can supply steps as a JSON array, or stream them as JSONL (one object per line). Blank lines and `#` comments are ignored.

##### Quickstart

Goal: prove `LHS:top ≡ RHS:top`.

LHS (`lhs.x`):

```dslx
pub fn f1(x: u32) -> u32 { x + u32:1 }

pub fn top(x: u32) -> u32 {
  let y = f1(x);
  y * x // some heavy computation
}
```

RHS (`rhs.x`):

```dslx
pub fn f1(x: u32) -> u32 { u32:1 + x }  // different body; same semantics

pub fn top(x: u32) -> u32 {
  let y = f1(x);
  y * x // some heavy computation
}
```

Use `Focus` to (1) prove `LHS:f1 ≡ RHS:f1`, then (2) prove the skeletons are equivalent, where a skeleton is the top function with calls to `f1` treated as the same uninterpreted function (UF), so the solver no longer need to reason about the internals of `f1`.

Script (JSONL):

```json
{ "selector": ["root"], "command": { "Apply": { "Focus": { "pairs": [ { "lhs": "f1", "rhs": "f1" } ] } } } }
{ "selector": ["root", "pair_1"], "command": "Solve" }
{ "selector": ["root", "skeleton"], "command": "Solve" }
```

This yields:

```text
root
├─ pair_1     (prove LHS:f1 ≡ RHS:f1)
└─ skeleton   (prove LHS:top ≡ RHS:top with f1 treated as a shared UF)
```

##### Tactic reference

###### `Focus` – prove helper pairs and treat them as UFs elsewhere

Input:

```json
{ "Focus": { "pairs": [ { "lhs": "foo", "rhs": "bar" }, { "lhs": "g", "rhs": "h" } ] } }
```

Creates:

- `pair_1`, `pair_2` – direct leaves for the listed pairs.
- `skeleton` – the original tops, but with each pair mapped to a shared UF to keep callers small.

Rationale:

- Shrinks difficult top-level obligations by proving small helper pairs directly and modeling them as a shared UF at call sites.
- Use when tops are expensive (heavy arithmetic/large fan-in) but helpers are easy to prove.
- Soundness relies on solving each listed `pair_*` leaf; the UF abstraction is used only in the `skeleton` leaf once those pairs are established.

###### `Cosliced` – factor both sides into slices plus a composed function

Use when both designs can be expressed as the same composition of smaller pieces.

LHS (`lhs.x`):

```dslx
pub fn top (x: u16, y: u16, z: u16) -> u16 {
  let p = x * y;
  specialized_adder(p, z)
}
```

RHS (`rhs.x`):

```dslx
pub fn top (x: u16, y: u16, z: u16) -> u16 {
  let p = specialized_multiplier(x, y);
  p + z
}
```

The adder and/or multiplier may be complex, making the combined proof hard. Instead, refactor into slices and prove the pieces:

LHS refactor:

```dslx
pub fn top (x: u16, y: u16, z: u16) -> u16 {
  let p = x * y;
  specialized_adder(p, z)
}

pub fn slice1(x: u16, y: u16) -> u16 { x * y }

pub fn slice2(p: u16, z: u16) -> u16 { specialized_adder(p, z) }

pub fn composed(x: u16, y: u16, z: u16) -> u16 {
  let p = slice1(x, y);
  slice2(p, z)
}
```

Proof plan:

- `slice_1`: prove `LHS:slice1 ≡ RHS:slice1`.
- `slice_2`: prove `LHS:slice2 ≡ RHS:slice2`.
- `lhs_self`: prove `LHS:top ≡ LHS:composed`.
- `rhs_self`: prove `RHS:top ≡ RHS:composed`.
- `skeleton`: under the UF assumption for `slice1`/`slice2`, prove `LHS:composed ≡ RHS:composed`.

Rationale:

- Decomposes a hard monolithic proof into small slice equivalences plus simple per-side self-equivalences, reducing solver search space.
- Avoids re-proving heavy internals in the final step by treating slices as a shared UF in the `skeleton` leaf.
- Works best when both sides share the same composition shape and slice boundaries align.
- Useful for refactors where complexity moves between helpers while the overall composition remains stable.

Script (JSON array). Code can be inlined via `Text` or referenced via `Path`:

```json
[
  { "selector": ["root"], "command": { "Apply": { "Cosliced": {
    "lhs_slices": [
      { "func_name": "slice1", "code": { "Text": "pub fn slice1(x: u16, y: u16) -> u16 { x * y }" } },
      { "func_name": "slice2", "code": { "Text": "pub fn slice2(p: u16, z: u16) -> u16 { specialized_adder(p, z) }" } }
    ],
    "rhs_slices": [
      { "func_name": "slice1", "code": { "Path": "path_to_rhs_slice1.x" } },
      { "func_name": "slice2", "code": { "Path": "path_to_rhs_slice2.x" } }
    ],
    "lhs_composed": { "func_name": "lhs_comp", "code": { "Text": "pub fn composed(x:u16,y:u16,z:u16)->u16{ let p = slice1(x, y); slice2(p, z) }" } },
    "rhs_composed": { "func_name": "rhs_comp", "code": { "Path": "path_to_rhs_composed.x" } }
  } } } },

  { "selector": ["root", "lhs_self"], "command": "Solve" },
  { "selector": ["root", "rhs_self"], "command": "Solve" },
  { "selector": ["root", "slice_1"],  "command": "Solve" },
  { "selector": ["root", "slice_2"],  "command": "Solve" },
  { "selector": ["root", "skeleton"], "command": "Solve" }
]
```

Tree shape:

```text
root
├─ slice_1
├─ slice_2
├─ lhs_self
├─ rhs_self
└─ skeleton
```

##### Troubleshooting

- Invalid selector path – ensure each `selector` matches a created node.
- Invalid identifiers – `func_name`, `lhs`, `rhs`, and composed names must be valid identifiers.
- Slice count mismatch – `lhs_slices.len()` must equal `rhs_slices.len()`.
- Forgot to solve the skeleton – many proofs hinge on the `skeleton` leaf.
- JSON vs JSONL – JSONL is one object per line (no trailing commas).
- Inline `Text` fragments – ensure names in code match `func_name`.

### `dslx-fn-prove-assertions`

Proves that every selected DSLX `assert!` reachable from a selected function
cannot fail for any valid top-level input.

```shell
xlsynth-driver dslx-fn-prove-assertions \
  --dslx_input_file sample.x \
  --dslx_top main
```

- Inputs: `--dslx_input_file <FILE>` and `--dslx_top <FUNC>` select the DSLX module and entry point.
- Backend: `--solver <...>` selects the SMT backend. The default is `bitwuzla`, which requires an in-process Bitwuzla build feature. `toolchain` mode is not currently supported for this command because the flow proves an IR-level wrapper with fixed implicit activation.
- Assertion filter: `--assert-label-filter <REGEX>` includes only assertions whose label matches the regex.
- Enum inputs: `--assume-enum-in-bound <BOOL>` defaults to `true`, constraining enum-typed top parameters to declared enum members instead of all lowered bit patterns.
- UF mapping: repeat `--uf <func_name:uf_name>` to treat helper functions as uninterpreted. Both names must be nonempty and have no leading or trailing whitespace. Repeated mappings for a function must agree. Assertions inside UF-mapped functions are ignored during proving.
- Output: `--output_json <PATH>` writes a structured proof result.

On success the command exits `0` and prints that all selected assertions were
proved. On disproof it exits `1` and reports one solver-found counterexample,
including concrete top inputs and the violated assertion label/message when
available. Inconclusive results and execution errors also exit `1`, with their
distinct status and diagnostic instead of a counterexample.

JSON output has the form:

```json
{
  "status": "disproved",
  "success": false,
  "time_micros": 1234,
  "counterexample": {
    "inputs": [
      { "name": "x", "value": "bits[32]:11" }
    ],
    "output": {
      "value": "bits[1]:1",
      "assertion_label": "x_lt_10",
      "assertion_message": "x_lt_10"
    }
  },
  "error_str": null
}
```

For successful proofs, `counterexample` is `null`.

### `prove-quickcheck`

Proves that DSLX `#[quickcheck]` functions always return true.

- Inputs: `--dslx_input_file <FILE>` plus optional DSLX search paths.
- Scripts: `--tactic_json <PATH>` (`--tactic_jsonl <PATH>` for JSONL) selects the tactic workflow. A root `Solve` uses the same property selection, assertion semantics, label filter, and UF mappings as a direct proof.
- Filters: `--test_filter <REGEX>` restricts which quickcheck functions are proved.
- Backend: `--solver <...>` selects the solver/toolchain. The default is `bitwuzla`.
- Semantics: `--assertion-semantics <ignore|never|assume>` (defaults to `never`; external toolchain supports only `never`).
- Assertion filter: `--assert-label-filter <REGEX>` – include only assertions whose label matches this regex (use `|` to combine multiple labels).
- UF mapping: `--uf <func_name:uf_name>` may be specified multiple times to treat functions as uninterpreted. Both names must be nonempty and have no leading or trailing whitespace. Repeated mappings for a function must agree.
- Output: `--output_json <PATH>` to write results as JSON.
- Optimization: `--opt <true|false>` defaults to `true` for direct in-process proofs. Use `--opt=false` for unoptimized IR. Direct proofs using `--uf` require explicit `--opt=false` because optimization can inline the calls. Tactic and proof-plan workers select unoptimized IR automatically when given UF mappings. External `toolchain` proofs always optimize and reject `--opt=false`. Explicit `--opt` cannot be combined with tactic scripts.
- Progress: direct proofs write `[ RUN QUICKCHECK ... ]` before each property's optimization/solving and `[ OK ... ]` or `[ FAILED ... ]` immediately afterward to stderr. Failures use rustc-style diagnostics, highlighting the QuickCheck function name when it can be located reliably (otherwise showing just the filename). Notes include named counterexample inputs, the return value, and any violated assertion; implicit IR token/activation arguments are hidden. Diagnostics use color on terminals unless `NO_COLOR` is set; redirected output is plain text. Inconclusive results and execution errors are distinguished from counterexamples. Shared parsing/conversion precedes these boundaries; preparation failures are reported separately before any property starts; tactic-script reporting is unchanged.
- JSON: `--output_json` includes a `status` alongside `success`, both overall and for each property. If preparation fails before proving starts, the file reports `execution-error` and includes the diagnostic. See the [proof subprocess result protocol](#proof-subprocess-result-protocol).

UF semantics:

- Functions mapped to the same uf_name are treated as the same uninterpreted symbol and are assumed equivalent at call sites.
- Assertions inside uninterpreted functions are ignored during proving.

### `prove-enum-in-bound`

Proves that the enumerated parameters of selected target functions are always passed in-bound when the specified DSLX top function is invoked.

- Inputs: `--dslx_input_file <FILE>` and `--dslx_top <FUNC>` select the DSLX module and entry point.
- Targets: Repeat `--target <FUNC>` for each function whose enum parameters should be instrumented.
- Backend: `--solver <...>` selects the SMT backend (toolchain mode is currently unsupported and will error).
- Output: `--output_json <PATH>` writes `{ "success": <bool>, "error_str": <string|null>, "assert_label_prefix": "enum-in-bound" }`.
- Labels: Instrumented assertions use the prefix `enum-in-bound::<target>::<param>` so they can be filtered or recognized in downstream tooling.

The command converts the DSLX module to unoptimized IR, injects Boolean guards for the enumerated parameters of each target function, and proves that these assertions hold for every possible input of the specified top function. Any error string includes concrete inputs and the violated assertion label in both stdout and JSON output.

### `prover`

Runs a prover plan described by a JSON file with a process-based scheduler.
Proof-plan and tactic workers inherit the parent command’s `--toolchain` file, including its tool directory and DSLX settings.
If `prover` cannot load the toolchain, it exits with code `1` and writes an `execution-error` report to `--output_json` with `error.stage` set to `toolchain`.

- Concurrency: `--cores <N>` controls maximum concurrent processes.
- Plan: `--plan_json_file <PATH_OR_->` path to a ProverPlan JSON file, or `-` for stdin.
- Output: `--output_json <PATH>` writes a full JSON report:
  - Top-level `{ "status": <proof status>, "success": <bool>, "plan": <tree> }`.
  - Each task node includes `cmdline`, `outcome`, `stdout`, `stderr`, and `task_id` (when provided).
  - `outcome` is `Success` (proved), `Failed` (disproved), or an indefinite reason: `Inconclusive`, `ExecutionError`, `ProtocolError`, `ProcessFailure`, `Timeout`, `IndefiniteChildren`, `GroupCriteriaAlreadyMet`, or `Cleanup`.

#### Proof subprocess result protocol

For timing fields in direct, tactic, and scheduled JSON reports, see
[Reading proof timings](../xlsynth-prover/README.md#reading-proof-timings).

The driver and its proof workers must be built from the same revision; see the
[proof engine's revision compatibility policy](../xlsynth-prover/README.md#revision-compatibility).

The scheduler requires child results from `ir-equiv`, `dslx-equiv`,
`prove-quickcheck`, and `dslx-fn-prove-assertions` to contain both `status` and
`success`. For example, a proved result includes
`{ "status": "proved", "success": true }` and exits `0`. The statuses
`disproved`, `inconclusive`, and `execution-error` require `success: false` and
exit `1`. Results may also contain command-specific diagnostics.
Once a proof command has parsed its arguments, errors such as conflicting tops
or a malformed UF mapping also write an `execution-error` report.

Proof workers reject a DSLX search directory containing `;`, the driver's
path-list separator. External XLS tools likewise cannot represent a directory
containing `:`. These cases report an error so a proof cannot silently import
a different module. Direct native proofs accept literal directory names from
the toolchain TOML array. Omitting the search path inherits the toolchain
setting; `--dslx_path=` (or `"dslx_path": []` in a plan) explicitly clears it,
including for tactic workers.

Missing or malformed JSON, unknown statuses, and contradictory fields are
`ProtocolError`. Abnormal termination or an unexpected exit code is
`ProcessFailure`, even if successful JSON was written first. Legacy results
containing only `success` are rejected. Captured output is retained for diagnosis,
including when a task is canceled.

Errors and inconclusive results cannot win a `first` group or cause tactic
rollback. A native solver counterexample is `disproved`; an external-tool
failure without structured counterexample evidence is conservatively
`execution-error`, since a nonzero exit alone does not establish disproof.

### Equivalence/proving flags: meanings

- flatten_aggregates: When `true`, tuples and arrays are flattened to plain bit-vectors during equivalence checking. This relaxes type matching so two functions can be considered equivalent even if their aggregate shapes differ, as long as the bit-level behavior matches.

- drop_params: Comma-separated list of parameter names to remove from the function(s) before proving equivalence. The check fails if any dropped parameter is referenced in the function body. Use this to align functions that differ by unused or environment-only parameters.

- assume-enum-in-bound: When `true`, constrains enum-typed parameters to their declared enumerators (domain restriction) during proofs. This is usually desirable because the underlying bit-width can represent more values than the defined enum members. Default is `true` for supported solvers. Supported by native SMT backends (e.g., z3-binary, bitwuzla, boolector) and not by the toolchain or legacy boolector paths; requesting it where unsupported results in an error.

- assertion-semantics (default: `ignore`): How to treat `assert` statements when proving equivalence. Let r_l/r_r be results and s_l/s_r indicate that no assertion failed on the left/right.

  - ignore: Ignore assertions.
  - never: Both sides must never fail; results must match.
  - same: Both must either fail (both) or succeed with the same result.
  - assume: Assume both sides succeed; only compare results if they do.
  - implies: If the left succeeds, the right must also succeed and match; if the left fails, the right is unconstrained.

## Prover configuration JSON (task-spec DSL)

The driver exposes a small, composable JSON DSL for describing prover tasks, used by programmatic callers and (optionally) config files. It mirrors the command-line flags and subcommands.

- A single task is one object tagged by `kind`.
- Collections of tasks can be composed into a tree using groups with `kind` equal to `all`, `any`, or `first`.

Top-level forms:

- Task: an object with `kind` ∈ {`ir-equiv`, `dslx-equiv`, `prove-quickcheck`, `dslx-fn-prove-assertions`} and fields below.
- Group: an object with `kind` ∈ {`all`, `any`, `first`} and `tasks` = array of the same top-level forms (recursive).

Example: single task

```json
{
  "kind": "ir-equiv",
  "lhs_ir_file": "lhs.ir",
  "rhs_ir_file": "rhs.ir",
  "top": "main",
  "solver": "toolchain",
  "parallelism_strategy": "output-bits",
  "assertion_semantics": "same",
  "flatten_aggregates": true,
  "drop_params": ["p0", "p1"],
  "json": true,
  "timeout_ms": 30000,
  "task_id": "my-task-1"
}
```

Example: group composition

```json
{
  "kind": "all",
  "keep_running_till_finish": false,
  "tasks": [
    { "kind": "ir-equiv", "lhs_ir_file": "lhs.ir", "rhs_ir_file": "rhs.ir" },
    { "kind": "dslx-equiv", "lhs_dslx_file": "lhs.x", "rhs_dslx_file": "rhs.x", "dslx_top": "foo" },
    { "kind": "prove-quickcheck", "dslx_input_file": "qc.x" },
    { "kind": "dslx-fn-prove-assertions", "dslx_input_file": "assertions.x", "dslx_top": "main" }
  ]
}
```

Groups: all / any / first

- `all`: overall success if and only if all children succeed.
- `any`: overall success if at least one child succeeds.
- `first`: the first child to produce a definite proof or disproof determines the result; inconclusive results and execution errors do not win the race.

Timeouts

- Any task may specify `"timeout_ms": <milliseconds>`.
- When the deadline elapses, the scheduler cancels the task’s process group and marks the task outcome as `"Timeout"` (an indefinite outcome).
- Group semantics with indefinite outcomes (timeouts, inconclusive results, or execution errors):
  - `any`: resolves `Success` as soon as any child succeeds; if all children finish without a success and at least one is indefinite (e.g., `Timeout`), the group resolves to `IndefiniteChildren`.
  - `all`: resolves `Failed` if any child fails; if none failed but at least one is indefinite, resolves to `IndefiniteChildren`; otherwise `Success`.
  - `first`: only the first non-indefinite child determines the result; timeouts do not resolve the group. If all children finish and none produced a definite result, the group resolves to `IndefiniteChildren`.

Task identifiers

- Any task may specify `"task_id": <string>`.
- The `task_id` is echoed into the final report on the corresponding task node to make it easy to correlate results with the original task specification.

Optional group flag

- `keep_running_till_finish` (default `false`):
  By default, the scheduler prunes the sibling tasks when the group result can
  be resolved to accelerate the overall proof.
  This can be turned off by setting `keep_running_till_finish` to `true`.
  In this case, all child tasks continue to run to completion, and the group's outcome is only set after all of its children have finished. If this flag is set on the root group, the prover run will wait for all tasks in the plan to finish before exiting, while the overall success is still determined by the group's semantics.
  This is useful for debugging to diagnose all the tasks without proactively pruning
  them for overall proving speed.

Tree structure example

```json
{
  "kind": "first",
  "keep_running_till_finish": true,
  "tasks": [
    { "kind": "ir-equiv", "lhs_ir_file": "lhs.ir", "rhs_ir_file": "rhs.ir", "top": "main" },
    {
      "kind": "any",
      "keep_running_till_finish": false,
      "tasks": [
        { "kind": "dslx-equiv", "lhs_dslx_file": "lhs.x", "rhs_dslx_file": "rhs.x", "dslx_top": "foo" },
        { "kind": "prove-quickcheck", "dslx_input_file": "qc.x", "test_filter": ".*prop" },
        { "kind": "dslx-fn-prove-assertions", "dslx_input_file": "assertions.x", "dslx_top": "main" }
      ]
    }
  ]
}
```

Visual shape

```
first
├─ ir-equiv(lhs.ir, rhs.ir)
└─ any
   ├─ dslx-equiv(lhs.x, rhs.x)
   ├─ prove-quickcheck(qc.x)
   └─ dslx-fn-prove-assertions(assertions.x)
```

Schema details

- Common conventions

  - Unspecified fields use the same defaults as the CLI.
  - Paths are strings. Arrays of paths use JSON arrays. For DSLX search paths we join paths with `;` internally.
  - Enum fields are lowercase/kebab-case strings as shown below.

- `kind: "ir-equiv"` (IrEquivConfig)

  - Required: `lhs_ir_file` (path), `rhs_ir_file` (path)
  - Entry-point selection: either `top` (string) or both `lhs_ir_top` and `rhs_ir_top` (strings)
  - Optional:
    - `solver`: one of `toolchain`, `bitwuzla`, `boolector`, `z3-binary`, `bitwuzla-binary`, `boolector-binary` (availability gated by build features)
    - `flatten_aggregates`: bool
    - `drop_params`: array of individual parameter names, e.g. `["a", "b"]`. Empty names, commas, NULs, and surrounding whitespace are rejected.
    - `parallelism_strategy`: one of `single-threaded`, `output-bits`, `input-bit-split`
    - `assertion_semantics`: one of `ignore`, `never`, `same`, `assume`, `implies`
    - `lhs_fixed_implicit_activation`: bool
    - `rhs_fixed_implicit_activation`: bool
    - `json`: bool
    - `timeout_ms`: integer (milliseconds) — optional per-task timeout

- `kind: "dslx-equiv"` (DslxEquivConfig)

  - Required: `lhs_dslx_file` (path), `rhs_dslx_file` (path)
  - Entry-point selection: either `dslx_top` (string) or both `lhs_dslx_top` and `rhs_dslx_top` (strings)
  - DSLX search paths:
    - `dslx_path`: array of paths (joined with `;`)
    - `dslx_stdlib_path`: path
  - Optional behavior flags:
    - `solver`: same values as above
    - `flatten_aggregates`: bool
    - `drop_params`: array of individual parameter names, with the same restrictions as `ir-equiv`
    - `parallelism_strategy`: `single-threaded` | `output-bits` | `input-bit-split`
    - `assertion_semantics`: `ignore` | `never` | `same` | `assume` | `implies`
    - `lhs_fixed_implicit_activation`: bool
    - `rhs_fixed_implicit_activation`: bool
    - `assume_enum_in_bound`: bool
    - `lhs_uf`: array of strings, each "`<func_name>:<uf_name>`" (repeats map to repeated CLI flags). Functions sharing the same `uf_name` are assumed equivalent; assertions inside them are ignored.
    - `rhs_uf`: array of strings, each "`<func_name>:<uf_name>`". Same semantics as above.
    - `json`: bool
    - `timeout_ms`: integer (milliseconds) — optional per-task timeout

- `kind: "prove-quickcheck"` (ProveQuickcheckConfig)

  - Required: `dslx_input_file` (path)
  - Optional:
    - `dslx_path`: array of paths (joined with `;`)
    - `dslx_stdlib_path`: path
    - `test_filter`: string (regex)
    - `solver`: same values as above
    - `assertion_semantics`: `ignore` | `never` | `assume`
    - `uf`: array of strings, each "`<func_name>:<uf_name>`". Functions sharing the same `uf_name` are assumed equivalent; assertions inside them are ignored.
    - `assert_label_filter`: string (regex)
    - `json`: bool
    - `timeout_ms`: integer (milliseconds) — optional per-task timeout

- `kind: "dslx-fn-prove-assertions"` (DslxFnProveAssertionsConfig)

  - Required: `dslx_input_file` (path), `dslx_top` (string)
  - Optional:
    - `dslx_path`: array of paths (joined with `;`)
    - `dslx_stdlib_path`: path
    - `solver`: same values as above, except `toolchain` is rejected by this command. The default `bitwuzla` backend requires an in-process Bitwuzla build feature.
    - `assert_label_filter`: string (regex)
    - `assume_enum_in_bound`: bool
    - `uf`: array of strings, each "`<func_name>:<uf_name>`". Functions sharing the same `uf_name` are assumed equivalent; assertions inside them are ignored.
    - `timeout_ms`: integer (milliseconds) — optional per-task timeout

Mapping to CLI

Each task translates 1:1 to an `xlsynth-driver` subcommand invocation. The JSON above for `ir-equiv` maps to:

```shell
xlsynth-driver ir-equiv lhs.ir rhs.ir \
  --top main \
  --solver toolchain \
  --flatten_aggregates true \
  --drop_params p0,p1 \
  --parallelism-strategy output-bits \
  --assertion-semantics same \
  --json true
```

Notes

- Enum values are case-insensitive on the CLI but serialized in lowercase/kebab-case in JSON.
- `dslx_path` is joined with `;` regardless of platform to match upstream tools.

### Shared DSLX stitch specification

`dslx-stitch-pipeline`, `dslx-stitch-g8r-pipeline`, `stitch-equiv`, and `stitch-check-vectors` accept
the same TOML file via `--spec <PATH>`. The example manifest below selects
`muladd_cycle0` and `muladd_cycle1`. The first stage multiplies `x` by `y` and carries `z` alongside the product. The second adds `z`. Both operations use `u8` arithmetic. [Two-cycle multiply-add source and manifest](examples/stitch-equiv)

```toml
dslx_input_file = "muladd.x"
dslx_top = "muladd"
flop_inputs = false
flop_outputs = true
```

- Supply either `dslx_top` for implicit stage discovery or `stages = ["align", "finish"]` for an explicit order. `output_module_name` defaults to `dslx_top` and is required with `stages`.
- Implicit stage indices start at zero, are contiguous, and have no leading zeros. Each selected stage needs a concrete data-only IR entry point. A private stage that lowers only to an implicit-token function is rejected by name.
- `dslx_input_file` is required. `dslx_path` is an optional array of import directories, and `dslx_stdlib_path` optionally overrides the bundled stdlib. Relative paths in the manifest resolve against the spec's directory. These commands compile with the DSLX source directory as the working directory for libxls import lookup, including transitive imports. Command-line netlist, Liberty, and output paths resolve from the caller's directory.
- `flop_inputs` and `flop_outputs` both default to true. Each pair of adjacent stages has a register layer. The multiply-add example above has two register layers, or three with both defaults. When the first stage has no parameters and the pipeline has no valid signal, there is nothing to register at the input and `flop_inputs` adds no latency.
- A stage with one aggregate parameter receives the entire preceding result. Multiple parameters consume slices of the packed result from least-significant bits upward in parameter declaration order. The proof uses the same wiring as the generators.
- `clock_name` defaults to `"clk"`. Optional `input_valid_signal`, `output_valid_signal`, `reset`, and `reset_active_low` configure the generated valid pipeline. Both `output_valid_signal` and `reset` require `input_valid_signal`. Reset is synchronous and active high by default. Setting `reset_active_low = true` requires a named `reset`.
- The names `out` and `output_value` are reserved for the generated data output.
- On the generator commands, `--spec` conflicts with command-line source, stage-selection, and pipeline-interface flags. RTL emission and g8r lowering options remain available.

Library callers resolving a spec with DSLX imports in-process must run
`StitchPipelineSpec::resolve` from the DSLX source directory. The resolver
reports a directory mismatch. Once resolved, the same pipeline object can
generate RTL, emit a block IR package, lower to g8r, or check a netlist.

### `stitch-equiv`: Check a DSLX stitch specification against mapped gates

Proves bit-exact output equivalence under the stitch specification. Bitwuzla
compares the behavioral XLS IR of the selected DSLX stages
against the mapped cells' Liberty functions and flip-flop semantics. CaDiCaL
compares a gatified reference against the same mapped cells. Builds with
in-process Bitwuzla use it by default. Other builds default to CaDiCaL.
Bitwuzla supports call chains of up to 64 XLS functions, counting the stage
itself and each nested `invoke` or `counted_for` body. Inline helpers to
shorten a deeper chain.

The behavioral translator reports the stage, helper and operation when it
cannot encode a partial-product operation or a zero-width slice, reduction,
select or array access. The diagnostic identifies the unsupported operand or
result shape. For a gate-level comparison, use `--solver cadical` if g8r can
lower the stage.

For a free-running pipeline, the checker compares data on every cycle after
fill. With `input_valid_signal`, it compares data only for valid transactions.
A transaction appears at the output one pipeline latency after its valid
input, provided every intervening rising edge sampled reset inactive. An
asserted synchronous reset flushes all in-flight transactions. When
`output_valid_signal` is present, the checker compares that port on every
cycle whose validity is known, including bubbles and the first observation
after a reset edge. Before fill, validity can be unknown because registers
start with arbitrary contents. A pipeline with zero register layers uses
the current input valid. Without an output-valid port, the same transaction
timing determines which data to compare.

The checker normally runs one proof per stage concurrently. Simulation proposes
a one-to-one pairing of register bits, allowing renamed, reordered, and inverted
flops. The solver checks every paired next-state bit for arbitrary current state
and inputs. The last stage also checks the external outputs. This can establish
equivalence even when the mapped data and valid flops have different names.
For `stitch::Enable<T>`, the stage proof checks that a disabled payload holds
its previous value and pairs the enable bit only when the consumer needs it.
The whole-pipeline proof compares the final outputs against ordinary DSLX
capture, including when the checker falls back from a stage proof.

If synthesis changes the state encoding, removes flops, or the proposed pairing
fails a stage proof, the default mode checks the whole pipeline. Bitwuzla
composes the behavioral stages on the first frame's inputs. It advances the
mapped cells from arbitrary power-up state with fresh inputs on every frame
and checks the defined outputs. CaDiCaL
unrolls both gate graphs from independent arbitrary power-up states.

Inputs and outputs must agree in name and packed bit width, with bit zero as
the LSB. The native g8r result `output_value` and the stitched RTL result
`out` identify the same data port. Internal register names, counts, and
encodings can differ. Mapped FFs must share the spec's rising-edge root clock.
For a supported Liberty ICG, the checker follows its actual enable connection
and compares the gated FF's conditional next state. The clock-gate requirements
are the same as for `gv-eval --sequential`. Standalone latches, other derived
clocks, and asynchronous clear/preset cells are rejected.

Supply a valid structural Verilog netlist (`.gv`) with cell instances and wiring assignments.
The checker uses the strict GV reader and reports the source location for
unsupported syntax. Give decimal literals an explicit width inside a
concatenation or when their sign bit is set. Escape identifiers that coincide
with SystemVerilog keywords. Non-ANSI module headers must agree with their
port declarations. Selects require a packed net (use
`[0:0]` for a one-bit vector), and part-selects must follow its declared
direction. Each plain `tran` terminal must be one bit. The Liberty proto
must unambiguously describe the pins, functions, and FF clock edges of the
instantiated cells.

Run these commands from the example directory with a Liberty proto.

```shell
xlsynth-driver dslx-stitch-g8r-pipeline --spec muladd.stitch.toml \
  --bin-out muladd.g8rbin > muladd.g8r
xlsynth-driver g8r2gv muladd.g8rbin --liberty-proto cells.proto > muladd.gv
xlsynth-driver stitch-equiv --spec muladd.stitch.toml \
  --netlist muladd.gv --liberty-proto cells.proto
```

For split libraries such as ASAP7, combine the Liberty files into one proto
using `lib2proto`. A netlist from synthesis of
`dslx-stitch-pipeline --spec muladd.stitch.toml` can be checked the same way.

- `--spec <PATH>` selects the DSLX stitch spec.
- `--netlist <PATH>` supplies the mapped gate-level Verilog file.
- `--liberty-proto <PATH>` supplies the matching Liberty proto.
- `--module-name <NAME>` overrides the mapped module name. The default is the spec's wrapper name.
- `--solver <bitwuzla|cadical>` selects the backend for stage proofs and whole-pipeline checks. `bitwuzla` requires a driver built with `with-bitwuzla-system` or `with-bitwuzla-built`.
- `--proof-mode <MODE>` defaults to `auto`, which tries stage proofs and falls back to the whole-pipeline check if needed. `stages` requires a complete, proved correspondence and reports the unmatched bit or failing stage. `whole-pipeline` checks the external observations directly, including for an implementation that captures different data during bubbles.
- `--jobs <N>` limits the number of stage proofs or scripted leaves solving at once. The default is the available CPU count. Use `--jobs 1` to run serially.
- `--stage-script <STAGE=PATH>` selects a JSON proof script for one named DSLX stage. Repeat for other stages. Each unspecified stage runs a single `Solve`. Scripts require a direct register correspondence and are incompatible with `whole-pipeline` mode.
- `--show-proof-plan` prints the solver and reference used, along with the proved leaf count per stage or the whole-pipeline fallback reason, to stderr.
- `--timeout-seconds <N>` limits each solver check to a positive number of seconds, including enabled-bank validation and any whole-pipeline fallback. The default is unlimited.

For example, to split the multiply stage's obligations, save the following as
`product-proof.json`. Stage scripts use the `xlsynth-prover` selector and
`Apply`/`Solve` command format. The tactic `SplitOutputs` divides a
stage's ordered mismatch bits in half. The bits follow reference register
order, least-significant bit first, followed on the last stage by the external
output bits. Each child can be split again if it has at least two bits. Every
leaf must have a `Solve` step.

```json
[
  {"selector": ["root"], "command": {"Apply": "SplitOutputs"}},
  {"selector": ["root", "low"], "command": "Solve"},
  {"selector": ["root", "high"], "command": "Solve"}
]
```

```shell
xlsynth-driver stitch-equiv --spec muladd.stitch.toml \
  --netlist muladd.gv --liberty-proto cells.proto \
  --stage-script muladd_cycle0=product-proof.json --jobs 3 --show-proof-plan
```

The command exits zero on proof. A whole-pipeline counterexample exits nonzero
and prints initial register values, cycle inputs, and the disagreeing outputs.
An interrupted stage solve triggers fallback in `auto` mode. In `stages` mode
an interrupted or failed obligation exits nonzero and identifies the stage and
any selected split leaf. An inconclusive whole-pipeline check or an unsupported
input also exits nonzero with a diagnostic.

### `stitch-check-vectors` runs concrete inputs through DSLX and mapped gates

Interprets the behavioral XLS stage functions and simulates the selected mapped
module continuously, starting its registers at zero. Each input row occupies
one clock cycle. For latency `L`, data from row `t` is compared at cycle
`t + L` when its valid transaction survives the intervening synchronous reset
edges. If the wrapper exposes output valid, every defined valid indication is
compared, including bubbles and reset flushes. The checker appends `L` drain
cycles with zero data, input valid low and reset inactive. An empty stream or
a stream with no observable comparisons produces an error.

Supply one of two input sources. `--input-irvals` reads one named record per
line with every external input except the clock, including configured control
ports. Use packed bit values with the port widths declared by the stitch
interface. Entry order within a row is arbitrary. `--random-samples` generates
a reproducible stream, including bubbles and occasional resets. Its last row
has valid asserted and reset inactive so at least one transaction retires.

- `--spec PATH` — Required stitch TOML specification.
- `--netlist PATH` — Required mapped gate-level Verilog.
- `--liberty-proto PATH` — Required Liberty proto for the mapped cells.
- `--module-name NAME` — Mapped top module. Defaults to the stitch wrapper name.
- `--input-irvals PATH` — Named input rows, one per cycle.
- `--random-samples COUNT` — Generate a positive number of input rows.
- `--seed SEED` — Random generator seed. Defaults to 0 in random mode.

```text
{x: bits[8]:42, vin: bits[1]:1, rst_n: bits[1]:1}
{x: bits[8]:17, vin: bits[1]:0, rst_n: bits[1]:1}
```

```sh
xlsynth-driver stitch-check-vectors --spec pipe.toml --netlist pipe.gv \
  --liberty-proto cells.pb --random-samples 256 --seed 42
xlsynth-driver stitch-check-vectors --spec pipe.toml --netlist pipe.gv \
  --liberty-proto cells.pb --input-irvals inputs.irvals
```

Stages and their helpers must have deterministic output bits. The checker
rejects `smulp` and `umulp` because XLS specifies only the sum of the partial
products, while concrete implementations can return different component bits.
A call chain may contain at most 64 functions, counting the stage itself.

A successful run reports how many rows and outputs it checked. A disagreement
reports the first failing cycle, the output's expected and actual values, and
the input rows at the originating and observation cycles. Cycle and row indices
start at zero. Use `stitch-equiv` for a proof covering all permitted traces.

### `dslx-stitch-pipeline`: Stitch DSLX pipeline stages

Stitches the selected DSLX stage functions into a pipeline. By default, the
command emits a Verilog or SystemVerilog module for each stage and a wrapper
that connects them. With `--output-format=block-ir`, it emits a textual XLS IR
package whose top block contains the inlined stage logic and the registers
between stages. The block has a packed input port named for each parameter of the
first stage and drives the packed data output `out`. When a later stage takes
multiple parameters, its first parameter receives the low bits of the preceding
result and each successive parameter receives the next slice. Both formats use
the same stage order, pipeline name, and valid/reset settings.
The generated text goes to stdout and diagnostics go to stderr.

When a `.bx` file declares the pipeline registers and wiring, compile it
with [`bx2ir`](#bx2ir-bx-to-block-ir).

To gate individual interstage register banks, import the built-in DSLX module
`stitch`. A bank can be the whole stage result or a direct member of its
outer struct or tuple. The payload can have an aggregate type. A bank inside
an array, another bank, or a deeper struct or tuple is rejected.

```dslx
import stitch;
type Bank = stitch::Enable<u32>;
struct Decoded { is_mul: bool, add: Bank, mul: Bank }

fn ops_cycle0(is_mul: bool, x: u32, y: u32) -> Decoded {
    Decoded {
        is_mul,
        add: Bank { enabled: !is_mul, data: x + y },
        mul: Bank { enabled: is_mul, data: x * y },
    }
}
fn ops_cycle1(d: Decoded) -> u32 {
    if d.is_mul { d.mul.data } else { d.add.data }
}
```

The payload loads on `enabled`, additionally gated by the current stage valid
when present. The next stage receives the same DSLX type. Stitch carries the
enable bit when downstream logic needs it, including when a stage forwards
the bank to another register layer. In this example both enable flops can be
omitted because the final stage selects by opcode. External inputs and outputs
retain their ordinary packed DSLX values.

Stitch proves that substituting independent arbitrary values into all disabled
payloads preserves the final data output for every transaction. Assertions
and traces see the values held in the physical registers. For example, a
producer writing `{enabled: x, data: x}` always makes the two fields equal
on a fresh write. When `x` goes from 1 to 0, the consumer sees
`{enabled: false, data: true}`, so `assert!(b.data == b.enabled, "fresh")`
can fire even though the final output proof passes. Guard an assertion that
requires fresh data with the bank predicate, for example
`assert!(!b.enabled || b.data, "fresh")` for this producer.

A counterexample reports the input values, bank predicates, and disagreeing
outputs. RTL emission requires XLS array bounds semantics for this proof. Constant-flop validation currently requires unconditional
data registers and rejects pipelines with enabled banks.

Stitch supports the example above, tuple returns with written
member types, and local aliases for those returns. If an imported alias or
generic parameter hides a tuple's members (including a tuple used as the bank
payload), stitch rejects the pipeline and reports the field it could not inspect.
Pipelines that use the marker also reject stage results containing DSLX semantic
sums because stitch cannot inspect their concrete variant payloads.

In four-state simulation, the two RTL paths can differ when reset is unknown
at a rising edge. For example, with active-high reset at `X` and input valid
at `1`, the direct RTL wrapper's conditional expression writes `X` to the
first valid register. The default `block2sv` procedural `if (rst)` takes the
else branch and writes `1`. XLS block IR represents reset as a single bit.

The block IR package retains the stage and helper function definitions. The stitcher
recursively expands ordinary calls in the top block. A call to an FFI function
requires an explicit external instantiation. `block2sv` expands `map` and
`counted_for` operations when preparing the stages for RTL.

Tokens occupy no bits in a packed data port or register. To pack an array
with data bits, the wrapper uses `array_index`, whose result type must be
token-free. A data tuple may include a zero-length array. The pinned XLS
optimizer can reject that array during constant folding even though `block2sv`
can render the package.

Supported flags

- `--spec=<PATH>` – read the shared DSLX stitch specification documented above.
- `--output-format=rtl|block-ir` – select the output format for either a spec or command-line stage selection. Defaults to `rtl`.
- `--use_system_verilog=<BOOL>` – emit SystemVerilog when `true` *(default)* or plain Verilog when `false`.
- `--gate_format=<TEMPLATE>` – Verilog template for `gate!` operations in every selected stage. Overrides `[toolchain.codegen].gate_format`; when neither is set, uses the default XLS gate emission. An empty template restores the XLS default even when the toolchain sets a template.
- `--stages=<CSV>` – comma-separated list of stage function names that determines the pipeline order (overrides the default discovery of `<dslx_top>_cycleN` functions).
- `--output_module_name=<NAME>` – name of the RTL wrapper or top IR block. Required when `--stages` is provided. When `--stages` is omitted, defaults to the value of `--dslx_top`.
- `--array_index_bounds_checking=<BOOL>` – control array index bounds checking for RTL emission. Defaults to `true`, matching XLS IR array index semantics.
- `--validate-no-constant-flops[=<BOOL>]` – prove every registered stage-output bit can take both values before emitting either format. Defaults to `false`. The bare flag enables validation. Interprets the composed stages with zero-valued pipeline inputs, then proves each bit can differ from its observed value for some pipeline input. This includes constants caused by correlations between preceding stage outputs. The final stage is excluded when `--flop_outputs=false`. The check skips input and valid-signal registers. Diagnostics identify the stage, flattened output-bit index, and constant value.

Block IR uses XLS array index semantics. It accepts
`--array_index_bounds_checking=true` and rejects `false`. The
`--use_system_verilog` and `--gate_format` flags require RTL output.
Block IR ignores toolchain codegen settings. The top block and port names
must also be valid XLS IR identifiers. For example, use `clk` as the
clock port name because `clock` is an IR keyword.

The usual DSLX-related options (`--dslx_input_file`, `--dslx_path`, `--dslx_stdlib_path`, `--warnings_as_errors`) are accepted. Entry-point selection is via either `--dslx_top` (implicit discovery) or `--stages` (explicit list) — these are mutually exclusive.

Constant-flop validation follows the emitted wrapper's packed wiring and checks
DSLX data semantics. Custom `--gate_format` templates must preserve those
semantics for the proof to apply to the generated hardware.
Validation requires `--array_index_bounds_checking=true` (the default), so
out-of-range array accesses have the same behavior in the proof and generated
hardware. Assertions do not constrain the proof's input domain or stop baseline
evaluation; they remain unchanged in the generated design.

Proofs across stages and output bits run in batches on the Rayon thread pool,
reusing a SAT solver within each batch. Up to eight solver workers run at once;
large graphs and small bit counts reduce this limit. Set `RAYON_NUM_THREADS`
to limit pool concurrency (`RAYON_NUM_THREADS=1` runs proofs serially).
Diagnostics remain ordered by stage and output bit regardless of scheduling.

Additional semantics:

- `--dslx_top=<NAME>` specifies the *logical* pipeline prefix for implicit stage discovery. Stage
  functions are expected to be named `<NAME>_cycle0`, `<NAME>_cycle1`, … (or
  be provided explicitly via `--stages`). A DSLX function named exactly
  `<NAME>` is **ignored** by this command – only the `_cycleN` stage functions
  participate in stitching. When `--stages` is supplied, `--dslx_top` must not be present; use `--output_module_name` to set the wrapper name.
- Names emitted into the stitched wrapper use a conservative identifier policy:
  selected stage function names, selected stage parameter names,
  `--output_module_name`, and the reset/input-valid/output-valid signal names
  must match `[A-Za-z_][A-Za-z0-9_]*` and must not be Verilog/SystemVerilog
  keywords. This is intentionally the simple intersection of DSLX and
  Verilog/SystemVerilog identifiers, so names containing `$` are rejected even
  though `$` can be legal after the first character in Verilog identifiers.

Examples:

```shell
# Implicit discovery (wrapper name defaults to dslx_top)
xlsynth-driver dslx-stitch-pipeline \
  --dslx_input_file my_design.x \
  --dslx_top foo > foo.sv

# Emit XLS block IR from the shared stitch spec
xlsynth-driver dslx-stitch-pipeline \
  --spec muladd.stitch.toml --output-format=block-ir > muladd.ir
xlsynth-driver block2sv muladd.ir > muladd.sv

# Explicit stages (wrapper name required)
xlsynth-driver dslx-stitch-pipeline \
  --dslx_input_file my_design.x \
  --stages=foo_cycle0,foo_cycle1,foo_cycle2 \
  --output_module_name=foo > foo.sv

# Override gate! emission in each stage (also available via toolchain.codegen.gate_format)
xlsynth-driver dslx-stitch-pipeline \
  --dslx_input_file my_design.x --dslx_top foo \
  --gate_format="assign {output} = {condition} ? {input} : {width}'d0" > foo.sv

# Reject stage registers whose data bits are always constant
xlsynth-driver dslx-stitch-pipeline \
  --dslx_input_file my_design.x --dslx_top foo \
  --validate-no-constant-flops > foo.sv
```

### `dslx-stitch-g8r-pipeline`: Stitch DSLX stages into sequential g8r

Lowers selected DSLX stage functions to combinational g8r logic and connects
each adjacent stage through a register layer in one `SequentialGateFn`. Text
`.g8r` output is written to stdout; use `--bin-out=<PATH>` to also write the
binary `.g8rbin` encoding.

The native pipeline honors the same proved `stitch::Enable<T>` interstage
register banks as the RTL and block-IR outputs.

To map a pipeline whose register boundaries are declared in a `.bx` file,
use [`bx2gv`](#bx2gv-bx-to-mapped-gate-level-netlist).

Stage selection follows `dslx-stitch-pipeline`: use `--dslx_top=<NAME>` to
discover `<NAME>_cycle0`, `<NAME>_cycle1`, ... functions, or use
`--stages=<CSV>` with `--output_design_name=<NAME>` for an explicit order.

Pipeline flags:

- `--spec=<PATH>` - read the shared DSLX stitch specification documented above.
- `--clock_name=<NAME>` - inserted-register clock name, default `clk`.
- `--flop_inputs=<BOOL>` and `--flop_outputs=<BOOL>` - add external register
  layers; both default to `true`.
- `--input_valid_signal=<NAME>` - add a valid pipeline and make each data
  register load-enabled by the current valid bit.
- `--output_valid_signal=<NAME>` - expose the final valid bit; requires
  `--input_valid_signal`.
- `--reset=<NAME>` and `--reset_active_low=<BOOL>` - synchronously clear valid
  registers; reset requires `--input_valid_signal`. Data registers hold/load
  according to valid rather than being reset.

The standard DSLX path flags and the g8r lowering flags accepted by `ir2g8r`
are also accepted. For this command, formal array alias analysis defaults to
off when the driver is built without Bitwuzla.

```shell
xlsynth-driver dslx-stitch-g8r-pipeline \
  --dslx_input_file my_design.x \
  --dslx_top foo > foo.g8r

xlsynth-driver dslx-stitch-g8r-pipeline \
  --dslx_input_file my_design.x \
  --stages=foo_cycle0,foo_cycle1,foo_cycle2 \
  --output_design_name=foo \
  --input_valid_signal=in_valid --output_valid_signal=out_valid \
  --reset=rst --bin-out=foo.g8rbin > foo.g8r
```

### `g8r-stitch-pipeline`: Stitch combinational g8r stages into sequential g8r

Stitches ordered combinational `.g8r` or `.g8rbin` stage designs into one
sequential `SequentialGateFn`. This is the persisted-artifact stitch step used
by `dslx-stitch-g8r-pipeline` after its selected DSLX stages have been lowered
individually.

Each input stage must be clockless and register-free. Adjacent stage outputs
are flattened LSB-first and partitioned across the next stage inputs in their
declared order; this command checks the resulting flat widths, but DSLX-only
checks such as `_cycleN` discovery, parametric-stage rejection, and DSLX type
identity must happen before lowering to g8r.

Positional arguments:

- `<g8r_input_file>...` - ordered input `.g8r` or `.g8rbin` stage files.

Pipeline flags:

- `--output_design_name=<NAME>` - required output sequential g8r design name.
- `--clock_name=<NAME>` - inserted-register clock name, default `clk`.
- `--flop_inputs=<BOOL>` and `--flop_outputs=<BOOL>` - add external register
  layers; both default to `true`.
- `--input_valid_signal=<NAME>` - add a valid pipeline and make each data
  register load-enabled by the current valid bit.
- `--output_valid_signal=<NAME>` - expose the final valid bit; requires
  `--input_valid_signal`.
- `--reset=<NAME>` and `--reset_active_low=<BOOL>` - synchronously clear valid
  registers; reset requires `--input_valid_signal`. Data registers hold/load
  according to valid rather than being reset.
- `--bin-out=<PATH>` - also write the binary `.g8rbin` encoding.

```shell
xlsynth-driver g8r-stitch-pipeline \
  foo_cycle0.g8r foo_cycle1.g8rbin foo_cycle2.g8r \
  --output_design_name=foo \
  --input_valid_signal=in_valid --output_valid_signal=out_valid \
  --reset=rst --bin-out=foo.g8rbin > foo.g8r
```

### `run-verilog-pipeline` *(experimental)*

Runs a synthesized *pipelined* SystemVerilog module through a throw-away, automatically-generated test-bench and prints the value(s) that appear on the data output port(s).

> **Experimental:** This command is a thin wrapper that glues together three separate external facilities – on-the-fly test-bench generation, [`slang`](https://github.com/MikePopoloski/slang) for Verilog/SV parsing, and the `iverilog` + `vvp` simulator pair. It exists purely to *kick the tires* on freshly generated pipelines. **Do not** rely on it for rigorous or long-running verification.
>
> Internally it expects:
>
> 1. One **or more** data input ports (plus optional handshake/reset/clock). When there are several, supply a tuple value on the CLI that matches the port order.
> 1. A free-running clock named `clk` – this port **must** be present in the top‐level module.
> 1. The pipeline source text provided either via **stdin** or as a positional file argument.

Basic usage (latency known a-priori):

```shell
# Create a 1-stage pipeline and immediately simulate it with x = 5
xlsynth-driver dslx2pipeline my_module.x main \
  --pipeline_stages=1 --delay_model=asap7 | \
  xlsynth-driver run-verilog-pipeline --latency=1 bits[32]:5
# Prints:  out: bits[32]:6
```

`run-verilog-pipeline` accepts the SystemVerilog text either **via `stdin`** (pass `-`) or by specifying a *file path* as a second positional argument.

If the pipeline uses *valid* handshake signals the latency can be discovered automatically:

```shell
# Reading Verilog from a file
xlsynth-driver run-verilog-pipeline \
  --input_valid_signal=in_valid \
  --output_valid_signal=out_valid \
  --reset=rst \
  --reset_active_low=false \
  bits[32]:5  pipeline.sv

# Equivalent stdin form
cat pipeline.sv | xlsynth-driver run-verilog-pipeline \
  --input_valid_signal=in_valid \
  --output_valid_signal=out_valid \
  --reset=rst \
  --reset_active_low=false \
  bits[32]:5 -
```

Key flags:

- `--input_valid_signal=<NAME>` Name of the *input-valid* handshake port.
- `--output_valid_signal=<NAME>` Name of the *output-valid* handshake port. If omitted you **must** specify `--latency`.
- `--latency=<CYCLES>` Pipeline latency in cycles when no output-valid handshake is present.
- `--reset=<NAME>` Optional reset signal name; defaults to none.
- `--reset_active_low` Treat the reset as active-low (default is active-high).
- `--waves=<PATH>` Write a VCD dump of the simulation to `PATH`.

Reset sequencing:

When a `--reset` signal is provided the generated test-bench:

1. Drives the reset **active** (respecting `--reset_active_low`) for two rising edges of `clk`.
1. De-asserts the reset and waits one negative edge before applying data inputs / `input_valid`.

This guarantees that the design observes at least one full cycle of reset before valid stimulus arrives.

The positional argument `<INPUT_VALUE>` is an *XLS IR* typed value. For modules with **multiple** data input ports supply a *tuple* whose order matches the port list.

Example with two data inputs (`a`, `b`) each 32-bits wide:

```shell
# Suppose `pipeline.sv` has ports:  clk, a, b, out
xlsynth-driver run-verilog-pipeline --latency=1 '(bits[32]:5, bits[32]:17)' pipeline.sv
# Prints lines like:
#  out: bits[32]:22
```

On success the command prints one line per data output:

```
<port_name>: bits[W]:<VALUE>
```

making it easy to splice into shell pipelines or test scripts.

### `gv-instance-csv`: instance/cell pairs (.csv.gz)

Emits a gzipped CSV with all instance_name,cell_type pairs in a gate-level netlist.

Key flags:

- --input <PATH> (gate-level netlist)
- --output <PATH> (output .csv.gz)

Example usage:

```shell
xlsynth-driver gv-instance-csv \
  --input my_module.gv \
  --output my_module.instances.csv.gz
```

## Toolchain configuration (`xlsynth-toolchain.toml`)

Several subcommands accept a `--toolchain` option that points at a
`xlsynth-toolchain.toml` file. The file *must* define a top-level
`[toolchain]` table and can contain **nested** tables for DSLX- and
code-generation-specific settings:

- `[toolchain]` | `tool_path` | Directory containing the XLS tools (`codegen_main`, `opt_main`, …). |
- `[toolchain.dslx]` | `dslx_stdlib_path` | Path to the DSLX standard library. |
  | | `dslx_path` | *Array* of additional DSLX search paths. |
  | | `warnings_as_errors` | Treat DSLX warnings as hard errors. |
  | | `enable_warnings` / `disable_warnings`| Lists of DSLX warning names to enable / suppress. |
  | `[toolchain.codegen]` | `gate_format` | Template string used for `gate!` macro expansion. |
  | | `assert_format` | Template string used for `assert!` macro expansion. |
  | | `use_system_verilog` | Emit SystemVerilog instead of plain Verilog. |

Only the fields you need must be present. When invoked with
`--toolchain <FILE>` the driver uses these values as defaults for the
corresponding command-line flags.

Example:

```toml
[toolchain]
tool_path = "/path/to/xls/tools"

[toolchain.dslx]
dslx_stdlib_path = "/path/to/dslx/stdlib"
dslx_path         = ["/path/to/extra1", "/path/to/extra2"]
warnings_as_errors = true
enable_warnings    = ["foo", "bar"]
disable_warnings   = ["baz"]

[toolchain.codegen]
gate_format        = "br_gate_buf gated_{output}(.in({input}), .out({output}))"
assert_format      = "`BR_ASSERT({label}, {condition})"
use_system_verilog = true
```

## Removed `type_inference_v2` inputs

V2 type inference is always used. The driver rejects `--type_inference_v2` as an
unknown option on `dslx2ir`, `dslx2pipeline`, `dslx-g8r-stats`,
`dslx2pipeline-eco`, and `dslx-equiv`, regardless of its value. Remove the flag
entirely from scripts.

The `type_inference_v2` key is also rejected in `[toolchain.dslx]` TOML and
`dslx-equiv` prover JSON, including nested plans. Any supplied value produces
an error before conversion or proving; remove the key rather than setting it
to `true`, `false`, or `null`. Serialized prover plans and child commands omit
the option.

For example, use:

```shell
xlsynth-driver dslx2ir --dslx_input_file my_module.x --dslx_top main
```
