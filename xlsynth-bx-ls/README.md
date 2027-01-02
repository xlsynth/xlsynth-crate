# xlsynth-bx-ls

`xlsynth-bx-ls` is a Language Server Protocol server for BX. It checks open
`.bx` documents with the BX frontend and publishes errors and warnings. Editing
an imported BX library rechecks its open dependents using the unsaved text.
Closing the library restores the version on disk. Imported DSLX modules are
read from disk.

## Navigation and documentation

Navigation uses the current editor buffers. For example, hovering over
`valid` in `p.valid` shows `valid: bool` and the field's documentation.
Go to Type Definition on `p` opens `Packet`. Go to Implementation on `p`
or `Packet` lists all of the struct's `impl` blocks in source order, even
when the type comes from an imported BX module.

```bx
/// One transfer.
pub struct Packet {
    /// True when the receiver can read the payload.
    valid: bool,
    payload: u8,
}

/// Check whether the receiver can read this transfer.
pub fn readable(p: Packet) -> bool { p.valid }
```

Use `///` immediately above a declaration for Markdown documentation. A bare
`///` separates paragraphs. Hovers also recognize standalone `/** ... */`
comments where BX permits them and adjacent `//` comments in existing files.
Leave a blank line to keep a comment separate from the declaration.

Navigation uses the checked types of data parameters and `let` bindings
when available. After `let (q, _) = (p, false);`, Go to Type Definition on
`q` opens `Packet`, and hovering over `valid` in `q.valid` shows the same
documentation as in `p.valid`. Go to Definition also follows checked fields
and methods on computed receivers such as `xs[0].valid` and `id(p).ready()`.

Changing an imported signature refreshes both navigation and diagnostics,
even if the caller's text is unchanged. If an edit leaves a body incomplete,
the server can still follow written types and simple initializers in the
parsed part of the file.

Document highlights show the declaration and uses of the selected name
in the current file. For example, selecting `valid` in `p.valid` highlights
the field in `Packet`, but not a field named `valid` in a different struct.
Find References also searches unopened `.bx` files in the background for public
declarations, fields and enum variants. It skips hidden entries, `target` and
`node_modules`. Adding or removing a workspace folder updates both the search
roots and relative import paths.

Document Symbols, folding and selection expansion use the same declaration
boundaries. You can fold multiline declarations, methods and attached
comments. Expand Selection on the field name in `valid: bool` selects the
name, then the field declaration, then the struct, then the whole file.

## Inlay hints

With inlay hints enabled in the editor, this code:

```bx
fn shift(data: u8, amount: u3) -> u8 { data >> amount }
fn read(data: u8) -> u8 {
    let result = shift(data, u3:2);
    result
}
```

shows `: u8` after `result` and `amount:` before `u3:2`. The first argument
already says `data`, so the server doesn't repeat it. Hints don't edit the file.

- Type hints show the checked type of each unannotated `let` name, including
  names in tuples. They're omitted inside parametric definitions so the
  hints don't depend on which callers happen to exist. They're also omitted
  if checking fails, unrolled iterations disagree about the type, or a
  checked type contains a private layout or a raw specialization value
  without a reliable BX spelling.
- Parameter hints follow Go to Definition, including imported functions and
  methods. They skip `_` parameters. A complete call can still show hints
  while editing an unfinished body, provided its target and argument count
  are clear.

## Running the server

Build the executable from the workspace and configure an LSP client to launch
it using stdio for file documents with language ID `bx`:

```sh
cargo build -p xlsynth-bx-ls
```

The debug executable is `target/debug/xlsynth-bx-ls` with Cargo's default
target directory. When using a local libxls override, launch the editor with
the same shared library search path as the compiler. See the
[custom installation instructions](../README.md#installing-in-custom-environments).

Clients can send these optional LSP initialization settings:

```json
{
  "initializationOptions": {
    "importPaths": ["lib", "vendor"],
    "stdlibPath": "xls/dslx/stdlib"
  }
}
```

Relative settings resolve against the containing workspace folder, or the
document directory for a standalone file. BX searches the configured import
directories in order and includes the document directory. Omit `stdlibPath`
to use the bundled DSLX standard library.

The server accepts full-text changes and reports UTF-16 ranges. It requests
workspace file-change notifications for `.bx` and `.x` from clients with dynamic
watcher support. Editing or saving the importing document also refreshes imports
outside the client's watched directories. Compiler warnings appear as warnings
in the editor. A failed check reports the first compiler error. Errors without
a source span are attached to the beginning of the relevant file. If an open
library fails its own check, its local error takes precedence over importer
errors that lack a span in that library.

Live checks cover parsing, import resolution, and typechecking.
Use `bx2ir` for checks performed during lowering, including combinational
cycles, and `bx-test` to run test bodies.

## Adding language server features

Query `xlsynth-bx` for facts about a BX program. If the parser, resolver, or
type checker knows the answer but no API exposes it, add a query to
`xlsynth-bx` rather than reimplementing the language rule in the server.
For example, to find the definition of `ready` in `p.ready()`, ask BX which
method the type checker selected instead of inferring the type of `p` again.

The server manages workspace files and buffer snapshots, chooses which
roots to check, and translates BX results into LSP responses. See
[BX source analysis](../xlsynth-bx/docs/DESIGN.md#source-analysis).
