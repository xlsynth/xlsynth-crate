# xlsynth-bx-ls

`xlsynth-bx-ls` is a Language Server Protocol server for BX. It checks open
`.bx` documents with the BX frontend and publishes errors and warnings. Editing
an imported BX library rechecks its open dependents using the unsaved text.
Closing the library restores the version on disk. Imported DSLX modules are
read from disk.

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
