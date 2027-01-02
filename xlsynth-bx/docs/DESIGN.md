# BX frontend design

## Parsing and type checking

Keep the grammar as close to LL(1) as practical. Prefer productions that
the parser can choose from the next token. When alternatives share a
prefix, parse it once and decide at the first token that distinguishes
them. Avoid looking up a declaration or trying several parses just to
decide whether an operation is legal.

For example, `f(x)`, `f<>(x)` and `f::<>(x)` all supply zero parametric
arguments. They use the same operand grammar and produce the same call
node. The type checker resolves the callee in the caller's lexical scope,
then checks the operation against that binding. The builtin `map` takes
no explicit parametric arguments, but a user-defined function named
`map` can. In `map(xs, resize<8, 16>)` the arguments belong to `resize`.
The parser still recognizes special operand syntax such as inline
lambdas in `map` and `fold`. Don't extend those branches to check
signatures or decide which binding a call uses.

Some existing DSLX syntax needs more context. In `pair(x < y, z > (w))`,
the comma can separate comparisons or parametric arguments. BX uses
declaration and import information to disambiguate this form. For new
syntax, prefer an explicit marker such as `::` in `x::<y, z>(w)`. If a
choice depends on what a name denotes rather than how tokens group,
preserve the operands and their source locations for the checker. This
also lets editor tools parse an incomplete file without all its imports.

### Lexical bindings

Each name resolves to at most one binding at any lexical position. The
requested operation does not participate in selecting that binding. For
example, in `let chip = chip(data);` the initializer can call the outer
function. After the declaration, `chip` denotes the result, even in callee
position. Calling a non-callable result is an error, not a reason to
resume looking for a function.

Use `ScopedBindings` for local environments. Each pass stores the facts it
has at that point: a grammar hint is not a checked type. A scope mark
lets the pass restore all the facts for a shadowed name together. A walk
of an unselected arm still inherits the nearest binding, even when there
is no concrete value to evaluate. Tables of signatures, inferred types or
hardware state can describe an already selected declaration; they must
not compete to decide which declaration is visible.

Resolve the head of a qualified call before looking up the member. For
example, `extern fn chip::step(x: u8) -> u8;` links a function by its
full name, but a local `chip` still hides that qualifier. Renaming an
already shadowed declaration must not change the meaning of the path.

### Calls in skipped expressions

Separate what a declaration permits from what a particular value can do.
In `fn apply<F: fn(u8) -> u8>(x: u8) -> u8`, the type of `F` is known
before the caller supplies its identity. The declaration of `F` has no
parametric slots of its own. Neither `F` nor a local `let F = u8:0;`
can take `<1>`. Specialization supplies the target for a reference to
the parameter; it does not make the parameter visible again after a
shadowing declaration.

| Check for an ordinary call | Skipped | Selected |
| --- | --- | --- |
| Syntax, names and qualification | Yes | Yes |
| Declaration permits nonempty parametric arguments | Yes | Yes |
| Value is callable | No | Yes |
| Data argument count and types | No | Yes |

For example, with `let f = u8:0;`, a zero-trip `unroll_for!` body may
contain `f(x)` or `f<>(x)` but not `f<1>(x)`. With one trip all three
fail. The same distinction applies to an unselected `const if` arm.

## Source locations and AST identity

The parser stores each declaration's source location on the AST node.
Cloning or reordering declarations preserves their locations without
keeping a parallel list in sync. `NodeLocation` does not participate in
structural equality or hashing, so parsing the same program with and
without location tracking produces equal trees.

With `parse_module_with_locations`, named declarations, parameters, fields,
variants, `use` leaves, individual `let` bindings and the selectors of field
accesses and method calls carry a `NodeLocation`.
For example, `function.location.as_ref()` gives the original UTF-8 byte
ranges of the name (`name`) and the whole declaration (`extent`). It returns
`None` when tracking is off or the node has no source declaration.

### One location per binding

```text
let Packet { payload: data, valid } = p;
let data = transform(data);
```

The first `let` introduces two locals, so its range alone cannot distinguish
`data` from `valid`. The second `let` shadows `data`, so spelling alone
cannot distinguish the two bindings either.

Each named `let` binding has a `BindingName` that points to its own token:
`data` (not the field label `payload`) and `valid` in the first statement,
and the left-hand `data` in the second. Neither `_` nor `..` introduces a
binding.

Import qualification and type inference preserve the original `BindingName`
rather than reconstructing it from a string. The checker also carries the
binding along when it projects fields in struct declaration order, which
can differ from the order in the pattern.

### What stays in the source map

The AST does not preserve every detail of the written syntax. For example,
methods on the same type can come from separate `impl` blocks. The file's
`SourceMap` records those blocks, lexical scopes, initializer boundaries
and selector relationships. It records syntax, not which declaration a
use resolves to.

Token indices are local to one source snapshot. In the map from the same
parse, a `let` binding's `name_token` indexes `declarations`. A `use` leaf's
`name_token` indexes `uses`, which gives the original path even when the
local name is an alias.

On a syntax error, `LocationError` retains the map for the parsed prefix
even though there is no complete AST. A lexer error leaves no token
stream or map.

### File-local name resolution

`SourceBindings::from_bx` and `from_dslx` index the original text and the
source map of an existing parse, including a parsed prefix. A byte lookup
(`name_at`) or spelling search (`occurrences`) returns borrowed `NameRef`s.
They compare by parse identity and token, not by spelling or byte offset.

To defer indexing a BX root or import, pass its parse to
`BindingSource::from_bx`. This releases the module's bodies but keeps
the original source map and the `use` paths with their locations and
comments. On a syntax error, the map still records completed imports.
The language server stores this compact input and calls `bindings(text)`
with the same revision only when a request needs the file.

For a file without an existing parse, `SourceBindings::parse(path, text)`
uses a DSLX outline for `.x` files and the BX parser otherwise. It does
not read files or resolve imports. A standalone parse cannot replace an
analysis's parse: imported signatures can affect the grammar, and checked
facts belong to the original parse.

For `use packets as bus;`, both `packets` and `bus` refer to the local
import named `bus`. For `p.ready()`, the file-local query can identify
`p` as the receiver, but it cannot choose a method. The caller supplies
the checking root for import resolution and checked member selections.
The language server owns presentation roles such as document symbol kinds.

Once the caller has a type declaration, its `NameRef` can look up a
field or enum variant with `declared_member`, or a method with
`declared_method`. A field and method can have the same name. Methods
from separate impls are indexed on the struct. A method's `declaring_type()`
returns that struct, while its parent in the source map is the written impl.

For `let q: wire::Packet = make();`, `q.written_type()` points to the
written `Packet`, not its definition. For `let q = make();`,
`q.initializer_name()` points to `make`. Neither query assigns a whole
pattern's type or initializer to an individual destructured binding.
These links also work on parsed prefixes; they do not infer types or
override checked member selections.

### Written declarations

`SourceBindings::items()` visits module declarations in source order.
Each `DeclarationRef` borrows its name, signature and leading comment from
the original parse. `NameRef::declaration()` also works for local bindings,
but does not resolve uses. The same queries work on a parsed prefix.

Iteration and lookup answer different questions. Two `impl Packet` blocks
are separate items with their own `children()`, even though both contribute
methods to `Packet`. On the struct declaration, `NameRef::implementations()`
returns both blocks in source order, including any without methods.
Duplicate fields remain separate in the written order.
Parameters and locals are not members. The language server maps these
source forms to document symbols and formats signatures for hover.

### Leading comments

The parser shares a declaration's leading comment between its node and
the source map. `function.location.doc_comment()` returns the normalized
text and original byte range of adjacent `///` or `/** ... */` documentation.
Outer attributes may intervene, but a blank line breaks the association.
The `leading_comment` field also retains ordinary standalone `//` comments
with `is_doc` set to false.

## Source analysis

`analyze_source(source, path, options, overlays)` analyzes one root and
its imports. The caller supplies the root text and any in-memory BX
files that should override disk contents. The returned `SourceAnalysis`
owns the parsed syntax, diagnostics, import observations and `SemanticFacts`
for that check. A failed check keeps the available syntax and diagnostics
but publishes no semantic facts.

`SourceAnalysis::into_binding_sources()` consumes the analysis when the
client needs queries but not module bodies. The client can handle the
diagnostics and dependencies immediately and keep the `CheckedBindingSources`
for later. These pair the root and imported binding inputs with the facts
and import observations from that same check. The language server uses
`into_binding_sources_with` to wrap each available input in its own lazy
cache without building an index during checking.

The caller retains the root text. Each imported BX file carries the exact
text that its byte offsets refer to, even if a lexer error left it without
a binding source. This lets the server render diagnostic ranges without
rereading a file that may have changed since the check. Navigation still
compares the current text with this revision before reusing a disk import.

`SourceResolver` can also resolve an import without checking a body.
It takes the root path at lookup time, so the same resolver can answer
queries for different roots. The root need not appear in the overlays.
Analysis, standalone lookup and the BX CLI all search the root's directory
after the configured paths unless it is already in the search order.

BX resolves names in one analysis at a time and can combine reference
matches for a file across analyses. The language server owns buffer
versions, decides which roots to recheck or search, and translates source
byte ranges to LSP positions.

### Definition queries in one root

`SourceQueries` follows a `NameRef` across files using one root's
`SemanticFacts` and a `SourceProvider`. The provider supplies immutable
files, resolves imports in that root's search path and reports whether
the inputs are still current. Passing `None` for the facts uses only source
syntax.

BX verifies the path and original source map at both ends of a checked
link. Two callers can specialize the same library differently, so matching
paths, text and token numbers are not enough. Separate bindings built from
one parse can share its facts. A new parse of the same text can still
answer syntax queries, but cannot inherit the old parse's checked types.
Each file's facts hold a weak reference to its source map, including files
that only declare types.

For `let q = p.copy();`, `definition_at` on a use of `q` finds the local
binding. `type_definition_at` prefers its checked type. Without that
information it can follow `copy` to the method's return type, including
through an imported alias. The result retains the destination file; its
`name()` borrows from that parse. An import of a whole module has a file
but no declared name or type definition.

`SourceQueries::references_in_file` uses the same root to match the
declaration and its uses in the current file. For a whole module it matches
the local import binding instead. In `use packets as bus;`, selecting
`packets` or `bus` highlights both names and uses of that alias.

### Checked binding types and member selections

The checker records data parameters from the resolved signature when it
starts checking a concrete function or block body. For example, in
`fn ready<T>(p: T) -> bool { let q = p; p.valid && q.valid }`, checking
`ready<Packet>` gives both `p` and `q` the type `Packet`. Recording the
parameters with the body, rather than during signature inference, keeps
them subject to the same rules as local bindings.

The checker records each `let` name when it enters scope. At that point
it has projected each field of a destructuring pattern, but it has not
lost the connection to the written name. Walking the lowered statements
instead would miss bindings that became constants or aliases.

For either kind of binding, use `analysis.facts.binding_type(file, name_token)`
with the root path or a key from `analysis.imports` and the declaration token
from that file's source map. The result belongs to this check, not just to
the file: different roots can instantiate the same library with different
types.

Only committed checks contribute. A private inference pass has its own
observations, including warnings. If the checker tries a constructor and
then retries it with more type information, it discards the first attempt's
local types. A prepared first iteration of `unroll_map!`, a specialized
function body, or a resolved signature can outlive that attempt. The
checker keeps calls made by parametric defaults with the cached signature:
a later caller can reuse it without evaluating those defaults again.

Nested checks share the enclosing attempt's calls, not its file-local
tokens. For example, if a function default constructs `Probe<>`, the
checker may both evaluate a struct default and compute a field width.
An explicit `Probe<true>` can reuse the same layout without using the
default. The checker therefore tracks calls from the fields separately
from those made by the omitted arguments.

Sometimes only a constructor's type is kept. For example, a nested
`S<T, N>` can supply `N` through a default, even though the checker will
revisit its field expressions with the final types. The checker retains
calls from the constructors that supplied missing dimensions, not from
unrelated expressions checked alongside them.

A binding has a single answer only if all its unrolled iterations and
concrete specializations agree. Unchecked bindings and failed checks
provide no answer; the source map remains available independently.

### From a checked type to its declaration

For a parameter or local of a checked BX struct or enum type,
`analysis.facts.binding_type_definition(file, name_token)` returns the type's
declaring file and name token. Clients that already have the checked type
can use `analysis.facts.type_definition(ty)`. A specialized struct keeps
its template's source location, and a type alias resolves to its underlying
type. Clients need not interpret linker names or parse specialization
arguments.

The language server compares the text of disk files before reusing a
parse. A change to an intermediate alias or a DSLX constant can also
invalidate a type without changing either endpoint. Between file
notifications, the server checks import metadata (including missing
candidates) once per root per request. If it detects a change, navigation
falls back to the syntax of the current files. An intermediate edit that
preserves both file size and modification time can go undetected until
the next notification or recheck.

### Member selections

For `xs[0].copy().valid`, both `Expr::MethodCall` and `Expr::Field` carry
the original selector token on their `LocatedName`. The checker records
the selected declaration and result type when it checks the call or
projects the field, under the same commit rules as local bindings. Query
`analysis.facts.member_at(file, selector)` with the token for `copy` or
`valid`. Neither receiver needs a name. The builtin `to_bits()` is not a
method and has no declaration to record.

Declaration and type agreement are independent. If `w` is a `Wrap<T>`
checked with two different packet types, `item` can always refer to
`Wrap.item` but have no single result type. Conversely, `valid` can refer
to two different fields that both have type `bool`. Similarly, if two
implementations of `p.leaf()` both return `Leaf`, Go to Type Definition
can open `Leaf` even though Go to Definition cannot pick a method. A
missing answer on a checked selection denotes disagreement, not permission
to guess from the syntax. Without a checked selection, the server can
still use written types for incomplete edits and imported DSLX records.

### Matching call arguments to parameters

`SourceBindings::calls()` visits callee names in source order. For
`p.add(f(x))`, the argument to `add` spans `f(x)` and the argument to `f`
spans `x`. The parser keeps these byte ranges and the ordered parameter
tokens in the source map, so neither query needs the function bodies.

`SourceQueries::call_arguments` uses `definition_at` to select the callee,
then pairs the written arguments with that declaration's data parameters.
Parametrics, method receivers, clocks and resets don't take slots. In
`fn keep(_: u8, data: u8)`, the discard takes the first slot but only
the second argument has a parameter name to return. Missing signatures,
ambiguous targets and mismatched argument counts yield no matches.

### Find References across checking roots

`DefinitionTarget::reference_scope()` tells a caller where to look. Ordinary
private declarations are file-local. A private method is also file-local,
but an importing check may be the only one that knows the receiver type
at a call. Public declarations, fields and enum variants can have uses in
other files: a public type alias can expose members of a private type.

`target.reference_contexts(selection_root)` starts with the defining file
in the root that resolved the selection. The client supplies two separate
inputs: `add_check` registers a root and its imported paths, while `add_file`
chooses another file to search. Checking a caller can therefore help
resolve a use in a generic body without expanding the search to every
library the caller imports.

`files()` visits each physical file once. The defining file keeps the
selected path; for other files the client supplies paths in preference
order, for example an unsaved buffer before its on-disk alias. Each of
those files starts with its own import search path. `additional()` gives
the other checks to consult, preserving the exact path each check used
even if it reached the file through a symlink. The client verifies that
an import still belongs to its check before using that interpretation.

Before parsing a file, `DefinitionTarget::may_be_referenced_in` can rule
out its text. For parsed files, `reference_candidates` visits possible
references in source order. For example, in
`impl Packet { fn copy(self) -> Self { self } }`, both `Packet` and `Self`
can name the struct. The text filter still works because the impl must
name a struct declared in that file. Candidates need not resolve in the
file's standalone check: an importing check may know more.

`SourceQueries::refers_to` checks one occurrence in one root. The occurrence
must belong to that root's parse of the file, but the target can come from
another check. The declaration must have the same byte range in the same
file with the same text. Token numbers can differ: a DSLX outline splits
`>>` into two tokens where BX sees one. Comparing file and text also
keeps distinct files with identical contents and independently edited
symlink buffers separate.

For a whole file, `target.references_in(&file, include_declaration)`
collects the candidates once. The caller passes each applicable root's
`SourceQueries` and its parse of the file to `ReferenceMatches::consider`.
BX checks that the file and text match before looking up any candidate
in that parse. `names()` returns each match once, in source order, from
the original `file`. The caller can stop early when `is_complete()` is
true: every candidate has matched.

Consider `q.valid` in a generic function `ready<T>`. The library's own check
may not know the type of `q`, but two callers may both instantiate
`ready<Packet>`. Find References checks the occurrence in each applicable
snapshot and reports it once if any resolves it to the requested declaration.
If another root instantiates `ready<Header>`, the same occurrence can also
be a reference to `Header.valid`. This works even when the field and the
generic function are in the same file.

This combines answers from separate checks, not specializations within one
check. A single check that observes conflicting types for a binding still
provides no checked type for it.
