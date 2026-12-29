# BX frontend design

## Source locations and AST identity

The parser stores each declaration's source location on the AST node.
Cloning or reordering declarations preserves their locations without
keeping a parallel list in sync. `NodeLocation` does not participate in
structural equality or hashing, so parsing the same program with and
without location tracking produces equal trees.

With `parse_module_with_locations`, named declarations, parameters, fields,
variants, `use` leaves and individual `let` bindings carry a `NodeLocation`.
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

### Leading comments

The parser shares a declaration's leading comment between its node and
the source map. `function.location.doc_comment()` returns the normalized
text and original byte range of adjacent `///` or `/** ... */` documentation.
Outer attributes may intervene, but a blank line breaks the association.
The `leading_comment` field also retains ordinary standalone `//` comments
with `is_doc` set to false.
