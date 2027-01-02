# xlsynth-bx

BX describes clocked and combinational hardware using blocks, registers, and explicit wiring. Its value language aims to implement a subset of DSLX with the same syntax, type inference, and evaluation rules. For the shared language, see the [DSLX reference manual](https://google.github.io/xls/dslx_reference/).

The Rust frontend parses BX, type-checks it, and adds verified functions and blocks to an XLS IR package. Define a combinational function in the same `.bx` file as its caller, import a DSLX function with `use`, or link an existing IR function with `extern fn`.

```text
fn transform(x: u8) -> u16 {
    let wide = x as u16;
    wide * wide
}

struct ResultPorts {
    data: u16,
    valid: bool,
}

pub block transform_pipe(clk, valid_in: bool, x: u8) -> ResultPorts {
    reg data_q: u16;
    reg valid_q: bool = false;
    if valid_in {
        data_q := transform(x);
    }
    valid_q := valid_in;
    ResultPorts { data: data_q, valid: valid_q }
}
```

Like DSLX, BX reserves `match`, `for`, and `token`. Rename any block ports, parameters, or local bindings that use these names. BX still accepts `in` and `out` as block port names. BX does not support the DSLX `token` type, even in a literal annotation that an outer annotation replaces.

Use `_` to discard a value. For example, `let (_, data) = pair;` keeps only the second field, and `fn keep(_: u8, x: u8) -> u8 { x }` accepts two arguments but ignores the first. Each `_` is independent and introduces no name. It cannot be read, called, used as a type, or used to name a block port. Names such as `_data` are ordinary identifiers.

BX supports concrete bit types, booleans, numeric enums, tuples, named structs, and fixed-size arrays. Bit types of width 1 through 64 have shorthand names `u1` through `u64` and `s1` through `s64`. For width zero or widths above 64, use `uN[width]` or `sN[width]`, as in `uN[0]` or `sN[84]`.

Bit types provide three constants of their own type. `MIN` and `MAX` are
the smallest and largest representable values, and `ZERO` is zero. For
example, `s8::MIN` is −128, `s8::MAX` is 127, and `u8::MAX` is 255.
Use a type alias to access these attributes on `bool` or a bracketed bit
type such as `sN[N]`. For a zero-width alias, all three attributes are zero.

```text
fn at_max<N: u32>(x: sN[N]) -> bool {
    type Word = sN[N];
    x == Word::MAX
}
```

The expression subset includes arithmetic, comparisons, bitwise and logical operations, shifts, concatenation, bit casts, field selection, array indexing, value-producing `if` and `const if` expressions, and width slices such as `word[offset+:u8]`. See the manual’s [width slice examples](https://google.github.io/xls/dslx_reference/#width-slice).

Prefer width slices in new BX code: `x[0+:u22]` makes the result width
explicit and the offset can be computed at runtime. For DSLX compatibility,
put `#[allow(static_slices)]` on the declaration that uses `x[start:limit]`.

```text
#[allow(static_slices)]
fn fields(x: u32) -> (u22, u5, u8) {
    const START = s32:24;
    (x[0:22], x[-5:], x[START:])
}
```

Static slices select bits of an unsigned value. Bit zero is the least
significant bit. The start is inclusive and the limit exclusive.
Both bounds must be compile-time values of the same signed type (by default
`s32`) and fit in a signed 64-bit integer. Omitted bounds default to zero
and the input width, respectively.
Negative bounds count back from the input width, so `x[-5:]` takes the top
five bits. Bounds are clipped to the input; an empty or reversed interval
produces `uN[0]`.

Use `++` to concatenate arrays with the same element type. The result length is the sum of the operand lengths, and the left operand's elements come first. Each operand is typed independently. For example, `[u8:1, u8:2] ++ [u8:3]` produces a `u8[3]`.

Give an array literal its type directly, as in `u8[4]:[1, 2, 3, 4]`. A trailing `...` fills the remaining slots with the last written value, which can be computed at runtime. For example, `u8[4]:[1, x, ...]` produces `[1, x, x, x]`. An enclosing annotation can supply the length too, as in `let lanes: u8[4] = [1, x, ...];`. When passing a filled literal directly to a pure function, put the size on the argument, as in `sum(u8[4]:[1, x, ...])`.

Use `as` to unpack a bit value into a one-dimensional array of bits or to pack the array back into a bit value. The scalar width must equal the element width times the array length. Element zero holds the most significant bits. For example, `u16:0x12ab as u8[2]` gives `[u8:0x12, u8:0xab]`, and casting that array to `u16` gives `0x12ab`. Signed, unsigned, and `bool` elements preserve their bit patterns. The rule also applies to zero-width values and empty arrays.

BX uses the declared signedness in both hardware and constant expressions. For example, `([u4:8, u4:3] as s8) as s16` sign-extends to `-125`. Compiled DSLX hardware agrees. The pinned DSLX bytecode evaluator can lose the signed tag on an array cast and evaluate the same constant as `131`. BX preserves empty-array types in its IR. The pinned XLS IR interpreter and constant-folding pass can fail when they need to materialize an empty array value.

### Block validity

Use `prove_validity!` to specify which input differences a block must
tolerate and which outputs a consumer may observe. For `transform_pipe`
above:

```text
prove_validity!(transform_pipe, {
    x when valid_in,
    out.data when out.valid,
});
```

Write each port rule as `payload when guard`, without an `input` or
`output` prefix. The payload determines the direction: `out` names the
result, and block parameters name inputs.

- `x when valid_in`: on any cycle with `valid_in` low, two copies
  may receive completely different values of `x`. When high, they receive
  the same value. All other inputs, including `valid_in`, must agree.
- `out.data when out.valid`: the copies must produce the same
  `out.valid` every cycle and the same `out.data` whenever `out.valid` is
  high. A consumer must ignore `out.data` otherwise.

Omitting an input rule forces the two copies to receive the same value,
so the proof cannot detect leaks caused by varying that input. Omitting
an output rule requires that output to agree on every cycle. Internal
registers may differ as long as the differences never reach an observable
output, even much later. This does **not** prove that the block produces
a valid result on schedule or computes the right value.

As in `bx-prove-invariant`, observable enum inputs range over their
declared members. When a payload's guard is low, either copy may instead
receive any bit pattern in that payload, including undeclared enum
encodings. This applies to enums inside aggregates without relaxing the
domain of unguarded fields.

Write one declaration per block in its defining file, with at least one
port rule. Paths can select struct fields or tuple indices. An input
guard must be an input. An output guard can be an input or part of the
result. Guards must have type `bool` or `u1`. Payloads cannot overlap or
contain a guard. A block input or register named `out` makes references
to the result ambiguous.

#### What the solver checks

```shell
xlsynth-driver bx-prove-validity transform.bx --top transform_pipe
```

`prepare_validity_proof` builds a two-copy transition for the ordinary
BX invariant runner. Each copy starts with **independent arbitrary**
register values. If the block has synchronous reset, both copies take
one asserted reset edge before cycle 0. Registers without a reset value
still execute their normal load or hold on that edge. Without reset,
cycle 0 observes the independent power-up states directly. Input rules
apply on every edge, including initialization. Later resets are shared
and may occur at any time.

The runner checks output agreement at every sample, starting at cycle 0.
For example, writing invalid data into a register is fine if it is
overwritten before use. Forwarding that data later with a high valid bit
fails the proof. With no reset, even a pipeline that always forwards data
correctly after its first load fails if its uninitialized valid bits can
disagree at cycle 0.

By default the runner proves the port contract directly by k-induction.
It checks the first k samples from initialization, then proves that
agreement for k consecutive samples implies agreement at the next one.
It does not infer register guards or require internal registers to agree.
For a resetless block, a successful first sample already covers every
possible state pair.

In the induction step, BX rules out loops among the preceding
paired states. A shortest counterexample cannot repeat a state pair:
remove the loop and replay the same remaining inputs to fail sooner.
This restriction never applies to initialized traces. Use `--max-depth K`
to change the induction limit (default 16), or `--mode bmc --max-depth K`
to check only the first K samples.

Only a failure from initialization is reported as a counterexample.
An open induction step is inconclusive, not a trace of a reachable bug.
Replay shows both copies with `left_` and `right_` prefixes. Hardware
assertions are checked on both copies, except on reset edges.

#### Optional state lemmas

A long pipeline or stall can hide a mismatch during the induction step.
If the step stays open, increase `--max-depth` or add a `state` rule at
an intermediate stage:

```text
prove_validity!(transform_pipe, {
    x when valid_in,
    out.data when out.valid,
    state data_q when valid_q,
});
```

Register rules require the `state` prefix. This example asks BX to
**prove**, not assume, that the two `valid_q` bits agree and that `data_q`
agrees whenever `valid_q` is high. Both paths must name registers or
register fields. A false explicit lemma is reported at the `state` rule
even if the output would mask the difference. Unlisted registers do not
gain an equality requirement.

#### Scope and IR metadata

The proof covers one selected BX block. Only its own port rules and
explicit state lemmas contribute proof obligations. Flattening does not
assume or prove a child's contract or check that a downstream consumer
respects this block's output masks.

`CheckedBlock::validity` contains the explicit rules in source order.
Each PIR block carries only the lowered declarations in `block.validity`.
These are not proof results. A pass must justify any reliance on them.
`xlsynth_pir::validity::resolve(block, &block.validity)` finds the
corresponding input nodes, register reads and output values. Lowering
splits the outermost result fields into individual output ports. The
generated hardware is unchanged.

Neither PIR text nor XLS-compatible IR stores these rules. To pass them
between tools, save the matching JSON file with the IR.

```shell
xlsynth-driver bx2ir transform.bx --validity-out transform.validity.json > transform.ir
```

Deserialize the file as `xlsynth_pir::validity::ValidityMap` and call
`xlsynth_pir::validity::attach(&mut package, map)` to restore the rules.
A pass that renames or removes signals must update or discard the affected
rules. When PIR flattens a child instance, it renames register-to-register
rules and drops rules that reference the eliminated child ports.

### Pure DSLX builtins

Functions and blocks can call these builtins directly.

| Operations | Builtins |
| --- | --- |
| Bits | `and_reduce`, `or_reduce`, `xor_reduce`, `rev`, `clz`, `ctz`, `bit_slice_update` |
| Encoding and selection | `encode`, `decode<T>`, `one_hot`, `one_hot_sel`, `priority_sel`, `gate!` |
| Extension and multiplication | `signex`, `widening_cast<T>`, `checked_cast<T>`, `smulp`, `umulp` |
| Arrays | `array_rev`, `array_size`, `array_slice`, `zip`, `update`, `map` |
| Typed values and shape queries | `zero!()`, `zero!<T>()`, `all_ones!<T>()`, `bit_count<T>()`, `element_count<T>()` |
| Compile-time values | `ceillog2`, `configured_value_or` |

```text
const WORD_WIDTH = bit_count<u8>();
fn parity_of_reversed(x: uN[WORD_WIDTH]) -> bool { xor_reduce(rev(x)) }
fn set_cell(grid: u8[2][3], row: u32, col: u32, value: u8) -> u8[2][3] {
    update(grid, (row, col), value)
}
```

Use a module constant to put a shape query in a concrete signature dimension, as in `const WIDTH = bit_count<u8>();`.

The `one_hot` priority flag and `ceillog2` operand are compile-time values. When `ceillog2` is a `map` callback, the input array must be known at compile time. `configured_value_or(label, default)` takes a byte-array label and returns its compile-time default in BX. `array_slice(xs, start, witness)` takes the result length from the witness array type and repeats the last source element past the end.

`checked_cast<T>` enforces representability when evaluated as a constant and lowers to the ordinary bits cast in hardware. The two outputs of `umulp` and `smulp` are partial products whose sum is the product truncated to the operand width. Channel and token operations belong to DSLX procs.

### Numeric enums

Declare each member's encoding and refer to it by name in functions and blocks.

```text
pub enum State : u3 { Idle = 0, Busy = 5 }

block controller(clk, start: bool) -> State {
    reg state: State = State::Idle;
    state := match state {
        State::Idle => if start { State::Busy } else { State::Idle },
        State::Busy => State::Idle,
    };
    state
}
```

Members can use constant expressions, including earlier constants and pure local functions. Omitting the underlying type makes BX infer a common bit type from the members. Multiple names can share an encoding. A match covers an enum when it covers every distinct declared encoding. Use a wildcard arm to specify the hardware result for other bit patterns.

Enum types retain their declaration identity in ports, registers, arrays, structs, and function signatures. Compare values of the same enum with `==` or `!=`. Cast to a bit type for arithmetic or ordering, for example `state as u3`. A runtime cast from bits to an enum uses the same bit conversion as compiled DSLX IR. A required compile-time cast from bits needs the enum's exact width and a declared encoding. `zero!<State>()` requires a zero-valued member.

Use public numeric enums from BX or DSLX libraries with `use protocol;` and `protocol::State::Idle`, or `use protocol::State;` and `State::Idle`.

In imported DSLX, cast both enum operands to their backing type before an ordered comparison, for example `(a as u3) < (b as u3)`. The DSLX typechecker reports the invalid operator when BX checks the import.

### Match expressions

Use `match` on a tuple, boolean, numeric enum, or signed or unsigned bit value
in a function or block. Array and struct subjects support a whole-subject
binding or `_`. The first matching arm supplies the result. All arms share a
result type, which can also be an array, tuple, or struct.

```text
fn classify(op: u4) -> (u8, bool) {
    match op {
        0 | 2 => (u8:1, true),
        2..=5 => (u8:2, true),
        _ => (u8:0, false),
    }
}
```

Here `op == 2` selects the first arm. Use `a..b` to exclude the upper endpoint
and `a..=b` to include it. A single scalar pattern can also name a visible
module constant, enum member, or function value parametric. Patterns support literal endpoints, `|`
alternatives, and `_` for any remaining value. The arms must cover the whole
subject type. For example, `true` and `false` cover a boolean without a
wildcard.

Tuple patterns match corresponding fields. Use a scalar pattern or a nested
tuple pattern for each field. A wildcard field accepts any value in that
position. Patterns can supply widths to unsized fields in tuple literals and
conditional branches that return tuple literals. An already inferred value
used as a subject keeps its field types.

```text
fn round_to_even(guard: bool, sticky: bool, odd: bool) -> bool {
    match (guard, sticky) {
        (true, true) => true,
        (true, false) => odd,
        (false, _) => false,
    }
}
```

A fresh name in a tuple pattern binds that field for the arm's result.
Each arm has its own scope, so the same name can select different fields.
Use `..` once per tuple pattern to skip zero or more fields. A fresh name
on its own binds the entire subject. BX reserves names declared elsewhere
in the module, including declarations that follow the match.

```text
fn pick(input: (bool, u8, u8)) -> u8 {
    match input {
        (true, .., last) => last,
        whole => whole.1,
    }
}
```

Each fresh name must be unique within its pattern. BX rejects `(v, v)`,
which DSLX interprets as an equality check. To compare two runtime fields
in BX, bind them separately and write `left == right`. A named scalar
constant can appear more than once in a pattern, as in `(TAG, .., TAG)`.
Arms joined with `|` can use wildcards and constant patterns. A visible
constant in a tuple pattern continues to match its value.
In BX, a field bound by matching a compile-time tuple can also be used in
an arm's `const_assert!` or `const if`. The pinned DSLX frontend rejects
that direct use.

## Module constants

Declare a value with `const NAME = expression;` or `pub const NAME: Type = expression;`.
Constants are checked and evaluated in declaration order. Later functions, blocks,
and constant initializers can read their concrete values. Parameters and local
bindings can shadow a module constant.

```text
const STEP: u8 = 3;
fn advance(x: u8) -> u8 { x + STEP }
const START = advance(u8:4);

pub block counter(clk) -> u8 {
    reg q: u8 = START;
    q := advance(q);
    q
}
```

Both module and local constants need a concrete type at the declaration.
BX accepts `const STEP = u8:3;` and `const WORDS = [STEP, 2];` because the
initializer fixes the type, including every aggregate element. For
`const WORDS: u8[2] = [1, 2];` the annotation supplies the missing width.
Unlike a `let`, a `const` cannot take its type from a later use or default
to the minimum width of an integer literal. If inference cannot establish
the type on its first pass, write the type explicitly. This includes
constants nested inside type dimensions, parametric arguments and static
slice bounds, which BX may check out of source order.

BX accepts `const FLAG = 0 || 1;` because logical OR fixes the result
to `bool`. The pinned DSLX frontend requires an annotation here. Bitwise
OR leaves the width open, so `const MASK = 0 | 1;` needs a type in both.

BX evaluates pure value expressions and calls to earlier local functions,
including value-parametric specializations, within its compile-time work limit.
Evaluation follows the dependencies of the result. For example, an
out-of-bounds access in an unused helper binding can
go unevaluated in BX even when DSLX reports a constexpr error. Module constants
and register initializers can also call public, pure DSLX functions with
compile-time arguments. For example, after `use config;`, a block can write
`reg q: u8 = config::initial_value();`. DSLX evaluates the imported helper
using its own constexpr rules. Extern calls require runtime evaluation.

### Bindings in compile-time expressions

Use `const`, not `let`, to name a value that a type expression, a static
slice or range bound, a `const` initializer, a `const_assert!` predicate, a
`const if` condition, or a `const match` subject will read. BX checks this rule before
folding, even when a `let` has a literal initializer. By convention, name
constants in `SHOUTY_CAPS`. In a block, use value parametrics, module
constants, or write the expression directly.

```text
fn fill<N: u32>(x: u8) -> u8[N] {
    const LEN = N;
    const_assert!(LEN > 0);
    type Row = u8[LEN];
    Row:[x, ...]
}
```

This rule concerns values read from the surrounding scope. A temporary
inside the expression, as in `const_assert!({ let n = u32:3; n > 0 });`,
is fine. So is `array_size(xs)` on a let-bound array: it reads the declared
shape, not the array's value. A selected branch can still use runtime data.

For DSLX compatibility, put `#[allow(local_let_as_const)]` on the declaration
containing the use. This permits a local `let` only when BX can evaluate its
value at compile time. The allowance does not extend to callers or callees.
On tests and invariants, put the allowance before `#[test]`, `#[quickcheck]`,
or `#[invariant]`. Module-level bindings still require `const`.

### Compile-time conditionals

`const if` selects a function or block expression at compile time.

- BX parses both arms. Even a skipped arm must use valid syntax and refer to
  names visible in its lexical scope. A nonempty list of parametric
  arguments requires a declaration that accepts them. For example, with
  `let f = u8:0;`, a skipped arm can contain `f(x)` or `f<>(x)`, but not
  `f<1>(x)`. For a known struct, BX also rejects
  unknown or duplicate field names and checks that a
  constructor without a splat supplies every field.
- For each set of parametric bindings, BX evaluates the predicate as a
  compile-time `bool`. It typechecks and evaluates an `else if` predicate only
  when all preceding predicates were false. Omitting the final `else` gives
  that path the value `()`.
- Only the selected arm must typecheck for those bindings. It supplies the
  result type and emits IR, and its value can depend on runtime inputs.
  The skipped arm contributes no IR and its expressions are never evaluated.

For example, `const if true { u8:7 } else { u8:1 + u16:1 }` produces
`u8:7` even though the skipped addition has incompatible widths. Replacing
the addition with an undeclared name is an error. The pinned DSLX sources show
how the conditional is processed by the [parser](https://github.com/xlsynth/xlsynth/blob/v0.67.0/xls/dslx/frontend/parser.cc#L1554-L1597),
[typechecker](https://github.com/xlsynth/xlsynth/blob/v0.67.0/xls/dslx/type_system_v2/inference_table_converter_impl.cc#L473-L491),
and [IR converter](https://github.com/xlsynth/xlsynth/blob/v0.67.0/xls/dslx/ir_convert/function_converter.cc#L6006-L6020).

```text
block stage<T, BYPASS: bool>(clk, data: T) -> T {
    reg held: T = zero!();
    held := data;
    const if BYPASS { data } else { held }
}
```

For `stage<false>(data)`, the output comes directly from the register.
A deferred wire can feed `data` from this output without creating a same-cycle
dependency. For `stage<true>(data)`, the output comes directly from the input,
so that feedback would form a combinational cycle. An ordinary `if` emits a
runtime select whose dependencies include both arms.

`const match` selects among several expressions using a compile-time
subject. For example, each call to `extend` below picks an arm based on
its result width, while `x` is still a runtime input.

```text
fn extend<N: u32>(x: u8) -> uN[N] {
    const match N {
        8 => x,
        16 => x ++ x,
        24 => x ++ x ++ x,
    }
}
```

The subject must be computable using only compile-time inputs. For example,
`const match { let _ = x; true } { ... }` reads `x` and requires it to be
known at compile time, even though the subject returns `true`.

The patterns use the same syntax and name-binding rules as an ordinary BX
`match`. BX checks each pattern against the subject type and selects the first
matching arm in source order. A wildcard is optional. Here `extend<16>(x)`
returns a `u16`, and `extend<32>(x)` fails because no arm matches.
Only the selected arm supplies the result type and emits IR. Names in every
arm must resolve. Tuple patterns can bind compile-time values for use in that
arm, including as type dimensions. Blocks can use `const match` in value
expressions such as register initializers and outputs.

### Compile-time assertions

Use `const_assert!(predicate);` at module scope, inside a pure function, or
as a statement directly in a block body to require a Boolean constexpr to be
true. A module assertion can use earlier constants and pure BX helpers.
Parametric functions and blocks check their assertions at each concrete
specialization.

```text
const LANES = u32:4;
const_assert!(LANES > u32:0);

fn widen<N: u32>(x: uN[N]) -> u16 {
    const_assert!(N <= u32:16);
    x as u16
}
```

Here `widen(u8:1)` compiles, while `widen(u32:1)` fails at the assertion.
BX also checks assertions in untaken arms of ordinary `if` and `match`
expressions. A predicate that depends on runtime data is a compile error.
When a predicate calls a BX helper,
DSLX constexpr rules require the initializers on the helper's selected path to
evaluate successfully, including an array read whose result is discarded.
A successful assertion emits no hardware.

BX can evaluate a counted loop with constant inputs directly in an assertion.
For a match with constant inputs it executes the selected arm, so an invalid
array read in a helper called only by an untaken arm does not fail the
assertion. The DSLX typechecker can reject both forms in a direct predicate,
even when it accepts the same expression inside a constexpr helper.

### Runtime assertions in blocks

Write `assert!(predicate, "label");` in an ordinary block to check a
`bool` computed from inputs, registers, or local values. The required label
names the assertion in Block IR and generated SystemVerilog. Choose a name
unique within the block, such as `reserved_payload`. It must start with an
ASCII letter or underscore and contain only ASCII letters, digits, and
underscores. SystemVerilog keywords are reserved.
A trailing comma after the label is optional. Failures report the BX line
and column and include the source filename when available.

```text
block capture(clk, valid: bool, payload: u8) -> u8 {
    reg q: u8 = u8:0;
    if valid {
        assert!(payload != u8:255, "reserved_payload");
        q := payload;
    }
    q
}
```

On a rising edge, `capture` checks the incoming payload only when `valid`
is true and reset is inactive. Predicates that read a register see its
pre-edge value. BX emits a native Block IR assertion. In SystemVerilog, a
clocked block uses `assert property`, and a clockless block uses `assert final`
in `always_comb` so its signals can settle. The generated checks skip unknown predicates
and are excluded when `SYNTHESIS` is defined.

The stock XLS v0.63.0 emitter also reserves the module name and names it
generates for internal signals, such as `xs_unflattened` for an array port
named `xs`. Using one of those as a label works with `block2sv` but can fail
with the stock emitter.

A block can also call a [BX helper that asserts](#unit-tests). Its checks
become block assertions with the same guard and reset behavior as checks
written in the block. A standalone call such as `check(x);` is equivalent
to `let _ = check(x);`. In `if valid { checked(x) } else { x }`,
the helper's checks are inactive when `valid` is false. BX inlines only
the calls and loop iterations needed to expose these checks in Block IR.
This step is limited to 16,777,216 additional IR nodes per package and
takes place before the separate RTL expansion budget applies.

Inside a clocked `bx-test` harness, `tick!()` checks assertions throughout
the DUT hierarchy. Cranelift and PIR include the instance path in block-local
assertion labels, for example `bx_inst_0.counter__1.overflow`. The harness
keeps its `bx_inst_N` names for direct DUT calls. Assertions in linked
functions keep their original labels. A check in the test procedure, whether
written directly or called through a helper, runs when the test reaches that
statement.

### Proving inline block assertions

Use `bx-prove-invariant --top BLOCK` to prove the assertions in an ordinary
block and its children. No `#[invariant]` declaration is needed. For example,
save the following as `counter.bx`.

```text
pub block counter(clk, advance: bool) -> u2 {
    reg count: u2 = 0;
    if advance {
        count := if count == u2:2 { u2:0 } else { count + u2:1 };
    }
    assert!(count < u2:3, "count_in_range");
    count
}
```

```shell
xlsynth-driver bx-prove-invariant counter.bx --top counter --mode=bmc --max-depth 32
xlsynth-driver bx-prove-invariant counter.bx --top counter
```

The first command checks 32 samples after initialization. The second proves
the range for all cycles by induction. Replacing the wraparound update with
`count := count + u2:1;` gives a counterexample at cycle 3. Replay reports the
assertion label, source location, initial register values, and input trace.

With `--top`, add `--assertions count_in_range` to check one label. For a
subset, use a comma-separated list such as
`--assertions hold_drives_grant,held_masks_priority_update` on the grant holder
below. Each label selects every matching instance, including child blocks.
Use the source label (`selected`) even when replay reports
`child__1__selected` for the second instance of `child`. Empty or unknown
labels are errors. Unselected assertions are neither checked nor assumed
during induction. Omitting the flag checks all assertions, including unlabeled
assertions in linked IR.

The prover checks the assertions together using fresh legal inputs each cycle.
It samples pre-edge values, respects statement guards, and skips assertions
on reset edges. Registers without a reset value can start with arbitrary bits.
For a clockless block the check covers all legal input combinations. A direct
proof requires an assertion or an array access marked `assumed_in_bounds`.
For marked accesses the prover also compares ordinary data outputs and
committed registers. For a parametric design, select a
concrete wrapper such as the
[three-requester grant holder](../xlsynth-bx-stdlib/tests/arb_grant_hold_assertions.bx).
From the workspace root, run the following command with `--top grant_holder_3`
for unrestricted upstream grants. Use `--top checked_grant_holder` to also
prove one-hot-or-zero grants and capture behavior under one-hot-or-zero stimulus.

```shell
xlsynth-driver bx-prove-invariant xlsynth-bx-stdlib/tests/arb_grant_hold_assertions.bx \
    --dslx-path xlsynth-bx-stdlib/modules --top grant_holder_3
```

The [round-robin arbiter](../xlsynth-bx-stdlib/modules/arb_rr_block.bx)
illustrates why proving assertions together helps. The internal assertion
`last_grant_one_hot` establishes that the priority register has exactly one
set bit. Induction can then exclude unreachable priority values when proving
the grant checks. The prover also has to establish and preserve that register
assertion.

```shell
xlsynth-driver bx-prove-invariant xlsynth-bx-stdlib/tests/arb_rr_invariant.bx \
    --dslx-path xlsynth-bx-stdlib/modules --top round_robin_3
```

An existing `#[invariant]` also checks inline assertions in the blocks it
instantiates. Use this form to constrain stimulus or supply helper lemmas.
The assertions are proof obligations. The induction step can rely on them
only for earlier samples in its hypothesis.

### Constants in concrete dimensions

Use an earlier `u32` constant as a bit width or array length in a concrete type.
Here `LANES` also bounds the traversal of the array.

```text
const WIDTH = u32:12;
const LANES = u32:4;
fn sum(xs: uN[WIDTH][LANES]) -> uN[WIDTH] {
    for (i, acc) in u32:0..LANES { acc + xs[i] }(uN[WIDTH]:0)
}
```

Widths can also appear in `bits[WIDTH]`, `sN[WIDTH]`, and
`xN[SIGNED][WIDTH]`. Use a `bool` or `u1` constant for `SIGNED`. For a
computed width or length, use a constexpr expression directly, as in
`uN[config::width()]`, or name it once with `const WIDTH = config::width();`.
A public BX or DSLX library constant can be qualified, as in `u8[packet::LANES]`.

## Module-level type aliases

Use `type` to give a concrete type another name. Mark an alias `pub` to export
it from a `.bx` library.

```text
// bus.bx
const LANES = u32:4;
type Lane = u8;
pub type Payload = Lane[LANES];
```

```text
// consumer.bx
use bus::Payload;
fn last(x: Payload) -> u8 { x[3] }
```

`Payload` and `u8[4]` are interchangeable. An alias for a struct or enum
preserves the original declaration's identity, including the arguments of a
concrete struct specialization. Two different structs with identical fields
remain distinct. The alias's dimensions and names resolve in the module that
declares it, so callers can use a public alias whose definition mentions
private declarations.

The same import syntax works for a public concrete alias in a `.x` library.
For example, a DSLX library can export `pub type Sample = (Hidden, bool);`
and BX can pass a `Sample` between imported functions while `Hidden` stays
private to the library.

Declare an alias before another alias or function that uses it. Under BX's
default declaration-order rules a block can use a later alias in a type
annotation. Enum member expressions such as `Mode::Idle` require `Mode` to be
in scope at the block declaration.

## Native parametric structs

A BX struct can declare compile-time value parameters of any concrete BX
value type, including booleans, signed or unsigned integers, enums, tuples,
arrays, and records. For example, a boolean can select the signedness of a
field. Constructing `Word` from an `s8` field infers `Word<true>`.

```text
struct Word<S: bool> { x: xN[S][8] }

fn is_negative(x: s8) -> bool {
    let word = Word { x };
    word.x < s8:0
}
```

Integer parameters can determine field widths, array lengths, and nested
struct arguments.

```text
struct Packet<N: u32, M: u32 = {N + u32:1}> {
    data: uN[N],
    tags: u8[M],
}

fn invert<N: u32, M: u32>(packet: Packet<N, M>) -> Packet<N, M> {
    Packet { data: !packet.data, tags: packet.tags }
}

fn make(data: u8, tags: u8[9]) -> Packet<8> {
    Packet { data: data, tags: tags }
}
```

Supply an explicit prefix of arguments in a type annotation or constructor.
Arguments can be literals, names, or braced compile-time expressions. An
untyped literal takes the parameter's declared type. Parameter types and
defaults can refer to earlier bindings. A constructor can infer omitted arguments
from its expected type or from the types of its field values. Every binding
contributes to the struct's type identity, including bindings that do not
affect its layout. Declare a template before referring to it in another type.
Declare the struct `pub` to use it from another BX module.

BX also accepts the turbofish spelling `Packet::<8>` in a type annotation
or constructor. Calls can use the same syntax, as in `invert::<8, 9>(packet)`.
Struct arguments that depend on an inferred block type parameter can appear
in the block body.

### Type parameters on structs

Declare a type parameter with `<T>` or `<T: type>`. A type application such as
`FlowOut<Packet>` supplies a type for each parameter. A struct can interleave type parameters and value parametrics.

```text
struct FlowOut<T> { pop_valid: bool, pop_data: T }
struct Packet { tag: u8, words: u32[2] }

block flow_result<T>(clk, valid: bool, data: T) -> FlowOut<T> {
    reg valid_q: bool = false;
    reg data_q: T = zero!<T>();
    valid_q := valid;
    if valid { data_q := data; }
    FlowOut { pop_valid: valid_q, pop_data: data_q }
}

pub block packet_stage(clk, valid: bool, packet: Packet) -> FlowOut<Packet> {
    let stage = flow_result(valid, packet);
    stage
}
```

The call binds `T` to `Packet`. The result type supplies the type argument for
the `FlowOut` literal. A literal can also supply it explicitly, as in
`FlowOut::<T> { pop_valid: valid_q, pop_data: data_q }`. With no concrete
expected type, a constructor can infer its arguments from typed fields. Give
a numeric literal a type annotation when it supplies a type argument.

Each specialization exposes `pop_valid` and `pop_data` as named output ports.
Here `pop_data` is one port of type `Packet`. A caller can read its fields with
expressions such as `stage.pop_data.tag`.

### Mixed type and value parameters

Use a type parameter for an element's type and a value parametric for its
count. Explicit arguments follow declaration order, including when a value
parameter comes before a type parameter.

```text
struct Lanes<T, N: u32> { data: T[N], valid: bool }

fn make<T, N: u32>(data: T[N]) -> Lanes<T, N> {
    Lanes { data, valid: true }
}
```

For `data: u16[4]`, the constructor infers `Lanes<u16, 4>`. You can
supply the arguments directly with `Lanes::<u16, 4> { data, valid: true }`
or supply a prefix with `Lanes<u16> { data, valid: true }`. A value
parameter's type or default can use earlier bindings, as in
`struct Stamp<N: u32, T, Init: T> { data: T[N] }`. Every binding
participates in type identity, even when it does not appear in a field.

### Packing a struct with ToBits

Put `#[derive(ToBits)]` on a struct to give its values a `.to_bits()` method.
It concatenates fields in declaration order, with the first field at the
most-significant end and no padding.

```text
#[derive(ToBits)]
struct Header { kind: u3, urgent: bool, tag: u4 }

const H = Header { kind: u3:5, urgent: true, tag: u4:2 };
const_assert!(H.to_bits() == u8:0xb2);
```

Tuples and arrays pack in ascending index order. Signed bits and enums keep
their bit patterns. Nested structs can derive `ToBits` too. Empty fields
contribute zero bits, and an entirely empty layout yields `uN[0]`. The
result width follows the concrete field types of each struct specialization.
A field named `to_bits` remains accessible as `value.to_bits`, and conflicts
with a call to the derived method.

Use `map(headers, Header::to_bits)` to pack an array of headers. BX accepts
this callback immediately after the struct declaration. For compatibility
with the pinned DSLX compiler, call `.to_bits()` on a concrete receiver
before using the named callback so the compiler has created the method.

BX recognizes the derive on structs from both `.bx` and `.x` modules. To
use a handwritten DSLX `to_bits` implementation, call an exported DSLX
function that invokes the method.

### Unpacking a struct with FromBits

Put `#[derive(FromBits)]` on a struct to unpack an unsigned value with
exactly `bit_count<Self>()` bits. You can derive either conversion alone
or list both in one attribute.

```text
#[derive(ToBits, FromBits)]
struct Header { kind: u3, urgent: bool, tag: u4 }

const H = Header::from_bits(u8:0xb2);
const_assert!(H == Header { kind: 5, urgent: true, tag: 2 });
const_assert!(H.to_bits() == u8:0xb2);
```

The decoder reads fields from the most significant end in the same order
as `to_bits()`. For a parametric struct, use a concrete type such as
`Word<8>::from_bits(x)`. Use `map(bytes, Header::from_bits)` to decode an
array. A field named `from_bits` can be read normally but conflicts with
the derived function.

Every input must decode to a valid value. Each enum in the target type,
including inside tuples, arrays and nested structs, must cover every bit
pattern. For example, a `u2` enum needs four distinct encodings. Aliases
for the same encoding count once. When both derives are listed, the first
call to either conversion checks enum coverage. To pack a struct with
sparse enums, derive `ToBits` alone.

Each nested struct that the decoder constructs must also derive
`FromBits`. BX recognizes the derive on imported `.bx` structs and on
`.x` declarations that list only the builtin bit conversions. The pinned
DSLX compiler cannot yet derive `FromBits` inside DSLX code. To use a
handwritten DSLX decoder from BX, call an exported DSLX wrapper function.

### Driving a BX block from Rust

A BX testbench can name a field like `bus.requests[1].tag`. After lowering,
IR knows the tuple positions and widths but not the field names. Generate
the Rust interface from the checked BX block, before lowering.

For example, the [exchange block](tests/rust_bindings.rs) has this input:

```text
pub struct Request { tag: u3, delta: s5, payload: uN[67] }
pub struct Bus { valid: u2, requests: Request[2] }
```

In `build.rs`, use `xlsynth-bx` as a build dependency:

```rust,no_run
# fn main() -> Result<(), Box<dyn std::error::Error>> {
use xlsynth_bx::{ImportOptions, check_source_with_options, emit_rust_bindings};

println!("cargo:rerun-if-changed=exchange.bx");
let source = std::fs::read_to_string("exchange.bx")?;
let module = check_source_with_options(&source, &ImportOptions::default())?;
let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
std::fs::write(out.join("exchange.rs"), emit_rust_bindings(&module, "exchange")?)?;
# Ok(())
# }
```

Include the generated file in its own module. The client needs
`xlsynth-pir-compiler` and `xlsynth-pir-compiler-runtime`. Given a compiled
`exchange` block and a `Request`, drive the second request like this:

```rust,ignore
mod exchange {
    include!(concat!(env!("OUT_DIR"), "/exchange.rs"));
}

let mut sim = exchange::Simulation::new(&block, RegisterInit::AllZeros)?;
sim.inputs.bus.requests[1] = request;
sim.inputs.bus.valid.set(1);
sim.tick()?;
assert_eq!(sim.outputs()?.selected.tag, request.tag);
sim.inputs.bus.valid.clear(1);
```

The clock is implicit. Inputs, including any reset pin, start at zero and
hold until changed. A tick samples outputs before advancing the registers.
Borrow the last successful sample with `outputs()?` or copy a field to
keep it across ticks.

The generator preserves named structs, fixed-size arrays, booleans, and
nonzero-width signed and unsigned bit vectors. A packed bit vector stays
a bit vector: only a BX array declares an element type and count.
[Struct methods](#struct-methods) run in the compiled block. For example,
Rust drives the two requests and the mask. BX calls `bus.selected()` to
choose which request appears on the output.

### Struct updates

Use `..base` at the end of a struct literal to copy fields that the literal
doesn't specify. Place `..base` after any explicit fields, with no trailing
comma. The base expression is evaluated once and must have the same nominal
struct type as the literal. The base can supply omitted type and value
parameters, including the suffix of a mixed argument list. Explicit arguments
must agree with its specialization.

When the literal supplies every field explicitly, BX emits
`useless_struct_splat` at `..`. To remove the splat, spell out any parametric
arguments that were inferred only from the base.

```text
fn invalidate<T>(previous: FlowOut<T>) -> FlowOut<T> {
    FlowOut { pop_valid: false, ..previous }
}
```

### Struct let patterns

In a function or block, destructure the source by name when wiring fields
into a different struct. The update still takes its defaults from an `Out`:

```text
struct Decoded { opcode: u8, valid: bool }
struct Out { alu_valid: bool, opcode: u8, saved: u8 }

fn wire_up(decoded: Decoded, base: Out) -> Out {
    let Decoded { opcode, valid: alu_valid } = decoded;
    Out { opcode, alu_valid, ..base }
}
```

`opcode` binds the field under its own name; `valid: alu_valid` renames it.
Field order doesn't matter. Adding `tag` to `Decoded` makes this pattern
incomplete: bind it, explicitly ignore it with `tag: _`, or end the pattern
with `..` to allow any unlisted fields. Unlike `..base`, this `..` takes no
value.

The initializer is evaluated once, before any new names enter scope.
As in DSLX, a struct pattern must be the entire left-hand side of a `let`.
Each field binds a name or `_`. To unpack a tuple or struct field, use a
second `let`: `let Packet { header, .. } = p; let (id, _) = header;`
The struct must be the same nominal type, including any explicit arguments;
omitted arguments come from the initializer. For example, both
`let lib::Pair { lo, .. } = p;` and `let lib::Pair<8> { lo, .. } = p;`
can read a `lib::Pair<8>`. Explicit arguments also constrain the initializer:
if `Word<N: u32>` has a `data: uN[N]` field, then
`let Word<8> { data } = Word { data: 1 };` binds `data` as `u8`.

## Defining functions

Write `fn name(parameters) -> ResultType { ... }` or `pub fn` at module scope. Function signatures can include bits, structs, tuples, and arrays. In function type annotations, both `(u8)` and `(u8,)` mean a one-element tuple. In a value expression, write `(x,)` to construct that tuple.

Inside a function, `let` can bind a name, destructure a tuple as in `let (data, valid) = packet;`, or use a [struct pattern](#struct-let-patterns). Braced expressions and `if` arms can introduce their own local bindings. The final expression supplies the result. A function that returns `()` may omit the result annotation and end with a semicolon or an empty body.

In functions and blocks, uses of a local integer literal can determine the
type of its unannotated `let` binding. In this example, `take8(x)` fixes
`x` at `u8` everywhere. The earlier complement therefore produces 254.

```text
fn take8(x: u8) -> u8 { x }
fn example() -> (u16, u8) {
    let x = 1;
    let observed = (!x) as u16;
    (observed, take8(x))
}
```

A second call requiring the same `x` to be `u16` or `s8` is a type error.
Write `x as u16` to request a conversion. Aliases of `x` share its type.
A later `let x = ...` introduces a fresh binding. Exact constraints can
come from annotations, function or block signatures, and typed operands.
When only literal magnitudes constrain an integer, they determine its
minimum width. For source shared with DSLX, writing `let x: u8 = 1;`
makes the intended type explicit in both frontends.

A later use can also supply the result type of a generic factory. For
example, `let z = zero!(); take8(z)` constructs a `u8` zero. The same
rule applies to `let z = cleared();` when `cleared<T>() -> T` returns a
tuple, an array, or a record required by the caller.

In BX, `zero!<>()` and `zero!::<>()` infer the result type just like
`zero!()`. For source shared with DSLX, specify the type as in `zero!<u8>()`.

BX collects these constraints within one concrete function or block.
For a generic DSLX import, DSLX determines the specialized signature. If
that signature supplies the only evidence for a local’s intended width or
signedness, an explicit BX binding type also fixes how earlier uses evaluate.
The same annotation can help when the only use is in a `const if` or
`const match` arm. BX collects constraints from the selected arm when it
can evaluate the selector using known operands and already-checked BX
helper bodies. A selector that needs a new helper specialization can
require an explicit type on the binding used inside the arm.
Use an explicit binding type when its only width constraint comes from
a compile-time arm selected by an individual unrolled iteration's element.

Use `const NAME = expression;` or `const NAME: Type = expression;` inside a
function to require a compile-time value. For example, write
`const W = width();` rather than `let n = width(); const W = n;`.
See [bindings in compile-time expressions](#bindings-in-compile-time-expressions).
In an elaborated scope, an initializer that needs a runtime input is invalid
even when the constant is unused.
Use `type Name = Type;` to give a concrete type a local alias. Each function
specialization resolves its own constants and aliases. For a parametric
struct, supply the bindings needed to make its type concrete, as in
`type Payload = Packet<N>;`.

A callback's declared return type lets BX check uses of a local constant
such as `const W = F();` before selecting an implementation of `F`.
When elaboration needs the callback's actual value, for example to resolve
`type Word = uN[W];`, BX checks the remaining names and finishes checking
the body at each specialization.

```text
fn bump<N: u32>(x: uN[N]) -> uN[N] {
    const WIDTH = N;
    type Word = uN[WIDTH];
    const STEP: Word = 1;
    x + STEP
}
```

Both declarations are visible from the following statement to the end of
the enclosing braces. A nested declaration can shadow an outer name. Its
initializer or aliased type uses the bindings visible before that declaration.

Give a bound integer literal its intended width before passing it to a function.
For a parameter of type `u8`, write `let n: u8 = 1; take(n)` or `take(u8:1)`.
With `let n = 1`, BX infers `u1`. The pinned DSLX typechecker can accept the
wider call, but its interpreter can retain the narrower value and IR conversion
can fail on the mismatched signature.

Define a helper before the functions that call it, as in DSLX. By default, a BX block can call a local function declared anywhere in the file. Calls in value expressions become XLS IR `invoke` nodes. Functions can also call imported DSLX functions and declared externs. Registers, register writes, and child instances belong in blocks. The checker rejects direct and indirect recursion.

### Evaluating a function

Use `xlsynth-driver bx-fn-eval math.bx --top add --input-ir-path inputs.irvals`
to call a function without a block or test harness. For example, with
`fn add(a: u8, b: u8) -> u8 { a + b }`, the record
`{b: bits[8]:22, a: bits[8]:20}` prints `bits[8]:42`. The input file can
instead contain positional tuples such as `(bits[8]:20, bits[8]:22)`.
If any parameter is `_`, use positional tuples and include the discarded arguments.

The entry point must be a concrete free function in the input file. To call
a parametric helper, define a non-parametric wrapper that supplies its
bindings. BX checks the module but only lowers the selected function and
its dependencies. Use `--eval-mode=jit` to compile once with Cranelift
instead of interpreting PIR for each record.

In Rust, use `FunctionEvaluator::prepare` to resolve the function,
`parse_inputs` to bind records by parameter name or position, and
`evaluate` to call it with an argument tuple.

### Struct methods

Use an `impl` block to define combinational helpers on a struct. The first
parameter, `self`, is an immutable value of the enclosing type (`Self`).
Return a new value to update a field.

```text
struct Pos { row: u8, col: u8 }

impl Pos {
    fn next_row(self, stride: u8) -> Self {
        Self { row: self.row + stride, ..self }
    }

    fn is_legal(self) -> bool { self.row < u8:16 && self.col < u8:16 }
}

fn can_advance(pos: Pos, stride: u8) -> bool {
    pos.next_row(stride).is_legal()
}
```

BX resolves the method on the receiver's struct type and passes the
receiver once as the first argument of an ordinary function call. Methods
follow the same purity and declaration order rules as functions. Use
`pub fn` to expose a method to other BX modules.

Declare the struct earlier in the same module. Both the struct and the
method must be non-parametric. The name `to_bits` is reserved for
[`#[derive(ToBits)]`](#packing-a-struct-with-tobits).

### Module declaration order

Put `#![require_define_before_use]` before the first declaration to require
module names to be defined before use throughout a `.bx` file. This includes
block calls, callback arguments, type annotations,
and `use` bindings. Each BX library chooses its own policy. BX resolves names
as usual, then checks the declaration order. For example, if a block's
`rev(x)` resolves to a later function named `rev`, the verifier reports that
function. A forward reference is an error even when warnings are allowed.

```text
#![require_define_before_use]

fn increment(x: u8) -> u8 { x + u8:1 }

pub block counter(clk) -> u8 {
    reg q: u8 = u8:0;
    q := increment(q);
    q
}
```

Moving `increment` below `counter` makes the call an error. Inside a block,
a declared wire can still be read before its driver is connected.

For a register reset value or a loop range bound, use a constant expression that BX can evaluate during checking.

BX emits XLS IR for runtime array operations. For an out-of-range index, IR reads the last element of a nonempty array, and `update` returns the original array. The native DSLX interpreter reports an evaluation error for either operation. The differential tests check both outcomes.

### Compile-time function parameters

#### Type parameters

Pure functions accept explicit and inferred type arguments. Both `fn id<T>(x: T) -> T { x }` and `fn id<T: type>(x: T) -> T { x }` specialize at `id(x)`. The call's data arguments bind types, including element types inside arrays and fields inside tuples. Repeated occurrences must agree on signedness and nominal record identity. `bool` and `u1` are equivalent. Both `id(u8:1)` and `id<u8>(1)` bind `T` to `u8`. An explicit argument can also select a type that appears only in the function body. For example, `fn width<T: type>() -> u32 { bit_count<T>() }` returns 16 at `width<u16>()`.

For `fn width<T: type>(x: T) -> u32 { bit_count<T>() }`, the call
`let v = 5; width(v)` returns 3. The binding supplies its inferred type
`u3`. An inline call `width(5)` needs an explicit type, as in `width<u3>(5)`.
Tuple fields supply their own types. Passing `(x, 7)` to a formal `(A, B)`
with `x: u8` binds `A = u8` and `B = u3`. These bindings can also supply
later defaults such as `W: u32 = {bit_count<B>()}`.

A type parameter can supply a default in its declaration. For example,
`fn id<T: type = u8>(x: T) -> T { x }` gives `id(1)` the type `u8`.
`id<u16>(1)` selects `u16` explicitly. When the caller omits the type,
the input and expected result must agree with the default, so `id(u16:1)`
is a type error. Named map callbacks follow the same rule.

Defaults resolve in the defining function's module and can use earlier
type and value parameters. For example, `fn id<N: u32, T: type = uN[N]>(x: T) -> T { x }`
gives `id<9>(1)` the type `u9`. An explicit type argument resolves in the
caller's scope. Put prerequisite parameters first when writing a chain of
defaults. A value or callback annotation that uses a later defaulted type
needs enough information to resolve that default when BX checks the annotation.

A pure function can also infer a type parameter from the expected result of a call.
For example, `let x: u8 = id(0);` binds `T` to `u8` before checking the literal.
A generic factory needs no data argument when its caller supplies the result type.

```text
struct Packet { data: u8, valid: bool }
fn cleared<T>() -> T { zero!() }

block capture(clk, x: Packet) -> Packet {
    reg q: Packet = cleared();
    q := x;
    q
}
```

Here `Packet` determines the specialization of `cleared`, and its return type
determines the type of `zero!()`. Writing `reg q: Packet = zero!();` directly
works as well. Without a type from context, use `zero!<Packet>()`.

A typed operand can supply the result type in `zero!() == x` or
`cleared() == x`. BX uses the function's declared signature to choose which
operand determines the type. When inference depends on nested calls, an
annotation supplies the context directly, as in `let y: u8 = id(cleared());`.

BX resolves named callbacks in declaration order, using the input types known at that point. In the example below, `xs` and `ys` determine `A`, `B`, and the common array length `N`. BX checks that `join` accepts those element types and infers `R` from its return type.

```text
struct Left { x: u8 }
struct Right { y: u16 }
struct Joined { x: u8, y: u16 }

fn join(a: Left, b: Right) -> Joined { Joined { x: a.x, y: b.y } }

fn zip_with<A, B, R, F: fn(A, B) -> R, N: u32>(xs: A[N], ys: B[N]) -> R[N] {
    for (i, out_array) in u32:0..N {
        update(out_array, i, F(xs[i], ys[i]))
    }(zero!<R[N]>())
}

fn join_rows(xs: Left[3], ys: Right[3]) -> Joined[3] {
    zip_with<join>(xs, ys)
}
```

Supply explicit type, value, and callback arguments in declaration order. A value or callback skips preceding type parameters that the call can infer. For example, `zip_with<join, 3>(xs, ys)` and `zip_with<Left, Right, Joined, join, 3>(xs, ys)` select the same specialization. Explicit types resolve in the caller’s scope, including function-local type aliases. BX emits a concrete IR function for each distinct combination of types, values, and callback identities. For a version of this helper that also accepts empty arrays, use `unroll_for!` in place of `for`. With zero iterations it returns the typed seed.

#### Value parametrics

Declare DSLX value parametrics between angle brackets. Each binding is
available as a constant in the signature and body. Bits, booleans, numeric
enums, and structs can be named directly. For a tuple or array, use a type
alias or an inferred type parameter, as in `fn configured<T, V: T>(x: T) -> T { V }`.

```text
fn resize<N: u32, M: u32 = {N + u32:1}>(x: uN[N]) -> uN[M] {
    x as uN[M]
}

fn widths(x: u8) -> (u9, u16) { (resize(x), resize<8, 16>(x)) }
```

In `resize(x)`, the input width binds `N` to 8 and the default binds `M` to 9.
BX can infer a directly named width or array length (`u32`) and signedness
(`bool`) from data arguments or the expected function result, including tuple
members and array elements. Explicit bindings and declared defaults take precedence.
For example, `xs: xN[S][N][L]` supplies the signedness, element width, and
array length. In a computed dimension such as `uN[N + u32:1]`, supply `N`
explicitly, give it a default, or infer it from another parameter.

Type dimensions must be constexpr. In `fn f<X: u32>() -> uN[X]`, `X` is a
value parametric, so `f<5>()` has a five-bit result. BX rejects
`fn f(x: u32) -> uN[x]` because the width depends on a data input, even if
every caller passes a literal.

Earlier data parameters are in scope in later function and block annotations.
For example, `array_size(flags)` can supply a width because the length is
part of the declared array type. Every value of `flags: bool[4]` gives the
same width of four. The same rule applies to typed lets and local type aliases.

BX allows a nested `let` to shadow a value parametric. The original binding
is visible again after the nested scope ends. When sharing source with DSLX,
give the local a distinct name because DSLX rejects parametric shadowing.

Explicit arguments bind a prefix of the declared parameters in source order.
Use a bare name, number, boolean, or typed literal for a simple argument.
Enclose a computed argument in braces, as in `resize<8, {width + u32:4}>(x)`.
These expressions use the caller's scope and must evaluate at compile time.
Defaults use the function's declaration scope and can depend on earlier
bindings. A binding such as `K: uN[N] = {uN[N]:1}` can use an inferred width
when evaluating its default. Explicit actuals require a binding type that
can be resolved before instantiation, including widths from module constants.
The emitted IR function takes only its data parameters.

Nominal values retain their declared type. For a binding `P: Phase`, pass a
member such as `Phase::Ready`. For `C: Config`, pass a constant of that
struct type or a braced constructor such as `{Config { gain: u8:4 }}`.

#### Callable parameters

Declare callable parameters between angle brackets in the order callers will supply them. Give each callback its argument and result types. As with a local function declaration, omitting the result annotation means `()`. Inside the function body, invoke the parameter directly, pass a unary callback to `map(xs, F)`, or pass a binary callback to `fold(xs, seed, F)` or `rfold(xs, seed, F)`.

```text
fn fold4<F: fn(u16, u16) -> u16>(xs: u16[4], seed: u16) -> u16 {
    fold(xs, seed, F)
}

fn add16(a: u16, b: u16) -> u16 { a + b }

fn sum(xs: u16[4]) -> u16 {
    fold4<add16>(xs, u16:0)
}
```

Each callable argument must directly name a visible non-parametric BX function, a public, pure DSLX function from a `use` declaration, or a declared `extern fn`. For example, `use arithmetic;` lets a caller write `fold4<arithmetic::add16>(xs, seed)`. BX uses the declared callback argument types to resolve an imported DSLX specialization and checks its result type. An extern supplies its BX signature during checking. When lowering into a prelinked package, BX verifies the IR signature and purity of the linked function and its callees. The callback name is resolved at the call site. Names written directly in the template body follow its declaration scope.

Callable parameters can share a declaration with value parametrics. For example,
`apply<N: u32, F: fn(uN[N]) -> uN[N]>` takes the width and the callback in
that order at `apply<8, inc>(x)`. Invoke the callback in the function body.
Defaults and type dimensions can call earlier pure BX functions, including
helpers from imported BX modules. Callable parameters cannot be assigned to a
`let`, returned, or forwarded to another template. Inline lambdas are
available in `map`, `fold`, and `rfold` expressions. Callable parameters are
a BX extension.

### Range expressions

An integer range evaluates to an array in ascending order. Both bounds must
be compile-time values of the same bit type. `lo..hi` excludes `hi`, and
`lo..=hi` includes it. Equal bounds produce an empty array with `..` and a
one-element array with `..=`. A limit below the start is an error.

```text
fn lane_ids<N: u32>() -> u32[N] { 0..N }
fn bytes() -> u8[5] { let xs = 0..5; xs }

const OFFSETS = s8:-1..=s8:1;  // [s8:-1, s8:0, s8:1]
```

Two unsized decimal bounds fix the length without fixing the element type.
For example, `0..5` has five elements and a later use can give them type
`u8`. This works whether you name the range or use it directly, as in
`array_rev(0..5)` with result type `u8[5]` or `map(0..5, |i: u8| i)`.
Both bounds must fit, including the exclusive limit.

Arithmetic can wrap, and the value of a hex or binary literal can depend on
signedness. In those cases the bounds must establish their own type:
`(2 + 2)..u8:5` has one element, while `(2 + 2)..5` is rejected even with
an array annotation. Use `const` to name a bound from an enclosing scope.
You can still bind the range itself with `let`, pass it to a function, or
index it with a runtime value just like another array.

### Map expressions

Use `map(array, function_name)` or `map(array, |element| expression)` in a function or block to transform each element of a nonempty array in order. The callback takes one element, and its return type supplies the output element type. The output has the same length as the input.

```text
fn widen(x: u8) -> u16 { x as u16 }
fn widen_all(xs: u8[4]) -> u16[4] { map(xs, widen) }
```

The builtin `map` infers its input and output element types and array length.
It takes no explicit parametric arguments: `map<>(xs, widen)` is equivalent
to `map(xs, widen)`. Put any explicit arguments on the callback instead.

A named callback can be a visible BX function, a public pure DSLX function imported with `use`, a signature-checked `extern fn`, or an enclosing compile-time function parameter such as `F`. Module-qualified names work directly, as in `map(xs, math::widen)`. BX can infer a callback's type and value parameters from the input element type, as in `map(xs, id)` for `fn id<T>(x: T) -> T { x }`. A BX callback can supply a type explicitly, as in `map(xs, id<u8>)`. Supply explicit values on a BX or DSLX callback, as in `map(xs, resize<8, 16>)` or `map(xs, std::msbs<4>)`. Give literals their intended width when calling a concrete function, for example `map([u8:1, u8:3], widen)`.

The named builtin callbacks are `clz`, `ctz`, `and_reduce`, `or_reduce`, `xor_reduce`, `rev`, and `encode`. For example, `map(xs, xor_reduce)` computes the parity of each element.

```text
#[allow(combinational_block)]
block offsets(base: u32) -> u32[4] {
    map(u32:0..u32:4, |i| base + i)
}
```

The lambda can read enclosing values, including function arguments, earlier
`let` bindings, register values, and child-block outputs. In `offsets`, every
element uses the current value of `base`. A nested lambda can also capture
the outer lambda's element. Parameters and local lets shadow enclosing names.
A callback can call a BX helper with [runtime assertions](#unit-tests)
from either a function or a block. In a function, a lambda can also write
the assertions directly.

Captured values keep their inferred type across the lambda boundary. For
example, in `let bias = 3; map(xs, |x| x + bias)`, a `u8[4]` input fixes
`bias` at `u8`. For compatibility with the pinned DSLX typechecker, annotate a
capturing callback that returns a tuple or array literal, as in
`map(xs, |x| -> (u8, u8) { (x, bias) })`.

Write `|x: u8| -> u16 { ... }` to give explicit types. A parameter annotation can size an unsized input: `map([1, 3], |x: u8| x + 1)` yields `[u8:2, u8:4]`. With no other width constraint, `map([1, 3], |x| x + 1)` uses two-bit arithmetic and yields `[2, 0]`. A result annotation is useful for a body that returns an unsized literal, as in `|_| -> u16 { 0 }`. A constant integer range is also a valid input, for example `map(u8:0..=u8:3, |x| x * x)`.

BX emits an XLS IR `map` when the callback needs no enclosing wires and
has no runtime assertions. A named callback in this case maps directly to
its linked function. For a callback with captures or checks, BX evaluates
the first element directly and lowers the remaining elements to a
`counted_for` with the captures as invariant arguments. Structural unrolling
and generic block specialization charge each copy of the callback to the
elaboration work limit. `block2sv` expands both forms when preparing the
selected block hierarchy for RTL.

```shell
xlsynth-driver bx2ir offsets.bx > offsets.ir
xlsynth-driver block2sv offsets.ir > offsets.sv
```

### Folding an array

Use `fold(xs, seed, step)` to visit an array from first to last, or
`rfold(xs, seed, step)` to visit it from last to first. A constant integer
range also works as the iterable. Both call
`step(accumulator, element)` and return the final accumulator. The callback
can be a named function or a two-parameter lambda that captures enclosing
values. Its result has the accumulator's type, which can differ from the
element type. Each lambda parameter is in scope for later annotations and
the body. For example, an element annotation can use `array_size(acc)`
when the accumulator is an array.

```text
fn append_digit(acc: u16, digit: u8) -> u16 {
    acc * u16:10 + (digit as u16)
}

const DIGITS = [u8:1, u8:2, u8:3];
const FORWARD = fold(DIGITS, zero!(), append_digit);    // u16:123
const BACKWARD = rfold(DIGITS, zero!(), append_digit);  // u16:321
const SUM = fold(DIGITS, zero!(), |acc, x| acc + (x as u16));  // u16:6
```

Here both the named function and the lambda give the seed `zero!()` the type
`u16`. A seed such as `u16:0` can supply the type itself. An empty array
returns the seed, and BX still typechecks the callback. Nonempty folds lower
to the same XLS IR `counted_for` used by an explicit loop. In DSLX the
forward form is `for (x, acc) in xs { step(acc, x) }(seed)`, and the reverse
form traverses `array_rev(xs)`.

### Counted for expressions

Use a DSLX-style `for` in a function or block to fold an array or a constant integer range into a value. The expression after the body supplies the initial accumulator. Each iteration binds the next element and the previous accumulator, then returns the next accumulator.

```text
fn sum_words(words: u16[4], bias: u32) -> u32 {
    for (word, sum): (u16, u32) in words {
        sum + (word as u32)
    }(bias)
}

#[allow(combinational_block)]
block checksum(words: u16[4], bias: u32) -> u32 {
    sum_words(words, bias)
}
```

The binder annotation is optional when the iterable and accumulator types can be inferred. Tuple patterns can destructure either binder. Array values can come from input ports, function calls, or other expressions. Integer ranges support both an exclusive limit (`lo..hi`) and an inclusive limit (`lo..=hi`). An empty loop returns the seed and its body still has to typecheck.

BX preserves the width of a let-bound value used as an iterable or seed. For a `u16` fold, write `let xs: u16[2] = [0, 1];` and `let seed: u16 = 0;` if those values are bound before the loop. An inline seed such as `}(0)` can take its width from the accumulator annotation. When checking range bounds and reset values, BX can evaluate constant counted loops within its compile-time work limit.

If only the body supplies the signed type of an aggregate member, give the seed or the accumulator that type explicitly. For example, with `x: s8`, write `let q = for (_, c) in u8:0..u8:1 { [x] }([s8:-1]);`. An accumulator annotation of `(u8, s8[1])` also gives the inline seed `[0xff]` the intended signed element type.

BX lowers a nonempty loop to an XLS IR `counted_for` with a body function and invariant arguments for captured values. `bx2ir` preserves the loop for direct IR evaluation unless it needs to expose [helper assertions in a block](#runtime-assertions-in-blocks). `block2sv` and the Vastly simulator unroll it during RTL preparation. Direct `block2sv` runs have no default node cap. To bound expansion, pass `--max-rtl-expansion-nodes`. Each emitted module counts once. Vastly runs in `bx-test` default to 16,777,216 additional IR nodes, including nested helper calls and each copy in the flattened circuit. Set the same flag on `bx-test` or use `BxTestOptions::max_rtl_expansion_nodes` in Rust. Use `unroll_for!` for structural replication of child blocks.

```shell
xlsynth-driver bx2ir checksum.bx > checksum.ir
xlsynth-driver block2sv checksum.ir > checksum.sv
```

## Unit tests

Put a `#[test] fn` beside the function it exercises. A test takes no
arguments and returns `()` (the default when you omit `-> ()`). Its body
uses ordinary function scope and type inference. You can check results with
`assert_eq(actual, expected)` and `assert!(condition, "label")`. Both forms
allow an optional trailing comma after the last argument.

```text
fn twice(x: u8) -> u8 { x + x }

fn check_twice(x: u8, expected: u8) {
    assert_eq(twice(x), expected);
}

#[test]
fn twice_wraps() {
    check_twice(u8:129, u8:2);
    assert!(twice(u8:3) == u8:6, "twice_three");
}
```

An ordinary BX function can use the same assertions as a test. As in
DSLX, each `assert!` needs a string literal matching
`[A-Za-z_][A-Za-z0-9_]*`. Labels must be unique within the declaration,
even across branches. Different functions can reuse a label.

Functions, [blocks](#runtime-assertions-in-blocks), tests and QuickCheck
properties can all call a helper that asserts. A helper can return a value
or just run checks. Discarding its result does not skip the checks.
In a function run, BX reports the first failure at the assertion in the
helper. A failed `assert_eq` also shows the actual and expected values.

A compile-time expression cannot call a helper that performs runtime
assertions, even indirectly. BX checks this per concrete specialization.
Use `const_assert!` for compile-time checks.

As in an ordinary function, a seeded `for` is an expression.
The binder annotation is optional, and the accumulator
can be any value type, including a tuple, array, struct, or `()`. Use the
result in an expression or discard it with `;`. Assertions still run in
each reached iteration. A trailing `;` inside the body makes its result
`()`, so use `()` as the seed too.

```text
#[test]
fn running_sum() {
    let sum = for (i, acc): (u8, u16) in 0..4 {
        assert!(acc <= 6, "partial_sum");
        acc + (i as u16)
    }(0);
    assert_eq(sum, 6);
    for (x, _) in [u8:1, u8:2] {
        assert!(x != 0, "nonzero");
    }(());
}
```

BX lowers `#[test] fn` and `#[quickcheck] fn` as ordinary PIR functions.
Their private entry points keep the source signatures. `bx-test` compiles
each function once with the Cranelift JIT, falling back to the PIR
interpreter for unsupported operations or types. It calls a unit test once
and a property once per input.

Internally, BX uses DSLX's implicit-token (`itok`) calling convention for
functions that can assert. The implementation receives a token and an
activation bit before the source arguments and returns the updated token
alongside the result. The token orders checks. The activation bit ensures
that only checks in the selected branch can fail, even when both branches
compute values. Loops carry the token and activation bit alongside the
accumulator. Assertions and failure-only traces run inside the PIR
`counted_for` body. A table loop without a seed uses a `()` accumulator.

In clocked tests, use a loop without a seed (`for row in rows { ... }`)
to drive inputs or tick the clock.

A `#[test] block` can drive data inputs, advance the clock, and check
outputs. Declare stimulus registers and wire child blocks with `let` at the
start of the body. These bindings form the persistent circuit. A `reg` in
the test holds stimulus. Assign it with `:=` before the edge. A `let` call
to the block under test creates one instance, so reading its output after
`tick!()` sees the state captured on that edge. Once the first drive,
tick, assertion, loop, or conditional executes, each subsequent `let`
samples its value at that statement. For example, `let before = total;`
at that point saves the current total for a comparison after another tick.
A helper called in an initial circuit binding checks its assertions on
each unmasked edge. The same call in a later snapshot or an assertion
checks them when execution reaches that statement, even without a tick.
A standalone call like `check(total);` is also a procedural step.
`tick!()` advances one edge with reset deasserted. `tick!(rst: true)`
asserts reset for that edge and releases it afterward. The optional `rst:`
clause belongs to `tick!`, much like `target:` in Rust’s
[`log::info!(target: "sim", "tick")`](https://docs.rs/log/latest/log/macro.info.html).

A stimulus declaration without an initializer starts at the typed zero.
By default, Cranelift compiles the test circuit and starts every register
in the device under test (DUT) at zero. Use `tick!(rst: true)` to load
the declared synchronous reset values.

This counter uses a table of `(Drive, u8)` pairs. The middle row disables
the update and checks that the counter holds the previous total.

```text
struct Drive { increment: u8, enable: bool }

block counter(clk, drive: Drive) -> u8 {
    reg total: u8 = u8:0;
    if drive.enable { total := total + drive.increment; }
    total
}

const CASES: (Drive, u8)[3] = [
    (Drive { increment: u8:1, enable: true }, u8:1),
    (Drive { increment: u8:4, enable: false }, u8:1),
    (Drive { increment: u8:2, enable: true }, u8:3),
];

#[test]
block counter_steps() {
    reg drive: Drive;
    let total = counter(drive);
    tick!(rst: true);
    assert_eq(total, u8:0);
    for (to_drive, to_expect) in CASES {
        drive := to_drive;
        tick!();
        assert_eq(total, to_expect);
    }
}
```

Run `xlsynth-driver bx-test counter.bx` to execute the tests declared in
`counter.bx`. Each test runs independently. Changing the expected total in
the second row to `6` makes `counter_steps` fail at that assertion. The
diagnostic gives its source location, clock edge, and compared values.

A Rust integration test can run the same file without listing the test names:

```rust,no_run,test_harness
use std::path::Path;

use xlsynth_bx::{BxTestOptions, ImportOptions, run_test_file};

#[test]
fn counter() -> Result<(), String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/counter.bx");
    run_test_file(&path, &ImportOptions::default(), BxTestOptions::default())?
        .require_all_passed()
}
```

`run_test_file` runs the file's tests, QuickChecks, and concrete invariant
trials, not those in imported modules. It appends the file's directory to
the import paths unless already configured, uses active-high synchronous
reset, and treats warnings as errors. `require_all_passed` rejects an empty
run and reports all failed cases. For prelinked IR or other reset or warning
settings, use `run_tests_with_options`.

The default Cranelift backend and the PIR interpreter receive the reachable
block hierarchy. PIR handles scheduling, and Cranelift can share compiled
code across instances while keeping their register state separate. The
Vastly backend flattens the hierarchy when generating its simulation module.

To check for reads of uninitialized state, run
`xlsynth-driver bx-test counter.bx --block-backend vastly`. Vastly simulates
the SystemVerilog generated by the same lowering as `block2sv`, with DUT
registers initially unknown. Sampling a value with unknown bits fails the
test. `--block-backend pir` runs the two-state PIR interpreter.

Use `--cross-check-backend <cranelift|pir|vastly>` to compare against a
different simulator. Unit tests compare from identical zeroed state.
Vastly as primary also runs the test from X. Vastly as the peer runs
only the concrete comparison. In Rust, set `BxTestOptions::block_backend`
and optionally `BxTestOptions::cross_check_backend` using `BlockBackend`.

These choices also apply to `#[quickcheck] block`. When running alone,
Cranelift falls back to PIR for an unsupported type or operation, such as
a zero-length array. A requested comparison fails if either engine cannot
run. All backends use synchronous reset. The host executes procedural
`for` statements. After BX exposes hardware assertions, only Vastly needs
RTL expansion of the remaining counted loops and maps.

On `tick!(rst: true)`, the runner applies register updates and suppresses
hardware assertion failures throughout the hierarchy, including linked blocks
without a reset port. The next ordinary `tick!()` checks hardware assertions
again. Reading an output between edges does not sample hardware assertions.
Procedural assertions in the test run at their source statements.

Unit tests, QuickChecks and invariant trials ignore the IR annotation
`assumed_in_bounds`.
An out-of-range read selects the last element of the affected dimension.
An out-of-range update leaves the array unchanged. To require a valid index
in simulation, write an explicit assertion. BX removes the annotation from
the simulation RTL it generates for Vastly. Production RTL can still use
the annotation to omit clamping.

### Function QuickCheck properties

Use a private `#[quickcheck] fn` to check a combinational property. Give
each parameter a concrete type and end the function with a `bool`
expression. The body uses ordinary function syntax. For example, use
`check_twice` above to check the result against a shift, then check that
the result is even, including when the sum wraps:

```text
#[quickcheck]
fn twice_is_even(x: u8) -> bool {
    check_twice(x, x << u32:1);
    (twice(x) & 1) == 0
}
```

```shell
xlsynth-driver bx-test twice.bx
xlsynth-driver bx-test twice.bx --seed 42
xlsynth-driver bx-prove-quickcheck twice.bx
```

`bx-test` draws fresh arguments for each randomized trial. A failed
assertion reports its source location; a false result points to the final
expression. Both reports include the seed, trial number and named inputs.
Use a `#[quickcheck] block` instead for registers, block instances or `tick!`.

`bx-prove-quickcheck` checks all active assertions, including those in BX
helpers, and the final expression for every legal input, with no clock or
initial state. Both commands restrict enum arguments to declared members,
including enums inside arrays and structs.

### Choosing and replaying QuickCheck inputs

By default, `bx-test` runs 1,000 randomized trials per function, block or
invariant. It chooses a fresh seed once per run and prints it with each
randomized result. Each property starts its own stream from that seed, so
changing the order of properties does not change their inputs. To replay a
failure, repeat the original command with the reported `--seed` value.
An explicit seed of zero is reproducible too.

Use `--quickcheck-trials` to change the default trial count. A function or
block can set its own positive count with `#[quickcheck(test_count=500)]`.
For a small function, `#[quickcheck(exhaustive)]` instead enumerates every
legal input tuple once, regardless of the seed or trial count:

```text
#[quickcheck(exhaustive)]
fn increment_wraps(x: u4) -> bool {
    (x + 1 == 0) == (x == 15)
}
```

Exhaustive testing accepts at most 48 input bits in total. Its cost grows
exponentially, so prefer `bx-prove-quickcheck` for wide inputs. Proofs ignore
trial counts and seeds.

### Clocked QuickCheck properties

A private `#[quickcheck] block` takes typed stimulus parameters and ends with a
`bool`. Each trial draws its parameters once. Arrays of records can describe
a sequence of inputs. Using the counter above, this property checks its
load enable and accumulated value after each edge.

```text
#[quickcheck]
block counter_matches(trace: Drive[4]) -> bool {
    reg drive: Drive;
    reg expected: u8;
    let total = counter(drive);
    tick!(rst: true);
    for row in trace {
        drive := row;
        if row.enable { expected := expected + row.increment; }
        tick!();
        assert_eq(total, expected);
    }
    total == expected
}
```

```shell
xlsynth-driver bx-test counter.bx --seed 42 --quickcheck-trials 100 --cross-check-backend vastly
```

The simulator options determine how each block QuickCheck trial runs.

| `--block-backend` | `--cross-check-backend` | Concrete trial | Additional run from X |
| --- | --- | --- | --- |
| `cranelift` (default) | omitted | Cranelift | None |
| `pir` | omitted | PIR interpreter | None |
| `vastly` | omitted | Vastly | Vastly |
| `cranelift` or `pir` | a different backend | Compare both simulators | None |
| `vastly` | `cranelift` or `pir` | Compare both simulators | Vastly |

Concrete trials use the same seeded inputs and initial registers across
simulators. After drawing the inputs, the runner draws each block's registers
in declaration order, then visits each child instance in declaration order,
recursively. The resulting slots identify the same state across simulators,
even when RTL signal names differ from the `instance__register` names in a
failure report. The runner draws independent bits for every DUT register,
including those with a synchronous reset value. A reset edge loads that
value. Testbench stimulus registers use their declared initializers or
typed zero. Enum parameters draw from their declared members.

A failed concrete trial reports its seed, trial number, parameters, initial
register values, and stimulus trace. If a clock edge fails, the trace includes
the attempted tick and its reset setting.

The simulators compare every sampled value, whether an edge assertion fired
and each register after a successful edge. With Vastly as primary,
QuickCheck also runs the RTL from all-X DUT register state
using the same stimulus parameters. This separate run
reports true, false, or indeterminate. An indeterminate trial identifies the
first procedural sample containing X or Z, including a snapshot or a branch
condition. The four-valued counts are reported separately from the concrete
property result. A failed concrete property, backend error, or concrete
mismatch makes `bx-test` exit unsuccessfully. For the optional RTL run,
maps and counted loops share the `--max-rtl-expansion-nodes` allowance per
property harness, including nested body copies.

`#[invariant]` trials use the PIR interpreter regardless of `--block-backend`.
They compare against the requested peer. If the peer is PIR, they compare
against the selected block backend instead. The legacy `--cross-check-vastly`
option selects Vastly as peer and retains the separate X report for block
QuickChecks and invariants. Use only one cross-check flag.
The simulator choice does not affect formal proofs.

### Bounded proofs for clocked properties

See the [clocked testing and proof glossary](#clocked-testing-and-proof-glossary)
for terms shared by the concrete runner and the prover.

```shell
xlsynth-driver bx-prove-quickcheck counter.bx
```

This proves `counter_matches` for every value of its four `Drive` records
and every initial bit pattern in the DUT registers. The reset edge loads
the counter's reset value. On each of the four subsequent edges the solver
checks the assertion against the reference, including when the enable is
false. It also checks the final boolean. Testbench registers start at their
declared initializer or typed zero. Enum-valued stimulus ranges over the
declared members, including inside aggregates.

The proof checks the tick schedule syntactically. A tick can appear at the top
level or in fixed-length loops. A loop over a stimulus array qualifies because
its type fixes the number of iterations. A procedural `if` can choose values,
update testbench registers, or guard an assertion. Place every tick outside
such conditionals, including those with literal conditions. The reset argument
in `tick!(rst: drive.reset)` can itself be symbolic.

A property that exceeds the static expansion limit is reported as inconclusive.
The command continues checking the other properties in the file.
For IR marked `assumed_in_bounds=true`, BX builds an equivalence miter.
Two copies of the transition receive the same inputs and current registers.
The reference clamps out-of-range reads and leaves the array unchanged for
out-of-range updates. If any index is out of range, the other copy may
substitute any value of the operation's result type. For an update, this
means the entire resulting array. In-range operations behave identically.

A single node shares its symbolic value across all its consumers. Different
calls, loop iterations and frames get independent values. The solver checks
that the copies agree on samples taken by the test, active hardware
assertions and every next register value on each tick. If a write is
disabled or overridden by reset, only the committed value matters.
An internal register difference fails this check even if the register
would be overwritten before it reaches an output.

For example, in `if enabled { table[i] } else { u8:0 }`, a marked,
out-of-range read cannot affect the result if `enabled` is false. Likewise,
`v ^ v` is zero for every choice of a shared value `v`. An explicit
assertion that `i` is in range still has to hold whenever it is sampled.

The bounded and inductive provers still reject assertions inside linked IR
function bodies. Bounded proof also rejects partial-product multiplies
(`umulp` and `smulp`). The proof covers the edges executed by the property.

If a reference assertion or property fails, BX replays the original circuit
to report the source location, failing check and stimulus trace. This takes
precedence if the same counterexample also changes an observation.

If only the observability check fails, BX reports the solver's inputs,
initial state and arbitrary values directly, without replay. The report
includes all symbolic choices. Only choices at out-of-range accesses can
affect the result. The report does not identify which observation changed.

### Clocked invariants and helper lemmas

A private `#[invariant]` block defines a Boolean predicate. Its trailing
`bool` is the observation for the current cycle. Declaring it a **clocked
invariant** claims that the predicate stays true forever, on every sampled
cycle of every legal execution. One reachable cycle where the block returns
`false` disproves the invariant.

BX creates the block's registers and child instances once. The runner
supplies the clock edges. On each cycle it drives fresh inputs, samples the
predicate and any lemmas against the current register values, then clocks
the `:=` updates together. A register read in the trailing expression sees
the current value even if an update appears earlier in the source.

All instances in the harness share one clock. To model different logical
rates, give the slower machine a clock enable. A register updated with
`if enable { q := next; }` holds its value on disabled edges. The invariant
block still produces an observation every cycle. For a property that checks
data only when valid, its trailing expression can be `!valid || data == expected`.

Use an ordinary register update to model a reference implementation alongside
the DUT. For example, these two parity machines have different state widths.

```text
#[invariant]
block parity_equivalent(clk, rst, toggle: bool) -> bool {
    reg lhs: u2 = u2:0;
    reg rhs: bool = false;
    #[lemma]
    let lhs_is_live = lhs < u2:2;

    if toggle {
        if lhs_is_live { lhs := lhs ^ u2:1; }
        rhs := !rhs;
    }
    (lhs == u2:1) == rhs
}
```

For a block declaring `rst`, the first sample follows one asserted synchronous
reset edge. The state before that edge is arbitrary. The checker executes the
reset edge with legal data inputs, so a register without a reset value follows its ordinary update or
retains its arbitrary value. Subsequent sampled edges may assert reset again.
A clock-only invariant starts sampling directly from arbitrary register state.
Declare `rst` on the invariant itself when it has an initialized register or instantiates a child that needs reset.

Mark a top-level Boolean binding with `#[lemma]` to give the prover a helper
invariant. The binding remains an ordinary value in the circuit. Here a dead
left state could appear to agree with the right machine for arbitrarily many
idle cycles. Proving `lhs_is_live` excludes that state from the induction step.
The engine checks that all helpers hold from reset and proves their conjunction
is preserved before using it in the proof of the trailing Boolean.
For the tactic JSON format, a worked example, and guidance on choosing lemmas
and interpreting proof results, see the [Induct tactic guide](docs/induct.md).

BX builds a block called a *harness* so the prover can read these values.
For `parity_equivalent`, its two outputs are the final parity comparison
and `lhs_is_live`, in that order. An output stage annotation on an
invariant applies to the final Boolean expression. For example, a property
returning `x || !x` for `x: bool @0` satisfies `-> bool @0` even if one of
its lemmas reads a register at `@1`.

```shell
xlsynth-driver bx-test parity.bx --seed 42 --invariant-cycles 16
xlsynth-driver bx-prove-invariant parity.bx --mode=bmc --max-depth 16
xlsynth-driver bx-prove-invariant parity.bx --engine=bitwuzla --max-depth 8
```

A Rust integration test can prove all invariants in a BX fixture and require
the expected names in declaration order. An empty suite, a changed property
list, or any outcome short of an unbounded proof fails the test. Enable
`with-bitwuzla-system` or `with-bitwuzla-built` on the test's
`xlsynth-prover` dependency for the in-process Bitwuzla backend shown here.

```rust,no_run,test_harness
use std::num::NonZeroUsize;
use std::path::Path;

use xlsynth_bx::ImportOptions;
use xlsynth_bx::invariant_prover::prove_invariant_file;
use xlsynth_prover::prover::{SolverChoice, prover_for_choice};

#[test]
fn parity_equivalence() -> Result<(), String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/parity.bx");
    let prover = prover_for_choice(SolverChoice::Bitwuzla, None);
    let depth = NonZeroUsize::new(8).unwrap();
    prove_invariant_file(&path, &ImportOptions::default(), prover.as_ref(), depth)?
        .require_all_proved(&["parity_equivalent"])
}
```

`prove_invariant_file` uses active-high synchronous reset, treats warnings as
errors, and searches for imports alongside the fixture and in the supplied
search paths. For prelinked IR, other reset settings, or bounded checking,
pass a suite from `prepare_invariant_proofs` to `check_invariant_suite`. Each
iteration returns the named result, including a counterexample for a
reachable failure.

Concrete trials and bounded proofs check the helpers and the trailing Boolean
on every sampled cycle. Proofs also compare both executions for marked
array accesses. All committed registers must agree, including on the
initial reset and the last bounded edge. This lets the prover carry a
single shared state to the next frame. As in QuickCheck proofs, only
reference failures trigger a replay of the original circuit. For an
observability failure alone, BX reports the solver's initial state, input
frames and arbitrary values for the full query. An induction step that
remains open at the depth limit is inconclusive. The word-level proof has
the same linked-IR operation limits as bounded clocked QuickChecks.

For runnable observational equivalence proofs, see the widened accumulator,
binary versus one-hot detector, and parity machine with an unreachable state.
Each harness imports the two DSLX step functions and compares their outputs
on a shared input stream. [Observational equivalence case studies](../xlsynth-driver/examples/bx-observational-equivalence/README.md)

### Comparing a fixed-latency pipeline with a function

Use [`matches_after<N>`](../xlsynth-bx-stdlib/modules/pipeline_check.bx)
in an invariant when the pipeline advances on every clock. Compute the
reference result from the current inputs. The checker delays that result and
the input valid bit by `N` cycles, including bubbles. It checks output validity
on every sample, so dropping a result fails even if the pipeline never raises
output valid. It compares the payload only when a result is due.

For example, the [SECDED decoder proof](../xlsynth-bx-stdlib/tests/pipeline_check_invariant.bx)
compares a pipeline with input, syndrome and output registers against a
pure DSLX function. The checker infers the payload type from the arguments.

```text
use ecc_secded_decoder::{Decoded, ecc_secded_decode};
use ecc_secded_decoder_block::br_ecc_secded_decoder;
use pipeline_check::matches_after;

#[invariant]
block three_stage_decoder(clk, rst, valid: bool, data: u5, parity: u5) -> bool {
    let out = br_ecc_secded_decoder<5, true, true, true>(valid, data, parity);
    let expected = ecc_secded_decode(data, parity);
    let actual = Decoded<5> {
        codeword: out.dec_codeword, ce: out.dec_error_ce, due: out.dec_error_due,
        syndrome: out.dec_error_syndrome, data: out.dec_data,
    };
    let ok = matches_after<3>(valid, expected, out.dec_valid, actual);
    ok
}
```

Run the checked-in example from the repository root with a Bitwuzla-enabled driver.

```shell
xlsynth-driver bx-prove-invariant xlsynth-bx-stdlib/tests/pipeline_check_invariant.bx \
  --dslx-path xlsynth-bx-stdlib/modules --invariant three_stage_decoder
```

A reset edge clears pending validity. With `N = 0`, the checker compares the
live signals even during reset. For a pipeline with backpressure, track
accepted transactions and check the head through stalls as in the
[flow buffer proof](../xlsynth-bx-stdlib/tests/flow_buffer_invariant.bx).

### Clocked testing and proof glossary

| Term | Meaning in BX |
| --- | --- |
| Invariant trial | One run of an `#[invariant]` block with a chosen starting register state and a concrete sequence of inputs. `bx-test` generates these values and checks the invariant on each sampled cycle. |
| Symbolic query | A question for the solver in which inputs or register values are variables. For example, can an out-of-range result change an observation? |
| Property and predicate | A property is a claim about the circuit. A predicate is a Boolean expression that states a condition, such as `index < u2:3`. |
| Clocked invariant | A property claimed to hold on every sampled cycle of every legal execution, however long the circuit runs. |
| Harness | The test circuit BX builds to connect the design, drive its inputs, and expose the expressions the runner or prover needs to observe. |
| Stimulus and stimulus domain | Stimulus is the input supplied to the circuit. Its domain is the set of allowed values. For example, an enum input ranges over its declared members. |
| Frame and trace | A frame describes the inputs and current register values at one point in execution. A trace records a starting state and the sequence of inputs and clock edges that follow. |
| Sample and tick | Sampling reads a value using the current inputs and register state. A tick advances the clock and applies the register updates together. |
| Guard | The condition that determines whether a procedural check executes. In `if enabled { assert!(ok, "ready"); }`, the guard is `enabled`. |
| Proof obligation | A condition the prover must establish. For marked array accesses, arbitrary out-of-range results must leave the observations unchanged. |
| Bounded model checking (BMC) | Checking whether any legal execution from initialization can violate a property within a specified number of cycles. |
| Base check and induction step | The base checks the first `k` sampled cycles from legal initialization. The induction step asks whether the property holding for `k` consecutive cycles guarantees it holds on the next one. Together they can prove an invariant for all cycles. |
| Helper lemma | An additional property marked `#[lemma]`. BX proves the helpers before using them in the main induction step. |
| Counterexample and replay | A counterexample gives values that make a check fail. BX replays reachable reference failures to locate the failing check. It reports bounds-only counterexamples directly. |
| Transition function | A function that takes the current inputs and register values and returns the sampled outputs followed by the next register values. |
| PIR transition package | The transition function and the functions it calls, stored in the project's Rust representation of XLS IR (PIR). |
| Dependency cone | The operations and operands that feed a particular value. Two outputs of the same block can depend on different array accesses. |
| Equivalence miter | A solver query comparing two executions with shared inputs and state. For marked accesses, one execution allows arbitrary out-of-range results. |

## Compile and link

Use `parse_module` to inspect BX syntax without reading imports. For a source file with library imports, `parse_module_with_options` uses the exported declarations to distinguish multi-callback template calls from comma-separated comparisons. It also resolves whether the qualifier in `head::from_bits(x)` or `map(xs, head::to_bits)` denotes a directly imported type or a module exporting a function. Pass the parsed module and the same search paths to `check_module_with_options` to inspect its checked declarations. The checker resolves BX and DSLX module imports and accepts signatures for prelinked externs. Pass the checked result to `lower_module`, or use `compile` for all three stages. Supply a PIR package containing your externs, or `empty_package("design")` when all calls use local definitions or imports.

In the checked Rust representation, `CheckedStmtKind::Connect` and
`TypedExprKind::InstanceOutput` identify a child by a zero-based index.
To look up its hardware name, collect the `CheckedStmtKind::Inst` names
from the enclosing block in declaration order and index that list.

For tools that need source ranges or documentation comments, use
`parse_module_with_locations`. It returns the module in `value` and a token
index in `locations`. See [Source locations and AST identity](docs/DESIGN.md#source-locations-and-ast-identity).

```rust
use xlsynth_bx::{compile, ResetBehavior};
use xlsynth_pir::ir_parser::Parser;

let ir = r#"package design
fn __math__transform(x: bits[8] id=1) -> bits[16] {
  ret zero_ext.2: bits[16] = zero_ext(x, new_bit_count=16, id=2)
}"#;
let linked = Parser::new(ir).parse_and_validate_package().map_err(|e| e.to_string())?;
let bx = r#"
extern fn math::transform(x: u8) -> u16;
block transform_pipe(clk, x: u8) -> u16 {
    reg q: u16;
    q := math::transform(x);
    q
}"#;
let package = compile(bx, linked, ResetBehavior::default())?;
let block_ir = package.to_string();
# Ok::<(), String>(())
```

Declare and call a prelinked DSLX function by its module-qualified name, such as `math::transform`. The qualifier is a single module identifier. The linker looks for the corresponding DSLX symbol (`__math__transform`) in the supplied IR package, whatever the package is named. Two modules can export functions with the same name.

The qualifier follows lexical scope. A parameter or `let` named `math` hides the qualifier in `math::transform`, even in an unselected `const if` arm. Use a distinct local name or give the extern an unqualified alias.

For an unqualified declaration such as `extern fn transform(x: u8) -> u16;`, call `transform(x)`. The linker tries the plain IR name first and then the DSLX symbol for the package's own module. To bind a specialization or choose a local alias, supply the exact IR symbol, as in `extern fn widen(x: u8) -> u16 = "__math__transform";`.

The linker checks argument order, widths, aggregate shapes, and result type before emitting `invoke`. Signedness and struct names are BX-level distinctions. Their IR representations are bits and tuples respectively. The linked function and its callees must have pure IR bodies.

### BX warnings

`compile`, `compile_with_options`, `bx-fn-eval`, `bx-test`, `bx2ir`, and `bx2gv` treat BX warnings as
errors by default. The `combinational_block` warning points to a block that
only computes a value. Prefer a `fn` for this kind of helper. A block with a
register, a child instance, or a runtime assertion already serves a hardware
role. A helper that only reads the `rst` declared in its signature can take the normalized reset as an explicit
`bool` function argument. Clocked type-generic blocks retain their exemption.

For an intentional combinational RTL leaf, omit `clk` and add
`#[allow(combinational_block)]`. A function call computes
a value within an expression. A block call creates a child instance with
named ports. The block can reuse a function for the calculation.

```text
fn increment(x: u8) -> u8 { x + u8:1 }
#[allow(combinational_block)]
pub block increment_port(x: u8) -> u8 { increment(x) }
```

The same allowance works when an existing combinational RTL leaf needs to
keep its clock port.

Use `#[allow(useless_struct_splat)]` on the declaration containing the update.
This applies to blocks, functions, constants, enums, structs, and extern
signatures, including expressions in parametric defaults and type dimensions.

To inspect all warnings and still emit output, pass `--warnings-as-errors=false`
to the driver command. Rust callers can use `check_source_with_options`
and inspect `CheckedModule::warnings()` before calling `lower_module`. Each
warning identifies its source declaration and location. Repeated calls,
specializations, and imports share one diagnostic for the same warning site.

### Using BX libraries

Place reusable declarations in a `.bx` file and mark the library interface with
`pub`. This `stages.bx` library defines a register for any payload type.

```text
pub block pipe_reg<T>(clk, valid: bool, data: T) -> (bool, T) {
    reg valid_q: bool = false;
    reg data_q: T;
    valid_q := valid;
    if valid { data_q := data; }
    (valid_q, data_q)
}
```

A sibling file can import the module and call its block. BX infers `T` from
`data` and wires reset through `delay` to the child's `valid_q` register.

```text
use stages;

pub block delay(clk, valid: bool, data: u16) -> (bool, u16) {
    let delayed = stages::pipe_reg(valid, data);
    delayed
}
```

`use stages::pipe_reg;` binds the block directly. Module, member, and grouped
imports work for public blocks, functions, structs, numeric enums, and constants. Library
declarations can use private helpers and import other BX or DSLX modules.
Transitive imports stay in the file that declares them. The root file's blocks
determine the implicit top. BX links library blocks, functions, and externs reached
from the root declarations.

Module paths start at a search root. For example, `use ip::stages;` looks for
`ip/stages.x` or `ip/stages.bx` and binds `stages`. An existing DSLX module
takes precedence over a BX file with the same logical path. The driver also
searches the input file's directory. Use `--dslx-path` to add a library
directory. Library API callers supply directories in
`ImportOptions::additional_search_paths`.

Use `as` to give a BX or DSLX module a local name. For example, these imports
bind two modules whose paths both end in `register_scoreboard`:

```text
use vector_backend::register_scoreboard as scoreboard;
use scalar_backend::register_scoreboard as scalar;

type Port = scoreboard::Release;
type ScalarPort = scalar::Release;
```

Only the alias is bound in the importing file. Use it to qualify any public
member, including constants, enum variants and parametric functions. Lookup,
type identity, specialization and IR linkage still use the original module
path. The `as` syntax applies to modules, not individual members.

To use the [BX standard library](../xlsynth-bx-stdlib/README.md#using-the-bx-routines)
without a repository checkout, export it once and add the directory to the
search path. For example, a design can import the Bedrock round-robin arbiter
with `use arb_rr_block::br_arb_rr;`.

```shell
xlsynth-driver export-bx-stdlib --output-dir third_party/bx-stdlib
xlsynth-driver bx2ir design.bx --dslx-path third_party/bx-stdlib
```

### Using DSLX modules and members

`use arithmetic;` resolves `arithmetic.x` on DSLX's module search path. For a
nested module, `use ip::arithmetic;` makes its public members available as
`arithmetic::name`. To translate DSLX's `import ip.arithmetic as math;`, write
`use ip::arithmetic as math;` and keep references such as `math::clamp(x)`.

To bind individual members, write `use ip::arithmetic::clamp;` or group several
under the same path, as in `use ip::arithmetic::{clamp, Limits};`. Each member
binds its final name in the BX module. BX checks every `use` declaration,
including unused ones. A direct DSLX member import requires a public
declaration in the selected module.

DSLX evaluates each imported `pub const` in its declaring module. BX reads its
typed value, including signedness and the identity of any structs or numeric
enums it contains. As with DSLX functions and types, BX requires a public
declaration when a member is used. Given `pub const LANES = u32:4;` and
`pub const BIAS = s8:-2;` in `config.x`, a BX helper can use both directly.

```text
use config;
use config::BIAS;
fn adjust(xs: s8[config::LANES]) -> s8[config::LANES] {
    map(xs, |x| x + BIAS)
}
```

```text
use std;
use ip::arithmetic::clamp;

block mul_pipe(clk, a: u8, b: u5, cap: u13) -> u13 {
    let product = std::umul(a, b);
    reg q: u13;
    q := clamp(product, cap);
    q
}
```

For this example, place a public `clamp(x: u13, cap: u13) -> u13` function in `dslx/ip/arithmetic.x` and pass `dslx` as a search directory.

```shell
xlsynth-driver bx2ir mul_pipe.bx --dslx-path dslx > mul_pipe.ir
xlsynth-driver block2sv mul_pipe.ir > mul_pipe.sv
```

To map the same block to library cells, supply a normalized Liberty library.

```shell
xlsynth-driver bx2gv mul_pipe.bx --dslx-path dslx --liberty-proto cells.proto -o mul_pipe.gv
```

```rust,no_run
use std::path::Path;
use xlsynth_bx::{compile_with_options, empty_package, ImportOptions, ResetBehavior};

let source = std::fs::read_to_string("mul_pipe.bx").map_err(|e| e.to_string())?;
let options = ImportOptions {
    additional_search_paths: vec![Path::new("dslx")],
    ..ImportOptions::default()
};
let package = compile_with_options(&source, empty_package("design"), ResetBehavior::default(), &options)?;
# Ok::<(), String>(())
```

The importer consults the additional directories in the supplied order. `dslx_stdlib_path` can override the bundled library location. The Rust frontend records imports, type declarations, aliases, and field order from one source snapshot. Its `parse_dslx_outline` API exposes the written types and enum values.

For a batch of independent BX modules that import overlapping DSLX libraries,
use a `CompilationSession`. If two roots both import `shared.x`, the second
check can reuse its native DSLX declarations even when the BX sources and
their direct imports differ.

```rust,no_run
use std::path::Path;
use xlsynth_bx::{CompilationSession, ImportOptions, ResetBehavior, empty_package};

let options = ImportOptions {
    additional_search_paths: vec![Path::new("dslx")],
    ..ImportOptions::default()
};
let mut session = CompilationSession::new(&options);
let mut package = empty_package("design");
for path in ["producer.bx", "consumer.bx"] {
    let source = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    package = session.compile(&source, package, ResetBehavior::default())?;
}
# Ok::<(), String>(())
```

`session.compile` verifies the destination package and treats warnings as
errors on every call. Use `session.check_source(&source)` to inspect warnings
or lower the returned module later with `lower_module`. Each BX check has
its own bindings, specializations and diagnostics.

The session captures DSLX paths, misses and outlined sources on first use.
Keep the files and lookup environment fixed for the batch. Start a fresh
session after edits, changes to search path order, runfiles or working
directory, or a change of standard library. A failed native check discards
the native context so the next check can rebuild it from the frozen sources.
BX also rebuilds when a new graph needs incompatible private aliases or
relocated paths. Drop the session to release its cached sources and native
probes. The one-shot APIs continue to take a fresh snapshot per call.

Binding inference can try types and calls that ordinary checking never sees.
BX keeps one idle native context for these speculative checks, separate from
the one used to compile the program. Independent passes reuse checked DSLX
dependencies and the last matching declaration probe. Each pass builds its
own layouts, bindings, diagnostics and call IDs. Nested passes can need an
additional context, and a failed native resolution discards the affected
context. Probes that rewrite DSLX sources still use isolated snapshots.

`session.last_import_stats()` reports the number of fresh native contexts,
native declaration checks and inference probes for the most recent call.
Run `cargo bench -p xlsynth-bx --bench import_session` to compare one and
four independent inference passes over imported records. The benchmark also
measures cold, warm and partially overlapping imports separately from
lowering and verification.

Run `cargo bench -p xlsynth-bx --bench function_annotations` to measure full
compilation of 16 distinct parametric calls into a DSLX module with a chain of
six dependencies. All bindings use `N: u32`. The fixed workload also uses
`u32` for every parameter and result. The mixed workload replaces half of
those signatures with a private alias or `uN[N]`. The benchmark reports the
median, range and fresh native context count for the first and second compile
in each of nine sessions. Fixture generation and IR comparison are outside
the timer.

BX can check a complete DSLX import graph in Rust when its modules contain ordinary `import` declarations, concrete non-parametric structs with distinct field names, and type aliases. Fields and aliases can use bits, tuples, arrays with literal dimensions, and earlier visible types.

```text
// wire.x
pub struct Header { valid: bool, data: u8[4] }

// bus.x
import wire;
pub type Payload = wire::Header;

// consumer.bx
use bus::Payload;
use wire::Header;
fn as_header(x: Payload) -> Header { x }
```

`Payload` and `Header` name the same struct. A separately declared struct with the same fields has its own identity. BX checks private and unused declarations as well as the exported types. If a reachable module uses a function, a parametric struct, an attribute, a computed dimension, or another construct outside this subset, BX sends the whole graph to the native DSLX frontend. Rust callers can use `check_source_with_rust_imports` to require the Rust path. It returns `Ok(None)` when a graph needs native checking.

`compile_with_source` checks imports with the native DSLX frontend so it can return the original checked type annotations alongside the lowered package. For native checking, BX gives DSLX a private copy of the snapshot with relocated import paths, so DSLX evaluates dimensions and specializes functions against the selected modules. Emitted IR uses the original module names and source positions. For separate checking and lowering, pass the same options to `check_module_with_options`. The checked module retains the imported type definitions and function implementations, so `lower_module` uses the sources resolved at check time.

BX asks the DSLX typechecker to infer the concrete function signature. Here `std::umul` returns `u13` because its result width is the sum of the operand widths. A call with `u8` and `u12` in the same block gets a separate `u20` specialization.

A bare integer argument takes its width and signedness from the parameter.
For example, `std::round_up_to_nearest(x, 4)` takes a `u32` as its second
argument. For a parametric function, another argument can determine the type:
in `std::ceil_div(x, 4)`, both arguments have the same unsigned width.
If the width is independent, specify it explicitly, as in `std::umul(x, u5:3)`.

An imported DSLX function accepts an explicit prefix of type and value
parametrics in declaration order. This DSLX helper returns the supplied
type's bit count.

```text
#![feature(generics)]
pub fn width<T: type>() -> u32 { bit_count<T>() }
```

After `use helpers;`, BX can call `helpers::width<u8>()` and
`helpers::width<u16>()` to get 8 and 16. Type arguments resolve in the
BX caller's scope, so a local alias such as `type Word = u16;` works at
`helpers::width<Word>()`. Named maps accept the same syntax, as in
`map(xs, helpers::id<Word>)` for `pub fn id<T: type>(x: T) -> T { x }`.
Bits, tuples, and arrays carry their concrete types across the import. For a
nominal struct or enum, use a type declared in DSLX so both modules refer to
the same declaration.

For example, `std::lsbs<R, S, N>(x)` takes the result width first. In this
BX function, DSLX infers signedness and input width from `x` and from each
element of `xs`:

```text
use std;

fn nibbles(x: u8, xs: u8[2]) -> (u4, u4[2]) {
    (std::lsbs<4>(x), map(xs, std::msbs<4>))
}
```

A member imported with `use std::lsbs;` also accepts `lsbs<4>(x)`. BX
evaluates each value argument in caller scope with its declared DSLX
binding type. For `<T: type, V: T>`, the supplied `T` determines the
type of `V`. Omitted bindings use native DSLX inference and defaults. The selected
signature supplies the context for unsized data literals.

BX can name public, non-parametric DSLX structs in ports, registers, and expressions. For example, given `pub struct Header { tag: u8, valid: bool }` in `packet.x`:

```text
use packet::Header;

fn tag_header(h: Header) -> Header {
    Header { tag: h.tag + u8:1, valid: h.valid }
}
```

BX can read fields through a private struct nested inside a public one. To pass the nested value itself as a DSLX function argument, expose its type through a public name or type alias. A public DSLX type alias preserves the identity of its underlying struct. Imported calls accept these structs as arguments and results, alongside bits, booleans, tuples, and fixed-size arrays. Functions must be public and pure. Linked functions and their module path components use letters, digits, and underscores so their generated names are valid XLS IR identifiers.

BX accepts concrete instances of public DSLX struct templates with `bool` and `u32` value
parameters. Write the application directly in a type annotation or struct
literal.
DSLX supplies defaults for omitted trailing parameters, including
all parameters in a spelling such as `Packet<>` when each has a default.

```text
use apfloat;

fn add_half(a: apfloat::APFloat<5, 10>, b: apfloat::APFloat<5, 10>)
    -> apfloat::APFloat<5, 10> {
    apfloat::add(a, b)
}
```

With `use apfloat::APFloat;`, the same type is `APFloat<5, 10>`, and a
constructor can use `APFloat<5, 10> { sign: false, bexp: u5:15, fraction: u10:0 }`.
A public DSLX alias and its direct application are interchangeable, such as
`float32::F32` and `apfloat::APFloat<8, 23>`. An imported function can
also return a new instance by naming the public template or a concrete alias
in its DSLX result type. BX recovers the instance's value bindings from the
checked value, including parameters that do not appear in any field.

For example, a DSLX library can declare
`pub struct Word<S: bool, N: u32> { data: xN[S][N] }`. With `use words;`,
a BX function taking `words::Word<true, 8>` reads `data` as `s8`, so
`w.data as u16` sign-extends. For `words::Word<false, 8>`, the same cast
zero-extends the `u8` field.

BX applies trailing defaults in a local type annotation. Pinned DSLX can
infer an omitted parameter from an imported generic function's return value
even when it differs from the default. Write the full specialization or
omit the local annotation to give the two frontends the same type.

When a BX call passes or returns a concrete parametric struct, its imported
DSLX functions can bind a type parameter such as `T: type` to bits or an
array of bits. BX diagnoses unsupported aggregate bindings, ambiguous
native symbols, and method dispatches whose specialization the converter API
cannot verify. DSLX `map` callbacks and indirect calls are outside this subset.
Functions such as `apfloat::add` specialize on ordinary value parameters.

For imports that enable DSLX generics, BX checks the native symbols of the
selected specializations. Distinct numeric enums can specialize the same
helper even when their source names match. Nested tuple types such as
`(E, (u8, u8), u8)` and `(E, (u8, u8, u8))` produce separate specializations
and can occur in the same conversion batch. When the batch can specialize a
numeric enum, BX reports an import error if the native call graph omits a
method or indirect call target inside a specialized function and BX cannot
verify its symbols.

If an imported function requires an implicit token, BX reports the DSLX call path and highlights the effectful operation when it can locate it in the original source. For example, a runtime `assert!(N >= u32:2, "min_width")` in a helper makes its caller effectful. When `N` is a width parametric, `const_assert!(N >= u32:2)` checks the invariant during DSLX typechecking and keeps the helper pure.

BX can follow a direct helper call in the body of a counted loop over a nonempty literal range, such as `for (_, acc) in u32:0..u32:1 { leaf::checked(acc) }(x)`. If the body branches between helpers, the range might be empty, or the initializer could introduce an earlier effect, BX reports the call path it can verify.

Lowering emits an ordinary IR `invoke` and includes the specialized function and its callees. `bx2ir` keeps calls and function definitions in the emitted package. It expands calls and simplifies tuple reads on feedback paths when needed for whole-node scheduling. Rust callers can prepare the selected hierarchy for RTL with `xlsynth_codegen::inline_invokes_for_codegen`. This expands loops in imported helpers such as `std::popcount`.

## Clocked blocks

- Put `clk` first when the block declares registers or instantiates a clocked child. A combinational block takes just its typed data inputs, as in `block add(a: u8, b: u8) -> u8 { a + b }`. Use `()` for a combinational block with no inputs. Its Block IR and generated RTL omit the clock port.
- Pipelines conventionally put `valid_in` first among the data inputs. The final expression drives the outputs continuously. A struct result exposes its fields as output ports in declaration order, so those field names must be valid XLS IR port names. A tuple exposes `out_0`, `out_1`, and so on. Unit exposes zero outputs, and a scalar or array exposes one port named `out`. Nest a tuple or struct inside a named field to expose it as one aggregate port.
- A `reg` name in an expression reads its current value. Each register has exactly one `:=` update site. A surrounding `if` supplies the load enable. An ordinary value expression such as `q := if en { x } else { q };` supplies a mux on the data input. All registers update together at the active edge.
- Output fields and internal bindings have separate namespaces. A register named `valid` can drive `Output { valid }`. BX keeps the port name `valid` and gives the register a free name such as `valid__1` in Block IR. Physical port names must still be unique.
- A register initializer gives its constant reset value. For example, `reg valid: bool = false;` clears on reset even when its load enable is false. A register without an initializer has an unspecified power-up value and follows its ordinary update on a reset edge.
- BX infers a physical reset port when a register has an initializer or an instantiated child needs reset. `ResetBehavior` configures polarity and timing for the hierarchy, defaulting to active-high synchronous reset.
- A module with one concrete block declaration selects it as top. With multiple concrete declarations, a single concrete `pub block` selects the top. For other configurations, select the desired block on the returned package.

To expose the reset signal to ordinary blocks, put `#![allow(block_reset_signal)]`
before the first declaration in their defining file. Each block that declares
`rst` then has a physical reset port and can read the logical asserted level
under either polarity. Without the attribute, an explicit `rst` in an ordinary
block signature is an error even if its body never reads the signal.

```text
#![allow(block_reset_signal)]

block reset_seen(clk, rst) -> bool {
    reg seen: bool;
    seen := rst;
    seen
}
```

Extern declarations describe the reset role of linked hardware. Invariants
declare `rst` to select their reset-start semantics. Both use their existing
signatures independently of this attribute.

### Pipeline stage annotations

An output annotation such as `-> u8 @1` opts a block into stage checking. Data
inputs default to `@0`. An input annotation such as `r: u8 @1` says the caller
already supplies that input at stage 1.

The frontend resolves stage constants and checks port names. Lowering checks
the data paths on verified Block IR before optimization, including operations
whose results are unused. Use `compile` or `lower_module` for that check.
`check_module` alone does not inspect the data paths. Blocks without an
output annotation skip this pass.

A stage can also name an earlier BX module constant. For example, these
annotations give the input stage 2 and the registered output stage 3.

```text
const INPUT = u32:2;
const SAVED = INPUT + u32:1;
block delay(clk, x: u8 @INPUT) -> u8 @SAVED {
    reg q: u8;
    q := x;
    q
}
```

The same names work in per-port annotations such as `@(live: INPUT, saved: SAVED)`.
The constant must be an unsigned integer whose value fits in `u64`. BX treats
`bool` and `u1` alike here, so `false` gives stage 0 and `true` gives stage 1.
Put arithmetic or calls to pure BX helpers in the constant initializer.

Put `#![require_block_timing]` at the top of a `.bx` file to require an output
stage on every block defined there. A missing annotation emits
`missing_block_timing`, which fails compilation by default. Imported files set
their own policy. To exempt one block, put `#[allow(missing_block_timing)]`
above its definition.

```text
#![require_block_timing]

block add_held(clk, en: bool @0, x: u8 @0, r: u8 @1) -> u8 @1 {
    reg q: u8;
    if en { q := x; }
    q + r
}
```

The checker propagates stages from inputs to outputs. A `let` adds zero stages,
combinational operands must align, and a register adds one stage. Each write
guard must align with the data at the write edge, including enclosing guards
in nested `if` statements. In the example, `q` and `r` are both at stage 1.
When `en` is low, `q` holds its previous value and the sum still responds to
`r`.

The output annotation promises that BX can assign the declared stage to the
output. It checks where data and control meet in the datapath; it does not
promise that a new result arrives on that clock. For example, this passes:

```text
block held(clk, en: bool, x: u8) -> u8 @1 {
    reg q: u8;
    if en { q := x; }
    q
}
```

`q` is at stage 1 even when `en` is false and it holds an old value. Returning
`q + x` instead fails because the adder would combine stages 1 and 0. In
`add_held` above, `q + r` passes because both operands are at stage 1, but BX
does not prove that they belong to the same transaction. A stage-1 output can
also come from a stage-1 input rather than a register inside the block, and a
constant can fit any stage.

A register still needs a capture stage, even when its value is unused.
For example, `q := u8:7;` has no input stage to count from. In
`if en { q := u8:7; }`, `en @2` makes `q` available at stage 3.

Unsupported operations such as `array_index` produce an error in an
annotated block rather than silently skipping the contract.

A uniform result such as `-> Ports @1` checks every output port at stage 1.
For different stages, use `-> Ports @(live: 0, saved: 1)` and list every
output port. A tuple's port names are `out_0`, `out_1`, and so on. A field
read such as `p.saved` follows that field's driver. Each aggregate input
supplies a single stage shared by its fields.

A whole registered struct or tuple is checked field by field. For example,
with `x: u8 @0` and `q := Payload { data: x, tag: u8:7 };`, `q.data` is
`@1`. The literal supplies no stage for `q.tag`, so forwarding all of `q`
cannot establish `@1`. If an `@0` enable guards that write, it supplies the
stage for capturing the tag and both fields are `@1`.

Each child instance uses one offset to translate its stages into the parent's
stages. For a child with `x @0`, `r @1`, and an output at `@1`, connecting
`x` at parent stage 4 sets the offset to 4. Connecting `r` at stage 5 then
passes and the output is at stage 5. Connecting `r` at stage 4 fails. A
second instance of the same child can start at a different stage.

A constant argument fits any stage. At least one argument with a known stage
must set the offset, and the checker must be able to follow the other
arguments. A child without an output annotation supplies no stage to its
caller, even if its inputs are annotated. An extern block also supplies no stage.

Stage checking requires a feed-forward path and fixed output stages. An
annotated block with register feedback such as `q := q + x;` or a
case-dependent output such as `@stage(op)` is rejected. Unannotated blocks
can still use feedback.

#### Related work

Dahlia and Filament showed how hardware timing constraints can be checked
at compile time. Dahlia catches resource conflicts such as two parallel
reads that need the same memory port. Filament describes when a port's value
is available relative to a component invocation, so it can catch a caller
that reads a result one cycle too early.
[Dahlia (PLDI 2020)](https://arxiv.org/abs/2004.04852) ·
[Filament (PLDI 2023)](https://arxiv.org/abs/2304.10646)

SUS's latency counting is a close precedent for BX's stage labels. SUS
assigns a latency to each wire and can insert registers to align paths that
meet at an operator. BX checks the registers the author wrote. In
`add_held` above, declaring `r` at `@0` puts the two inputs to `q + r` at
stages 1 and 0, and BX reports the mismatch at the adder.
[Latency Counting in the SUS Language (LATTE 2024)](https://capra.cs.cornell.edu/latte24/paper/4.pdf)

### Calling a block

An unconditional `let` with a child-block call as its initializer creates one persistent child instance. Pass the data inputs in declaration order. Either kind of parent can instantiate a clockless child. A clocked child requires a clocked parent, and BX connects the child's clock and any required reset automatically. Reading the binding multiple times reads the same instance's outputs.

A `const if` can choose the child at compile time. This stage uses a one-cycle
child with the signature `block pipe_reg(clk, x: u8) -> u8`.

```text
#[allow(combinational_block)]
block stage<PIPE: bool>(clk, x: u8) -> u8 {
    let y = const if PIPE { pipe_reg(x) } else { x };
    y
}
```

`stage<true>` contains one instance named `pipe_reg` and binds its output to `y`.
`stage<false>` wires `x` directly to its output and contains no child or mux.
The `allow` attribute permits a design that uses only this bypass specialization
under the default warnings-as-errors setting.

Use `const match` to choose among several implementations. Here the
specialization `stage_by_mode<1>` instantiates one `pipe_reg`.
Mode zero forwards the input directly. Other modes instantiate
`invert_reg`, a child with the same signature.

```text
#[allow(combinational_block)]
block stage_by_mode<MODE: u32>(clk, x: u8) -> u8 {
    let y = const match MODE {
        0 => x,
        1 => pipe_reg(x),
        _ => invert_reg(x),
    };
    y
}
```

For either conditional, write the child call as the whole selected arm of
an unconditional block `let`, a `let` in a structurally unrolled loop, or
the result of a structural `unroll_map!` iteration. A tuple pattern can
supply compile-time bindings to the selected child's arguments or
parametrics. The child's declared port types supply the expected types for
its arguments, and literals in a selected `const match` arm follow the
same inference rules as in a value arm. Each specialization emits only the
selected wiring.

A block `let` can shadow a data input or an earlier `let`. The initializer reads the bindings visible before the statement. For example, `let previous = x; let x = x + u8:1;` keeps the original input in `previous` and makes the sum available as `x`. A binding inside a guarded update is visible only in that guard's body. Clock, reset, register, and deferred wire names remain reserved.

An unqualified name has the same binding whether or not it is followed by parentheses. For example, `let chip = chip(data);` calls the visible child block or extern and then binds `chip` to its result. A subsequent `chip(data)` is an error because the result is not callable. Likewise, a port named `chip` hides a module-level `chip` throughout the block body.

Block lets accept [struct patterns](#struct-let-patterns) and DSLX tuple patterns. For example, `let (valid, (first, .., last)) = packet;` binds the valid bit and the first and last members of the nested tuple. Use `_` to discard one member and `..` to skip zero or more members at that tuple level. An optional annotation after the pattern gives the type of the entire initializer. Each nested tuple pattern must match a tuple of the corresponding shape. In `let (x, previous) = (x + u8:1, x);`, both uses on the right read the previous `x`.

A pattern can also bind a child's tuple result directly, as in `let (valid_out, data_out) = pipe_reg(valid, payload);`. This instantiates the child once, and both bindings read that instance's outputs. Patterns also work in guarded register updates, value-producing `if` arms, and `unroll_for!` bodies.

```text
struct LaneOut { data: u8, valid: bool }
extern block lane(clk, rst, x: u8) -> LaneOut;

block pair(clk, x: u8, y: u8) -> (LaneOut, LaneOut) {
    let left = lane(x);
    let right = lane(y);
    (left, right)
}
```

Use the same call syntax for a BX block. By default, the child may be declared later in the module. An `extern block` declaration supplies the signature of an existing block in the linked IR package. Include `clk` if the linked block has a clock port and `rst` if it has a reset port. BX checks data-port names, directions and types. It identifies the physical clock and reset by their roles and checks that the reset policy matches. Inside the parent, the result has the child's declared type, so `left.valid` selects one output.

### Naming a child instance

By default, BX names hardware instances after the called block. The `let`
binding names the result in BX. Within a parent, one implicitly named call
to `delay` produces `delay`. Two produce `delay__0` and `delay__1` in
elaboration order. Calls in unrolled loops and calls to different
specializations of `delay` share this numbering. BX skips names reserved
by ports, registers, assertion labels and other instances, including
explicitly named ones. If `delay` itself is unavailable, even a single
call gets the first available numbered name.

Use `#[instance_name("left")]` on a `let` that directly instantiates a block
to choose the instance name in Block IR and generated SystemVerilog.
Destructured bindings also accept the attribute.

```text
block delay<T>(clk, data: T) -> T {
    reg q: T;
    q := data;
    q
}

pub block pair(clk, x: u8, y: u8) -> (u8, u8) {
    #[instance_name("left")]
    let a = delay(x);
    let b = delay(y);
    (a, b)
}
```

The two hardware instances are `left` and `delay`. Renaming either binding
preserves both names. If an existing hierarchy path depends on the old
binding-based name `b`, add `#[instance_name("b")]` to the second `let`.

The attribute takes a literal identifier matching
`[A-Za-z_][A-Za-z0-9_]*`. String interpolation and reserved XLS IR and
SystemVerilog names are unsupported. Explicit names must be unique within
the entire declaring block, including nested scopes. The hardware name
must be distinct from ports, registers, assertion labels and other
explicitly named instances. An ordinary value binding or deferred wire can
share the instance name.

Inside `unroll_map!` and `unroll_for!`, put the attribute on the `let`
in the loop body. BX appends a zero-based iteration ordinal for each
enclosing loop, outermost first. For example, `#[instance_name("lane")]`
in a loop over `u32:4..u32:6` produces `lane_0` and `lane_1`. BX checks
each expanded hardware name for collisions.

By default, `bx2ir` emits PIR and records the explicit name in
`source_name`. Inside unrolled loops, `source_replica_index` records
the same ordinals used in the hardware name. For example, `lane_1`
carries `source_name=lane, source_replica_index=[1]` even though its
loop variable is 5. A named instance outside a loop has only
`source_name`. Implicitly named instances have neither attribute.

Two nested loops of lengths 3 and 2 produce six copies. For example,
`lane_1_0` has `source_replica_index=[1, 0]`. PIR infers the shape
`[3, 2]` from all six indices. A loop with one iteration contributes
a zero index and retains its dimension of size 1.

For upstream XLS tools, use `--ir-format=xls-compatible`. Both
[`--extension-lowering` strategies](../xlsynth-driver/README.md#ir-output-formats)
preserve the concrete hardware names while omitting source names and
replica metadata.

### Selecting named instances for hoisting

Naming a child leaves the hierarchy intact. [`ir-block-hoist`](../xlsynth-driver/README.md#ir-block-hoist)
and [`ir-block-replace`](../xlsynth-driver/README.md#ir-block-replace) share the
same [scoped paths](../xlsynth-driver/README.md#scoped-instance-paths).
An optional `scope` names a concrete block exactly as printed in PIR.
Each path component must match an explicit `#[instance_name("...")]`
attribute in BX.
In the example above, `left` selects the first block instantiation.
Neither the result binding `a` nor the implicit hardware name `delay` is
selectable.

The [RGB pipeline example](../xlsynth-driver/tests/ir_block_hoist_cli.rs) in
`RGB_PIPELINE` runs a transform three times on each color channel.
Save its BX source as `rgb.bx` and the following
[protobuf configuration](../xlsynth-driver/proto/block_transforms.proto) as
`hoists.textproto`.

```textproto
hoists {
  target { path: ["red"] }
  emit_block: "channel_impl"
  ports { instance_port: "x" external: true }
  ports { instance_port: "out" hoisted_port: "red_result" }
}
hoists {
  target { path: ["blue"] }
  emit_block: "channel_impl"
  ports { instance_port: "x" external: true }
  ports { instance_port: "out" hoisted_port: "blue_result" }
}
hoists {
  target { path: ["red", "step", "bias"] }
  ports { instance_port: "x" hoisted_port: "bias_input" }
  ports { instance_port: "out" hoisted_port: "bias_output" }
}
hoists {
  target { path: ["blue", "step", "bias"] }
  ports { instance_port: "x" hoisted_port: "bias_input" }
  ports { instance_port: "out" hoisted_port: "bias_output" }
}
```

These paths can match anywhere in the hierarchy. In this example,
only the top instantiates `red` and `blue`. The first two entries hoist
`red` and `blue` and share one `channel_impl` definition. Each names a
different input on the remaining mixer logic, `red_result` or
`blue_result`. The channel inputs come directly from the wrapper, so
they need no new logic ports.

Bind each non-clock `instance_port` exactly once. Here `external: true`
connects `x` to the original wrapper input. That input can also feed the
remaining mixer logic. The `hoisted_port` on `out` creates a mixer input
for the channel result. The last two requests both select `step.bias`
relative to `channel_impl` and use the same port names there. Including
`red` or `blue` in each target keeps the green channel's increments intact.

`emit_block` independently controls who supplies the implementation.
Omitting it leaves the increment implementation to the caller.

Each step matches every loop replica of the named instantiation. For
example, `red.step.bias` selects the increment in `step_0`, `step_1` and
`step_2` under `red`. The compiler specializes enclosing blocks when
different uses of a definition require different hoists. At each selected
step, replicas within a parent must reference the same concrete block.
For example, BX can instantiate `transform<i>` in an unrolled loop, but
`ir-block-hoist` reports an unimplemented operation if the selected replicas
refer to different specializations.

```sh
xlsynth-driver bx2ir rgb.bx > rgb.ir
xlsynth-driver ir-block-hoist rgb.ir --logic-top=mixer --output-dir=out --hoists=hoists.textproto
xlsynth-driver block2sv out/mixer.block.ir > out/mixer.sv
xlsynth-driver block2sv out/channel_impl.block.ir > out/channel_impl.sv
```

`rgb.ir` contains the complete executable design. Keep it in PIR format so
`ir-block-hoist` can read the source names. The command writes the shared channel
implementation to `out/channel_impl.block.ir` and the remaining logic to
`out/mixer.block.ir`. Use `--ir-format=xls-compatible` on `ir-block-hoist` to
omit source names and replica metadata from these outputs after path
resolution. The wiring manifest is independent of the output format.

List order has no effect. Each instance is exposed at the nearest
enclosing emitted module, or at the top if none is selected. Paths
sharing an emitted module name must resolve to the same concrete block
with the same nested hoists and port bindings. Use separate module
names for different implementations. Unmatched paths and conflicting
hoists fail the build.

The version 5 manifest in `out/manifest.json` describes how to reconnect
each entry in `modules`.
The `model` field names the original wrapper interface in `models`.
For each instance, `emitted_block` names the generated implementation.
If absent, supply an implementation of the instance's `model` externally.

The manifest records each dotted source path in `instance_path`,
relative to the enclosing module. The `path` array identifies the concrete
replica. In `channel_impl`, all three increments have `instance_path` equal
to `step.bias`. The second one's `path` is `["step_1", "bias"]`. It inherits
`replica_shape` of `[3]` and `replica_indices` of `[1]` from `step`, even
though `bias` itself is outside a loop in `transform`.

Each step computes the value sent to its increment's `x` pin.
`channel_impl` drives all three values through one `bits[8][3]` output
named `bias_input`. It receives the three results on the `bias_output`
input of the same type. The second increment's `connections.out` is
`{"port": "bias_output", "indices": [1]}`, selecting the middle byte.
The [driver guide](../xlsynth-driver/README.md#replicated-ports-in-the-manifest)
shows how indices compose across nested loops and blocks.

Each module has its own set of nets. Reconstruct it as follows.

- Connect each child pin according to its `connections` map. A string
  names a whole net. An object selects an element of `port` using
  `indices` in order. Read pin directions and widths from the child's
  original model. The `clock` map records the shared clock separately.
- Connect each data port listed in `logic_ports` on the emitted logic
  module to the net of the same name. A child input computed in the logic
  uses a logic output. A child result consumed in the logic uses a logic
  input.
- Connect original wrapper inputs to their namesake nets. For each
  original output, use the connection in `output_drivers` if present,
  otherwise use the net of the same name.

For example, consider `#[instance_name("pipe")] let y = delay(x);` in
a block that returns `y`. The wrapper connects both data ports directly.

```textproto
hoists {
  target { path: ["pipe"] }
  ports { instance_port: "d" external: true }
  ports { instance_port: "out" external: true }
}
```

The manifest records both connections.

```json
{
  "logic_ports": [],
  "output_drivers": {"out": "pipe__out"},
  "instances": [
    {
      "path": ["pipe"],
      "instance_path": "pipe",
      "model": "delay",
      "clock": {"clk": "clk"},
      "connections": {"d": "x", "out": "pipe__out"}
    }
  ],
  "model": "wrapper"
}
```

The wrapper connects `x` straight to `pipe.d` and drives `out` from
`pipe.out`. The emitted logic module retains only its clock. If other
logic also consumes `y`, replace the second binding with
`ports { instance_port: "out" hoisted_port: "pipe_result" }`.
The emitted logic receives `pipe_result` and drives its original `out`
port from it. The wrapper connects `out` to that logic output, so
`output_drivers` is empty. You can request this feedthrough even if
nothing else in the logic consumes `y`.

For a wire between two hoisted instances, mark both ends `external: true`
to connect them in the wrapper, or give both ends a `hoisted_port` to
route the wire through the emitted logic. If the wire also feeds an
adder in the remaining logic, both ends need a `hoisted_port`.

The pass follows whole wires and identity operations through the
hierarchy, including wires between two hoisted children. Inputs driven
by the same IR value share a net. Distinct registers and computations
remain separate. Reset follows its original driver. Slices and arithmetic
stay in the logic.

Rust callers can parse `rgb.ir` and pass the package directly to
[`xlsynth_pir::block_hoist::hoist_paths`](../xlsynth-pir/src/block_hoist/paths.rs).

### Deferred wire bindings

Declare a wire with `let name: Type;` in a block body. You can read
it after the declaration, including before its driver and when inferring a
generic child block's type parameters. Supply exactly one unconditional
driver with `name = value;`. The driver may be an `if` expression. For
feedback, pass the wire to the child call, then drive it from the call's
result. A scalar result is the bound value itself. Use `.0` for a tuple
member or `.field` for a struct member.

The wire's type must be nameable in the module that declares it. If a
library's feedback path carries a private type, expose a public type alias
or encapsulate the feedback in a library block.

```text
block delay<T>(clk, data: T) -> T {
    reg q: T = zero!<T>();
    q := data;
    q
}

pub block accumulate(clk, step: u8) -> u8 {
    let next: u8;
    let current = delay(next);
    next = current + step;
    current
}
```

The register in `delay` breaks the feedback path across cycles. BX checks
same-cycle dependencies between child ports and reports combinational cycles
at their participating source connections. When a block returns a struct from
a pure helper, BX traces each selected field back to the inputs it uses. For
a ready/valid stage, this lets registered data flow forward while ready flows
back through the same two instances.

Inside a block, `unroll_map!` and `unroll_for!` can declare and drive
wires in the same places where they can instantiate children. Each iteration
gets its own wire. Using `delay` above, the following block keeps a separate
running total for each lane.

```text
pub block totals(clk, steps: u8[2]) -> u8[2] {
    unroll_map! step in steps {
        let next: u8;
        let current = delay(next);
        next = current + step;
        current
    }
}
```

Declare the wire and supply its driver in the same loop body. A nested
loop can read the wire, but cannot provide its driver. The wire's name
goes out of scope at the end of the iteration. Ordinary `for` expressions
and pure functions cannot declare wires.

### Generic blocks

Declare a type parameter after the block name and use it for ports, registers, and local type annotations. At each call, BX can infer a type parameter from the data arguments, the expected result type, or a named callback's result.

```text
block pipe_reg<T>(clk, valid_in: bool, data_in: T) -> (bool, T) {
    reg valid_q: bool = false;
    reg data_q: T;
    valid_q := valid_in;
    if valid_in { data_q := data_in; }
    (valid_q, data_q)
}

struct Packet { tag: u8, words: u32[2] }

block packet_stage(clk, valid: bool, packet: Packet) -> (bool, Packet) {
    let stage = pipe_reg(valid, packet);
    stage
}
```

Here the type of `packet` gives `T = Packet`. The valid register clears on reset. The data register loads when `valid` is asserted and holds its last payload through bubbles. Calling `pipe_reg` with a `u32` payload creates a second block definition. Calls with the same payload type reuse one definition, and each call creates an instance with its own registers.

Use `<T, U>` to declare multiple type parameters. You can also spell a type parameter `<T: type>`. Parameters can occur within tuples or fixed-size arrays, as in `pair: (T, U[2])`. Repeated occurrences must agree on the concrete type, including signedness and struct identity. `bool` and `u1` are equivalent.

A block call can supply types explicitly, as in `pipe_reg<Packet>(valid, packet)` or `pipe_reg::<u32>(valid, 0)`. Supply explicit arguments in declaration order. A value or callback argument can skip a type parameter that BX will default or infer.

BX resolves the parametric list from left to right, as DSLX does for functions. Declare a type before a value or callback that uses it, as in `<T: type, INIT: T>` or `<T: type = u8, F: fn(T) -> T>`. A type can still acquire its concrete binding later from a data port, a callback result, or the expected result at the call site.

A type default can refer to earlier type and value parameters. The current type name also shadows any outer declaration in its own default, so `<T: type = T>` requires an explicit type argument. Here `N` gives `T` a default bit width.

```text
#[allow(combinational_block)]
block width<N: u32 = {32}, T: type = uN[N]>() -> u32 {
    bit_count<T>()
}
```

`width()` returns 32, `width<12>()` returns 12, and `width<12, u8>()` returns 8. An explicit type overrides its default. When the type argument is omitted, the declared default determines the port type even if a data argument or expected result has another type. Those operands must still match the specialized signature.

When a payload literal is the only source for an inferred type, give it a width, as in `let stage = pipe_reg(valid, u32:0);`. A concrete wrapper such as `packet_stage` supplies a top for compilation. BX validates each generic signature at declaration time, then checks the body at the concrete types of each instantiated specialization.

### Value parametrics on blocks

A block can take constexpr values of signed and unsigned bit types, `bool`,
hardware enums, and concrete structs. As in BX functions, use a named type
alias to declare a tuple or array value parametric, such as
`type Table = u8[4]; block lookup<LUT: Table>(...)`.
The type of a value parametric can use an earlier binding. For example,

```text
block hold<N: u32, INIT: uN[N] = {zero!<uN[N]>()}>(clk, x: uN[N]) -> uN[N] {
    reg q: uN[N] = INIT;
    q := x;
    q
}
```

For an input of type `u8`, `hold(x)` infers `N = 8` from the input type and
uses a zero reset value. `hold<8, u8:255>(x)` selects a different reset
value. A type-generic declaration can likewise write `hold<T, INIT: T>` and
infer `T` from a port of type `T`, including a tuple or array payload. For
example, with `const IDLE = (false, u8:0);` and `packet: (bool, u8)`,
`hold<IDLE>(packet)` and `hold<(bool, u8), IDLE>(packet)` both use `IDLE` as the register's reset value. An explicit
`INIT` must be constexpr and match the inferred payload type.

For a block declared as `route<SPLIT: bool = {false}>`,
`route(data)` binds `SPLIT` to `false` and `route<true>(data)` binds it to
`true`. Declared defaults take precedence over inference and use the
block's declaration scope. A directly named width, signedness, array length,
or struct argument can be inferred from data types or an expected result type.
Input ports, results, and registers can use a `u32` constexpr expression for
a bit width or array length. For example, `xs: uN[ceillog2(N)][N + u32:1]`
has type `u4[10]` when `N = 9`. For a computed dimension, supply `N`, give
it a default, or infer it from another port.

BX resolves names in the block's declaration scope. At each call it can infer
both the element type `T` and the length `N` from an input of type `T[N]`.
It then evaluates dependent dimensions and checks the concrete port types.
A width can also use `bit_count<T>()` when another input supplies `T`.

The same bindings apply to struct arguments and bit signedness in input and
result types. For example, given `struct Word<N: u32> { data: uN[N] }`,
this block accepts `Word<8>` at a call to `hold<8>(word)`:

```text
block hold<N: u32>(clk, word: Word<N>) -> uN[N] {
    reg q: uN[N];
    q := word.data;
    q
}
```

A port can likewise use an imported struct such as `words::Word<S, N>`
or a bit type such as `xN[S][N]`, where `S` is a Boolean block parameter.
At declaration, BX checks struct arguments that are independent of the
block's parameters. It checks dependent arguments when the block specializes.
For an omitted DSLX parameter, a default that is constant in the struct's
declaration scope can supply the type of a later parameter. For example,
`W: u32 = {u32:8}` makes a subsequent `X: uN[W]` an unsupported `u8`
parameter. When an imported default refers to an unbound block value through
an earlier struct parameter, BX waits for a call to evaluate that default.
The same applies when DSLX cannot resolve the binding in the generic declaration.
BX checks the concrete bit widths and array lengths when a call binds the
struct parameters. For example, an unused block with a value-parametric bit
width can pass declaration checking and then fail for a particular width.

Group named settings in a struct to pass them as a single compile-time
argument. Its fields can determine port dimensions and select block behavior.

```text
struct BufferOpts { depth: u32, register_pop: bool }
const BUFFER_OPTS = BufferOpts { depth: 3, register_pop: false };

block buffer<OPTS: BufferOpts>(clk, xs: u8[OPTS.depth]) -> u8 {
    const_assert!(OPTS.depth > u32:0);
    let last = xs[OPTS.depth - u32:1];
    reg prev: u8 = zero!();
    prev := last;
    const if OPTS.register_pop { prev } else { last }
}

pub block circuit(clk, xs: u8[3]) -> u8 {
    let buffer = buffer<BUFFER_OPTS>(xs);
    buffer
}
```

```text
block storage<W: u32, N: u32>(clk, data: bits[W][N]) -> bits[W][N] {
    reg q: bits[W][N];
    q := data;
    q
}

block samples(clk, data: u12[4]) -> u12[4] {
    let previous = storage(data);
    previous
}
```

Here the input, output, and register each hold four 12-bit words.

```text
block stage<T>(clk, data: T) -> T {
    reg q: T = zero!<T>();
    q := data;
    q
}

block delay<T, N: u32>(clk, data: T) -> T {
    const_assert!(N > u32:0);
    unroll_for! (_, prev): (u32, T) in u32:0..N {
        let next = stage(prev);
        next
    }(data)
}

pub block pipeline(clk, data: u8) -> u8 {
    let delayed = delay<3>(data);
    delayed
}
```

The assertion makes a zero-stage instantiation a compile error. Its predicate
can read a value parametric, a type property such as `bit_count<T>()`, or a
module constant. Input signals and register contents have runtime
values, including registers with constant reset values.

Value arguments can be literals, constant names, or braced expressions such as
`delay<{u32:1 + u32:2}>(data)`. If a block declares both value and callable
parameters, supply their arguments in declaration order. Calls share a block
definition when the concrete types, values, and callback identities all agree.

### Named callbacks on blocks

A block can declare type and callable parameters together. Supply the callback names in angle brackets at the call site. BX first infers types from data inputs, then resolves callbacks in declaration order. Each callback's input types must already be known. Its return type can supply a new type parameter or must agree with one already bound.

For a callback on a parameterized payload, use an inferred type parameter as
in `block stage<T, F: fn(T) -> T>(clk, x: T) -> T`. A callback signature can
also use an earlier value parametric. For `stage<W: u32, F: fn(uN[W]) -> uN[W]>`,
the call `stage<8, step>(x)` requires `step` to accept and return `u8`.

```text
use math;

block advance<In, Out, F: fn(In) -> Out>(clk, prev: (bool, In)) -> (bool, Out) {
    let next = pipe_reg(prev.0, F(prev.1));
    next
}

block pipeline(clk, packet: (bool, u8)) -> (bool, u32) {
    let widened = advance<math::widen>(packet);
    let squared = advance<math::square>(widened);
    squared
}
```

With public DSLX helpers `widen(u8) -> u16` and `square(u16) -> u32`, the first stage produces `(bool, u16)`. That pair supplies both the valid bit and the payload of the second stage. BX emits a direct call to each selected helper. Calls with identical concrete types and callback identities share a block definition. Each call still creates its own hardware instance.

The same syntax accepts local BX functions and signature-checked externs. For example, `extern fn widen(x: u8) -> u16 = "wide_ir";` lets a caller write `advance<widen>(packet)` when lowering into a package containing `wide_ir`. A block body can invoke a callable parameter directly or use it as a `map` callback.

### Replicating child blocks

`unroll_for!` expands one copy of its body for each element of a fixed-length
array or integer range. Array elements and the accumulator can depend on input
ports. A range requires compile-time bounds and supports `lo..hi` and
`lo..=hi`. Each iteration binds the element and the previous accumulator,
evaluates its local lets, and supplies the body result to the next iteration.
Either binder can destructure a tuple. The expression in `}(seed)` supplies
the initial accumulator. An empty iterable returns that seed and creates no
child instances.

```text
block delay(clk, enable: bool, x: u8) -> u8 {
    reg q: u8 = u8:0;
    if enable { q := x; }
    q
}

pub block delay_array(clk, enables: bool[4], xs: u8[4]) -> u8[4] {
    let outputs = unroll_for! (i, acc): (u32, u8[4]) in u32:0..u32:4 {
        let element = delay(enables[i], xs[i]);
        update(acc, i, element)
    }(zero!<u8[4]>());
    outputs
}
```

This block elaborates four independently enabled instances named `delay__0`
through `delay__3`. Nested loops continue the same numbering sequence.
To visit a rectangular grid with one loop, supply an array of coordinate
pairs. The example library's `product<ROWS, COLS>()` function returns those
pairs in row-major order. [grid.bx](examples/grid.bx)

```text
use grid;

pub block delay_grid(clk, data: u8[3][2], enable: bool[3][2]) -> u8[3][2] {
    unroll_for! ((r, c), acc) in grid::product<2, 3>() {
        let element = delay(enable[r][c], data[r][c]);
        update(acc, (r, c), element)
    }(zero!<u8[3][2]>())
}
```

With the `delay` block above, this creates six instances. A coordinate from
this constant array can also supply a child block's value parameter.
BX disambiguates generated names that collide with other declarations.
An unconditional let initializer or block result can elaborate children in
its loop body. Pure loops can also appear inside other value expressions.
`zero!<T>()` supplies an all-zero value of a concrete type and
`update(array, index, value)` returns an array with one element replaced.

### Collecting results with `unroll_map!`

Use `unroll_map! element in iterable { expression }` when each iteration
produces one result. BX collects the results into an array in source order.
The input may be a fixed-length array of runtime values or a range with
compile-time bounds. The binder can unpack a tuple.

```text
fn sum_pairs(pairs: (u8, u8)[3]) -> u16[3] {
    unroll_map! (x, y) in pairs { (x as u16) + (y as u16) }
}
```

In a block, the body can directly return a child block's output. Using the
`grid` library and `delay` block above, this creates six independent
registers and collects their outputs into a flat array.

```text
pub block delay_lanes(clk, data: u8[3][2], enable: bool[3][2]) -> u8[6] {
    unroll_map! (r, c) in grid::product<2, 3>() {
        delay(enable[r][c], data[r][c])
    }
}
```

Lane `r * 3 + c` corresponds to coordinate `(r, c)`. Nest a map over
columns inside a map over rows to collect a two-dimensional array. Each
iteration must produce the same element type. For an empty input, give BX
the output element type through an enclosing return type or a binding such
as `let outputs: u16[0] = unroll_map! x in xs { x as u16 };`. An empty map
creates no child instances.

Pure bodies follow the same element order as DSLX `map`. When the body
instantiates hardware, place the map at an unconditional block binding,
the block result, or inside another structural unroll.

BX bounds total unrolling work per function or block, including nested
iterations, materialized constants, and captured call results. Unrolled
operations also have a budget of 1,048,576 IR type nodes for the runtime
result layouts they produce, including projections for tuple selections.
Repeated references to the same wire reuse its layout.

The [pipeline fixture](tests/fixtures/mul_add.bx) exercises two stages, a separately compiled DSLX multiplier, and load enables.

Hierarchy checks follow tuple fields and ordinary function results through
block instances. For example, a child can return its current register value
and compute its next register value in the same function. Feeding the current
value back to the child is legal if the selected result is independent of
that input. `bx2ir` exposes that independence for consumers that schedule
an entire `invoke` at once. A genuine combinational cycle is an error.

BX limits each scalar to 1,000,000 bits and each array dimension to
2,147,483,647 elements. DSLX enforces the array limit when unifying separate
annotations and can accept a larger dimension through a shared type alias.
BX applies the high-bit check to every concrete array dimension, including
those in aliases and unused declarations.

For example, a port of type `uN[256][8192]` carries 2,097,152 bits. Packing
that array into one scalar would exceed the scalar width limit. The packed
width of an IR type must fit in a host `usize`.
BX also bounds expanded IR layouts at 1,048,576 type nodes. A struct lowers
to a tuple of its fields, and an array stores its element type once.

Operations that materialize an entire value, such as building a register reset
constant, have a separate 1,048,576-unit work limit. Each aggregate value costs
one unit plus its elements' costs. A scalar costs the number of 64-bit words
needed to store it, with a minimum of one word. An empty array also counts
the IR type nodes in its stored element type.

Expanded aggregate nesting, local function call chains, and block hierarchies are limited to 64 levels. A module can elaborate up to 4,096 distinct generic block specializations. Their bodies share an expansion budget of 1,048,576 work units. Each distinct body is checked once. Calls to blocks with callbacks also charge the calling body's budget for materializing data arguments and wiring each instance's ports.
