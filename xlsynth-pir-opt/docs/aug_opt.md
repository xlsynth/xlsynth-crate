# Aug-opt optimizations

The [augmented optimizer](../src/optimizer.rs) applies local PIR rewrites to the
selected top function. In `Sandwich` mode, an initial PIR phase runs before the
first XLS optimization, followed by PIR rounds with XLS optimization after each
round. `PirOnly` mode runs the PIR rounds directly.
Both modes rebuild range and known-bit facts each round.
The rewrites emit ordinary XLS operations; existing PIR extension operations
are preserved across XLS optimization through FFI wrappers.

The driver and the standalone `xlsynth-pir-aug-opt` binary pass g8r's
[gate cost evaluator](../../xlsynth-g8r/src/ir_cost.rs) to
`xlsynth_pir_opt::run_aug_opt_over_ir_text`. The `_with_stats` variant also
reports total and per-pass rewrite counts. See the [crate README](../README.md)
for the library API, custom cost models, command-line flags and migration.

Both modes run a bounded number of rounds (`AugOptOptions::rounds`, default 1),
so opposing rewrites could cause repeated work but would not make this loop
unbounded. The round limit is not a substitute for compatible canonicalization
directions: changes to interacting passes should include stability tests across
repeated rounds, including the libxls passes in sandwich mode.

The initial phase is explicitly scheduled in `apply_pre_xls_rewrites_to_ir_text`.
It currently runs priority-result fusion, which consumes the encode/affine-index/
decode or scalar-predicate structure before XLS narrows arithmetic or distributes
predicate masks.
A pass belongs here when it needs no range analysis and has demonstrated a benefit
from running before XLS changes its input structure. Priority-result fusion also
runs in ordinary PIR rounds to catch newly exposed forms. The other rewrites stay
in the ordinary rounds; mask-to-selection canonicalization runs immediately before
each post-rewrite XLS optimization. Zero rounds skips the initial PIR phase while
retaining the initial XLS optimization in `Sandwich` mode.

The following pseudocode uses `sel(p, [a, b])` for a one-bit selection that
returns `a` when `p` is zero and `b` when it is one. A slice `x[a:b]` contains
bits `a` through `b - 1`. Arithmetic on `N`-bit values is modulo `2^N`, and
shifts retain XLS overshift semantics. The linked source contains the exact
matchers and limits.

## Shift structure

### Affine shift amounts

A shift by a constant plus a zero-extended one-bit flag has only two possible
amounts:

```text
shift(x, zext(p) + K)
  -> sel(p, [shift(x, K), shift(x, (K + 1) mod 2^M)])
```

Here `M` is the amount width. In particular, when `K + 1` wraps, the second
amount is zero. The rewrite supports logical and arithmetic shifts, including
slices of their results, and exposes constant projections for later
simplification. The flag may also be represented by a concatenation with zero
prefix bits, or directly when the amount width is one.

### Constant shift choices

[Constant-choice fusion](../src/passes/constant_shift_choices.rs) recognizes small
decision DAGs whose reachable shift amounts are all constant:

```text
shift(x, sel(p, [A, B]))
  -> sel(p, [shift(x, A), shift(x, B)])
```

It supports logical left and right shifts, including a slice of a logical
right shift. Constant shifts become source-bit projections with zero padding.
The recognizer handles nested indexed and priority selections, exact replicated
one-bit masks, and literal-prefix concatenations with a one-bit suffix. It
preserves selection defaults, priority, shared data, and oversized amounts.
A reachable variable amount rejects the candidate; structural limits bound
recognition and expansion.

Each site is compared independently through a
[`RegionCostEvaluator`](../src/ir_cost.rs), using small regions with the same
boundary inputs and any interior values still needed by outside users. Nearby
wiring and inversion preserve shared controls. Acceptance requires no increase
in either estimated area or delay and a strict improvement in at least one,
with a tolerance for delay roundoff. A tie or tradeoff keeps the original site.

Cost graphs borrow regions of the speculative working function. A proposal
appends replacement nodes before costing; acceptance redirects the original
users, while rejection discards the appended nodes. Sites are processed in
sequence so later proposals see the updated sharing. A local cost evaluation
error discards the working function and propagates to the caller.

For these local comparisons, `GateBuilderCostEvaluator` uses g8r's region
lowering, reachable AND count and graph logical effort. External logic,
arrival times and loads are outside this local model. Downstream gate cleanup
can also affect the final costs.

### Predicates over shifted bits

- **Low bit of a left shift:** `shll(x, s)[0]` becomes
  `x[0] & (s == 0)`. Positive shifts force that output bit to zero.
- **Left-shifted slice compared with a literal:** equality becomes an OR of
  shift-distance tests and the source-bit constraints for each distance.
  Zero literals also account for shifts that force the whole slice to zero.
  The pass limits the number of generated terms.
- **Nonzero low slice of a right shift:** range and known-bit facts can prove
  that every positive in-range shift places a one in the observed slice. The
  rewrite then tests the shift range, with a separate test of the original low
  slice for shift distance zero. It uses known-one bits above the original low
  slice and requires an amount width of at most 64 bits. Overshifts still
  produce zero.

## Comparisons and selections

- **Guarded selection compared with one:**
  `nor(p, ne(sel(p, [x, y]), 1))` becomes `!p & (x == 1)`. This requires the
  same one-bit selector in both positions and a two-case selection without a
  default.
- **Comparison at the most significant bit's value:** for an unsigned `N`-bit
  value, `x > 2^(N-1) || (x == 2^(N-1) && hi)` becomes
  `x[N-1] && (or_reduce(x[0:N-1]) || hi)`. This requires `N >= 2` and a one-bit
  `hi`; the threshold must be the most significant bit's value.
- **Priority selection compared with a literal:** when analysis proves the
  default cannot equal the literal, equality becomes an OR of comparisons
  guarded by which case is actually selected. Each guard excludes earlier
  cases, preserving priority even when several selector bits are set.
- **Predicates over selections:** bit reductions and comparisons with constants
  move into the arms of a selection, leaving a selection of one-bit predicates.
  Ordinary selections must have a one-bit selector and two cases; priority
  selections must have a default. Comparisons require the selected value to
  have a single user to avoid replicating comparisons across several consumers.

## Arithmetic

### Split-adder recovery

[Split-adder recovery](../src/passes/split_adder.rs) recognizes the low sum bit and
upper carry sum as one modular addition. For `x, y: bits[N]`, `N >= 2`, with
one-bit `xlo = x[0:1]` and `ylo = y[0:1]`:

```text
concat(x[1:N] + y[1:N] + zext<N-1>(xlo & ylo), xlo ^ ylo)
  -> x + y
```

The upper arithmetic must have exactly `N-1` bits. Matching allows commuted
operands and reassociated additions, and accepts a zero-prefix concatenation
for the carry extension. Upper arithmetic and the low XOR must have no users
outside the matched expression. Source operands may be shared.

This recovers an ordinary XLS `add` for downstream optimization and operator
mapping. It has no local gate-cost acceptance test: mapped area and delay can
trade off, including after gate cleanup. `AugOptOptions::recover_split_adders`
defaults to `true`; disabling it leaves the other rewrites enabled for
comparisons. `AugOptRewriteStats::split_adders_recovered` counts applications.

The full-width `add` is the preferred aug-opt form of this identity. Aug-opt
rewrites should preserve that direction; choosing a split implementation for
gate cost belongs in downstream mapping. Constant folding or simplification
using additional facts may still eliminate the addition. The regression tests
check that repeated PIR and sandwich rounds produce stable output without
recovering the same addition again.

### Low-bit nonzero through negation

For `x: u32`, `or_reduce(sel(p, [x, -x])[0:8])` becomes
`or_reduce(x[0:8])`: negation modulo `2^8` preserves zero. The
[rewrite](../src/passes/low_bit_nonzero.rs) also handles direct negation, reversed
selection arms, and ORs of slices covering a contiguous low prefix. Offset
or gapped slices do not satisfy this identity.

The rewrite runs in ordinary PIR rounds. It requires the bypassed negation
and optional select to become dead after all replacements; any retained
consumer rejects the combined candidate before costing. It then accepts the
candidate only when the whole-function estimate improves area or delay
without worsening either. With g8r this compares live AND count and graph
logical effort after local folding, hashing and dead-code elimination.
Ties, tradeoffs, and cost errors preserve the input. No additional flag is
needed; `low_bit_nonzero_simplified` reports accepted predicates.

Matching shares a visit budget proportional to function size across all
roots, including shared OR graphs. Once matches exist, the pass makes two
whole-function gate estimates for an eligible combined candidate. The liveness
guard excludes retained arithmetic whose small raw gains can regress after
normal g8r optimization; it does not replace the cost guard or guarantee
native Pareto improvement. Regression fixtures also check normal cut rewriting and
reassociation pipeline with FRAIG disabled.

### Negative-and-nonzero predicates

For `x: s32`, `(x < s32:0) && (x != s32:0)` becomes `x < s32:0`.
The [rewrite](../src/passes/predicate_implication.rs) recognizes a source's sign bit
and its full-width zero/nonzero test, including inverted AND/OR spellings,
nested slices, and either comparison operand order. Other bit ranges, empty
ranges, and different sources are declined. It does not infer relationships
across arithmetic or extensions.

The pass runs before arithmetic equality rewriting in each ordinary PIR round.
It preserves node indices and equivalent values. The removed comparison, its
inversion wrappers, and bypassed Boolean clause nodes must have no remaining
live consumers. Numeric consumers of the common source are allowed.

This is a cheap structural policy: it builds no gate graph and performs no
whole-function trial costing. The consumer guard rejects a known family of
native regressions, but does not guarantee Pareto improvement after heuristic
cut rewriting and reassociation. A retained 27-bit fixture records a native
area/delay tradeoff; the wider FMA cone is a positive case missed by the pinned
XLS optimizer. The proposal remains experimental while these tradeoffs persist.

Liveness and users are computed once per unchanged graph. Clause matching
visits shared nodes once and is bounded to 256 nodes, 32 distinct terms, and
64 steps per wrapper traversal. Predicate descriptors and wide zero checks are
cached. `predicate_implication_simplified` counts initially live changed Boolean
roots, including roots made dead by a simultaneous ancestor rewrite.

### Signed increment positivity

For a width-`N` modular addition, `sgt(add(x, 1), 0)` becomes
`nor(x[N-1], and_reduce(x[0:N-1]))`. This excludes both negative inputs
and the maximum positive input, whose increment overflows. At width one,
the predicate is always false. Either addition operand may hold the
width-matched literal one. Only the comparison is replaced, preserving
any numeric consumers of the addition. This rewrite also runs in PIR-only
mode and does not require downstream AIG optimization.

### Sums compared for equality

Computing `x + y` propagates a carry across the word, but checking a claimed
sum does not. [Sum equality](../src/passes/sum_equality.rs) derives the carry out
of each bit position from the claimed result and compares it with the carry
that the next position needs:

```text
carry_out = (x & y) | ((x | y) & !sum)
x + y == sum  ->  (x ^ y ^ sum) == (carry_out << 1)
a - b == c    ->  the same test for c + b == a
```

Each bit depends on two adjacent positions, leaving only the final
reduction's logarithmic depth. No carry can affect the result when `sum` is all
ones, or when `x` or `y` is only the sign bit. These cases become
`x ^ y == sum`. The full test of a FIFO with `2^(N-1)` entries,
`write_ptr - read_ptr == 2^(N-1)`, is one example.

The rewrite handles `eq` and `ne` of at least five bits when the comparison is
the only live use of the sum or difference. It skips comparisons with two
literal operands, which constant folding solves, and keeps the
`y == 0 - x` form described below. Each site is estimated as a function of its
own and must improve area or delay without worsening either. If both sides are
sums, the first one that qualifies is replaced.
`sum_equalities_without_carry` counts applications. These estimates precede cut
rewriting, so small words can still see a tradeoff in the final mapping.

### Other arithmetic rewrites

- **Sum equal to zero:** `x + y == 0` becomes `y == 0 - x`, exposing a modular
  equation that XLS may simplify further.
- **Sum unequal to all ones:** `x + y != all_ones` becomes `!x != y`, where
  `!x` is the bitwise complement at the same width.
- **Unsigned modulo over selections:** `umod` distributes over selected operands,
  including nested selections on both sides. Constant arms can then fold in
  XLS. The pass limits the number of case combinations it creates.
- **Selected opposite subtracts:** `sel(p, [b - a, a - b])` becomes
  `sel(p, [b, a]) - sel(p, [a, b])`. This requires at least four result bits,
  a two-case one-bit selection without a default, and subtracts used only by
  that selection.

## Canonicalization before XLS optimization

Immediately before each post-rewrite XLS optimization in `Sandwich` mode,
exact Boolean masks can become selections:

```text
value & sign_ext(p)   -> sel(p, [0, value])
value & sign_ext(!p)  -> sel(p, [value, 0])
```

One-bit masks are handled directly. This rule requires a two-operand AND and a
value that depends on the same predicate, allowing XLS to simplify the value
under the selected condition. It leaves an AND that feeds another AND
unchanged. `PirOnly` mode does not run this canonicalization.

## Priority-result fusion

[Priority-result fusion](../src/passes/priority_result_fusion.rs) defaults to
enabled within aug-opt. `AugOptOptions::fuse_priority_results` controls it and
`AugOptRewriteStats::priority_results_fused` counts accepted sites. It rewires
`decode(F(encode(one_hot(x))))` or `1 << F(encode(one_hot(x)))` directly from
the one-hot result. Each affine operation in `F` retains its original modular
width. The zero-input sentinel and overshifts are included. An optional final
`F(...) & sign_ext(p)` selects the wired result when the one-bit predicate is
true and bit zero otherwise.

Scalar predicates on the encoded index are also evaluated for every reachable
one-hot position, including the zero-input sentinel. Supported consumers are
`or_reduce`, `and_reduce`, and `xor_reduce` (optionally on a bit slice), and
equality or unsigned comparisons with literals on either side. The index may
retain exact-width constant addition/subtraction and zero extensions. The pass
ORs the selected one-hot bits, or complements the rejected bits when fewer are
needed. This relies on the exact one-hot invariant, including its sentinel.

For example, `!x[160] && (clz(x: u161) < 2)` becomes `!x[160] && x[159]`.
The result is a single Boolean bit. An all-zero input has
count 161 and returns false. Signed comparisons, masked indices, and arithmetic
after a truncated count are outside this scalar matcher's scope. Empty
reductions remain with ordinary constant folding. Shared count intermediates
can be rewritten together when all live count uses are covered. Shared inputs
and one-hot results remain subject to the whole-function profitability check.

The pass runs before initial XLS optimization and in each requested PIR round.
This preserves semantic index structure before XLS narrows arithmetic or
distributes predicate masks, while allowing later rounds to recognize newly
exposed forms. With zero rounds the pass never runs. All accepted candidates pass
through subsequent XLS optimization in sandwich mode.

The pass emits only ordinary XLS IR. The g8r cost evaluator prepares private
clones of each complete function, preserving external sharing and loads.
The reference profile uses folded/hashed Brent-Kung mapping without range
information, gate DCE, and graph logical effort with beta1=1/beta2=0, before
FRAIG or ABC. The pass requires a strict improvement in live AND count or graph
logical effort without worsening either. The gate-mapping library wrapper forwards its
fold/hash settings. Unsupported shapes, uncovered uses of count/index
intermediates, exhausted node IDs, cost errors, and ties preserve the input.

Results can differ on other backends. Matched Yosys/ABC measurements include
an area/delay tradeoff for a 256-bit affine decoder and a small whole-function
regression for `std::next_pow2(u32)`. Those comparisons are diagnostic. The
driver bases acceptance on raw g8r AND count and graph logical effort.

### Priority count predicates

Single-bit slices of a priority count or its supported affine arithmetic are
scalar predicates too, including slices left after XLS removes a redundant
reduction. They use the same reachable-ordinal evaluation, including the
all-zero input sentinel and each arithmetic operation's original width.

When the selected ordinals are the first `K` positions of an LSB-priority
one-hot value, the same pass reduces the corresponding input bits directly:

```text
or_reduce(one_hot(x, lsb_prio=true)[0:K]) -> or_reduce(x[0:K])
clz(x) >= K -> !or_reduce(x[W-K:W])
```

Here `1 <= K <= W`; the zero-input sentinel is excluded from the selected
prefix. Reversed inputs use their original high bits. Either a predicate's
true set or its complement can supply this prefix, even when the other set
has fewer ordinals.

A singleton truth set tests that the preceding input bits are zero and the
selected bit is set. For `0 < K < W`, this gives:

```text
clz(x) == K -> !or_reduce(x[W-K:W]) && x[W-K-1]
```

The endpoints already use prefix reductions: `clz(x) == 0` tests the MSB,
and `clz(x) == W` tests `x == 0`. A singleton false set handles `!=` by
complementing the same expression. Other truth sets retain the existing
one-hot wiring. The same sharing and whole-function profitability checks
apply to all forms.

The [BVC c0865afd0d0b6b09 sample](https://bvc.xlsynth.org/sites/e722321a3221c2c7fb28a62a2799c00eaba175a4d3cefbfceca1ff331a935810/tech-mapped-asap7/?release=0.79.0&cohort=full-corpus&reference=area&sample=k3-cone-c0865afd0d0b6b09-2f846be040fc)
tests `clz(x: u161) >= 2` inside a Boolean expression that simplifies to
`x[160:161]`. The [regression test](../../xlsynth-g8r/tests/clz_predicate_test.rs) checks
equivalence and stability through the full optimizer.

Scalar priority predicates that share a count are rewritten as a group only
when every live use of the intervening count arithmetic is removed. For example,
two equality tests exposed by bounded shift expansion can use one-hot bits
directly. A retained numeric count or shift amount blocks that group; the
whole-function AND/graph-LE profitability check still applies. Dead count users
do not block a live group. Decoder sharing rules are unchanged.

## Implementation and tests

The pass order and most rewrite tests are in [optimizer.rs](../src/optimizer.rs).
Constant-choice recognition and construction have their own
[module and unit tests](../src/passes/constant_shift_choices.rs).
The [integration tests](../../xlsynth-g8r/tests/) include `aug_opt_*` tests
for equivalence and mapped quality, including local cost decisions and their
composition with XLS optimization.
The [fuzz targets](../fuzz/fuzz_targets/) exercise the complete optimizer
and the constant-shift, low-bit nonzero, predicate implication and
priority-result passes individually.
