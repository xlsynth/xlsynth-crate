# Proving a BX invariant with `Induct`

Use `Induct` to prove a named `#[invariant]` block with a group of Boolean
`#[lemma]` bindings from that block. The invariant's trailing Boolean is the
property you want to establish on every legal cycle. If the circuit contains
inline block assertions, the final implication must also establish those
assertions on every enabled, nonreset edge.

## Two registers that stay clear

Save this block as `swap_registers.bx`. Reset clears both registers. On each
clock edge they either hold their values or swap them. The
`registers_stay_clear` invariant checks that both registers stay zero for
every legal command. The two lemmas work together because each register takes
the other register's value on a swap.

```dslx
enum Drive : u2 { Hold = 0, Swap = 3 }

#[invariant]
block registers_stay_clear(clk, rst, drive: Drive) -> bool {
    reg a: bool = false;
    reg b: bool = false;
    if drive == Drive::Swap { a := b; b := a; }
    #[lemma] let a_clear = !a;
    #[lemma] let b_clear = !b;
    !(a || b) && (drive == Drive::Hold || drive == Drive::Swap)
}
```

Save the tactic in `induct.json`. Each name refers to a typed Boolean
`#[lemma]` binding on the selected block. Their conjunction forms the
strengthening relation `R`. An empty list represents `true`.

```json
{"tactic": "Induct", "lemmas": ["a_clear", "b_clear"]}
```

```bash
xlsynth-driver bx-prove-invariant swap_registers.bx --invariant registers_stay_clear --tactic_json induct.json
```

BX asks the solver to prove that reset establishes both lemmas, that one legal
clock step preserves their conjunction, and that their conjunction implies the
block's original Boolean result on an arbitrary state and legal input where
the lemmas hold. For a block with only a clock, the initial state is arbitrary.
A failed obligation leaves the proof inconclusive and identifies the check
that failed.

## When to add a `#[lemma]`

Try proving the trailing Boolean directly first. If the induction step stays
open, ask which register values the step can start from that the hardware can
never reach. For example, a two-bit state register might only ever hold
zero or one. If your reasoning depends on that range, write
`#[lemma] let state_in_range = state < u2:2;` at the top level of the
`#[invariant]` block. With `Induct`, include `state_in_range` in the JSON
lemma list. BX then checks the claim against the hardware.

Each failed `Induct` check suggests a different place to look.

- **Reset establishment.** Check the first sample after reset. For example, a
  register whose reset value is zero cannot support a lemma that it is nonzero
  on every cycle.
- **Clock preservation.** Follow the register's next-value logic. In the swap
  example, selecting only `a_clear` admits a starting state with `a = 0` and
  `b = 1`. A swap then sets `a`. Selecting `b_clear` as well lets BX prove
  that both stay clear together.
- **Property implication.** Look for a state and legal input where all selected
  lemmas hold but the trailing Boolean is false. If the state is unreachable,
  identify the register relationship that rules it out. If a trace from reset
  reaches the violation, check the RTL and the property against the design intent.

## Giving a proof for an induction subgoal

The optional `subgoals` object assigns a rule to `initialization`,
`preservation`, or `property`. An omitted subgoal uses `{"rule":"Solve"}`,
which asks the solver to establish it under its existing assumptions.

Use the name of a `fn` or `extern fn` declared in the root BX file when
calling it from a tactic. For example,
if the BX file declares `extern fn flip(x: bool) -> bool = "invert";`,
`{"call":"flip","args":[{"ref":"input.data"}]}` calls the linked function
`invert`. A name without a matching BX declaration can refer directly to a
linked IR function. The following expression compares two registers.

```json
{"call":"same_bit","args":[{"ref":"state.output_q"},{"ref":"state.reference_q"}]}
```

Use `state.<name>` for a register, `input.<name>` for a data input, and
`reset` for the physical reset pin. Use `property` for the trailing Boolean
and `lemma.<name>` for a selected lemma. In a subgoal, the unqualified names
refer to the sample at which the goal is checked. During preservation that
is the next sample. Prefix a name with `current.` or `next.` to choose a
sample explicitly, as in `{"ref":"current.state.q"}`.
When an array read or update marked `assumed_in_bounds` goes out of range,
BX also checks an execution with an arbitrary result for that operation. A `property` or
`lemma.<name>` reference is true when the predicate holds in both executions.
A literal carries its IR type, as in
`{"literal":"bits[8]:0"}`. A predicate must return one bit. Function calls
must type-check for the supplied arguments and be pure and total.

### Proving an intermediate fact with `Have`

`Have` establishes its `fact` with the current assumptions. Its `then`
subgoal can use the established fact to prove the original goal. Both
`proof` and `then` default to `Solve`.

A theorem in `theorems` names its typed parameters, premises, and conclusion.
For example, a gate with a clear data input produces a clear gated value
for either value of its enable. These BX functions express the premise and
conclusion.

```dslx
pub fn clear(x: bool) -> bool { !x }
pub fn gated_clear(x: bool, enable: bool) -> bool { !(x && enable) }
```

The following plan uses that theorem in a block with a `q_clear` lemma, a
register `q`, and an input `enable`. BX first checks the theorem for arbitrary
parameter values. At the use site, it substitutes the typed actual arguments,
requires the premise `clear(q)`, then uses the theorem's conclusion.

```json
{
  "tactic": "Induct",
  "lemmas": ["q_clear"],
  "theorems": {
    "clear_gate": {
      "parameters": {"x": "bits[1]", "enable": "bits[1]"},
      "premises": [{"call": "clear", "args": [{"ref": "param.x"}]}],
      "conclusion": {
        "call": "gated_clear", "args": [{"ref": "param.x"}, {"ref": "param.enable"}]
      }
    }
  },
  "subgoals": {
    "property": {
      "rule": "Have",
      "fact": {"call": "gated_clear", "args": [{"ref": "state.q"}, {"ref": "input.enable"}]},
      "proof": {
        "rule": "UseTheorem",
        "theorem": "clear_gate",
        "arguments": {"x": {"ref": "state.q"}, "enable": {"ref": "input.enable"}},
        "premises": [{"rule": "Solve"}]
      },
      "then": {"rule": "Solve"}
    }
  }
}
```

Supply one rule per premise in declaration order, or omit `premises` on
`UseTheorem` to solve each instantiated premise directly. A failed premise
leaves the application open even if the original goal could be proved another way.

### Transferring a child property with `UseInvariant`

A declaration in `transfers` names a child invariant in the BX file and
describes how one run of the parent corresponds to a run of the child. BX
independently proves the child's original property. Each `state` entry maps a
child register to a typed parent expression. Each `inputs` entry maps a child
data input. The reset pin is mapped by the checker.

In the registered-output example, the parent captures a data bit and the
child captures the same bit XORed with a mask. Its proof-only history bit
`mask_q` records the mask on each edge, with an explicit reset value. The
parent's registered output XORed with `history.mask_q` is the child's
registered output. The same mapping applies to its reference register, so
equality of the child registers implies equality of the parent registers.
Run the following commands from the example directory.
[BX source](../../xlsynth-driver/examples/bx-compositional-invariants/registered_outputs.bx)
and [tactic plan](../../xlsynth-driver/examples/bx-compositional-invariants/registered_outputs.json)

```bash
xlsynth-driver bx-prove-invariant registered_outputs.bx --invariant child_registered
xlsynth-driver bx-prove-invariant registered_outputs.bx --invariant parent_registered --tactic_json registered_outputs.json
```

BX checks initialization, admissibility of the mapped inputs, correspondence
across every legal clock edge including later resets, and implication of the
declared parent `fact` by the child's observation. An optional Boolean
`match` records an additional condition that must hold initially and persist
across edges. History has an `initial` value before the first edge and a
`next` expression evaluated on each pre-edge sample. All history variables
update together. Their initializers see parent values and fixed indices.
Updates can also read current history. These total expressions give every
legal parent trace a history. The exported `fact` refers to parent values
and fixed indices. Using the mask from two edges ago
breaks edge correspondence while the standalone child property still proves.

To consume this declaration, use `{"rule":"UseInvariant","transfer":"registered","sample":"current"}`.
Initialization observes the first post-reset sample for a block with reset.
Preservation exposes both `current` and `next`. The property subgoal exposes
`current`. The child guarantee at a matched current sample can justify the
next edge. The guarantee at the next sample becomes available once the
match across that edge has been proved.

For an indexed transfer, declare an index such as
`"indices":{"i":{"type":"bits[2]","actual":{"ref":"input.selected"}}}`.
Use `index.i` in the state and input mappings and in the transfer's fact.
BX checks correspondence for an arbitrary value held fixed throughout the
trace. At a consuming sample, the fact is instantiated with `input.selected`,
which can select a different lane on each cycle.

#### Guiding the proof of an edge

Use `edge_correspondence.groups` on a transfer when a register update needs
an intermediate fact. Each group names one or more child registers, and each
register can appear in at most one group. BX generates
an equality for each register by evaluating its declared state map after
the parent edge and comparing the result with the value written by the
child on that edge. The group's proof must establish all its equalities.

For example, add the following field to the `registered` transfer in the
registered-output plan. The `Have` rule proves what the parent captured on
this edge. Its continuation then proves the generated equality for the
child's `output_q`, whose state map also uses the updated mask history.

```json
{
  "edge_correspondence": {
    "groups": [
      {
        "registers": ["output_q"],
        "proof": {
          "rule": "Have",
          "fact": {
            "call": "same_bit",
            "args": [
              {"ref": "next.state.output_q"},
              {"call": "on_edge", "args": [{"ref": "current.input.data"}, {"ref": "current.reset"}]}
            ]
          }
        }
      }
    ]
  }
}
```

Each group can use `Solve`, `Have`, and `UseTheorem`. An indexed group can
also apply `UseCurrentChild` at a selected index. In `Have` and
`UseTheorem`, unqualified references
select the next parent sample. Use `current.` or `next.` to name the sample
explicitly, including for history. An `index.<name>` has the same value
at both samples. Each group starts with the current match and the proved
current child observation (`current.child.property`) under legal inputs.
A theorem application must prove every instantiated premise in that scope.
The child observation at the next sample becomes available after the edge
has been proved.

BX uses `Solve` for every unmentioned register (here, `reference_q`) and for
preservation of `match`. Every check must pass on every legal edge, including
an asserted warm reset. Omitting `edge_correspondence` leaves the whole edge
up to `Solve`.

#### Using the current child guarantee at a selected row

Suppose a parent has two rows that reset to zero. On each clock, both rows
load the old value of `row[selected]`. The child has one zero-initialized
register `row` that holds its value. Map the child's register to parent
row `index.i`. To prove the generated register equality for that watched
row, use the child guarantee for the row that the parent reads on this edge.

```json
{
  "registers": ["row"],
  "proof": {
    "rule": "UseCurrentChild",
    "indices": {"i": {"ref": "current.input.selected"}}
  }
}
```

`UseCurrentChild` takes one correctly typed expression per declared index.
Use `current.` references to read the parent sample and its watched
history, or `index.<name>` to read a watched index. BX proves that the
selected indices are valid and that the mapped current child input is
admissible. The group can then use the child's original Boolean observation
with its state, inputs, and history all mapped at those selected indices.

BX proves the family by joint induction on the parent trace. Initialization
establishes the match for every valid index. At the start of an edge each
such index already has its own matched history through the preceding edge.
The read index may change on each clock, and each lookup uses the history
for that index on the same trace. BX can use the child's guarantee at the
next sample once every edge correspondence check closes for an arbitrary
valid watched index.

By default all values of an index's IR type are valid. For example, a
two-row design can use `bits[1]`. A three-row design can declare a
`bits[2]` index with a Boolean `valid` predicate that checks the row number.
All declared validity predicates must hold for the index tuple. They can
refer to any of the fixed indices, which keeps the domain constant along
the trace. Both `UseCurrentChild` and the outer `UseInvariant` check
membership when they instantiate this family.
