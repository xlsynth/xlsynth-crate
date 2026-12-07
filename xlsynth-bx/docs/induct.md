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
