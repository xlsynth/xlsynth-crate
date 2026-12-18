# Measuring standalone XLS functions in Lean

For direct comparisons, use one benchmark binary whose proofs all the
drivers understand. Supply the Lean library directory from each driver's
checkout. The driver embeds its own proof tactics, so changing the library
directory cannot add a tactic to an older driver. Compare cases that
both drivers can check. If you adapt a proof, save both scripts and
report those results separately. An unknown tactic tells you nothing
about the largest model Lean can handle.

For each case the benchmark writes fresh source, compiler output, commands,
diagnostics and a JSON result. Keep the output directories outside the source
tree. Large suites can use considerable time, memory and disk.

## Run

From the workspace root, with the release of Lean pinned in
`xlsynth-lean/lean/lean-toolchain`, build once.

```sh
cargo build --release -p xlsynth-driver
cargo build --release -p xlsynth-lean --example ir_scale
```

Run the small correctness cases. Replace `/path/to/lean` with the actual
executable for that release. The last argument must name a new directory.

```sh
target/release/examples/ir_scale target/release/xlsynth-driver /path/to/lean xlsynth-lean/lean xlsynth-lean/examples/ir_scale/smoke.json ../smoke
```

Run the size sweep with the same command, substituting `scale.json` and
`../scale` as a fresh output directory. Or run the four configurations from
[PR 1434](https://github.com/xlsynth/xlsynth-crate/pull/1434) with
`published.json` and that PR's driver. The published runs use
`--partition-size` and `--proof-only`. For large trials, select individual
rows and impose a common process time and memory budget externally. A failed
case leaves evidence and the program exits unsuccessfully after the remaining
rows. A killed process may leave only a partial trial. Never count it as a pass.

The chain sweep includes one operation below, at and above both 160 and
256\. Use `splits.json` with the PR's driver to request those split sizes
explicitly. Inspect the actual module boundaries in each output.

## What each row tests

| Family | Meaning of size | Question |
| --- | --- | --- |
| pr | Computations | Can Lean process the published 6,144 operations with dependencies 1 and 19 positions back? |
| chain | Computations | How deep can one running value go? |
| mixed-rounds | Computations, in groups of four | Can two evolving words share a definition when both the operations and constants change? |
| wide, early | Saved words | How expensive is carrying many outputs across the same computation in different orders? |
| lanes | Computations | Can independent paths sharing a prefix and ending in a reduction benefit from parallel builds? |
| select | Choices | Can one large selector exhaust a limit even with small definitions around it? |
| select-congr | Choices | Can one operator equality prove the same selector property when `simp` runs out of steps? Proof only. |
| aggregate | Array length | Can we index, update and return a large array and another value together? |
| route, duplicates, duplicates-varied, duplicates-six | Live operations in the left top function | Can proofs distinguish the intended calls as the distance between them grows? |
| route-control, duplicates-control | 0 (fixed original fixtures) | Do the original proof scripts still work? |
| route-swap | Same as route | Does the proof reject two reversed wires at the expected proof step? |
| external, sha256 | One file | Supply `ir` and `top` together with size 1. Reserve sha256 for the pinned example below. |

File inputs require the model workflow. For executable trials, every parameter
must be a bit vector. Results can include tuples and arrays. The aggregate rows
exercise local construction, indexing, updates and outputs. They do not
measure unpacking a large array argument.

For example, compare `wide` and `early` at 512. Each computes 512 words
and folds them into a result. One saves all the words first. The other consumes
each word as it arrives. Both have 1,536 operations. Inspect the normalized
input with the following command, using the interval you want to study.

```sh
target/release/examples/ir_scale inspect ../scale/0028/input.ir main 512
target/release/examples/ir_scale inspect ../scale/0034/input.ir main 512
```

This counts values needed to compute the result, excluding parameters.
It uses the exporter's PIR ordering. Check the emitted definitions separately
for actual split locations and for any further transformations.

To check all-input agreement with an independently frozen flat exporter,
run the following on a completed model row. Give the original release
driver, a Lean executable, the row directory and the actual top name.

```sh
target/release/examples/ir_scale compare /path/to/original-driver /path/to/lean ../smoke/0000 main
```

This builds two equality theorems by `rfl` in a separate comparison
directory and prints their axiom dependencies. Both sides import the trial's
copy of `XlsynthLean.IR`. A successful check covers both public entry points
on all inputs under that shared library.

To compare with a frozen exporter, also compare the support source used for
the check with the frozen checkout's `xlsynth-lean/lean/XlsynthLean/IR.lean`.
The partitioner adds `Segment` and `joinAt`, which the flat model never
calls. Check that the definitions used by the flat model are unchanged.
If imports or shared definitions differ, verify their effect separately.
For example, build the flat model with its original support, then compare
the elaborated definitions or prove the changed operations equivalent.
The shared-library check alone does not cover those differences.

Failure may mean that the reference
itself exceeds a limit or that a different proof is needed. Inspect the logs
before drawing a conclusion. This check is outside the timed proof workflow.

A whole-function equality can succeed even when `rfl` fails after
applying both functions to the same input. An importing file may also
rely on simplifying with the equality theorem. After `compare`
succeeds, check these uses from the workspace root.

```sh
cp xlsynth-lean/examples/ir_scale/AgreementClient.lean ../smoke/0000/comparison/
(cd ../smoke/0000/comparison && LEAN_PATH=. /path/to/lean -j1 AgreementClient.lean)
```

The client checks equality of packed results for an arbitrary input.
It also checks that `dsimp`, using each imported agreement theorem as
its only rule, can transfer an arbitrary property of the frozen
function to the candidate function. The typed function can take
multiple arguments. Check proofs that apply it to those arguments
separately.

For a control, run the same checks on a separate row generated with
the original exporter on both sides. If the control passes and the
candidate fails, inspect the first failing step. If the frozen
reference or either agreement theorem fails to build, report that
failure and leave the client unscored.

The client command uses Lean's default limits. Check the preceding
commands and generated Lean options before claiming the entire
comparison uses those limits.

A model row compares the typed result and packed bits with native XLS
interpretation on deterministic inputs. The published chain also has an
independent recurrence. A proof row runs the real preparation and checking
commands. For most arithmetic families it proves that replacing every addition
and subtraction with the opposite operation on a negated second operand
preserves the whole output for every input. The routing and duplicate cases
use `xls_cut`. Run a passing route of the same size alongside each swapped case.
The `route` proof uses `BitVec.eq_zero_or_eq_one` to split on the one-bit
control. `route-control` retains the original script with `bv_decide`.
Report results for different proof scripts separately.

In `mixed-rounds`, the first round transforms `(x, y)` into
`(y, x XOR ((-y) + 2065550767))` with 32-bit wrapping arithmetic.
For round `i`, starting at zero, the constant is the low 32 bits of
`splitmix64(i)`. Take the low 32 bits of `splitmix64(i + 47003)`
modulo 3 to choose reversal, complement or negation, in that order.
Constants can repeat. Each round emits the unary operation, literal,
addition and XOR. The proof swaps the operands of every addition and
uses `xls_congr` with commutativity.

To try 262,144 rounds, run the following suite in place of `smoke.json`.
The model row checks typed and packed results for the original function.
The proof row checks the swapped version for all inputs and builds both
models concurrently. Set `model_jobs` to 1 for serial builds. Limit
memory for the whole process tree when comparing the two settings.

```json
{
  "jobs": 4,
  "cases": [
    {"family": "mixed-rounds", "size": 1048576, "workflow": "model"},
    {"family": "mixed-rounds", "size": 1048576, "workflow": "proof", "model_jobs": 2}
  ]
}
```

At size 135 the duplicate-call cases have 128 arithmetic steps.
`duplicates` repeats reversal, addition and XOR. At step `i`, starting
at zero, `duplicates-varied` uses all 64 bits of `splitmix64(i)`
modulo 3 to choose among those operations in that order. `duplicates-six`
uses all 64 bits modulo 6. Its last three choices are subtraction
(`key - previous`), negation and complement.
Each family supports both workflows. They share a proof that checks the
wiring with two `Eq.trans` steps and `rfl` on each side.

Before trying the proof edits below, check that `XlsynthLean.IR.sliceCalls`
in the proof row's `checked/XlsynthLean/IRDecompose.lean` accepts the
`expandChains` argument. Some drivers provide `xls_kernel_rfl` without
that argument. Keep the original script if either feature is missing.

For larger `duplicates-varied` and `duplicates-six` proofs, try these
edits if the driver includes
[`xls_kernel_rfl`](https://github.com/xlsynth/xlsynth-crate/pull/1449).
In the proof row's directory, copy `proof-source/Proof.lean` to
`Proof.lean`, then edit the copy.

1. Add `import XlsynthTactics.KernelRfl` and change the `sliceCalls` line to

   ```lean
   XlsynthLean.IR.sliceCalls (expandChains := false) app ``Generated.Lhs.ir_invert fun s => do
   ```

   This keeps direct calls visible without expanding arithmetic chains.

1. Replace the `rfl` after the first `refine Eq.trans` with `xls_kernel_rfl`.
   This checks the wiring while the two identical calls still have distinct
   abstract results. Keep the intervening rewrite and the final `rfl`.

Keep both contracts unchanged. To try the other cut order, swap the two
`xls_cut` lines. From the row directory, run the full checker on the same
prepared target with a fresh work directory.

```sh
xlsynth-driver ir-fn-lean-check --target-dir target --proof Proof.lean --proof-theorem ScaleProof.equivalent --reject-native-checks --lean /path/to/lean --work-dir rechecked
```

Record the proof edits. Keep timings for different scripts separate.

The arithmetic scripts match the generated `BitVec.add` and `BitVec.sub`
calls. An older export using `+` and `-` needs the earlier proof rules.
Compare the same IR and theorem and record the change of script.

The `aggregate` and `select-congr` proofs require `xls_congr` in
`XlsynthLean.IRProof`. The right model replaces each `x + i` with
`x - (-i)`. The proof shows that the two operations agree for all
words and applies that equality to the whole function. It preserves
local bindings inside the generated groups. This suite supplies no
alternative `aggregate` proof for drivers without `xls_congr`. You
can still compare execution of the same array model.

Use `select` to measure the simpler proof without the tactic import.
For the same size, `select` and `select-congr` produce identical IR and
claims. Keep their measurements separate.

For timing comparisons, check `proof-source/Proof.lean` in both result
directories.

## Timing and limits

- `first_execution_s` starts at driver export and ends after a fresh Lean
  client imports the result and checks one vector through both entry points.
  Generation of IR, independent answers and the client is outside the timer.
  The later full vector check is a correctness requirement.
- When an argument directly indexes a selector, the full check samples
  up to 32 regularly spaced choices in addition to the boundary and
  seeded inputs. This covers every 32-entry piece of the 1,000-choice
  benchmark. It can still miss individual wrong entries. Use the same
  vector source for both drivers when timing repeated execution.
- Lean still has to compile each check. For inputs or answers longer than
  1024 hexadecimal digits, the client builds the same number from smaller
  pieces. This can save substantial time on large arrays. Use the same
  client generator on both sides of a timing comparison so these savings
  do not count as exporter improvements.
- For execution throughput, change into a completed model row and run
  `env LEAN_PATH=target /path/to/lean --run Vectors.lean 1000`. The client
  decodes the expected answers once, then times 1,000 batches. Each checked
  vector includes input conversion, typed and packed execution and both
  comparisons. Older clients could include the first decoding pass in
  `elapsed_ns` because Lean delayed it until the loop used the answers.
  Regenerate the client on both sides with the same benchmark version.
  Match inputs and repetitions across drivers. The separate
  `first_execution_s` measurement still uses the single-vector client.
- For `shipped` and `remove_overrides` models, both `compile_s` and
  `first_execution_s` include a fresh build of `XlsynthLean.IR`. Exporters
  can put different amounts of work in that library. Older benchmark
  versions prebuilt it for every case. Rerun both sides with the same
  benchmark before comparing times.
- To reproduce the published comparison, use `compile_s` with `published`.
  Each such row builds `XlsynthLean.IR` at normal limits before export,
  outside both timers. All modes time the generated modules and helpers,
  including `IRPartition`. A build manifest schedules groups in order and
  up to `jobs` modules concurrently. Each module gets `-j1`. Pin the entire
  invocation to the same CPUs externally. Noncomputable exports get a
  compile result only.
- `verified_proof_s` covers preparation, staging, compilation and acceptance
  of the named theorem by the driver. The checker builds its own prerequisites.
  `proof_recheck_s` recompiles just the unchanged proof against those models.
  Only the full workflow verifies the theorem and audits its dependencies.
- Proof trials use the driver's default axiom policy. Check
  `measurement.native_checks_replayed` before comparing `verified_proof_s`.
  Zero means the theorem required no native checks. A positive count means
  the audit also trusted Lean's compiler to replay native Boolean checks.
  An absent or null count gives no evidence either way. See `audit.json`
  for the complete checker report. To disallow native checks, rerun the
  recorded checker command with `--reject-native-checks`, a fresh work
  directory and a new report path.
- Each result's `jobs` is the build limit for that workflow. On a model
  trial it is the suite's module limit. A single module builds by itself.
  On a proof trial it is the case's `model_jobs` limit, which defaults to 1.
  For example, `{"family":"pr","size":6144,"workflow":"proof","model_jobs":2}`
  builds both models concurrently, even if the suite limit is 1. Allow
  enough memory for both. Earlier versions recorded the suite limit on
  serial proof rows. Check `logs/check/command` when reading those results.
- The default `limits` value, `shipped`, preserves all emitted settings.
  Inspect `measurement.options` for raised limits. It lists standalone
  option lines in `options_from`, the model target or the checker's staged
  proof tree. If staging failed the tree may be incomplete or only the
  prepared target may be available. Check command lines separately.
  `published` additionally
  uses unlimited heartbeats and recursion depth 40,000. `remove_overrides`
  removes the known standalone numeric increases in a diagnostic copy,
  saving originals and their option lines. The time to edit is excluded.
  A diagnostic success cannot establish that the delivered exporter works
  at default limits.
- `source_bytes` and `olean_bytes` sum files ending in `.lean` and `.olean`
  in that same tree. Model sizes exclude the IR module even when its build
  is timed. They also exclude both clients. Staged proof rows include the
  library, proof and wrapper. Failed rows may have partial counts. Compare
  sizes within each workflow.
- For models see `logs/lean-version` at the suite root and
  `logs/XlsynthLean.IR` in each trial. The compiler version query and
  trial builds use the supplied library's `lean-toolchain` pin.
  For proofs consult each checker's `audit.json` for its compiler version.
- Report model and proof successes, failure stages, size bounds and times
  separately. Use repeated, interleaved runs for comparisons. No timing
  threshold runs in ordinary tests.

## Real SHA-256 input

Fetch the pinned Google XLS example and lower it using the base driver with
its bundled libxls and standard library (v0.65.2). Use the relative input name
shown below. Run the benchmark from the directory containing `sha256.opt.ir`
with the `sha256.json` manifest. It checks the padded empty message and
`abc` against known digests as well as comparing against XLS.

```sh
curl -fsSL https://raw.githubusercontent.com/google/xls/17afe60475f27e64cdf7dd1cd255deb844bca53e/xls/examples/sha256.x -o sha256.x
xlsynth-driver dslx2ir --dslx_input_file sha256.x --dslx_top main --opt=true --aug-opt=false --convert_tests=false > sha256.opt.ir
sha256sum sha256.x sha256.opt.ir
```

The source SHA-256 is
`d2873304c5c0c88e5d5987611418dc397acb29841f9fba2c848fa58f7eae47cd`.
The reference IR SHA-256 on Linux is
`27825f9fb229e51f56c207ea9a58d96b876361134b752b9d97ec6b1b4680c2cd`.
Check source locations and toolchain versions if the IR differs. Reuse the
same IR for every comparison.
