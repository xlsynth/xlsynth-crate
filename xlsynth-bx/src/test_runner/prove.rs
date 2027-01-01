// SPDX-License-Identifier: Apache-2.0

//! Prepare pure and fixed-schedule BX properties for a function prover.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_inline::{
    extract_modeled_block_hierarchy, flatten_block_for_evaluation, hierarchy_registers,
};
use xlsynth_pir::block_transition::lower_block_transition;
use xlsynth_pir::call_graph::package_with_reachable_callees;
use xlsynth_pir::ir::{Package, Register};

use super::trial_hierarchy::check_layout;
use super::{TestProgram, compile_tests, proof, proof_bounds, quickcheck};
use crate::ast::TestKind;
use crate::lower::AssertionCatalog;
use crate::{BxWarning, CheckedModule, ImportOptions, ResetBehavior};

/// The QuickCheck properties declared in a BX file, in source order.
pub struct BxProofSuite {
    pub warnings: Vec<BxWarning>,
    pub properties: Vec<BxProofCase>,
}

/// A named property and either its proof input or a source diagnostic
/// explaining why it could not be prepared.
pub struct BxProofCase {
    pub name: String,
    pub proof: Result<BxQuickCheckProof, String>,
}

/// A Boolean PIR top and the concrete testbench used to replay solver models.
pub struct BxQuickCheckProof {
    /// This property's Boolean predicate and reachable callees. The predicate
    /// checks BX assertions and independence from arbitrary out-of-range
    /// results of marked array operations.
    pub package: Package,
    program: TestProgram,
    domains: Vec<quickcheck::Stimulus>,
    registers: Vec<Register>,
    choices: Vec<proof_bounds::Choice>,
    /// Uninstrumented function or block harnesses shared across properties.
    replay_package: Arc<Package>,
    assertions: Arc<AssertionCatalog>,
    path: PathBuf,
    active_low: bool,
}

impl BxQuickCheckProof {
    /// Use the original function signature for a pure property. Only blocks
    /// need hierarchy flattening and a transition function for each clock edge.
    fn prepare(
        program: TestProgram,
        replay_package: Arc<Package>,
        assertions: Arc<AssertionCatalog>,
        checked: &CheckedModule,
        path: &Path,
        active_low: bool,
    ) -> Result<Self, String> {
        let params = &program
            .quickcheck
            .as_ref()
            .ok_or("expected a QuickCheck")?
            .params;
        let transition;
        let registers;
        let (mut callees, layout, domains) = match program.kind {
            TestKind::Function => {
                registers = Vec::new();
                let function = program.function(&replay_package)?;
                let layout = proof::HarnessLayout {
                    inputs: function
                        .param_nodes()
                        .map(|p| (p.param_name(), &p.ty))
                        .collect(),
                    clocked: None,
                };
                (
                    proof_bounds::function_property(
                        &replay_package,
                        function,
                        &assertions.effectful,
                    )?,
                    layout,
                    quickcheck::Stimulus::for_function(params, function, checked)?,
                )
            }
            TestKind::Block => {
                proof::check_block_expansion(&replay_package, &program.harness)?;
                let hierarchy = extract_modeled_block_hierarchy(&replay_package, &program.harness)?;
                // Keep the same witness names as random trials, even if an
                // inlined assertion forces a physical register to be renamed.
                registers = hierarchy_registers(&hierarchy)?;
                let flat = flatten_block_for_evaluation(&hierarchy, &program.harness)?;
                transition = lower_block_transition(&flat, &program.harness)?;
                check_layout(&registers, transition.registers.iter().map(|r| &r.ty))?;
                let layout = proof::HarnessLayout {
                    inputs: transition
                        .inputs
                        .iter()
                        .map(|p| (p.name.as_str(), &p.ty))
                        .collect(),
                    clocked: Some(&transition),
                };
                let domains = quickcheck::Stimulus::for_params(
                    params,
                    layout.inputs.iter().copied(),
                    checked,
                )?;
                (
                    package_with_reachable_callees(&hierarchy, &transition.function)?,
                    layout,
                    domains,
                )
            }
        };
        let checks = proof_bounds::TransitionChecks::prepare(&mut callees)?;
        let predicate = proof::lower_property(&program, &layout, &domains, &callees, &checks)?;
        Ok(Self {
            package: package_with_reachable_callees(&callees, &predicate)?,
            program,
            domains,
            registers,
            choices: checks.choices,
            replay_package,
            assertions,
            path: path.to_owned(),
            active_low,
        })
    }

    /// Given a solver counterexample, replay an ordinary failure for source
    /// diagnostics or report a bounds-only model directly using the query tag.
    pub fn replay(&self, inputs: &[IrValue]) -> Result<String, String> {
        let predicate = self.package.get_top_fn().ok_or("missing proof predicate")?;
        let params = &self
            .program
            .quickcheck
            .as_ref()
            .ok_or("expected a QuickCheck")?
            .params;
        if inputs.len() != predicate.params.len()
            || inputs.len() < params.len() + self.registers.len()
        {
            return Err(format!(
                "invalid counterexample arity for '{}'",
                self.program.name
            ));
        }
        for (i, (value, param)) in inputs.iter().zip(predicate.param_nodes()).enumerate() {
            if value.type_() != param.ty {
                let subject = if i < params.len() {
                    format!("parameter '{}'", params[i].name)
                } else if let Some(reg) = self.registers.get(i - params.len()) {
                    format!("register '{}'", reg.name)
                } else if i + 1 == inputs.len() {
                    "bounds_only tag".to_string()
                } else {
                    format!("choice '{}'", param.param_name())
                };
                return Err(format!("invalid counterexample type for {subject}"));
            }
        }
        let (args, rest) = inputs.split_at(params.len());
        for (i, arg) in args.iter().enumerate() {
            if !self.domains[i].admits(arg) {
                return Err(format!(
                    "counterexample is outside the declared stimulus domain for '{}'",
                    params[i].name
                ));
            }
        }
        let (state, extra) = rest.split_at(self.registers.len());
        let registers = self
            .registers
            .iter()
            .zip(state)
            .map(|(r, value)| (r.name.clone(), value.clone()))
            .collect();
        let trial =
            quickcheck::Trial::from_model(&self.program, params, args, registers, self.active_low);
        if let Some((bounds_only, values)) = extra.split_last()
            && bounds_only.bits_equals_u64_value(1)
        {
            return Ok(format!(
                "{}: test '{}': observable assumed_in_bounds violation\n{}\n  {}",
                self.path.display(),
                self.program.name,
                trial.describe_inputs(false),
                proof::describe_choices(&self.choices, values),
            ));
        }
        trial.replay_counterexample(
            &self.replay_package,
            &self.path,
            &self.assertions,
            &self.registers,
        )
    }
}

/// Lower each QuickCheck to a word-level predicate over its arguments and,
/// for blocks, the initial register state.
pub fn prepare_quickcheck_proofs(
    source: &str,
    path: &Path,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
    warnings_as_errors: bool,
) -> Result<BxProofSuite, String> {
    let compiled = compile_tests(source, path, package, reset, options, warnings_as_errors)?;
    let package = Arc::new(compiled.package.package);
    let assertions = Arc::new(compiled.package.assertions);
    let clocked = compiled.clocked_package.map(|m| Arc::new(m.package));
    let mut properties = Vec::new();
    for program in compiled.suite.programs {
        if program.quickcheck.is_none() {
            continue;
        }
        let replay_package = match program.kind {
            TestKind::Function => &package,
            TestKind::Block => clocked.as_ref().unwrap_or(&package),
        };
        let name = program.name.clone();
        let position = program.position;
        let proof = BxQuickCheckProof::prepare(
            program,
            Arc::clone(replay_package),
            Arc::clone(&assertions),
            &compiled.checked,
            path,
            reset.active_low,
        )
        .map_err(|message| {
            if message.starts_with(|c: char| c.is_ascii_digit()) {
                format!("{}:{message} (QuickCheck '{name}')", path.display())
            } else {
                format!(
                    "{}:{}:{}: QuickCheck '{name}': {message}",
                    path.display(),
                    position.line,
                    position.column,
                )
            }
        });
        properties.push(BxProofCase { name, proof });
    }
    Ok(BxProofSuite {
        properties,
        warnings: compiled.warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BlockBackend, BxTestOptions, QuickCheckOptions, empty_package, run_tests_with_options,
        run_tests_with_quickcheck,
    };
    use std::num::NonZeroUsize;
    use xlsynth_pir::IrBits;
    use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn_in_package};
    use xlsynth_pir::ir_parser::{Parser, parse_xls_ir_package};

    const LOOKUP: &str = r#"package linked
fn lookup(i: bits[8] id=1) -> bits[8] {
  xs: bits[8][2] = literal(value=[0, 7], id=2)
  ret v: bits[8] = array_index(xs, indices=[i], assumed_in_bounds=true, id=3)
}"#;

    fn linked_proofs<const N: usize>(
        path: &str,
        source: &str,
        linked: &str,
    ) -> Result<[BxQuickCheckProof; N], String> {
        let suite = prepare_quickcheck_proofs(
            source,
            Path::new(path),
            parse_xls_ir_package(linked).map_err(|e| e.to_string())?,
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
        )?;
        suite
            .properties
            .into_iter()
            .map(|case| case.proof)
            .collect::<Result<Vec<_>, _>>()?
            .try_into()
            .map_err(|_| format!("expected {N} QuickChecks in {path}"))
    }

    fn holds(proof: &BxQuickCheckProof, model: &[IrValue]) -> Result<bool, String> {
        let predicate = proof.package.get_top_fn().unwrap();
        let FnEvalResult::Success(result) = eval_fn_in_package(&proof.package, predicate, model)
        else {
            return Err("symbolic predicate failed to evaluate".into());
        };
        Ok(result.value.bits_equals_u64_value(1))
    }

    #[test]
    fn pure_quickcheck_reuses_expressions_but_not_inputs_across_trials() -> Result<(), String> {
        let source = r#"#[quickcheck] fn cleared(enable: bool, xs: bool[2]) -> bool {
    if enable {
        for x in xs {
            assert_eq(x, false);
        }
    }
    true
}"#;
        let report = run_tests_with_quickcheck(
            source,
            Path::new("pure.bx"),
            empty_package("pure"),
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
            QuickCheckOptions {
                seed: 38,
                trials: NonZeroUsize::new(10).unwrap(),
                cross_check_vastly: true,
            },
        )?;
        let test = &report.tests[0];
        let qc = test.quickcheck.as_ref().unwrap();
        assert_eq!(qc.trials, 2);
        assert!(qc.four_valued.is_none());
        assert_eq!(
            test.failure.as_deref(),
            Some(
                r#"pure.bx:4:13: test 'cleared': assert_eq failed: actual bits[1]:1, expected bits[1]:0
  seed 38, trial 2
  inputs: [enable=bits[1]:1, xs=[bits[1]:1, bits[1]:1]]"#
            )
        );

        let [proof] = linked_proofs("pure.bx", source, "package pure")?;
        let harness = &proof.program.harness;
        assert!(proof.replay_package.get_fn(harness).is_some());
        assert!(proof.replay_package.get_block(harness).is_none());
        // The loop binder is internal, not an extra solver input.
        assert_eq!(proof.package.get_top_fn().unwrap().params.len(), 2);
        let xs = IrValue::make_array(&[IrValue::bool(false), IrValue::bool(true)]).unwrap();
        assert!(holds(&proof, &[IrValue::bool(false), xs.clone()])?);
        let model = [IrValue::bool(true), xs];
        assert!(!holds(&proof, &model)?);
        assert_eq!(
            proof.replay(&model)?,
            r#"pure.bx:4:13: test 'cleared': assert_eq failed: actual bits[1]:1, expected bits[1]:0
  inputs: [enable=bits[1]:1, xs=[bits[1]:0, bits[1]:1]]"#
        );
        Ok(())
    }

    #[test]
    fn function_proof_checks_discarded_helper_results_only_on_active_paths() -> Result<(), String> {
        let source = r#"fn require_set(x: bool) -> bool {
    assert!(x, "required");
    true
}
fn nested(x: bool) -> bool { require_set(x) }
#[quickcheck] fn gated(enable: bool, x: bool, result: bool) -> bool {
    if enable { let _ = nested(x); }
    result
}"#;
        let [proof] = linked_proofs("gated.bx", source, "package gated")?;
        for enable in [false, true] {
            for x in [false, true] {
                for result in [false, true] {
                    let model = [enable, x, result].map(IrValue::bool);
                    assert_eq!(holds(&proof, &model)?, result && (!enable || x));
                }
            }
        }
        assert_eq!(
            proof.replay(&[true, false, true].map(IrValue::bool))?,
            r#"gated.bx:2:5: test 'gated': assertion failed: required
  inputs: [enable=bits[1]:1, x=bits[1]:0, result=bits[1]:1]"#
        );
        Ok(())
    }

    #[test]
    fn function_proof_checks_every_iteration_of_an_asserting_fold() -> Result<(), String> {
        let source = r#"fn verify(x: bool) -> bool { assert_eq(x, true); true }
#[quickcheck] fn all(xs: bool[2]) -> bool {
    for (x, acc) in xs { acc & verify(x) }(true)
}"#;
        let [proof] = linked_proofs("fold.bx", source, "package fold")?;
        for x in [false, true] {
            for y in [false, true] {
                let xs = IrValue::make_array(&[x, y].map(IrValue::bool)).unwrap();
                assert_eq!(holds(&proof, &[xs])?, x && y);
            }
        }
        Ok(())
    }

    #[test]
    fn function_proof_still_rejects_untracked_linked_assertions() {
        let linked = r#"package linked
fn external(x: bits[1] id=1) -> bits[1] {
  t: token = after_all(id=2)
  checked: token = assert(t, x, message="expected set", label="is_set", id=3)
  ret result: bits[1] = identity(x, id=4)
}"#;
        let source = r#"extern fn external(x: bool) -> bool;
#[quickcheck] fn gated(x: bool) -> bool {
    assert!(true, "tracked");
    external(x)
}"#;
        let result = linked_proofs::<1>("gated.bx", source, linked);
        assert_eq!(
            result.err().as_deref(),
            Some(
                "gated.bx: cannot lift effectful IR function 'external' into BX because it contains 'assert'"
            )
        );
    }

    #[test]
    fn procedural_helper_assertions_do_not_require_a_tick() -> Result<(), String> {
        let source = r#"fn require_set(x: bool) -> bool {
    assert!(x, "required");
    true
}
#[quickcheck] block gated(enable: bool, x: bool) -> bool {
    if enable { require_set(x) } else { true }
}"#;
        let [proof] = linked_proofs("procedural.bx", source, "package procedural")?;
        for enable in [false, true] {
            for x in [false, true] {
                let model = [enable, x].map(IrValue::bool);
                assert_eq!(holds(&proof, &model)?, !enable || x);
                if enable && !x {
                    proof.replay(&model)?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn block_proof_samples_helper_assertions_only_at_unmasked_edges() -> Result<(), String> {
        let source = r#"fn require_set(x: bool) -> bool {
    assert!(x, "required");
    true
}
block monitored(clk, enable: bool, x: bool) -> bool {
    if enable { require_set(x) } else { true }
}
#[quickcheck] block gated(enable: bool, x: bool, reset: bool) -> bool {
    let result = monitored(enable, x);
    tick!(rst: reset);
    result
}"#;
        let [proof] = linked_proofs("edge.bx", source, "package edge")?;
        for enable in [false, true] {
            for x in [false, true] {
                for reset in [false, true] {
                    let model = [enable, x, reset].map(IrValue::bool);
                    assert_eq!(holds(&proof, &model)?, reset || !enable || x);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn pure_quickcheck_checks_only_reached_bounds_observations() -> Result<(), String> {
        let source = r#"extern fn lookup(i: u8) -> u8;
#[quickcheck] fn guarded(check: bool) -> bool {
    if check { assert_eq(lookup(2), 7); }
    true
}"#;
        let [proof] = linked_proofs("bounds.bx", source, LOOKUP)?;
        let mut model = [
            IrValue::bool(false),
            IrValue::make_ubits(8, 0).unwrap(),
            IrValue::bool(true),
        ];
        assert!(holds(&proof, &model)?);
        model[0] = IrValue::bool(true);
        assert!(!holds(&proof, &model)?);
        assert_eq!(
            proof.replay(&model)?,
            r#"bounds.bx: test 'guarded': observable assumed_in_bounds violation
  inputs: [check=bits[1]:1]
  arbitrary values: [frame 0 node 3=bits[8]:0]"#
        );
        Ok(())
    }

    #[test]
    fn enum_domain_constrains_stimulus_but_allows_every_initial_register_pattern()
    -> Result<(), String> {
        let source = r#"
enum Op : u2 { Hold = 1, Load = 2 }
block store(clk, input: Op) -> Op {
    reg q: Op;
    q := input;
    q
}
#[quickcheck] block valid_at_power_up(input: Op) -> bool {
    let q = store(input);
    q == Op::Hold || q == Op::Load
}
"#;
        let suite = prepare_quickcheck_proofs(
            source,
            Path::new("enum.bx"),
            empty_package("enum_state"),
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
        )?;
        let proof = suite.properties.into_iter().next().unwrap().proof?;
        let one = IrValue::Bits(IrBits::make_ubits(2, 1).unwrap());
        let zero = IrValue::Bits(IrBits::make_ubits(2, 0).unwrap());
        for (stimulus, holds) in [(one, false), (zero.clone(), true)] {
            let model = [stimulus, zero.clone()];
            let FnEvalResult::Success(result) =
                eval_fn_in_package(&proof.package, proof.package.get_top_fn().unwrap(), &model)
            else {
                return Err("symbolic predicate failed to evaluate".into());
            };
            assert_eq!(result.value, IrValue::bool(holds));
            if holds {
                assert_eq!(
                    proof.replay(&model).unwrap_err(),
                    "counterexample is outside the declared stimulus domain for 'input'"
                );
            } else {
                assert!(
                    proof
                        .replay(&model)?
                        .contains("at tick 0: assertion failed")
                );
            }
        }
        Ok(())
    }

    /// The first field crosses a child port before feeding the helper's
    /// second argument. Proof, replay and RTL simulation must see that it is x.
    #[test]
    fn proof_and_replay_handle_feedback_through_a_childs_helper_result() -> Result<(), String> {
        let package = Parser::new(
            r#"package linked
fn pair(x: bits[1] id=1, y: bits[1] id=2) -> (bits[1], bits[1]) {
  ret p: (bits[1], bits[1]) = tuple(x, y, id=3)
}
block leaf(x: bits[1], d: bits[1], q: (bits[1], bits[1])) {
  x: bits[1] = input_port(name=x, id=4)
  d: bits[1] = input_port(name=d, id=5)
  value: (bits[1], bits[1]) = invoke(x, d, to_apply=pair, id=6)
  q: () = output_port(value, name=q, id=7)
}
block monitor(clk: clock, x: bits[1], out: bits[1]) {
  instantiation child(block=leaf, kind=block)
  x: bits[1] = input_port(name=x, id=8)
  drive: () = instantiation_input(x, instantiation=child, port_name=x, id=9)
  q: (bits[1], bits[1]) = instantiation_output(instantiation=child, port_name=q, id=10)
  first: bits[1] = tuple_index(q, index=0, id=11)
  feedback: () = instantiation_input(first, instantiation=child, port_name=d, id=12)
  out: () = output_port(first, name=out, id=13)
}"#,
        )
        .parse_and_verify_package()
        .map_err(|e| e.to_string())?;
        let source = r#"extern block monitor(clk, x: bool) -> bool;
#[quickcheck] block property(x: bool) -> bool {
    let ok = monitor(x);
    tick!();
    !ok
}"#;
        let path = Path::new("feedback.bx");
        let suite = prepare_quickcheck_proofs(
            source,
            path,
            package.clone(),
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
        )?;
        let proof = suite.properties.into_iter().next().unwrap().proof?;
        assert!(holds(&proof, &[IrValue::bool(false)])?);
        let model = [IrValue::bool(true)];
        assert!(!holds(&proof, &model)?);
        let expected = r#"feedback.bx:5:5: test 'property' at tick 1: assertion failed: quickcheck property returned false
  inputs: [x=bits[1]:1]
  concrete initial registers: []
  stimulus trace: [tick!()]"#;
        assert_eq!(proof.replay(&model)?, expected);

        // Seed zero drives false and then true through the same tuple port.
        let report = run_tests_with_options(
            source,
            path,
            package,
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
            BxTestOptions {
                block_backend: BlockBackend::Vastly,
                cross_check_backend: Some(BlockBackend::Pir),
                quickcheck: QuickCheckOptions {
                    seed: 0,
                    trials: NonZeroUsize::new(2).unwrap(),
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;
        assert_eq!(
            report.tests[0].failure,
            Some(expected.replace("  inputs:", "  seed 0, trial 2\n  inputs:"))
        );
        Ok(())
    }

    #[test]
    fn only_ordinary_failures_require_original_circuit_replay() -> Result<(), String> {
        let source = r#"extern fn lookup(i: u8) -> u8;
#[quickcheck] block mixed(pass: bool) -> bool {
    tick!();
    assert_eq(lookup(u8:2), u8:7);
    pass
}"#;
        let [mut proof] = linked_proofs("mixed.bx", source, LOOKUP)?;
        let zero = IrValue::make_ubits(8, 0).unwrap();
        let mut model = [
            IrValue::bool(false),
            zero.clone(),
            zero,
            IrValue::bool(false),
        ];
        // With the same choices, only one tag can be a solver witness.
        for pass in [false, true] {
            for tag in [false, true] {
                model[0] = IrValue::bool(pass);
                model[3] = IrValue::bool(tag);
                assert_eq!(holds(&proof, &model)?, pass != tag);
            }
        }
        model[0] = IrValue::bool(false);
        model[3] = IrValue::bool(false);
        // Both checks fail. The ordinary failure takes precedence even
        // though the bounds violation occurred at an earlier statement.
        assert_eq!(
            proof.replay(&model)?,
            r#"mixed.bx:5:5: test 'mixed' at tick 1: assertion failed: quickcheck property returned false
  inputs: [pass=bits[1]:0]
  concrete initial registers: []
  stimulus trace: [tick!()]"#
        );

        // Removing the original circuit makes accidental replay impossible.
        proof.replay_package = Arc::new(empty_package("missing"));
        model[0] = IrValue::bool(true);
        model[3] = IrValue::bool(true);
        assert_eq!(
            proof.replay(&model)?,
            r#"mixed.bx: test 'mixed': observable assumed_in_bounds violation
  inputs: [pass=bits[1]:1]
  concrete initial registers: []
  arbitrary values: [frame 0 node 3=bits[8]:0, frame 1 node 3=bits[8]:0]"#
        );
        model[2] = IrValue::make_ubits(8, 7).unwrap();
        assert!(holds(&proof, &model)?);
        model[2] = IrValue::bool(false);
        assert_eq!(
            proof.replay(&model).unwrap_err(),
            "invalid counterexample type for choice 'bx_choice_1_0'"
        );
        Ok(())
    }

    #[test]
    fn loop_snapshots_compare_only_executed_iterations() -> Result<(), String> {
        let linked = r#"package linked
fn lookup(a: bits[8][3] id=1, i: bits[2] id=2) -> bits[8] {
  ret selected: bits[8] = array_index(a, indices=[i], assumed_in_bounds=true, id=3)
}"#;
        let source = r#"extern fn lookup(a: u8[3], i: u2) -> u8;
const DATA: u8[3] = [u8:7, u8:7, u8:7];
#[quickcheck] block snapshots(i: u2) -> bool {
    for _ in u2:0..u2:0 { assert_eq(lookup(DATA, u2:3), u8:7); }
    for index in [u2:0, i] {
        let seen = lookup(DATA, index);
        assert_eq(seen, u8:7);
    }
    true
}"#;
        let [proof] = linked_proofs("snapshots.bx", source, linked)?;
        let predicate = proof.package.get_top_fn().unwrap();
        for index in 0..4 {
            let mut model = vec![IrValue::make_ubits(8, 0).unwrap(); predicate.params.len()];
            model[0] = IrValue::make_ubits(2, index).unwrap();
            *model.last_mut().unwrap() = IrValue::bool(true);
            assert_eq!(holds(&proof, &model)?, index < 3);
        }
        Ok(())
    }

    /// The last edge commits every register even if no output is subsequently
    /// sampled. A later sample uses a fresh arbitrary value only if reached.
    #[test]
    fn committed_register_and_guarded_sample_use_distinct_frames() -> Result<(), String> {
        let linked = r#"package linked
fn lookup(xs: bits[8][2] id=1, i: bits[8] id=2) -> bits[8] {
  ret v: bits[8] = array_index(xs, indices=[i], assumed_in_bounds=true, id=3)
}"#;
        let source = r#"extern fn lookup(xs: u8[2], i: u8) -> u8;
block compare_previous(clk, index: u8) -> u8 {
    let v = lookup([u8:0, u8:7], index);
    reg q: u8;
    q := v;
    q ^ v
}
#[quickcheck] block guarded(observe: bool) -> bool {
    let delta = compare_previous(u8:2);
    tick!();
    if observe { assert_eq(delta, u8:0); }
    true
}"#;
        let [proof] = linked_proofs("guarded.bx", source, linked)?;
        let predicate = proof.package.get_top_fn().unwrap();
        let initial = IrValue::make_ubits(8, 42).unwrap();
        for observe in [false, true] {
            for (first, second) in [(7, 7), (7, 6), (6, 7), (6, 6)] {
                let model = [
                    IrValue::bool(observe),
                    initial.clone(),
                    IrValue::make_ubits(8, first).unwrap(),
                    IrValue::make_ubits(8, second).unwrap(),
                    IrValue::bool(true),
                ];
                assert_eq!(model.len(), predicate.params.len());
                let differs = first != 7 || (observe && second != 7);
                assert_eq!(holds(&proof, &model)?, !differs);
            }
        }
        Ok(())
    }

    /// A reset masks assertions but still clocks registers without a reset
    /// value. A combinational sample observes neither effect.
    #[test]
    fn edge_observations_respect_reset_and_the_tick_schedule() -> Result<(), String> {
        let source = r#"extern fn lookup(i: u8) -> u8;
block store(clk, i: u8, write: bool) -> u8 {
    reg q: u8;
    let v = lookup(i);
    if write { q := v; }
    assert!(v == u8:7, "lookup_is_seven");
    q
}
#[quickcheck] block observe() -> bool { let q = store(u8:2, true); q == q }
#[quickcheck] block edge(reset: bool, write: bool) -> bool {
    let q = store(u8:2, write);
    tick!(rst: reset);
    true
}"#;
        let [observe, edge] = linked_proofs("edges.bx", source, LOOKUP)?;
        let predicate = observe.package.get_top_fn().unwrap();
        let zero = IrValue::make_ubits(8, 0).unwrap();
        let mut model = vec![zero.clone(); predicate.params.len()];
        *model.last_mut().unwrap() = IrValue::bool(true);
        assert!(holds(&observe, &model)?);

        let mut model = vec![zero; edge.package.get_top_fn().unwrap().params.len()];
        *model.last_mut().unwrap() = IrValue::bool(true);
        for reset in [false, true] {
            for write in [false, true] {
                model[0] = IrValue::bool(reset);
                model[1] = IrValue::bool(write);
                assert_eq!(holds(&edge, &model)?, reset && !write);
            }
        }
        Ok(())
    }

    /// Exhaust the legal inputs and power-up states for a small state machine.
    #[test]
    fn predicate_and_concrete_replay_agree_for_every_initial_state() -> Result<(), String> {
        let source = r#"
block store(clk, write: bool, data: bool) -> bool {
    reg value: bool;
    if write { value := data; }
    value
}
#[quickcheck]
block preserves(write: bool, data: bool) -> bool {
    reg before: bool;
    let out = store(write, data);
    before := out;
    tick!();
    before == out
}
"#;
        let suite = prepare_quickcheck_proofs(
            source,
            Path::new("store.bx"),
            empty_package("store"),
            ResetBehavior::default(),
            &ImportOptions::default(),
            true,
        )?;
        let proof = suite.properties.into_iter().next().unwrap().proof?;
        let predicate = proof.package.get_top_fn().unwrap();
        for write in [false, true] {
            for data in [false, true] {
                for initial in [false, true] {
                    let model = [write, data, initial].map(IrValue::bool);
                    let FnEvalResult::Success(result) =
                        eval_fn_in_package(&proof.package, predicate, &model)
                    else {
                        return Err("symbolic predicate failed to evaluate".into());
                    };
                    let holds = !write || initial == data;
                    assert_eq!(result.value, IrValue::bool(holds));
                    let replay = proof.replay(&model);
                    if holds {
                        assert_eq!(
                            replay.unwrap_err(),
                            "solver counterexample passed concrete replay of 'preserves'"
                        );
                    } else {
                        assert!(replay?.contains("at tick 1: assertion failed"));
                    }
                }
            }
        }
        Ok(())
    }
}
