// SPDX-License-Identifier: Apache-2.0

//! Prepare word-level, fixed-schedule properties for a function prover.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_transition::lower_block_transition;
use xlsynth_pir::ir::Package;
use xlsynth_pir::ir_inline::package_with_reachable_callees;

use super::{TestProgram, compile_tests, proof, proof_bounds, quickcheck, trial_hierarchy};
use crate::lower::LoweredModule;
use crate::{BxWarning, ImportOptions, ResetBehavior};

/// The clocked properties declared in a BX file, in source order.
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
    register_names: Vec<String>,
    choices: Vec<proof_bounds::Choice>,
    /// All properties share the original hardware for concrete replay.
    replay_hardware: Arc<LoweredModule>,
    path: PathBuf,
    active_low: bool,
}

impl BxQuickCheckProof {
    /// Given a solver counterexample, replay an ordinary failure for source
    /// diagnostics or report a bounds-only model directly using the query tag.
    pub fn replay(&self, inputs: &[IrValue]) -> Result<String, String> {
        let predicate = self.package.get_top_fn().ok_or("missing proof predicate")?;
        let params = self
            .program
            .quickcheck_params
            .as_deref()
            .ok_or("expected a block QuickCheck")?;
        let names = &self.register_names;
        if inputs.len() != predicate.params.len() || inputs.len() < params.len() + names.len() {
            return Err(format!(
                "invalid counterexample arity for '{}'",
                self.program.name
            ));
        }
        for (i, (value, param)) in inputs.iter().zip(predicate.param_nodes()).enumerate() {
            if value.type_() != param.ty {
                let subject = if i < params.len() {
                    format!("parameter '{}'", params[i].name)
                } else if let Some(name) = names.get(i - params.len()) {
                    format!("register '{name}'")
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
        let (state, extra) = rest.split_at(names.len());
        let registers = names.iter().cloned().zip(state.iter().cloned()).collect();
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
        trial.replay_counterexample(&self.replay_hardware.package, &self.path)
    }
}

/// Lower each block QuickCheck to a word-level predicate over stimulus and
/// initial state.
pub fn prepare_quickcheck_proofs(
    source: &str,
    path: &Path,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
    warnings_as_errors: bool,
) -> Result<BxProofSuite, String> {
    let compiled = compile_tests(source, path, package, reset, options, warnings_as_errors)?;
    let hardware = Arc::new(compiled.clocked_package.unwrap_or(compiled.package));
    Ok(BxProofSuite {
        properties: quickcheck_cases(
            compiled.suite.programs,
            &compiled.checked,
            &hardware,
            path,
            reset.active_low,
        ),
        warnings: compiled.warnings,
    })
}

/// Build bounded properties against the same clocked hardware as induction.
pub(super) fn quickcheck_cases(
    programs: Vec<TestProgram>,
    checked: &crate::CheckedModule,
    module: &Arc<LoweredModule>,
    path: &Path,
    active_low: bool,
) -> Vec<BxProofCase> {
    let hardware = &module.package;
    let mut properties = Vec::new();
    for program in programs {
        let Some(params) = &program.quickcheck_params else {
            continue;
        };
        let prepare = || -> Result<_, String> {
            proof::check_block_expansion(hardware, &program.harness)?;
            let flat = trial_hierarchy::flatten_for_trials(hardware, &program.harness)?;
            let transition = lower_block_transition(&flat, &program.harness)?;
            let mut callees = package_with_reachable_callees(&flat, &transition.function)?;
            let checks = proof_bounds::TransitionChecks::prepare(&mut callees)?;
            let domains = quickcheck::Stimulus::for_params(
                params,
                transition.inputs.iter().map(|p| (p.name.as_str(), &p.ty)),
                checked,
            )?;
            let predicate =
                proof::lower_property(&program, &transition, &domains, &callees, &checks)?;
            Ok((
                package_with_reachable_callees(&callees, &predicate)?,
                domains,
                transition.registers.into_iter().map(|r| r.name).collect(),
                checks.choices,
            ))
        };
        let name = program.name.clone();
        let proof = prepare()
            .map_err(|message| {
                if message.starts_with(|c: char| c.is_ascii_digit()) {
                    format!(
                        "{}:{message} (QuickCheck '{}')",
                        path.display(),
                        program.name
                    )
                } else {
                    format!(
                        "{}:{}:{}: QuickCheck '{}': {message}",
                        path.display(),
                        program.position.line,
                        program.position.column,
                        program.name
                    )
                }
            })
            .map(
                |(package, domains, register_names, choices)| BxQuickCheckProof {
                    package,
                    program,
                    domains,
                    register_names,
                    choices,
                    replay_hardware: Arc::clone(module),
                    path: path.to_owned(),
                    active_low,
                },
            );
        properties.push(BxProofCase { name, proof });
    }
    properties
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::empty_package;
    use xlsynth_pir::IrBits;
    use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn_in_package};
    use xlsynth_pir::ir_parser::parse_xls_ir_package;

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
        Arc::get_mut(&mut proof.replay_hardware)
            .expect("only property")
            .package = empty_package("missing");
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
    assert!(v == u8:7);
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
