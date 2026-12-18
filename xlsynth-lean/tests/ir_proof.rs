// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "lean-tests")]
use std::fmt::Write as _;
use std::fs;
#[cfg(feature = "lean-tests")]
use std::path::PathBuf;

#[cfg(feature = "lean-tests")]
use xlsynth_lean::{
    LeanError, LeanIrAxiomPolicy, LeanIrModelCompilation, LeanIrProofOptions, LeanIrProofSources,
    LeanTheoremName, run_ir_function_equivalence_proof,
    run_ir_function_equivalence_proof_with_options, run_ir_function_equivalence_proof_with_policy,
};
use xlsynth_lean::{LeanModuleName, export_ir_function, prepare_ir_function_equivalence_target};
use xlsynth_pir::ir_parser::Parser;

const IDENTITY: &str = r#"package p
top fn passthrough(unused: (bits[1], bits[7]) id=1, values: bits[3][2] id=2) -> bits[3][2] {
  ret output: bits[3][2] = identity(values, id=3)
}
"#;

// Verifies: The optional tactic works under strict kernel replay.
// Catches: Missing imports and equality failures reported too late for
// fallback.
#[cfg(feature = "lean-tests")]
#[test]
fn kernel_reflexivity_checks_exported_models() {
    let lean = PathBuf::from(
        std::env::var_os("XLSYNTH_LEAN").expect("set XLSYNTH_LEAN to the Lean executable"),
    );
    let pkg = Parser::new(IDENTITY).parse_and_validate_package().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let target = root.join("target");
    prepare_ir_function_equivalence_target(&pkg, None, &pkg, None)
        .unwrap()
        .write_to(&target)
        .unwrap();

    let module = root.join("KernelRflExamples.lean");
    fs::write(&module, include_str!("fixtures/KernelRflExamples.lean")).unwrap();
    let sources = LeanIrProofSources {
        root: root.into(),
        module,
        theorem: LeanTheoremName::new("passthrough_eq").unwrap(),
        modules: vec![],
    };
    let checked = run_ir_function_equivalence_proof_with_policy(
        &lean,
        &target,
        &sources,
        &root.join("work"),
        LeanIrAxiomPolicy::RejectNativeChecks,
    )
    .unwrap();
    assert_eq!(checked.native_checks_replayed, Some(0));
}

// Verifies: Both proof models match the ordinary Lean export byte for byte.
// Catches: A proof-specific layout or mismatched entrypoints.
#[test]
fn proof_target_uses_the_ordinary_export_for_both_models() {
    let pkg = Parser::new(include_str!("fixtures/decomposition/route.ir"))
        .parse_and_validate_package()
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    prepare_ir_function_equivalence_target(&pkg, None, &pkg, Some("reference"))
        .unwrap()
        .write_to(dir.path())
        .unwrap();
    for (side, top) in [("Lhs", None), ("Rhs", Some("reference"))] {
        let module = LeanModuleName::new(format!("Generated.{side}")).unwrap();
        let ordinary = export_ir_function(&pkg, top, &module).unwrap();
        let target = fs::read_to_string(dir.path().join(format!("Generated/{side}.lean"))).unwrap();
        assert_eq!(target, ordinary.lean_source(), "Generated.{side}");
    }
}

#[test]
fn pointwise_target_preserves_argument_and_result_shapes() {
    let pkg = Parser::new(IDENTITY).parse_and_validate_package().unwrap();
    let target =
        prepare_ir_function_equivalence_target(&pkg, Some("passthrough"), &pkg, None).unwrap();
    let dir = tempfile::tempdir().unwrap();
    target.write_to(dir.path()).unwrap();
    assert_eq!(
        fs::read_to_string(dir.path().join("Target.lean")).unwrap(),
        include_str!("goldens/ir_target.lean")
    );
    assert!(!dir.path().join("Check.lean").exists());

    // The argument has the same packed width, but different XLS structure.
    let text = IDENTITY.replace("(bits[1], bits[7])", "bits[8]");
    let other = Parser::new(&text).parse_and_validate_package().unwrap();
    assert!(prepare_ir_function_equivalence_target(&pkg, None, &other, None).is_err());
}

#[cfg(feature = "lean-tests")]
#[test]
fn checks_ir_proofs_and_rejects_unproved_assumptions() {
    let lean = PathBuf::from(
        std::env::var_os("XLSYNTH_LEAN").expect("set XLSYNTH_LEAN to the Lean executable"),
    );
    let pkg = Parser::new(IDENTITY).parse_and_validate_package().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("target");
    prepare_ir_function_equivalence_target(&pkg, None, &pkg, None)
        .unwrap()
        .write_to(&target)
        .unwrap();
    let sources = LeanIrProofSources {
        root: dir.path().into(),
        module: dir.path().join("Identity.lean"),
        theorem: LeanTheoremName::new("identity_proof").unwrap(),
        modules: vec![],
    };
    fs::write(
        &sources.module,
        "import Target\ntheorem identity_proof : Target.Equivalent := by intro first second; rfl\n",
    )
    .unwrap();
    run_ir_function_equivalence_proof(&lean, &target, &sources, &dir.path().join("good")).unwrap();
    assert!(!dir.path().join("good/Check.lean").exists());
    assert!(
        !dir.path()
            .join("good/XlsynthTactics/KernelRfl.olean")
            .exists()
    );
    let libraries = dir.path().join("good/XlsynthLean");
    for module in ["IRProof", "IRDecompose"] {
        assert!(libraries.join(format!("{module}.lean")).is_file());
        assert!(!libraries.join(format!("{module}.olean")).exists());
    }

    fs::write(
        &sources.module,
        r#"import Target
axiom assumed : Target.Equivalent
theorem identity_proof : Target.Equivalent := assumed
"#,
    )
    .unwrap();
    let failure =
        run_ir_function_equivalence_proof(&lean, &target, &sources, &dir.path().join("bad"))
            .unwrap_err();
    assert!(failure.to_string().contains("unverified axiom"));
    fs::write(
        &sources.module,
        r#"import Target
axiom falseCheck : false = true
theorem identity_proof : Target.Equivalent := by cases falseCheck
"#,
    )
    .unwrap();
    let false_check = run_ir_function_equivalence_proof(
        &lean,
        &target,
        &sources,
        &dir.path().join("false-check"),
    )
    .unwrap_err();
    assert!(
        false_check
            .to_string()
            .contains("native Boolean check failed"),
        "{false_check}"
    );
}

#[cfg(feature = "lean-tests")]
#[test]
fn audits_only_the_axioms_reachable_from_the_selected_theorem() {
    let lean = PathBuf::from(std::env::var_os("XLSYNTH_LEAN").expect("set XLSYNTH_LEAN"));
    let ir = "package p\ntop fn c() -> bits[8] { ret z: bits[8] = literal(value=3, id=1) }";
    let pkg = Parser::new(ir).parse_and_validate_package().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("target");
    prepare_ir_function_equivalence_target(&pkg, None, &pkg, None)
        .unwrap()
        .write_to(&target)
        .unwrap();
    let helper = dir.path().join("Helper.lean");
    fs::write(
        &helper,
        r#"import Target
theorem Helper.left : Generated.Lhs.eval = (3 : BitVec 8) := by native_decide
theorem Helper.right : Generated.Rhs.eval = (3 : BitVec 8) := by native_decide
theorem Helper.unused : (1 : Nat) + 1 = 2 := by native_decide
theorem Helper.unfinished : Target.Equivalent := by sorry
"#,
    )
    .unwrap();
    let mut sources = LeanIrProofSources {
        root: dir.path().into(),
        module: dir.path().join("Proof.lean"),
        theorem: LeanTheoremName::new("Proof.viaHelper").unwrap(),
        modules: vec![helper],
    };
    fs::write(
        &sources.module,
        r#"import Helper
theorem Proof.viaHelper : Target.Equivalent := Helper.left.trans Helper.right.symm
theorem Proof.direct : Target.Equivalent := by rfl
theorem Proof.unfinished : Target.Equivalent := Helper.unfinished
"#,
    )
    .unwrap();

    let replayed = run_ir_function_equivalence_proof_with_options(
        &lean,
        &target,
        &sources,
        &dir.path().join("parallel"),
        LeanIrProofOptions {
            model_compilation: LeanIrModelCompilation::Parallel,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(replayed.native_checks_replayed, Some(2));

    let run = |sources: &LeanIrProofSources, policy, work_dir| {
        run_ir_function_equivalence_proof_with_policy(
            &lean,
            &target,
            sources,
            &dir.path().join(work_dir),
            policy,
        )
    };
    let strict = LeanIrAxiomPolicy::RejectNativeChecks;
    let failure = run(&sources, strict, "strict-native").unwrap_err();
    assert!(
        failure.stderr.contains("Helper.left._native")
            || failure.stderr.contains("Helper.right._native"),
        "{failure}"
    );

    sources.theorem = LeanTheoremName::new("Proof.direct").unwrap();
    let checked = run(&sources, strict, "strict-direct").unwrap();
    assert_eq!(checked.native_checks_replayed, Some(0));

    sources.theorem = LeanTheoremName::new("Proof.unfinished").unwrap();
    for (policy, work_dir) in [
        (LeanIrAxiomPolicy::ReplayNativeChecks, "default-sorry"),
        (strict, "strict-sorry"),
    ] {
        let failure = run(&sources, policy, work_dir).unwrap_err();
        assert!(failure.stderr.contains("sorryAx"), "{failure}");
    }
}

#[cfg(feature = "lean-tests")]
#[test]
fn failed_parallel_model_waits_for_its_sibling_and_stops_before_target() {
    let lean = PathBuf::from(std::env::var_os("XLSYNTH_LEAN").expect("set XLSYNTH_LEAN"));
    let pkg = Parser::new(IDENTITY).parse_and_validate_package().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("target");
    let work = dir.path().join("work");
    prepare_ir_function_equivalence_target(&pkg, None, &pkg, None)
        .unwrap()
        .write_to(&target)
        .unwrap();
    for (model, source) in [
        ("Lhs", "#check missingLhs\n"),
        ("Rhs", "#eval IO.println \"completedRhs\"\n"),
    ] {
        // The real model processes report their own arguments before either
        // diagnostic. This also catches an omitted limit on two-core hosts.
        #[cfg(target_os = "linux")]
        let source = format!(
            r#"#eval do
  IO.FS.writeBinFile "{model}.args" (← IO.FS.readBinFile "/proc/self/cmdline")
{source}"#
        );
        fs::write(target.join(format!("Generated/{model}.lean")), source).unwrap();
    }
    // Make Target compile even without Lhs so an unintended build leaves
    // evidence.
    fs::write(
        target.join("Target.lean"),
        "def Target.Equivalent := True\n",
    )
    .unwrap();
    let sources = LeanIrProofSources {
        root: dir.path().into(),
        module: dir.path().join("Proof.lean"),
        theorem: LeanTheoremName::new("equivalent").unwrap(),
        modules: vec![],
    };
    fs::write(
        &sources.module,
        "import Target\ntheorem equivalent : Target.Equivalent := True.intro\n",
    )
    .unwrap();
    let failure = run_ir_function_equivalence_proof_with_options(
        &lean,
        &target,
        &sources,
        &work,
        LeanIrProofOptions {
            model_compilation: LeanIrModelCompilation::Parallel,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(failure.to_string().contains("missingLhs"), "{failure}");
    assert!(!failure.stdout.contains("completedRhs"));
    assert!(work.join("Generated/Rhs.olean").is_file());
    #[cfg(target_os = "linux")]
    for model in ["Lhs", "Rhs"] {
        let args = fs::read(work.join(format!("{model}.args"))).unwrap();
        assert!(
            args.split(|&byte| byte == 0).any(|arg| arg == b"-j2"),
            "{model} compiled without -j2"
        );
    }
    assert!(!work.join("Target.olean").exists());
    assert!(!work.join("Proof.lean").exists());
    assert!(!work.join("UserProof.lean").exists());
}

#[cfg(feature = "lean-tests")]
#[test]
fn checks_nullary_and_inequivalent_functions() {
    let lean = PathBuf::from(
        std::env::var_os("XLSYNTH_LEAN").expect("set XLSYNTH_LEAN to the Lean executable"),
    );
    let text = "package p\ntop fn c() -> bits[1] { ret v: bits[1] = literal(value=0, id=1) }";
    let lhs = Parser::new(text).parse_and_validate_package().unwrap();
    let other = text.replace("value=0", "value=1");
    let rhs = Parser::new(&other).parse_and_validate_package().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let sources = LeanIrProofSources {
        root: dir.path().into(),
        // The IR runner no longer owns Check.lean, so a user module may use it.
        module: dir.path().join("Check.lean"),
        theorem: LeanTheoremName::new("Constant.equivalent").unwrap(),
        modules: vec![],
    };
    fs::write(
        &sources.module,
        "import Target\ntheorem Constant.equivalent : Target.Equivalent := by rfl\n",
    )
    .unwrap();
    for (name, right, valid) in [("same", &lhs, true), ("different", &rhs, false)] {
        let root = dir.path().join(name);
        let target = root.join("target");
        prepare_ir_function_equivalence_target(&lhs, None, right, None)
            .unwrap()
            .write_to(&target)
            .unwrap();
        let result =
            run_ir_function_equivalence_proof(&lean, &target, &sources, &root.join("work"));
        assert_eq!(result.is_ok(), valid, "{result:?}");
    }
}

#[cfg(feature = "lean-tests")]
#[test]
fn rejects_a_helper_that_reinterprets_the_generated_goal() {
    let lean = PathBuf::from(std::env::var_os("XLSYNTH_LEAN").expect("set XLSYNTH_LEAN"));
    let zero = "package p\ntop fn c() -> bits[1] { ret v: bits[1] = literal(value=0, id=1) }";
    let one = zero.replace("value=0", "value=1");
    let lhs = Parser::new(zero).parse_and_validate_package().unwrap();
    let rhs = Parser::new(&one).parse_and_validate_package().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("target");
    prepare_ir_function_equivalence_target(&lhs, None, &rhs, None)
        .unwrap()
        .write_to(&target)
        .unwrap();

    // The helper exports syntax into the wrapper and its importers. The
    // declaration it produces proves True even though the two functions differ.
    let helper = dir.path().join("Helper.lean");
    fs::write(&helper, include_str!("fixtures/reinterpret_target.lean")).unwrap();
    let sources = LeanIrProofSources {
        root: dir.path().into(),
        module: dir.path().join("Proof.lean"),
        theorem: LeanTheoremName::new("Proof.equivalent").unwrap(),
        modules: vec![helper],
    };
    fs::write(
        &sources.module,
        "import Helper\ntheorem Proof.equivalent : Target.Equivalent := True.intro\n",
    )
    .unwrap();
    let failure =
        run_ir_function_equivalence_proof(&lean, &target, &sources, &dir.path().join("work"))
            .unwrap_err();
    assert!(
        matches!(
            failure.error.as_ref(),
            LeanError::ProcessFailed {
                operation: "equivalence check",
                stderr,
                ..
            } if stderr.contains("wrong type") && stderr.contains("Target.Equivalent")
        ),
        "unexpected error: {failure}"
    );
}

// Verifies: The tactic follows a wire through a packed word.
// Catches: Selecting the wrong input or failing strict replay.
#[cfg(feature = "lean-tests")]
#[test]
fn project_bit_checks_exported_wiring() {
    let lean = PathBuf::from(
        std::env::var_os("XLSYNTH_LEAN").expect("set XLSYNTH_LEAN to the Lean executable"),
    );
    let pkg = Parser::new(
        r#"package wiring
top fn unpack(flag: bits[1] id=1, data: bits[3] id=2) -> bits[1] {
  word: bits[4] = concat(flag, data, id=3)
  ret high: bits[1] = bit_slice(word, start=3, width=1, id=4)
}
fn direct(flag: bits[1] id=5, data: bits[3] id=6) -> bits[1] {
  ret result: bits[1] = identity(flag, id=7)
}
"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let target = root.join("target");
    prepare_ir_function_equivalence_target(&pkg, None, &pkg, Some("direct"))
        .unwrap()
        .write_to(&target)
        .unwrap();

    let module = root.join("ProjectBitExamples.lean");
    fs::write(&module, include_str!("fixtures/ProjectBitExamples.lean")).unwrap();
    let sources = LeanIrProofSources {
        root: root.into(),
        module,
        theorem: LeanTheoremName::new("ProjectBitExamples.unpack_flag").unwrap(),
        modules: vec![],
    };
    let checked = run_ir_function_equivalence_proof_with_policy(
        &lean,
        &target,
        &sources,
        &root.join("work"),
        LeanIrAxiomPolicy::RejectNativeChecks,
    )
    .unwrap();
    assert_eq!(checked.native_checks_replayed, Some(0));
    assert!(!root.join("work/XlsynthTactics/KernelRfl.olean").exists());
}

#[cfg(feature = "lean-tests")]
#[test]
fn proves_distinct_graphs_and_agrees_with_the_executable_export() {
    let lean = PathBuf::from(
        std::env::var_os("XLSYNTH_LEAN").expect("set XLSYNTH_LEAN to the Lean executable"),
    );
    let lhs = Parser::new(
        r#"package p
fn sum(a: bits[4] id=1, b: bits[4] id=2) -> bits[4] {
  ret s: bits[4] = add(a, b, id=3)
}
top fn lhs(x: bits[4] id=4, y: bits[4] id=5) -> bits[4] {
  ret r: bits[4] = invoke(x, y, to_apply=sum, id=6)
}
"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let rhs = Parser::new(
        r#"package p
top fn rhs(first: bits[4] id=1, second: bits[4] id=2) -> bits[4] {
  ret r: bits[4] = add(second, first, id=3)
}
"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let target = root.join("target");
    prepare_ir_function_equivalence_target(&lhs, None, &rhs, None)
        .unwrap()
        .write_to(&target)
        .unwrap();
    let executable =
        export_ir_function(&lhs, None, &LeanModuleName::new("Plain").unwrap()).unwrap();
    let plain = executable.write_to(root).unwrap();
    let proof = root.join("Adder.lean");
    fs::write(
        &proof,
        r#"import Target
import Plain
import XlsynthLean.IRProof

private theorem flip_add :
    @BitVec.add 4 = (fun x y => BitVec.add y x) := by
  funext x y
  exact BitVec.add_comm x y

private def innerSum : XlsynthLean.IR.Segment (BitVec 4 × BitVec 4) (BitVec 4) :=
  ⟨fun p => BitVec.add p.1 p.2⟩

-- A custom Nat numeral can still call a segment. This example also
-- rewrites the partially applied outer addition.
private def partialSum (x y : BitVec 4) :=
  BitVec.add (BitVec.ofNat 4 (@OfNat.ofNat Nat (nat_lit 0) ⟨(innerSum.run (x, y)).toNat⟩))
private def flippedSum (x y : BitVec 4) :=
  fun z => BitVec.add z (BitVec.ofNat 4 (@OfNat.ofNat Nat (nat_lit 0) ⟨(BitVec.add y x).toNat⟩))

private theorem flipsNested (x y : BitVec 4) : partialSum x y = flippedSum x y := by
  xls_congr flip_add

example (x y : BitVec 4) : partialSum x y = partialSum x y := by
  fail_if_success xls_congr flip_add
  rfl

-- The operator prefix contains a product alias. Match that exact name
-- even when the other side gives the same pair a different name.
@[reducible] private def L := Bool × Bool
@[reducible] private def R := Bool × Bool
private def chooseL : XlsynthLean.IR.Segment Bool L :=
  ⟨fun c => @cond L c (true, false) (false, true)⟩
private def chooseR : XlsynthLean.IR.Segment Bool R :=
  ⟨fun c => @cond R (!c) (false, true) (true, false)⟩

private theorem flipCond (α : Type) : @cond α = fun c x y => @cond α (!c) y x := by
  funext c x y
  cases c <;> rfl

private def left (c : Bool) := chooseL.run c
private def right (c : Bool) := chooseR.run c
example (c : Bool) : left c = right c := by
  fail_if_success xls_congr flipCond R
  -- On a long graph, unfolding the wire types at each use can exhaust
  -- the heartbeat limit. Require both names to expand before comparison.
  run_tac
    Lean.Meta.withCanUnfoldPred (fun config info =>
      if info.name == ``L || info.name == ``R then pure false
      else Lean.Meta.canUnfoldDefault config info) do
        Lean.Elab.Tactic.evalTactic (← `(tactic| xls_congr flipCond L))

private def closedL := chooseL.run true
private def closedR := chooseR.run true
example : closedL = closedR := by
  fail_if_success xls_congr flipCond R
  xls_congr flipCond L

example (a b : BitVec 4) : Generated.Lhs.eval a b = Generated.Rhs.eval a b := by
  -- The operator is inside sum, so the outer call alone cannot match.
  fail_if_success xls_congr flip_add
  change Generated.Lhs.ir_sum a b = Generated.Rhs.eval a b
  fail_if_success xls_congr Eq.refl (@BitVec.add 4)
  first
  | xls_congr (show @BitVec.add 4 = (fun x y => BitVec.add y x) from ?_)
  | xls_congr flip_add

theorem add_commutes : Target.Equivalent := by
  intro a b
  calc
    Generated.Lhs.eval a b = Plain.eval a b := rfl
    _ = b + a := by change a + b = b + a; ir_bv_normalize <;> bv_decide
    _ = Generated.Rhs.eval a b := rfl
"#,
    )
    .unwrap();
    let mut sources = LeanIrProofSources {
        root: root.into(),
        module: proof,
        theorem: LeanTheoremName::new("add_commutes").unwrap(),
        modules: vec![plain],
    };
    run_ir_function_equivalence_proof(&lean, &target, &sources, &root.join("work")).unwrap();
    assert!(root.join("work/XlsynthLean/IRProof.olean").is_file());
    assert!(!root.join("work/XlsynthLean/IRDecompose.olean").exists());

    // Importing a theorem does not make it a declaration of the selected
    // module.
    sources.modules.push(sources.module);
    sources.module = root.join("OnlyImports.lean");
    fs::write(&sources.module, "import Adder\n").unwrap();
    let failure =
        run_ir_function_equivalence_proof(&lean, &target, &sources, &root.join("wrong-origin"))
            .unwrap_err();
    assert!(
        failure
            .to_string()
            .contains("add_commutes must be declared by module OnlyImports"),
        "unexpected error: {failure}",
    );
}

/// Even a helper the proof does not import must compile. Only the driver
/// supplies the two trusted tactic libraries it needs.
#[cfg(feature = "lean-tests")]
#[test]
fn builds_bundled_libraries_for_an_unreferenced_helper() {
    let lean = PathBuf::from(std::env::var_os("XLSYNTH_LEAN").expect("set XLSYNTH_LEAN"));
    let pkg = Parser::new(IDENTITY).parse_and_validate_package().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let target = root.join("target");
    prepare_ir_function_equivalence_target(&pkg, None, &pkg, None)
        .unwrap()
        .write_to(&target)
        .unwrap();
    for module in ["IRProof", "IRDecompose"] {
        fs::write(
            target.join(format!("XlsynthLean/{module}.lean")),
            "invalid Lean source",
        )
        .unwrap();
    }
    let sources = LeanIrProofSources {
        root: root.into(),
        module: root.join("Identity.lean"),
        theorem: LeanTheoremName::new("identity_proof").unwrap(),
        modules: vec![root.join("Helper.lean")],
    };
    fs::write(
        &sources.module,
        "import Target\ntheorem identity_proof : Target.Equivalent := by intro first second; rfl\n",
    )
    .unwrap();
    fs::write(
        &sources.modules[0],
        "import XlsynthLean.IRDecompose\n#check XlsynthLean.IR.sliceCalls\n",
    )
    .unwrap();
    let work = root.join("checked");
    run_ir_function_equivalence_proof(&lean, &target, &sources, &work).unwrap();
    assert!(work.join("Helper.olean").is_file());
    assert!(work.join("XlsynthLean/IRProof.olean").is_file());
    assert!(work.join("XlsynthLean/IRDecompose.olean").is_file());
}

// Verifies: Each routing call's contract uses its own control operand.
// Catches: Reusing the first premise when the next call inverts its control.
#[cfg(feature = "lean-tests")]
#[test]
fn factors_repeated_helper_calls_with_pointwise_contracts() {
    let lean = PathBuf::from(std::env::var_os("XLSYNTH_LEAN").expect("set XLSYNTH_LEAN"));
    let ir = include_str!("fixtures/decomposition/route.ir");
    let reference = Parser::new(ir).parse_and_validate_package().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let module = dir.path().join("RouteProof.lean");
    fs::write(
        &module,
        include_str!("fixtures/decomposition/RouteProof.lean"),
    )
    .unwrap();
    let sources = LeanIrProofSources {
        root: dir.path().into(),
        module,
        theorem: LeanTheoremName::new("RouteProof.equivalent").unwrap(),
        modules: vec![],
    };
    let check = |case: &str, text: &str| {
        let package = Parser::new(text).parse_and_validate_package().unwrap();
        let root = dir.path().join(case);
        let target = root.join("target");
        prepare_ir_function_equivalence_target(&package, None, &reference, Some("reference"))
            .unwrap()
            .write_to(&target)
            .unwrap();
        run_ir_function_equivalence_proof(&lean, &target, &sources, &root.join("work"))
    };
    check("same-control", ir).unwrap();
    let changed = ir
        .replace(
            "ret second:",
            "other: bits[1] = not(p, id=18)\n  ret second:",
        )
        .replace("invoke(p, wired,", "invoke(other, wired,");
    let failure = check("inverted-control", &changed).unwrap_err();
    assert!(
        matches!(
            failure.error.as_ref(),
            LeanError::ProcessFailed {
                operation: "user proof compilation",
                ..
            }
        ) && failure.stdout.contains("~~~p = 0")
            && failure.stdout.contains("routed1_spec hp"),
        "{failure}"
    );
}

// Verifies: Equal calls have separate cut results and their uses stay shared.
// Catches: Merging equal calls or losing a sibling during successive cuts.
#[cfg(feature = "lean-tests")]
#[test]
fn preserves_distinct_calls_with_identical_operands_and_shared_uses() {
    check_duplicate_calls(include_str!("fixtures/decomposition/duplicates.ir"));
}

// Verifies: The same proof works across separate definitions and against a
// short function. Only the two reachable calls should appear in the cut.
#[cfg(feature = "lean-tests")]
#[test]
fn cuts_identical_calls_across_a_group_boundary() {
    check_call_boundary(
        include_str!("fixtures/decomposition/duplicates.ir"),
        check_duplicate_calls,
    );
}

// Reusing the first call's arguments or exchanging the two cut results
// changes the ordered pair. Check each result for all inputs and run it too.
#[cfg(feature = "lean-tests")]
#[test]
fn cuts_reversed_arguments_across_a_group_boundary() {
    let ir = r#"package differences
fn negate(x: bits[8] id=1) -> bits[8] { ret v: bits[8] = neg(x, id=2) }
fn helper(a: bits[8] id=3, b: bits[8] id=4) -> bits[8] {
  ret v: bits[8] = sub(a, b, id=5)
}
top fn both(x: bits[8] id=6, y: bits[8] id=7) -> (bits[8], bits[8]) {
  first: bits[8] = invoke(x, y, to_apply=helper, id=8)
  second: bits[8] = invoke(y, x, to_apply=helper, id=9)
  ret pair: (bits[8], bits[8]) = tuple(first, second, id=10)
}
"#;
    let proof = r#"import Target
import XlsynthLean.IRDecompose

private theorem difference (a b : BitVec 8) : Generated.Lhs.ir_helper a b = a - b := rfl

theorem equivalent : Target.Equivalent := by
  intro x y
  xls_cut (Generated.Lhs.eval x y) at Generated.Lhs.ir_helper using difference as r expect 2
  change (r0, r1, ()) = (x - y, y - x, ())
  rw [r0_spec, r1_spec]

#guard Generated.Lhs.eval 9 4 == (5, 251, ())
"#;
    check_call_boundary(ir, |lhs| {
        check_model_equivalence(lhs, ir, proof, "equivalent")
    });
}

#[cfg(feature = "lean-tests")]
fn check_call_boundary(ir: &str, prove: impl FnOnce(&str) -> String) {
    // Put the live calls at bindings 192 and 193. Pad with a different
    // callee so only those two bindings can satisfy the boundary check.
    let mut padding = String::new();
    for id in 100..291 {
        writeln!(
            padding,
            "  unused{id}: bits[8] = invoke(x, to_apply=negate, id={id})"
        )
        .unwrap();
    }
    let lhs = ir.replace("  first:", &format!("{padding}  first:"));
    let model = prove(&lhs);
    let groups_with_helper = model
        .split("def xls_segment_")
        .skip(1)
        .filter(|body| body.contains("ir_helper"))
        .count();
    assert_eq!(
        groups_with_helper, 2,
        "expected the calls in separate definitions"
    );
}

#[cfg(feature = "lean-tests")]
fn check_duplicate_calls(lhs: &str) -> String {
    check_model_equivalence(
        lhs,
        include_str!("fixtures/decomposition/duplicates.ir"),
        include_str!("fixtures/decomposition/DuplicateProof.lean"),
        "DuplicateProof.equivalent",
    )
}

// A cut can leave arithmetic folded. Inspection must expose the helper's
// result and operators nested inside other bindings that use it.
#[cfg(feature = "lean-tests")]
#[test]
fn inspects_each_operation_after_a_helper_call() {
    let mut ir = String::from(
        "package p\n\
         fn helper(x: bits[8] id=1) -> bits[8] { ret v: bits[8] = not(x, id=2) }\n\
         top fn stage(x: bits[8] id=3) -> bits[8] {\n\
           a4: bits[8] = invoke(x, to_apply=helper, id=4)\n",
    );
    for id in 5..=69 {
        let ret = if id == 69 { "ret " } else { "" };
        let op = if id == 5 { "sub" } else { "add" };
        writeln!(ir, "  {ret}a{id}: bits[8] = {op}(a{}, x, id={id})", id - 1).unwrap();
    }
    ir.push_str("}\n");
    let proof = r#"import Target
import XlsynthLean.IRDecompose
open Lean Meta Elab Tactic

private def unused (x : BitVec 8) : BitVec 8 :=
  let _dead := BitVec.sub x x
  x

private def usesSub (stage : Expr) : MetaM Bool :=
  XlsynthLean.IR.sliceCalls stage ``BitVec.sub fun s => do
    unless s.calls.isEmpty do throwError "unexpected direct subtraction"
    let hasSub := fun (e : Lean.Expr) => (e.find? (·.isAppOfArity ``BitVec.sub 3)).isSome
    if hasSub s.output then return true
    for binding in s.reachable do
      if hasSub (← binding.fvarId!.getDecl).value then return true
    return false

theorem inspected : Target.Equivalent := by
  intro x
  run_tac withMainContext do
    let some (_, app, _) := (← getMainTarget).eq? | throwError "expected an equality"
    unless ← usesSub app do throwError "missing nested subtraction"
    if ← usesSub (mkApp (mkConst ``unused) app.appArg!) then
      throwError "unused subtraction marked reachable"
    XlsynthLean.IR.sliceCalls app ``Generated.Lhs.ir_helper fun s => do
      let [site] := s.calls.toList | throwError "expected one helper call"
      let mut last := site.result
      let mut count := 0
      for binding in s.downstream do
        let mut rhs := (← binding.fvarId!.getDecl).value.consumeMData
        while rhs.isAppOfArity ``BitVec.add 3 do
          count := count + 1
          rhs := (rhs.getArg! 1).consumeMData
        if last == site.result then
          unless rhs.isAppOfArity ``BitVec.sub 3 do throwError "expected initial subtraction"
          rhs := (rhs.getArg! 1).consumeMData
        unless rhs == last do throwError "broken addition chain"
        last := binding
      unless count == 64 && (s.output.find? (· == last)).isSome do
        throwError "expected 64 additions after subtracting from the helper result"
    XlsynthLean.IR.sliceCalls (expandChains := false) app ``Generated.Lhs.ir_helper fun s => do
      let #[site] := s.calls | throwError "expected the same helper call"
      let #[chain] := s.downstream | throwError "expected one folded chain"
      let rhs := (← chain.fvarId!.getDecl).value
      unless (rhs.find? (· == site.result)).isSome && s.output == chain do
        throwError "expected the chain to carry the call result to the output"
      unless ← isDefEq (← mkLetFVars s.bindings s.output) app do
        throwError "the folded slice does not reconstruct the stage"
  rfl
"#;
    let model = check_model_equivalence(&ir, &ir, proof, "inspected");
    assert!(model.contains("ir_stage.chain_1"));
}

#[cfg(feature = "lean-tests")]
fn check_model_equivalence(lhs: &str, rhs: &str, proof: &str, theorem: &str) -> String {
    let lean = PathBuf::from(std::env::var_os("XLSYNTH_LEAN").expect("set XLSYNTH_LEAN"));
    let lhs = Parser::new(lhs).parse_and_validate_package().unwrap();
    let rhs = Parser::new(rhs).parse_and_validate_package().unwrap();
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("target");
    prepare_ir_function_equivalence_target(&lhs, None, &rhs, None)
        .unwrap()
        .write_to(&target)
        .unwrap();
    let sources = LeanIrProofSources {
        root: root.path().into(),
        module: root.path().join("Inspection.lean"),
        theorem: LeanTheoremName::new(theorem).unwrap(),
        modules: vec![],
    };
    fs::write(&sources.module, proof).unwrap();
    run_ir_function_equivalence_proof_with_policy(
        &lean,
        &target,
        &sources,
        &root.path().join("work"),
        LeanIrAxiomPolicy::RejectNativeChecks,
    )
    .unwrap();
    fs::read_to_string(target.join("Generated/Lhs.lean")).unwrap()
}

// Addition and subtraction agree on one bit. The tactic must find the
// operator inside generated groups to prove this change to every step.
#[cfg(feature = "lean-tests")]
#[test]
fn proves_an_operator_rewrite_through_generated_groups() {
    let chain = |op: &str| {
        let mut ir = String::from(
            "package p\ntop fn chain(k: bits[1] id=1, v2: bits[1] id=2) -> bits[1] {\n",
        );
        for id in 3..=131 {
            let last = if id == 131 { "ret " } else { "" };
            let previous = id - 1;
            writeln!(ir, "  {last}v{id}: bits[1] = {op}(v{previous}, k, id={id})").unwrap();
        }
        ir.push_str("}\n");
        ir
    };
    let proof = r#"import Target
import XlsynthLean.IRProof

private theorem add_eq_sub : @BitVec.add 1 = @BitVec.sub 1 := by
  funext x y
  simp only [BitVec.add_eq, BitVec.sub_eq, BitVec.sub_eq_add_neg, BitVec.sub_eq_self]

theorem equivalent : Target.Equivalent := by
  intro x y
  xls_congr add_eq_sub
"#;
    let model = check_model_equivalence(&chain("add"), &chain("sub"), proof, "equivalent");
    assert!(model.contains("IR.joinAt"));
}

// The negated parameter on the right briefly adds a live wire. Grouping
// should still restart at the same reused sum on both sides.
#[cfg(feature = "lean-tests")]
#[test]
fn rewrites_an_operator_at_an_isolated_fanout() {
    let mut prefix =
        String::from("package p\ntop fn f(v2: bits[8] id=1, k: bits[8] id=2) -> bits[8] {\n");
    for id in 3..=258 {
        let prev = id - 1;
        writeln!(prefix, "  v{id}: bits[8] = xor(v{prev}, v2, k, id={id})").unwrap();
    }
    let left = format!(
        "{prefix}  sum: bits[8] = add(v258, k, id=259)
  ret out: bits[8] = add(sum, sum, id=260)
}}"
    );
    let right = format!(
        "{prefix}  nk: bits[8] = neg(k, id=259)
  sum: bits[8] = sub(v258, nk, id=260)
  ns: bits[8] = neg(sum, id=261)
  ret out: bits[8] = sub(sum, ns, id=262)
}}"
    );
    let proof = r#"import Target
import XlsynthLean.IRProof

#guard Generated.Lhs.eval 254 3 == (2 : BitVec 8)
#guard Generated.Rhs.evalPacked 1022 == (2 : BitVec 8)

private theorem law : @BitVec.add 8 = (fun x y => BitVec.sub x (-y)) := by
  funext x y
  simp only [BitVec.add_eq, BitVec.sub_eq, BitVec.sub_eq_add_neg, BitVec.neg_neg]

theorem equivalent : Target.Equivalent := by
  intro x k
  xls_congr law
"#;
    let model = check_model_equivalence(&left, &right, proof, "equivalent");
    // Four full groups, then a leaf for each addition.
    assert!(model.contains("xls_segment_0_6"));
}

// Two joins reuse the same constants. Reversing the last call's operands
// must still change its result, even if the widths and constants match.
#[cfg(feature = "lean-tests")]
#[test]
fn cuts_and_rewrites_groups_with_different_constants() {
    let stage = |commute: bool| {
        let operands = if commute { "e, d" } else { "d, e" };
        let mut ir = format!(
            r#"package p
fn helper(a: bits[65] id=1, b: bits[8] id=2, c: bits[65] id=3) -> bits[65] {{
  d: bits[65] = sub(a, c, id=4)
  e: bits[65] = zero_ext(b, new_bit_count=65, id=5)
  ret v: bits[65] = add({operands}, id=6)
}}
top fn f(v7: bits[65] id=7) -> bits[65] {{
"#,
        );
        let high = 1u128 << 64;
        for (i, (a, c)) in [(high, high), (high + 2, 7), (high, high), (high + 2, 7)]
            .into_iter()
            .enumerate()
        {
            let first = 8 + 64 * i;
            for (j, (width, value)) in [(65, a), (8, 9), (65, c)].into_iter().enumerate() {
                let id = first + j;
                writeln!(
                    ir,
                    "  v{id}: bits[{width}] = literal(value=0x{value:x}, id={id})"
                )
                .unwrap();
            }
            let call = first + 3;
            let last = first + 2;
            let (lhs, rhs) = if i == 3 { (last, first) } else { (first, last) };
            writeln!(
                ir,
                "  v{call}: bits[65] = invoke(v{lhs}, v{}, v{rhs}, to_apply=helper, id={call})",
                first + 1
            )
            .unwrap();
            let sum = call + 1;
            writeln!(
                ir,
                "  v{sum}: bits[65] = add(v{}, v{call}, id={sum})",
                first - 1
            )
            .unwrap();
            for id in sum + 1..first + 64 {
                let ret = if i == 3 && id == first + 63 {
                    "ret "
                } else {
                    ""
                };
                writeln!(
                    ir,
                    "  {ret}v{id}: bits[65] = xor(v{}, v{last}, id={id})",
                    id - 1
                )
                .unwrap();
            }
        }
        ir.push_str("}\n");
        ir
    };
    let proof = r#"import Target
import XlsynthLean.IRDecompose

private theorem contract (a : BitVec 65) (b : BitVec 8) (c : BitVec 65) :
    Generated.Lhs.ir_helper a b c = a - c + b.setWidth 65 := rfl

example (x : BitVec 65) : Generated.Lhs.eval x = Generated.Lhs.eval x := by
  xls_cut (Generated.Lhs.eval x) at Generated.Lhs.ir_helper using contract as h expect 4
  have : h0 = 9 := h0_spec
  have : h1 = 0x10000000000000004 := h1_spec
  have : h2 = 9 := h2_spec
  have : h3 = 0x1000000000000000e := h3_spec
  rfl

private theorem commute : Generated.Lhs.ir_helper = Generated.Rhs.ir_helper := by
  funext a b c
  exact BitVec.add_comm (a - c) (b.setWidth 65)

theorem equivalent : Target.Equivalent := by
  intro x
  xls_congr commute
"#;
    let model = check_model_equivalence(&stage(false), &stage(true), proof, "equivalent");
    assert!(model.contains("(c0 : Nat) (c2 : Nat)"));
    assert!(!model.contains("(c1 : Nat)"));
    assert!(model.contains("BitVec.ofNat 8 0x9"));
    assert_eq!(model.matches("0x10000000000000000").count(), 2);
}

// Each group calls the same helper, computes (x+x) XOR state,
// applies two unary operations and adds a 65-bit constant 61 times.
#[cfg(feature = "lean-tests")]
#[test]
fn rewrites_fixed_and_varying_unary_operators_and_recovers_calls() {
    let mut ir = String::from(
        r#"package p
fn plus(a: bits[65] id=1, b: bits[65] id=2) -> bits[65] {
  ret sum: bits[65] = add(a, b, id=3)
}
"#,
    );
    let mut id = 3;
    for (name, copies) in [("once", 1), ("thrice", 3)] {
        id += 1;
        let x = id;
        writeln!(ir, "fn {name}(v{x}: bits[65] id={x}) -> bits[65] {{").unwrap();
        // Keep the recurring pair fixed. Pass the other three pairs as
        // arguments, even when two groups have the same constant.
        let ops = [
            ("neg", "reverse", 0),
            ("neg", "reverse", 1),
            ("neg", "neg", 2),
            ("neg", "not", 2),
            ("not", "reverse", 4),
            ("neg", "reverse", 5),
            ("neg", "reverse", 6),
        ];
        for (i, (first, second, offset)) in ops.into_iter().enumerate() {
            let prev = id;
            let value = (1u128 << 64) + offset;
            let k = id + 1;
            let call = id + 2;
            id += 3;
            writeln!(ir, "  v{k}: bits[65] = literal(value=0x{value:x}, id={k})").unwrap();
            writeln!(
                ir,
                "  v{call}: bits[65] = invoke(v{x}, v{x}, to_apply=plus, id={call})"
            )
            .unwrap();
            writeln!(ir, "  v{id}: bits[65] = xor(v{prev}, v{call}, id={id})").unwrap();
            for unary in [first, second] {
                let count = if unary == "neg" { copies } else { 1 };
                for _ in 0..count {
                    id += 1;
                    writeln!(ir, "  v{id}: bits[65] = {unary}(v{}, id={id})", id - 1).unwrap();
                }
            }
            for j in 1..=61 {
                id += 1;
                let ret = if i + 1 == ops.len() && j == 61 {
                    "ret "
                } else {
                    ""
                };
                writeln!(
                    ir,
                    "  {ret}v{id}: bits[65] = add(v{}, v{k}, id={id})",
                    id - 1
                )
                .unwrap();
            }
        }
        ir.push_str("}\n");
    }
    ir.push_str(
        r#"top fn both(x: bits[65] id=1000) -> bits[65] {
  a: bits[65] = invoke(x, to_apply=once, id=1001)
  b: bits[65] = invoke(x, to_apply=thrice, id=1002)
  ret c: bits[65] = xor(a, b, id=1003)
}
"#,
    );
    let rhs = r#"package q
top fn zero(x: bits[65] id=1) -> bits[65] {
  ret c: bits[65] = literal(value=0, id=2)
}
"#;
    let proof = r#"import Target
import XlsynthLean.IRDecompose
open Lean Meta Elab Tactic

-- Equal constants alone cannot identify a call. Reusing the double
-- negation in the next group gives 0x19200000000000261 on input 1.
#guard Generated.Lhs.ir_once 1 == (0x3200000000000261 : BitVec 65)
#guard Generated.Lhs.ir_once 0 == (0xf20000000000025e : BitVec 65)

private theorem plus_spec (a b : BitVec 65) : Generated.Lhs.ir_plus a b = a + b := rfl

example (x : BitVec 65) : Generated.Lhs.ir_once x = Generated.Lhs.ir_once x := by
  run_tac withMainContext do
    let some (_, app, _) := (← getMainTarget).eq? | throwError "expected an equality"
    XlsynthLean.IR.sliceCalls app ``Neg.neg fun s => do
      unless s.calls.size == 7 do throwError "missing a fixed or varying negation"
  xls_cut (Generated.Lhs.ir_once x) at Generated.Lhs.ir_plus using plus_spec expect 7
  rfl

private theorem triple : (Neg.neg : BitVec 65 → BitVec 65) = (fun x => -(-(-x))) := by
  funext x
  rw [BitVec.neg_neg]

private theorem same (x : BitVec 65) :
    Generated.Lhs.ir_once x = Generated.Lhs.ir_thrice x := by
  xls_congr triple

theorem equivalent : Target.Equivalent := by
  intro x
  change Generated.Lhs.ir_once x ^^^ Generated.Lhs.ir_thrice x = 0#65
  rw [same, BitVec.xor_self]
"#;
    let model = check_model_equivalence(&ir, rhs, proof, "equivalent");
    assert!(model.contains(": BitVec 65 → BitVec 65)"));
    assert!(model.contains("_root_.Neg.neg"));
    assert!(model.contains("_root_.Complement.complement"));
    // Only the distinct complement-reverse pair passes reversal as an argument.
    let once = model
        .split_once("namespace ir_once")
        .unwrap()
        .1
        .split_once("end ir_once")
        .unwrap()
        .0;
    assert_eq!(once.matches("_root_.BitVec.reverse").count(), 1);
}

// Only the left model subtracts. Inspect three uses of eight subtractions.
// A second shared expression uses both possible operand orders.
#[cfg(feature = "lean-tests")]
#[test]
fn inspects_and_rewrites_each_use_of_a_shared_word_expression() {
    let chain = |subtract: bool| {
        let mut ir = String::from(
            "package p\ntop fn step(v0: bits[8] id=1, k: bits[8] id=2) -> bits[8] {\n",
        );
        // Each leaf has 64 binary operations and seven single-use negations.
        let size = 3 * 71;
        for i in 0..size {
            let id = 3 + 2 * i;
            let offset = i % 71;
            let rhs = if offset < 8 || offset == 16 {
                // At offset 16, subtract and then negate seven times.
                // The middle leaf reverses the subtraction.
                let word = format!("v{i}");
                let (x, y) = if i == 71 + 16 {
                    ("k", word.as_str())
                } else {
                    (word.as_str(), "k")
                };
                if subtract {
                    format!("sub({x}, {y}")
                } else {
                    writeln!(ir, "  n{i}: bits[8] = neg({y}, id={id})").unwrap();
                    format!("add({x}, n{i}")
                }
            } else if (17..24).contains(&offset) {
                format!("neg(v{i}")
            } else if offset == 8 + i / 71 {
                // Vary the second expression so the leaves themselves differ.
                format!("xor(v{i}, k")
            } else {
                format!("add(v{i}, k")
            };
            let last = if i + 1 == size { "ret " } else { "" };
            writeln!(ir, "  {last}v{}: bits[8] = {rhs}, id={})", i + 1, id + 1).unwrap();
        }
        ir.push_str("}\n");
        ir
    };
    let proof = r#"import Target
import XlsynthLean.IRDecompose

open Lean Meta Elab Tactic

-- Using the same operand order in all three leaves would give 152 or 142.
#guard Generated.Lhs.eval 254 3 == (114 : BitVec 8)
#guard Generated.Rhs.evalPacked 1022 == (114 : BitVec 8)

private theorem sub_as_add : @BitVec.sub 8 = (fun x y => BitVec.add x (-y)) := by
  funext x y
  simp only [BitVec.sub_eq, BitVec.add_eq, BitVec.sub_eq_add_neg]

theorem equivalent : Target.Equivalent := by
  intro x k
  run_tac withMainContext do
    let some (_, app, _) := (← getMainTarget).eq? | throwError "expected an equality"
    XlsynthLean.IR.sliceCalls app ``BitVec.sub fun s => do
      let #[a, b, c] := s.calls | throwError "expected three subtraction chains"
      unless a.application != b.application && b.application != c.application do
        throwError "expected a different input to each chain"
      for site in s.calls do
        let mut sub := site.application
        for _ in [:8] do
          unless sub.isAppOfArity ``BitVec.sub 3 && sub.appArg! == app.appArg! do
            throwError "expected the caller's key on the right"
          sub := (sub.getArg! 1).consumeMData
        if site.result == a.result && sub != app.getArg! 0 then
          throwError "expected the initial word on the left"
  xls_congr sub_as_add
"#;
    let model = check_model_equivalence(&chain(true), &chain(false), proof, "equivalent");
    assert!(model.contains("IR.WordRun 8"));
    // Eight subtractions in one shared definition, one in the other.
    assert_eq!(model.matches("BitVec.sub ").count(), 9);
}

// Each eight-operation sequence occurs in only one leaf pattern. Its first
// four operations recur across all three. Rewriting them changes the grouping
// on the right, where each negation reads the key.
#[cfg(feature = "lean-tests")]
#[test]
fn rewrites_a_repeated_prefix_of_distinct_word_expressions() {
    let make = |rewrite: bool| {
        let mut ir = String::from(
            "package p\ntop fn step(v0: bits[8] id=1, k: bits[8] id=2) -> bits[8] {\n",
        );
        for i in 0..192 {
            let id = 3 + 2 * i;
            let (op, key) = if i % 8 < 4 && rewrite {
                writeln!(ir, "  n{i}: bits[8] = neg(k, id={id})").unwrap();
                ("add", format!("n{i}"))
            } else {
                let op = if i % 8 < 4 {
                    "sub"
                } else if i % 8 == 4 + i / 64 {
                    "xor"
                } else {
                    "add"
                };
                (op, "k".to_owned())
            };
            let ret = if i == 191 { "ret " } else { "" };
            writeln!(
                ir,
                "  {ret}v{}: bits[8] = {op}(v{i}, {key}, id={})",
                i + 1,
                id + 1
            )
            .unwrap();
        }
        ir.push_str("}\n");
        ir
    };
    let proof = r#"import Target
import XlsynthLean.IRDecompose
open Lean Meta Elab Tactic

#guard Generated.Lhs.eval 254 3 == (190 : BitVec 8)
#guard Generated.Rhs.evalPacked 1022 == (190 : BitVec 8)

private theorem sub_as_add : @BitVec.sub 8 = (fun x y => BitVec.add x (-y)) := by
  funext x y
  simp only [BitVec.sub_eq, BitVec.add_eq, BitVec.sub_eq_add_neg]

theorem equivalent : Target.Equivalent := by
  intro x k
  run_tac withMainContext do
    let some (_, app, _) := (← getMainTarget).eq? | throwError "expected an equality"
    XlsynthLean.IR.sliceCalls app ``BitVec.sub fun s => do
      unless s.calls.size == 24 do throwError "expected 24 uses of the shared prefix"
  xls_congr sub_as_add
"#;
    let model = check_model_equivalence(&make(false), &make(true), proof, "equivalent");
    assert_eq!(model.matches("BitVec.sub ").count(), 4);
}

// Each 32-entry piece repeats the bits of a different number. All
// operands are parameters, so no earlier group can build the table.
fn dense_cases(bits: usize) -> Vec<&'static str> {
    let mut cases = Vec::new();
    for value in 0..(1 << bits) {
        for i in 0..32 {
            let set = value & (1 << (i % bits)) != 0;
            cases.push(if set { "x" } else { "y" });
        }
    }
    cases
}

// The first lookup uses 128 shared pieces. It must not prevent the next
// two lookups from sharing one complete array at different indices.
#[test]
fn shares_a_later_array_even_when_the_first_lookup_has_many_shared_pieces() {
    let mut cases = dense_cases(7);
    let left = cases.join(", ");
    cases.rotate_left(32);
    let right = cases.join(", ");
    let ir = format!(
        r#"package dense
top fn main(i: bits[16] id=1, x: bits[16] id=2, y: bits[16] id=3) -> bits[16] {{
  a: bits[16] = sel(i, cases=[{left}], default=i, id=4)
  b: bits[16] = sel(i, cases=[{right}], default=x, id=5)
  c: bits[16] = sel(a, cases=[{right}], default=y, id=6)
  ret s: bits[16] = add(b, c, id=7)
}}"#
    );
    let package = Parser::new(&ir).parse_and_validate_package().unwrap();
    let name = LeanModuleName::new("Generated.Function").unwrap();
    let model = export_ir_function(&package, None, &name).unwrap();
    assert_eq!(model.lean_source().matches("List.toArray").count(), 2);
}

#[cfg(feature = "lean-tests")]
#[test]
fn proves_a_single_dense_lookup_with_two_case_wires() {
    let cases = dense_cases(8).join(", ");
    let ir = format!(
        r#"package dense
top fn main(i: bits[16] id=1, x: bits[16] id=2, y: bits[16] id=3) -> bits[16] {{
  v: bits[16] = sel(i, cases=[{cases}], default=i, id=4)
  ret s: bits[16] = add(v, x, id=5)
}}"#
    );
    let rhs = ir.replace("add(v, x", "add(x, v");
    let proof = r#"import Target
import XlsynthLean.IRProof

#guard Generated.Lhs.eval 31 3 5 == (8 : BitVec 16)
#guard Generated.Lhs.eval 32 3 5 == (6 : BitVec 16)
#guard Generated.Rhs.evalPacked 0x000500031fff == (6 : BitVec 16)
#guard Generated.Rhs.eval 8192 3 5 == (8195 : BitVec 16)

theorem equivalent : Target.Equivalent := by
  intro i x y
  xls_congr (show @BitVec.add 16 = (fun a b => BitVec.add b a) from by
    funext a b
    exact BitVec.add_comm a b)
"#;
    check_model_equivalence(&ir, &rhs, proof, "equivalent");
}

fn rotated_lookups(mut cases: Vec<&str>, rotation: usize) -> String {
    let left = cases.join(", ");
    cases.rotate_left(rotation);
    let right = cases.join(", ");
    format!(
        r#"package dense
top fn main(i: bits[16] id=1, x: bits[16] id=2, y: bits[16] id=3) -> bits[16] {{
  a: bits[16] = sel(i, cases=[{left}], default=i, id=4)
  b: bits[16] = sel(i, cases=[{right}], default=i, id=5)
  ret s: bits[16] = add(a, b, id=6)
}}"#
    )
}

// Only 16 pieces, but all 256 ordered pairs occur in both lookups.
// Inlining the unnamed pairs could repeat thousands of list constructors.
#[test]
fn bounds_inline_constructors_for_repeated_pairs() {
    let pieces = dense_cases(4);
    let (chunks, _) = pieces.as_chunks::<32>();
    let mut cases = Vec::new();
    for a in chunks {
        for b in chunks {
            cases.extend_from_slice(a);
            cases.extend_from_slice(b);
        }
    }
    let ir = rotated_lookups(cases, 64);
    let package = Parser::new(&ir).parse_and_validate_package().unwrap();
    let name = LeanModuleName::new("Generated.Function").unwrap();
    let model = export_ir_function(&package, None, &name).unwrap();
    let constructors = model.lean_source().matches(" :: ").count();
    assert!(constructors <= pieces.len(), "{constructors} constructors");
}

// Rotating by one piece shares all 512 pieces but none of their pairs.
// Naming every piece in the caller exhausts Lean's default recursion depth.
#[cfg(feature = "lean-tests")]
#[test]
fn proves_two_dense_lookups_with_rotated_pieces() {
    let ir = rotated_lookups(dense_cases(9), 32);
    let rhs = ir.replace("add(a, b", "add(b, a");
    let proof = r#"import Target
import XlsynthLean.IRProof

#guard Generated.Lhs.eval 0 3 5 == (8 : BitVec 16)
#guard Generated.Lhs.eval 31 3 5 == (10 : BitVec 16)
#guard Generated.Lhs.eval 8200 3 5 == (6 : BitVec 16)
#guard Generated.Rhs.evalPacked 0x000500033fff == (8 : BitVec 16)
#guard Generated.Rhs.eval 16384 3 5 == (32768 : BitVec 16)

theorem equivalent : Target.Equivalent := by
  intro i x y
  xls_congr (show @BitVec.add 16 = (fun a b => BitVec.add b a) from by
    funext a b
    exact BitVec.add_comm a b)
"#;
    let model = check_model_equivalence(&ir, &rhs, proof, "equivalent");
    assert!(!model.contains("set_option maxRecDepth"));
}

// A complete table also supplies the first half of a longer lookup.
// Both helper results must remain visible even though the arrays are shared.
#[cfg(feature = "lean-tests")]
#[test]
fn cuts_distinct_calls_in_a_shared_selector_prefix() {
    let prefix = format!("{}{}", "a, x, ".repeat(16), "x, b, ".repeat(16));
    let prefix = prefix.trim_end_matches(", ");
    let mut ir = format!(
        r#"package overlap
fn helper(x: bits[8] id=1) -> bits[8] {{
  ret n: bits[8] = not(x, id=2)
}}
top fn main(i: bits[8] id=3, x: bits[8] id=4) -> bits[8] {{
  a: bits[8] = invoke(x, to_apply=helper, id=5)
  b: bits[8] = invoke(x, to_apply=helper, id=6)
  u: bits[8] = sel(i, cases=[{prefix}], default=x, id=7)
"#
    );
    // Make the prefix and its array cross a cut. None of these equal calls
    // may become reachable just because the case builder is shared.
    for id in 10..170 {
        writeln!(ir, "  d{id}: bits[8] = invoke(x, to_apply=helper, id={id})").unwrap();
    }
    let suffix = ", u, v".repeat(32);
    writeln!(
        ir,
        r#"  v: bits[8] = sel(i, cases=[{prefix}], default=i, id=170)
  p: bits[8] = sel(i, cases=[{prefix}{suffix}], default=a, id=171)
  ret r: bits[8] = add(p, v, id=172)
}}"#
    )
    .unwrap();
    let rhs = ir.replace("add(p, v", "add(v, p");
    let proof = r#"import Target
import XlsynthLean.IRDecompose

#guard Generated.Lhs.eval 63 3 == (248 : BitVec 8)
#guard Generated.Lhs.eval 64 3 == (67 : BitVec 8)
#guard Generated.Rhs.evalPacked 0x0341 == (130 : BitVec 8)
#guard Generated.Rhs.eval 255 3 == (251 : BitVec 8)

private theorem spec (x : BitVec 8) : Generated.Lhs.ir_helper x = ~~~x := rfl

example (i x : BitVec 8) : Generated.Lhs.eval i x = Generated.Lhs.eval i x := by
  xls_cut (Generated.Lhs.eval i x) at Generated.Lhs.ir_helper using spec expect 2
  rfl

theorem equivalent : Target.Equivalent := by
  intro i x
  conv => lhs; xls_open
  conv => rhs; xls_open
  apply BitVec.add_comm
"#;
    let model = check_model_equivalence(&ir, &rhs, proof, "equivalent");
    assert!(model.contains("IR.joinAt"));
    assert_eq!(model.matches("List.toArray").count(), 2);
    assert_eq!(model.matches(":: tail").count(), 3);
}

// Verifies: Opening a partitioned selection exposes the same calculation
// as a short function sharing its literals. The period of three differs from
// the 32-entry chunk size, so swapping adjacent pieces changes the result.
#[cfg(feature = "lean-tests")]
#[test]
fn opens_a_selection_built_across_groups() {
    let lookup = |shared: bool| {
        let mut ir = String::from("package p\ntop fn lookup(i: bits[8] id=1) -> bits[8] {\n");
        let literals = if shared { 3 } else { 65 };
        for i in 0..literals {
            writeln!(
                ir,
                "  v{i}: bits[8] = literal(value={}, id={})",
                i % 3,
                i + 2
            )
            .unwrap();
        }
        let cases = (0..65)
            .map(|i| format!("v{}", i % literals))
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(
            ir,
            "  ret out: bits[8] = sel(i, cases=[{cases}], default=v2, id=80)\n}}"
        )
        .unwrap();
        Parser::new(&ir).parse_and_validate_package().unwrap()
    };
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("target");
    prepare_ir_function_equivalence_target(&lookup(false), None, &lookup(true), None)
        .unwrap()
        .write_to(&target)
        .unwrap();
    let model = fs::read_to_string(target.join("Generated/Lhs.lean")).unwrap();
    assert!(model.contains("IR.joinAt"));
    let module = root.path().join("Selection.lean");
    fs::write(
        &module,
        r#"import Target
import XlsynthLean.IRDecompose

#guard (List.range 256).all fun i =>
  Generated.Lhs.eval (BitVec.ofNat 8 i) == BitVec.ofNat 8 (if i < 65 then i % 3 else 2)

private def twice (i : BitVec 8) :=
  let v := Generated.Lhs.eval i
  v + v

example (i j : BitVec 8) (h : Generated.Lhs.eval i = Generated.Lhs.eval j) :
    twice (let k := i; k) = twice j := by
  conv => lhs; xls_open zeta
  conv => rhs; xls_open
  guard_target =ₛ Generated.Lhs.eval i + Generated.Lhs.eval i =
    (let v := Generated.Lhs.eval j; v + v)
  rw [h]

theorem selections_agree : Target.Equivalent := by
  intro i
  conv => lhs; xls_open
  rfl
"#,
    )
    .unwrap();
    let proof = LeanIrProofSources {
        root: root.path().into(),
        module,
        theorem: LeanTheoremName::new("selections_agree").unwrap(),
        modules: vec![],
    };
    let lean = PathBuf::from(std::env::var_os("XLSYNTH_LEAN").expect("set XLSYNTH_LEAN"));
    run_ir_function_equivalence_proof(&lean, &target, &proof, &root.path().join("work")).unwrap();
}
