// SPDX-License-Identifier: Apache-2.0

use std::error::Error;
use std::fs;
use std::num::NonZeroUsize;
use std::path::Path;

use xlsynth_bx::invariant_prover::{
    InvariantMode, InvariantQueryResult, InvariantResult, check_invariant,
};
use xlsynth_bx::{ImportOptions, ResetBehavior, empty_package, prepare_invariant_proofs};
use xlsynth_prover::prover::types::{BoolPropertyResult, ProverFn};
use xlsynth_prover::prover::{SolverChoice, prover_for_choice};

#[test]
fn delay_valid_taps_follow_the_pipeline() -> Result<(), Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/delay_valid_invariant.bx");
    let suite = prepare_invariant_proofs(
        &fs::read_to_string(&path)?,
        &path,
        empty_package("delay_valid_invariant"),
        ResetBehavior::default(),
        &ImportOptions {
            additional_search_paths: vec![xlsynth_dslx_routines::dslx_dir()],
            ..Default::default()
        },
        true,
    )?;
    let prover = prover_for_choice(SolverChoice::Bitwuzla, None);
    let names: Vec<_> = suite
        .properties
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(
        names,
        [
            "zero_stage_bypass",
            "gated_first_stage",
            "ungated_first_stage"
        ]
    );
    for case in suite.properties {
        let result = check_invariant(
            &case.proof?,
            InvariantMode::Induction,
            NonZeroUsize::MIN,
            |pkg| {
                let function = pkg
                    .get_top_fn()
                    .ok_or("invariant query has no top function")?;
                match prover.prove_ir_fn_quickcheck(&ProverFn::new(function, Some(pkg))) {
                    BoolPropertyResult::Proved => Ok(InvariantQueryResult::Proved),
                    BoolPropertyResult::Disproved { inputs, .. } => {
                        Ok(InvariantQueryResult::Counterexample(
                            inputs.into_iter().map(|input| input.value).collect(),
                        ))
                    }
                    other => Err(format!("invariant query failed: {other:?}")),
                }
            },
        )?;
        assert!(
            matches!(result, InvariantResult::Proved { .. }),
            "{}: {result:?}",
            case.name
        );
    }
    Ok(())
}
