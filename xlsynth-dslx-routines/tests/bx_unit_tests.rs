// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use xlsynth_bx::{ImportOptions, ResetBehavior, empty_package, run_tests};

#[test]
fn grant_holder_clocked_tests() -> Result<(), Box<dyn std::error::Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/arb_grant_hold_test.bx");
    let source = std::fs::read_to_string(&path)?;
    let imports = ImportOptions {
        additional_search_paths: vec![xlsynth_dslx_routines::dslx_dir()],
        ..Default::default()
    };
    let report = run_tests(
        &source,
        &path,
        empty_package("arb_grant_hold_test"),
        ResetBehavior::default(),
        &imports,
        true,
    )?;
    let names: Vec<_> = report.tests.iter().map(|test| test.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "releases_after_last_beat",
            "disabled_update_preserves_hold_and_reset_clears_it"
        ]
    );
    for test in report.tests {
        assert_eq!(test.failure, None, "{}", test.name);
    }
    Ok(())
}
