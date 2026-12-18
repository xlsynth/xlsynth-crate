// SPDX-License-Identifier: Apache-2.0

#![no_main]

use libfuzzer_sys::fuzz_target;
use std::path::PathBuf;
use std::sync::OnceLock;
use xlsynth_dslx_fuzzer::traversal::generate;
use xlsynth_dslx_fuzzer_fuzz::{campaign::Campaign, traversal::check};

/// Standalone tools and the optional outcome ledger for this worker.
struct Config {
    converter: PathBuf,
    stdlib: PathBuf,
    campaign: Campaign,
}

static CONFIG: OnceLock<Config> = OnceLock::new();

fuzz_target!(init: {
    let converter = std::env::var_os("DSLX_FUZZ_CONVERTER").expect("set DSLX_FUZZ_CONVERTER");
    let stdlib = std::env::var_os("DSLX_STDLIB_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| xlsynth::default_dslx_stdlib_path().to_owned());
    let config = Config {
        converter: std::fs::canonicalize(converter).expect("invalid DSLX_FUZZ_CONVERTER"),
        stdlib: std::path::absolute(stdlib).expect("invalid DSLX_STDLIB_PATH"),
        campaign: Campaign::from_env(true),
    };
    assert!(CONFIG.set(config).is_ok(), "fuzzer initialized twice");
}, |data: &[u8]| {
    let config = CONFIG.get().expect("fuzzer not initialized");
    let case = generate(data);
    let (bucket, result) = check(&case, &config.converter, &config.stdlib);
    config.campaign.record(data, Some(&bucket), result);
});
