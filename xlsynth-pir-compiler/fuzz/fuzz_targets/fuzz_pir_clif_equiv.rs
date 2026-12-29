// SPDX-License-Identifier: Apache-2.0

//! Each libFuzzer input describes a program. The validator searches all
//! legal argument values for a mismatch between PIR and its CLIF lowering.

#![no_main]

use libfuzzer_sys::{Corpus, fuzz_target};
use xlsynth_pir_compiler_fuzz::{Coverage, validate::Finding};

fuzz_target!(|data: &[u8]| -> Corpus {
    match Coverage::default().check(data) {
        Ok(()) => Corpus::Keep,
        // Solver timeouts are inconclusive. Exclude them from proof coverage.
        Err(Finding::Unknown(message)) => {
            eprintln!("Inconclusive proof: {message}");
            Corpus::Reject
        }
        // Generation is restricted to the modeled subset. Flag any drift.
        Err(Finding::Unsupported(message)) => panic!("Unsupported sample: {message}"),
        Err(Finding::Failure(message)) => panic!("Proof failed: {message}"),
    }
});
