// SPDX-License-Identifier: Apache-2.0

//! Compare native DSLX import checks across distinct registered BX blocks.
//! Run with `cargo bench -p xlsynth-bx --bench import_session`.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::Write;
use std::fs;
use std::hint::black_box;
use std::time::{Duration, Instant};

use xlsynth_bx::{
    CompilationSession, ImportOptions, ResetBehavior, check_source_with_options,
    check_source_with_rust_imports, empty_package, lower_module,
};

/// Per-phase samples, excluding fixture construction and result destruction.
#[derive(Default)]
struct Timings(BTreeMap<&'static str, Vec<Duration>>);

impl Timings {
    /// Time just one check or lowering and keep its result for the next phase.
    fn measure<T>(
        &mut self,
        phase: &'static str,
        run: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        let start = Instant::now();
        let result = black_box(run()?);
        let elapsed = start.elapsed();
        self.0.entry(phase).or_default().push(elapsed);
        Ok(result)
    }
}

/// Only the declaration of Word and the block name vary across checks.
fn block(declaration: &str, name: &str, trial: usize) -> String {
    format!(
        r#"{declaration}
pub block {name}_{trial}(clk, x: Word) -> Word {{
    reg q: Word = zero!();
    q := x;
    q
}}"#
    )
}

fn main() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    // Type-only graphs can be checked in Rust. Give the native frontend
    // substantial work that neither BX block needs to lower into PIR.
    let mut shared = String::from("pub type Word = bits[32];\n");
    for i in 0..256 {
        writeln!(shared, "pub fn double_{i}(x: Word) -> Word {{ x + x }}")?;
    }
    fs::write(dir.path().join("shared.x"), shared)?;
    for root in ["left", "right"] {
        fs::write(
            dir.path().join(format!("{root}.x")),
            "import shared; pub type Word = shared::Word;",
        )?;
    }
    let options = ImportOptions {
        additional_search_paths: vec![dir.path()],
        ..Default::default()
    };
    let mut timings = Timings::default();
    for i in 0..9 {
        let local = block("type Word = bits[32];", "Local", i);
        let first = block("use left::Word;", "First", i);
        let second = block("use left::Word;", "Second", i);
        let other = block("use right::Word;", "Other", i);
        if i == 0 {
            assert!(check_source_with_rust_imports(&first, &options)?.is_none());
        }
        timings.measure("check: local", || {
            check_source_with_options(&local, &options)
        })?;
        timings.measure("check: one-shot", || {
            check_source_with_options(&first, &options)
        })?;
        let mut session = CompilationSession::new(&options);
        timings.measure("check: cold session", || session.check_source(&first))?;
        timings.measure("check: warm session", || session.check_source(&second))?;
        let checked = timings.measure("check: partial overlap", || session.check_source(&other))?;
        // Each lowering verifies a fresh, fixed-size package.
        let package = empty_package("bench");
        timings.measure("lower + verify", || {
            lower_module(&checked, package, ResetBehavior::default())
        })?;
    }
    for (phase, mut samples) in timings.0 {
        samples.sort_unstable();
        println!("{phase:24} median {:>10.3?}", samples[samples.len() / 2]);
    }
    Ok(())
}
