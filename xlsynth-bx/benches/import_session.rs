// SPDX-License-Identifier: Apache-2.0

//! Measure native DSLX reuse across BX blocks and across independent
//! binding-inference passes within each block's module.
//! Run with `cargo bench -p xlsynth-bx --bench import_session`.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{self, Write};
use std::fs;
use std::hint::black_box;
use std::time::{Duration, Instant};

use xlsynth_bx::{
    CheckedModule, CompilationSession, ImportOptions, ImportStats, ResetBehavior,
    check_source_with_options, check_source_with_rust_imports, empty_package, lower_module,
};

/// Per-phase samples, excluding fixture construction and result destruction.
#[derive(Default)]
struct Timings {
    samples: BTreeMap<&'static str, Vec<Duration>>,
    counts: BTreeMap<&'static str, ImportStats>,
}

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
        self.samples.entry(phase).or_default().push(elapsed);
        Ok(result)
    }

    /// Report per-check work only when it is identical across all trials.
    fn check(
        &mut self,
        phase: &'static str,
        session: &mut CompilationSession<'_>,
        source: &str,
    ) -> Result<CheckedModule, String> {
        let checked = self.measure(phase, || session.check_source(source))?;
        let counts = session.last_import_stats();
        if let Some(previous) = self.counts.insert(phase, counts) {
            assert_eq!(previous, counts, "inconsistent work for {phase}");
        }
        Ok(checked)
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

/// Each helper infers the width of a bare literal from a different imported
/// record. Repeating a constructor in one body would reuse its private
/// resolver.
fn inference_block(passes: usize, id: usize) -> Result<String, fmt::Error> {
    let mut source = String::from("use packets;\n");
    let mut input = String::from("x");
    for i in 0..passes {
        writeln!(
            source,
            r#"fn stage_{i}(x: u32) -> u32 {{
    let n = {};
    let p = packets::Packet_{i} {{ data: n }};
    x + p.data
}}"#,
            id + i + 1
        )?;
        input = format!("stage_{i}({input})");
    }
    writeln!(
        source,
        r#"pub block Pipe_{id}(clk, x: u32) -> u32 {{
    reg q: u32 = 0;
    q := {input};
    q
}}"#
    )?;
    Ok(source)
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
    // Both pass counts see the same graph and the same four exports.
    let mut packets = String::from("import shared;\n");
    for i in 0..4 {
        writeln!(packets, "pub struct Packet_{i} {{ data: shared::Word }}")?;
    }
    fs::write(dir.path().join("packets.x"), packets)?;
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
        timings.check("check: cold session", &mut session, &first)?;
        timings.check("check: warm session", &mut session, &second)?;
        let checked = timings.check("check: partial overlap", &mut session, &other)?;
        // Each lowering verifies a fresh, fixed-size package.
        let package = empty_package("bench");
        timings.measure("lower + verify", || {
            lower_module(&checked, package, ResetBehavior::default())
        })?;
        for (passes, cold, warm) in [
            (1, "infer: 1 pass, cold", "infer: 1 pass, warm"),
            (4, "infer: 4 passes, cold", "infer: 4 passes, warm"),
        ] {
            let mut session = CompilationSession::new(&options);
            let first = inference_block(passes, 2 * i)?;
            let second = inference_block(passes, 2 * i + 1)?;
            if i == 0 {
                assert!(check_source_with_rust_imports(&first, &options)?.is_none());
            }
            for (phase, source) in [(cold, first), (warm, second)] {
                timings.check(phase, &mut session, &source)?;
                assert_eq!(
                    session.last_import_stats().inference_probes,
                    passes,
                    "{phase}"
                );
            }
        }
    }
    for (phase, mut samples) in timings.samples {
        samples.sort_unstable();
        print!("{phase:24} median {:>10.3?}", samples[samples.len() / 2]);
        if let Some(counts) = timings.counts.get(phase) {
            print!(
                "  inference probes: {}  fresh contexts: {}  declaration checks: {}",
                counts.inference_probes, counts.native_contexts, counts.declaration_checks
            );
        }
        println!();
    }
    Ok(())
}
