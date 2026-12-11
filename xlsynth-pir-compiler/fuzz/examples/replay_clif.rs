// SPDX-License-Identifier: Apache-2.0

//! Replays program seeds and saved libFuzzer inputs through the same
//! translation validator. The report separates proof outcomes from coverage
//! of the PIR operations and widths that feed observable results.

use std::error::Error;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::num::NonZeroU64;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use xlsynth_pir_compiler_fuzz::{Coverage, MAX_BIT_WIDTH, seed_input, validate::Finding};

/// Proves consecutive program seeds or replays raw libFuzzer corpus bytes.
#[derive(Parser)]
struct Args {
    /// A single sample or flat corpus directory.
    #[arg(required_unless_present = "seed", conflicts_with = "seed")]
    corpus: Option<PathBuf>,
    /// Prove maps using eight-byte little-endian seeds.
    #[arg(long)]
    maps: bool,
    /// Fail on scalar fallback even when the compiler or host lacks batch
    /// support.
    #[arg(long, requires = "maps")]
    require_batched: bool,
    /// First program seed. By default even seeds generate functions and odd
    /// seeds lift blocks.
    #[arg(long)]
    seed: Option<u64>,
    /// Number of consecutive seeds (defaults to one).
    #[arg(long, requires = "seed")]
    count: Option<NonZeroU64>,
    /// Save seed inputs for libFuzzer or corpus replay (never overwrites
    /// files).
    #[arg(long, requires = "seed")]
    save_dir: Option<PathBuf>,
    /// Write proved shift node counts by (value width, count width) to a new
    /// CSV file.
    #[arg(long, value_name = "PATH")]
    shift_coverage: Option<PathBuf>,
}

/// Writes a dense width matrix so unobserved shifts are explicit zeros.
fn write_shift_coverage(
    out: &mut impl Write,
    max_width: usize,
    nodes: impl Fn(&str, &[usize]) -> usize,
) -> io::Result<()> {
    writeln!(out, "value_width,count_width,shll,shrl,shra")?;
    for value_width in 1..=max_width {
        for count_width in 1..=max_width {
            let widths = [value_width, count_width];
            let [shll, shrl, shra] = ["shll", "shrl", "shra"].map(|op| nodes(op, &widths));
            writeln!(out, "{value_width},{count_width},{shll},{shrl},{shra}")?;
        }
    }
    Ok(())
}

fn main() -> Result<ExitCode, Box<dyn Error>> {
    let args = Args::parse();
    let mut coverage = Coverage::default();
    let mut exit = ExitCode::SUCCESS;
    let mut check = |label: &str, data: &[u8]| {
        let result = if args.require_batched {
            coverage.check_batched_map(data)
        } else if args.maps {
            coverage.check_map(data)
        } else {
            coverage.check(data)
        };
        if let Err(finding) = result {
            exit = ExitCode::FAILURE;
            match finding {
                Finding::Unsupported(message) => eprintln!("{label} unsupported: {message}"),
                Finding::Unknown(message) => eprintln!("{label} inconclusive: {message}"),
                Finding::Failure(message) => eprintln!("{label} failed: {message}"),
            }
        }
    };
    if let Some(first) = args.seed {
        let last = first
            .checked_add(args.count.map_or(1, NonZeroU64::get) - 1)
            .ok_or("seed range exceeds u64")?;
        if let Some(dir) = &args.save_dir {
            fs::create_dir_all(dir)?;
        }
        for seed in first..=last {
            let data: &[u8] = if args.maps {
                &seed.to_le_bytes()
            } else {
                &seed_input(seed)
            };
            if let Some(dir) = &args.save_dir {
                fs::File::create_new(dir.join(format!("{seed}.bin")))?.write_all(data)?;
            }
            check(&format!("seed {seed}"), data);
        }
    } else {
        let path = args.corpus.expect("clap requires a seed or corpus");
        let paths = if path.is_dir() {
            let mut files = fs::read_dir(path)?
                .map(|entry| entry.map(|e| e.path()))
                .collect::<Result<Vec<_>, _>>()?;
            files.sort();
            files
        } else {
            vec![path]
        };
        if paths.is_empty() {
            return Err("empty corpus".into());
        }
        for path in paths {
            check(&path.display().to_string(), &fs::read(path)?);
        }
    }
    if let Some(path) = args.shift_coverage {
        let mut out = BufWriter::new(fs::File::create_new(path)?);
        write_shift_coverage(&mut out, MAX_BIT_WIDTH, |op, widths| {
            coverage.live_operand_width_count(op, widths)
        })?;
        out.flush()?;
    }
    println!("{}", serde_json::to_string_pretty(&coverage)?);
    Ok(exit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shift_coverage_reports_ordered_pairs_including_misses() {
        let mut out = Vec::new();
        write_shift_coverage(&mut out, 2, |op, widths| match (op, widths) {
            ("shll", [1, 2]) => 3,
            ("shrl", [2, 1]) => 4,
            ("shra", [2, 1]) => 5,
            _ => 0,
        })
        .unwrap();
        assert_eq!(
            std::str::from_utf8(&out).unwrap(),
            r#"value_width,count_width,shll,shrl,shra
1,1,0,0,0
1,2,3,0,0
2,1,0,4,5
2,2,0,0,0
"#
        );
    }
}
