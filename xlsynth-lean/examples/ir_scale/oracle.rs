// SPDX-License-Identifier: Apache-2.0

//! Compare both executable entry points with the native XLS interpreter.

use std::collections::HashSet;
use std::fmt::Write as _;

use anyhow::{Context, Result, bail, ensure};
use xlsynth::IrPackage;
use xlsynth_ir_value::{IrBits, IrFormatPreference, IrValue, Type};
use xlsynth_pir::ir::{Fn as IrFn, NodePayload};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::ir_value_utils::flatten_ir_value_to_lsb0_bits_for_type;
use xlsynth_pir::libxls_bridge::{value_from_libxls, value_to_libxls};
use xlsynth_pir::random_inputs::{
    BitValuePattern, generate_argument_sets_from_seed, generate_pattern_arguments,
    generate_pattern_value,
};

pub const SUCCESS: &str = "XLSYNTH_IR_SCALE_CHECK_OK";

/// Generate a single-vector client for latency trials and a full correctness
/// client. Run each with `lean --run` after compiling Generated.Function.
pub(super) fn check_source(
    ir: &str,
    top: &str,
    family: &str,
    size: usize,
) -> Result<(String, String)> {
    let package = Parser::new(ir).parse_and_validate_package()?;
    let f = package.get_fn(top).context("missing benchmark function")?;
    let native = IrPackage::parse_ir(ir, None)?.get_function(top)?;
    let signature = f.get_type();
    let mut width = 0;
    let mut call = String::from("Generated.Function.eval");
    for ty in &signature.param_types {
        let Type::Bits(bits) = ty else {
            bail!("expected scalar benchmark input, got {ty}");
        };
        write!(call, " (BitVec.ofNat {bits} (input >>> {width}))")?;
        width += bits;
    }
    let published = family == "pr";
    if published {
        ensure!(
            signature.param_types == [Type::Bits(16), Type::Bits(16)] && f.ret_ty == Type::Bits(16),
            "unexpected published chain signature"
        );
    }

    let mut inputs = Vec::new();
    if family == "sha256" {
        ensure!(
            signature.param_types == [Type::Bits(512)]
                && f.ret_ty == Type::Tuple(vec![Box::new(Type::Bits(32)); 8]),
            "unexpected SHA-256 signature"
        );
        // Single padded blocks for the empty message and "abc". The first
        // digest word is the most significant field of the result tuple.
        for (block, digest) in [
            (
                format!("8{}", "0".repeat(127)),
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                format!("61626380{}18", "0".repeat(118)),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
        ] {
            let arg = IrValue::parse_typed(&format!("bits[512]:0x{block}"))?;
            inputs.push((vec![arg], Some(digest)));
        }
    }
    inputs.extend(vectors(f, width)?.into_iter().map(|args| (args, None)));

    let mut rows = Vec::new();
    for (args, digest) in inputs {
        let input = packed_hex(&args)?;
        let native_args = args
            .iter()
            .map(value_to_libxls)
            .collect::<Result<Vec<_>, _>>()?;
        let result = native
            .interpret(&native_args)
            .with_context(|| format!("interpreting {top} on {args:?}"))?;
        let value = value_from_libxls(&result, &f.ret_ty)?;
        if published {
            let x = u16::try_from(args[0].to_u64()?)?;
            let y = u16::try_from(args[1].to_u64()?)?;
            let expected = super::models::published_result(x, y, size);
            ensure!(
                value.to_u64()? == u64::from(expected),
                "published chain ({x}, {y}) at size {size} returned {value}, recurrence gives {expected}"
            );
        }
        let output = packed_hex(&[value])?;
        if let Some(digest) = digest {
            ensure!(
                output == digest,
                "SHA-256 of padded block 0x{input} returned {output}, expected {digest}"
            );
        }
        rows.push((input, output));
    }

    let mut array_helper = String::new();
    let decode = result_decoder(&f.ret_ty, &mut array_helper)?;
    let output_width = f.ret_ty.bit_count();
    let checks = format!(
        r#"    let typed := {call}
    unless typed == reference do
      throw <| IO.userError s!"eval mismatch on {{input}}, expected {{repr reference}}, got {{repr typed}}"
    let packed : BitVec {output_width} := Generated.Function.evalPacked (BitVec.ofNat {width} input)
    unless packed.toNat == expected do
      throw <| IO.userError s!"evalPacked mismatch on {{input}}, expected {{expected}}, got {{packed.toNat}}"
"#
    );
    let mut first = render_vectors(&rows[..1])?;
    first.push_str(&array_helper);
    writeln!(
        first,
        "def main : IO Unit := do\n  for (input, expected) in vectors do\n    let reference := {decode} expected"
    )?;
    first.push_str(&checks);
    writeln!(first, "  IO.println \"{SUCCESS}\"")?;
    let mut all = render_vectors(&rows)?;
    all.push_str(&array_helper);
    let nested = checks.trim_end().replace('\n', "\n    ");
    writeln!(
        all,
        r#"-- Pass the decoded cases across a call boundary. Otherwise Lean can
-- defer the pure map until its first use inside the timed loop.
@[noinline] private def timeChecks {{α : Type}} (cases : Array α)
    (check : Array α → IO Unit) : IO Nat := do
  let start ← IO.monoNanosNow
  check cases
  return (← IO.monoNanosNow) - start

def main (args : List String) : IO Unit := do
  let some count := (args.headD "1").toNat? | throw <| IO.userError "expected a batch count"
  if count == 0 then throw <| IO.userError "expected a positive batch count"
  let cases := vectors.map fun (input, expected) => (input, expected, {decode} expected)
  let elapsed ← timeChecks cases fun cases => do
    for _ in [:count] do
      for (input, expected, reference) in cases do
    {nested}
  IO.println s!"checked_vectors={{count * vectors.size}} elapsed_ns={{elapsed}}"
  IO.println "{SUCCESS}""#
    )?;
    Ok((first, all))
}

fn render_vectors(rows: &[(String, String)]) -> Result<String> {
    let mut source =
        String::from("-- SPDX-License-Identifier: Apache-2.0\nimport Generated.Function\n\n");
    let mut pairs = Vec::with_capacity(rows.len());
    for (i, (input, expected)) in rows.iter().enumerate() {
        let input = lean_nat(&mut source, format!("input{i}"), input)?;
        let expected = lean_nat(&mut source, format!("expected{i}"), expected)?;
        pairs.push(format!("  ({input}, {expected})"));
    }
    writeln!(
        source,
        "private def vectors : Array (Prod Nat Nat) := #[\n{}\n]\n",
        pairs.join(",\n")
    )?;
    Ok(source)
}

/// Lean spends minutes compiling a single literal for a large packed array.
/// Give each wide word its own definition so the compiler also avoids one
/// deeply nested expression for the entire set of reference values.
fn lean_nat(source: &mut String, name: String, hex: &str) -> Result<String> {
    const DIGITS: usize = 1024;
    if hex.len() <= DIGITS {
        return Ok(format!("0x{hex}"));
    }
    // Only the most significant piece may be short. Keep interior zeroes.
    let pieces = hex
        .as_bytes()
        .rchunks(DIGITS)
        .rev()
        .map(std::str::from_utf8)
        .collect::<Result<Vec<_>, _>>()?
        .join(", 0x");
    writeln!(
        source,
        "private def {name} : Nat := (#[0x{pieces}] : Array Nat).foldl (fun acc x => (acc <<< {}) ||| x) 0",
        DIGITS * 4
    )?;
    Ok(name)
}

/// Use the same positional wire layout as the batch evaluator.
fn packed_hex(values: &[IrValue]) -> Result<String> {
    let mut bits = Vec::new();
    for value in values {
        flatten_ir_value_to_lsb0_bits_for_type(value, &value.type_(), &mut bits)
            .map_err(anyhow::Error::msg)?;
    }
    Ok(IrBits::from_lsb_is_0(&bits).to_string_fmt(IrFormatPreference::PlainHex, false))
}

/// Decode the interpreter result independently of Lean's Packed instances.
/// Emit one shared Lean helper only if the result contains a large array.
fn result_decoder(ty: &Type, array_helper: &mut String) -> Result<String> {
    Ok(match ty {
        Type::Bits(width) => format!("(BitVec.ofNat {width})"),
        Type::Tuple(fields) => {
            let mut offset = ty.bit_count();
            let mut parts = Vec::new();
            for field in fields {
                offset -= field.bit_count();
                let decode = result_decoder(field, array_helper)?;
                parts.push(format!("{decode} (x >>> {offset})"));
            }
            parts.push("()".into());
            format!("(fun x : Nat => ({}))", parts.join(", "))
        }
        Type::Array(a) => {
            const DIRECT_ELEMENTS: usize = 16;
            let count = a.element_count;
            let width = a.element_type.bit_count();
            let decode = result_decoder(&a.element_type, array_helper)?;
            if count <= DIRECT_ELEMENTS {
                format!(
                    "(fun x : Nat => Vector.ofFn fun i : Fin {count} => {decode} (x >>> (i.val * {width})))"
                )
            } else {
                if array_helper.is_empty() {
                    write!(
                        array_helper,
                        r#"-- Lower indices occupy the low bits. Mask that half so recursive
-- shifts operate on smaller numbers on both sides of each split.
private def decodeArray {{α : Type}} (decode : Nat → α) (width count x : Nat) :
    Vector α count :=
  if h : count ≤ {DIRECT_ELEMENTS} then
    Vector.ofFn fun i => decode (x >>> (i.val * width))
  else
    let k := count / 2
    let offset := k * width
    let lo := decodeArray decode width k (x &&& ((1 <<< offset) - 1))
    let hi := decodeArray decode width (count - k) (x >>> offset)
    (lo ++ hi).cast (by omega)
termination_by count
decreasing_by all_goals omega

"#
                    )?;
                }
                format!("(decodeArray {decode} {width} {count})")
            }
        }
        Type::Token => bail!("token results are unsupported"),
    })
}

/// Exhaust small domains. Start larger trials with unequal neighboring words
/// so that swapping equal-width arguments can change even the first answer.
fn vectors(f: &IrFn, width: usize) -> Result<Vec<Vec<IrValue>>> {
    if width <= 8 {
        return (0..(1u64 << width))
            .map(|mut input| {
                f.param_nodes()
                    .map(|param| {
                        let bits = param.ty.bit_count();
                        let value = input & ((1 << bits) - 1);
                        input >>= bits;
                        Ok(IrValue::make_ubits(bits, value)?)
                    })
                    .collect()
            })
            .collect();
    }
    let asymmetric: Vec<_> = f
        .param_nodes()
        .enumerate()
        .map(|(i, p)| {
            generate_pattern_value(
                &p.ty,
                BitValuePattern::Alternating {
                    lsb_is_one: i % 2 == 0,
                },
            )
        })
        .collect();
    let mut inputs = Vec::new();
    let mut sampled_indices = HashSet::new();
    // Exercise both sides of a selector or array bound when an argument
    // supplies the index directly. Time an in-range choice first.
    for node in &f.nodes {
        let (index, count) = match &node.payload {
            NodePayload::Sel {
                selector, cases, ..
            } => (*selector, cases.len()),
            NodePayload::ArrayIndex { array, indices, .. }
            | NodePayload::ArrayUpdate { array, indices, .. } => {
                let (Type::Array(a), Some(index)) = (f.get_node_ty(*array), indices.first()) else {
                    continue;
                };
                (*index, a.element_count)
            }
            _ => continue,
        };
        if let Some(arg) = f.param_index(index) {
            // Random wide indices often hit only the default. Sample inside
            // the table too, keeping the first (timed) input unchanged.
            const MAX_CASE_SAMPLES: usize = 32;
            let arms = if matches!(node.payload, NodePayload::Sel { .. }) {
                count
            } else {
                0
            };
            let samples = (0..arms).step_by(arms.div_ceil(MAX_CASE_SAMPLES).max(1));
            let bounds = [count / 2, 0, count.saturating_sub(1), count];
            for index in bounds.into_iter().chain(samples) {
                // The first out-of-range index may not fit the selector.
                if let Ok(value) =
                    IrValue::make_ubits(f.get_param(arg).ty.bit_count(), index as u64)
                {
                    // Only one argument can differ. If none differs,
                    // the sample is the same for every argument.
                    let change = (value != asymmetric[arg]).then_some((arg, index));
                    if sampled_indices.insert(change) {
                        let mut args = asymmetric.clone();
                        args[arg] = value;
                        inputs.push(args);
                    }
                }
            }
        }
    }
    inputs.push(asymmetric);
    for pattern in [
        BitValuePattern::Zero,
        BitValuePattern::OneHot(0),
        BitValuePattern::AllOnes,
        BitValuePattern::SignedMin,
        BitValuePattern::SignedMax,
    ] {
        inputs.push(generate_pattern_arguments(f, pattern));
    }
    inputs.extend(generate_argument_sets_from_seed(f, 0x584c_5301, 16));
    Ok(inputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thousand_case_selector_checks_every_piece() -> Result<()> {
        let ir = super::super::models::make("select", 1000)?;
        let package = Parser::new(&ir).parse_and_validate_package()?;
        let inputs = vectors(package.get_fn("main").unwrap(), 64)?;
        assert_eq!(inputs[0][1].to_u64()?, 500);
        let mut seen = [false; 32];
        for args in inputs {
            let index = args[1].to_u64()?;
            if index < 1000 {
                seen[index as usize / 32] = true;
            }
        }
        assert!(seen.into_iter().all(|covered| covered));
        Ok(())
    }

    #[test]
    fn independent_selectors_sample_the_unchanged_input_once() -> Result<()> {
        let ir = r#"package selectors

top fn f(i: bits[2] id=1, j: bits[2] id=2, x: bits[8] id=3) -> bits[8] {
  y: bits[8] = not(x, id=4)
  a: bits[8] = sel(i, cases=[x, y, x, y], id=5)
  ret b: bits[8] = sel(j, cases=[x, a, a, y], id=6)
}"#;
        let package = Parser::new(ir).parse_and_validate_package()?;
        let inputs = vectors(package.get_fn("f").unwrap(), 12)?;
        // The initial indices are (1, 2). Sample i before j, then
        // start the standard pattern checks with the original input.
        let expected = [(2, 2), (0, 2), (3, 2), (1, 2), (1, 0), (1, 3), (1, 1)];
        assert_eq!(inputs[7], inputs[3]);
        for (args, pair) in inputs[..expected.len()].iter().zip(expected) {
            assert_eq!((args[0].to_u64()?, args[1].to_u64()?), pair);
        }
        Ok(())
    }

    #[test]
    fn tiny_domain_preserves_argument_array_and_tuple_order() {
        let ir = r#"package tiny

top fn pair(x: bits[1] id=1, y: bits[1] id=2) -> (bits[1], bits[1][2]) {
  a: bits[1][2] = array(x, y, id=3)
  ret result: (bits[1], bits[1][2]) = tuple(x, a, id=4)
}"#;
        let (first, all) = check_source(ir, "pair", "external", 1).unwrap();
        // Input x and array element x occupy the low bit. Tuple field x
        // occupies the high bit, so (x=1, y=0) maps to binary 101.
        fn rows(source: &str) -> Vec<&str> {
            source
                .lines()
                .map(str::trim)
                .filter(|line| line.starts_with("(0x"))
                .collect()
        }
        assert_eq!(rows(&first), ["(0x0, 0x0)"]);
        assert_eq!(
            rows(&all),
            ["(0x0, 0x0),", "(0x1, 0x5),", "(0x2, 0x2),", "(0x3, 0x7)"]
        );
    }

    #[test]
    fn rejects_wrong_published_recurrence_before_running_lean() {
        let ir = r#"package wrong

top fn chain(x: bits[16] id=1, y: bits[16] id=2) -> bits[16] {
  ret result: bits[16] = add(x, y, id=3)
}"#;
        let err = check_source(ir, "chain", "pr", 1).unwrap_err();
        assert!(err.to_string().contains("recurrence gives"), "{err:#}");
    }

    #[test]
    fn only_the_sha256_family_requires_the_pinned_signature() -> Result<()> {
        let ir = r#"package example

top fn __sha256__main(x: bits[512] id=1) -> bits[256] {
  ret y: bits[256] = bit_slice(x, start=0, width=256, id=2)
}"#;
        check_source(ir, "__sha256__main", "external", 1)?;
        let err = check_source(ir, "__sha256__main", "sha256", 1).unwrap_err();
        assert_eq!(err.to_string(), "unexpected SHA-256 signature");
        Ok(())
    }

    #[cfg(feature = "lean-tests")]
    #[test]
    fn reference_decoder_preserves_odd_array_order_inside_a_tuple() -> Result<()> {
        let lean = std::env::var_os("XLSYNTH_LEAN").context("set XLSYNTH_LEAN")?;
        let ty = Type::Tuple(vec![
            Box::new(Type::Bits(4)),
            Box::new(Type::new_array(Type::Bits(8), 33)),
            Box::new(Type::Bits(4)),
        ]);
        let mut source = String::new();
        let decode = result_decoder(&ty, &mut source)?;
        // The tuple starts at the high end. Within the array, byte 0
        // is at the low end and byte 32 is next to the first tuple field.
        writeln!(
            source,
            r#"def packed : Nat := 0xa201f1e1d1c1b1a191817161514131211100f0e0d0c0b0a09080706050403020100b
def bytes := Vector.ofFn (fun i : Fin 33 => BitVec.ofNat 8 i.val)
#guard {decode} packed == (10#4, bytes, 11#4, ())"#
        )?;
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("Array.lean");
        std::fs::write(&path, source)?;
        let output = std::process::Command::new(lean).arg(path).output()?;
        assert!(output.status.success(), "{output:?}");
        Ok(())
    }

    #[cfg(feature = "lean-tests")]
    #[test]
    fn wide_reference_words_preserve_digit_positions() -> Result<()> {
        let lean = std::env::var_os("XLSYNTH_LEAN").context("set XLSYNTH_LEAN")?;
        let rows = [
            (
                format!("8{}1", "0".repeat(2047)),
                format!("f{}2", "0".repeat(2046)),
            ),
            (
                format!("a{}b", "0".repeat(1022)),
                format!("1{}f", "0".repeat(1023)),
            ),
        ];
        let mut source = render_vectors(&rows)?.replace("import Generated.Function", "");
        source.push_str(
            "#guard vectors == #[(8 * 2^8192 + 1, 15 * 2^8188 + 2), (10 * 2^4092 + 11, 2^4096 + 15)]\n",
        );
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("Words.lean");
        std::fs::write(&path, source)?;
        let output = std::process::Command::new(lean).arg(path).output()?;
        assert!(output.status.success(), "{output:?}");
        Ok(())
    }

    #[cfg(feature = "lean-tests")]
    const IDENTITY: &str = "package identity\n\ntop fn main(x: bits[1] id=1) -> bits[1] {\n  ret y: bits[1] = identity(x, id=2)\n}";

    #[cfg(feature = "lean-tests")]
    #[test]
    fn batch_timer_excludes_reference_decoding_but_counts_input_conversion() -> Result<()> {
        let lean = std::env::var_os("XLSYNTH_LEAN").context("set XLSYNTH_LEAN")?;
        let (_, all) = check_source(IDENTITY, "main", "external", 1)?;
        // Observe execution order. A pure let before the clock read can still
        // be evaluated on first use inside the timed loop. Give the two
        // conversions distinct traces so Lean cannot share them at width 1.
        let probes = r#"def decode (n : Nat) : BitVec 1 := dbg_trace "decode"; BitVec.ofNat 1 n
def arg (n : Nat) : BitVec 1 := dbg_trace "arg"; BitVec.ofNat 1 n
def word (n : Nat) : BitVec 1 := dbg_trace "word"; BitVec.ofNat 1 n
def tick : IO Nat := do
  IO.eprintln "tick"
  IO.monoNanosNow
def Generated.Function.eval (x : BitVec 1) := dbg_trace "typed"; x
def Generated.Function.evalPacked (x : BitVec 1) := dbg_trace "packed"; x"#;
        let source = all
            .replace("(BitVec.ofNat 1) expected", "decode expected")
            .replace("BitVec.ofNat 1 (input", "arg (input")
            .replace("BitVec.ofNat 1 input", "word input")
            .replace("IO.monoNanosNow", "tick")
            .replace("import Generated.Function", probes);
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("Client.lean");
        std::fs::write(&path, source)?;
        let output = std::process::Command::new(lean)
            .arg("--run")
            .arg(path)
            .arg("2")
            .output()?;
        assert!(output.status.success(), "{output:?}");
        assert_eq!(
            std::str::from_utf8(&output.stderr)?
                .trim()
                .replace('\n', " "),
            format!(
                "decode decode tick {}tick",
                "arg typed word packed ".repeat(4)
            )
        );
        Ok(())
    }

    #[cfg(feature = "lean-tests")]
    #[test]
    fn both_clients_reject_each_wrong_entry_point() -> Result<()> {
        let lean = std::env::var_os("XLSYNTH_LEAN").context("set XLSYNTH_LEAN")?;
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("Client.lean");
        let (first, all) = check_source(IDENTITY, "main", "external", 1)?;
        for (typed, packed, diagnostic) in [
            ("x + 1", "x", "eval mismatch on"),
            ("x", "x + 1", "evalPacked mismatch on"),
        ] {
            let fake = format!(
                "def Generated.Function.eval (x : BitVec 1) := {typed}\n\
                 def Generated.Function.evalPacked (x : BitVec 1) := {packed}"
            );
            for client in [&first, &all] {
                std::fs::write(&path, client.replace("import Generated.Function", &fake))?;
                let output = std::process::Command::new(&lean)
                    .arg("--run")
                    .arg(&path)
                    .output()?;
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(
                    !output.status.success() && stderr.contains(diagnostic),
                    "{output:?}"
                );
                assert!(!String::from_utf8_lossy(&output.stdout).contains(SUCCESS));
            }
        }
        Ok(())
    }
}
