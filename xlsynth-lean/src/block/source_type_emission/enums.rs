// SPDX-License-Identifier: Apache-2.0

//! An enum has one Lean value per physical bit pattern. Declared synonyms
//! share a constructor. The remaining patterns use one constructor whose
//! proof excludes the named values.

use std::{collections::BTreeMap, fmt::Write};

use anyhow::{Context, Result, ensure};
use xlsynth_pir::IrFormatPreference;

use super::{generated_enum_member, identifier};
use crate::block::source_types::EnumMember;

/// Write the declaration and codec from the same choice of canonical names.
/// Return the inductive type whose instances should be derived in XlsCodec.
pub(super) fn write(
    out: &mut String,
    codecs: &mut String,
    original: &str,
    name: &str,
    ty: &str,
    width: usize,
    members: &[EnumMember],
) -> Result<String> {
    // BX supplies a map and DSLX supplies declaration order. Pick the same
    // spelling for each value regardless of which source supplied the type.
    let mut ordered = members.iter().collect::<Vec<_>>();
    ordered.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    let mut codes = BTreeMap::new();
    let mut aliases = Vec::new();
    for member in ordered {
        let value = member
            .value
            .to_string_fmt(IrFormatPreference::UnsignedDecimal, false);
        let spelling = identifier(&member.name)?;
        let canonical = codes.entry(value).or_insert_with(|| spelling.clone());
        if *canonical != spelling {
            aliases.push((member.name.as_str(), canonical.clone()));
        }
    }
    let complete = width < usize::BITS as usize && codes.len() == 1usize << width;
    // Lean derives ofNat only for inductives with nullary constructors.
    // The unnamed case carries data, so a sparse enum has no such conflict.
    let needs_backing = members.iter().any(|member| match member.name.as_str() {
        "ofNat" | "ofNat_ctorIdx" => complete,
        "ctorElim" | "ctorElimType" => width != 0,
        other => generated_enum_member(other),
    });
    // A constructor such as State.rec would occupy the name Lean needs for
    // its recursor. Keep the source names as patterns on the public type.
    let root_abbreviation = if needs_backing {
        members.iter().any(|member| member.name == "_root_")
    } else {
        aliases.iter().any(|(alias, _)| *alias == "_root_")
    };
    ensure!(
        !root_abbreviation,
        "cannot emit {original}._root_: Lean reserves this name for the root namespace and this enum needs a public constructor abbreviation"
    );
    let (backing, prefix) = if needs_backing {
        (format!("«xls:implementation».{name}"), "Constructors.")
    } else {
        (name.to_owned(), "")
    };
    writeln!(out, "inductive {backing} where")?;
    for member in codes.values() {
        writeln!(out, "  | {prefix}{member}")?;
    }
    if !complete {
        write!(
            out,
            "  | «xls:unnamed» (bits : L.BitVec {width}) (unknown : "
        )?;
        for code in codes.keys() {
            write!(out, "bits.toNat ≠ {code} ∧ ")?;
        }
        writeln!(out, "L.True)")?;
    }
    out.push('\n');
    if needs_backing {
        writeln!(out, "abbrev {name} := {backing}\n")?;
        for member in codes.values() {
            writeln!(
                out,
                "@[match_pattern] abbrev {name}.{member} : {ty} := {backing}.{prefix}{member}"
            )?;
        }
        if !complete {
            writeln!(
                out,
                "@[match_pattern] abbrev {name}.«xls:unnamed» := {backing}.«xls:unnamed»"
            )?;
        }
    }
    let has_aliases = !aliases.is_empty();
    for (alias, canonical) in aliases {
        let alias = identifier(alias)?;
        writeln!(
            out,
            "@[match_pattern] abbrev {name}.{alias} : {ty} := {backing}.{prefix}{canonical}"
        )?;
    }
    if needs_backing || has_aliases {
        out.push('\n');
    }
    write_codec(codecs, ty, width, &codes, complete)?;
    Ok(backing)
}

/// A complete enum can decode the last value by elimination. Otherwise every
/// failed comparison supplies one part of the unnamed constructor's proof.
fn write_codec(
    out: &mut String,
    ty: &str,
    width: usize,
    codes: &BTreeMap<String, String>,
    complete: bool,
) -> Result<()> {
    writeln!(out, "def encode : {ty} → L.BitVec {width}")?;
    for (code, member) in codes {
        writeln!(out, "  | .{member} => L.BitVec.ofNat {width} {code}")?;
    }
    if !complete {
        writeln!(out, "  | .«xls:unnamed» bits _ => bits")?;
    }
    writeln!(out, "\ndef decode (x : L.BitVec {width}) : {ty} :=")?;
    let guards = codes.len() - usize::from(complete);
    for (i, (code, member)) in codes.iter().take(guards).enumerate() {
        let proof = if complete {
            String::new()
        } else {
            format!("h{i} : ")
        };
        writeln!(out, "  if {proof}x.toNat = {code} then .{member} else")?;
    }
    if complete {
        let (_, member) = codes.last_key_value().context("empty complete enum")?;
        writeln!(out, "  .{member}\n")?;
    } else {
        write!(out, "  .«xls:unnamed» x ")?;
        for i in 0..guards {
            write!(out, "⟨h{i}, ")?;
        }
        writeln!(out, "trivial{}\n", "⟩".repeat(guards))?;
    }
    writeln!(
        out,
        "@[simp] theorem decode_encode (x : {ty}) : decode (encode x) = x := by"
    )?;
    if complete || codes.is_empty() {
        writeln!(out, "  cases x <;> rfl\n")?;
    } else {
        writeln!(out, "  cases x")?;
        for _ in codes {
            writeln!(out, "  · rfl")?;
        }
        write!(out, "  · rename_i bits h\n    simp [encode, decode")?;
        for i in 0..guards {
            write!(out, ", h{}.1", ".2".repeat(i))?;
        }
        writeln!(out, "]\n")?;
    }
    writeln!(
        out,
        "@[simp] theorem encode_decode (x : L.BitVec {width}) : encode (decode x) = x := by\n  unfold decode"
    )?;
    for code in codes.keys().take(guards) {
        writeln!(
            out,
            "  split\n  · apply L.BitVec.eq_of_toNat_eq\n    exact L.Eq.symm ‹x.toNat = {code}›"
        )?;
    }
    if complete {
        let (code, _) = codes.last_key_value().context("empty complete enum")?;
        writeln!(
            out,
            "  apply L.BitVec.eq_of_toNat_eq\n  change {code} = x.toNat\n  have bound := L.BitVec.isLt x\n  omega"
        )?;
    } else {
        writeln!(out, "  rfl")?;
    }
    out.push('\n');
    Ok(())
}
