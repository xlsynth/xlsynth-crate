// SPDX-License-Identifier: Apache-2.0

//! Emit Lean source types and their total conversions to and from physical
//! XLS values.

use std::{borrow::Cow, collections::BTreeSet, fmt::Write};

use anyhow::{Context, Result, bail, ensure};
use xlsynth_pir::ir::Type;

use super::{
    raw::{self as lean, identifier, lean_type},
    source_types::{SourceType, TypeDecl, source_shape},
};

pub(super) mod names;

use names::{declaring_name, module_identifier, source_type_in, write_struct};

/// The declarations in dependency order and the module for unqualified BX
/// names.
pub(super) struct SourceTypeEmitter<'a> {
    pub(super) declarations: &'a [TypeDecl],
    pub(super) bx_namespace: &'a str,
    /// Shared projects import the Boolean codec and qualify each nominal codec.
    pub(super) project: bool,
}

/// Project an element from a physical XLS tuple, whose final pair ends in unit.
pub(super) fn tuple_element(tuple: &str, index: usize) -> String {
    format!("({tuple}){}.1", ".2".repeat(index))
}

/// Build the nested pairs and final unit used by the raw model for every XLS
/// tuple.
pub(super) fn tuple_value(elements: impl DoubleEndedIterator<Item = String>) -> String {
    elements.rev().fold("()".to_string(), |tail, element| {
        format!("({element}, {tail})")
    })
}

/// Keep the linker's identity for nominal type comparisons and recover the
/// public BX spelling only when printing Lean.
fn type_name(key: &str) -> Cow<'_, str> {
    match xlsynth_bx::library_item(key) {
        Some((module, item)) => format!("{}::{item}", module.replace('.', "::")).into(),
        None => key.into(),
    }
}

/// Quote a displayed type name consistently across its Lean declaration, codecs
/// and proofs.
pub(super) fn type_identifier(key: &str) -> Result<String> {
    identifier(&type_name(key))
}

/// Lean reserves these names for declarations generated alongside an enum.
pub(super) fn generated_enum_member(member: &str) -> bool {
    lean::generated_member(member)
        || matches!(
            member,
            "ofNat" | "ofNat_ctorIdx" | "ctorElim" | "ctorElimType"
        )
}

impl SourceTypeEmitter<'_> {
    /// Project codecs include the declaring owner even for root BX types.
    /// A standalone child and an importing parent then use the same names.
    fn codec_name(&self, key: &str) -> Result<String> {
        if self.project {
            let (owner, local) = declaring_name(self.bx_namespace, key);
            identifier(&format!("{owner}::{local}"))
        } else {
            type_identifier(key)
        }
    }

    /// Resolve a nominal reference within the checked catalogue.
    pub(super) fn declaration(&self, name: &str) -> Result<&TypeDecl> {
        self.declarations
            .iter()
            .find(|d| d.name() == name)
            .with_context(|| format!("validated source declaration {name}"))
    }

    /// Recover a declaration's nominal kind without erasing its name.
    fn named_type(&self, name: &str) -> Result<SourceType> {
        Ok(match self.declaration(name)? {
            TypeDecl::Enum { .. } => SourceType::Enum { name: name.into() },
            TypeDecl::Struct { .. } => SourceType::Struct { name: name.into() },
            TypeDecl::Alias { .. } => SourceType::Alias { name: name.into() },
        })
    }

    /// Follow the native-checked alias chain to its underlying source type.
    pub(super) fn unalias<'b>(&'b self, ty: &'b SourceType) -> Result<&'b SourceType> {
        if let SourceType::Alias { name } = ty {
            let TypeDecl::Alias { target, .. } = self.declaration(name)? else {
                unreachable!("validated alias reference")
            };
            self.unalias(target)
        } else {
            Ok(ty)
        }
    }

    /// Render a type outside its declaring module.
    pub(super) fn source_type(&self, ty: &SourceType) -> Result<String> {
        self.source_type_with_shadowing(ty, &|_| false)
    }

    /// Qualify nominal references that a field or local binder would hide.
    pub(super) fn source_type_with_shadowing(
        &self,
        ty: &SourceType,
        shadowed: &impl Fn(&str) -> bool,
    ) -> Result<String> {
        source_type_in(self.bx_namespace, ty, None, shadowed)
    }

    /// Encode toward physical values or decode toward the requested source
    /// type.
    ///
    /// Absent annotations and plain bit vectors already use physical values.
    /// A vector keeps its length in both representations. Only elements that
    /// need a codec require mapping a conversion over the vector.
    pub(super) fn convert(
        &self,
        ty: Option<&SourceType>,
        value: &str,
        encode: bool,
    ) -> Result<String> {
        let operation = if encode { "encode" } else { "decode" };
        match ty {
            None | Some(SourceType::Bits { .. }) => Ok(value.into()),
            Some(SourceType::Bool) => Ok(format!("(XlsCodec.{operation}Bool ({value}))")),
            Some(SourceType::Array { element, .. }) => {
                let item = self.convert(Some(element), "item", encode)?;
                if item == "item" {
                    Ok(value.into())
                } else {
                    Ok(format!("(L.Vector.map (fun item => {item}) ({value}))"))
                }
            }
            Some(SourceType::Tuple { members }) => {
                let fields = members
                    .iter()
                    .enumerate()
                    .map(|(index, ty)| {
                        let element = if encode {
                            product_element(value, index, members.len(), true)
                        } else {
                            tuple_element(value, index)
                        };
                        self.convert(Some(ty), &element, encode)
                    })
                    .collect::<Result<Vec<_>>>()?;
                if encode {
                    Ok(tuple_value(fields.into_iter()))
                } else {
                    Ok(product_value(&fields, true))
                }
            }
            Some(
                SourceType::Enum { name }
                | SourceType::Struct { name }
                | SourceType::Alias { name },
            ) => Ok(format!(
                "(XlsCodec.{}.{operation} ({value}))",
                self.codec_name(name)?
            )),
        }
    }

    /// Add collision-free constructors for every unnamed physical enum
    /// encoding.
    ///
    /// Giving every bit pattern a case lets both codec round trips hold for
    /// arbitrary initial register values. An unnamed case carries its physical
    /// encoding without attributing a source constructor to it.
    ///
    /// Keeping unnamed encodings in the readable proof domain is provisional.
    /// Restricting proofs to declared enum values would also require proving
    /// that initialization and transitions preserve those values.
    fn enum_cases(&self, name: &str) -> Result<Vec<(String, u64)>> {
        let TypeDecl::Enum { width, members, .. } = self.declaration(name)? else {
            bail!("{name} is not an enum")
        };
        let mut names: BTreeSet<_> = members.iter().map(|m| m.name.clone()).collect();
        let mut cases = members
            .iter()
            .map(|m| (m.name.clone(), m.value))
            .collect::<Vec<_>>();
        for value in 0..(1u64 << width) {
            if !members.iter().any(|m| m.value == value) {
                let mut name = format!("encoding{value}");
                while !names.insert(name.clone()) {
                    name.push('_');
                }
                cases.push((name, value));
            }
        }
        Ok(cases)
    }

    /// Emit the enum and return the inductive type name for deriving instances.
    ///
    /// One collision with a Lean-generated member moves all constructors under
    /// `Constructors` on a separate inductive type. Public abbreviations keep
    /// each source spelling usable in terms and patterns. Unlike Lean's
    /// `export` aliases, these abbreviations also support absolute references.
    fn write_enum(
        &self,
        out: &mut String,
        original: &str,
        namespace: &str,
        name: &str,
    ) -> Result<String> {
        let cases = self.enum_cases(original)?;
        let needs_backing = cases
            .iter()
            .any(|(member, _)| generated_enum_member(member));
        let (backing, prefix) = if needs_backing {
            ensure!(
                !cases.iter().any(|(member, _)| member == "_root_"),
                "cannot emit {original}._root_: Lean reserves this name for the root namespace and this enum needs a public constructor abbreviation"
            );
            (format!("«xls:implementation».{name}"), "Constructors.")
        } else {
            (name.to_owned(), "")
        };
        let members = cases
            .iter()
            .map(|(member, _)| identifier(member))
            .collect::<Result<Vec<_>>>()?;
        writeln!(out, "inductive {backing} where")?;
        for member in &members {
            writeln!(out, "  | {prefix}{member}")?;
        }
        out.push('\n');
        if needs_backing {
            writeln!(out, "abbrev {name} := {backing}\n")?;
            for member in &members {
                // A match on this constructor infers its pattern namespace from
                // the result type.
                writeln!(
                    out,
                    "@[match_pattern] abbrev {name}.{member} : _root_.{namespace}.{name} := {backing}.{prefix}{member}"
                )?;
            }
            out.push('\n');
        }
        Ok(backing)
    }

    /// Emit source declarations, total codecs, and proofs of both codec round
    /// trips. The caller supplies the imports and adds library notation to the
    /// completed module.
    ///
    /// Derive instances for the underlying inductive types and structures in
    /// the `XlsCodec` namespace to keep instance names out of DSLX namespaces.
    pub(super) fn write_types(&self, out: &mut String, declarations: &[TypeDecl]) -> Result<()> {
        // Deriving beside Packet would occupy its module's source name
        // instReprPacket. Generate instances in XlsCodec in dependency order.
        let mut instances = String::new();
        // Source members and generated codecs have disjoint namespaces. A
        // source field named `encode` must remain an ordinary record field.
        let local_names = (!self.project).then_some(self.declarations);
        for declaration in declarations {
            let (module, local) = declaring_name(self.bx_namespace, declaration.name());
            let namespace = module_identifier(module)?;
            let name = names::declaration_identifier(module, local, "type")?;
            writeln!(out, "namespace {namespace}\n")?;
            let derived = match declaration {
                TypeDecl::Enum { name: original, .. } => Some((
                    "L.Repr, L.DecidableEq",
                    self.write_enum(out, original, &namespace, &name)?,
                )),
                TypeDecl::Struct { fields, .. } => {
                    let backing =
                        write_struct(out, self.bx_namespace, module, local, fields, local_names)?;
                    Some(("L.Repr", backing))
                }
                TypeDecl::Alias { target, .. } => {
                    writeln!(
                        out,
                        "abbrev {name} := {}\n",
                        source_type_in(
                            self.bx_namespace,
                            target,
                            local_names.map(|names| (module, names)),
                            &|_| local_names.is_none()
                        )?
                    )?;
                    None
                }
            };
            if let Some((classes, target)) = derived {
                if self.project {
                    writeln!(
                        instances,
                        "namespace {}",
                        self.codec_name(declaration.name())?
                    )?;
                }
                writeln!(
                    instances,
                    "deriving instance {classes} for _root_.{namespace}.{target}"
                )?;
                if self.project {
                    writeln!(instances, "end {}", self.codec_name(declaration.name())?)?;
                }
            }
            writeln!(out, "end {namespace}\n")?;
        }
        out.push_str("namespace XlsCodec\n\nattribute [local simp] L.Function.comp_def\n\n");
        out.push_str(&instances);
        out.push('\n');
        if !self.project {
            out.push_str(BOOL_REPRESENTATION);
        }
        for declaration in declarations {
            let name = self.codec_name(declaration.name())?;
            let nominal = self.named_type(declaration.name())?;
            // Always root type names inside codec namespaces.
            let source_type = self.source_type_with_shadowing(&nominal, &|_| true)?;
            let physical = source_shape(&nominal, self.declarations)?;
            writeln!(out, "namespace {name}\n")?;
            match declaration {
                TypeDecl::Enum {
                    name: original,
                    width,
                    ..
                } => {
                    let cases = self.enum_cases(original)?;
                    writeln!(out, "def encode : {source_type} → L.BitVec {width}")?;
                    for (member, value) in &cases {
                        writeln!(
                            out,
                            "  | .{} => L.BitVec.ofNat {width} {value}",
                            identifier(member)?
                        )?;
                    }
                    writeln!(
                        out,
                        "\ndef decode (x : L.BitVec {width}) : {source_type} :="
                    )?;
                    let (last, rest) = cases.split_last().context("empty physical enum")?;
                    for (member, value) in rest {
                        writeln!(out, "  if x = {value} then .{} else", identifier(member)?)?;
                    }
                    writeln!(out, "  .{}\n", identifier(&last.0)?)?;
                    writeln!(
                        out,
                        "@[simp] theorem decode_encode (x : {source_type}) : decode (encode x) = x := by\n  cases x <;> rfl\n"
                    )?;
                    writeln!(
                        out,
                        "@[simp] theorem encode_decode (x : L.BitVec {width}) : encode (decode x) = x := by\n  rcases two_bit_cases x with rfl | rfl | rfl | rfl <;> rfl\n"
                    )?;
                }
                TypeDecl::Struct { fields, .. } => {
                    let encoded = fields
                        .iter()
                        .map(|f| {
                            self.convert(
                                Some(&f.source_type),
                                &format!("x.{}", identifier(&f.name)?),
                                true,
                            )
                        })
                        .collect::<Result<Vec<_>>>()?;
                    writeln!(
                        out,
                        "def encode (x : {source_type}) : {} :=\n  {}\n",
                        lean_type(&physical)?,
                        tuple_value(encoded.into_iter())
                    )?;
                    let decoded = fields
                        .iter()
                        .enumerate()
                        .map(|(i, f)| {
                            Ok((
                                identifier(&f.name)?,
                                self.convert(Some(&f.source_type), &tuple_element("x", i), false)?,
                            ))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    writeln!(
                        out,
                        "def decode (x : {}) : {source_type} :=\n  {}\n",
                        lean_type(&physical)?,
                        lean::source_record_value(&decoded)
                    )?;
                    writeln!(
                        out,
                        "@[simp] theorem decode_encode (x : {source_type}) : decode (encode x) = x := by\n  cases x\n  simp [decode, encode]\n"
                    )?;
                    let mut serial = 0;
                    let pattern = physical_pattern(&physical, &mut serial);
                    writeln!(
                        out,
                        "@[simp] theorem encode_decode (x : {}) : encode (decode x) = x := by\n  rcases x with {pattern}\n  simp [decode, encode]\n",
                        lean_type(&physical)?
                    )?;
                }
                TypeDecl::Alias { target, .. } => {
                    writeln!(
                        out,
                        "def encode (x : {source_type}) : {} := {}",
                        lean_type(&physical)?,
                        self.convert(Some(target), "x", true)?
                    )?;
                    writeln!(
                        out,
                        "def decode (x : {}) : {source_type} := {}\n",
                        lean_type(&physical)?,
                        self.convert(Some(target), "x", false)?
                    )?;
                    writeln!(
                        out,
                        "@[simp] theorem decode_encode (x : {source_type}) : decode (encode x) = x := by\n  simp [decode, encode]\n"
                    )?;
                    writeln!(
                        out,
                        "@[simp] theorem encode_decode (x : {}) : encode (decode x) = x := by\n  simp [decode, encode]\n",
                        lean_type(&physical)?
                    )?;
                }
            }
            writeln!(out, "end {name}\n")?;
        }
        out.push_str("end XlsCodec\n");
        Ok(())
    }
}

/// Render the readable product type of tuple members or output ports.
///
/// A single output has its own type. An explicit one-element source tuple
/// pairs that type with unit so that the tuple keeps its shape.
pub(super) fn product_type(types: &[String], singleton_tuple: bool) -> String {
    match types {
        [] => "L.Unit".into(),
        [ty] if singleton_tuple => format!("(L.Prod ({ty}) L.Unit)"),
        [ty] => ty.clone(),
        [head, rest @ ..] => format!("(L.Prod ({head}) ({}))", product_type(rest, false)),
    }
}

/// Construct a readable value with the same singleton convention as
/// `product_type`.
pub(super) fn product_value(elements: &[String], singleton_tuple: bool) -> String {
    match elements {
        [] => "()".into(),
        [value] if singleton_tuple => format!("({value}, ())"),
        [value] => value.clone(),
        [head, rest @ ..] => format!("({head}, {})", product_value(rest, false)),
    }
}

/// Project an in-range element, taking the final tail directly unless it ends
/// in unit.
pub(super) fn product_element(
    value: &str,
    index: usize,
    len: usize,
    singleton_tuple: bool,
) -> String {
    if index + 1 < len || (len == 1 && singleton_tuple) {
        tuple_element(value, index)
    } else {
        format!("({value}){}", ".2".repeat(index))
    }
}

/// Destructure nested physical products, assigning distinct names to non-unit
/// leaves.
fn physical_pattern(ty: &Type, serial: &mut usize) -> String {
    match ty {
        Type::Tuple(fields) => {
            let parts = fields
                .iter()
                .map(|f| physical_pattern(f, serial))
                .collect::<Vec<_>>();
            parts
                .into_iter()
                .rev()
                .fold("⟨⟩".into(), |tail, head| format!("⟨{head}, {tail}⟩"))
        }
        Type::Token => "⟨⟩".into(),
        _ => {
            let name = format!("value{serial}");
            *serial += 1;
            name
        }
    }
}

/// Shared Boolean codecs and finite-bit lemmas used by generated source types.
pub(super) const BOOL_REPRESENTATION: &str = r#"def encodeBool (b : L.Bool) : L.BitVec 1 := L.BitVec.ofBool b
def decodeBool (b : L.BitVec 1) : L.Bool := b == 1

theorem one_bit_cases (b : L.BitVec 1) : b = 0 ∨ b = 1 := by
  have bound := L.BitVec.isLt b
  have alternatives : L.BitVec.toNat b = 0 ∨ L.BitVec.toNat b = 1 := by omega
  rcases alternatives with zero | one
  · exact L.Or.inl (L.BitVec.eq_of_toNat_eq (by simpa using zero))
  · exact L.Or.inr (L.BitVec.eq_of_toNat_eq (by simpa using one))

theorem two_bit_cases (b : L.BitVec 2) : b = 0 ∨ b = 1 ∨ b = 2 ∨ b = 3 := by
  have bound := L.BitVec.isLt b
  have alternatives : L.BitVec.toNat b = 0 ∨ L.BitVec.toNat b = 1 ∨ L.BitVec.toNat b = 2 ∨ L.BitVec.toNat b = 3 := by omega
  rcases alternatives with zero | one | two | three
  · exact L.Or.inl (L.BitVec.eq_of_toNat_eq (by simpa using zero))
  · exact L.Or.inr (L.Or.inl (L.BitVec.eq_of_toNat_eq (by simpa using one)))
  · exact L.Or.inr (L.Or.inr (L.Or.inl (L.BitVec.eq_of_toNat_eq (by simpa using two))))
  · exact L.Or.inr (L.Or.inr (L.Or.inr (L.BitVec.eq_of_toNat_eq (by simpa using three))))

@[simp] theorem decode_encodeBool (b : L.Bool) : decodeBool (encodeBool b) = b := by
  cases b <;> rfl
@[simp] theorem encode_decodeBool (b : L.BitVec 1) : encodeBool (decodeBool b) = b := by
  rcases one_bit_cases b with rfl | rfl <;> rfl

"#;
