// SPDX-License-Identifier: Apache-2.0

//! Checked BX and DSLX declarations select representations at block and
//! function boundaries. The physical and readable interfaces run the same
//! clock equations and checked helpers. Correspondence checks conversions
//! between the two interfaces. Agreement with XLS execution is checked
//! separately.

use std::{collections::BTreeSet, fmt::Write};

mod callable_names;
mod calls;
mod forwarding;

use anyhow::Result;
use xlsynth_pir::ir::{self, NodePayload, NodeRef};

use crate::block::{
    BlockContext,
    raw::{self as lean, LeanBlockBundle, identifier, lean_type},
    source_type_emission::{
        SourceTypeEmitter, names, product_element, product_type, product_value,
    },
    source_types::{SourceType, StatefulInterface, TypeDecl, resolve_aliases},
};
use callable_names::CallableNames;

const BLOCK_NAMESPACE: &str = "XlsBlock";

/// The checked declarations used by the public interfaces and their codecs.
struct Presentation<'a> {
    block: &'a BlockContext<'a>,
    types: SourceTypeEmitter<'a>,
    callables: &'a CallableNames<'a>,
    interface: &'a StatefulInterface,
    register_fields: Vec<String>,
}

/// Emit source types before the clock equations that call the checked helpers.
/// Later modules expose the readable block interface and prove its relation to
/// physical execution.
pub(super) fn emit(
    block: &BlockContext<'_>,
    declarations: &[TypeDecl],
    interface: &StatefulInterface,
) -> Result<LeanBlockBundle> {
    let (block_owner, _) = names::declaring_name(&interface.bx_module, &interface.block_name);
    let helper_owners = interface
        .helpers
        .values()
        .map(|helper| helper.source_name.0.as_str());
    names::check_type_namespaces(
        &interface.bx_module,
        declarations,
        std::iter::once(block_owner).chain(helper_owners),
    )?;
    let bx_namespace = if interface.bx_module.contains(':') {
        format!("file:{}", interface.bx_module)
    } else {
        interface.bx_module.clone()
    };
    let callables = CallableNames::new(block, declarations, interface, &bx_namespace)?;
    let presentation = Presentation {
        block,
        types: SourceTypeEmitter {
            declarations,
            bx_namespace: &bx_namespace,
        },
        interface,
        callables: &callables,
        register_fields: block
            .graph
            .registers
            .iter()
            .map(|r| identifier(&r.name))
            .collect::<Result<_>>()?,
    };
    let mut generated = lean::emit_checked(block, BLOCK_NAMESPACE, &presentation)?;
    generated.push_str(&callables.helper_aliases);
    let mut types = String::from("import Std\n\n");
    presentation.types.write_types(&mut types)?;
    let mut bundle = LeanBlockBundle {
        files: vec![
            ("ReadableTypes.lean".into(), types),
            ("Generated.lean".into(), generated),
            ("ReadableGenerated.lean".into(), presentation.executable()?),
            ("ReadableRepresentation.lean".into(), representation_laws()),
            ("ReadableCorrespondence.lean".into(), CORRESPONDENCE.into()),
        ],
    };
    for (_, module) in &mut bundle.files {
        super::library_notation::add_to_module(module);
    }
    Ok(bundle)
}

impl Presentation<'_> {
    fn register_type(&self, register: &str) -> Result<Option<SourceType>> {
        Ok(self.interface.registers.get(register).cloned())
    }

    fn executable(&self) -> Result<String> {
        let block = self.block;
        let mut out = String::from("import Generated\n\nnamespace XlsReadable\n\n");
        let mut fields = Vec::new();
        let mut preceding = BTreeSet::new();
        for (field, register) in self.register_fields.iter().zip(&block.graph.registers) {
            let ty = if let Some(ty) = self.register_type(&register.name)? {
                self.types
                    .source_type_with_shadowing(&ty, &|name| preceding.contains(name))?
            } else {
                lean_type(&register.ty)?
            };
            preceding.insert(field.trim_matches(['«', '»']));
            fields.push((field.clone(), ty));
        }
        out.push_str(&lean::source_record("State", &fields)?);
        let interface = self.interface;
        fields.clear();
        preceding.clear();
        for port in block.graph.input_ports() {
            let name = block.graph.port_name(port);
            let ty = self
                .types
                .source_type_with_shadowing(&interface.inputs[name], &|n| preceding.contains(n))?;
            fields.push((identifier(name)?, ty));
            preceding.insert(name);
        }
        out.push_str(&lean::source_record("Input", &fields)?);
        let types = interface
            .outputs
            .iter()
            .map(|ty| self.types.source_type(ty))
            .collect::<Result<Vec<_>>>()?;
        writeln!(out, "abbrev Output := {}", product_type(&types, false))?;
        out.push_str("abbrev Assertions := XlsBlock.Assertions\n\n");
        out.push_str(&lean::structure_header("Evaluation"));
        out.push_str(
            r#"  next : State
  output : Output
  assertions : Assertions
  deriving L.Repr

"#,
        );

        self.write_representation(&mut out)?;
        let decoded = "decodeEvaluation (_root_.XlsBlock.eval (encodeState q) (encodeInput x))";
        let forwarded = self.forwarded_evaluation()?;
        if forwarded.is_some() {
            out.push_str(forwarding::LEAN_SUPPORT);
        }
        writeln!(out, "def eval (q : State) (x : Input) : Evaluation :=")?;
        if let Some(fields) = &forwarded {
            writeln!(out, "  let decoded := {decoded}\n  {fields}\n")?;
        } else {
            writeln!(out, "  {decoded}\n")?;
        }
        let evaluation_proof = if forwarded.is_some() {
            "by simp only [eval, preserveForward_eq]"
        } else {
            "rfl"
        };
        writeln!(
            out,
            "theorem eval_eq_decoded (q : State) (x : Input) :\n    eval q x = {decoded} := {evaluation_proof}\n"
        )?;
        out.push_str("def step (q : State) (x : Input) : State := (eval q x).next\ndef observe (q : State) (x : Input) : Output := (eval q x).output\ndef assertions (q : State) (x : Input) : Assertions := (eval q x).assertions\n\n");
        let assertions = block
            .graph
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| matches!(node.payload, NodePayload::Assert { .. }))
            .map(|(index, _)| identifier(&ir::node_textual_id(&block.graph, NodeRef { index })))
            .collect::<Result<Vec<_>>>()?;
        let holds = assertions
            .iter()
            .rev()
            .fold("L.True".to_owned(), |tail, name| {
                format!("L.And (checks.{name} = true) ({tail})")
            });
        writeln!(
            out,
            "def assertionsHold (q : State) (x : Input) : Prop :=\n  let checks := assertions q x\n  {holds}\n"
        )?;
        writeln!(out, "def reset (q : State) (x : Input) : Evaluation :=")?;
        if let Some(reset) = &block.graph.reset {
            writeln!(
                out,
                "  eval q {{ x with {} := {} }}",
                lean::storage_field(&identifier(block.graph.port_name(reset.port))?),
                !reset.active_low
            )?;
        } else {
            out.push_str("  eval q x\n");
        }
        out.push_str("\nend XlsReadable\n");
        writeln!(
            out,
            "\nabbrev {} := _root_.XlsReadable.eval",
            self.callables.block.trim_start_matches("_root_.")
        )?;
        out.push_str(&self.callables.block_alias);
        Ok(out)
    }

    /// These conversions run at the public evaluation boundary. Proofs of
    /// their inverse laws live in ReadableRepresentation.
    fn write_representation(&self, out: &mut String) -> Result<()> {
        let encoded = self
            .block
            .graph
            .registers
            .iter()
            .enumerate()
            .map(|(index, r)| {
                Ok((
                    identifier(&r.name)?,
                    self.types.convert(
                        self.register_type(&r.name)?.as_ref(),
                        &format!("q.{}", self.register_fields[index]),
                        true,
                    )?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let decoded = self
            .block
            .graph
            .registers
            .iter()
            .enumerate()
            .map(|(index, r)| {
                Ok((
                    self.register_fields[index].clone(),
                    self.types.convert(
                        self.register_type(&r.name)?.as_ref(),
                        &format!("q.{}", identifier(&r.name)?),
                        false,
                    )?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        writeln!(
            out,
            "def encodeState (q : State) : XlsBlock.State :=\n  {}\n",
            lean::source_record_value(&encoded)
        )?;
        writeln!(
            out,
            "def decodeState (q : XlsBlock.State) : State :=\n  {}\n",
            lean::source_record_value(&decoded)
        )?;
        let interface = self.interface;
        for encode in [true, false] {
            let (operation, from, to) = if encode {
                ("encode", "", "XlsBlock.")
            } else {
                ("decode", "XlsBlock.", "")
            };
            let inputs = self
                .block
                .graph
                .input_ports()
                .map(|port| {
                    let name = self.block.graph.port_name(port);
                    let ty = &interface.inputs[name];
                    let field = identifier(name)?;
                    Ok((
                        field.clone(),
                        self.types
                            .convert(Some(ty), &format!("x.{field}"), encode)?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            writeln!(
                out,
                "def {operation}Input (x : {from}Input) : {to}Input :=\n  {}\n",
                lean::source_record_value(&inputs)
            )?;
            let outputs = interface
                .outputs
                .iter()
                .zip(self.block.graph.output_ports())
                .enumerate()
                .map(|(index, (ty, port))| {
                    let field = identifier(self.block.graph.port_name(port))?;
                    let source = if encode {
                        product_element("x", index, interface.outputs.len(), false)
                    } else {
                        format!("x.{field}")
                    };
                    Ok((field, self.types.convert(Some(ty), &source, encode)?))
                })
                .collect::<Result<Vec<_>>>()?;
            let expression = if encode {
                lean::source_record_value(&outputs)
            } else {
                product_value(
                    &outputs.into_iter().map(|(_, v)| v).collect::<Vec<_>>(),
                    false,
                )
            };
            writeln!(
                out,
                "def {operation}Output (x : {from}Output) : {to}Output :=\n  {expression}\n"
            )?;
        }
        out.push_str(
            r#"def encodeAssertions (x : Assertions) : XlsBlock.Assertions := x
def decodeAssertions (x : XlsBlock.Assertions) : Assertions := x

def encodeEvaluation (e : Evaluation) : XlsBlock.Evaluation :=
  ⟨encodeState e.next, encodeOutput e.output, encodeAssertions e.assertions⟩
def decodeEvaluation (e : XlsBlock.Evaluation) : Evaluation :=
  ⟨decodeState e.next, decodeOutput e.output, decodeAssertions e.assertions⟩

"#,
        );
        Ok(())
    }
}

fn representation_laws() -> String {
    r#"import ReadableGenerated

namespace XlsReadable

attribute [local simp] L.Function.comp_def

@[simp] theorem decode_encode_state (q : State) : decodeState (encodeState q) = q := by
  cases q
  simp [decodeState, encodeState]
@[simp] theorem encode_decode_state (q : XlsBlock.State) : encodeState (decodeState q) = q := by
  cases q
  simp [decodeState, encodeState]
@[simp] theorem decode_encode_input (x : Input) : decodeInput (encodeInput x) = x := by
  cases x
  simp [decodeInput, encodeInput]
@[simp] theorem encode_decode_input (x : XlsBlock.Input) : encodeInput (decodeInput x) = x := by
  cases x
  simp [decodeInput, encodeInput]
@[simp] theorem decode_encode_output (x : Output) : decodeOutput (encodeOutput x) = x := by
  simp [decodeOutput, encodeOutput]
@[simp] theorem encode_decode_output (x : XlsBlock.Output) : encodeOutput (decodeOutput x) = x := by
  cases x
  simp [decodeOutput, encodeOutput]
@[simp] theorem decode_encode_evaluation (e : Evaluation) : decodeEvaluation (encodeEvaluation e) = e := by
  cases e
  simp [decodeEvaluation, encodeEvaluation, decodeAssertions, encodeAssertions]
@[simp] theorem encode_decode_evaluation (e : XlsBlock.Evaluation) : encodeEvaluation (decodeEvaluation e) = e := by
  cases e
  simp [decodeEvaluation, encodeEvaluation, decodeAssertions, encodeAssertions]

end XlsReadable
"#.to_owned()
}

/// Step, reset, and trace proof source derived from the generated evaluation
/// theorem.
const CORRESPONDENCE: &str = r#"import ReadableRepresentation

namespace XlsReadable

theorem encoded_eval (q : State) (x : Input) :
    encodeEvaluation (eval q x) = XlsBlock.eval (encodeState q) (encodeInput x) := by
  simp only [eval_eq_decoded, encode_decode_evaluation]

theorem decoded_eval (q : XlsBlock.State) (x : XlsBlock.Input) :
    decodeEvaluation (XlsBlock.eval q x) = eval (decodeState q) (decodeInput x) := by
  have h := L.congrArg decodeEvaluation (encoded_eval (decodeState q) (decodeInput x))
  simpa using L.Eq.symm h

theorem encoded_step (q : State) (x : Input) :
    encodeState (step q x) = XlsBlock.step (encodeState q) (encodeInput x) := by
  have h := L.congrArg XlsBlock.Evaluation.next (encoded_eval q x)
  exact h
theorem decoded_step (q : XlsBlock.State) (x : XlsBlock.Input) :
    decodeState (XlsBlock.step q x) = step (decodeState q) (decodeInput x) := by
  have h := L.congrArg Evaluation.next (decoded_eval q x)
  exact h
theorem encoded_observe (q : State) (x : Input) :
    encodeOutput (observe q x) = XlsBlock.observe (encodeState q) (encodeInput x) := by
  simpa only [encodeEvaluation, observe, XlsBlock.observe] using
    L.congrArg XlsBlock.Evaluation.output (encoded_eval q x)
theorem decoded_observe (q : XlsBlock.State) (x : XlsBlock.Input) :
    decodeOutput (XlsBlock.observe q x) = observe (decodeState q) (decodeInput x) := by
  simpa only [decodeEvaluation, observe, XlsBlock.observe] using
    L.congrArg Evaluation.output (decoded_eval q x)
theorem encoded_assertions (q : State) (x : Input) :
    encodeAssertions (assertions q x) = XlsBlock.assertions (encodeState q) (encodeInput x) := by
  have h := L.congrArg XlsBlock.Evaluation.assertions (encoded_eval q x)
  exact h
theorem decoded_assertions (q : XlsBlock.State) (x : XlsBlock.Input) :
    decodeAssertions (XlsBlock.assertions q x) = assertions (decodeState q) (decodeInput x) := by
  have h := L.congrArg Evaluation.assertions (decoded_eval q x)
  exact h
theorem encoded_assertionsHold (q : State) (x : Input) :
    assertionsHold q x ↔ XlsBlock.assertionsHold (encodeState q) (encodeInput x) := by
  unfold assertionsHold XlsBlock.assertionsHold
  have h := encoded_assertions q x
  change assertions q x = XlsBlock.assertions (encodeState q) (encodeInput x) at h
  rw [h]

theorem encoded_reset (q : State) (x : Input) :
    encodeEvaluation (reset q x) = XlsBlock.reset (encodeState q) (encodeInput x) := by
  unfold reset XlsBlock.reset
  exact encoded_eval q _
theorem decoded_reset (q : XlsBlock.State) (x : XlsBlock.Input) :
    decodeEvaluation (XlsBlock.reset q x) = reset (decodeState q) (decodeInput x) := by
  have h := L.congrArg decodeEvaluation (encoded_reset (decodeState q) (decodeInput x))
  simpa using L.Eq.symm h

def trace (initial : State) (input : L.Nat → Input) : L.Nat → State
  | 0 => initial
  | t + 1 => step (trace initial input t) (input t)
def rawTrace (initial : XlsBlock.State) (input : L.Nat → XlsBlock.Input) : L.Nat → XlsBlock.State
  | 0 => initial
  | t + 1 => XlsBlock.step (rawTrace initial input t) (input t)

/-- The initial physical state is arbitrary, including every undeclared enum encoding. -/
theorem encoded_trace (initial : State) (input : L.Nat → Input) (t : L.Nat) :
    encodeState (trace initial input t) =
      rawTrace (encodeState initial) (fun n => encodeInput (input n)) t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    exact L.Eq.trans (encoded_step _ _) (L.congrArg (fun q => XlsBlock.step q (encodeInput (input t))) ih)
theorem decoded_trace (initial : XlsBlock.State) (input : L.Nat → XlsBlock.Input) (t : L.Nat) :
    decodeState (rawTrace initial input t) =
      trace (decodeState initial) (fun n => decodeInput (input n)) t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    exact L.Eq.trans (decoded_step _ _) (L.congrArg (fun q => step q (decodeInput (input t))) ih)
theorem trace_output (initial : State) (input : L.Nat → Input) (t : L.Nat) :
    encodeOutput (observe (trace initial input t) (input t)) =
      XlsBlock.observe (rawTrace (encodeState initial) (fun n => encodeInput (input n)) t)
        (encodeInput (input t)) := by
  rw [encoded_observe, encoded_trace]
theorem trace_assertions (initial : State) (input : L.Nat → Input) (t : L.Nat) :
    encodeAssertions (assertions (trace initial input t) (input t)) =
      XlsBlock.assertions (rawTrace (encodeState initial) (fun n => encodeInput (input n)) t)
        (encodeInput (input t)) := by
  rw [encoded_assertions, encoded_trace]

theorem clock_relation_iff (q : L.Nat → State) (x : L.Nat → Input) :
    (∀ t, q (t + 1) = step (q t) (x t)) ↔
      (∀ t, encodeState (q (t + 1)) = XlsBlock.step (encodeState (q t)) (encodeInput (x t))) := by
  constructor
  · intro run t
    rw [run t, encoded_step]
  · intro run t
    have h := L.congrArg decodeState (run t)
    simpa [decoded_step] using h

end XlsReadable
"#;
