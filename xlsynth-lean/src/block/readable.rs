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
mod hierarchy;

use anyhow::Result;
use xlsynth_pir::ir::{self, NodePayload, NodeRef};

use crate::block::{
    BlockContext,
    raw::{self as lean, LeanBlockBundle, identifier},
    source_type_emission::{
        SourceTypeEmitter, names, product_element, product_type, product_value,
    },
    source_types::{SourceType, StatefulInterface, TypeDecl, resolve_aliases},
};
use callable_names::CallableNames;
use hierarchy::NamedModel;
pub(super) use hierarchy::emit_project;

const BLOCK_NAMESPACE: &str = "XlsBlock";

/// The checked declarations used by the public interfaces and their codecs.
struct Presentation<'a> {
    block: &'a BlockContext<'a>,
    types: SourceTypeEmitter<'a>,
    callables: CallableNames<'a>,
    interface: &'a StatefulInterface,
    model: Option<&'a NamedModel>,
}

fn bx_namespace(module: &str) -> String {
    if module.contains(':') {
        format!("file:{module}")
    } else {
        module.into()
    }
}

/// Emit source types before the clock equations that call the checked helpers.
/// Later modules expose the readable block interface and prove its relation to
/// physical execution.
pub(super) fn emit(
    block: &BlockContext<'_>,
    declarations: &[TypeDecl],
    interface: &StatefulInterface,
) -> Result<LeanBlockBundle> {
    let bx_namespace = bx_namespace(&interface.bx_module);
    let presentation = Presentation::new(block, declarations, interface, &bx_namespace, None)?;
    let mut generated = lean::emit_checked(block, BLOCK_NAMESPACE, &presentation)?;
    generated.push_str(&presentation.callables.helper_aliases);
    let mut types = String::from("import Std\n\n");
    presentation.types.write_types(&mut types, declarations)?;
    let mut executable = String::from("import Generated\n\n");
    presentation.write_executable(&mut executable)?;
    let mut bundle = LeanBlockBundle {
        files: vec![
            ("ReadableTypes.lean".into(), types),
            ("Generated.lean".into(), generated),
            ("ReadableGenerated.lean".into(), executable),
            (
                "ReadableRepresentation.lean".into(),
                format!(
                    "import ReadableGenerated\n\n{}",
                    representation("XlsReadable", BLOCK_NAMESPACE)
                ),
            ),
            (
                "ReadableCorrespondence.lean".into(),
                format!(
                    "import ReadableRepresentation\n\n{}",
                    correspondence("XlsReadable", BLOCK_NAMESPACE)
                ),
            ),
        ],
    };
    for (_, module) in &mut bundle.files {
        super::library_notation::add_to_module(module);
    }
    Ok(bundle)
}

impl<'a> Presentation<'a> {
    fn new(
        block: &'a BlockContext<'a>,
        declarations: &'a [TypeDecl],
        interface: &'a StatefulInterface,
        bx_namespace: &'a str,
        model: Option<&'a NamedModel>,
    ) -> Result<Self> {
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
        Ok(Self {
            block,
            types: SourceTypeEmitter {
                declarations,
                bx_namespace,
                project: model.is_some(),
            },
            interface,
            callables: CallableNames::new(block, declarations, interface, bx_namespace)?,
            model,
        })
    }

    fn write_executable(&self, out: &mut String) -> Result<()> {
        let block = self.block;
        let (raw, typed) = self.model.map_or((BLOCK_NAMESPACE, "XlsReadable"), |m| {
            (m.raw.as_str(), m.typed.as_str())
        });
        writeln!(out, "namespace {typed}\n")?;
        let mut fields = Vec::new();
        let mut preceding = BTreeSet::new();
        for register in &block.graph.registers {
            let field = &self.interface.registers[&register.name];
            let ty = self
                .types
                .source_type_with_shadowing(&field.source_type, &|name| preceding.contains(name))?;
            preceding.insert(field.name.as_str());
            fields.push((identifier(&field.name)?, ty));
        }
        if let Some(model) = self.model {
            fields.extend(model.children.iter().map(|child| {
                (
                    child.field.clone(),
                    format!("_root_.{}.State", child.module),
                )
            }));
        }
        out.push_str(&lean::source_record(typed, "State", &fields)?);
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
        out.push_str(&lean::source_record(typed, "Input", &fields)?);
        let types = interface
            .outputs
            .iter()
            .map(|ty| self.types.source_type(ty))
            .collect::<Result<Vec<_>>>()?;
        writeln!(out, "abbrev Output := {}", product_type(&types, false))?;
        writeln!(out, "abbrev Assertions := {raw}.Assertions\n")?;
        out.push_str(&lean::structure_header("Evaluation"));
        out.push_str(
            r#"  next : State
  output : Output
  assertions : Assertions
  deriving L.Repr

"#,
        );

        self.write_representation(out, raw)?;
        let decoded =
            format!("decodeEvaluation (_root_.{raw}.eval (encodeState q) (encodeInput x))");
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
        let holds = if self.model.is_some() {
            format!("{raw}.checksHold checks")
        } else {
            let assertions = block
                .graph
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, node)| matches!(node.payload, NodePayload::Assert { .. }))
                .map(|(index, _)| identifier(&ir::node_textual_id(&block.graph, NodeRef { index })))
                .collect::<Result<Vec<_>>>()?;
            assertions
                .iter()
                .rev()
                .fold("L.True".to_owned(), |tail, name| {
                    format!("L.And (checks.{name} = true) ({tail})")
                })
        };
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
        out.push('\n');
        super::runs::write_run(out);
        writeln!(out, "end {typed}")?;
        if self.model.is_some() {
            // The model namespace owns the specialization. A second global
            // source alias would collide when two specializations co-import.
            writeln!(out, "-- BX declaration {}", self.callables.block)?;
            return Ok(());
        }
        writeln!(
            out,
            "\nabbrev {} := _root_.{typed}.eval",
            self.callables.block.trim_start_matches("_root_.")
        )?;
        out.push_str(&self.callables.block_alias);
        Ok(())
    }

    /// These conversions run at the public evaluation boundary. Proofs of
    /// their inverse laws live in ReadableRepresentation.
    fn write_representation(&self, out: &mut String, raw: &str) -> Result<()> {
        let prefix = format!("{raw}.");
        let interface = self.interface;
        for encode in [true, false] {
            let (operation, from, to) = if encode {
                ("encode", "", prefix.as_str())
            } else {
                ("decode", prefix.as_str(), "")
            };
            let mut state = self
                .block
                .graph
                .registers
                .iter()
                .map(|register| {
                    let field = &interface.registers[&register.name];
                    let (from, to) = if encode {
                        (&field.name, &register.name)
                    } else {
                        (&register.name, &field.name)
                    };
                    Ok((
                        identifier(to)?,
                        self.types.convert(
                            Some(&field.source_type),
                            &format!("q.{}", identifier(from)?),
                            encode,
                        )?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            if let Some(model) = self.model {
                state.extend(model.children.iter().map(|child| {
                    let field = &child.field;
                    (
                        field.clone(),
                        format!("_root_.{}.{operation}State q.{field}", child.module),
                    )
                }));
            }
            writeln!(
                out,
                "def {operation}State (q : {from}State) : {to}State :=\n  {}\n",
                lean::source_record_value(&state)
            )?;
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
        write!(
            out,
            r#"def encodeAssertions (x : Assertions) : {raw}.Assertions := x
def decodeAssertions (x : {raw}.Assertions) : Assertions := x

def encodeEvaluation (e : Evaluation) : {raw}.Evaluation :=
  ⟨encodeState e.next, encodeOutput e.output, encodeAssertions e.assertions⟩
def decodeEvaluation (e : {raw}.Evaluation) : Evaluation :=
  ⟨decodeState e.next, decodeOutput e.output, decodeAssertions e.assertions⟩

"#,
        )?;
        Ok(())
    }
}

fn representation(typed: &str, raw: &str) -> String {
    format!(
        r#"namespace {typed}

attribute [local simp] L.Function.comp_def

@[simp] theorem decode_encode_state (q : State) : decodeState (encodeState q) = q := by
  cases q
  simp [decodeState, encodeState]
@[simp] theorem encode_decode_state (q : {raw}.State) : encodeState (decodeState q) = q := by
  cases q
  simp [decodeState, encodeState]
@[simp] theorem decode_encode_input (x : Input) : decodeInput (encodeInput x) = x := by
  cases x
  simp [decodeInput, encodeInput]
@[simp] theorem encode_decode_input (x : {raw}.Input) : encodeInput (decodeInput x) = x := by
  cases x
  simp [decodeInput, encodeInput]
@[simp] theorem decode_encode_output (x : Output) : decodeOutput (encodeOutput x) = x := by
  simp [decodeOutput, encodeOutput]
@[simp] theorem encode_decode_output (x : {raw}.Output) : encodeOutput (decodeOutput x) = x := by
  cases x
  simp [decodeOutput, encodeOutput]
@[simp] theorem decode_encode_evaluation (e : Evaluation) : decodeEvaluation (encodeEvaluation e) = e := by
  cases e
  simp [decodeEvaluation, encodeEvaluation, decodeAssertions, encodeAssertions]
@[simp] theorem encode_decode_evaluation (e : {raw}.Evaluation) : encodeEvaluation (decodeEvaluation e) = e := by
  cases e
  simp [decodeEvaluation, encodeEvaluation, decodeAssertions, encodeAssertions]

end {typed}
"#
    )
}

/// Step, reset, and trace proof source derived from the generated evaluation
/// theorem.
fn correspondence(typed: &str, raw: &str) -> String {
    format!(
        r#"namespace {typed}

theorem encoded_eval (q : State) (x : Input) :
    encodeEvaluation (eval q x) = {raw}.eval (encodeState q) (encodeInput x) := by
  simp only [eval_eq_decoded, encode_decode_evaluation]

theorem decoded_eval (q : {raw}.State) (x : {raw}.Input) :
    decodeEvaluation ({raw}.eval q x) = eval (decodeState q) (decodeInput x) := by
  have h := L.congrArg decodeEvaluation (encoded_eval (decodeState q) (decodeInput x))
  simpa using L.Eq.symm h

theorem encoded_step (q : State) (x : Input) :
    encodeState (step q x) = {raw}.step (encodeState q) (encodeInput x) := by
  have h := L.congrArg {raw}.Evaluation.next (encoded_eval q x)
  exact h
theorem decoded_step (q : {raw}.State) (x : {raw}.Input) :
    decodeState ({raw}.step q x) = step (decodeState q) (decodeInput x) := by
  have h := L.congrArg Evaluation.next (decoded_eval q x)
  exact h
theorem encoded_observe (q : State) (x : Input) :
    encodeOutput (observe q x) = {raw}.observe (encodeState q) (encodeInput x) := by
  simpa only [encodeEvaluation, observe, {raw}.observe] using
    L.congrArg {raw}.Evaluation.output (encoded_eval q x)
theorem decoded_observe (q : {raw}.State) (x : {raw}.Input) :
    decodeOutput ({raw}.observe q x) = observe (decodeState q) (decodeInput x) := by
  simpa only [decodeEvaluation, observe, {raw}.observe] using
    L.congrArg Evaluation.output (decoded_eval q x)
theorem encoded_assertions (q : State) (x : Input) :
    encodeAssertions (assertions q x) = {raw}.assertions (encodeState q) (encodeInput x) := by
  have h := L.congrArg {raw}.Evaluation.assertions (encoded_eval q x)
  exact h
theorem decoded_assertions (q : {raw}.State) (x : {raw}.Input) :
    decodeAssertions ({raw}.assertions q x) = assertions (decodeState q) (decodeInput x) := by
  have h := L.congrArg Evaluation.assertions (decoded_eval q x)
  exact h
theorem encoded_assertionsHold (q : State) (x : Input) :
    assertionsHold q x ↔ {raw}.assertionsHold (encodeState q) (encodeInput x) := by
  unfold assertionsHold {raw}.assertionsHold
  have h := encoded_assertions q x
  change assertions q x = {raw}.assertions (encodeState q) (encodeInput x) at h
  rw [h]

theorem encoded_reset (q : State) (x : Input) :
    encodeEvaluation (reset q x) = {raw}.reset (encodeState q) (encodeInput x) := by
  unfold reset {raw}.reset
  exact encoded_eval q _
theorem decoded_reset (q : {raw}.State) (x : {raw}.Input) :
    decodeEvaluation ({raw}.reset q x) = reset (decodeState q) (decodeInput x) := by
  have h := L.congrArg decodeEvaluation (encoded_reset (decodeState q) (decodeInput x))
  simpa using L.Eq.symm h

abbrev rawTrace (initial : {raw}.State) (input : L.Nat → {raw}.Input) : L.Nat → {raw}.State :=
  _root_.XlsynthLean.IR.run {raw}.step initial input

/-- The initial physical state is arbitrary, including every undeclared enum encoding. -/
theorem encoded_trace (initial : State) (input : L.Nat → Input) (t : L.Nat) :
    encodeState (trace initial input t) =
      rawTrace (encodeState initial) (fun n => encodeInput (input n)) t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    exact L.Eq.trans (encoded_step _ _) (L.congrArg (fun q => {raw}.step q (encodeInput (input t))) ih)
theorem decoded_trace (initial : {raw}.State) (input : L.Nat → {raw}.Input) (t : L.Nat) :
    decodeState (rawTrace initial input t) =
      trace (decodeState initial) (fun n => decodeInput (input n)) t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    exact L.Eq.trans (decoded_step _ _) (L.congrArg (fun q => step q (decodeInput (input t))) ih)
theorem trace_output (initial : State) (input : L.Nat → Input) (t : L.Nat) :
    encodeOutput (observe (trace initial input t) (input t)) =
      {raw}.observe (rawTrace (encodeState initial) (fun n => encodeInput (input n)) t)
        (encodeInput (input t)) := by
  rw [encoded_observe, encoded_trace]
theorem trace_assertions (initial : State) (input : L.Nat → Input) (t : L.Nat) :
    encodeAssertions (assertions (trace initial input t) (input t)) =
      {raw}.assertions (rawTrace (encodeState initial) (fun n => encodeInput (input n)) t)
        (encodeInput (input t)) := by
  rw [encoded_assertions, encoded_trace]
theorem decoded_trace_output (initial : {raw}.State) (input : L.Nat → {raw}.Input) (t : L.Nat) :
    decodeOutput ({raw}.observe (rawTrace initial input t) (input t)) =
      observe (trace (decodeState initial) (fun n => decodeInput (input n)) t)
        (decodeInput (input t)) := by
  rw [decoded_observe, decoded_trace]
theorem decoded_trace_assertions (initial : {raw}.State) (input : L.Nat → {raw}.Input) (t : L.Nat) :
    decodeAssertions ({raw}.assertions (rawTrace initial input t) (input t)) =
      assertions (trace (decodeState initial) (fun n => decodeInput (input n)) t)
        (decodeInput (input t)) := by
  rw [decoded_assertions, decoded_trace]

theorem clock_relation_iff (q : L.Nat → State) (x : L.Nat → Input) :
    (∀ t, q (t + 1) = step (q t) (x t)) ↔
      (∀ t, encodeState (q (t + 1)) = {raw}.step (encodeState (q t)) (encodeInput (x t))) := by
  constructor
  · intro run t
    rw [run t, encoded_step]
  · intro run t
    have h := L.congrArg decodeState (run t)
    simpa [decoded_step] using h

end {typed}
"#
    )
}
