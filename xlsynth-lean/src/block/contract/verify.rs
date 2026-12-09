// SPDX-License-Identifier: Apache-2.0

//! Check a post-reset trace property of a child package before any parent
//! needs to exist. Only the verified signature crosses into caller builds.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use xlsynth_bx::{ResetBehavior, lower_module};
use xlsynth_pir::ir::{self, NodePayload};

use super::{ExternContract, ResolvedContract};
use crate::{
    LeanProofOutput,
    block::{BlockContext, raw, select_block},
    proof::{BlockProofModules, check_block_proof},
};

/// Inputs to a fresh proof. The contract owner selects the specification.
/// The implementation supplies only the proof and its helper modules.
pub struct BlockProof<'a> {
    pub lean: &'a Path,
    pub spec_dir: &'a Path,
    pub proof_dir: &'a Path,
    /// Empty or new directory for the exact Lean sources and objects.
    pub work_dir: &'a Path,
}

/// The checked interface for use by bx2ir and the proof diagnostics.
pub struct VerifiedImplementation {
    pub contract: ResolvedContract,
    pub proof: LeanProofOutput,
}

/// Match pins by physical name even if a candidate permutes equal-width ports.
/// Only the reset role is special. Its physical name belongs to the child.
fn binding(block: &ir::Block) -> Result<String> {
    let reset = block
        .reset
        .as_ref()
        .context("candidate block has no reset")?;
    ensure!(
        !reset.active_low && !reset.asynchronous,
        "expected synchronous active-high reset"
    );
    let copy = |port| -> Result<(String, String)> {
        let name = raw::identifier(block.port_name(port))?;
        let value = if port == reset.port {
            "reset".to_owned()
        } else {
            format!("pins.{name}")
        };
        Ok((raw::storage_field(&name), value))
    };
    let inputs = block.input_ports().map(copy).collect::<Result<Vec<_>>>()?;
    let outputs = block.output_ports().map(copy).collect::<Result<Vec<_>>>()?;
    let input = raw::record_value(&inputs);
    let output = raw::record_value(&outputs);
    let trace = |interface: &str| {
        format!(
            r#"def stateAt (s : XlsBlock.State) (xs : Nat → {interface}.Input) : Nat → XlsBlock.State
  | 0 => s
  | t + 1 => (XlsBlock.eval (stateAt s xs t) (input 0 (xs t))).next

-- Observe the first cycle after the reset edge. Ignore the reset-cycle outputs.
def run (q : XlsBlock.State) (resetData : {interface}.Input)
    (xs : Nat → {interface}.Input) (t : Nat) : {interface}.Output :=
  let s := (XlsBlock.eval q (input 1 resetData)).next
  output (XlsBlock.eval (stateAt s xs t) (input 0 (xs t))).output
"#
        )
    };
    let raw_trace = trace("Interface.Raw");
    let typed_trace = trace("Interface");
    Ok(format!(
        r#"import Interface
import HW

namespace Binding

namespace Raw

def input (reset : BitVec 1) (pins : Interface.Raw.Input) : XlsBlock.Input :=
  {input}

def output (pins : XlsBlock.Output) : Interface.Raw.Output :=
  {output}

{raw_trace}
end Raw

def input (reset : BitVec 1) (pins : Interface.Input) : XlsBlock.Input :=
  Raw.input reset (Interface.encodeInput pins)

def output (pins : XlsBlock.Output) : Interface.Output :=
  Interface.decodeOutput (Raw.output pins)

{typed_trace}
theorem input_decode (reset : BitVec 1) (pins : Interface.Raw.Input) :
    input reset (Interface.decodeInput pins) = Raw.input reset pins := by
  simp only [input, Interface.encode_decodeInput]

theorem encode_output (pins : XlsBlock.Output) :
    Interface.encodeOutput (output pins) = Raw.output pins := by
  simp only [output, Interface.encode_decodeOutput]

theorem stateAt_decode (s : XlsBlock.State) (xs : Nat → Interface.Raw.Input) (t : Nat) :
    stateAt s (fun i => Interface.decodeInput (xs i)) t = Raw.stateAt s xs t := by
  induction t with
  | zero => rfl
  | succ t ih => simp only [stateAt, Raw.stateAt, ih, input_decode]

theorem run_onRaw (q : XlsBlock.State) (resetData : Interface.Raw.Input)
    (xs : Nat → Interface.Raw.Input) (t : Nat) :
    Interface.onRaw (run q (Interface.decodeInput resetData)) xs t =
      Raw.run q resetData xs t := by
  simp only [Interface.onRaw, run, Raw.run, encode_output, input_decode, stateAt_decode]

end Binding
"#
    ))
}

// The existing kernel replay checker looks for Target.Equivalent. Here its
// proposition is satisfaction of a contract, which can allow many behaviors.
const TARGET: &str = r#"import Spec
import Binding

def Target.Satisfies : Prop :=
  ∀ (q : XlsBlock.State) (resetData : Interface.Input),
    Spec.Holds (Binding.run q resetData)

-- The shared kernel replay checker uses this name for its required proposition.
abbrev Target.Equivalent := Target.Satisfies
"#;

impl ExternContract<'_> {
    /// Verify packed input/output behavior, including reachable helpers in
    /// the supplied package. Parent wiring and the assumptions in Spec.Holds
    /// are outside this proof. Run only trusted Lean sources. Elaboration and
    /// native replay can execute code.
    pub fn verify_ir(
        &self,
        implementation: ir::Package,
        proof: BlockProof<'_>,
    ) -> Result<VerifiedImplementation> {
        let interface = self.emit_interface()?;
        let contract = ResolvedContract::new(self.module, self.root, self.decl)?;
        // Reuse BX's checks of named physical ports and clock/reset roles.
        // The contract can consist solely of types and an extern declaration.
        // Extract from the supplied package, independent of any BX caller.
        let implementation = lower_module(
            self.module,
            implementation,
            ResetBehavior {
                active_low: false,
                asynchronous: false,
            },
        )
        .map_err(anyhow::Error::msg)?;
        let child = select_block(&implementation, Some(&self.decl.name))?;
        let context = BlockContext::new(&implementation, child)?;
        // A data-stream property alone cannot discharge assertion failures or
        // justify the optimizer's in-bounds promises, even inside helpers.
        for node in context
            .graph
            .nodes
            .iter()
            .chain(context.helpers.iter().flat_map(|f| &f.nodes))
        {
            match node.payload {
                NodePayload::Assert { .. } => bail!("block proofs do not yet cover assertions"),
                NodePayload::ArrayIndex {
                    assumed_in_bounds: true,
                    ..
                }
                | NodePayload::ArrayUpdate {
                    assumed_in_bounds: true,
                    ..
                } => bail!("block proofs do not yet cover assumed_in_bounds"),
                // Other operations follow the same checks as raw Lean emission.
                _ => {}
            }
        }
        let hw = raw::emit_raw(&context)?;
        let binding = binding(child)?;
        let proof = check_block_proof(
            proof.lean,
            proof.work_dir,
            proof.spec_dir,
            proof.proof_dir,
            BlockProofModules {
                interface: &interface,
                hw: &hw,
                binding: &binding,
                target: TARGET,
            },
        )?;
        Ok(VerifiedImplementation { contract, proof })
    }
}
