// SPDX-License-Identifier: Apache-2.0

//! Check a trace property of the implementation a BX caller actually
//! instantiates.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use xlsynth_bx::{CheckedModule, ResetBehavior, check::output_ports, lower_module};
use xlsynth_pir::{
    ir::{self, InstantiationKind, NodePayload},
    ir_parser::Parser,
};

use super::{BlockContext, library_notation, raw, select_block};
use crate::{
    LeanProofOutput,
    proof::{BlockProofModules, check_block_proof},
};

/// The only supported clock and reset convention. BX checks the reset
/// behavior at link time. The generated `Binding.run` defines the trace.
pub const SYNC_HIGH_V1: &str = "sync_high_v1";

/// Inputs to a fresh proof. The contract owner selects the specification.
/// The implementation supplies only the proof and its helper modules.
pub struct BlockProof<'a> {
    pub lean: &'a Path,
    pub spec_dir: &'a Path,
    pub proof_dir: &'a Path,
    /// Empty or new directory for the exact Lean sources and objects.
    pub work_dir: &'a Path,
}

/// The serialization used for extraction, together with the proof diagnostics.
/// Consume this IR directly. Relinking is a new verification problem.
pub struct VerifiedLink {
    pub ir: String,
    pub proof: LeanProofOutput,
}

/// Emit the public data records from an extern declaration alone. Field order
/// follows BX, including the linker's rule for splitting the result into ports.
/// Clock, reset and implementation registers are outside the data records.
pub fn emit_extern_interface(module: &CheckedModule, name: &str) -> Result<String> {
    let mut matches = module.extern_blocks().iter().filter(|b| b.name == name);
    let decl = matches
        .next()
        .with_context(|| format!("no extern block '{name}'"))?;
    ensure!(matches.next().is_none(), "ambiguous extern block '{name}'");
    ensure!(
        decl.clock.is_some() && decl.reset.is_some(),
        "block proofs require a clock and synchronous active-high reset"
    );
    let outputs = output_ports(&decl.result, module.structs()).map_err(anyhow::Error::msg)?;
    let mut source = format!(
        "-- Public data pins in BX declaration order.\n\
         -- {SYNC_HIGH_V1}: observe after one synchronous high reset edge, then hold reset low.\n\n\
         namespace Interface\n\n",
    );
    for (record, params) in [("Input", &decl.params), ("Output", &outputs)] {
        let ports = module.port_types(params).map_err(anyhow::Error::msg)?;
        source.push_str(&raw::record_type(
            "Interface",
            record,
            ports.iter().map(|(name, ty)| (name.as_str(), ty)),
        )?);
    }
    source.push_str("end Interface\n");
    library_notation::add_to_module(&mut source);
    Ok(source)
}

/// Match pins by physical name even if a candidate permutes equal-width ports.
/// Only the reset role is special. Its physical name belongs to the child.
fn binding(block: &ir::Block) -> Result<String> {
    let reset = block.reset.as_ref().context("linked block has no reset")?;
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
    Ok(format!(
        r#"import Interface
import HW

namespace Binding

def input (reset : BitVec 1) (pins : Interface.Input) : XlsBlock.Input :=
  {input}

def output (pins : XlsBlock.Output) : Interface.Output :=
  {output}

def stateAt (s : XlsBlock.State) (xs : Nat → Interface.Input) : Nat → XlsBlock.State
  | 0 => s
  | t + 1 => (XlsBlock.eval (stateAt s xs t) (input 0 (xs t))).next

-- Observe the first cycle after the reset edge. Ignore the reset-cycle outputs.
def run (q : XlsBlock.State) (resetData : Interface.Input)
    (xs : Nat → Interface.Input) (t : Nat) : Interface.Output :=
  let s := (XlsBlock.eval q (input 1 resetData)).next
  output (XlsBlock.eval (stateAt s xs t) (input 0 (xs t))).output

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

/// Link the caller, then check the selected direct child's post-reset traces.
///
/// BX checks the extern data ports and reset policy. Extract the exact returned
/// serialization, including reachable callees. This establishes the leaf's
/// property only. The caller must meet any assumptions in `Spec.Holds`.
/// Run only trusted sources. Lean elaboration and native replay can execute
/// code.
pub fn verify_link(
    module: &CheckedModule,
    implementation: ir::Package,
    name: &str,
    proof: BlockProof<'_>,
) -> Result<VerifiedLink> {
    let interface = emit_extern_interface(module, name)?;
    let reset = ResetBehavior {
        asynchronous: false,
        active_low: false,
    };
    let linked = lower_module(module, implementation, reset).map_err(anyhow::Error::msg)?;
    let ir = linked.to_string();
    let package = Parser::new(&ir)
        .parse_and_validate_package()
        .context("checking linked IR")?;
    let caller = select_block(&package, None)?;
    ensure!(
        module.blocks().iter().any(|b| b.name == caller.name),
        "expected a BX caller as the linked top"
    );
    ensure!(
        caller
            .instantiations
            .iter()
            .any(|i| matches!(i.kind, InstantiationKind::Block) && i.block == name),
        "BX top '{}' must instantiate '{name}' directly",
        caller.name
    );
    let child = select_block(&package, Some(name))?;
    let context = BlockContext::new(&package, child)?;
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
    Ok(VerifiedLink { ir, proof })
}
