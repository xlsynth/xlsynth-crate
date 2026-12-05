// SPDX-License-Identifier: Apache-2.0

//! Export pure XLS IR functions, combinational gate graphs and stateful blocks
//! to executable Lean.
//!
//! The word-level exporter preserves the XLS function signature and is checked
//! against the PIR evaluator. Word-level proof targets compare the exported
//! functions over their full signatures. Intermediate values are local
//! bindings in each function body. Gate proofs use an evaluator proved
//! equivalent to Lean's stock AIG semantics.
//!
//! [`block`] emits transition equations from block IR. For BX source it also
//! emits equations with BX field names and types, and Lean proof source
//! relating the two models. Callers check those proofs by compiling the emitted
//! modules.

pub mod block;

mod error;
mod evaluate;
mod gate_fn;
mod ir_fn;
mod ir_proof;
mod local_expr;
mod process;
mod proof;
mod support;

pub use error::{InterfaceDirection, LeanError};
pub use evaluate::{BlockCycleResult, LeanEvaluator, LeanFunctionInputs};
pub use gate_fn::{
    CircuitInterface, CircuitPort, LeanCircuitBundle, LeanExportOptions, LeanModuleName,
    WrittenLeanCircuit, export_gate_fn,
};
pub use ir_fn::{LeanFunction, export_ir_function};
pub use ir_proof::{LeanIrFunctionEquivalenceTarget, prepare_ir_function_equivalence_target};
pub use proof::{
    LeanEquivalenceTarget, LeanIrAxiomPolicy, LeanIrProofSources, LeanProofFailure,
    LeanProofOutput, LeanProofSources, LeanTheoremName, check_equivalence_proof,
    prepare_equivalence_target, run_equivalence_proof, run_ir_function_equivalence_proof,
    run_ir_function_equivalence_proof_with_policy,
};
pub use support::write_lean_support;

/// Lean release used to validate the companion library.
pub const TESTED_LEAN_VERSION: &str = "4.34.1";

/// Optional Lean source for `xls_kernel_rfl`. Stage it as
/// `XlsynthTactics/KernelRfl.lean` under the proof root and list it in
/// [`LeanIrProofSources::modules`] when importing `XlsynthTactics.KernelRfl`.
pub const XLS_KERNEL_RFL_SOURCE: &str = include_str!("../lean/XlsynthTactics/KernelRfl.lean");
