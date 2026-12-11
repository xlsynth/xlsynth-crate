// SPDX-License-Identifier: Apache-2.0

//! Checks whether lowering preserves a PIR function for every legal input.
//! The PIR prover and the CLIF executor share symbolic inputs. A mismatch in
//! any returned field or a nonzero native status is a counterexample.

use std::collections::HashMap;
use std::io;

use cranelift_codegen::ir::Function;
use xlsynth_pir::ir::{self, NodePayload, Type};
use xlsynth_pir::ir_utils::is_observable_effect_root;
use xlsynth_pir_compiler::lower_to_clif;
use xlsynth_prover::prover::translate::{get_fn_inputs, ir_to_smt};
use xlsynth_prover::prover::types::{ProverFn, UfRegistry};
use xlsynth_prover::solver::easy_smt::{EasySmtConfig, EasySmtSolver};
use xlsynth_prover::solver::{BitVec, Response, Solver};

mod abi;
mod clif_to_smt;
mod isle_to_smt;

#[cfg(test)]
mod tests;

type Smt = EasySmtSolver;
type Bv = BitVec<<Smt as Solver>::Term>;

/// Every outcome other than a complete proof.
#[derive(Debug)]
pub enum Finding {
    Unsupported(String),
    Unknown(String),
    Failure(String),
}

use Finding::{Failure, Unknown, Unsupported};

impl From<io::Error> for Finding {
    fn from(error: io::Error) -> Self {
        Failure(format!("solver error: {error}"))
    }
}

/// Proves equality for every assignment to the parameters of a supported
/// function.
pub fn prove(f: &ir::Fn) -> Result<(), Finding> {
    let clif = lower_to_clif(f).map_err(|e| {
        let message = format!("{e}\n{f}");
        if e.is_unsupported() {
            Unsupported(message)
        } else {
            Failure(message)
        }
    })?;
    check(f, &clif)
}

/// Also accepts typed CLIF mutants so tests exercise the same proof path.
fn check(f: &ir::Fn, clif: &Function) -> Result<(), Finding> {
    compare(f, clif).map_err(|mut finding| {
        let (Unsupported(msg) | Unknown(msg) | Failure(msg)) = &mut finding;
        msg.push_str(&format!("\nPIR:\n{f}\nCLIF:\n{}", clif.display()));
        finding
    })
}

/// The whole source graph must be pure. The prover walks even dead nodes.
fn check_source(f: &ir::Fn) -> Result<(), Finding> {
    for (index, n) in f.nodes.iter().enumerate() {
        // Nil slots hold no computation. The ABI model checks the result shape.
        if matches!(n.payload, NodePayload::Nil)
            || (matches!(n.payload, NodePayload::Tuple(_))
                && Some(ir::NodeRef { index }) == f.ret_node_ref)
        {
            continue;
        }
        let name = n.payload.get_operator();
        if !matches!(n.ty, Type::Bits(1..=64))
            || n.payload.is_extension_op()
            || is_observable_effect_root(&n.payload)
        {
            return Err(Unsupported(format!(
                "PIR node {}: {name} of type {}",
                n.text_id, n.ty
            )));
        }
    }
    Ok(())
}

/// Compares the final status and every scalar carrier, including its high bits.
fn compare(f: &ir::Fn, clif: &Function) -> Result<(), Finding> {
    check_source(f)?;
    let mut config = EasySmtConfig::z3();
    config.solver_args.push("-t:10000".into());
    // The domain check puts Z3 in incremental mode. Let it fall back to
    // single-query simplification for the bit-vector mismatch.
    config
        .solver_args
        .push("combined_solver.solver2_timeout=1".into());
    let mut s = EasySmtSolver::new(&config)?;
    let params = get_fn_inputs(&mut s, ProverFn::new(f, None), None)?;
    let registry = UfRegistry {
        ufs: HashMap::new(),
    };
    let source = ir_to_smt(&mut s, &params, &HashMap::new(), &registry);
    if !source.assertions.is_empty() {
        return Err(Unsupported("PIR assertions".into()));
    }

    let args: Vec<_> = source.inputs.iter().map(|p| p.bitvec.clone()).collect();
    let mut memory = abi::Memory::new(&mut s, &args, &f.ret_ty)?;
    let status = clif_to_smt::execute(&mut s, clif, &mut memory)?;
    let observations = memory.observations(&mut s, &source.output.bitvec);
    let success = s.zero(32);
    let mut mismatch = s.ne(&status, &success);
    for (expected, actual) in &observations {
        let differs = s.ne(actual, expected);
        mismatch = s.or(&mismatch, &differs);
    }

    // No path constraints or input restrictions. Explicitly reject vacuity.
    match s.check()? {
        Response::Sat => (),
        Response::Unsat => return Err(Failure("empty input domain".into())),
        Response::Unknown => return Err(Unknown("input domain check inconclusive".into())),
    }
    s.assert(&mismatch)?;
    match s.check()? {
        Response::Unsat => Ok(()),
        Response::Unknown => Err(Unknown("equivalence check inconclusive".into())),
        Response::Sat => {
            let mut model = |b: &Bv| s.get_value(b, &Type::Bits(b.get_width()));
            let mut msg = String::from("counterexample");
            for (param, input) in f.param_nodes().zip(&source.inputs) {
                msg.push_str(&format!(
                    "\n{} = {}",
                    param.param_name(),
                    model(&input.bitvec)?
                ));
            }
            msg.push_str(&format!(
                "\noutput_before = {}\nstatus = {}",
                model(&memory.initial)?,
                model(&status)?
            ));
            for (i, (expected, actual)) in observations.iter().enumerate() {
                msg.push_str(&format!(
                    "\nfield[{i}] expected {}, actual {}",
                    model(expected)?,
                    model(actual)?
                ));
            }
            Err(Failure(msg))
        }
    }
}
