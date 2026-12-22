// SPDX-License-Identifier: Apache-2.0

//! Checks whether lowering preserves a PIR function for every legal input.
//! The PIR prover and the CLIF executor share symbolic inputs. A mismatch in
//! any returned field or a nonzero native status is a counterexample.

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::ops::Range;

use cranelift_codegen::ir::Function;
use xlsynth_pir::ir::{self, NodePayload, Type};
use xlsynth_pir::ir_utils::is_observable_effect_root;
use xlsynth_pir_compiler::{lower_package_to_clif, lower_to_clif};
use xlsynth_prover::prover::translate::{get_fn_inputs, ir_to_smt};
use xlsynth_prover::prover::types::{ProverFn, UfRegistry};
use xlsynth_prover::solver::bitwuzla::{Bitwuzla, BitwuzlaOptions};
use xlsynth_prover::solver::{BitVec, Response, Solver};

mod abi;
mod batch_proof;
mod clif_to_smt;
mod isle_to_smt;
mod map_caller;

#[cfg(test)]
mod tests;

type Smt = Bitwuzla;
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
    check(
        f,
        clif.entry_function(),
        0..clif.scratch_bytes,
        &clif.literal_data,
    )
}

/// Also accepts typed CLIF mutants so tests exercise the same proof path.
fn check(
    f: &ir::Fn,
    clif: &Function,
    scratch: Range<usize>,
    literals: &BTreeMap<u32, Box<[u8]>>,
) -> Result<(), Finding> {
    compare(f, clif, scratch, literals).map_err(|mut finding| {
        let (Unsupported(msg) | Unknown(msg) | Failure(msg)) = &mut finding;
        msg.push_str(&format!("\nPIR:\n{f}\nCLIF:\n{}", clif.display()));
        finding
    })
}

/// Implementation reached from the verified map caller.
#[derive(Debug, PartialEq, Eq)]
pub enum MapLowering {
    Scalar,
    Batched,
}

/// Which implementations a map proof may accept.
pub(crate) enum MapRequirement {
    Any,
    BatchedIfAvailable,
    Batched,
}

/// Proves a directly returned map by composition. Check the entire caller
/// and prove the referenced CLIF body for arbitrary values of each element.
pub fn prove_map(package: &ir::Package) -> Result<MapLowering, Finding> {
    prove_map_with_requirement(package, MapRequirement::Any)
}

/// Enforces the requested lowering on the verified caller before proving its
/// body.
pub(crate) fn prove_map_with_requirement(
    package: &ir::Package,
    requirement: MapRequirement,
) -> Result<MapLowering, Finding> {
    let code = lower_package_to_clif(package).map_err(|e| Failure(e.to_string()))?;
    let top = package
        .get_top_fn()
        .ok_or_else(|| Unsupported("missing top".into()))?;
    let Some(result) = top.ret_node_ref else {
        return Err(Unsupported("missing map result".into()));
    };
    let NodePayload::Map { array, to_apply } = &top.get_node(result).payload else {
        return Err(Unsupported("expected a returned map".into()));
    };
    // A single parameter and returned map, plus the layout's Nil slot.
    if top.params != [*array] || top.nodes.len() != 3 || top.ffi_proto().is_some() {
        return Err(Unsupported(
            "expected a direct map of the only parameter".into(),
        ));
    }
    let f = package
        .get_fn(to_apply)
        .ok_or_else(|| Failure("missing map body".into()))?;
    let Type::Array(input) = top.get_node_ty(*array) else {
        return Err(Failure("expected an array".into()));
    };
    let (Type::Bits(src @ 1..), Type::Bits(dst @ 1..)) = (input.element_type.as_ref(), &f.ret_ty)
    else {
        return Err(Unsupported("expected bitvector elements".into()));
    };
    if f.params.len() != 1
        || f.get_node_ty(f.params[0]) != input.element_type.as_ref()
        || top.ret_ty != Type::new_array(f.ret_ty.clone(), input.element_count)
        || f.ffi_proto().is_some()
    {
        return Err(Unsupported("incompatible map signature".into()));
    }
    match map_caller::check(&code, input.element_count, *src, *dst)? {
        map_caller::Target::Scalar(id, scratch) => {
            let require_batch = match requirement {
                MapRequirement::Any => false,
                MapRequirement::BatchedIfAvailable => {
                    code.batch_run.is_some()
                        && cfg!(any(target_arch = "x86_64", target_arch = "aarch64"))
                }
                MapRequirement::Batched => true,
            };
            if require_batch {
                return Err(Failure(
                    "expected a batched map, found a scalar caller".into(),
                ));
            }
            check(f, &code.functions[&id], scratch, &code.literal_data)?;
            Ok(MapLowering::Scalar)
        }
        map_caller::Target::Batch(id) => {
            batch_proof::check(f, &code.functions[&id])?;
            Ok(MapLowering::Batched)
        }
    }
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
        if !matches!(n.ty, Type::Bits(1..))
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

/// Isolates each program and bounds solver resource use.
fn solver() -> Result<Smt, Finding> {
    let mut options = BitwuzlaOptions::new();
    options.set_time_limit_per(10_000).set_memory_limit(512);
    Ok(Bitwuzla::new(&options)?)
}

/// Encodes a pure PIR function with free symbolic arguments.
fn encode(s: &mut Smt, f: &ir::Fn) -> Result<(Vec<Bv>, Bv), Finding> {
    check_source(f)?;
    let params = get_fn_inputs(s, ProverFn::new(f, None), None)?;
    let registry = UfRegistry {
        ufs: HashMap::new(),
    };
    let source = ir_to_smt(s, &params, &HashMap::new(), &registry);
    if !source.assertions.is_empty() {
        return Err(Unsupported("PIR assertions".into()));
    }

    Ok((
        source.inputs.iter().map(|p| p.bitvec.clone()).collect(),
        source.output.bitvec.clone(),
    ))
}

/// Compares the final status and every scalar carrier, including its high bits.
fn compare(
    f: &ir::Fn,
    clif: &Function,
    scratch: Range<usize>,
    literals: &BTreeMap<u32, Box<[u8]>>,
) -> Result<(), Finding> {
    let mut s = solver()?;
    let (args, result) = encode(&mut s, f)?;
    let mut memory = abi::Memory::new(&mut s, &args, &f.ret_ty)?
        .with_scratch(scratch)?
        .with_literals(&mut s, literals);
    let status = clif_to_smt::execute(&mut s, clif, &mut memory)?;
    let observations = memory.observations(&mut s, &result);
    let success = s.zero(32);
    let mut differs = s.ne(&status, &success);
    for (expected, actual) in &observations {
        let unequal = s.ne(actual, expected);
        differs = s.or(&differs, &unequal);
    }

    if !mismatch(&mut s, &differs)? {
        return Ok(());
    }
    let mut model = |b: &Bv| s.get_value(b, &Type::Bits(b.get_width()));
    let mut msg = String::from("counterexample");
    for (param, input) in f.param_nodes().zip(&args) {
        msg.push_str(&format!("\n{} = {}", param.param_name(), model(input)?));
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

/// Only an unsatisfiable mismatch over a nonempty domain proves equivalence.
fn mismatch(s: &mut Smt, differs: &Bv) -> Result<bool, Finding> {
    // No path constraints or input restrictions. Explicitly reject vacuity.
    match s.check()? {
        Response::Sat => (),
        Response::Unsat => return Err(Failure("empty input domain".into())),
        Response::Unknown => return Err(Unknown("input domain check inconclusive".into())),
    }
    s.assert(differs)?;
    match s.check()? {
        Response::Unsat => Ok(false),
        Response::Unknown => Err(Unknown("equivalence check inconclusive".into())),
        Response::Sat => Ok(true),
    }
}
