// SPDX-License-Identifier: Apache-2.0

//! Compile independent scalar functions from expression trees.
//!
//! Each function takes `f64` arguments and returns one `f64`. Functions
//! share a JIT module but cannot call each other or themselves.
//! Callers choose how to store and serialize the trees.
//!
//! ```
//! use xlsynth_pir_compiler::expr::{Expr::*, FunctionDef, FunctionLib, Op};
//!
//! let lib = FunctionLib::compile(&[FunctionDef {
//!     name: "squared_diff",
//!     parameters: &["x", "y"],
//!     bindings: vec![("delta", Call(Op::Sub, vec![Var("x"), Var("y")]))],
//!     result: Call(Op::Mul, vec![Var("delta"), Var("delta")]),
//! }])?;
//!
//! let squared_diff = lib.function("squared_diff").unwrap();
//! assert_eq!(squared_diff.eval(&[2.0, 5.0]), 9.0);
//! # Ok::<(), xlsynth_pir_compiler::CompilerError>(())
//! ```

use self::Op::*;
use crate::{CompilerError, JitCode, jit_builder};
use cranelift_codegen::ir::condcodes::FloatCC;
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlags, Value, types};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::JITModule;
use cranelift_module::{Module, ModuleError};
use std::collections::HashMap;
use std::sync::Mutex;

/// A named `f64` function to compile with [`FunctionLib::compile`].
///
/// Parameters and bindings share a namespace. Each `Expr::Var` must name
/// a parameter or an earlier binding in this function.
#[derive(Debug)]
pub struct FunctionDef<'a> {
    pub name: &'a str,
    pub parameters: &'a [&'a str],
    pub bindings: Vec<(&'a str, Expr<'a>)>,
    pub result: Expr<'a>,
}

/// An `f64` constant, a local variable, or a call to a built-in [`Op`].
#[derive(Debug, Clone)]
pub enum Expr<'a> {
    Constant(f64),
    Var(&'a str),
    Call(Op, Vec<Expr<'a>>),
}

/// Comparisons return `0.0` or `1.0`. Select chooses its second argument for a
/// nonzero condition. Round breaks ties away from zero, Even toward the
/// nearest even integer. F32 narrows to binary32 and widens back to binary64.
#[derive(Clone, Copy, Debug)]
pub enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Abs,
    Min,
    Max,
    Floor,
    Ceil,
    Round,
    Even,
    F32,
    Fma,
    Select,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// A collection of independent functions compiled into one JIT module.
/// Function names are for lookup by the Rust caller.
pub struct FunctionLib {
    // JITModule is Send but has unsynchronized compiler state. No invocation
    // accesses that state or takes a lock.
    _code: Mutex<JitCode>,
    names: HashMap<String, usize>,
    entries: Vec<Entry>,
}

impl std::fmt::Debug for FunctionLib {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FunctionLib")
            .field("functions", &self.entries.len())
            .finish()
    }
}

/// A private native entry point owned by the enclosing [`FunctionLib`].
#[derive(Debug)]
struct Entry {
    invoke: unsafe extern "C" fn(*const f64) -> f64,
    arity: usize,
}

/// A callable handle that borrows its [`FunctionLib`].
#[derive(Clone, Copy, Debug)]
pub struct Function<'a>(&'a Entry);

impl FunctionLib {
    /// Compile 1 to 256 uniquely named functions together.
    ///
    /// Function, parameter and binding names must be 1 to 256 bytes long.
    /// Each function allows up to 64 parameters and 4095 bindings. The
    /// bindings and result share a limit of 4096 expression nodes. Each
    /// expression tree may be at most 64 levels deep, counting the root.
    pub fn compile(functions: &[FunctionDef<'_>]) -> Result<Self, CompilerError> {
        if !(1..=256).contains(&functions.len()) {
            return Err(CompilerError::InvalidArgument(
                "expected 1 to 256 functions".into(),
            ));
        }
        let builder = jit_builder(&[("opt_level", "speed")])?;
        let mut code = JitCode(Some(JITModule::new(builder)));
        let module = code.0.as_mut().unwrap();
        let mut sig = module.make_signature();
        sig.params
            .push(AbiParam::new(module.target_config().pointer_type()));
        sig.returns.push(AbiParam::new(types::F64));
        let mut names = HashMap::new();
        let mut ids = Vec::new();
        let mut ctx = module.make_context();
        let mut frontend = FunctionBuilderContext::new();
        let backend = |err: ModuleError| CompilerError::Backend(err.to_string());

        for (index, def) in functions.iter().enumerate() {
            let invalid =
                |why: &str| CompilerError::InvalidArgument(format!("function {index}: {why}"));
            if def.name.is_empty()
                || def.name.len() > 256
                || names.insert(def.name.to_owned(), index).is_some()
            {
                return Err(invalid("invalid or duplicate function name"));
            }
            if def.parameters.len() > 64 || def.bindings.len() >= 4096 {
                return Err(invalid("too many parameters or bindings"));
            }
            // Only local anonymous symbols are emitted. The source language
            // has no foreign calls, addresses, branches or dynamic indices.
            let id = module.declare_anonymous_function(&sig).map_err(backend)?;
            ids.push(id);
            ctx.func.signature = sig.clone();
            let mut builder = FunctionBuilder::new(&mut ctx.func, &mut frontend);
            let block = builder.create_block();
            builder.append_block_params_for_function_params(block);
            builder.switch_to_block(block);
            builder.seal_block(block);
            let base = builder.block_params(block)[0];

            let mut vars = HashMap::new();
            for (i, &name) in def.parameters.iter().enumerate() {
                let value =
                    builder
                        .ins()
                        .load(types::F64, MemFlags::trusted(), base, (i * 8) as i32);
                if name.is_empty() || name.len() > 256 || vars.insert(name, value).is_some() {
                    return Err(invalid("invalid or duplicate parameter"));
                }
            }
            let mut remaining = 4096;
            for (name, expr) in &def.bindings {
                let value = lower(&mut builder, &vars, expr, &mut remaining, 0).map_err(invalid)?;
                if name.is_empty() || name.len() > 256 || vars.insert(*name, value).is_some() {
                    return Err(invalid("invalid or duplicate binding"));
                }
            }
            let result =
                lower(&mut builder, &vars, &def.result, &mut remaining, 0).map_err(invalid)?;
            builder.ins().return_(&[result]);
            builder.finalize();
            module.define_function(id, &mut ctx).map_err(backend)?;
            module.clear_context(&mut ctx);
        }
        module.finalize_definitions().map_err(backend)?;
        let entries = ids
            .into_iter()
            .zip(functions)
            .map(|(id, def)| {
                let address = module.get_finalized_function(id);
                // SAFETY: every function has the C signature defined above.
                // Only Function::eval invokes it, while borrowing the library.
                let invoke = unsafe {
                    std::mem::transmute::<*const u8, unsafe extern "C" fn(*const f64) -> f64>(
                        address,
                    )
                };
                Entry {
                    invoke,
                    arity: def.parameters.len(),
                }
            })
            .collect();
        Ok(Self {
            _code: Mutex::new(code),
            names,
            entries,
        })
    }

    /// Resolve a function by its declared name.
    pub fn function(&self, name: &str) -> Option<Function<'_>> {
        self.function_at(*self.names.get(name)?)
    }

    /// Resolve a function by its position in the input to `compile`.
    #[inline]
    pub fn function_at(&self, index: usize) -> Option<Function<'_>> {
        self.entries.get(index).map(Function)
    }
}

impl Function<'_> {
    pub fn arity(self) -> usize {
        self.0.arity
    }

    /// Evaluate with one value per parameter, in declaration order.
    ///
    /// # Panics
    /// Panics if the slice length differs from `arity()`.
    #[inline]
    pub fn eval(self, args: &[f64]) -> f64 {
        assert_eq!(args.len(), self.0.arity, "wrong expression argument count");
        // SAFETY: the generated loads read exactly the checked argument
        // offsets. The entry is borrowed from the owner of the native code.
        unsafe { (self.0.invoke)(args.as_ptr()) }
    }
}

fn lower(
    b: &mut FunctionBuilder<'_>,
    vars: &HashMap<&str, Value>,
    expr: &Expr<'_>,
    remaining: &mut usize,
    depth: usize,
) -> Result<Value, &'static str> {
    if depth >= 64 || *remaining == 0 {
        return Err("expression is too large or too deep");
    }
    *remaining -= 1;
    let (op, args) = match expr {
        Expr::Constant(v) if v.is_finite() => return Ok(b.ins().f64const(*v)),
        Expr::Constant(_) => return Err("constant must be finite"),
        Expr::Var(name) => return vars.get(name).copied().ok_or("unbound variable"),
        Expr::Call(op, args) => (*op, args),
    };
    if args.len() > 3 {
        return Err("too many operands");
    }
    let mut values = Vec::with_capacity(args.len());
    for arg in args {
        values.push(lower(b, vars, arg, remaining, depth + 1)?);
    }
    Ok(match (op, values.as_slice()) {
        (Add, &[x, y]) => b.ins().fadd(x, y),
        (Sub, &[x, y]) => b.ins().fsub(x, y),
        (Mul, &[x, y]) => b.ins().fmul(x, y),
        (Div, &[x, y]) => b.ins().fdiv(x, y),
        (Neg, &[x]) => b.ins().fneg(x),
        (Eq | Ne | Lt | Le | Gt | Ge, &[x, y]) => {
            let cc = match op {
                Eq => FloatCC::Equal,
                Ne => FloatCC::NotEqual,
                Lt => FloatCC::LessThan,
                Le => FloatCC::LessThanOrEqual,
                Gt => FloatCC::GreaterThan,
                Ge => FloatCC::GreaterThanOrEqual,
                _ => unreachable!(),
            };
            let flag = b.ins().fcmp(cc, x, y);
            let yes = b.ins().f64const(1.0);
            let no = b.ins().f64const(0.0);
            b.ins().select(flag, yes, no)
        }
        (Abs, &[x]) => b.ins().fabs(x),
        (Floor, &[x]) => b.ins().floor(x),
        (Ceil, &[x]) => b.ins().ceil(x),
        (Even, &[x]) => b.ins().nearest(x),
        (Round, &[x]) => {
            // Compare the exact fractional part. Adding 0.5 before
            // truncation rounds the predecessor of 0.5 up to 1.
            let mag = b.ins().fabs(x);
            let lower = b.ins().floor(mag);
            let frac = b.ins().fsub(mag, lower);
            let half = b.ins().f64const(0.5);
            let up = b.ins().fcmp(FloatCC::GreaterThanOrEqual, frac, half);
            let one = b.ins().f64const(1.0);
            let upper = b.ins().fadd(lower, one);
            let rounded = b.ins().select(up, upper, lower);
            b.ins().fcopysign(rounded, x)
        }
        (F32, &[x]) => {
            let single = b.ins().fdemote(types::F32, x);
            b.ins().fpromote(types::F64, single)
        }
        (Min, &[x, y]) => b.ins().fmin(x, y),
        (Max, &[x, y]) => b.ins().fmax(x, y),
        (Fma, &[x, y, z]) => b.ins().fma(x, y, z),
        (Select, &[cond, x, y]) => {
            let zero = b.ins().f64const(0.0);
            let test = b.ins().fcmp(FloatCC::NotEqual, cond, zero);
            b.ins().select(test, x, y)
        }

        _ => return Err("wrong operand count"),
    })
}
